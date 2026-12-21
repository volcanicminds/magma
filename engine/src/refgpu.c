#include "refgpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "experts.h"
#include "fwd.h"
#include "gguf.h"
#include "hwprobe.h"
#include "kcheck.h"
#include "weights.h"

#ifndef MAGMA_KERNEL_DIR
#error "MAGMA_KERNEL_DIR must be defined by the Makefile"
#endif

#define MAX_USED 16  // experts per token the comparisons hold, as the reference (magma_ref_new)

// The parts the GPU can take: per kind of token mixer, the MoE block, the whole layer. Per part:
// its name in the report, the trace point of its output (ref.c; qwen4exp's whole layer ends at
// l_last, traced one stream at a time) and the tolerance of the check.
enum { PART_DELTANET, PART_ATTENTION, PART_MOE, PART_LAYER, N_PARTS };
static const char *const part_name[N_PARTS] = {"DeltaNet mixer", "attention mixer", "MoE block", "whole layer"};
static const char *const part_trace[N_PARTS] = {"linear_attn_out", "attn_output", "ffn_out", "l_out"};
#define QWEN4_LAYER_TRACE "l_last"
static const double part_tol[N_PARTS] = {MAGMA_CHECK_TOL, MAGMA_CHECK_TOL_F16_ATTN, MAGMA_CHECK_TOL, MAGMA_CHECK_TOL};

typedef struct {
    double worst;
    uint32_t worst_pos, compared;
} worst_err;

struct magma_refgpu {
    magma_refgpu_mode mode[N_PARTS];
    magma_ref *r;
    const magma_model *m;
    magma_gpu *gpu;
    magma_weights w;
    int mapped;
    magma_experts *x;
    magma_fwd *fwd;
    int q4;
    // Floats of a layer's residual: n_embd, qwen4exp's hc streams of n_embd. in and the blocks'
    // outputs hold n_embd floats, the whole layer's res_len.
    uint32_t res_len;
    magma_buf *in, *out[N_PARTS];
    // The reference's whole-layer output gathered from its per-stream traces, streams so far.
    float *ref_layer;
    uint32_t streams;
    magma_ref_trace trace;
    void *trace_ctx;
    FILE *routes;           // the route trace, or NULL
    int pending[N_PARTS];   // MAGMA_REFGPU_CHECK: layer whose GPU output in out[part] awaits the reference's, or -1
    worst_err err[N_PARTS][MAGMA_MAX_LAYERS];
    // The routing checked against the reference's, per layer (MoE block or whole layer checked).
    worst_err weights[MAGMA_MAX_LAYERS];
    uint32_t ids_differ[MAGMA_MAX_LAYERS], ids_compared[MAGMA_MAX_LAYERS];
    uint32_t next_differ[MAGMA_MAX_LAYERS], next_compared[MAGMA_MAX_LAYERS];
    uint32_t ref_ids[MAX_USED];  // the reference's experts at layer ref_ids_layer, for their weights
    int ref_ids_layer;
    // The next-layer predictor of layer il against layer il + 1's experts, both from the GPU.
    uint64_t hits[MAGMA_MAX_LAYERS];
    uint32_t predicted[MAGMA_MAX_LAYERS];
    uint32_t calls[N_PARTS];
    double gpu_s[N_PARTS];  // commit to completion, summed over the calls
};

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

// The part of layer il's token mixer, -1 for a kind this file does not know.
static int mixer_part(const magma_refgpu *g, uint32_t il) {
    switch (g->m->layers[il].kind) {
    case MAGMA_LAYER_DELTANET:
        return PART_DELTANET;
    case MAGMA_LAYER_ATTENTION:
        return PART_ATTENTION;
    }
    return -1;
}

// The tolerance of part p at layer il. A whole layer takes its token mixer's: the f16 rounding
// of an attention mixer reaches the layer's output (layer 19 of the long prompt, 1.3e-3).
static double tolerance(const magma_refgpu *g, int p, uint32_t il) {
    if (p != PART_LAYER) return part_tol[p];
    const int mixer = mixer_part(g, il);
    return mixer < 0 ? 0 : part_tol[mixer];  // an unknown kind fails the check
}

static void record(worst_err *e, double rel, uint32_t pos) {
    if (e->compared == 0 || rel > e->worst) {
        e->worst = rel;
        e->worst_pos = pos;
    }
    e->compared++;
}

// The slot of ids holding expert e, or -1.
static int slot_of(const int32_t *ids, uint32_t n, uint32_t e) {
    for (uint32_t s = 0; s < n; s++)
        if (ids[s] == (int32_t)e) return (int)s;
    return -1;
}

static void print_ids(const char *label, const int32_t *gpu, const uint32_t *cpu, uint32_t n) {
    printf("     %s gpu", label);
    for (uint32_t s = 0; s < n; s++) printf(" %d", gpu[s]);
    printf(", cpu");
    for (uint32_t s = 0; s < n; s++) printf(" %u", cpu[s]);
    printf("\n");
}

// The reference's experts (as floats, its trace) against the GPU's for the same input. The order
// within the set is not compared: two near-equal weights may swap places and add up the same.
static void compare_ids(magma_refgpu *g, uint32_t il, const float *x, uint32_t n) {
    const magma_fwd_route rt = magma_fwd_routing(g->fwd, il);
    g->ref_ids_layer = -1;
    if (!rt.ids || n > MAX_USED) return;
    int same = 1;
    for (uint32_t s = 0; s < n; s++) {
        g->ref_ids[s] = (uint32_t)x[s];
        same &= slot_of(rt.ids, n, g->ref_ids[s]) >= 0;
    }
    g->ids_compared[il]++;
    if (!same) {
        g->ids_differ[il]++;
        printf("experts differ at layer %u, position %u\n", il, magma_ref_pos(g->r));
        print_ids("ids", rt.ids, g->ref_ids, n);
        return;
    }
    g->ref_ids_layer = (int)il;
}

// The reference's weights against the GPU's, paired by expert id, when the experts agreed.
static void compare_weights(magma_refgpu *g, uint32_t il, const float *x, uint32_t n) {
    if (g->ref_ids_layer != (int)il) return;
    g->ref_ids_layer = -1;
    const magma_fwd_route rt = magma_fwd_routing(g->fwd, il);
    float gw[MAX_USED];
    for (uint32_t s = 0; s < n; s++) gw[s] = rt.weights[slot_of(rt.ids, n, g->ref_ids[s])];
    record(&g->weights[il], magma_rel_err(gw, x, n), magma_ref_pos(g->r));
}

// The GPU's next-layer predictor against the reference's (magma_ref_predict) on the reference's
// output of layer il.
static void compare_next(magma_refgpu *g, uint32_t il, const float *x) {
    const uint32_t nu = g->m->hp.n_expert_used;
    const magma_fwd_route rt = magma_fwd_routing(g->fwd, il);
    uint32_t sel[MAX_USED];
    if (!rt.next || magma_ref_predict(g->r, il, x, sel) != 0) return;
    int same = 1;
    for (uint32_t s = 0; s < nu; s++) same &= slot_of(rt.next, nu, sel[s]) >= 0;
    g->next_compared[il]++;
    if (!same) {
        g->next_differ[il]++;
        printf("predictor differs at layer %u, position %u\n", il, magma_ref_pos(g->r));
        print_ids("next", rt.next, sel, nu);
    }
}

// The GPU's routing of layer il as the reference traces it, for a swapped MoE block.
static void trace_routing(magma_refgpu *g, uint32_t il) {
    const uint32_t nu = g->m->hp.n_expert_used;
    const magma_fwd_route rt = magma_fwd_routing(g->fwd, il);
    float v[MAX_USED];
    for (uint32_t s = 0; s < nu; s++) v[s] = (float)rt.ids[s];
    g->trace(g->trace_ctx, "ffn_moe_topk", (int)il, v, nu);
    for (uint32_t s = 0; s < nu; s++) v[s] = rt.weights[s];
    g->trace(g->trace_ctx, "ffn_moe_weights_norm", (int)il, v, nu);
}

// After a whole layer on the GPU: its predictor's hits on this layer's experts, the route trace
// and, when swapped, the layer's intermediates as the reference traces them (qwen4exp: those the
// forward keeps, its mixers' outputs, and the streams leaving the layer).
static void after_layer(magma_refgpu *g, uint32_t il, const float *out) {
    const uint32_t nu = g->m->hp.n_expert_used, n = g->m->hp.n_embd;
    if (il > 0) {
        const magma_fwd_route prev = magma_fwd_routing(g->fwd, il - 1), cur = magma_fwd_routing(g->fwd, il);
        if (prev.next) {
            for (uint32_t s = 0; s < nu; s++) g->hits[il - 1] += slot_of(prev.next, nu, (uint32_t)cur.ids[s]) >= 0;
            g->predicted[il - 1]++;
        }
    }
    if (g->routes) magma_fwd_write_route(g->fwd, magma_ref_pos(g->r), il, g->routes);
    if (g->mode[PART_LAYER] != MAGMA_REFGPU_SWAP || !g->trace) return;
    if (g->q4) {
        g->trace(g->trace_ctx, "hc_mixed", (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_ATTN_NORM), n);
        g->trace(g->trace_ctx, part_trace[mixer_part(g, il)], (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_MIX), n);
        g->trace(g->trace_ctx, "hc_mixed#2", (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_POST_NORM), n);
        trace_routing(g, il);
        g->trace(g->trace_ctx, "ffn_out", (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_FFN), n);
        for (uint32_t s = 0; s < g->m->hp.hc; s++) g->trace(g->trace_ctx, QWEN4_LAYER_TRACE, (int)il, out + s * n, n);
        return;
    }
    g->trace(g->trace_ctx, "attn_norm", (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_ATTN_NORM), n);
    g->trace(g->trace_ctx, part_trace[mixer_part(g, il)], (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_MIX), n);
    g->trace(g->trace_ctx, "attn_residual", (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_ATTN_RESIDUAL), n);
    g->trace(g->trace_ctx, "attn_post_norm", (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_POST_NORM), n);
    trace_routing(g, il);
    g->trace(g->trace_ctx, "ffn_out", (int)il, magma_fwd_read_node(g->fwd, MAGMA_FWD_FFN), n);
    g->trace(g->trace_ctx, "l_out", (int)il, out, n);
}

// One block or layer per command buffer.
static int hook(void *ctx, magma_ref_block block, uint32_t il, const float *in, float *out, char *err,
                size_t err_len) {
    magma_refgpu *g = ctx;
    int part;
    switch (block) {
    case MAGMA_REF_LAYER:
        part = PART_LAYER;
        break;
    case MAGMA_REF_MIXER:
        part = mixer_part(g, il);
        if (part < 0) {
            magma_errf(err, err_len, "layer %u: unknown kind %d", il, (int)g->m->layers[il].kind);
            return -1;
        }
        break;
    case MAGMA_REF_FFN:
        part = PART_MOE;
        break;
    default:
        magma_errf(err, err_len, "layer %u: unknown block %d", il, (int)block);
        return -1;
    }
    if (g->mode[part] == MAGMA_REFGPU_OFF) return 0;
    const size_t bytes = (size_t)(part == PART_LAYER ? g->res_len : g->m->hp.n_embd) * sizeof(float);
    float *gpu_out = magma_buf_ptr(g->out[part]);
    memcpy(part == PART_LAYER ? gpu_out : magma_buf_ptr(g->in), in, bytes);  // the layer updates its stream in place
    magma_batch *b = magma_batch_begin(g->gpu);
    if (!b) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    const magma_arg a_in = {g->in, 0}, a_out = {g->out[part], 0};
    const uint32_t pos = magma_ref_pos(g->r);
    int rc = -1;
    switch (part) {
    case PART_DELTANET:
        rc = magma_fwd_deltanet(g->fwd, b, il, a_in, a_out, err, err_len);
        break;
    case PART_ATTENTION:
        rc = magma_fwd_attention(g->fwd, b, il, pos, a_in, a_out, err, err_len);
        break;
    case PART_MOE:
        rc = magma_fwd_moe(g->fwd, b, il, a_in, a_out, err, err_len);
        break;
    case PART_LAYER:
        rc = magma_fwd_layer(g->fwd, b, il, pos, magma_ref_token(g->r), a_out, 1, err, err_len);
        break;
    }
    char end_err[512];
    const double t0 = now();
    const int rc_end = magma_batch_end(b, end_err, sizeof end_err);  // frees the batch even after a failure
    g->gpu_s[part] += now() - t0;
    g->calls[part]++;
    if (rc) return -1;
    if (rc_end) {
        magma_errf(err, err_len, "layer %u: %s", il, end_err);
        return -1;
    }
    if (part == PART_LAYER) after_layer(g, il, gpu_out);
    if (g->mode[part] == MAGMA_REFGPU_SWAP) {
        if (part == PART_MOE && g->trace) trace_routing(g, il);
        memcpy(out, gpu_out, bytes);
        return 1;
    }
    g->pending[part] = (int)il;
    return 0;
}

static void trace(void *ctx, const char *name, int il, const float *x, uint32_t n) {
    magma_refgpu *g = ctx;
    if (il >= 0) {
        for (int p = 0; p < N_PARTS; p++) {
            const int streams = p == PART_LAYER && g->q4;
            if (il != g->pending[p] || strcmp(name, streams ? QWEN4_LAYER_TRACE : part_trace[p]) != 0) continue;
            const float *ref = x;
            uint32_t len = n;
            if (streams) {
                // One call per stream of n_embd floats (ref.h), compared once all have come; another
                // width is never compared, and the report then fails the layer.
                if (n != g->m->hp.n_embd) continue;
                memcpy(g->ref_layer + (size_t)g->streams * n, x, n * sizeof(float));
                if (++g->streams < g->m->hp.hc) continue;
                g->streams = 0;
                ref = g->ref_layer;
                len = g->res_len;
            }
            record(&g->err[p][il], magma_rel_err(magma_buf_ptr(g->out[p]), ref, len), magma_ref_pos(g->r));
            g->pending[p] = -1;
        }
        const int routing = g->mode[PART_MOE] == MAGMA_REFGPU_CHECK || g->mode[PART_LAYER] == MAGMA_REFGPU_CHECK;
        if (routing && strcmp(name, "ffn_moe_topk") == 0) compare_ids(g, (uint32_t)il, x, n);
        if (routing && strcmp(name, "ffn_moe_weights_norm") == 0) compare_weights(g, (uint32_t)il, x, n);
        if (g->mode[PART_LAYER] == MAGMA_REFGPU_CHECK && strcmp(name, "l_out") == 0) compare_next(g, (uint32_t)il, x);
    }
    if (g->trace) g->trace(g->trace_ctx, name, il, x, n);
}

magma_refgpu *magma_refgpu_new(magma_ref *r, const magma_model *m, const magma_refgpu_modes *modes, FILE *routes,
                           magma_ref_trace trace_fn, void *trace_ctx, const char *profile_path, char *err,
                           size_t err_len) {
    // A whole layer on the GPU leaves no block to the reference: the per-block modes would not run.
    if (modes->layer != MAGMA_REFGPU_OFF &&
        (modes->deltanet != MAGMA_REFGPU_OFF || modes->attention != MAGMA_REFGPU_OFF || modes->moe != MAGMA_REFGPU_OFF)) {
        magma_errf(err, err_len, "whole layers on the GPU exclude the per-block modes");
        return NULL;
    }
    // The next-layer predictor runs with the whole layer only.
    if (routes && modes->layer == MAGMA_REFGPU_OFF) {
        magma_errf(err, err_len, "the route trace needs whole layers on the GPU");
        return NULL;
    }
    if (m->hp.n_expert_used > MAX_USED) {
        magma_errf(err, err_len, "%u experts used per token, at most %d", m->hp.n_expert_used, MAX_USED);
        return NULL;
    }
    magma_refgpu *g = calloc(1, sizeof *g);
    if (!g) {
        magma_errf(err, err_len, "out of memory");
        return NULL;
    }
    *g = (magma_refgpu){
        .mode = {[PART_DELTANET] = modes->deltanet, [PART_ATTENTION] = modes->attention, [PART_MOE] = modes->moe,
                 [PART_LAYER] = modes->layer},
        .r = r,
        .m = m,
        .trace = trace_fn,
        .trace_ctx = trace_ctx,
        .routes = routes,
        .pending = {-1, -1, -1, -1},
        .ref_ids_layer = -1,
    };
    g->q4 = m->hp.arch == MAGMA_ARCH_QWEN4EXP;
    g->res_len = g->q4 ? m->hp.hc * m->hp.n_embd : m->hp.n_embd;
    const size_t bytes = (size_t)m->hp.n_embd * sizeof(float);
    char gerr[512];
    g->gpu = magma_gpu_open(MAGMA_KERNEL_DIR, gerr, sizeof gerr);
    if (!g->gpu) {
        magma_errf(err, err_len, "gpu: %s", gerr);
        goto fail;
    }
    magma_profile prof;
    uint32_t fill_threads;
    if (magma_profile_use(g->gpu, profile_path, MAGMA_FILL_CHUNK, &prof, &fill_threads, err, err_len) != 0) goto fail;
    if (magma_weights_map(&g->w, g->gpu, m, err, err_len) != 0) goto fail;
    g->mapped = 1;
    if (!(g->x = magma_experts_new(g->gpu, m, UINT64_MAX, fill_threads, err, err_len))) goto fail;
    g->fwd = magma_fwd_new(g->gpu, m, &g->w, g->x, magma_ref_n_ctx(r), 0, err, err_len);
    if (!g->fwd) goto fail;
    int ok = (g->in = magma_buf_new(g->gpu, bytes)) != NULL;
    for (int p = 0; p < N_PARTS; p++)
        ok = ok && (g->out[p] = magma_buf_new(g->gpu, p == PART_LAYER ? g->res_len * sizeof(float) : bytes)) != NULL;
    ok = ok && (g->ref_layer = malloc(g->res_len * sizeof(float))) != NULL;
    if (!ok) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    magma_ref_set_hook(r, hook, g);
    magma_ref_set_trace(r, trace, g);
    if (modes->attention == MAGMA_REFGPU_CHECK || modes->layer == MAGMA_REFGPU_CHECK) magma_ref_set_f16_attention(r, 1);
    return g;
fail:
    magma_refgpu_free(g);
    return NULL;
}

int magma_refgpu_report(const magma_refgpu *g) {
    const magma_hparams *hp = &g->m->hp;
    const int predictor = !g->q4;  // qwen4exp has none (magma_fwd_layer)
    for (int p = 0; p < N_PARTS; p++) {
        if (g->calls[p])
            printf("gpu: %u %s runs, %.2f ms each from commit to completion (one command buffer each)\n", g->calls[p],
                   part_name[p], g->gpu_s[p] * 1e3 / g->calls[p]);
    }
    int bad_parts = 0;
    for (int p = 0; p < N_PARTS; p++) {
        if (g->mode[p] != MAGMA_REFGPU_CHECK) continue;
        const int routing = p == PART_MOE || p == PART_LAYER;
        int bad = 0;
        uint32_t layers = 0, differ = 0;
        double worst = 0, worst_w = 0;
        for (uint32_t il = 0; il < hp->n_layer; il++) {
            if ((p == PART_DELTANET || p == PART_ATTENTION) && mixer_part(g, il) != p) continue;
            const worst_err *e = &g->err[p][il];
            int ok = e->compared > 0 && e->worst < tolerance(g, p, il);
            if (routing) {
                ok = ok && g->ids_compared[il] > 0 && g->ids_differ[il] == 0 && g->weights[il].worst < MAGMA_CHECK_TOL;
                if (p == PART_LAYER && predictor && il + 1 < hp->n_layer)
                    ok = ok && g->next_compared[il] > 0 && g->next_differ[il] == 0;
                differ += g->ids_differ[il];
                if (g->weights[il].worst > worst_w) worst_w = g->weights[il].worst;
            }
            layers++;
            bad += !ok;
            if (e->worst > worst) worst = e->worst;
            printf("%-4s layer %2u: worst rel %.1e at position %u over %u tokens", ok ? "ok" : "FAIL", il, e->worst,
                   e->worst_pos, e->compared);
            if (routing)
                printf("; experts differ at %u of %u, weights worst rel %.1e", g->ids_differ[il], g->ids_compared[il],
                       g->weights[il].worst);
            if (p == PART_LAYER && predictor && il + 1 < hp->n_layer)
                printf("; predictor differs at %u of %u", g->next_differ[il], g->next_compared[il]);
            printf("\n");
        }
        printf("%s %s on the GPU against the CPU reference: %d of %u layers failed, worst rel %.1e (tolerance %.0e%s)",
               bad ? "FAIL" : "ok", part_name[p], bad, layers, worst, part_tol[p],
               p == PART_LAYER ? ", the attention mixer's for attention layers" : "");
        if (routing) printf("; experts differ %u times, weights worst rel %.1e", differ, worst_w);
        printf("\n");
        bad_parts += bad > 0;
    }
    if (g->mode[PART_LAYER] != MAGMA_REFGPU_OFF) {
        uint64_t hits = 0, n = 0;
        int lo = -1, hi = -1;
        for (uint32_t il = 0; il + 1 < hp->n_layer; il++) {
            if (!g->predicted[il]) continue;
            const double share = (double)g->hits[il] / g->predicted[il];
            if (lo < 0 || share < (double)g->hits[lo] / g->predicted[lo]) lo = (int)il;
            if (hi < 0 || share > (double)g->hits[hi] / g->predicted[hi]) hi = (int)il;
            hits += g->hits[il];
            n += g->predicted[il];
        }
        if (n)
            printf("next-layer predictor: %.2f of the next layer's %u experts on average over %llu layer steps; lowest "
                   "after layer %d (%.2f), highest after layer %d (%.2f)\n",
                   (double)hits / n, hp->n_expert_used, (unsigned long long)n, lo,
                   (double)g->hits[lo] / g->predicted[lo], hi, (double)g->hits[hi] / g->predicted[hi]);
    }
    return bad_parts ? 1 : 0;
}

void magma_refgpu_free(magma_refgpu *g) {
    if (!g) return;
    magma_ref_set_hook(g->r, NULL, NULL);
    magma_ref_set_trace(g->r, g->trace, g->trace_ctx);
    magma_ref_set_f16_attention(g->r, 0);
    for (int p = 0; p < N_PARTS; p++)
        if (g->out[p]) magma_buf_free(g->out[p]);
    if (g->in) magma_buf_free(g->in);
    free(g->ref_layer);
    magma_fwd_free(g->fwd);
    magma_experts_free(g->x);
    if (g->mapped) magma_weights_unmap(&g->w);
    if (g->gpu) magma_gpu_close(g->gpu);
    free(g);
}
