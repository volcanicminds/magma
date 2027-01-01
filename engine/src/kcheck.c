#include "kcheck.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "exl3.h"
#include "fwd.h"
#include "headscreen.h"
#include "kargs.h"
#include "kernels.h"
#include "model.h"
#include "paths.h"
#include "quant.h"
#include "ref.h"
#include "sampler.h"
#include "weights.h"

#define TOL MAGMA_CHECK_TOL
#define IN_LEN 8192          // floats per input buffer: 8 slots of 512, or one row of 4096
#define OUT_LEN (1u << 20)   // floats per result: the stacked down experts, 256 x 2048 rows
#define MAX_COPIES 96        // tensors the weights do not map, checked as plain matrices: routed experts, routers, the MTP layer's
#define MAX_KERNELS 64       // distinct matrix-vector kernels a model's plain products launch
// The batched prompt's products.
#define BX_LEN (520u * 4096u)  // floats per batch input: 520 vectors of 4096
#define BY_LEN (1u << 22)      // floats per batch result: 200 tokens x 8 experts x 2048 rows, and a canary
#define BATCH_IDS 4096         // expert ids per batch: 512 tokens x 8
#define CANARY 64              // floats after a batch result that the kernel must leave alone
#define CANARY_VALUE 12345.0f

typedef struct {
    const magma_model *m;
    const magma_weights *w;
    magma_gpu *gpu;
    magma_buf *in, *aux, *ids, *out;
    magma_buf *bx, *by, *bids;  // batch input, result and expert ids
    float *bref;              // BY_LEN floats: the batch reference
    magma_buf *copies[MAX_COPIES];  // the routed expert tensors checked, which the weights leave unmapped
    const magma_tensor *copied[MAX_COPIES];
    int n_copies;
    float *ref;
    uint32_t covered;  // bit per ggml type id checked by a plain matrix-vector product
    const char *kernels[MAX_KERNELS];  // the matrix-vector kernels those products launched
    int n_kernels;
    int checks, failed;
    char err[512];
} kc;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;

// xorshift64*: the same sequence on every run.
static uint64_t rng_next(void) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 0x2545F4914F6CDD1Dull;
}

// Uniform in [0, n), n > 0.
static uint32_t rand_below(uint32_t n) { return (uint32_t)((rng_next() >> 32) % n); }

// Uniform in [-scale, scale).
static void fill(float *x, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) x[i] = ((float)(rng_next() >> 40) / (float)(1u << 23) - 1.0f) * scale;
}

static double rms(const float *x, size_t n) {
    double ss = 0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    return sqrt(ss / (double)n);
}

double magma_rel_err(const float *got, const float *ref, size_t n) {
    double mx = 0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - ref[i]);
        if (isnan(d)) d = INFINITY;
        if (d > mx) mx = d;
    }
    const double r = rms(ref, n);
    return r > 0 ? mx / r : mx;
}

// ms: commit to completion of the first run; warm, when >= 0, of a second run of the same step.
static void report_within(kc *c, const char *what, double rel, double tol, double ms, double warm, int must_fail) {
    const int ok = must_fail ? rel >= tol : rel < tol;
    c->checks++;
    c->failed += !ok;
    printf("%-4s %-58s rel %.1e", ok ? "ok" : "FAIL", what, rel);
    if (must_fail) printf("  (must fail)");
    if (ms >= 0) printf("  %.2f ms", ms);
    if (warm >= 0) printf(", warm %.2f ms", warm);
    printf("\n");
}

static void report(kc *c, const char *what, double rel, double ms, double warm, int must_fail) {
    report_within(c, what, rel, TOL, ms, warm, must_fail);
}

static void fail(kc *c, const char *what) {
    c->checks++;
    c->failed++;
    printf("FAIL %s: %s\n", what, c->err);
}

static magma_arg at(magma_buf *b, uint64_t offset) { return (magma_arg){b, offset}; }

// A mapped tensor's buffer; a routed expert tensor, which the weights leave to the expert cache,
// a tensor of the MTP layer or a copied router (the forward reads its BF16 copy), which they do not
// map, is copied from the file into a buffer of the check's own, once, zero padded to what the
// matrix-vector kernel reads (a mapped tensor's range holds them, magma_weights_read_bytes).
static int tensor_arg(kc *c, const magma_tensor *t, magma_arg *a) {
    if (magma_weights_arg(c->w, c->m, t, a) == 0) return 0;
    if (!magma_is_expert_tensor(c->m, t) && !magma_is_mtp_tensor(c->m, t) && !magma_is_copied_router(c->m, t)) {
        snprintf(c->err, sizeof c->err, "tensor %.*s is not bound", (int)t->name.len, t->name.ptr);
        return -1;
    }
    for (int i = 0; i < c->n_copies; i++)
        if (c->copied[i] == t) {
            *a = at(c->copies[i], 0);
            return 0;
        }
    const uint64_t len = magma_weights_read_bytes(t);
    magma_buf *b = c->n_copies < MAX_COPIES ? magma_buf_new(c->gpu, len) : NULL;
    if (!b) {
        snprintf(c->err, sizeof c->err, "no buffer for a copy of %.*s", (int)t->name.len, t->name.ptr);
        return -1;
    }
    memcpy(magma_buf_ptr(b), magma_tensor_data(c->m, t), t->size);
    memset((char *)magma_buf_ptr(b) + t->size, 0, len - t->size);
    c->copied[c->n_copies] = t;
    c->copies[c->n_copies++] = b;
    *a = at(b, 0);
    return 0;
}

// Ends a batch whose step returned rc, timing commit to completion. 0, or -1 with c->err set.
static int finish(kc *c, magma_batch *b, int rc, double *ms) {
    char err[512];
    const double t0 = now();
    const int rc_end = magma_batch_end(b, err, sizeof err);
    *ms = (now() - t0) * 1e3;
    if (rc == 0 && rc_end != 0) snprintf(c->err, sizeof c->err, "%s", err);
    return rc || rc_end ? -1 : 0;
}

static magma_batch *begin(kc *c) {
    magma_batch *b = magma_batch_begin(c->gpu);
    if (!b) snprintf(c->err, sizeof c->err, "out of memory");
    return b;
}

// Reports a failure the reference refused: the shape or type it cannot multiply.
static int ref_refused(kc *c, const char *what) {
    snprintf(c->err, sizeof c->err, "the CPU reference refuses this type or row length");
    fail(c, what);
    return -1;
}

// Whether a plain product already checked launched the kernel t's product launches.
static int kernel_covered(const kc *c, const magma_tensor *t) {
    const char *k = magma_k_matvec_kernel(t->type, (uint32_t)t->ne[0], (uint32_t)(t->ne[1] * t->ne[2] * t->ne[3]));
    for (int i = 0; i < c->n_kernels; i++)
        if (k && strcmp(c->kernels[i], k) == 0) return 1;
    return 0;
}

// A check that must hold bit for bit: n_diff values differ from the expected ones.
static void report_exact(kc *c, const char *what, uint64_t n_diff, uint64_t n, int must_fail) {
    const int ok = must_fail ? n_diff > 0 : n_diff == 0;
    c->checks++;
    c->failed += !ok;
    printf("%-4s %-58s %llu of %llu values differ%s\n", ok ? "ok" : "FAIL", what, (unsigned long long)n_diff,
           (unsigned long long)n, must_fail ? "  (must fail)" : "");
}

static uint64_t align256(uint64_t x) { return (x + 255) & ~(uint64_t)255; }

static uint64_t count_diff(const float *a, const float *b, uint64_t n) {
    uint64_t d = 0;
    for (uint64_t i = 0; i < n; i++) d += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return d;
}

// The n_tok-vector launch against the 1-token one: n_tok vectors in c->bx, each
// multiplied alone into the first n_tok results of c->by and all together into the next n_tok,
// which must match token by token, bit for bit. With control, token 1's result from the joint
// launch is also compared with token 0's alone, which must differ.
static void check_matvec_n(kc *c, const magma_tensor *t, magma_arg w, uint32_t n_tok, int control) {
    char what[128];
    const uint32_t ncols = (uint32_t)t->ne[0];
    const uint32_t nrows = (uint32_t)(t->ne[1] * t->ne[2] * t->ne[3]);
    snprintf(what, sizeof what, "matvec x%u %-7s %.*s %ux%u", n_tok, magma_type_name(t->type), (int)t->name.len,
             t->name.ptr, ncols, nrows);
    const uint64_t out = (uint64_t)n_tok * nrows;
    // The lone launches' results start at aligned offsets (a 1-row matrix gives 1 float each), the
    // joint launch's are back to back after them.
    const uint64_t stride = ((uint64_t)nrows + 3) & ~(uint64_t)3, joint = n_tok * stride;
    if ((uint64_t)n_tok * ncols > BX_LEN || joint + out > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return;
    }
    fill(magma_buf_ptr(c->bx), (uint64_t)n_tok * ncols, 1.0f);
    magma_batch *b = begin(c);
    int rc = b ? 0 : -1;
    for (uint32_t k = 0; rc == 0 && k < n_tok; k++)
        rc = magma_k_matvec(b, t->type, ncols, nrows, w, at(c->bx, (uint64_t)k * ncols * sizeof(float)),
                          at(c->by, k * stride * sizeof(float)), c->err, sizeof c->err);
    if (rc == 0)
        rc = magma_k_matvec_n(b, t->type, ncols, nrows, n_tok, w, at(c->bx, 0), at(c->by, joint * sizeof(float)),
                            c->err, sizeof c->err);
    double ms;
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        return;
    }
    const float *y = magma_buf_ptr(c->by);
    uint64_t n_diff = 0;
    for (uint32_t k = 0; k < n_tok; k++) n_diff += count_diff(y + k * stride, y + joint + (uint64_t)k * nrows, nrows);
    report_exact(c, what, n_diff, out, 0);
    if (control && n_tok > 1) {
        snprintf(what, sizeof what, "control: x%u token 1 against token 0 alone", n_tok);
        report_exact(c, what, count_diff(y, y + joint + nrows, nrows), nrows, 1);
    }
}

// y = W x over every row of t (the experts of a 3-D tensor stacked), x uniform in [-1, 1).
// 0 once compared, with the results in c->out and c->ref; -1 when the check could not run.
static int check_matvec(kc *c, const magma_tensor *t) {
    char what[128];
    const uint32_t ncols = (uint32_t)t->ne[0];
    const uint64_t nrows = t->ne[1] * t->ne[2] * t->ne[3];
    snprintf(what, sizeof what, "matvec %-7s %.*s %ux%llu", magma_type_name(t->type), (int)t->name.len, t->name.ptr,
             ncols, (unsigned long long)nrows);
    if (ncols > IN_LEN || nrows > OUT_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return -1;
    }
    magma_arg w;
    if (tensor_arg(c, t, &w) != 0) {
        fail(c, what);
        return -1;
    }
    float *x = magma_buf_ptr(c->in), *y = magma_buf_ptr(c->out);
    fill(x, ncols, 1.0f);
    double ms[2];
    for (int run = 0; run < 2; run++) {  // the first run pages the weights in
        magma_batch *b = begin(c);
        const int rc = b ? magma_k_matvec(b, t->type, ncols, (uint32_t)nrows, w, at(c->in, 0), at(c->out, 0), c->err,
                                        sizeof c->err)
                         : -1;
        if (!b || finish(c, b, rc, &ms[run]) != 0) {
            fail(c, what);
            return -1;
        }
    }
    if (magma_ref_matvec(t->type, magma_tensor_data(c->m, t), magma_tensor_row_bytes(t), ncols, (uint32_t)nrows, x,
                       c->ref) != 0)
        return ref_refused(c, what);
    report(c, what, magma_rel_err(y, c->ref, nrows), ms[0], ms[1], 0);
    // The verification step multiplies the dense matrices only; the routed experts go through the
    // gathered products.
    if (!magma_is_expert_tensor(c->m, t))
        for (uint32_t n_tok = 2; n_tok <= MAGMA_MVTIME_MAX_TOK; n_tok++) check_matvec_n(c, t, w, n_tok, c->n_kernels == 0);
    if (t->type < 32) c->covered |= 1u << t->type;
    const char *k = magma_k_matvec_kernel(t->type, ncols, (uint32_t)nrows);
    if (k && !kernel_covered(c, t) && c->n_kernels < MAX_KERNELS) c->kernels[c->n_kernels++] = k;
    return 0;
}

#define MAX_LAYER_MATS 32  // room for layer_mats' list, plus a layer's routed experts or the head's

// The matrices one layer multiplies a vector by, outside the routed experts: qwen35moe's and
// qwen4exp's (the merged DeltaNet inputs, the mixers, the indexer and the n-gram block).
static int layer_mats(const magma_layer *L, const magma_tensor **out) {
    const magma_tensor *all[] = {L->wqkv,         L->wqkv_gate,    L->ssm_beta,     L->ssm_alpha,  L->ssm_out,
                               L->wq,           L->wk,           L->wv,           L->wo,         L->router,
                               L->shexp[0],     L->shexp[1],     L->shexp[2],     L->shexp_gate_inp,
                               L->wqkvz,        L->ssm_ba,       L->hc_attn_down, L->hc_attn_up, L->hc_ffn_down,
                               L->hc_ffn_up,    L->idx_q,        L->idx_k,        L->ple_key,    L->ple_value};
    _Static_assert(sizeof all / sizeof all[0] + MAGMA_N_PROJ <= MAX_LAYER_MATS, "layer_mats' list outgrows its buffers");
    int n = 0;
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
        if (all[i]) out[n++] = all[i];
    return n;
}

// The head's matrices the GPU multiplies by: the output and qwen4exp's head mixer.
static int head_mats(const magma_model *m, const magma_tensor **out) {
    const magma_tensor *all[] = {m->output, m->output_hc_down, m->output_hc_up};
    int n = 0;
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
        if (all[i]) out[n++] = all[i];
    return n;
}

// A weight type's bit in a mask: ggml's, all below 31 (magma_weight_type_ok), or EXL3's.
static uint32_t type_bit(uint32_t type) {
    return 1u << (type == MAGMA_T_EXL3 ? 31 : type == MAGMA_T_EXL3_3 ? 28 : type);  // no weight is F64, ggml's 28
}

// Layer 0, then each layer with a projection of routed experts in a type that projection has not
// had in the layers before (Ornith's IQ2_XS down experts after layer 0's IQ3_XXS ones, Qwen4's
// IQ3_S gate and IQ4_XS up and down experts). Returns their count; with new, a bit per projection
// that brings its type first (all of layer 0's).
static int expert_layers(const magma_model *m, uint32_t *out, uint32_t *new, int max) {
    uint32_t seen[MAGMA_N_PROJ] = {0};
    int n = 0;
    for (uint32_t il = 0; il < m->hp.n_layer && n < max; il++) {
        uint32_t fresh = 0;
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const uint32_t bit = type_bit(m->layers[il].exps[p]->type);
            if (!(seen[p] & bit)) fresh |= 1u << p;
            seen[p] |= bit;
        }
        if (fresh) {
            out[n] = il;
            new[n++] = fresh;
        }
    }
    return n;
}

// The MTP layer's matrices outside its layer's own: eh_proj and qwen4exp's head
// mixer.
static int mtp_mats(const magma_model *m, const magma_tensor **out) {
    const magma_tensor *all[] = {m->mtp_eh_proj, m->mtp_hc_head_down, m->mtp_hc_head_up};
    int n = 0;
    for (size_t i = 0; m->has_mtp && i < sizeof all / sizeof all[0]; i++)
        if (all[i]) out[n++] = all[i];
    return n;
}

// Bit per ggml type id of every matrix the forward and the MTP draft multiply on the GPU: the
// layers', their routed experts', the head's and the MTP layer's.
static uint32_t gpu_types(const magma_model *m) {
    uint32_t want = 0;
    const magma_tensor *mats[MAX_LAYER_MATS];
    for (uint32_t il = 0; il < m->hp.n_layer + (uint32_t)m->has_mtp; il++) {
        const magma_layer *L = magma_layer_at(m, il);
        const int n = layer_mats(L, mats);
        for (int i = 0; i < n; i++) want |= 1u << mats[i]->type;
        for (int p = 0; p < MAGMA_N_PROJ; p++) want |= type_bit(L->exps[p]->type);
    }
    int n = head_mats(m, mats);
    for (int i = 0; i < n; i++) want |= 1u << mats[i]->type;
    n = mtp_mats(m, mats);
    for (int i = 0; i < n; i++) want |= 1u << mats[i]->type;
    return want;
}

// The CPU router of layer il on x: the experts and weights the forward would use. 0, or -1 when
// the reference refuses the router.
static int route_cpu(const kc *c, uint32_t il, const float *x, float *logits, uint32_t *sel, double *weight) {
    const magma_hparams *hp = &c->m->hp;
    const magma_tensor *r = magma_layer_at(c->m, il)->router;
    if (magma_ref_matvec(r->type, magma_tensor_data(c->m, r), magma_tensor_row_bytes(r), hp->n_embd, hp->n_expert, x,
                       logits) != 0)
        return -1;
    magma_ref_route(logits, hp->n_expert, hp->n_expert_used, hp->n_expert_norm, sel, weight);
    return 0;
}

// One batch of the gathered product of expert tensor t over a pool of n_slot slots of eb bytes and
// a slot table of n_expert entries, for the ids in c->ids, from c->in (shared) or c->aux to c->out.
// 0, or -1 with c->err set.
static int gather_run(kc *c, const magma_tensor *t, uint32_t n_slot, uint64_t eb, int shared, magma_arg pool,
                      magma_arg table, double *ms) {
    const magma_hparams *hp = &c->m->hp;
    magma_batch *b = begin(c);
    if (!b) return -1;
    const int rc = magma_k_matvec_id(b, t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1], n_slot, eb, hp->n_expert_used,
                                   1, shared, pool, at(shared ? c->in : c->aux, 0), at(c->ids, 0), table,
                                   hp->n_expert, at(c->out, 0), c->err, sizeof c->err);
    return finish(c, b, rc, ms);
}

// Token k's expert ids in a multi-token gathered check: the chosen experts rotated by k; from token 1
// on, slot 1 takes the spare expert (mapped to pool slot 0 for these checks) and slot 2 one with no
// slot, so the tokens share some experts at other slots, token 0 and the later tokens each have
// some of their own, and the missing one's zeros come from several tokens.
static int32_t gather_id(const uint32_t *sel, uint32_t nu, uint32_t k, uint32_t s, uint32_t spare, uint32_t missing) {
    if (k > 0 && s == 1) return (int32_t)spare;
    if (k > 0 && s == 2 && nu > 2) return (int32_t)missing;
    return (int32_t)sel[(s + k) % nu];
}

// The gathered product for n_tok tokens at once against each token's own 1-token launch,
// over the pool and table check_gather built: token k takes gather_id's experts and inputs of
// its own, and every token's results must match bit for bit. With control, token 1's joint results
// are also compared with token 0's alone, which must differ.
static void check_gather_n(kc *c, const magma_tensor *t, uint32_t n_slot, uint64_t eb, int shared, magma_arg pool,
                           magma_arg table, const uint32_t *sel, uint32_t spare, uint32_t missing, uint32_t n_tok,
                           int control) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t nu = hp->n_expert_used, ncols = (uint32_t)t->ne[0], nrows = (uint32_t)t->ne[1];
    const uint64_t n_x = (uint64_t)(shared ? 1 : nu) * ncols;  // input floats per token
    const uint64_t n_y = (uint64_t)nu * nrows;                  // result floats per token
    const uint64_t joint = n_tok * n_y;
    char what[128];
    snprintf(what, sizeof what, "gather x%u %-7s %.*s", n_tok, magma_type_name(t->type), (int)t->name.len,
             t->name.ptr);
    // The joint launch reads the tokens' ids back to back; each lone launch reads a copy of its
    // token's at an aligned offset after them, as a row of n_expert_used ids is not a multiple of
    // 16 bytes at every count (--experts 6: 24 bytes).
    const uint64_t lone_stride = ((uint64_t)nu + 3) & ~(uint64_t)3, lone0 = n_tok * lone_stride;
    if (n_tok * n_x > BX_LEN || 2 * joint > BY_LEN || lone0 + n_tok * lone_stride > BATCH_IDS) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return;
    }
    fill(magma_buf_ptr(c->bx), n_tok * n_x, 1.0f);
    int32_t *ids = magma_buf_ptr(c->bids);
    for (uint32_t k = 0; k < n_tok; k++)
        for (uint32_t s = 0; s < nu; s++)
            ids[k * nu + s] = ids[lone0 + k * lone_stride + s] = gather_id(sel, nu, k, s, spare, missing);
    magma_batch *b = begin(c);
    int rc = b ? 0 : -1;
    for (uint32_t k = 0; rc == 0 && k < n_tok; k++)
        rc = magma_k_matvec_id(b, t->type, ncols, nrows, n_slot, eb, nu, 1, shared, pool,
                             at(c->bx, k * n_x * sizeof(float)),
                             at(c->bids, (lone0 + k * lone_stride) * sizeof(int32_t)), table, hp->n_expert,
                             at(c->by, k * n_y * sizeof(float)), c->err, sizeof c->err);
    if (rc == 0)
        rc = magma_k_matvec_id(b, t->type, ncols, nrows, n_slot, eb, nu, n_tok, shared, pool, at(c->bx, 0),
                             at(c->bids, 0), table, hp->n_expert, at(c->by, joint * sizeof(float)), c->err,
                             sizeof c->err);
    double ms;
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        return;
    }
    const float *y = magma_buf_ptr(c->by);
    report_exact(c, what, count_diff(y, y + joint, joint), joint, 0);
    if (control && n_tok > 1) {
        snprintf(what, sizeof what, "control: gather x%u token 1 against token 0 alone", n_tok);
        report_exact(c, what, count_diff(y, y + joint + n_y, n_y), n_y, 1);
    }
}

// A gate and an up of two types with their SwiGLU in one launch against
// the two single launches through magma_k_swiglu, bit for bit, on check_gather_pair's pools and ids;
// its control, against the gate alone.
static void check_gather_mixed(kc *c, uint32_t il, const uint32_t *sel, uint32_t spare, uint32_t missing,
                               magma_arg table, int control) {
    const magma_hparams *hp = &c->m->hp;
    const magma_layer *L = magma_layer_at(c->m, il);
    const magma_tensor *g = L->exps[MAGMA_PROJ_GATE], *u = L->exps[MAGMA_PROJ_UP];
    const uint32_t nu = hp->n_expert_used, n_slot = nu + 1, ncols = (uint32_t)g->ne[0], nrows = (uint32_t)g->ne[1];
    const uint64_t eg = L->expert_bytes[MAGMA_PROJ_GATE], eu = L->expert_bytes[MAGMA_PROJ_UP];
    char what[128];
    magma_buf *pg = magma_buf_new(c->gpu, n_slot * eg), *pu = magma_buf_new(c->gpu, n_slot * eu);
    if (!pg || !pu) {
        snprintf(c->err, sizeof c->err, "out of memory");
        snprintf(what, sizeof what, "gather swiglu mixed blk.%u", il);
        fail(c, what);
        goto done;
    }
    for (int k = 0; k < 2; k++) {
        const magma_tensor *t = k ? u : g;
        const uint64_t eb = k ? eu : eg;
        const uint8_t *data = magma_tensor_data(c->m, t);
        uint8_t *slots = magma_buf_ptr(k ? pu : pg);
        memcpy(slots, data + spare * eb, eb);
        for (uint32_t s = 0; s < nu; s++) memcpy(slots + (nu - s) * eb, data + sel[s] * eb, eb);
    }
    for (uint32_t n_tok = 1; n_tok <= MAGMA_MVTIME_MAX_TOK; n_tok++) {
        const uint64_t n_y = (uint64_t)n_tok * nu * nrows;
        snprintf(what, sizeof what, "gather swiglu x%u %s and %s blk.%u gate and up", n_tok, magma_type_name(g->type),
                 magma_type_name(u->type), il);
        if ((uint64_t)n_tok * ncols > BX_LEN || 4 * n_y > BY_LEN || (uint64_t)n_tok * nu > BATCH_IDS) {
            snprintf(c->err, sizeof c->err, "larger than the check's buffers");
            fail(c, what);
            continue;
        }
        fill(magma_buf_ptr(c->bx), (size_t)n_tok * ncols, 1.0f);
        int32_t *ids = magma_buf_ptr(c->bids);
        for (uint32_t k = 0; k < n_tok; k++)
            for (uint32_t s = 0; s < nu; s++) ids[k * nu + s] = gather_id(sel, nu, k, s, spare, missing);
        // the single launches into by's third and fourth quarters, then SwiGLU into the first and
        // the fused kernel into the second
        magma_batch *b = begin(c);
        int rc = b ? 0 : -1;
        if (rc == 0)
            rc = magma_k_matvec_id(b, g->type, ncols, nrows, n_slot, eg, nu, n_tok, 1, at(pg, 0), at(c->bx, 0),
                                 at(c->bids, 0), table, hp->n_expert, at(c->by, 2 * n_y * sizeof(float)), c->err,
                                 sizeof c->err) ||
                 magma_k_matvec_id(b, u->type, ncols, nrows, n_slot, eu, nu, n_tok, 1, at(pu, 0), at(c->bx, 0),
                                 at(c->bids, 0), table, hp->n_expert, at(c->by, 3 * n_y * sizeof(float)), c->err,
                                 sizeof c->err);
        double ms;
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, what);
            continue;
        }
        b = begin(c);
        rc = b ? 0 : -1;
        if (rc == 0)
            rc = magma_k_swiglu(b, (uint32_t)n_y, at(c->by, 2 * n_y * sizeof(float)), at(c->by, 3 * n_y * sizeof(float)),
                              at(c->by, 0), c->err, sizeof c->err) ||
                 magma_k_matvec_id_swiglu(b, g->type, u->type, ncols, nrows, n_slot, eg, eu, nu, n_tok, at(pg, 0),
                                        at(pu, 0), at(c->bx, 0), at(c->bids, 0), table, hp->n_expert,
                                        at(c->by, n_y * sizeof(float)), c->err, sizeof c->err);
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, what);
            continue;
        }
        const float *y = magma_buf_ptr(c->by);
        report_exact(c, what, count_diff(y, y + n_y, n_y), n_y, 0);
        if (control && n_tok == 1) {
            snprintf(what, sizeof what, "control: gather swiglu mixed blk.%u against the gate alone", il);
            report_exact(c, what, count_diff(y + n_y, y + 2 * n_y, n_y), n_y, 1);
        }
    }
done:
    magma_buf_free(pg);
    magma_buf_free(pu);
}

// Gate and up of layer il in one launch against their single launches, for 1 to
// MAGMA_MVTIME_MAX_TOK tokens, bit for bit, on pools laid out as check_gather's (slot sel[s] at
// nu - s, the spare expert in slot 0) and token k's experts gather_id's. With control, the pair's
// up results are also compared with the gate's alone, which must differ.
// Where the type has it, the fused gate, up and SwiGLU kernel against
// the pair's results through magma_k_swiglu, bit for bit; its control, against the pair's gate.
static void check_gather_pair(kc *c, uint32_t il, const uint32_t *sel, uint32_t spare, uint32_t missing,
                              magma_arg table, int control) {
    const magma_hparams *hp = &c->m->hp;
    const magma_layer *L = magma_layer_at(c->m, il);
    const magma_tensor *g = L->exps[MAGMA_PROJ_GATE], *u = L->exps[MAGMA_PROJ_UP];
    const uint32_t nu = hp->n_expert_used, n_slot = nu + 1, ncols = (uint32_t)g->ne[0], nrows = (uint32_t)g->ne[1];
    const uint64_t eb = L->expert_bytes[MAGMA_PROJ_GATE];
    char what[128];
    snprintf(what, sizeof what, "gather pair %-7s blk.%u gate and up", magma_type_name(g->type), il);
    if (u->type != g->type || u->ne[0] != g->ne[0] || u->ne[1] != g->ne[1] || L->expert_bytes[MAGMA_PROJ_UP] != eb) {
        if (u->ne[0] == g->ne[0] && u->ne[1] == g->ne[1] &&
            magma_k_matvec_id_swiglu_has(g->type, u->type, ncols, nrows)) {
            check_gather_mixed(c, il, sel, spare, missing, table, control);
            return;
        }
        printf("skip %-58s gate and up differ in type or shape\n", what);
        return;
    }
    magma_buf *pg = magma_buf_new(c->gpu, n_slot * eb), *pu = magma_buf_new(c->gpu, n_slot * eb);
    if (!pg || !pu) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        goto done;
    }
    for (int k = 0; k < 2; k++) {
        const magma_tensor *t = k ? u : g;
        const uint8_t *data = magma_tensor_data(c->m, t);
        uint8_t *slots = magma_buf_ptr(k ? pu : pg);
        memcpy(slots, data + spare * eb, eb);
        for (uint32_t s = 0; s < nu; s++) memcpy(slots + (nu - s) * eb, data + sel[s] * eb, eb);
    }
    for (uint32_t n_tok = 1; n_tok <= MAGMA_MVTIME_MAX_TOK; n_tok++) {
        const uint64_t n_y = (uint64_t)n_tok * nu * nrows;  // results per product
        snprintf(what, sizeof what, "gather pair x%u %-7s blk.%u gate and up", n_tok, magma_type_name(g->type), il);
        if ((uint64_t)n_tok * ncols > BX_LEN || 4 * n_y > BY_LEN || (uint64_t)n_tok * nu > BATCH_IDS) {
            snprintf(c->err, sizeof c->err, "larger than the check's buffers");
            fail(c, what);
            continue;
        }
        fill(magma_buf_ptr(c->bx), (size_t)n_tok * ncols, 1.0f);
        int32_t *ids = magma_buf_ptr(c->bids);
        for (uint32_t k = 0; k < n_tok; k++)
            for (uint32_t s = 0; s < nu; s++) ids[k * nu + s] = gather_id(sel, nu, k, s, spare, missing);
        magma_batch *b = begin(c);
        int rc = b ? 0 : -1;
        if (rc == 0)
            rc = magma_k_matvec_id(b, g->type, ncols, nrows, n_slot, eb, nu, n_tok, 1, at(pg, 0), at(c->bx, 0),
                                 at(c->bids, 0), table, hp->n_expert, at(c->by, 0), c->err, sizeof c->err) ||
                 magma_k_matvec_id(b, u->type, ncols, nrows, n_slot, eb, nu, n_tok, 1, at(pu, 0), at(c->bx, 0),
                                 at(c->bids, 0), table, hp->n_expert, at(c->by, n_y * sizeof(float)), c->err,
                                 sizeof c->err) ||
                 magma_k_matvec_id_pair(b, g->type, ncols, nrows, n_slot, eb, nu, n_tok, at(pg, 0), at(pu, 0),
                                      at(c->bx, 0), at(c->bids, 0), table, hp->n_expert,
                                      at(c->by, 2 * n_y * sizeof(float)), at(c->by, 3 * n_y * sizeof(float)), c->err,
                                      sizeof c->err);
        double ms;
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, what);
            continue;
        }
        const float *y = magma_buf_ptr(c->by);
        report_exact(c, what, count_diff(y, y + 2 * n_y, 2 * n_y), 2 * n_y, 0);
        if (control && n_tok == 1) {
            snprintf(what, sizeof what, "control: gather pair blk.%u up against the gate alone", il);
            report_exact(c, what, count_diff(y, y + 3 * n_y, n_y), n_y, 1);
        }
        // The fused kernel against the pair's results through swiglu.
        if (!magma_k_matvec_id_swiglu_has(g->type, u->type, ncols, nrows)) continue;
        snprintf(what, sizeof what, "gather swiglu x%u %-7s blk.%u gate and up", n_tok, magma_type_name(g->type), il);
        b = begin(c);
        rc = b ? 0 : -1;
        if (rc == 0)
            rc = magma_k_swiglu(b, (uint32_t)n_y, at(c->by, 2 * n_y * sizeof(float)), at(c->by, 3 * n_y * sizeof(float)),
                              at(c->by, 0), c->err, sizeof c->err) ||
                 magma_k_matvec_id_swiglu(b, g->type, u->type, ncols, nrows, n_slot, eb, eb, nu, n_tok, at(pg, 0),
                                        at(pu, 0), at(c->bx, 0), at(c->bids, 0), table, hp->n_expert,
                                        at(c->by, n_y * sizeof(float)), c->err, sizeof c->err);
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, what);
            continue;
        }
        report_exact(c, what, count_diff(y, y + n_y, n_y), n_y, 0);
        if (control && n_tok == 1) {
            snprintf(what, sizeof what, "control: gather swiglu blk.%u against the pair's gate alone", il);
            report_exact(c, what, count_diff(y + n_y, y + 2 * n_y, n_y), n_y, 1);
        }
    }
done:
    magma_buf_free(pg);
    magma_buf_free(pu);
}

// The gathered products of layer il for the experts its router picks on a random input: gate and
// up on the shared input, down on one input per slot. As in the expert cache, they read a pool
// through a slot table: the chosen experts sit in reverse order in slots 1 to n_expert_used, slot 0
// holds an expert not chosen and every other id maps to -1. A control recomputes the gate with
// every expert id shifted by one; it must not match. Then the gate runs again with the last chosen
// expert's entry at -1, as for an expert not cached: its rows must be zeros, the others unchanged.
static void check_gather(kc *c, uint32_t il) {
    const magma_hparams *hp = &c->m->hp;
    const magma_layer *L = magma_layer_at(c->m, il);
    const uint32_t ne = hp->n_expert, nu = hp->n_expert_used, n_slot = nu + 1;
    float *x = magma_buf_ptr(c->in), *xs = magma_buf_ptr(c->aux), *y = magma_buf_ptr(c->out);
    int32_t *ids = magma_buf_ptr(c->ids);
    float logits[MAGMA_ROUTE_MAX_EXPERTS];
    uint32_t sel[MAGMA_ROUTE_MAX_EXPERTS];
    double weight[MAGMA_ROUTE_MAX_EXPERTS];
    char what[128];
    fill(x, hp->n_embd, 1.0f);
    if (route_cpu(c, il, x, logits, sel, weight) != 0) {
        snprintf(what, sizeof what, "gather blk.%u router", il);
        ref_refused(c, what);
        return;
    }
    uint64_t eb_max = 0;
    for (int p = 0; p < MAGMA_N_PROJ; p++) eb_max = L->expert_bytes[p] > eb_max ? L->expert_bytes[p] : eb_max;
    magma_buf *pool = magma_buf_new(c->gpu, n_slot * eb_max), *table = magma_buf_new(c->gpu, ne * sizeof(int32_t));
    if (!pool || !table) {
        snprintf(c->err, sizeof c->err, "out of memory");
        snprintf(what, sizeof what, "gather blk.%u pool", il);
        fail(c, what);
        goto done;
    }
    int32_t *slot = magma_buf_ptr(table);
    uint32_t spare = 0;  // the lowest expert id not chosen
    for (uint32_t e = 0; e < ne; e++) slot[e] = -1;
    for (uint32_t s = 0; s < nu; s++) {
        ids[s] = (int32_t)sel[s];
        slot[sel[s]] = (int32_t)(nu - s);
    }
    if (nu >= ne) {
        snprintf(c->err, sizeof c->err, "%u experts per token of %u leave none unchosen", nu, ne);
        snprintf(what, sizeof what, "gather blk.%u pool", il);
        fail(c, what);
        goto done;
    }
    while (slot[spare] != -1) spare++;
    uint32_t missing = spare + 1;  // an expert with no slot, for the multi-token checks
    while (missing < ne && slot[missing] != -1) missing++;
    if (missing >= ne) {
        snprintf(c->err, sizeof c->err, "%u experts per token of %u leave no second one unchosen", nu, ne);
        snprintf(what, sizeof what, "gather blk.%u pool", il);
        fail(c, what);
        goto done;
    }
    for (int proj = 0; proj < MAGMA_N_PROJ; proj++) {
        const magma_tensor *t = L->exps[proj];
        const int shared = proj != MAGMA_PROJ_DOWN;
        const uint32_t ncols = (uint32_t)t->ne[0], nrows = (uint32_t)t->ne[1];
        const uint64_t eb = L->expert_bytes[proj];
        const uint8_t *data = magma_tensor_data(c->m, t);
        snprintf(what, sizeof what, "gather %-7s %.*s %u of %u", magma_type_name(t->type), (int)t->name.len,
                 t->name.ptr, nu, ne);
        if (t->ne[2] != ne || (uint64_t)(shared ? 1 : nu) * ncols > IN_LEN || (uint64_t)nu * nrows > OUT_LEN) {
            snprintf(c->err, sizeof c->err, "shape outside the check's buffers");
            fail(c, what);
            continue;
        }
        uint8_t *slots = magma_buf_ptr(pool);
        memcpy(slots, data + spare * eb, eb);
        for (uint32_t s = 0; s < nu; s++) memcpy(slots + (nu - s) * eb, data + sel[s] * eb, eb);
        if (!shared) fill(xs, (size_t)nu * ncols, 1.0f);
        double ms[2];
        int run = 0;
        for (; run < 2; run++)  // the second run times a warm GPU
            if (gather_run(c, t, n_slot, eb, shared, at(pool, 0), at(table, 0), &ms[run]) != 0) break;
        if (run < 2) {
            fail(c, what);
            continue;
        }
        int refused = 0;
        for (uint32_t s = 0; s < nu; s++)
            refused |= magma_ref_matvec(t->type, data + sel[s] * eb, magma_tensor_row_bytes(t), ncols, nrows,
                                      shared ? x : xs + (size_t)s * ncols, c->ref + (size_t)s * nrows);
        if (refused) {
            ref_refused(c, what);
            continue;
        }
        report(c, what, magma_rel_err(y, c->ref, (size_t)nu * nrows), ms[0], ms[1], 0);
        slot[spare] = 0;  // the multi-token checks read the spare expert through the table
        for (uint32_t n = 2; n <= MAGMA_MVTIME_MAX_TOK; n++)
            check_gather_n(c, t, n_slot, eb, shared, at(pool, 0), at(table, 0), sel, spare, missing, n, n == 2);
        slot[spare] = -1;
        if (proj != MAGMA_PROJ_GATE) continue;
        // The uncached run first, while c->ref holds the chosen experts' rows.
        slot[sel[nu - 1]] = -1;
        const int rc = gather_run(c, t, n_slot, eb, shared, at(pool, 0), at(table, 0), &ms[0]);
        slot[sel[nu - 1]] = 1;
        snprintf(what, sizeof what, "gather blk.%u gate, the last expert's slot -1: zeros", il);
        if (rc != 0) {
            fail(c, what);
        } else {
            memset(c->ref + (size_t)(nu - 1) * nrows, 0, nrows * sizeof(float));
            report(c, what, magma_rel_err(y, c->ref, (size_t)nu * nrows), -1, -1, 0);
        }
        // y holds the uncached run's rows: run the full gate again for the control.
        if (gather_run(c, t, n_slot, eb, shared, at(pool, 0), at(table, 0), &ms[0]) != 0) {
            snprintf(what, sizeof what, "control: blk.%u gate against expert ids + 1", il);
            fail(c, what);
            continue;
        }
        for (uint32_t s = 0; s < nu; s++)  // same type and shape as above, so not refused
            refused |= magma_ref_matvec(t->type, data + (sel[s] + 1) % ne * eb, magma_tensor_row_bytes(t), ncols, nrows, x,
                                      c->ref + (size_t)s * nrows);
        snprintf(what, sizeof what, "control: blk.%u gate against expert ids + 1", il);
        report(c, what, magma_rel_err(y, c->ref, (size_t)nu * nrows), -1, -1, 1);
    }
    slot[spare] = 0;
    check_gather_pair(c, il, sel, spare, missing, at(table, 0), 1);
    slot[spare] = -1;
done:
    magma_buf_free(pool);
    magma_buf_free(table);
}

static float to_half(float v) { return (float)(_Float16)v; }

// The 8-bit KV cache's q8_0 block of MAGMA_Q8_BLOCK values as the kv_to_q8_0 kernel writes it: the
// step max|x| / 127 as a half (at most 65504), then each value's round(x / step) within -127 to
// 127; with cut, cut toward zero instead, a control's defect. The block's bytes into blk and,
// with deq, the halves the attention kernel decodes from it.
static void q8_block(const float *x, int cut, uint8_t *blk, float *deq) {
    float amax = 0.0f;
    for (int j = 0; j < MAGMA_Q8_BLOCK; j++) amax = fmaxf(amax, fabsf(x[j]));
    const float d0 = amax / 127.0f;
    const _Float16 d = (_Float16)(d0 < 65504.0f ? d0 : 65504.0f);
    const float id = d > 0 ? 1.0f / (float)d : 0.0f;
    memcpy(blk, &d, sizeof d);
    for (int j = 0; j < MAGMA_Q8_BLOCK; j++) {
        float v = cut ? truncf(x[j] * id) : roundf(x[j] * id);
        v = v < -127.0f ? -127.0f : v > 127.0f ? 127.0f : v;
        const int8_t cell = (int8_t)v;
        memcpy(blk + sizeof d + j, &cell, 1);
        if (deq) deq[j] = to_half((float)d * (float)cell);
    }
}

// kv_to_q8_0_v4's value block (a quality screen): q4_0's 16 levels in a q8_0 block, the step
// max / -8 as a half (max the first value of largest magnitude, the step within the half's range),
// each byte min(15, (int) (x / step + 8.5)) - 8 with one rounding; with cut, the levels 1 to 16
// instead, a control's defect. The block's bytes into blk.
static void q8_v4_block(const float *x, int cut, uint8_t *blk) {
    float mx = 0.0f;
    for (int j = 0; j < MAGMA_Q8_BLOCK; j++)
        if (fabsf(x[j]) > fabsf(mx)) mx = x[j];
    const float d0 = mx / -8.0f;
    const _Float16 d = (_Float16)(d0 < -65504.0f ? -65504.0f : d0 > 65504.0f ? 65504.0f : d0);
    const float id = d != 0 ? 1.0f / (float)d : 0.0f;
    memcpy(blk, &d, sizeof d);
    for (int j = 0; j < MAGMA_Q8_BLOCK; j++) {
        int n = (int)fmaf(x[j], id, 8.5f) + (cut ? 1 : 0);
        n = n < 0 ? 0 : n > 15 + cut ? 15 + cut : n;
        const int8_t cell = (int8_t)(n - 8);
        memcpy(blk + sizeof d + j, &cell, 1);
    }
}

static double dot_d(const float *a, const float *b, uint32_t n) {
    double s = 0;
    for (uint32_t k = 0; k < n; k++) s += (double)a[k] * b[k];
    return s;
}

// Marks a batch result of n floats unwritten (NaN, so that a value the kernel skips fails) and
// puts the canary after it.
static void batch_prime(float *y, size_t n) {
    memset(y, 0xff, n * sizeof(float));
    for (int i = 0; i < CANARY; i++) y[n + i] = CANARY_VALUE;
}

// Compares a batch result of n floats with c->bref, failing too when the canary after it moved.
static void batch_report(kc *c, const char *what, const float *y, size_t n, double ms) {
    for (int i = 0; i < CANARY; i++)
        if (y[n + i] != CANARY_VALUE) {
            snprintf(c->err, sizeof c->err, "wrote past its result (float %d after it)", i);
            fail(c, what);
            return;
        }
    report(c, what, magma_rel_err(y, c->bref, n), ms, -1, 0);
}

// Whether t is a hyper-connection mixer's down product, whose partial sums the bottleneck adds
// (hc_mix): a layer's two, the head's and the MTP layer's.
static int is_hc_down(const magma_tensor *t) {
    static const char *const downs[] = {"hc_attn_down_inject", "hc_ffn_down_inject", "output_hc_down", "hc_head_down"};
    for (size_t i = 0; i < sizeof downs / sizeof downs[0]; i++)
        if (memmem(t->name.ptr, t->name.len, downs[i], strlen(downs[i]))) return 1;
    return 0;
}

// Of the matrices the forward multiplies by (outside the routed experts, plus the head's) and the
// routed experts of the expert layers xl, the one of `type` with the most rows, so that whole 64-row
// tiles exist where the type has them, or with by_cols the most values per row (the register tile's
// widest split of a row), of those the forward splits along K with by_cols 2 (hyper-connection down
// products the register tile splits). NULL when none.
static const magma_tensor *widest_of_type(const kc *c, uint32_t type, const uint32_t *xl, int n_xl, int by_cols) {
    const magma_model *m = c->m;
    const magma_tensor *best = NULL;
    uint64_t best_rows = 0;
    for (uint32_t il = 0; il <= m->hp.n_layer + 1; il++) {  // the layers, the head, the MTP layer
        const magma_tensor *mats[MAX_LAYER_MATS];
        int n = 0;
        if (il == m->hp.n_layer + 1) {
            if (m->has_mtp) {
                n = layer_mats(&m->mtp, mats);
                n += mtp_mats(m, mats + n);
            }
        } else if (il == m->hp.n_layer) {
            n = head_mats(m, mats);
        } else {
            n = layer_mats(&m->layers[il], mats);
            for (int k = 0; k < n_xl; k++)
                if (xl[k] == il)
                    for (int p = 0; p < MAGMA_N_PROJ; p++) mats[n++] = m->layers[il].exps[p];
        }
        for (int i = 0; i < n; i++) {
            const uint64_t all = mats[i]->ne[1] * mats[i]->ne[2] * mats[i]->ne[3];
            const uint64_t rows = by_cols ? mats[i]->ne[0] : all;
            if (by_cols == 2 && (!is_hc_down(mats[i]) || all > UINT32_MAX ||
                                 magma_k_matmul_rt_parts(type, (uint32_t)rows, (uint32_t)all) < 2))
                continue;
            if (mats[i]->type == type && rows > best_rows) {
                best = mats[i];
                best_rows = rows;
            }
        }
    }
    return best;
}

// The batched kernels stage both operands as half, except bf16's, which stages them as bfloat
// (mul_mm.metal's instantiations): its weights exactly, its inputs rounded to nearest even.
static float staged(uint32_t type, float v, int weight) {
    if (type != MAGMA_T_BF16) return to_half(v);
    return weight ? v : magma_bf16_round(v);
}

// The batched product y[t] = W x[t] for n_tok vectors x uniform in [-1, 1) over the first nrows rows
// of t (fewer when t has fewer), against the CPU product of the same values rounded as the kernel
// stages them (staged), summed in double. The error against the product of the unrounded values
// follows on an info line, for the record: the cost of the f16 rounding. With control, the
// reference value at the last tile's corner moves by 2e-3 RMS; the comparison must fail.
static void check_matmul(kc *c, const magma_tensor *t, uint32_t n_tok, uint32_t nrows, int control) {
    char what[128];
    const uint32_t ncols = (uint32_t)t->ne[0];
    const uint64_t avail = t->ne[1] * t->ne[2] * t->ne[3];
    if (nrows > avail) nrows = (uint32_t)avail;
    const size_t n_out = (size_t)n_tok * nrows, n_w = (size_t)nrows * ncols, n_x = (size_t)n_tok * ncols;
    snprintf(what, sizeof what, "matmul %-7s %.*s %ux%u by %u", magma_type_name(t->type), (int)t->name.len,
             t->name.ptr, nrows, ncols, n_tok);
    if (n_x > BX_LEN || n_out + CANARY > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return;
    }
    magma_arg w;
    if (tensor_arg(c, t, &w) != 0) {
        fail(c, what);
        return;
    }
    float *wf = malloc(n_w * sizeof(float)), *wh = malloc(n_w * sizeof(float));
    float *xh = malloc(n_x * sizeof(float)), *ref32 = malloc(n_out * sizeof(float));
    float *x = magma_buf_ptr(c->bx), *y = magma_buf_ptr(c->by);
    if (!wf || !wh || !xh || !ref32) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        goto out;
    }
    if (magma_dequant(t->type, magma_tensor_data(c->m, t), wf, n_w) != 0) {
        ref_refused(c, what);
        goto out;
    }
    fill(x, n_x, 1.0f);
    for (size_t i = 0; i < n_w; i++) wh[i] = staged(t->type, wf[i], 1);
    for (size_t i = 0; i < n_x; i++) xh[i] = staged(t->type, x[i], 0);
    batch_prime(y, n_out);
    double ms;
    magma_batch *b = begin(c);
    const int rc = b ? magma_k_matmul(b, t->type, ncols, nrows, n_tok, w, at(c->bx, 0), at(c->by, 0), c->err,
                                    sizeof c->err)
                     : -1;
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        goto out;
    }
    for (uint32_t tk = 0; tk < n_tok; tk++)
        for (uint32_t r = 0; r < nrows; r++) {
            const size_t o = (size_t)tk * nrows + r;
            c->bref[o] = (float)dot_d(wh + (size_t)r * ncols, xh + (size_t)tk * ncols, ncols);
            ref32[o] = (float)dot_d(wf + (size_t)r * ncols, x + (size_t)tk * ncols, ncols);
        }
    batch_report(c, what, y, n_out, ms);
    printf("%-4s %-58s rel %.1e\n", "info", "  against the f32 product of the unrounded values",
           magma_rel_err(y, ref32, n_out));
    if (control) {
        c->bref[n_out - 1] += (float)(2 * TOL * rms(c->bref, n_out));
        report(c, "control: matmul, the last value off by 2e-3 RMS", magma_rel_err(y, c->bref, n_out), -1, -1, 1);
    }
out:
    free(ref32);
    free(xh);
    free(wh);
    free(wf);
}

// The 8-vector tile against the 32-vector one: n_tok vectors uniform in
// [-1, 1) through magma_k_matmul and magma_k_matmul8 over the first nrows rows of t (fewer when t has
// fewer), which must match bit for bit. The two results start unwritten with different bits and
// each has the canary after it, so a value either kernel skips or writes past fails. With control,
// token 1's results from the 8-vector tile are also compared with token 0's, which must differ.
static void check_matmul8(kc *c, const magma_tensor *t, uint32_t n_tok, uint32_t nrows, int control) {
    char what[128];
    const uint32_t ncols = (uint32_t)t->ne[0];
    const uint64_t avail = t->ne[1] * t->ne[2] * t->ne[3];
    if (nrows > avail) nrows = (uint32_t)avail;
    const size_t out = (size_t)n_tok * nrows, second = (out + CANARY + 3) & ~(size_t)3;
    snprintf(what, sizeof what, "matmul8 %-7s %.*s %ux%u by %u", magma_type_name(t->type), (int)t->name.len,
             t->name.ptr, nrows, ncols, n_tok);
    if ((size_t)n_tok * ncols > BX_LEN || second + out + CANARY > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return;
    }
    magma_arg w;
    if (tensor_arg(c, t, &w) != 0) {
        fail(c, what);
        return;
    }
    float *y = magma_buf_ptr(c->by);
    fill(magma_buf_ptr(c->bx), (size_t)n_tok * ncols, 1.0f);
    batch_prime(y, out);
    batch_prime(y + second, out);
    memset(y + second, 0x7f, out * sizeof(float));  // finite, unlike the first result's NaN
    double ms;
    magma_batch *b = begin(c);
    int rc = b ? magma_k_matmul(b, t->type, ncols, nrows, n_tok, w, at(c->bx, 0), at(c->by, 0), c->err, sizeof c->err)
               : -1;
    if (rc == 0)
        rc = magma_k_matmul8(b, t->type, ncols, nrows, n_tok, w, at(c->bx, 0), at(c->by, second * sizeof(float)),
                             c->err, sizeof c->err);
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        return;
    }
    for (int i = 0; i < CANARY; i++)
        if (y[out + i] != CANARY_VALUE || y[second + out + i] != CANARY_VALUE) {
            snprintf(c->err, sizeof c->err, "wrote past its result (float %d after it)", i);
            fail(c, what);
            return;
        }
    report_exact(c, what, count_diff(y, y + second, out), out, 0);
    if (control && n_tok > 1)
        report_exact(c, "control: matmul8 token 1 against matmul token 0", count_diff(y, y + second + nrows, nrows),
                     nrows, 1);
}

// The 64-vector tile against the 32-vector one: n_tok vectors uniform in [-1, 1)
// through magma_k_matmul and magma_k_matmul32 over the first nrows rows of t (fewer when t has
// fewer), which must match bit for bit. The two results start unwritten with different bits and
// each has the canary after it, so a value either kernel skips or writes past fails. With control,
// vector 33's results from the 64-vector tile (the tile's second half) are also compared with
// vector 1's, which must differ.
static void check_matmul64(kc *c, const magma_tensor *t, uint32_t n_tok, uint32_t nrows, int control) {
    char what[128];
    const uint32_t ncols = (uint32_t)t->ne[0];
    const uint64_t avail = t->ne[1] * t->ne[2] * t->ne[3];
    if (nrows > avail) nrows = (uint32_t)avail;
    const size_t out = (size_t)n_tok * nrows, second = (out + CANARY + 3) & ~(size_t)3;
    snprintf(what, sizeof what, "matmul64 %-7s %.*s %ux%u by %u", magma_type_name(t->type), (int)t->name.len,
             t->name.ptr, nrows, ncols, n_tok);
    if ((size_t)n_tok * ncols > BX_LEN || second + out + CANARY > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return;
    }
    magma_arg w;
    if (tensor_arg(c, t, &w) != 0) {
        fail(c, what);
        return;
    }
    float *y = magma_buf_ptr(c->by);
    fill(magma_buf_ptr(c->bx), (size_t)n_tok * ncols, 1.0f);
    batch_prime(y, out);
    batch_prime(y + second, out);
    memset(y + second, 0x7f, out * sizeof(float));  // finite, unlike the first result's NaN
    double ms;
    magma_batch *b = begin(c);
    int rc = b ? magma_k_matmul32(b, t->type, ncols, nrows, n_tok, w, at(c->bx, 0), at(c->by, 0), c->err,
                                  sizeof c->err)
               : -1;
    if (rc == 0)
        rc = magma_k_matmul(b, t->type, ncols, nrows, n_tok, w, at(c->bx, 0), at(c->by, second * sizeof(float)),
                            c->err, sizeof c->err);
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        return;
    }
    for (int i = 0; i < CANARY; i++)
        if (y[out + i] != CANARY_VALUE || y[second + out + i] != CANARY_VALUE) {
            snprintf(c->err, sizeof c->err, "wrote past its result (float %d after it)", i);
            fail(c, what);
            return;
        }
    report_exact(c, what, count_diff(y, y + second, out), out, 0);
    if (control && n_tok > 33)
        report_exact(c, "control: matmul64 vector 33 against matmul vector 1",
                     count_diff(y + nrows, y + second + 33 * (size_t)nrows, nrows), nrows, 1);
}

// The products over halves (magma_k_matmul_group): two slices of t that share their vectors, rows 0 to
// rows[0] - 1 and then rows[1] of them, against the 32-vector tile's, bit for bit. Enough vectors for the
// halves: the matrix's, which the spare room must show written, and with MAGMA_K_MM_HALF_ROWS rows the
// vectors'. The room is the products' own to the byte, with a canary after it; with room for the first
// slice's matrix alone the second goes through magma_k_matmul. With control, vector 33's results are
// also compared with vector 1's, which must differ.
static void check_matmul_halves(kc *c, const magma_tensor *t, uint32_t n_tok, uint32_t rows0, uint32_t rows1, int full,
                                int control) {
    char what[128];
    const uint32_t ncols = (uint32_t)t->ne[0], rows[2] = {rows0, rows1};
    const uint64_t avail = t->ne[1] * t->ne[2] * t->ne[3], row = magma_tensor_row_bytes(t);
    const size_t out = (size_t)n_tok * (rows0 + rows1), second = (out + CANARY + 3) & ~(size_t)3,
                 in = (size_t)n_tok * ncols;
    snprintf(what, sizeof what, "matmul over halves %-5s %ux%u by %u%s", magma_type_name(t->type), rows0 + rows1, ncols,
             n_tok, full ? "" : ", room for one");
    if (rows0 + rows1 > avail || in > BX_LEN || second + out + CANARY > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the matrix or the check's buffers");
        fail(c, what);
        return;
    }
    const int halve_x = full && rows0 >= MAGMA_K_MM_HALF_ROWS;
    const uint64_t w0 = align256((uint64_t)rows0 * ncols * 2), x0 = halve_x ? align256(in * 2) : 0,
                   room = full ? w0 + x0 + align256((uint64_t)rows1 * ncols * 2) : w0;
    magma_arg w;
    magma_buf *spare = magma_buf_new(c->gpu, room + CANARY * sizeof(float));
    if (!spare || tensor_arg(c, t, &w) != 0) {
        if (!spare) snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        magma_buf_free(spare);
        return;
    }
    float *y = magma_buf_ptr(c->by);
    uint8_t *s = magma_buf_ptr(spare);
    memset(s, 0xff, room);  // NaN in halves, which no product may leave there
    for (int i = 0; i < CANARY; i++) ((float *)(s + room))[i] = CANARY_VALUE;
    fill(magma_buf_ptr(c->bx), in, 1.0f);
    batch_prime(y, out);
    batch_prime(y + second, out);
    memset(y + second, 0x7f, out * sizeof(float));  // finite, unlike the first result's NaN
    double ms;
    magma_k_mm p[2];
    magma_batch *b = begin(c);
    int rc = b ? 0 : -1;
    uint64_t r0 = 0;
    for (int i = 0; i < 2; i++) {
        const magma_arg wi = {w.buf, w.offset + r0 * row};
        p[i] = (magma_k_mm){t->type, ncols, rows[i], n_tok, wi, at(c->bx, 0), at(c->by, (second + r0 * n_tok) * sizeof(float))};
        if (!rc)
            rc = magma_k_matmul32(b, t->type, ncols, rows[i], n_tok, wi, at(c->bx, 0), at(c->by, r0 * n_tok * sizeof(float)),
                                  c->err, sizeof c->err);
        r0 += rows[i];
    }
    if (!rc) rc = magma_k_matmul_group(b, p, 2, at(spare, 0), room, c->err, sizeof c->err);
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        magma_buf_free(spare);
        return;
    }
    uint64_t unwritten = 0;
    const uint16_t *h = (const uint16_t *)s;
    for (uint64_t i = 0; i < (uint64_t)rows0 * ncols; i++) unwritten += h[i] == 0xffff;
    for (uint64_t i = 0; halve_x && i < in; i++) unwritten += h[w0 / 2 + i] == 0xffff;
    int past = 0;
    for (int i = 0; i < CANARY; i++)
        past |= y[out + i] != CANARY_VALUE || y[second + out + i] != CANARY_VALUE ||
                ((const float *)(s + room))[i] != CANARY_VALUE;
    magma_buf_free(spare);
    if (past || unwritten) {
        snprintf(c->err, sizeof c->err, past ? "wrote past its result or its room" : "%llu halves not written",
                 (unsigned long long)unwritten);
        fail(c, what);
        return;
    }
    report_exact(c, what, count_diff(y, y + second, out), out, 0);
    if (control)
        report_exact(c, "control: halves' vector 33 against matmul vector 1",
                     count_diff(y + rows0, y + second + 33 * (size_t)rows0, rows0), rows0, 1);
}

// The register tile: n_tok vectors uniform in [-1, 1) through magma_k_matmul_rt
// over the first nrows rows of t (fewer when t has fewer), launched as a slice of the whole matrix,
// within TOL of the f32 product of the unrounded values; each vector's results bit for bit those of
// a launch of that vector alone, and rows RT_SLICE0 to 2 RT_SLICE0 - 1 bit for bit those of a
// launch of those rows alone (the forward's slices of a fused matrix). Results start unwritten (NaN
// against finite) with the canary after them. With control, vector 1's joint results are also
// compared with vector 0's alone, which must differ. A matrix the forward splits along K (a
// hyper-connection down product, hc_mix) leaves parts partial sums ([parts][n_tok][nrows]): their
// sum in part order is the one within TOL, and every partial sum is compared bit for bit. Where
// the matrix has the product over listed rows (magma_k_matmul_rt_rows_has), every other row from
// the last one back goes through it, bit for bit the plain launch's: neither the order nor a
// row's place in its tile is the plain launch's there. With control those results are also
// compared with the plain launch's first rows, which a kernel reading no list would give.
#define RT_SLICE0 8
static void check_matmul_rt(kc *c, const magma_tensor *t, uint32_t n_tok, uint32_t nrows, int control) {
    char what[128];
    const uint32_t ncols = (uint32_t)t->ne[0];
    const uint64_t avail = t->ne[1] * t->ne[2] * t->ne[3];
    if (nrows > avail) nrows = (uint32_t)avail;
    const uint32_t shape = avail > UINT32_MAX ? UINT32_MAX : (uint32_t)avail;
    const uint32_t parts = is_hc_down(t) ? magma_k_matmul_rt_parts(t->type, ncols, shape) : 1;
    const int sliced = nrows >= 2 * RT_SLICE0;
    const size_t out = (size_t)n_tok * nrows, outp = parts * out, second = (outp + CANARY + 3) & ~(size_t)3;
    const size_t third = (second + outp + CANARY + 3) & ~(size_t)3, out3 = (size_t)n_tok * RT_SLICE0;
    const uint32_t n_list = parts == 1 && magma_k_matmul_rt_rows_has(t->type, shape) ? nrows / 2 : 0;
    const size_t fourth = (third + parts * out3 + CANARY + 3) & ~(size_t)3, out4 = (size_t)n_tok * n_list;
    const size_t n_w = (size_t)nrows * ncols, n_x = (size_t)n_tok * ncols;
    snprintf(what, sizeof what, "matmul_rt %-7s %.*s %ux%u by %u", magma_type_name(t->type), (int)t->name.len,
             t->name.ptr, nrows, ncols, n_tok);
    if (parts > 1) snprintf(what + strlen(what), sizeof what - strlen(what), ", %u partial sums", parts);
    if (n_x > BX_LEN || fourth + out4 + CANARY > BY_LEN || n_list > BATCH_IDS) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return;
    }
    magma_arg w;
    if (tensor_arg(c, t, &w) != 0) {
        fail(c, what);
        return;
    }
    uint32_t *list = magma_buf_ptr(c->bids);
    for (uint32_t i = 0; i < n_list; i++) list[i] = nrows - 1 - 2 * i;
    float *wf = malloc(n_w * sizeof(float)), *sum = malloc(out * sizeof(float));
    if (!wf || !sum) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        free(wf);
        free(sum);
        return;
    }
    if (magma_dequant(t->type, magma_tensor_data(c->m, t), wf, n_w) != 0) {
        ref_refused(c, what);
        free(wf);
        free(sum);
        return;
    }
    float *x = magma_buf_ptr(c->bx), *y = magma_buf_ptr(c->by);
    fill(x, n_x, 1.0f);
    batch_prime(y, outp);
    batch_prime(y + second, outp);
    memset(y + second, 0x7f, outp * sizeof(float));
    if (sliced) batch_prime(y + third, parts * out3);
    if (n_list) batch_prime(y + fourth, out4);
    double ms;
    magma_batch *b = begin(c);
    int rc = b ? magma_k_matmul_rt(b, t->type, ncols, nrows, shape, n_tok, parts, w, at(c->bx, 0), at(c->by, 0),
                                   c->err, sizeof c->err)
               : -1;
    for (uint32_t tk = 0; rc == 0 && tk < n_tok; tk++)  // vector tk alone, its [parts][nrows] back to back
        rc = magma_k_matmul_rt(b, t->type, ncols, nrows, shape, 1, parts, w,
                               at(c->bx, (uint64_t)tk * ncols * sizeof(float)),
                               at(c->by, (second + (size_t)tk * parts * nrows) * sizeof(float)), c->err, sizeof c->err);
    if (rc == 0 && sliced) {
        magma_arg ws = w;
        ws.offset += RT_SLICE0 * magma_tensor_row_bytes(t);
        rc = magma_k_matmul_rt(b, t->type, ncols, RT_SLICE0, shape, n_tok, parts, ws, at(c->bx, 0),
                               at(c->by, third * sizeof(float)), c->err, sizeof c->err);
    }
    if (rc == 0 && n_list)
        rc = magma_k_matmul_rt_rows(b, t->type, ncols, n_list, shape, n_tok, w, at(c->bids, 0), at(c->bx, 0),
                                    at(c->by, fourth * sizeof(float)), c->err, sizeof c->err);
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        free(wf);
        free(sum);
        return;
    }
    for (uint32_t tk = 0; tk < n_tok; tk++)
        for (uint32_t r = 0; r < nrows; r++)
            c->bref[(size_t)tk * nrows + r] =
                (float)dot_d(wf + (size_t)r * ncols, x + (size_t)tk * ncols, ncols);
    free(wf);
    for (int i = 0; i < CANARY; i++)
        if (y[outp + i] != CANARY_VALUE || y[second + outp + i] != CANARY_VALUE ||
            (n_list && y[fourth + out4 + i] != CANARY_VALUE)) {
            snprintf(c->err, sizeof c->err, "wrote past its result (float %d after it)", i);
            fail(c, what);
            free(sum);
            return;
        }
    for (size_t i = 0; i < out; i++) {
        float s = y[i];
        for (uint32_t p = 1; p < parts; p++) s += y[p * out + i];
        sum[i] = s;
    }
    report(c, what, magma_rel_err(sum, c->bref, out), ms, -1, 0);
    free(sum);
    size_t differ = 0;
    for (uint32_t p = 0; p < parts; p++)
        for (uint32_t tk = 0; tk < n_tok; tk++)
            differ += count_diff(y + p * out + (size_t)tk * nrows, y + second + ((size_t)tk * parts + p) * nrows, nrows);
    report_exact(c, "  each vector against its launch alone", differ, outp, 0);
    if (sliced) {
        differ = 0;
        for (uint32_t p = 0; p < parts; p++)
            for (uint32_t tk = 0; tk < n_tok; tk++)
                differ += count_diff(y + p * out + (size_t)tk * nrows + RT_SLICE0,
                                     y + third + ((size_t)p * n_tok + tk) * RT_SLICE0, RT_SLICE0);
        char slice[80];
        snprintf(slice, sizeof slice, "  its rows %d to %d against their launch alone", RT_SLICE0, 2 * RT_SLICE0 - 1);
        report_exact(c, slice, differ, parts * out3, 0);
    }
    if (n_list) {
        size_t in_place = 0;
        differ = 0;
        for (uint32_t tk = 0; tk < n_tok; tk++)
            for (uint32_t i = 0; i < n_list; i++) {
                const float *listed = y + fourth + (size_t)tk * n_list + i, *plain = y + (size_t)tk * nrows;
                differ += count_diff(listed, plain + list[i], 1);
                in_place += count_diff(listed, plain + i, 1);
            }
        report_exact(c, "  every other row from the last, through a list", differ, out4, 0);
        if (control)
            report_exact(c, "control: the listed rows against the plain launch's first", in_place, out4, 1);
    }
    if (control && n_tok > 1)
        report_exact(c, "control: matmul_rt vector 1 against vector 0 alone", count_diff(y + nrows, y + second, nrows),
                     nrows, 1);
}

// Layer il's shared expert gate, up and SwiGLU in one register-tile launch for
// n_tok vectors: against the f64 reference, each vector against its launch alone and against the
// unfused fast path (two register-tile products and the swiglu kernel), bit for bit. With control,
// a reference that swaps gate and up must fail. Nothing when the layer's gate and up differ in
// type or shape, or the register tile lacks their type (the forward leaves them unfused).
static void check_matmul_rt_swiglu(kc *c, uint32_t il, uint32_t n_tok, int control) {
    const magma_tensor *g = c->m->layers[il].shexp[MAGMA_PROJ_GATE], *u = c->m->layers[il].shexp[MAGMA_PROJ_UP];
    if (!g || !u || g->type != u->type || g->ne[0] != u->ne[0] || g->ne[1] != u->ne[1] ||
        !magma_k_matmul_rt_has(g->type))
        return;
    char what[128];
    const uint32_t ncols = (uint32_t)g->ne[0], nrows = (uint32_t)g->ne[1];
    snprintf(what, sizeof what, "matmul_rt_swiglu %-7s blk.%u %ux%u by %u", magma_type_name(g->type), il, nrows, ncols,
             n_tok);
    // the fused result, each vector's alone, the unfused gate (then its SwiGLU) and up, each with a canary
    const size_t out = (size_t)n_tok * nrows, n_w = (size_t)nrows * ncols, n_x = (size_t)n_tok * ncols;
    const size_t stride = (out + CANARY + 3) & ~(size_t)3;
    if (n_x > BX_LEN || 4 * stride > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return;
    }
    magma_arg wg, wu;
    if (tensor_arg(c, g, &wg) != 0 || tensor_arg(c, u, &wu) != 0) {
        fail(c, what);
        return;
    }
    float *gf = malloc(n_w * sizeof(float)), *uf = malloc(n_w * sizeof(float)), *swap = malloc(out * sizeof(float));
    if (!gf || !uf || !swap) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        free(gf);
        free(uf);
        free(swap);
        return;
    }
    if (magma_dequant(g->type, magma_tensor_data(c->m, g), gf, n_w) != 0 ||
        magma_dequant(u->type, magma_tensor_data(c->m, u), uf, n_w) != 0) {
        ref_refused(c, what);
        free(gf);
        free(uf);
        free(swap);
        return;
    }
    float *x = magma_buf_ptr(c->bx), *y = magma_buf_ptr(c->by);
    fill(x, n_x, 1.0f);
    for (int i = 0; i < 4; i++) batch_prime(y + i * stride, out);
    double ms;
    magma_batch *b = begin(c);
    const uint64_t fb = sizeof(float);
    int rc = b ? magma_k_matmul_rt_swiglu(b, g->type, ncols, nrows, n_tok, wg, wu, at(c->bx, 0), at(c->by, 0), c->err,
                                          sizeof c->err)
               : -1;
    for (uint32_t tk = 0; rc == 0 && tk < n_tok; tk++)
        rc = magma_k_matmul_rt_swiglu(b, g->type, ncols, nrows, 1, wg, wu, at(c->bx, (uint64_t)tk * ncols * fb),
                                      at(c->by, (stride + (size_t)tk * nrows) * fb), c->err, sizeof c->err);
    if (rc == 0)
        rc = magma_k_matmul_rt(b, g->type, ncols, nrows, nrows, n_tok, 1, wg, at(c->bx, 0), at(c->by, 2 * stride * fb),
                               c->err, sizeof c->err) ||
                     magma_k_matmul_rt(b, u->type, ncols, nrows, nrows, n_tok, 1, wu, at(c->bx, 0),
                                       at(c->by, 3 * stride * fb), c->err, sizeof c->err) ||
                     magma_k_swiglu(b, (uint32_t)out, at(c->by, 2 * stride * fb), at(c->by, 3 * stride * fb),
                                    at(c->by, 2 * stride * fb), c->err, sizeof c->err)
                 ? -1
                 : 0;
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        free(gf);
        free(uf);
        free(swap);
        return;
    }
    for (uint32_t tk = 0; tk < n_tok; tk++)
        for (uint32_t r = 0; r < nrows; r++) {
            const float *xt = x + (size_t)tk * ncols;
            const double gd = dot_d(gf + (size_t)r * ncols, xt, ncols), ud = dot_d(uf + (size_t)r * ncols, xt, ncols);
            c->bref[(size_t)tk * nrows + r] = (float)(gd / (1.0 + exp(-gd)) * ud);
            swap[(size_t)tk * nrows + r] = (float)(ud / (1.0 + exp(-ud)) * gd);
        }
    free(gf);
    free(uf);
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < CANARY; k++)
            if (y[i * stride + out + k] != CANARY_VALUE) {
                snprintf(c->err, sizeof c->err, "wrote past result %d (float %d after it)", i, k);
                fail(c, what);
                free(swap);
                return;
            }
    report(c, what, magma_rel_err(y, c->bref, out), ms, -1, 0);
    report_exact(c, "  each vector against its launch alone", count_diff(y, y + stride, out), out, 0);
    report_exact(c, "  against gate, up and swiglu launched apart", count_diff(y, y + 2 * stride, out), out, 0);
    if (control) report(c, "control: the reference with gate and up swapped", magma_rel_err(y, swap, out), -1, -1, 1);
    free(swap);
}

// n results y against ref bit for bit, or within TOL when the copy behind y rounded values; with
// must_differ, a control that must not match bit for bit.
static void report_bits(kc *c, const char *what, const float *ref, const float *y, size_t n, int64_t rounded,
                        int must_differ) {
    if (rounded && !must_differ) {
        report(c, what, magma_rel_err(y, ref, n), -1, -1, 0);
        return;
    }
    size_t diff = 0;
    for (size_t i = 0; i < n; i++) diff += memcmp(ref + i, y + i, sizeof *y) != 0;
    const int ok = must_differ ? diff > 0 : diff == 0;
    c->checks++;
    c->failed += !ok;
    printf("%-4s %-58s %zu of %zu differ in their bits%s\n", ok ? "ok" : "FAIL", what, diff, n,
           must_differ ? "  (must differ)" : "");
}

// Layer il's router as the forward reads it, the BF16 copy magma_f32_to_bf16 makes,
// against the file's F32 matrix on the same inputs: one vector through the matrix-vector kernels,
// 33 and 512 through the batched prompt's (magma_k_matmul_bf16_as_f32 against the F32 kernel). With
// every value exact in BF16 the results must match bit for bit, else within TOL. Control: the copy
// through the BF16 batched kernel, which stages the inputs as bfloat, must not match bit for bit.
static void check_router_copy(kc *c, uint32_t il) {
    const magma_tensor *t = c->m->layers[il].router;
    if (!magma_is_copied_router(c->m, t)) return;
    char what[128];
    const uint32_t ncols = (uint32_t)t->ne[0], nrows = (uint32_t)t->ne[1];
    const uint64_t n_w = (uint64_t)ncols * nrows, read = magma_k_matvec_read_bytes(MAGMA_T_BF16, ncols, nrows),
                   len = read > n_w * 2 ? read : n_w * 2;
    snprintf(what, sizeof what, "router copy blk.%u BF16 %ux%u", il, nrows, ncols);
    if (ncols > IN_LEN || 2 * (size_t)nrows > OUT_LEN || 512 * (size_t)ncols > BX_LEN ||
        3 * 512 * (size_t)nrows > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        fail(c, what);
        return;
    }
    magma_arg w32;
    if (tensor_arg(c, t, &w32) != 0) {
        fail(c, what);
        return;
    }
    magma_buf *copy = magma_buf_new(c->gpu, len);
    if (!copy) {
        snprintf(c->err, sizeof c->err, "no buffer for the copy");
        fail(c, what);
        return;
    }
    memset(magma_buf_ptr(copy), 0, len);
    const magma_arg w16 = at(copy, 0);
    const int64_t rounded = magma_f32_to_bf16(magma_tensor_data(c->m, t), n_w, magma_buf_ptr(copy), c->err,
                                              sizeof c->err);
    if (rounded < 0) {
        fail(c, what);
        goto out;
    }
    printf("info %-58s %lld values rounded\n", what, (long long)rounded);
    double ms;
    float *x = magma_buf_ptr(c->in), *y = magma_buf_ptr(c->out);
    fill(x, ncols, 1.0f);
    magma_batch *b = begin(c);
    int rc = b ? magma_k_matvec(b, MAGMA_T_F32, ncols, nrows, w32, at(c->in, 0), at(c->out, 0), c->err,
                                sizeof c->err) ||
                     magma_k_matvec(b, MAGMA_T_BF16, ncols, nrows, w16, at(c->in, 0),
                                    at(c->out, nrows * sizeof(float)), c->err, sizeof c->err)
               : -1;
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        goto out;
    }
    report_bits(c, "  matvec, the copy against the F32 matrix", y, y + nrows, nrows, rounded, 0);
    const uint32_t toks[] = {33, 512};
    for (size_t k = 0; k < sizeof toks / sizeof toks[0]; k++) {
        const uint32_t n_tok = toks[k];
        const size_t n_out = (size_t)n_tok * nrows;
        float *by = magma_buf_ptr(c->by);
        fill(magma_buf_ptr(c->bx), (size_t)n_tok * ncols, 1.0f);
        b = begin(c);
        rc = b ? magma_k_matmul(b, MAGMA_T_F32, ncols, nrows, n_tok, w32, at(c->bx, 0), at(c->by, 0), c->err,
                                sizeof c->err) ||
                     magma_k_matmul_bf16_as_f32(b, ncols, nrows, n_tok, w16, at(c->bx, 0),
                                                at(c->by, n_out * sizeof(float)), c->err, sizeof c->err) ||
                     magma_k_matmul(b, MAGMA_T_BF16, ncols, nrows, n_tok, w16, at(c->bx, 0),
                                    at(c->by, 2 * n_out * sizeof(float)), c->err, sizeof c->err)
               : -1;
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, what);
            goto out;
        }
        char line[96];
        snprintf(line, sizeof line, "  matmul by %u, the copy against the F32 matrix", n_tok);
        report_bits(c, line, by, by + n_out, n_out, rounded, 0);
        snprintf(line, sizeof line, "  control: matmul by %u through the bfloat-staging kernel", n_tok);
        report_bits(c, line, by, by + 2 * n_out, n_out, 0, 1);
    }
out:
    magma_buf_free(copy);
}

// The batched gathered product of projection proj of layer il for n_tok tokens, each with
// n_expert_used distinct experts drawn from 3 * n_expert_used of them, so that each serves about a
// third of the tokens (several 32-entry tiles at 200 tokens). As in the expert cache, the drawn
// experts sit in shuffled slots of a pool behind a slot table, except the last drawn, left out
// (entry -1): its rows must be left unwritten, keeping the priming's bits, and are then zeroed for
// the comparison. Gate and up read one input per token, down one per token and expert. Reference
// as check_matmul's. With control, the left-out expert's rows are compared with its product
// instead of zeros; the comparison must fail.
static void check_matmul_id(kc *c, uint32_t il, int proj, uint32_t n_tok, int control) {
    const magma_hparams *hp = &c->m->hp;
    const magma_layer *L = magma_layer_at(c->m, il);
    const magma_tensor *t = L->exps[proj];
    const uint32_t ne = hp->n_expert, nu = hp->n_expert_used, n_draw = 3 * nu, n_slot = n_draw - 1;
    const uint32_t ncols = (uint32_t)t->ne[0], nrows = (uint32_t)t->ne[1];
    const int shared = proj != MAGMA_PROJ_DOWN;
    const uint64_t eb = L->expert_bytes[proj];
    const size_t n_ent = (size_t)n_tok * nu, n_x = (shared ? n_tok : n_ent) * (size_t)ncols,
                 n_out = n_ent * nrows, n_w = (size_t)nrows * ncols;
    char what[128];
    snprintf(what, sizeof what, "matmul_id %-7s %.*s %u of %u by %u", magma_type_name(t->type), (int)t->name.len,
             t->name.ptr, nu, n_draw, n_tok);
    if (n_draw > ne || t->ne[2] != ne || n_x > BX_LEN || n_out + CANARY > BY_LEN || n_ent > BATCH_IDS) {
        snprintf(c->err, sizeof c->err, "shape outside the check's buffers");
        fail(c, what);
        return;
    }
    magma_buf *pool = magma_buf_new(c->gpu, (uint64_t)n_slot * eb), *table = magma_buf_new(c->gpu, ne * sizeof(int32_t));
    magma_buf *scratch = magma_buf_new(c->gpu, magma_k_matmul_id_scratch_bytes(n_tok, nu, ne));
    float *wh = malloc(n_w * sizeof(float)), *xh = malloc(n_x * sizeof(float));
    float *left = malloc((size_t)n_tok * nrows * sizeof(float));  // the left-out expert's product rows
    uint8_t *drawn = malloc(n_ent);                                 // draw index of every entry
    float *x = magma_buf_ptr(c->bx), *y = magma_buf_ptr(c->by);
    int32_t *ids = magma_buf_ptr(c->bids);
    if (!pool || !table || !scratch || !wh || !xh || !left || !drawn) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        goto out;
    }
    // The drawn experts (a partial shuffle of all ids), their slots (a shuffle of the pool's).
    uint32_t perm[MAGMA_ROUTE_MAX_EXPERTS], expert[MAGMA_ROUTE_MAX_EXPERTS], slot_of[MAGMA_ROUTE_MAX_EXPERTS];
    for (uint32_t e = 0; e < ne; e++) perm[e] = e;
    for (uint32_t k = 0; k < n_draw; k++) {
        const uint32_t j = k + rand_below(ne - k), v = perm[j];
        perm[j] = perm[k];
        expert[k] = v;
    }
    for (uint32_t s = 0; s < n_slot; s++) slot_of[s] = s;
    for (uint32_t s = n_slot - 1; s > 0; s--) {
        const uint32_t j = rand_below(s + 1), v = slot_of[j];
        slot_of[j] = slot_of[s];
        slot_of[s] = v;
    }
    int32_t *slot = magma_buf_ptr(table);
    uint8_t *slots = magma_buf_ptr(pool);
    const uint8_t *data = magma_tensor_data(c->m, t);
    for (uint32_t e = 0; e < ne; e++) slot[e] = -1;
    for (uint32_t k = 0; k < n_slot; k++) {
        slot[expert[k]] = (int32_t)slot_of[k];
        memcpy(slots + slot_of[k] * eb, data + expert[k] * eb, eb);
    }
    // Every token's experts: nu distinct of the drawn.
    uint32_t n_left = 0;
    for (uint32_t tk = 0; tk < n_tok; tk++) {
        uint32_t pick[MAGMA_ROUTE_MAX_EXPERTS];
        for (uint32_t k = 0; k < n_draw; k++) pick[k] = k;
        for (uint32_t s = 0; s < nu; s++) {
            const uint32_t j = s + rand_below(n_draw - s), v = pick[j];
            pick[j] = pick[s];
            drawn[tk * nu + s] = (uint8_t)v;
            ids[tk * nu + s] = (int32_t)expert[v];
            n_left += v == n_draw - 1;
        }
    }
    if (n_left == 0) {  // likely with a few tokens: the first token's last pick becomes it
        drawn[nu - 1] = (uint8_t)(n_draw - 1);
        ids[nu - 1] = (int32_t)expert[n_draw - 1];
    }
    fill(x, n_x, 1.0f);
    for (size_t i = 0; i < n_x; i++) xh[i] = staged(t->type, x[i], 0);
    batch_prime(y, n_out);
    double ms;
    magma_batch *b = begin(c);
    const int rc = b ? magma_k_matmul_id_map(b, n_tok, nu, ne, at(c->bids, 0), at(scratch, 0), c->err, sizeof c->err) ||
                           magma_k_matmul_id(b, t->type, ncols, nrows, n_slot, eb, n_tok, nu, ne, shared, at(pool, 0),
                                           at(c->bx, 0), at(table, 0), at(scratch, 0), at(c->by, 0), c->err,
                                           sizeof c->err)
                     : -1;
    if (!b || finish(c, b, rc, &ms) != 0) {
        fail(c, what);
        goto out;
    }
    size_t written = 0;
    for (size_t e = 0; e < n_ent; e++) {
        if (drawn[e] != n_draw - 1) continue;
        for (uint32_t r = 0; r < nrows; r++) {
            uint32_t bits;
            memcpy(&bits, y + e * nrows + r, sizeof bits);
            written += bits != 0xffffffffu;  // batch_prime's bytes
            y[e * nrows + r] = 0.0f;
        }
    }
    if (written) {
        snprintf(c->err, sizeof c->err, "wrote %zu floats of the left-out expert's rows", written);
        fail(c, what);
        goto out;
    }
    for (uint32_t k = 0; k < n_draw; k++) {
        if (magma_dequant(t->type, data + expert[k] * eb, wh, n_w) != 0) {
            ref_refused(c, what);
            goto out;
        }
        for (size_t i = 0; i < n_w; i++) wh[i] = staged(t->type, wh[i], 1);
        for (size_t e = 0; e < n_ent; e++) {
            if (drawn[e] != k) continue;
            const float *xr = xh + (shared ? e / nu : e) * ncols;
            for (uint32_t r = 0; r < nrows; r++) {
                const float v = (float)dot_d(wh + (size_t)r * ncols, xr, ncols);
                c->bref[e * nrows + r] = k == n_draw - 1 ? 0.0f : v;
                if (k == n_draw - 1) left[e / nu * nrows + r] = v;
            }
        }
    }
    batch_report(c, what, y, n_out, ms);
    if (control) {
        for (size_t e = 0; e < n_ent; e++)
            if (drawn[e] == n_draw - 1) memcpy(c->bref + e * nrows, left + e / nu * nrows, nrows * sizeof(float));
        report(c, "control: matmul_id, the left-out expert's product for its zeros", magma_rel_err(y, c->bref, n_out),
               -1, -1, 1);
    }
out:
    free(drawn);
    free(left);
    free(xh);
    free(wh);
    if (scratch) magma_buf_free(scratch);
    if (table) magma_buf_free(table);
    if (pool) magma_buf_free(pool);
}

// rows rows of n values normalised with the weight vector t, x uniform in [-3, 3).
static void check_norm(kc *c, const magma_tensor *t, uint32_t n, uint32_t rows) {
    char what[128];
    snprintf(what, sizeof what, "rms_norm %.*s %u rows of %u", (int)t->name.len, t->name.ptr, rows, n);
    if (t->type != MAGMA_T_F32 || t->ne[0] != n || (uint64_t)n * rows > IN_LEN) {
        snprintf(c->err, sizeof c->err, "not an f32 vector of %u or too many rows", n);
        return fail(c, what);
    }
    magma_arg w;
    if (tensor_arg(c, t, &w) != 0) return fail(c, what);
    float *x = magma_buf_ptr(c->in), *y = magma_buf_ptr(c->out);
    fill(x, (size_t)n * rows, 3.0f);
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const int rc = magma_k_rms_norm(b, n, rows, (float)c->m->hp.rms_eps, at(c->in, 0), w, at(c->out, 0), c->err,
                                  sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    for (uint32_t r = 0; r < rows; r++)
        magma_ref_rms_norm(x + (size_t)r * n, (const float *)magma_tensor_data(c->m, t), n, c->m->hp.rms_eps,
                         c->ref + (size_t)r * n);
    report(c, what, magma_rel_err(y, c->ref, (size_t)n * rows), ms, -1, 0);
}

// silu(g) * u with g uniform in [-8, 8), over a length that leaves the last threadgroup partial.
static void check_swiglu(kc *c) {
    const uint32_t n = 4099;
    const char *what = "swiglu 4099 values";
    float *g = magma_buf_ptr(c->in), *u = magma_buf_ptr(c->aux), *y = magma_buf_ptr(c->out);
    fill(g, n, 8.0f);
    fill(u, n, 1.0f);
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const int rc = magma_k_swiglu(b, n, at(c->in, 0), at(c->aux, 0), at(c->out, 0), c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    magma_ref_swiglu(g, u, n, c->ref);
    report(c, what, magma_rel_err(y, c->ref, n), ms, -1, 0);
}

// qwen4exp's hyper-connection bottleneck on values uniform in [-4, 4): the down product of n_tok
// tokens' rows values as parts partial sums ([parts][n_tok][rows], the register tile's split),
// added in part order, divided by hc, silu on the first rank, within TOL of the f64
// reference; one token in place (bot = lo, inj = lo + rank), as the decode runs it. Control, with
// more than one part: against part 0 alone, which must fail.
static void check_hc_bottleneck(kc *c, uint32_t rows, uint32_t n_tok, uint32_t parts) {
    const uint32_t hc = c->m->hp.hc, rank = c->m->hp.hc_rank, n = rows * n_tok;
    char what[128];
    snprintf(what, sizeof what, "hc_bottleneck %u rows by %u, %u partial sums%s", rows, n_tok, parts,
             n_tok == 1 ? ", in place" : "");
    if ((size_t)parts * n > BX_LEN || 2 * (size_t)n > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        return fail(c, what);
    }
    float *lo = magma_buf_ptr(c->bx), *y = n_tok == 1 ? lo : magma_buf_ptr(c->by);
    float *ref = c->bref, *ref0 = c->bref + n;  // laid out as y: bot [n_tok][rank], then inj [n_tok][rows - rank]
    fill(lo, (size_t)parts * n, 4.0f);
    if (n_tok > 1) memset(y, 0xff, (size_t)n * sizeof(float));
    for (uint32_t i = 0; i < n; i++) {
        float s = lo[i];
        for (uint32_t p = 1; p < parts; p++) s += lo[(size_t)p * n + i];
        const uint32_t t = i / rows, j = i % rows;
        const size_t k = j < rank ? (size_t)t * rank + j : (size_t)n_tok * rank + (size_t)t * (rows - rank) + j - rank;
        const double v = (double)s / hc, v0 = (double)lo[i] / hc;
        ref[k] = (float)(j < rank ? v / (1.0 + exp(-v)) : v);
        ref0[k] = (float)(j < rank ? v0 / (1.0 + exp(-v0)) : v0);
    }
    const magma_arg bot = n_tok == 1 ? at(c->bx, 0) : at(c->by, 0),
                    inj = n_tok == 1 ? at(c->bx, (uint64_t)rank * sizeof(float))
                                     : at(c->by, (uint64_t)n_tok * rank * sizeof(float));
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const int rc = magma_k_hc_bottleneck(b, hc, rank, rows, n_tok, parts, at(c->bx, 0), bot, inj, c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    report(c, what, magma_rel_err(y, ref, n), ms, -1, 0);
    if (parts > 1) report(c, "  control: against part 0 alone", magma_rel_err(y, ref0, n), -1, -1, 1);
}

// qwen4exp's combine and grouped norm in one launch against magma_k_hc_combine then
// magma_k_rms_norm_rows, n_tok tokens of hc streams of n_embd, values uniform in [-3, 3) (block,
// residual, weights) and [-4, 4) (injections): the residual and the normed rows bit for bit the two
// kernels'. Both outputs start unwritten with different bits. Control: the fused norm of token 1
// against the two kernels' of token 0, which must differ.
static void check_hc_combine_norm(kc *c, uint32_t n_tok) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t n = hp->n_embd, hc = hp->hc;
    const size_t rows = (size_t)n * hc * n_tok;
    const float eps = (float)hp->rms_eps;
    char what[128];
    snprintf(what, sizeof what, "hc_combine_norm %u tokens of %u streams of %u", n_tok, hc, n);
    // bx: two residuals, the block, the weights, the injections; by: two outputs
    const size_t o_res2 = rows, o_block = 2 * rows, o_w = o_block + (size_t)n * n_tok, o_inj = o_w + (size_t)n * hc;
    if (o_inj + (size_t)hc * n_tok > BX_LEN || 2 * rows > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        return fail(c, what);
    }
    float *x = magma_buf_ptr(c->bx), *y = magma_buf_ptr(c->by);
    fill(x, rows, 3.0f);
    memcpy(x + o_res2, x, rows * sizeof(float));
    fill(x + o_block, (size_t)n * n_tok + (size_t)n * hc, 3.0f);
    fill(x + o_inj, (size_t)hc * n_tok, 4.0f);
    memset(y, 0xff, rows * sizeof(float));
    memset(y + rows, 0x7f, rows * sizeof(float));
    const magma_arg block = at(c->bx, o_block * sizeof(float)), w = at(c->bx, o_w * sizeof(float)),
                    inj = at(c->bx, o_inj * sizeof(float));
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    int rc = magma_k_hc_combine(b, n, hc, n_tok, block, inj, at(c->bx, 0), c->err, sizeof c->err) ||
             magma_k_rms_norm_rows(b, n, hc * n_tok, hc, eps, at(c->bx, 0), w, at(c->by, 0), c->err, sizeof c->err) ||
             magma_k_hc_combine_norm(b, n, hc, n_tok, eps, block, inj, at(c->bx, o_res2 * sizeof(float)), w,
                                     at(c->by, rows * sizeof(float)), c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    report_exact(c, what, count_diff(x, x + o_res2, rows) + count_diff(y, y + rows, rows), 2 * rows, 0);
    if (n_tok > 1)
        report_exact(c, "  control: token 1 fused against token 0",
                     count_diff(y, y + rows + (size_t)n * hc, (size_t)n * hc), (size_t)n * hc, 1);
}

// The products check_hc_mixed_product compares: matmul's, matvec_n's, the register tile's.
enum { HCP_MM, HCP_MV, HCP_RT };

// qwen4exp's up product with the mixed streams in its epilogue against
// the same kind of product (kind, HCP_*) then magma_k_hc_mixed, t a layer's up matrix
// (rank to hc streams of n_embd): n_tok bottleneck vectors uniform in [-1, 1) and streams in [-3, 3),
// the mixed streams bit for bit the two kernels'. The results start unwritten with different bits,
// each with the canary after it. Control: the fused token 1 against the two kernels' token 0, or for
// one token the fused channel 1 against the two kernels' channel 0, which must differ.
static void check_hc_mixed_product(kc *c, const magma_tensor *t, uint32_t n_tok, int kind) {
    static const char *const names[] = {"matmul", "matvec", "matmul_rt"};
    const magma_hparams *hp = &c->m->hp;
    const uint32_t ncols = (uint32_t)t->ne[0], n = hp->n_embd, hc = hp->hc;
    const size_t streams = (size_t)n_tok * hc * n, out = (size_t)n_tok * n;
    char what[128];
    snprintf(what, sizeof what, "%s_hc_mixed %-7s %.*s %ux%u by %u", names[kind], magma_type_name(t->type),
             (int)t->name.len, t->name.ptr, hc * n, ncols, n_tok);
    // bx: the vectors, the streams; by: the two kernels' gate and result, the fused call's gate and result
    const size_t o_xn = (size_t)n_tok * ncols, o_ya = streams, o_g2 = (o_ya + out + CANARY + 3) & ~(size_t)3,
                 o_yb = o_g2 + streams;
    if ((uint64_t)t->ne[1] != (uint64_t)hc * n || o_xn + streams > BX_LEN || o_yb + out + CANARY > BY_LEN) {
        snprintf(c->err, sizeof c->err, "not an up matrix, or larger than the check's buffers");
        return fail(c, what);
    }
    magma_arg w;
    if (tensor_arg(c, t, &w) != 0) return fail(c, what);
    float *x = magma_buf_ptr(c->bx), *y = magma_buf_ptr(c->by);
    fill(x, o_xn, 1.0f);
    fill(x + o_xn, streams, 3.0f);
    batch_prime(y + o_ya, out);
    batch_prime(y + o_yb, out);
    memset(y + o_yb, 0x7f, out * sizeof(float));  // finite, unlike the first result's NaN
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const magma_arg xn = at(c->bx, o_xn * sizeof(float));
    const magma_arg g = at(c->by, 0), g2 = at(c->by, o_g2 * sizeof(float)), ya = at(c->by, o_ya * sizeof(float)),
                    yb = at(c->by, o_yb * sizeof(float));
    const magma_arg x0 = at(c->bx, 0);
    char *const e = c->err;
    const size_t el = sizeof c->err;
    int rc;
    switch (kind) {
    case HCP_MM:
        rc = magma_k_matmul(b, t->type, ncols, hc * n, n_tok, w, x0, g, e, el) ||
             magma_k_hc_mixed(b, n, hc, n_tok, xn, g, ya, e, el) ||
             magma_k_matmul_hc_mixed(b, t->type, ncols, n, hc, n_tok, w, x0, xn, g2, yb, e, el);
        break;
    case HCP_MV:
        rc = magma_k_matvec_n(b, t->type, ncols, hc * n, n_tok, w, x0, g, e, el) ||
             magma_k_hc_mixed(b, n, hc, n_tok, xn, g, ya, e, el) ||
             magma_k_matvec_hc_mixed(b, t->type, ncols, n, hc, n_tok, w, x0, xn, g2, yb, e, el);
        break;
    case HCP_RT:
        rc = magma_k_matmul_rt(b, t->type, ncols, hc * n, hc * n, n_tok, 1, w, x0, g, e, el) ||
             magma_k_hc_mixed(b, n, hc, n_tok, xn, g, ya, e, el) ||
             magma_k_matmul_rt_hc_mixed(b, t->type, ncols, n, hc, n_tok, w, x0, xn, g2, yb, e, el);
        break;
    default:
        snprintf(e, el, "unknown product kind %d", kind);
        rc = -1;
    }
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    for (int i = 0; i < CANARY; i++)
        if (y[o_ya + out + i] != CANARY_VALUE || y[o_yb + out + i] != CANARY_VALUE) {
            snprintf(c->err, sizeof c->err, "wrote past its result (float %d after it)", i);
            return fail(c, what);
        }
    report_exact(c, what, count_diff(y + o_ya, y + o_yb, out), out, 0);
    if (n_tok > 1)
        report_exact(c, "  control: token 1 fused against token 0", count_diff(y + o_ya, y + o_yb + n, n), n, 1);
    else
        report_exact(c, "  control: channel 1 fused against channel 0", count_diff(y + o_ya, y + o_yb + 1, n - 1), n - 1,
                     1);
}

// Layer il's shared expert gate, up and SwiGLU in one matrix-vector launch
// against the two products then the swiglu kernel, bit for bit. Control: the fused row 1
// against the three kernels' row 0, which must differ. Nothing where the fused launch does not
// take the layer's gate and up (the forward leaves them unfused).
static void check_matvec_swiglu(kc *c, uint32_t il) {
    const magma_tensor *g = c->m->layers[il].shexp[MAGMA_PROJ_GATE], *u = c->m->layers[il].shexp[MAGMA_PROJ_UP];
    if (!g || !u || g->type != u->type || g->ne[0] != u->ne[0] || g->ne[1] != u->ne[1] ||
        !magma_k_matvec_swiglu_has(g->type, (uint32_t)g->ne[0], (uint32_t)g->ne[1]))
        return;
    const uint32_t ncols = (uint32_t)g->ne[0], nrows = (uint32_t)g->ne[1];
    char what[128];
    snprintf(what, sizeof what, "matvec_swiglu %-7s blk.%u %ux%u", magma_type_name(g->type), il, nrows, ncols);
    // by: the gate (then its SwiGLU), the up, the fused result, each with a canary
    const size_t stride = (nrows + CANARY + 3) & ~(size_t)3;
    if (ncols > BX_LEN || 3 * stride > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        return fail(c, what);
    }
    magma_arg wg, wu;
    if (tensor_arg(c, g, &wg) != 0 || tensor_arg(c, u, &wu) != 0) return fail(c, what);
    float *y = magma_buf_ptr(c->by);
    fill(magma_buf_ptr(c->bx), ncols, 1.0f);
    for (int i = 0; i < 3; i++) batch_prime(y + i * stride, nrows);
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const uint64_t fb = sizeof(float);
    const magma_arg x = at(c->bx, 0), ya = at(c->by, 0), yu = at(c->by, stride * fb), yf = at(c->by, 2 * stride * fb);
    const int rc = magma_k_matvec(b, g->type, ncols, nrows, wg, x, ya, c->err, sizeof c->err) ||
                   magma_k_matvec(b, u->type, ncols, nrows, wu, x, yu, c->err, sizeof c->err) ||
                   magma_k_swiglu(b, nrows, ya, yu, ya, c->err, sizeof c->err) ||
                   magma_k_matvec_swiglu(b, g->type, ncols, nrows, wg, wu, x, yf, c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    for (int i = 0; i < CANARY; i++)
        if (y[nrows + i] != CANARY_VALUE || y[2 * stride + nrows + i] != CANARY_VALUE) {
            snprintf(c->err, sizeof c->err, "wrote past its result (float %d after it)", i);
            return fail(c, what);
        }
    report_exact(c, what, count_diff(y, y + 2 * stride, nrows), nrows, 0);
    report_exact(c, "  control: fused row 1 against row 0", count_diff(y, y + 2 * stride + 1, nrows - 1), nrows - 1, 1);
}

// The step's route and the read-ahead guesses' in one launch
// against two magma_k_route launches, on random logits of n_tok tokens and n_guess guesses: ids and
// weights bit for bit. Control: the pair's guess weights against the separate route's token 0,
// which must differ.
static void check_route_pair(kc *c, uint32_t n_tok, uint32_t n_guess) {
    const uint32_t ne = c->m->hp.n_expert, nu = c->m->hp.n_expert_used, nn = c->m->hp.n_expert_norm;
    char what[128];
    snprintf(what, sizeof what, "route_pair %u tokens and %u guesses, %u of %u experts", n_tok, n_guess, nu, ne);
    // bx: the tokens' logits then the guesses'; by: the tokens' ids, the guesses', then the weights
    // the same way, each at a 16-byte aligned offset as a kernel argument's is (6 ids are 24 bytes),
    // of the two launches, then of the pair.
    const size_t nl = (size_t)(n_tok + n_guess) * ne, own = ((size_t)n_tok * nu + 3) & ~(size_t)3,
                 nw = own + (((size_t)n_guess * nu + 3) & ~(size_t)3), half = 2 * nw;
    if (nl > BX_LEN || 2 * half > BY_LEN) {
        snprintf(c->err, sizeof c->err, "larger than the check's buffers");
        return fail(c, what);
    }
    float *y = magma_buf_ptr(c->by);
    fill(magma_buf_ptr(c->bx), nl, 4.0f);
    memset(y, 0xff, 2 * half * sizeof(float));
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const uint64_t fb = sizeof(float), guess = own * fb;
    const magma_arg lg = at(c->bx, 0), lgg = at(c->bx, (uint64_t)n_tok * ne * fb);
    const magma_arg ia = at(c->by, 0), wa = at(c->by, nw * fb), ib = at(c->by, half * fb),
                    wb = at(c->by, (half + nw) * fb);
    const int rc =
        magma_k_route(b, ne, nu, nn, n_tok, lg, ia, wa, c->err, sizeof c->err) ||
        magma_k_route(b, ne, nu, nn, n_guess, lgg, at(c->by, guess), at(c->by, nw * fb + guess), c->err,
                      sizeof c->err) ||
        magma_k_route_pair(b, ne, nu, nn, n_tok, lg, ib, wb, lgg, at(c->by, half * fb + guess),
                         at(c->by, (half + nw) * fb + guess), n_guess, c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    report_exact(c, what, count_diff(y, y + half, 2 * nw), 2 * nw, 0);
    report_exact(c, "  control: the pair's guess against token 0", count_diff(y + nw, y + half + nw + own, nu), nu, 1);
}

// The router on the given logits, nu experts kept at their weights over the sum of the nn best: the
// same experts in the same order, and their weights. Control, with fewer kept than nn: the weights
// over the kept ones' own sum, which must differ.
static void check_route(kc *c, const float *logits, uint32_t nu, uint32_t nn, const char *what) {
    const uint32_t ne = c->m->hp.n_expert;
    float *lg = magma_buf_ptr(c->in), *gw = magma_buf_ptr(c->aux);
    int32_t *ids = magma_buf_ptr(c->ids);
    float probs[MAGMA_ROUTE_MAX_EXPERTS], ref_w[MAGMA_ROUTE_MAX_EXPERTS];
    uint32_t sel[MAGMA_ROUTE_MAX_EXPERTS];
    double weight[MAGMA_ROUTE_MAX_EXPERTS];
    memcpy(lg, logits, ne * sizeof(float));
    memcpy(probs, logits, ne * sizeof(float));
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const int rc = magma_k_route(b, ne, nu, nn, 1, at(c->in, 0), at(c->ids, 0), at(c->aux, 0), c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    magma_ref_route(probs, ne, nu, nn, sel, weight);
    int same = 1;
    for (uint32_t s = 0; s < nu; s++) {
        same &= ids[s] == (int32_t)sel[s];
        ref_w[s] = (float)weight[s];
    }
    if (!same) {
        printf("     ids gpu");
        for (uint32_t s = 0; s < nu; s++) printf(" %d", ids[s]);
        printf(", cpu");
        for (uint32_t s = 0; s < nu; s++) printf(" %u", sel[s]);
        printf("\n");
    }
    report(c, what, same ? magma_rel_err(gw, ref_w, nu) : INFINITY, ms, -1, 0);
    if (nu == nn) return;
    memcpy(probs, logits, ne * sizeof(float));
    magma_ref_route(probs, ne, nu, nu, sel, weight);
    for (uint32_t s = 0; s < nu; s++) ref_w[s] = (float)weight[s];
    report(c, "  control: the weights over the kept experts' own sum", magma_rel_err(gw, ref_w, nu), -1, -1, 1);
}

// Logits that are not finite leave the router no expert to take: the ids must still name experts,
// since the gathered product reads them unchecked.
static void check_route_nan(kc *c) {
    const uint32_t ne = c->m->hp.n_expert, nu = c->m->hp.n_expert_used, nn = c->m->hp.n_expert_norm;
    const char *what = "route NaN logits: ids stay below n_expert";
    float *lg = magma_buf_ptr(c->in);
    const int32_t *ids = magma_buf_ptr(c->ids);
    for (uint32_t e = 0; e < ne; e++) lg[e] = NAN;
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const int rc = magma_k_route(b, ne, nu, nn, 1, at(c->in, 0), at(c->ids, 0), at(c->aux, 0), c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    int inside = 1;
    for (uint32_t s = 0; s < nu; s++) inside &= ids[s] >= 0 && ids[s] < (int32_t)ne;
    report(c, what, inside ? 0 : INFINITY, ms, -1, 0);
}

// The MoE block's output on random experts, weights and shared expert, with layer il's real
// shared gate on a random input; the reference sums as ref.c's moe. A control swaps the first two
// weights in the reference; it must not match.
static void check_moe_combine(kc *c, uint32_t il) {
    const magma_hparams *hp = &c->m->hp;
    const magma_tensor *gt = c->m->layers[il].shexp_gate_inp;
    const uint32_t n = hp->n_embd, nu = hp->n_expert_used;
    char what[128];
    snprintf(what, sizeof what, "moe_combine blk.%u, %u slots of %u", il, nu, n);
    // x and shared in c->in, the weights in c->aux, the slots then the result in c->out.
    if (2 * (uint64_t)n > IN_LEN || nu > IN_LEN || (uint64_t)(nu + 1) * n > OUT_LEN || gt->type != MAGMA_T_F32 ||
        gt->ne[0] != n) {
        snprintf(c->err, sizeof c->err, "shape outside the check's buffers, or a gate not of %u f32", n);
        return fail(c, what);
    }
    magma_arg gate;
    if (tensor_arg(c, gt, &gate) != 0) return fail(c, what);
    float *x = magma_buf_ptr(c->in), *shared = x + n, *w = magma_buf_ptr(c->aux), *down = magma_buf_ptr(c->out);
    float *y = down + (size_t)nu * n;
    fill(x, n, 1.0f);
    fill(shared, n, 1.0f);
    fill(w, nu, 0.5f);
    fill(down, (size_t)nu * n, 1.0f);
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const uint64_t row = (uint64_t)n * sizeof(float);
    const int rc = magma_k_moe_combine(b, n, nu, 1, at(c->out, 0), at(c->aux, 0), at(c->in, row), gate, at(c->in, 0),
                                     at(c->out, nu * row), c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    const float *gw = (const float *)magma_tensor_data(c->m, gt);
    for (int control = 0; control < 2; control++) {
        double g = 0;
        for (uint32_t i = 0; i < n; i++) g += (double)gw[i] * x[i];
        g = 1.0 / (1.0 + exp(-g));
        for (uint32_t i = 0; i < n; i++) {
            float acc = 0;
            for (uint32_t s = 0; s < nu; s++) {
                const uint32_t ws = control && s < 2 ? 1 - s : s;
                acc = (float)(acc + (double)w[ws] * down[(size_t)s * n + i]);
            }
            c->ref[i] = acc + (float)(shared[i] * g);
        }
        if (control) snprintf(what, sizeof what, "control: moe_combine blk.%u, first two weights swapped", il);
        report(c, what, magma_rel_err(y, c->ref, n), control ? -1 : ms, -1, control);
    }
}

// The residual sum on random values: exact.
static void check_add(kc *c) {
    const uint32_t n = 4099;
    const char *what = "add 4099 values";
    float *x1 = magma_buf_ptr(c->in), *x2 = magma_buf_ptr(c->aux), *y = magma_buf_ptr(c->out);
    fill(x1, n, 4.0f);
    fill(x2, n, 4.0f);
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const int rc = magma_k_add(b, n, at(c->in, 0), at(c->aux, 0), at(c->out, 0), c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    for (uint32_t i = 0; i < n; i++) c->ref[i] = x1[i] + x2[i];
    report(c, what, magma_rel_err(y, c->ref, n), ms, -1, 0);
}

// Strided row copies on random values, exact: 4 rows of 2047 values, read 2047 apart, into rows
// 4096 apart from value 2048, then one row repeated (x_stride 0) into the gaps from value 0, as the MTP
// draft's concatenated input takes them. A kernel argument's offset must be 16-byte aligned, a
// stride need not.
static void check_copy_rows(kc *c) {
    const uint32_t n = 2047, rows = 4, half = 2048, ys = 2 * half;  // the 4 input rows inside IN_LEN
    const char *what = "copy_rows 4 of 2047 values, then one repeated";
    float *x = magma_buf_ptr(c->in), *e = magma_buf_ptr(c->aux), *y = magma_buf_ptr(c->out);
    fill(x, (size_t)rows * n, 4.0f);
    fill(e, n, 4.0f);
    memset(y, 0, (size_t)rows * ys * sizeof(float));
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const int rc = magma_k_copy_rows(b, n, rows, at(c->in, 0), n, at(c->out, (uint64_t)half * sizeof(float)), ys, c->err,
                                   sizeof c->err) ||
                   magma_k_copy_rows(b, n, rows, at(c->aux, 0), 0, at(c->out, 0), ys, c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    uint64_t n_diff = 0;
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t i = 0; i < n; i++)
            n_diff += y[(size_t)r * ys + i] != e[i] || y[(size_t)r * ys + half + i] != x[(size_t)r * n + i];
    report_exact(c, what, n_diff, (uint64_t)rows * ys, 0);
}

// Rotary of adjacent pairs (2i, 2i + 1), the wrong layout: a planted defect, for a control only.
static void rope_adjacent(float *x, uint32_t n_rot, double base, uint32_t pos) {
    for (uint32_t i = 0; i < n_rot / 2; i++) {
        const double theta = pos * pow(base, -2.0 * i / n_rot);
        const double cs = cos(theta), sn = sin(theta), x0 = x[2 * i], x1 = x[2 * i + 1];
        x[2 * i] = (float)(x0 * cs - x1 * sn);
        x[2 * i + 1] = (float)(x0 * sn + x1 * cs);
    }
}

// head_norm_rope with layer il's q_norm on the query heads, laid out as the query projection lays
// them (query then gate, 2 * head_dim apart), at position pos: the f32 output against
// magma_ref_rms_norm and magma_ref_rope, the f16 output exactly the f32 output rounded. With control,
// also the reference with adjacent pairs, which must fail.
static void check_head_norm_rope(kc *c, uint32_t il, uint32_t pos, int control) {
    const magma_hparams *hp = &c->m->hp;
    const magma_tensor *t = c->m->layers[il].q_norm;
    const uint32_t hd = hp->head_dim, nh = hp->n_head, stride = 2 * hd, n = nh * hd;
    char what[128];
    snprintf(what, sizeof what, "head_norm_rope %.*s %u heads at position %u", (int)t->name.len, t->name.ptr, nh,
             pos);
    if (t->type != MAGMA_T_F32 || t->ne[0] != hd || (uint64_t)nh * stride > IN_LEN || 2ull * n > OUT_LEN) {
        snprintf(c->err, sizeof c->err, "not an f32 vector of %u or too many heads", hd);
        return fail(c, what);
    }
    magma_arg w;
    if (tensor_arg(c, t, &w) != 0) return fail(c, what);
    float *x = magma_buf_ptr(c->in), *y = magma_buf_ptr(c->out);
    const _Float16 *y16 = (const _Float16 *)(y + n);  // the f16 output, after the f32 one
    fill(x, (size_t)nh * stride, 3.0f);
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const float base = (float)hp->rope_freq_base, eps = (float)hp->rms_eps;
    int rc = magma_k_head_norm_rope(b, hd, nh, 1, stride, hd, hp->rope_dims, pos, base, eps, 0, at(c->in, 0), w,
                                  at(c->out, 0), c->err, sizeof c->err);
    if (rc == 0)
        rc = magma_k_head_norm_rope(b, hd, nh, 1, stride, hd, hp->rope_dims, pos, base, eps, 1, at(c->in, 0), w,
                                  at(c->out, (uint64_t)n * sizeof(float)), c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    const float *qn = (const float *)magma_tensor_data(c->m, t);
    for (uint32_t h = 0; h < nh; h++) {
        magma_ref_rms_norm(x + (size_t)h * stride, qn, hd, hp->rms_eps, c->ref + (size_t)h * hd);
        magma_ref_rope(c->ref + (size_t)h * hd, hp->rope_dims, hp->rope_freq_base, pos);
    }
    report(c, what, magma_rel_err(y, c->ref, n), ms, -1, 0);

    uint32_t differ = 0;
    for (uint32_t i = 0; i < n; i++) differ += (_Float16)y[i] != y16[i];
    snprintf(what, sizeof what, "head_norm_rope f16 output: %u of %u differ from the f32 rounded", differ, n);
    report(c, what, differ ? INFINITY : 0, -1, -1, 0);

    if (!control) return;
    for (uint32_t h = 0; h < nh; h++) {
        magma_ref_rms_norm(x + (size_t)h * stride, qn, hd, hp->rms_eps, c->ref + (size_t)h * hd);
        rope_adjacent(c->ref + (size_t)h * hd, hp->rope_dims, hp->rope_freq_base, pos);
    }
    snprintf(what, sizeof what, "control: reference rotating adjacent pairs, position %u", pos);
    report(c, what, magma_rel_err(y, c->ref, n), -1, -1, 1);
}

// kv_to_q8_0, exact: 3 tokens of random keys and of values into q8_0 blocks, against q8_block
// byte for byte; one block of keys all zeros (step 0) and one value past the step's f16 range
// (step 65504, its cell clamped). The control's reference cuts toward zero and must differ. With v4
// (kv_to_q8_0_v4) the values against q8_v4_block, one value block all zeros too, and the control
// shifts the values' levels by one.
static void check_kv_to_q8(kc *c, int v4) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t n = 3 * hp->n_head_kv * hp->head_dim, nb = n / MAGMA_Q8_BLOCK;
    const uint64_t bytes = magma_k_q8_bytes(n), v_off = align256(bytes);
    char what[128];
    snprintf(what, sizeof what, "kv_to_q8_0%s %u blocks of keys and of values", v4 ? "_v4" : "", nb);
    if (n % MAGMA_Q8_BLOCK || n > IN_LEN || v_off + bytes > OUT_LEN * sizeof(float)) {
        snprintf(c->err, sizeof c->err, "3 tokens' keys not whole blocks of %d, or over the check's buffers",
                 MAGMA_Q8_BLOCK);
        return fail(c, what);
    }
    float *src[2] = {magma_buf_ptr(c->in), magma_buf_ptr(c->aux)};
    uint8_t *y = magma_buf_ptr(c->out);
    fill(src[0], n, 1.0f);
    fill(src[1], n, 1.0f);
    memset(src[0] + MAGMA_Q8_BLOCK, 0, MAGMA_Q8_BLOCK * sizeof(float));
    if (v4) memset(src[1] + 2 * MAGMA_Q8_BLOCK, 0, MAGMA_Q8_BLOCK * sizeof(float));
    src[1][5] = 1.0e7f;
    memset(y, 0xa5, v_off + bytes);  // a block the kernel skips cannot match
    magma_batch *b = begin(c);
    double ms;
    if (!b) return fail(c, what);
    const int rc = magma_k_kv_to_q8_0(b, nb, at(c->in, 0), at(c->aux, 0), at(c->out, 0), at(c->out, v_off), v4,
                                      c->err, sizeof c->err);
    if (finish(c, b, rc, &ms) != 0) return fail(c, what);
    for (int pass = 0; pass < 2; pass++) {
        uint64_t n_diff = 0;
        for (int side = 0; side < 2; side++)
            for (uint32_t i = 0; i < nb; i++) {
                uint8_t blk[MAGMA_Q8_BLOCK_BYTES];
                if (v4 && side)
                    q8_v4_block(src[side] + (size_t)i * MAGMA_Q8_BLOCK, pass, blk);
                else
                    q8_block(src[side] + (size_t)i * MAGMA_Q8_BLOCK, pass && !v4, blk, NULL);
                const uint8_t *got = y + (side ? v_off : 0) + (uint64_t)i * MAGMA_Q8_BLOCK_BYTES;
                for (int j = 0; j < MAGMA_Q8_BLOCK_BYTES; j++) n_diff += got[j] != blk[j];
            }
        report_exact(c, !pass  ? what
                        : v4 ? "control: the values' levels shifted by one"
                             : "control: reference cutting toward zero",
                     n_diff, 2 * bytes, pass);
    }
}

#define FA_REF_HEAD 256  // query values the reference side holds per head; the kernel takes 256 only
// The sparse case as Qwen4's indexer: the best 512 pools of 4 cells and an unfinished pool's tail,
// at most 2,051 cells.
#define FA_SPARSE_POOL 4
#define FA_SPARSE_TOP 512

// Flash attention, its reduction and the sigmoid gate from synthetic f16 caches: n_q queries at
// positions pos - n_q + 1 to pos, their heads laid out as the query projection lays them (query
// then gate), each seeing the positions up to its own out of n_kv, pos + 1 rounded up to blocks of
// 32 (64 from 20 queries up, magma_k_flash_attn), the hidden ones holding random values too. Against
// magma_ref_attend from the same f16 values, at MAGMA_CHECK_TOL. With control, also the reference
// without each query's newest position (a causal mask off by one), which must fail. With sparse
// (the first query over FA_SPARSE_TOP whole pools), each query sees only FA_SPARSE_TOP pools picked
// at random among its whole ones, its own, and the cells after its last whole pool up to its own,
// through magma_k_flash_attn_sparse with the index lists built here (a prompt's queries from 2 up);
// its control drops each query's last visible cell from the reference. With sparse 2, the same from
// caches of q8_0 blocks (q8_block) through magma_k_flash_attn_sparse_q8, the reference from the
// halves the blocks decode to.
static void check_flash_attn(kc *c, uint32_t n_q, uint32_t pos, int control, int sparse) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, kv_dim = nkv * hd;
    const int q8 = sparse == 2;
    const uint32_t n_vis = pos + 1, block = n_q >= 20 ? 64 : 32, n_kv = (n_vis + block - 1) / block * block;
    const uint32_t n_pool = n_vis / FA_SPARSE_POOL, n_sel = FA_SPARSE_TOP * FA_SPARSE_POOL + FA_SPARSE_POOL - 1;
    const size_t cells = (size_t)n_kv * kv_dim, q_len = (size_t)n_q * nh * 2 * hd, y_len = (size_t)n_q * nh * hd;
    char what[128];
    snprintf(what, sizeof what, "flash_attn%s + gate %u heads over %u, %u queries, %u of %u positions",
             q8 ? " sparse q8_0" : sparse ? " sparse" : "", nh, nkv, n_q, n_vis, n_kv);
    if (hd > FA_REF_HEAD || y_len > OUT_LEN || n_q == 0 || n_q > n_vis || (q8 && kv_dim % MAGMA_Q8_BLOCK)) {
        snprintf(c->err, sizeof c->err,
                 "heads over %u values, outputs over the check's buffer, queries not 1 to the positions, or q8_0 "
                 "caches of rows not whole blocks",
                 FA_REF_HEAD);
        return fail(c, what);
    }
    if (sparse && (n_vis - (n_q - 1)) / FA_SPARSE_POOL <= FA_SPARSE_TOP) {
        snprintf(c->err, sizeof c->err, "%u whole pools at the first query, not over the %u the sparse case keeps",
                 (n_vis - (n_q - 1)) / FA_SPARSE_POOL, FA_SPARSE_TOP);
        return fail(c, what);
    }
    const uint64_t tmp_one = magma_k_flash_attn_tmp_bytes(1, nh), tmp_blk = n_q >= 20 ? magma_k_flash_attn_blk_bytes(n_q, n_kv) : 0;
    const uint64_t k_off = 0, v_off = align256(cells * 2), mask_off = v_off + align256(cells * 2);
    const uint64_t q_off = mask_off + align256((uint64_t)n_q * n_kv * 2), tmp_off = q_off + align256(q_len * 4);
    const uint64_t idx_off = tmp_off + align256(tmp_one > tmp_blk ? tmp_one : tmp_blk);
    const uint64_t idx_q = magma_k_flash_attn_idx_bytes(1, n_sel);  // one query's list
    magma_buf *kv = magma_buf_new(c->gpu, idx_off + magma_k_flash_attn_idx_bytes(n_q, n_sel));
    float *kf = malloc(cells * sizeof(float)), *vf = malloc(cells * sizeof(float));
    float *scores = malloc(n_vis * sizeof(float));
    uint8_t *vis = sparse ? calloc((size_t)n_q * n_vis, 1) : NULL;  // [n_q][n_vis]
    uint32_t *pools = sparse ? malloc(n_pool * sizeof(uint32_t)) : NULL;
    if (!kv || !kf || !vf || !scores || (sparse && (!vis || !pools))) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        goto out;
    }
    char *base = magma_buf_ptr(kv);
    _Float16 *kh = (_Float16 *)(base + k_off), *vh = (_Float16 *)(base + v_off), *mask = (_Float16 *)(base + mask_off);
    fill(kf, cells, 1.0f);
    fill(vf, cells, 1.0f);
    for (size_t i = 0; q8 && i < cells; i += MAGMA_Q8_BLOCK) {  // the caches as blocks, in the halves' regions
        float kd[MAGMA_Q8_BLOCK], vd[MAGMA_Q8_BLOCK];
        q8_block(kf + i, 0, (uint8_t *)base + k_off + magma_k_q8_bytes(i), kd);
        q8_block(vf + i, 0, (uint8_t *)base + v_off + magma_k_q8_bytes(i), vd);
        memcpy(kf + i, kd, sizeof kd);
        memcpy(vf + i, vd, sizeof vd);
    }
    for (size_t i = 0; !q8 && i < cells; i++) {
        kh[i] = (_Float16)kf[i];
        vh[i] = (_Float16)vf[i];
        kf[i] = (float)kh[i];
        vf[i] = (float)vh[i];
    }
    uint32_t last_vis = pos;  // the sparse control's dropped cell, the last query's
    for (uint32_t r = 0; sparse && r < n_q; r++) {
        // Query r's FA_SPARSE_TOP distinct pools among its whole ones by a partial Fisher-Yates
        // shuffle, then its tail up to its own position.
        uint8_t *vr = vis + (size_t)r * n_vis;
        const uint32_t n_r = n_vis - (n_q - 1 - r), n_pool_r = n_r / FA_SPARSE_POOL;
        for (uint32_t p = 0; p < n_pool_r; p++) pools[p] = p;
        for (uint32_t i = 0; i < FA_SPARSE_TOP; i++) {
            const uint32_t j = i + rand_below(n_pool_r - i), p = pools[j];
            pools[j] = pools[i];
            pools[i] = p;
            for (uint32_t t = p * FA_SPARSE_POOL; t < (p + 1) * FA_SPARSE_POOL; t++) vr[t] = 1;
        }
        for (uint32_t t = n_pool_r * FA_SPARSE_POOL; t < n_r; t++) vr[t] = 1;
        if (r == n_q - 1)
            while (!vr[last_vis]) last_vis--;
    }
    for (uint32_t r = 0; r < n_q; r++) {  // query r sees n_vis - (n_q - 1 - r) positions
        const uint32_t n_r = n_vis - (n_q - 1 - r);
        const uint8_t *vr = sparse ? vis + (size_t)r * n_vis : NULL;
        for (uint32_t t = 0; t < n_kv; t++)
            mask[(size_t)r * n_kv + t] = t < n_r && (!sparse || vr[t]) ? (_Float16)0.0f : (_Float16)-65504.0f;
    }
    for (uint32_t r = 0; sparse && r < n_q; r++) {  // the index lists qsa_list writes: the visible cells in order, then -1
        int32_t *idx = (int32_t *)(base + idx_off + r * idx_q);
        const uint8_t *vr = vis + (size_t)r * n_vis;
        const uint32_t n_idx = (uint32_t)(idx_q / sizeof(int32_t));
        uint32_t j = 0;
        for (uint32_t t = 0; t < n_vis; t++)
            if (vr[t]) idx[j++] = (int32_t)t;
        while (j < n_idx) idx[j++] = -1;
    }
    float *q = (float *)(base + q_off), *y = magma_buf_ptr(c->out);
    fill(q, q_len, 6.0f);  // scores with a standard deviation near 2: a peaked softmax
    const float scale = 1.0f / sqrtf((float)hd);
    // Sparse queries in groups of MAGMA_FA_GQA_G heads get no mask, as the forward gives them: their
    // index lists alone say what each sees.
    const magma_arg smask = nh == nkv * MAGMA_FA_GQA_G ? (magma_arg){NULL, 0} : at(kv, mask_off);
    // A prompt's take the gate in the attention's write as the forward gives it; the others the
    // gate's own launch.
    const int gated = sparse && n_q > 1 && nh == nkv * MAGMA_FA_GQA_G;
    double ms[2];
    for (int run = 0; run < 2; run++) {  // the first run builds the pipelines
        magma_batch *b = begin(c);
        int rc = !b ? -1
                 : q8 ? magma_k_flash_attn_sparse_q8(b, hd, nh, nkv, 2 * hd, n_q, n_kv, n_sel, scale, at(kv, q_off),
                                                     at(kv, k_off), at(kv, v_off), smask, at(kv, idx_off),
                                                     at(kv, tmp_off), at(c->out, 0), gated, c->err, sizeof c->err)
                 : sparse
                     ? magma_k_flash_attn_sparse(b, hd, nh, nkv, 2 * hd, n_q, n_kv, n_sel, scale, at(kv, q_off),
                                               at(kv, k_off), at(kv, v_off), smask, at(kv, idx_off),
                                               at(kv, tmp_off), at(c->out, 0), gated, c->err, sizeof c->err)
                     : magma_k_flash_attn(b, hd, nh, nkv, 2 * hd, n_q, n_kv, scale, at(kv, q_off), at(kv, k_off),
                                        at(kv, v_off), at(kv, mask_off), at(kv, tmp_off), at(c->out, 0), c->err,
                                        sizeof c->err);
        if (rc == 0 && !gated)  // the queries' heads in a row: n_q * nh heads, each gate after its query
            rc = magma_k_sigmoid_mul(b, hd, n_q * nh, 2 * hd, at(c->out, 0), at(kv, q_off + (uint64_t)hd * sizeof(float)),
                                   at(c->out, 0), c->err, sizeof c->err);
        if (!b || finish(c, b, rc, &ms[run]) != 0) {
            fail(c, what);
            goto out;
        }
    }
    for (int pass = 0; pass < (control && n_vis - (n_q - 1) > 1 ? 2 : 1); pass++) {  // the first query keeps one
        for (uint32_t r = 0; sparse && pass == 1 && r < n_q; r++) {  // each query's last visible cell
            uint8_t *vr = vis + (size_t)r * n_vis;
            uint32_t t = n_vis - (n_q - 1 - r) - 1;
            while (!vr[t]) t--;
            vr[t] = 0;
        }
        for (uint32_t r = 0; r < n_q; r++) {
            const uint32_t n_r = n_vis - (n_q - 1 - r);
            const uint8_t *vr = sparse ? vis + (size_t)r * n_vis : NULL;
            for (uint32_t h = 0; h < nh; h++) {
                float qr[FA_REF_HEAD];
                const size_t rh = (size_t)r * nh + h;
                const float *qh = q + rh * 2 * hd;
                for (uint32_t i = 0; i < hd; i++) qr[i] = (float)(_Float16)qh[i];  // FA reads Q as f16
                const size_t kvh = h / (nh / nkv);
                magma_ref_attend(qr, qh + hd, kf + kvh * hd, vf + kvh * hd, kv_dim, sparse ? n_r : n_r - (uint32_t)pass,
                               vr, hd, 1.0 / sqrt(hd), scores, c->ref + rh * hd);
            }
        }
        if (pass == 0) {
            report(c, what, magma_rel_err(y, c->ref, y_len), ms[0], ms[1], 0);
        } else {
            if (sparse && n_q > 1)
                snprintf(what, sizeof what, "control: reference without each query's last visible cell, %u queries",
                         n_q);
            else if (sparse)
                snprintf(what, sizeof what, "control: reference without visible position %u", last_vis);
            else
                snprintf(what, sizeof what, "control: reference without each query's newest position, %u queries",
                         n_q);
            report(c, what, magma_rel_err(y, c->ref, y_len), -1, -1, 1);
        }
    }
out:
    free(pools);
    free(vis);
    free(scores);
    free(vf);
    free(kf);
    if (kv) magma_buf_free(kv);
}

static void ct_had_ref(uint32_t n, uint32_t n_vec, const float *x, const uint16_t *sign, float *y);
static int is_exl3(const magma_layer *L) { return L->exl3[MAGMA_EXL3_SU] != NULL; }

// The routed experts of an EXL3 layer il for n_tok tokens: a decode step's launches to 8 tokens, or the
// prompt's. Each token takes a different expert a slot; slot s's is shared by s + 1 tokens in a row, so
// runs of every length up to a step's tokens are met, and slot 0's by all of a prompt's, more than a tile
// holds. The experts sit in shuffled slots, but one with none: zeros in a decode step, its rows left as
// they were in a prompt. The reference is the whole chain on the CPU (magma_exl3_matvec), the prompt's
// rounding its turned inputs to half as the kernels do. With control, two results that must not match: with one
// word of a down product's codes changed, and against the scales of the experts' slots in place of their
// own. With b3, every other expert drawn is one of those held at 3 bits beside the layer's (b3.h), read from b3's
// pools by its slot below -1, and the word changed is one of theirs.
static void check_exl3(kc *c, uint32_t il, uint32_t n_tok, int prompt, int control, const magma_b3 *b3) {
    const magma_hparams *hp = &c->m->hp;
    const magma_layer *L = magma_layer_at(c->m, il);
    const uint32_t ne = hp->n_expert, nu = hp->n_expert_used, n = hp->n_embd, ff = hp->n_ff_exp;
    const uint64_t eb = L->expert_bytes[MAGMA_PROJ_GATE], n_ent = (uint64_t)n_tok * nu, n_out = n_ent * n;
    const uint32_t vsize = prompt ? 2 : 4;
    char what[128];
    const uint32_t bits = magma_exl3_bits(L->exps[0]->type);
    snprintf(what, sizeof what, "exl3 %s blk.%u at %u bits%s, %u of %u experts by %u", prompt ? "prompt" : "step", il, bits,
             b3 ? " and 3" : "", nu, ne, n_tok);
    uint32_t n_draw = 0;
    for (uint32_t s = 0; s < nu; s++) n_draw += prompt && s == 0 ? 1 : (n_tok + s) / (s + 1);
    if (prompt) n_draw = 3 * nu;
    if (n_draw < 2 || n_draw > ne) {
        snprintf(c->err, sizeof c->err, "%u experts to draw", n_draw);
        return fail(c, what);
    }
    enum { X, XR, IDS, RUNS, TABLE, G, Y, POOL, N_BUF = POOL + MAGMA_N_PROJ };
    const uint64_t scratch = magma_k_matmul_id_scratch_bytes(n_tok, nu, ne), runs = magma_k_moe_runs_bytes();
    const uint64_t len[N_BUF] = {(uint64_t)n_tok * n * 4, (uint64_t)n_tok * n * vsize, n_ent * 4,
                                 scratch > runs ? scratch : runs, ne * 4ull, n_ent * ff * vsize, n_out * 4,
                                 n_draw * eb, n_draw * eb, n_draw * eb};
    magma_buf *buf[N_BUF];
    int rc = 0;
    for (int k = 0; k < N_BUF; k++) rc |= !(buf[k] = magma_buf_new(c->gpu, len[k]));
    const uint32_t wide = n > ff ? n : ff;
    uint16_t *ones = malloc(wide * sizeof *ones);
    float *ref = malloc(n_out * sizeof *ref), *t = malloc(4ull * wide * sizeof *t);
    int32_t *drawn = malloc(n_ent * sizeof *drawn);
    // Every layer's entries of b3's experts, -2 less their place, or -1.
    int32_t *held = malloc((size_t)hp->n_layer * ne * sizeof *held), *held_il = held + (size_t)il * ne;
    if (rc || !ones || !ref || !t || !drawn || !held) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        goto out;
    }
    for (uint32_t i = 0; i < hp->n_layer * ne; i++) held[i] = -1;
    if (b3) magma_b3_mark(b3, held, 1);
    for (uint32_t i = 0; i < wide; i++) ones[i] = 0x3c00;
    float *x = magma_buf_ptr(buf[X]), *y = magma_buf_ptr(buf[Y]);
    int32_t *ids = magma_buf_ptr(buf[IDS]), *slot = magma_buf_ptr(buf[TABLE]);
    fill(x, (size_t)n_tok * n, 1.0f);

    uint32_t perm[MAGMA_ROUTE_MAX_EXPERTS], slot_of[MAGMA_ROUTE_MAX_EXPERTS];
    for (uint32_t e = 0; e < ne; e++) perm[e] = e, slot[e] = -1;
    for (uint32_t k = 0; k < n_draw; k++) {
        uint32_t j = k + rand_below(ne - k);
        for (uint32_t tries = k; b3 && tries < ne && (held_il[perm[j]] < -1) != (k & 1); tries++) j = j + 1 < ne ? j + 1 : k;
        const uint32_t v = perm[j];
        perm[j] = perm[k], perm[k] = v;
        slot_of[k] = k;
    }
    for (uint32_t s = n_draw - 1; s > 0; s--) {
        const uint32_t j = rand_below(s + 1), v = slot_of[j];
        slot_of[j] = slot_of[s], slot_of[s] = v;
    }
    for (uint32_t k = 0; k < n_tok; k++)
        for (uint32_t s = 0, first = 0; s < nu; s++) {
            const uint64_t at = (uint64_t)k * nu + (s + k) % nu;
            // A prompt's token takes the first drawn and nu - 1 in a row of the others.
            drawn[at] = !prompt ? (int32_t)(first + k / (s + 1)) : s == 0 ? 0 : (int32_t)(1 + (k * 5 + s) % (n_draw - 1));
            ids[at] = (int32_t)perm[drawn[at]];
            first += (n_tok + s) / (s + 1);
        }
    const uint32_t missing = (uint32_t)drawn[1 % nu];  // of token 0's second entry
    for (uint32_t k = 0; k < n_draw; k++) {
        if (k != missing) slot[perm[k]] = held_il[perm[k]] < -1 ? held_il[perm[k]] : (int32_t)slot_of[k];
        for (int p = 0; p < MAGMA_N_PROJ; p++)
            memcpy((uint8_t *)magma_buf_ptr(buf[POOL + p]) + slot_of[k] * eb,
                   (const uint8_t *)magma_tensor_data(c->m, L->exps[p]) + perm[k] * eb, eb);
    }
    magma_k_exl3 m = {.bits = bits, .n_embd = n, .n_ff = ff, .n_expert = ne, .n_used = nu, .n_slot = n_draw, .expert_bytes = eb,
                      .gate = at(buf[POOL + MAGMA_PROJ_GATE], 0), .up = at(buf[POOL + MAGMA_PROJ_UP], 0),
                      .down = at(buf[POOL + MAGMA_PROJ_DOWN], 0), .slots = at(buf[TABLE], 0)};
    magma_arg *const scale[] = {&m.su, &m.sv_gate, &m.sv_up, &m.su_down, &m.sv_down};
    const uint16_t *sc[MAGMA_EXL3_N] = {0};
    for (int k = MAGMA_EXL3_SU; k < MAGMA_EXL3_N; k++) {
        if (tensor_arg(c, L->exl3[k], scale[k - MAGMA_EXL3_SU]) != 0) {
            fail(c, what);
            goto out;
        }
        sc[k] = (const uint16_t *)(const void *)magma_tensor_data(c->m, L->exl3[k]);
    }
    uint32_t *word = (uint32_t *)((uint8_t *)magma_buf_ptr(buf[POOL + MAGMA_PROJ_DOWN]) + slot_of[drawn[0]] * eb) + 77;
    if (b3) {
        uint64_t i = 0;
        while (i < n_ent && slot[ids[i]] >= -1) i++;
        if (i == n_ent || !magma_b3_pools(b3, il, m.three)) {
            snprintf(c->err, sizeof c->err, "no expert at 3 bits drawn");
            fail(c, what);
            goto out;
        }
        const magma_arg down = m.three[MAGMA_PROJ_DOWN];
        word = (uint32_t *)((uint8_t *)magma_buf_ptr(down.buf) + down.offset + (uint64_t)(-2 - slot[ids[i]]) * (eb * 3 / 2)) + 77;
    }
    // What the kernels leave of the missing expert: zeros, or the priming.
    const float left = prompt ? 7.0f : 0.0f;
    for (int by_slot = control; by_slot >= 0; by_slot--) {  // the control's reference first, on ref
        for (int run = 0; run < (by_slot ? 1 : 1 + control); run++) {  // then the right one's twice
            if (run) *word = ~*word;
            for (uint64_t i = 0; i < n_out; i++) y[i] = 7.0f;
            magma_batch *b = begin(c);
            const magma_arg xr = at(buf[XR], 0), id = at(buf[IDS], 0), r = at(buf[RUNS], 0), g = at(buf[G], 0),
                            out = at(buf[Y], 0);
            rc = !b || magma_k_exl3_in(b, &m, n_tok, prompt, at(buf[X], 0), xr, c->err, sizeof c->err) ||
                 (prompt ? magma_k_matmul_id_map(b, n_tok, nu, ne, id, r, c->err, sizeof c->err) ||
                               magma_k_exl3_prompt(b, &m, n_tok, xr, r, g, out, c->err, sizeof c->err)
                         : (n_tok > 1 && magma_k_moe_runs(b, MAGMA_T_EXL3, n, ff, ne, nu, n_tok, id, r, c->err, sizeof c->err)) ||
                               magma_k_exl3_step(b, &m, n_tok, xr, id, r, g, out, c->err, sizeof c->err));
            double ms;
            if (!b || finish(c, b, rc, &ms) != 0) {
                fail(c, what);
                goto out;
            }
            if (run) *word = ~*word;
            for (uint64_t i = 0; i < n_ent && !run; i++) {
                const uint32_t e = by_slot ? slot_of[drawn[i]] : (uint32_t)ids[i];
                const uint64_t at = (uint64_t)ids[i] * eb;
                float *r0 = ref + i * n, *in = t, *gate = t + wide, *up = t + 2 * wide, *turned = t + 3 * wide;
                if ((uint32_t)drawn[i] == missing) {
                    for (uint32_t j = 0; j < n; j++) r0[j] = left;
                    continue;
                }
                // The expert's codes and its own scales: gate out, up out, down in, down out.
                const uint8_t *code[MAGMA_N_PROJ], *own[] = {
                    (const uint8_t *)(sc[MAGMA_EXL3_SV_GATE] + (uint64_t)e * ff), (const uint8_t *)(sc[MAGMA_EXL3_SV_UP] + (uint64_t)e * ff),
                    (const uint8_t *)(sc[MAGMA_EXL3_SU_DOWN] + (uint64_t)e * ff), (const uint8_t *)(sc[MAGMA_EXL3_SV_DOWN] + (uint64_t)e * n)};
                for (int p = 0; p < MAGMA_N_PROJ; p++) code[p] = (const uint8_t *)magma_tensor_data(c->m, L->exps[p]) + at;
                uint32_t its_bits = bits;
                if (slot[ids[i]] < -1) {
                    const uint64_t place = (uint64_t)(-2 - slot[ids[i]]);
                    const uint8_t *s3 = (const uint8_t *)magma_tensor_data(c->m, L->b3[MAGMA_B3_SCALES]) + place * (3 * ff + n) * 2;
                    its_bits = 3;
                    for (int p = 0; p < MAGMA_N_PROJ; p++)
                        code[p] = (const uint8_t *)magma_tensor_data(c->m, L->b3[MAGMA_B3_GATE + p]) + place * (eb * 3 / 2);
                    for (int k = 0; k < 4; k++) own[k] = s3 + (uint64_t)k * ff * 2;
                }
                const uint8_t *su = (const uint8_t *)sc[MAGMA_EXL3_SU];
                memcpy(in, x + i / nu * n, n * sizeof(float));
                if (prompt) {  // the turned input rounded, turned back: H is its own inverse
                    ct_had_ref(n, 1, in, sc[MAGMA_EXL3_SU], turned);
                    for (uint32_t j = 0; j < n; j++) turned[j] = to_half(turned[j]);
                    ct_had_ref(n, 1, turned, ones, in);
                    su = (const uint8_t *)ones;
                }
                rc = magma_exl3_matvec(code[MAGMA_PROJ_GATE], its_bits, su, own[0], n, ff, in, gate) ||
                     magma_exl3_matvec(code[MAGMA_PROJ_UP], its_bits, su, own[1], n, ff, in, up);
                magma_ref_swiglu(gate, up, ff, gate);
                su = own[2];
                if (prompt) {
                    ct_had_ref(ff, 1, gate, (const uint16_t *)(const void *)su, turned);
                    for (uint32_t j = 0; j < ff; j++) turned[j] = to_half(turned[j]);
                    ct_had_ref(ff, 1, turned, ones, gate);
                    su = (const uint8_t *)ones;
                }
                if (rc || magma_exl3_matvec(code[MAGMA_PROJ_DOWN], its_bits, su, own[3], ff, n, gate, r0)) {
                    snprintf(c->err, sizeof c->err, "out of memory");
                    fail(c, what);
                    goto out;
                }
            }
            char name[128];
            if (by_slot || run)
                snprintf(name, sizeof name, "control: %s, %s", what, run ? "a changed code word" : "scales by slot");
            // The prompt's products sum in half: their RMS error is 4e-5 to 7e-5 at 2 bits and at 3, and the worst
            // of a million values reaches 1.3e-3 on an expert of large outputs. A changed code word gives 1e-2.
            report_within(c, by_slot || run ? name : what, magma_rel_err(y, ref, n_out), prompt ? 2 * TOL : TOL,
                          by_slot || run ? -1 : ms, -1, by_slot || run);
        }
    }
    c->covered |= type_bit(L->exps[0]->type);
out:
    for (int k = 0; k < N_BUF; k++) magma_buf_free(buf[k]);
    free(ones);
    free(ref);
    free(t);
    free(drawn);
    free(held);
}

// Layer il's experts by runs (magma_k_moe_runs) for n_tok tokens against a launch a pair, where its
// gates and ups, and its downs, have them: slot s's experts are shared by s + 1 tokens, one of token
// 0's has no slot. The rows of a run of one pair must be bit for bit those launches', the others'
// within 1e-5 of their RMS. With control, a changed code word of a shared expert must show.
static void check_runs(kc *c, uint32_t il, uint32_t n_tok, int control) {
    const magma_hparams *hp = &c->m->hp;
    const magma_layer *L = magma_layer_at(c->m, il);
    const uint32_t ne = hp->n_expert, nu = hp->n_expert_used, n_ent = n_tok * nu;
    const magma_tensor *g = L->exps[MAGMA_PROJ_GATE], *u = L->exps[MAGMA_PROJ_UP], *d = L->exps[MAGMA_PROJ_DOWN];
    char what[128], name[160];
    uint32_t n_draw = 0;
    for (uint32_t s = 0; s < nu; s++) n_draw += (n_tok + s) / (s + 1);
    for (int down = 0; down < 2; down++) {
        const magma_tensor *t = down ? d : g;
        const uint32_t ncols = (uint32_t)t->ne[0], nrows = (uint32_t)t->ne[1];
        const uint64_t eb = L->expert_bytes[down ? MAGMA_PROJ_DOWN : MAGMA_PROJ_GATE], n_y = (uint64_t)n_ent * nrows,
                       n_x = (uint64_t)(down ? n_ent : n_tok) * ncols;
        if (!magma_k_moe_runs_has(t->type, ncols, nrows) ||
            (!down && (u->type != g->type || u->ne[0] != g->ne[0] || u->ne[1] != g->ne[1])))
            continue;
        snprintf(what, sizeof what, "runs %s x%u %s blk.%u", down ? "down" : "swiglu", n_tok, magma_type_name(t->type), il);
        enum { X, IDS, TABLE, RUNS, Y, ONE, W, WU, N_BUF };
        const uint64_t len[N_BUF] = {n_x * 4, n_ent * 4ull, ne * 4ull, magma_k_moe_runs_bytes(), n_y * 4, n_y * 4,
                                     n_draw * eb, n_draw * eb};
        magma_buf *buf[N_BUF];
        int rc = n_draw > ne;
        for (int k = 0; k < N_BUF; k++) rc |= !(buf[k] = magma_buf_new(c->gpu, len[k]));
        if (rc) {
            snprintf(c->err, sizeof c->err, "out of memory, or %u experts to draw", n_draw);
            fail(c, what);
            goto next;
        }
        fill(magma_buf_ptr(buf[X]), (size_t)n_x, 1.0f);
        int32_t *ids = magma_buf_ptr(buf[IDS]), *slot = magma_buf_ptr(buf[TABLE]);
        for (uint32_t e = 0; e < ne; e++) slot[e] = -1;
        for (uint32_t k = 0; k < n_draw; k++) {
            const uint32_t e = (k * 5 + 3) % ne;
            slot[e] = (int32_t)(n_draw - 1 - k);
            memcpy((uint8_t *)magma_buf_ptr(buf[W]) + slot[e] * eb, (const uint8_t *)magma_tensor_data(c->m, t) + e * eb, eb);
            if (!down) memcpy((uint8_t *)magma_buf_ptr(buf[WU]) + slot[e] * eb, (const uint8_t *)magma_tensor_data(c->m, u) + e * eb, eb);
        }
        for (uint32_t k = 0; k < n_tok; k++)
            for (uint32_t s = 0, first = 0; s < nu; first += (n_tok + s) / (s + 1), s++)
                ids[k * nu + (s + k) % nu] = (int32_t)(((first + k / (s + 1)) * 5 + 3) % ne);
        const int32_t shared = ids[(nu - 1) % nu];  // token 0's last, of nu tokens at most
        slot[ids[nu > 2 ? 2 : 0]] = -1;
        const float *y = magma_buf_ptr(buf[Y]), *one = magma_buf_ptr(buf[ONE]);
        for (int run = 0; run < 1 + control; run++) {
            uint16_t *word = (uint16_t *)((uint8_t *)magma_buf_ptr(buf[W]) + slot[shared] * eb) + 101;
            for (uint64_t i = 0; i < n_y; i++) ((float *)magma_buf_ptr(buf[Y]))[i] = 7.0f;
            double ms = -1;
            for (int by_runs = 0; by_runs < 2; by_runs++) {
                if (run && by_runs) *word = (uint16_t)~*word;
                magma_batch *b = begin(c);
                const magma_arg wu = at(buf[WU], 0), id = at(buf[IDS], 0), list = at(buf[RUNS], 0);
                rc = !b ||
                     (by_runs ? magma_k_moe_runs(b, t->type, hp->n_embd, hp->n_ff_exp, ne, nu, n_tok, id, list, c->err,
                                                 sizeof c->err) ||
                                    magma_k_matvec_id_runs(b, t->type, ncols, nrows, n_draw, eb, nu, n_tok, at(buf[W], 0),
                                                           down ? NULL : &wu, at(buf[X], 0), id, list, at(buf[TABLE], 0), ne,
                                                           at(buf[Y], 0), c->err, sizeof c->err)
                      : down  ? magma_k_matvec_id(b, t->type, ncols, nrows, n_draw, eb, nu, n_tok, 0, at(buf[W], 0),
                                                  at(buf[X], 0), id, at(buf[TABLE], 0), ne, at(buf[ONE], 0), c->err,
                                                  sizeof c->err)
                              : magma_k_matvec_id_swiglu(b, t->type, t->type, ncols, nrows, n_draw, eb, eb, nu, n_tok,
                                                         at(buf[W], 0), wu, at(buf[X], 0), id, at(buf[TABLE], 0), ne,
                                                         at(buf[ONE], 0), c->err, sizeof c->err));
                rc = !b || finish(c, b, rc, &ms) != 0;
                if (run && by_runs) *word = (uint16_t)~*word;
                if (rc) {
                    fail(c, what);
                    goto next;
                }
            }
            uint64_t n_one = 0, differ = 0;
            double worst = 0;
            for (uint32_t i = 0; i < n_ent; i++) {
                uint32_t same = 0;
                for (uint32_t k = 0; k < n_ent; k++) same += ids[k] == ids[i];
                const float *a = one + (uint64_t)i * nrows, *b = y + (uint64_t)i * nrows;
                const double rel = slot[ids[i]] < 0 ? (double)count_diff(a, b, nrows) : magma_rel_err(b, a, nrows);
                if (rel > worst || rel != rel) worst = rel;
                if (same == 1) n_one += nrows, differ += count_diff(a, b, nrows);
            }
            if (run) {
                snprintf(name, sizeof name, "control: %s, a changed code word", what);
                report(c, name, worst * 100, -1, -1, 1);
                continue;
            }
            report(c, what, worst * 100, ms, -1, 0);  // the check's tolerance is 1e-3
            snprintf(name, sizeof name, "%s, the experts of one token", what);
            if (n_one) report_exact(c, name, differ, n_one, 0);
        }
    next:
        for (int k = 0; k < N_BUF; k++) magma_buf_free(buf[k]);
    }
}

static void check_exl3_layer(kc *c, uint32_t il, int control, const magma_b3 *b3) {
    for (uint32_t n = 1; n <= MAGMA_MVTIME_MAX_TOK; n++) check_exl3(c, il, n, 0, control && n <= 2, b3);
    check_exl3(c, il, 5, 1, 0, b3);
    check_exl3(c, il, 70, 1, control, b3);
}

// The layers at 2 bits with experts at 3 beside them: of each kind, the one with the most.
static void check_exl3_beside(kc *c) {
    const uint32_t n = magma_b3_count(c->m);
    if (!n) return;
    magma_b3 *b3 = magma_b3_new(c->gpu, c->m, n, c->err, sizeof c->err);
    if (!b3) {
        fail(c, "exl3 experts at 3 bits beside 2");
        return;
    }
    for (int k = 0; k < 2; k++) {
        uint64_t most = 0;
        uint32_t at = 0;
        for (uint32_t il = 0; il < c->m->hp.n_layer; il++) {
            const magma_layer *L = &c->m->layers[il];
            const magma_tensor *t = L->b3[MAGMA_B3_IDS];
            if ((L->kind == MAGMA_LAYER_ATTENTION) == k && t && t->ne[1] > most) most = t->ne[1], at = il;
        }
        if (most) check_exl3_layer(c, at, 1, b3);
    }
    magma_b3_free(b3);
}

static int cmp_double(const void *a, const void *b);

#define STEPS_REPS 8  // launches per timed batch of a draft's verification, so the commit's own cost spreads over them
#define STEPS_RUNS 5  // timed batches, the median taken

// Builds, for timing or checking, the n_q queries alone (mode 0: query r through magma_k_flash_attn
// or _sparse, the first n_dense the former, over its own blocks and mask row, into y at r * y_q), all
// together through
// magma_k_flash_attn_steps (mode 1, into y + n_q * y_q) or in one plain launch (mode 2, into
// y + 2 * n_q * y_q), reps times over. With q8 the sparse reads take the q8_0 caches at off[6] and
// off[7] (magma_k_flash_attn_steps_q8, _sparse_q8), the dense ones the halves as ever. Mode 3: mode
// 1 with the gate into y + 3 * n_q * y_q; mode 4: mode 1's results through
// magma_k_sigmoid_mul into y + 4 * n_q * y_q.
static int fa_steps_add(magma_batch *b, kc *c, int mode, int reps, uint32_t n_q, uint32_t pos, uint32_t n_kv,
                        uint32_t n_sel, uint32_t n_dense, int q8, magma_buf *kv, const uint64_t off[8], char *err,
                        size_t err_len) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv;
    const float scale = 1.0f / sqrtf((float)hd);
    const uint64_t q_row = (uint64_t)nh * 2 * hd * sizeof(float), y_q = (uint64_t)nh * hd * sizeof(float);
    const uint64_t i_q = magma_k_flash_attn_idx_bytes(1, n_sel ? n_sel : 1);
    const magma_arg k = at(kv, off[0]), v = at(kv, off[1]), q = at(kv, off[4]), tmp = at(kv, off[5]);
    const magma_arg kq = at(kv, off[6]), vq = at(kv, off[7]);
    for (int rep = 0; rep < reps; rep++) {
        if (mode == 1 || mode == 3) {
            const int gated = mode == 3;
            const magma_arg mask = at(kv, off[2]), idx = at(kv, off[3] + (uint64_t)n_q * n_kv * 2),
                            y = at(c->out, (gated ? 3 : 1) * n_q * y_q);
            if (q8 ? magma_k_flash_attn_steps_q8(b, hd, nh, nkv, 2 * hd, n_q, pos, n_kv, n_sel, n_dense, scale, q, k, v,
                                                 kq, vq, mask, idx, tmp, y, gated, err, err_len)
                   : magma_k_flash_attn_steps(b, hd, nh, nkv, 2 * hd, n_q, pos, n_kv, n_sel, n_dense, scale, q, k, v,
                                              mask, idx, tmp, y, gated, err, err_len))
                return -1;
            continue;
        }
        if (mode == 4) {
            if (magma_k_sigmoid_mul(b, hd, n_q * nh, 2 * hd, at(c->out, n_q * y_q), at(kv, off[4] + hd * sizeof(float)),
                                  at(c->out, 4 * n_q * y_q), err, err_len))
                return -1;
            continue;
        }
        if (mode == 2) {
            const magma_arg mask = at(kv, off[2]), idx = at(kv, off[3] + (uint64_t)n_q * n_kv * 2),
                          y = at(c->out, 2 * n_q * y_q);
            if (q8 ? magma_k_flash_attn_sparse_q8(b, hd, nh, nkv, 2 * hd, n_q, n_kv, n_sel, scale, q, kq, vq, mask, idx,
                                                  tmp, y, 0, err, err_len)
                : n_sel ? magma_k_flash_attn_sparse(b, hd, nh, nkv, 2 * hd, n_q, n_kv, n_sel, scale, q, k, v, mask, idx,
                                                tmp, y, 0, err, err_len)
                      : magma_k_flash_attn(b, hd, nh, nkv, 2 * hd, n_q, n_kv, scale, q, k, v, mask, tmp, y, err,
                                         err_len))
                return -1;
            continue;
        }
        for (uint32_t r = 0; r < n_q; r++) {
            const uint32_t n_kv_r = (pos + r) / 32 * 32 + 32;
            const magma_arg qr = at(kv, off[4] + r * q_row), mr = at(kv, off[3] + (uint64_t)r * n_kv * 2),
                          ir = at(kv, off[3] + (uint64_t)n_q * n_kv * 2 + r * i_q), yr = at(c->out, r * y_q);
            const int sp = n_sel && r >= n_dense;
            if (sp && q8 ? magma_k_flash_attn_sparse_q8(b, hd, nh, nkv, 2 * hd, 1, n_kv_r, n_sel, scale, qr, kq, vq, mr,
                                                        ir, tmp, yr, 0, err, err_len)
                : sp ? magma_k_flash_attn_sparse(b, hd, nh, nkv, 2 * hd, 1, n_kv_r, n_sel, scale, qr, k, v, mr, ir, tmp,
                                                 yr, 0, err, err_len)
                     : magma_k_flash_attn(b, hd, nh, nkv, 2 * hd, 1, n_kv_r, scale, qr, k, v, mr, tmp, yr, err,
                                          err_len))
                return -1;
        }
    }
    return 0;
}

// The draft verification's attention: n_q queries at positions pos to
// pos + n_q - 1 over synthetic f16 caches through magma_k_flash_attn_steps, against each query alone
// through magma_k_flash_attn (or _sparse) over its own blocks and its own mask row, bit for bit. The
// hidden cells hold random values too. Sparse: each query sees FA_SPARSE_TOP pools picked at random
// among its whole ones and its unfinished pool's tail, listed as qsa_list lists them. With control,
// the same queries in one plain launch (one workgroup each, no reduction) must differ from the
// lone ones. With timing, the median batch of STEPS_REPS launches of each, per launch. With n_dense,
// a sparse step's first n_dense queries see every cell up to their own, as before qwen4exp's first
// sparse position. With sparse 2, the sparse rows of the step and of the lone queries read the
// same cells as q8_0 blocks (the 8-bit KV cache), the dense ones the halves.
static void check_fa_steps(kc *c, uint32_t n_q, uint32_t pos, int sparse, uint32_t n_dense, int control, int timing) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, kv_dim = nkv * hd;
    const uint32_t n_kv = (pos + n_q - 1) / 32 * 32 + 32;
    const uint32_t n_sel = sparse ? FA_SPARSE_TOP * FA_SPARSE_POOL + FA_SPARSE_POOL - 1 : 0;
    const size_t cells = (size_t)n_kv * kv_dim, q_len = (size_t)n_q * nh * 2 * hd, y_len = (size_t)n_q * nh * hd;
    const int q8 = sparse == 2;
    char what[128];
    snprintf(what, sizeof what, "flash_attn_steps%s %u heads over %u, %u queries from %u of %u%s",
             q8 ? " sparse q8_0" : sparse ? " sparse" : "", nh, nkv, n_q, pos, n_kv, n_dense ? ", the first dense" : "");
    // One query's plain launch is its lone one, so the control takes two at least.
    if (n_q < (control ? 2 : 1) || n_q > MAGMA_FA_MAX_STEP || 5 * y_len > OUT_LEN ||
        (n_dense && (!sparse || n_dense >= n_q)) || (sparse && (pos + n_dense + 1) / FA_SPARSE_POOL <= FA_SPARSE_TOP) ||
        (q8 && kv_dim % MAGMA_Q8_BLOCK)) {
        snprintf(c->err, sizeof c->err,
                 "1 to %d queries (2 with the control), outputs within the check's buffer, sparse past %u pools, dense "
                 "ones first in a sparse step, q8_0 caches of rows of whole blocks",
                 MAGMA_FA_MAX_STEP, FA_SPARSE_TOP);
        return fail(c, what);
    }
    // k, v, the joint mask [n_q][n_kv], the lone masks (query r's at r * n_kv) then the index
    // lists, the queries, tmp, the q8_0 caches.
    const uint64_t i_q = magma_k_flash_attn_idx_bytes(1, sparse ? n_sel : 1), q8_len = q8 ? magma_k_q8_bytes(cells) : 0;
    uint64_t off[8];
    off[0] = 0;
    off[1] = align256(cells * 2);
    off[2] = off[1] + align256(cells * 2);
    off[3] = off[2] + align256((uint64_t)n_q * n_kv * 2);
    off[4] = off[3] + align256((uint64_t)n_q * n_kv * 2 + n_q * i_q);
    off[5] = off[4] + align256(q_len * sizeof(float));
    off[6] = off[5] + align256(magma_k_flash_attn_tmp_bytes(n_q, nh));
    off[7] = off[6] + align256(q8_len);
    magma_buf *kv = magma_buf_new(c->gpu, off[7] + align256(q8_len) + 256);
    uint8_t *vis = calloc((size_t)n_q * n_kv, 1);
    uint32_t *pools = malloc((pos + n_q) / FA_SPARSE_POOL * sizeof(uint32_t) + sizeof(uint32_t));
    if (!kv || !vis || !pools) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        goto out;
    }
    char *base = magma_buf_ptr(kv);
    _Float16 *kh = (_Float16 *)(base + off[0]), *vh = (_Float16 *)(base + off[1]);
    for (size_t i = 0; i < cells; i++) {
        kh[i] = (_Float16)(((float)(rng_next() >> 40) / (float)(1u << 24)) * 2.0f - 1.0f);
        vh[i] = (_Float16)(((float)(rng_next() >> 40) / (float)(1u << 24)) * 2.0f - 1.0f);
    }
    for (size_t i = 0; q8 && i < cells; i += MAGMA_Q8_BLOCK) {
        float kb[MAGMA_Q8_BLOCK], vb[MAGMA_Q8_BLOCK];
        for (int j = 0; j < MAGMA_Q8_BLOCK; j++) {
            kb[j] = (float)kh[i + j];
            vb[j] = (float)vh[i + j];
        }
        q8_block(kb, 0, (uint8_t *)base + off[6] + magma_k_q8_bytes(i), NULL);
        q8_block(vb, 0, (uint8_t *)base + off[7] + magma_k_q8_bytes(i), NULL);
    }
    for (uint32_t r = 0; r < n_q; r++) {
        const uint32_t p = pos + r, n_kv_r = p / 32 * 32 + 32, n_pool = (p + 1) / FA_SPARSE_POOL;
        uint8_t *vr = vis + (size_t)r * n_kv;
        if (sparse && r >= n_dense) {  // FA_SPARSE_TOP distinct whole pools by a partial Fisher-Yates shuffle, then the tail
            for (uint32_t i = 0; i < n_pool; i++) pools[i] = i;
            for (uint32_t i = 0; i < FA_SPARSE_TOP; i++) {
                const uint32_t j = i + rand_below(n_pool - i), pl = pools[j];
                pools[j] = pools[i];
                pools[i] = pl;
                memset(vr + pl * FA_SPARSE_POOL, 1, FA_SPARSE_POOL);
            }
            for (uint32_t t = n_pool * FA_SPARSE_POOL; t <= p; t++) vr[t] = 1;
            int32_t *idx = (int32_t *)(base + off[3] + (uint64_t)n_q * n_kv * 2 + r * i_q);
            uint32_t j = 0;
            for (uint32_t t = 0; t <= p; t++)
                if (vr[t]) idx[j++] = (int32_t)t;
            while (j < i_q / sizeof(int32_t)) idx[j++] = -1;
        } else
            memset(vr, 1, p + 1);
        _Float16 *mj = (_Float16 *)(base + off[2]) + (size_t)r * n_kv, *ml = (_Float16 *)(base + off[3]) + (size_t)r * n_kv;
        for (uint32_t t = 0; t < n_kv; t++) mj[t] = vr[t] ? (_Float16)0.0f : (_Float16)-65504.0f;
        for (uint32_t t = 0; t < n_kv_r; t++) ml[t] = mj[t];
    }
    fill((float *)(base + off[4]), q_len, 6.0f);  // scores with a standard deviation near 2, as check_flash_attn
    float *y = magma_buf_ptr(c->out);
    memset(y, 0xff, 5 * y_len * sizeof(float));  // NaN: a value no launch wrote cannot match
    for (int mode = 0; mode < (control ? 3 : 2); mode++) {
        magma_batch *b = begin(c);
        double ms;
        if (!b || finish(c, b, fa_steps_add(b, c, mode, 1, n_q, pos, n_kv, n_sel, n_dense, q8, kv, off, c->err, sizeof c->err),
                         &ms) != 0) {
            fail(c, what);
            goto out;
        }
    }
    report_exact(c, what, count_diff(y + y_len, y, y_len), y_len, 0);
    if (control) {
        snprintf(what, sizeof what, "control: %u queries in one plain launch", n_q);
        report_exact(c, what, count_diff(y + 2 * y_len, y, y_len), y_len, 1);
    }
    // The gated reduction against the steps' results through magma_k_sigmoid_mul (step 17); its
    // control, against the steps' ungated results.
    for (int mode = 3; mode < 5; mode++) {
        magma_batch *b = begin(c);
        double ms;
        if (!b || finish(c, b, fa_steps_add(b, c, mode, 1, n_q, pos, n_kv, n_sel, n_dense, q8, kv, off, c->err, sizeof c->err),
                         &ms) != 0) {
            snprintf(what, sizeof what, "flash_attn_steps x%u at %u gated", n_q, pos);
            fail(c, what);
            goto out;
        }
    }
    snprintf(what, sizeof what, "flash_attn_steps x%u at %u%s gated", n_q, pos, n_sel ? (q8 ? " q8 sparse" : " sparse") : "");
    report_exact(c, what, count_diff(y + 3 * y_len, y + 4 * y_len, y_len), y_len, 0);
    snprintf(what, sizeof what, "control: x%u at %u gated against ungated", n_q, pos);
    report_exact(c, what, count_diff(y + 3 * y_len, y + y_len, y_len), y_len, 1);
    if (timing) {
        double ms[2][STEPS_RUNS];
        for (int run = 0; run < STEPS_RUNS; run++)
            for (int mode = 0; mode < 2; mode++) {
                magma_batch *b = begin(c);
                if (!b || finish(c, b,
                                 fa_steps_add(b, c, mode, STEPS_REPS, n_q, pos, n_kv, n_sel, n_dense, q8, kv, off, c->err,
                                              sizeof c->err),
                                 &ms[mode][run]) != 0) {
                    fail(c, what);
                    goto out;
                }
            }
        for (int mode = 0; mode < 2; mode++) qsort(ms[mode], STEPS_RUNS, sizeof(double), cmp_double);
        const double alone = ms[0][STEPS_RUNS / 2] / STEPS_REPS, together = ms[1][STEPS_RUNS / 2] / STEPS_REPS;
        printf("     time: %u queries alone %.3f ms, together %.3f ms, %.2f times one query's\n", n_q, alone, together,
               together / (alone / n_q));
    }
out:
    free(pools);
    free(vis);
    if (kv) magma_buf_free(kv);
}

// A DeltaNet layer's buffers for check_dn_steps, byte offsets into s.
typedef struct {
    uint32_t hd, nk, nv, ch, dc, vd;
    float eps;
    magma_buf *s;
    uint64_t x, w, alpha, beta, dtb, a, s0c, s0d, lc, ld, sc, sd, conv_l, conv_s, core_l, core_s;
} dn_bufs;

static uint64_t take256(uint64_t *len, uint64_t floats) {
    const uint64_t off = *len;
    *len += align256(floats * sizeof(float));
    return off;
}

// Token g alone, in place on the live state lc, ld, as magma_fwd_deltanet's decode step.
static int dn_alone(magma_batch *b, const dn_bufs *d, uint32_t g, char *err, size_t err_len) {
    const uint64_t cr = d->conv_l + (uint64_t)g * d->ch * 4, kd = (uint64_t)d->nk * d->hd * 4, gr = (uint64_t)g * d->nv * 4;
    return magma_k_conv(b, d->ch, d->dc, 1, at(d->s, d->x + (uint64_t)g * d->ch * 4), at(d->s, d->w), at(d->s, d->lc),
                      at(d->s, cr), err, err_len) ||
                   magma_k_l2_norm(b, d->hd, 2 * d->nk, 1, 0, d->eps, at(d->s, cr), at(d->s, cr), err, err_len) ||
                   magma_k_gated_delta_net(b, d->hd, d->nk, d->nv, 1, 0, at(d->s, cr), at(d->s, cr + kd),
                                         at(d->s, cr + 2 * kd), at(d->s, d->alpha + gr), at(d->s, d->beta + gr),
                                         at(d->s, d->dtb), at(d->s, d->a), at(d->s, d->ld),
                                         at(d->s, d->core_l + (uint64_t)g * d->vd * 4), err, err_len)
               ? -1
               : 0;
}

// Tokens g to g + n_tok - 1 together from the state at conv_in, dn_in, keeping n_snap states in
// sc, sd.
static int dn_together(magma_batch *b, const dn_bufs *d, uint32_t g, uint32_t n_tok, uint32_t n_snap, uint64_t conv_in,
                       uint64_t dn_in, char *err, size_t err_len) {
    const uint64_t cr = d->conv_s + (uint64_t)g * d->ch * 4, kd = (uint64_t)d->nk * d->hd * 4, gr = (uint64_t)g * d->nv * 4;
    return magma_k_conv_steps(b, d->ch, d->dc, n_tok, n_snap, at(d->s, d->x + (uint64_t)g * d->ch * 4), at(d->s, d->w),
                            at(d->s, conv_in), at(d->s, d->sc), at(d->s, cr), err, err_len) ||
                   magma_k_l2_norm(b, d->hd, 2 * d->nk, n_tok, d->ch, d->eps, at(d->s, cr), at(d->s, cr), err, err_len) ||
                   magma_k_gated_delta_net_steps(b, d->hd, d->nk, d->nv, n_tok, d->ch, n_snap, at(d->s, cr),
                                               at(d->s, cr + kd), at(d->s, cr + 2 * kd), at(d->s, d->alpha + gr),
                                               at(d->s, d->beta + gr), at(d->s, d->dtb), at(d->s, d->a),
                                               at(d->s, dn_in), at(d->s, d->sd),
                                               at(d->s, d->core_s + (uint64_t)g * d->vd * 4), err, err_len)
               ? -1
               : 0;
}

// One batch of reps repeats: tokens g to g + n_tok - 1 alone in order (together == 0) or together
// keeping n_snap states.
static int dn_batch(kc *c, const dn_bufs *d, int together, int reps, uint32_t g, uint32_t n_tok, uint32_t n_snap,
                    uint64_t conv_in, uint64_t dn_in, double *ms) {
    magma_batch *b = begin(c);
    if (!b) return -1;
    int rc = 0;
    for (int r = 0; r < reps && !rc; r++)
        for (uint32_t t = 0; t < (together ? 1 : n_tok) && !rc; t++)
            rc = together ? dn_together(b, d, g, n_tok, n_snap, conv_in, dn_in, c->err, sizeof c->err)
                          : dn_alone(b, d, g + t, c->err, sizeof c->err);
    return finish(c, b, rc, ms);
}

static uint64_t count_nonfinite(const float *x, uint64_t n) {
    uint64_t k = 0;
    for (uint64_t i = 0; i < n; i++) k += !isfinite(x[i]);
    return k;
}

// A draft's verification through a DeltaNet layer: the convolution, the L2 norm
// and the delta rule over n tokens in one launch each, keeping each token's state, against the
// same tokens one at a time in place, bit for bit. A first step from a random state, then a
// second over n new tokens from the first step's state after its token 0 (one token accepted),
// read from the kept states the step overwrites; the outputs of both and the states each keeps.
// Random weights and inputs of the model's shape, decaying gates. With control, the first step's
// state kept 1 back is also compared with the state after its last token alone, which must differ.
static void check_dn_steps(kc *c, uint32_t n, int control, int timing) {
    const magma_hparams *hp = &c->m->hp;
    dn_bufs d = {.hd = hp->ssm_d_state,
                 .nk = hp->ssm_n_group,
                 .nv = hp->ssm_dt_rank,
                 .dc = hp->ssm_d_conv,
                 .vd = hp->ssm_d_inner,
                 .eps = (float)hp->rms_eps};
    d.ch = 2 * d.nk * d.hd + d.vd;
    const uint64_t win = (uint64_t)(d.dc - 1) * d.ch, st = (uint64_t)d.nv * d.hd * d.hd;  // floats
    char what[128];
    snprintf(what, sizeof what, "deltanet_steps %u heads of %u, %u channels, %u tokens twice", d.nv, d.hd, d.ch, n);
    float *cap_c = malloc(2 * n * win * sizeof(float)), *cap_d = malloc(2 * n * st * sizeof(float));
    float *snap_c = malloc(n * win * sizeof(float)), *snap_d = malloc(n * st * sizeof(float));
    uint64_t len = 0;
    d.x = take256(&len, 2 * n * d.ch);
    d.w = take256(&len, (uint64_t)d.ch * d.dc);
    d.alpha = take256(&len, 2 * n * d.nv);
    d.beta = take256(&len, 2 * n * d.nv);
    d.dtb = take256(&len, d.nv);
    d.a = take256(&len, d.nv);
    d.s0c = take256(&len, win);
    d.s0d = take256(&len, st);
    d.lc = take256(&len, win);
    d.ld = take256(&len, st);
    d.sc = take256(&len, n * win);
    d.sd = take256(&len, n * st);
    d.conv_l = take256(&len, 2 * n * d.ch);
    d.conv_s = take256(&len, 2 * n * d.ch);
    d.core_l = take256(&len, 2 * n * d.vd);
    d.core_s = take256(&len, 2 * n * d.vd);
    d.s = n >= 2 && d.dc >= 2 ? magma_buf_new(c->gpu, len) : NULL;
    if (!d.s || !cap_c || !cap_d || !snap_c || !snap_d) {
        snprintf(c->err, sizeof c->err, n < 2 || d.dc < 2 ? "2 tokens and windows of 2 at least" : "out of memory");
        fail(c, what);
        goto out;
    }
    char *base = magma_buf_ptr(d.s);
#define DN_F(off) ((float *)(base + (off)))
    fill(DN_F(d.x), 2 * n * d.ch, 1.0f);
    fill(DN_F(d.w), (uint64_t)d.ch * d.dc, 0.5f);
    fill(DN_F(d.alpha), 2 * n * d.nv, 2.0f);
    fill(DN_F(d.beta), 2 * n * d.nv, 2.0f);
    fill(DN_F(d.dtb), d.nv, 1.0f);
    for (uint32_t i = 0; i < d.nv; i++) DN_F(d.a)[i] = -0.6f + 0.5f * ((float)(rng_next() >> 40) / (float)(1u << 24));
    fill(DN_F(d.s0c), win, 1.0f);
    fill(DN_F(d.s0d), st, 0.2f);
    memset(base + d.conv_l, 0xff, 2 * n * d.ch * sizeof(float));  // NaN: a value no launch wrote cannot match
    memset(base + d.conv_s, 0xff, 2 * n * d.ch * sizeof(float));
    memset(base + d.core_l, 0xff, 2 * n * d.vd * sizeof(float));
    memset(base + d.core_s, 0xff, 2 * n * d.vd * sizeof(float));
    double ms;
    // Alone: each token its own batch, its state captured after it; the second step from token 0's.
    memcpy(DN_F(d.lc), DN_F(d.s0c), win * sizeof(float));
    memcpy(DN_F(d.ld), DN_F(d.s0d), st * sizeof(float));
    for (uint32_t g = 0; g < 2 * n; g++) {
        if (g == n) {
            memcpy(DN_F(d.lc), cap_c, win * sizeof(float));
            memcpy(DN_F(d.ld), cap_d, st * sizeof(float));
        }
        if (dn_batch(c, &d, 0, 1, g, 1, 1, 0, 0, &ms) != 0) {
            fail(c, what);
            goto out;
        }
        memcpy(cap_c + g * win, DN_F(d.lc), win * sizeof(float));
        memcpy(cap_d + g * st, DN_F(d.ld), st * sizeof(float));
    }
    // Together: the first step from the random state, the second from its state kept n - 1 back.
    if (dn_batch(c, &d, 1, 1, 0, n, n, d.s0c, d.s0d, &ms) != 0) {
        fail(c, what);
        goto out;
    }
    memcpy(snap_c, DN_F(d.sc), n * win * sizeof(float));
    memcpy(snap_d, DN_F(d.sd), n * st * sizeof(float));
    if (dn_batch(c, &d, 1, 1, n, n, n, d.sc + (n - 1) * win * 4, d.sd + (n - 1) * st * 4, &ms) != 0) {
        fail(c, what);
        goto out;
    }
    const uint64_t n_bad = count_nonfinite(DN_F(d.core_l), 2 * n * d.vd) + count_nonfinite(cap_d, 2 * n * st);
    if (n_bad) {
        snprintf(c->err, sizeof c->err, "%llu outputs or states alone not finite", (unsigned long long)n_bad);
        fail(c, what);
        goto out;
    }
    report_exact(c, what,
                 count_diff(DN_F(d.core_s), DN_F(d.core_l), 2 * n * d.vd) +
                     count_diff(DN_F(d.conv_s), DN_F(d.conv_l), 2 * n * d.ch),
                 2 * n * (d.vd + d.ch), 0);
    uint64_t diff1 = 0, diff2 = 0;
    for (uint32_t k = 0; k < n; k++) {
        diff1 += count_diff(snap_c + k * win, cap_c + (n - 1 - k) * win, win) +
                 count_diff(snap_d + k * st, cap_d + (n - 1 - k) * st, st);
        diff2 += count_diff(DN_F(d.sc) + k * win, cap_c + (2 * n - 1 - k) * win, win) +
                 count_diff(DN_F(d.sd) + k * st, cap_d + (2 * n - 1 - k) * st, st);
    }
    snprintf(what, sizeof what, "  the %u states kept by the first step", n);
    report_exact(c, what, diff1, n * (win + st), 0);
    snprintf(what, sizeof what, "  the %u states kept by the step from token 0's", n);
    report_exact(c, what, diff2, n * (win + st), 0);
    if (control) {
        snprintf(what, sizeof what, "control: the state kept 1 back against the last token's");
        report_exact(c, what, count_diff(snap_c + win, cap_c + (n - 1) * win, win) +
                                  count_diff(snap_d + st, cap_d + (n - 1) * st, st),
                     win + st, 1);
    }
    if (timing) {  // the live state read in place: all of the last step's tokens accepted
        double t[3][STEPS_RUNS];
        for (int run = 0; run < STEPS_RUNS; run++)
            for (int mode = 0; mode < 3; mode++)
                if (dn_batch(c, &d, mode > 0, STEPS_REPS, 0, n, mode == 1 ? n : 1, d.sc, d.sd, &t[mode][run]) != 0) {
                    fail(c, what);
                    goto out;
                }
        for (int mode = 0; mode < 3; mode++) qsort(t[mode], STEPS_RUNS, sizeof(double), cmp_double);
        printf("     time: %u tokens alone %.3f ms, together %.3f ms keeping %u states, %.3f ms keeping one\n", n,
               t[0][STEPS_RUNS / 2] / STEPS_REPS, t[1][STEPS_RUNS / 2] / STEPS_REPS, n,
               t[2][STEPS_RUNS / 2] / STEPS_REPS);
    }
#undef DN_F
out:
    free(cap_c);
    free(cap_d);
    free(snap_c);
    free(snap_d);
    if (d.s) magma_buf_free(d.s);
}

// Offsets into check_dn_tail's buffer: the inputs; the four launches' (A) windows and states after
// each token, convolution rows, output and RMSNorm; the fused launches' (B) one window and state,
// their tapes, convolution rows and output.
enum { DT_X, DT_CW, DT_AL, DT_BE, DT_DTB, DT_A, DT_NW, DT_Z, DT_S0C, DT_S0D, DT_SC_A, DT_SD_A, DT_CONV_A, DT_Y_A,
       DT_NORM_A, DT_W_B, DT_S_B, DT_TC, DT_TD, DT_CONV_B, DT_Y_B, DT_LEN };

// The four launches after a DeltaNet layer's convolution (A) for n_tok tokens from the window and
// state at o[DT_S0C], o[DT_S0D], keeping each token's window and state; the convolution included.
static int dn_four_add(magma_batch *b, kc *c, int silu_gate, uint32_t n_tok, magma_buf *s, const uint64_t *o,
                       uint32_t hd, uint32_t nk, uint32_t nv, uint32_t ch, uint32_t dc, float eps) {
    const uint32_t vd = nv * hd;
    const uint64_t kd = (uint64_t)nk * hd * 4, co = o[DT_CONV_A];
    const magma_arg conv = at(s, co), y = at(s, o[DT_Y_A]), norm = at(s, o[DT_NORM_A]);
    return magma_k_conv_steps(b, ch, dc, n_tok, n_tok, at(s, o[DT_X]), at(s, o[DT_CW]), at(s, o[DT_S0C]),
                              at(s, o[DT_SC_A]), conv, c->err, sizeof c->err) ||
                   magma_k_l2_norm(b, hd, 2 * nk, n_tok, ch, eps, conv, conv, c->err, sizeof c->err) ||
                   magma_k_gated_delta_net_steps(b, hd, nk, nv, n_tok, ch, n_tok, conv, at(s, co + kd),
                                               at(s, co + 2 * kd), at(s, o[DT_AL]), at(s, o[DT_BE]),
                                               at(s, o[DT_DTB]), at(s, o[DT_A]), at(s, o[DT_S0D]), at(s, o[DT_SD_A]),
                                               y, c->err, sizeof c->err) ||
                   magma_k_rms_norm(b, hd, nv * n_tok, eps, y, at(s, o[DT_NW]), norm, c->err, sizeof c->err) ||
                   (silu_gate ? magma_k_swiglu(b, n_tok * vd, at(s, o[DT_Z]), norm, y, c->err, sizeof c->err)
                              : magma_k_sigmoid_mul(b, vd, n_tok, vd, norm, at(s, o[DT_Z]), y, c->err, sizeof c->err))
               ? -1
               : 0;
}

// The fused launches (B) for tokens t0 to t0 + n_tok - 1 on the one
// window and state at o[DT_W_B], o[DT_S_B], read in place, after the tapes' first n_pend rows;
// taped, the tokens' rows go to the tapes. The convolution included.
static int dn_fused_add(magma_batch *b, kc *c, int silu_gate, uint32_t t0, uint32_t n_tok, uint32_t n_pend, int taped,
                        magma_buf *s, const uint64_t *o, uint32_t hd, uint32_t nk, uint32_t nv, uint32_t ch,
                        uint32_t dc, float eps) {
    const uint32_t vd = nv * hd;
    const uint64_t conv = o[DT_CONV_B] + (uint64_t)t0 * ch * 4, sd = o[DT_S_B];
    return magma_k_conv_tape(b, ch, dc, n_tok, n_pend, taped, at(s, o[DT_X] + (uint64_t)t0 * ch * 4), at(s, o[DT_CW]),
                             at(s, o[DT_W_B]), at(s, o[DT_TC]), at(s, conv), c->err, sizeof c->err) ||
                   magma_k_dn_tail(b, hd, nk, nv, n_tok, ch, vd, n_pend, taped, silu_gate, eps, at(s, conv),
                                   at(s, o[DT_AL] + (uint64_t)t0 * nv * 4), at(s, o[DT_BE] + (uint64_t)t0 * nv * 4),
                                   at(s, o[DT_DTB]), at(s, o[DT_A]), at(s, sd), at(s, sd), at(s, o[DT_TD]),
                                   at(s, o[DT_NW]), at(s, o[DT_Z] + (uint64_t)t0 * vd * 4),
                                   at(s, o[DT_Y_B] + (uint64_t)t0 * vd * 4), c->err, sizeof c->err)
               ? -1
               : 0;
}

// One batch of one layer's launches: the four (fused 0) or the fused ones from token t0 (dn_fused_add).
static int dn_tail_run(kc *c, int fused, int gate, uint32_t t0, uint32_t n_tok, uint32_t n_pend, int taped, magma_buf *s,
                       const uint64_t *o, uint32_t hd, uint32_t nk, uint32_t nv, uint32_t ch, uint32_t dc, float eps) {
    double ms;
    magma_batch *b = begin(c);
    if (!b) return -1;
    return finish(c, b,
                  fused ? dn_fused_add(b, c, gate, t0, n_tok, n_pend, taped, s, o, hd, nk, nv, ch, dc, eps)
                        : dn_four_add(b, c, gate, n_tok, s, o, hd, nk, nv, ch, dc, eps),
                  &ms);
}

// The fused tail of a DeltaNet layer against the four launches it replaces, bit
// for bit, for n_tok tokens, both gates. As a token's launch: the outputs, and the window and
// state after the last token. As a verification on one state: the outputs and
// the state before the tokens; for each k of them kept, the tapes' first k rows folded alone,
// against the four launches' window and state after token k - 1, then with the step's other
// tokens after them, as a token's launch and as a verification (its own rows folded next).
// Random inputs of the model's shape, decaying gates, as check_dn_steps. With control, the fused
// sigmoid gate's output is also compared with the four launches' silu gate, and from 2 tokens
// the fold of one row with the state after token 1, both of which must differ. With timing, the
// median batch of STEPS_REPS layers each way, convolution included, per layer; the fused one a
// verification folding the step before it whole.
static void check_dn_tail(kc *c, uint32_t n_tok, int control, int timing) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t hd = hp->ssm_d_state, nk = hp->ssm_n_group, nv = hp->ssm_dt_rank, dc = hp->ssm_d_conv,
                   vd = hp->ssm_d_inner, ch = 2 * nk * hd + vd;
    const float eps = (float)hp->rms_eps;
    const uint64_t win = (uint64_t)(dc - 1) * ch, st = (uint64_t)nv * hd * hd;  // floats
    const uint64_t floats[DT_LEN] = {
        [DT_X] = (uint64_t)n_tok * ch, [DT_CW] = (uint64_t)ch * dc, [DT_AL] = (uint64_t)n_tok * nv,
        [DT_BE] = (uint64_t)n_tok * nv, [DT_DTB] = nv, [DT_A] = nv, [DT_NW] = hd, [DT_Z] = (uint64_t)n_tok * vd,
        [DT_S0C] = win, [DT_S0D] = st, [DT_SC_A] = n_tok * win, [DT_SD_A] = n_tok * st,
        [DT_CONV_A] = (uint64_t)n_tok * ch, [DT_Y_A] = (uint64_t)n_tok * vd, [DT_NORM_A] = (uint64_t)n_tok * vd,
        [DT_W_B] = win, [DT_S_B] = st, [DT_TC] = (uint64_t)n_tok * ch,
        [DT_TD] = (uint64_t)n_tok * MAGMA_DN_TAPE_ROW(nv, hd), [DT_CONV_B] = (uint64_t)n_tok * ch,
        [DT_Y_B] = (uint64_t)n_tok * vd,
    };
    uint64_t o[DT_LEN], len = 0;
    for (int i = 0; i < DT_LEN; i++) o[i] = take256(&len, floats[i]);
    const uint64_t tapes = floats[DT_TC] + floats[DT_TD];
    char what[128];
    snprintf(what, sizeof what, "deltanet_tail %u heads of %u, %u tokens", nv, hd, n_tok);
    magma_buf *s = magma_buf_new(c->gpu, len);
    float *ctl = malloc(floats[DT_Y_A] * sizeof(float)), *kept = malloc(tapes * sizeof(float));
    if (!s || !ctl || !kept) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, what);
        goto out;
    }
    char *base = magma_buf_ptr(s);
#define DT_F(i) ((float *)(base + o[i]))
    fill(DT_F(DT_X), floats[DT_X], 1.0f);
    fill(DT_F(DT_CW), floats[DT_CW], 0.5f);
    fill(DT_F(DT_AL), floats[DT_AL], 2.0f);
    fill(DT_F(DT_BE), floats[DT_BE], 2.0f);
    fill(DT_F(DT_DTB), nv, 1.0f);
    for (uint32_t i = 0; i < nv; i++) DT_F(DT_A)[i] = -0.6f + 0.5f * ((float)(rng_next() >> 40) / (float)(1u << 24));
    fill(DT_F(DT_NW), hd, 0.25f);
    for (uint32_t i = 0; i < hd; i++) DT_F(DT_NW)[i] += 1.0f;
    fill(DT_F(DT_Z), floats[DT_Z], 3.0f);
    fill(DT_F(DT_S0C), win, 1.0f);
    fill(DT_F(DT_S0D), st, 0.2f);
    // B's window and state from the start, its outputs NaN (a value no launch wrote cannot match),
    // its tapes as the verification left them (restore) or NaN.
#define DT_START(restore)                                                                            \
    do {                                                                                             \
        memcpy(DT_F(DT_W_B), DT_F(DT_S0C), win * sizeof(float));                                      \
        memcpy(DT_F(DT_S_B), DT_F(DT_S0D), st * sizeof(float));                                       \
        memset(DT_F(DT_CONV_B), 0xff, floats[DT_CONV_B] * sizeof(float));                             \
        memset(DT_F(DT_Y_B), 0xff, floats[DT_Y_B] * sizeof(float));                                   \
        if (restore) {                                                                               \
            memcpy(DT_F(DT_TC), kept, floats[DT_TC] * sizeof(float));                                 \
            memcpy(DT_F(DT_TD), kept + floats[DT_TC], floats[DT_TD] * sizeof(float));                 \
        } else {                                                                                     \
            memset(DT_F(DT_TC), 0xff, floats[DT_TC] * sizeof(float));                                 \
            memset(DT_F(DT_TD), 0xff, floats[DT_TD] * sizeof(float));                                 \
        }                                                                                            \
    } while (0)
    // B's window and state against A's after token k - 1 (k 0: the start), its outputs from token
    // t0 on against A's.
#define DT_DIFF(k, t0)                                                                               \
    (count_diff(DT_F(DT_W_B), (k) ? DT_F(DT_SC_A) + (n_tok - (k)) * win : DT_F(DT_S0C), win) +        \
     count_diff(DT_F(DT_S_B), (k) ? DT_F(DT_SD_A) + (n_tok - (k)) * st : DT_F(DT_S0D), st) +          \
     count_diff(DT_F(DT_Y_B) + (uint64_t)(t0) * vd, DT_F(DT_Y_A) + (uint64_t)(t0) * vd, (uint64_t)(n_tok - (t0)) * vd))
    for (int gate = 0; gate < 2; gate++) {
        snprintf(what, sizeof what, "deltanet_tail %u heads of %u, %u tokens, %s gate", nv, hd, n_tok,
                 gate ? "silu" : "sigmoid");
        for (int i = DT_SC_A; i <= DT_NORM_A; i++) memset(base + o[i], 0xff, floats[i] * sizeof(float));
        DT_START(0);
        if (dn_tail_run(c, 0, gate, 0, n_tok, 0, 0, s, o, hd, nk, nv, ch, dc, eps) ||
            dn_tail_run(c, 1, gate, 0, n_tok, 0, 0, s, o, hd, nk, nv, ch, dc, eps)) {
            fail(c, what);
            goto out;
        }
        const uint64_t n_bad =
            count_nonfinite(DT_F(DT_Y_A), floats[DT_Y_A]) + count_nonfinite(DT_F(DT_SD_A), n_tok * st);
        if (n_bad) {
            snprintf(c->err, sizeof c->err, "%llu outputs or states of the four launches not finite",
                     (unsigned long long)n_bad);
            fail(c, what);
            goto out;
        }
        const uint64_t n_one = win + st + floats[DT_Y_A];
        report_exact(c, what, DT_DIFF(n_tok, 0), n_one, 0);
        if (gate == 0) memcpy(ctl, DT_F(DT_Y_B), floats[DT_Y_A] * sizeof(float));
        else if (control) {
            snprintf(what, sizeof what, "control: the fused sigmoid gate against the silu gate");
            report_exact(c, what, count_diff(ctl, DT_F(DT_Y_A), floats[DT_Y_A]), floats[DT_Y_A], 1);
        }
        // A verification: its outputs, the window and state before it; its tapes kept.
        DT_START(0);
        if (dn_tail_run(c, 1, gate, 0, n_tok, 0, 1, s, o, hd, nk, nv, ch, dc, eps)) {
            fail(c, what);
            goto out;
        }
        snprintf(what, sizeof what, "  as a verification on one state");
        report_exact(c, what, DT_DIFF(0, 0), n_one, 0);
        memcpy(kept, DT_F(DT_TC), floats[DT_TC] * sizeof(float));
        memcpy(kept + floats[DT_TC], DT_F(DT_TD), floats[DT_TD] * sizeof(float));
        uint64_t d_fold = 0, n_fold = 0, d_rest = 0, n_rest = 0;
        for (uint32_t k = 1; k <= n_tok; k++) {
            DT_START(1);
            if (dn_tail_run(c, 1, gate, 0, 0, k, 0, s, o, hd, nk, nv, ch, dc, eps)) {
                fail(c, what);
                goto out;
            }
            d_fold += DT_DIFF(k, n_tok);
            n_fold += win + st;
            for (int taped = 0; taped < 2 && k < n_tok; taped++) {
                DT_START(1);
                if (dn_tail_run(c, 1, gate, k, n_tok - k, k, taped, s, o, hd, nk, nv, ch, dc, eps)) {
                    fail(c, what);
                    goto out;
                }
                d_rest += DT_DIFF(taped ? k : n_tok, k);
                n_rest += win + st + (uint64_t)(n_tok - k) * vd;
                // The second verification's own rows, folded: the window and state after the last token.
                if (taped && dn_tail_run(c, 1, gate, 0, 0, n_tok - k, 0, s, o, hd, nk, nv, ch, dc, eps)) {
                    fail(c, what);
                    goto out;
                }
                if (taped) d_rest += DT_DIFF(n_tok, n_tok);
                n_rest += taped ? win + st : 0;
            }
        }
        snprintf(what, sizeof what, "  its first k tokens of %u folded alone, k = 1 to %u", n_tok, n_tok);
        report_exact(c, what, d_fold, n_fold, 0);
        if (n_tok > 1) {
            snprintf(what, sizeof what, "  the other tokens after them, alone and verified");
            report_exact(c, what, d_rest, n_rest, 0);
        }
        if (control && gate == 0 && n_tok > 1) {  // one row folded against the state after two
            DT_START(1);
            if (dn_tail_run(c, 1, gate, 0, 0, 1, 0, s, o, hd, nk, nv, ch, dc, eps)) {
                fail(c, what);
                goto out;
            }
            snprintf(what, sizeof what, "control: one row folded against the state after two");
            report_exact(c, what, DT_DIFF(2, n_tok), win + st, 1);
        }
    }
    if (timing) {  // each repeat a layer's verification on the state in place, its tapes the last one's
        const int gate = hp->arch != MAGMA_ARCH_QWEN4EXP;
        double t[2][STEPS_RUNS];
        for (int run = 0; run < STEPS_RUNS; run++)
            for (int fused = 0; fused < 2; fused++) {
                magma_batch *b = begin(c);
                int rc = !b;
                for (int r = 0; r < STEPS_REPS && !rc; r++)
                    rc = fused ? dn_fused_add(b, c, gate, 0, n_tok, n_tok, 1, s, o, hd, nk, nv, ch, dc, eps)
                               : dn_four_add(b, c, gate, n_tok, s, o, hd, nk, nv, ch, dc, eps);
                if (!b || finish(c, b, rc, &t[fused][run]) != 0) {
                    fail(c, what);
                    goto out;
                }
            }
        for (int fused = 0; fused < 2; fused++) qsort(t[fused], STEPS_RUNS, sizeof(double), cmp_double);
        printf("     time: %u tokens, five launches %.3f ms, two %.3f ms folding %u\n", n_tok,
               t[0][STEPS_RUNS / 2] / STEPS_REPS, t[1][STEPS_RUNS / 2] / STEPS_REPS, n_tok);
    }
#undef DT_DIFF
#undef DT_START
#undef DT_F
out:
    free(ctl);
    free(kept);
    if (s) magma_buf_free(s);
}

// Offsets into check_moe_steps's buffer: the logits, the ids and the weights alone then together,
// the slots' rows, their weights together then alone, the shared expert, the input, the output
// alone then together. The lone launches' ids and weights take ms_stride floats a token, as a
// kernel argument's offset is 16-byte aligned and n_expert_used ids are not 16 bytes at every
// count (--experts 6: 24); the joint launches' are back to back.
enum { MS_LOGITS, MS_IDS, MS_IDS_J, MS_W, MS_W_J, MS_DOWN, MS_CW, MS_CW_A, MS_SHARED, MS_X, MS_Y, MS_Y_J, MS_LEN };
static uint64_t ms_stride(uint32_t nu) {
    return ((uint64_t)nu + 3) & ~(uint64_t)3;
}

// One batch of reps repeats: the router and the MoE output for each of n_tok tokens alone
// (together == 0) or for all of them in one launch each.
static int moe_steps_add(magma_batch *b, kc *c, int together, int reps, uint32_t n_tok, magma_buf *s, const uint64_t *o,
                         magma_arg gate) {
    const uint32_t ne = c->m->hp.n_expert, nu = c->m->hp.n_expert_used, n = c->m->hp.n_embd;
    const uint64_t row = (uint64_t)n * sizeof(float), ns = ms_stride(nu);  // t is 0 together
    int rc = 0;
    for (int r = 0; r < reps && !rc; r++)
        for (uint32_t t = 0; t < (together ? 1 : n_tok) && !rc; t++) {
            const uint32_t k = together ? n_tok : 1;
            rc = magma_k_route(b, ne, nu, c->m->hp.n_expert_norm, k, at(s, o[MS_LOGITS] + (uint64_t)t * ne * 4),
                             at(s, o[together ? MS_IDS_J : MS_IDS] + t * ns * 4),
                             at(s, o[together ? MS_W_J : MS_W] + t * ns * 4), c->err, sizeof c->err) ||
                 magma_k_moe_combine(b, n, nu, k, at(s, o[MS_DOWN] + t * nu * row), at(s, o[together ? MS_CW : MS_CW_A] + t * ns * 4),
                                   at(s, o[MS_SHARED] + t * row), gate, at(s, o[MS_X] + t * row),
                                   at(s, o[together ? MS_Y_J : MS_Y] + t * row), c->err, sizeof c->err);
        }
    return rc ? -1 : 0;
}

// A draft's verification through the router and the MoE output: n_tok tokens in
// one launch each against each token alone, bit for bit, on random logits, slots and inputs with
// layer il's real shared gate. With control, token 1's results together are also compared with
// token 0's alone, which must differ.
static void check_moe_steps(kc *c, uint32_t il, uint32_t n_tok, int control, int timing) {
    const magma_hparams *hp = &c->m->hp;
    const magma_tensor *gt = c->m->layers[il].shexp_gate_inp;
    const uint32_t ne = hp->n_expert, nu = hp->n_expert_used, n = hp->n_embd;
    char what[128];
    snprintf(what, sizeof what, "route_steps %u of %u experts, %u tokens", nu, ne, n_tok);
    const uint64_t ns = ms_stride(nu);
    const uint64_t floats[MS_LEN] = {
        [MS_LOGITS] = (uint64_t)n_tok * ne, [MS_IDS] = n_tok * ns,                [MS_IDS_J] = (uint64_t)n_tok * nu,
        [MS_W] = n_tok * ns,                [MS_W_J] = (uint64_t)n_tok * nu,      [MS_DOWN] = (uint64_t)n_tok * nu * n,
        [MS_CW] = (uint64_t)n_tok * nu,     [MS_CW_A] = n_tok * ns,               [MS_SHARED] = (uint64_t)n_tok * n,
        [MS_X] = (uint64_t)n_tok * n,       [MS_Y] = (uint64_t)n_tok * n,         [MS_Y_J] = (uint64_t)n_tok * n};
    uint64_t o[MS_LEN], len = 0;
    for (int k = 0; k < MS_LEN; k++) o[k] = take256(&len, floats[k]);
    magma_arg gate;
    if (n_tok < 2 || gt->type != MAGMA_T_F32 || gt->ne[0] != n) {
        snprintf(c->err, sizeof c->err, "2 tokens at least and a shared gate of %u f32", n);
        return fail(c, what);
    }
    if (tensor_arg(c, gt, &gate) != 0) return fail(c, what);
    magma_buf *s = magma_buf_new(c->gpu, len);
    if (!s) {
        snprintf(c->err, sizeof c->err, "out of memory");
        return fail(c, what);
    }
    char *base = magma_buf_ptr(s);
    const int fills[] = {MS_LOGITS, MS_DOWN, MS_CW, MS_SHARED, MS_X};
    for (size_t k = 0; k < sizeof fills / sizeof fills[0]; k++)
        fill((float *)(base + o[fills[k]]), floats[fills[k]], fills[k] == MS_LOGITS ? 4.0f : 1.0f);
    for (uint32_t t = 0; t < n_tok; t++)
        memcpy(base + o[MS_CW_A] + t * ns * 4, base + o[MS_CW] + (uint64_t)t * nu * 4, (uint64_t)nu * 4);
    const int outs[] = {MS_IDS, MS_IDS_J, MS_W, MS_W_J, MS_Y, MS_Y_J};
    for (size_t k = 0; k < sizeof outs / sizeof outs[0]; k++)
        memset(base + o[outs[k]], 0xff, floats[outs[k]] * 4);  // NaN, or id -1: a value no launch wrote cannot match
    for (int together = 0; together < 2; together++) {
        magma_batch *b = begin(c);
        double ms;
        if (!b || finish(c, b, moe_steps_add(b, c, together, 1, n_tok, s, o, gate), &ms) != 0) {
            fail(c, what);
            goto out;
        }
    }
#define MS_F(k) ((const float *)(base + o[k]))
    uint64_t route_diff = 0;
    for (uint32_t t = 0; t < n_tok; t++)
        route_diff += count_diff(MS_F(MS_IDS_J) + (uint64_t)t * nu, MS_F(MS_IDS) + t * ns, nu) +
                      count_diff(MS_F(MS_W_J) + (uint64_t)t * nu, MS_F(MS_W) + t * ns, nu);
    report_exact(c, what, route_diff, 2 * floats[MS_IDS_J], 0);
    if (control) {
        snprintf(what, sizeof what, "control: route token 1 together against token 0 alone");
        report_exact(c, what,
                     count_diff(MS_F(MS_IDS_J) + nu, MS_F(MS_IDS), nu) + count_diff(MS_F(MS_W_J) + nu, MS_F(MS_W), nu),
                     2 * nu, 1);
    }
    snprintf(what, sizeof what, "moe_combine_steps blk.%u, %u slots of %u, %u tokens", il, nu, n, n_tok);
    report_exact(c, what, count_diff(MS_F(MS_Y_J), MS_F(MS_Y), floats[MS_Y]), floats[MS_Y], 0);
    if (control) {
        snprintf(what, sizeof what, "control: moe_combine token 1 together against token 0 alone");
        report_exact(c, what, count_diff(MS_F(MS_Y_J) + n, MS_F(MS_Y), n), n, 1);
    }
#undef MS_F
    if (timing) {
        double t[2][STEPS_RUNS];
        for (int run = 0; run < STEPS_RUNS; run++)
            for (int together = 0; together < 2; together++) {
                magma_batch *b = begin(c);
                if (!b || finish(c, b, moe_steps_add(b, c, together, STEPS_REPS, n_tok, s, o, gate), &t[together][run]) != 0) {
                    fail(c, what);
                    goto out;
                }
            }
        for (int k = 0; k < 2; k++) qsort(t[k], STEPS_RUNS, sizeof(double), cmp_double);
        printf("     time: router and MoE output, %u tokens alone %.3f ms, together %.3f ms\n", n_tok,
               t[0][STEPS_RUNS / 2] / STEPS_REPS, t[1][STEPS_RUNS / 2] / STEPS_REPS);
    }
out:
    magma_buf_free(s);
}

// The output head behind its codes (headscreen.h) against the whole product, bit for bit: the best
// 1, 2, 20 and MAGMA_HEADSCREEN_MAX_TOP scores and the pick of 1 to MAGMA_MVTIME_MAX_TOK inputs, each
// made of a few of the head's rows, as an input that points to some tokens. Every case at the error
// sizes of the best alone, which leave no misses: fewer (magma_headscreen_eps) would add their own.
// Controls: with no error allowed the screen must miss some of the best; an input not of numbers and
// a list that overflows must both be found and made again.
#define SCREEN_GROUPS 8
#define SCREEN_BEST_STRIDE 16
static void check_headscreen(kc *c) {
    const magma_tensor *O = c->m->output;
    const uint32_t V = c->m->hp.n_vocab, H = c->m->hp.n_embd;
    const uint64_t half = (uint64_t)MAGMA_MVTIME_MAX_TOK * V;
    if (!magma_headscreen_has(c->m)) {
        printf("     the output head has no 1-bit codes (%s rows of %u values)\n", magma_type_name(O->type), H);
        return;
    }
    static const uint32_t tops[] = {1, 2, 20, MAGMA_HEADSCREEN_MAX_TOP};
    const double t0 = now();
    magma_arg w;
    magma_headscreen *h = NULL;
    if (tensor_arg(c, O, &w) != 0 || 2 * half > BY_LEN || !(h = magma_headscreen_new(c->gpu, c->m, w, c->err, sizeof c->err))) {
        fail(c, "output head's codes");
        return;
    }
    printf("     the output head's codes: %.3f GB, made in %.0f ms\n", magma_headscreen_bytes(h) / 1e9, 1e3 * (now() - t0));
    float *x = magma_buf_ptr(c->bx), *whole = magma_buf_ptr(c->by), *got = whole + half;
    uint8_t *best = magma_buf_ptr(c->ids);
    float row[MAGMA_REF_MAX_ROW], want_v[MAGMA_HEADSCREEN_MAX_TOP], got_v[MAGMA_HEADSCREEN_MAX_TOP];
    uint32_t want_id[MAGMA_HEADSCREEN_MAX_TOP], got_id[MAGMA_HEADSCREEN_MAX_TOP];
    char what[128];
    // The last case is the control: the best 20 with no error allowed.
    for (uint32_t k = 0; k <= sizeof tops / sizeof tops[0]; k++) {
        const int control = k == sizeof tops / sizeof tops[0];
        const uint32_t top = control ? 20 : tops[k];
        uint64_t n_diff = 0, n = 0, listed = 0, inputs = 0;
        uint32_t again = 0;
        for (uint32_t g = 0; g < SCREEN_GROUPS; g++)
            for (uint32_t n_tok = 1; n_tok <= MAGMA_MVTIME_MAX_TOK; n_tok++) {
                fill(x, (uint64_t)n_tok * H, 0.002f);
                for (uint32_t t = 0; t < n_tok; t++)
                    for (uint32_t j = 0; j < 6; j++) {
                        if (magma_dequant(O->type, magma_tensor_data(c->m, O) + rand_below(V) * magma_tensor_row_bytes(O),
                                          row, H) != 0) {
                            ref_refused(c, "output head's codes");
                            goto done;
                        }
                        for (uint32_t i = 0; i < H; i++) x[t * H + i] += row[i] / (float)(j + 1);
                    }
                magma_batch *b = begin(c);
                int rc = b ? magma_k_matvec_n(b, O->type, H, V, n_tok, w, at(c->bx, 0), at(c->by, 0), c->err, sizeof c->err)
                           : -1;
                if (rc == 0)
                    rc = magma_headscreen_encode(h, b, n_tok, top, control ? 0 : magma_headscreen_eps(1), at(c->bx, 0),
                                                 at(c->by, half * sizeof(float)), at(c->ids, 0), SCREEN_BEST_STRIDE, c->err,
                                                 sizeof c->err);
                double ms;
                if (!b || finish(c, b, rc, &ms) != 0) {
                    fail(c, "output head's codes");
                    goto done;
                }
                listed += magma_headscreen_listed(h);
                inputs += n_tok;
                again += magma_headscreen_settle(h, n_tok, x, got, best, SCREEN_BEST_STRIDE);
                for (uint32_t t = 0; t < n_tok; t++) {
                    const float *a = whole + (uint64_t)t * V, *s = got + (uint64_t)t * V;
                    magma_top_scan(a, V, 0, top, 0, want_v, want_id);
                    magma_top_scan(s, V, 0, top, 0, got_v, got_id);
                    uint32_t pick;
                    memcpy(&pick, best + t * SCREEN_BEST_STRIDE, sizeof pick);
                    for (uint32_t i = 0; i < top; i++)
                        n_diff += want_id[i] != got_id[i] || memcmp(&want_v[i], &got_v[i], sizeof(float)) != 0;
                    n_diff += pick != want_id[0];
                    n += top + 1;
                }
            }
        snprintf(what, sizeof what, control ? "control: the best %u with no error allowed" : "output head's best %u by its codes",
                 top);
        report_exact(c, what, n_diff, n, control);
        printf("     %.0f rows of %u multiplied an input, %u inputs whole\n", (double)listed / (double)inputs, V, again);
    }
    // The whole product on the CPU, and the two cases settle is there for.
    magma_headscreen_whole(h, x, got);
    report(c, "output head on the CPU", magma_rel_err(got, whole, V), -1, -1, 0);
    for (int k = 0; k < 2; k++) {
        const uint32_t n_tok = MAGMA_MVTIME_MAX_TOK;
        if (k == 0) x[H + 5] = NAN;
        magma_batch *b = begin(c);
        const int rc = b ? magma_headscreen_encode(h, b, n_tok, 1, k ? 1e6f : magma_headscreen_eps(1), at(c->bx, 0),
                                                   at(c->by, half * sizeof(float)), at(c->ids, 0), SCREEN_BEST_STRIDE, c->err,
                                                   sizeof c->err)
                         : -1;
        double ms;
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, "output head's codes");
            goto done;
        }
        const uint32_t astray = magma_headscreen_astray(h, n_tok);
        const uint32_t again = magma_headscreen_settle(h, n_tok, x, got, best, SCREEN_BEST_STRIDE);
        uint64_t n_diff = astray + (k ? again != n_tok : again == 0);
        for (uint32_t t = 0; t < n_tok; t++) {
            uint32_t pick;
            memcpy(&pick, best + t * SCREEN_BEST_STRIDE, sizeof pick);
            if (k == 0 && t == 1) n_diff += pick != magma_argmax(got + (uint64_t)t * V, V);
            else n_diff += pick != magma_argmax(whole + (uint64_t)t * V, V);
        }
        snprintf(what, sizeof what, k ? "output head's list overflows: %u inputs whole" : "output head's input not a number: %u whole", again);
        report_exact(c, what, n_diff, n_tok + 1, 0);
        x[H + 5] = 0;
        if (k == 0) {  // the input that held the NaN, now with a number, for the next case
            magma_batch *b2 = begin(c);
            const int rc2 = b2 ? magma_k_matvec_n(b2, O->type, H, V, n_tok, w, at(c->bx, 0), at(c->by, 0), c->err, sizeof c->err) : -1;
            if (!b2 || finish(c, b2, rc2, &ms) != 0) {
                fail(c, "output head's codes");
                goto done;
            }
        }
    }
done:
    magma_headscreen_free(h);
}

static void run(kc *c) {
    const magma_model *m = c->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t first = 0, last = hp->n_layer < 4 ? hp->n_layer : 4;
    uint32_t il_attn = UINT32_MAX;  // the first attention layer
    for (uint32_t il = 0; il < hp->n_layer && il_attn == UINT32_MAX; il++)
        if (m->layers[il].kind == MAGMA_LAYER_ATTENTION) il_attn = il;
    uint32_t xl[3 * 32], xl_new[3 * 32];  // one per projection and type at most
    const int n_xl = expert_layers(m, xl, xl_new, 3 * 32);
    const uint32_t want = gpu_types(m);

    // Plain products: every matrix of the first layers, the routed experts stacked (layer 0's, then
    // each projection of the later expert layers that brings its type first), the output over all
    // of its rows and the head's other matrices.
    for (uint32_t il = first; il < last; il++) {
        const magma_tensor *mats[MAX_LAYER_MATS];
        const int n = layer_mats(&m->layers[il], mats);
        for (int i = 0; i < n; i++) check_matvec(c, mats[i]);
    }
    for (int k = 0; k < n_xl; k++)
        for (int proj = 0; proj < MAGMA_N_PROJ; proj++)
            if (xl_new[k] & 1u << proj && !is_exl3(&m->layers[xl[k]])) check_matvec(c, m->layers[xl[k]].exps[proj]);
    if (check_matvec(c, m->output) == 0) {  // only then do c->out and c->ref hold its nrows results
        // The comparison catches a single wrong row out of all of them.
        const uint64_t nrows = m->output->ne[1];
        float *y = magma_buf_ptr(c->out);
        y[nrows / 3] += (float)(2 * TOL * rms(c->ref, nrows));
        char what[128];
        snprintf(what, sizeof what, "control: output row %llu of %llu off by 2e-3 RMS",
                 (unsigned long long)(nrows / 3), (unsigned long long)nrows);
        report(c, what, magma_rel_err(y, c->ref, nrows), -1, -1, 1);
        check_headscreen(c);
    }
    {
        const magma_tensor *mats[MAX_LAYER_MATS];
        const int n = head_mats(m, mats);
        for (int i = 0; i < n; i++)
            if (mats[i] != m->output) check_matvec(c, mats[i]);
    }
    // The MTP layer: every matrix and the routed experts stacked.
    if (m->has_mtp) {
        const magma_tensor *mats[MAX_LAYER_MATS];
        int n = layer_mats(&m->mtp, mats);
        n += mtp_mats(m, mats + n);
        for (int i = 0; i < n; i++) check_matvec(c, mats[i]);
        for (int proj = 0; proj < MAGMA_N_PROJ && !is_exl3(&m->mtp); proj++) check_matvec(c, m->mtp.exps[proj]);
    }
    // The experts by runs, on the first layer that has them for its gates and ups, and for its downs.
    for (int down = 0; down < 2; down++)
        for (uint32_t il = 0; il < hp->n_layer; il++) {
            const magma_tensor *g = m->layers[il].exps[MAGMA_PROJ_GATE], *u = m->layers[il].exps[MAGMA_PROJ_UP],
                               *d = m->layers[il].exps[MAGMA_PROJ_DOWN], *t = down ? d : g;
            if (!magma_k_moe_runs_has(t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1]) ||
                (!down && u->type != g->type) || (down && g->type == d->type && u->type == g->type))
                continue;
            for (uint32_t n = 2; n <= MAGMA_MVTIME_MAX_TOK; n++) check_runs(c, il, n, n == 2 || n == 8);
            break;
        }
    // EXL3's experts, at 2 bits and at 3: a DeltaNet layer and an attention layer.
    uint32_t il_exl3[2][2] = {{UINT32_MAX, UINT32_MAX}, {UINT32_MAX, UINT32_MAX}};
    for (uint32_t il = hp->n_layer; il-- > 0;)
        if (is_exl3(&m->layers[il]))
            il_exl3[magma_exl3_bits(m->layers[il].exps[0]->type) - 2][m->layers[il].kind == MAGMA_LAYER_ATTENTION] = il;
    for (int bits = 0; bits < 2; bits++)
        for (int k = 0; k < 2; k++)
            if (il_exl3[bits][k] != UINT32_MAX)
                check_exl3_layer(c, il_exl3[bits][k], k == 0 || il_exl3[bits][0] == UINT32_MAX, NULL);
    check_exl3_beside(c);
    // Any type or matrix-vector kernel the forward uses and not met yet: its first matrix in the later
    // layers.
    for (uint32_t il = last; il < hp->n_layer; il++) {
        const magma_tensor *mats[MAX_LAYER_MATS];
        const int n = layer_mats(&m->layers[il], mats);
        for (int i = 0; i < n; i++)
            if (!(c->covered & 1u << mats[i]->type) || !kernel_covered(c, mats[i])) check_matvec(c, mats[i]);
    }
    for (uint32_t type = 0; type < 32; type++) {
        if (want & ~c->covered & 1u << type) {
            snprintf(c->err, sizeof c->err, "no matrix of this type was checked");
            fail(c, magma_type_name(type));
        }
    }

    // Gathered experts: a DeltaNet layer, an attention layer, the first layer of each later type.
    // (EXL3's apart, above).
    if (!is_exl3(&m->layers[0])) check_gather(c, 0);
    if (il_attn != UINT32_MAX && !is_exl3(&m->layers[il_attn])) check_gather(c, il_attn);
    for (int k = 1; k < n_xl; k++)
        if (xl[k] != il_attn && !is_exl3(&m->layers[xl[k]])) check_gather(c, xl[k]);
    if (m->has_mtp && !is_exl3(&m->mtp)) check_gather(c, hp->n_layer);

    // The batched prompt's products: every type over its widest matrix, at 33
    // vectors by 200 rows (partial tiles), 512 by 128 (whole tiles) and 4 by 200 (a prompt's tail,
    // such as the server's after its checkpoint); the gathered products of layer 0 at 33 tokens,
    // gate and down at 200, gate at 4 and down at 1 (experts with no entry), and of each later
    // expert layer the projections that bring their type first.
    int controlled = 0, controlled8 = 0, controlled64 = 0, controlled_halves = 0, controlled_rt = 0;
    for (uint32_t type = 0; type < 32; type++) {
        if (!(want & 1u << type) || 1u << type == type_bit(MAGMA_T_EXL3) ||
            1u << type == type_bit(MAGMA_T_EXL3_3))
            continue;
        const magma_tensor *t = widest_of_type(c, type, xl, n_xl, 0);
        if (!t) {
            snprintf(c->err, sizeof c->err, "no matrix of this type");
            fail(c, magma_type_name(type));
            continue;
        }
        check_matmul(c, t, 33, 200, !controlled);
        controlled = 1;
        check_matmul(c, t, 512, 128, 0);
        check_matmul(c, t, 4, 200, 0);
        // The 64-vector tile: partial row and vector tiles, whole tiles, then a tile's least vectors.
        if (magma_k_matmul64_has(type)) {
            check_matmul64(c, t, 100, 200, !controlled64);
            controlled64 = 1;
            check_matmul64(c, t, 128, 256, 0);
            check_matmul64(c, t, 64, 200, 0);
        }
        // The same over halves: the matrix's alone, with 4 and 2 rows past the last whole tile, then the
        // vectors' too, then 16 rows past it and room for the first slice only.
        if (magma_k_matmul_halves_has(type)) {
            const uint64_t all = t->ne[1] * t->ne[2] * t->ne[3];
            check_matmul_halves(c, t, MAGMA_K_MM_HALF_TOK + 8, 196, 130, 1, !controlled_halves);
            controlled_halves = 1;
            if (all >= 2 * MAGMA_K_MM_HALF_ROWS && t->ne[0] <= 2048)
                check_matmul_halves(c, t, MAGMA_K_MM_HALF_TOK + 8, MAGMA_K_MM_HALF_ROWS + 8, 130, 1, 0);
            check_matmul_halves(c, t, MAGMA_K_MM_HALF_TOK, 80, 64, 0, 0);
        }
        // The register tile: every step size over 200 rows (its 8-row tiles, the last partial), then
        // 2056 rows (its 16-row tiles where the matrix has them, the last partial).
        if (magma_k_matmul_rt_has(type)) {
            for (uint32_t n = 1; n <= MAGMA_MVTIME_MAX_TOK; n++)
                check_matmul_rt(c, t, n, 200, n == 2 && !controlled_rt);
            controlled_rt = 1;
            check_matmul_rt(c, t, 8, 2056, 0);
            check_matmul_rt(c, t, 5, 2056, 0);
            // the longest rows, split over the most simdgroups the kernel's registers allow
            const magma_tensor *tl = widest_of_type(c, type, xl, n_xl, 1);
            if (tl != t) {
                check_matmul_rt(c, tl, 8, 200, 0);
                check_matmul_rt(c, tl, 3, 200, 0);
            }
            // a matrix of few long rows, split along K across groups, at every
            // step size over its rows' first 200 (a slice of it)
            const magma_tensor *ts = widest_of_type(c, type, xl, n_xl, 2);
            for (uint32_t n = 1; ts && n <= MAGMA_MVTIME_MAX_TOK; n++) check_matmul_rt(c, ts, n, 200, 0);
        }
        // The 8-vector tile: every step size over a partial row tile, then whole tiles, then several
        // vector tiles.
        if (!magma_k_matmul8_has(type)) continue;
        for (uint32_t n = 1; n <= MAGMA_MVTIME_MAX_TOK; n++) check_matmul8(c, t, n, 200, n == 2 && !controlled8);
        controlled8 = 1;
        check_matmul8(c, t, 8, 128, 0);
        check_matmul8(c, t, 33, 200, 0);
    }
    // the fast mode's shared expert in one launch, every step size
    for (uint32_t n = 1; n <= MAGMA_MVTIME_MAX_TOK; n++) check_matmul_rt_swiglu(c, 0, n, n == 2);
    // the exact mode's at one row on the first layer it takes, and the router's pair at one and eight
    // tokens with one guess, and at eight and three with one guess a token
    const int before = c->checks;
    for (uint32_t il = 0; il < hp->n_layer && c->checks == before; il++) check_matvec_swiglu(c, il);
    check_route_pair(c, 1, 1);
    check_route_pair(c, 8, 1);
    check_route_pair(c, 8, 8);
    check_route_pair(c, 3, 3);
    // An expert serves about a third of the tokens, so its tiles of 32 entries hold about 11 at 33
    // tokens, 20 at 60 and 1 or 2 at 4, with full tiles and remainders at 200: the kernel's blocks
    // of 8 entries are each met full, partial and empty in both of a tile's halves.
    if (!is_exl3(&m->layers[0])) {
        for (int proj = 0; proj < MAGMA_N_PROJ; proj++) check_matmul_id(c, 0, proj, 33, proj == MAGMA_PROJ_GATE);
        check_matmul_id(c, 0, MAGMA_PROJ_GATE, 60, 0);
        check_matmul_id(c, 0, MAGMA_PROJ_DOWN, 60, 0);
        check_matmul_id(c, 0, MAGMA_PROJ_GATE, 200, 0);
        check_matmul_id(c, 0, MAGMA_PROJ_DOWN, 200, 0);
        check_matmul_id(c, 0, MAGMA_PROJ_GATE, 4, 0);
        check_matmul_id(c, 0, MAGMA_PROJ_DOWN, 1, 0);
    }
    check_router_copy(c, 0);
    check_router_copy(c, hp->n_layer - 1);
    for (int k = 1; k < n_xl; k++)
        for (int proj = 0; proj < MAGMA_N_PROJ; proj++)
            if (xl_new[k] & 1u << proj && !is_exl3(&m->layers[xl[k]])) check_matmul_id(c, xl[k], proj, 33, 0);
    for (int proj = 0; m->has_mtp && !is_exl3(&m->mtp) && proj < MAGMA_N_PROJ; proj++) check_matmul_id(c, hp->n_layer, proj, 33, 0);

    // A draft's verification through a DeltaNet layer, each token against itself alone; timed.
    for (uint32_t n = 2; n <= MAGMA_MVTIME_MAX_TOK; n++) check_dn_steps(c, n, n == 2, 1);
    // A DeltaNet layer's tail in one launch against its four, decode and verification; timed.
    for (uint32_t n = 1; n <= MAGMA_MVTIME_MAX_TOK; n++) check_dn_tail(c, n, n <= 2, 1);
    if (hp->hc) {  // a layer's down product, with the injections' rows, and the head's, without
        const uint32_t rows[] = {hp->hc_rank + hp->hc, hp->hc_rank}, toks[] = {1, 3, MAGMA_K_RT_MAX_TOK};
        for (int r = 0; r < 2; r++)
            for (int k = 0; k < 3; k++) {
                check_hc_bottleneck(c, rows[r], toks[k], 1);
                check_hc_bottleneck(c, rows[r], toks[k], MAGMA_K_RT_SPLIT);
            }
        // a micro-batch's tail of 3 tokens (the norm alone splits its 12 rows) and 33 tokens
        check_hc_combine_norm(c, 3);
        check_hc_combine_norm(c, 33);
        // the up product with the mixed streams: below the fused tile (the two kernels), one whole
        // vector tile, a partial one, two whole ones
        const uint32_t up_toks[] = {3, 64, 100, 128};
        for (int k = 0; k < 4; k++) check_hc_mixed_product(c, c->m->layers[0].hc_attn_up, up_toks[k], HCP_MM);
        // the decode step's: one vector fused, two the two kernels
        check_hc_mixed_product(c, c->m->layers[0].hc_attn_up, 1, HCP_MV);
        check_hc_mixed_product(c, c->m->layers[0].hc_ffn_up, 1, HCP_MV);
        check_hc_mixed_product(c, c->m->layers[0].hc_attn_up, 2, HCP_MV);
        // the fast mode's: rt1 at one vector, the tile at 2 to 8, on a Q8_0 and a Q6_K up (an IQ type
        // falls back to the two kernels)
        const magma_tensor *ups[2] = {c->m->layers[0].hc_attn_up, NULL};
        for (uint32_t il = 0; il < c->m->hp.n_layer && !ups[1]; il++)
            for (int k = 0; k < 2 && !ups[1]; k++) {
                const magma_tensor *u = k ? c->m->layers[il].hc_ffn_up : c->m->layers[il].hc_attn_up;
                if (u && u->type != ups[0]->type && magma_k_matmul_rt_has(u->type)) ups[1] = u;
            }
        const uint32_t rt_toks[] = {1, 2, 5, 8};
        for (int u = 0; u < 2 && ups[u]; u++)
            for (int k = 0; k < 4; k++) check_hc_mixed_product(c, ups[u], rt_toks[k], HCP_RT);
        // the decode step's on the other format's up (Q6_K's one-block rows)
        if (ups[1]) check_hc_mixed_product(c, ups[1], 1, HCP_MV);
    }

    // The checks below assume qwen35moe's tensors. qwen4exp's mixers, n-gram block and gate are
    // checked inside its whole layers against the reference (magma ref --check-layers).
    if (hp->arch == MAGMA_ARCH_QWEN4EXP) {
        printf("%-4s %s\n", "info", "qwen4exp: products only here; its other kernels in magma ref --check-layers");
        return;
    }

    // The small kernels.
    check_norm(c, m->layers[0].attn_norm, hp->n_embd, 1);
    if (il_attn != UINT32_MAX) check_norm(c, m->layers[il_attn].q_norm, hp->head_dim, hp->n_head);
    check_swiglu(c);
    {
        float x[IN_LEN], logits[MAGMA_ROUTE_MAX_EXPERTS];
        fill(x, hp->n_embd, 1.0f);
        const magma_tensor *r = m->layers[0].router;
        const uint32_t nu = hp->n_expert_used, nn = hp->n_expert_norm;
        if (magma_ref_matvec(r->type, magma_tensor_data(m, r), magma_tensor_row_bytes(r), hp->n_embd, hp->n_expert, x,
                           logits) != 0) {
            ref_refused(c, "route blk.0 router logits of a random input");
        } else {
            check_route(c, logits, nu, nn, "route blk.0 router logits of a random input");
            if (nu == nn && nn > 2)  // as --experts routes, unless it already does
                check_route(c, logits, nn - 2, nn, "route the same logits, two experts fewer");
        }
        memset(logits, 0, sizeof logits);
        check_route(c, logits, nu, nn, "route all logits equal (ties to the lower id)");
    }
    check_route_nan(c);
    check_moe_combine(c, 0);
    for (uint32_t n = 2; n <= MAGMA_MVTIME_MAX_TOK; n++) check_moe_steps(c, 0, n, n == 2, 1);
    check_add(c);
    check_copy_rows(c);

    // Attention: rotary at the 66-token prompt's last position and far out, where the f32 angle
    // loses the most; flash attention from one position up to each of its 1, 2 and 4 simdgroups;
    // a few queries (one kernel, no reduction); a prompt's micro-batch through the matrix kernel,
    // at the cache's start with a last block of 8 queries half full, deep in the cache with whole
    // blocks, and just over its 20 queries far out; the sparse path just past its 512 pools and
    // deep in the cache.
    if (il_attn != UINT32_MAX) {
        check_head_norm_rope(c, il_attn, 65, 1);
        check_head_norm_rope(c, il_attn, 5000, 0);
        const uint32_t positions[] = {0, 21, 65, 2100, 5000};
        for (size_t i = 0; i < sizeof positions / sizeof positions[0]; i++)
            check_flash_attn(c, 1, positions[i], positions[i] == 21, 0);
        check_flash_attn(c, 5, 300, 1, 0);
        check_flash_attn(c, 36, 36, 1, 0);
        check_flash_attn(c, 64, 2100, 1, 0);
        check_flash_attn(c, 21, 16383, 0, 0);
        check_flash_attn(c, 1, 2100, 1, 1);
        check_flash_attn(c, 1, 30000, 0, 1);
        // A prompt's sparse queries, each with its own pools (fa_gqa_sparse_p on qwen4exp's heads).
        check_flash_attn(c, 3, 2100, 0, 1);
        check_flash_attn(c, 24, 2100, 1, 1);
        check_flash_attn(c, 64, 30000, 0, 1);
        // The 8-bit KV cache: its writer, then the sparse path from q8_0 blocks.
        check_kv_to_q8(c, 0);
        check_kv_to_q8(c, 1);  // the quality screen's: the values at q4_0's levels
        check_flash_attn(c, 1, 2100, 1, 2);
        check_flash_attn(c, 1, 30000, 0, 2);
        check_flash_attn(c, 24, 2100, 1, 2);
        check_flash_attn(c, 64, 30000, 0, 2);
        // A draft's verification, each query against itself alone: across a block, across the 2,048
        // and 4,096 positions where a query's simdgroups double (two launch pairs), across qwen4exp's
        // first sparse position (2,051: 513 pools of 4), at 8K and 30K timed; sparse at 8K and 30K
        // timed.
        for (uint32_t n = 2; n <= MAGMA_MVTIME_MAX_TOK; n++) check_fa_steps(c, n, 30, 0, 0, 0, 0);
        check_fa_steps(c, 4, 2045, 0, 0, 0, 0);
        check_fa_steps(c, 4, 4094, 0, 0, 0, 0);
        check_fa_steps(c, 4, 2048, 1, 3, 0, 0);
        check_fa_steps(c, 4, 2050, 1, 1, 0, 0);
        check_fa_steps(c, 4, 2048, 2, 3, 0, 0);
        check_fa_steps(c, 4, 2050, 2, 1, 0, 0);
        for (int sp = 0; sp < 3; sp++) check_fa_steps(c, 1, 8190, sp, 0, 0, 0);  // a decode step's (step 17)
        for (int sp = 0; sp < 3; sp++)  // dense, sparse, sparse from the q8_0 caches
            for (uint32_t n = 2; n <= MAGMA_MVTIME_MAX_TOK; n++) {
                check_fa_steps(c, n, 8190, sp, 0, n == 2, 1);
                check_fa_steps(c, n, 30000, sp, 0, 0, 1);
            }
    }
}

#define MVT_MATS 2048  // dense products of one decode step: up to 64 layers of layer_mats, and the head
#define MVT_REPS 5
_Static_assert(MAGMA_MVTIME_MAX_TOK <= MAGMA_MATVEC_MAX_TOK, "mvtime launches more vectors than magma_k_matvec_n takes");
_Static_assert(MAGMA_MVTIME_MAX_TOK == MAGMA_FWD_MAX_STEP, "the kernel checks cover every step the forward takes");

#define MVT_GROUPS 64  // distinct kernel and shape pairs among those products

typedef struct {
    uint32_t type, ncols, nrows;
    magma_arg w;
    int group;       // index into the kernel and shape groups
    uint32_t parts;  // the register tile's partial sums, more than 1 for a hyper-connection down product (hc_mix)
} mvt_mat;

typedef struct {
    const char *kernel;
    uint32_t ncols, nrows;
    int count;
    uint64_t bytes;
} mvt_group;

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// Ends a batch whose launches returned rc: 0 with *ms its GPU time, or -1 with the reason in err.
static int mvt_end(magma_batch *b, int rc, double *ms, char *err, size_t err_len) {
    static double start[MAGMA_BATCH_MAX_SEGMENTS], end[MAGMA_BATCH_MAX_SEGMENTS];
    uint32_t n_seg = 0;
    char end_err[512];
    const int rc_end = magma_batch_end_timed(b, start, end, &n_seg, NULL, end_err, sizeof end_err);
    if (rc == 0 && rc_end != 0) snprintf(err, err_len, "%s", end_err);
    if (rc || rc_end) return -1;
    *ms = (end[n_seg - 1] - start[0]) * 1e3;
    return 0;
}

// The kernels mvtime times the dense products on.
typedef enum { MVT_MV, MVT_MM, MVT_MM8, MVT_RT, MVT_KINDS } mvt_kind;

// Launches m on n_tok vectors through kind's kernels: for MVT_MM8 the 8-vector tile where the type
// has one, else the matrix-matrix kernels; for MVT_RT the register tile where the type has one, m's
// partial sums left unadded (the bottleneck adds them), else the matrix-vector kernels (the fast
// mode's choice).
static int mvt_dense_launch(magma_batch *b, mvt_kind kind, const mvt_mat *m, uint32_t n_tok, magma_arg x,
                            magma_arg y, char *err, size_t err_len) {
    switch (kind) {
    case MVT_MV: return magma_k_matvec_n(b, m->type, m->ncols, m->nrows, n_tok, m->w, x, y, err, err_len);
    case MVT_MM: return magma_k_matmul(b, m->type, m->ncols, m->nrows, n_tok, m->w, x, y, err, err_len);
    case MVT_MM8:
        return magma_k_matmul8_has(m->type)
                   ? magma_k_matmul8(b, m->type, m->ncols, m->nrows, n_tok, m->w, x, y, err, err_len)
                   : magma_k_matmul(b, m->type, m->ncols, m->nrows, n_tok, m->w, x, y, err, err_len);
    case MVT_RT:
        return magma_k_matmul_rt_has(m->type)
                   ? magma_k_matmul_rt(b, m->type, m->ncols, m->nrows, m->nrows, n_tok, m->parts, m->w, x, y, err,
                                       err_len)
                   : magma_k_matvec_n(b, m->type, m->ncols, m->nrows, n_tok, m->w, x, y, err, err_len);
    case MVT_KINDS: break;
    }
    snprintf(err, err_len, "unknown kernel kind %d", (int)kind);
    return -1;
}

// GPU time of one batch launching, n_tok vectors each, the matrices of mats in group `group` (every
// one when negative), through kind's kernels (mvt_dense_launch). 0 with *ms set, -1 with the reason in err.
static int mvt_run(magma_gpu *gpu, const mvt_mat *mats, int n_mats, int group, mvt_kind kind, uint32_t n_tok,
                   magma_buf *x, magma_buf *y, double *ms, char *err, size_t err_len) {
    magma_batch *b = magma_batch_begin(gpu);
    if (!b) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    int rc = 0;
    for (int i = 0; rc == 0 && i < n_mats; i++)
        if (group < 0 || mats[i].group == group)
            rc = mvt_dense_launch(b, kind, &mats[i], n_tok, at(x, 0), at(y, 0), err, err_len);
    return mvt_end(b, rc, ms, err, err_len);
}

// The dense products of one decode step, grouped by kernel and shape.
typedef struct {
    mvt_mat mats[MVT_MATS];
    mvt_group groups[MVT_GROUPS];
    int n_mats, n_groups;
    uint32_t max_cols, max_rows;
    uint64_t bytes;
} mvt_dense;

// Adds a product of nrows rows of ncols values of type, size bytes at w, a hyper-connection down
// product with hc_down. 0, or -1 with the reason in err.
static int mvt_dense_add(mvt_dense *d, uint32_t type, uint32_t ncols, uint32_t nrows, magma_arg w, uint64_t size,
                         int hc_down, char *err, size_t err_len) {
    const char *kernel = magma_k_matvec_kernel(type, ncols, nrows);
    if (d->n_mats == MVT_MATS || !kernel) {
        snprintf(err, err_len, "%s", !kernel ? "no matrix-vector kernel" : "more matrices than the timing holds");
        return -1;
    }
    int g = 0;
    while (g < d->n_groups &&
           !(strcmp(d->groups[g].kernel, kernel) == 0 && d->groups[g].ncols == ncols && d->groups[g].nrows == nrows))
        g++;
    if (g == MVT_GROUPS) {
        snprintf(err, err_len, "more kernel and shape pairs than the timing holds");
        return -1;
    }
    if (g == d->n_groups) d->groups[d->n_groups++] = (mvt_group){kernel, ncols, nrows, 0, 0};
    d->mats[d->n_mats++] = (mvt_mat){type, ncols, nrows, w, g, hc_down ? magma_k_matmul_rt_parts(type, ncols, nrows) : 1};
    d->groups[g].count++;
    d->groups[g].bytes += size;
    if (ncols > d->max_cols) d->max_cols = ncols;
    if (nrows > d->max_rows) d->max_rows = nrows;
    d->bytes += size;
    return 0;
}

// Times and prints the step's dense products for 1 to MAGMA_MVTIME_MAX_TOK vectors each, all of them
// in one batch and then by kernel and shape, through the matrix-vector kernels the forward's steps
// use, through the prompt's matrix-matrix kernels, through their 8-vector tile (what
// the fast mode's dense products cost on each) and through the register tile, the four
// alternated. 0, or -1 with the reason in err.
static int mvt_dense_time(const mvt_dense *d, magma_gpu *gpu, char *err, size_t err_len) {
    static double ms[MVT_KINDS][MVT_GROUPS + 1][MAGMA_MVTIME_MAX_TOK][MVT_REPS];
    magma_buf *x = magma_buf_new(gpu, (uint64_t)MAGMA_MVTIME_MAX_TOK * d->max_cols * sizeof(float));
    uint64_t y_rows = d->max_rows;  // or a split product's partial sums
    for (int i = 0; i < d->n_mats; i++)
        if ((uint64_t)d->mats[i].parts * d->mats[i].nrows > y_rows) y_rows = (uint64_t)d->mats[i].parts * d->mats[i].nrows;
    magma_buf *y = magma_buf_new(gpu, (uint64_t)MAGMA_MVTIME_MAX_TOK * y_rows * sizeof(float));
    int ok = x && y;
    if (!ok) snprintf(err, err_len, "out of memory");
    double warm;
    if (ok) {
        fill(magma_buf_ptr(x), (size_t)MAGMA_MVTIME_MAX_TOK * d->max_cols, 1.0f);
        for (int kind = 0; ok && kind < MVT_KINDS; kind++)  // pages the weights in
            ok = mvt_run(gpu, d->mats, d->n_mats, -1, (mvt_kind)kind, 1, x, y, &warm, err, err_len) == 0;
    }
    for (int rep = 0; ok && rep < MVT_REPS; rep++)
        for (int j = 0; ok && j < MAGMA_MVTIME_MAX_TOK; j++) {
            const int n = (j + rep) % MAGMA_MVTIME_MAX_TOK;
            for (int g = -1; ok && g < d->n_groups; g++)
                for (int k = 0; ok && k < MVT_KINDS; k++) {
                    const int kind = (k + rep) % MVT_KINDS;
                    ok = mvt_run(gpu, d->mats, d->n_mats, g, (mvt_kind)kind, (uint32_t)n + 1, x, y,
                                 &ms[kind][g + 1][n][rep], err, err_len) == 0;
                }
        }
    if (y) magma_buf_free(y);
    if (x) magma_buf_free(x);
    if (!ok) return -1;
    double all[MVT_KINDS] = {0};
    for (int mm = 0; mm < MVT_KINDS; mm++) {
        if (mm == MVT_MV)
            printf("%d dense products per step, %.3f GB of weights, %d kernel and shape pairs; GPU ms per batch, median "
                   "of %d\n",
                   d->n_mats, d->bytes / 1e9, d->n_groups, MVT_REPS);
        else if (mm == MVT_MM)
            printf("the same products through the prompt's matrix-matrix kernels (magma_k_matmul), grouped as above\n");
        else if (mm == MVT_MM8)
            printf("the same products through their 8-vector tile where the type has one (magma_k_matmul8), grouped "
                   "as above\n");
        else
            printf("the same products through the register tile where the type has one (magma_k_matmul_rt), grouped "
                   "as above\n");
        printf("%-24s %13s %4s", "kernel", "cols x rows", "n");
        for (int n = 1; n <= MAGMA_MVTIME_MAX_TOK; n++) printf("  %7s%d", "x", n);
        printf("  x%d/x1      MB  GB/s x1\n", MAGMA_MVTIME_MAX_TOK);
        for (int g = -1; g < d->n_groups; g++) {
            double med[MAGMA_MVTIME_MAX_TOK];
            for (int n = 0; n < MAGMA_MVTIME_MAX_TOK; n++) {
                qsort(ms[mm][g + 1][n], MVT_REPS, sizeof(double), cmp_double);
                med[n] = ms[mm][g + 1][n][MVT_REPS / 2];
            }
            const double mb = (g < 0 ? d->bytes : d->groups[g].bytes) / 1e6;
            if (g < 0) {
                printf("%-24s %13s %4d", "all", "", d->n_mats);
                all[mm] = med[MAGMA_MVTIME_MAX_TOK - 1];
            } else {
                const char *k = d->groups[g].kernel;
                char shape[32];
                snprintf(shape, sizeof shape, "%ux%u", d->groups[g].ncols, d->groups[g].nrows);
                printf("%-24s %13s %4d", k + (strncmp(k, "kernel_mul_mv_", 14) ? 0 : 14), shape, d->groups[g].count);
            }
            for (int n = 0; n < MAGMA_MVTIME_MAX_TOK; n++) printf("  %8.3f", med[n]);
            printf("  %6.2f  %6.0f  %7.0f\n", med[MAGMA_MVTIME_MAX_TOK - 1] / med[0], mb, mb / med[0]);
        }
    }
    printf("all dense products at %d vectors: %.3f ms matrix-vector, %.3f ms matrix-matrix, %.3f ms 8-vector tile, "
           "%.3f ms register tile\n",
           MAGMA_MVTIME_MAX_TOK, all[MVT_MV], all[MVT_MM], all[MVT_MM8], all[MVT_RT]);
    return 0;
}

// One layer's routed experts of one projection as the file stores them: n_expert matrices of nrows
// rows of ncols values, expert_bytes apart from data, which is NULL for a layer without them.
// `magma mvtime` fills a step's from the open model, `magma exptime` from a bare GGUF.
typedef struct {
    uint32_t type, ncols, nrows;
    uint64_t expert_bytes;
    const uint8_t *data;
} mvt_exps;

typedef struct {
    uint32_t n_layer, n_expert, n_expert_used;
    mvt_exps exps[MAGMA_MAX_LAYERS][MAGMA_N_PROJ];
} mvt_step;

// Whether layer il's gate and up go in one launch: the rule of the forward's experts_gate_up (fwd.c).
static int mvt_paired(const mvt_step *st, uint32_t il) {
    const mvt_exps *g = &st->exps[il][MAGMA_PROJ_GATE], *u = &st->exps[il][MAGMA_PROJ_UP];
    return g->data && u->data && g->type == u->type && g->ncols == u->ncols && g->nrows == u->nrows &&
           g->expert_bytes == u->expert_bytes;
}

// The step's launches of one type and shape: a pair (gate and up), a single gate or up, or a down.
typedef struct {
    uint32_t type, ncols, nrows;
    int paired, shared;
    int count;       // launches
    uint64_t bytes;  // the chosen experts' at 1 token
} mvt_xgroup;

// The gathered expert products of one decode step: every layer's gate, up and down
// projections, launched as the forward launches them (gate and up as one pair where it pairs them),
// each over a pool of MAGMA_MVTIME_MAX_TOK * n_expert_used of the layer's
// own experts copied from the file, for 1 to MAGMA_MVTIME_MAX_TOK tokens. Mode 0 gives every token
// the same experts, mode 1 each token experts of its own: the two ends of how much a draft's tokens
// share. Modes 2 and 3 are modes 0 and 1 on the prompt's gathered matrix-matrix kernel, as the
// forward's prompt launches it. Slot s of layer il's pools holds expert
// (s + il * n_slot) % n_expert.
typedef struct {
    const mvt_step *st;
    magma_buf *pool[MAGMA_MAX_LAYERS][MAGMA_N_PROJ];
    int group[MAGMA_MAX_LAYERS][MAGMA_N_PROJ];  // index into groups; up's is gate's when paired
    uint32_t n_slot, max_cols, max_rows;
    magma_buf *table, *ids, *x, *y, *y_b, *scratch;
    mvt_xgroup groups[MVT_GROUPS];
    int n_groups, n_mats, n_launches;
    uint64_t bytes;  // the chosen experts' at 1 token
} mvt_gather;

static uint32_t mvt_expert(const mvt_gather *g, uint32_t il, uint32_t s) {
    return (uint32_t)(((uint64_t)s + (uint64_t)il * g->n_slot) % g->st->n_expert);
}

static void mvt_gather_close(mvt_gather *g) {
    magma_buf **bufs[] = {&g->scratch, &g->y_b, &g->y, &g->x, &g->ids, &g->table};
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        if (*bufs[i]) magma_buf_free(*bufs[i]), *bufs[i] = NULL;
    for (uint32_t il = 0; il < MAGMA_MAX_LAYERS; il++)
        for (int p = 0; p < MAGMA_N_PROJ; p++)
            if (g->pool[il][p]) magma_buf_free(g->pool[il][p]), g->pool[il][p] = NULL;
}

// Copies the step's pools from the file and sets the buffers up. 0, or -1 with the reason in err and
// g closed.
static int mvt_gather_open(mvt_gather *g, magma_gpu *gpu, const mvt_step *st, char *err, size_t err_len) {
    memset(g, 0, sizeof *g);
    g->st = st;
    const uint32_t nu = st->n_expert_used;
    g->n_slot = MAGMA_MVTIME_MAX_TOK * nu;
    if (nu == 0 || g->n_slot > st->n_expert) {
        snprintf(err, err_len, "gathered timing: %u slots for %u experts", g->n_slot, st->n_expert);
        return -1;
    }
    for (uint32_t il = 0; il < st->n_layer; il++) {
        const int paired = mvt_paired(st, il);
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const mvt_exps *e = &st->exps[il][p];
            if (!e->data) continue;
            const uint64_t eb = e->expert_bytes;
            magma_buf *pool = g->pool[il][p] = magma_buf_new(gpu, g->n_slot * eb);
            if (!pool) goto oom;
            for (uint32_t s = 0; s < g->n_slot; s++)  // n_slot distinct experts, a different run per layer
                memcpy((uint8_t *)magma_buf_ptr(pool) + s * eb, e->data + (uint64_t)mvt_expert(g, il, s) * eb, eb);
            if (e->ncols > g->max_cols) g->max_cols = e->ncols;
            if (e->nrows > g->max_rows) g->max_rows = e->nrows;
            g->bytes += nu * eb;
            g->n_mats++;
            if (paired && p == MAGMA_PROJ_UP) {  // in gate's launch
                g->group[il][p] = g->group[il][MAGMA_PROJ_GATE];
                g->groups[g->group[il][p]].bytes += nu * eb;
                continue;
            }
            const int pr = paired && p == MAGMA_PROJ_GATE, shared = p != MAGMA_PROJ_DOWN;
            int k = 0;
            while (k < g->n_groups && !(g->groups[k].type == e->type && g->groups[k].ncols == e->ncols &&
                                        g->groups[k].nrows == e->nrows && g->groups[k].paired == pr &&
                                        g->groups[k].shared == shared))
                k++;
            if (k == MVT_GROUPS) {
                snprintf(err, err_len, "gathered timing: more kinds of launch than %d", MVT_GROUPS);
                mvt_gather_close(g);
                return -1;
            }
            if (k == g->n_groups) g->groups[g->n_groups++] = (mvt_xgroup){e->type, e->ncols, e->nrows, pr, shared, 0, 0};
            g->group[il][p] = k;
            g->groups[k].count++;
            g->groups[k].bytes += nu * eb;
            g->n_launches++;
        }
    }
    g->table = magma_buf_new(gpu, g->n_slot * sizeof(int32_t));
    g->ids = magma_buf_new(gpu, 2 * g->n_slot * sizeof(int32_t));
    g->x = magma_buf_new(gpu, (uint64_t)g->n_slot * g->max_cols * sizeof(float));
    g->y = magma_buf_new(gpu, (uint64_t)g->n_slot * g->max_rows * sizeof(float));
    g->y_b = magma_buf_new(gpu, (uint64_t)g->n_slot * g->max_rows * sizeof(float));
    g->scratch = magma_buf_new(gpu, magma_k_matmul_id_scratch_bytes(MAGMA_MVTIME_MAX_TOK, nu, g->n_slot));
    if (!g->table || !g->ids || !g->x || !g->y || !g->y_b || !g->scratch) goto oom;
    int32_t *table = magma_buf_ptr(g->table), *ids = magma_buf_ptr(g->ids);
    for (uint32_t s = 0; s < g->n_slot; s++) {
        table[s] = (int32_t)s;
        ids[s] = (int32_t)(s % nu);       // mode 0: token k's slot s takes expert s
        ids[g->n_slot + s] = (int32_t)s;  // mode 1: token k's slot s takes expert k * nu + s
    }
    fill(magma_buf_ptr(g->x), (size_t)g->n_slot * g->max_cols, 1.0f);
    return 0;
oom:
    snprintf(err, err_len, "gathered timing: out of memory");
    mvt_gather_close(g);
    return -1;
}

// Layer il's launch of projection p, or of gate and up when paired, for n_tok tokens of mode;
// single forces one projection's own launch.
static int mvt_launch(magma_batch *b, const mvt_gather *g, uint32_t il, int p, int single, int mode, uint32_t n_tok,
                      char *err, size_t err_len) {
    const mvt_step *st = g->st;
    const mvt_exps *e = &st->exps[il][p];
    const magma_arg ids = at(g->ids, (uint64_t)mode * g->n_slot * sizeof(int32_t));
    if (!single && p == MAGMA_PROJ_GATE && mvt_paired(st, il))
        return magma_k_matvec_id_pair(b, e->type, e->ncols, e->nrows, g->n_slot, e->expert_bytes, st->n_expert_used,
                                    n_tok, at(g->pool[il][p], 0), at(g->pool[il][MAGMA_PROJ_UP], 0), at(g->x, 0), ids,
                                    at(g->table, 0), g->n_slot, at(g->y, 0), at(g->y_b, 0), err, err_len);
    return magma_k_matvec_id(b, e->type, e->ncols, e->nrows, g->n_slot, e->expert_bytes, st->n_expert_used, n_tok,
                           p != MAGMA_PROJ_DOWN, at(g->pool[il][p], 0), at(g->x, 0), ids, at(g->table, 0), g->n_slot,
                           at(g->y, 0), err, err_len);
}

// Layer il's products on the prompt's gathered matrix-matrix kernel for n_tok tokens of the ids of
// mode (0 or 1), as prompt_routed launches them: the grouping of the entries by expert, gate and up
// as one concurrent group, then down.
static int mvt_mm_layer(magma_batch *b, const mvt_gather *g, uint32_t il, int mode, uint32_t n_tok, char *err,
                        size_t err_len) {
    const mvt_step *st = g->st;
    const uint32_t nu = st->n_expert_used;
    const magma_arg ids = at(g->ids, (uint64_t)mode * g->n_slot * sizeof(int32_t)), sc = at(g->scratch, 0);
    if (magma_k_matmul_id_map(b, n_tok, nu, g->n_slot, ids, sc, err, err_len) != 0) return -1;
    int rc = 0;
    magma_batch_concurrent(b, 1);
    for (int p = 0; rc == 0 && p < MAGMA_N_PROJ; p++) {
        const mvt_exps *e = &st->exps[il][p];
        if (p == MAGMA_PROJ_DOWN) magma_batch_concurrent(b, 0);
        if (!g->pool[il][p]) continue;
        rc = magma_k_matmul_id(b, e->type, e->ncols, e->nrows, g->n_slot, e->expert_bytes, n_tok, nu, g->n_slot,
                             p != MAGMA_PROJ_DOWN, at(g->pool[il][p], 0), at(g->x, 0), at(g->table, 0), sc,
                             at(p == MAGMA_PROJ_UP ? g->y_b : g->y, 0), err, err_len);
    }
    magma_batch_concurrent(b, 0);
    return rc;
}

// One batch of the step's launches in group `group` (every one when negative; modes 2 and 3 take
// every one) for n_tok tokens of mode. 0 with *ms its GPU time, or -1 with the reason in err.
static int mvt_gather_run(const mvt_gather *g, magma_gpu *gpu, int mode, uint32_t n_tok, int group, double *ms,
                          char *err, size_t err_len) {
    magma_batch *b = magma_batch_begin(gpu);
    if (!b) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    int rc = 0;
    if (mode >= 2) {
        for (uint32_t il = 0; rc == 0 && il < g->st->n_layer; il++)
            rc = mvt_mm_layer(b, g, il, mode - 2, n_tok, err, err_len);
        return mvt_end(b, rc, ms, err, err_len);
    }
    for (uint32_t il = 0; rc == 0 && il < g->st->n_layer; il++) {
        const int paired = mvt_paired(g->st, il);
        for (int p = 0; rc == 0 && p < MAGMA_N_PROJ; p++)
            if (g->pool[il][p] && !(paired && p == MAGMA_PROJ_UP) && (group < 0 || g->group[il][p] == group))
                rc = mvt_launch(b, g, il, p, 0, mode, n_tok, err, err_len);
    }
    return mvt_end(b, rc, ms, err, err_len);
}

// Times and prints the gathered products of one decode step, then each kind of launch alone at 1
// token. 0, or -1 with the reason in err.
static int mvt_gather_time(const mvt_gather *g, magma_gpu *gpu, char *err, size_t err_len) {
    static double ms[4][MAGMA_MVTIME_MAX_TOK][MVT_REPS], gms[MVT_GROUPS][MVT_REPS];
    double warm;
    if (mvt_gather_run(g, gpu, 1, MAGMA_MVTIME_MAX_TOK, -1, &warm, err, err_len) != 0 ||
        mvt_gather_run(g, gpu, 3, MAGMA_MVTIME_MAX_TOK, -1, &warm, err, err_len) != 0)
        return -1;
    for (int rep = 0; rep < MVT_REPS; rep++)
        for (int j = 0; j < MAGMA_MVTIME_MAX_TOK; j++) {
            const int n = (j + rep) % MAGMA_MVTIME_MAX_TOK;
            for (int mode = 0; mode < 4; mode++)
                if (mvt_gather_run(g, gpu, mode, (uint32_t)n + 1, -1, &ms[mode][n][rep], err, err_len) != 0) return -1;
        }
    for (int rep = 0; rep < MVT_REPS; rep++)
        for (int j = 0; j < g->n_groups; j++) {
            const int k = (j + rep) % g->n_groups;
            if (mvt_gather_run(g, gpu, 0, 1, k, &gms[k][rep], err, err_len) != 0) return -1;
        }
    printf("\n%d gathered expert products per step in %d launches, %u experts each, %.3f GB read at 1 token; GPU ms "
           "per batch, median of %d\n",
           g->n_mats, g->n_launches, g->st->n_expert_used, g->bytes / 1e9, MVT_REPS);
    printf("%-38s", "experts of the tokens");
    for (int n = 1; n <= MAGMA_MVTIME_MAX_TOK; n++) printf("  %7s%d", "x", n);
    printf("  x%d/x1  GB/s x1\n", MAGMA_MVTIME_MAX_TOK);
    static const char *const label[4] = {"the same for every token", "their own for each token",
                                         "the same, gathered matrix-matrix", "their own, gathered matrix-matrix"};
    for (int mode = 0; mode < 4; mode++) {
        double med[MAGMA_MVTIME_MAX_TOK];
        for (int n = 0; n < MAGMA_MVTIME_MAX_TOK; n++) {
            qsort(ms[mode][n], MVT_REPS, sizeof(double), cmp_double);
            med[n] = ms[mode][n][MVT_REPS / 2];
        }
        printf("%-38s", label[mode]);
        for (int n = 0; n < MAGMA_MVTIME_MAX_TOK; n++) printf("  %8.3f", med[n]);
        printf("  %6.2f  %7.0f\n", med[MAGMA_MVTIME_MAX_TOK - 1] / med[0], g->bytes / 1e6 / med[0]);
    }
    printf("\nby kind of launch, alone at 1 token: GPU ms per batch, median of %d\n", MVT_REPS);
    printf("%-8s %-7s %-11s %8s %9s %8s %6s\n", "type", "launch", "rows x cols", "launches", "MB read", "ms", "GB/s");
    double sum = 0;
    for (int k = 0; k < g->n_groups; k++) {
        const mvt_xgroup *q = &g->groups[k];
        qsort(gms[k], MVT_REPS, sizeof(double), cmp_double);
        const double med = gms[k][MVT_REPS / 2];
        char shape[24];
        snprintf(shape, sizeof shape, "%ux%u", q->nrows, q->ncols);
        printf("%-8s %-7s %-11s %8d %9.1f %8.3f %6.0f\n", magma_type_name(q->type),
               q->paired ? "gate+up" : q->shared ? "gate/up" : "down", shape, q->count, q->bytes / 1e6, med,
               q->bytes / 1e6 / med);
        sum += med;
    }
    printf("%-8s %-7s %-11s %8d %9.1f %8.3f\n", "sum", "", "", g->n_launches, g->bytes / 1e6, sum);
    return 0;
}

// `magma exptime`'s checks: for each kind of single launch, its first layer's at 1 token against the
// CPU reference of the slots' experts, then against the experts next to them (a control that must
// fail); for each kind of pair, its first layer's results against its two single launches, bit for
// bit, the pair's contract.
static void mvt_gather_check(kc *c, const mvt_gather *g) {
    static const char *const proj[MAGMA_N_PROJ] = {"gate", "up", "down"};
    const mvt_step *st = g->st;
    const uint32_t nu = st->n_expert_used;
    float *ref = malloc((size_t)nu * g->max_rows * sizeof(float)), *pair = malloc(2 * (size_t)nu * g->max_rows * sizeof(float));
    uint8_t seen[MAGMA_MAX_LAYERS][MAGMA_N_PROJ] = {{0}}, seen_pair[MVT_GROUPS] = {0};
    char what[128];
    if (!ref || !pair) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, "gathered checks");
        goto done;
    }
    for (uint32_t il = 0; il < st->n_layer; il++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const mvt_exps *e = &st->exps[il][p];
            if (!e->data) continue;
            const int shared = p != MAGMA_PROJ_DOWN;
            int first = 1;  // the first of its type, shape and input
            for (uint32_t jl = 0; first && jl <= il; jl++)
                for (int q = 0; first && q < MAGMA_N_PROJ; q++) {
                    const mvt_exps *f = &st->exps[jl][q];
                    first = !(seen[jl][q] && f->type == e->type && f->ncols == e->ncols && f->nrows == e->nrows &&
                              (q != MAGMA_PROJ_DOWN) == shared);
                }
            if (!first) continue;
            seen[il][p] = 1;
            snprintf(what, sizeof what, "gather %-7s blk.%u %-4s %ux%u, %u of %u", magma_type_name(e->type), il,
                     proj[p], e->nrows, e->ncols, nu, st->n_expert);
            magma_batch *b = begin(c);
            double ms;
            const int rc = b ? mvt_launch(b, g, il, p, 1, 0, 1, c->err, sizeof c->err) : -1;
            if (!b || finish(c, b, rc, &ms) != 0) {
                fail(c, what);
                continue;
            }
            uint32_t block, bytes;
            if (!magma_type_block(e->type, &block, &bytes)) {
                ref_refused(c, what);
                continue;
            }
            const float *x = magma_buf_ptr(g->x), *y = magma_buf_ptr(g->y);
            for (uint32_t control = 0; control < 2; control++) {
                int refused = 0;
                for (uint32_t s = 0; s < nu; s++) {
                    const uint64_t expert = (mvt_expert(g, il, s) + control) % st->n_expert;
                    refused |= magma_ref_matvec(e->type, e->data + expert * e->expert_bytes,
                                              (uint64_t)e->ncols / block * bytes, e->ncols, e->nrows,
                                              shared ? x : x + (size_t)s * e->ncols, ref + (size_t)s * e->nrows);
                }
                if (control) snprintf(what, sizeof what, "control: blk.%u %s against the experts next to them", il, proj[p]);
                if (refused) {
                    ref_refused(c, what);
                    break;
                }
                report(c, what, magma_rel_err(y, ref, (size_t)nu * e->nrows), control ? -1 : ms, -1, (int)control);
            }
        }
    for (uint32_t il = 0; il < st->n_layer; il++) {
        const int k = g->group[il][MAGMA_PROJ_GATE];
        if (!mvt_paired(st, il) || seen_pair[k]) continue;
        seen_pair[k] = 1;
        const mvt_exps *e = &st->exps[il][MAGMA_PROJ_GATE];
        const uint64_t n = (uint64_t)nu * e->nrows;
        snprintf(what, sizeof what, "pair %-7s blk.%u gate+up %ux%u against its single launches", magma_type_name(e->type),
                 il, e->nrows, e->ncols);
        double ms;
        magma_batch *b = begin(c);
        int rc = b ? mvt_launch(b, g, il, MAGMA_PROJ_GATE, 0, 0, 1, c->err, sizeof c->err) : -1;
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, what);
            continue;
        }
        memcpy(pair, magma_buf_ptr(g->y), n * sizeof(float));
        memcpy(pair + n, magma_buf_ptr(g->y_b), n * sizeof(float));
        b = begin(c);
        rc = b ? mvt_launch(b, g, il, MAGMA_PROJ_UP, 1, 0, 1, c->err, sizeof c->err) : -1;  // up's single into y
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, what);
            continue;
        }
        const uint64_t up_diff = count_diff(pair + n, magma_buf_ptr(g->y), n);
        b = begin(c);
        rc = b ? mvt_launch(b, g, il, MAGMA_PROJ_GATE, 1, 0, 1, c->err, sizeof c->err) : -1;
        if (!b || finish(c, b, rc, &ms) != 0) {
            fail(c, what);
            continue;
        }
        report_exact(c, what, up_diff + count_diff(pair, magma_buf_ptr(g->y), n), 2 * n, 0);
    }
done:
    free(pair);
    free(ref);
}

// The routed experts of a GGUF's compute layers from its keys and tensors alone. 0, or -1 with the
// reason in err.
static int mvt_step_from_gguf(const magma_gguf *gf, mvt_step *st, char *err, size_t err_len) {
    static const char *const proj[MAGMA_N_PROJ] = {"gate", "up", "down"};
    static const char *const keys[] = {"block_count", "nextn_predict_layers", "expert_count", "expert_used_count"};
    magma_str a;
    char k[96];
    uint64_t v[4];
    if (magma_gguf_string(gf, "general.architecture", &a, err, err_len) != 0) return -1;
    for (int i = 0; i < 4; i++) {
        snprintf(k, sizeof k, "%.*s.%s", (int)a.len, a.ptr, keys[i]);
        if (magma_gguf_uint(gf, k, &v[i], err, err_len) != 0) return -1;
    }
    if (v[1] >= v[0] || v[0] - v[1] > MAGMA_MAX_LAYERS || v[3] == 0 || v[3] > v[2] || v[2] > INT32_MAX) {
        magma_errf(err, err_len, "%llu blocks with %llu MTP layers, %llu of %llu experts a token",
                   (unsigned long long)v[0], (unsigned long long)v[1], (unsigned long long)v[3], (unsigned long long)v[2]);
        return -1;
    }
    memset(st, 0, sizeof *st);
    st->n_layer = (uint32_t)(v[0] - v[1]);
    st->n_expert = (uint32_t)v[2];
    st->n_expert_used = (uint32_t)v[3];
    int found = 0;
    for (uint32_t il = 0; il < st->n_layer; il++) {
        int in_layer = 0;
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            snprintf(k, sizeof k, "blk.%u.ffn_%s_exps.weight", il, proj[p]);
            const magma_tensor *t = magma_gguf_tensor(gf, k);
            if (!t) continue;
            if (magma_exl3_bits(t->type)) {
                magma_errf(err, err_len, "%s is EXL3, which this command does not time", k);
                return -1;
            }
            if (t->n_dims != 3 || t->ne[2] != st->n_expert || t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX) {
                magma_errf(err, err_len, "%s is not %u experts of one matrix each", k, st->n_expert);
                return -1;
            }
            st->exps[il][p] = (mvt_exps){t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1], t->size / st->n_expert,
                                         gf->base + gf->data_start + t->offset};
            in_layer++;
        }
        if (in_layer != 0 && in_layer != MAGMA_N_PROJ) {
            magma_errf(err, err_len, "layer %u has %d of the three expert projections", il, in_layer);
            return -1;
        }
        found += in_layer;
    }
    if (found == 0) {
        magma_errf(err, err_len, "no routed experts in the compute layers");
        return -1;
    }
    return 0;
}

// The dense products of a GGUF's decode step found by name: the tensors layer_mats and head_mats
// list for an open model, each copied into a buffer of its own (in bufs, the caller's to free), the
// F32 routers as BF16 copies as the forward reads them. 0, or -1 with the reason in err.
static int mvt_dense_from_gguf(const magma_gguf *gf, uint32_t n_layer, magma_gpu *gpu, mvt_dense *d, magma_buf **bufs,
                               char *err, size_t err_len) {
    static const char *const layer[] = {"attn_qkv",         "attn_qkv_gate",       "ssm_beta",       "ssm_alpha",
                                        "ssm_beta_alpha",   "ssm_out",             "attn_q",         "attn_k",
                                        "attn_v",           "attn_output",         "ffn_gate_inp",   "ffn_gate_shexp",
                                        "ffn_up_shexp",     "ffn_down_shexp",      "ffn_gate_inp_shexp",
                                        "hc_attn_down_inject", "hc_attn_up",       "hc_ffn_down_inject", "hc_ffn_up",
                                        "indexer.q_proj",   "indexer.k_proj",      "ple_key",        "ple_value"};
    static const char *const head[] = {"output", "output_hc_down", "output_hc_up"};
    const size_t n_names = sizeof layer / sizeof layer[0], n_head = sizeof head / sizeof head[0];
    char name[96];
    for (uint32_t il = 0; il <= n_layer; il++)
        for (size_t i = 0; i < (il < n_layer ? n_names : n_head); i++) {
            if (il < n_layer)
                snprintf(name, sizeof name, "blk.%u.%s.weight", il, layer[i]);
            else
                snprintf(name, sizeof name, "%s.weight", head[i]);
            const magma_tensor *t = magma_gguf_tensor(gf, name);
            if (!t) continue;
            const int router = il < n_layer && strcmp(layer[i], "ffn_gate_inp") == 0 && t->type == MAGMA_T_F32;
            const uint64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
            if (t->ne[0] > UINT32_MAX || rows > UINT32_MAX || d->n_mats == MVT_MATS) {
                magma_errf(err, err_len, "%s: %s", name, d->n_mats == MVT_MATS ? "more matrices than the timing holds"
                                                                             : "too large for the timing");
                return -1;
            }
            const uint32_t type = router ? MAGMA_T_BF16 : t->type, ncols = (uint32_t)t->ne[0], nrows = (uint32_t)rows;
            const uint64_t size = router ? t->size / 2 : t->size, read = magma_k_matvec_read_bytes(type, ncols, nrows);
            if (!magma_k_matvec_kernel(type, ncols, nrows)) {
                magma_errf(err, err_len, "%s: no matrix-vector kernel", name);
                return -1;
            }
            magma_buf *b = magma_buf_new(gpu, read > size ? read : size);
            if (!b) {
                magma_errf(err, err_len, "%s: out of memory", name);
                return -1;
            }
            bufs[d->n_mats] = b;
            uint8_t *dst = magma_buf_ptr(b);
            const uint8_t *src = gf->base + gf->data_start + t->offset;
            if (read > size) memset(dst + size, 0, read - size);  // the kernel's reads past the matrix
            if (router) {
                if (magma_f32_to_bf16((const float *)src, size / sizeof(uint16_t), (uint16_t *)dst, err, err_len) < 0)
                    return -1;
            } else {
                memcpy(dst, src, size);
            }
            if (mvt_dense_add(d, type, ncols, nrows, (magma_arg){b, 0}, size, is_hc_down(t), err, err_len) != 0)
                return -1;
        }
    return 0;
}

// `magma exptime`: a GGUF's decode step from its keys and tensors alone, without
// opening the model, so that a file the engine cannot run times too (GSQ-RCO's, whose n-gram table
// is a second file): mvt_gather_check's checks of the routed experts, then, when they pass, the
// step's dense products and its gathered expert products timed as `magma mvtime` times them.
int magma_exptime(const char *path) {
    char err[512];
    magma_gguf gf;
    if (magma_gguf_open(&gf, path, magma_arch_names, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    static mvt_step st;
    static mvt_gather g;
    int rc = 1;
    magma_gpu *gpu = NULL;
    if (mvt_step_from_gguf(&gf, &st, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        goto done;
    }
    if (!(gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err))) {
        fprintf(stderr, "gpu: %s\n", err);
        goto done;
    }
    if (mvt_gather_open(&g, gpu, &st, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        goto done;
    }
    kc c;
    memset(&c, 0, sizeof c);
    c.gpu = gpu;
    mvt_gather_check(&c, &g);
    printf("%s %d checks, %d failed (tolerance %.0e)\n", c.failed ? "FAIL" : "ok", c.checks, c.failed, TOL);
    if (c.failed == 0) {
        static mvt_dense d;
        static magma_buf *bufs[MVT_MATS];
        printf("\n");
        if (mvt_dense_from_gguf(&gf, st.n_layer, gpu, &d, bufs, err, sizeof err) == 0 &&
            mvt_dense_time(&d, gpu, err, sizeof err) == 0 && mvt_gather_time(&g, gpu, err, sizeof err) == 0)
            rc = 0;
        else
            fprintf(stderr, "%s\n", err);
        for (int i = 0; i < MVT_MATS; i++)
            if (bufs[i]) magma_buf_free(bufs[i]), bufs[i] = NULL;
    }
    mvt_gather_close(&g);
done:
    if (gpu) magma_gpu_close(gpu);
    magma_gguf_close(&gf);
    return rc;
}

// `magma codetime`: EXL3's 2-bit mcg decode against the engine's IQ2_XS on synthetic
// weights, with no model. The mcg kernel and the rotation are checked against a CPU decode first,
// each with a control that must fail; then, on the experts' two shapes stacked 8 at a time and
// CT_LAYERS distinct matrices a batch (one a layer, so the weights stream as the forward's do), at
// 1, 4 and 8 vectors: IQ2_XS through magma_k_matvec_n (the forward's matrix-vector launch, all vectors
// in one), mcg at 1, 2 and 4 simdgroups a threadgroup, mcg with a second
// stream added (the residual proxy, twice the bits and the decode), and the two rotations a product
// needs. The IQ2_XS blocks hold random bytes under a fixed scale: their decode costs the same.
#define CT_LAYERS 40
#define CT_KINDS 8  // IQ2_XS, mcg at 1, 2 and 4 simdgroups, mcg2 at the same, the rotations
static const uint32_t ct_vecs[] = {1, 4, 8};
static const struct {
    const char *name;
    uint32_t ncols, nrows;
} ct_shapes[] = {{"gate or up", 2048, 4096}, {"down", 512, 16384}};
static const char *const ct_kind_name[CT_KINDS] = {"iq2_xs", "mcg sg1", "mcg sg2", "mcg sg4", "mcg2 sg1",
                                                   "mcg2 sg2", "mcg2 sg4", "rotations"};

static float ct_mcg(uint32_t s) {
    const uint32_t v = ((s * 0xCBAC1FEDu) & 0x8fff8fffu) ^ 0x3b603b60u;
    const uint16_t lo_bits = (uint16_t)(v & 0xffffu), hi_bits = (uint16_t)(v >> 16);
    _Float16 lo, hi;
    memcpy(&lo, &lo_bits, 2);
    memcpy(&hi, &hi_bits, 2);
    const _Float16 sum = lo + hi;
    return (float)sum;
}

static uint32_t ct_state(uint32_t w0, uint32_t w1, int j) {
    const int b = 2 * j;
    return (b == 0 ? w0 : (w0 >> b) | (w1 << (32 - b))) & 0xffffu;
}

// The CPU decode of magma_k_exl3_mcg, sums in double.
static void ct_ref(const uint32_t *w, const uint32_t *w2, int levels, float scale2, uint32_t ncols, uint32_t nrows,
                   uint32_t n_vec, const float *x, float *y) {
    const uint32_t ntc = ncols / MAGMA_EXL3_TILE;
    for (uint32_t row = 0; row < nrows; row++)
        for (uint32_t q = 0; q < n_vec; q++) {
            const uint32_t tr = row / MAGMA_EXL3_TILE, i = row % MAGMA_EXL3_TILE;
            double acc = 0;
            for (uint32_t tc = 0; tc < ntc; tc++) {
                const uint32_t *t = w + ((uint64_t)tr * ntc + tc) * MAGMA_EXL3_TILE_WORDS;
                const uint32_t *t2 = w2 + ((uint64_t)tr * ntc + tc) * MAGMA_EXL3_TILE_WORDS;
                for (int j = 0; j < MAGMA_EXL3_TILE; j++) {
                    float v = ct_mcg(ct_state(t[i], t[(i + 1) & 15], j));
                    if (levels == 2) v += scale2 * ct_mcg(ct_state(t2[i], t2[(i + 1) & 15], j));
                    acc += (double)v * x[(uint64_t)q * ncols + tc * MAGMA_EXL3_TILE + j];
                }
            }
            y[(uint64_t)q * nrows + row] = (float)acc;
        }
}

// The CPU rotation of magma_k_had128, H128's entries as (-1)^popcount(a & b).
static void ct_had_ref(uint32_t n, uint32_t n_vec, const float *x, const uint16_t *sign, float *y) {
    for (uint32_t q = 0; q < n_vec; q++)
        for (uint32_t blk = 0; blk < n / 128; blk++)
            for (uint32_t a = 0; a < 128; a++) {
                double acc = 0;
                for (uint32_t b = 0; b < 128; b++) {
                    _Float16 scale;
                    memcpy(&scale, &sign[blk * 128 + b], sizeof scale);
                    const double v = x[(uint64_t)q * n + blk * 128 + b] * (double)scale;
                    acc += __builtin_popcount(a & b) & 1 ? -v : v;
                }
                y[(uint64_t)q * n + blk * 128 + a] = (float)(acc / sqrt(128.0));
            }
}

static void ct_fill_words(uint32_t *w, size_t n) {
    for (size_t i = 0; i < n; i++) w[i] = (uint32_t)(rng_next() >> 32);
}

static void ct_fill_signs(uint16_t *s, size_t n) {
    for (size_t i = 0; i < n; i++) s[i] = rng_next() >> 63 ? 0xBC00u : 0x3C00u;  // -1 or 1 in fp16
}

// Runs one exl3 launch (had128 when levels is 0) alone; 0, or -1 with the reason in c->err.
static int ct_run1(kc *c, uint32_t ncols, uint32_t nrows, uint32_t n_vec, int levels, uint32_t nsg, magma_buf *w,
                   magma_buf *w2, magma_buf *x, magma_buf *sign, magma_buf *y) {
    magma_batch *b = magma_batch_begin(c->gpu);
    if (!b) {
        snprintf(c->err, sizeof c->err, "out of memory");
        return -1;
    }
    const int rc = levels ? magma_k_exl3_mcg(b, ncols, nrows, n_vec, levels, 0.25f, nsg, at(w, 0), at(w2, 0), at(x, 0),
                                             at(y, 0), c->err, sizeof c->err)
                          : magma_k_had128(b, ncols, n_vec, at(x, 0), at(sign, 0), at(y, 0), c->err, sizeof c->err);
    char end_err[512];
    const int rc_end = magma_batch_end(b, end_err, sizeof end_err);
    if (rc == 0 && rc_end != 0) snprintf(c->err, sizeof c->err, "%s", end_err);
    return rc || rc_end ? -1 : 0;
}

static void ct_check(kc *c) {
    enum { NCOLS = 512, NROWS = 64, NVEC = 8 };
    const size_t n_words = (size_t)NROWS / MAGMA_EXL3_TILE * (NCOLS / MAGMA_EXL3_TILE) * MAGMA_EXL3_TILE_WORDS;
    magma_buf *w = magma_buf_new(c->gpu, n_words * 4), *w2 = magma_buf_new(c->gpu, n_words * 4);
    magma_buf *x = magma_buf_new(c->gpu, (size_t)NVEC * NCOLS * sizeof(float));
    magma_buf *y = magma_buf_new(c->gpu, (size_t)NVEC * NCOLS * sizeof(float));
    magma_buf *sign = magma_buf_new(c->gpu, NCOLS * 2);
    float *ref = malloc((size_t)NVEC * NCOLS * sizeof(float));
    uint32_t *bad = malloc(n_words * 4);
    uint16_t *bad_sign = malloc(NCOLS * 2);
    if (!w || !w2 || !x || !y || !sign || !ref || !bad || !bad_sign) {
        snprintf(c->err, sizeof c->err, "out of memory");
        fail(c, "codetime check");
        goto done;
    }
    ct_fill_words(magma_buf_ptr(w), n_words);
    ct_fill_words(magma_buf_ptr(w2), n_words);
    fill(magma_buf_ptr(x), (size_t)NVEC * NCOLS, 1.0f);
    ct_fill_signs(magma_buf_ptr(sign), NCOLS);
    char what[96];
    for (int levels = 1; levels <= 2; levels++)
        for (size_t v = 0; v < sizeof ct_vecs / sizeof ct_vecs[0]; v++)
            for (uint32_t nsg = 1; nsg <= 4; nsg *= 2) {
                const uint32_t nv = ct_vecs[v];
                snprintf(what, sizeof what, "exl3 mcg, %d stream%s, %u vectors, %u simdgroups, %ux%u", levels,
                         levels == 2 ? "s" : "", nv, nsg, NROWS, NCOLS);
                if (ct_run1(c, NCOLS, NROWS, nv, levels, nsg, w, w2, x, NULL, y) != 0) {
                    fail(c, what);
                    continue;
                }
                ct_ref(magma_buf_ptr(w), magma_buf_ptr(w2), levels, 0.25f, NCOLS, NROWS, nv, magma_buf_ptr(x), ref);
                report(c, what, magma_rel_err(magma_buf_ptr(y), ref, (size_t)nv * NROWS), -1, -1, 0);
                if (nsg == 2 && (nv == 1 || nv == 8)) {  // control: the reference from one word changed
                    memcpy(bad, magma_buf_ptr(levels == 2 ? w2 : w), n_words * 4);
                    bad[5] ^= 0xffff0000u;
                    ct_ref(levels == 2 ? magma_buf_ptr(w) : bad, levels == 2 ? bad : magma_buf_ptr(w2), levels, 0.25f,
                           NCOLS, NROWS, nv, magma_buf_ptr(x), ref);
                    snprintf(what, sizeof what, "exl3 mcg, %d stream%s, %u vectors, one word changed", levels,
                             levels == 2 ? "s" : "", nv);
                    report(c, what, magma_rel_err(magma_buf_ptr(y), ref, (size_t)nv * NROWS), -1, -1, 1);
                }
            }
    snprintf(what, sizeof what, "had128, 3 vectors of %d", NCOLS);
    if (ct_run1(c, NCOLS, 0, 3, 0, 1, NULL, NULL, x, sign, y) != 0) {
        fail(c, what);
        goto done;
    }
    ct_had_ref(NCOLS, 3, magma_buf_ptr(x), magma_buf_ptr(sign), ref);
    report(c, what, magma_rel_err(magma_buf_ptr(y), ref, (size_t)3 * NCOLS), -1, -1, 0);
    memcpy(bad_sign, magma_buf_ptr(sign), NCOLS * 2);
    bad_sign[300] ^= 0x8000u;
    ct_had_ref(NCOLS, 3, magma_buf_ptr(x), bad_sign, ref);
    report(c, "had128, one sign changed", magma_rel_err(magma_buf_ptr(y), ref, (size_t)3 * NCOLS), -1, -1, 1);
done:
    free(ref);
    free(bad);
    free(bad_sign);
    magma_buf *bufs[] = {w, w2, x, y, sign};
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        if (bufs[i]) magma_buf_free(bufs[i]);
}

// One batch of CT_LAYERS launches of kind k on shape s at n_vec vectors; 0 with *ms, or -1.
static int ct_batch(magma_gpu *gpu, int k, uint32_t ncols, uint32_t nrows, uint32_t n_vec, magma_buf *iq,
                    uint64_t iq_bytes, magma_buf *w, magma_buf *w2, uint64_t w_bytes, magma_buf *x, magma_buf *sign,
                    magma_buf *xr, magma_buf *y, double *ms, char *err, size_t err_len) {
    magma_batch *b = magma_batch_begin(gpu);
    if (!b) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    int rc = 0;
    for (int l = 0; rc == 0 && l < CT_LAYERS; l++) {
        if (k == 0)
            rc = magma_k_matvec_n(b, MAGMA_T_IQ2_XS, ncols, nrows, n_vec, at(iq, l * iq_bytes), at(x, 0), at(y, 0), err,
                                  err_len);
        else if (k < 7)
            rc = magma_k_exl3_mcg(b, ncols, nrows, n_vec, k < 4 ? 1 : 2, 0.25f, 1u << ((k - 1) % 3), at(w, l * w_bytes),
                                  at(w2, l * w_bytes), at(x, 0), at(y, 0), err, err_len);
        else {
            rc = magma_k_had128(b, ncols, n_vec, at(x, 0), at(sign, 0), at(xr, 0), err, err_len);
            if (rc == 0) rc = magma_k_had128(b, nrows, n_vec, at(y, 0), at(sign, 0), at(y, 0), err, err_len);
        }
    }
    return mvt_end(b, rc, ms, err, err_len);
}

static int ct_time(magma_gpu *gpu, char *err, size_t err_len) {
    enum { NV = sizeof ct_vecs / sizeof ct_vecs[0], NS = sizeof ct_shapes / sizeof ct_shapes[0] };
    static double ms[NS][NV][CT_KINDS][MVT_REPS];
    uint32_t block, block_bytes;
    magma_type_block(MAGMA_T_IQ2_XS, &block, &block_bytes);
    int rc = -1;
    magma_buf *iq[NS] = {0}, *w[NS] = {0}, *w2[NS] = {0}, *x = NULL, *xr = NULL, *y = NULL, *sign = NULL;
    uint64_t iq_bytes[NS], w_bytes[NS];
    uint32_t max_cols = 0, max_rows = 0;
    for (int s = 0; s < NS; s++) {
        const uint32_t nc = ct_shapes[s].ncols, nr = ct_shapes[s].nrows;
        iq_bytes[s] = ((uint64_t)nr * (nc / block) * block_bytes + MAGMA_ARG_ALIGN - 1) / MAGMA_ARG_ALIGN * MAGMA_ARG_ALIGN;
        w_bytes[s] = (uint64_t)nr * nc / 4;  // 2 bits a weight
        if (!(iq[s] = magma_buf_new(gpu, CT_LAYERS * iq_bytes[s])) || !(w[s] = magma_buf_new(gpu, CT_LAYERS * w_bytes[s])) ||
            !(w2[s] = magma_buf_new(gpu, CT_LAYERS * w_bytes[s]))) {
            snprintf(err, err_len, "out of memory");
            goto done;
        }
        uint8_t *p = magma_buf_ptr(iq[s]);
        for (uint64_t i = 0; i < CT_LAYERS * iq_bytes[s]; i++) p[i] = (uint8_t)(rng_next() >> 56);
        const _Float16 d = (_Float16)0.01f;
        for (int l = 0; l < CT_LAYERS; l++)
            for (uint64_t blk = 0; blk < (uint64_t)nr * (nc / block); blk++)
                memcpy(p + l * iq_bytes[s] + blk * block_bytes, &d, 2);  // the block's scale first
        ct_fill_words(magma_buf_ptr(w[s]), CT_LAYERS * w_bytes[s] / 4);
        ct_fill_words(magma_buf_ptr(w2[s]), CT_LAYERS * w_bytes[s] / 4);
        if (nc > max_cols) max_cols = nc;
        if (nr > max_rows) max_rows = nr;
    }
    const uint32_t max_n = max_cols > max_rows ? max_cols : max_rows, max_v = ct_vecs[NV - 1];
    if (!(x = magma_buf_new(gpu, (size_t)max_v * max_cols * 4)) || !(xr = magma_buf_new(gpu, (size_t)max_v * max_cols * 4)) ||
        !(y = magma_buf_new(gpu, (size_t)max_v * max_rows * 4)) || !(sign = magma_buf_new(gpu, (size_t)max_n * 2))) {
        snprintf(err, err_len, "out of memory");
        goto done;
    }
    fill(magma_buf_ptr(x), (size_t)max_v * max_cols, 1.0f);
    ct_fill_signs(magma_buf_ptr(sign), max_n);
    printf("\nthermal state %s; batches of %d distinct matrices, GPU ms median of %d in rotating order, one run first "
           "untimed\n",
           magma_thermal_name(magma_thermal_state()), CT_LAYERS, MVT_REPS);
    for (int rep = -1; rep < MVT_REPS; rep++)
        for (int s = 0; s < NS; s++)
            for (int v = 0; v < NV; v++)
                for (int i = 0; i < CT_KINDS; i++) {
                    const int k = (i + (rep < 0 ? 0 : rep)) % CT_KINDS;
                    double t;
                    if (ct_batch(gpu, k, ct_shapes[s].ncols, ct_shapes[s].nrows, ct_vecs[v], iq[s], iq_bytes[s], w[s],
                                 w2[s], w_bytes[s], x, sign, xr, y, &t, err, err_len) != 0)
                        goto done;
                    if (rep >= 0) ms[s][v][k][rep] = t;
                }
    for (int s = 0; s < NS; s++) {
        const double weights = (double)CT_LAYERS * ct_shapes[s].nrows * ct_shapes[s].ncols;
        printf("\n%s, 8 experts stacked: %u x %u, %d matrices, %.1f M weights a batch\n", ct_shapes[s].name,
               ct_shapes[s].nrows, ct_shapes[s].ncols, CT_LAYERS, weights / 1e6);
        printf("%-10s", "kind");
        for (int v = 0; v < NV; v++) printf("  %4u vec ms  G w/s  /iq2", ct_vecs[v]);
        printf("\n");
        for (int k = 0; k < CT_KINDS; k++) {
            printf("%-10s", ct_kind_name[k]);
            for (int v = 0; v < NV; v++) {
                double med[CT_KINDS];
                for (int kk = 0; kk <= k; kk += k ? k : 1) {
                    double sorted[MVT_REPS];
                    memcpy(sorted, ms[s][v][kk], sizeof sorted);
                    qsort(sorted, MVT_REPS, sizeof(double), cmp_double);
                    med[kk] = sorted[MVT_REPS / 2];
                }
                printf("  %11.3f %6.0f %5.2f", med[k], weights / (med[k] / 1e3) / 1e9, med[k] / med[0]);
            }
            printf("\n");
        }
    }
    printf("\nthermal state %s at the end\n", magma_thermal_name(magma_thermal_state()));
    rc = 0;
done:
    for (int s = 0; s < NS; s++) {
        if (iq[s]) magma_buf_free(iq[s]);
        if (w[s]) magma_buf_free(w[s]);
        if (w2[s]) magma_buf_free(w2[s]);
    }
    magma_buf *bufs[] = {x, xr, y, sign};
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        if (bufs[i]) magma_buf_free(bufs[i]);
    return rc;
}

int magma_codetime(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        fprintf(stderr, "gpu: %s\n", err);
        return 1;
    }
    kc c;
    memset(&c, 0, sizeof c);
    c.gpu = gpu;
    ct_check(&c);
    printf("%s %d checks, %d failed (tolerance %.0e)\n", c.failed ? "FAIL" : "ok", c.checks, c.failed, TOL);
    int rc = 1;
    if (c.failed == 0) {
        if (ct_time(gpu, err, sizeof err) == 0)
            rc = 0;
        else
            fprintf(stderr, "%s\n", err);
    }
    magma_gpu_close(gpu);
    return rc;
}

// `magma mvtime`: the dense matrix-vector products of one decode step, every layer's
// and the head's, launched for 1 to MAGMA_MVTIME_MAX_TOK vectors each, all of them in one batch and
// then by kernel and shape, and then its gathered expert products (mvt_gather_time); GPU time per
// batch, the median of MVT_REPS runs taken in rotating order of token counts so that a drift in clock
// or heat spreads over all of them.
int magma_mvtime(const char *path) {
    char err[512];
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        fprintf(stderr, "gpu: %s\n", err);
        magma_model_close(&m);
        return 1;
    }
    magma_weights w;
    int rc = 1;
    if (magma_weights_map(&w, gpu, &m, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        magma_gpu_close(gpu);
        magma_model_close(&m);
        return 1;
    }
    static mvt_dense d;
    memset(&d, 0, sizeof d);
    // The forward reads every copied router from its BF16 copy, so the timing does:
    // the copies sit in one buffer, layer il's at il * r_slot.
    const uint64_t r_bytes = (uint64_t)m.hp.n_embd * m.hp.n_expert * sizeof(uint16_t),
                   r_read = magma_k_matvec_read_bytes(MAGMA_T_BF16, m.hp.n_embd, m.hp.n_expert),
                   r_slot = r_read > r_bytes ? r_read : r_bytes;
    magma_buf *routers = NULL;
    for (uint32_t il = 0; il <= m.hp.n_layer; il++) {
        const magma_tensor *list[MAX_LAYER_MATS];
        const int n = il < m.hp.n_layer ? layer_mats(&m.layers[il], list) : head_mats(&m, list);
        for (int i = 0; i < n; i++) {
            const magma_tensor *t = list[i];
            magma_arg arg;
            uint32_t type = t->type;
            uint64_t size = t->size;
            const int copied = magma_is_copied_router(&m, t);
            if (!copied && magma_weights_arg(&w, &m, t, &arg) != 0) {
                fprintf(stderr, "%.*s: not bound\n", (int)t->name.len, t->name.ptr);
                goto done;
            }
            if (copied) {
                if (!routers && (routers = magma_buf_new(gpu, m.hp.n_layer * r_slot)))
                    memset(magma_buf_ptr(routers), 0, m.hp.n_layer * r_slot);
                if (!routers || t->ne[0] != m.hp.n_embd || t->ne[1] != m.hp.n_expert ||
                    magma_f32_to_bf16(magma_tensor_data(&m, t), r_bytes / sizeof(uint16_t),
                                      (uint16_t *)((char *)magma_buf_ptr(routers) + il * r_slot), err, sizeof err) < 0) {
                    fprintf(stderr, "%.*s: %s\n", (int)t->name.len, t->name.ptr,
                            !routers ? "out of memory for the BF16 copies" : "no BF16 copy");
                    goto done;
                }
                arg = (magma_arg){routers, il * r_slot};
                type = MAGMA_T_BF16;
                size = r_bytes;
            }
            if (mvt_dense_add(&d, type, (uint32_t)t->ne[0], (uint32_t)(t->ne[1] * t->ne[2] * t->ne[3]), arg, size,
                              is_hc_down(t), err, sizeof err) != 0) {
                fprintf(stderr, "%.*s: %s\n", (int)t->name.len, t->name.ptr, err);
                goto done;
            }
        }
    }
    if (mvt_dense_time(&d, gpu, err, sizeof err) == 0)
        rc = 0;
    else
        fprintf(stderr, "%s\n", err);
done:
    if (routers) magma_buf_free(routers);
    magma_weights_unmap(&w);
    int exl3 = 0;
    for (uint32_t il = 0; il < m.hp.n_layer; il++) exl3 |= is_exl3(&m.layers[il]);
    if (exl3) printf("the routed experts are EXL3's, which this command does not time\n");
    if (rc == 0 && !exl3 && m.hp.n_expert_used > 0) {  // after the unmap: the pools take its memory
        static mvt_step st;
        static mvt_gather g;
        st = (mvt_step){.n_layer = m.hp.n_layer, .n_expert = m.hp.n_expert, .n_expert_used = m.hp.n_expert_used};
        for (uint32_t il = 0; il < m.hp.n_layer; il++)
            for (int p = 0; p < MAGMA_N_PROJ; p++) {
                const magma_layer *L = &m.layers[il];
                const magma_tensor *t = L->exps[p];
                if (t)
                    st.exps[il][p] = (mvt_exps){t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1], L->expert_bytes[p],
                                                magma_tensor_data(&m, t)};
            }
        if (mvt_gather_open(&g, gpu, &st, err, sizeof err) != 0 || mvt_gather_time(&g, gpu, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            rc = 1;
        }
        mvt_gather_close(&g);
    }
    magma_gpu_close(gpu);
    magma_model_close(&m);
    return rc;
}

int magma_kcheck(const char *path) {
    char err[512];
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    if (m.hp.n_expert > MAGMA_ROUTE_MAX_EXPERTS || m.hp.n_embd > IN_LEN) {
        fprintf(stderr, "%u experts or %u embedding values: larger than the check handles\n", m.hp.n_expert,
                m.hp.n_embd);
        magma_model_close(&m);
        return 1;
    }
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        fprintf(stderr, "gpu: %s\n", err);
        magma_model_close(&m);
        return 1;
    }
    magma_weights w;
    int rc = 1;
    if (magma_weights_map(&w, gpu, &m, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
    } else {
        kc c = {.m = &m, .w = &w, .gpu = gpu};
        c.in = magma_buf_new(gpu, IN_LEN * sizeof(float));
        c.aux = magma_buf_new(gpu, IN_LEN * sizeof(float));
        c.ids = magma_buf_new(gpu, MAGMA_ROUTE_MAX_EXPERTS * sizeof(int32_t));
        c.out = magma_buf_new(gpu, OUT_LEN * sizeof(float));
        c.ref = malloc(OUT_LEN * sizeof(float));
        c.bx = magma_buf_new(gpu, BX_LEN * sizeof(float));
        c.by = magma_buf_new(gpu, BY_LEN * sizeof(float));
        c.bids = magma_buf_new(gpu, BATCH_IDS * sizeof(int32_t));
        c.bref = malloc(BY_LEN * sizeof(float));
        if (!c.in || !c.aux || !c.ids || !c.out || !c.ref || !c.bx || !c.by || !c.bids || !c.bref) {
            fprintf(stderr, "out of memory\n");
        } else {
            const double t0 = now();
            run(&c);
            printf("%s %d checks, %d failed (tolerance %.0e), %.1f s\n", c.failed ? "FAIL" : "ok", c.checks,
                   c.failed, TOL, now() - t0);
            rc = c.failed != 0;
        }
        free(c.bref);
        if (c.bids) magma_buf_free(c.bids);
        if (c.by) magma_buf_free(c.by);
        if (c.bx) magma_buf_free(c.bx);
        free(c.ref);
        for (int i = 0; i < c.n_copies; i++) magma_buf_free(c.copies[i]);
        if (c.out) magma_buf_free(c.out);
        if (c.ids) magma_buf_free(c.ids);
        if (c.aux) magma_buf_free(c.aux);
        if (c.in) magma_buf_free(c.in);
        magma_weights_unmap(&w);
    }
    magma_gpu_close(gpu);
    magma_model_close(&m);
    return rc;
}
