#include "ref.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kargs.h"
#include "ple.h"
#include "quant.h"

#define MV_CHUNK 64    // rows per parallel task

typedef struct {
    float *attn_norm, *post_norm;
    // Gated DeltaNet layers.
    float *conv1d;      // [conv_dim][d_conv]
    float *dt_bias, *ssm_a, *ssm_norm;
    float *conv_state;  // [d_conv - 1][conv_dim], oldest first
    float *state;       // [n_v_heads][head_v][head_k]: S[h][j][i], j the value index
    // Attention layers.
    float *q_norm, *k_norm;
    float *kcache, *vcache;  // [n_ctx][n_head_kv * head_dim]
    // qwen4exp's indexer: its norms, the raw keys ([n_ctx][idx_head_dim]) and the pooled keys
    // ([n_ctx / idx_pool][idx_head_dim]).
    float *idx_q_norm, *idx_k_norm, *iraw, *ipool;
    // Shared expert gate.
    float *shexp_gate_inp;
    // qwen4exp: the grouped norms of the two mixers, [hc][n_embd] as every hc-wide vector here.
    float *hc_attn_norm, *hc_ffn_norm;
    // qwen4exp's n-gram block, on its layer only: its grouped norms, the taps ([n_embd * hc][taps])
    // and the convolution's history, the normed inputs of the last (taps - 1) * ngram positions,
    // oldest first ([(taps - 1) * ngram][n_embd * hc]).
    float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d, *ple_state;
} ref_layer;

struct magma_ref {
    const magma_model *m;
    uint32_t n_ctx, pos;
    // DeltaNet sizes derived as llama.cpp derives them.
    uint32_t head_k, n_k_heads, n_v_heads, head_v, key_dim, value_dim, conv_dim;
    ref_layer layers[MAGMA_MAX_LAYER_SLOTS];  // the MTP layer at n_layer
    float *output_norm;
    magma_ref_trace trace;
    void *trace_ctx;
    magma_ref_hook hook;
    void *hook_ctx;
    int like_llama_cpu;
    int f16_attention;
    // Scratch of one step.
    float *x, *h, *mix, *ffn, *qkv, *z, *conv, *core, *qfull, *k, *v, *attn, *scores, *router, *eg, *eu,
        *ed, *small;
    float *pred_x, *pred_logits;  // magma_ref_predict's, callable from a trace callback mid-step
    // qwen4exp: the residual's streams; a mixer's normed streams, bottleneck (then its injection
    // rows), gate and the injections it hands to its combine; the n-gram block's gates, row
    // embedding, key, value, gated value and convolution; the head mixer's norm; a whole layer's
    // streams from a hook; the ids of the last ple_ngram - 1 tokens, oldest first, -1 before the
    // sequence start.
    float *res, *xn, *lo, *hgate, *inject, *pgate, *pemb, *pkey, *pval, *pgated, *pconv, *output_hc_norm, *lout;
    int32_t prev[MAGMA_PLE_MAX_NGRAM];
    uint32_t token;  // the step's (magma_ref_token)
    // qwen4exp's indexer of one step (qsa): the query heads, the pools' scores, their sorted copy
    // and the cells kept.
    float *iq, *iscore, *isorted;
    uint8_t *vis;
    // The trunk's state after the last step that the MTP draft reads (magma_ref_hidden,
    // magma_hidden_len floats). The MTP layer, at layers[n_layer] when mtp_why is empty: its nextn
    // norms (qwen4exp: hnorm over the hc streams and the head mixer's norm) and the normed embedding
    // and hidden state side by side (2 n_embd; qwen4exp one such pair per hc stream).
    float *hidden, *mtp_enorm, *mtp_hnorm, *mtp_head_norm, *mtp_hc_head_norm, *cat;
    char mtp_why[160];
};
// The MTP layer's state sits at layers[n_layer], n_layer up to MAGMA_MAX_LAYERS (read_hparams).
_Static_assert(sizeof ((magma_ref *)0)->layers / sizeof(ref_layer) > MAGMA_MAX_LAYERS,
               "the MTP layer at n_layer = MAGMA_MAX_LAYERS needs a slot in layers");

typedef struct {
    const uint8_t *data;
    uint64_t row_bytes;
    uint32_t type, ne0, rows;
    const float *x;
    float *y;
} mv_job;

static void mv_chunk(void *ctx, size_t c) {
    const mv_job *j = ctx;
    float row[MAGMA_REF_MAX_ROW];
    const uint32_t r0 = (uint32_t)c * MV_CHUNK;
    const uint32_t r1 = r0 + MV_CHUNK < j->rows ? r0 + MV_CHUNK : j->rows;
    for (uint32_t r = r0; r < r1; r++) {
        magma_dequant(j->type, j->data + r * j->row_bytes, row, j->ne0);  // type and length: the caller's contract
        double acc = 0;
        for (uint32_t i = 0; i < j->ne0; i++) acc += (double)row[i] * j->x[i];
        j->y[r] = (float)acc;
    }
}

int magma_ref_matvec(uint32_t type, const uint8_t *data, uint64_t row_bytes, uint32_t ncols, uint32_t rows,
                   const float *x, float *y) {
    uint32_t block, bytes;
    if (!magma_dequant_ok(type) || !magma_type_block(type, &block, &bytes) || ncols % block || ncols > MAGMA_REF_MAX_ROW)
        return -1;  // mv_chunk decodes each row into float[MAGMA_REF_MAX_ROW]
    mv_job j = {.data = data, .row_bytes = row_bytes, .type = type, .ne0 = ncols, .rows = rows, .x = x, .y = y};
    dispatch_apply_f((rows + MV_CHUNK - 1) / MV_CHUNK, DISPATCH_APPLY_AUTO, &j, mv_chunk);
    return 0;
}

int magma_ref_tensor_ok(const magma_tensor *t) {
    return (magma_dequant_ok(t->type) || magma_exl3_bits(t->type)) && t->ne[0] <= MAGMA_REF_MAX_ROW;
}

// y[0..rows) = W[first_row + i] . x, W's rows of length ne[0].
static void matvec(const magma_ref *r, const magma_tensor *t, uint64_t first_row, uint32_t rows, const float *x,
                   float *y) {
    float rounded[MAGMA_REF_MAX_ROW];
    if (r->like_llama_cpu) {
        magma_act_like_llama_cpu(t->type, x, rounded, t->ne[0]);  // type and length checked in magma_ref_new
        x = rounded;
    }
    const uint64_t rb = magma_tensor_row_bytes(t);
    if (magma_ref_matvec(t->type, magma_tensor_data(r->m, t) + first_row * rb, rb, (uint32_t)t->ne[0], rows, x, y) != 0)
        abort();  // unreachable: magma_ref_new refuses tensors it could not multiply
}

// y = expert e's projection p of x.
static void expert_matvec(const magma_ref *r, const magma_layer *W, int p, uint32_t e, const float *x, float *y) {
    const magma_tensor *t = W->exps[p];
    const uint32_t ncols = (uint32_t)t->ne[0], nrows = (uint32_t)t->ne[1];
    const uint32_t bits = magma_exl3_bits(t->type);
    if (!bits) {
        matvec(r, t, (uint64_t)e * nrows, nrows, x, y);
        return;
    }
    static const int su[] = {MAGMA_EXL3_SU, MAGMA_EXL3_SU, MAGMA_EXL3_SU_DOWN},
                     sv[] = {MAGMA_EXL3_SV_GATE, MAGMA_EXL3_SV_UP, MAGMA_EXL3_SV_DOWN};
    const uint64_t in = p == MAGMA_PROJ_DOWN ? 2ull * e * ncols : 0;
    if (magma_exl3_matvec(magma_tensor_data(r->m, t) + e * W->expert_bytes[p], bits,
                          magma_tensor_data(r->m, W->exl3[su[p]]) + in,
                          magma_tensor_data(r->m, W->exl3[sv[p]]) + 2ull * e * nrows, ncols, nrows, x, y) != 0)
        abort();  // out of memory
}

void magma_ref_rms_norm(const float *x, const float *w, uint32_t n, double eps, float *y) {
    double ss = 0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const double scale = 1.0 / sqrt(ss / n + eps);
    for (uint32_t i = 0; i < n; i++) y[i] = (float)(x[i] * scale * w[i]);
}

static double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static double silu(double x) { return x / (1.0 + exp(-x)); }
static double softplus(double x) { return x > 20.0 ? x : log1p(exp(x)); }  // ggml's threshold

void magma_ref_swiglu(const float *g, const float *u, uint32_t n, float *y) {
    for (uint32_t i = 0; i < n; i++) y[i] = (float)(silu(g[i]) * u[i]);
}

void magma_ref_route(float *logits, uint32_t n_expert, uint32_t n_used, uint32_t n_norm, uint32_t *sel, double *weight) {
    double mx = -INFINITY, sum = 0;
    for (uint32_t e = 0; e < n_expert; e++) mx = logits[e] > mx ? logits[e] : mx;
    for (uint32_t e = 0; e < n_expert; e++) sum += exp(logits[e] - mx);
    for (uint32_t e = 0; e < n_expert; e++) logits[e] = (float)(exp(logits[e] - mx) / sum);
    double wsum = 0;
    uint32_t pick[MAGMA_ROUTE_MAX_EXPERTS];
    for (uint32_t s = 0; s < n_norm; s++) {
        uint32_t best = UINT32_MAX;
        for (uint32_t e = 0; e < n_expert; e++) {
            int taken = 0;
            for (uint32_t t = 0; t < s; t++) taken |= pick[t] == e;
            if (!taken && (best == UINT32_MAX || logits[e] > logits[best])) best = e;
        }
        pick[s] = best;
        wsum += logits[best];
        if (s >= n_used) continue;
        sel[s] = best;
        weight[s] = logits[best];
    }
    if (wsum < MAGMA_MOE_MIN_WEIGHT_SUM) wsum = MAGMA_MOE_MIN_WEIGHT_SUM;
    for (uint32_t s = 0; s < n_used; s++) weight[s] /= wsum;
}

static void trace(const magma_ref *r, const char *name, int il, const float *x, uint32_t n) {
    if (r->trace) r->trace(r->trace_ctx, name, il, x, n);
}

static uint64_t n_elements(const magma_tensor *t) {
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) n *= t->ne[d];
    return n;
}

// Small tensors (norms, gates, convolution kernels) are decoded once into owned memory.
static float *load_vec(const magma_ref *r, const magma_tensor *t, char *err, size_t err_len) {
    const uint64_t n = n_elements(t);
    float *v = malloc(n * sizeof *v);
    if (!v || magma_dequant(t->type, magma_tensor_data(r->m, t), v, n) != 0) {
        free(v);
        magma_errf(err, err_len, "cannot decode %.*s", (int)t->name.len, t->name.ptr);
        return NULL;
    }
    return v;
}

void magma_ref_free(magma_ref *r) {
    if (!r) return;
    for (uint32_t il = 0; il < MAGMA_MAX_LAYER_SLOTS; il++) {
        ref_layer *L = &r->layers[il];
        float *owned[] = { L->attn_norm, L->post_norm, L->conv1d, L->dt_bias, L->ssm_a, L->ssm_norm,
                           L->conv_state, L->state, L->q_norm, L->k_norm, L->kcache, L->vcache,
                           L->shexp_gate_inp, L->hc_attn_norm, L->hc_ffn_norm, L->ple_norm_key,
                           L->ple_norm_query, L->ple_norm_conv, L->ple_conv1d, L->ple_state,
                           L->idx_q_norm, L->idx_k_norm, L->iraw, L->ipool };
        for (size_t i = 0; i < sizeof owned / sizeof owned[0]; i++) free(owned[i]);
    }
    float *scratch[] = { r->output_norm, r->x, r->h, r->mix, r->ffn, r->qkv, r->z, r->conv, r->core, r->qfull,
                         r->k, r->v, r->attn, r->scores, r->router, r->eg, r->eu, r->ed, r->small,
                         r->pred_x, r->pred_logits, r->res, r->xn, r->lo, r->hgate, r->inject, r->pgate,
                         r->pemb, r->pkey, r->pval, r->pgated, r->pconv, r->output_hc_norm, r->lout,
                         r->iq, r->iscore, r->isorted, r->hidden, r->mtp_enorm, r->mtp_hnorm,
                         r->mtp_head_norm, r->mtp_hc_head_norm, r->cat };
    for (size_t i = 0; i < sizeof scratch / sizeof scratch[0]; i++) free(scratch[i]);
    free(r->vis);
    free(r);
}

static float *zalloc(size_t n) { return calloc(n ? n : 1, sizeof(float)); }

// Loads the MTP layer into layers[n_layer] when the reference can run it, as llama.cpp's
// graph_mtp (qwen35moe's, qwen4exp's); otherwise leaves the reason in mtp_why. -1 with the reason
// in err only when a tensor fails to decode or memory runs out.
static int load_mtp(magma_ref *r, uint32_t kv_dim, char *err, size_t err_len) {
    const magma_model *m = r->m;
    const magma_hparams *hp = &m->hp;
    if (!m->has_mtp) {
        snprintf(r->mtp_why, sizeof r->mtp_why, "the model has no MTP layer, or more than one");
        return 0;
    }
    // The layer's state goes in layers[n_layer]: refused past the array, whatever the header says.
    if (hp->n_layer >= MAGMA_MAX_LAYER_SLOTS) {
        magma_errf(err, err_len, "MTP layer at index %u past the reference's %u layer slots", hp->n_layer,
                 MAGMA_MAX_LAYER_SLOTS);
        return -1;
    }
    // A tensor of the layer left unbound (a shared_head_head, say) would change the draft unseen.
    if (m->n_skipped) {
        snprintf(r->mtp_why, sizeof r->mtp_why, "%u tensors of the MTP layer are not bound", m->n_skipped);
        return 0;
    }
    for (uint32_t i = 0; i < m->n_mtp; i++) {
        const magma_tensor *t = m->mtp_tensors[i];
        if (!magma_ref_tensor_ok(t)) {
            snprintf(r->mtp_why, sizeof r->mtp_why, "MTP tensor %.*s: type %s or row of %llu", (int)t->name.len,
                     t->name.ptr, magma_type_name(t->type), (unsigned long long)t->ne[0]);
            return 0;
        }
    }
    const magma_layer *src = &m->mtp;
    ref_layer *L = &r->layers[hp->n_layer];
    const int q4 = hp->arch == MAGMA_ARCH_QWEN4EXP;
    const int ok = (L->shexp_gate_inp = load_vec(r, src->shexp_gate_inp, err, err_len)) &&
                   (q4 ? (L->hc_attn_norm = load_vec(r, src->hc_attn_norm, err, err_len)) &&
                             (L->hc_ffn_norm = load_vec(r, src->hc_ffn_norm, err, err_len)) &&
                             (L->idx_q_norm = load_vec(r, src->idx_q_norm, err, err_len)) &&
                             (L->idx_k_norm = load_vec(r, src->idx_k_norm, err, err_len)) &&
                             (L->iraw = zalloc((size_t)r->n_ctx * hp->idx_head_dim)) &&
                             (L->ipool = zalloc((size_t)(r->n_ctx / hp->idx_pool) * hp->idx_head_dim)) &&
                             (r->mtp_hc_head_norm = load_vec(r, m->mtp_hc_head_norm, err, err_len))
                       : (L->attn_norm = load_vec(r, src->attn_norm, err, err_len)) &&
                             (L->post_norm = load_vec(r, src->post_norm, err, err_len)) &&
                             (r->mtp_head_norm = load_vec(r, m->mtp_head_norm, err, err_len))) &&
                   (L->q_norm = load_vec(r, src->q_norm, err, err_len)) &&
                   (L->k_norm = load_vec(r, src->k_norm, err, err_len)) &&
                   (L->kcache = zalloc((size_t)r->n_ctx * kv_dim)) &&
                   (L->vcache = zalloc((size_t)r->n_ctx * kv_dim)) &&
                   (r->mtp_enorm = load_vec(r, m->mtp_enorm, err, err_len)) &&
                   (r->mtp_hnorm = load_vec(r, m->mtp_hnorm, err, err_len)) &&
                   (r->cat = zalloc(2 * (size_t)hp->n_embd * (q4 ? hp->hc : 1)));
    return ok ? 0 : -1;
}

magma_ref *magma_ref_new(const magma_model *m, uint32_t n_ctx, char *err, size_t err_len) {
    const magma_hparams *hp = &m->hp;
    err[0] = '\0';  // an allocation that fails below writes none
    if (n_ctx == 0) {
        magma_errf(err, err_len, "the context must hold at least one token");
        return NULL;
    }
    const int q4 = hp->arch == MAGMA_ARCH_QWEN4EXP;
    if (q4 && hp->n_vocab > INT32_MAX) {  // the n-gram hash takes ids under 2^31 (ple.h)
        magma_errf(err, err_len, "a vocabulary of %u tokens for the n-gram hash", hp->n_vocab);
        return NULL;
    }
    if (hp->n_expert_norm > MAGMA_REF_MAX_USED || hp->n_expert_norm > hp->n_expert) {  // n_expert_used at most that
        magma_errf(err, err_len, "%u experts used per token, at most %d", hp->n_expert_norm, MAGMA_REF_MAX_USED);
        return NULL;
    }
    for (uint32_t i = 0; i < m->n_bound + m->n_cpu; i++) {
        const magma_tensor *t = i < m->n_bound ? m->bound[i] : m->cpu[i - m->n_bound];
        if (!magma_ref_tensor_ok(t)) {
            magma_errf(err, err_len, "tensor %.*s: type %s or row of %llu cannot be decoded by the reference",
                     (int)t->name.len, t->name.ptr, magma_type_name(t->type), (unsigned long long)t->ne[0]);
            return NULL;
        }
    }
    magma_ref *r = calloc(1, sizeof *r);
    if (!r) {
        magma_errf(err, err_len, "out of memory");
        return NULL;
    }
    r->m = m;
    r->n_ctx = n_ctx;
    r->head_k = hp->ssm_d_state;
    r->n_k_heads = hp->ssm_n_group;
    r->n_v_heads = hp->ssm_dt_rank;
    r->head_v = hp->ssm_d_inner / hp->ssm_dt_rank;
    r->key_dim = r->head_k * r->n_k_heads;
    r->value_dim = hp->ssm_d_inner;
    r->conv_dim = 2 * r->key_dim + r->value_dim;
    const uint32_t kv_dim = hp->n_head_kv * hp->head_dim;
    const uint32_t ff = hp->n_ff_exp > hp->n_ff_shexp ? hp->n_ff_exp : hp->n_ff_shexp;

    const uint32_t H = hp->hc * hp->n_embd;  // 0 for qwen35moe
    for (uint32_t i = 0; i < MAGMA_PLE_MAX_NGRAM; i++) r->prev[i] = -1;

    int ok = 1;
    for (uint32_t il = 0; il < hp->n_layer && ok; il++) {
        const magma_layer *src = &m->layers[il];
        ref_layer *L = &r->layers[il];
        ok = (L->shexp_gate_inp = load_vec(r, src->shexp_gate_inp, err, err_len)) &&
             (q4 ? (L->hc_attn_norm = load_vec(r, src->hc_attn_norm, err, err_len)) &&
                       (L->hc_ffn_norm = load_vec(r, src->hc_ffn_norm, err, err_len))
                 : (L->attn_norm = load_vec(r, src->attn_norm, err, err_len)) &&
                       (L->post_norm = load_vec(r, src->post_norm, err, err_len)));
        if (ok && q4 && (int32_t)il == hp->ple_layer)
            ok = (L->ple_norm_key = load_vec(r, src->ple_norm_key, err, err_len)) &&
                 (L->ple_norm_query = load_vec(r, src->ple_norm_query, err, err_len)) &&
                 (L->ple_norm_conv = load_vec(r, src->ple_norm_conv, err, err_len)) &&
                 (L->ple_conv1d = load_vec(r, src->ple_conv1d, err, err_len)) &&
                 (L->ple_state = zalloc((size_t)(hp->ple_conv - 1) * hp->ple_ngram * H));
        if (!ok) break;
        if (src->kind == MAGMA_LAYER_DELTANET) {
            ok = (L->conv1d = load_vec(r, src->ssm_conv1d, err, err_len)) &&
                 (L->dt_bias = load_vec(r, src->ssm_dt_bias, err, err_len)) &&
                 (L->ssm_a = load_vec(r, src->ssm_a, err, err_len)) &&
                 (L->ssm_norm = load_vec(r, src->ssm_norm, err, err_len)) &&
                 (L->conv_state = zalloc((size_t)(hp->ssm_d_conv - 1) * r->conv_dim)) &&
                 (L->state = zalloc((size_t)r->n_v_heads * r->head_v * r->head_k));
        } else {
            ok = (L->q_norm = load_vec(r, src->q_norm, err, err_len)) &&
                 (L->k_norm = load_vec(r, src->k_norm, err, err_len)) &&
                 (L->kcache = zalloc((size_t)n_ctx * kv_dim)) && (L->vcache = zalloc((size_t)n_ctx * kv_dim));
            if (ok && q4)
                ok = (L->idx_q_norm = load_vec(r, src->idx_q_norm, err, err_len)) &&
                     (L->idx_k_norm = load_vec(r, src->idx_k_norm, err, err_len)) &&
                     (L->iraw = zalloc((size_t)n_ctx * hp->idx_head_dim)) &&
                     (L->ipool = zalloc((size_t)(n_ctx / hp->idx_pool) * hp->idx_head_dim));
        }
    }
    ok = ok && (q4 ? (r->output_hc_norm = load_vec(r, m->output_hc_norm, err, err_len)) != NULL
                   : (r->output_norm = load_vec(r, m->output_norm, err, err_len)) != NULL);
    ok = ok && (!q4 || ((r->res = zalloc(H)) && (r->xn = zalloc(H)) && (r->lo = zalloc(hp->hc_rank + hp->hc)) &&
                        (r->hgate = zalloc(H)) && (r->inject = zalloc(hp->hc)) && (r->pgate = zalloc(hp->hc)) &&
                        (r->pemb = zalloc(hp->n_embd)) && (r->pkey = zalloc(H)) && (r->pval = zalloc(hp->n_embd)) &&
                        (r->pgated = zalloc(H)) && (r->pconv = zalloc(H)) && (r->lout = zalloc(H)) &&
                        (r->iq = zalloc((size_t)hp->idx_n_head * hp->idx_head_dim)) &&
                        (r->iscore = zalloc(n_ctx / hp->idx_pool)) && (r->isorted = zalloc(n_ctx / hp->idx_pool)) &&
                        (r->vis = calloc(n_ctx, 1))));
    ok = ok && (r->x = zalloc(hp->n_embd)) && (r->h = zalloc(hp->n_embd)) && (r->mix = zalloc(hp->n_embd)) &&
         (r->ffn = zalloc(hp->n_embd)) && (r->qkv = zalloc(r->conv_dim)) && (r->z = zalloc(r->value_dim)) &&
         (r->conv = zalloc(r->conv_dim)) && (r->core = zalloc(r->value_dim)) &&
         (r->qfull = zalloc((size_t)hp->n_head * hp->head_dim * 2)) && (r->k = zalloc(kv_dim)) &&
         (r->v = zalloc(kv_dim)) && (r->attn = zalloc((size_t)hp->n_head * hp->head_dim)) &&
         (r->scores = zalloc(n_ctx)) && (r->router = zalloc(hp->n_expert)) && (r->eg = zalloc(ff)) &&
         (r->eu = zalloc(ff)) && (r->ed = zalloc(hp->n_embd)) && (r->small = zalloc(2 * (size_t)r->n_v_heads)) &&
         (r->pred_x = zalloc(hp->n_embd)) && (r->pred_logits = zalloc(hp->n_expert)) &&
         (r->hidden = zalloc(magma_hidden_len(hp))) && load_mtp(r, kv_dim, err, err_len) == 0;
    if (!ok) {
        if (!err[0]) magma_errf(err, err_len, "out of memory");
        magma_ref_free(r);
        return NULL;
    }
    return r;
}

void magma_ref_set_trace(magma_ref *r, magma_ref_trace fn, void *ctx) {
    r->trace = fn;
    r->trace_ctx = ctx;
}

void magma_ref_set_hook(magma_ref *r, magma_ref_hook fn, void *ctx) {
    r->hook = fn;
    r->hook_ctx = ctx;
}

void magma_ref_set_like_llama_cpu(magma_ref *r, int on) { r->like_llama_cpu = on; }

void magma_ref_set_f16_attention(magma_ref *r, int on) { r->f16_attention = on; }

uint32_t magma_ref_pos(const magma_ref *r) { return r->pos; }

uint32_t magma_ref_token(const magma_ref *r) { return r->token; }

uint32_t magma_ref_n_ctx(const magma_ref *r) { return r->n_ctx; }

static void round_f16(float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) x[i] = (float)(_Float16)x[i];
}

// Gated DeltaNet, one token: projections, causal convolution, L2 norm of queries and keys, the
// gated delta rule on each value head, gated RMSNorm and the output projection.
static void deltanet(magma_ref *r, uint32_t il, const float *in, float *out) {
    const magma_hparams *hp = &r->m->hp;
    const magma_layer *W = &r->m->layers[il];
    ref_layer *L = &r->layers[il];
    const uint32_t dc = hp->ssm_d_conv, nv = r->n_v_heads, hk = r->head_k, hv = r->head_v;
    float *beta = r->small, *decay = r->small + nv;
    const int q4 = hp->arch == MAGMA_ARCH_QWEN4EXP;

    if (q4) {  // the merged tensors: qkv rows then the gate's, beta rows then alpha's (qwen4exp.cpp:685-716, 1124-1132)
        matvec(r, W->wqkvz, 0, r->conv_dim, in, r->qkv);
        matvec(r, W->wqkvz, r->conv_dim, r->value_dim, in, r->z);
        matvec(r, W->ssm_ba, 0, nv, in, beta);
        matvec(r, W->ssm_ba, nv, nv, in, decay);
    } else {
        matvec(r, W->wqkv, 0, r->conv_dim, in, r->qkv);
        matvec(r, W->wqkv_gate, 0, r->value_dim, in, r->z);
        matvec(r, W->ssm_beta, 0, nv, in, beta);
        matvec(r, W->ssm_alpha, 0, nv, in, decay);
    }
    for (uint32_t h = 0; h < nv; h++) {
        beta[h] = (float)sigmoid(beta[h]);
        const double g = softplus((double)decay[h] + L->dt_bias[h]) * L->ssm_a[h];  // ssm_a holds -exp(A_log)
        decay[h] = (float)exp(g);
    }

    // Window of d_conv tokens per channel, the newest last; then the state keeps the last d_conv - 1.
    for (uint32_t c = 0; c < r->conv_dim; c++) {
        double acc = 0;
        for (uint32_t k = 0; k + 1 < dc; k++) acc += (double)L->conv_state[(size_t)k * r->conv_dim + c] * L->conv1d[c * dc + k];
        acc += (double)r->qkv[c] * L->conv1d[c * dc + dc - 1];
        r->conv[c] = (float)silu(acc);
        for (uint32_t k = 0; k + 2 < dc; k++)
            L->conv_state[(size_t)k * r->conv_dim + c] = L->conv_state[(size_t)(k + 1) * r->conv_dim + c];
        L->conv_state[(size_t)(dc - 2) * r->conv_dim + c] = r->qkv[c];
    }
    trace(r, "conv_output_silu", (int)il, r->conv, r->conv_dim);

    // L2 norm of each query and key head: x / sqrt(sum x^2 + eps), as build_gdn_l2_norm.
    float *q = r->conv, *k = r->conv + r->key_dim, *v = r->conv + 2 * r->key_dim;
    for (uint32_t h = 0; h < 2 * r->n_k_heads; h++) {
        float *x = r->conv + (size_t)h * hk;
        double ss = 0;
        for (uint32_t i = 0; i < hk; i++) ss += (double)x[i] * x[i];
        const double s = 1.0 / sqrt(ss + hp->rms_eps);
        for (uint32_t i = 0; i < hk; i++) x[i] = (float)(x[i] * s);
    }

    // Value head h reads key head h % n_k_heads (ggml_repeat tiles the key heads).
    const double qscale = 1.0 / sqrt((double)hk);
    for (uint32_t h = 0; h < nv; h++) {
        const float *qh = q + (size_t)(h % r->n_k_heads) * hk, *kh = k + (size_t)(h % r->n_k_heads) * hk;
        const float *vh = v + (size_t)h * hv;
        float *S = L->state + (size_t)h * hv * hk;
        float *o = r->core + (size_t)h * hv;
        for (uint32_t j = 0; j < hv; j++) {
            float *Sj = S + (size_t)j * hk;
            double sk = 0;
            for (uint32_t i = 0; i < hk; i++) {
                Sj[i] = (float)((double)Sj[i] * decay[h]);
                sk += (double)Sj[i] * kh[i];
            }
            const double d = ((double)vh[j] - sk) * beta[h];
            double oj = 0;
            for (uint32_t i = 0; i < hk; i++) {
                Sj[i] = (float)(Sj[i] + (double)kh[i] * d);
                oj += (double)Sj[i] * qh[i];
            }
            o[j] = (float)(oj * qscale);
        }
        // Gated RMSNorm per head: rms_norm(o) * ssm_norm * silu(z), qwen4exp's gate a sigmoid
        // (build_norm_gated, qwen4exp.cpp:718-728).
        magma_ref_rms_norm(o, L->ssm_norm, hv, hp->rms_eps, o);
        for (uint32_t j = 0; j < hv; j++) {
            const double zj = r->z[(size_t)h * hv + j];
            o[j] = (float)(o[j] * (q4 ? sigmoid(zj) : silu(zj)));
        }
    }
    matvec(r, W->ssm_out, 0, hp->n_embd, r->core, out);
}

// Text positions are [p, p, p, 0] and IMRoPE's sections cover every pair with p, so it reduces to
// plain rotary.
void magma_ref_rope(float *x, uint32_t n_rot, double base, uint32_t pos) {
    const uint32_t half = n_rot / 2;
    for (uint32_t i = 0; i < half; i++) {
        const double theta = pos * pow(base, -2.0 * i / n_rot);
        const double c = cos(theta), s = sin(theta), x0 = x[i], x1 = x[i + half];
        x[i] = (float)(x0 * c - x1 * s);
        x[i + half] = (float)(x0 * s + x1 * c);
    }
}

static const uint8_t *qsa(magma_ref *r, uint32_t il, uint32_t pos, const float *in);

// Full attention, one token at pos: query with its output gate, per-head RMSNorm of queries and
// keys, rotary, the KV cache, softmax attention with n_head / n_head_kv query heads per KV head
// over positions 0 to pos; qwen4exp's over the cells its indexer keeps (qsa). il may be the MTP
// layer's, n_layer (magma_layer_at).
static void attention(magma_ref *r, uint32_t il, uint32_t pos, const float *in, float *out) {
    const magma_hparams *hp = &r->m->hp;
    const magma_layer *W = magma_layer_at(r->m, il);
    ref_layer *L = &r->layers[il];
    const uint32_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, kv_dim = nkv * hd;

    const uint8_t *vis = hp->arch == MAGMA_ARCH_QWEN4EXP ? qsa(r, il, pos, in) : NULL;
    matvec(r, W->wq, 0, nh * hd * 2, in, r->qfull);
    matvec(r, W->wk, 0, kv_dim, in, r->k);
    matvec(r, W->wv, 0, kv_dim, in, r->v);
    for (uint32_t h = 0; h < nkv; h++) {
        float *kh = r->k + (size_t)h * hd;
        magma_ref_rms_norm(kh, L->k_norm, hd, hp->rms_eps, kh);
        magma_ref_rope(kh, hp->rope_dims, hp->rope_freq_base, pos);
    }
    const int f16 = r->like_llama_cpu || r->f16_attention;
    if (f16) {  // llama.cpp's KV cache is f16
        round_f16(r->k, kv_dim);
        round_f16(r->v, kv_dim);
    }
    memcpy(L->kcache + (size_t)pos * kv_dim, r->k, kv_dim * sizeof(float));
    memcpy(L->vcache + (size_t)pos * kv_dim, r->v, kv_dim * sizeof(float));

    const double scale = 1.0 / sqrt((double)hd);
    for (uint32_t h = 0; h < nh; h++) {
        float *qh = r->qfull + (size_t)h * hd * 2;  // per head: hd query values, then hd gate values
        const float *gate = qh + hd;
        magma_ref_rms_norm(qh, L->q_norm, hd, hp->rms_eps, qh);
        magma_ref_rope(qh, hp->rope_dims, hp->rope_freq_base, pos);
        if (f16) round_f16(qh, hd);  // flash attention takes Q in the K cache's type
        const size_t kvh = h / (nh / nkv);
        magma_ref_attend(qh, gate, L->kcache + kvh * hd, L->vcache + kvh * hd, kv_dim, pos + 1, vis, hd, scale,
                       r->scores, r->attn + (size_t)h * hd);
    }
    matvec(r, W->wo, 0, hp->n_embd, r->attn, out);
}

void magma_ref_attend(const float *q, const float *gate, const float *k, const float *v, size_t stride, uint32_t n,
                    const uint8_t *vis, uint32_t hd, double scale, float *scores, float *o) {
    double mx = -INFINITY;
    for (uint32_t t = 0; t < n; t++) {
        if (vis && !vis[t]) continue;
        const float *kt = k + (size_t)t * stride;
        double s = 0;
        for (uint32_t i = 0; i < hd; i++) s += (double)q[i] * kt[i];
        scores[t] = (float)(s * scale);
        if (scores[t] > mx) mx = scores[t];
    }
    double sum = 0;
    for (uint32_t t = 0; t < n; t++)
        if (!vis || vis[t]) sum += exp(scores[t] - mx);
    for (uint32_t t = 0; t < n; t++) scores[t] = !vis || vis[t] ? (float)(exp(scores[t] - mx) / sum) : 0.0f;
    // By rows of v as they lie in memory, a block of o's values at a time; each sum still adds its
    // positions in order.
    enum { BLOCK = 64 };
    for (uint32_t i0 = 0; i0 < hd; i0 += BLOCK) {
        const uint32_t m = hd - i0 < BLOCK ? hd - i0 : BLOCK;
        double acc[BLOCK] = {0};
        for (uint32_t t = 0; t < n; t++) {
            const float *vt = v + (size_t)t * stride + i0;
            for (uint32_t i = 0; i < m; i++) acc[i] += (double)scores[t] * vt[i];
        }
        for (uint32_t i = 0; i < m; i++) o[i0 + i] = (float)(acc[i] * sigmoid(gate[i0 + i]));
    }
}

void magma_ref_qsa_pool(const float *raw, uint32_t pool, uint32_t n, const float *w, double eps, uint32_t n_rot,
                      double base, uint32_t pos, int f16, float *out) {
    for (uint32_t i = 0; i < n; i++) {
        float s = raw[i];
        for (uint32_t k = 1; k < pool; k++) s += raw[(size_t)k * n + i];
        out[i] = s * (1.0f / (float)pool);
    }
    magma_ref_rms_norm(out, w, n, eps, out);
    magma_ref_rope(out, n_rot, base, pos);
    if (f16) round_f16(out, n);
}

void magma_ref_qsa_scores(const float *q, uint32_t n_head, uint32_t n, const float *pooled, uint32_t n_pool,
                        float *score) {
    const double scale = 1.0 / sqrt((double)n);
    for (uint32_t p = 0; p < n_pool; p++) {
        const float *kp = pooled + (size_t)p * n;
        double s = 0;
        for (uint32_t h = 0; h < n_head; h++) {
            double d = 0;
            for (uint32_t i = 0; i < n; i++) d += (double)q[(size_t)h * n + i] * kp[i];
            if (d > 0) s += d;
        }
        score[p] = (float)(s * scale);
    }
}

static int cmp_desc(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return x < y ? 1 : x > y ? -1 : 0;
}

float magma_ref_qsa_select(const float *score, uint32_t n_top, uint32_t pool, uint32_t pos, float *sorted,
                         uint8_t *vis) {
    const uint32_t n_pool = (pos + 1) / pool;
    if (n_pool <= n_top) {
        memset(vis, 1, (size_t)pos + 1);
        return 0;
    }
    memcpy(sorted, score, n_pool * sizeof *sorted);
    qsort(sorted, n_pool, sizeof *sorted, cmp_desc);
    const float thr = sorted[n_top - 1];
    uint32_t ties = n_top;  // the slots left for scores equal to thr, in pool order
    for (uint32_t p = 0; p < n_pool; p++) ties -= score[p] > thr;
    memset(vis, 0, (size_t)pos + 1);
    for (uint32_t p = 0; p < n_pool; p++) {
        int keep = score[p] > thr;
        if (score[p] == thr && ties > 0) {
            keep = 1;
            ties--;
        }
        if (keep) memset(vis + (size_t)p * pool, 1, pool);
    }
    memset(vis + (size_t)n_pool * pool, 1, (size_t)pos + 1 - (size_t)n_pool * pool);
    return thr;
}

// qwen4exp's indexer on attention layer il (the MTP layer's at n_layer) for the token at pos
// (upstream build_qsa_sel): its
// raw key into the indexer cache, the pooled key of the pool it completes, and once the token sees
// more than idx_top_k / idx_pool whole pools the cells its attention keeps, r->vis. NULL while it
// keeps every cell, as below 2,052 positions. The raw key gets neither norm nor rotary: pooling
// comes first. With f16 attention the cache rows and the query are rounded as llama.cpp's f16
// indexer cache and Metal kernel round them.
static const uint8_t *qsa(magma_ref *r, uint32_t il, uint32_t pos, const float *in) {
    const magma_hparams *hp = &r->m->hp;
    const magma_layer *W = magma_layer_at(r->m, il);
    ref_layer *L = &r->layers[il];
    const uint32_t n = hp->idx_head_dim, nh = hp->idx_n_head, pool = hp->idx_pool;
    const int f16 = r->like_llama_cpu || r->f16_attention;
    float *raw = L->iraw + (size_t)pos * n;
    matvec(r, W->idx_k, 0, n, in, raw);
    if (f16) round_f16(raw, n);
    if ((pos + 1) % pool == 0) {
        const uint32_t first = pos + 1 - pool;
        magma_ref_qsa_pool(L->iraw + (size_t)first * n, pool, n, L->idx_k_norm, hp->rms_eps, hp->rope_dims,
                         hp->rope_freq_base, first, f16, L->ipool + (size_t)(first / pool) * n);
    }
    const uint32_t n_pool = (pos + 1) / pool, n_top = hp->idx_top_k / pool;
    if (n_pool <= n_top) return NULL;
    matvec(r, W->idx_q, 0, nh * n, in, r->iq);
    for (uint32_t h = 0; h < nh; h++) {
        float *qh = r->iq + (size_t)h * n;
        magma_ref_rms_norm(qh, L->idx_q_norm, n, hp->rms_eps, qh);
        magma_ref_rope(qh, hp->rope_dims, hp->rope_freq_base, pos);
    }
    if (f16) round_f16(r->iq, nh * n);
    magma_ref_qsa_scores(r->iq, nh, n, L->ipool, n_pool, r->iscore);
    magma_ref_qsa_select(r->iscore, n_top, pool, pos, r->isorted, r->vis);
    return r->vis;
}

// Softmax router, the top n_expert_used over the sum of the top n_expert_norm, SwiGLU experts, and
// the shared expert scaled by the sigmoid of its own gate.
static void moe(magma_ref *r, uint32_t il, const float *in, float *out) {
    const magma_hparams *hp = &r->m->hp;
    const magma_layer *W = magma_layer_at(r->m, il);
    const uint32_t ne = hp->n_expert, nu = hp->n_expert_used, nff = hp->n_ff_exp, n = hp->n_embd;

    matvec(r, W->router, 0, ne, in, r->router);
    uint32_t sel[MAGMA_REF_MAX_USED];
    double w[MAGMA_REF_MAX_USED];
    magma_ref_route(r->router, ne, nu, hp->n_expert_norm, sel, w);
    if (r->trace) {
        float ids[MAGMA_REF_MAX_USED], wf[MAGMA_REF_MAX_USED];
        for (uint32_t s = 0; s < nu; s++) {
            ids[s] = (float)sel[s];
            wf[s] = (float)w[s];
        }
        trace(r, "ffn_moe_topk", (int)il, ids, nu);
        trace(r, "ffn_moe_weights_norm", (int)il, wf, nu);
    }

    // exp_in and exp_act, the routed products' inputs (gate and up's, then each expert's down
    // input), are names llama.cpp does not print, so its traces have no counterpart.
    trace(r, "exp_in", (int)il, in, n);
    memset(out, 0, n * sizeof(float));
    for (uint32_t s = 0; s < nu; s++) {
        const uint32_t e = sel[s];
        expert_matvec(r, W, MAGMA_PROJ_GATE, e, in, r->eg);
        expert_matvec(r, W, MAGMA_PROJ_UP, e, in, r->eu);
        magma_ref_swiglu(r->eg, r->eu, nff, r->eg);
        trace(r, "exp_act", (int)il, r->eg, nff);
        expert_matvec(r, W, MAGMA_PROJ_DOWN, e, r->eg, r->ed);
        for (uint32_t i = 0; i < n; i++) out[i] = (float)(out[i] + w[s] * r->ed[i]);
    }
    trace(r, "ffn_moe_out", (int)il, out, n);

    const uint32_t nsh = hp->n_ff_shexp;
    matvec(r, W->shexp[MAGMA_PROJ_GATE], 0, nsh, in, r->eg);
    matvec(r, W->shexp[MAGMA_PROJ_UP], 0, nsh, in, r->eu);
    magma_ref_swiglu(r->eg, r->eu, nsh, r->eg);
    matvec(r, W->shexp[MAGMA_PROJ_DOWN], 0, n, r->eg, r->ed);
    double g = 0;
    for (uint32_t i = 0; i < n; i++) g += (double)r->layers[il].shexp_gate_inp[i] * in[i];
    g = sigmoid(g);
    for (uint32_t i = 0; i < n; i++) r->ed[i] = (float)(r->ed[i] * g);
    trace(r, "ffn_shexp_gated", (int)il, r->ed, n);
    for (uint32_t i = 0; i < n; i++) out[i] += r->ed[i];
}

int magma_ref_predict(magma_ref *r, uint32_t il, const float *x, uint32_t *sel) {
    const magma_hparams *hp = &r->m->hp;
    if (il + 1 >= hp->n_layer || hp->arch == MAGMA_ARCH_QWEN4EXP) return -1;  // qwen4exp's router input is a mixer's
    double w[MAGMA_REF_MAX_USED];
    magma_ref_rms_norm(x, r->layers[il + 1].post_norm, hp->n_embd, hp->rms_eps, r->pred_x);
    matvec(r, r->m->layers[il + 1].router, 0, hp->n_expert, r->pred_x, r->pred_logits);
    magma_ref_route(r->pred_logits, hp->n_expert, hp->n_expert_used, hp->n_expert_norm, sel, w);
    return 0;
}

// qwen4exp's grouped norm: each of the hc streams of x normed over its n_embd values, times the
// gamma g of the same layout (qwen4exp.cpp:372-375); y may be x.
static void grouped_norm(const magma_ref *r, const float *x, const float *g, float *y) {
    const magma_hparams *hp = &r->m->hp;
    for (uint32_t s = 0; s < hp->hc; s++) {
        const size_t at = (size_t)s * hp->n_embd;
        magma_ref_rms_norm(x + at, g + at, hp->n_embd, hp->rms_eps, y + at);
    }
}

// An [n, hc] tensor traced one stream at a time, as llama-eval-callback prints its rows.
static void trace_streams(const magma_ref *r, const char *name, int il, const float *x, uint32_t n) {
    for (uint32_t s = 0; s < r->m->hp.hc; s++) trace(r, name, il, x + (size_t)s * n, n);
}

// A hyper-connection mixer (build_hc_mix, qwen4exp.cpp:360-428): the residual's streams through
// the grouped norm; the bottleneck down to hc_rank values and, when down has them, the hc
// injection rows after them, all scaled by 1/hc; silu; the gate up to every stream's channels;
// out = the mean over the streams of each normed stream times the sigmoid of its gate. The
// injections stay in r->inject for the combine. Traced under llama.cpp's names, which a layer's
// two mixers share: the second's carry suffix "#2"; the
// head's mixed output (il -1) is traced by the caller as result_norm.
static void hc_mix(magma_ref *r, const float *norm, const magma_tensor *down, const magma_tensor *up, int il,
                   const char *suffix, float *out) {
    const magma_hparams *hp = &r->m->hp;
    const uint32_t E = hp->n_embd, hc = hp->hc, R = hp->hc_rank, H = hc * E;
    const uint32_t rows = (uint32_t)down->ne[1];  // R, or R + hc with the injection rows (the loader's shapes)
    char name[32];
    grouped_norm(r, r->res, norm, r->xn);
    snprintf(name, sizeof name, "hc_norm%s", suffix);
    trace(r, name, il, r->xn, H);
    matvec(r, down, 0, rows, r->xn, r->lo);
    for (uint32_t i = 0; i < rows; i++) r->lo[i] = (float)(r->lo[i] * (1.0 / hc));
    if (rows > R) {
        memcpy(r->inject, r->lo + R, hc * sizeof(float));
        snprintf(name, sizeof name, "hc_inject%s", suffix);
        trace(r, name, il, r->inject, hc);
    }
    for (uint32_t i = 0; i < R; i++) r->lo[i] = (float)silu(r->lo[i]);
    matvec(r, up, 0, H, r->lo, r->hgate);
    snprintf(name, sizeof name, "hc_gate%s", suffix);
    trace(r, name, il, r->hgate, H);
    for (uint32_t c = 0; c < E; c++) {
        double acc = 0;
        for (uint32_t s = 0; s < hc; s++) acc += (double)r->xn[(size_t)s * E + c] * sigmoid(r->hgate[(size_t)s * E + c]);
        out[c] = (float)(acc / hc);
    }
    snprintf(name, sizeof name, "hc_mixed%s", suffix);
    if (il >= 0) trace(r, name, il, out, E);
}

// A block's output added to every stream, weighted by 2 sigmoid of the stream's injection
// (build_hc_combine, qwen4exp.cpp:430-458).
static void hc_combine(magma_ref *r, const float *block, const char *name, int il) {
    const uint32_t E = r->m->hp.n_embd;
    for (uint32_t s = 0; s < r->m->hp.hc; s++) {
        const double w = 2.0 * sigmoid(r->inject[s]);
        float *x = r->res + (size_t)s * E;
        for (uint32_t c = 0; c < E; c++) x[c] = (float)(x[c] + block[c] * w);
    }
    trace_streams(r, name, il, r->res, E);
}

// qwen4exp's n-gram block on its layer, before the layer's first mixer (build_inp_ple and
// build_ple, qwen4exp.cpp:1423-1518). The token's rows of the table, one per hash head, make its
// embedding; a key over the hc streams and a value of one stream come from it; each stream's gate is
// the sigmoid of the signed square root of its key's dot product with the normed residual stream;
// the gated value goes through a grouped norm into a causal depthwise convolution over positions
// ple_ngram apart, then silu; the residual gains the gated value and the convolution's output.
static void ple(magma_ref *r, uint32_t il, uint32_t token) {
    const magma_hparams *hp = &r->m->hp;
    const magma_layer *W = &r->m->layers[il];
    ref_layer *L = &r->layers[il];
    const uint32_t E = hp->n_embd, hc = hp->hc, H = hc * E, hd = hp->ple_head_dim;
    uint32_t rows[MAGMA_PLE_MAX_HEADS];
    magma_ple_rows(hp, token, r->prev, rows);
    const magma_tensor *T = r->m->ple_embd;
    for (uint32_t h = 0; h < hp->ple_n_heads; h++)  // rows below the table's count: the loader's check
        magma_dequant(T->type, magma_tensor_data(r->m, T) + rows[h] * magma_tensor_row_bytes(T), r->pemb + (size_t)h * hd, hd);
    trace(r, "ple_embd", -1, r->pemb, E);

    matvec(r, W->ple_key, 0, H, r->pemb, r->pkey);
    matvec(r, W->ple_value, 0, E, r->pemb, r->pval);
    grouped_norm(r, r->pkey, L->ple_norm_key, r->pkey);
    grouped_norm(r, r->res, L->ple_norm_query, r->xn);
    for (uint32_t s = 0; s < hc; s++) {
        double dot = 0;
        for (uint32_t c = 0; c < E; c++) dot += (double)r->pkey[(size_t)s * E + c] * r->xn[(size_t)s * E + c];
        const double v = dot / sqrt((double)E), mag = sqrt(fmax(fabs(v), 1e-6));
        r->pgate[s] = (float)sigmoid(v > 0 ? mag : v < 0 ? -mag : 0.0);  // ggml_sgn(0) is 0
    }
    trace_streams(r, "ple_gate", (int)il, r->pgate, 1);
    for (uint32_t s = 0; s < hc; s++)
        for (uint32_t c = 0; c < E; c++) r->pgated[(size_t)s * E + c] = (float)((double)r->pval[c] * r->pgate[s]);
    trace_streams(r, "ple_gated_value", (int)il, r->pgated, E);

    // Tap k reads the input (taps - 1 - k) * ngram positions back; the history holds them, then
    // drops its oldest and keeps this position's (qwen4exp.cpp:1485-1511).
    grouped_norm(r, r->pgated, L->ple_norm_conv, r->pconv);
    const uint32_t K = hp->ple_conv, dil = hp->ple_ngram, hist = (K - 1) * dil;
    float *st = L->ple_state;
    for (uint32_t c = 0; c < H; c++) {
        const float *w = L->ple_conv1d + (size_t)c * K;
        double acc = (double)r->pconv[c] * w[K - 1];
        for (uint32_t k = 0; k + 1 < K; k++) acc += (double)st[(size_t)k * dil * H + c] * w[k];
        for (uint32_t j = 0; j + 1 < hist; j++) st[(size_t)j * H + c] = st[(size_t)(j + 1) * H + c];
        st[(size_t)(hist - 1) * H + c] = r->pconv[c];
        r->pconv[c] = (float)silu(acc);
    }
    trace_streams(r, "ple_conv_out", (int)il, r->pconv, E);
    for (size_t i = 0; i < H; i++) r->res[i] += r->pgated[i] + r->pconv[i];
}

// Offers a block to the hook: 1 when it wrote out, 0 when the block is the reference's to do, -1 with the
// reason in err.
static int offer(const magma_ref *r, magma_ref_block block, uint32_t il, const float *in, float *out, char *err,
                 size_t err_len) {
    return r->hook ? r->hook(r->hook_ctx, block, il, in, out, err, err_len) : 0;
}

// The token's embedding into r->x.
static void embed(magma_ref *r, uint32_t token) {
    const magma_tensor *T = r->m->tok_embd;
    magma_dequant(T->type, magma_tensor_data(r->m, T) + token * magma_tensor_row_bytes(T), r->x, r->m->hp.n_embd);
}

// qwen4exp's forward of one token (qwen4exp.cpp:460-588): the embedding copied into the hc
// streams; per layer the n-gram block on its layer, then the token mixer and the MoE block each
// between a mixer and a combine; the head mixer in place of the output norm. Each layer's blocks
// are offered to the hook as magma_ref_step's are, the whole layer's on the hc streams.
static int step_qwen4(magma_ref *r, uint32_t token, float *logits, char *err, size_t err_len) {
    const magma_model *m = r->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t E = hp->n_embd;
    embed(r, token);
    for (uint32_t s = 0; s < hp->hc; s++) memcpy(r->res + (size_t)s * E, r->x, E * sizeof(float));
    trace_streams(r, "hc_init", -1, r->res, E);
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        const magma_layer *W = &m->layers[il];
        const ref_layer *L = &r->layers[il];
        int plugged = offer(r, MAGMA_REF_LAYER, il, r->res, r->lout, err, err_len);
        if (plugged < 0) return -1;
        if (plugged) {
            memcpy(r->res, r->lout, (size_t)hp->hc * E * sizeof(float));
            continue;
        }
        if ((int32_t)il == hp->ple_layer) ple(r, il, token);
        hc_mix(r, L->hc_attn_norm, W->hc_attn_down, W->hc_attn_up, (int)il, "", r->h);
        plugged = offer(r, MAGMA_REF_MIXER, il, r->h, r->mix, err, err_len);
        if (plugged < 0) return -1;
        if (W->kind == MAGMA_LAYER_DELTANET) {
            if (!plugged) deltanet(r, il, r->h, r->mix);
            trace(r, "linear_attn_out", (int)il, r->mix, E);
        } else {
            if (!plugged) attention(r, il, r->pos, r->h, r->mix);
            trace(r, "attn_output", (int)il, r->mix, E);
        }
        hc_combine(r, r->mix, "hc_combine", (int)il);
        hc_mix(r, L->hc_ffn_norm, W->hc_ffn_down, W->hc_ffn_up, (int)il, "#2", r->h);
        plugged = offer(r, MAGMA_REF_FFN, il, r->h, r->ffn, err, err_len);
        if (plugged < 0) return -1;
        if (!plugged) moe(r, il, r->h, r->ffn);
        trace(r, "ffn_out", (int)il, r->ffn, E);
        hc_combine(r, r->ffn, "l_last", (int)il);  // llama.cpp renames the second combine l_last
    }
    memcpy(r->hidden, r->res, (size_t)hp->hc * E * sizeof(float));  // h_nextn, the MTP draft's input
    hc_mix(r, r->output_hc_norm, m->output_hc_down, m->output_hc_up, -1, "", r->h);
    trace(r, "result_norm", -1, r->h, E);
    matvec(r, m->output, 0, hp->n_vocab, r->h, logits);
    trace(r, "result_output", -1, logits, hp->n_vocab);
    const uint32_t n_prev = hp->ple_ngram - 1;
    for (uint32_t i = 0; i + 1 < n_prev; i++) r->prev[i] = r->prev[i + 1];
    r->prev[n_prev - 1] = (int32_t)token;  // below n_vocab, under 2^31 (magma_ref_new)
    return 0;
}

int magma_ref_step(magma_ref *r, uint32_t token, float *logits, char *err, size_t err_len) {
    const magma_model *m = r->m;
    const magma_hparams *hp = &m->hp;
    if (token >= hp->n_vocab) {
        magma_errf(err, err_len, "token %u is outside the vocabulary of %u", token, hp->n_vocab);
        return -1;
    }
    if (r->pos >= r->n_ctx) {
        magma_errf(err, err_len, "the context of %u tokens is full", r->n_ctx);
        return -1;
    }
    r->token = token;
    if (hp->arch == MAGMA_ARCH_QWEN4EXP) {
        if (step_qwen4(r, token, logits, err, err_len) != 0) return -1;
        r->pos++;
        return 0;
    }
    const uint32_t n = hp->n_embd;
    embed(r, token);

    for (uint32_t il = 0; il < hp->n_layer; il++) {
        const ref_layer *L = &r->layers[il];
        int plugged = offer(r, MAGMA_REF_LAYER, il, r->x, r->ffn, err, err_len);
        if (plugged < 0) return -1;
        if (plugged) {
            memcpy(r->x, r->ffn, n * sizeof(float));
            continue;
        }
        magma_ref_rms_norm(r->x,L->attn_norm, n, hp->rms_eps, r->h);
        trace(r, "attn_norm", (int)il, r->h, n);
        plugged = offer(r, MAGMA_REF_MIXER, il, r->h, r->mix, err, err_len);
        if (plugged < 0) return -1;
        if (m->layers[il].kind == MAGMA_LAYER_DELTANET) {
            if (!plugged) deltanet(r, il, r->h, r->mix);
            trace(r, "linear_attn_out", (int)il, r->mix, n);
        } else {
            if (!plugged) attention(r, il, r->pos, r->h, r->mix);
            trace(r, "attn_output", (int)il, r->mix, n);
        }
        for (uint32_t i = 0; i < n; i++) r->x[i] += r->mix[i];
        trace(r, "attn_residual", (int)il, r->x, n);
        magma_ref_rms_norm(r->x,L->post_norm, n, hp->rms_eps, r->h);
        trace(r, "attn_post_norm", (int)il, r->h, n);
        plugged = offer(r, MAGMA_REF_FFN, il, r->h, r->ffn, err, err_len);
        if (plugged < 0) return -1;
        if (!plugged) moe(r, il, r->h, r->ffn);
        trace(r, "ffn_out", (int)il, r->ffn, n);
        for (uint32_t i = 0; i < n; i++) r->x[i] += r->ffn[i];
        trace(r, "l_out", (int)il, r->x, n);
    }
    magma_ref_rms_norm(r->x,r->output_norm, n, hp->rms_eps, r->h);
    trace(r, "result_norm", -1, r->h, n);
    memcpy(r->hidden, r->h, n * sizeof(float));
    matvec(r, m->output, 0, hp->n_vocab, r->h, logits);
    trace(r, "result_output", -1, logits, hp->n_vocab);
    r->pos++;
    return 0;
}

const float *magma_ref_hidden(const magma_ref *r) { return r->hidden; }

// qwen4exp's MTP draft (qwen4exp.cpp's graph_mtp, 590-685): hnorm over h's hc streams at once,
// enorm of the token's embedding; each stream's [enorm, hnorm stream] through eh_proj starts that
// stream; the layer's token mixer and MoE block each between a mixer and a combine, as a trunk
// layer's; the streams are h_out; the MTP head mixer and the trunk's output matrix.
static void mtp_qwen4(magma_ref *r, const float *h, uint32_t token, uint32_t pos, float *logits, float *h_out) {
    const magma_model *m = r->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t n = hp->n_embd, hc = hp->hc, il = hp->n_layer;
    const magma_layer *W = &m->mtp;
    const ref_layer *L = &r->layers[il];
    magma_ref_rms_norm(h, r->mtp_hnorm, hc * n, hp->rms_eps, r->xn);
    embed(r, token);
    magma_ref_rms_norm(r->x, r->mtp_enorm, n, hp->rms_eps, r->h);
    for (uint32_t s = 0; s < hc; s++) {
        float *cat = r->cat + (size_t)s * 2 * n;
        memcpy(cat, r->h, n * sizeof(float));
        memcpy(cat + n, r->xn + (size_t)s * n, n * sizeof(float));
    }
    for (uint32_t s = 0; s < hc; s++) matvec(r, m->mtp_eh_proj, 0, n, r->cat + (size_t)s * 2 * n, r->res + (size_t)s * n);
    hc_mix(r, L->hc_attn_norm, W->hc_attn_down, W->hc_attn_up, (int)il, "", r->h);
    attention(r, il, pos, r->h, r->mix);
    hc_combine(r, r->mix, "hc_combine", (int)il);
    hc_mix(r, L->hc_ffn_norm, W->hc_ffn_down, W->hc_ffn_up, (int)il, "#2", r->h);
    moe(r, il, r->h, r->ffn);
    hc_combine(r, r->ffn, "l_last", (int)il);
    if (h_out) memcpy(h_out, r->res, (size_t)hc * n * sizeof(float));
    hc_mix(r, r->mtp_hc_head_norm, m->mtp_hc_head_down, m->mtp_hc_head_up, -1, "", r->h);
    matvec(r, m->output, 0, hp->n_vocab, r->h, logits);
}

int magma_ref_mtp(magma_ref *r, const float *h, uint32_t token, uint32_t pos, float *logits, float *h_out, char *err,
                size_t err_len) {
    const magma_model *m = r->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t n = hp->n_embd, il = hp->n_layer;
    if (r->mtp_why[0]) {
        magma_errf(err, err_len, "no MTP draft: %s", r->mtp_why);
        return -1;
    }
    if (token >= hp->n_vocab) {
        magma_errf(err, err_len, "token %u is outside the vocabulary of %u", token, hp->n_vocab);
        return -1;
    }
    if (pos >= r->n_ctx) {
        magma_errf(err, err_len, "MTP position %u past the context of %u", pos, r->n_ctx);
        return -1;
    }
    // Traces carry layers below n_layer only: the callbacks size their tables by it.
    const magma_ref_trace saved = r->trace;
    r->trace = NULL;
    if (hp->arch == MAGMA_ARCH_QWEN4EXP) {
        mtp_qwen4(r, h, token, pos, logits, h_out);
        r->trace = saved;
        return 0;
    }
    // As graph_mtp: hnorm of h first (h may be magma_ref_hidden's, which nothing here writes), then
    // enorm of the token's embedding, concatenated [enorm, hnorm] and projected by eh_proj into the
    // residual stream; one attention layer and the MoE block of the trunk's form; shared_head_norm
    // and the trunk's output matrix.
    magma_ref_rms_norm(h, r->mtp_hnorm, n, hp->rms_eps, r->cat + n);
    embed(r, token);
    magma_ref_rms_norm(r->x, r->mtp_enorm, n, hp->rms_eps, r->cat);
    matvec(r, m->mtp_eh_proj, 0, n, r->cat, r->x);
    const ref_layer *L = &r->layers[il];
    magma_ref_rms_norm(r->x, L->attn_norm, n, hp->rms_eps, r->h);
    attention(r, il, pos, r->h, r->mix);
    for (uint32_t i = 0; i < n; i++) r->x[i] += r->mix[i];
    magma_ref_rms_norm(r->x, L->post_norm, n, hp->rms_eps, r->h);
    moe(r, il, r->h, r->ffn);
    for (uint32_t i = 0; i < n; i++) r->x[i] += r->ffn[i];
    magma_ref_rms_norm(r->x, r->mtp_head_norm, n, hp->rms_eps, r->h);
    if (h_out) memcpy(h_out, r->h, n * sizeof(float));
    matvec(r, m->output, 0, hp->n_vocab, r->h, logits);
    r->trace = saved;
    return 0;
}
