// The DFlash 2 drafter beside the model. Its draft vocabulary ranges and its acceptance model with the
// refit follow Splash 9673ab7 (github.com/paperniuk/splash, Apache-2.0, runtime/model/QwenHybridLayout.hpp
// and VerifyBudget), written here in C and refitted at another interval.
#include "dflash.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "draft.h"
#include "fwd.h"
#include "kargs.h"
#include "kernels.h"
#include "quant.h"
#include "sampler.h"
#include "tokenizer.h"

#define DF_MAX_LAYERS 8
#define DF_SLICE 256  // prompt rows a product at a time: the scratch's rows
#define DF_SUBSETS 3
// The draft vocabularies for Qwen's tokenizer, narrowest first. Splash 9673ab7's two ranges
// (runtime/model/QwenHybridLayout.hpp, kQwenNarrowDraftVocabulary and kQwenDraftVocabulary): below
// 95,744 English and code, below 148,288 CJK too, and from 248,000 the special tokens (turn ends,
// tool calls); Splash's scan of greedy rewrites found 99.98% of their tokens in the wider one.
// Between them the listed tokens (magma_dflash_listed), 143,262 here: the tokens from 148,288 on
// are half Latin script, Italian prose has 18.7% of its tokens there, and without the list 99.9%
// of its drafts read the whole head.
#define DF_QWEN_VOCAB 248320
static const magma_df_vocab df_qwen_sub[DF_SUBSETS] = {{95744, 248000, 0}, {0, DF_QWEN_VOCAB, 1}, {148288, 248000, 0}};

typedef struct {
    const magma_tensor *attn_norm, *attn_conv_base, *attn_conv_proj, *qkv, *q_norm, *k_norm, *attn_out, *ffn_norm,
        *ffn_conv_base, *ffn_conv_proj, *gate, *up, *down;
    magma_buf *kc, *vc;  // the ring, [window][n_head_kv][MAGMA_DF_HEAD] halves each
} df_layer;

// Splash 9673ab7's refit of its acceptance model (runtime/model/VerifyBudget.hpp and .cpp): every
// DF_REFIT_CYCLES cycles, the maximum a posteriori model of the last DF_LABELS labels under a
// Gaussian prior centred on kPrior (precision 50 on the slope, 4 on each intercept, about twenty
// labels' worth each), by at most DF_REFIT_STEPS damped Newton steps from the model before.
// Splash refits every 64 cycles; a generation of 1,024 tokens runs 170 to 290 cycles, so the model
// would change two to four times in it, and the acceptance drifts along the text faster than that.
// Every 4 cycles follows code's short dips in acceptance and checks fewer rows through them, which
// measured slower on code than every 16. A refit takes 0.02
// to 0.06 ms.
#define DF_REFIT_CYCLES 16
#define DF_LABELS 4096
#define DF_REFIT_STEPS 16
static const double DF_PRIOR[MAGMA_DF_BLOCK] = {0.7, 0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45};
static const double DF_PRIOR_PRECISION[MAGMA_DF_BLOCK] = {50, 4, 4, 4, 4, 4, 4, 4};

// A label: the proposal at draft row p, of feature logit(q), and whether the target took it.
typedef struct {
    float feature;
    uint8_t p, taken;
} df_label;

// The chain's weights: of a candidate's logit and edge, then of what the text itself offers after the
// same tokens (magma_draft_votes): a candidate's share of the votes at each length. The drafter's
// window is 2,048 tokens, so a name or a path the prompt holds further back reaches it only so.
// Fitted (softmax regression along the target's text) on sweeps of eleven texts.
static const float DF_LOGIT = 0.75f, DF_EDGE = 0.70f;
static const float DF_COPY[MAGMA_DRAFT_LENGTHS] = {1.27f, 0.92f, 1.08f, 0.49f, 2.31f};

// The shared draw (magma_dflash_pick): how much the scores are sharpened before the noise, as the
// chain's best token is right more often than its softmax says, and the weight of the scores with
// the noise in the share the acceptance model reads. Both from a replay of ten texts drawn by the
// target, where 1.5 to 3 and 0.3 to 0.55 cost within 1% of these.
#define DF_DRAW_SHARP 2.0
#define DF_DRAW_SHARE 0.4

// A capture stream's rows, n at pos, its next capture, and whether its rows are skipped.
typedef struct {
    uint32_t pos, n, next;
    int skip;
} df_cap;

struct magma_dflash {
    magma_gpu *gpu;
    const magma_model *m;
    magma_gguf g;
    magma_dflash_hp hp;
    magma_buf *w;  // the projections' file range [w_start, w_start + w_len), page aligned
    uint64_t w_start, w_len;
    int held;  // the projections' range locked in memory (magma_dflash_hold)
    df_layer L[DF_MAX_LAYERS];
    const magma_tensor *fc[MAGMA_DF_CAPTURES], *hidden_norm, *out_norm, *sel_proj;
    const uint8_t *pred, *succ;  // the codebooks, BF16 [n_vocab][sel_rank], read on the host
    magma_arg out_arg;
    int cap_of[MAGMA_MAX_LAYERS];
    // p: a forward's context rows before hidden_norm, [MAGMA_FWD_UBATCH][n_embd]; tmp and kv a
    // slice's scratch. The draft's rows: x the hidden state, nrm a norm's output, dd the
    // convolution's projected taps, c its output, qkv, q, ao the attention's output, o, ff the MLP's
    // inner rows, kb and vb the block's keys and values, logits and sel rows 1 to 7's head and
    // selector outputs.
    magma_buf *p, *tmp, *kv, *x, *nrm, *dd, *c, *qkv, *q, *ao, *o, *ff, *kb, *vb, *logits, *sel;
    float *mask_row;
    uint32_t ubatch;
    uint32_t first, n_ctx, from;
    uint32_t held_pos, held_n;
    // Each capture stream's rows and next capture: a forward's in cap[0], a prompt group's unit k's
    // in cap[k] (magma_dflash_capture).
    df_cap cap[MAGMA_FWD_GROUP];
    uint32_t anchor, anchor_pos;
    magma_df_draw draw;  // the target's, with drawn (magma_dflash_draw)
    int drawn;
    magma_df_vocab vocab;  // the last draft's
    magma_draft_text text;  // magma_dflash_text's
    magma_df_vocab sub[DF_SUBSETS];
    uint32_t n_sub;
    magma_buf *list;   // the listed tokens' ids, ascending (magma_dflash_listed)
    uint32_t n_list;
    uint8_t *in_list;  // per token
    int use_list;
    uint32_t top[MAGMA_DF_BLOCK - 1][MAGMA_DF_TOP];  // magma_dflash_top
    magma_buf *dbg;
    uint32_t dbg_n;
    // The acceptance model (magma_dflash_observe): theta the slope, then the intercepts by row;
    // feat the last proposal's logit(q) by row; the last DF_LABELS labels a ring from label_next.
    double theta[MAGMA_DF_BLOCK];
    double feat[MAGMA_DF_BLOCK - 1];
    df_label label[DF_LABELS];
    uint32_t n_label, label_next, cycles, refits;
    double refit_s;
};

static magma_arg at(magma_buf *b, uint64_t off) {
    return (magma_arg){b, off};
}

static magma_arg warg(const magma_dflash *d, const magma_tensor *t) {
    return at(d->w, d->g.data_start + t->offset - d->w_start);
}

static uint64_t row_bytes(const magma_tensor *t) {
    uint32_t block, bytes;
    magma_type_block(t->type, &block, &bytes);
    return t->ne[0] / block * bytes;
}

static const magma_tensor *need(magma_dflash *d, const char *name, uint32_t type, uint64_t ne0, uint64_t ne1,
                                uint64_t ne2, char *err, size_t err_len) {
    const magma_tensor *t = magma_gguf_tensor(&d->g, name);
    if (!t) {
        magma_errf(err, err_len, "drafter: no tensor %s", name);
        return NULL;
    }
    if ((type != UINT32_MAX && t->type != type) || t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != ne2 ||
        t->ne[3] != 1) {
        char shape[64];
        magma_shape_str(shape, sizeof shape, t->n_dims, t->ne);
        magma_errf(err, err_len, "drafter: tensor %s is %s of type %u, not %llux%llux%llu", name, shape, t->type,
                   (unsigned long long)ne0, (unsigned long long)ne1, (unsigned long long)ne2);
        return NULL;
    }
    return t;
}

// A projection of the GPU's: a type the dense kernels read, rows a multiple of 32.
static const magma_tensor *need_proj(magma_dflash *d, const char *name, uint64_t ne0, uint64_t ne1, char *err,
                                     size_t err_len) {
    const magma_tensor *t = need(d, name, UINT32_MAX, ne0, ne1, 1, err, err_len);
    if (t && (!magma_k_matmul_rt_has(t->type) || ne0 % 256)) {
        magma_errf(err, err_len, "drafter: tensor %s of type %u, which the dense kernels do not read", name, t->type);
        return NULL;
    }
    return t;
}

static int hp_u32(const magma_gguf *g, const char *key, uint32_t *out, char *err, size_t err_len) {
    char full[96];
    uint64_t v;
    snprintf(full, sizeof full, "dflash2.%s", key);
    if (magma_gguf_uint(g, full, &v, err, err_len) != 0) return -1;
    if (v == 0 || v > UINT32_MAX / 2) {
        magma_errf(err, err_len, "drafter: %s is %llu", full, (unsigned long long)v);
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int read_hp(magma_dflash *d, const magma_model *m, char *err, size_t err_len) {
    magma_dflash_hp *h = &d->hp;
    double eps, theta;
    uint32_t top_k;
    uint64_t n_targets;
    const uint8_t *targets;
    if (hp_u32(&d->g, "block_count", &h->n_layer, err, err_len) ||
        hp_u32(&d->g, "embedding_length", &h->n_embd, err, err_len) ||
        hp_u32(&d->g, "feed_forward_length", &h->n_ff, err, err_len) ||
        hp_u32(&d->g, "attention.head_count", &h->n_head, err, err_len) ||
        hp_u32(&d->g, "attention.head_count_kv", &h->n_head_kv, err, err_len) ||
        hp_u32(&d->g, "attention.key_length", &h->head_dim, err, err_len) ||
        hp_u32(&d->g, "attention.sliding_window", &h->window, err, err_len) ||
        hp_u32(&d->g, "block_size", &h->block, err, err_len) ||
        hp_u32(&d->g, "mask_token_id", &h->mask_token, err, err_len) ||
        hp_u32(&d->g, "conv_group_size", &h->conv_group, err, err_len) ||
        hp_u32(&d->g, "selector_rank", &h->sel_rank, err, err_len) ||
        hp_u32(&d->g, "selector_top_k", &top_k, err, err_len) ||
        hp_u32(&d->g, "vocab_size", &h->n_vocab, err, err_len) ||
        magma_gguf_float(&d->g, "dflash2.attention.layer_norm_rms_epsilon", &eps, err, err_len) ||
        magma_gguf_float(&d->g, "dflash2.rope.freq_base", &theta, err, err_len) ||
        magma_gguf_array(&d->g, "dflash2.target_layers", MAGMA_V_U32, &n_targets, &targets, err, err_len))
        return -1;
    h->eps = (float)eps;
    h->theta = (float)theta;
    const magma_hparams *t = &m->hp;
    if (t->arch != MAGMA_ARCH_QWEN4EXP) {
        magma_errf(err, err_len, "drafter: the capture reads qwen4exp's hyper-connection mix; the target is not qwen4exp");
        return -1;
    }
    if (h->n_layer > DF_MAX_LAYERS || h->head_dim != MAGMA_DF_HEAD || h->block != MAGMA_DF_BLOCK ||
        h->n_head % h->n_head_kv || h->n_embd % h->conv_group || top_k != MAGMA_DF_TOP ||
        n_targets != MAGMA_DF_CAPTURES || h->window < MAGMA_DF_BLOCK || h->n_embd != t->n_embd ||
        h->n_vocab != t->n_vocab || h->mask_token >= t->n_vocab) {
        magma_errf(err, err_len,
                   "drafter: %u layers, heads of %u, block %u, top %u, %llu captured layers, window %u, width %u and "
                   "vocabulary %u against the target's %u and %u: this port takes at most %d layers, heads of %d, "
                   "blocks of %d, the top %d, %d captures and the target's width and vocabulary",
                   h->n_layer, h->head_dim, h->block, top_k, (unsigned long long)n_targets, h->window, h->n_embd,
                   h->n_vocab, t->n_embd, t->n_vocab, DF_MAX_LAYERS, MAGMA_DF_HEAD, MAGMA_DF_BLOCK, MAGMA_DF_TOP,
                   MAGMA_DF_CAPTURES);
        return -1;
    }
    for (uint32_t il = 0; il < MAGMA_MAX_LAYERS; il++) d->cap_of[il] = -1;
    for (uint32_t j = 0; j < MAGMA_DF_CAPTURES; j++) {
        uint32_t id;
        memcpy(&id, targets + 4 * j, 4);
        // Target layer id's output is layer id + 1's input: the mix before that layer's mixer.
        if (id + 1 >= t->n_layer || (j && id <= h->targets[j - 1])) {
            magma_errf(err, err_len, "drafter: captured layer %u of a target of %u layers, or out of order", id,
                       t->n_layer);
            return -1;
        }
        h->targets[j] = id;
        d->cap_of[id + 1] = (int)j;
    }
    return 0;
}

static int bind_tensors(magma_dflash *d, char *err, size_t err_len) {
    const magma_dflash_hp *h = &d->hp;
    const uint64_t n = h->n_embd, D = h->head_dim, nq = h->n_head * D, nkv = h->n_head_kv * D,
                   taps = 4 * n / h->conv_group;
    char name[64];
    for (uint32_t j = 0; j < MAGMA_DF_CAPTURES; j++) {
        snprintf(name, sizeof name, "fc.%u.weight", j);
        if (!(d->fc[j] = need_proj(d, name, n, n, err, err_len))) return -1;
    }
    if (!(d->hidden_norm = need(d, "hidden_norm.weight", MAGMA_T_F32, n, 1, 1, err, err_len)) ||
        !(d->out_norm = need(d, "output_norm.weight", MAGMA_T_F32, n, 1, 1, err, err_len)) ||
        !(d->sel_proj = need(d, "selector.proj.weight", MAGMA_T_BF16, n, h->sel_rank, 1, err, err_len)))
        return -1;
    const magma_tensor *pred = need(d, "selector.predecessor.weight", MAGMA_T_BF16, h->sel_rank, h->n_vocab, 1, err,
                                    err_len),
                       *succ = pred ? need(d, "selector.successor.weight", MAGMA_T_BF16, h->sel_rank, h->n_vocab, 1,
                                           err, err_len)
                                    : NULL;
    if (!succ) return -1;
    d->pred = d->g.base + d->g.data_start + pred->offset;
    d->succ = d->g.base + d->g.data_start + succ->offset;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        df_layer *L = &d->L[il];
#define DF_NAME(s) (snprintf(name, sizeof name, "blk.%u." s ".weight", il), name)
        if (!(L->attn_norm = need(d, DF_NAME("attn_norm"), MAGMA_T_F32, n, 1, 1, err, err_len)) ||
            !(L->attn_conv_base = need(d, DF_NAME("attn_conv_base"), MAGMA_T_F32, n, 2, 2, err, err_len)) ||
            !(L->attn_conv_proj = need_proj(d, DF_NAME("attn_conv_proj"), n, taps, err, err_len)) ||
            !(L->qkv = need_proj(d, DF_NAME("attn_qkv"), n, nq + 2 * nkv, err, err_len)) ||
            !(L->q_norm = need(d, DF_NAME("attn_q_norm"), MAGMA_T_F32, D, 1, 1, err, err_len)) ||
            !(L->k_norm = need(d, DF_NAME("attn_k_norm"), MAGMA_T_F32, D, 1, 1, err, err_len)) ||
            !(L->attn_out = need_proj(d, DF_NAME("attn_output"), nq, n, err, err_len)) ||
            !(L->ffn_norm = need(d, DF_NAME("ffn_norm"), MAGMA_T_F32, n, 1, 1, err, err_len)) ||
            !(L->ffn_conv_base = need(d, DF_NAME("ffn_conv_base"), MAGMA_T_F32, n, 2, 2, err, err_len)) ||
            !(L->ffn_conv_proj = need_proj(d, DF_NAME("ffn_conv_proj"), n, taps, err, err_len)) ||
            !(L->gate = need_proj(d, DF_NAME("ffn_gate"), n, h->n_ff, err, err_len)) ||
            !(L->up = need_proj(d, DF_NAME("ffn_up"), n, h->n_ff, err, err_len)) ||
            !(L->down = need_proj(d, DF_NAME("ffn_down"), h->n_ff, n, err, err_len)))
            return -1;
#undef DF_NAME
        if (L->gate->type != L->up->type) {
            magma_errf(err, err_len, "drafter: layer %u's gate and up differ in type", il);
            return -1;
        }
    }
    // The GPU maps every tensor but the codebooks, which the converter writes last.
    uint64_t lo = UINT64_MAX, hi = 0;
    const uint64_t cb = pred->offset < succ->offset ? pred->offset : succ->offset;
    for (uint64_t i = 0; i < d->g.n_tensors; i++) {
        const magma_tensor *t = &d->g.tensors[i];
        if (t == pred || t == succ) continue;
        if (t->offset + t->size > cb) {
            magma_errf(err, err_len, "drafter: a tensor lies after the codebooks; convert it again with magma drafter");
            return -1;
        }
        if (t->offset < lo) lo = t->offset;
        if (t->offset + t->size > hi) hi = t->offset + t->size;
    }
    const uint64_t page = (uint64_t)getpagesize(), start = (d->g.data_start + lo) / page * page,
                   end = (d->g.data_start + hi + page - 1) / page * page;
    if (end > (d->g.len + page - 1) / page * page) {
        magma_errf(err, err_len, "drafter: the tensors run past the file");
        return -1;
    }
    d->w_start = start;
    d->w_len = end - start;
    if (!(d->w = magma_buf_wrap(d->gpu, d->g.base + start, d->w_len))) {
        magma_errf(err, err_len, "drafter: Metal refused to wrap %llu bytes of the mapping", (unsigned long long)d->w_len);
        return -1;
    }
    return 0;
}

static magma_buf *new_buf(magma_dflash *d, uint64_t bytes, int *ok) {
    magma_buf *b = *ok ? magma_buf_new(d->gpu, bytes) : NULL;
    if (!b) *ok = 0;
    return b;
}

static const char *const df_archs[] = {"dflash2", NULL};

// The listed subset's tokens, from the target's vocabulary. 0, or -1.
static int list_tokens(magma_dflash *d, char *err, size_t err_len) {
    const uint32_t V = d->hp.n_vocab;
    if (!(d->in_list = malloc(V))) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    if (magma_tok_latin(&d->m->gguf, V, d->in_list, err, err_len) != 0) return -1;
    uint32_t n = 0, k = 0;
    for (uint32_t t = 0; t < V; t++) n += d->in_list[t];
    // the rows' product takes at least one row, and a list of every token is the whole head
    if (n == 0 || n == V) {
        magma_errf(err, err_len, "drafter: %u of the vocabulary's %u tokens have no letter of a script other than Latin",
                   n, V);
        return -1;
    }
    if (!(d->list = magma_buf_new(d->gpu, (uint64_t)n * sizeof(uint32_t)))) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    uint32_t *l = magma_buf_ptr(d->list);
    for (uint32_t t = 0; t < V; t++)
        if (d->in_list[t]) l[k++] = t;
    d->n_list = n;
    d->use_list = 1;
    return 0;
}

int magma_dflash_fits(const char *path, const magma_model *m, char *err, size_t err_len) {
    magma_dflash *d = calloc(1, sizeof *d);
    if (!d) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    int rc = magma_gguf_open(&d->g, path, df_archs, err, err_len);
    if (rc == 0) {
        rc = read_hp(d, m, err, err_len);
        magma_gguf_close(&d->g);
    }
    free(d);
    return rc ? -1 : 0;
}

magma_dflash *magma_dflash_open(magma_gpu *gpu, const char *path, const magma_model *m, magma_arg out_arg, char *err,
                                size_t err_len) {
    magma_dflash *d = calloc(1, sizeof *d);
    if (!d) {
        magma_errf(err, err_len, "out of memory");
        return NULL;
    }
    d->gpu = gpu;
    d->m = m;
    memcpy(d->theta, DF_PRIOR, sizeof d->theta);
    d->out_arg = out_arg;
    if (magma_gguf_open(&d->g, path, df_archs, err, err_len) != 0) {
        free(d);
        return NULL;
    }
    const magma_tensor *E = m->tok_embd, *O = m->output;
    if (read_hp(d, m, err, err_len) || bind_tensors(d, err, err_len)) goto fail;
    if (!E || !O || O->ne[0] != m->hp.n_embd || O->ne[1] != m->hp.n_vocab || !magma_k_matmul_rt_has(O->type)) {
        magma_errf(err, err_len, "drafter: the target's output head is missing or of a type the dense kernels lack");
        goto fail;
    }
    const magma_dflash_hp *h = &d->hp;
    d->vocab = (magma_df_vocab){h->n_vocab, h->n_vocab, 0};
    // read_hp holds the target to qwen4exp, whose tokenizer is Qwen's at this size.
    if (h->n_vocab == DF_QWEN_VOCAB) {
        memcpy(d->sub, df_qwen_sub, sizeof d->sub);
        d->n_sub = DF_SUBSETS;
        if (list_tokens(d, err, err_len) != 0) goto fail;
    }
    const uint64_t n = h->n_embd, F = sizeof(float), D = h->head_dim, B = MAGMA_DF_BLOCK, U = MAGMA_FWD_UBATCH,
                   nq = h->n_head * D, nkv = h->n_head_kv * D, cells = (uint64_t)h->window * nkv * 2;
    d->ubatch = (uint32_t)U;
    int ok = 1;
    d->p = new_buf(d, U * n * F, &ok);
    d->tmp = new_buf(d, DF_SLICE * n * F, &ok);
    d->kv = new_buf(d, DF_SLICE * 2 * nkv * F, &ok);
    d->x = new_buf(d, B * n * F, &ok);
    d->nrm = new_buf(d, B * n * F, &ok);
    d->dd = new_buf(d, B * 4 * (n / h->conv_group) * F, &ok);
    d->c = new_buf(d, B * n * F, &ok);
    d->qkv = new_buf(d, B * (nq + 2 * nkv) * F, &ok);
    d->q = new_buf(d, B * nq * F, &ok);
    d->ao = new_buf(d, B * nq * F, &ok);
    d->o = new_buf(d, B * n * F, &ok);
    d->ff = new_buf(d, B * h->n_ff * F, &ok);
    d->kb = new_buf(d, B * nkv * 2, &ok);
    d->vb = new_buf(d, B * nkv * 2, &ok);
    d->logits = new_buf(d, (B - 1) * h->n_vocab * F, &ok);
    d->sel = new_buf(d, (B - 1) * h->sel_rank * F, &ok);
    for (uint32_t il = 0; il < h->n_layer; il++) {
        d->L[il].kc = new_buf(d, cells, &ok);
        d->L[il].vc = new_buf(d, cells, &ok);
    }
    d->mask_row = ok ? malloc(n * F) : NULL;
    if (!ok || !d->mask_row) {
        magma_errf(err, err_len, "drafter: out of GPU memory for its buffers");
        goto fail;
    }
    if (magma_dequant(E->type, magma_tensor_data(m, E) + (uint64_t)h->mask_token * magma_tensor_row_bytes(E),
                      d->mask_row, n) != 0) {
        magma_errf(err, err_len, "drafter: the target's token table is of type %u, which the host cannot read", E->type);
        goto fail;
    }
    return d;
fail:
    magma_dflash_close(d);
    return NULL;
}

void magma_dflash_close(magma_dflash *d) {
    if (!d) return;
    magma_buf *bufs[] = {d->w,  d->p,  d->tmp, d->kv, d->x,  d->nrm, d->dd,     d->c,   d->qkv, d->list,
                         d->q,  d->ao, d->o,   d->ff, d->kb, d->vb,  d->logits, d->sel, d->dbg};
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++)
        if (bufs[i]) magma_buf_free(bufs[i]);
    free(d->in_list);
    for (uint32_t il = 0; il < DF_MAX_LAYERS; il++) {
        if (d->L[il].kc) magma_buf_free(d->L[il].kc);
        if (d->L[il].vc) magma_buf_free(d->L[il].vc);
    }
    free(d->mask_row);
    magma_draft_text_free(&d->text);
    if (d->held) magma_dflash_hold(d, 0, NULL, 0);
    magma_gguf_close(&d->g);
    free(d);
}

int64_t magma_dflash_hold(magma_dflash *d, int on, char *err, size_t err_len) {
    if (!on == !d->held) return 0;
    const uint8_t *w = d->g.base + d->w_start;
    if (!on) {
        (void)magma_mem_lock(w, d->w_len, 0);
        d->held = 0;
        return 0;
    }
    magma_gguf_advise(w, d->w_len);
    if (magma_mem_lock(w, d->w_len, 1) != 0) {
        magma_errf(err, err_len, "drafter: locking %llu bytes in memory: %s", (unsigned long long)d->w_len,
                   strerror(errno));
        return -1;
    }
    d->held = 1;
    return (int64_t)d->w_len;
}

uint64_t magma_dflash_bytes(const magma_dflash *d) {
    const magma_buf *bufs[] = {d->w,  d->p,  d->tmp, d->kv, d->x,  d->nrm, d->dd,     d->c,  d->qkv,
                               d->q,  d->ao, d->o,   d->ff, d->kb, d->vb,  d->logits, d->sel};
    uint64_t total = d->list ? magma_buf_len(d->list) : 0;
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) total += magma_buf_len(bufs[i]);
    for (uint32_t il = 0; il < d->hp.n_layer; il++) total += magma_buf_len(d->L[il].kc) + magma_buf_len(d->L[il].vc);
    return total;
}

void magma_dflash_reset(magma_dflash *d) {
    d->first = d->n_ctx = d->held_n = 0;
    memset(d->cap, 0, sizeof d->cap);
}

uint32_t magma_dflash_first_layer(const magma_dflash *d) {
    uint32_t il = 0;
    while (il < MAGMA_MAX_LAYERS && d->cap_of[il] < 0) il++;
    return il;
}

void magma_dflash_skip_before(magma_dflash *d, uint32_t from) {
    d->from = from;
}

void magma_dflash_context(const magma_dflash *d, uint32_t *first, uint32_t *n_ctx, uint32_t *held) {
    *first = d->first;
    *n_ctx = d->n_ctx;
    *held = d->held_n;
}

const magma_dflash_hp *magma_dflash_hparams(const magma_dflash *d) {
    return &d->hp;
}

const magma_gguf *magma_dflash_gguf(const magma_dflash *d) {
    return &d->g;
}

// The context moves to a forward at pos: back keeps the positions the ring still holds (from
// n_ctx - window on), ahead leaves a gap.
static void move_to(magma_dflash *d, uint32_t pos) {
    if (pos == d->n_ctx) return;
    if (pos < d->n_ctx) {
        const uint32_t kept = d->n_ctx > d->hp.window ? d->n_ctx - d->hp.window : 0;
        if (d->first < kept) d->first = kept;
        if (d->first > pos) d->first = pos;
    } else
        d->first = pos;
    d->n_ctx = pos;
}

// W's rows [row0, row0 + nrows) times n_tok vectors x into y: the register tile for a step's few
// rows, the matrix kernel for a prompt's.
static int prod(magma_dflash *d, magma_batch *b, const magma_tensor *t, magma_arg w, uint32_t row0, uint32_t nrows,
                uint32_t n_tok, magma_arg x, magma_arg y, char *err, size_t err_len) {
    (void)d;
    w.offset += (uint64_t)row0 * row_bytes(t);
    if (n_tok <= MAGMA_K_RT_MAX_TOK)
        return magma_k_matmul_rt(b, t->type, (uint32_t)t->ne[0], nrows, (uint32_t)t->ne[1], n_tok, 1, w, x, y, err,
                                 err_len);
    return magma_k_matmul(b, t->type, (uint32_t)t->ne[0], nrows, n_tok, w, x, y, err, err_len);
}

// The context rows of positions pos0 to pos0 + n - 1 from p's first n rows: hidden_norm, then each
// layer's keys (normed, rotated) and values into its ring.
static int commit(magma_dflash *d, magma_batch *b, magma_arg p, uint32_t pos0, uint32_t n, char *err,
                  size_t err_len) {
    const magma_dflash_hp *h = &d->hp;
    const uint32_t ne = h->n_embd, D = h->head_dim, nkv = h->n_head_kv * D;
    move_to(d, pos0);
    for (uint32_t s = 0; s < n; s += DF_SLICE) {
        const uint32_t rows = n - s < DF_SLICE ? n - s : DF_SLICE;
        if (magma_k_rms_norm(b, ne, rows, h->eps, (magma_arg){p.buf, p.offset + (uint64_t)s * ne * sizeof(float)},
                             warg(d, d->hidden_norm), at(d->tmp, 0), err, err_len))
            return -1;
        for (uint32_t il = 0; il < h->n_layer; il++) {
            const df_layer *L = &d->L[il];
            if (prod(d, b, L->qkv, warg(d, L->qkv), h->n_head * D, 2 * nkv, rows, at(d->tmp, 0), at(d->kv, 0), err,
                     err_len) ||
                magma_k_df_qkv(b, 0, h->n_head_kv, rows, 2 * nkv, 0, nkv, pos0 + s, h->window, h->eps, h->theta,
                               at(d->kv, 0), warg(d, L->k_norm), warg(d, L->k_norm), at(d->kv, 0), at(L->kc, 0),
                               at(L->vc, 0), err, err_len))
                return -1;
        }
    }
    d->n_ctx = pos0 + n;
    return 0;
}

static int commit_held(magma_dflash *d, magma_batch *b, char *err, size_t err_len) {
    if (!d->held_n) return 0;
    const uint32_t n = d->held_n;
    d->held_n = 0;
    return commit(d, b, at(d->p, 0), d->held_pos, n, err, err_len);
}

void magma_dflash_keep(magma_dflash *d, uint32_t n) {
    if (n < d->held_n) d->held_n = n;
}

int magma_dflash_capture(magma_dflash *d, magma_batch *b, uint32_t il, magma_arg h, uint32_t pos, uint32_t n_tok,
                         int prompt, uint32_t unit, const magma_arg *acc, char *err, size_t err_len) {
    if (il >= MAGMA_MAX_LAYERS || d->cap_of[il] < 0) return 0;
    const uint32_t j = (uint32_t)d->cap_of[il], ne = d->hp.n_embd;
    if (n_tok == 0 || n_tok > d->ubatch || unit >= MAGMA_FWD_GROUP || (unit && !prompt)) {
        magma_errf(err, err_len, "drafter: a capture of %u rows, at most %u, for unit %u of %s", n_tok, d->ubatch,
                   unit, prompt ? "a prompt's group" : "a step");
        return -1;
    }
    // Guard: a unit's rows follow the unit's before, which captured this layer already.
    const uint32_t after = (j + 1) % MAGMA_DF_CAPTURES;
    if (unit && (d->cap[unit - 1].next != after || pos != d->cap[unit - 1].pos + d->cap[unit - 1].n)) {
        magma_errf(err, err_len, "drafter: unit %u's capture %u of rows at %u after unit %u's of rows at %u to %u",
                   unit, j, pos, unit - 1, d->cap[unit - 1].pos, d->cap[unit - 1].pos + d->cap[unit - 1].n);
        return -1;
    }
    df_cap *c = &d->cap[unit];
    if (j == 0) {
        // A unit past the first moves the context as it commits, its rows the ones after the last.
        if (!unit) {
            if (commit_held(d, b, err, err_len)) return -1;
            move_to(d, pos);
        }
        c->pos = pos;
        c->n = n_tok;
        c->skip = prompt && n_tok > 1 && pos + n_tok <= d->from;
    } else if (j != c->next || pos != c->pos || n_tok != c->n) {
        magma_errf(err, err_len, "drafter: capture %u of %u rows at %u after capture %u of %u rows at %u", j, n_tok,
                   pos, c->next - 1, c->n, c->pos);
        return -1;
    }
    c->next = after;
    if (d->dbg && pos + n_tok <= d->dbg_n &&
        magma_k_copy_rows(b, ne, n_tok, h, ne, at(d->dbg, ((uint64_t)j * d->dbg_n + pos) * ne * sizeof(float)), ne,
                          err, err_len))
        return -1;
    const magma_arg p = acc ? *acc : at(d->p, 0);
    for (uint32_t s = 0; !c->skip && s < n_tok; s += DF_SLICE) {
        const uint32_t rows = n_tok - s < DF_SLICE ? n_tok - s : DF_SLICE;
        const uint64_t off = (uint64_t)s * ne * sizeof(float);
        const magma_arg hs = {h.buf, h.offset + off}, ps = {p.buf, p.offset + off};
        if (j == 0 ? prod(d, b, d->fc[j], warg(d, d->fc[j]), 0, ne, rows, hs, ps, err, err_len)
                   : prod(d, b, d->fc[j], warg(d, d->fc[j]), 0, ne, rows, hs, at(d->tmp, 0), err, err_len) ||
                         magma_k_add(b, rows * ne, ps, at(d->tmp, 0), ps, err, err_len))
            return -1;
    }
    if (after) return 0;
    if (c->skip) {
        d->first = d->n_ctx = pos + n_tok;
        return 0;
    }
    if (prompt) return commit(d, b, p, pos, n_tok, err, err_len);
    d->held_pos = pos;
    d->held_n = n_tok;
    return 0;
}

// Whether v holds token t, a token of the vocabulary.
static int vocab_holds(const magma_dflash *d, magma_df_vocab v, uint32_t t) {
    return v.listed ? d->in_list[t] : t < v.lead || t >= v.trail;
}

uint32_t magma_dflash_vocab(const magma_dflash *d, const uint32_t *before, uint32_t n, uint32_t anchor) {
    const uint32_t from = n > MAGMA_DF_VOCAB_WINDOW - 1 ? n - (MAGMA_DF_VOCAB_WINDOW - 1) : 0, V = d->hp.n_vocab;
    uint32_t s = 0;
    for (; s < d->n_sub; s++) {
        uint32_t i = from;
        if ((d->sub[s].listed && !d->use_list) || anchor >= V || !vocab_holds(d, d->sub[s], anchor)) continue;
        while (i < n && before[i] < V && vocab_holds(d, d->sub[s], before[i])) i++;
        if (i == n) break;
    }
    return s;
}

uint32_t magma_dflash_subsets(const magma_dflash *d) {
    return d->n_sub;
}

magma_df_vocab magma_dflash_subset(const magma_dflash *d, uint32_t i) {
    return i < d->n_sub ? d->sub[i] : (magma_df_vocab){d->hp.n_vocab, d->hp.n_vocab, 0};
}

const uint32_t *magma_dflash_listed(const magma_dflash *d, uint32_t *n) {
    *n = d->n_list;
    return d->list ? magma_buf_ptr(d->list) : NULL;
}

void magma_dflash_use_listed(magma_dflash *d, int on) {
    d->use_list = on;
}

int magma_dflash_draft(magma_dflash *d, magma_batch *b, uint32_t anchor, uint32_t pos, magma_df_vocab v, char *err,
                       size_t err_len) {
    const magma_dflash_hp *h = &d->hp;
    const magma_tensor *E = d->m->tok_embd, *O = d->m->output;
    const uint32_t ne = h->n_embd, D = h->head_dim, B = MAGMA_DF_BLOCK, nq = h->n_head * D, nkv = h->n_head_kv * D,
                   taps = 4 * ne / h->conv_group;
    if (anchor >= h->n_vocab) {
        magma_errf(err, err_len, "drafter: anchor %u of a vocabulary of %u", anchor, h->n_vocab);
        return -1;
    }
    if (v.listed ? !d->list : v.lead > v.trail || v.trail > h->n_vocab) {
        if (v.listed) magma_errf(err, err_len, "drafter: a vocabulary of listed tokens, and no list");
        else
            magma_errf(err, err_len, "drafter: a vocabulary of the tokens below %u and from %u, of %u", v.lead,
                       v.trail, h->n_vocab);
        return -1;
    }
    if (commit_held(d, b, err, err_len)) return -1;
    move_to(d, pos);
    float *x = magma_buf_ptr(d->x);
    if (magma_dequant(E->type, magma_tensor_data(d->m, E) + (uint64_t)anchor * magma_tensor_row_bytes(E), x, ne) != 0) {
        magma_errf(err, err_len, "drafter: the target's token table is of type %u", E->type);
        return -1;
    }
    for (uint32_t r = 1; r < B; r++) memcpy(x + (uint64_t)r * ne, d->mask_row, ne * sizeof(float));
    const magma_arg X = at(d->x, 0), N = at(d->nrm, 0), DD = at(d->dd, 0), C = at(d->c, 0), Q = at(d->qkv, 0),
                    O1 = at(d->o, 0);
    for (uint32_t il = 0; il < h->n_layer; il++) {
        const df_layer *L = &d->L[il];
        if (magma_k_rms_norm(b, ne, B, h->eps, X, warg(d, L->attn_norm), N, err, err_len) ||
            prod(d, b, L->attn_conv_proj, warg(d, L->attn_conv_proj), 0, taps, B, N, DD, err, err_len) ||
            magma_k_df_conv(b, ne, B, h->conv_group, 0, N, warg(d, L->attn_conv_base), DD, NULL, C, err, err_len) ||
            prod(d, b, L->qkv, warg(d, L->qkv), 0, nq + 2 * nkv, B, C, Q, err, err_len) ||
            magma_k_df_qkv(b, h->n_head, h->n_head_kv, B, nq + 2 * nkv, nq, nq + nkv, pos, 0, h->eps, h->theta, Q,
                           warg(d, L->q_norm), warg(d, L->k_norm), at(d->q, 0), at(d->kb, 0), at(d->vb, 0), err,
                           err_len) ||
            magma_k_df_attn(b, h->n_head, h->n_head_kv, B, d->first, d->n_ctx, h->window, h->window,
                            1.0f / sqrtf((float)D), at(d->q, 0), at(L->kc, 0), at(L->vc, 0), at(d->kb, 0),
                            at(d->vb, 0), at(d->ao, 0), err, err_len) ||
            prod(d, b, L->attn_out, warg(d, L->attn_out), 0, ne, B, at(d->ao, 0), O1, err, err_len) ||
            magma_k_df_conv(b, ne, B, h->conv_group, 1, O1, warg(d, L->attn_conv_base), DD, &X, X, err, err_len) ||
            magma_k_rms_norm(b, ne, B, h->eps, X, warg(d, L->ffn_norm), N, err, err_len) ||
            prod(d, b, L->ffn_conv_proj, warg(d, L->ffn_conv_proj), 0, taps, B, N, DD, err, err_len) ||
            magma_k_df_conv(b, ne, B, h->conv_group, 0, N, warg(d, L->ffn_conv_base), DD, NULL, C, err, err_len) ||
            magma_k_matmul_rt_swiglu(b, L->gate->type, ne, h->n_ff, B, warg(d, L->gate), warg(d, L->up), C,
                                     at(d->ff, 0), err, err_len) ||
            prod(d, b, L->down, warg(d, L->down), 0, ne, B, at(d->ff, 0), O1, err, err_len) ||
            magma_k_df_conv(b, ne, B, h->conv_group, 1, O1, warg(d, L->ffn_conv_base), DD, &X, X, err, err_len))
            return -1;
    }
    // Rows 1 to 7 only: row 0's head and selector outputs are never read. The head's rows of v's
    // two ranges, each launched as a slice of the whole matrix, or of its listed tokens, so each
    // row's sum is the whole head's bit for bit (magma_k_matmul_rt, magma_k_matmul_rt_rows).
    const magma_arg F1 = at(d->nrm, (uint64_t)ne * sizeof(float));
    const uint32_t lead = v.listed ? 0 : v.lead, tail = v.listed ? 0 : h->n_vocab - v.trail;
    const magma_arg W1 = {d->out_arg.buf, d->out_arg.offset + (uint64_t)(h->n_vocab - tail) * magma_tensor_row_bytes(O)};
    if (magma_k_rms_norm(b, ne, B, h->eps, X, warg(d, d->out_norm), N, err, err_len) ||
        (v.listed && magma_k_matmul_rt_rows(b, O->type, ne, d->n_list, h->n_vocab, B - 1, d->out_arg, at(d->list, 0),
                                            F1, at(d->logits, 0), err, err_len)) ||
        (lead && magma_k_matmul_rt(b, O->type, ne, lead, h->n_vocab, B - 1, 1, d->out_arg, F1, at(d->logits, 0), err,
                                   err_len)) ||
        (tail && magma_k_matmul_rt(b, O->type, ne, tail, h->n_vocab, B - 1, 1, W1, F1,
                                   at(d->logits, (uint64_t)(B - 1) * lead * sizeof(float)), err, err_len)) ||
        prod(d, b, d->sel_proj, warg(d, d->sel_proj), 0, h->sel_rank, B - 1, F1, at(d->sel, 0), err, err_len))
        return -1;
    d->anchor = anchor;
    d->anchor_pos = pos;
    d->vocab = v;
    return 0;
}

static float bf16_at(const uint8_t *base, uint64_t i) {
    uint16_t v;
    memcpy(&v, base + 2 * i, 2);
    const uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// logit(q), q held in [1e-6, 1 - 1e-6] as VerifyBudget's logit holds it.
static double df_logit(double q) {
    q = q < 1e-6 ? 1e-6 : q > 1 - 1e-6 ? 1 - 1e-6 : q;
    return log(q / (1 - q));
}

uint32_t magma_dflash_propose(magma_dflash *d, uint32_t *out, float *est) {
    double share[MAGMA_DF_BLOCK - 1];
    magma_dflash_chain(d, d->anchor, d->vocab, magma_buf_ptr(d->logits), magma_buf_ptr(d->sel),
                       d->text.n && d->text.tok[d->text.n - 1] == d->anchor, d->drawn ? &d->draw : NULL,
                       d->anchor_pos, out, d->top, share);
    double chance = 1.0;
    for (uint32_t p = 0; p + 1 < MAGMA_DF_BLOCK; p++) {
        d->feat[p] = df_logit(share[p]);
        chance /= 1.0 + exp(-(d->theta[0] * d->feat[p] + d->theta[1 + p]));
        if (est) est[p] = (float)chance;
    }
    return MAGMA_DF_BLOCK - 1;
}

// The model t's objective: the labels' negative log-likelihood plus the prior's penalty.
static double df_objective(const magma_dflash *d, const double *t) {
    double f = 0.0;
    for (uint32_t i = 0; i < d->n_label; i++) {
        const df_label *l = &d->label[i];
        const double z = t[0] * l->feature + t[1 + l->p];
        f += (z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))) - (l->taken ? z : 0.0);
    }
    for (uint32_t k = 0; k < MAGMA_DF_BLOCK; k++)
        f += 0.5 * DF_PRIOR_PRECISION[k] * (t[k] - DF_PRIOR[k]) * (t[k] - DF_PRIOR[k]);
    return f;
}

// x with h x = g, by Gaussian elimination with partial pivoting; h and g are overwritten. h is
// the objective's Hessian, positive definite through the prior's precision.
static void df_solve(double h[MAGMA_DF_BLOCK][MAGMA_DF_BLOCK], double *g, double *x) {
    const uint32_t N = MAGMA_DF_BLOCK;
    for (uint32_t c = 0; c < N; c++) {
        uint32_t piv = c;
        for (uint32_t r = c + 1; r < N; r++)
            if (fabs(h[r][c]) > fabs(h[piv][c])) piv = r;
        for (uint32_t k = 0; k < N; k++) {
            const double t = h[c][k];
            h[c][k] = h[piv][k];
            h[piv][k] = t;
        }
        const double t = g[c];
        g[c] = g[piv];
        g[piv] = t;
        for (uint32_t r = c + 1; r < N; r++) {
            const double f = h[r][c] / h[c][c];
            for (uint32_t k = c; k < N; k++) h[r][k] -= f * h[c][k];
            g[r] -= f * g[c];
        }
    }
    for (uint32_t r = N; r-- > 0;) {
        double s = g[r];
        for (uint32_t k = r + 1; k < N; k++) s -= h[r][k] * x[k];
        x[r] = s / h[r][r];
    }
}

// VerifyBudget::fit: damped Newton steps from the model before, each halved until the objective
// does not grow.
static void df_refit(magma_dflash *d) {
    const uint32_t N = MAGMA_DF_BLOCK;
    double *t = d->theta, cur = df_objective(d, t);
    for (uint32_t it = 0; it < DF_REFIT_STEPS; it++) {
        double g[MAGMA_DF_BLOCK] = {0}, h[MAGMA_DF_BLOCK][MAGMA_DF_BLOCK] = {{0}}, step[MAGMA_DF_BLOCK];
        for (uint32_t i = 0; i < d->n_label; i++) {
            const df_label *l = &d->label[i];
            const uint32_t b = 1 + l->p;
            const double x = l->feature, p = 1.0 / (1.0 + exp(-(t[0] * x + t[b])));
            const double r = p - (l->taken ? 1.0 : 0.0), w = p * (1.0 - p);
            g[0] += r * x;
            g[b] += r;
            h[0][0] += w * x * x;
            h[0][b] += w * x;
            h[b][0] += w * x;
            h[b][b] += w;
        }
        for (uint32_t k = 0; k < N; k++) {
            g[k] += DF_PRIOR_PRECISION[k] * (t[k] - DF_PRIOR[k]);
            h[k][k] += DF_PRIOR_PRECISION[k];
        }
        df_solve(h, g, step);
        double next[MAGMA_DF_BLOCK], val = cur, scale = 1.0;
        int moved = 0;
        for (uint32_t halving = 0; halving < 30 && !moved; halving++, scale *= 0.5) {
            for (uint32_t k = 0; k < N; k++) next[k] = t[k] - scale * step[k];
            val = df_objective(d, next);
            moved = val <= cur;
        }
        if (!moved) break;
        double largest = 0.0;
        for (uint32_t k = 0; k < N; k++) largest = fmax(largest, fabs(next[k] - t[k]));
        memcpy(t, next, sizeof next);
        cur = val;
        if (largest < 1e-9) break;
    }
}

int magma_dflash_observe(magma_dflash *d, uint32_t n, uint32_t taken) {
    for (uint32_t p = 0; p < n && p + 1 < MAGMA_DF_BLOCK; p++) {
        d->label[d->label_next] = (df_label){(float)d->feat[p], (uint8_t)p, p < taken};
        d->label_next = (d->label_next + 1) % DF_LABELS;
        if (d->n_label < DF_LABELS) d->n_label++;
    }
    if (++d->cycles % DF_REFIT_CYCLES || !d->n_label) return 0;
    df_refit(d);
    return 1;
}

const double *magma_dflash_model(const magma_dflash *d) {
    return d->theta;
}

const uint32_t *magma_dflash_top(const magma_dflash *d, uint32_t i) {
    return d->top[i];
}

// Row p's top MAGMA_DF_TOP of logits laid out as a draft over vocab's (magma_dflash_chain), by value
// then lower id, into val and id. How many.
static uint32_t row_top(const magma_dflash *d, magma_df_vocab vocab, const float *logits, uint32_t p, float *val,
                        uint32_t *id) {
    if (vocab.listed) {
        // compact places ascend with the ids, so the scan's order is theirs
        const uint32_t *list = magma_buf_ptr(d->list);
        const uint32_t n = magma_top_scan(logits + (uint64_t)p * d->n_list, d->n_list, 0, MAGMA_DF_TOP, 0, val, id);
        for (uint32_t k = 0; k < n; k++) id[k] = list[id[k]];
        return n;
    }
    const uint32_t tail = d->hp.n_vocab - vocab.trail;
    // The two ranges' rows, ids ascending across them.
    const uint32_t n = magma_top_scan(logits + (uint64_t)p * vocab.lead, vocab.lead, 0, MAGMA_DF_TOP, 0, val, id);
    return magma_top_scan(logits + (uint64_t)(MAGMA_DF_BLOCK - 1) * vocab.lead + (uint64_t)p * tail, tail, vocab.trail,
                          MAGMA_DF_TOP, n, val, id);
}

// The codebooks' edges from token prev to each of the n tokens at id under selector row s.
static void edges_of(const magma_dflash *d, uint32_t prev, const float *s, const uint32_t *id, uint32_t n, float *edge) {
    const uint32_t R = d->hp.sel_rank;
    for (uint32_t i = 0; i < n; i++) edge[i] = 0.0f;
    for (uint32_t r = 0; r < R; r++) {
        const float half = bf16_at(d->pred, (uint64_t)prev * R + r) * s[r];
        for (uint32_t i = 0; i < n; i++) edge[i] += half * bf16_at(d->succ, (uint64_t)id[i] * R + r);
    }
}

void magma_dflash_candidates(const magma_dflash *d, magma_df_candidates *c) {
    const float *logits = magma_buf_ptr(d->logits), *sel = magma_buf_ptr(d->sel);
    for (uint32_t p = 0; p + 1 < MAGMA_DF_BLOCK; p++) {
        const float *s = sel + (uint64_t)p * d->hp.sel_rank;
        c->n[p] = row_top(d, d->vocab, logits, p, c->val[p], c->id[p]);
        const uint32_t parents = p ? c->n[p - 1] : 1;
        for (uint32_t j = 0; j < parents; j++)
            edges_of(d, p ? c->id[p - 1][j] : d->anchor, s, c->id[p], c->n[p], c->edge[p][j]);
    }
}

int magma_dflash_text(magma_dflash *d, const uint32_t *before, uint32_t n, uint32_t anchor, char *err, size_t err_len) {
    return magma_draft_text_set(&d->text, d->hp.n_vocab, before, n, anchor, err, err_len);
}

uint32_t magma_dflash_copy(const magma_dflash *d, uint32_t near, uint32_t need, uint32_t most, uint32_t *out) {
    return magma_draft_copy(&d->text, near, need, most, out);
}

void magma_dflash_draw(magma_dflash *d, const magma_df_draw *w) {
    if (d->drawn != (w != NULL)) {
        memcpy(d->theta, DF_PRIOR, sizeof d->theta);
        d->n_label = d->label_next = 0;
    }
    d->drawn = w != NULL;
    if (w) d->draw = *w;
}

uint32_t magma_dflash_pick(const float *score, const uint32_t *id, uint32_t n, const magma_df_draw *w, uint64_t pos,
                           double *share) {
    double v[MAGMA_DF_TOP], best = -INFINITY, z = 0.0;
    uint32_t pick = 0;
    for (uint32_t i = 0; i < n; i++) {
        v[i] = w ? DF_DRAW_SHARP / (double)w->temp * (double)score[i] + magma_noise(w->key, pos, id[i]) : (double)score[i];
        if (v[i] > best) {
            best = v[i];
            pick = i;
        }
    }
    if (share) {
        // The pick's own term is exp(0).
        for (uint32_t i = 0; i < n; i++) z += exp((w ? DF_DRAW_SHARE : 1.0) * (v[i] - best));
        *share = 1.0 / z;
    }
    return pick;
}

void magma_dflash_chain(const magma_dflash *d, uint32_t anchor, magma_df_vocab vocab, const float *logits,
                        const float *sel, int text, const magma_df_draw *w, uint32_t pos, uint32_t *out,
                        uint32_t (*top)[MAGMA_DF_TOP], double *share) {
    const uint32_t R = d->hp.sel_rank, K = MAGMA_DF_TOP, P = MAGMA_DF_BLOCK - 1;
    float val[MAGMA_DF_BLOCK - 1][MAGMA_DF_TOP];
    uint32_t id[MAGMA_DF_BLOCK - 1][MAGMA_DF_TOP], cand[MAGMA_DF_BLOCK - 1];
    // The codebooks are read on the host from the mapped file, whose pages the memory pressure
    // evicts, and each fault waits on a read from the SSD. The rows every edge reads (the
    // anchor's predecessor row, each candidate's successor row) are advised first so their reads
    // overlap; the picks' predecessor rows are left to the edges.
    const uint64_t row_bytes = (uint64_t)R * 2;
    magma_gguf_advise(d->pred + (uint64_t)anchor * row_bytes, row_bytes);
    for (uint32_t p = 0; p < P; p++) {
        cand[p] = row_top(d, vocab, logits, p, val[p], id[p]);
        for (uint32_t i = 0; i < cand[p]; i++) magma_gguf_advise(d->succ + (uint64_t)id[p][i] * row_bytes, row_bytes);
    }
    uint32_t prev = anchor;
    for (uint32_t p = 0; p < P; p++) {
        const float *s = sel + (uint64_t)p * R;
        float score[MAGMA_DF_TOP], edge[MAGMA_DF_TOP];
        const uint32_t n = cand[p];
        edges_of(d, prev, s, id[p], n, edge);
        for (uint32_t i = 0; i < n; i++)
            score[i] = text ? DF_LOGIT * val[p][i] + DF_EDGE * edge[i] : val[p][i] + edge[i];
        if (text) {
            uint32_t votes[MAGMA_DF_TOP][MAGMA_DRAFT_LENGTHS], all[MAGMA_DRAFT_LENGTHS];
            magma_draft_votes(&d->text, out, p, id[p], n, votes, all);
            for (uint32_t i = 0; i < n; i++)
                for (uint32_t g = 0; g < MAGMA_DRAFT_LENGTHS; g++)
                    score[i] += DF_COPY[g] * (float)votes[i][g] / ((float)all[g] + 0.5f);
        }
        prev = out[p] = id[p][magma_dflash_pick(score, id[p], n, w, (uint64_t)pos + 1 + p, share ? &share[p] : NULL)];
        if (top)
            for (uint32_t i = 0; i < K; i++) top[p][i] = i < n ? id[p][i] : UINT32_MAX;
    }
}

int magma_dflash_debug(magma_dflash *d, uint32_t n_pos, char *err, size_t err_len) {
    if (d->dbg) magma_buf_free(d->dbg);
    d->dbg_n = n_pos;
    d->dbg = magma_buf_new(d->gpu, (uint64_t)MAGMA_DF_CAPTURES * n_pos * d->hp.n_embd * sizeof(float));
    if (!d->dbg) {
        magma_errf(err, err_len, "drafter: out of GPU memory for the debug table");
        return -1;
    }
    return 0;
}

const float *magma_dflash_debug_rows(const magma_dflash *d, uint32_t j, uint32_t pos) {
    if (!d->dbg || j >= MAGMA_DF_CAPTURES || pos >= d->dbg_n) return NULL;
    return (const float *)magma_buf_ptr(d->dbg) + ((uint64_t)j * d->dbg_n + pos) * d->hp.n_embd;
}

void magma_dflash_debug_draft(const magma_dflash *d, const float **logits, const float **sel) {
    *logits = magma_buf_ptr(d->logits);
    *sel = magma_buf_ptr(d->sel);
}
