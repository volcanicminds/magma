#include "dfref.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "quant.h"

#define D MAGMA_DF_HEAD
#define B MAGMA_DF_BLOCK
#define CHUNK 64  // a parallel product's rows a task
#define CTX_ROWS 16  // context positions a product at a time

typedef struct {
    float *w;
    uint64_t ne0, ne1;  // the row length; the rows, the dimensions past the first together
} mat;

static void mat_free(mat *m) {
    free(m->w);
    m->w = NULL;
}

// The drafter's tensor name, dequantized whole.
static int load(const magma_gguf *g, const char *name, mat *m, char *err, size_t err_len) {
    m->w = NULL;
    const magma_tensor *t = magma_gguf_tensor(g, name);
    if (!t) {
        magma_errf(err, err_len, "drafter reference: %s is missing", name);
        return -1;
    }
    const uint64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    m->ne0 = t->ne[0];
    m->ne1 = n / t->ne[0];
    m->w = malloc(n * sizeof(float));
    if (!m->w || magma_dequant(t->type, g->base + g->data_start + t->offset, m->w, n) != 0) {
        magma_errf(err, err_len, "drafter reference: %s %s", name, m->w ? "is of a type the host cannot read" : "is too large");
        mat_free(m);
        return -1;
    }
    return 0;
}

static int load_layer(const magma_gguf *g, uint32_t il, const char *what, mat *m, char *err, size_t err_len) {
    char name[64];
    snprintf(name, sizeof name, "blk.%u.%s.weight", il, what);
    return load(g, name, m, err, err_len);
}

// Y[t][i] = W row (row0 + i) . X row t, for t < nx and i < rows; X's rows k long, Y's ldy apart.
static void gemm(const float *W, uint64_t k, uint64_t rows, const double *X, uint32_t nx, double *Y, uint64_t ldy) {
    for (uint64_t i = 0; i < rows; i++) {
        const float *w = W + i * k;
        for (uint32_t t = 0; t < nx; t++) {
            const double *x = X + (uint64_t)t * k;
            double s[4] = {0, 0, 0, 0};
            uint64_t c = 0;
            for (; c + 4 <= k; c += 4)
                for (int u = 0; u < 4; u++) s[u] += (double)w[c + u] * x[c + u];
            for (; c < k; c++) s[0] += (double)w[c] * x[c];
            Y[(uint64_t)t * ldy + i] = (s[0] + s[1]) + (s[2] + s[3]);
        }
    }
}

typedef struct {
    const float *W;
    uint64_t k, rows;
    const double *X;
    uint32_t nx;
    double *Y;
    uint64_t ldy;
} gemm_job;

static void gemm_task(void *ctx, size_t c) {
    const gemm_job *j = ctx;
    const uint64_t r0 = (uint64_t)c * CHUNK, n = j->rows - r0 < CHUNK ? j->rows - r0 : CHUNK;
    gemm(j->W + r0 * j->k, j->k, n, j->X, j->nx, j->Y + r0, j->ldy);
}

// W's rows [row0, row0 + rows) times nx vectors X into Y, [nx][ldy], over the cores.
static void prod(const mat *W, uint64_t row0, uint64_t rows, const double *X, uint32_t nx, double *Y, uint64_t ldy) {
    gemm_job j = {W->w + row0 * W->ne0, W->ne0, rows, X, nx, Y, ldy};
    dispatch_apply_f((rows + CHUNK - 1) / CHUNK, DISPATCH_APPLY_AUTO, &j, gemm_task);
}

static void rms(const double *x, uint64_t n, const float *w, double eps, double *y) {
    double ss = 0;
    for (uint64_t i = 0; i < n; i++) ss += x[i] * x[i];
    const double inv = 1.0 / sqrt(ss / (double)n + eps);
    for (uint64_t i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

// A head of D values at position pos: RMS times norm, then NeoX RoPE over pairs (i, i + D/2), the
// angle pos * theta^(-i / (D/2)) formed in f32 as the GPU's (and Splash's tables) form it.
static void head_prep(double *v, const float *norm, double eps, float theta, uint32_t pos) {
    rms(v, D, norm, eps, v);
    for (uint32_t i = 0; i < D / 2; i++) {
        const float ang = (float)pos * powf(theta, -(float)i / (float)(D / 2));
        const double c = cos((double)ang), s = sin((double)ang), a = v[i], b = v[i + D / 2];
        v[i] = a * c - b * s;
        v[i + D / 2] = b * c + a * s;
    }
}

static double half_round(double v) {
    return (double)(_Float16)v;
}

// The convolution's stage over the block's rows of n channels: x times the stage's two taps, the
// base's [stage][tap][channel] plus the row's projected delta of the channel's group
// ([stage][tap][group] in dd's row), the tap 1 term from the row before; plus res when set. y may be
// res, not x.
static void conv(const double *x, const float *base, const double *dd, uint32_t stage, uint64_t n, uint32_t group,
                 const double *res, double *y) {
    const uint64_t G = n / group;
    for (uint32_t r = 0; r < B; r++) {
        const double *dr = dd + (uint64_t)r * 4 * G;
        for (uint64_t c = 0; c < n; c++) {
            const uint64_t g = c / group;
            double v = x[(uint64_t)r * n + c] * ((double)base[(2 * stage) * n + c] + dr[(2 * stage) * G + g]);
            if (r > 0) v += x[(uint64_t)(r - 1) * n + c] * ((double)base[(2 * stage + 1) * n + c] + dr[(2 * stage + 1) * G + g]);
            if (res) v += res[(uint64_t)r * n + c];
            y[(uint64_t)r * n + c] = v;
        }
    }
}

typedef struct {
    const magma_model *m;
    const double *f;  // rows 1 to B - 1 of the final norm
    uint64_t n, V;
    double *y;  // [B - 1][V]
    int failed;
} head_job;

#define HEAD_ROWS 256

static void head_task(void *ctx, size_t c) {
    head_job *j = ctx;
    const magma_tensor *O = j->m->output;
    const uint64_t r0 = (uint64_t)c * HEAD_ROWS, rows = j->V - r0 < HEAD_ROWS ? j->V - r0 : HEAD_ROWS;
    float *w = malloc(rows * j->n * sizeof(float));
    if (!w || magma_dequant(O->type, magma_tensor_data(j->m, O) + r0 * magma_tensor_row_bytes(O), w, rows * j->n) != 0) {
        j->failed = 1;
        free(w);
        return;
    }
    gemm(w, j->n, rows, j->f, B - 1, j->y + r0, j->V);
    free(w);
}

int magma_dfref_draft(const magma_dflash *d, const magma_model *m, uint32_t first, uint32_t n_ctx, uint32_t anchor,
                      int plant, float *logits, float *sel, char *err, size_t err_len) {
    const magma_dflash_hp *h = magma_dflash_hparams(d);
    const magma_gguf *g = magma_dflash_gguf(d);
    const uint64_t n = h->n_embd, nq = (uint64_t)h->n_head * D, nkv = (uint64_t)h->n_head_kv * D,
                   taps = 4 * n / h->conv_group, F = h->n_ff, V = h->n_vocab, R = h->sel_rank;
    const uint32_t lo = n_ctx + 1 > h->window && n_ctx + 1 - h->window > first ? n_ctx + 1 - h->window : first,
                   n_c = n_ctx - lo;
    if (first > n_ctx || anchor >= V || h->n_layer > 8) {
        magma_errf(err, err_len, "drafter reference: context [%u, %u), anchor %u", first, n_ctx, anchor);
        return -1;
    }
    for (uint32_t t = lo; t < n_ctx; t++)
        for (uint32_t j = 0; j < MAGMA_DF_CAPTURES; j++)
            if (!magma_dflash_debug_rows(d, j, t)) {
                magma_errf(err, err_len, "drafter reference: the debug table lacks position %u", t);
                return -1;
            }
    int rc = -1;
    mat fc[MAGMA_DF_CAPTURES] = {{0}}, hn = {0}, qkv[8] = {{0}}, kn[8] = {{0}};
    mat an = {0}, cb = {0}, cp = {0}, qn = {0}, wo = {0}, fn = {0}, fb = {0}, fp = {0}, wg = {0}, wu = {0}, wd = {0},
        on = {0}, sp = {0};
    float *mask = malloc(n * sizeof(float)), *anc = malloc(n * sizeof(float));
    // The context's keys and values, [layer][position - lo][kv head][D], rounded to f16 as cached.
    double *kc = malloc((size_t)h->n_layer * (n_c ? n_c : 1) * nkv * sizeof(double)),
           *vc = malloc((size_t)h->n_layer * (n_c ? n_c : 1) * nkv * sizeof(double)),
           *hx = malloc(CTX_ROWS * n * sizeof(double)), *p = malloc(CTX_ROWS * n * sizeof(double)),
           *tmp = malloc(CTX_ROWS * n * sizeof(double)), *kv = malloc(CTX_ROWS * 2 * nkv * sizeof(double)),
           *x = malloc(B * n * sizeof(double)), *nr = malloc(B * n * sizeof(double)),
           *dd = malloc(B * taps * sizeof(double)), *c = malloc(B * n * sizeof(double)),
           *qkvo = malloc(B * (nq + 2 * nkv) * sizeof(double)), *kb = malloc(B * nkv * sizeof(double)),
           *vb = malloc(B * nkv * sizeof(double)), *ao = malloc(B * nq * sizeof(double)),
           *o = malloc(B * n * sizeof(double)), *gu = malloc(2 * B * F * sizeof(double)),
           *sc = malloc(((size_t)h->window + B) * sizeof(double)), *y = malloc((B - 1) * V * sizeof(double)),
           *ys = malloc((B - 1) * R * sizeof(double));
    if (!mask || !anc || !kc || !vc || !hx || !p || !tmp || !kv || !x || !nr || !dd || !c || !qkvo || !kb || !vb ||
        !ao || !o || !gu || !sc || !y || !ys) {
        magma_errf(err, err_len, "drafter reference: out of memory");
        goto out;
    }
    char name[64];
    for (uint32_t j = 0; j < MAGMA_DF_CAPTURES; j++) {
        snprintf(name, sizeof name, "fc.%u.weight", j);
        if (load(g, name, &fc[j], err, err_len)) goto out;
    }
    if (load(g, "hidden_norm.weight", &hn, err, err_len)) goto out;
    for (uint32_t il = 0; il < h->n_layer; il++)
        if (load_layer(g, il, "attn_qkv", &qkv[il], err, err_len) ||
            load_layer(g, il, "attn_k_norm", &kn[il], err, err_len))
            goto out;
    // The context rows: p = sum of fc_j over the captures, hidden_norm, then each layer's keys
    // (normed, rotated) and values.
    for (uint32_t t0 = lo; t0 < n_ctx; t0 += CTX_ROWS) {
        const uint32_t rows = n_ctx - t0 < CTX_ROWS ? n_ctx - t0 : CTX_ROWS;
        for (uint32_t j = 0; j < MAGMA_DF_CAPTURES; j++) {
            for (uint32_t t = 0; t < rows; t++) {
                const float *src = magma_dflash_debug_rows(d, j, t0 + t);
                for (uint64_t i = 0; i < n; i++) hx[t * n + i] = src[i];
            }
            prod(&fc[j], 0, n, hx, rows, j ? tmp : p, n);
            if (j)
                for (uint64_t i = 0; i < rows * n; i++) p[i] += tmp[i];
        }
        for (uint32_t t = 0; t < rows; t++) rms(p + t * n, n, hn.w, h->eps, p + t * n);
        for (uint32_t il = 0; il < h->n_layer; il++) {
            prod(&qkv[il], nq, 2 * nkv, p, rows, kv, 2 * nkv);
            for (uint32_t t = 0; t < rows; t++) {
                const uint64_t at = ((uint64_t)il * n_c + (t0 - lo + t)) * nkv;
                for (uint32_t kh = 0; kh < h->n_head_kv; kh++) {
                    double *k = kv + t * 2 * nkv + kh * D;
                    head_prep(k, kn[il].w, h->eps, h->theta, t0 + t);
                    for (uint32_t i = 0; i < D; i++) {
                        kc[at + kh * D + i] = half_round(k[i]);
                        vc[at + kh * D + i] = half_round(kv[t * 2 * nkv + nkv + kh * D + i]);
                    }
                }
            }
        }
    }
    for (uint32_t j = 0; j < MAGMA_DF_CAPTURES; j++) mat_free(&fc[j]);
    for (uint32_t il = 0; il < h->n_layer; il++) mat_free(&qkv[il]);
    // The block: the anchor's embedding, then the mask token's, at positions n_ctx onward.
    const magma_tensor *E = m->tok_embd;
    if (magma_dequant(E->type, magma_tensor_data(m, E) + (uint64_t)anchor * magma_tensor_row_bytes(E), anc, n) ||
        magma_dequant(E->type, magma_tensor_data(m, E) + (uint64_t)h->mask_token * magma_tensor_row_bytes(E), mask, n)) {
        magma_errf(err, err_len, "drafter reference: the target's token table is of type %u", E->type);
        goto out;
    }
    for (uint64_t i = 0; i < n; i++) x[i] = anc[i];
    for (uint32_t r = 1; r < B; r++)
        for (uint64_t i = 0; i < n; i++) x[r * n + i] = mask[i];
    const uint32_t group = h->n_head / h->n_head_kv;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        if (load_layer(g, il, "attn_norm", &an, err, err_len) || load_layer(g, il, "attn_conv_base", &cb, err, err_len) ||
            load_layer(g, il, "attn_conv_proj", &cp, err, err_len) || load_layer(g, il, "attn_qkv", &qkv[il], err, err_len) ||
            load_layer(g, il, "attn_q_norm", &qn, err, err_len) || load_layer(g, il, "attn_output", &wo, err, err_len) ||
            load_layer(g, il, "ffn_norm", &fn, err, err_len) || load_layer(g, il, "ffn_conv_base", &fb, err, err_len) ||
            load_layer(g, il, "ffn_conv_proj", &fp, err, err_len) || load_layer(g, il, "ffn_gate", &wg, err, err_len) ||
            load_layer(g, il, "ffn_up", &wu, err, err_len) || load_layer(g, il, "ffn_down", &wd, err, err_len))
            goto out;
        for (uint32_t r = 0; r < B; r++) rms(x + r * n, n, an.w, h->eps, nr + r * n);
        prod(&cp, 0, taps, nr, B, dd, taps);
        conv(nr, cb.w, dd, 0, n, h->conv_group, NULL, c);
        prod(&qkv[il], 0, nq + 2 * nkv, c, B, qkvo, nq + 2 * nkv);
        for (uint32_t r = 0; r < B; r++) {
            double *row = qkvo + r * (nq + 2 * nkv);
            for (uint32_t hh = 0; hh < h->n_head; hh++) head_prep(row + hh * D, qn.w, h->eps, h->theta, n_ctx + r);
            for (uint32_t kh = 0; kh < h->n_head_kv; kh++) {
                head_prep(row + nq + kh * D, kn[il].w, h->eps, h->theta, n_ctx + r);
                for (uint32_t i = 0; i < D; i++) {
                    kb[r * nkv + kh * D + i] = half_round(row[nq + kh * D + i]);
                    vb[r * nkv + kh * D + i] = half_round(row[nq + nkv + kh * D + i]);
                }
            }
        }
        // Row r at position n_ctx + r sees the context from max(first, n_ctx + r + 1 - window) and
        // the block's rows 0 to r.
        for (uint32_t r = 0; r < B; r++) {
            const uint32_t lr = n_ctx + r + 1 > h->window && n_ctx + r + 1 - h->window > first ? n_ctx + r + 1 - h->window
                                                                                               : first;
            for (uint32_t hh = 0; hh < h->n_head; hh++) {
                const uint32_t kh = plant ? hh % h->n_head_kv : hh / group;
                const double *q = qkvo + r * (nq + 2 * nkv) + hh * D;
                uint32_t nk = 0;
                double mx = -INFINITY;
                for (uint32_t t = lr; t < n_ctx; t++, nk++) {
                    const double *k = kc + ((uint64_t)il * n_c + (t - lo)) * nkv + kh * D;
                    double s = 0;
                    for (uint32_t i = 0; i < D; i++) s += q[i] * k[i];
                    sc[nk] = s / sqrt((double)D);
                    if (sc[nk] > mx) mx = sc[nk];
                }
                for (uint32_t b = 0; b <= r; b++, nk++) {
                    const double *k = kb + b * nkv + kh * D;
                    double s = 0;
                    for (uint32_t i = 0; i < D; i++) s += q[i] * k[i];
                    sc[nk] = s / sqrt((double)D);
                    if (sc[nk] > mx) mx = sc[nk];
                }
                double sum = 0;
                for (uint32_t i = 0; i < nk; i++) sum += (sc[i] = exp(sc[i] - mx));
                double *out = ao + r * nq + hh * D;
                for (uint32_t i = 0; i < D; i++) out[i] = 0;
                uint32_t i = 0;
                for (uint32_t t = lr; t < n_ctx; t++, i++) {
                    const double *v = vc + ((uint64_t)il * n_c + (t - lo)) * nkv + kh * D;
                    for (uint32_t e = 0; e < D; e++) out[e] += sc[i] / sum * v[e];
                }
                for (uint32_t b = 0; b <= r; b++, i++) {
                    const double *v = vb + b * nkv + kh * D;
                    for (uint32_t e = 0; e < D; e++) out[e] += sc[i] / sum * v[e];
                }
            }
        }
        prod(&wo, 0, n, ao, B, o, n);
        conv(o, cb.w, dd, 1, n, h->conv_group, x, x);
        for (uint32_t r = 0; r < B; r++) rms(x + r * n, n, fn.w, h->eps, nr + r * n);
        prod(&fp, 0, taps, nr, B, dd, taps);
        conv(nr, fb.w, dd, 0, n, h->conv_group, NULL, c);
        prod(&wg, 0, F, c, B, gu, F);
        prod(&wu, 0, F, c, B, gu + B * F, F);
        for (uint64_t i = 0; i < B * F; i++) gu[i] = gu[i] / (1.0 + exp(-gu[i])) * gu[B * F + i];
        prod(&wd, 0, n, gu, B, o, n);
        conv(o, fb.w, dd, 1, n, h->conv_group, x, x);
        mat *done[] = {&an, &cb, &cp, &qkv[il], &qn, &wo, &fn, &fb, &fp, &wg, &wu, &wd};
        for (size_t i = 0; i < sizeof done / sizeof *done; i++) mat_free(done[i]);
    }
    if (load(g, "output_norm.weight", &on, err, err_len) || load(g, "selector.proj.weight", &sp, err, err_len)) goto out;
    for (uint32_t r = 1; r < B; r++) rms(x + r * n, n, on.w, h->eps, nr + (r - 1) * n);
    head_job J = {m, nr, n, V, y, 0};
    dispatch_apply_f((V + HEAD_ROWS - 1) / HEAD_ROWS, DISPATCH_APPLY_AUTO, &J, head_task);
    if (J.failed) {
        magma_errf(err, err_len, "drafter reference: the target's output head is of a type the host cannot read");
        goto out;
    }
    prod(&sp, 0, R, nr, B - 1, ys, R);
    for (uint64_t i = 0; i < (B - 1) * V; i++) logits[i] = (float)y[i];
    for (uint64_t i = 0; i < (B - 1) * R; i++) sel[i] = (float)ys[i];
    rc = 0;
out:
    for (uint32_t j = 0; j < MAGMA_DF_CAPTURES; j++) mat_free(&fc[j]);
    for (uint32_t il = 0; il < 8; il++) {
        mat_free(&qkv[il]);
        mat_free(&kn[il]);
    }
    mat *all[] = {&hn, &an, &cb, &cp, &qn, &wo, &fn, &fb, &fp, &wg, &wu, &wd, &on, &sp};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) mat_free(all[i]);
    double *bufs[] = {kc, vc, hx, p, tmp, kv, x, nr, dd, c, qkvo, kb, vb, ao, o, gu, sc, y, ys};
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i]);
    free(mask);
    free(anc);
    return rc;
}
