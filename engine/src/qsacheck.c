#include "qsacheck.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "ref.h"

#define FULL_EVERY 1024  // positions between sweeps of every pool
// A pooled key is rounded to f16 on both sides from values that differ by float rounding, so an
// element on a rounding boundary may land one f16 step apart: at most 2^-10 of the largest value.
#define POOL_TOL 2e-3
// A pool score sums f16 x f16 products, exact in f32, in f32 on the GPU and in double here: the
// difference stays under 128 * 2^-24 of the sum of the products' magnitudes for 128 values a head.
#define SCORE_TOL 1e-5

struct magma_qsa_check {
    const magma_model *m;
    uint32_t n, nh, pool, n_top, first_sparse, n_ctx;
    uint32_t next;  // the position after the last one checked
    int dense;
    const float *knorm[MAGMA_MAX_LAYERS];
    float *raw, *out, *q, *pooled, *score, *sorted;
    uint8_t *vis_gpu, *vis_cpu;
    // Each attention layer's pooled keys as first checked ([pools][n]), and the pools held there: the
    // forward drops the raw keys of the older pools, whose pooled keys must then stay as they were.
    _Float16 *kept[MAGMA_MAX_LAYERS];
    uint8_t *seen;
    // Counts and worst errors; failed after a step returned -1.
    int failed;
    uint64_t pools, unheld, sparse, near_ties, boundary_ties;
    double pool_err, score_err;
    uint32_t pool_err_pos, score_err_pos;
};

void magma_qsa_check_free(magma_qsa_check *c) {
    if (!c) return;
    free(c->raw);
    free(c->out);
    free(c->q);
    free(c->pooled);
    free(c->score);
    free(c->sorted);
    free(c->vis_gpu);
    free(c->vis_cpu);
    for (uint32_t il = 0; il < MAGMA_MAX_LAYERS; il++) free(c->kept[il]);
    free(c->seen);
    free(c);
}

magma_qsa_check *magma_qsa_check_new(const magma_model *m, uint32_t n_ctx, int dense, char *err, size_t err_len) {
    const magma_hparams *hp = &m->hp;
    if (hp->arch != MAGMA_ARCH_QWEN4EXP) {
        magma_errf(err, err_len, "the sparse attention check needs a qwen4exp model");
        return NULL;
    }
    magma_qsa_check *c = calloc(1, sizeof *c);
    if (!c) {
        magma_errf(err, err_len, "out of memory");
        return NULL;
    }
    c->m = m;
    c->n = hp->idx_head_dim;
    c->nh = hp->idx_n_head;
    c->pool = hp->idx_pool;
    c->n_top = hp->idx_top_k / hp->idx_pool;
    c->first_sparse = (c->n_top + 1) * c->pool - 1;
    c->n_ctx = n_ctx;
    c->dense = dense;
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        const magma_tensor *t = m->layers[il].idx_k_norm;
        if (m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        if (!t || t->type != MAGMA_T_F32 || t->ne[0] != c->n) {
            magma_errf(err, err_len, "layer %u: the indexer's key norm is not %u f32 values", il, c->n);
            magma_qsa_check_free(c);
            return NULL;
        }
        c->knorm[il] = (const float *)magma_tensor_data(m, t);
    }
    const size_t n_pool = n_ctx / c->pool + 1;
    int kept = (c->seen = calloc(n_pool, 1)) != NULL;
    for (uint32_t il = 0; kept && il < hp->n_layer; il++)
        if (c->knorm[il]) kept = (c->kept[il] = malloc(n_pool * c->n * sizeof(_Float16))) != NULL;
    if (!kept || !(c->raw = malloc((size_t)c->pool * c->n * sizeof(float))) || !(c->out = malloc(c->n * sizeof(float))) ||
        !(c->q = malloc((size_t)c->nh * c->n * sizeof(float))) ||
        !(c->pooled = malloc(n_pool * c->n * sizeof(float))) || !(c->score = malloc(n_pool * sizeof(float))) ||
        !(c->sorted = malloc(n_pool * sizeof(float))) ||
        !(c->vis_gpu = malloc(n_ctx)) || !(c->vis_cpu = malloc(n_ctx))) {
        magma_errf(err, err_len, "out of memory");
        magma_qsa_check_free(c);
        return NULL;
    }
    return c;
}

// Pool p of layer il recomputed from the GPU's raw keys against the GPU's pooled key.
static int check_pool(magma_qsa_check *c, uint32_t il, const magma_fwd_qsa *s, uint32_t p, uint32_t pos, char *err,
                      size_t err_len) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t n = c->n, first = p * c->pool;
    const _Float16 *rows = s->raw + (size_t)(first % s->raw_rows) * n;  // a pool never wraps
    for (size_t i = 0; i < (size_t)c->pool * n; i++) c->raw[i] = (float)rows[i];
    magma_ref_qsa_pool(c->raw, c->pool, n, c->knorm[il], hp->rms_eps, hp->rope_dims, hp->rope_freq_base, first, 1,
                     c->out);
    double top = 0, worst = 0;
    uint32_t at = 0;
    for (uint32_t i = 0; i < n; i++) {
        double d = fabs((double)c->out[i] - (double)s->pooled[(size_t)p * n + i]);
        if (isnan(d)) d = INFINITY;  // a NaN passes every comparison below
        if (fabs(c->out[i]) > top) top = fabs(c->out[i]);
        if (d > worst) {
            worst = d;
            at = i;
        }
    }
    const double rel = top > 0 ? worst / top : worst;
    if (rel > c->pool_err) {
        c->pool_err = rel;
        c->pool_err_pos = pos;
    }
    c->pools++;
    if (rel > POOL_TOL) {
        magma_errf(err, err_len, "layer %u, pool %u at position %u: value %u is %g on the GPU, %g here (%.3g of the largest)",
                 il, p, pos, at, (double)s->pooled[(size_t)p * n + at], (double)c->out[at], rel);
        return -1;
    }
    memcpy(c->kept[il] + (size_t)p * n, s->pooled + (size_t)p * n, n * sizeof(_Float16));
    return 0;
}

// Every whole pool of layer il: recomputed while the forward holds its raw keys (check_pool), else
// its pooled key as an earlier step checked it, or, after a gap, taken as it is and counted.
static int check_pools(magma_qsa_check *c, uint32_t il, const magma_fwd_qsa *s, uint32_t n_pool, uint32_t pos, char *err,
                       size_t err_len) {
    const uint32_t held = (pos + 1 - s->n_raw + c->pool - 1) / c->pool;  // the first pool wholly held
    for (uint32_t p = 0; p < n_pool; p++) {
        const _Float16 *now = s->pooled + (size_t)p * c->n;
        _Float16 *kept = c->kept[il] + (size_t)p * c->n;
        if (p >= held) {
            if (check_pool(c, il, s, p, pos, err, err_len) != 0) return -1;
        } else if (!c->seen[p]) {
            memcpy(kept, now, c->n * sizeof *kept);
            c->unheld++;
        } else if (memcmp(kept, now, c->n * sizeof *kept) != 0) {
            magma_errf(err, err_len, "layer %u, pool %u changed by position %u, after its check", il, p, pos);
            return -1;
        }
    }
    return 0;
}

// The sparse token's scores from the GPU's query and pooled keys, and its list from the GPU's scores.
static int check_sparse(magma_qsa_check *c, uint32_t il, const magma_fwd_qsa *s, uint32_t pos, char *err,
                        size_t err_len) {
    const uint32_t n = c->n, nh = c->nh, n_pool = (pos + 1) / c->pool;
    for (size_t i = 0; i < (size_t)nh * n; i++) c->q[i] = (float)(_Float16)s->q[i];  // qsa_score stages f16
    for (size_t i = 0; i < (size_t)n_pool * n; i++) c->pooled[i] = (float)s->pooled[i];
    magma_ref_qsa_scores(c->q, nh, n, c->pooled, n_pool, c->score);
    const double scale = 1.0 / sqrt((double)n);
    double bound_max = 0;
    for (uint32_t p = 0; p < n_pool; p++) {
        double b = 0;
        for (uint32_t h = 0; h < nh; h++)
            for (uint32_t i = 0; i < n; i++) b += fabs((double)c->q[h * n + i] * c->pooled[(size_t)p * n + i]);
        b *= scale;
        if (b > bound_max) bound_max = b;
        double d = fabs((double)s->score[p] - (double)c->score[p]);
        if (isnan(d)) d = INFINITY;  // as in check_pool
        const double rel = b > 0 ? d / b : d;
        if (rel > c->score_err) {
            c->score_err = rel;
            c->score_err_pos = pos;
        }
        if (rel > SCORE_TOL) {
            magma_errf(err, err_len, "layer %u, position %u: pool %u scores %.9g on the GPU, %.9g here", il, pos, p,
                     (double)s->score[p], (double)c->score[p]);
            return -1;
        }
    }
    // The selection from the GPU's own scores must be the GPU's list: its cells in order, then -1.
    magma_ref_qsa_select(s->score, c->n_top, c->pool, pos, c->sorted, c->vis_gpu);
    if (c->sorted[c->n_top - 1] == c->sorted[c->n_top]) c->boundary_ties++;
    uint32_t cell = 0;
    for (uint32_t j = 0; j < s->n_list; j++) {
        while (cell <= pos && !c->vis_gpu[cell]) cell++;
        const int32_t want = cell <= pos ? (int32_t)cell++ : -1;
        if (s->list[j] != want) {
            magma_errf(err, err_len, "layer %u, position %u: entry %u of the GPU's list is %d, the selection's %d", il,
                     pos, j, s->list[j], want);
            return -1;
        }
    }
    while (cell <= pos && !c->vis_gpu[cell]) cell++;
    if (cell <= pos) {
        magma_errf(err, err_len, "layer %u, position %u: the GPU's list of %u cells ends before cell %u, which the "
                 "selection keeps", il, pos, s->n_list, cell);
        return -1;
    }
    // The selection from this side's scores may differ only at pools as close to the threshold as
    // the scores' tolerance.
    const float thr = magma_ref_qsa_select(c->score, c->n_top, c->pool, pos, c->sorted, c->vis_cpu);
    const double near = 2 * SCORE_TOL * bound_max;
    for (uint32_t p = 0; p < n_pool; p++) {
        if (c->vis_cpu[(size_t)p * c->pool] == c->vis_gpu[(size_t)p * c->pool]) continue;
        if (fabs((double)c->score[p] - thr) > near) {
            magma_errf(err, err_len, "layer %u, position %u: pool %u (score %.9g, threshold %.9g) is %s only on the GPU",
                     il, pos, p, (double)c->score[p], (double)thr, c->vis_gpu[(size_t)p * c->pool] ? "kept" : "dropped");
            return -1;
        }
        c->near_ties++;
    }
    return 0;
}

static int check_step(magma_qsa_check *c, const magma_fwd *f, uint32_t pos, char *err, size_t err_len);

int magma_qsa_check_step(magma_qsa_check *c, const magma_fwd *f, uint32_t pos, char *err, size_t err_len) {
    if (c->failed) {
        magma_errf(err, err_len, "the check failed earlier");
        return -1;
    }
    if (check_step(c, f, pos, err, err_len) == 0) return 0;
    c->failed = 1;
    return -1;
}

static int check_step(magma_qsa_check *c, const magma_fwd *f, uint32_t pos, char *err, size_t err_len) {
    const magma_hparams *hp = &c->m->hp;
    const uint32_t n_pool = (pos + 1) / c->pool;
    const int sparse = !c->dense && n_pool > c->n_top;
    // A position after a gap (a batched prompt, unchecked) sweeps too: the gap's pools were built
    // without a check.
    const int sweep = pos != c->next || pos == c->first_sparse ||
                      (pos > c->first_sparse && (pos - c->first_sparse) % FULL_EVERY == 0);
    if (pos != c->next) memset(c->seen, 0, c->n_ctx / c->pool + 1);  // the pools kept may be another sequence's
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        if (c->m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        magma_fwd_qsa s;
        if (magma_fwd_qsa_state(f, il, &s) != 0 || magma_fwd_position(f) != pos + 1) {
            magma_errf(err, err_len, "layer %u: no indexer state at position %u", il, pos);
            return -1;
        }
        if (sweep) {
            if (check_pools(c, il, &s, n_pool, pos, err, err_len) != 0) return -1;
        } else if ((pos + 1) % c->pool == 0 && check_pool(c, il, &s, n_pool - 1, pos, err, err_len) != 0) {
            return -1;
        }
        if (sparse != (s.pos == pos)) {
            magma_errf(err, err_len, "layer %u: position %u encoded %s, expected %s", il, pos,
                     s.pos == pos ? "sparse" : "dense", sparse ? "sparse" : "dense");
            return -1;
        }
        if (sparse && check_sparse(c, il, &s, pos, err, err_len) != 0) return -1;
    }
    if (sweep) memset(c->seen, 1, n_pool);
    else if ((pos + 1) % c->pool == 0) c->seen[n_pool - 1] = 1;
    c->sparse += sparse;
    c->next = pos + 1;
    return 0;
}

void magma_qsa_check_report(const magma_qsa_check *c, FILE *out) {
    if (c->failed) {
        fprintf(out, "sparse attention check: FAILED (the first failure above) after %llu pooled keys and %llu sparse "
                     "positions\n",
                (unsigned long long)c->pools, (unsigned long long)c->sparse);
        return;
    }
    fprintf(out,
            "sparse attention check: %llu pooled keys, worst %.3g of the largest value (position %u, tolerance %g), "
            "%llu more whose raw keys were gone at their first sweep; "
            "%llu sparse positions, worst score error %.3g of the products' magnitude (position %u, tolerance %g), "
            "masks equal to the selection; %llu pools kept differently from this side's scores, all near ties; "
            "%llu layer positions with a tie across the threshold\n",
            (unsigned long long)c->pools, c->pool_err, c->pool_err_pos, POOL_TOL, (unsigned long long)c->unheld,
            (unsigned long long)c->sparse, c->score_err, c->score_err_pos, SCORE_TOL, (unsigned long long)c->near_ties,
            (unsigned long long)c->boundary_ties);
}
