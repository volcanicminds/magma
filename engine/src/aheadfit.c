#define ACCELERATE_NEW_LAPACK
#include "aheadfit.h"

#include <Accelerate/Accelerate.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fileio.h"
#include "fwd.h"
#include "gguf.h"  // magma_errf
#include "quant.h"

// The rows taken into double at a time.
#define ROWS 512

int magma_aheadfit_ridge(const float *x, const float *y, uint32_t n, uint32_t n_in, uint32_t n_out, double *w,
                         char *err, size_t err_len) {
    double *gram = calloc((size_t)n_in * n_in, sizeof *gram), *xd = malloc((size_t)ROWS * n_in * sizeof *xd),
           *yd = malloc((size_t)ROWS * n_out * sizeof *yd);
    int rc = -1;
    if (!gram || !xd || !yd) {
        magma_errf(err, err_len, "out of memory");
        goto done;
    }
    memset(w, 0, (size_t)n_out * n_in * sizeof *w);
    // Row-major rows are columns to the column-major calls: gram = x' x, w' = x' y.
    for (uint32_t r = 0; r < n; r += ROWS) {
        const uint32_t k = n - r < ROWS ? n - r : ROWS;
        vDSP_vspdp(x + (size_t)r * n_in, 1, xd, 1, (size_t)k * n_in);
        vDSP_vspdp(y + (size_t)r * n_out, 1, yd, 1, (size_t)k * n_out);
        cblas_dsyrk(CblasColMajor, CblasUpper, CblasNoTrans, n_in, k, 1, xd, n_in, 1, gram, n_in);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, n_in, n_out, k, 1, xd, n_in, yd, n_out, 1, w, n_in);
    }
    double trace = 0;
    for (uint32_t i = 0; i < n_in; i++) trace += gram[(size_t)i * n_in + i];
    for (uint32_t i = 0; i < n_in; i++) gram[(size_t)i * n_in + i] += MAGMA_AHEADFIT_RIDGE * trace / n_in;
    const __LAPACK_int d = (__LAPACK_int)n_in, k = (__LAPACK_int)n_out;
    __LAPACK_int info = 0;
    dposv_("U", &d, &k, gram, &d, w, &d, &info);
    if (info != 0) {
        magma_errf(err, err_len, "the rows determine no correction (dposv: %d)", (int)info);
        goto done;
    }
    rc = 0;
done:
    free(gram);
    free(xd);
    free(yd);
    return rc;
}

// The k largest of v's n values as a set of their indices.
static void top_set(const float *v, uint32_t n, uint32_t k, uint8_t *in) {
    memset(in, 0, n);
    for (uint32_t j = 0; j < k; j++) {
        uint32_t best = n;
        for (uint32_t i = 0; i < n; i++)
            if (!in[i] && (best == n || v[i] > v[best])) best = i;
        in[best] = 1;
    }
}

// How many of truth's k largest a row the guess's k largest name, summed over n rows of n_out logits;
// sets has room for two sets.
static uint64_t named(const float *guess, const float *truth, uint32_t n, uint32_t n_out, uint32_t k, uint8_t *sets) {
    uint64_t sum = 0;
    for (uint32_t r = 0; r < n; r++) {
        top_set(guess + (size_t)r * n_out, n_out, k, sets);
        top_set(truth + (size_t)r * n_out, n_out, k, sets + n_out);
        for (uint32_t i = 0; i < n_out; i++) sum += sets[i] && sets[n_out + i];
    }
    return sum;
}

// out = x m', n rows of n_out from n rows of n_in and m's n_out rows of n_in.
static void product(const float *x, const float *m, uint32_t n, uint32_t n_in, uint32_t n_out, float *out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, n_out, n_in, 1, x, n_in, m, n_in, 0, out, n_out);
}

static void widen(const _Float16 *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = src[i];
}

int magma_aheadfit_write(const magma_model *m, const _Float16 *rows, uint32_t n_rows, uint32_t n_held, const char *out,
                         magma_aheadfit_score *score, char *err, size_t err_len) {
    const uint32_t d = m->hp.n_embd, ne = m->hp.n_expert, nl = m->hp.n_layer, used = m->hp.n_expert_used;
    if (nl < 2 || used > ne || n_held == 0 || n_held >= n_rows) {
        magma_errf(err, err_len, "%u rows, %u of them held, of a model of %u layers of %u experts: no matrices to fit",
                   n_rows, n_held, nl, ne);
        return -1;
    }
    char part[PATH_MAX];
    FILE *f = magma_part_open(out, m->gguf.fd, -1, part, err, err_len);
    if (!f) return -1;
    const size_t cells = (size_t)ne * d;
    float *x = malloc((size_t)n_rows * d * sizeof *x), *next = malloc((size_t)n_rows * d * sizeof *next),
          *truth = malloc((size_t)n_rows * ne * sizeof *truth), *guess = malloc((size_t)n_rows * ne * sizeof *guess),
          *y = malloc((size_t)n_rows * ne * sizeof *y), *mat = malloc(cells * sizeof *mat);
    double *w = malloc(cells * sizeof *w);
    uint16_t *half = malloc(cells * sizeof *half);
    uint8_t *sets = malloc(2 * (size_t)ne);
    const uint32_t n_fit = n_rows - n_held, version[4] = {MAGMA_AHEAD_FIT_VERSION, nl, ne, d};
    const uint64_t key = magma_model_key(m);
    uint64_t sum_router = 0, sum_fit = 0;
    int rc = -1;
    if (!x || !next || !truth || !guess || !y || !mat || !w || !half || !sets) {
        magma_errf(err, err_len, "out of memory");
        goto done;
    }
    int wrote = fwrite("MAGMAAHD", 1, 8, f) == 8 && fwrite(version, sizeof version, 1, f) == 1 &&
                fwrite(&key, sizeof key, 1, f) == 1;
    widen(rows, next, (size_t)n_rows * d);
    for (uint32_t il = 0; il + 1 < nl && wrote; il++) {
        float *t = x;
        x = next;
        next = t;
        widen(rows + (size_t)(il + 1) * n_rows * d, next, (size_t)n_rows * d);
        const magma_tensor *r = m->layers[il + 1].router;
        if (r->ne[0] != d || r->ne[1] != ne || magma_dequant(r->type, magma_tensor_data(m, r), mat, cells) != 0) {
            magma_errf(err, err_len, "%.*s: not a router of %u x %u this reads", (int)r->name.len, r->name.ptr, d, ne);
            goto done;
        }
        product(next, mat, n_rows, d, ne, truth);
        product(x, mat, n_rows, d, ne, guess);
        for (size_t i = 0; i < (size_t)n_fit * ne; i++) y[i] = truth[i] - guess[i];
        const float *held = x + (size_t)n_fit * d, *held_truth = truth + (size_t)n_fit * ne;
        sum_router += named(guess + (size_t)n_fit * ne, held_truth, n_held, ne, used, sets);
        char why[200];
        if (magma_aheadfit_ridge(x, y, n_fit, d, ne, w, why, sizeof why) != 0) {
            magma_errf(err, err_len, "layer %u: %s", il, why);
            goto done;
        }
        for (size_t i = 0; i < cells; i++) mat[i] = (float)(mat[i] + w[i]);
        if (magma_f32_to_bf16(mat, cells, half, why, sizeof why) < 0) {
            magma_errf(err, err_len, "layer %u: %s", il, why);
            goto done;
        }
        // Scored as the engine applies it, rounded.
        for (size_t i = 0; i < cells; i++) mat[i] = magma_bf16_round(mat[i]);
        product(held, mat, n_held, d, ne, guess);
        sum_fit += named(guess, held_truth, n_held, ne, used, sets);
        wrote = fwrite(half, sizeof *half, cells, f) == cells;
    }
    if (!wrote) {
        magma_errf(err, err_len, "%s: write failed", part);
        goto done;
    }
    const double scored = (double)n_held * (nl - 1);
    *score = (magma_aheadfit_score){.router = sum_router / scored, .fit = sum_fit / scored};
    if (score->fit <= score->router) {
        magma_errf(err, err_len, "the fit names %.2f of the next layer's %u experts, the router alone %.2f: not written",
                   score->fit, used, score->router);
        goto done;
    }
    rc = 0;
done:
    free(x);
    free(next);
    free(truth);
    free(guess);
    free(y);
    free(mat);
    free(w);
    free(half);
    free(sets);
    if (rc != 0) {
        magma_part_drop(f, part);
        return -1;
    }
    return magma_part_keep(f, part, out, err, err_len);
}
