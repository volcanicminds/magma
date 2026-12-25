#include "headscreen.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "kargs.h"
#include "kernels.h"
#include "quant.h"

#define H MAGMA_HS_DIM
#define MAX_TOK 8
#define THREADS 256       // a threadgroup's (headscreen.metal)
#define LIST_INPUTS 4     // the list has room for every row of this many of a launch's inputs
#define EXACT_GROUPS 512  // the threadgroups the listed rows are shared among
#define PART 1024         // rows a CPU thread takes at a time

struct magma_headscreen {
    uint32_t n_vocab;
    uint64_t row_bytes;
    const uint8_t *rows;  // the file's
    magma_arg head;
    // codes: n_vocab rows of H bits, then their scale and err, the mean row and the signs.
    // work: a launch's inputs, chunks' best rows, seeds, floors, count and list.
    magma_buf *codes, *work;
    uint64_t scale, err, mean, signs;
    uint64_t chunk, seed, bound, count, list;
};

static uint32_t chunks(uint32_t n_vocab) { return (n_vocab + MAGMA_HS_CHUNK - 1) / MAGMA_HS_CHUNK; }

static uint32_t list_rows(uint32_t n_vocab) { return LIST_INPUTS * n_vocab; }

int magma_headscreen_has(const magma_model *m) {
    const magma_tensor *O = m->output;
    return O && O->type == MAGMA_T_Q8_0 && O->ne[0] == H && O->ne[1] == m->hp.n_vocab &&
           m->hp.n_vocab >= MAGMA_HEADSCREEN_MAX_TOP * MAGMA_HS_CHUNK && chunks(m->hp.n_vocab) <= MAGMA_HS_MAX_CHUNKS;
}

// The rotation's signs, the same on every run: any fixed ones do, as the codes are made at the open.
static void make_signs(float *s) {
    uint64_t x = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < MAGMA_HS_ROUNDS * H; i++) {  // xorshift64*
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s[i] = (x * 0x2545F4914F6CDD1Dull) >> 63 ? 1.0f : -1.0f;
    }
}

// x turned as headscreen_turn turns the input.
static void turn(float *restrict x, const float *signs) {
    for (uint32_t r = 0; r < MAGMA_HS_ROUNDS; r++) {
        for (uint32_t i = 0; i < H; i++) x[i] *= signs[r * H + i];
        for (uint32_t i = 0; i < H; i += 4) {  // the levels of 1 and 2 at once
            const float a = x[i] + x[i + 1], b = x[i] - x[i + 1], c = x[i + 2] + x[i + 3], d = x[i + 2] - x[i + 3];
            x[i] = a + c;
            x[i + 1] = b + d;
            x[i + 2] = a - c;
            x[i + 3] = b - d;
        }
        for (uint32_t h = 4; h < H; h *= 2)
            for (uint32_t i = 0; i < H; i += 2 * h) {
                float *restrict lo = x + i, *restrict hi = x + i + h;
                for (uint32_t j = 0; j < h; j++) {
                    const float a = lo[j], b = hi[j];
                    lo[j] = a + b;
                    hi[j] = a - b;
                }
            }
        for (uint32_t i = 0; i < H; i++) x[i] *= 0.022097086912079608f;  // 1/sqrt(H)
    }
}

typedef struct {
    const magma_headscreen *h;
    double *sums;  // [parts][H], a part's rows summed
    const float *mean, *signs;
    uint32_t *codes;
    float *scale, *err;
    const float *x;  // whole's input and result
    float *y;
} job;

static uint32_t part_end(const magma_headscreen *h, uint32_t first) {
    return first + PART < h->n_vocab ? first + PART : h->n_vocab;
}

static void row_at(const magma_headscreen *h, uint32_t r, float *v) {
    magma_dequant(MAGMA_T_Q8_0, h->rows + r * h->row_bytes, v, H);  // type and length: magma_headscreen_has
}

static void sum_part(void *ctx, size_t c) {
    const job *j = ctx;
    double *restrict sum = j->sums + c * H;
    float v[H];
    for (uint32_t r = (uint32_t)c * PART, end = part_end(j->h, r); r < end; r++) {
        row_at(j->h, r, v);
        for (uint32_t i = 0; i < H; i++) sum[i] += v[i];
    }
}

// Rows' codes: the signs of the row less the mean one, turned. With cos the cosine between that and
// its code (the signs over sqrt(H)), an input's product with it is that with the signs times scale,
// off by the input's length times err (one standard deviation).
static void code_part(void *ctx, size_t c) {
    const job *j = ctx;
    float v[H];
    for (uint32_t r = (uint32_t)c * PART, end = part_end(j->h, r); r < end; r++) {
        row_at(j->h, r, v);
        for (uint32_t i = 0; i < H; i++) v[i] -= j->mean[i];
        turn(v, j->signs);
        float nn, sum;
        vDSP_svesq(v, 1, &nn, H);
        vDSP_svemg(v, 1, &sum, H);
        uint32_t *code = j->codes + (uint64_t)r * (H / 32);
        for (uint32_t w = 0; w < H / 32; w++) {
            uint32_t bits = 0;
            for (uint32_t i = 0; i < 32; i++) bits |= (uint32_t)(v[w * 32 + i] >= 0) << i;
            code[w] = bits;
        }
        const double cos2 = nn > 0 ? (double)sum * sum / ((double)nn * H) : 1;
        j->scale[r] = nn > 0 ? nn / sum : 0;
        j->err[r] = (float)sqrt(nn * fmax(0, 1 - cos2) / cos2 / (H - 1));
    }
}

static void whole_part(void *ctx, size_t c) {
    const job *j = ctx;
    float v[H];
    for (uint32_t r = (uint32_t)c * PART, end = part_end(j->h, r); r < end; r++) {
        row_at(j->h, r, v);
        vDSP_dotpr(v, 1, j->x, 1, &j->y[r], H);
    }
}

static void rows_apply(const magma_headscreen *h, job *j, void (*part)(void *, size_t)) {
    dispatch_apply_f((h->n_vocab + PART - 1) / PART, DISPATCH_APPLY_AUTO, j, part);
}

// bytes more at *len, its place a multiple of 16 (kernels.h); where they start.
static uint64_t take(uint64_t *len, uint64_t bytes) {
    const uint64_t at = *len;
    *len = (at + bytes + 15) & ~(uint64_t)15;
    return at;
}

magma_headscreen *magma_headscreen_new(magma_gpu *gpu, const magma_model *m, magma_arg head, char *err, size_t err_len) {
    if (!magma_headscreen_has(m)) {
        magma_errf(err, err_len, "the output head has no 1-bit codes: they take Q8_0 rows of %d values", H);
        return NULL;
    }
    magma_headscreen *h = calloc(1, sizeof *h);
    const uint32_t V = m->hp.n_vocab, n_chunk = chunks(V), parts = (V + PART - 1) / PART;
    double *sums = calloc((size_t)parts * H, sizeof *sums);
    uint64_t codes_len = 0, work_len = 0;
    if (!h || !sums) goto oom;
    *h = (magma_headscreen){.n_vocab = V, .row_bytes = m->output->size / V, .rows = magma_tensor_data(m, m->output), .head = head};
    take(&codes_len, (uint64_t)V * (H / 8));
    h->scale = take(&codes_len, (uint64_t)V * sizeof(float));
    h->err = take(&codes_len, (uint64_t)V * sizeof(float));
    h->mean = take(&codes_len, H * sizeof(float));
    h->signs = take(&codes_len, MAGMA_HS_ROUNDS * H * sizeof(float));
    take(&work_len, MAX_TOK * sizeof(magma_hs_query));
    h->chunk = take(&work_len, (uint64_t)MAX_TOK * n_chunk * sizeof(int32_t));
    h->seed = take(&work_len, (uint64_t)MAX_TOK * n_chunk * sizeof(float));
    h->bound = take(&work_len, MAX_TOK * sizeof(float));
    h->count = take(&work_len, sizeof(int32_t));
    h->list = take(&work_len, (uint64_t)list_rows(V) * 2 * sizeof(int32_t));
    if (!(h->codes = magma_buf_new(gpu, codes_len)) || !(h->work = magma_buf_new(gpu, work_len))) goto oom;
    uint8_t *p = magma_buf_ptr(h->codes);
    float *mean = (float *)(p + h->mean), *signs = (float *)(p + h->signs);
    job j = {.h = h, .sums = sums, .mean = mean, .signs = signs, .codes = (uint32_t *)p, .scale = (float *)(p + h->scale),
             .err = (float *)(p + h->err)};
    make_signs(signs);
    rows_apply(h, &j, sum_part);
    for (uint32_t i = 0; i < H; i++) {
        double s = 0;
        for (uint32_t c = 0; c < parts; c++) s += sums[(size_t)c * H + i];
        mean[i] = (float)(s / V);
    }
    rows_apply(h, &j, code_part);
    free(sums);
    return h;
oom:
    magma_errf(err, err_len, "out of memory for the output head's codes");
    free(sums);
    magma_headscreen_free(h);
    return NULL;
}

void magma_headscreen_free(magma_headscreen *h) {
    if (!h) return;
    if (h->codes) magma_buf_free(h->codes);
    if (h->work) magma_buf_free(h->work);
    free(h);
}

uint64_t magma_headscreen_bytes(const magma_headscreen *h) { return magma_buf_len(h->codes) + magma_buf_len(h->work); }

float magma_headscreen_eps(uint32_t top) { return top == 1 ? 6 : 3; }

int magma_headscreen_encode(magma_headscreen *h, magma_batch *b, uint32_t n_tok, uint32_t top, float eps, magma_arg x,
                            magma_arg logits, magma_arg best, uint32_t best_stride, char *err, size_t err_len) {
    if (n_tok == 0 || n_tok > MAX_TOK || top == 0 || top > MAGMA_HEADSCREEN_MAX_TOP || best_stride % sizeof(int32_t)) {
        magma_errf(err, err_len, "the output head's best %u scores for %u inputs", top, n_tok);
        return -1;
    }
    const uint32_t V = h->n_vocab, n_chunk = chunks(V);
    // A seed's exact score is a row's product: one for the best of 8 chunks is enough for the best
    // token, while the floor of several best wants a seed a chunk.
    const uint32_t per_seed = top == 1 ? 8 : 1, n_seed = (n_chunk + per_seed - 1) / per_seed;
    const magma_kargs_headscreen a = {
        .n_vocab = (int32_t)V, .nt = (int32_t)n_tok, .kth = (int32_t)top, .n_chunk = (int32_t)n_chunk,
        .n_seed = (int32_t)n_seed, .per_seed = (int32_t)per_seed, .cap = (int32_t)list_rows(V),
        .best_stride = (int32_t)(best_stride / sizeof(int32_t)), .eps = eps};
    const magma_fc fc = {FC_HEADSCREEN_NT, MAGMA_FC_INT, (int32_t)n_tok};
    const magma_arg codes = {h->codes, 0}, scale = {h->codes, h->scale}, errs = {h->codes, h->err},
                    mean = {h->codes, h->mean}, signs = {h->codes, h->signs}, qs = {h->work, 0},
                    chunk = {h->work, h->chunk}, seed = {h->work, h->seed}, bound = {h->work, h->bound},
                    count = {h->work, h->count}, list = {h->work, h->list};
    const struct {
        const char *kernel;
        magma_arg args[7];
        uint32_t n_args, grid[2], group;
        int per_thread;
        uint32_t shmem;
    } D[] = {
        {"headscreen_turn", {x, signs, mean, qs}, 4, {n_tok, 1}, THREADS, 0, H * sizeof(float)},
        {"headscreen_scan", {codes, scale, qs, logits, chunk}, 5, {V, 1}, MAGMA_HS_CHUNK, 1, 0},
        {"headscreen_seed", {h->head, x, chunk, logits, seed}, 5, {(n_tok * n_seed + 7) / 8, 1}, THREADS, 0, 0},
        {"headscreen_floor", {seed, bound, count}, 3, {n_tok, 1}, n_seed > THREADS ? MAGMA_HS_MAX_CHUNKS : THREADS, 0, 0},
        {"headscreen_select", {logits, errs, qs, bound, count, list}, 6, {V, n_tok}, THREADS, 1, 0},
        {"headscreen_exact", {h->head, x, count, list, logits}, 5, {EXACT_GROUPS, 1}, THREADS, 0, 0},
        {"headscreen_best", {count, list, logits, best}, 4, {n_tok, 1}, THREADS, 0, 0},
    };
    for (size_t i = 0; i < sizeof D / sizeof D[0]; i++) {
        const magma_dispatch d = {.kernel = D[i].kernel, .fc = &fc, .n_fc = i == 1, .consts = &a, .consts_len = sizeof a,
                                  .args = D[i].args, .n_args = D[i].n_args, .grid = {D[i].grid[0], D[i].grid[1], 1},
                                  .group = {D[i].group, 1, 1}, .per_thread = D[i].per_thread, .shmem = D[i].shmem};
        if (magma_batch_add(b, &d, err, err_len)) return -1;
    }
    return 0;
}

uint32_t magma_headscreen_listed(const magma_headscreen *h) {
    uint32_t n;
    memcpy(&n, (const uint8_t *)magma_buf_ptr(h->work) + h->count, sizeof n);
    return n;
}

uint32_t magma_headscreen_astray(const magma_headscreen *h, uint32_t n_tok) {
    const int32_t *row = (const int32_t *)((const uint8_t *)magma_buf_ptr(h->work) + h->chunk);
    const uint32_t n_chunk = chunks(h->n_vocab);
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_tok * n_chunk; i++)
        n += (uint32_t)row[i] >= h->n_vocab || (uint32_t)row[i] / MAGMA_HS_CHUNK != i % n_chunk;
    return n;
}

void magma_headscreen_whole(const magma_headscreen *h, const float *x, float *y) {
    job j = {.h = h, .x = x, .y = y};
    rows_apply(h, &j, whole_part);
}

uint32_t magma_headscreen_settle(const magma_headscreen *h, uint32_t n_tok, const float *x, float *logits, void *best,
                                 uint32_t best_stride) {
    const uint32_t listed = magma_headscreen_listed(h);
    const int lost = listed == 0 || listed > list_rows(h->n_vocab);
    uint32_t again = 0;
    for (uint32_t t = 0; t < n_tok; t++) {
        float *row = logits + (uint64_t)t * h->n_vocab;
        uint8_t *at = (uint8_t *)best + (uint64_t)t * best_stride;
        uint32_t id;
        memcpy(&id, at, sizeof id);
        if (!lost && id < h->n_vocab && isfinite(row[id])) continue;
        magma_headscreen_whole(h, x + (uint64_t)t * H, row);
        id = magma_argmax(row, h->n_vocab);
        memcpy(at, &id, sizeof id);
        again++;
    }
    return again;
}
