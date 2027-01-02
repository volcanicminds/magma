#include "sampler.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void magma_mt_seed(magma_mt *m, uint32_t seed) {
    m->s[0] = seed;
    for (uint32_t i = 1; i < 624; i++) m->s[i] = 1812433253u * (m->s[i - 1] ^ (m->s[i - 1] >> 30)) + i;
    m->i = 624;
}

uint32_t magma_mt_next(magma_mt *m) {
    if (m->i >= 624) {
        for (uint32_t k = 0; k < 624; k++) {
            const uint32_t y = (m->s[k] & 0x80000000u) | (m->s[(k + 1) % 624] & 0x7fffffffu);
            m->s[k] = m->s[(k + 397) % 624] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0);
        }
        m->i = 0;
    }
    uint32_t y = m->s[m->i++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
}

double magma_mt_uniform(magma_mt *m) {
    const double lo = magma_mt_next(m);
    const double hi = magma_mt_next(m);
    return (lo + hi * 4294967296.0) / 18446744073709551616.0;
}

// Larger logit first; equal logits by lower id (std::partial_sort leaves their order unspecified).
static int before(const magma_cand *a, const magma_cand *b) { return a->logit > b->logit || (a->logit == b->logit && a->id < b->id); }

static int cmp_cand(const void *a, const void *b) {
    return before(a, b) ? -1 : before(b, a) ? 1 : 0;
}

// The k best of c[0..n) into c[0..k), sorted: a min-heap of the k best seen.
static void top_k(magma_cand *c, uint32_t n, uint32_t k) {
    for (uint32_t i = 0; i < n; i++) {
        if (i < k) {
            uint32_t j = i;  // sift up: the heap's root is its worst
            while (j && before(&c[(j - 1) / 2], &c[j])) {
                const magma_cand t = c[j];
                c[j] = c[(j - 1) / 2];
                c[(j - 1) / 2] = t;
                j = (j - 1) / 2;
            }
        } else if (before(&c[i], &c[0])) {
            c[0] = c[i];
            uint32_t j = 0;
            for (;;) {
                uint32_t w = j;
                const uint32_t l = 2 * j + 1, r = l + 1;
                if (l < k && before(&c[w], &c[l])) w = l;
                if (r < k && before(&c[w], &c[r])) w = r;
                if (w == j) break;
                const magma_cand t = c[j];
                c[j] = c[w];
                c[w] = t;
                j = w;
            }
        }
    }
    qsort(c, k < n ? k : n, sizeof *c, cmp_cand);
}

// Ascending for descending logits. -0 gives the key of +0: before() holds them equal.
static uint32_t sort_key(float logit) {
    const float l = logit + 0.0f;
    uint32_t b;
    memcpy(&b, &l, sizeof b);
    return b >> 31 ? b : b ^ 0x7fffffffu;
}

void magma_cand_sort(magma_cand *c, uint32_t n, magma_cand *tmp) {
    uint32_t count[4][256] = {{0}};
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t key = sort_key(c[i].logit);
        for (uint32_t p = 0; p < 4; p++) count[p][key >> (8 * p) & 255]++;
    }
    magma_cand *src = c, *dst = tmp;
    for (uint32_t p = 0; p < 4; p++) {
        uint32_t at[256], sum = 0;
        int one = 0;  // every key in one bucket: the pass would move nothing
        for (uint32_t b = 0; b < 256; b++) {
            one |= count[p][b] == n;
            at[b] = sum;
            sum += count[p][b];
        }
        if (one) continue;
        for (uint32_t i = 0; i < n; i++) dst[at[sort_key(src[i].logit) >> (8 * p) & 255]++] = src[i];
        magma_cand *const t = src;
        src = dst;
        dst = t;
    }
    if (src != c) memcpy(c, src, (size_t)n * sizeof *c);
}

// From a k of this share of the candidates the whole sort costs less than the heap of the k best:
// on 248,320 candidates 1.3 ms with their fill, 2.3 ms when every logit is a multiple of 0.5,
// against the heap's 1.1 ms at 2,000 and 1.8 ms at 4,000.
#define SORT_ALL_SHARE 64

// Logits a block that magma_top_scan skips whole (block_max reads 16).
#define SCAN_BLOCK 16

// The top k up to which magma_sample scans the logits in place: the scan inserts each value that
// passes the k-th into a sorted array of k, so its worst case grows with k. On 248,320 rising
// logits, every value inserted at the top, it costs at 64 what the copy and heap do (6.0 to 6.1
// against 6.2 ms); on near-normal logits with a few peaks few values pass, 0.02 ms at 20 against
// 0.34 to 0.36.
#define SCAN_TOP_MAX 64

// The largest of x's SCAN_BLOCK values, NaN only when all of them are: maxnm ignores a NaN, where
// max would return it and hide a larger value beside it.
static float block_max(const float *x) {
    const float32x4_t m = vmaxnmq_f32(vmaxnmq_f32(vld1q_f32(x), vld1q_f32(x + 4)),
                                      vmaxnmq_f32(vld1q_f32(x + 8), vld1q_f32(x + 12)));
    return vmaxnmvq_f32(m);
}

uint32_t magma_top_scan(const float *x, uint32_t len, uint32_t base, uint32_t k, uint32_t n, float *val, uint32_t *id) {
    // Ids walk upwards, so an equal value never displaces. Once k are held the k-th only rises, so
    // a block none of whose values passes it at its start would leave everything as it was.
    for (uint32_t j = 0; j < len; j++) {
        if (n == k && j % SCAN_BLOCK == 0 && len - j >= SCAN_BLOCK && !(block_max(x + j) > val[k - 1])) {
            j += SCAN_BLOCK - 1;
            continue;
        }
        const float v = x[j];
        if (n == k && !(v > val[k - 1])) continue;
        uint32_t i = n < k ? n++ : k - 1;
        while (i > 0 && v > val[i - 1]) {
            val[i] = val[i - 1];
            id[i] = id[i - 1];
            i--;
        }
        val[i] = v;
        id[i] = base + j;
    }
    return n;
}

int magma_pen_on(const magma_penalties *p) {
    return p->last_n > 0 && (p->repeat != 1.0f || p->freq != 0.0f || p->present != 0.0f);
}

// Whether p can raise a logit.
static int raises(const magma_penalties *p) { return p->repeat < 1.0f || p->freq < 0.0f || p->present < 0.0f; }

uint32_t magma_pen_top(const magma_penalties *p, uint32_t k) {
    return k > 0 && k <= MAGMA_PEN_K_MAX && !raises(p) ? MAGMA_PEN_TOP : 0;
}

void magma_pen_start(const magma_penalties *p, const uint32_t *tokens, size_t n) {
    for (size_t i = n > p->last_n ? n - p->last_n : 0; i < n; i++) p->count[tokens[i]]++;
}

void magma_pen_add(const magma_penalties *p, const uint32_t *tokens, size_t n) {
    p->count[tokens[n - 1]]++;
    if (n > p->last_n) p->count[tokens[n - 1 - p->last_n]]--;
}

static float penalised(const magma_penalties *p, uint32_t id, float logit) {
    const uint32_t k = p->count[id];
    if (!k) return logit;
    logit = logit <= 0.0f ? logit * p->repeat : logit / p->repeat;
    return logit - ((float)k * p->freq + p->present);
}

// The candidates a draw chooses among, into c by falling logit, their logits over the temperature
// (as they are at temperature 0 or below, which leaves the first alone). How many.
static uint32_t survivors(const magma_sampling *s, const float *logits, uint32_t n_vocab, magma_allow_fn allow,
                          void *allow_ctx, magma_cand *c) {
    // top-k; without it the softmax samplers below still need the order. Temperature 0 returns the
    // first whatever the others keep, so it asks for the first alone.
    uint32_t k = s->top_k > 0 ? (uint32_t)s->top_k : UINT32_MAX;
    if (s->temp <= 0.0f) k = 1;
    uint32_t n = 0;
    const magma_penalties *const pen = s->pen && magma_pen_on(s->pen) ? s->pen : NULL;
    int found = 0;
    if (pen && !allow && magma_pen_top(pen, k) && n_vocab > MAGMA_PEN_TOP) {
        // The k best after the penalties are among the best MAGMA_PEN_TOP before them as long as the
        // k-th stays above the last of those: every other token was below it, and none rises. A
        // screened head's list can miss a token near its last place (magma_headscreen_eps): the miss
        // counts only when the k-th falls that low.
        float val[MAGMA_PEN_TOP];
        uint32_t id[MAGMA_PEN_TOP];
        n = magma_top_scan(logits, n_vocab, 0, MAGMA_PEN_TOP, 0, val, id);
        for (uint32_t i = 0; i < n; i++) c[i] = (magma_cand){id[i], penalised(pen, id[i], val[i])};
        qsort(c, n, sizeof *c, cmp_cand);
        found = c[k - 1].logit > val[n - 1];
        n = found ? k : 0;
        if (!found && pen->whole) pen->whole(pen->whole_ctx);
    }
    if (found) {
        // c holds them
    } else if (!pen && !allow && k <= SCAN_TOP_MAX && k <= n_vocab) {
        float val[SCAN_TOP_MAX];
        uint32_t id[SCAN_TOP_MAX];
        n = magma_top_scan(logits, n_vocab, 0, k, 0, val, id);
        for (uint32_t i = 0; i < n; i++) c[i] = (magma_cand){id[i], val[i]};
    } else {
        for (uint32_t id = 0; id < n_vocab; id++)
            if (!allow || allow(allow_ctx, id)) c[n++] = (magma_cand){id, pen ? penalised(pen, id, logits[id]) : logits[id]};
        if (k > n) k = n;
        if (k > 1 && k >= n / SORT_ALL_SHARE) magma_cand_sort(c, n, c + n_vocab);
        else top_k(c, n, k);
        n = k;
    }
    // top-p: the softmax of the survivors in float, kept up to the first that brings the sum to p
    if (s->top_p < 1.0f) {
        float sum = 0.0f, cum = 0.0f;
        const float max_l = c[0].logit;
        for (uint32_t i = 0; i < n; i++) sum += expf(c[i].logit - max_l);
        for (uint32_t i = 0; i < n; i++) {
            cum += expf(c[i].logit - max_l) / sum;
            if (cum >= s->top_p) {
                n = i + 1;
                break;
            }
        }
    }
    // min-p on the sorted candidates: the first always stays
    if (s->min_p > 0.0f) {
        const float min_l = c[0].logit + logf(s->min_p);
        uint32_t i = 1;
        while (i < n && c[i].logit >= min_l) i++;
        n = i;
    }
    if (s->temp <= 0.0f) return 1;
    for (uint32_t i = 0; i < n; i++) c[i].logit /= s->temp;
    return n;
}

// Stafford's 13th mix of 64 bits (splitmix64's).
static uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9u;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebu;
    return x ^ (x >> 31);
}

double magma_noise(uint64_t key, uint64_t pos, uint32_t id) {
    const uint64_t h = mix64(mix64(key + 0x9e3779b97f4a7c15u * (pos + 1)) + 0x9e3779b97f4a7c15u * ((uint64_t)id + 1));
    return -log(-log(((double)(h >> 11) + 0.5) * 0x1p-53));  // never 0 nor 1
}

uint32_t magma_sample_noise(const magma_sampling *s, uint64_t key, uint64_t pos, const float *logits, uint32_t n_vocab,
                            magma_allow_fn allow, void *allow_ctx, magma_cand *c) {
    const uint32_t n = survivors(s, logits, n_vocab, allow, allow_ctx, c);
    if (n == 1) return c[0].id;
    uint32_t pick = c[0].id;
    double best = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        const double v = (double)c[i].logit + magma_noise(key, pos, c[i].id);
        if (v > best) {
            best = v;
            pick = c[i].id;
        }
    }
    return pick;
}

uint32_t magma_sample(const magma_sampling *s, magma_mt *rng, const float *logits, uint32_t n_vocab, magma_allow_fn allow,
                    void *allow_ctx, magma_cand *c) {
    const uint32_t n = survivors(s, logits, n_vocab, allow, allow_ctx, c);
    const double rnd = magma_mt_uniform(rng);  // drawn even for one candidate, as llama.cpp keeps its RNG aligned
    if (n == 1) return c[0].id;
    const float max_l = c[0].logit;
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) sum += expf(c[i].logit - max_l);
    const double target = sum * rnd;
    double run = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        run += expf(c[i].logit - max_l);
        if (run >= target) return c[i].id;
    }
    return c[n - 1].id;  // llama.cpp's fallback, reached only through rounding
}

void magma_rb_init(magma_rbudget *b, int32_t budget, uint32_t start, const magma_rb_seq *ends, uint32_t n_end,
                   const uint32_t *forced, uint32_t n_forced) {
    memset(b, 0, sizeof *b);
    b->budget = budget < 0 ? INT32_MAX : budget;
    b->start = start;
    b->n_end = n_end < MAGMA_RB_MAX_ENDS ? n_end : MAGMA_RB_MAX_ENDS;
    memcpy(b->end, ends, b->n_end * sizeof *ends);
    b->forced = forced;
    b->n_forced = n_forced;
    b->end_match = -1;
}

// The end matcher: the first end tag the recent tokens end with, or -1.
static int32_t end_advance(magma_rbudget *b, uint32_t token) {
    if (b->n_hist == MAGMA_RB_MAX_SEQ) memmove(b->hist, b->hist + 1, --b->n_hist * sizeof *b->hist);
    b->hist[b->n_hist++] = token;
    for (uint32_t e = 0; e < b->n_end; e++) {
        const magma_rb_seq *q = &b->end[e];
        if (q->n && q->n <= b->n_hist && memcmp(b->hist + b->n_hist - q->n, q->seq, q->n * sizeof *q->seq) == 0)
            return (int32_t)e;
    }
    return -1;
}

static void open_reasoning(magma_rbudget *b) {
    b->state = MAGMA_RB_COUNTING;
    b->remaining = b->budget;
    b->n_hist = 0;
    b->end_match = -1;
    if (b->remaining <= 0) {
        b->state = MAGMA_RB_FORCING;
        b->force_pos = 0;
    }
}

void magma_rb_accept(magma_rbudget *b, uint32_t token, int utf8_complete) {
    switch (b->state) {
        case MAGMA_RB_IDLE:
            if (token == b->start) open_reasoning(b);
            break;
        case MAGMA_RB_COUNTING:
        case MAGMA_RB_WAITING_UTF8: {
            const int32_t match = end_advance(b, token);
            if (match >= 0) {
                b->state = MAGMA_RB_DONE;
                b->end_match = match;
                break;
            }
            if (b->state == MAGMA_RB_WAITING_UTF8) {
                if (utf8_complete) {
                    b->state = MAGMA_RB_FORCING;
                    b->force_pos = 0;
                    b->n_hist = 0;
                }
            } else if (--b->remaining <= 0) {
                b->state = utf8_complete ? MAGMA_RB_FORCING : MAGMA_RB_WAITING_UTF8;
                b->force_pos = 0;
                b->n_hist = 0;
            }
            break;
        }
        case MAGMA_RB_FORCING: {
            // an end tag already in the prompt ("<think></think>") or inside the message ends it too
            const int32_t match = end_advance(b, token);
            if (++b->force_pos >= b->n_forced || match >= 0) {
                b->state = MAGMA_RB_DONE;
                b->end_match = match;
            }
            break;
        }
        case MAGMA_RB_DONE:
            if (token == b->start) open_reasoning(b);  // a new reasoning gets a new budget
            break;
    }
}

int64_t magma_rb_forced(const magma_rbudget *b) {
    return b->state == MAGMA_RB_FORCING && b->force_pos < b->n_forced ? (int64_t)b->forced[b->force_pos] : -1;
}
