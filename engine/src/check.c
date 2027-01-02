#include "check.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bytes.h"
#include "fileio.h"

#define MAGIC "MAGMACHK"
#define MAX_POSITIONS 4096
// How far from the file's own values the texts' KL divergences may be on average, as a share of each. Rounding
// alone moves one text by up to 17% and the five by up to 5% on average, a weight 3% off by 11%.
#define KL_LIMIT 0.08

struct magma_check_file {
    uint64_t key;
    const char *ref;
    uint32_t n_b3;  // the experts at 3 bits held for the check, 0 where it has none
    magma_check_want want[MAGMA_CHECK_TEXTS];
};

static const magma_check_file files[] = {
    {0xfe52fca555949e70, "qwen4-35b-a3b.bin", 64,
     {{0.95625, 0.030177}, {0.7375, 0.329933}, {0.7375, 0.206953},
      {0.85, 0.363092}, {0.95, 0.025032}}},
    {0xef164b390efe7d61, "qwen4-35b-a3b.bin", 0,
     {{0.95625, 0.028033}, {0.79375, 0.357053}, {0.70625, 0.281338},
      {0.8125, 0.300228}, {0.93125, 0.060403}}},
};

// The next n bytes at *at of the len at p, or NULL past the end.
static const void *take(const uint8_t *p, size_t len, size_t *at, size_t n) {
    if (n > len - *at) return NULL;
    const void *s = p + *at;
    *at += n;
    return s;
}

int magma_check_ref_read(magma_check_ref *r, const void *data, size_t len, char *err, size_t err_len) {
    *r = (magma_check_ref){0};
    uint32_t head[3];  // n_vocab, the tokens a position keeps, the texts
    size_t at = 0;
    const void *s = take(data, len, &at, 8);
    int ok = s && memcmp(s, MAGIC, 8) == 0 && (s = take(data, len, &at, sizeof head)) != NULL;
    if (ok) {
        memcpy(head, s, sizeof head);
        ok = head[0] > MAGMA_CHECK_TOP && head[1] == MAGMA_CHECK_TOP && head[2] == MAGMA_CHECK_TEXTS;
        r->n_vocab = head[0];
    }
    for (int k = 0; ok && k < MAGMA_CHECK_TEXTS; k++) {
        magma_check_text *t = &r->text[k];
        uint32_t size[3];
        if (!(s = take(data, len, &at, sizeof t->name)) || ((const char *)s)[sizeof t->name - 1]) ok = 0;
        else memcpy(t->name, s, sizeof t->name);
        if (ok && !(s = take(data, len, &at, sizeof size))) ok = 0;
        if (!ok) break;
        memcpy(size, s, sizeof size);
        t->n_prompt = size[0], t->first = size[1], t->n = size[2];
        if (!*t->name || t->n > MAX_POSITIONS || t->first >= t->n || t->n_prompt > t->first) {
            ok = 0;
            break;
        }
        const size_t n_ids = t->n * sizeof *t->ids, n_top = (size_t)(t->n - t->first) * MAGMA_CHECK_TOP * sizeof *t->top;
        t->ids = malloc(n_ids);
        t->top = malloc(n_top);
        if (!t->ids || !t->top) {
            magma_check_ref_free(r);
            magma_errf(err, err_len, "out of memory");
            return -1;
        }
        if (!(s = take(data, len, &at, n_ids))) ok = 0;
        else memcpy(t->ids, s, n_ids);
        if (ok && !(s = take(data, len, &at, n_top))) ok = 0;
        else if (ok) memcpy(t->top, s, n_top);
        for (uint32_t i = 0; ok && i < t->n; i++) ok = t->ids[i] < r->n_vocab;
        for (size_t i = 0; ok && i < n_top / sizeof *t->top; i++) ok = t->top[i].id < r->n_vocab && t->top[i].logp <= 0;
    }
    if (ok && at == len) return 0;
    magma_check_ref_free(r);
    magma_errf(err, err_len, "not a reference of this version of magma");
    return -1;
}

int magma_check_ref_open(magma_check_ref *r, const char *path, char *err, size_t err_len) {
    size_t len;
    char why[512];
    *r = (magma_check_ref){0};
    char *data = magma_file_read(path, 16 << 20, &len, err, err_len);
    if (!data) return -1;
    const int rc = magma_check_ref_read(r, data, len, why, sizeof why);
    if (rc) magma_errf(err, err_len, "%s: %s", path, why);
    free(data);
    return rc;
}

void magma_check_ref_free(magma_check_ref *r) {
    for (int k = 0; k < MAGMA_CHECK_TEXTS; k++) {
        free(r->text[k].ids);
        free(r->text[k].top);
    }
    *r = (magma_check_ref){0};
}

uint32_t magma_check_step(const magma_check_text *t, uint32_t pos) {
    // 1, 2, ... 8 tokens from each multiple of 36.
    uint32_t n = 8, at = 0;
    if (!t->n_prompt)
        for (n = 1; n < 8 && at + n <= pos % 36; n++) at += n;
    return n < t->n - pos ? n : t->n - pos;
}

void magma_check_add(magma_check_sum *s, const float *logits, uint32_t n_vocab, const magma_check_prob top[MAGMA_CHECK_TOP]) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n_vocab; i++)
        if (logits[i] > logits[best]) best = i;
    double sum = 0;
    for (uint32_t i = 0; i < n_vocab; i++) sum += expf(logits[i] - logits[best]);
    const double log_sum = log(sum);
    double kl = 0, rest_p = 1, rest_q = 1;
    for (int i = 0; i < MAGMA_CHECK_TOP; i++) {
        const double logq = (double)logits[top[i].id] - logits[best] - log_sum, p = exp(top[i].logp);
        kl += p * (top[i].logp - logq);
        rest_p -= p;
        rest_q -= exp(logq);
    }
    // Rounding can leave either rest at or under 0.
    if (rest_p > 1e-9) kl += rest_p * log(rest_p / fmax(rest_q, 1e-9));
    s->n++;
    s->same += best == top[0].id;
    s->kl += kl;
}

uint64_t magma_check_key(const magma_gguf *g) {
    uint64_t key = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const magma_tensor *t = &g->tensors[i];
        uint64_t part[4] = {magma_fnv64(t->name.ptr, t->name.len), t->type, magma_fnv64(t->ne, sizeof t->ne),
                            magma_fnv64(g->base + g->data_start + t->offset, t->size < 64 ? t->size : 64)};
        key += magma_fnv64(part, sizeof part);  // a sum: the tensors' order is no part of it
    }
    return key;
}

const magma_check_file *magma_check_find(uint64_t key) {
    for (size_t i = 0; i < sizeof files / sizeof *files; i++)
        if (files[i].key == key) return &files[i];
    return NULL;
}

const char *magma_check_ref_name(const magma_check_file *f) { return f->ref; }

magma_check_want magma_check_expect(const magma_check_file *f, int k) { return f->want[k]; }

uint32_t magma_check_b3(const magma_check_file *f) { return f->n_b3; }

magma_check_result magma_check_score(const magma_check_text *t, const magma_check_sum *s, magma_check_want want) {
    magma_check_result r = {.same = (double)s->same / s->n, .kl = s->kl / s->n, .want_same = want.same, .want_kl = want.kl};
    snprintf(r.name, sizeof r.name, "%s", t->name);
    return r;
}

double magma_check_off(const magma_check_result *r) { return r->kl / r->want_kl - 1; }

int magma_check_verdict(const magma_check_result r[MAGMA_CHECK_TEXTS], char out[MAGMA_CHECK_SAID]) {
    double off = 0;
    for (int k = 0; k < MAGMA_CHECK_TEXTS; k++) off += fabs(magma_check_off(&r[k])) / MAGMA_CHECK_TEXTS;
    const int within = off <= KL_LIMIT;  // not so for a result that is not a number
    snprintf(out, MAGMA_CHECK_SAID, "%s: the KL is %.1f%% from its expected value on average, the limit is %.0f%%.",
             within ? "Everything within the limits" : "Results differ", 100 * off, 100 * KL_LIMIT);
    return within;
}

void magma_check_print(const magma_check_result *r, FILE *out) {
    fprintf(out, "check %s: same first choice %.2f%%, expected %.2f%%; KL %.6f, expected %.6f\n", r->name, 100 * r->same,
            100 * r->want_same, r->kl, r->want_kl);
}

int magma_check_parse(const char *s, magma_check_result *r) {
    *r = (magma_check_result){0};
    if (sscanf(s, "check %15[^:]: same first choice %lf%%, expected %lf%%; KL %lf, expected %lf", r->name, &r->same,
               &r->want_same, &r->kl, &r->want_kl) != 5)
        return -1;
    r->same /= 100, r->want_same /= 100;
    return 0;
}
