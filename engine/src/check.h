// The short check of magma kl <gguf> and magma benchmark: a model's next-token distributions on five short
// texts against those of a less compressed copy of the same model, kept in text/check. What a file gets when
// its arithmetic is right is known for the files listed in check.c, so a result away from it says that this
// Mac, or a change of the engine, computes something else.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "gguf.h"

#define MAGMA_CHECK_TEXTS 5
#define MAGMA_CHECK_TOP 20    // the likeliest tokens a scored position keeps, best first
#define MAGMA_CHECK_CTX 8192  // the context the check opens, the benchmark's
// How far from the file's own values the texts' KL divergences may be on average, as a share of each. Rounding
// alone moves one text by up to 17% and the five by up to 5% on average, a weight 3% off by 11%.
#define MAGMA_CHECK_LIMIT 0.08
#define MAGMA_CHECK_NONE "Results: not checked, "  // what magma kl says before the reason

typedef struct {
    uint32_t id;
    float logp;
} magma_check_prob;

// One text: positions 0 to n_prompt - 1 are read as a prompt and the others in steps, of 8 tokens, or of 1 to 8
// in turn when there is no prompt, as decoding runs them. The distributions after positions first to n - 1 are scored.
typedef struct {
    char name[16];
    uint32_t n_prompt, first, n;
    uint32_t *ids;          // n
    magma_check_prob *top;  // (n - first) rows of MAGMA_CHECK_TOP
} magma_check_text;

typedef struct {
    uint32_t n_vocab;
    magma_check_text text[MAGMA_CHECK_TEXTS];
} magma_check_ref;

// 0, or -1 with the reason in err, r then empty: every size and id of the file is checked.
int magma_check_ref_read(magma_check_ref *r, const void *data, size_t len, char *err, size_t err_len);
int magma_check_ref_open(magma_check_ref *r, const char *path, char *err, size_t err_len);
void magma_check_ref_free(magma_check_ref *r);

// The tokens of the step at pos, never past the text's end.
uint32_t magma_check_step(const magma_check_text *t, uint32_t pos);

// A text's sums over its scored positions.
typedef struct {
    uint32_t n, same;  // positions, and those whose first choice is the reference's
    double kl;
} magma_check_sum;
// Adds a position: the KL divergence of logits from the row of the reference, over its tokens and the rest as one.
void magma_check_add(magma_check_sum *s, const float *logits, uint32_t n_vocab, const magma_check_prob top[MAGMA_CHECK_TOP]);

// What a file gets on a text when nothing is wrong.
typedef struct {
    double same, kl;  // the share of the positions, and the mean
} magma_check_want;
typedef struct magma_check_file magma_check_file;
// The file's key, from every tensor's name, type, shape and first bytes: a copy with its tensors elsewhere
// (magma realign) has the same, a model trained further another.
uint64_t magma_check_key(const magma_gguf *g);
// The file of that key, NULL when its values are not known; its reference's name in text/check; what
// it gets on text k; and how many of its experts at 3 bits (b3.h) must be held for it, few enough for any Mac's cache.
const magma_check_file *magma_check_find(uint64_t key);
const char *magma_check_ref_name(const magma_check_file *f);
magma_check_want magma_check_expect(const magma_check_file *f, int k);
uint32_t magma_check_b3(const magma_check_file *f);

// A text's result as magma kl prints it and magma benchmark reads it: figures only, the verdict is on the five.
typedef struct {
    char name[16];
    double same, want_same, kl, want_kl;
} magma_check_result;
magma_check_result magma_check_score(const magma_check_text *t, const magma_check_sum *s, magma_check_want want);
// How far the KL is from the expected one, as a share of it: 0.1 for 10% over.
double magma_check_off(const magma_check_result *r);
// The mean of the five texts' distances, over or under alike; whether it is within MAGMA_CHECK_LIMIT; and the
// sentence that says so.
double magma_check_average(const magma_check_result r[MAGMA_CHECK_TEXTS]);
int magma_check_within(const magma_check_result r[MAGMA_CHECK_TEXTS]);
const char *magma_check_verdict(const magma_check_result r[MAGMA_CHECK_TEXTS]);
void magma_check_print(const magma_check_result *r, FILE *out);
// The result on the line at s; 0, or -1 when the line is not one.
int magma_check_parse(const char *s, magma_check_result *r);
