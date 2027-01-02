// Token sampling as llama-server does it for Ornith (common/sampling.cpp and
// src/llama-sampler.cpp of the reference build): the chain penalties, top-k, top-p, min-p,
// temperature and a draw, with std::mt19937 and libc++'s uniform_real_distribution<double>, and the reasoning
// budget (common/reasoning-budget.cpp), which forces the end of a reasoning that reaches it.
#pragma once

#include <stddef.h>
#include <stdint.h>

// std::mt19937.
typedef struct {
    uint32_t s[624];
    uint32_t i;
} magma_mt;

void magma_mt_seed(magma_mt *m, uint32_t seed);
uint32_t magma_mt_next(magma_mt *m);
// uniform_real_distribution<double>(0, 1) of libc++: two draws, (a + b * 2^32) / 2^64.
double magma_mt_uniform(magma_mt *m);

// llama.cpp's penalties on the tokens met last, the prompt's included: the logit of each is divided
// by repeat (multiplied when 0 or below), then lowered by freq for every time it was met and by
// present once. They come before every other sampler.
typedef struct {
    float repeat, freq, present;  // 1, 0 and 0 change nothing
    uint32_t last_n;              // how many tokens back they look; 0: none
    uint32_t *count;              // [n_vocab], how often each token stands among those
    // Where only the MAGMA_PEN_TOP best logits are exact and the others exact or lower: makes them
    // all exact, called when the penalties leave too few of the best. NULL when they always are.
    void (*whole)(void *ctx);
    void *whole_ctx;
} magma_penalties;

#define MAGMA_PEN_TOP 64
// The largest top-k that looks among the best MAGMA_PEN_TOP alone: above it too few of them may be
// pushed down before every logit is asked for, a product of the whole head on the CPU.
#define MAGMA_PEN_K_MAX 40

// Whether p changes any logit.
int magma_pen_on(const magma_penalties *p);
// How many of the best logits a head has to give exact, the others exact or lower, for the sampler to
// find the k best under p (k 0 or UINT32_MAX: every token): MAGMA_PEN_TOP, or 0 for every logit.
uint32_t magma_pen_top(const magma_penalties *p, uint32_t k);
// Brings p's counts, all 0, to those of tokens[0..n).
void magma_pen_start(const magma_penalties *p, const uint32_t *tokens, size_t n);
// Brings p's counts up to tokens[0..n), its last one new since the call before.
void magma_pen_add(const magma_penalties *p, const uint32_t *tokens, size_t n);

typedef struct {
    float temp, top_p, min_p;
    int32_t top_k;               // 0 or less: every token
    const magma_penalties *pen;  // NULL: none
} magma_sampling;

// One candidate: a token and its logit.
typedef struct {
    uint32_t id;
    float logit;
} magma_cand;

// Picks a token from the n_vocab logits, the samplers in llama.cpp's order with the others
// switched off: top-k (llama-server's fast path, straight from the logits), top-p over the
// softmax of the survivors, min-p, temperature (at 0 or below, the largest logit alone), then a
// draw from their softmax. allow, when given, masks tokens out first (the grammar's resample);
// at least one token must be allowed. cand holds 2 * n_vocab entries of scratch: the second half
// is the whole sort's, taken when top-k keeps a large share of the tokens or all of them. Without
// allow and with a small top-k (temperature 0 included) the logits are scanned in place
// (magma_top_scan), the same candidates in the same order, NaN logits aside. The penalties come first, on
// every logit.
typedef int (*magma_allow_fn)(void *ctx, uint32_t id);
uint32_t magma_sample(const magma_sampling *s, magma_mt *rng, const float *logits, uint32_t n_vocab, magma_allow_fn allow,
                    void *allow_ctx, magma_cand *cand);

// The noise of token id at position pos under key: a standard Gumbel value, the same for whoever
// asks with the same three, independent between two positions, tokens or keys.
double magma_noise(uint64_t key, uint64_t pos, uint32_t id);

// magma_sample with the draw made by noise a drafter can share: of the same candidates, the one whose
// logit over the temperature plus magma_noise is the largest. Each token comes out with the
// probability magma_sample draws it with, whatever the drafter does with the noise; a drafter that
// adds the same noise to its own scores proposes that token more often (magma_dflash_draw).
uint32_t magma_sample_noise(const magma_sampling *s, uint64_t key, uint64_t pos, const float *logits, uint32_t n_vocab,
                            magma_allow_fn allow, void *allow_ctx, magma_cand *cand);

// c[0..n) by larger logit: a stable radix sort a byte of the logit a pass, so equal logits keep
// the order they came in; the sampler's candidates come in ascending ids, which makes it the
// order of its top-k. tmp holds n entries of scratch.
void magma_cand_sort(magma_cand *c, uint32_t n, magma_cand *tmp);

// x's len values, ids base on, merged into the n already held in val and id (n at most k, ids
// below base): the top k by value, ties to the lower id, a NaN taken only while fewer than k are
// held. The count held after. Once k are held, a block of 16 values none of which passes the k-th
// is skipped whole.
uint32_t magma_top_scan(const float *x, uint32_t len, uint32_t base, uint32_t k, uint32_t n, float *val, uint32_t *id);

// The reasoning budget sampler. A start tag (one token, <think>) opens a reasoning of `budget`
// tokens; one of the end tags (token sequences) closes it; at the budget, once the last token's
// text is whole UTF-8, the forced tokens (the budget message's, then the first end tag) are given
// one by one, and any end tag among them ends the forcing (llama.cpp's FORCING state). Fed the
// generation prompt's tokens first, as llama-server does, so a prompt ending in "<think>\n"
// leaves budget - 1 tokens to the model.
typedef enum { MAGMA_RB_IDLE, MAGMA_RB_COUNTING, MAGMA_RB_WAITING_UTF8, MAGMA_RB_FORCING, MAGMA_RB_DONE } magma_rb_state;

#define MAGMA_RB_MAX_ENDS 4
#define MAGMA_RB_MAX_SEQ 8
typedef struct {
    uint32_t seq[MAGMA_RB_MAX_SEQ];
    uint32_t n;
} magma_rb_seq;

typedef struct {
    magma_rb_state state;
    int32_t budget, remaining;
    uint32_t start;
    magma_rb_seq end[MAGMA_RB_MAX_ENDS];
    uint32_t n_end;
    const uint32_t *forced;  // the caller's, alive while the sampler is used
    uint32_t n_forced, force_pos;
    int32_t end_match;  // the end tag that closed the reasoning, -1 when none
    uint32_t hist[MAGMA_RB_MAX_SEQ], n_hist;  // the end matcher's recent tokens
} magma_rbudget;

// budget below 0: no limit, the tags still tracked (llama.cpp's INT_MAX).
void magma_rb_init(magma_rbudget *b, int32_t budget, uint32_t start, const magma_rb_seq *ends, uint32_t n_end,
                   const uint32_t *forced, uint32_t n_forced);
// utf8_complete: whether the token's text (token_to_piece, special false) is whole UTF-8.
void magma_rb_accept(magma_rbudget *b, uint32_t token, int utf8_complete);
// The token to force now, or -1.
int64_t magma_rb_forced(const magma_rbudget *b);
