#ifndef MAGMA_DRAFT_H
#define MAGMA_DRAFT_H

#include <stddef.h>
#include <stdint.h>

// The prompt n-gram draft of speculative decoding:
// the last n tokens of hist, n from n_max down to n_min, are looked up where they last occurred
// earlier in hist (ending before hist's end, so a lookup never finds itself); the up to max_draft
// tokens that followed there, never past hist's end, are the draft, written to out. hist holds
// every token known, the last one the pick not yet decoded. Returns the draft's length, 0 when no
// n-gram recurs or n_min is 0.
uint32_t magma_draft_ngram(const uint32_t *hist, uint32_t n_hist, uint32_t n_max, uint32_t n_min, uint32_t max_draft,
                         uint32_t *out);

// A text and where its tokens stand: before[i] the latest place before i of tok[i]'s token, last[t]
// the latest of token t, UINT32_MAX for none. All zero: empty.
typedef struct {
    uint32_t *tok, *before, *last;
    uint32_t n, cap, n_vocab;
} magma_draft_text;
// The text becomes head[0..n) and token. What it shares with the text it was stays, so a token more
// costs its own work and a comparison of the rest. 0, or -1 with the reason in err.
int magma_draft_text_set(magma_draft_text *t, uint32_t n_vocab, const uint32_t *head, uint32_t n, uint32_t token,
                         char *err, size_t err_len);
void magma_draft_text_free(magma_draft_text *t);

// What the text offers after itself and more[0..m): of the MAGMA_DRAFT_PLACES latest places of the
// last token there that have a token after them, those that share the last MAGMA_DRAFT_LENGTH[g]
// tokens are all[g], and votes[k][g] of them go on with id[k].
#define MAGMA_DRAFT_PLACES 256
#define MAGMA_DRAFT_LENGTHS 5
#define MAGMA_DRAFT_LONGEST 8
extern const uint32_t MAGMA_DRAFT_LENGTH[MAGMA_DRAFT_LENGTHS];
void magma_draft_votes(const magma_draft_text *t, const uint32_t *more, uint32_t m, const uint32_t *id, uint32_t n_id,
                       uint32_t (*votes)[MAGMA_DRAFT_LENGTHS], uint32_t *all);

// The tokens a copy of the text's own past writes next: the most after the latest earlier place that
// ends in the text's last near tokens, when it ends in the last need of them too (near <= need), a run
// shorter than most repeated (a period). Returns how many it wrote to out: most, or 0 for no copy.
uint32_t magma_draft_copy(const magma_draft_text *t, uint32_t near, uint32_t need, uint32_t most, uint32_t *out);

#endif
