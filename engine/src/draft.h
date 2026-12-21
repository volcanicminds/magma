#ifndef MAGMA_DRAFT_H
#define MAGMA_DRAFT_H

#include <stdint.h>

// The prompt n-gram draft of speculative decoding:
// the last n tokens of hist, n from n_max down to n_min, are looked up where they last occurred
// earlier in hist (ending before hist's end, so a lookup never finds itself); the up to max_draft
// tokens that followed there, never past hist's end, are the draft, written to out. hist holds
// every token known, the last one the pick not yet decoded. Returns the draft's length, 0 when no
// n-gram recurs or n_min is 0.
uint32_t magma_draft_ngram(const uint32_t *hist, uint32_t n_hist, uint32_t n_max, uint32_t n_min, uint32_t max_draft,
                         uint32_t *out);

#endif
