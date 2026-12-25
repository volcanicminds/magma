// The output head read a few rows at a time (headscreen.metal): 1-bit codes of the head's rows tell
// which of them can hold one of the best scores, and only those are multiplied. The fast mode's, for
// a caller that needs the best few logits and not all of them.
#ifndef MAGMA_HEADSCREEN_H
#define MAGMA_HEADSCREEN_H

#include <stddef.h>
#include <stdint.h>

#include "gpu.h"
#include "model.h"

typedef struct magma_headscreen magma_headscreen;

// The most best scores a launch gives exact.
#define MAGMA_HEADSCREEN_MAX_TOP 64

// Whether m's output head has codes: Q8_0 rows of MAGMA_HS_DIM values, at most
// MAGMA_HS_MAX_CHUNKS chunks of them.
int magma_headscreen_has(const magma_model *m);
// The codes of m's output head, whose rows the GPU reads at head: made on the CPU from the file's
// rows, 264 bytes a row, always the same for the same rows. NULL with the reason in err.
magma_headscreen *magma_headscreen_new(magma_gpu *gpu, const magma_model *m, magma_arg head, char *err, size_t err_len);
void magma_headscreen_free(magma_headscreen *h);
// What h holds, the launches' own memory included.
uint64_t magma_headscreen_bytes(const magma_headscreen *h);

// How many error sizes a row's estimate may be short of its score before the row is missed, for the
// best top: 6 for the best alone (a miss in some 1e9, for a Gaussian error); 3 for a sampler's list,
// whose floor lies among many more rows: a miss in some 700 at its last place, less above it, where
// it costs a softmax of the best 20 a share of 3e-7 on average and 2e-4 at most (701 inputs).
float magma_headscreen_eps(uint32_t top);
// The scores of n_tok inputs (up to 8, MAGMA_HS_DIM floats each at x) into logits [n_tok][n_vocab],
// and each input's best token at best + t * best_stride bytes: the best top scores of a row (1 to
// MAGMA_HEADSCREEN_MAX_TOP) are exact, those of magma_k_matvec, and every other one is exact or an
// estimate below them, so the row's best top entries are the whole head's, but for the misses eps
// error sizes leave (magma_headscreen_eps). To be read only after magma_headscreen_settle. h's own memory holds one launch at a
// time: the launches of batches that overlap must run one after the other.
int magma_headscreen_encode(magma_headscreen *h, magma_batch *b, uint32_t n_tok, uint32_t top, float eps, magma_arg x,
                            magma_arg logits, magma_arg best, uint32_t best_stride, char *err, size_t err_len);
// After a launch of n_tok inputs has run and before the next one does, its x, logits and best as the
// host sees them: when it listed more rows than it holds, or an input is not of numbers, the logits
// and the pick are made again with the whole product (magma_headscreen_whole). How many rows were.
uint32_t magma_headscreen_settle(const magma_headscreen *h, uint32_t n_tok, const float *x, float *logits, void *best,
                                 uint32_t best_stride);
// The rows the last launch multiplied, over its inputs, or more than its list holds.
uint32_t magma_headscreen_listed(const magma_headscreen *h);
// How many of the rows the last launch, of n_tok inputs, scored first are not in their chunk, the
// head's end included: 0, whatever the inputs hold. For the check.
uint32_t magma_headscreen_astray(const magma_headscreen *h, uint32_t n_tok);
// Every score of the input x into y[0..n_vocab), on the CPU: the whole product, summed in another
// order than the GPU's.
void magma_headscreen_whole(const magma_headscreen *h, const float *x, float *y);

#endif
