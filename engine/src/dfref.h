#ifndef MAGMA_DFREF_H
#define MAGMA_DFREF_H

#include <stddef.h>
#include <stdint.h>

#include "dflash.h"
#include "model.h"

// The DFlash 2 drafter's draft on the CPU, in double over the same dequantized weights,
// for magma dflashcheck: the context rows of the positions [first, n_ctx) a draft
// at n_ctx sees, from the raw captures the drafter's debug table holds (magma_dflash_debug_rows),
// their keys and values rounded to f16 as the GPU caches them; then the draft of anchor at n_ctx,
// the block's keys and values rounded the same way. Writes the logits of rows 1 to
// MAGMA_DF_BLOCK - 1, [MAGMA_DF_BLOCK - 1][n_vocab], and their selector rows, [..][sel_rank].
// plant 1 pairs each query head with key head h % n_head_kv instead of h / (n_head / n_head_kv): a
// wiring defect the check must catch. 0, or -1 with the reason in err.
int magma_dfref_draft(const magma_dflash *d, const magma_model *m, uint32_t first, uint32_t n_ctx, uint32_t anchor,
                      int plant, float *logits, float *sel, char *err, size_t err_len);

#endif
