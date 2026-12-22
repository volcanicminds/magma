// The read-ahead's matrices fitted on a text the model has read (magma_fwd_set_ahead_fit reads the
// file): for each layer but the last, the next layer's router plus a correction, so that its product
// with this layer's MoE input comes near the logits the next layer's router will give.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "model.h"

// The ridge's weight, times the mean of the Gram matrix's diagonal.
#define MAGMA_AHEADFIT_RIDGE 1.0

// Of the experts each next layer uses, how many the guess names, a mean over the held rows and the
// layers: with the next layer's router as it is, and with the fitted matrices.
typedef struct {
    double router, fit;
} magma_aheadfit_score;

// The correction w, n_out rows of n_in, that brings x w' near y: the ridge regression through the
// origin on the n rows of x (n_in wide) and y (n_out wide). 0, or -1 with the reason in err.
int magma_aheadfit_ridge(const float *x, const float *y, uint32_t n, uint32_t n_in, uint32_t n_out, double *w,
                         char *err, size_t err_len);

// Fits m's matrices on rows, [n_layer][n_rows][n_embd] MoE inputs of the same tokens at every layer,
// the last n_held of them left out of the fit and scored; writes the file out, never a cut one, an
// existing one refused. A fit that names no more experts than the router is refused, with the two
// scores. 0, or -1 with the reason in err.
int magma_aheadfit_write(const magma_model *m, const _Float16 *rows, uint32_t n_rows, uint32_t n_held, const char *out,
                         magma_aheadfit_score *score, char *err, size_t err_len);
