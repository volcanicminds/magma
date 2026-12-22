// qwen4exp's sparse attention on the GPU (fwd.c) against the reference's formulas
// (ref.c's magma_ref_qsa_*), token by token inside a GPU run (magma kl --check-qsa). Inputs are the
// GPU's own: the pooled keys are recomputed from its raw keys, the pool scores from its query heads
// and pooled keys, the selection from its scores, so each kernel is checked alone and the raw keys
// and query projections are left to the end-to-end KL.
#ifndef MAGMA_QSACHECK_H
#define MAGMA_QSACHECK_H

#include <stdio.h>

#include "fwd.h"
#include "model.h"

typedef struct magma_qsa_check magma_qsa_check;

// For a qwen4exp model m and a forward of n_ctx positions; dense when the forward runs with
// magma_fwd_set_dense, which leaves only the pooled keys to check. NULL with the reason in err.
magma_qsa_check *magma_qsa_check_new(const magma_model *m, uint32_t n_ctx, int dense, char *err, size_t err_len);
// After the batch of the token at pos has ended, every attention layer: the pool the token
// completed, all pools at the first sparse position, every 1024 positions after it and after a
// gap (pos not the one after the last checked, as after a batched prompt), and at a sparse
// position the scores and the list of the cells it sees. A pool whose raw keys the forward no longer
// holds (magma_fwd_qsa) must keep the pooled key of its check; one of a gap longer than what is held
// has had none, and the report counts it. 0, or -1 with the first failure in err.
int magma_qsa_check_step(magma_qsa_check *c, const magma_fwd *f, uint32_t pos, char *err, size_t err_len);
// The counts and worst errors so far.
void magma_qsa_check_report(const magma_qsa_check *c, FILE *out);
void magma_qsa_check_free(magma_qsa_check *c);

#endif
