// `magma kernels`: every GPU kernel of one token run on the model's own weights and compared with the
// CPU reference, plus controls that must fail; on a qwen4exp model only the products so far.
// Returns the process exit code.
#ifndef MAGMA_KCHECK_H
#define MAGMA_KCHECK_H

#include <stddef.h>

int magma_kcheck(const char *path);
// `magma mvtime`: GPU time of one decode step's dense matrix-vector products and gathered expert
// products at 1 to MAGMA_MVTIME_MAX_TOK tokens per launch. Returns the process exit
// code. `magma kernels` checks the multi-token kernels at the same counts, every step the forward
// takes (MAGMA_FWD_MAX_STEP, asserted in kcheck.c).
#define MAGMA_MVTIME_MAX_TOK 8
int magma_mvtime(const char *path);
// `magma exptime`: the matrix products of one decode step from a GGUF alone, without opening the
// model: one routed-expert launch of each kind checked against the CPU reference
// with a control that must fail, then the dense and gathered products timed as mvtime times them.
// Returns the exit code.
int magma_exptime(const char *path);
// `magma codetime`: EXL3's 2-bit mcg decode against the engine's IQ2_XS launch on synthetic weights, with
// no model: the mcg product and the rotation checked against a CPU decode, each
// with a control that must fail, then both timed on the experts' shapes. Returns the exit code.
int magma_codetime(void);

// Tolerance of every GPU check against the CPU reference: magma_rel_err below it.
#define MAGMA_CHECK_TOL 1e-3
// Exception, the attention layers inside the forward (refgpu): GPU and reference
// compute queries, keys and values in f32 with differences near 1e-7, so a few of them round to
// the neighbouring f16 value, and the softmax amplifies that step. Measured on 66 tokens: up to
// 4.5e-3 with the attention matching a double computation from the GPU's own f16 inputs to 1e-5.
// `magma kernels` checks the attention kernels from identical f16 inputs at MAGMA_CHECK_TOL.
#define MAGMA_CHECK_TOL_F16_ATTN 1e-2
// Largest |got - ref| over the RMS of ref (absolute when ref is all zero); a NaN counts as
// infinitely wrong.
double magma_rel_err(const float *got, const float *ref, size_t n);

#endif
