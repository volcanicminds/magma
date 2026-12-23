// Decoding of the weight types to f32, element for element as llama.cpp's reference
// dequantisation (ggml-quants.c), so that the CPU reference sees exactly the weights llama.cpp
// sees. Built with -ffp-contract=off: a fused multiply-add would change the last bit.
#ifndef MAGMA_QUANT_H
#define MAGMA_QUANT_H

#include <stddef.h>
#include <stdint.h>

// IEEE half to float, exact.
float magma_f16(const uint8_t *p);

// 1 for the types magma_dequant decodes: F32, F16, BF16, Q4_0, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M,
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS.
int magma_dequant_ok(uint32_t type);

// Decodes n elements, a whole number of blocks starting at src, into dst. Returns 0, or -1 for a
// type it does not decode or an n that is not a multiple of the block.
int magma_dequant(uint32_t type, const void *src, float *dst, uint64_t n);

// v rounded to the nearest bf16 value, ties to even, a NaN kept and made quiet; returned as f32.
float magma_bf16_round(float v);
// The n F32 values at src (any alignment) rounded as magma_bf16_round into dst as BF16 bits: the
// count of values BF16 does not hold exactly, or -1 with the reason in err when one is not finite
// or rounds to infinity.
int64_t magma_f32_to_bf16(const void *src, uint64_t n, uint16_t *dst, char *err, size_t err_len);

// Rounds the n activations x into y as llama.cpp's CPU backend does before a dot product with
// weights of weight_type: Q8_K blocks of 256 for the K and IQ types, Q8_0 blocks of 32 for Q8_0,
// Q4_0 and IQ4_NL, unchanged for F32. y holds the rounded values as f32. Used only to compare the CPU reference
// with llama.cpp's CPU run; returns 0, or -1 for another type or a partial block.
int magma_act_like_llama_cpu(uint32_t weight_type, const float *x, float *y, uint64_t n);

#endif
