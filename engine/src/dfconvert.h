// A DFlash 2 block drafter's checkpoint written as the GGUF magma reads (dflash.h).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// Converts dir's config.json and model.safetensors (BF16 only) to the file out, written beside it as
// <out>.part and renamed once whole; an existing out is refused. The drafter has no token table and no
// output head of its own: it reads the target's. Config fields this port does not implement and tensors
// it does not read are refused, not ignored. show gets one line of what was written. 0, or -1 with the
// reason in err.
//
// The output, architecture "dflash2":
// - the projections in Q4_K: fc.J.weight, the context projection's columns of target layer J (fc's
//   columns are the captured rows side by side, so fc x is the sum of the fc.J x_J and the target can
//   add each as its layer is reached); blk.L.attn_conv_proj, attn_qkv (q, k and v rows in that order),
//   attn_output, ffn_conv_proj, ffn_gate, ffn_up, ffn_down;
// - F32: every norm weight, as stored (no 1 + w), and the convolutions' base taps [stage][tap][channel];
// - BF16 as stored: the selector's projection and its two codebooks, these last in the file (read on the
//   host, 16 rows a position, so the engine leaves them out of the GPU's mapping).
int magma_dfconvert(const char *dir, const char *out, FILE *show, char *err, size_t err_len);

// A Q4_K block (144 bytes) from 256 values, as llama.cpp's quantize_row_q4_K_ref chooses it.
void magma_quant_q4_k(const float *x, uint8_t *out);
