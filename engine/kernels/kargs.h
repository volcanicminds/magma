// Kernel argument layouts and launch constants, one copy for the host (C) and the kernels (Metal).
// The ggml_metal_kargs structs, the N_R0 and N_SG values, FC_MUL_MV and FC_MUL_MM are copied verbatim
// from llama.cpp's ggml/src/ggml-metal/ggml-metal-impl.h at commit
// d7b28968306207fd176e7ff10796ccb6be607865 (lines 58-105, 118-123, 133-135, 146-147, 154-155,
// 421-501, 515-534, 545-565, 594-602, 611-650, 1004-1041), for the types of Ornith only, and
// N_R0_Q4_0 and N_SG_Q4_0 (lines 46-47) for their MTP layers' Q4_0, and those of
// IQ1_S, IQ1_M, IQ2_XXS and IQ2_S (lines 79-89, 95-97) for GSQ-RCO's experts, and of
// Q2_K (lines 64-65) for QUASAR's. The magma_kargs structs are this engine's.
// Changed: N_R0_IQ2_XS is 8 (upstream 4), so each simdgroup reads the input once for 8 rows; 16 is slower on the M1 Pro.
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#ifndef MAGMA_KARGS_H
#define MAGMA_KARGS_H

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Rows per simdgroup (N_R0) and simdgroups per threadgroup (N_SG) of each matrix-vector kernel.
#define N_R0_Q8_0 2
#define N_SG_Q8_0 4
// Rows per simdgroup of the Q8_0 kernel for several vectors on rows that keep all N_SG_Q8_0
// simdgroups busy: each simdgroup reads its share of every vector once for this
// many rows, and those vector reads bound such rows from 2 vectors up; on shorter rows the fewer
// threadgroups cost more than the reads save.
#define N_R0_Q8_0_WIDE 4

#define N_R0_Q2_K 4
#define N_SG_Q2_K 2

// Rows per simdgroup of the 1-vector Q4_K and Q5_K kernels:
// llama.cpp's 2 and 1 leave the M1 Pro's GPU launching several times the threadgroups it needs.
// Measured on Qwen4 from 2 and 1 up to 32 and 16: 8 and 4 are the fastest pair, Q5_K at 2 is slower
// than at 1, and from 16 rows the Q4_K kernel is no longer bit for bit with its several-vector
// kernels, which magma kernels reports.
#define N_R0_Q4_K 8
#define N_SG_Q4_K 2

#define N_R0_Q5_K 4
#define N_SG_Q5_K 2

// Rows per simdgroup of the Q4_K and Q5_K kernels for several vectors: more rows
// spill and run several times slower (Q4_K from 4, Q5_K from 3), and Q5_K at 1 row is not bit for
// bit with its 1-vector kernel.
#define N_R0_Q4_K_NT 3
#define N_R0_Q5_K_NT 2

#define N_R0_Q6_K 2
#define N_SG_Q6_K 2

#define N_R0_IQ1_S 4
#define N_SG_IQ1_S 2
#define N_R0_IQ1_S_SPLIT 8

#define N_R0_IQ1_M 4
#define N_SG_IQ1_M 2
#define N_R0_IQ1_M_SPLIT 8

#define N_R0_IQ2_XXS 4
#define N_SG_IQ2_XXS 2
#define N_R0_IQ2_XXS_SPLIT 8

#define N_R0_IQ2_XS 8
#define N_SG_IQ2_XS 2
#define N_R0_IQ2_XS_SPLIT 8

#define N_R0_IQ2_S 4
#define N_SG_IQ2_S 2
#define N_R0_IQ2_S_SPLIT 8

#define N_R0_IQ3_XXS 4
#define N_SG_IQ3_XXS 2
#define N_R0_IQ3_XXS_SPLIT 8

#define N_R0_IQ3_S 4
#define N_SG_IQ3_S 2
#define N_R0_IQ3_S_SPLIT 8

#define N_R0_IQ4_XS 2
#define N_SG_IQ4_XS 2

// iq_rows.metal's gathered kernels: rows per simdgroup, simdgroups per threadgroup, and each
// format's threadgroup memory in bytes (its grid and sign masks).
#define N_R0_IQR 8
#define N_SG_IQR 4
#define IQR_SMEM_IQ2_XS  (512*8 + 128*8)
#define IQR_SMEM_IQ2_S   0
#define IQR_SMEM_IQ2_S_BOTH (1024*8 + 256*8)  // the fused kernel's, gate and up both IQ2_S
#define IQR_SMEM_IQ2_XXS (256*8 + 128*8)
#define IQR_SMEM_IQ3_S   (512*4 + 256*8)
#define IQR_SMEM_IQ3_XXS (256*4 + 128*8)
#define IQR_SMEM_IQ4_XS  (256*4)
#define IQR_SMEM_IQ1_S   0
#define IQR_SMEM_IQ1_M   0
#define IQR_SMEM_Q2_K    0

#define N_R0_Q4_0 4
#define N_SG_Q4_0 2

// The matrix-matrix kernels (ggml_mm.metal): the vectors, or entries of one expert, of a tile; tokens a
// threadgroup of kernel_mul_mm_id_map0; the stage of mm64_tile, MM_SA_LD halves for one value of the tile's
// 64 rows and a gap of MM_SA_PAD every 16; that of the gathered gate, up and down, MM_GU_LD halves for one
// value of 32 rows and 8 of padding; the lanes of the gate and up's threadgroup, two pairs of simdgroups;
// the down's simdgroups, 32 rows each.
#define MM_NR1          32
#define MM_ID_MAP_CHUNK 128
#define MM_SA_LD        72
#define MM_SA_PAD       32
#define MM_GU_LD        40
#define MM_GU_THREADS   128
#define MM_H_NSG        4

// First function constant index of the matrix-vector kernels.
#define FC_MUL_MV 600

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  nr0;
    int16_t  r2;
    int16_t  r3;
} ggml_metal_kargs_mul_mv;

typedef struct {
    int32_t  nei0;
    int32_t  nei1;
    uint64_t nbi1;
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    int32_t  ne0;
    int32_t  ne1;
    uint64_t nb1;
    int32_t  nr0;
} ggml_metal_kargs_mul_mv_id;

// First function constant index of the matrix-matrix kernels (ggml_mm.metal).
#define FC_MUL_MM 700

typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
} ggml_metal_kargs_mul_mm;

typedef struct {
    int32_t  ne10;
    int32_t  ne11;  // n_expert_used (bcast)
    uint64_t nb11;
    uint64_t nb12;
    int32_t  ne21; // n_tokens
    int32_t  ne20;  // n_expert_used
    uint64_t nb21;
} ggml_metal_kargs_mul_mm_id_map0;

typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne20;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
} ggml_metal_kargs_mul_mm_id;

// The fused gate and up expert product's (kernel_mul_mm_id_swiglu): the gate's arguments, which the
// up's share but for its row and expert strides in bytes, its type being the gate's or another.
typedef struct {
    ggml_metal_kargs_mul_mm_id mm;
    uint64_t nb01u;
    uint64_t nb02u;
} magma_kargs_mul_mm_id_gu;

// First function constant index of the gated delta net kernel and two of its flags; then
// deltanet_conv's and deltanet_tail's flag, false for a launch that neither folds nor tapes.
#define FC_GATED_DELTA_NET             1600
#define FC_GATED_DELTA_NET_WRITE_ROWS  (FC_GATED_DELTA_NET + 4)
#define FC_GATED_DELTA_NET_RAW_GATES   (FC_GATED_DELTA_NET + 5)
#define FC_DELTANET_TAPE               (FC_GATED_DELTA_NET + 6)

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne20;
    int32_t  ne21;
    int32_t  ne22;
    int32_t  ne23;
    uint64_t nb20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ns02;
    int32_t  ns12;
    int32_t  ns22;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    uint64_t nb_out; // 0 => snapshots are appended after the attn scores (unfused)
} ggml_metal_kargs_gated_delta_net;

// First function constant indices of the one-token flash attention and its reduction, and its
// queries and cache items per simdgroup.
#define FC_FLASH_ATTN_EXT_VEC          400
#define FC_FLASH_ATTN_EXT_VEC_REDUCE   500

#define OP_FLASH_ATTN_EXT_VEC_NQPSG 1
#define OP_FLASH_ATTN_EXT_VEC_NCPSG 32

typedef struct {
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne_12_2; // assume K and V are same shape
    int32_t  ne_12_3;
    int32_t  ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
    float    logit_softcap;
    int32_t  n_kv_max_padded;
} ggml_metal_kargs_flash_attn_ext_vec;

typedef struct {
    int32_t  nrows;
} ggml_metal_kargs_flash_attn_ext_vec_reduce;

// First function constant indices of the batched flash attention's mask pre-pass and of its
// matrix kernel, and that kernel's queries per threadgroup and cache items per simdgroup.
#define FC_FLASH_ATTN_EXT_BLK          200
#define FC_FLASH_ATTN_EXT              300

#define OP_FLASH_ATTN_EXT_NQPSG 8
#define OP_FLASH_ATTN_EXT_NCPSG 64

typedef struct {
    int32_t  ne01;
    int32_t  ne30;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
} ggml_metal_kargs_flash_attn_ext_blk;

typedef struct {
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne_12_2; // assume K and V are same shape
    int32_t  ne_12_3;
    int32_t  ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
    float    logit_softcap;
} ggml_metal_kargs_flash_attn_ext;

// y = x / sqrt(mean(x^2) + eps) * w over n values (rms_norm_mul); y = x / sqrt(sum(x^2) + eps)
// over n values (l2_norm). Rows come in groups of `group` contiguous rows, group_stride floats
// from one group to the next: row r starts at (r / group) * group_stride + (r % group) * n. w
// holds w_rows rows of n values, row r taking w's row r % w_rows (1: shared by the rows;
// qwen4exp's grouped norm, one gamma row per stream: hc).
typedef struct {
    int32_t n;
    float   eps;
    int32_t group;
    int32_t group_stride;
    int32_t w_rows;
} magma_kargs_norm;

// rows rows of n contiguous values, at most MAGMA_NORM_GATE_MAX: y = x / sqrt(mean(x^2) + eps) * w
// * gate(g), g laid out as x (rms_norm_sigmoid, rms_norm_silu).
#define MAGMA_NORM_GATE_MAX 256
typedef struct {
    int32_t n;
    float   eps;
    int32_t rows;
} magma_kargs_norm_gate;

// The register tile's product of one vector (rtile.metal, kernel_mul_rt1): ne0 rows of ne00 values,
// nb01 bytes apart; nsg and ks are the tile's simdgroups a group and its groups along K for the same
// matrix, which fix the order of a row's partial sums; a group takes nrs sets of 4 rows.
typedef struct {
    int32_t  ne00;
    int32_t  ne0;
    uint64_t nb01;
    int32_t  nsg;
    int32_t  ks;
    int32_t  nrs;
} magma_kargs_rt1;

// Softmax over n_expert router logits, the n_used largest probabilities (ties to the lower id),
// divided by the sum of the n_norm largest, clamped from below as llama.cpp's build_moe_ffn does:
// they sum to 1 when n_norm is n_used, to less when fewer are kept than the model's own count.
// One simdgroup per token holds its logits, MAGMA_ROUTE_MAX_EXPERTS / 32 per lane.
#define MAGMA_ROUTE_MAX_EXPERTS 1024
#define MAGMA_MOE_MIN_WEIGHT_SUM 6.103515625e-5f  // build_moe_ffn's ggml_clamp, 2^-14
typedef struct {
    int32_t n_expert;
    int32_t n_used;
    int32_t n_tok;  // moe_route_pair: the step's tokens, routed before the guess's; moe_route ignores it
    int32_t n_norm;
} magma_kargs_route;

// The MoE block's output, per token: the routed experts' rows weighted, plus the shared expert's
// output scaled by the sigmoid of its gate's dot product with the block's input.
typedef struct {
    int32_t n;       // values per row
    int32_t n_used;  // routed slots
} magma_kargs_moe_combine;

typedef struct {
    int32_t n, rows;
    int32_t x_stride, y_stride;  // in floats
} magma_kargs_copy_rows;

// Argmax: pass 1 reduces chunks of MAGMA_ARGMAX_CHUNK values, one threadgroup each, to n_part partials; pass 2
// reduces those. Values compare by MAGMA_ARGMAX_KEY of their bits (int32): NaN below every number,
// -0 equal to +0, the rest as the floats compare. Integer compares stay exact under the fast math
// the kernels are built with, which assumes no NaN or infinity.
#define MAGMA_ARGMAX_CHUNK 2048
#define MAGMA_ARGMAX_LOWEST (-0x7fffffff - 1)
#define MAGMA_ARGMAX_KEY(b)                                \
    ((((b) & 0x7fffffff) > 0x7f800000) ? MAGMA_ARGMAX_LOWEST \
     : ((b) == MAGMA_ARGMAX_LOWEST)      ? 0                 \
     : ((b) >= 0)                      ? (b)               \
                                       : ((b) ^ 0x7fffffff))
typedef struct {
    int32_t n;
    int32_t n_part;
} magma_kargs_argmax;

// Causal convolution of n_tok tokens in order over n_ch channels with windows of d_conv
// (deltanet_conv): the window read from state_in and left in state. The kernel holds a window in
// registers, so d_conv is at most MAGMA_CONV_MAX_DC. A
// verification's fold: the first n_pend rows of the tape, [n][n_ch] inputs a
// step left, enter the window before the n_tok tokens; taped, the step's own inputs go to the
// tape and state keeps the window after the fold, else the window after the last token.
#define MAGMA_CONV_MAX_DC 8
typedef struct {
    int32_t n_ch;
    int32_t d_conv;
    int32_t n_tok;
    int32_t n_pend;
    int32_t taped;
} magma_kargs_conv;

// conv_l2: deltanet_conv's convolution over n_ch channels in heads of `head`, then
// l2_norm's on each token's first n_norm heads; a threadgroup takes a head and a run of
// MAGMA_CONV_L2_RUN tokens (at least MAGMA_CONV_MAX_DC - 1, so only run 0 reads the window before
// the batch).
#define MAGMA_CONV_L2_RUN 16
typedef struct {
    int32_t n_ch;
    int32_t head;
    int32_t n_norm;
    int32_t d_conv;
    int32_t n_tok;
    float   eps;
} magma_kargs_conv_l2;

// gdn_scan: a prompt's gated delta rule over n_tok tokens in order, nk key and nv value heads of
// 128, each token's q, k and v tok_stride floats after the one before (a multiple of 4); blocks
// of MAGMA_GDN_SCAN_BLOCK tokens staged in threadgroup memory.
#define MAGMA_GDN_SCAN_BLOCK 8
typedef struct {
    int32_t n_tok;
    int32_t nk;
    int32_t nv;
    int32_t tok_stride;
} magma_kargs_gdn_scan;

// The gated delta net after its convolution, n_tok tokens in order (deltanet_tail): each token's
// query and key heads (nk of hd values) then its nv value heads in its convolution row,
// tok_stride floats apart; z rows z_stride floats apart. silu_gate: silu(z) times the norm, as
// swiglu, else the norm times sigmoid(z), as sigmoid_mul (qwen4exp). One state:
// the first n_pend rows of the tape, the delta rule's inputs a step left, update it before the
// n_tok tokens; taped, the tokens' own inputs go to the tape and state keeps the state after the
// fold, else the state after the last token. A tape row: [nv][hd] normed keys, each value head
// its key head's copy, [nv][hd] values, [nv] decays exp(g), [nv] 1 + exp(-beta), sigmoid(beta)'s
// denominator (ops.metal's deltanet_tail says why not the sigmoid).
#define MAGMA_DN_TAPE_ROW(nv, hd) ((nv) * (2 * (hd) + 2))
typedef struct {
    int32_t hd;
    int32_t nk;
    int32_t nv;
    int32_t n_tok;
    int32_t tok_stride;
    int32_t z_stride;
    int32_t n_pend;
    int32_t taped;
    int32_t silu_gate;
    float   eps;
} magma_kargs_dn_tail;

// Per head of n values, rows apart in x and y (in floats or halves): y = x / sqrt(mean(x^2) + eps)
// * w, then the first n_rot values rotated at position p, pairs (i, i + n_rot/2) by the angle
// p * base^(-2i/n_rot) (head_norm_rope_f32, head_norm_rope_f16). Row r belongs to the token at
// p = pos + (r / n_head) * pos_step: pos_step 1 for consecutive tokens, the pool size for pooled keys.
typedef struct {
    int32_t n;
    int32_t x_stride;
    int32_t y_stride;
    int32_t n_rot;
    int32_t pos;
    int32_t n_head;
    int32_t pos_step;
    float   base;
    float   eps;
} magma_kargs_head_rope;

// y[h][i] = x[h][i] * sigmoid(g[h][i]) over heads of n values, g rows g_stride floats apart
// (sigmoid_mul); y may be x.
typedef struct {
    int32_t n;
    int32_t n_head;
    int32_t g_stride;
} magma_kargs_gate;

// flash_attn_ext_vec_reduce_gate: kernel_flash_attn_ext_vec_reduce's nrows, then row rid's gate
// at rid * g_stride floats.
typedef struct {
    int32_t nrows;
    int32_t g_stride;
} magma_kargs_fa_reduce_gate;

// A launch over n values, one thread each or a block each (swiglu, add, to_f16, the q8_0 cache's).
typedef struct {
    int32_t n;
} magma_kargs_count;

// qwen4exp's hyper-connections over hc streams of n values (hc_bottleneck, hc_mixed, hc_combine):
// rank is the bottleneck's width, rows the down product's outputs (rank, or rank + hc with the
// injection rows after them); n_tok tokens, each token's values contiguous after the one before.
// parts: hc_bottleneck's down product as that many partial sums back to back, added in order, at
// most MAGMA_HC_PARTS_MAX (the kernel's loads are unrolled to it).
#define MAGMA_HC_PARTS_MAX 8
typedef struct {
    int32_t n;
    int32_t hc;
    int32_t rank;
    int32_t rows;
    int32_t n_tok;
    int32_t parts;
} magma_kargs_hc;

// qwen4exp's n-gram convolution (ple_conv): n_ch channels, taps taps, dil positions apart, over
// n_tok tokens in order.
typedef struct {
    int32_t n_ch;
    int32_t taps;
    int32_t dil;
    int32_t n_tok;
} magma_kargs_ple_conv;

// qwen4exp's sparse attention. mean_rows_f16: n_out means, each of n_rows
// consecutive f16 rows of n values. qsa_score: for token t of a batch at pos + t, its
// (pos + t + 1) / pool whole pools of n values against its n_head query heads, scale over the
// rectified head scores, into a score row n_pool apart (the last token's pools). qsa_list: for
// token t at pos + t, of its whole pools of `pool` cells, the n_top best and the cells after the
// last whole pool up to pos + t, in order in its index row of n_idx ints for the flash attention's
// sparse path, -1 after them; score rows n_pool apart.
typedef struct {
    int32_t n;
    int32_t n_rows;
    int32_t n_out;
} magma_kargs_mean;

typedef struct {
    int32_t n;
    int32_t n_head;
    int32_t n_pool;
    int32_t pos;
    int32_t pool;
    int32_t n_tok;
    float   scale;
} magma_kargs_qsa_score;

typedef struct {
    int32_t n_pool;
    int32_t n_top;
    int32_t pool;
    int32_t pos;
    int32_t n_idx;
} magma_kargs_qsa_list;

typedef struct {
    int32_t pos;
    int32_t n_kv;
    int32_t from;  // the first cell written, a multiple of 4
} magma_kargs_causal_mask;

typedef struct {
    int32_t pos;
    int32_t n_tok;
    int32_t n_blk;  // blocks of cells a row
} magma_kargs_causal_blk;

// The most query values (heads times values) of a token qsa_score stages, as halves, for each of a
// tile's 8 tokens: 32 KB of threadgroup memory at most.
#define MAGMA_QSA_MAX_Q 2048
// The most query heads qsa_score keeps accumulators for, and its simdgroups per threadgroup, each
// scoring 32 pools (qsa_score) or 8 (qsa_score_1).
#define MAGMA_QSA_MAX_HEAD 4
#define MAGMA_QSA_NSG 8

// fa_gqa: the decode attention over a dense f16 cache with the MAGMA_FA_GQA_G query
// heads of each key and value head as the rows of one matrix tile, so a cached position is read
// once per key and value head, not once per query head. Query r (of n_q, one launch) has its heads
// q_row floats apart from the previous query's, q_stride floats apart from each other, and its mask
// row mask_row halves from the previous one; a cached position takes kv_row halves. It writes
// kernel_flash_attn_ext_vec's partial layout for MAGMA_FA_GQA_NWG workgroups, which
// kernel_flash_attn_ext_vec_reduce then reduces. fa_gqa_sparse walks query r's
// index list (r * idx_row entries in) instead of the positions 0 to n_kv - 1.
typedef struct {
    int32_t n_kv;      // positions (fa_gqa_sparse: list entries) walked, whole blocks of the vector kernel's 32
    int32_t n_head;
    int32_t q_stride;
    int32_t q_row;
    int32_t kv_row;
    int32_t mask_row;
    int32_t idx_row;   // fa_gqa_sparse: entries from one query's index list to the next
    float   scale;
    // fa_gqa_sparse_p: y times sigmoid of the gate, the D values after each query head
    int32_t gated;
} magma_kargs_fa_gqa;

#define MAGMA_FA_GQA_G 8     // query heads per key and value head: the tile's rows
#define MAGMA_FA_GQA_D 256   // values per head
#define MAGMA_FA_GQA_NWG 32  // workgroups along the cache: the reduction's one simdgroup lane each
// Simdgroups per threadgroup, sharing chunks of 8 positions each. Fixed, not chosen from the walk,
// so a query's sums do not depend on how far the launch walks (magma_k_flash_attn_steps, bit for bit).
#define MAGMA_FA_GQA_NSG 4
#define MAGMA_FA_GQA_C (8 * MAGMA_FA_GQA_NSG)  // positions per chunk
// Threadgroup bytes: the query rows as halves, the chunk's scores and the rescale diagonal.
#define MAGMA_FA_GQA_SHMEM \
    (MAGMA_FA_GQA_G * MAGMA_FA_GQA_D * 2 + \
     (MAGMA_FA_GQA_G * MAGMA_FA_GQA_C + MAGMA_FA_GQA_G * MAGMA_FA_GQA_G) * 4)
// The sparse kernels' (fa_gqa_sparse_t): the query rows as halves, two buffers of a chunk's scores and
// the rescale's factors a row.
#define MAGMA_FA_GQA_SPARSE_SHMEM \
    (MAGMA_FA_GQA_G * MAGMA_FA_GQA_D * 2 + \
     (2 * MAGMA_FA_GQA_G * MAGMA_FA_GQA_C + MAGMA_FA_GQA_G) * 4)

// The DFlash 2 drafter (dflash.metal). Heads of MAGMA_DF_HEAD values; the
// cached keys and values are halves, [slot][kv head][MAGMA_DF_HEAD] each, in a ring of slots.
#define MAGMA_DF_HEAD 128
#define MAGMA_DF_BLOCK 8      // rows of a draft: the anchor and 7 mask rows
// The attention's threadgroup: MAGMA_DF_ATTN_NSG simdgroups sharing its keys, serving
// MAGMA_DF_ATTN_GROUP query heads of one key head (a divisor of the query heads a key head serves,
// the drafter's 16 over 2). The heads' states live in registers: 8 heads cap the pipeline at 384
// threads on an M1 Pro (macOS 27.2's Metal compiler). Measured at a full window: 8 heads
// on 8 simdgroups 232 us a layer, 4 heads on 16 simdgroups 244.
#define MAGMA_DF_ATTN_NSG 8
#define MAGMA_DF_ATTN_GROUP 8
// The block's dynamic convolution over n channels of n_rows rows, stage 0 (prepare) or 1 (the
// residual's): y[r][c] = x[r][c] (base[stage][0][c] + d[r][2 stage][c / group]) + x[r - 1][c]
// (base[stage][1][c] + d[r][2 stage + 1][c / group]) for r > 0, plus res[r][c] when add. d rows
// hold 4 n_group values, [stage][tap][group].
typedef struct {
    int32_t n;
    int32_t n_rows;
    int32_t group;
    int32_t stage;
    int32_t add;
} magma_kargs_df_conv;

// Per row of a projection's output (row_stride floats each): the first n_q heads (queries) and the
// n_kv key heads at k_off each get RMS over the head times their norm weight, then NeoX RoPE at
// pos0 + row; queries go to q, [row][n_q][head] floats, keys and the n_kv value heads at v_off,
// copied, to the halves k and v at slot (pos0 + row) % slots when ring, else at slot row.
typedef struct {
    int32_t n_q;
    int32_t n_kv;
    int32_t row_stride;
    int32_t k_off;
    int32_t v_off;
    int32_t pos0;
    int32_t ring;
    int32_t slots;
    float   eps;
    float   theta;
} magma_kargs_df_qkv;

// The block's attention, query head h of row r against kv head h / (n_q / n_kv), a threadgroup
// serving MAGMA_DF_ATTN_GROUP query heads of one key head: the cached
// positions [lo, n_ctx) with lo = max(first, n_ctx + r + 1 - window), at slot position % slots,
// then the block's rows 0 to r. Output [row][n_q][head] floats.
typedef struct {
    int32_t n_q;
    int32_t n_kv;
    int32_t first;
    int32_t n_ctx;
    int32_t window;
    int32_t slots;
    float   scale;
} magma_kargs_df_attn;

// EXL3's 2-bit mcg product (exl3.metal): nrows rows of ncols values, both multiples
// of MAGMA_EXL3_TILE, stored as 16 x 16 tiles, tile row after tile row, each MAGMA_EXL3_TILE_WORDS
// 32-bit words; n_vec vectors of ncols floats in, of nrows out, each block of vectors contiguous.
// With a second stream (the residual proxy) a weight is w1 + scale2 * w2.
#define MAGMA_EXL3_TILE 16
#define MAGMA_EXL3_TILE_WORDS 16  // 256 weights at 2 bits
typedef struct {
    int32_t ncols;
    int32_t nrows;
    float   scale2;
} magma_kargs_exl3;

// A 128-point Sylvester Hadamard on each block of 128 values of n_vec vectors of n values, after a
// sign per value, scaled by 1/sqrt(128): EXL3's rotation on either side of a matrix.
typedef struct {
    int32_t n;
} magma_kargs_had128;

// A decode step's token and expert pairs grouped by expert (moe_runs.metal), so that an expert's
// weights are decoded once for the tokens that chose it.
#define MAGMA_MOE_RUN 8  // pairs an expert's weights serve once decoded, at most
// The kernels by run length: 1, 2, 3, 4, 5 to 6, 7 to 8 pairs.
#define MAGMA_MOE_CLASSES 6
#define MAGMA_MOE_CLASS(n) ((n) <= 4 ? (n) - 1 : ((n) + 3) / 2)
#define MAGMA_MOE_IDS 64  // a step's pairs, at most
typedef struct {
    int32_t expert, n;
    int32_t at[MAGMA_MOE_RUN];  // token * n_used + slot
} magma_moe_run;
// The head of the list: the indirect launches' threadgroups, of gate and up then of the down, and each
// class's first run; the runs follow in the order of their class.
typedef struct {
    uint32_t grid[2][MAGMA_MOE_CLASSES][3];
    int32_t  first[MAGMA_MOE_CLASSES];
    int32_t  pad[2];
} magma_moe_runs;
typedef struct {
    int32_t n_tok, n_used, n_expert;
    int32_t groups[2][2];  // threadgroups a run, of gate and up, of the down: of one pair, of more
} magma_kargs_moe_runs;
#define MAGMA_MOE_ROWS 128  // a shared expert's rows a threadgroup
#define MAGMA_MOE_TABLES (2*IQR_SMEM_IQ2_XS)  // bytes of its tables, whose values are halves, the sums after them
typedef struct {
    int32_t ncols, nrows;
    int32_t n_used, n_slot;
    int32_t cls;  // the runs a launch takes
    int32_t pad;
    uint64_t expert_bytes;
} magma_kargs_moe_shared;

// The routed experts from EXL3's codes (moe_exl3.metal), every matrix's sides multiples of
// MAGMA_EXL3_ROWS, the threadgroup's rows: a whole Hadamard block.
#define MAGMA_EXL3_ROWS 128
typedef struct {
    int32_t ncols, nrows;
    int32_t n_used, n_expert;
    int32_t n_slot;
    int32_t cls;      // the runs a launch takes
    uint64_t words;   // 32-bit words from a slot of a pool to the next
} magma_kargs_exl3_id;

// The output head behind 1-bit codes (headscreen.metal): nt inputs of MAGMA_HS_DIM values, the best
// kth scores of each wanted exact. The rows go in n_chunk chunks of MAGMA_HS_CHUNK, a seed is the
// best estimate of per_seed of them; the list holds cap rows, an input's pick goes at best_stride
// int32s from the last one's, and eps is the error sizes a row's estimate is raised by.
#define MAGMA_HS_DIM 2048
#define MAGMA_HS_BITS 4         // of a rounded input's value, the sign's included
#define MAGMA_HS_ROUNDS 3       // of signs and a Hadamard transform, the rotation
#define MAGMA_HS_CHUNK 256      // headscreen_scan's threadgroup
#define MAGMA_HS_MAX_CHUNKS 1024  // headscreen_floor's threadgroup, a thread a seed
#define FC_HEADSCREEN_NT 1700
typedef struct {
    int32_t n_vocab;
    int32_t nt;
    int32_t kth;
    int32_t n_chunk;
    int32_t n_seed;
    int32_t per_seed;
    int32_t cap;
    int32_t best_stride;
    float   eps;
} magma_kargs_headscreen;

// A rounded input: a row's estimate is (step2 * the values under the row's code's ones - sum) *
// the row's scale + base, the mean row's score; add times the row's err raises it by eps error
// sizes. The values as bit planes, the last the sign's.
typedef struct {
    float    step2, base, add, sum;
    uint32_t planes[MAGMA_HS_BITS][MAGMA_HS_DIM/32];
} magma_hs_query;

#endif
