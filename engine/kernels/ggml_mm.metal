// llama.cpp's Metal matrix-matrix kernels for the batched prompt: the product of a
// weight matrix of one of the weight types of Ornith and Qwen4 by a block of token vectors, and the
// gathered expert product of a block of tokens, each token routed to n_used experts. Copied from
// llama.cpp at commit d7b28968306207fd176e7ff10796ccb6be607865, function bodies unchanged except as listed:
//   ggml/src/ggml-metal/kernels/dequantize.h   QK_NL, dequantize_f32, bf16, q4_0, q8_0, get_scale_min_k4_just2,
//       q4_K, q5_K, q6_K, iq2_xs, iq3_xxs, iq4_xs (lines 13, 15-19, 37-40, 274-290, 468-480, 572-575,
//       577-650, 677-723, 845-863); iq2_xxs, iq2_s, iq1_s, iq1_m for GSQ-RCO's experts
//       (lines 652-675, 750-815; their blocks and grids from ggml_iq1_iq2.metal and
//       iq1_iq2_tables.h); q2_K for QUASAR's (lines 524-541)
//   ggml/src/ggml-metal/kernels/mul_mm.metal   the FC constants, the simdgroup kernel_mul_mm (the
//       branch without GGML_METAL_HAS_TENSOR), kernel_mul_mm_id_map0, kernel_mul_mm_id without its
//       tensor branches, and the instantiations (lines 4-10, 148-366, 506-648, 688-1027, 1033-1058,
//       1059-1061, 1063, 1098-1113, 1121, 1124, 1127-1130, 1132; Q4_0's, lines 1044 and
//       1109; Q2_K's, lines 1050, 1119 and 1151)
// Changes: only the instantiations this engine uses are kept (map0 for 1 to 8 experts per token,
// the counts under 8 for --experts, instantiated here whether upstream has them or not; the
// gathered product for the expert types, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_XS, Q4_0, and GSQ-RCO's IQ2_XXS,
// IQ2_S, IQ1_S and IQ1_M, Q4_K of its MTP layer, and QUASAR's Q2_K); the bf16 ones
// are compiled unconditionally (upstream under GGML_METAL_HAS_BF16, set on the M1 Pro); the
// bf16 product stages its inputs as bfloat like upstream, so batched BF16 products carry the
// inputs' bf16 rounding (about 6e-3 relative, against about 1e-3 for the half staging of the other
// types; measured on Qwen4's output_hc_up); kernel_mul_mm_bf16_f32_as_f32 (magma's)
// stages a BF16 matrix and its inputs as half like the F32 kernel, for the routers'
// BF16 copies of F32 values; the mul_mm_id typedef is taken from the iq2_xs
// instantiation (upstream from f32, not carried); kernel_mul_mm_id takes the expert cache's slot
// table (src/experts.h) after its ids, reads the slot of each tile's expert from it and multiplies
// the matrix in that slot of the pool, args.ne02 holding the pool's slots (upstream: ne02 is unused
// there); a slot outside [0, ne02) leaves the expert's rows unwritten; each simdgroup of
// kernel_mul_mm_id neither loads nor multiplies its blocks of 8 entries past the tile's count
// (upstream multiplies all 32), the kept blocks' products unchanged. dequantize_iq2_xs computes
// each group's 8th sign as the parity of its 7 stored ones instead of reading ksigns_iq2xs (the
// table's own rule), the same values. dequantize_q4_K divides the scale of the high
// nibbles by 16.f, as dequantize_q5_K does (upstream 16.h: a half division, which rounds the scale
// to a subnormal half when d < 2^-10, as in Ornith's Q4_K matrices); dequantize_q4_0 does the same
// for the same reason (upstream xb->d / 16.h). dequantize_q4_K and dequantize_q5_K read their 16
// codes (and Q5_K's 16 high-bit bytes) in one 16-byte load each and convert 4 codes an operation,
// the same values (upstream a byte a code); the loader (src/gguf.c) rejects a file aligned under
// 16 bytes. kernel_mul_mm_id_map0 is rewritten over chunks of tokens on
// as many threadgroups, after a counting kernel of its own, kernel_mul_mm_id_map0_count, with the
// prefix sums in simdgroups; its tile list and entries are upstream's, but for each expert's padding
// entry, left unwritten (upstream stores there a dummy value no product reads); out-of-range ids
// match no expert, as upstream's -1. kernel_mul_mm8 (magma's)
// is kernel_mul_mm on a tile of 8 vectors, its own instantiations after kernel_mul_mm's.
// kernel_mul_mm_id_swiglu (magma's) is kernel_mul_mm_id's gate and up
// products and swiglu in one launch, on the shape of Splash's expert tile. The block types, the bfloat
// matrix types, kvalues_iq4nl_f, the IQ tables, dequantize_iq3_s and FOR_UNROLL come from
// ggml.metal and iq_tables.h, compiled before this file.
// Host side: the constants FC_mul_mm_* are set per pipeline and the grid is llama.cpp's
// (src/kernels.c).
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
#include <metal_stdlib>
using namespace metal;

#define QK_NL 16 // shared by mul_mm and get_rows_q instantiations

// NOTE: this is not dequantizing - we are simply fitting the template
template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_bf16(device const bfloat4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    device const packed_char4 * qs = (device const packed_char4 *) xb->qs;
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        reg_f[i] = float4(qs[4*il + i]) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q4_0(device const block_q4_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 1);
    const float d1 = il ? (xb->d / 16.f) : xb->d;
    const float d2 = d1 / 256.f;
    const float md = -8.h * xb->d;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        reg_f[i/2][2*(i%2) + 0] = d1 * (qs[i] & mask0) + md;
        reg_f[i/2][2*(i%2) + 1] = d2 * (qs[i] & mask1) + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q2_K(device const block_q2_K *xb, short il, thread type4x4 & reg) {
    const float d = xb->d;
    const float min = xb->dmin;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    float dl, ml;
    uint8_t sc = xb->scales[il];

    q = q + 32*(il/8) + 16*(il&1);
    il = (il/2)%4;

    half  coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    uchar mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl = d * (sc & 0xF) * coef, ml = min * (sc >> 4);
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
    }
}

static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

// magma: the scale and min of 32-value group g of a Q4_K or Q5_K block from its 16-byte head (d and
// dmin in hd.x, scales[0..11] in hd.y, hd.z and hd.w), get_scale_min_k4_just2's values by shifts
static inline uchar2 k4_scale_min(uint4 hd, short g) {
    if (g < 4) {
        const uint sh = 8*g;
        return uchar2((hd.y >> sh) & 63, (hd.z >> sh) & 63);
    }
    const uint sh = 8*(g - 4), w = hd.w >> sh;
    return uchar2((w & 0xF) | (((hd.y >> sh) >> 6) & 3) << 4, ((w >> 4) & 0xF) | (((hd.z >> sh) >> 6) & 3) << 4);
}

template <typename type4x4>
void dequantize_q4_K(device const block_q4_K * xb, short il, thread type4x4 & reg) {
    device const uchar * q = xb->qs;

    // the head in one 16-byte load: a block is 144 bytes, aligned as its codes are (below)
    const uint4 hd = *((device const uint4 *) xb);
    const uchar2 sc = k4_scale_min(hd, il/2);
    q = q + (il/4) * 32 + 16 * (il&1);
    il = il & 3;
    const half dh = as_type<half>(ushort(hd.x & 0xFFFF));
    const float d   = il < 2 ? dh : dh / 16.f;
    const float min = as_type<half>(ushort(hd.x >> 16));
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    // The 16 codes in one 16-byte load, as 4 codes an operation. q is 16-byte aligned: a block is 144
    // bytes with its codes from byte 16, and the loader rejects a file whose tensors could start off
    // a 16-byte boundary.
    const uint mask = il < 2 ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
    const uint4 w = *((device const uint4 *) q);
    float4x4 reg_f;
    for (int i = 0; i < 4; ++i) {
        reg_f[i] = dl * float4(as_type<uchar4>(w[i] & mask)) - ml;
    }
    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q5_K(device const block_q5_K *xb, short il, thread type4x4 & reg) {
    device const uint8_t * q  = xb->qs;
    device const uint8_t * qh = xb->qh;

    // the head in one 16-byte load, as dequantize_q4_K's
    const uint4 hd = *((device const uint4 *) xb);
    const uchar2 sc = k4_scale_min(hd, il/2);
    q  = q + 32 * (il/4) + 16 * (il&1);
    qh = qh + 16 * (il&1);
    uint8_t ul = 1 << (il/2);
    il = il & 3;
    const half dh = as_type<half>(ushort(hd.x & 0xFFFF));
    const float d = il < 2 ? dh : dh / 16.f;
    const float min = as_type<half>(ushort(hd.x >> 16));
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    // As dequantize_q4_K, 16-byte loads: a block is 176 bytes, its high bits from byte 16 and its codes
    // from byte 48.
    const uint   mask   = il<2 ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
    const uint   hmask  = ul * 0x01010101u;
    const float4 qh_val = il<2 ? 16.f : 256.f;
    const uint4 w  = *((device const uint4 *) q);
    const uint4 wh = *((device const uint4 *) qh);
    float4x4 reg_f;
    for (int i = 0; i < 4; ++i) {
        const float4 h = select(float4(0.f), qh_val, as_type<uchar4>(wh[i] & hmask) != uchar4(0));
        reg_f[i] = dl * (float4(as_type<uchar4>(w[i] & mask)) + h) - ml;
    }
    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q6_K(device const block_q6_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *)xb->ql;
    device const uint16_t * qh = (device const uint16_t *)xb->qh;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = dl0 *  ((half)(q & 0xFF))       - ml;
        reg[i][1] = dl1 * ((float)(q & 0xFF00))     - ml;
        reg[i][2] = dl2 * ((float)(q & 0xFF0000))   - ml;
        reg[i][3] = dl3 * ((float)(q & 0xFF000000)) - ml;
    }
}

template <typename type4x4>
void dequantize_iq2_xs(device const block_iq2_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    FOR_UNROLL (short h = 0; h < 2; h++) {
        const uint q = q2[2*il+h];
        // ksigns_iq2xs[s7] computed: the 7 stored sign bits and their parity as the 8th
        const uint s7 = q >> 9;
        const uint signs = s7 | ((popcount(s7) & 1u) << 7);
        constant uint8_t * grid = (constant uint8_t *)(iq2xs_grid + (q & 511));
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            reg[2*h + i/4][i%4] = dl * (float)grid[i] * ((signs >> i) & 1u ? -1.f : 1.f);
        }
    }
}

template <typename type4x4>
void dequantize_iq3_xxs(device const block_iq3_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * q3 = xb->qs + 8*ib32;
    device const uint16_t * gas = (device const uint16_t *)(xb->qs + QK_K/4) + 2*ib32;
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float dl = d * (0.5f + (aux32 >> 28)) * 0.5f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+0]);
    constant uint8_t * grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+1]);
    uint8_t signs = ksigns_iq2xs[(aux32 >> 14*il) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f);
        reg[1][i] = dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f);
    }
    grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+2]);
    grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+3]);
    signs = ksigns_iq2xs[(aux32 >> (14*il+7)) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f);
        reg[3][i] = dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f);
    }
}

template <typename type4x4>
void dequantize_iq4_xs(device const block_iq4_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint32_t * q4 = (device const uint32_t *)xb->qs + 4*ib32;
    const int ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
    const float d = (float)xb->d * (ls - 32);
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = (q4[i] >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = d * kvalues_iq4nl_f[q8[0]];
        reg[i][1] = d * kvalues_iq4nl_f[q8[1]];
        reg[i][2] = d * kvalues_iq4nl_f[q8[2]];
        reg[i][3] = d * kvalues_iq4nl_f[q8[3]];
    }
}

template <typename type4x4>
void dequantize_iq2_xxs(device const block_iq2_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    // each block of 32 needs 2 uint32_t's for the quants & scale, so 4 uint16_t's.
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const uint32_t aux32_g = q2[0] | (q2[1] << 16);
    const uint32_t aux32_s = q2[2] | (q2[3] << 16);
    thread const uint8_t * aux8 = (thread const uint8_t *)&aux32_g;
    const float dl = d * (0.5f + (aux32_s >> 28)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+0]);
    uint8_t signs = ksigns_iq2xs[(aux32_s >> 14*il) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
    grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+1]);
    signs = ksigns_iq2xs[(aux32_s >> (14*il+7)) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
}

template <typename type4x4>
void dequantize_iq2_s(device const block_iq2_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * signs = qs + QK_K/8;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[0] | ((qh << 8) & 0x300)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[1] | ((qh << 6) & 0x300)));
    for (int i = 0; i < 8; ++i) {
        reg[i/4+0][i%4] = dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i]);
        reg[i/4+2][i%4] = dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i]);
    }
}

template <typename type4x4>
void dequantize_iq1_s(device const block_iq1_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    const float d = xb->d;
    device const uint8_t  * qs = xb->qs + 4*ib32 + 2*il;
    device const uint16_t * qh = xb->qh;
    const float dl = d * (2*((qh[ib32] >> 12) & 7) + 1);
    const float ml = dl * (qh[ib32] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA);
    const uint16_t h = qh[ib32] >> 6*il;
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((h << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((h << 5) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * (grid1[i] & 0xf) + ml;
        reg[1][i] = dl * (grid1[i] >>  4) + ml;
        reg[2][i] = dl * (grid2[i] & 0xf) + ml;
        reg[3][i] = dl * (grid2[i] >>  4) + ml;
    }
}

template <typename type4x4>
void dequantize_iq1_m(device const block_iq1_m * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    device const uint16_t * sc = (device const uint16_t *)xb->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = scale.f16;

    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * qh = xb->qh + 2*ib32 + il;

    const float dl  = d * (2*((sc[ib32/2] >> (6*(ib32%2)+3*il)) & 7) + 1);
    const float ml1 = dl * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    const float ml2 = dl * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * (grid1[i] & 0xf) + ml1;
        reg[1][i] = dl * (grid1[i] >>  4) + ml1;
        reg[2][i] = dl * (grid2[i] & 0xf) + ml2;
        reg[3][i] = dl * (grid2[i] >>  4) + ml2;
    }
}

constant bool FC_mul_mm_bc_inp [[function_constant(FC_MUL_MM + 0)]];
constant bool FC_mul_mm_bc_out [[function_constant(FC_MUL_MM + 1)]];
constant short FC_mul_mm_ne12  [[function_constant(FC_MUL_MM + 2)]];
constant short FC_mul_mm_ne13  [[function_constant(FC_MUL_MM + 3)]];
constant short FC_mul_mm_r2    [[function_constant(FC_MUL_MM + 4)]];
constant short FC_mul_mm_r3    [[function_constant(FC_MUL_MM + 5)]];
constant int32_t FC_mul_mm_id_map0_ne02 [[function_constant(FC_MUL_MM + 7)]];

template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename S1, typename S1_2x4, typename S1_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

// magma's: kernel_mul_mm with a tile of 8 token vectors instead of 32, for a
// verified step of up to 8 rows. Each simdgroup takes 16 of the 64 matrix rows against the 8 vectors.
// The weights are dequantized, the vectors rounded and the 8x8 products accumulated in the same
// order as kernel_mul_mm's, so every output equals kernel_mul_mm's for the same row and vector bit
// for bit, a quarter of its simdgroup products and vector loads spared. Rows are a multiple of 32
// values (no input bounds checks) and there is one matrix (no broadcast dimensions).
template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename S1, typename S1_2x4, typename S1_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm8(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

    constexpr int NR0 = 64;
    constexpr int NR1 = 8;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // as kernel_mul_mm: each thread dequantizes 16 values of row lr0 a step
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short il0 = (tiitg % NL0);

    short il = il0;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0)) + il0/nl;

    // the first NR1*NL1 threads load 8 values of vector lr1 a step, the others none
    const bool  ld1 = tiitg < NR1*NL1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;
    const short iy  = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1 + args.nb11*(r1 + lr1) + args.nb10*iy);

    S0_8x8 ma[2];
    S1_8x8 mb;

    simdgroup_float8x8 mc[2];

    for (short i = 0; i < 2; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        S0_4x4 temp_a;
        dequantize_func(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short i = 0; i < 16; i++) {
            const short sx = 2*il0 + i/8;
            const short sy = (tiitg/NL0)/8;

            const short lx = (tiitg/NL0)%8;
            const short ly = i%8;

            const short ib = 8*sx + sy;

            *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
        }

        if (ld1) {
            // block sx of sb holds the 8 vectors' values sx*8 to sx*8 + 7 of this step
            const short sx = (tiitg%NL1);
            const short ly = (tiitg/NL1)%8;

            *(threadgroup S1_2x4 *)(sb + 64*sx + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // simdgroup sgitg: row blocks 2*sgitg and 2*sgitg + 1 of the tile's 8
        threadgroup const S0 * lsma = (sa + 2*64*sgitg);
        threadgroup const S1 * lsmb = sb;

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            simdgroup_load(mb, lsmb, 8, 0, false);

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++){
                simdgroup_multiply_accumulate(mc[i], mb, ma[i], mc[i]);
            }

            lsma += 8*64;
            lsmb += 64;
        }
    }

    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        device float * C = (device float *) dst + (r0 + 16*sgitg) + r1*args.ne0;

        for (short i = 0; i < 2; i++) {
            simdgroup_store(mc[i], C + 8*i, args.ne0, 0, false);
        }
    } else {
        // a tile past the matrix's rows or the vectors: through threadgroup memory, then only the
        // outputs that exist
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 16*sgitg;

        for (short i = 0; i < 2; i++) {
            simdgroup_store(mc[i], temp_str + 8*i, NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short j = 0; j < nr1; j++) {
            device float * D = (device float *) dst + r0 + (r1 + j)*args.ne0;
            threadgroup float * C = ((threadgroup float *) shmem) + j*NR0;
            for (short i = tiitg; i < nr0; i += NR0*2) {
                D[i] = C[i];
            }
        }
    }
}

// magma: the weight stage of mm64_tile and kernel_mul_mm_id, a step's 32 values of the tile's 64
// rows value by value: value k of tile row r at k*MM_SA_LD + MM_SA_PAD*(k/16) + r. A thread stores
// values 16*(tiitg%2) to 16*(tiitg%2) + 15 of tile row tiitg/2, so one store of a simdgroup writes
// value i of 16 rows and value 16 + i of the same rows, two runs of 32 bytes 2,368 bytes apart,
// on distinct banks; the 8 rows of an 8x8 load start 144 bytes apart, on distinct banks too.
// kernel_mul_mm's blocked layout puts a store's 32 halves on 4 banks. MM64_SHMEM (kernels.c)
// holds the stage's 2,336 halves and the vectors' 4,096 bytes.
#define MM_SA_LD  72
#define MM_SA_PAD 32

// magma: kernel_mul_mm with a tile of 64 token vectors instead of 32, for a batched prompt's dense
// products. The tile's rows are dequantized once for twice the vectors, and each simdgroup takes 32
// of the 64 matrix rows against 32 of the vectors. Every 8x8 product takes the same rows, vectors
// and K slice as kernel_mul_mm's and accumulates in the same order, so every output equals
// kernel_mul_mm's for the same row and vector bit for bit. Rows are a multiple of 32 values (no
// input bounds checks) and there is one matrix (no broadcast dimensions).
//
// mm64_tile is the tile's whole product, shared with kernel_mul_mm64_hc_mixed (ops.metal), whose
// tile rows are not consecutive matrix rows: xrow is the matrix row this thread dequantizes, the
// one of tile row tiitg/2; the tile's vectors are r1 to r1 + nr1 - 1. On return simdgroup sgitg's
// mc[i] holds tile rows 32*(sgitg%2) + 8*(i%4) and vectors 32*(sgitg/2) + 8*(i/4), 8 of each.
template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename S1, typename S1_2x4, typename S1_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
inline void mm64_tile(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * xrow,
        device const char * src1,
        threadgroup  char * shmem,
        int r1, short nr1,
        ushort tiitg, ushort sgitg,
        thread simdgroup_float8x8 * mc) {

    constexpr int NK  = 32;
    constexpr int NL1 = NK/8;

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + (NK*MM_SA_LD + MM_SA_PAD)*sizeof(S0));

    // as kernel_mul_mm: each thread dequantizes 16 values of its row a step, tile row tiitg/2,
    // values 16*(tiitg%2) to 16*(tiitg%2) + 15
    const short il0 = tiitg%2;
    const short sr0 = tiitg/2;

    short il = il0;

    device const block_q * x = (device const block_q *)xrow + il0/nl;

    // each thread loads 8 values a step of vectors lr1 and lr1 + 32, a vector past the last
    // repeating the last
    const short v1  = (short)tiitg/NL1;
    const short lr1 = v1      < nr1 ? v1      : nr1 - 1;
    const short lr2 = v1 + 32 < nr1 ? v1 + 32 : nr1 - 1;
    const short iy  = 8*(tiitg % NL1);

    device const T1 * y  = (device const T1 *)(src1 + args.nb11*(r1 + lr1) + args.nb10*iy);
    device const T1 * y2 = (device const T1 *)(src1 + args.nb11*(r1 + lr2) + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[4];

    for (short i = 0; i < 16; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        S0_4x4 temp_a;
        dequantize_func(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short i = 0; i < 16; i++) {
            *(sa + (16*il0 + i)*MM_SA_LD + MM_SA_PAD*il0 + sr0) = temp_a[i/4][i%4];
        }

        {
            // block 8*sx + sy of sb holds vectors sy*8 to sy*8 + 7, values sx*8 to sx*8 + 7 of this step
            const short sx = (tiitg%NL1);
            const short sy = v1/8;
            const short ly = v1%8;

            *(threadgroup S1_2x4 *)(sb + 64*(8*sx + sy)     + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
            *(threadgroup S1_2x4 *)(sb + 64*(8*sx + sy + 4) + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y2));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y  += NK;
        y2 += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // simdgroup sgitg: tile rows 32*(sgitg%2) to 32*(sgitg%2) + 31, vector blocks 4*(sgitg/2) to
        // 4*(sgitg/2) + 3
        threadgroup const S0 * lsma = (sa + 32*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 4*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 8*ik*MM_SA_LD + MM_SA_PAD*(ik/2) + 8*i, MM_SA_LD, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 16; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsmb += 8*64;
        }
    }
}

template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename S1, typename S1_2x4, typename S1_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm64(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    constexpr int NR0 = 64;
    constexpr int NR1 = 64;

    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // tile row tiitg/2, a row past the matrix repeating the last
    const short lr0 = ((short)tiitg/2) < nr0 ? ((short)tiitg/2) : nr0 - 1;

    simdgroup_float8x8 mc[16];

    mm64_tile<S0, S0_4x4, S0_8x8, S1, S1_2x4, S1_8x8, block_q, nl, dequantize_func, T0, T0_4x4, T1, T1_2x4>(
            args, src0 + args.nb01*(r0 + lr0), src1, shmem, r1, nr1, tiitg, sgitg, mc);

    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        device float * C = (device float *) dst + (r0 + 32*(sgitg & 1)) + (r1 + 32*(sgitg >> 1))*args.ne0;

        for (short i = 0; i < 16; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // a tile past the matrix's rows or the vectors: through threadgroup memory, then only the
        // outputs that exist
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg & 1) + (32*(sgitg >> 1))*NR0;

        for (short i = 0; i < 16; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short j = 0; j < nr1; j++) {
            device float * D = (device float *) dst + r0 + (r1 + j)*args.ne0;
            threadgroup float * C = ((threadgroup float *) shmem) + j*NR0;
            for (short i = tiitg; i < nr0; i += 128) {
                D[i] = C[i];
            }
        }
    }
}

// The expert id map, magma's: a threadgroup a chunk of MM_ID_MAP_CHUNK
// tokens, and within it thread (q, ide) owns expert ide over the q-th of nq contiguous ranges of the
// chunk, the experts in whole simdgroups (ner threads) and nq*ner threads. With more than one chunk,
// kernel_mul_mm_id_map0_count first writes the entries a chunk and expert to cnts.
constant constexpr int MM_ID_MAP_CHUNK = 128; // must match MM_ID_MAP_CHUNK of src/kernels.c

// stages the ids of token tok: 0xFFFF marks a skipped or out-of-range slot, it never matches an
// expert since ne02 fits in a threadgroup
template<short ne20>
static inline void mm_id_map_stage(device const char * src2, uint64_t nb21, int tok, int ne02, threadgroup uint16_t * dst) {
    device const int32_t * src2_i32 = (device const int32_t *) (src2 + tok*nb21);

    FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
        const int32_t id = src2_i32[i20];
        dst[i20] = (uint32_t) id < (uint32_t) ne02 ? (uint16_t) id : 0xFFFF;
    }
}

// the entries of expert ide over tokens [r0, r1), a range of at most nr tokens: every occurrence of
// the expert within the ids is an entry (duplicate ids produce multiple entries for the same token);
// every thread of the threadgroup calls it with the same nr, for its barriers
template<short ne20>
static inline uint32_t mm_id_map_count(device const char * src2, uint64_t nb21, int r0, int r1, int nr, int ne02,
        int ner, int ide, threadgroup uint16_t * sidq) {
    uint32_t n = 0;

    for (int i = 0; i < nr; i += ner) {
        if (r0 + i + ide < r1) {
            mm_id_map_stage<ne20>(src2, nb21, r0 + i + ide, ne02, sidq + ide*ne20);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < ner; t++) {
            if (r0 + i + t >= r1) {
                break;
            }

            threadgroup const uint16_t * sids_t = sidq + t*ne20;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                n += sids_t[i20] == ide;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    return n;
}

template<short ne20> // n_expert_used
kernel void kernel_mul_mm_id_map0_count(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device  const char * src2,
        device    uint32_t * cnts,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort   ntg[[threads_per_threadgroup]]) {
    const int ne02 = FC_mul_mm_id_map0_ne02;
    const int ner  = (ne02 + 31)/32*32;
    const int nq   = ntg/ner;
    const int q    = tpitg/ner;
    const int ide  = tpitg%ner;
    const int t0   = tgpig*MM_ID_MAP_CHUNK;
    const int t1   = min(t0 + MM_ID_MAP_CHUNK, args.ne21);
    const int nr   = (t1 - t0 + nq - 1)/nq; // tokens a range
    const int r0   = t0 + q*nr;

    threadgroup uint32_t * cnt  = (threadgroup uint32_t *) (shmem);
    threadgroup uint16_t * sids = (threadgroup uint16_t *) (cnt + ntg);

    cnt[tpitg] = mm_id_map_count<ne20>(src2, args.nb21, r0, min(r0 + nr, t1), nr, ne02, ner, ide, sids + q*ner*ne20);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (q == 0 && ide < ne02) {
        uint32_t n = 0;
        for (int k = 0; k < nq; ++k) {
            n += cnt[k*ner + ide];
        }
        cnts[tgpig*ne02 + ide] = n;
    }
}

template<short ne20> // n_expert_used
kernel void kernel_mul_mm_id_map0(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device  const char * src2,
        device        char * htpe,
        device        char * hids,
        device const uint32_t * cnts,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint   tgpig[[threadgroup_position_in_grid]],
        uint    ntgs[[threadgroups_per_grid]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort   ntg[[threads_per_threadgroup]]) {
    const int ne02 = FC_mul_mm_id_map0_ne02;
    const int ner  = (ne02 + 31)/32*32;
    const int nq   = ntg/ner;
    const int q    = tpitg/ner;
    const int ide  = tpitg%ner;
    const int t0   = tgpig*MM_ID_MAP_CHUNK;
    const int t1   = min(t0 + MM_ID_MAP_CHUNK, args.ne21);
    const int nr   = (t1 - t0 + nq - 1)/nq; // tokens a range
    const int r0   = t0 + q*nr;
    const int r1   = min(r0 + nr, t1);

    // per range and expert: entry count (pass 1); per expert: base offset of the chunk's entries (pass 2)
    threadgroup uint32_t * cnt = (threadgroup uint32_t *) (shmem);
    threadgroup uint32_t * bas = cnt + nq*ner;

    // staging of the ids of ner tokens a range
    threadgroup uint16_t * sids = (threadgroup uint16_t *) (bas + ner);
    threadgroup uint16_t * sidq = sids + q*ner*ne20;

    // pass 1: the entries of this expert and range
    cnt[q*ner + ide] = mm_id_map_count<ne20>(src2, args.nb21, r0, r1, nr, ne02, ner, ide, sidq);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // exclusive prefix sums over the experts, by the threads of the first range, a simdgroup
    // level then a level over the simdgroup totals: the entries of an expert start at bas[ide]
    // (every slice is padded by one entry), and its entry tile descriptors of kernel_mul_mm_id,
    // (expert, first entry, valid rows) per tile, follow those of the earlier experts
    constexpr uint32_t NTILE = 32; // must match NR1 of kernel_mul_mm_id

    threadgroup uint32_t * sge = (threadgroup uint32_t *) (sids + ntg*ne20); // entries a simdgroup
    threadgroup uint32_t * sgt = sge + 32;                                   // tiles a simdgroup

    const ushort sl = tpitg%32;
    const ushort sg = tpitg/32;

    uint32_t n   = 0; // the expert's entries over all the chunks
    uint32_t pre = 0; // the expert's entries of the earlier chunks
    uint32_t nt  = 0;
    uint32_t eb  = 0;
    uint32_t tb  = 0;

    if (q == 0) {
        if (ntgs == 1) {
            for (int k = 0; k < nq; ++k) {
                n += cnt[k*ner + ide];
            }
        } else if (ide < ne02) {
            for (uint c = 0; c < ntgs; ++c) {
                const uint32_t v = cnts[c*ne02 + ide];

                n   += v;
                pre += c < tgpig ? v : 0;
            }
        }
        nt = (n + NTILE - 1)/NTILE;

        const uint32_t n1 = ide < ne02 ? n + 1 : 0;

        eb = simd_prefix_exclusive_sum(n1);
        tb = simd_prefix_exclusive_sum(nt);

        if (sl == 31) {
            sge[sg] = eb + n1;
            sgt[sg] = tb + nt;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const uint32_t e = sl < ner/32 ? sge[sl] : 0;
        const uint32_t t = sl < ner/32 ? sgt[sl] : 0;

        const uint32_t es = simd_prefix_exclusive_sum(e);
        const uint32_t ts = simd_prefix_exclusive_sum(t);

        simdgroup_barrier(mem_flags::mem_threadgroup);

        sge[sl] = es;
        sgt[sl] = ts;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (q == 0) {
        device uint32_t * tpe_u32 = (device uint32_t *) (htpe);

        eb += sge[sg];
        tb += sgt[sg];

        if (ide < ne02) {
            bas[ide] = eb + pre;
        }

        if (tgpig == 0) {
            for (uint32_t k = 0; k < n; k += NTILE) {
                tpe_u32[1 + 3*tb    ] = ide;
                tpe_u32[1 + 3*tb + 1] = eb + k;
                tpe_u32[1 + 3*tb + 2] = n - k < NTILE ? n - k : NTILE;

                tb++;
            }

            if (ide == ner - 1) {
                tpe_u32[0] = tb;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // pass 2: write the entries of this expert and range into its slice of the compact list,
    // after the earlier chunks' and ranges' entries
    device int32_t * ids_i32 = (device int32_t *) (hids);

    uint32_t ient = ide < ne02 ? bas[ide] : 0;
    for (int k = 0; k < q; ++k) {
        ient += cnt[k*ner + ide];
    }

    for (int i = 0; i < nr; i += ner) {
        if (r0 + i + ide < r1) {
            mm_id_map_stage<ne20>(src2, args.nb21, r0 + i + ide, ne02, sidq + ide*ne20);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < ner; t++) {
            if (r0 + i + t >= r1) {
                break;
            }

            const int i21 = r0 + i; // the token is i21 + t
            threadgroup const uint16_t * sids_t = sidq + t*ne20;

            short first = -1;
            short n_ents = 0;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const short hit = sids_t[i20] == ide;

                first = hit && first < 0 ? i20 : first;
                n_ents += hit;
            }

            // a store only on a hit: the padding entry of the slice stays unwritten, and
            // kernel_mul_mm_id reads only the valid rows of a tile
            if (first >= 0) {
                ids_i32[ient] = (i21 + t)*ne20 + first;
            }

            if (n_ents > 1) {
                // duplicate ids: the remaining matches of this token
                short j = 1;

                FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                    if (sids_t[i20] == ide && i20 != first) {
                        ids_i32[ient + j] = (i21 + t)*ne20 + i20;
                        j += 1;
                    }
                }
            }

            ient += n_ents;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

typedef decltype(kernel_mul_mm_id_map0<8>) kernel_mul_mm_id_map0_t;

template [[host_name("kernel_mul_mm_id_map0_ne20_1" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<1>;
template [[host_name("kernel_mul_mm_id_map0_ne20_2" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<2>;
template [[host_name("kernel_mul_mm_id_map0_ne20_3" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<3>;
template [[host_name("kernel_mul_mm_id_map0_ne20_4" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<4>;
template [[host_name("kernel_mul_mm_id_map0_ne20_5" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<5>;
template [[host_name("kernel_mul_mm_id_map0_ne20_6" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<6>;
template [[host_name("kernel_mul_mm_id_map0_ne20_7" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<7>;
template [[host_name("kernel_mul_mm_id_map0_ne20_8" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<8>;

typedef decltype(kernel_mul_mm_id_map0_count<8>) kernel_mul_mm_id_map0_count_t;

template [[host_name("kernel_mul_mm_id_map0_count_ne20_1")]] kernel kernel_mul_mm_id_map0_count_t kernel_mul_mm_id_map0_count<1>;
template [[host_name("kernel_mul_mm_id_map0_count_ne20_2")]] kernel kernel_mul_mm_id_map0_count_t kernel_mul_mm_id_map0_count<2>;
template [[host_name("kernel_mul_mm_id_map0_count_ne20_3")]] kernel kernel_mul_mm_id_map0_count_t kernel_mul_mm_id_map0_count<3>;
template [[host_name("kernel_mul_mm_id_map0_count_ne20_4")]] kernel kernel_mul_mm_id_map0_count_t kernel_mul_mm_id_map0_count<4>;
template [[host_name("kernel_mul_mm_id_map0_count_ne20_5")]] kernel kernel_mul_mm_id_map0_count_t kernel_mul_mm_id_map0_count<5>;
template [[host_name("kernel_mul_mm_id_map0_count_ne20_6")]] kernel kernel_mul_mm_id_map0_count_t kernel_mul_mm_id_map0_count<6>;
template [[host_name("kernel_mul_mm_id_map0_count_ne20_7")]] kernel kernel_mul_mm_id_map0_count_t kernel_mul_mm_id_map0_count<7>;
template [[host_name("kernel_mul_mm_id_map0_count_ne20_8")]] kernel kernel_mul_mm_id_map0_count_t kernel_mul_mm_id_map0_count<8>;

template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm_id(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device const int32_t * slots,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    // the weights staged as mm64_tile's (MM_SA_LD); the 8,192 bytes of kernels.c hold them, the
    // vectors' 2,048 bytes and the 64 by 32 results
    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + (32*MM_SA_LD + MM_SA_PAD)*sizeof(S0));

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int tile = tgpig.x; // entry tile, described by the prepass
    const int r0   = tgpig.y*NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    // the prepass emits one (expert, first entry, valid rows) descriptor per tile that has
    // work - the grid is sized by a static upper bound, so the tail early exits
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    // this engine: the expert's matrix is the one in its slot of the pool; a slot out of range (an
    // expert not cached) leaves the expert's rows unwritten, so a batch's experts can go in rounds,
    // each through a slot table of its own, into one output (src/fwd.c, prompt_moe). The whole
    // threadgroup returns, before any barrier, as for the tail above
    const int slot = slots[im];
    if (slot < 0 || slot >= args.ne02) {
        return;
    }

    // number of entries in this tile, always <= NR1
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63

    const short il0 = (tiitg % NL0);

    const short i13 = 0;

    const uint64_t offset0 = slot*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    // a tile's entries per pair of simdgroups
    constexpr short NR1H = NR1/2;

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const short i11 = (id % args.ne20) % args.ne11;
    const short i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    // simdgroups 0,1 own entries 0..NR1H-1 and 2,3 entries NR1H..NR1-1, as two blocks of 8; a
    // block past the tile's entries is neither loaded nor multiplied, its accumulators stay zero
    // and the store below never copies them out. The blocks kept run the same products in the
    // same order, so every written output keeps its bits.
    const short n_blk = clamp((nr1 - NR1H*(sgitg/2) + 7)/8, 0, 2);
    const bool sg_active = n_blk > 0;

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                *(sa + (16*il0 + i)*MM_SA_LD + MM_SA_PAD*il0 + tiitg/NL0) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : (S0) 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                *(sa + (16*il0 + i)*MM_SA_LD + MM_SA_PAD*il0 + tiitg/NL0) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 32*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        if (n_blk == 2) {
            FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + 8*ik*MM_SA_LD + MM_SA_PAD*(ik/2) + 8*i, MM_SA_LD, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 8; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
                }

                lsmb += 4*64;
            }
        } else if (n_blk == 1) {
            FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + 8*ik*MM_SA_LD + MM_SA_PAD*(ik/2) + 8*i, MM_SA_LD, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                simdgroup_load(mb[0], lsmb, 8, 0, false);

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 4; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[0], ma[i], mc[i]);
                }

                lsmb += 4*64;
            }
        }
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        const short ide = id % args.ne20;
        const short idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + ide*args.ne0 + idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}

// magma's fused gate and up expert product for the prompt, on the shape
// of Splash's moe_expert_gguf_mma_gate_up (github.com/paperniuk/splash, Apache-2.0,
// runtime/metal/kernels/shared/moe_gguf_mma.metal): a threadgroup of two pairs of simdgroups, in
// each pair the gate's and the up's on the same 32 rows of their matrices, the pairs on 64 rows in
// all, for one tile of up to 32 entries of the grouping (kernel_mul_mm_id_map0). Each lane decodes
// its matrix row's 32 inputs of a step into its simdgroup's own stage, through the format's grid
// copied into threadgroup memory; the activations, a half copy of the input (magma_k_to_f16), go
// from device memory into the products' registers; the up simdgroup of a pair writes
// silu(gate) * up rounded to half, the down product's input (kernel_mul_mm_id_h). The arithmetic is
// kernel_mul_mm_id's then swiglu's: the same half weights (the format's dequantize function) and
// half activations (the rounding kernel_mul_mm_id's stage does), D = activations x weights in
// fragments of 8 inputs in K order into fp32 sums, then swiglu's formula, so every output is the
// half of the gate, up and swiglu dispatches' (selftest.c, test_mm_id_swiglu). Gate and up may be
// of two formats, each simdgroup decoding its own projection's through its own grid. The
// host checks rows a multiple of 64 and inputs of whole blocks (src/kernels.c,
// magma_k_matmul_id_swiglu).
// Measured on a synthetic layer: the two pairs' 64 rows halve the activations'
// reads against one pair's 32 rows, and the half copy halves their bytes; the grid in threadgroup
// memory beats constant memory's divergent reads.
#define MM_GU_LD 40 // halves a stage row: one input of the 32 matrix rows, then 8 of padding

#define MM_GU_THREADS 128 // the threadgroup's lanes, two pairs of simdgroups

// A format's step of 32 inputs in parts: fill, the threadgroup's copy of the format's grid, once
// a threadgroup; load, the bytes of one row's step, issued a step ahead of decode, which turns
// them into the two half4x4 the format's dequantize function writes for il 2 ib32 and 2 ib32 + 1
// (here dequantize_iq2_xs), with its arithmetic.
struct mm_gu_iq2_xs {
    typedef block_iq2_xs block_q;
    typedef uint2 grid_t;
    enum : short { n_grid = 512 };  // an enum: Metal refuses a static data member outside constant memory
    struct payload { ushort q[4]; uchar sc; half d; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {
        for (ushort i = t; i < n_grid; i += n_threads) {
            grid[i] = as_type<uint2>(iq2xs_grid[i]);
        }
    }
    static payload load(device const block_iq2_xs * xb, short ib32) {
        device const uint16_t * q2 = xb->qs + 4*ib32;
        return {{q2[0], q2[1], q2[2], q2[3]}, xb->scales[ib32], xb->d};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = p.d;
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            const float dl = d * (0.5f + ((p.sc >> 4*il) & 0xf)) * 0.25f;
            FOR_UNROLL (short h = 0; h < 2; h++) {
                const uint q = p.q[2*il+h];
                const uint s7 = q >> 9;
                const uint signs = s7 | ((popcount(s7) & 1u) << 7);
                const uint2 gw = grid[q & 511];
                const float4 g0 = float4(as_type<uchar4>(gw.x)), g1 = float4(as_type<uchar4>(gw.y));
                FOR_UNROLL (short i = 0; i < 8; ++i) {
                    reg[2*h + i/4][i%4] = dl * (i < 4 ? g0[i] : g1[i - 4]) * ((signs >> i) & 1u ? -1.f : 1.f);
                }
            }
        }
    }
};

// IQ3_S (dequantize_iq3_s): a step's 8 grid bytes, 4 sign bytes, high bits and scale nibble; the
// block is 2-byte aligned (110 bytes), so the bytes come as ushorts. Half il's sign bits sit in
// signs[2 il] and signs[2 il + 1], one ushort: value 4 k + i of the half takes bit 4 k + i.
struct mm_gu_iq3_s {
    typedef block_iq3_s block_q;
    typedef uint grid_t;
    enum : short { n_grid = 512 };
    struct payload { ushort q[4]; ushort s[2]; uchar qh; uchar sc; half d; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {
        for (ushort i = t; i < n_grid; i += n_threads) {
            grid[i] = iq3s_grid[i];
        }
    }
    static payload load(device const block_iq3_s * xb, short ib32) {
        device const ushort * q = (device const ushort *)(xb->qs + 8*ib32);
        device const ushort * s = (device const ushort *)(xb->signs + 4*ib32);
        return {{q[0], q[1], q[2], q[3]}, {s[0], s[1]}, xb->qh[ib32],
                (uchar)((xb->scales[ib32/2] >> 4*(ib32%2)) & 0xf), xb->d};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = p.d;
        const float dl = d * (1 + 2*p.sc);
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            const uint qh = p.qh >> 4*il;
            const uint signs = p.s[il];
            FOR_UNROLL (short k = 0; k < 4; k++) {
                const uint q = (p.q[2*il + k/2] >> 8*(k%2)) & 0xff;
                const float4 g = float4(as_type<uchar4>(grid[q | ((qh << (8 - k)) & 256)]));
                FOR_UNROLL (short i = 0; i < 4; i++) {
                    reg[k][i] = dl * g[i] * ((signs >> (4*k + i)) & 1u ? -1.f : 1.f);
                }
            }
        }
    }
};

// IQ4_XS (dequantize_iq4_xs): a step's 16 nibble bytes and its 6-bit scale; the grid is the 16
// non-linear values.
struct mm_gu_iq4_xs {
    typedef block_iq4_xs block_q;
    typedef float grid_t;
    enum : short { n_grid = 16 };
    struct payload { uint q[4]; uchar ls; half d; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {
        for (ushort i = t; i < n_grid; i += n_threads) {
            grid[i] = kvalues_iq4nl_f[i];
        }
    }
    static payload load(device const block_iq4_xs * xb, short ib32) {
        device const uint * q4 = (device const uint *)xb->qs + 4*ib32;
        const uchar ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
        return {{q4[0], q4[1], q4[2], q4[3]}, ls, xb->d};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = (float)p.d * ((int)p.ls - 32);
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            FOR_UNROLL (short i = 0; i < 4; i++) {
                const uchar4 q8 = as_type<uchar4>((p.q[i] >> 4*il) & 0x0f0f0f0fu);
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    reg[i][j] = d * grid[q8[j]];
                }
            }
        }
    }
};

// The 8 signs of 7 stored bits: the bits and their parity as the 8th (ksigns_iq2xs).
static inline uint mm_gu_sign8(uint s7) { return s7 | ((popcount(s7) & 1u) << 7); }

// IQ2_S (dequantize_iq2_s): a step's 4 grid bytes, 4 sign bytes, high bits and two scale nibbles;
// 82-byte blocks, 2-byte aligned. Half il's two grid entries and 16 signs are one ushort each.
struct mm_gu_iq2_s {
    typedef block_iq2_s block_q;
    typedef uint2 grid_t;
    enum : short { n_grid = 1024 };
    struct payload { ushort q[2]; ushort s[2]; uchar qh; uchar sc; half d; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {
        for (ushort i = t; i < n_grid; i += n_threads) {
            grid[i] = as_type<uint2>(iq2s_grid[i]);
        }
    }
    static payload load(device const block_iq2_s * xb, short ib32) {
        device const ushort * q = (device const ushort *)(xb->qs + 4*ib32);
        device const ushort * s = (device const ushort *)(xb->qs + QK_K/8 + 4*ib32);
        return {{q[0], q[1]}, {s[0], s[1]}, xb->qh[ib32], xb->scales[ib32], xb->d};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = p.d;
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            const float dl = d * (0.5f + ((p.sc >> 4*il) & 0xf)) * 0.25f;
            const uint qh = p.qh >> 4*il;
            const uint signs = p.s[il];
            FOR_UNROLL (short h = 0; h < 2; h++) {
                const uint2 gw = grid[((p.q[il] >> 8*h) & 0xff) | ((qh << (8 - 2*h)) & 0x300)];
                const float4 g0 = float4(as_type<uchar4>(gw.x)), g1 = float4(as_type<uchar4>(gw.y));
                FOR_UNROLL (short i = 0; i < 8; ++i) {
                    reg[2*h + i/4][i%4] = dl * (i < 4 ? g0[i] : g1[i - 4]) * ((signs >> (8*h + i)) & 1u ? -1.f : 1.f);
                }
            }
        }
    }
};

// IQ3_XXS (dequantize_iq3_xxs): a step's 8 grid bytes and its word of 4 times 7 sign bits and the
// scale; 98-byte blocks, 2-byte aligned.
struct mm_gu_iq3_xxs {
    typedef block_iq3_xxs block_q;
    typedef uint grid_t;
    enum : short { n_grid = 256 };
    struct payload { ushort q[4]; uint s; half d; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {
        for (ushort i = t; i < n_grid; i += n_threads) {
            grid[i] = iq3xxs_grid[i];
        }
    }
    static payload load(device const block_iq3_xxs * xb, short ib32) {
        device const ushort * q = (device const ushort *)(xb->qs + 8*ib32);
        device const ushort * s = (device const ushort *)(xb->qs + QK_K/4) + 2*ib32;
        return {{q[0], q[1], q[2], q[3]}, s[0] | ((uint)s[1] << 16), xb->d};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = p.d;
        const float dl = d * (0.5f + (p.s >> 28)) * 0.5f;
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            const uint signs = mm_gu_sign8((p.s >> 14*il) & 127) | (mm_gu_sign8((p.s >> (14*il + 7)) & 127) << 8);
            FOR_UNROLL (short k = 0; k < 4; k++) {
                const float4 g = float4(as_type<uchar4>(grid[(p.q[2*il + k/2] >> 8*(k%2)) & 0xff]));
                FOR_UNROLL (short i = 0; i < 4; i++) {
                    reg[k][i] = dl * g[i] * ((signs >> (4*k + i)) & 1u ? -1.f : 1.f);
                }
            }
        }
    }
};

// IQ2_XXS (dequantize_iq2_xxs): a step's 4 grid bytes and its word of signs and scale, as IQ3_XXS's;
// 66-byte blocks, 2-byte aligned.
struct mm_gu_iq2_xxs {
    typedef block_iq2_xxs block_q;
    typedef uint2 grid_t;
    enum : short { n_grid = 256 };
    struct payload { ushort q[2]; uint s; half d; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {
        for (ushort i = t; i < n_grid; i += n_threads) {
            grid[i] = as_type<uint2>(iq2xxs_grid[i]);
        }
    }
    static payload load(device const block_iq2_xxs * xb, short ib32) {
        device const uint16_t * q2 = xb->qs + 4*ib32;
        return {{q2[0], q2[1]}, q2[2] | ((uint)q2[3] << 16), xb->d};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = p.d;
        const float dl = d * (0.5f + (p.s >> 28)) * 0.25f;
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            FOR_UNROLL (short h = 0; h < 2; h++) {
                const uint signs = mm_gu_sign8((p.s >> (14*il + 7*h)) & 127);
                const uint2 gw = grid[(p.q[il] >> 8*h) & 0xff];
                const float4 g0 = float4(as_type<uchar4>(gw.x)), g1 = float4(as_type<uchar4>(gw.y));
                FOR_UNROLL (short i = 0; i < 8; ++i) {
                    reg[2*h + i/4][i%4] = dl * (i < 4 ? g0[i] : g1[i - 4]) * ((signs >> i) & 1u ? -1.f : 1.f);
                }
            }
        }
    }
};

// IQ1_S (dequantize_iq1_s): a step's 4 grid bytes and its word of high bits, scale and shift; 50-byte
// blocks, 2-byte aligned. A grid entry packs 8 values of 0 to 2 in the nibbles of its 4 bytes.
struct mm_gu_iq1_s {
    typedef block_iq1_s block_q;
    typedef uint grid_t;
    enum : short { n_grid = 2048 };
    struct payload { ushort q[2]; ushort qh; half d; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {
        for (ushort i = t; i < n_grid; i += n_threads) {
            grid[i] = iq1s_grid_gpu[i];
        }
    }
    static payload load(device const block_iq1_s * xb, short ib32) {
        device const ushort * q = (device const ushort *)(xb->qs + 4*ib32);
        return {{q[0], q[1]}, xb->qh[ib32], xb->d};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = p.d;
        const float dl = d * (2*((p.qh >> 12) & 7) + 1);
        const float ml = dl * (p.qh & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA);
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            const uint h = p.qh >> 6*il;
            FOR_UNROLL (short k = 0; k < 2; k++) {
                const uint g = grid[((p.q[il] >> 8*k) & 0xff) | ((h << (8 - 3*k)) & 0x700)];
                const float4 g0 = float4(as_type<uchar4>(g & 0x0f0f0f0fu)), g1 = float4(as_type<uchar4>((g >> 4) & 0x0f0f0f0fu));
                FOR_UNROLL (short i = 0; i < 4; i++) {
                    reg[2*k][i]     = dl * g0[i] + ml;
                    reg[2*k + 1][i] = dl * g1[i] + ml;
                }
            }
        }
    }
};

// IQ1_M (dequantize_iq1_m): a step's 4 grid bytes, its 2 bytes of high and shift bits and two 3-bit
// scales; the block's scale sits in the top nibbles of its 4 scale words. 56-byte blocks.
struct mm_gu_iq1_m {
    typedef block_iq1_m block_q;
    typedef uint grid_t;
    enum : short { n_grid = 2048 };
    struct payload { ushort q[2]; ushort qh; uchar sc; half d; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {
        for (ushort i = t; i < n_grid; i += n_threads) {
            grid[i] = iq1s_grid_gpu[i];
        }
    }
    static payload load(device const block_iq1_m * xb, short ib32) {
        device const ushort * q = (device const ushort *)(xb->qs + 4*ib32);
        device const ushort * sc = (device const ushort *)xb->scales;
        const ushort4 s = ushort4(sc[0], sc[1], sc[2], sc[3]);
        const ushort d = (s[0] >> 12) | ((s[1] >> 8) & 0x00f0) | ((s[2] >> 4) & 0x0f00) | (s[3] & 0xf000);
        return {{q[0], q[1]}, *(device const ushort *)(xb->qh + 2*ib32), (uchar)((s[ib32/2] >> 6*(ib32%2)) & 63),
                as_type<half>(d)};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = p.d;
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            const uint qh = p.qh >> 8*il;
            const float dl = d * (2*((p.sc >> 3*il) & 7) + 1);
            FOR_UNROLL (short k = 0; k < 2; k++) {
                const float ml = dl * ((qh >> 4*k) & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
                const uint g = grid[((p.q[il] >> 8*k) & 0xff) | ((qh << (8 - 4*k)) & 0x700)];
                const float4 g0 = float4(as_type<uchar4>(g & 0x0f0f0f0fu)), g1 = float4(as_type<uchar4>((g >> 4) & 0x0f0f0f0fu));
                FOR_UNROLL (short i = 0; i < 4; i++) {
                    reg[2*k][i]     = dl * g0[i] + ml;
                    reg[2*k + 1][i] = dl * g1[i] + ml;
                }
            }
        }
    }
};

// Q2_K (dequantize_q2_K): a step's 32 bytes, 2 bits of each its own, and its halves' scale and min
// nibbles; 84-byte blocks, 4-byte aligned. No grid: one unused entry.
struct mm_gu_q2_K {
    typedef block_q2_K block_q;
    typedef uchar grid_t;
    enum : short { n_grid = 1 };
    struct payload { uint q[8]; uchar sc[2]; uchar sh; half d; half dmin; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {}
    static payload load(device const block_q2_K * xb, short ib32) {
        device const uint * q = (device const uint *)xb->qs + 8*(ib32/4);
        return {{q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]}, {xb->scales[2*ib32], xb->scales[2*ib32 + 1]},
                (uchar)(2*(ib32%4)), xb->d, xb->dmin};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float d = p.d, min = p.dmin;
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            const float dl = d * (p.sc[il] & 0xF), ml = min * (p.sc[il] >> 4);
            FOR_UNROLL (short i = 0; i < 4; i++) {
                const float4 v = float4(as_type<uchar4>((p.q[4*il + i] >> p.sh) & 0x03030303u));
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    reg[i][j] = dl * v[j] - ml;
                }
            }
        }
    }
};

// Q4_K (dequantize_q4_K): a step's 32 bytes, a nibble of each its own, and its one scale and min.
struct mm_gu_q4_K {
    typedef block_q4_K block_q;
    typedef uchar grid_t;
    enum : short { n_grid = 1 };
    struct payload { uint4 q[2]; uchar2 sc; uchar sh; half d; half dmin; };
    static void fill(threadgroup grid_t * grid, ushort t, ushort n_threads) {}
    static payload load(device const block_q4_K * xb, short ib32) {
        device const uint4 * q = (device const uint4 *)(xb->qs + 32*(ib32/2));
        const uint4 hd = *((device const uint4 *) xb);
        const half2 dm = as_type<half2>(hd.x);
        return {{q[0], q[1]}, k4_scale_min(hd, ib32), (uchar)(4*(ib32%2)), dm.x, dm.y};
    }
    static void decode(payload p, threadgroup const grid_t * grid, thread half4x4 & lo, thread half4x4 & hi) {
        const float dl = (float)p.d * p.sc[0], ml = (float)p.dmin * p.sc[1];
        FOR_UNROLL (short il = 0; il < 2; il++) {
            thread half4x4 & reg = il ? hi : lo;
            FOR_UNROLL (short i = 0; i < 4; i++) {
                const float4 v = dl * float4(as_type<uchar4>((p.q[il][i] >> p.sh) & 0x0f0f0f0fu)) - ml;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    reg[i][j] = v[j];
                }
            }
        }
    }
};

// Whether a fused kernel's gate and up formats are one: then one grid serves both projections.
template<typename FG, typename FU> struct mm_gu_same { enum : bool { value = false }; };
template<typename F> struct mm_gu_same<F, F> { enum : bool { value = true }; };

// The lane map of the 8x8 operands (selftest_mma): a lane holds elements (fm, fn) and (fm, fn + 1).
static inline ushort mm_h_fm(ushort tiisg) { return ((tiisg >> 2) & 4) | ((tiisg >> 1) & 3); }
static inline ushort mm_h_fn(ushort tiisg) { return (((tiisg >> 2) & 2) << 1) | ((tiisg & 1) << 1); }

// A simdgroup's sums over one tile of FM fragments of 8 entries (FM = ceil(entries / 8), uniform in
// the threadgroup) by its 32 matrix rows: m[r][i] holds entries 8 r to 8 r + 7 by rows 8 i to 8 i + 7.
template<short FM>
struct mm_h_acc {
    simdgroup_float8x8 m[FM][4];
};

// The K loop of the half input products: lane t decodes its matrix row xw's 32 inputs of a step into
// the simdgroup's stage, through the format's grid in threadgroup memory, the next step's bytes in
// flight during the products, and reads its entries' activations as half from device memory into
// the products' registers. Entry e's row of src1 is entry id's (i11, i12) as kernel_mul_mm_id's, so
// one input vector a token (ne11 1) and one a token and slot (ne11 ne20) both fit.
template<short FM, typename F, short nl>
static inline void mm_h_sums(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const typename F::block_q * xw, // the lane's matrix row
        device const char    * src1,    // the half input
        device const int32_t * ent,     // the tile's entries
        short nr1,
        threadgroup half  * stage,      // the simdgroup's
        threadgroup const typename F::grid_t * grid,
        thread mm_h_acc<FM> & acc,
        ushort tiisg) {
    const ushort fm = mm_h_fm(tiisg), fn = mm_h_fn(tiisg);

    // the lane's activation rows, entries 8 r + fm, past the tile's last read as its last (as
    // kernel_mul_mm_id's loads); their sums are not stored
    device const half * xr[FM];
    FOR_UNROLL (short r = 0; r < FM; r++) {
        const int id = ent[min((short)(8*r + fm), (short)(nr1 - 1))];
        xr[r] = (device const half *)(src1 + args.nb11*((id % args.ne20) % args.ne11) + args.nb12*(id / args.ne20)) + fn;
    }

    FOR_UNROLL (short r = 0; r < FM; r++) {
        FOR_UNROLL (short i = 0; i < 4; i++) {
            acc.m[r][i] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }

    constexpr short spb = nl/2; // steps of 32 inputs a block
    const int n_step = args.ne00/32;
    typename F::payload p = F::load(xw, 0);
    for (int k0 = 0, step = 0; step < n_step; k0 += 32, step++) {
        half4x4 lo, hi;
        F::decode(p, grid, lo, hi);
        if (step + 1 < n_step) {
            p = F::load(xw + (step + 1)/spb, (short)((step + 1) % spb)); // in flight during the products
        }

        simdgroup_barrier(mem_flags::mem_threadgroup); // the last step's loads are done
        FOR_UNROLL (short i = 0; i < 16; i++) {
            stage[i*MM_GU_LD + tiisg]        = lo[i/4][i%4];
            stage[(16 + i)*MM_GU_LD + tiisg] = hi[i/4][i%4];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short j = 0; j < 4; j++) {
            simdgroup_half8x8 mw[4];
            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(mw[i], stage + 8*j*MM_GU_LD + 8*i, MM_GU_LD, 0, false);
            }
            FOR_UNROLL (short r = 0; r < FM; r++) {
                const half2 v = *(device const half2 *)(xr[r] + k0 + 8*j);
                simdgroup_half8x8 mx;
                mx.thread_elements()[0] = v[0];
                mx.thread_elements()[1] = v[1];
                FOR_UNROLL (short i = 0; i < 4; i++) {
                    simdgroup_multiply_accumulate(acc.m[r][i], mx, mw[i], acc.m[r][i]);
                }
            }
        }
    }
}

// One tile of the fused kernel: each simdgroup's sums in its projection's format (whole simdgroups
// take one branch, and mm_h_sums has only simdgroup barriers), then the pair's gate simdgroup
// parks its sums and its up simdgroup writes silu(gate) * up rounded to half, the rounding
// kernel_mul_mm_id's stage gives the down product's input.
template<short FM, typename FG, typename FU, short nl>
static inline void mm_gu_tile(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char    * xw,      // the lane's matrix row in its simdgroup's projection
        device const char    * src1,    // the half copy of the input
        device const int32_t * ent,     // the tile's entries
        short nr1, int r0,
        threadgroup half  * stage,      // the simdgroup's
        threadgroup float * park,       // the pair's gate sums, 32 entries by 32 rows, over the stages
        threadgroup const typename FG::grid_t * grid_g,
        threadgroup const typename FU::grid_t * grid_u,
        device half * dst,
        ushort tiisg, short up) {       // up: the pair's up simdgroup, else its gate one
    mm_h_acc<FM> acc;
    if (mm_gu_same<FG, FU>::value || !up) {
        mm_h_sums<FM, FG, nl>(args, (device const typename FG::block_q *) xw, src1, ent, nr1, stage, grid_g, acc, tiisg);
    } else {
        mm_h_sums<FM, FU, nl>(args, (device const typename FU::block_q *) xw, src1, ent, nr1, stage, grid_u, acc, tiisg);
    }
    const ushort fm = mm_h_fm(tiisg), fn = mm_h_fn(tiisg);

    threadgroup_barrier(mem_flags::mem_threadgroup); // every stage read: the parks may cover them
    if (!up) {
        FOR_UNROLL (short r = 0; r < FM; r++) {
            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_store(acc.m[r][i], park + 8*r*32 + 8*i, 32, 0, false);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
        FOR_UNROLL (short r = 0; r < FM; r++) {
            const short e = 8*r + fm;
            if (e < nr1) {
                const int id = ent[e];
                device half * D = dst + r0 + fn + (id % args.ne20)*args.ne0 + (id / args.ne20)*args.ne1*args.ne0;
                threadgroup const float * G = park + e*32 + fn;
                FOR_UNROLL (short i = 0; i < 4; i++) {
                    const float g0 = G[8*i], g1 = G[8*i + 1];
                    const float u0 = acc.m[r][i].thread_elements()[0], u1 = acc.m[r][i].thread_elements()[1];
                    *(device half2 *)(D + 8*i) = half2(float2(g0/(1.0f + exp(-g0))*u0, g1/(1.0f + exp(-g1))*u1));
                }
            }
        }
    }
}

// One tile of the down kernel: the sums go from the registers to dst.
template<short FM, typename F, short nl>
static inline void mm_h_tile(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const typename F::block_q * xw,
        device const char    * src1,
        device const int32_t * ent,
        short nr1, int r0,
        threadgroup half  * stage,
        threadgroup const typename F::grid_t * grid,
        device float * dst,
        ushort tiisg) {
    mm_h_acc<FM> acc;
    mm_h_sums<FM, F, nl>(args, xw, src1, ent, nr1, stage, grid, acc, tiisg);
    const ushort fm = mm_h_fm(tiisg), fn = mm_h_fn(tiisg);
    FOR_UNROLL (short r = 0; r < FM; r++) {
        const short e = 8*r + fm;
        if (e < nr1) {
            const int id = ent[e];
            device float * D = dst + r0 + fn + (id % args.ne20)*args.ne0 + (id / args.ne20)*args.ne1*args.ne0;
            FOR_UNROLL (short i = 0; i < 4; i++) {
                *(device float2 *)(D + 8*i) = float2(acc.m[r][i].thread_elements()[0], acc.m[r][i].thread_elements()[1]);
            }
        }
    }
}

// Gate and up of formats FG and FU, one (one grid in threadgroup memory) or two; the up's rows and
// experts take its own strides, every other argument is the gate's.
template<typename FG, typename FU, short nl>
kernel void kernel_mul_mm_id_swiglu(
        constant magma_kargs_mul_mm_id_gu & gu,
        device const char * src0g,
        device const char * src0u,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device const int32_t * slots,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constant ggml_metal_kargs_mul_mm_id & args = gu.mm;
    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    const int tile = tgpig.x;
    // as kernel_mul_mm_id: the grid's tail past the tile list, and an expert out of the slot
    // table's range, return whole before any barrier
    if (tile >= (int) tpe_u32[0]) {
        return;
    }
    const int im  = tpe_u32[1 + 3*tile];
    const int idb = tpe_u32[1 + 3*tile + 1];
    const int slot = slots[im];
    if (slot < 0 || slot >= args.ne02) {
        return;
    }
    const short nr1 = (short) min(tpe_u32[1 + 3*tile + 2], 32u);
    // simdgroups 2 p and 2 p + 1, pair p, take the gate's and the up's rows 32 p to 32 p + 31 of the
    // threadgroup's 64
    const short pair = sgitg/2, up = sgitg & 1;
    const int   r0  = tgpig.y*64 + pair*32;

    device const char * xw = up ? src0u + (uint64_t)slot*gu.nb02u + gu.nb01u*(uint64_t)(r0 + tiisg)
                                : src0g + (uint64_t)slot*args.nb02 + args.nb01*(uint64_t)(r0 + tiisg);
    threadgroup half  * stage = (threadgroup half *) shmem + sgitg*32*MM_GU_LD;
    threadgroup float * park  = (threadgroup float *) shmem + pair*32*32;
    device const int32_t * ent = (device const int32_t *) hids + idb;
    device half * y = (device half *) dst;

    constexpr bool same = mm_gu_same<FG, FU>::value;
    threadgroup typename FG::grid_t grid_g[FG::n_grid];
    threadgroup typename FU::grid_t grid_u[same ? 1 : FU::n_grid];  // unused when the formats are one
    FG::fill(grid_g, sgitg*32 + tiisg, MM_GU_THREADS);
    if (!same) {
        FU::fill(grid_u, sgitg*32 + tiisg, MM_GU_THREADS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const typename FU::grid_t * gu_grid = same ? (threadgroup const typename FU::grid_t *) grid_g : grid_u;

    switch ((nr1 + 7)/8) {
        case 1:  mm_gu_tile<1, FG, FU, nl>(args, xw, src1, ent, nr1, r0, stage, park, grid_g, gu_grid, y, tiisg, up); break;
        case 2:  mm_gu_tile<2, FG, FU, nl>(args, xw, src1, ent, nr1, r0, stage, park, grid_g, gu_grid, y, tiisg, up); break;
        case 3:  mm_gu_tile<3, FG, FU, nl>(args, xw, src1, ent, nr1, r0, stage, park, grid_g, gu_grid, y, tiisg, up); break;
        default: mm_gu_tile<4, FG, FU, nl>(args, xw, src1, ent, nr1, r0, stage, park, grid_g, gu_grid, y, tiisg, up); break;
    }
}

// magma's down expert product for the prompt: kernel_mul_mm_id's
// gathered product over a half input, the fused kernel's output, on mm_h_sums: NSG simdgroups of
// 32 matrix rows each on one tile of up to 32 entries, so one read of a tile's activations serves
// 32 NSG rows, the sums written from the registers. Bit for bit with kernel_mul_mm_id over the
// input the half rounds (selftest.c, test_mm_id_h). The host checks rows a multiple of 32 NSG and
// inputs of whole blocks (src/kernels.c, magma_k_matmul_id_h).
template<typename F, short nl, short NSG>
kernel void kernel_mul_mm_id_h(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device const int32_t * slots,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    const int tile = tgpig.x;
    // as kernel_mul_mm_id: the grid's tail past the tile list, and an expert out of the slot
    // table's range, return whole before any barrier
    if (tile >= (int) tpe_u32[0]) {
        return;
    }
    const int im  = tpe_u32[1 + 3*tile];
    const int idb = tpe_u32[1 + 3*tile + 1];
    const int slot = slots[im];
    if (slot < 0 || slot >= args.ne02) {
        return;
    }
    const short nr1 = (short) min(tpe_u32[1 + 3*tile + 2], 32u);
    const int   r0  = tgpig.y*32*NSG + sgitg*32;

    typedef typename F::block_q block_q;
    device const block_q * xw = (device const block_q *)(src0 + (uint64_t)slot*args.nb02 + args.nb01*(uint64_t)(r0 + tiisg));
    threadgroup half * stage = (threadgroup half *) shmem + sgitg*32*MM_GU_LD;
    device const int32_t * ent = (device const int32_t *) hids + idb;
    device float * y = (device float *) dst;

    threadgroup typename F::grid_t grid[F::n_grid];
    F::fill(grid, sgitg*32 + tiisg, 32*NSG);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    switch ((nr1 + 7)/8) {
        case 1:  mm_h_tile<1, F, nl>(args, xw, src1, ent, nr1, r0, stage, grid, y, tiisg); break;
        case 2:  mm_h_tile<2, F, nl>(args, xw, src1, ent, nr1, r0, stage, grid, y, tiisg); break;
        case 3:  mm_h_tile<3, F, nl>(args, xw, src1, ent, nr1, r0, stage, grid, y, tiisg); break;
        default: mm_h_tile<4, F, nl>(args, xw, src1, ent, nr1, r0, stage, grid, y, tiisg); break;
    }
}

//
// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;

template [[host_name("kernel_mul_mm_f32_f32")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q8_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q2_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q6_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_bf16_f32")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_bf16_f32_as_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, bfloat4x4,  1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;

// magma: the 8-vector tile for the dense types of a verified step, each
// with its kernel_mul_mm instantiation's template arguments.
typedef decltype(kernel_mul_mm8<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm8_t;

template [[host_name("kernel_mul_mm8_f32_f32")]]     kernel mul_mm8_t kernel_mul_mm8<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm8_q8_0_f32")]]    kernel mul_mm8_t kernel_mul_mm8<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm8_q4_K_f32")]]    kernel mul_mm8_t kernel_mul_mm8<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm8_q5_K_f32")]]    kernel mul_mm8_t kernel_mul_mm8<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm8_q6_K_f32")]]    kernel mul_mm8_t kernel_mul_mm8<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm8_iq4_xs_f32")]]  kernel mul_mm8_t kernel_mul_mm8<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm8_bf16_f32")]]    kernel mul_mm8_t kernel_mul_mm8<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;

// magma: the 64-vector tile for a batched prompt's dense products, each with its kernel_mul_mm
// instantiation's template arguments.
typedef decltype(kernel_mul_mm64<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm64_t;

template [[host_name("kernel_mul_mm64_f32_f32")]]     kernel mul_mm64_t kernel_mul_mm64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm64_q8_0_f32")]]    kernel mul_mm64_t kernel_mul_mm64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm64_q4_K_f32")]]    kernel mul_mm64_t kernel_mul_mm64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm64_q5_K_f32")]]    kernel mul_mm64_t kernel_mul_mm64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm64_q6_K_f32")]]    kernel mul_mm64_t kernel_mul_mm64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm64_iq4_xs_f32")]]  kernel mul_mm64_t kernel_mul_mm64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm64_bf16_f32")]]    kernel mul_mm64_t kernel_mul_mm64<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
template [[host_name("kernel_mul_mm64_bf16_f32_as_f32")]] kernel mul_mm64_t kernel_mul_mm64<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, bfloat4x4,  1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;

// magma: a K-quant matrix decoded once ahead of its product: every value a tile stages is a half of
// the matrix, which the kernels above decode once for every 64 vectors. mm_unpack writes those halves
// row by row, a thread 16 values (args.ne00 values a row, args.nb01 the source row's bytes), mm_halve
// the vectors' halves, a thread 8 values of vector pos.y, and the two products take them with the same
// stages and sums, so every result is bit for bit the quantized matrix's.
template <typename type4x4>
void mm_half_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template [[host_name("kernel_mul_mm64_f16_f32")]]     kernel mul_mm64_t kernel_mul_mm64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     mm_half_f16,        half,   half4x4,   float, float2x4>;
template [[host_name("kernel_mul_mm64_f16_f16")]]     kernel mul_mm64_t kernel_mul_mm64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     mm_half_f16,        half,   half4x4,   half,  half2x4>;

template <typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void mm_unpack(
        constant ggml_metal_kargs_mul_mm & args [[buffer(0)]],
        device const char * src [[buffer(1)]],
        device       half * dst [[buffer(2)]],
        uint2 pos [[thread_position_in_grid]]) {
    half4x4 t;
    dequantize_func((device const block_q *)(src + args.nb01*pos.x) + pos.y/nl, short(pos.y%nl), t);
    *((device half4x4 *)(dst + (ulong)pos.x*args.ne00) + pos.y) = t;
}

typedef decltype(mm_unpack<block_q4_K, QK_NL, dequantize_q4_K>) mm_unpack_t;

template [[host_name("mm_unpack_q4_K")]] kernel mm_unpack_t mm_unpack<block_q4_K, QK_NL, dequantize_q4_K>;
template [[host_name("mm_unpack_q5_K")]] kernel mm_unpack_t mm_unpack<block_q5_K, QK_NL, dequantize_q5_K>;
template [[host_name("mm_unpack_q6_K")]] kernel mm_unpack_t mm_unpack<block_q6_K, QK_NL, dequantize_q6_K>;

kernel void mm_halve(
        constant ggml_metal_kargs_mul_mm & args [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device       half  * dst [[buffer(2)]],
        uint2 pos [[thread_position_in_grid]]) {
    const ulong row = (ulong)pos.y*args.ne00;
    *((device half2x4 *)(dst + row) + pos.x) = half2x4(*((device const float2x4 *)(src + row) + pos.x));
}

// The product's last args.ne0%64 rows when they are 8 or fewer, which a tile of 64 would pay whole: a
// simdgroup takes the matrix's last 8 rows by 32 vectors, in kernel_mul_mm64's order, and writes the
// rows past the last whole tile.
template <typename T1, typename T1_2x4>
kernel void mm_tail(
        constant ggml_metal_kargs_mul_mm & args [[buffer(0)]],
        device const half  * src0 [[buffer(1)]],
        device const char  * src1 [[buffer(2)]],
        device       float * dst  [[buffer(3)]],
        threadgroup  float * shmem [[threadgroup(0)]],
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int r0 = args.ne0 - 8, r1 = tgpig*32;
    const int nr1 = min(args.ne1 - r1, 32);

    threadgroup half * sb = (threadgroup half *) shmem;
    device const half * a = src0 + (ulong)r0*args.ne00;
    device const T1   * y = (device const T1 *)(src1 + args.nb11*(r1 + min((int)tiitg, nr1 - 1)));

    simdgroup_half8x8 ma, mb;
    simdgroup_float8x8 mc[4];
    for (short i = 0; i < 4; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int k = 0; k < args.ne00; k += 32) {
        FOR_UNROLL (short ik = 0; ik < 4; ik++) {
            *(threadgroup half2x4 *)(sb + 256*ik + 8*tiitg) = half2x4(*(device const T1_2x4 *)(y + k + 8*ik));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short ik = 0; ik < 4; ik++) {
            simdgroup_load(ma, a + k + 8*ik, args.ne00, 0, true);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(mb, sb + 256*ik + 64*i, 8, 0, false);
                simdgroup_multiply_accumulate(mc[i], mb, ma, mc[i]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (short i = 0; i < 4; i++) {
        simdgroup_store(mc[i], shmem + 64*i, 8, 0, false);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short i = 8 - args.ne0%64; i < 8 && tiitg < nr1; i++) {
        dst[(ulong)(r1 + tiitg)*args.ne0 + r0 + i] = shmem[8*tiitg + i];
    }
}

typedef decltype(mm_tail<float, float2x4>) mm_tail_t;

template [[host_name("mm_tail_f32")]] kernel mm_tail_t mm_tail<float, float2x4>;
template [[host_name("mm_tail_f16")]] kernel mm_tail_t mm_tail<half, half2x4>;

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>) mul_mm_id;

template [[host_name("kernel_mul_mm_id_iq2_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q2_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;

// magma: the gathered products over a half input (the fused kernel's output),
// for the types without a kernel_mul_mm_id_h; the stage's (half) of a half is the half itself.
template [[host_name("kernel_mul_mm_id_iq2_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_q2_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half,  half2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half,  half2x4>;

typedef decltype(kernel_mul_mm_id_swiglu<mm_gu_iq2_xs, mm_gu_iq2_xs, QK_NL>) mul_mm_id_swiglu_t;

// Every pair of the formats with a struct above, by name (MM_ID_SWIGLU in src/kernels.c).
#define MM_GU_STR_(s) #s
#define MM_GU_STR(s) MM_GU_STR_(s)
#define MM_GU_PAIR(G, U) \
    template [[host_name(MM_GU_STR(kernel_mul_mm_id_swiglu_##G##_##U))]] kernel mul_mm_id_swiglu_t \
        kernel_mul_mm_id_swiglu<mm_gu_##G, mm_gu_##U, QK_NL>;
#define MM_GU_PAIRS(G) \
    MM_GU_PAIR(G, iq2_xs) MM_GU_PAIR(G, iq2_s) MM_GU_PAIR(G, iq2_xxs) MM_GU_PAIR(G, iq3_s) MM_GU_PAIR(G, iq3_xxs) \
    MM_GU_PAIR(G, iq4_xs) MM_GU_PAIR(G, iq1_s) MM_GU_PAIR(G, iq1_m) MM_GU_PAIR(G, q2_K) MM_GU_PAIR(G, q4_K)
MM_GU_PAIRS(iq2_xs)
MM_GU_PAIRS(iq2_s)
MM_GU_PAIRS(iq2_xxs)
MM_GU_PAIRS(iq3_s)
MM_GU_PAIRS(iq3_xxs)
MM_GU_PAIRS(iq4_xs)
MM_GU_PAIRS(iq1_s)
MM_GU_PAIRS(iq1_m)
MM_GU_PAIRS(q2_K)
MM_GU_PAIRS(q4_K)

#define MM_H_NSG 4 // the down kernel's simdgroups, 32 matrix rows each (MM_H_ROWS in src/kernels.c)

typedef decltype(kernel_mul_mm_id_h<mm_gu_iq2_xs, QK_NL, MM_H_NSG>) mul_mm_id_h_t;

template [[host_name("kernel_mul_mm_id_h_iq2_xs")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_iq2_xs, QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_iq3_s")]]  kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_iq3_s,  QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_iq4_xs")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_iq4_xs, QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_iq2_s")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_iq2_s, QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_iq3_xxs")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_iq3_xxs, QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_iq2_xxs")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_iq2_xxs, QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_iq1_s")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_iq1_s, QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_iq1_m")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_iq1_m, QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_q2_K")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_q2_K, QK_NL, MM_H_NSG>;
template [[host_name("kernel_mul_mm_id_h_q4_K")]] kernel mul_mm_id_h_t kernel_mul_mm_id_h<mm_gu_q4_K, QK_NL, MM_H_NSG>;
