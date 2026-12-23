// llama.cpp's Metal matrix-vector kernels for the weight types of Ornith and Qwen4 (the eight of
// Ornith, then BF16, IQ3_S experts and IQ4_XS, then Q4_0 of their MTP layers,
// Q4_K's gathered products for GSQ-RCO's MTP layer and Q2_K for QUASAR's experts), the gathered
// expert product built on them, the
// IQ3_S row decoder and the gated delta rule of the DeltaNet layers. Copied from llama.cpp at
// commit d7b28968306207fd176e7ff10796ccb6be607865, function bodies unchanged:
//   ggml/src/ggml-common.h                      block layouts (lines 222-226, 280-283, 355-449, 482-487)
//   ggml/src/ggml-metal/kernels/common.h        FOR_UNROLL, N_SIMDWIDTH, the bfloat matrix types,
//       kvalues_iq4nl_f (lines 21-23, 36-37, 40-42)
//   ggml/src/ggml-metal/kernels/dequantize.h    dequantize_iq3_s (lines 725-748)
//   ggml/src/ggml-metal/kernels/mul_mv.metal    helper_mv_reduce_and_write, the FC constants,
//       kernel_mul_mv_t_t_4 (f32, bf16), q8_0, q4_K, q5_K, q6_K, iq2_xs, iq3_xxs, iq3_s, iq4_xs,
//       mmv_fn and kernel_mul_mv_id (lines 218-265, 1478-1553, 2023-2139, 2143, 2484-2850,
//       2978-3395, 3897-4005, 4220-4384); q4_0's block_q_n_dot_y, mul_vec_q_n_f32_impl and
//       kernel_mul_mv_q4_0_f32 (lines 130-153, 267-352, 1430-1440, 4363); q2_K (lines 2214-2317,
//       4370; its block, ggml-common.h lines 326-336)
//   ggml/src/ggml-metal/kernels/gated_delta_net.metal   the FC constants and the kernel_gated_delta_net
//       variant compiled upstream, for NSG 4 only (lines 3-8, 11-217, 221)
// Changes: the blocks use half for ggml_half, and q2_K, q4_K and q5_K name d and dmin directly instead of
// through a union with dm (same layout, sizes asserted below); the bfloat types and the bf16
// instantiation are compiled unconditionally (upstream under GGML_METAL_HAS_BF16, which it sets on
// Apple6 or Metal3 and later, so on the M1 Pro); only the instantiations this engine
// uses are kept; the three typedefs mul_mv_t_t_4, mul_mv_disp_fn_t and kernel_mul_mv_id_t are
// taken from kept instantiations (upstream takes them from f16 and plain f32 ones, not carried);
// kernel_mul_mv_id takes the expert cache's slot table (src/experts.h) after ids, reads each expert
// id's slot from it and writes zeros for an id or slot out of range (upstream: for an id of -1); its
// body is mul_mv_id_impl, shared with this engine's kernel_mul_mv_id_pair (two products in one
// launch); kernel_mul_mv_iq2_xs_f32_impl applies the signs 4 bytes at a time from a byte mask per
// sign index, 1 KB of threadgroup memory in place of ksigns_iq2xs's copy (as
// upstream's CUDA vec_dot_iq2_xs_q8_1 does); kernel_gated_delta_net_impl takes its lanes per state
// row (upstream's constant 8) as a template parameter, instantiated with 8 and with 4 for a prompt's
// batch; the IQ matrix-vector kernels can split a short row's blocks among lane
// groups (FC_mul_mv_split, FC_mul_mv_nrep) and store their sums through
// helper_mv_iq_reduce_and_write, a transposed butterfly where the row is split;
// kernel_mul_mv_q5_K_f32_impl adds each weight's fifth bit to its code before the product, one sum
// a code group where upstream keeps a second sum of the inputs whose bit is set;
// kernel_mul_mv_q6_K_f32 is the 1-vector instance of kernel_mul_mv_q6_K_f32_nt, upstream's body
// split into helpers that this engine's Q6_K kernels share, each run's 4 codes taken from one 32-bit
// word and the sums written as fma chains;
// kernel_mul_mv_iq2_xs_swiglu_impl and kernel_mul_mv_id_swiglu_iq2_xs_f32 are this engine's, the
// IQ2_XS row loop run on the gate's rows in one simdgroup and the same rows of the up in the other,
// with the SwiGLU of the swiglu kernel in its epilogue;
// kernel_mul_mv_id_swiglu_iq2_xs_iq3_s_f32 is this engine's, the same with the gate's IQ2_XS loop in
// one simdgroup and the up's IQ3_S loop of kernel_mul_mv_iq3_s_f32_impl in the other.
// Every other line of this file
// occurs in the upstream sources.
// Host side: the constants FC_mul_mv_* are set per pipeline and the grid is llama.cpp's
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

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

#define N_SIMDWIDTH 32 // assuming SIMD group size is 32

#define QK_K 256
#define K_SCALE_SIZE 12
#define QK8_0 32

typedef struct {
    half d;            // delta
    int8_t qs[QK8_0];  // quants
} block_q8_0;

#define QK4_0 32
typedef struct {
    half d;                // delta
    uint8_t qs[QK4_0 / 2]; // nibbles / quants
} block_q4_0;

typedef struct {
    uint8_t scales[QK_K/16]; // scales and mins, quantized with 4 bits
    uint8_t qs[QK_K/4];      // quants
    half d;                  // super-block scale for quantized scales
    half dmin;               // super-block scale for quantized mins
} block_q2_K;

typedef struct {
    half d;                       // super-block scale for quantized scales
    half dmin;                    // super-block scale for quantized mins
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qs[QK_K/2];           // 4--bit quants
} block_q4_K;

typedef struct {
    half d;                       // super-block scale for quantized scales
    half dmin;                    // super-block scale for quantized mins
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qh[QK_K/8];           // quants, high bit
    uint8_t qs[QK_K/2];           // quants, low 4 bits
} block_q5_K;

typedef struct {
    uint8_t ql[QK_K/2];      // quants, lower 4 bits
    uint8_t qh[QK_K/4];      // quants, upper 2 bits
    int8_t  scales[QK_K/16]; // scales, quantized with 8 bits
    half d;                  // super-block scale
} block_q6_K;

typedef struct {
    half d;
    uint16_t qs[QK_K/8];
    uint8_t  scales[QK_K/32];
} block_iq2_xs;

typedef struct {
    half d;
    uint8_t qs[3*QK_K/8];
} block_iq3_xxs;

#define IQ3S_N_SCALE QK_K/64
typedef struct {
    half d;
    uint8_t qs[QK_K/4];
    uint8_t qh[QK_K/32];
    uint8_t signs[QK_K/8];
    uint8_t scales[IQ3S_N_SCALE];
} block_iq3_s;

typedef struct {
    half d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K/64];
    uint8_t  qs[QK_K/2];
} block_iq4_xs;

typedef matrix<bfloat, 4, 4> bfloat4x4;
typedef matrix<bfloat, 2, 4> bfloat2x4;

constexpr constant static float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

static_assert(sizeof(block_q8_0) == 34, "wrong q8_0 block size");
static_assert(sizeof(block_q4_0) == 18, "wrong q4_0 block size");
static_assert(sizeof(block_q2_K) == 84, "wrong q2_K block size");
static_assert(sizeof(block_q4_K) == 144, "wrong q4_K block size");
static_assert(sizeof(block_q5_K) == 176, "wrong q5_K block size");
static_assert(sizeof(block_q6_K) == 210, "wrong q6_K block size");
static_assert(sizeof(block_iq2_xs) == 74, "wrong iq2_xs block size");
static_assert(sizeof(block_iq3_xxs) == 98, "wrong iq3_xxs block size");
static_assert(sizeof(block_iq3_s) == 110, "wrong iq3_s block size");
static_assert(sizeof(block_iq4_xs) == 136, "wrong iq4_xs block size");

static inline float dot(float x, float y) {
    return x*y;
}

template <typename type4x4>
void dequantize_iq3_s(device const block_iq3_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * qs = xb->qs + 8*ib32;
    device const uint8_t * signs = xb->signs + 4*ib32 + 2*il;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (1 + 2*((xb->scales[ib32/2] >> 4*(ib32%2)) & 0xf));
    constant uint8_t * grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+0] | ((qh << 8) & 256)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+1] | ((qh << 7) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i+0]);
        reg[1][i] = dl * grid2[i] * select(1, -1, signs[0] & kmask_iq2xs[i+4]);
    }
    grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+2] | ((qh << 6) & 256)));
    grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+3] | ((qh << 5) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = dl * grid1[i] * select(1, -1, signs[1] & kmask_iq2xs[i+0]);
        reg[3][i] = dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i+4]);
    }
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split [[function_constant(FC_MUL_MV + 5)]];
// The IQ kernels' lane groups when the row is split: nrep groups of 32/nrep lanes, each group taking
// nr0/nrep of the simdgroup's rows. A function constant rather than a value from the row length, so
// a lane's row loop has a fixed count and its row sums stay in registers instead of an array indexed
// at run time.
constant short FC_mul_mv_nrep  [[function_constant(FC_MUL_MV + 6)]];

// The IQ kernels' row sums, reduced and stored. Each lane holds nrl sums, those of its lane group's
// rows, and the group's ntx lanes reduce them in one transposed butterfly: at each offset from ntx/2
// down, a lane keeps half of its sums, adds its partner's for that half and sends it the other half,
// so the sums a lane holds halve at each exchange until one is left, which the smaller offsets reduce
// as a plain butterfly. That is nrl - 1 + log2(ntx/nrl) shuffles, where a simd_sum per row takes 5
// for each of the simdgroup's rows. The sums added in pairs are those of a butterfly from offset
// ntx/2 down to 1. ntx and nrl are powers of 2 with nrl at most ntx; a lane's row within its group is
// the sum of the halves' sizes at the offsets where its bit is set, and the lanes whose bits under
// ntx/nrl are 0 store it. first_row is the lane group's first row. A whole row (ntx 32) keeps a
// simd_sum per row: measured, the butterfly's selects cost more there than its fewer shuffles save.
template<short nr0>
static inline void helper_mv_iq_reduce_and_write(
        device float * dst_f32,
        thread float * sumf,
        const short nrl,
        const short ntx,
        const int first_row,
        const int ne0,
        const float scale,
        ushort tiisg) {
    if (ntx == 32) {
        for (short row = 0; row < nr0 && first_row + row < ne0; ++row) {
            const float sum_all = simd_sum(sumf[row]);
            if (tiisg == 0) {
                dst_f32[first_row + row] = sum_all * scale;
            }
        }
        return;
    }
    short n   = nrl;
    short row = 0;
    for (short off = ntx/2; off >= 1; off /= 2) {
        if (n > 1) {
            const bool  hi = tiisg & off;
            const short h  = n/2;
            for (short k = 0; k < nr0/2; ++k) {
                if (k < h) {
                    const float keep = hi ? sumf[k + h] : sumf[k];
                    const float send = hi ? sumf[k] : sumf[k + h];
                    sumf[k] = keep + simd_shuffle_xor(send, off);
                }
            }
            row += hi ? h : 0;
            n = h;
        } else {
            sumf[0] += simd_shuffle_xor(sumf[0], off);
        }
    }
    if ((tiisg & (ntx/nrl - 1)) == 0 && first_row + row < ne0) {
        dst_f32[first_row + row] = sumf[0] * scale;
    }
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Rows of at most 8 blocks (256 values), which the kernel above runs with one simdgroup per
// threadgroup: here each simdgroup takes its own NR0 rows, r0, r0 + rs, ..., r0 + (NR0 - 1)*rs, of
// vector r1 and computes them as that one simdgroup does, so a threadgroup can hold FC_mul_mv_nsg
// simdgroups instead of one and needs no threadgroup memory or barrier. The sum of a row, in
// every lane's tot, is the simd_sum the kernel above adds to zeros, the same value, whatever rows
// share the simdgroup.
template<short NR0>
inline void kernel_mul_mv_q8_0_sg_rows(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        int r0,
        int rs,
        int r1,
        int im,
        ushort tiisg,
        thread float * tot) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row*rs)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    float yl[NQ];

    device const float * yb = y + ix*QK8_0 + il*NQ;

    for (int ib = ix; ib < nb; ib += NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NQ*QK8_0;
    }

    for (short row = 0; row < NR0; ++row) {
        tot[row] = simd_sum(sumf[row]);
    }
}

// The rows above NR0 at a time, consecutive; the host launches it only when the rows fill whole
// threadgroups.
template<short NR0>
void kernel_mul_mv_q8_0_sg_f32_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const int r0 = (tgpig.x*FC_mul_mv_nsg + sgitg)*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    float tot[NR0];
    kernel_mul_mv_q8_0_sg_rows<NR0>(args, src0, src1, r0, 1, r1, im, tiisg, tot);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (short row = 0; row < NR0; ++row) {
            dst_f32[r0 + row] = tot[row];
        }
    }
}

[[host_name("kernel_mul_mv_q8_0_sg_f32")]]
kernel void kernel_mul_mv_q8_0_sg_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_sg_f32_impl<N_R0_Q8_0>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

// Four rows a simdgroup: MV_SHAPES' launch of Qwen4's 256-value hyper-connection products (kernels.c)
[[host_name("kernel_mul_mv_q8_0_sg_r4_f32")]]
kernel void kernel_mul_mv_q8_0_sg_r4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_sg_f32_impl<4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + im*args.ne0*args.ne1 + r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q4_0_f32")]]
kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// helper_mv_reduce_and_write for NT vectors with one barrier in all. Each row's sums take that
// helper's operations: simd_sum in each simdgroup, then simd_sum over 32 lanes holding the nsg
// simdgroup sums and zeros; here the zeros come from the lane test instead of a cleared slot, and
// only simdgroup 0, the one that writes, takes the second sum. Vector t's NR0 rows sit in
// threadgroup memory from t * NW * NR0 floats, its results at dst_f32 + t * ne0.
template<short NR0, short NT>
static inline void helper_mv_reduce_and_write_nt(
        device float * dst_f32,
        float sumf[NT][NR0],
        const int r0,
        const int ne01,
        const int ne0,
        const short nsg,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float s = simd_sum(sumf[t][row]);
            if (tiisg == 0) {
                shmem_f32[(t*NR0 + row)*NW + sgitg] = s;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg != 0) {
        return;
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
            const float tot = simd_sum(tiisg < nsg ? shmem_f32[(t*NR0 + row)*NW + tiisg] : 0.0f);

            if (tiisg == 0) {
                dst_f32[(uint64_t)t*ne0 + r0 + row] = tot;
            }
        }
    }
}

// The two Q8_0 kernels above for NT vectors in one launch: each block's quants and
// scale are read once and multiplied into every vector, and each vector's sums run through the
// same operations in the same order as in the 1-vector kernel. A row's sums depend on the
// simdgroup count and the lane layout but not on NR0, so NR0 can exceed the 1-vector kernel's to
// spread each vector load over more rows; the compiler may still contract a variant its own way
// (see the Q4_K and Q5_K ones), so each holds only while magma kernels finds it bit for bit. Rows
// past the matrix read its last row and write nothing. Launched with grid y 1; vector t at t * nb11, its
// result at t * ne0, and with SG 0 its reduction in threadgroup memory of its own, NW * NR0 floats
// from t * NW * NR0.
template<short NR0, short NT, bool SG>
void kernel_mul_mv_q8_0_f32_nt_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = SG ? (tgpig.x*NSG + sgitg)*NR0 : tgpig.x*NR0;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax[row] = (device const block_q8_0 *) (src0 + (uint64_t)min(r0 + row, args.ne01 - 1)*args.nb01);
    }

    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = 0.f;
        }
    }

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = SG ? ix : sgitg*NQ + ix;
    const int step = SG ? NQ : NSG*NQ;

    device const float * yb = (device const float *) src1 + ib0*QK8_0 + il*NQ;
    const uint64_t ystride = args.nb11/sizeof(float);

    for (int ib = ib0; ib < nb; ib += step) {
        float q[NR0][NQ];  // int8 to float is exact, as in the 1-vector kernel's qs[i] * yl[i]
        float d[NR0];
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            d[row] = ax[row][ib].d;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                q[row][i] = qs[i];
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float yl[NQ];
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                yl[i] = yb[t*ystride + i];
            }

            FOR_UNROLL (short row = 0; row < NR0; row++) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += q[row][i] * yl[i];
                }

                sumf[t][row] += sumq*d[row];
            }
        }

        yb += step*QK8_0;
    }

    if (SG) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device float * dst_f32 = (device float *) dst + (uint64_t)t*args.ne0;
            for (short row = 0; row < NR0; ++row) {
                const float tot = simd_sum(sumf[t][row]);
                if (tiisg == 0 && r0 + row < args.ne01) {
                    dst_f32[r0 + row] = tot;
                }
            }
        }
    } else {
        helper_mv_reduce_and_write_nt<NR0, NT>((device float *) dst, sumf, r0, args.ne01, args.ne0, NSG, tiisg, sgitg,
                                               shmem);
    }
}

template<short NR0, short NT, bool SG>
kernel void kernel_mul_mv_q8_0_f32_nt(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_nt_impl<NR0, NT, SG>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0, 2, false>) kernel_mul_mv_q8_0_nt_t;

template [[host_name("kernel_mul_mv_q8_0_f32_t2")]]      kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0, 2, false>;
template [[host_name("kernel_mul_mv_q8_0_f32_t3")]]      kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0, 3, false>;
template [[host_name("kernel_mul_mv_q8_0_f32_t4")]]      kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0, 4, false>;
template [[host_name("kernel_mul_mv_q8_0_f32_wide_t2")]] kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0_WIDE, 2, false>;
template [[host_name("kernel_mul_mv_q8_0_f32_wide_t3")]] kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0_WIDE, 3, false>;
template [[host_name("kernel_mul_mv_q8_0_f32_wide_t4")]] kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0_WIDE, 4, false>;
template [[host_name("kernel_mul_mv_q8_0_sg_f32_t2")]]   kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0, 2, true>;
template [[host_name("kernel_mul_mv_q8_0_sg_f32_t3")]]   kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0, 3, true>;
template [[host_name("kernel_mul_mv_q8_0_sg_f32_t4")]]   kernel kernel_mul_mv_q8_0_nt_t kernel_mul_mv_q8_0_f32_nt<N_R0_Q8_0, 4, true>;

template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T04, typename T1, typename T14, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<float, float4, float, float4>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float4, float, float4>;
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat4, float,  float4>;

// kernel_mul_mv_t_t_4 for NT vectors in one launch: each lane loads its NF values of a row once,
// widened to float (exact from bfloat), and runs every vector through the 1-vector kernel's
// operations in the same order, reduced by helper_mv_reduce_and_write_nt. Fast math may still
// contract a variant its own way, so each holds only while magma kernels finds every vector's
// results bit for bit. The vector loop stays rolled (the Q4_K variants' spill). Rows past the
// matrix are read as in the 1-vector kernel, whose grouping the launch keeps. Launched with grid
// y 1; vector t at t * nb11, its result at t * ne0, its reduction in NW * NR0 floats from
// t * NW * NR0.
template<typename T0, typename T04, short NR0, short NT>
kernel void kernel_mul_mv_t_t_4_nt(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row)*args.nb01;

        ax [row] = (device const T0  *) ((device const char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device const char *) src0 + offset0);
    }

    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = 0.f;
        }
    }

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    const uint64_t ystride = args.nb11/sizeof(float4);
    device const float4 * yb4 = (device const float4 *) src1 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        float4 xl4[NR0][NF4];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                xl4[row][i] = float4(xb4[i]);
            }
        }

        for (short t = 0; t < NT; ++t) {
            float4 yl4[NF4];
            for (short i = 0; i < NF4; ++i) {
                yl4[i] = yb4[t*ystride + i];
            }

            for (short row = 0; row < NR0; row++) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(xl4[row][i], yl4[i]);
                }

                sumf[t][row] += sumq;
            }
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short t = 0; t < NT; ++t) {
            device const float * y = (device const float *) (src1 + (uint64_t)t*args.nb11);
            for (short row = 0; row < NR0; row++) {
                sumf[t][row] += ax[row][i] * y[i];
            }
        }
    }

    helper_mv_reduce_and_write_nt<NR0, NT>((device float *) dst, sumf, r0, args.ne01, args.ne0, NSG, tiisg, sgitg,
                                           shmem);
}

typedef decltype(kernel_mul_mv_t_t_4_nt<float, float4, 2, 2>) kernel_mul_mv_t_t_4_nt_t;

template [[host_name("kernel_mul_mv_f32_f32_4_t2")]]  kernel kernel_mul_mv_t_t_4_nt_t kernel_mul_mv_t_t_4_nt<float,  float4,  2, 2>;
template [[host_name("kernel_mul_mv_f32_f32_4_t3")]]  kernel kernel_mul_mv_t_t_4_nt_t kernel_mul_mv_t_t_4_nt<float,  float4,  2, 3>;
template [[host_name("kernel_mul_mv_f32_f32_4_t4")]]  kernel kernel_mul_mv_t_t_4_nt_t kernel_mul_mv_t_t_4_nt<float,  float4,  2, 4>;
template [[host_name("kernel_mul_mv_bf16_f32_4_t2")]] kernel kernel_mul_mv_t_t_4_nt_t kernel_mul_mv_t_t_4_nt<bfloat, bfloat4, 2, 2>;
template [[host_name("kernel_mul_mv_bf16_f32_4_t3")]] kernel kernel_mul_mv_t_t_4_nt_t kernel_mul_mv_t_t_4_nt<bfloat, bfloat4, 2, 3>;
template [[host_name("kernel_mul_mv_bf16_f32_4_t4")]] kernel kernel_mul_mv_t_t_4_nt_t kernel_mul_mv_t_t_4_nt<bfloat, bfloat4, 2, 4>;

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            // each weight's fifth bit added to its code before the product (codes at most 31, and
            // 16 times that for the high nibbles), one multiply-add a weight
            float4 acc1 = {0.f};
            FOR_UNROLL (short l = 0; l < 8; ++l) {
                const uint8_t h = qh[l];
                acc1[0] += yl[l+0] * ((q1[l] & 0x0F) + (h & hm1 ? 16  : 0));
                acc1[1] += yl[l+8] * ((q1[l] & 0xF0) + (h & hm2 ? 256 : 0));
                acc1[2] += yh[l+0] * ((q2[l] & 0x0F) + (h & hm3 ? 16  : 0));
                acc1[3] += yh[l+8] * ((q2[l] & 0xF0) + (h & hm4 ? 256 : 0));
            }

            sumf[row] += dh[0] * (sc8[0] * acc1[0] +
                                  sc8[1] * (acc1[1]/16.f) +
                                  sc8[4] * acc1[2] +
                                  sc8[5] * (acc1[3]/16.f)) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// The kernel above at 8 rows a simdgroup, for the one shape kernels.c's MV_SHAPES gives it. A row's
// sum takes the same steps at any row count, since a simdgroup's rows never mix.
[[host_name("kernel_mul_mv_q5_K_r8_f32")]]
kernel void kernel_mul_mv_q5_K_r8_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// The Q4_K and Q5_K kernels above for NT vectors in one launch: each thread loads
// its part of a block's quants, scales and minimum once per row, then runs every vector through the
// 1-vector kernel's operations in the same order. Same source order is not enough for the same
// bits: fast math lets the compiler contract each variant its own way (Q5_K at 1 row per simdgroup
// differs), so a variant holds only while magma kernels finds every vector's results bit for bit.
// The vector loop stays rolled: unrolled, the compiler keeps several vectors live and spills, up
// to ten times slower from 3 vectors. Rows past the matrix read its last row and write nothing.
// Launched with grid y 1; vector t at t * nb11, its result at t * ne0.
template<short NR0, short NT>
void kernel_mul_mv_q4_K_f32_nt_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int first_row = (tgpig.x * NSG + sgitg) * NR0;

    device const block_q4_K * xr[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        xr[row] = (device const block_q4_K *) (src0 + (uint64_t)min(first_row + row, args.ne01 - 1)*args.nb01);
    }

    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = 0.f;
        }
    }

    const uint64_t ystride = args.nb11/sizeof(float);
    device const float * y4 = (device const float *) src1 + ix * QK_K + 64 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        // the masked quants and the scales as half, all exact (at most 15 * 4096 and 63), so each
        // product below has the 1-vector kernel's operands
        half w1[NR0][16], w2[NR0][16];
        half sc8[NR0][8];
        half d[NR0], dmin[NR0];

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const uint16_t * sc = (device const uint16_t *)xr[row][ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *)xr[row][ib].qs + 16 * iq + 4 * ir;
            device const uint16_t * q2 = q1 + 32;
            device const half     * dh = &xr[row][ib].d;

            uint16_t sc16[4];
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            FOR_UNROLL (short k = 0; k < 4; ++k) {
                sc8[row][2*k + 0] = sc16[k] & 0xFF;
                sc8[row][2*k + 1] = sc16[k] >> 8;
            }

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                w1[row][4*i + 0] = q1[i] & 0x000F;
                w1[row][4*i + 1] = q1[i] & 0x0F00;
                w1[row][4*i + 2] = q1[i] & 0x00F0;
                w1[row][4*i + 3] = q1[i] & 0xF000;
                w2[row][4*i + 0] = q2[i] & 0x000F;
                w2[row][4*i + 1] = q2[i] & 0x0F00;
                w2[row][4*i + 2] = q2[i] & 0x00F0;
                w2[row][4*i + 3] = q2[i] & 0xF000;
            }

            d[row]    = dh[0];
            dmin[row] = dh[1];
        }

        _Pragma("clang loop unroll(disable)")
        for (short t = 0; t < NT; ++t) {
            device const float * yt = y4 + t*ystride;

            float yl[16];
            float yh[16];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};

            for (short i = 0; i < 8; ++i) {
                yl[i+0] = yt[i+  0]; sumy[0] += yl[i+0];
                yl[i+8] = yt[i+ 32]; sumy[1] += yl[i+8];
                yh[i+0] = yt[i+128]; sumy[2] += yh[i+0];
                yh[i+8] = yt[i+160]; sumy[3] += yh[i+8];
            }

            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                float4 acc2 = {0.f, 0.f, 0.f, 0.f};

                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    acc1[0] += yl[2*i + 0] * (float)w1[row][4*i + 0];
                    acc1[1] += yl[2*i + 1] * (float)w1[row][4*i + 1];
                    acc1[2] += yl[2*i + 8] * (float)w1[row][4*i + 2];
                    acc1[3] += yl[2*i + 9] * (float)w1[row][4*i + 3];
                    acc2[0] += yh[2*i + 0] * (float)w2[row][4*i + 0];
                    acc2[1] += yh[2*i + 1] * (float)w2[row][4*i + 1];
                    acc2[2] += yh[2*i + 8] * (float)w2[row][4*i + 2];
                    acc2[3] += yh[2*i + 9] * (float)w2[row][4*i + 3];
                }

                thread const half * s8 = sc8[row];
                sumf[t][row] += d[row] * ((acc1[0] + 1.f/256.f * acc1[1]) * (float)s8[0] +
                                          (acc1[2] + 1.f/256.f * acc1[3]) * (float)s8[1] * 1.f/16.f +
                                          (acc2[0] + 1.f/256.f * acc2[1]) * (float)s8[4] +
                                          (acc2[2] + 1.f/256.f * acc2[3]) * (float)s8[5] * 1.f/16.f) -
                                dmin[row] * (sumy[0] * (float)s8[2] + sumy[1] * (float)s8[3] + sumy[2] * (float)s8[6] + sumy[3] * (float)s8[7]);
            }
        }

        y4 += 4 * QK_K;
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device float * dst_f32 = (device float *) dst + (uint64_t)t*args.ne0;
        for (short row = 0; row < NR0 && first_row + row < args.ne01; ++row) {
            const float sum_all = simd_sum(sumf[t][row]);
            if (tiisg == 0) {
                dst_f32[first_row + row] = sum_all;
            }
        }
    }
}

template<short NR0, short NT>
void kernel_mul_mv_q5_K_f32_nt_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int first_row = (tgpig.x * NSG + sgitg) * NR0;

    device const block_q5_K * xr[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        xr[row] = (device const block_q5_K *) (src0 + (uint64_t)min(first_row + row, args.ne01 - 1)*args.nb01);
    }

    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = 0.f;
        }
    }

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    const uint64_t ystride = args.nb11/sizeof(float);
    device const float * y1 = (device const float *) src1 + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        // the codes with their fifth bit and the scales as half, all exact (at most 496 and 63), so
        // each product below has the 1-vector kernel's operands
        half w[NR0][32];
        half sc8[NR0][8];
        half d[NR0], dmin[NR0];

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const uint8_t * q1 = xr[row][i].qs + q_offset;
            device const uint8_t * q2 = q1 + 64;
            device const uint8_t * qh = xr[row][i].qh + l0;
            device const half * dh = &xr[row][i].d;
            device const uint16_t * a = (device const uint16_t *)xr[row][i].scales + iq;

            uint16_t sc16[4];
            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
            FOR_UNROLL (short k = 0; k < 4; ++k) {
                sc8[row][2*k + 0] = sc16[k] & 0xFF;
                sc8[row][2*k + 1] = sc16[k] >> 8;
            }

            FOR_UNROLL (short l = 0; l < 8; ++l) {
                const uint8_t h = qh[l];
                w[row][4*l + 0] = (q1[l] & 0x0F) + (h & hm1 ? 16  : 0);
                w[row][4*l + 1] = (q1[l] & 0xF0) + (h & hm2 ? 256 : 0);
                w[row][4*l + 2] = (q2[l] & 0x0F) + (h & hm3 ? 16  : 0);
                w[row][4*l + 3] = (q2[l] & 0xF0) + (h & hm4 ? 256 : 0);
            }

            d[row]    = dh[0];
            dmin[row] = dh[1];
        }

        _Pragma("clang loop unroll(disable)")
        for (short t = 0; t < NT; ++t) {
            device const float * yt1 = y1 + t*ystride;
            device const float * yt2 = yt1 + 128;

            float yl[16], yh[16];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short l = 0; l < 8; ++l) {
                yl[l+0] = yt1[l+ 0]; sumy[0] += yl[l+0];
                yl[l+8] = yt1[l+32]; sumy[1] += yl[l+8];
                yh[l+0] = yt2[l+ 0]; sumy[2] += yh[l+0];
                yh[l+8] = yt2[l+32]; sumy[3] += yh[l+8];
            }

            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                float4 acc1 = {0.f};
                FOR_UNROLL (short l = 0; l < 8; ++l) {
                    acc1[0] += yl[l+0] * (float)w[row][4*l + 0];
                    acc1[1] += yl[l+8] * (float)w[row][4*l + 1];
                    acc1[2] += yh[l+0] * (float)w[row][4*l + 2];
                    acc1[3] += yh[l+8] * (float)w[row][4*l + 3];
                }

                thread const half * s8 = sc8[row];
                sumf[t][row] += d[row] * ((float)s8[0] * acc1[0] +
                                          (float)s8[1] * (acc1[1]/16.f) +
                                          (float)s8[4] * acc1[2] +
                                          (float)s8[5] * (acc1[3]/16.f)) -
                                dmin[row] * (sumy[0] * (float)s8[2] + sumy[1] * (float)s8[3] + sumy[2] * (float)s8[6] + sumy[3] * (float)s8[7]);
            }
        }

        y1 += 4 * QK_K;
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device float * dst_f32 = (device float *) dst + (uint64_t)t*args.ne0;
        for (short row = 0; row < NR0 && first_row + row < args.ne01; ++row) {
            const float tot = simd_sum(sumf[t][row]);
            if (tiisg == 0) {
                dst_f32[first_row + row] = tot;
            }
        }
    }
}

template<short NR0, short NT>
kernel void kernel_mul_mv_q4_K_f32_nt(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_nt_impl<NR0, NT>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short NR0, short NT>
kernel void kernel_mul_mv_q5_K_f32_nt(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_nt_impl<NR0, NT>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_q4_K_f32_nt<N_R0_Q4_K, 2>) kernel_mul_mv_k_nt_t;

template [[host_name("kernel_mul_mv_q4_K_f32_t2")]] kernel kernel_mul_mv_k_nt_t kernel_mul_mv_q4_K_f32_nt<N_R0_Q4_K_NT, 2>;
template [[host_name("kernel_mul_mv_q4_K_f32_t3")]] kernel kernel_mul_mv_k_nt_t kernel_mul_mv_q4_K_f32_nt<N_R0_Q4_K_NT, 3>;
template [[host_name("kernel_mul_mv_q4_K_f32_t4")]] kernel kernel_mul_mv_k_nt_t kernel_mul_mv_q4_K_f32_nt<N_R0_Q4_K_NT, 4>;
template [[host_name("kernel_mul_mv_q5_K_f32_t2")]] kernel kernel_mul_mv_k_nt_t kernel_mul_mv_q5_K_f32_nt<N_R0_Q5_K_NT, 2>;
template [[host_name("kernel_mul_mv_q5_K_f32_t3")]] kernel kernel_mul_mv_k_nt_t kernel_mul_mv_q5_K_f32_nt<N_R0_Q5_K_NT, 3>;
template [[host_name("kernel_mul_mv_q5_K_f32_t4")]] kernel kernel_mul_mv_k_nt_t kernel_mul_mv_q5_K_f32_nt<N_R0_Q5_K_NT, 4>;

// The Q6_K matrix-vector kernels' lanes: a simdgroup's 32 lanes are 16 pairs (tid) of two halves
// (ix); lane tid holds 4 consecutive values in each of 4 runs 32 apart of a block's 256.
struct q6_K_lane {
    short ix, is, y_offset, q_offset_l, q_offset_h;
};

static inline q6_K_lane q6_K_lane_of(ushort tiisg) {
    const short tid = tiisg/2;
    const short ip  = tid/8;  // 0 or 1
    const short l0  = 4*(tid%8);
    return {(short)(tiisg%2), (short)(8*ip + l0/16), (short)(128*ip + l0), (short)(64*ip + l0), (short)(32*ip + l0)};
}

// The lane's 16 codes of block xb, w[k] those of run k (exact in half: -32 to 31), and the scales of
// its 4 runs. Each run's 4 codes come out of 32-bit words at once, byte l of a word holding value l:
// the masks keep the bits that a shift carries across bytes out. The block is 210 bytes, so the
// words are read as two 16-bit halves (a block may start at an address of 2 mod 4).
static inline void q6_K_decode(device const block_q6_K * xb, q6_K_lane ln, thread half4 * w, thread int8_t * s) {
    device const uint16_t * q1 = (device const uint16_t *) (xb->ql + ln.q_offset_l);
    device const uint16_t * q2 = q1 + 16;
    device const uint16_t * qh = (device const uint16_t *) (xb->qh + ln.q_offset_h);
    const uint l1 = q1[0] | (uint)q1[1] << 16;
    const uint l2 = q2[0] | (uint)q2[1] << 16;
    const uint h  = qh[0] | (uint)qh[1] << 16;
    w[0] = half4(as_type<uchar4>(( l1       & 0x0F0F0F0F) | ((h & 0x03030303) << 4))) - 32.h;
    w[1] = half4(as_type<uchar4>(( l2       & 0x0F0F0F0F) | ((h & 0x0C0C0C0C) << 2))) - 32.h;
    w[2] = half4(as_type<uchar4>(((l1 >> 4) & 0x0F0F0F0F) | ( h & 0x30303030)))       - 32.h;
    w[3] = half4(as_type<uchar4>(((l2 >> 4) & 0x0F0F0F0F) | ((h >> 2) & 0x30303030))) - 32.h;
    device const int8_t * sc = xb->scales + ln.is;
    FOR_UNROLL (short k = 0; k < 4; ++k) {
        s[k] = sc[2*k];
    }
}

// The lane's 16 inputs of the block that starts at y, yl[k] those of run k (16-byte aligned: the
// vectors start at aligned offsets and the lane's runs at multiples of 4 values).
static inline void q6_K_inputs(device const float * y, q6_K_lane ln, thread float4 * yl) {
    device const float4 * y4 = (device const float4 *) (y + ln.y_offset);
    FOR_UNROLL (short k = 0; k < 4; ++k) {
        yl[k] = y4[8*k];
    }
}

// The lane's share of a block's product: each run's sum scaled by its scale, then by the block's d.
// Chains of fma: under fast math the compiler would contract plain products and sums each kernel
// its own way, and the n-vector kernels must give the 1-vector kernel's bits.
static inline float q6_K_block(thread const float4 * yl, thread const half4 * w, thread const int8_t * s, half d) {
    float r = 0.f;
    FOR_UNROLL (short k = 0; k < 4; ++k) {
        const float4 wk = float4(w[k]);
        float sum = yl[k][0] * wk[0];
        FOR_UNROLL (short l = 1; l < 4; ++l) {
            sum = fma(yl[k][l], wk[l], sum);
        }
        r = fma(sum, (float)s[k], r);
    }
    return d * r;
}

// N_R0_Q6_K rows per simdgroup, the two halves of a simdgroup taking a row's blocks in turn, for NT
// vectors at once (vector t at src1 + t*nb11, its result at dst + t*ne0): each lane decodes its codes
// of a block once for all of them. Under the compiler's fast math the same sums in kernels of
// different code may round apart, so the 1-vector kernel is this template's NT 1 instance: `magma
// kernels` holds each vector's result to its 1-vector launch's bit for bit. The vector loop stays
// rolled: unrolled, the compiler keeps several vectors live and spills. Rows past the matrix read its
// last row and write nothing.
template<short NT>
kernel void kernel_mul_mv_q6_K_f32_nt(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NR0 = N_R0_Q6_K;

    const int nb = args.ne00/QK_K;
    const int first_row = (tgpig.x * NSG + sgitg) * NR0;
    const q6_K_lane ln = q6_K_lane_of(tiisg);

    device const block_q6_K * xr[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        xr[row] = (device const block_q6_K *) (src0 + (uint64_t)min(first_row + row, args.ne01 - 1)*args.nb01);
    }

    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = 0.f;
        }
    }

    const uint64_t ystride = args.nb11/sizeof(float);
    device const float * yy = (device const float *) src1;

    for (int i = ln.ix; i < nb; i += 2) {
        half4 w[NR0][4];
        int8_t s[NR0][4];
        half d[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            q6_K_decode(&xr[row][i], ln, w[row], s[row]);
            d[row] = xr[row][i].d;
        }

        _Pragma("clang loop unroll(disable)")
        for (short t = 0; t < NT; ++t) {
            float4 yl[4];
            q6_K_inputs(yy + t*ystride + i*QK_K, ln, yl);
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                sumf[t][row] += q6_K_block(yl, w[row], s[row], d[row]);
            }
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float sum_all = simd_sum(sumf[t][row]);
            if (tiisg == 0 && first_row + row < args.ne0) {
                ((device float *) dst)[(uint64_t)t*args.ne0 + first_row + row] = sum_all;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_q6_K_f32_nt<2>) kernel_mul_mv_q6_K_nt_t;

template [[host_name("kernel_mul_mv_q6_K_f32")]]    kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_f32_nt<1>;
template [[host_name("kernel_mul_mv_q6_K_f32_t2")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_f32_nt<2>;
template [[host_name("kernel_mul_mv_q6_K_f32_t3")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_f32_nt<3>;
template [[host_name("kernel_mul_mv_q6_K_f32_t4")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_f32_nt<4>;

// One row per simdgroup, for matrices with few rows: twice the simdgroups of the kernel above on the
// same rows, the same lanes and steps, for NT vectors at once as above, NT 1 the 1-vector kernel.
// Rows of the last threadgroup are read whole.
template<short NT>
kernel void kernel_mul_mv_q6_K_r1_f32_nt(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;
    const int first_row = tgpig.x * NSG + sgitg;
    const q6_K_lane ln = q6_K_lane_of(tiisg);

    device const block_q6_K * x = (device const block_q6_K *) (src0 + (uint64_t)first_row*args.nb01);

    float sumf[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        sumf[t] = 0.f;
    }

    const uint64_t ystride = args.nb11/sizeof(float);
    device const float * yy = (device const float *) src1;

    for (int i = ln.ix; i < nb; i += 2) {
        half4 w[4];
        int8_t s[4];
        q6_K_decode(&x[i], ln, w, s);
        const half d = x[i].d;

        _Pragma("clang loop unroll(disable)")
        for (short t = 0; t < NT; ++t) {
            float4 yl[4];
            q6_K_inputs(yy + t*ystride + i*QK_K, ln, yl);
            sumf[t] += q6_K_block(yl, w, s, d);
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const float sum_all = simd_sum(sumf[t]);
        if (tiisg == 0 && first_row < args.ne0) {
            ((device float *) dst)[(uint64_t)t*args.ne0 + first_row] = sum_all;
        }
    }
}

template [[host_name("kernel_mul_mv_q6_K_r1_f32")]]    kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_r1_f32_nt<1>;
template [[host_name("kernel_mul_mv_q6_K_r1_f32_t2")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_r1_f32_nt<2>;
template [[host_name("kernel_mul_mv_q6_K_r1_f32_t3")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_r1_f32_nt<3>;
template [[host_name("kernel_mul_mv_q6_K_r1_f32_t4")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_r1_f32_nt<4>;

// Rows of one block (256 values). kernel_mul_mv_q6_K_f32_nt splits a row's blocks between the two
// halves of a simdgroup (ix), so on these rows its odd lanes idle; here half ix takes rows ix*NR0 to
// ix*NR0 + NR0 - 1 of the simdgroup's 2*NR0, each lane computing what the even lane of the same tid
// computes there, for NT vectors at once, NT 1 the 1-vector kernel. Each half's sums reach the
// simd_sum on the even lanes with the odd ones at 0, as there, so every row's sum takes the same
// steps. The host launches it only when the rows fill whole threadgroups.
template<short NT>
kernel void kernel_mul_mv_q6_K_k256_f32_nt(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NR0 = N_R0_Q6_K;

    const int first_row = (tgpig.x * NSG + sgitg) * 2 * NR0;
    const q6_K_lane ln = q6_K_lane_of(tiisg);

    half4 w[NR0][4];
    int8_t s[NR0][4];
    half d[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        device const block_q6_K * xb = (device const block_q6_K *) (src0 + (uint64_t)(first_row + ln.ix*NR0 + row)*args.nb01);
        q6_K_decode(xb, ln, w[row], s[row]);
        d[row] = xb->d;
    }

    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = 0.f;
        }
    }

    const uint64_t ystride = args.nb11/sizeof(float);
    device const float * yy = (device const float *) src1;

    _Pragma("clang loop unroll(disable)")
    for (short t = 0; t < NT; ++t) {
        float4 yl[4];
        q6_K_inputs(yy + t*ystride, ln, yl);
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] += q6_K_block(yl, w[row], s[row], d[row]);
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device float * dst_f32 = (device float *) dst + (uint64_t)t*args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float odd = simd_shuffle_xor(sumf[t][row], 1);  // the odd half's sums on the even lanes
            const float lo = simd_sum(ln.ix == 0 ? sumf[t][row] : 0.f);
            const float hi = simd_sum(ln.ix == 0 ? odd : 0.f);
            if (tiisg == 0) {
                dst_f32[first_row + row]       = lo;
                dst_f32[first_row + NR0 + row] = hi;
            }
        }
    }
}

template [[host_name("kernel_mul_mv_q6_K_k256_f32")]]    kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_k256_f32_nt<1>;
template [[host_name("kernel_mul_mv_q6_K_k256_f32_t2")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_k256_f32_nt<2>;
template [[host_name("kernel_mul_mv_q6_K_k256_f32_t3")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_k256_f32_nt<3>;
template [[host_name("kernel_mul_mv_q6_K_k256_f32_t4")]] kernel kernel_mul_mv_q6_K_nt_t kernel_mul_mv_q6_K_k256_f32_nt<4>;

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short nrep = FC_mul_mv_split ? FC_mul_mv_nrep : 1;  // 32/nb32 when split
    const short ntx  = 32 / nrep;
    const short nrl  = nr0 / nrep;  // the rows a lane takes

    const short ix   = tiisg % ntx;
    const short irep = nrep > 1 ? tiisg / ntx : 0;

    const short row0 = nrl * irep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    // For each 7-bit sign index, byte j 0xff where weight j of the 8 is negative, else 0.
    threadgroup uint2    * smasks  = (threadgroup uint2    *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) {
            // a nibble's bit j to bit 8 j (the four shifted copies do not overlap), then to a whole byte
            const uint s = ksigns_iq2xs[pos + i];
            smasks[pos + i] = uint2((((s & 15u)*0x00204081u) & 0x01010101u)*0xffu,
                                    (((s >> 4)*0x00204081u) & 0x01010101u)*0xffu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short r = 0; r < nrl; r++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            // The 8 signed weights of a grid row 4 bytes at a time: grid bytes are never 0, so the
            // XOR and the added 1 negate each masked byte without a carry into the next.
            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const uint2 m = smasks[q2[l] >> 9];
                const uint2 w = (((const threadgroup uint2 *) svalues)[q2[l] & 511] ^ m) + (m & 0x01010101u);
                const char4 w0 = as_type<char4>(w.x), w1 = as_type<char4>(w.y);
                for (short j = 0; j < 4; ++j) {
                    sum1 += yl[8*l + j] * w0[j];
                }
                for (short j = 0; j < 4; ++j) {
                    sum1 += yl[8*l + 4 + j] * w1[j];
                }
            }
            for (short l = 2; l < 4; ++l) {
                const uint2 m = smasks[q2[l] >> 9];
                const uint2 w = (((const threadgroup uint2 *) svalues)[q2[l] & 511] ^ m) + (m & 0x01010101u);
                const char4 w0 = as_type<char4>(w.x), w1 = as_type<char4>(w.y);
                for (short j = 0; j < 4; ++j) {
                    sum2 += yl[8*l + j] * w0[j];
                }
                for (short j = 0; j < 4; ++j) {
                    sum2 += yl[8*l + 4 + j] * w1[j];
                }
            }
            sumf[r] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_iq_reduce_and_write<nr0>(dst_f32, sumf, nrl, ntx, first_row + row0, args.ne0, 0.25f, tiisg);
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short nrep = FC_mul_mv_split ? FC_mul_mv_nrep : 1;  // 32/nb32 when split
    const short ntx  = 32 / nrep;
    const short nrl  = nr0 / nrep;  // the rows a lane takes

    const short ix   = tiisg % ntx;
    const short irep = nrep > 1 ? tiisg / ntx : 0;

    const short row0 = nrl * irep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short r = 0; r < nrl; r++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[r] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_iq_reduce_and_write<nr0>(dst_f32, sumf, nrl, ntx, first_row + row0, args.ne0, 0.5f, tiisg);
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short nrep = FC_mul_mv_split ? FC_mul_mv_nrep : 1;  // 32/nb32 when split
    const short ntx  = 32 / nrep;
    const short nrl  = nr0 / nrep;  // the rows a lane takes

    const short ix   = tiisg % ntx;
    const short irep = nrep > 1 ? tiisg / ntx : 0;

    const short row0 = nrl * irep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short r = 0; r < nrl; r++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[r] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_iq_reduce_and_write<nr0>(dst_f32, sumf, nrl, ntx, first_row + row0, args.ne0, 1.f, tiisg);
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
static inline void mul_mv_id_impl(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const int32_t * slots,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg,
        ushort3 ntg) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];
    if (i02 >= 0) i02 = slots[i02];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    if (i02 < 0 || i02 >= args.ne02) {
        device float * dst_f32 = (device float *) dst_cur;
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const int32_t * slots,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    mul_mv_id_impl<disp_fn>(args, src0s, src1, dst, ids, slots, shmem, tgpig, tiitg, tiisg, sgitg, ntg);
}

// Two gathered products over the same inputs, ids and slot table in one launch (the experts' gate
// and up): grid z is twice kernel_mul_mv_id's, its low bit picks src0s and dst or src0s_b and dst_b.
template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id_pair(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const int32_t * slots,
        device const char * src0s_b,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const bool second = tgpig.z & 1;
    tgpig.z >>= 1;
    mul_mv_id_impl<disp_fn>(args, second ? src0s_b : src0s, src1, second ? dst_b : dst, ids, slots, shmem, tgpig,
                            tiitg, tiisg, sgitg, ntg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>) kernel_mul_mv_id_t;
typedef decltype(kernel_mul_mv_id_pair<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>) kernel_mul_mv_id_pair_t;

template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;

template [[host_name("kernel_mul_mv_id_pair_iq2_xs_f32")]]  kernel kernel_mul_mv_id_pair_t kernel_mul_mv_id_pair<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_pair_iq3_xxs_f32")]] kernel kernel_mul_mv_id_pair_t kernel_mul_mv_id_pair<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_pair_iq3_s_f32")]]   kernel kernel_mul_mv_id_pair_t kernel_mul_mv_id_pair<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_pair_iq4_xs_f32")]]  kernel kernel_mul_mv_id_pair_t kernel_mul_mv_id_pair<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_pair_q4_0_f32")]]    kernel kernel_mul_mv_id_pair_t kernel_mul_mv_id_pair<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_pair_q2_K_f32")]]    kernel kernel_mul_mv_id_pair_t kernel_mul_mv_id_pair<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_pair_q4_K_f32")]]    kernel kernel_mul_mv_id_pair_t kernel_mul_mv_id_pair<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;

// The experts' gate and up of kernel_mul_mv_id_pair and the swiglu kernel after them in one launch,
// IQ2_XS rows that are not split (a whole row a simdgroup, ntx 32). A
// threadgroup's two simdgroups take the same nr0 rows, the first of the gate and the second of the
// up, each through kernel_mul_mv_iq2_xs_f32_impl's loop (copied verbatim, the tuned kernel left as
// it is), so each reads as a simdgroup of the pair does; after a barrier both simdgroups' sums go
// into the sign tables' first bytes and the first simdgroup's lanes write swiglu's result, one row
// a lane, y bit for bit the two launches'. The threadgroup memory stays the single kernel's, as one
// more 32 bytes may cost a resident threadgroup. `magma kernels` compares them on every such layer.
template<int nr0>
void kernel_mul_mv_iq2_xs_swiglu_impl(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0g,
        device const char * src0u,
        device const char * src1,
        device       float * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb   = args.ne00/QK_K;
    const int nb32 = nb * (QK_K / 32);

    const int first_row = tgpig.x * nr0;

    device const float * y = (device const float *) src1;

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint2    * smasks  = (threadgroup uint2    *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) {
            const uint s = ksigns_iq2xs[pos + i];
            smasks[pos + i] = uint2((((s & 15u)*0x00204081u) & 0x01010101u)*0xffu,
                                    (((s >> 4)*0x00204081u) & 0x01010101u)*0xffu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * tiisg;

    for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = (device const block_iq2_xs *) ((sgitg ? src0u : src0g) + first_row*args.nb01) + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const uint2 m = smasks[q2[l] >> 9];
                const uint2 w = (((const threadgroup uint2 *) svalues)[q2[l] & 511] ^ m) + (m & 0x01010101u);
                const char4 w0 = as_type<char4>(w.x), w1 = as_type<char4>(w.y);
                for (short j = 0; j < 4; ++j) {
                    sum1 += yl[8*l + j] * w0[j];
                }
                for (short j = 0; j < 4; ++j) {
                    sum1 += yl[8*l + 4 + j] * w1[j];
                }
            }
            for (short l = 2; l < 4; ++l) {
                const uint2 m = smasks[q2[l] >> 9];
                const uint2 w = (((const threadgroup uint2 *) svalues)[q2[l] & 511] ^ m) + (m & 0x01010101u);
                const char4 w0 = as_type<char4>(w.x), w1 = as_type<char4>(w.y);
                for (short j = 0; j < 4; ++j) {
                    sum2 += yl[8*l + j] * w0[j];
                }
                for (short j = 0; j < 4; ++j) {
                    sum2 += yl[8*l + 4 + j] * w1[j];
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * 32;
    }

    // The gate's sums in s[0, nr0), the up's in s[nr0, 2 nr0), over the tables once both are read.
    threadgroup float * s = (threadgroup float *) shmem;
    float r[nr0];
    for (short row = 0; row < nr0; ++row) {
        r[row] = simd_sum(sumf[row]) * 0.25f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        for (short row = 0; row < nr0; ++row) {
            s[sgitg*nr0 + row] = r[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg < nr0 && first_row + tiisg < args.ne0) {
        const float x = s[tiisg];
        dst[first_row + tiisg] = x/(1.0f + exp(-x))*s[nr0 + tiisg];
    }
}

// The slot lookup of mul_mv_id_impl, one output: grid z is token * nei0 + slot as
// kernel_mul_mv_id's, and an expert outside the pool writes zeros, as silu(0) * 0 of the pair's.
[[host_name("kernel_mul_mv_id_swiglu_iq2_xs_f32")]]
kernel void kernel_mul_mv_id_swiglu_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const int32_t * slots,
        device const char * src0s_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];
    if (i02 >= 0) i02 = slots[i02];

    device float * dst_cur = (device float *) dst + (idx*args.ne0 + iid1*args.ne1*args.ne0);

    if (i02 < 0 || i02 >= args.ne02) {
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_cur[i0] = 0.0f;
        }
        return;
    }

    device const char * src1_cur = src1 + (idx % args.ne11)*args.nb11 + iid1*args.nb12;

    kernel_mul_mv_iq2_xs_swiglu_impl<N_R0_IQ2_XS>(args, src0s + i02*args.nb02, src0s_b + i02*args.nb02,
                                                         src1_cur, dst_cur, shmem, tgpig, tiisg, sgitg);
}

// kernel_mul_mv_id_swiglu_iq2_xs_f32 for an IQ2_XS gate and an IQ3_S up of the same shape:
// the first simdgroup runs the IQ2_XS loop above on the gate's nr0 rows, the second
// kernel_mul_mv_iq3_s_f32_impl's loop (copied verbatim) on the same rows of the up, whole rows a
// simdgroup; both types' tables are read before one barrier, no barrier inside the branches. Each
// row's sum takes the single kernels' steps whatever rows share the simdgroup, and the epilogue is
// helper_mv_iq_reduce_and_write's whole-row sum times the type's scale, then swiglu's x/(1 + exp(-x))*u.
// The up's rows and slots are packed: its row is ne00/QK_K blocks and its slot ne01 rows (the host
// checks both).
template<int nr0>
void kernel_mul_mv_iq2_xs_iq3_s_swiglu_impl(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0g,
        device const char * src0u,
        device const char * src1,
        device       float * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const int nb   = args.ne00/QK_K;
    const int nb32 = nb * (QK_K / 32);
    const uint64_t nb01u = (uint64_t) nb*sizeof(block_iq3_s);

    const int first_row = tgpig.x * nr0;

    device const float * y = (device const float *) src1;

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint2    * smasks  = (threadgroup uint2    *)(svalues + 512);
    threadgroup uint32_t * svalues3 = (threadgroup uint32_t *)(smasks + 128);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        for (int i = 0; i < nval; ++i) svalues3[pos + i] = iq3s_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) {
            const uint s = ksigns_iq2xs[pos + i];
            smasks[pos + i] = uint2((((s & 15u)*0x00204081u) & 0x01010101u)*0xffu,
                                    (((s >> 4)*0x00204081u) & 0x01010101u)*0xffu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * tiisg;

    if (sgitg == 0) {
        for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
            for (short i = 0; i < 32; ++i) {
                yl[i] = y4[i];
            }

            const int ibl = ib32 / (QK_K / 32);
            const int ib  = ib32 % (QK_K / 32);

            device const block_iq2_xs * xr = (device const block_iq2_xs *) (src0g + first_row*args.nb01) + ibl;
            device const uint16_t * q2 = xr->qs + 4 * ib;
            device const uint8_t  * sc = xr->scales + ib;
            device const half * dh = &xr->d;

            for (short row = 0; row < nr0; row++) {
                const float db = dh[0];
                const uint8_t ls1 = sc[0] & 0xf;
                const uint8_t ls2 = sc[0] >>  4;
                const float d1 = db * (0.5f + ls1);
                const float d2 = db * (0.5f + ls2);

                float sum1 = 0, sum2 = 0;
                for (short l = 0; l < 2; ++l) {
                    const uint2 m = smasks[q2[l] >> 9];
                    const uint2 w = (((const threadgroup uint2 *) svalues)[q2[l] & 511] ^ m) + (m & 0x01010101u);
                    const char4 w0 = as_type<char4>(w.x), w1 = as_type<char4>(w.y);
                    for (short j = 0; j < 4; ++j) {
                        sum1 += yl[8*l + j] * w0[j];
                    }
                    for (short j = 0; j < 4; ++j) {
                        sum1 += yl[8*l + 4 + j] * w1[j];
                    }
                }
                for (short l = 2; l < 4; ++l) {
                    const uint2 m = smasks[q2[l] >> 9];
                    const uint2 w = (((const threadgroup uint2 *) svalues)[q2[l] & 511] ^ m) + (m & 0x01010101u);
                    const char4 w0 = as_type<char4>(w.x), w1 = as_type<char4>(w.y);
                    for (short j = 0; j < 4; ++j) {
                        sum2 += yl[8*l + j] * w0[j];
                    }
                    for (short j = 0; j < 4; ++j) {
                        sum2 += yl[8*l + 4 + j] * w1[j];
                    }
                }
                sumf[row] += d1 * sum1 + d2 * sum2;

                dh += args.nb01/2;
                q2 += args.nb01/2;
                sc += args.nb01;
            }

            y4 += 32 * 32;
        }
    } else {
        device const block_iq3_s * x = (device const block_iq3_s *) (src0u + first_row*nb01u);
        for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
            for (short i = 0; i < 32; ++i) {
                yl[i] = y4[i];
            }

            const int ibl = ib32 / (QK_K / 32);
            const int ib  = ib32 % (QK_K / 32);

            device const block_iq3_s * xr = x + ibl;
            device const uint8_t * qs = xr->qs + 8 * ib;
            device const uint8_t * qh = xr->qh + ib;
            device const uint8_t * sc = xr->scales + (ib/2);
            device const uint8_t * signs = xr->signs + 4 * ib;
            device const half * dh = &xr->d;

            for (short r = 0; r < nr0; r++) {
                const float db = dh[0];
                const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

                float2 sum = {0};
                for (short l = 0; l < 4; ++l) {
                    const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues3 + 256 : svalues3;
                    const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues3 + 256 : svalues3;
                    const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                    const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                    for (short j = 0; j < 4; ++j) {
                        sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                        sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                    }
                }
                sumf[r] += d * (sum[0] + sum[1]);

                dh    += nb01u/2;
                qs    += nb01u;
                qh    += nb01u;
                sc    += nb01u;
                signs += nb01u;
            }

            y4 += 32 * 32;
        }
    }

    // The gate's sums in s[0, nr0), the up's in s[nr0, 2 nr0), over the tables once both are read.
    threadgroup float * s = (threadgroup float *) shmem;
    const float scale = sgitg ? 1.f : 0.25f;
    float r[nr0];
    for (short row = 0; row < nr0; ++row) {
        r[row] = simd_sum(sumf[row]) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        for (short row = 0; row < nr0; ++row) {
            s[sgitg*nr0 + row] = r[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg < nr0 && first_row + tiisg < args.ne0) {
        const float x = s[tiisg];
        dst[first_row + tiisg] = x/(1.0f + exp(-x))*s[nr0 + tiisg];
    }
}

// kernel_mul_mv_id_swiglu_iq2_xs_f32's slot lookup; the up's slot i02 starts at i02 times its
// ne01 packed rows.
[[host_name("kernel_mul_mv_id_swiglu_iq2_xs_iq3_s_f32")]]
kernel void kernel_mul_mv_id_swiglu_iq2_xs_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const int32_t * slots,
        device const char * src0s_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];
    if (i02 >= 0) i02 = slots[i02];

    device float * dst_cur = (device float *) dst + (idx*args.ne0 + iid1*args.ne1*args.ne0);

    if (i02 < 0 || i02 >= args.ne02) {
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_cur[i0] = 0.0f;
        }
        return;
    }

    device const char * src1_cur = src1 + (idx % args.ne11)*args.nb11 + iid1*args.nb12;
    const uint64_t nb02u = (uint64_t)(args.ne00/QK_K)*sizeof(block_iq3_s)*args.ne01;

    kernel_mul_mv_iq2_xs_iq3_s_swiglu_impl<N_R0_IQ2_XS>(args, src0s + i02*args.nb02, src0s_b + i02*nb02u,
                                                         src1_cur, dst_cur, shmem, tgpig, tiisg, sgitg);
}

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rows       [[function_constant(FC_GATED_DELTA_NET + 3)]];
constant bool  FC_gated_delta_net_write_rows [[function_constant(FC_GATED_DELTA_NET_WRITE_ROWS)]];
constant bool  FC_gated_delta_net_raw_gates  [[function_constant(FC_GATED_DELTA_NET_RAW_GATES)]];

template<short NSG, short LANES_PER_ROW>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device const char * rows,
        device const char * write_rows,
        device       char * state_dst,
        device       char * dst,
        device const char * raw_dt_bias,
        device const char * raw_a,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v        FC_gated_delta_net_ne20
#define G          FC_gated_delta_net_ne30
#define K          FC_gated_delta_net_K
#define HAS_ROWS   FC_gated_delta_net_rows
#define WRITE_ROWS FC_gated_delta_net_write_rows
#define RAW_GATES  FC_gated_delta_net_raw_gates

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    constexpr short SEG = NSG*(32/LANES_PER_ROW);
    const uint lane = tx % LANES_PER_ROW;
    const uint i20 = (tgpig.x*NSG + ty)*(32/LANES_PER_ROW) + tx/LANES_PER_ROW;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state read base. scratch mode: layout [S_v, S_v, H, n_seqs] (s0
    // only), per-seq stride H*D. rows mode: s is a 2D cache view with D-wide
    // contiguous rows; seq i23's live state is at cache row rows[i23].
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_seq_base = HAS_ROWS
        ? ((uint)((device const int *) rows)[i23])*(uint)(args.ne21*S_v*S_v)
        : (i23*args.ne21)*S_v*S_v;
    const uint state_in_base = state_seq_base + i21*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[SEG];

    FOR_UNROLL (short j = 0; j < SEG; j++) {
        const short is = lane*SEG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // raw gates: beta -> sigmoid(beta), g -> a[h] * softplus(g + dt_bias[h]); same formulas
    // as the unary kernels the graph used to run separately
    const float rg_bias = RAW_GATES ? ((device const float *) raw_dt_bias)[i21] : 0.0f;
    const float rg_a    = RAW_GATES ? ((device const float *) raw_a)[i21]       : 0.0f;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            float g0 = g_ptr[0];
            if (RAW_GATES) {
                const float x = g0 + rg_bias;
                g0 = rg_a * ((x > 20.0f) ? x : log(1.0f + exp(x)));
            }
            const float g_exp = exp(g0);

            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = lane*SEG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = lane*SEG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        for (short offset = 1; offset < LANES_PER_ROW; offset <<= 1) {
            s_k += simd_shuffle_xor(s_k, offset);
        }

        float bt = b_ptr[0];
        if (RAW_GATES) {
            bt = 1.0f / (1.0f + exp(-bt));
        }

        const float d = (v_ptr[i20] - s_k)*bt;

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < SEG; j++) {
            const short is = lane*SEG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        for (short offset = 1; offset < LANES_PER_ROW; offset <<= 1) {
            y += simd_shuffle_xor(y, offset);
        }

        if (lane == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                // the WRITE_ROWS fold still populates the op's own snapshot output
                // (state_out == dst + attn_size unless the cache cpy is fused in)
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < SEG; j++) {
                    const short is = lane*SEG + j;
                    dst_state[is] = ls[j];
                }

                if (WRITE_ROWS) {
                    // additionally scatter into the state cache in place of
                    // the folded SET_ROWS. The written slots are the leading
                    // min(T, K) ones (slot 0 = final state), so target_slot
                    // indexes the compact row-index input directly.
                    const uint64_t row = ((device const int64_t *) write_rows)[(uint)target_slot * args.ne23 + i23];
                    device float * dst_rows = (device float *) state_dst + row * (uint64_t)(S_v * S_v * args.ne21)
                        + (uint) i21 * S_v * S_v + i20 * S_v;
                    FOR_UNROLL (short j = 0; j < SEG; j++) {
                        const short is = lane*SEG + j;
                        dst_rows[is] = ls[j];
                    }
                }
            }
        }
    }

    if (K == 1) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < SEG; j++) {
            const short is = lane*SEG + j;
            dst_state[is] = ls[j];
        }

        if (WRITE_ROWS) {
            // single snapshot slot: scatter it to the cache row in place of
            // the folded SET_ROWS, same as the K > 1 branch above
            const uint64_t row = ((device const int64_t *) write_rows)[i23];
            device float * dst_rows = (device float *) state_dst + row * (uint64_t)(S_v * S_v * args.ne21)
                + (uint) i21 * S_v * S_v + i20 * S_v;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = lane*SEG + j;
                dst_rows[is] = ls[j];
            }
        }
    }

#undef S_v
#undef G
#undef K
#undef HAS_ROWS
#undef WRITE_ROWS
#undef RAW_GATES
}

typedef decltype(kernel_gated_delta_net_impl<4, 8>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4, 8>;
template [[host_name("kernel_gated_delta_net_f32_4_l4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4, 4>;
