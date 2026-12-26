#include <metal_stdlib>
using namespace metal;

// EXL3's 2-bit mcg decode as a matrix-vector product (a micro-kernel timed by
// `magma codetime` against the engine's IQ2_XS launch). The code follows exllamav3's definition
// (quant/codebook.cuh): a tile of 16 x 16 weights is a circular stream of 512 bits; weight p of
// the tile (row-major) takes the 16 bits from bit 2p as its state s, and its value is the sum of
// the two fp16 halves of ((s * 0xCBAC1FED) & 0x8fff8fff) ^ 0x3b603b60. The bit order inside a
// word and the order of weights in a tile are this kernel's own, not EXL3's files' (the work a
// weight is the same); a reader of those files would follow their layout. No scales: EXL3 keeps
// them in the rotations' sign vectors (had128).
//
// Lanes: a simdgroup takes one tile row (16 matrix rows); with RL rows a lane, lane l takes rows
// RL (l / S) to RL (l / S) + RL - 1 of it, S = 32 RL / 16 lanes a row group, and the tiles l % S,
// + S, ... along the row, so the S lanes of a group sum their rows with log2(S) shuffles. A row's
// 16 weights in a tile come from words r and r + 1 of the tile, the window shifts fixed at compile
// time. Each lane holds RL x NQ accumulators: 8 rows a lane spill the registers at 8 vectors, or
// at 4 with the second stream (`magma codetime` on the M1 Pro: 4.6 to 5.8 times IQ2_XS's
// time), hence fewer rows when NQ x LV passes 4.

static inline uint exl3_state(uint w0, uint w1, short j) {
    const short b = 2 * j;
    return (b == 0 ? w0 : (w0 >> b) | (w1 << (32 - b))) & 0xffffu;
}

static inline half exl3_mcg(uint s) {
    const half2 h = as_type<half2>(((s * 0xCBAC1FEDu) & 0x8fff8fffu) ^ 0x3b603b60u);
    return h.x + h.y;
}

// The 128-point Hadamard over 1/sqrt(128) of a simdgroup's values, 4 a lane.
static inline void exl3_had(thread float *v, ushort lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c, v[1] = b + d, v[2] = a - c, v[3] = b - d;
    for (ushort m = 1; m < 32; m <<= 1)
#pragma clang loop unroll(full)
        for (short k = 0; k < 4; k++) {
            const float o = simd_shuffle_xor(v[k], m);
            v[k] = (lane & m) ? o - v[k] : v[k] + o;
        }
#pragma clang loop unroll(full)
    for (short k = 0; k < 4; k++) v[k] *= 0.08838834764831845f;
}

template <short NQ, short LV, short RL>
kernel void kernel_mul_mv_exl3_mcg(constant magma_kargs_exl3 &args [[buffer(0)]],
                                   device const uint *w  [[buffer(1)]],
                                   device const uint *w2 [[buffer(2)]],
                                   device const float *x [[buffer(3)]],
                                   device float *y       [[buffer(4)]],
                                   uint tgpig [[threadgroup_position_in_grid]],
                                   ushort tiisg [[thread_index_in_simdgroup]],
                                   ushort sgitg [[simdgroup_index_in_threadgroup]],
                                   ushort nsg [[simdgroups_per_threadgroup]]) {
    const int ntc = args.ncols / MAGMA_EXL3_TILE;
    const int tr = (int)tgpig * nsg + sgitg;
    if (tr * MAGMA_EXL3_TILE >= args.nrows) return;
    constexpr short S = 2 * RL;  // lanes a row group: 32 lanes over 16 / RL groups
    const short grp = tiisg / S, slot = tiisg % S, r0 = RL * grp;
    float acc[RL][NQ];
    for (short r = 0; r < RL; r++)
        for (short q = 0; q < NQ; q++) acc[r][q] = 0.0f;
    device const uint *row = w + (uint64_t)tr * ntc * MAGMA_EXL3_TILE_WORDS;
    device const uint *row2 = w2 + (uint64_t)tr * ntc * MAGMA_EXL3_TILE_WORDS;
    for (int tc = slot; tc < ntc; tc += S) {
        uint wv[RL + 1], wv2[RL + 1];
        for (short r = 0; r <= RL; r++) wv[r] = row[tc * MAGMA_EXL3_TILE_WORDS + ((r0 + r) & 15)];
        if (LV == 2)
            for (short r = 0; r <= RL; r++) wv2[r] = row2[tc * MAGMA_EXL3_TILE_WORDS + ((r0 + r) & 15)];
        device const float *xt = x + tc * MAGMA_EXL3_TILE;
#pragma clang loop unroll(full)
        for (short j = 0; j < 16; j++) {
            float xv[NQ];
            for (short q = 0; q < NQ; q++) xv[q] = xt[q * args.ncols + j];
            for (short r = 0; r < RL; r++) {
                float v = exl3_mcg(exl3_state(wv[r], wv[r + 1], j));
                if (LV == 2) v += args.scale2 * exl3_mcg(exl3_state(wv2[r], wv2[r + 1], j));
                for (short q = 0; q < NQ; q++) acc[r][q] += v * xv[q];
            }
        }
    }
    for (short r = 0; r < RL; r++)
        for (short q = 0; q < NQ; q++) {
            float s = acc[r][q];
            for (ushort m = 1; m < S; m <<= 1) s += simd_shuffle_xor(s, m);
            if (slot == 0) y[q * args.nrows + tr * MAGMA_EXL3_TILE + r0 + r] = s;
        }
}

// Rows a lane: 8 while NQ x LV is up to 4, 4 up to 8, 2 beyond (the comment above).
typedef decltype(kernel_mul_mv_exl3_mcg<1, 1, 8>) kernel_mul_mv_exl3_t;
template [[host_name("kernel_mul_mv_exl3_mcg_q1")]] kernel kernel_mul_mv_exl3_t kernel_mul_mv_exl3_mcg<1, 1, 8>;
template [[host_name("kernel_mul_mv_exl3_mcg_q4")]] kernel kernel_mul_mv_exl3_t kernel_mul_mv_exl3_mcg<4, 1, 8>;
template [[host_name("kernel_mul_mv_exl3_mcg_q8")]] kernel kernel_mul_mv_exl3_t kernel_mul_mv_exl3_mcg<8, 1, 4>;
template [[host_name("kernel_mul_mv_exl3_mcg2_q1")]] kernel kernel_mul_mv_exl3_t kernel_mul_mv_exl3_mcg<1, 2, 8>;
template [[host_name("kernel_mul_mv_exl3_mcg2_q4")]] kernel kernel_mul_mv_exl3_t kernel_mul_mv_exl3_mcg<4, 2, 4>;
template [[host_name("kernel_mul_mv_exl3_mcg2_q8")]] kernel kernel_mul_mv_exl3_t kernel_mul_mv_exl3_mcg<8, 2, 2>;

// One simdgroup a block of 128 values of one vector (grid: blocks, vectors): lane l holds values
// 4l to 4l + 3, so the index's two low bits butterfly in registers and its five high bits across
// lanes, Sylvester's order.
kernel void kernel_had128(constant magma_kargs_had128 &args [[buffer(0)]],
                          device const float *x    [[buffer(1)]],
                          device const half *sign  [[buffer(2)]],
                          device float *y          [[buffer(3)]],
                          uint2 tgpig [[threadgroup_position_in_grid]],
                          ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint base = tgpig.y * (uint)args.n + tgpig.x * 128 + 4 * tiisg;
    const uint sbase = tgpig.x * 128 + 4 * tiisg;
    float v[4];
    for (short k = 0; k < 4; k++) v[k] = x[base + k] * float(sign[sbase + k]);
    exl3_had(v, tiisg);
    for (short k = 0; k < 4; k++) y[base + k] = v[k];
}
