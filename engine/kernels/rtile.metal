// magma's register tile: the fast mode's dense products of up to 8 vectors, 16
// matrix rows per simdgroup as two 8x8 simdgroup products against the vectors. The design follows
// Splash's GGUF register tile (github.com/paperniuk/splash, Apache-2.0,
// runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal): the weights go from device memory
// straight into the products' registers as exact half codes, with no threadgroup staging, one
// chain of products per scale group closed by its fp32 scale. Unlike Splash's, it reads the GGUF
// blocks as stored (no repacked image) and the vectors as they are (no transposed table), and it
// splits a row's blocks over the simdgroups of one threadgroup, summed in a fixed order at the end
// (and over several, for a matrix of few long rows, whose partial sums its consumer adds in order).
//
// Lanes: a lane holds elements (fm, fn) and (fm, fn + 1) of every 8x8 operand (sgmatrix lane map).
// The product is D = A B: A holds 8 matrix rows by 8 inputs, B 8 inputs by 8 vectors, D 8 rows by
// 8 vectors. Each group of 32 inputs is 4 fragments f of 8; fragment f's column k' is the input
//   in(f, k') = H (k' >> 1) + G (f >> 1) + (f & 1) + 2 (k' & 1)
// with (H, G) = (8, 4), the contiguous order: the A lane of column pair c = fn / 2 holds inputs
// 8c to 8c + 7, one 8-byte load of codes, so the 4 lanes of a row read 32 contiguous bytes; or
// (H, G) = (4, 16), the split order (Q6_K, whose two scales of a group fall on fragments 0, 1 and
// 2, 3): inputs 4c to 4c + 3 and 16 + 4c to 19 + 4c. Either way the lane's first 4 inputs make
// fragments 0 (bytes 0, 2) and 1 (bytes 1, 3), its last 4 fragments 2 and 3, and the B lane of row
// fm reads inputs b, b + 1, b + G, b + G + 1 with b = H (fm >> 1) + 2 (fm & 1).
//
// IQ4_XS takes the split order too: a byte holds inputs j and 16 + j of its group in its two nibbles,
// so one word gives the lane all 8. Its 16 values are integers, which enter as themselves.
//
// Codes enter as half(1 + q / 64): the bits 0x3C00 | q << 4, built from the code bytes with masks
// and shifts. A chain c = sum (1 + q/64) x then gives sum q x = 64 (c - sum x); the sums of each
// group's inputs come from the B lanes (three shuffles). Q8_0's signed codes and BF16's values
// enter as themselves.
//
// Invariant: a vector's result depends only on its own values and the matrix, not on the other
// vectors of the launch nor on its place among them (each D element is its own dot product, the
// group sums reduce one vector's lanes in a fixed order), so a row is the same bit for bit at any
// step size (`magma kernels` holds it). The fast math of the runtime compiler applies.
#include <metal_stdlib>
using namespace metal;

#define RT_ONE 0x3C003C00u  // half2(1, 1)
#define RT_NIB 0x00F000F0u  // a nibble at mantissa bits 4 to 7 of each half
#define RT_BIT 0x01000100u  // Q5_K's fifth bit at mantissa bit 8
#define RT_BITS 0x03000300u // Q6_K's high bits at mantissa bits 8 and 9

#define RT_Q4_K 0
#define RT_Q5_K 1
#define RT_Q6_K 2
#define RT_Q8_0 3
#define RT_BF16 4
#define RT_IQ4_XS 5

template <typename TA>
static inline void rt_mma(thread float2 & c, vec<TA, 2> a, float2 b) {
    simdgroup_matrix<TA, 8, 8> A;
    simdgroup_matrix<float, 8, 8> B, C, D;
    reinterpret_cast<thread vec<TA, 2> &>(A.thread_elements()) = a;
    reinterpret_cast<thread float2 &>(B.thread_elements()) = b;
    reinterpret_cast<thread float2 &>(C.thread_elements()) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = reinterpret_cast<thread float2 &>(D.thread_elements());
}

// The lane's B pairs, fragments 0 to 3, of the 32 inputs at y + o (o includes the lane's b).
template <int G>
static inline void rt_load_b(device const float * y0, device const float * y1, uint o, thread float2 * b) {
    const float2 p0 = *(device const float2 *)(y0 + o), q0 = *(device const float2 *)(y0 + o + G);
    const float2 p1 = *(device const float2 *)(y1 + o), q1 = *(device const float2 *)(y1 + o + G);
    b[0] = float2(p0.x, p1.x);
    b[1] = float2(p0.y, p1.y);
    b[2] = float2(q0.x, q1.x);
    b[3] = float2(q0.y, q1.y);
}

// Sums over the 8 lanes of one fn: lane bits 1, 2 and 4 make fm.
template <typename T>
static inline T rt_fm_sum(T v) {
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 16);
    return v;
}

// A 32-bit word from a 2-byte aligned address (Q6_K's 210-byte and Q8_0's 34-byte blocks).
static inline uint rt_u32(device const uchar * p) {
    return uint(*(device const ushort *)p) | (uint(*(device const ushort *)(p + 2)) << 16);
}

// The operands of fragments 0 (bytes 0, 2) and 1 (bytes 1, 3) of a word whose code bytes hold the
// nibble at bits 0 to 3 (lo) or 4 to 7 (hi).
static inline half2 rt_lo02(uint u) { return as_type<half2>(((u << 4) & RT_NIB) | RT_ONE); }
static inline half2 rt_lo13(uint u) { return as_type<half2>(((u >> 4) & RT_NIB) | RT_ONE); }
static inline half2 rt_hi02(uint u) { return as_type<half2>((u & RT_NIB) | RT_ONE); }
static inline half2 rt_hi13(uint u) { return as_type<half2>(((u >> 8) & RT_NIB) | RT_ONE); }
static inline half2 rt_or(half2 a, uint bits) { return as_type<half2>(as_type<uint>(a) | bits); }

// IQ4_XS's values (ggml.metal's kvalues_iq4nl_f) of a byte's low and high nibble.
constexpr constant static half2 rt_iq4b[256] = {
    {-127, -127}, {-104, -127}, {-83, -127}, {-65, -127}, {-49, -127}, {-35, -127}, {-22, -127}, {-10, -127},
    {1, -127}, {13, -127}, {25, -127}, {38, -127}, {53, -127}, {69, -127}, {89, -127}, {113, -127},
    {-127, -104}, {-104, -104}, {-83, -104}, {-65, -104}, {-49, -104}, {-35, -104}, {-22, -104}, {-10, -104},
    {1, -104}, {13, -104}, {25, -104}, {38, -104}, {53, -104}, {69, -104}, {89, -104}, {113, -104},
    {-127, -83}, {-104, -83}, {-83, -83}, {-65, -83}, {-49, -83}, {-35, -83}, {-22, -83}, {-10, -83},
    {1, -83}, {13, -83}, {25, -83}, {38, -83}, {53, -83}, {69, -83}, {89, -83}, {113, -83},
    {-127, -65}, {-104, -65}, {-83, -65}, {-65, -65}, {-49, -65}, {-35, -65}, {-22, -65}, {-10, -65},
    {1, -65}, {13, -65}, {25, -65}, {38, -65}, {53, -65}, {69, -65}, {89, -65}, {113, -65},
    {-127, -49}, {-104, -49}, {-83, -49}, {-65, -49}, {-49, -49}, {-35, -49}, {-22, -49}, {-10, -49},
    {1, -49}, {13, -49}, {25, -49}, {38, -49}, {53, -49}, {69, -49}, {89, -49}, {113, -49},
    {-127, -35}, {-104, -35}, {-83, -35}, {-65, -35}, {-49, -35}, {-35, -35}, {-22, -35}, {-10, -35},
    {1, -35}, {13, -35}, {25, -35}, {38, -35}, {53, -35}, {69, -35}, {89, -35}, {113, -35},
    {-127, -22}, {-104, -22}, {-83, -22}, {-65, -22}, {-49, -22}, {-35, -22}, {-22, -22}, {-10, -22},
    {1, -22}, {13, -22}, {25, -22}, {38, -22}, {53, -22}, {69, -22}, {89, -22}, {113, -22},
    {-127, -10}, {-104, -10}, {-83, -10}, {-65, -10}, {-49, -10}, {-35, -10}, {-22, -10}, {-10, -10},
    {1, -10}, {13, -10}, {25, -10}, {38, -10}, {53, -10}, {69, -10}, {89, -10}, {113, -10},
    {-127, 1}, {-104, 1}, {-83, 1}, {-65, 1}, {-49, 1}, {-35, 1}, {-22, 1}, {-10, 1},
    {1, 1}, {13, 1}, {25, 1}, {38, 1}, {53, 1}, {69, 1}, {89, 1}, {113, 1},
    {-127, 13}, {-104, 13}, {-83, 13}, {-65, 13}, {-49, 13}, {-35, 13}, {-22, 13}, {-10, 13},
    {1, 13}, {13, 13}, {25, 13}, {38, 13}, {53, 13}, {69, 13}, {89, 13}, {113, 13},
    {-127, 25}, {-104, 25}, {-83, 25}, {-65, 25}, {-49, 25}, {-35, 25}, {-22, 25}, {-10, 25},
    {1, 25}, {13, 25}, {25, 25}, {38, 25}, {53, 25}, {69, 25}, {89, 25}, {113, 25},
    {-127, 38}, {-104, 38}, {-83, 38}, {-65, 38}, {-49, 38}, {-35, 38}, {-22, 38}, {-10, 38},
    {1, 38}, {13, 38}, {25, 38}, {38, 38}, {53, 38}, {69, 38}, {89, 38}, {113, 38},
    {-127, 53}, {-104, 53}, {-83, 53}, {-65, 53}, {-49, 53}, {-35, 53}, {-22, 53}, {-10, 53},
    {1, 53}, {13, 53}, {25, 53}, {38, 53}, {53, 53}, {69, 53}, {89, 53}, {113, 53},
    {-127, 69}, {-104, 69}, {-83, 69}, {-65, 69}, {-49, 69}, {-35, 69}, {-22, 69}, {-10, 69},
    {1, 69}, {13, 69}, {25, 69}, {38, 69}, {53, 69}, {69, 69}, {89, 69}, {113, 69},
    {-127, 89}, {-104, 89}, {-83, 89}, {-65, 89}, {-49, 89}, {-35, 89}, {-22, 89}, {-10, 89},
    {1, 89}, {13, 89}, {25, 89}, {38, 89}, {53, 89}, {69, 89}, {89, 89}, {113, 89},
    {-127, 113}, {-104, 113}, {-83, 113}, {-65, 113}, {-49, 113}, {-35, 113}, {-22, 113}, {-10, 113},
    {1, 113}, {13, 113}, {25, 113}, {38, 113}, {53, 113}, {69, 113}, {89, 113}, {113, 113}};
// A word's 8 values, its bytes' low nibbles in lo; tab: rt_iq4b or its threadgroup copy.
template <typename T>
static inline void rt_iq4_word(uint w, T tab, thread half4 & lo, thread half4 & hi) {
    const uchar4 b = as_type<uchar4>(w);
    const half2 t0 = tab[b.x], t1 = tab[b.y], t2 = tab[b.z], t3 = tab[b.w];
    lo = half4(t0.x, t1.x, t2.x, t3.x);
    hi = half4(t0.y, t1.y, t2.y, t3.y);
}

static inline float rt_iq4_scale(uint head, uint scales_l, short g) {
    const uint ls = ((scales_l >> (4 * g)) & 0xF) | (((head >> (16 + 2 * g)) & 3) << 4);
    return (float)as_type<half>((ushort)(head & 0xFFFF)) * ((int)ls - 32);
}

// One threadgroup: 8 NF rows (tgpig.x), NF fragments of 8, by up to 8 vectors, its simdgroups each
// over a contiguous run of the rows' blocks, their partial sums added in simdgroup order through
// shmem (nsg * NF * 64 floats). NF = 1 doubles the threadgroups of a matrix with few rows.
// A matrix of few long rows is also split along K: grid.y groups take contiguous
// runs of the blocks, group y writing its sums as the y-th of grid.y partial sums of the product,
// dst [grid.y][ne1][ne0], which the consumer adds in order.
// With SW (kernel_mul_rt8_swiglu) fragment 0 takes 8 rows of the gate (src0) and
// fragment 1 the same 8 rows of the up (src0u), each summed as the plain tile sums it, and the
// group writes silu(gate) up for its 8 rows: a shared expert's gate, up and SwiGLU in one launch.
// With HC (kernel_mul_rt8_hc_mixed) the matrix is 4 streams of n = ne0 / 4 rows and
// a group takes CH = 2 NF channels of each: its row i (fragment i / 8, row i % 8) is row
// (i / CH) n + CH tgpig.x + i % CH, summed as the plain tile sums it, and the group writes
// hc_mixed's value of its CH channels from them and the streams xn ([ne1][4][n]) to dst
// ([ne1][n]), the gates never written. HC and SW need one group along K.
template <int FMT, int NF, bool SW, bool HC, bool IX>
static inline void rt_tile(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src0u,
        device const char * src1,
        device const float * xn,
        device const uint * rows,
        device       char * dst,
        threadgroup float * shmem,
        uint3  tgpig,
        uint3  tgpg,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    static_assert(!SW || NF == 2, "the SwiGLU tile pairs the gate's 8 rows with the up's");
    static_assert(!HC || NF == 2 || NF == 4, "the mixed stream's tile takes 2 NF channels of each of 4 streams");
    constexpr int QK = FMT == RT_Q8_0 || FMT == RT_BF16 ? 32 : 256;
    constexpr int H = FMT == RT_Q6_K || FMT == RT_IQ4_XS ? 4 : 8, G = FMT == RT_Q6_K || FMT == RT_IQ4_XS ? 16 : 4;
    constexpr int T = NF * 64;
    const int ne0 = args.ne0, ne1 = args.ne1;
    const ushort fm = ((tiisg >> 2) & 4) | ((tiisg >> 1) & 3);
    const ushort fn = (((tiisg >> 2) & 2) << 1) | ((tiisg & 1) << 1);
    const ushort c = fn >> 1;
    const uint lb = H * (fm >> 1) + 2 * (fm & 1);
    constexpr int CH = 2 * NF;
    const int row0 = tgpig.x * (SW ? 8 : HC ? CH : 8 * NF);
    const int nb = args.ne00 / QK;
    const int ks = tgpg.y, kb0 = tgpig.y * nb / ks, kn = (tgpig.y + 1) * nb / ks - kb0;
    const int ib0 = kb0 + sgitg * kn / nsg, ib1 = kb0 + (sgitg + 1) * kn / nsg;

    // rows past the matrix read its last row; vectors past ne1 read the last vector
    device const char * xr[NF];
    for (short nf = 0; nf < NF; ++nf) {
        const int i = nf * 8 + (int)fm;
        const int r = min(SW ? row0 + (int)fm : HC ? i / CH * (ne0 / 4) + row0 + i % CH : row0 + i, ne0 - 1);
        uint64_t mr = (uint64_t)r;
        if constexpr (IX) mr = rows[r];
        xr[nf] = (SW && nf == 1 ? src0u : src0) + mr * args.nb01;
    }
    device const float * y0 = (device const float *)(src1 + (uint64_t)min((int)fn, ne1 - 1) * args.nb11) + lb;
    device const float * y1 = (device const float *)(src1 + (uint64_t)min((int)fn + 1, ne1 - 1) * args.nb11) + lb;

    float2 acc[NF];
    for (short nf = 0; nf < NF; ++nf) acc[nf] = float2(0);

    for (int ib = ib0; ib < ib1; ++ib) {
        if constexpr (FMT == RT_Q4_K || FMT == RT_Q5_K) {
            typedef metal::conditional_t<FMT == RT_Q4_K, block_q4_K, block_q5_K> block;
            // the block's codes of the lane (inputs 64 jj + 8c to 64 jj + 8c + 7 in the low nibbles,
            // 32 more in the high), Q5_K's fifth bits, the scales and d, dmin, for both fragments
            uint2 q[NF][4], h[NF];
            uint sl[NF], sh[NF], ml[NF], mh[NF];
            float2 dm[NF];
            for (short nf = 0; nf < NF; ++nf) {
                device const block * xb = (device const block *)xr[nf] + ib;
                FOR_UNROLL (short jj = 0; jj < 4; ++jj) q[nf][jj] = *(device const uint2 *)(xb->qs + 32 * jj + 8 * c);
                if constexpr (FMT == RT_Q5_K) h[nf] = *(device const uint2 *)(xb->qh + 8 * c);
                device const uint * s = (device const uint *)xb->scales;
                const uint s0 = s[0], s1 = s[1], s2 = s[2];
                // get_scale_min_k4 of sub-blocks 0 to 3 (sl, ml) and 4 to 7 (sh, mh), a byte each
                sl[nf] = s0 & 0x3F3F3F3Fu;
                ml[nf] = s1 & 0x3F3F3F3Fu;
                sh[nf] = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
                mh[nf] = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
                dm[nf] = float2(*(device const half2 *)&xb->d);
            }
            FOR_UNROLL (short jj = 0; jj < 4; ++jj) {
                float2 b0[4], b1[4];
                const uint o = ib * QK + 64 * jj;
                rt_load_b<G>(y0, y1, o, b0);
                rt_load_b<G>(y0, y1, o + 32, b1);
                const float4 s = rt_fm_sum(float4((b0[0] + b0[1]) + (b0[2] + b0[3]), (b1[0] + b1[1]) + (b1[2] + b1[3])));
                const short sb = 8 * ((2 * jj) & 3);
                for (short nf = 0; nf < NF; ++nf) {
                    const uint u0 = q[nf][jj].x, u1 = q[nf][jj].y;
                    half2 lo[4] = {rt_lo02(u0), rt_lo13(u0), rt_lo02(u1), rt_lo13(u1)};
                    half2 hi[4] = {rt_hi02(u0), rt_hi13(u0), rt_hi02(u1), rt_hi13(u1)};
                    if constexpr (FMT == RT_Q5_K) {
                        // the fifth bit: bit 2 jj (low nibbles) or 2 jj + 1 (high) of each qh byte
                        const uint l0 = h[nf].x >> (2 * jj), l1 = h[nf].y >> (2 * jj);
                        lo[0] = rt_or(lo[0], (l0 << 8) & RT_BIT);
                        lo[1] = rt_or(lo[1], l0 & RT_BIT);
                        lo[2] = rt_or(lo[2], (l1 << 8) & RT_BIT);
                        lo[3] = rt_or(lo[3], l1 & RT_BIT);
                        hi[0] = rt_or(hi[0], (l0 << 7) & RT_BIT);
                        hi[1] = rt_or(hi[1], (l0 >> 1) & RT_BIT);
                        hi[2] = rt_or(hi[2], (l1 << 7) & RT_BIT);
                        hi[3] = rt_or(hi[3], (l1 >> 1) & RT_BIT);
                    }
                    float2 c0 = 0, c1 = 0;
                    FOR_UNROLL (short f = 0; f < 4; ++f) {
                        rt_mma(c0, lo[f], b0[f]);
                        rt_mma(c1, hi[f], b1[f]);
                    }
                    const uint sw = jj < 2 ? sl[nf] : sh[nf], mw = jj < 2 ? ml[nf] : mh[nf];
                    const float k0 = 64.0f * dm[nf].x * float((sw >> sb) & 0xFF);
                    const float k1 = 64.0f * dm[nf].x * float((sw >> (sb + 8)) & 0xFF);
                    acc[nf] = fma(c0, k0, acc[nf]);
                    acc[nf] = fma(s.xy, -dm[nf].y * float((mw >> sb) & 0xFF) - k0, acc[nf]);
                    acc[nf] = fma(c1, k1, acc[nf]);
                    acc[nf] = fma(s.zw, -dm[nf].y * float((mw >> (sb + 8)) & 0xFF) - k1, acc[nf]);
                }
            }
        } else if constexpr (FMT == RT_Q6_K) {
            // the block's codes of the lane: per half n, the low 4 bits of groups i and i + 2 share
            // the ql words of column a = i & 1, the 2 high bits of its 4 groups the qh words
            uint ql[NF][2][2][2], qh[NF][2][2];
            float d[NF];
            for (short nf = 0; nf < NF; ++nf) {
                device const block_q6_K * xb = (device const block_q6_K *)xr[nf] + ib;
                for (short n = 0; n < 2; ++n) {
                    for (short a = 0; a < 2; ++a)
                        for (short w = 0; w < 2; ++w) ql[nf][n][a][w] = rt_u32(xb->ql + 64 * n + 32 * a + 16 * w + 4 * c);
                    for (short w = 0; w < 2; ++w) qh[nf][n][w] = rt_u32(xb->qh + 32 * n + 16 * w + 4 * c);
                }
                d[nf] = 64.0f * (float)xb->d;
            }
            FOR_UNROLL (short g = 0; g < 8; ++g) {
                const short n = g >> 2, i = g & 3;
                float2 b[4];
                rt_load_b<G>(y0, y1, ib * QK + 32 * g, b);
                // chain A: inputs 0 to 15 of the group (fragments 0, 1), chain B: 16 to 31 (2, 3)
                const float4 s = rt_fm_sum(float4(b[0] + b[1], b[2] + b[3]));
                for (short nf = 0; nf < NF; ++nf) {
                    half2 a[4];
                    for (short w = 0; w < 2; ++w) {
                        const uint l = ql[nf][n][i & 1][w] >> (4 * (i >> 1)), h = qh[nf][n][w] >> (2 * i);
                        a[2 * w + 0] = as_type<half2>(((l << 4) & RT_NIB) | ((h << 8) & RT_BITS) | RT_ONE);
                        a[2 * w + 1] = as_type<half2>(((l >> 4) & RT_NIB) | (h & RT_BITS) | RT_ONE);
                    }
                    float2 ca = 0, cb = 0;
                    rt_mma(ca, a[0], b[0]);
                    rt_mma(cb, a[2], b[2]);
                    rt_mma(ca, a[1], b[1]);
                    rt_mma(cb, a[3], b[3]);
                    // sum (q - 32) x = 64 c - 96 sum x
                    const char2 sc = *(device const char2 *)(((device const block_q6_K *)xr[nf] + ib)->scales + 8 * n + 2 * i);
                    const float ka = d[nf] * sc.x, kb = d[nf] * sc.y;
                    acc[nf] = fma(ca, ka, acc[nf]);
                    acc[nf] = fma(s.xy, -1.5f * ka, acc[nf]);
                    acc[nf] = fma(cb, kb, acc[nf]);
                    acc[nf] = fma(s.zw, -1.5f * kb, acc[nf]);
                }
            }
        } else if constexpr (FMT == RT_IQ4_XS) {
            uint q[NF][8];
            uint2 hd[NF];
            for (short nf = 0; nf < NF; ++nf) {
                device const block_iq4_xs * xb = (device const block_iq4_xs *)xr[nf] + ib;
                hd[nf] = *(device const uint2 *)xb;
                FOR_UNROLL (short g = 0; g < 8; ++g) q[nf][g] = *(device const uint *)(xb->qs + 16 * g + 4 * c);
            }
            FOR_UNROLL (short g = 0; g < 8; ++g) {
                float2 b[4];
                rt_load_b<G>(y0, y1, ib * QK + 32 * g, b);
                for (short nf = 0; nf < NF; ++nf) {
                    half4 l, h;
                    rt_iq4_word(q[nf][g], rt_iq4b, l, h);
                    float2 ch = 0;
                    rt_mma(ch, l.xz, b[0]);
                    rt_mma(ch, l.yw, b[1]);
                    rt_mma(ch, h.xz, b[2]);
                    rt_mma(ch, h.yw, b[3]);
                    acc[nf] = fma(ch, rt_iq4_scale(hd[nf].x, hd[nf].y, g), acc[nf]);
                }
            }
        } else if constexpr (FMT == RT_Q8_0) {
            float2 b[4];
            rt_load_b<G>(y0, y1, ib * QK, b);
            for (short nf = 0; nf < NF; ++nf) {
                device const block_q8_0 * xb = (device const block_q8_0 *)xr[nf] + ib;
                device const uchar * qs = (device const uchar *)xb->qs + 8 * c;
                const char4 v0 = as_type<char4>(rt_u32(qs)), v1 = as_type<char4>(rt_u32(qs + 4));
                float2 ch = 0;
                rt_mma(ch, half2(v0.x, v0.z), b[0]);
                rt_mma(ch, half2(v0.y, v0.w), b[1]);
                rt_mma(ch, half2(v1.x, v1.z), b[2]);
                rt_mma(ch, half2(v1.y, v1.w), b[3]);
                acc[nf] = fma(ch, (float)xb->d, acc[nf]);
            }
        } else {
            static_assert(FMT == RT_BF16, "a format of the register tile");
            float2 b[4];
            rt_load_b<G>(y0, y1, ib * QK, b);
            for (short nf = 0; nf < NF; ++nf) {
                const uint4 u = *(device const uint4 *)((device const ushort *)xr[nf] + ib * QK + 8 * c);
                rt_mma(acc[nf], float2(as_type<float>(u.x << 16), as_type<float>(u.y << 16)), b[0]);
                rt_mma(acc[nf], float2(as_type<float>(u.x & 0xFFFF0000u), as_type<float>(u.y & 0xFFFF0000u)), b[1]);
                rt_mma(acc[nf], float2(as_type<float>(u.z << 16), as_type<float>(u.w << 16)), b[2]);
                rt_mma(acc[nf], float2(as_type<float>(u.z & 0xFFFF0000u), as_type<float>(u.w & 0xFFFF0000u)), b[3]);
            }
        }
    }

    // D lane: rows nf * 8 + fm, vectors fn and fn + 1; shmem[s * T + row * 8 + vector]
    for (short nf = 0; nf < NF; ++nf) {
        threadgroup float * p = shmem + sgitg * T + (nf * 8 + fm) * 8 + fn;
        p[0] = acc[nf].x;
        p[1] = acc[nf].y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float * y = (device float *)dst + (uint64_t)tgpig.y * ne1 * ne0;
    if constexpr (SW) {
        // SwiGLU as the swiglu kernel writes it, on the gate's and the up's sums
        for (int e = sgitg * 32 + tiisg; e < 64; e += nsg * 32) {
            float g = 0.0f, u = 0.0f;
            for (short s = 0; s < (short)nsg; ++s) {
                g += shmem[s * T + e];
                u += shmem[s * T + 64 + e];
            }
            const int row = row0 + e / 8, t = e % 8;
            if (row < ne0 && t < ne1) y[(uint64_t)t * ne0 + row] = g/(1.0f + exp(-g))*u;
        }
    } else if constexpr (HC) {
        // each stream's gate summed as the plain tile sums its row, then hc_mixed's sum in stream order
        const int n = ne0 / 4;
        for (int e = sgitg * 32 + tiisg; e < CH * 8; e += nsg * 32) {
            const int ch = row0 + e / 8, t = e % 8;
            if (ch >= n || t >= ne1) continue;
            float acc = 0.0f;
            for (short st = 0; st < 4; ++st) {
                float g = 0.0f;
                for (short s = 0; s < (short)nsg; ++s) g += shmem[s * T + st * CH * 8 + e];
                acc += xn[((uint64_t)t * 4 + st) * n + ch]*sigmoid(g);
            }
            y[(uint64_t)t * n + ch] = acc/4;
        }
    } else {
        for (int e = sgitg * 32 + tiisg; e < T; e += nsg * 32) {
            float v = 0.0f;
            for (short s = 0; s < (short)nsg; ++s) v += shmem[s * T + e];
            const int row = row0 + e / 8, t = e % 8;
            if (row < ne0 && t < ne1) y[(uint64_t)t * ne0 + row] = v;
        }
    }
}

template <int FMT, int NF>
kernel void kernel_mul_rt8(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    rt_tile<FMT, NF, false, false, false>(args, src0, src0, src1, nullptr, nullptr, dst, shmem, tgpig, tgpg, tiisg, sgitg, nsg);
}

// silu(gate x) (up x) over 8 rows a group: buffers gate, up, the vectors, the output.
template <int FMT>
kernel void kernel_mul_rt8_swiglu(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src0u,
        device const char * src1,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    rt_tile<FMT, 2, true, false, false>(args, src0, src0u, src1, nullptr, nullptr, dst, shmem, tgpig, tgpg, tiisg, sgitg, nsg);
}

// hc_mixed of the product over 2 NF channels of 4 streams a group: buffers the matrix, the vectors,
// the streams xn, the output; grid (n / (2 NF), 1).
template <int FMT, int NF>
kernel void kernel_mul_rt8_hc_mixed(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device const float * xn,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    rt_tile<FMT, NF, false, true, false>(args, src0, src0, src1, xn, nullptr, dst, shmem, tgpig, tgpg, tiisg, sgitg, nsg);
}

// The plain tile over listed rows of the matrix: buffers the matrix, the vectors, the list (ne0
// row numbers), the output. Tile row i is the matrix's row rows[i], summed as the plain tile sums
// that row; dst [grid.y][ne1][ne0] in the list's order.
template <int FMT, int NF>
kernel void kernel_mul_rt8_rows(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device const uint * rows,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    rt_tile<FMT, NF, false, false, true>(args, src0, src0, src1, nullptr, rows, dst, shmem, tgpig, tgpg, tiisg, sgitg, nsg);
}

typedef decltype(kernel_mul_rt8_rows<RT_Q4_K, 2>) kernel_mul_rt8_rows_t;
template [[host_name("kernel_mul_rt8_rows_q4_K_f32")]] kernel kernel_mul_rt8_rows_t kernel_mul_rt8_rows<RT_Q4_K, 2>;
template [[host_name("kernel_mul_rt8_rows_q5_K_f32")]] kernel kernel_mul_rt8_rows_t kernel_mul_rt8_rows<RT_Q5_K, 2>;
template [[host_name("kernel_mul_rt8_rows_q6_K_f32")]] kernel kernel_mul_rt8_rows_t kernel_mul_rt8_rows<RT_Q6_K, 2>;
template [[host_name("kernel_mul_rt8_rows_q8_0_f32")]] kernel kernel_mul_rt8_rows_t kernel_mul_rt8_rows<RT_Q8_0, 2>;
template [[host_name("kernel_mul_rt8_rows_bf16_f32")]] kernel kernel_mul_rt8_rows_t kernel_mul_rt8_rows<RT_BF16, 2>;
template [[host_name("kernel_mul_rt8_rows_iq4_xs_f32")]] kernel kernel_mul_rt8_rows_t kernel_mul_rt8_rows<RT_IQ4_XS, 2>;

// NF as the host's rt_hc_kernel states it: Q6_K's four fragments spill
typedef decltype(kernel_mul_rt8_hc_mixed<RT_Q8_0, 4>) kernel_mul_rt8_hc_mixed_t;
template [[host_name("kernel_mul_rt8_hc_mixed_q6_K_f32")]] kernel kernel_mul_rt8_hc_mixed_t kernel_mul_rt8_hc_mixed<RT_Q6_K, 2>;
template [[host_name("kernel_mul_rt8_hc_mixed_q8_0_f32")]] kernel kernel_mul_rt8_hc_mixed_t kernel_mul_rt8_hc_mixed<RT_Q8_0, 4>;

typedef decltype(kernel_mul_rt8_swiglu<RT_Q4_K>) kernel_mul_rt8_swiglu_t;
template [[host_name("kernel_mul_rt8_swiglu_q4_K_f32")]] kernel kernel_mul_rt8_swiglu_t kernel_mul_rt8_swiglu<RT_Q4_K>;
template [[host_name("kernel_mul_rt8_swiglu_q5_K_f32")]] kernel kernel_mul_rt8_swiglu_t kernel_mul_rt8_swiglu<RT_Q5_K>;
template [[host_name("kernel_mul_rt8_swiglu_q6_K_f32")]] kernel kernel_mul_rt8_swiglu_t kernel_mul_rt8_swiglu<RT_Q6_K>;
template [[host_name("kernel_mul_rt8_swiglu_q8_0_f32")]] kernel kernel_mul_rt8_swiglu_t kernel_mul_rt8_swiglu<RT_Q8_0>;
template [[host_name("kernel_mul_rt8_swiglu_bf16_f32")]] kernel kernel_mul_rt8_swiglu_t kernel_mul_rt8_swiglu<RT_BF16>;

typedef decltype(kernel_mul_rt8<RT_Q4_K, 2>) kernel_mul_rt8_t;
template [[host_name("kernel_mul_rt8_q4_K_f32")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_Q4_K, 2>;
template [[host_name("kernel_mul_rt8_q5_K_f32")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_Q5_K, 2>;
template [[host_name("kernel_mul_rt8_q6_K_f32")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_Q6_K, 2>;
template [[host_name("kernel_mul_rt8_q8_0_f32")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_Q8_0, 2>;
template [[host_name("kernel_mul_rt8_bf16_f32")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_BF16, 2>;
template [[host_name("kernel_mul_rt8_iq4_xs_f32")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_IQ4_XS, 2>;
template [[host_name("kernel_mul_rt8_q4_K_f32_r8")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_Q4_K, 1>;
template [[host_name("kernel_mul_rt8_q5_K_f32_r8")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_Q5_K, 1>;
template [[host_name("kernel_mul_rt8_q6_K_f32_r8")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_Q6_K, 1>;
template [[host_name("kernel_mul_rt8_q8_0_f32_r8")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_Q8_0, 1>;
template [[host_name("kernel_mul_rt8_bf16_f32_r8")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_BF16, 1>;
template [[host_name("kernel_mul_rt8_iq4_xs_f32_r8")]] kernel kernel_mul_rt8_t kernel_mul_rt8<RT_IQ4_XS, 1>;

// The tile's product of one vector, bit for bit the tile's, at about one multiply-add
// a weight instead of the tile's 8 vectors' worth. It rests on the GPU's 8x8 product adding its 8
// products as fused multiply-adds from the accumulator in order 0 to 7 (`magma selftest` holds it):
// a chain of the tile's fragments is then the same fma chain over its inputs in the order in(f, k')
// of the header, f then k'. The group sums repeat rt_fm_sum's tree, lane fm's own pair sum v[fm]:
// ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)); the closing fmas and the final sum of the nsg
// partial sums in simdgroup order are the tile's. Eight lanes take a row's partial sum (one of the
// tile's simdgroups), each a group's chain at a time, chained into the row's sum in order.

// Input k' of fragment f in a group of 32, contiguous order (H, G) = (8, 4) or split (4, 16).
static inline constexpr short rt1_in(short h, short g, short f, short k) {
    return h * (k >> 1) + g * (f >> 1) + (f & 1) + 2 * (k & 1);
}

// The sum of a group's inputs as the tile's B lanes and rt_fm_sum give it: lane j's sum is
// ((x[b] + x[b + 1]) + x[b + G + 1]) + x[b + G] over the contiguous group, x[b] + x[b + 1] over a
// split half, with b = H (j >> 1) + 2 (j & 1). The contiguous order is not the tile's source
// order, (b0 + b1) + (b2 + b3): it is what fast math makes of it in the tile's compile, as
// observed. A compiler that orders it otherwise breaks the rows' bits, which `magma
// kernels` catches (each vector against its launch alone).
// z is a zero the compiler cannot see: or-ing it into a sum keeps fast math from reassociating the
// tree across it.
static inline float rt1_opq(float v, uint z) { return as_type<float>(as_type<uint>(v) | z); }

template <int H, int G, bool HALF>
static inline float rt1_sum(thread const float * x, uint z) {
    float v[8];
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        const short b = H * (j >> 1) + 2 * (j & 1);
        v[j] = HALF ? rt1_opq(x[b] + x[b + 1], z)
                    : rt1_opq(rt1_opq(rt1_opq(x[b] + x[b + 1], z) + x[b + G + 1], z) + x[b + G], z);
    }
    const float w0 = rt1_opq(v[0] + v[1], z), w1 = rt1_opq(v[2] + v[3], z);
    const float w2 = rt1_opq(v[4] + v[5], z), w3 = rt1_opq(v[6] + v[7], z);
    return rt1_opq(rt1_opq(w0 + w1, z) + rt1_opq(w2 + w3, z), z);
}

// A lane's 32 inputs, in registers.
static inline void rt1_load(device const float * x, thread float * xs) {
    FOR_UNROLL (short i = 0; i < 16; ++i) {
        const float2 t = *(device const float2 *)(x + 2 * i);
        xs[2 * i] = t.x;
        xs[2 * i + 1] = t.y;
    }
}

// The tile's half A values 1 + e/64 of the four 6-bit codes e in the bytes of a word, bytes 0 to 3:
// e << 4 is the half's mantissa above 1.0 (0x3C00), the same value the tile's fragments hold.
static inline void rt1_codes(uint e, thread half * hc) {
    const half2 a = as_type<half2>(((e & 0x003F003Fu) << 4) | 0x3C003C00u);
    const half2 b = as_type<half2>(((e & 0x3F003F00u) >> 4) | 0x3C003C00u);
    hc[0] = a.x;
    hc[1] = b.x;
    hc[2] = a.y;
    hc[3] = b.y;
}

// Lane c's share of a step of a row's partial sum (rt1_rows): the rt1_nw(FMT) values w the row's first
// lane takes to close it (rt1_close). Q4_K and Q5_K: block ib's group c / 2 of 64, its low (c even) or
// high nibbles, its chain of 32 and its factor, its group sum ts[c] and its factor. Q6_K: block ib's
// group c of 32, two chains of 16, each with its factor; the first lane reads their sums itself and
// makes their factors, halving the shuffles, which Q4_K's and Q5_K's one sum does not repay (8 reads
// a step cost more than 8 shuffles). Q8_0: block ib, a chain
// of 32 and d. IQ4_XS: block ib's group c of 32, its chain and its factor. xs holds the group's
// inputs, ts the step's group sums.
static constexpr short rt1_nw(int fmt) { return fmt == RT_Q8_0 || fmt == RT_IQ4_XS ? 2 : 4; }

// Whether a format's products need the group sums: those whose codes enter as 1 + q / 64.
static constexpr bool rt1_has_sums(int fmt) { return fmt != RT_Q8_0 && fmt != RT_IQ4_XS; }

// The words of lane c's share of block ib (rt1_step's). Reading them a step ahead, to overlap the
// step before, cost time on Qwen4: twice the words held. Q4_K and Q5_K: q
// the group's quants, h Q5_K's high bits, m the scales' 3 words and d, dmin. Q6_K: q the low quants, h the high, m[0] d, m[1] the 2 scales.
// Q8_0: q the quants, m[0] d. IQ4_XS: q[0] to q[3] the group's codes, m[0] d and the scales' high
// bits, m[1] their low.
struct rt1_raw {
    uint q[8];
    uint h[8];
    uint m[4];
};

template <int FMT>
static inline void rt1_fetch(device const char * row, int ib, short c, thread rt1_raw & r) {
    if constexpr (FMT == RT_Q4_K || FMT == RT_Q5_K) {
        typedef metal::conditional_t<FMT == RT_Q4_K, block_q4_K, block_q5_K> block;
        device const block * xb = (device const block *)row + ib;
        const short jj = c >> 1;
        FOR_UNROLL (short w = 0; w < 4; ++w) {
            const uint2 t = *(device const uint2 *)(xb->qs + 32 * jj + 8 * w);
            r.q[2 * w] = t.x;
            r.q[2 * w + 1] = t.y;
            if constexpr (FMT == RT_Q5_K) {
                const uint2 u = *(device const uint2 *)(xb->qh + 8 * w);
                r.h[2 * w] = u.x;
                r.h[2 * w + 1] = u.y;
            }
        }
        device const uint * sp = (device const uint *)xb->scales;
        r.m[0] = sp[0];
        r.m[1] = sp[1];
        r.m[2] = sp[2];
        r.m[3] = *(device const uint *)&xb->d;
    } else if constexpr (FMT == RT_Q6_K) {
        device const block_q6_K * xb = (device const block_q6_K *)row + ib;
        const short n = c >> 2, i = c & 3;
        FOR_UNROLL (short w = 0; w < 8; ++w) {
            r.q[w] = rt_u32(xb->ql + 64 * n + 32 * (i & 1) + 4 * w);
            r.h[w] = rt_u32(xb->qh + 32 * n + 4 * w);
        }
        r.m[0] = as_type<ushort>(xb->d);
        r.m[1] = *(device const ushort *)(xb->scales + 8 * n + 2 * i);
    } else if constexpr (FMT == RT_IQ4_XS) {
        device const block_iq4_xs * xb = (device const block_iq4_xs *)row + ib;
        const uint4 t = uint4(*(device const packed_uint4 *)(xb->qs + 16 * c));
        FOR_UNROLL (short w = 0; w < 4; ++w) r.q[w] = t[w];
        const uint2 hd = *(device const uint2 *)xb;
        r.m[0] = hd.x;
        r.m[1] = hd.y;
    } else {
        static_assert(FMT == RT_Q8_0, "a format of the 1-vector product");
        device const block_q8_0 * xb = (device const block_q8_0 *)row + ib;
        FOR_UNROLL (short w = 0; w < 8; ++w) r.q[w] = rt_u32((device const uchar *)xb->qs + 4 * w);
        r.m[0] = as_type<ushort>(xb->d);
    }
}

template <int FMT>
static inline void rt1_step(thread const rt1_raw & r, short c, thread const float * xs, threadgroup const float * ts,
                            thread float * w) {
    if constexpr (FMT == RT_Q4_K || FMT == RT_Q5_K) {
        const short jj = c >> 1, hf = c & 1;
        half hc[32];
        FOR_UNROLL (short w = 0; w < 8; ++w) {
            uint e = (r.q[w] >> (4 * hf)) & 0x0F0F0F0Fu;
            if constexpr (FMT == RT_Q5_K) e |= ((r.h[w] >> (2 * jj + hf)) & 0x01010101u) << 4;
            rt1_codes(e, hc + 4 * w);
        }
        float cv = 0.0f;
        FOR_UNROLL (short f = 0; f < 4; ++f) {
            FOR_UNROLL (short kk = 0; kk < 8; ++kk) {
                const short i = rt1_in(8, 4, f, kk);
                cv = fma((float)hc[i], xs[i], cv);
            }
        }
        const uint s0 = r.m[0], s1 = r.m[1], s2 = r.m[2];
        const uint sw = jj < 2 ? s0 & 0x3F3F3F3Fu : (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
        const uint mw = jj < 2 ? s1 & 0x3F3F3F3Fu : ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
        const float2 dm = float2(as_type<half2>(r.m[3]));
        const short sb = 8 * ((2 * jj) & 3) + 8 * hf;
        const float kq = 64.0f * dm.x * float((sw >> sb) & 0xFF);
        w[0] = cv;
        w[1] = kq;
        w[2] = ts[c];
        w[3] = -dm.y * float((mw >> sb) & 0xFF) - kq;
    } else if constexpr (FMT == RT_Q6_K) {
        const short i = c & 3;
        half hc[32];
        FOR_UNROLL (short w = 0; w < 8; ++w) {
            const uint e = ((r.q[w] >> (4 * (i >> 1))) & 0x0F0F0F0Fu) | (((r.h[w] >> (2 * i)) & 0x03030303u) << 4);
            rt1_codes(e, hc + 4 * w);
        }
        float ca = 0.0f, cb = 0.0f;
        FOR_UNROLL (short f = 0; f < 2; ++f) {
            FOR_UNROLL (short kk = 0; kk < 8; ++kk) {
                const short ja = rt1_in(4, 16, f, kk), jb = rt1_in(4, 16, f + 2, kk);
                ca = fma((float)hc[ja], xs[ja], ca);
                cb = fma((float)hc[jb], xs[jb], cb);
            }
        }
        const float d = 64.0f * (float)as_type<half>((ushort)r.m[0]);
        const char2 sc = as_type<char2>((ushort)r.m[1]);
        w[0] = ca;
        w[1] = d * sc.x;
        w[2] = cb;
        w[3] = d * sc.y;
    } else if constexpr (FMT == RT_IQ4_XS) {
        half4 v[2][4];
        FOR_UNROLL (short k = 0; k < 4; ++k) rt_iq4_word(r.q[k], (threadgroup const half2 *)ts, v[0][k], v[1][k]);
        float ch = 0.0f;
        FOR_UNROLL (short f = 0; f < 4; ++f) {
            FOR_UNROLL (short kk = 0; kk < 8; ++kk) {
                const short i = rt1_in(4, 16, f, kk);
                ch = fma((float)v[i >> 4][(i >> 2) & 3][i & 3], xs[i], ch);
            }
        }
        w[0] = ch;
        w[1] = rt_iq4_scale(r.m[0], r.m[1], c);
    } else {
        float ch = 0.0f;
        FOR_UNROLL (short f = 0; f < 4; ++f) {
            FOR_UNROLL (short kk = 0; kk < 8; ++kk) {
                const short i = rt1_in(8, 4, f, kk);
                ch = fma((float)as_type<char4>(r.q[i >> 2])[i & 3], xs[i], ch);
            }
        }
        w[0] = ch;
        w[1] = (float)as_type<half>((ushort)r.m[0]);
    }
}

// The tile's closing fmas of a lane's share w (rt1_step's) on the row's sum a, in order; ts holds
// Q6_K's share's group sums, whose factors -1.5 k are the tile's, made here from the k the lane sent.
template <int FMT>
static inline float rt1_close(thread const float * w, threadgroup const float * ts, float a) {
    if constexpr (FMT == RT_Q4_K || FMT == RT_Q5_K) {
        a = fma(w[0], w[1], a);
        return fma(w[2], w[3], a);
    } else if constexpr (FMT == RT_Q6_K) {
        a = fma(w[0], w[1], a);
        a = fma(ts[0], -1.5f * w[1], a);
        a = fma(w[2], w[3], a);
        return fma(ts[1], -1.5f * w[3], a);
    } else {
        return fma(w[0], w[1], a);
    }
}

// A group's rows: nrs sets of 4 rows, each with the tile's nsg partial sums (blocks ib0 to ib1 - 1 of
// group y along K), a job each, taken by the group's simdgroups in turn. A row takes 8 lanes of its
// simdgroup, lane c the steps' shares c (rt1_step), which the row's first lane gathers and adds to
// the row's sum in lane order. A broadcast of the sum from lane to lane, the same fmas, made the
// chain wait on each shuffle: 32.56 ms a step at 8K against 27.91 without the chain.
// The jobs' sums meet in part and are added in the
// tile's simdgroup order; with SW, for the gate's and the up's rows, silu(gate) up. With HC
// the matrix is 4 streams of n = ne0 / 4 rows and a set's 4 rows are one channel's, row
// s n + c of stream s; its sums give hc_mixed's value of the channel from the streams xn ([4][n]),
// written to dst[c], the gates never written. HC needs one group along K.
template <int FMT, bool SW, bool HC>
static inline void rt1_rows(constant magma_kargs_rt1 & args, device const char * src0, device const char * src0u,
                            device const char * src1, device const float * xn, device char * dst,
                            threadgroup float * part, uint2 tgpig, ushort tiitg, ushort sgitg, ushort nsgtg,
                            ushort tiisg) {
    static_assert(!(SW && HC), "one epilogue");
    constexpr int QK = FMT == RT_Q8_0 ? 32 : 256;
    constexpr short NW = rt1_nw(FMT);
    const int nsg = args.nsg, ks = args.ks, ne0 = args.ne0, jobs = nsg * args.nrs;
    const int y = tgpig.y, nb = args.ne00 / QK, kb0 = y * nb / ks, kn = (y + 1) * nb / ks - kb0;
    const short c = tiisg & 7, r = tiisg >> 3;
    const uint z = (uint)args.ne00 >> 30;  // 0: a row holds fewer than 2^30 values
    device const float * x = (device const float *)src1;
    // the group sums of the group's blocks kb0 to kb0 + kn - 1, shared by all its rows: NS a group of 32
    constexpr short NS = FMT == RT_Q6_K ? 2 : 1;
    threadgroup float * sums = part + (SW ? 2 : 1) * jobs * 4;
    if constexpr (rt1_has_sums(FMT)) {
        for (int t = tiitg; t < kn * 8; t += 32 * nsgtg) {
            float xs[32];
            rt1_load(x + kb0 * 256 + 32 * t, xs);
            if constexpr (FMT == RT_Q6_K) {
                sums[2 * t] = rt1_sum<4, 16, true>(xs, z);
                sums[2 * t + 1] = rt1_sum<4, 16, true>(xs + 16, z);
            } else {
                sums[t] = rt1_sum<8, 4, false>(xs, z);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if constexpr (FMT == RT_IQ4_XS) {
        // no sums: a copy of the values' table, which the lanes read faster here than as a constant
        threadgroup half2 * tab = (threadgroup half2 *)sums;
        for (int t = tiitg; t < 256; t += 32 * nsgtg) tab[t] = rt_iq4b[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int j = sgitg; j < jobs; j += nsgtg) {
        const int p = j % nsg, set = (int)tgpig.x * args.nrs + j / nsg, row = HC ? r * (ne0 / 4) + set : set * 4 + r;
        const int ib0 = kb0 + p * kn / nsg, ib1 = kb0 + (p + 1) * kn / nsg;
        const uint64_t off = (uint64_t)min(row, ne0 - 1) * args.nb01;  // past the rows: the last, unwritten
        float ag = 0.0f, au = 0.0f;
        for (int ib = ib0; ib < ib1; ib += FMT == RT_Q8_0 ? 8 : 1) {
            const short n = FMT == RT_Q8_0 ? (short)min(8, ib1 - ib) : 8;
            const int jb = FMT == RT_Q8_0 ? ib + min((int)c, n - 1) : ib;
            rt1_raw rg, ru;
            rt1_fetch<FMT>(src0 + off, jb, c, rg);
            if (SW) rt1_fetch<FMT>(src0u + off, jb, c, ru);
            float xs[32], wg[4], wu[4];
            threadgroup const float * ts = sums + (rt1_has_sums(FMT) ? NS * (ib - kb0) * 8 : 0);
            rt1_load(x + (FMT == RT_Q8_0 ? jb * 32 : ib * 256 + 32 * c), xs);
            rt1_step<FMT>(rg, c, xs, ts, wg);
            if (SW) rt1_step<FMT>(ru, c, xs, ts, wu);
            // the row's first lane closes the shares of lanes 0 to n - 1 in order: the shuffles are free
            // of the sum, only the fmas chain
            FOR_UNROLL (short st = 0; st < 8; ++st) {
                float tg[4], tu[4];
                FOR_UNROLL (short i = 0; i < NW; ++i) {
                    tg[i] = simd_shuffle_down(wg[i], (ushort)st);
                    if (SW) tu[i] = simd_shuffle_down(wu[i], (ushort)st);
                }
                if (st < n) {
                    ag = rt1_close<FMT>(tg, ts + NS * st, ag);
                    if (SW) au = rt1_close<FMT>(tu, ts + NS * st, au);
                }
            }
        }
        if (c == 0) {
            part[j * 4 + r] = ag;
            if (SW) part[(jobs + j) * 4 + r] = au;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (HC) {
        // each stream's gate summed as the plain rows sum theirs, then hc_mixed's sum in stream order
        const int n = ne0 / 4, ch = (int)tgpig.x * args.nrs + (int)tiitg;
        if ((int)tiitg >= args.nrs || ch >= n) return;
        float acc = 0.0f;
        for (short st = 0; st < 4; ++st) {
            float g = 0.0f;
            for (int p = 0; p < nsg; ++p) g = rt1_opq(g + part[((int)tiitg * nsg + p) * 4 + st], z);
            acc += xn[(uint64_t)st * n + ch]*sigmoid(g);
        }
        ((device float *)dst)[ch] = acc/4;
        return;
    }
    if ((int)tiitg >= 4 * args.nrs) return;
    const int set = tiitg >> 2, rr = tiitg & 3, row = (int)(tgpig.x * args.nrs + set) * 4 + rr;
    if (row >= ne0) return;
    float g = 0.0f, v = 0.0f;
    for (int p = 0; p < nsg; ++p) {
        g = rt1_opq(g + part[(set * nsg + p) * 4 + rr], z);
        if (SW) v = rt1_opq(v + part[(jobs + set * nsg + p) * 4 + rr], z);
    }
    device float * out = (device float *)dst + (uint64_t)y * ne0 + row;
    *out = SW ? g/(1.0f + exp(-g))*v : g;
}

// Grid: (groups of nrs sets of 4 rows, groups along K); threadgroup memory: 4 nrs nsg floats, twice
// with the up's, then the group's sums (8 a block, 16 for Q6_K, none for Q8_0; IQ4_XS: its table,
// 256 floats). A row's sum goes to dst[y][row] (the tile's [y][ne1][ne0] at ne1 = 1).
template <int FMT>
kernel void kernel_mul_rt1(
        constant magma_kargs_rt1 & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  float * part [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsgtg [[simdgroups_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    rt1_rows<FMT, false, false>(args, src0, src0, src1, nullptr, dst, part, tgpig, tiitg, sgitg, nsgtg, tiisg);
}

template <int FMT>
kernel void kernel_mul_rt1_swiglu(
        constant magma_kargs_rt1 & args,
        device const char * src0,
        device const char * src0u,
        device const char * src1,
        device       char * dst,
        threadgroup  float * part [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsgtg [[simdgroups_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    rt1_rows<FMT, true, false>(args, src0, src0u, src1, nullptr, dst, part, tgpig, tiitg, sgitg, nsgtg, tiisg);
}

// hc_mixed of the product of one vector over nrs channels of 4 streams a group: buffers the matrix,
// the vector, the streams xn, the output; grid (n / nrs, 1), threadgroup memory as kernel_mul_rt1's.
template <int FMT>
kernel void kernel_mul_rt1_hc_mixed(
        constant magma_kargs_rt1 & args,
        device const char * src0,
        device const char * src1,
        device const float * xn,
        device       char * dst,
        threadgroup  float * part [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsgtg [[simdgroups_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    rt1_rows<FMT, false, true>(args, src0, src0, src1, xn, dst, part, tgpig, tiitg, sgitg, nsgtg, tiisg);
}

typedef decltype(kernel_mul_rt1<RT_Q4_K>) kernel_mul_rt1_t;
template [[host_name("kernel_mul_rt1_q4_K_f32")]] kernel kernel_mul_rt1_t kernel_mul_rt1<RT_Q4_K>;
template [[host_name("kernel_mul_rt1_q5_K_f32")]] kernel kernel_mul_rt1_t kernel_mul_rt1<RT_Q5_K>;
template [[host_name("kernel_mul_rt1_q6_K_f32")]] kernel kernel_mul_rt1_t kernel_mul_rt1<RT_Q6_K>;
template [[host_name("kernel_mul_rt1_q8_0_f32")]] kernel kernel_mul_rt1_t kernel_mul_rt1<RT_Q8_0>;
template [[host_name("kernel_mul_rt1_iq4_xs_f32")]] kernel kernel_mul_rt1_t kernel_mul_rt1<RT_IQ4_XS>;

typedef decltype(kernel_mul_rt1_swiglu<RT_Q4_K>) kernel_mul_rt1_swiglu_t;
template [[host_name("kernel_mul_rt1_swiglu_q4_K_f32")]] kernel kernel_mul_rt1_swiglu_t kernel_mul_rt1_swiglu<RT_Q4_K>;
template [[host_name("kernel_mul_rt1_swiglu_q5_K_f32")]] kernel kernel_mul_rt1_swiglu_t kernel_mul_rt1_swiglu<RT_Q5_K>;
template [[host_name("kernel_mul_rt1_swiglu_q6_K_f32")]] kernel kernel_mul_rt1_swiglu_t kernel_mul_rt1_swiglu<RT_Q6_K>;
template [[host_name("kernel_mul_rt1_swiglu_q8_0_f32")]] kernel kernel_mul_rt1_swiglu_t kernel_mul_rt1_swiglu<RT_Q8_0>;

typedef decltype(kernel_mul_rt1_hc_mixed<RT_Q8_0>) kernel_mul_rt1_hc_mixed_t;
template [[host_name("kernel_mul_rt1_hc_mixed_q6_K_f32")]] kernel kernel_mul_rt1_hc_mixed_t kernel_mul_rt1_hc_mixed<RT_Q6_K>;
template [[host_name("kernel_mul_rt1_hc_mixed_q8_0_f32")]] kernel kernel_mul_rt1_hc_mixed_t kernel_mul_rt1_hc_mixed<RT_Q8_0>;
