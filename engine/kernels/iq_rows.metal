// This engine's matrix-vector kernels for the experts' low-bit weight types, one row loop for all of
// them: a struct per format gives the 32 inputs a lane takes at a step, a row's sum over them and the
// tables that sum reads, and the launches around it (gathered, a gate and up pair, the pair with its
// SwiGLU) are written once. The products follow llama.cpp's kernels of the same types (ggml.metal,
// ggml_iq1_iq2.metal); a grid entry's 4 bytes are read as one word and take their signs together.
// Host side: src/kernels.c.
#include <metal_stdlib>
using namespace metal;

// Each of the threadgroup's lanes writes its share, one after the other, of a table of n entries.
constant constexpr ushort IQR_LANES = 32*N_SG_IQR;
#define IQR_FILL(n, t, lane, e, value)                                              \
    if ((n) < IQR_LANES) {                                                           \
        const ushort e = lane;                                                       \
        if (e < (n)) (t)[e] = value;                                                 \
    } else {                                                                         \
        FOR_UNROLL (ushort k_ = 0; k_ < (n)/IQR_LANES; ++k_) {                       \
            const ushort e = (lane)*((n)/IQR_LANES) + k_;                            \
            (t)[e] = value;                                                          \
        }                                                                            \
    }

// A step's inputs: 32 values, and their sums where the format has an offset.
struct iqr_vec {
    float  y[32];
    float4 s;
};

// 8 signs to 8 byte masks, 0xff where the weight is negative: a nibble's bit j to bit 8 j (the four
// shifted copies do not overlap), then to a whole byte.
static inline uint2 iqr_mask(uint s) {
    const uint2 m = (uint2(s & 15u, (s >> 4) & 15u)*0x00204081u) & 0x01010101u;
    return (m << 8) - m;
}

// a plus the products of 8 inputs with 8 grid bytes under their masks. A grid byte is never 0, so
// the XOR and the added 1 negate each masked byte without a carry into the next. The bytes are read
// as the high halves of 16-bit words, 256 times their values, which a half holds exactly: cheaper
// than one conversion a byte, and undone once in the format's scale.
static inline float iqr_dot(float a, thread const float * y, uint2 g, uint2 m) {
    const uint2 w = (g ^ m) + (m & 0x01010101u);
    const ushort4 p = as_type<ushort4>(w);
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        a += y[2*j]*half(short(p[j] << 8));
        a += y[2*j + 1]*half(short(p[j] & 0xff00));
    }
    return a;
}

// The same with 8 unsigned bytes.
static inline float iqr_dotu(float a, thread const float * y, uint2 w) {
    const uchar4 w0 = as_type<uchar4>(w.x), w1 = as_type<uchar4>(w.y);
    FOR_UNROLL (short j = 0; j < 4; ++j) a += y[j]*w0[j];
    FOR_UNROLL (short j = 0; j < 4; ++j) a += y[4 + j]*w1[j];
    return a;
}

// The products of 8 inputs with the 8 nibbles of a word, its bytes' low ones first, the nibbles
// masked in place and their factors undone in the sums.
static inline float iqr_nib(thread const float * y, uint g) {
    const ushort2 p = as_type<ushort2>(g);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    FOR_UNROLL (short j = 0; j < 2; ++j) {
        a0 += y[2*j]*(p[j] & 0x000f);
        a1 += y[2*j + 1]*(p[j] & 0x0f00);
        a2 += y[4 + 2*j]*(p[j] & 0x00f0);
        a3 += y[5 + 2*j]*(p[j] & 0xf000);
    }
    return (a0 + a2*(1.f/16.f)) + (a1 + a3*(1.f/16.f))*(1.f/256.f);
}

static inline void iqr_take32(device const float * y, thread iqr_vec & v) {
    FOR_UNROLL (short i = 0; i < 32; ++i) v.y[i] = y[i];
}

// The masks of the 7 stored signs of ksigns_iq2xs, 128 entries.
static inline void iqr_fill7(threadgroup uint2 * t, ushort i) {
    IQR_FILL(128, t, i, e, iqr_mask(ksigns_iq2xs[e]))
}

// The masks of 8 stored signs, 256 entries.
static inline void iqr_fill8(threadgroup uint2 * t, ushort i) {
    IQR_FILL(256, t, i, e, iqr_mask(e))
}

// Each format: block_q; smem, its tables' bytes; scale, the factor its sums leave out (1/256 of it
// iqr_dot's); fill, thread i of the threadgroup's IQR_LANES writing its share of the tables; take,
// the inputs of step ib (of 8) of a block whose inputs start at y; row, the step's sum in one row's
// block.
struct iqr_iq2_xs {
    typedef block_iq2_xs block_q;
    enum : short { smem = IQR_SMEM_IQ2_XS };
    static constexpr float scale() { return 0.25f/256.f; }
    static void fill(threadgroup uint2 * t, ushort i) {
        IQR_FILL(512, t, i, e, as_type<uint2>(iq2xs_grid[e]))
        iqr_fill7(t + 512, i);
    }
    static void take(device const float * y, short ib, thread iqr_vec & v) { iqr_take32(y + 32*ib, v); }
    static float row(device const block_iq2_xs * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        device const uint16_t * q = b->qs + 4*ib;
        const uint8_t sc = b->scales[ib];
        const float d = b->d;
        float a[2] = {0.f, 0.f};
        FOR_UNROLL (short l = 0; l < 4; ++l) a[l/2] = iqr_dot(a[l/2], v.y + 8*l, t[q[l] & 511], t[512 + (q[l] >> 9)]);
        return d*(0.5f + (sc & 0xf))*a[0] + d*(0.5f + (sc >> 4))*a[1];
    }
};

// Its tables, the masks and an 8 KB grid, pay in threadgroup memory (tg) only where one copy serves
// two matrices, the fused kernel's gate and up of this type.
template<bool tg>
struct iqr_iq2_s_t {
    typedef block_iq2_s block_q;
    enum : short { smem = tg ? IQR_SMEM_IQ2_S_BOTH : IQR_SMEM_IQ2_S };
    static constexpr float scale() { return 0.25f/256.f; }
    static void fill(threadgroup uint2 * t, ushort i) {
        if (tg) {
            iqr_fill8(t, i);
            IQR_FILL(1024, t + 256, i, e, as_type<uint2>(iq2s_grid[e]))
        }
    }
    static void take(device const float * y, short ib, thread iqr_vec & v) { iqr_take32(y + 32*ib, v); }
    static float row(device const block_iq2_s * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        device const ushort * q = (device const ushort *)(b->qs + 4*ib);
        device const ushort * s = (device const ushort *)(b->qs + QK_K/8 + 4*ib);
        const uint qh = b->qh[ib];
        const uint8_t sc = b->scales[ib];
        const float d = b->d;
        float a[2] = {0.f, 0.f};
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            const uint i = ((q[l/2] >> 8*(l%2)) & 0xff) | ((qh << (8 - 2*l)) & 0x300);
            const uint sg = (s[l/2] >> 8*(l%2)) & 0xff;
            const uint2 g = tg ? t[256 + i] : as_type<uint2>(iq2s_grid[i]);
            a[l/2] = iqr_dot(a[l/2], v.y + 8*l, g, tg ? t[sg] : iqr_mask(sg));
        }
        return d*(0.5f + (sc & 0xf))*a[0] + d*(0.5f + (sc >> 4))*a[1];
    }
};
typedef iqr_iq2_s_t<false> iqr_iq2_s;

struct iqr_iq2_xxs {
    typedef block_iq2_xxs block_q;
    enum : short { smem = IQR_SMEM_IQ2_XXS };
    static constexpr float scale() { return 0.25f/256.f; }
    static void fill(threadgroup uint2 * t, ushort i) {
        IQR_FILL(256, t, i, e, as_type<uint2>(iq2xxs_grid[e]))
        iqr_fill7(t + 256, i);
    }
    static void take(device const float * y, short ib, thread iqr_vec & v) { iqr_take32(y + 32*ib, v); }
    static float row(device const block_iq2_xxs * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        device const uint16_t * q = b->qs + 4*ib;
        const uint s = q[2] | ((uint)q[3] << 16);
        float a = 0.f;
        FOR_UNROLL (short l = 0; l < 4; ++l)
            a = iqr_dot(a, v.y + 8*l, t[(q[l/2] >> 8*(l%2)) & 0xff], t[256 + ((s >> 7*l) & 127)]);
        return (float)b->d*(0.5f + (s >> 28))*a;
    }
};

struct iqr_iq3_xxs {
    typedef block_iq3_xxs block_q;
    enum : short { smem = IQR_SMEM_IQ3_XXS };
    static constexpr float scale() { return 0.5f/256.f; }
    static void fill(threadgroup uint2 * t, ushort i) {
        threadgroup uint * g = (threadgroup uint *)t;
        IQR_FILL(256, g, i, e, iq3xxs_grid[e])
        iqr_fill7(t + 128, i);
    }
    static void take(device const float * y, short ib, thread iqr_vec & v) { iqr_take32(y + 32*ib, v); }
    static float row(device const block_iq3_xxs * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        threadgroup const uint * g = (threadgroup const uint *)t;
        device const ushort * q = (device const ushort *)(b->qs + 8*ib);
        device const ushort * gas = (device const ushort *)(b->qs + QK_K/4) + 2*ib;
        const uint s = gas[0] | ((uint)gas[1] << 16);
        float a = 0.f;
        FOR_UNROLL (short l = 0; l < 4; ++l)
            a = iqr_dot(a, v.y + 8*l, uint2(g[q[l] & 0xff], g[q[l] >> 8]), t[128 + ((s >> 7*l) & 127)]);
        return (float)b->d*(0.5f + (s >> 28))*a;
    }
};

struct iqr_iq3_s {
    typedef block_iq3_s block_q;
    enum : short { smem = IQR_SMEM_IQ3_S };
    static constexpr float scale() { return 1.f/256.f; }
    static void fill(threadgroup uint2 * t, ushort i) {
        threadgroup uint * g = (threadgroup uint *)t;
        IQR_FILL(512, g, i, e, iq3s_grid[e])
        iqr_fill8(t + 256, i);
    }
    static void take(device const float * y, short ib, thread iqr_vec & v) { iqr_take32(y + 32*ib, v); }
    static float row(device const block_iq3_s * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        threadgroup const uint * g = (threadgroup const uint *)t;
        device const ushort * q = (device const ushort *)(b->qs + 8*ib);
        device const ushort * s = (device const ushort *)(b->signs + 4*ib);
        const uint qh = b->qh[ib];
        float a = 0.f;
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            const uint2 w(g[(q[l] & 0xff) | ((qh << (8 - 2*l)) & 256)], g[(q[l] >> 8) | ((qh << (7 - 2*l)) & 256)]);
            a = iqr_dot(a, v.y + 8*l, w, t[256 + ((s[l/2] >> 8*(l%2)) & 0xff)]);
        }
        return (float)b->d*(1 + 2*((b->scales[ib/2] >> 4*(ib%2)) & 0xf))*a;
    }
};

struct iqr_iq1_s {
    typedef block_iq1_s block_q;
    enum : short { smem = IQR_SMEM_IQ1_S };
    static constexpr float scale() { return 1.f; }
    static void fill(threadgroup uint2 * t, ushort i) {}
    static void take(device const float * y, short ib, thread iqr_vec & v) {
        v.s = 0.f;
        FOR_UNROLL (short i = 0; i < 32; ++i) v.s[0] += v.y[i] = y[32*ib + i];
    }
    static float row(device const block_iq1_s * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        device const ushort * q = (device const ushort *)(b->qs + 4*ib);
        const uint qh = b->qh[ib];
        float a = 0.f;
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            const uint g = iq1s_grid_gpu[((q[l/2] >> 8*(l%2)) & 0xff) | (((qh << 8) >> 3*l) & 0x700)];
            a += iqr_nib(v.y + 8*l, g);
        }
        return (float)b->d*(2*((qh >> 12) & 7) + 1)*(a + v.s[0]*(qh & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA));
    }
};

struct iqr_iq1_m {
    typedef block_iq1_m block_q;
    enum : short { smem = IQR_SMEM_IQ1_M };
    static constexpr float scale() { return 1.f; }
    static void fill(threadgroup uint2 * t, ushort i) {}
    static void take(device const float * y, short ib, thread iqr_vec & v) {
        v.s = 0.f;
        FOR_UNROLL (short i = 0; i < 32; ++i) v.s[i/8] += v.y[i] = y[32*ib + i];
    }
    static float row(device const block_iq1_m * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        device const ushort * q = (device const ushort *)(b->qs + 4*ib);
        device const ushort * sc = (device const ushort *)b->scales;
        const uint qh = *(device const ushort *)(b->qh + 2*ib);
        const ushort d = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const uint ls = sc[ib/2] >> 6*(ib%2);
        float a[2] = {0.f, 0.f};
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            const uint h = qh >> 4*l;
            const uint g = iq1s_grid_gpu[((q[l/2] >> 8*(l%2)) & 0xff) | ((h << 8) & 0x700)];
            a[l/2] += iqr_nib(v.y + 8*l, g);
            a[l/2] += v.s[l]*(h & 8 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
        }
        return (float)as_type<half>(d)*(a[0]*(2*(ls & 7) + 1) + a[1]*(2*((ls >> 3) & 7) + 1));
    }
};

// Q2_K's step takes 8 of the block's bytes and the 4 runs of 8 inputs their 2-bit planes hold; the
// codes are masked in place, two to a 16-bit word, and their factors undone in the sums.
struct iqr_q2_K {
    typedef block_q2_K block_q;
    enum : short { smem = IQR_SMEM_Q2_K };
    static constexpr float scale() { return 1.f; }
    static void fill(threadgroup uint2 * t, ushort i) {}
    static void take(device const float * y, short ib, thread iqr_vec & v) {
        v.s = 0.f;
        FOR_UNROLL (short i = 0; i < 32; ++i) v.s[i/8] += v.y[i] = y[128*(ib/4) + 8*(ib%4) + 32*(i/8) + i%8];
    }
    static float row(device const block_q2_K * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        const ushort4 q = as_type<ushort4>(uint2(*(device const packed_uint2 *)(b->qs + 8*ib)));
        device const uint8_t * sc = b->scales + 8*(ib/4) + (ib%4)/2;
        float p = 0.f, m = 0.f;
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            const uint8_t s = sc[2*l];
            float a0 = 0.f, a1 = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                a0 += v.y[8*l + 2*j]*(q[j] & (0x0003 << 2*l));
                a1 += v.y[8*l + 2*j + 1]*(q[j] & (0x0300 << 2*l));
            }
            p += (s & 0xf)*(a0 + a1*(1.f/256.f))*(1.f/(1 << 2*l));
            m += (s >> 4)*v.s[l];
        }
        return (float)b->d*p - (float)b->dmin*m;
    }
};

struct iqr_iq4_xs {
    typedef block_iq4_xs block_q;
    enum : short { smem = IQR_SMEM_IQ4_XS };
    static constexpr float scale() { return 1.f; }
    static void fill(threadgroup uint2 * t, ushort i) {
        threadgroup half2 * g = (threadgroup half2 *)t;
        IQR_FILL(256, g, i, e, half2(kvalues_iq4nl_f[e & 15], kvalues_iq4nl_f[e >> 4]))
    }
    static void take(device const float * y, short ib, thread iqr_vec & v) { iqr_take32(y + 32*ib, v); }
    static float row(device const block_iq4_xs * b, short ib, thread const iqr_vec & v, threadgroup const uint2 * t) {
        threadgroup const half2 * g = (threadgroup const half2 *)t;
        device const uint2 * q = (device const uint2 *)(b->qs + 16*ib);
        float a = 0.f;
        FOR_UNROLL (short k = 0; k < 4; ++k) {
            const uchar4 c = as_type<uchar4>(q[k/2][k%2]);
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const half2 w = g[c[j]];
                a += v.y[4*k + j]*w.x;
                a += v.y[16 + 4*k + j]*w.y;
            }
        }
        const int ls = (((b->scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((b->scales_h >> 2*ib) & 3) << 4)) - 32;
        return (float)b->d*ls*a;
    }
};

// nr0 rows a simdgroup, a lane a step of 32 inputs; a short row's blocks can be split among lane
// groups, as in ggml.metal's kernels (FC_mul_mv_split, FC_mul_mv_nrep).
template<typename F, short nr0, typename args_t>
void iqr_mv_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb32 = args.ne00/32;
    const int im = tgpig.z;
    const uint i12 = im%FC_mul_mv_ne12, i13 = im/FC_mul_mv_ne12;

    const short nrep = FC_mul_mv_split ? FC_mul_mv_nrep : 1;
    const short ntx  = 32/nrep, nrl = nr0/nrep;  // the lanes a row takes, the rows a lane takes
    const short ix   = tiisg % ntx;
    const int first_row = (tgpig.x*NSG + sgitg)*nr0 + (nrep > 1 ? nrl*(tiisg/ntx) : 0);

    device const char  * x = src0 + first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    device const float * y = (device const float *)(src1 + tgpig.y*args.nb11 + i12*args.nb12 + i13*args.nb13);

    threadgroup uint2 * t = (threadgroup uint2 *)shmem;
    if (F::smem) {
        F::fill(t, 32*sgitg + tiisg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sumf[nr0] = {0.f};
    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        const int ibl = ib32/(QK_K/32);
        const short ib = ib32%(QK_K/32);
        iqr_vec v;
        F::take(y + QK_K*ibl, ib, v);
        device const char * b = x + ibl*sizeof(typename F::block_q);
        for (short r = 0; r < nrl; ++r, b += args.nb01) {
            sumf[r] += F::row((device const typename F::block_q *)b, ib, v, t);
        }
    }
    device float * out = (device float *)dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)tgpig.y*args.ne0;
    helper_mv_iq_reduce_and_write<nr0>(out, sumf, nrl, ntx, first_row, args.ne0, F::scale(), tiisg);
}

template<typename F, typename args_t>
void iqr_mv(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    iqr_mv_impl<F, N_R0_IQR, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// One matrix's nr0 rows of a threadgroup of the fused kernel, a whole row a simdgroup.
template<typename F, short nr0>
static inline void iqr_rows(int ne00, device const char * x, uint64_t nb01, device const float * y,
                            threadgroup const uint2 * t, ushort tiisg, thread float * sumf) {
    for (int ib32 = tiisg; ib32 < ne00/32; ib32 += 32) {
        const int ibl = ib32/(QK_K/32);
        const short ib = ib32%(QK_K/32);
        iqr_vec v;
        F::take(y + QK_K*ibl, ib, v);
        device const char * b = x + ibl*sizeof(typename F::block_q);
        for (short r = 0; r < nr0; ++r, b += nb01) {
            sumf[r] += F::row((device const typename F::block_q *)b, ib, v, t);
        }
    }
    FOR_UNROLL (short r = 0; r < nr0; ++r) sumf[r] = simd_sum(sumf[r])*F::scale();
}

// Whether a gate and up share one format's tables, and the gate's format in the fused kernel.
template<typename A, typename B> struct iqr_same { enum { value = 0 }; typedef A gate; };
template<typename A> struct iqr_same<A, A> { enum { value = 1 }; typedef A gate; };
template<> struct iqr_same<iqr_iq2_s, iqr_iq2_s> { enum { value = 1 }; typedef iqr_iq2_s_t<true> gate; };

// The experts' gate and up and silu(gate) up in one launch, whole rows. The first half of a
// threadgroup's simdgroups take nr0 rows of the gate each and the second half the same rows of the
// up. The sums then replace the tables in the threadgroup memory and the first half's lanes write
// the result, a row a lane, bit for bit the pair's and the swiglu kernel's. The slot lookup is
// mul_mv_id_impl's with one output; an up of another format has packed rows and slots (the host
// checks it).
template<typename G, typename FU>
static inline void mul_mv_id_swiglu_impl(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const int32_t * slots,
        device const char * src0s_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg,
        ushort3 ntg) {
    typedef typename iqr_same<G, FU>::gate FG;
    constexpr bool same = iqr_same<G, FU>::value;
    constexpr short nr0 = N_R0_IQR, nsg = N_SG_IQR/2;  // simdgroups a matrix
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    int32_t i02 = ((device const int32_t *)(ids + iid1*args.nbi1))[idx];
    if (i02 >= 0) i02 = slots[i02];

    device float * out = (device float *)dst + (idx*args.ne0 + iid1*args.ne1*args.ne0);

    if (i02 < 0 || i02 >= args.ne02) {
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            out[i0] = 0.0f;
        }
        return;
    }

    device const float * y = (device const float *)(src1 + (idx%args.ne11)*args.nb11 + iid1*args.nb12);
    const short sg = sgitg%nsg;
    const bool up = sgitg >= nsg;
    const int first_row = (tgpig.x*nsg + sg)*nr0;

    threadgroup uint2 * tg = (threadgroup uint2 *)shmem;
    threadgroup uint2 * tu = same ? tg : tg + FG::smem/8;
    FG::fill(tg, tiitg);
    if (!same) FU::fill(tu, tiitg);
    if (FG::smem + (same ? 0 : FU::smem)) threadgroup_barrier(mem_flags::mem_threadgroup);

    float r[nr0] = {0.f};
    if (!up || same) {
        device const char * x = up ? src0s_b : src0s;
        iqr_rows<FG, nr0>(args.ne00, x + i02*args.nb02 + first_row*args.nb01, args.nb01, y, tg, tiisg, r);
    } else {
        const uint64_t nb01u = (uint64_t)(args.ne00/QK_K)*sizeof(typename FU::block_q);
        iqr_rows<FU, nr0>(args.ne00, src0s_b + (i02*(uint64_t)args.ne01 + first_row)*nb01u, nb01u, y, tu, tiisg, r);
    }
    threadgroup float * s = (threadgroup float *)shmem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short i = 0; i < nr0; ++i) s[sgitg*nr0 + i] = r[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!up && tiisg < nr0 && first_row + tiisg < args.ne0) {
        const float g = s[sg*nr0 + tiisg];
        out[first_row + tiisg] = g/(1.0f + exp(-g))*s[(nsg + sg)*nr0 + tiisg];
    }
}

template<typename G, typename FU>
kernel void kernel_mul_mv_id_swiglu(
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
    mul_mv_id_swiglu_impl<G, FU>(args, src0s, src1, dst, ids, slots, src0s_b, shmem, tgpig, tiitg, tiisg, sgitg, ntg);
}

typedef decltype(kernel_mul_mv_id_swiglu<iqr_iq2_xs, iqr_iq2_xs>) kernel_mul_mv_id_swiglu_t;

#define IQR_STR_(s) #s
#define IQR_STR(s) IQR_STR_(s)
#define IQR_SWIGLU(G, U) \
    template [[host_name(IQR_STR(kernel_mul_mv_id_swiglu_##G##_##U))]] kernel kernel_mul_mv_id_swiglu_t \
        kernel_mul_mv_id_swiglu<iqr_##G, iqr_##U>;
#define IQR_KERNELS(G) \
    template [[host_name(IQR_STR(kernel_mul_mv_id_iqr_##G))]] kernel kernel_mul_mv_id_t \
        kernel_mul_mv_id<mmv_fn<iqr_mv<iqr_##G, ggml_metal_kargs_mul_mv>>>; \
    template [[host_name(IQR_STR(kernel_mul_mv_id_pair_iqr_##G))]] kernel kernel_mul_mv_id_pair_t \
        kernel_mul_mv_id_pair<mmv_fn<iqr_mv<iqr_##G, ggml_metal_kargs_mul_mv>>>; \
    IQR_SWIGLU(G, iq2_xs) IQR_SWIGLU(G, iq2_s) IQR_SWIGLU(G, iq2_xxs) IQR_SWIGLU(G, iq3_s) IQR_SWIGLU(G, iq3_xxs) \
    IQR_SWIGLU(G, iq4_xs) IQR_SWIGLU(G, iq1_s) IQR_SWIGLU(G, iq1_m) IQR_SWIGLU(G, q2_K)
IQR_KERNELS(iq2_xs)
IQR_KERNELS(iq2_s)
IQR_KERNELS(iq2_xxs)
IQR_KERNELS(iq3_s)
IQR_KERNELS(iq3_xxs)
IQR_KERNELS(iq4_xs)
IQR_KERNELS(iq1_s)
IQR_KERNELS(iq1_m)
IQR_KERNELS(q2_K)
