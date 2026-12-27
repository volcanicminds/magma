// A decode step's experts grouped by the tokens that share them: the grouping, and IQ2_XS experts
// decoded once for a whole run. A run of one pair takes iq_rows.metal's kernels; the others' sums are
// added in another order, so their rows equal those only to the rounding, the same at every length.

struct moe_runs_scratch {
    int32_t expert[MAGMA_MOE_IDS];
    uchar cls[MAGMA_MOE_IDS], pos[MAGMA_MOE_IDS];
};
constant uchar MOE_RUNS_NONE = 255;

// A thread a pair: ids grouped into runs of one expert, sorted by class, a run at its first pair's
// place. An id out of range joins none.
kernel void moe_runs(constant magma_kargs_moe_runs & args [[buffer(0)]],
                          device const int32_t * ids     [[buffer(1)]],
                          device magma_moe_runs & head  [[buffer(2)]],
                          device magma_moe_run * runs   [[buffer(3)]],
                          threadgroup moe_runs_scratch & s [[threadgroup(0)]],
                          ushort i [[thread_index_in_threadgroup]]) {
    const int e = i < args.n_tok*args.n_used ? ids[i] : -1;
    const bool in = e >= 0 && e < args.n_expert;
    s.expert[i] = in ? e : -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The expert's pairs, those before this one, and the pair its run opens at.
    ushort all = 0, before = 0, open = i;
    for (ushort j = 0; j < MAGMA_MOE_IDS; j++) {
        if (s.expert[j] != e) continue;
        if (j <= i) {
            before = all;
            if (all % MAGMA_MOE_RUN == 0) open = j;
        }
        all++;
    }
    const ushort at = before % MAGMA_MOE_RUN, n = min(all - (before - at), MAGMA_MOE_RUN);
    const uchar cls = in && open == i ? MAGMA_MOE_CLASS(n) : MOE_RUNS_NONE;
    s.cls[i] = cls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The run's place, and of the first threads each a class's place and count.
    ushort place = 0, first = 0, count = 0;
    for (ushort j = 0; j < MAGMA_MOE_IDS; j++) {
        const uchar c = s.cls[j];
        place += c < cls || (c == cls && j < i);
        first += c < i, count += c == i;
    }
    s.pos[i] = place;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (in) {
        device magma_moe_run & r = runs[s.pos[open]];
        r.at[at] = i;
        if (open == i) r.expert = e, r.n = n;
    }
    if (i >= MAGMA_MOE_CLASSES) return;
    head.first[i] = first;
    for (ushort p = 0; p < 2; p++) {
        head.grid[p][i][0] = args.groups[p][i > 0];
        head.grid[p][i][1] = count;
        head.grid[p][i][2] = 1;
    }
}

// The grid's values as halves, a point's 8 in two uint2, then the sign bits to flip in them.
static inline void moe_sh_fill(threadgroup uint2 * T, ushort tiitg, ushort nth) {
    for (ushort e = tiitg; e < 512; e += nth) {
        const uint2 g = as_type<uint2>(iq2xs_grid[e]);
        T[2*e]     = as_type<uint2>(half4(as_type<uchar4>(g.x)));
        T[2*e + 1] = as_type<uint2>(half4(as_type<uchar4>(g.y)));
    }
    for (ushort e = tiitg; e < 128; e += nth) {
        const ushort s = ksigns_iq2xs[e];
        T[1024 + 2*e] = as_type<uint2>(((ushort4(s) >> ushort4(0, 1, 2, 3)) & 1) << 15);
        T[1025 + 2*e] = as_type<uint2>(((ushort4(s) >> ushort4(4, 5, 6, 7)) & 1) << 15);
    }
}

// A simdgroup's 4 groups of 8 lanes, NR rows each from row first of the matrix at base, by the NQ inputs
// xs, into park, vectors 128 apart. The groups read the same inputs at once, one fetch; the loop over
// 8 inputs stays rolled so that the registers hold no more of them.
template <short NQ, short NR>
static inline void moe_sh_rows(device const uchar * base, int first, int ncols, device const float * const thread (& xs)[NQ],
                               threadgroup const uint2 * T, threadgroup float * park, ushort tiisg) {
    const short l = tiisg & 7, grp = tiisg >> 3;
    const int n32 = ncols/32, nbl = ncols/QK_K;
    device const block_iq2_xs * rows = (device const block_iq2_xs *) base + (uint64_t) (first + grp*NR)*nbl;
    float acc[NR][NQ];
    FOR_UNROLL (short r = 0; r < NR; ++r) FOR_UNROLL (short q = 0; q < NQ; ++q) acc[r][q] = 0.f;
    for (int s = l; s < n32; s += 8) {
        device const block_iq2_xs * b = rows + s/8;
        #pragma clang loop unroll(disable)
        for (short j = 0; j < 4; ++j) {
            float4 xv[NQ][2];
            FOR_UNROLL (short q = 0; q < NQ; ++q) {
                device const packed_float4 * p = (device const packed_float4 *) (xs[q] + 32*s + 8*j);
                xv[q][0] = float4(p[0]), xv[q][1] = float4(p[1]);
            }
            FOR_UNROLL (short r = 0; r < NR; ++r) {
                device const block_iq2_xs * br = b + r*nbl;
                const ushort c = br->qs[4*l + j];
                const float f = (float) br->d*(0.5f + (float) ((br->scales[l] >> (j & 2)*2) & 0xf));
                FOR_UNROLL (short u = 0; u < 2; ++u) {
                    const float4 v = float4(as_type<half4>(T[2*(c & 511) + u] ^ T[1024 + 2*(c >> 9) + u]))*f;
                    FOR_UNROLL (short q = 0; q < NQ; ++q) FOR_UNROLL (short i = 0; i < 4; ++i) acc[r][q] = fma(v[i], xv[q][u][i], acc[r][q]);
                }
            }
        }
    }
    // The lanes' sums added by a transposed butterfly, 4 shuffles for 4 rows, the same order at NR 2.
    const bool h4 = l & 4, h2 = l & 2;
    FOR_UNROLL (short q = 0; q < NQ; ++q) {
        float v;
        if (NR == 4) {
            const float a0 = (h4 ? acc[NR/2][q] : acc[0][q]) + simd_shuffle_xor(h4 ? acc[0][q] : acc[NR/2][q], 4);
            const float a1 = (h4 ? acc[NR - 1][q] : acc[1][q]) + simd_shuffle_xor(h4 ? acc[1][q] : acc[NR - 1][q], 4);
            v = (h2 ? a1 : a0) + simd_shuffle_xor(h2 ? a0 : a1, 2);
        } else {
            v = (h4 ? acc[1][q] : acc[0][q]) + simd_shuffle_xor(h4 ? acc[0][q] : acc[1][q], 4);
            v += simd_shuffle_xor(v, 2);
        }
        v += simd_shuffle_xor(v, 1);
        const short r = NR == 4 ? (h4 ? 2 : 0) + (h2 ? 1 : 0) : (h4 ? 1 : 0);
        if ((l & (NR == 4 ? 1 : 3)) == 0) park[MAGMA_MOE_ROWS*q + first % MAGMA_MOE_ROWS + grp*NR + r] = v;
    }
}

// The run of a threadgroup: its pairs, the last one's repeated to NQ, and its expert's slot, -1 for none.
template <short NQ>
struct moe_sh_job {
    int slot, n;
    int at[NQ];
};
template <short NQ>
static inline moe_sh_job<NQ> moe_sh_take(constant magma_kargs_moe_shared & args, device const int32_t * slots,
                                         device const magma_moe_runs & head, device const magma_moe_run * runs, uint i) {
    device const magma_moe_run & r = runs[head.first[args.cls] + i];
    moe_sh_job<NQ> j;
    j.n = r.n, j.slot = slots[r.expert];
    if (j.slot >= args.n_slot) j.slot = -1;
    FOR_UNROLL (short q = 0; q < NQ; q++) j.at[q] = r.at[min((int) q, j.n - 1)];
    return j;
}

// Grid: a matrix's threadgroups of 128 rows, a class's runs; 8 simdgroups. silu(gate) times up of a
// run's expert by its tokens' inputs, zeros for an expert with no slot.
template <short NQ, short NR>
kernel void moe_sh_swiglu(constant magma_kargs_moe_shared & args [[buffer(0)]], device const uchar * wg [[buffer(1)]],
                          device const uchar * wu [[buffer(2)]], device const float * x [[buffer(3)]],
                          device const int32_t * slots [[buffer(4)]], device float * y [[buffer(5)]],
                          device const magma_moe_runs & head [[buffer(6)]], device const magma_moe_run * runs [[buffer(7)]],
                          threadgroup uint2 * T [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                          ushort tiitg [[thread_index_in_threadgroup]], ushort tiisg [[thread_index_in_simdgroup]],
                          ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const moe_sh_job<NQ> j = moe_sh_take<NQ>(args, slots, head, runs, tg.y);
    threadgroup float * park = (threadgroup float *) (T + MAGMA_MOE_TABLES/8);
    if (j.slot >= 0) {
        moe_sh_fill(T, tiitg, 256);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float * xs[NQ];
        FOR_UNROLL (short q = 0; q < NQ; q++) xs[q] = x + (uint64_t) (j.at[q]/args.n_used)*args.ncols;
        #pragma clang loop unroll(disable)
        for (short m = 0; m < 2; m++) {
            device const uchar * w = (m ? wu : wg) + j.slot*args.expert_bytes;
            for (short first = sgitg*4*NR; first < MAGMA_MOE_ROWS; first += 32*NR)
                moe_sh_rows<NQ, NR>(w, tg.x*MAGMA_MOE_ROWS + first, args.ncols, xs, T, park + MAGMA_MOE_ROWS*NQ*m, tiisg);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Simdgroup q writes the run's pair q, 4 rows a lane.
    if (sgitg >= j.n) return;
    device float4 * d = (device float4 *) (y + (uint64_t) j.at[min((short) sgitg, (short) (NQ - 1))]*args.nrows + tg.x*MAGMA_MOE_ROWS) + tiisg;
    if (j.slot < 0) { *d = 0.f; return; }
    threadgroup const float4 * p = (threadgroup const float4 *) (park + MAGMA_MOE_ROWS*sgitg) + tiisg;
    const float4 g = p[0]*0.25f, u = p[MAGMA_MOE_ROWS/4*NQ]*0.25f;
    *d = g/(1.0f + exp(-g))*u;
}

// The same for the down, an input a pair.
template <short NQ, short NR>
kernel void moe_sh_mv(constant magma_kargs_moe_shared & args [[buffer(0)]], device const uchar * w [[buffer(1)]],
                      device const float * x [[buffer(2)]],
                      device const int32_t * slots [[buffer(3)]], device float * y [[buffer(4)]],
                      device const magma_moe_runs & head [[buffer(5)]], device const magma_moe_run * runs [[buffer(6)]],
                      threadgroup uint2 * T [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                      ushort tiitg [[thread_index_in_threadgroup]], ushort tiisg [[thread_index_in_simdgroup]],
                      ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const moe_sh_job<NQ> j = moe_sh_take<NQ>(args, slots, head, runs, tg.y);
    threadgroup float * park = (threadgroup float *) (T + MAGMA_MOE_TABLES/8);
    if (j.slot >= 0) {
        moe_sh_fill(T, tiitg, 256);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float * xs[NQ];
        FOR_UNROLL (short q = 0; q < NQ; q++) xs[q] = x + (uint64_t) j.at[q]*args.ncols;
        for (short first = sgitg*4*NR; first < MAGMA_MOE_ROWS; first += 32*NR)
            moe_sh_rows<NQ, NR>(w + j.slot*args.expert_bytes, tg.x*MAGMA_MOE_ROWS + first, args.ncols, xs, T, park, tiisg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sgitg >= j.n) return;
    device float4 * d = (device float4 *) (y + (uint64_t) j.at[min((short) sgitg, (short) (NQ - 1))]*args.nrows + tg.x*MAGMA_MOE_ROWS) + tiisg;
    *d = j.slot >= 0 ? ((threadgroup const float4 *) (park + MAGMA_MOE_ROWS*sgitg))[tiisg]*0.25f : 0.f;
}

typedef decltype(moe_sh_swiglu<2, 4>) moe_sh_swiglu_t;
typedef decltype(moe_sh_mv<2, 4>) moe_sh_mv_t;
// By class; the rows a lane group takes measured on the M1 Pro, 2 the faster at 4 inputs only.
#define MOE_SHARED(nq, nr)                                                                               \
    template [[host_name("moe_sh_swiglu_iq2_xs_" #nq)]] kernel moe_sh_swiglu_t moe_sh_swiglu<nq, nr>;    \
    template [[host_name("moe_sh_mv_iq2_xs_" #nq)]] kernel moe_sh_mv_t moe_sh_mv<nq, nr>;
MOE_SHARED(2, 4)
MOE_SHARED(3, 4)
MOE_SHARED(4, 2)
MOE_SHARED(6, 4)
MOE_SHARED(8, 4)

// The runs of one pair, the list's first: iq_rows.metal's kernels on the pair a run names.
kernel void moe_sh_mv_iq2_xs_1(
        constant ggml_metal_kargs_mul_mv_id & args [[buffer(0)]], device const char * src0s [[buffer(1)]],
        device const char * src1 [[buffer(2)]], device char * dst [[buffer(3)]], device const char * ids [[buffer(4)]],
        device const int32_t * slots [[buffer(5)]], device const magma_moe_run * runs [[buffer(6)]],
        threadgroup char * shmem [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]], ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]], ushort3 ntg [[threads_per_threadgroup]]) {
    mul_mv_id_impl<mmv_fn<iqr_mv<iqr_iq2_xs, ggml_metal_kargs_mul_mv>>>(
        args, src0s, src1, dst, ids, slots, shmem, uint3(tg.x, 0, runs[tg.y].at[0]), tiitg, tiisg, sgitg, ntg);
}
kernel void moe_sh_swiglu_iq2_xs_1(
        constant ggml_metal_kargs_mul_mv_id & args [[buffer(0)]], device const char * src0s [[buffer(1)]],
        device const char * src1 [[buffer(2)]], device char * dst [[buffer(3)]], device const char * ids [[buffer(4)]],
        device const int32_t * slots [[buffer(5)]], device const char * src0s_b [[buffer(6)]],
        device const magma_moe_run * runs [[buffer(7)]],
        threadgroup char * shmem [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]], ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]], ushort3 ntg [[threads_per_threadgroup]]) {
    mul_mv_id_swiglu_impl<iqr_iq2_xs, iqr_iq2_xs>(args, src0s, src1, dst, ids, slots, src0s_b, shmem,
                                                  uint3(tg.x, 0, runs[tg.y].at[0]), tiitg, tiisg, sgitg, ntg);
}
