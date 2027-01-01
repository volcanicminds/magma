// The routed experts from EXL3's own codes at B = 2 or 3 bits, for a decode step and for the prompt. A matrix is
// W = suh H What H svh, H the 128-point Hadamard on each block of 128: the input is scaled and
// turned once for all of a layer's gates and ups, whose input scales are one, and a threadgroup
// computes 128 rows of What, a whole block, so it turns their sums back in its own memory.
//
// Tiles are 16 inputs by 16 outputs, [outputs / 16][inputs / 16][8B words]: a circular stream of 256B
// bits, the most significant bit of a word first. Words Bc to Bc + B - 1 hold outputs c and c + 8 over
// the tile's inputs in the order r, r + 1, r + 8, r + 9 for r = 0, 2, 4, 6, B bits each, and a weight's
// state is the 16 bits that end with its own B: at 2 bits the 8 weights of 4 inputs and 2 outputs all
// end in the low half of one 32-bit window, a shift each; at 3 bits the 4 of one output do.

template <short B>
static inline half moe_exl3_value(uint win, short o, short k) {
    return exl3_mcg(extract_bits(win, (uint)(B == 2 ? 14 - 8*o - 2*k : 9 - 3*k), 16u));
}
// The window of inputs g and output o of a pair: h[0] is the word before its B.
template <short B>
static inline uint moe_exl3_window(thread const ushort2 * h, short g, short o) {
    if (B == 2) return g & 1 ? as_type<uint>(h[g/2 + 1]) : as_type<uint>(ushort2(h[g/2 + 1].y, h[g/2].x));
    const short end = 24*g + 12*o + 12, i = end >> 5, s = end & 31;
    return s ? as_type<uint>(h[i]) << s | as_type<uint>(h[i + 1]) >> (32 - s) : as_type<uint>(h[i]);
}
// The word before pair c's in a tile.
template <short B>
static inline short moe_exl3_before(short c) { return B == 2 ? (2*c + 15) & 15 : c ? B*c - 1 : 8*B - 1; }

static inline float moe_exl3_silu(float a) { return a/(1.0f + exp(-a)); }

// Grid: blocks of 128, tokens. A layer's MoE input scaled and turned for its gates and ups.
template <typename T>
kernel void moe_exl3_in(constant magma_kargs_exl3_id & args [[buffer(0)]],
                        device const float * x  [[buffer(1)]],
                        device const half  * su [[buffer(2)]],
                        device T * y            [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint i = tg.x*128 + 4*lane;
    float v[4];
    FOR_UNROLL (short k = 0; k < 4; k++) v[k] = x[tg.y*args.ncols + i + k]*su[i + k];
    exl3_had(v, lane);
    FOR_UNROLL (short k = 0; k < 4; k++) y[tg.y*args.ncols + i + k] = (T) v[k];
}
template [[host_name("moe_exl3_in")]]   kernel void moe_exl3_in<float>(constant magma_kargs_exl3_id &, device const float *, device const half *, device float *, uint2, ushort);
template [[host_name("moe_exl3_in_h")]] kernel void moe_exl3_in<half>(constant magma_kargs_exl3_id &, device const float *, device const half *, device half *, uint2, ushort);

// ---- a decode step: up to 8 tokens, an expert decoded once for the ones that share it

// The run a threadgroup computes: an entry of moe_runs' list or, for one token, an id.
template <short NQ>
struct moe_exl3_job {
    int expert, slot, n;
    int at[NQ];
};
template <short NQ, bool LIST>
static inline moe_exl3_job<NQ> moe_exl3_take(constant magma_kargs_exl3_id & args, device const int32_t * ids,
                                             device const magma_moe_run * runs, device const int32_t * slots, uint i) {
    moe_exl3_job<NQ> j;
    if (LIST) {
        device const magma_moe_run & r = runs[((device const magma_moe_runs *) ids)->first[args.cls] + i];
        j.expert = r.expert, j.n = r.n;
        FOR_UNROLL (short q = 0; q < NQ; q++) j.at[q] = r.at[min((int) q, j.n - 1)];
    } else {
        j.expert = ids[i], j.n = 1;
        FOR_UNROLL (short q = 0; q < NQ; q++) j.at[q] = i;
    }
    j.slot = j.expert >= 0 && j.expert < args.n_expert ? slots[j.expert] : -1;
    if (j.slot >= args.n_slot) j.slot = -1;
    return j;
}

// A simdgroup's 16 rows, tile row tr of nt tiles, by the NQ inputs xs, into park, vectors 128
// apart. Each lane sums OL outputs, c and c + 8 for OL / 2 word pairs c; the S lanes of one group
// share the tiles between them, 8 sums an output whatever OL, in passes where S is less, so that a
// step's rows equal one token's bit for bit.
template <short B, short NQ, short OL>
static inline void moe_exl3_sums(device const uint * tr, int nt, device const float * const thread (& xs)[NQ],
                                 threadgroup float * park, ushort tiisg) {
    constexpr short NP = OL/2, S = 32/(8/NP);
    const short lane = tiisg % S, c0 = (tiisg/S)*NP;
    for (short from = lane; from < 8; from += S) {
        float acc[NP][2][NQ];
        FOR_UNROLL (short p = 0; p < NP; p++) FOR_UNROLL (short q = 0; q < NQ; q++) acc[p][0][q] = acc[p][1][q] = 0.f;
        for (int t = from; t < nt; t += 8) {
            device const uint * v = tr + 8*B*t;
            ushort2 h[B*NP + 1];  // x: the low half
            h[0] = as_type<ushort2>(v[moe_exl3_before<B>(c0)]);
            FOR_UNROLL (short p = 0; p < B*NP; p++) h[p + 1] = as_type<ushort2>(v[B*c0 + p]);
            FOR_UNROLL (short g = 0; g < 4; g++) {
                float4 xv[NQ];
                FOR_UNROLL (short q = 0; q < NQ; q++) {
                    device const float * xx = xs[q] + 16*t + 2*g;
                    xv[q] = float4(float2(*(device const packed_float2 *) xx), float2(*(device const packed_float2 *) (xx + 8)));
                }
                FOR_UNROLL (short p = 0; p < NP; p++) {
                    FOR_UNROLL (short o = 0; o < 2; o++) {
                        const uint win = moe_exl3_window<B>(h + B*p, g, o);
                        half4 w;
                        FOR_UNROLL (short k = 0; k < 4; k++) w[k] = moe_exl3_value<B>(win, o, k);
                        FOR_UNROLL (short q = 0; q < NQ; q++) FOR_UNROLL (short k = 0; k < 4; k++)
                            acc[p][o][q] = fma((float) w[k], xv[q][k], acc[p][o][q]);
                    }
                }
            }
        }
        FOR_UNROLL (short p = 0; p < NP; p++) FOR_UNROLL (short o = 0; o < 2; o++) FOR_UNROLL (short q = 0; q < NQ; q++) {
            float s = acc[p][o][q];
            for (ushort m = 1; m < S; m <<= 1) s += simd_shuffle_xor(s, m);
            if (lane == 0) park[128*q + c0 + p + 8*o] = from < S ? s : park[128*q + c0 + p + 8*o] + s;
        }
    }
}

// Grid: 128 rows, runs; 8 simdgroups. silu(gate) times up of a run's expert by its tokens' turned
// inputs x [n_tok][ncols], scaled and turned for the down product into y [n_tok][n_used][nrows];
// zeros for an expert with no slot.
template <short B, short NQ, short OL, bool LIST>
kernel void moe_exl3_gu(constant magma_kargs_exl3_id & args [[buffer(0)]],
                        device const uint * wg  [[buffer(1)]],
                        device const uint * wu  [[buffer(2)]],
                        device const half * svg [[buffer(3)]],
                        device const half * svu [[buffer(4)]],
                        device const half * sud [[buffer(5)]],
                        device const float * x  [[buffer(6)]],
                        device const int32_t * slots [[buffer(7)]],
                        device float * y        [[buffer(8)]],
                        device const int32_t * ids   [[buffer(9)]],
                        device const magma_moe_run * runs [[buffer(10)]],
                        threadgroup float * park [[threadgroup(0)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const moe_exl3_job<NQ> j = moe_exl3_take<NQ, LIST>(args, ids, runs, slots, tg.y);
    if (j.slot >= 0) {
        const uint64_t at = (uint64_t) j.slot*args.words + (uint64_t) (tg.x*8 + sgitg)*(args.ncols*B/2);
        device const float * xs[NQ];
        FOR_UNROLL (short q = 0; q < NQ; q++) xs[q] = x + (uint64_t) (j.at[q]/args.n_used)*args.ncols;
        moe_exl3_sums<B, NQ, OL>(wg + at, args.ncols/16, xs, park + 16*sgitg, tiisg);
        moe_exl3_sums<B, NQ, OL>(wu + at, args.ncols/16, xs, park + 128*NQ + 16*sgitg, tiisg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg >= j.n) return;
    const uint i = tg.x*128 + 4*tiisg;
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    if (j.slot >= 0) {
        float u[4];
        threadgroup const float * p = park + 128*sgitg + 4*tiisg;
        FOR_UNROLL (short k = 0; k < 4; k++) g[k] = p[k], u[k] = p[128*NQ + k];
        exl3_had(g, tiisg);
        exl3_had(u, tiisg);
        const uint s = j.expert*args.nrows + i;
        FOR_UNROLL (short k = 0; k < 4; k++) g[k] = moe_exl3_silu(g[k]*svg[s + k])*(u[k]*svu[s + k])*sud[s + k];
        exl3_had(g, tiisg);
    }
    device float * d = y + (uint64_t) j.at[min((short) sgitg, (short) (NQ - 1))]*args.nrows + i;
    FOR_UNROLL (short k = 0; k < 4; k++) d[k] = g[k];
}

// Grid: 128 rows, runs; 8 simdgroups. The down product of moe_exl3_gu's y, x [n_tok][n_used][ncols],
// into y [n_tok][n_used][nrows]; zeros for an expert with no slot.
template <short B, short NQ, short OL, bool LIST>
kernel void moe_exl3_down(constant magma_kargs_exl3_id & args [[buffer(0)]],
                          device const uint * w   [[buffer(1)]],
                          device const half * svd [[buffer(2)]],
                          device const float * x  [[buffer(3)]],
                          device const int32_t * slots [[buffer(4)]],
                          device float * y        [[buffer(5)]],
                          device const int32_t * ids   [[buffer(6)]],
                          device const magma_moe_run * runs [[buffer(7)]],
                          threadgroup float * park [[threadgroup(0)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                          ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const moe_exl3_job<NQ> j = moe_exl3_take<NQ, LIST>(args, ids, runs, slots, tg.y);
    if (j.slot >= 0) {
        device const uint * tr = w + (uint64_t) j.slot*args.words + (uint64_t) (tg.x*8 + sgitg)*(args.ncols*B/2);
        device const float * xs[NQ];
        FOR_UNROLL (short q = 0; q < NQ; q++) xs[q] = x + (uint64_t) j.at[q]*args.ncols;
        moe_exl3_sums<B, NQ, OL>(tr, args.ncols/16, xs, park + 16*sgitg, tiisg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg >= j.n) return;
    const uint i = tg.x*128 + 4*tiisg;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (j.slot >= 0) {
        FOR_UNROLL (short k = 0; k < 4; k++) v[k] = park[128*sgitg + 4*tiisg + k];
        exl3_had(v, tiisg);
        FOR_UNROLL (short k = 0; k < 4; k++) v[k] *= svd[(uint) j.expert*args.nrows + i + k];
    }
    device float * d = y + (uint64_t) j.at[min((short) sgitg, (short) (NQ - 1))]*args.nrows + i;
    FOR_UNROLL (short k = 0; k < 4; k++) d[k] = v[k];
}

// By run length, the outputs a lane sums set by what its registers hold (measured on the M1 Pro):
// _1 for one token's ids, _r1 to _r8 for the list's classes.
typedef decltype(moe_exl3_gu<2, 1, 4, false>) moe_exl3_gu_t;
typedef decltype(moe_exl3_down<2, 1, 4, false>) moe_exl3_down_t;
#define MOE_EXL3(name, nq, ol, list)                                                                    \
    template [[host_name("moe_exl3_gu_" name)]] kernel moe_exl3_gu_t moe_exl3_gu<2, nq, ol, list>;      \
    template [[host_name("moe_exl3_down_" name)]] kernel moe_exl3_down_t moe_exl3_down<2, nq, ol, list>; \
    template [[host_name("moe_exl3_gu3_" name)]] kernel moe_exl3_gu_t moe_exl3_gu<3, nq, ol, list>;     \
    template [[host_name("moe_exl3_down3_" name)]] kernel moe_exl3_down_t moe_exl3_down<3, nq, ol, list>;
MOE_EXL3("1", 1, 4, false)
MOE_EXL3("r1", 1, 4, true)
MOE_EXL3("r2", 2, 4, true)
MOE_EXL3("r3", 3, 4, true)
MOE_EXL3("r4", 4, 4, true)
MOE_EXL3("r6", 6, 2, true)
MOE_EXL3("r8", 8, 2, true)

// ---- the prompt, over kernel_mul_mm_id_map0's grouping, with mm_h_sums' products

// A lane's words of a step, 16 inputs by outputs c and c + 8: v[input + 16 o].
template <short B>
static inline void moe_exl3_decode(thread const ushort2 * h, thread half * v) {
    FOR_UNROLL (short g = 0; g < 4; g++) FOR_UNROLL (short o = 0; o < 2; o++) {
        const uint win = moe_exl3_window<B>(h, g, o);
        FOR_UNROLL (short k = 0; k < 4; k++) v[2*g + (k & 1) + 8*(k >> 1) + 16*o] = moe_exl3_value<B>(win, o, k);
    }
}
template <short B>
static inline void moe_exl3_load(device const uint * v, short c, thread ushort2 * h) {
    h[0] = as_type<ushort2>(v[moe_exl3_before<B>(c)]);
    FOR_UNROLL (short p = 0; p < B; p++) h[p + 1] = as_type<ushort2>(v[B*c + p]);
}

// mm_h_sums for EXL3: a simdgroup's 32 rows are two tile rows and a step's 32 inputs two tiles,
// each lane decoding a pair's words of one of the four. tr is the first tile of the lane's tile row.
template <short B, short FM>
static inline void moe_exl3_mm_sums(constant ggml_metal_kargs_mul_mm_id & args, device const uint * tr, device const char * src1,
                                    device const int32_t * ent, short nr1, threadgroup half * stage, thread mm_h_acc<FM> & acc,
                                    ushort tiisg) {
    const ushort fm = mm_h_fm(tiisg), fn = mm_h_fn(tiisg);
    const short c = tiisg & 7, tc = (tiisg >> 3) & 1, rr = tiisg >> 4;
    device const half * xr[FM];
    FOR_UNROLL (short r = 0; r < FM; r++) {
        const int id = ent[min((short) (8*r + fm), (short) (nr1 - 1))];
        xr[r] = (device const half *) (src1 + args.nb11*((id % args.ne20) % args.ne11) + args.nb12*(id / args.ne20)) + fn;
    }
    FOR_UNROLL (short r = 0; r < FM; r++) FOR_UNROLL (short i = 0; i < 4; i++) acc.m[r][i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    const int n_step = args.ne00/32;
    device const uint * v = tr + 8*B*tc;
    ushort2 h[B + 1];
    moe_exl3_load<B>(v, c, h);
    for (int k0 = 0, step = 0; step < n_step; k0 += 32, step++) {
        half w[32];
        moe_exl3_decode<B>(h, w);
        if (step + 1 < n_step) {
            v += 16*B;
            moe_exl3_load<B>(v, c, h);  // in flight during the products
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);  // the last step's loads are done
        FOR_UNROLL (short i = 0; i < 16; i++) {
            stage[(16*tc + i)*MM_GU_LD + 16*rr + c]     = w[i];
            stage[(16*tc + i)*MM_GU_LD + 16*rr + c + 8] = w[16 + i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short j = 0; j < 4; j++) {
            simdgroup_half8x8 mw[4];
            FOR_UNROLL (short i = 0; i < 4; i++) simdgroup_load(mw[i], stage + 8*j*MM_GU_LD + 8*i, MM_GU_LD, 0, false);
            FOR_UNROLL (short r = 0; r < FM; r++) {
                const half2 a = *(device const half2 *) (xr[r] + k0 + 8*j);
                simdgroup_half8x8 mx;
                mx.thread_elements()[0] = a[0];
                mx.thread_elements()[1] = a[1];
                FOR_UNROLL (short i = 0; i < 4; i++) simdgroup_multiply_accumulate(acc.m[r][i], mx, mw[i], acc.m[r][i]);
            }
        }
    }
}

// A simdgroup's sums into its 32 columns of the threadgroup's park [entries][128].
template <short B, short FM, typename T>
static inline void moe_exl3_mm_park(constant ggml_metal_kargs_mul_mm_id & args, device const uint * tr, device const char * src1,
                                    device const int32_t * ent, short nr1, threadgroup half * stage, threadgroup T * park,
                                    ushort tiisg) {
    mm_h_acc<FM> acc;
    moe_exl3_mm_sums<B, FM>(args, tr, src1, ent, nr1, stage, acc, tiisg);
    const ushort fm = mm_h_fm(tiisg), fn = mm_h_fn(tiisg);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every stage read: the park covers them
    FOR_UNROLL (short r = 0; r < FM; r++) FOR_UNROLL (short i = 0; i < 4; i++) {
        threadgroup T * p = park + (8*r + fm)*128 + 8*i + fn;
        p[0] = (T) acc.m[r][i].thread_elements()[0], p[1] = (T) acc.m[r][i].thread_elements()[1];
    }
}
template <short B, typename T>
static inline void moe_exl3_mm(constant ggml_metal_kargs_mul_mm_id & args, device const uint * tr, device const char * src1,
                               device const int32_t * ent, short nr1, threadgroup half * stage, threadgroup T * park,
                               ushort tiisg) {
    switch ((nr1 + 7)/8) {
        case 1:  moe_exl3_mm_park<B, 1>(args, tr, src1, ent, nr1, stage, park, tiisg); break;
        case 2:  moe_exl3_mm_park<B, 2>(args, tr, src1, ent, nr1, stage, park, tiisg); break;
        case 3:  moe_exl3_mm_park<B, 3>(args, tr, src1, ent, nr1, stage, park, tiisg); break;
        default: moe_exl3_mm_park<B, 4>(args, tr, src1, ent, nr1, stage, park, tiisg); break;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// A tile of the map: expert im in its slot, nr1 entries from idb. False with none, or no slot:
// its rows stay unwritten, as kernel_mul_mm_id's.
struct moe_exl3_tile { int im, idb, slot; short nr1; };
static inline bool moe_exl3_tile_at(constant ggml_metal_kargs_mul_mm_id & args, device const uint32_t * tpe,
                                    device const int32_t * slots, int tile, thread moe_exl3_tile & t) {
    if (tile >= (int) tpe[0]) return false;
    t.im = tpe[1 + 3*tile], t.idb = tpe[1 + 3*tile + 1], t.slot = slots[t.im];
    t.nr1 = (short) min(tpe[1 + 3*tile + 2], 32u);
    return t.slot != -1 && t.slot < args.ne02;  // below -1: at 3 bits, the kernels of both alone meet them
}

// Grid: tiles, 128 rows; 8 simdgroups, 4 for the gate's rows and 4 for the up's. moe_exl3_gu over the
// turned half input, into half.
template <short B>
kernel void moe_exl3_mm_gu(constant ggml_metal_kargs_mul_mm_id & args [[buffer(0)]],
                           device const uint * wg  [[buffer(1)]],
                           device const uint * wu  [[buffer(2)]],
                           device const half * svg [[buffer(3)]],
                           device const half * svu [[buffer(4)]],
                           device const half * sud [[buffer(5)]],
                           device const char * src1     [[buffer(6)]],
                           device const uint32_t * tpe  [[buffer(7)]],
                           device const int32_t * hids  [[buffer(8)]],
                           device const int32_t * slots [[buffer(9)]],
                           device half * dst       [[buffer(10)]],
                           threadgroup half * shmem [[threadgroup(0)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                           ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    moe_exl3_tile t;
    if (!moe_exl3_tile_at(args, tpe, slots, tg.x, t)) return;
    const short q = sgitg/2, up = sgitg & 1;
    const int r0 = tg.y*128;
    device const uint * tr = (up ? wu : wg) + (uint64_t) t.slot*(args.nb02/4) + (uint64_t) (r0/16 + 2*q + (tiisg >> 4))*(args.ne00*B/2);
    device const int32_t * ent = hids + t.idb;
    moe_exl3_mm<B>(args, tr, src1, ent, t.nr1, shmem + sgitg*32*MM_GU_LD, shmem + up*32*128 + 32*q, tiisg);
    const int s = t.im*args.ne0 + r0 + 4*tiisg;
    const half4 sg = *(device const half4 *) (svg + s), su = *(device const half4 *) (svu + s), sd = *(device const half4 *) (sud + s);
    for (short e = sgitg; e < t.nr1; e += 8) {
        float g[4], u[4];
        FOR_UNROLL (short k = 0; k < 4; k++) g[k] = shmem[e*128 + 4*tiisg + k], u[k] = shmem[(32 + e)*128 + 4*tiisg + k];
        exl3_had(g, tiisg);
        exl3_had(u, tiisg);
        FOR_UNROLL (short k = 0; k < 4; k++) g[k] = moe_exl3_silu(g[k]*sg[k])*(u[k]*su[k])*sd[k];
        exl3_had(g, tiisg);
        *(device half4 *) (dst + (uint64_t) ent[e]*args.ne0 + r0 + 4*tiisg) = half4(g[0], g[1], g[2], g[3]);
    }
}

// Grid: tiles, 128 rows; 4 simdgroups. The down product of moe_exl3_mm_gu's output, into float.
template <short B>
kernel void moe_exl3_mm_down(constant ggml_metal_kargs_mul_mm_id & args [[buffer(0)]],
                             device const uint * w   [[buffer(1)]],
                             device const half * svd [[buffer(2)]],
                             device const char * src1     [[buffer(3)]],
                             device const uint32_t * tpe  [[buffer(4)]],
                             device const int32_t * hids  [[buffer(5)]],
                             device const int32_t * slots [[buffer(6)]],
                             device float * dst      [[buffer(7)]],
                             threadgroup float * park [[threadgroup(0)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                             ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    moe_exl3_tile t;
    if (!moe_exl3_tile_at(args, tpe, slots, tg.x, t)) return;
    const int r0 = tg.y*128;
    device const uint * tr = w + (uint64_t) t.slot*(args.nb02/4) + (uint64_t) (r0/16 + 2*sgitg + (tiisg >> 4))*(args.ne00*B/2);
    device const int32_t * ent = hids + t.idb;
    moe_exl3_mm<B>(args, tr, src1, ent, t.nr1, (threadgroup half *) park + sgitg*32*MM_GU_LD, park + 32*sgitg, tiisg);
    const half4 sv = *(device const half4 *) (svd + t.im*args.ne0 + r0 + 4*tiisg);
    for (short e = sgitg; e < t.nr1; e += 4) {
        float v[4];
        FOR_UNROLL (short k = 0; k < 4; k++) v[k] = park[e*128 + 4*tiisg + k];
        exl3_had(v, tiisg);
        *(device float4 *) (dst + (uint64_t) ent[e]*args.ne0 + r0 + 4*tiisg) = float4(v[0], v[1], v[2], v[3])*float4(sv);
    }
}

typedef decltype(moe_exl3_mm_gu<2>) moe_exl3_mm_gu_t;
typedef decltype(moe_exl3_mm_down<2>) moe_exl3_mm_down_t;
template [[host_name("moe_exl3_mm_gu")]]    kernel moe_exl3_mm_gu_t moe_exl3_mm_gu<2>;
template [[host_name("moe_exl3_mm_gu3")]]   kernel moe_exl3_mm_gu_t moe_exl3_mm_gu<3>;
template [[host_name("moe_exl3_mm_down")]]  kernel moe_exl3_mm_down_t moe_exl3_mm_down<2>;
template [[host_name("moe_exl3_mm_down3")]] kernel moe_exl3_mm_down_t moe_exl3_mm_down<3>;

// ---- a layer at 2 bits with experts at 3 beside the cache (b3.h): a slot below -1 is one of these, at place -2 less
// it in the pools of their own, its four scales together there

template <short NQ, short OL, bool LIST>
kernel void moe_exl3_gux(constant magma_kargs_exl3_id & args [[buffer(0)]],
                        device const uint * wg  [[buffer(1)]],
                        device const uint * wu  [[buffer(2)]],
                        device const half * svg [[buffer(3)]],
                        device const half * svu [[buffer(4)]],
                        device const half * sud [[buffer(5)]],
                        device const float * x  [[buffer(6)]],
                        device const int32_t * slots [[buffer(7)]],
                        device float * y        [[buffer(8)]],
                        device const int32_t * ids   [[buffer(9)]],
                        device const magma_moe_run * runs [[buffer(10)]],
                        device const uint * wg3 [[buffer(11)]],
                        device const uint * wu3 [[buffer(12)]],
                        device const half * s3  [[buffer(13)]],
                        threadgroup float * park [[threadgroup(0)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const moe_exl3_job<NQ> j = moe_exl3_take<NQ, LIST>(args, ids, runs, slots, tg.y);
    device const float * xs[NQ];
    FOR_UNROLL (short q = 0; q < NQ; q++) xs[q] = x + (uint64_t) (j.at[q]/args.n_used)*args.ncols;
    if (j.slot >= 0) {
        const uint64_t at = (uint64_t) j.slot*args.words + (uint64_t) (tg.x*8 + sgitg)*args.ncols;
        moe_exl3_sums<2, NQ, OL>(wg + at, args.ncols/16, xs, park + 16*sgitg, tiisg);
        moe_exl3_sums<2, NQ, OL>(wu + at, args.ncols/16, xs, park + 128*NQ + 16*sgitg, tiisg);
    } else if (j.slot < -1) {
        const uint64_t at = (uint64_t) (-2 - j.slot)*(args.words*3/2) + (uint64_t) (tg.x*8 + sgitg)*(args.ncols*3/2);
        moe_exl3_sums<3, NQ, OL>(wg3 + at, args.ncols/16, xs, park + 16*sgitg, tiisg);
        moe_exl3_sums<3, NQ, OL>(wu3 + at, args.ncols/16, xs, park + 128*NQ + 16*sgitg, tiisg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg >= j.n) return;
    const uint i = tg.x*128 + 4*tiisg;
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    if (j.slot != -1) {
        float u[4];
        threadgroup const float * p = park + 128*sgitg + 4*tiisg;
        FOR_UNROLL (short k = 0; k < 4; k++) g[k] = p[k], u[k] = p[128*NQ + k];
        exl3_had(g, tiisg);
        exl3_had(u, tiisg);
        // An expert at 3 bits has its scales beside its codes, in rows of gate out, up out, down in and down out.
        const bool hi = j.slot < -1;
        device const half * at3 = s3 + (uint) (hi ? -2 - j.slot : 0)*(3*args.nrows + args.ncols) + i;
        const uint s = j.expert*args.nrows + i;
        device const half * sg = hi ? at3 : svg + s, * su = hi ? at3 + args.nrows : svu + s,
                          * sd = hi ? at3 + 2*args.nrows : sud + s;
        FOR_UNROLL (short k = 0; k < 4; k++) g[k] = moe_exl3_silu(g[k]*sg[k])*(u[k]*su[k])*sd[k];
        exl3_had(g, tiisg);
    }
    device float * d = y + (uint64_t) j.at[min((short) sgitg, (short) (NQ - 1))]*args.nrows + i;
    FOR_UNROLL (short k = 0; k < 4; k++) d[k] = g[k];
}

template <short NQ, short OL, bool LIST>
kernel void moe_exl3_downx(constant magma_kargs_exl3_id & args [[buffer(0)]],
                          device const uint * w   [[buffer(1)]],
                          device const half * svd [[buffer(2)]],
                          device const float * x  [[buffer(3)]],
                          device const int32_t * slots [[buffer(4)]],
                          device float * y        [[buffer(5)]],
                          device const int32_t * ids   [[buffer(6)]],
                          device const magma_moe_run * runs [[buffer(7)]],
                          device const uint * w3  [[buffer(8)]],
                          device const half * s3  [[buffer(9)]],
                          threadgroup float * park [[threadgroup(0)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                          ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const moe_exl3_job<NQ> j = moe_exl3_take<NQ, LIST>(args, ids, runs, slots, tg.y);
    device const float * xs[NQ];
    FOR_UNROLL (short q = 0; q < NQ; q++) xs[q] = x + (uint64_t) j.at[q]*args.ncols;
    if (j.slot >= 0)
        moe_exl3_sums<2, NQ, OL>(w + (uint64_t) j.slot*args.words + (uint64_t) (tg.x*8 + sgitg)*args.ncols,
                                 args.ncols/16, xs, park + 16*sgitg, tiisg);
    else if (j.slot < -1)
        moe_exl3_sums<3, NQ, OL>(w3 + (uint64_t) (-2 - j.slot)*(args.words*3/2) +
                                     (uint64_t) (tg.x*8 + sgitg)*(args.ncols*3/2),
                                 args.ncols/16, xs, park + 16*sgitg, tiisg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg >= j.n) return;
    const uint i = tg.x*128 + 4*tiisg;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (j.slot != -1) {
        FOR_UNROLL (short k = 0; k < 4; k++) v[k] = park[128*sgitg + 4*tiisg + k];
        exl3_had(v, tiisg);
        device const half * sd = j.slot < -1 ? s3 + (uint) (-2 - j.slot)*(3*args.ncols + args.nrows) + 3*args.ncols + i
                                             : svd + (uint) j.expert*args.nrows + i;
        FOR_UNROLL (short k = 0; k < 4; k++) v[k] *= sd[k];
    }
    device float * d = y + (uint64_t) j.at[min((short) sgitg, (short) (NQ - 1))]*args.nrows + i;
    FOR_UNROLL (short k = 0; k < 4; k++) d[k] = v[k];
}

typedef decltype(moe_exl3_gux<1, 4, false>) moe_exl3_gux_t;
typedef decltype(moe_exl3_downx<1, 4, false>) moe_exl3_downx_t;
#define MOE_EXL3X(name, nq, ol, list)                                                                 \
    template [[host_name("moe_exl3_gux_" name)]] kernel moe_exl3_gux_t moe_exl3_gux<nq, ol, list>;    \
    template [[host_name("moe_exl3_downx_" name)]] kernel moe_exl3_downx_t moe_exl3_downx<nq, ol, list>;
MOE_EXL3X("1", 1, 4, false)
MOE_EXL3X("r1", 1, 4, true)
MOE_EXL3X("r2", 2, 4, true)
MOE_EXL3X("r3", 3, 4, true)
MOE_EXL3X("r4", 4, 4, true)
MOE_EXL3X("r6", 6, 2, true)
MOE_EXL3X("r8", 8, 2, true)

kernel void moe_exl3_mm_gux(constant ggml_metal_kargs_mul_mm_id & args [[buffer(0)]],
                           device const uint * wg  [[buffer(1)]],
                           device const uint * wu  [[buffer(2)]],
                           device const half * svg [[buffer(3)]],
                           device const half * svu [[buffer(4)]],
                           device const half * sud [[buffer(5)]],
                           device const char * src1     [[buffer(6)]],
                           device const uint32_t * tpe  [[buffer(7)]],
                           device const int32_t * hids  [[buffer(8)]],
                           device const int32_t * slots [[buffer(9)]],
                           device half * dst       [[buffer(10)]],
                           device const uint * wg3 [[buffer(11)]],
                           device const uint * wu3 [[buffer(12)]],
                           device const half * s3  [[buffer(13)]],
                           threadgroup half * shmem [[threadgroup(0)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                           ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    moe_exl3_tile t;
    if (!moe_exl3_tile_at(args, tpe, slots, tg.x, t)) return;
    const short q = sgitg/2, up = sgitg & 1;
    const int r0 = tg.y*128;
    const uint64_t row = (uint64_t) (r0/16 + 2*q + (tiisg >> 4))*args.ne00;
    device const int32_t * ent = hids + t.idb;
    if (t.slot >= 0)
        moe_exl3_mm<2>(args, (up ? wu : wg) + (uint64_t) t.slot*(args.nb02/4) + row, src1, ent, t.nr1,
                       shmem + sgitg*32*MM_GU_LD, shmem + up*32*128 + 32*q, tiisg);
    else
        moe_exl3_mm<3>(args, (up ? wu3 : wg3) + (uint64_t) (-2 - t.slot)*(args.nb02/4*3/2) + row*3/2, src1, ent, t.nr1,
                       shmem + sgitg*32*MM_GU_LD, shmem + up*32*128 + 32*q, tiisg);
    const int s = t.im*args.ne0 + r0 + 4*tiisg;
    half4 sg, su, sd;
    if (t.slot >= 0) {
        sg = *(device const half4 *) (svg + s), su = *(device const half4 *) (svu + s);
        sd = *(device const half4 *) (sud + s);
    } else {
        device const half * at3 = s3 + (uint) (-2 - t.slot)*(3*args.ne0 + args.ne00) + r0 + 4*tiisg;
        sg = *(device const half4 *) at3, su = *(device const half4 *) (at3 + args.ne0);
        sd = *(device const half4 *) (at3 + 2*args.ne0);
    }
    for (short e = sgitg; e < t.nr1; e += 8) {
        float g[4], u[4];
        FOR_UNROLL (short k = 0; k < 4; k++) {
            g[k] = shmem[e*128 + 4*tiisg + k];
            u[k] = shmem[(32 + e)*128 + 4*tiisg + k];
        }
        exl3_had(g, tiisg);
        exl3_had(u, tiisg);
        FOR_UNROLL (short k = 0; k < 4; k++) g[k] = moe_exl3_silu(g[k]*sg[k])*(u[k]*su[k])*sd[k];
        exl3_had(g, tiisg);
        *(device half4 *) (dst + (uint64_t) ent[e]*args.ne0 + r0 + 4*tiisg) = half4(g[0], g[1], g[2], g[3]);
    }
}

kernel void moe_exl3_mm_downx(constant ggml_metal_kargs_mul_mm_id & args [[buffer(0)]],
                             device const uint * w   [[buffer(1)]],
                             device const half * svd [[buffer(2)]],
                             device const char * src1     [[buffer(3)]],
                             device const uint32_t * tpe  [[buffer(4)]],
                             device const int32_t * hids  [[buffer(5)]],
                             device const int32_t * slots [[buffer(6)]],
                             device float * dst      [[buffer(7)]],
                             device const uint * w3  [[buffer(8)]],
                             device const half * s3  [[buffer(9)]],
                             threadgroup float * park [[threadgroup(0)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                             ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    moe_exl3_tile t;
    if (!moe_exl3_tile_at(args, tpe, slots, tg.x, t)) return;
    const int r0 = tg.y*128;
    const uint64_t row = (uint64_t) (r0/16 + 2*sgitg + (tiisg >> 4))*args.ne00;
    device const int32_t * ent = hids + t.idb;
    if (t.slot >= 0)
        moe_exl3_mm<2>(args, w + (uint64_t) t.slot*(args.nb02/4) + row, src1, ent, t.nr1,
                       (threadgroup half *) park + sgitg*32*MM_GU_LD, park + 32*sgitg, tiisg);
    else
        moe_exl3_mm<3>(args, w3 + (uint64_t) (-2 - t.slot)*(args.nb02/4*3/2) + row*3/2, src1, ent, t.nr1,
                       (threadgroup half *) park + sgitg*32*MM_GU_LD, park + 32*sgitg, tiisg);
    const half4 sv = *(device const half4 *) (t.slot >= 0 ? svd + t.im*args.ne0 + r0 + 4*tiisg
        : s3 + (uint) (-2 - t.slot)*(3*args.ne00 + args.ne0) + 3*args.ne00 + r0 + 4*tiisg);
    for (short e = sgitg; e < t.nr1; e += 4) {
        float v[4];
        FOR_UNROLL (short k = 0; k < 4; k++) v[k] = park[e*128 + 4*tiisg + k];
        exl3_had(v, tiisg);
        *(device float4 *) (dst + (uint64_t) ent[e]*args.ne0 + r0 + 4*tiisg) = float4(v[0], v[1], v[2], v[3])*float4(sv);
    }
}

