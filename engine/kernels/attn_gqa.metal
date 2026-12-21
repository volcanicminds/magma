#include <metal_stdlib>
using namespace metal;

// Decode attention by key and value head (magma_kargs_fa_gqa): the MAGMA_FA_GQA_G query heads that
// share a cache head are the rows of 8x8 simdgroup matrices, so each cached position is read once
// for all of them. Threadgroup (workgroup iwg, cache head g, query r) walks chunks iwg, then every
// NWG chunks, of C = 8 * NSG positions; its simdgroups share each chunk as llama.cpp's matrix
// kernel does: simdgroup sg scores positions 8 sg to 8 sg + 7, owns rows h % NSG == sg of the
// online softmax, and accumulates output values DT * 8 sg to DT * 8 sg + DT * 8 - 1. The
// workgroup's partial goes where kernel_flash_attn_ext_vec writes it. Arithmetic as that kernel's:
// the query rounded to f16, scores in f32 as fma(q.k, scale, mask), the softmax and the output in
// f32. A chunk whose mask hides every position is skipped, and positions at or past n_kv are
// neither read nor counted; the library is built with fast math, so maxima start at -FLT_MAX/2.

kernel void fa_gqa(
        constant magma_kargs_fa_gqa & args,
        device const float * q,
        device const half  * k,
        device const half  * v,
        device const half  * mask,
        device       float * tmp,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tg   [[threadgroup_position_in_grid]],
        uint3  ntg  [[threadgroups_per_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr short G = MAGMA_FA_GQA_G, D = MAGMA_FA_GQA_D, NWG = MAGMA_FA_GQA_NWG, NSG = MAGMA_FA_GQA_NSG;
    constexpr short C = 8*NSG, DT = D/8/NSG, RS = G/NSG;  // chunk, output tiles and rows per simdgroup
    static_assert(G == 8 && C % 32 == 0 && D % (8*NSG) == 0 && G % NSG == 0, "8 rows, whole lanes and tiles");
    const int iwg = tg.x, g = tg.y, r = tg.z;

    threadgroup half  * sq = (threadgroup half *) shmem;  // [G][D]
    threadgroup float * ss = shmem + G*D/2;                 // [G][C] scores, then P
    threadgroup float * sd = ss + G*C;                      // [G][G] the rescale's diagonal
    threadgroup float * sx = sd + G*G + sg*64;              // [NSG][8][8] an output tile on its way out

    q    += (uint64_t) r*args.q_row + (uint64_t) g*G*args.q_stride;
    mask += (uint64_t) r*args.mask_row;
    k    += g*D;
    v    += g*D;

    for (int i = tid; i < G*D; i += NSG*32) {
        sq[i] = (half) q[(i/D)*args.q_stride + i%D];
    }
    for (short i = tid; i < G*G; i += NSG*32) {
        sd[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o[DT];
#pragma clang loop unroll(full)
    for (short t = 0; t < DT; ++t) {
        o[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    float M[RS], S[RS];  // rows sg + NSG * i, every lane holding each
#pragma clang loop unroll(full)
    for (short i = 0; i < RS; ++i) {
        M[i] = -FLT_MAX/2;
        S[i] = 0.0f;
    }

    const int n_chunk = (args.n_kv + C - 1)/C;
    for (int ic0 = iwg; ic0 < n_chunk; ic0 += NWG) {
        const int ic = ic0*C;
        // the chunk's mask, C/32 positions a lane; every simdgroup reaches the same verdict
        float mv[C/32];
        float mmax = -FLT_MAX/2;
#pragma clang loop unroll(full)
        for (short i = 0; i < C/32; ++i) {
            const int c = ic + 32*i + lane;
            mv[i] = c < args.n_kv ? (float) mask[c] : -MAXHALF;
            mmax = max(mmax, mv[i]);
        }
        if (simd_max(mmax) <= -MAXHALF) {
            continue;
        }

        // S = Q K^T for this simdgroup's 8 positions
        const int p0 = ic + 8*sg;
        if (p0 < args.n_kv) {
            device const half * pk = k + (uint64_t) p0*args.kv_row;
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8>(0.0f);
#pragma clang loop unroll(full)
            for (short t = 0; t < D/8; ++t) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sq + 8*t, D);
                simdgroup_load(mk, pk + 8*t, args.kv_row, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, mq, mk, s);
            }
            simdgroup_store(s, ss + 8*sg, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax of this simdgroup's rows, lane c holding positions ic + c + 32 i
#pragma clang loop unroll(full)
        for (short ir = 0; ir < RS; ++ir) {
            const short h = sg + NSG*ir;
            float x[C/32];
            float xmax = M[ir];
#pragma clang loop unroll(full)
            for (short i = 0; i < C/32; ++i) {
                const short c = 32*i + lane;
                x[i] = ic + c < args.n_kv ? fma(ss[h*C + c], args.scale, mv[i]) : -MAXHALF;
                xmax = max(xmax, x[i]);
            }
            const float m = M[ir];
            M[ir] = simd_max(xmax);
            const float ms = exp(m - M[ir]);
            float vsum = 0.0f;
#pragma clang loop unroll(full)
            for (short i = 0; i < C/32; ++i) {
                const float vs = exp(x[i] - M[ir]);
                vsum += vs;
                ss[h*C + 32*i + lane] = vs;
            }
            S[ir] = S[ir]*ms + simd_sum(vsum);
            if (lane == 0) {
                sd[h*G + h] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms) O + P V for this simdgroup's output tiles
        simdgroup_float8x8 md;
        simdgroup_load(md, sd, G);
#pragma clang loop unroll(full)
        for (short t = 0; t < DT; ++t) {
            simdgroup_multiply(o[t], md, o[t]);
        }
#pragma clang loop unroll(full)
        for (short j = 0; j < C/8; ++j) {
            if (ic + 8*j >= args.n_kv) {
                break;
            }
            simdgroup_float8x8 p;
            simdgroup_load(p, ss + 8*j, C);
            device const half * pv = v + (uint64_t) (ic + 8*j)*args.kv_row + 8*DT*sg;
#pragma clang loop unroll(full)
            for (short t = 0; t < DT; ++t) {
                simdgroup_half8x8 mvv;
                simdgroup_load(mvv, pv + 8*t, args.kv_row);
                simdgroup_multiply_accumulate(o[t], p, mvv, o[t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the next chunk rewrites ss and sd
    }

    // The vector kernel's layout: row rid = query * n_head + head holds, for each value index i of
    // 4, the NWG workgroups' float4 side by side; every row's sum and maximum per workgroup follow.
    const int row0 = r*args.n_head + g*G;
    device float * dst1 = tmp + (uint64_t) ntg.z*args.n_head*D*NWG;
    if (lane == 0) {
#pragma clang loop unroll(full)
        for (short ir = 0; ir < RS; ++ir) {
            const short h = sg + NSG*ir;
            dst1[(uint64_t) (row0 + h)*(2*NWG) + 2*iwg + 0] = S[ir];
            dst1[(uint64_t) (row0 + h)*(2*NWG) + 2*iwg + 1] = M[ir];
        }
    }
#pragma clang loop unroll(full)
    for (short t = 0; t < DT; ++t) {
        simdgroup_store(o[t], sx, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (short e = lane; e < 64; e += 32) {
            const short h = e/8;
            const int d = 8*(DT*sg + t) + e%8;
            tmp[((uint64_t) (row0 + h)*(D/4)*NWG + NWG*(d/4) + iwg)*4 + d%4] = sx[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// fa_gqa over a sparse read: query r walks its own index list of n_kv entries
// (qsa_mask's: the visible cells, then -1), idx_row entries after query r - 1's, and its chunk c
// holds the cells of entries 32 c to 32 c + 31, one a lane. Those cells are not contiguous, so no
// operand comes from a strided load: each lane loads its own cell's halves straight into the 8x8
// operands' registers (rtile.metal's lane map: a lane holds elements (fm, fn) and (fm, fn + 1) of
// every operand, so row fm is a cell). The scores come out transposed, S^T = K Q^T, with K's rows
// the cells. A tile's 8 dims are taken in the order that lets a lane read 8 contiguous halves, 16
// bytes, for 4 tiles: column c of tile 4 b + j is dim 32 b + 8 (c / 2) + 2 j + c % 2, for Q^T's rows
// and V's columns alike, the output mapped back on its way out. A -1 entry reads cell 0, which
// every cache holds, and is masked to -MAXHALF. The rest as fa_gqa: the query rounded to f16, the
// scores fma(q.k, scale, mask) in f32, the softmax and the output in f32, a chunk the mask hides
// whole skipped. A query's sums depend only on its list: the same bit for bit at any number of
// queries in the launch. fa_gqa_sparse_q8 reads the 8-bit cache's q8_0 blocks
// (34 bytes: the f16 step, then 32 signed bytes), each value the step times its byte in f32 rounded
// to f16, as llama.cpp's vector kernel dequantizes them (dequantize_q8_0_t4); its kv_row is in bytes.
// With WHOLE (fa_gqa_sparse_p and _p_q8, a prompt's queries) one workgroup walks the whole list and
// writes y itself, O times 1 / S as the reduction writes it, into the tmp argument: a prompt's
// queries fill the GPU without a split along the list, and a split's partial sums would take
// NWG times the outputs. A query's sums then differ from the split ones in their order. With
// args.gated each value is then multiplied by sigmoid of the gate's, the D values after its query
// head in q, as sigmoid_mul does to the stored value.

// A lane's 8 values of tiles 4 b to 4 b + 3 from its cell's row of one cache head: dims 32 b + 8 u to
// 32 b + 8 u + 7 as halves, row 16-byte aligned. block_q8_0 is not declared yet in this file's
// place in the library, so the blocks are read as bytes.
template <bool Q8> struct gqa_cells;
template <> struct gqa_cells<false> {
    enum : int { head_bytes = 2*MAGMA_FA_GQA_D, row_scale = 2 };  // kv_row in halves
    static void load(device const char * row, short b, short u, thread half2 (&h)[4]) {
        const uint4 w = *((device const uint4 *) (row + 2*(32*b + 8*u)));
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            h[j] = as_type<half2>(w[j]);
        }
    }
};
template <> struct gqa_cells<true> {
    enum : int { head_bytes = 34*MAGMA_FA_GQA_D/32, row_scale = 1 };  // kv_row in bytes
    static void load(device const char * row, short b, short u, thread half2 (&h)[4]) {
        device const char * blk = row + 34*b;
        const half d = *((device const half *) blk);
        device const packed_char4 * qs = (device const packed_char4 *) (blk + 2 + 8*u);
        // in halves, bit for bit a float product rounded to half: a code times d is exact in a
        // float, and a half product rounds that exact value once
        const half4 lo = half4(char4(qs[0]))*d, hi = half4(char4(qs[1]))*d;
        h[0] = lo.xy;
        h[1] = lo.zw;
        h[2] = hi.xy;
        h[3] = hi.zw;
    }
};

template <bool Q8, bool WHOLE>
kernel void fa_gqa_sparse_t(
        constant magma_kargs_fa_gqa & args,
        device const float * q,
        device const char  * k,
        device const char  * v,
        device const half  * mask,
        device const int   * idx,
        device       float * tmp,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tg   [[threadgroup_position_in_grid]],
        uint3  ntg  [[threadgroups_per_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr short G = MAGMA_FA_GQA_G, D = MAGMA_FA_GQA_D, NWG = MAGMA_FA_GQA_NWG, NSG = MAGMA_FA_GQA_NSG;
    constexpr short C = 8*NSG, DT = D/8/NSG, RS = G/NSG;  // chunk, output tiles and rows per simdgroup
    static_assert(G == 8 && C == 32 && D % 32 == 0 && DT % 4 == 0 && G % NSG == 0,
                  "a cell a lane, a simdgroup's output in runs of 4 tiles");
    const int iwg = WHOLE ? 0 : tg.x, g = tg.y, r = tg.z, nwg = WHOLE ? 1 : NWG;

    threadgroup half  * sq = (threadgroup half *) shmem;  // [D/8][8][G] Q^T's tiles, dims in tile order
    // [2][G][C] scores, then P, the chunks taking the two in turn: a simdgroup writes the next
    // chunk's scores while another may still read this one's P
    threadgroup float * ss = shmem + G*D/2;
    threadgroup float * sd = ss + 2*G*C;                    // [G] the rescale's factors, then 1/S
    threadgroup float * sx = sd + G + sg*64;                // [NSG][8][8] an output tile on its way out

    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const short fn = (((lane >> 2) & 2) << 1) | ((lane & 1) << 1);

    q    += (uint64_t) r*args.q_row + (uint64_t) g*G*args.q_stride;
    mask += (uint64_t) r*args.mask_row;
    idx  += (uint64_t) r*args.idx_row;
    k    += g*gqa_cells<Q8>::head_bytes;     // this cache head's row of a cell
    v    += g*gqa_cells<Q8>::head_bytes;
    const short u = fn/2;                    // the lane's 8 dims of each run of 32: 8 u to 8 u + 7

    for (int i = tid; i < G*D; i += NSG*32) {
        const int h = i/D, d = i%D;
        const int t = 4*(d/32) + (d%8)/2, c = 2*((d%32)/8) + d%2;
        sq[(t*8 + c)*G + h] = (half) q[h*args.q_stride + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Q^T's tiles in registers in the q8_0 kernel only: there they beat the loads from threadgroup
    // memory, on halves they cost more than they save (measured)
    simdgroup_half8x8 qt[Q8 ? D/8 : 1];
    if constexpr (Q8) {
#pragma clang loop unroll(full)
        for (short t = 0; t < D/8; ++t) {
            simdgroup_load(qt[t], sq + 64*t, G);
        }
    }

    simdgroup_float8x8 o[DT];
#pragma clang loop unroll(full)
    for (short t = 0; t < DT; ++t) {
        o[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    float M[RS], S[RS];  // rows sg + NSG * i, every lane holding each
#pragma clang loop unroll(full)
    for (short i = 0; i < RS; ++i) {
        M[i] = -FLT_MAX/2;
        S[i] = 0.0f;
    }

    const int n_chunk = args.n_kv/C;
    short pb = 0;  // the score buffer of the next chunk read
    for (int ic0 = iwg; ic0 < n_chunk; ic0 += nwg) {
        // the lane's entry and its mask; every simdgroup reaches the same verdict. WHOLE reads no
        // mask: a listed cell is visible, 0 in the mask qsa_mask would write (qsa_list).
        const int cell = idx[ic0*C + lane];
        const float mv = cell >= 0 ? (WHOLE ? 0.0f : (float) mask[cell]) : -MAXHALF;
        if (simd_max(mv) <= -MAXHALF) {
            continue;
        }
        threadgroup float * sc = ss + pb*(G*C);
        pb ^= 1;

        // S^T = K Q^T for this simdgroup's 8 entries, the lane's row fm entry 8 sg + fm
        {
            const int ck = max(simd_shuffle(cell, 8*sg + fm), 0);
            device const char * pk = k + (uint64_t) ck*args.kv_row*gqa_cells<Q8>::row_scale;
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8>(0.0f);
#pragma clang loop unroll(full)
            for (short b = 0; b < D/32; ++b) {
                half2 kb[4];
                gqa_cells<Q8>::load(pk, b, u, kb);
#pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    simdgroup_half8x8 mk;
                    reinterpret_cast<thread half2 &>(mk.thread_elements()) = kb[j];
                    if constexpr (Q8) {
                        simdgroup_multiply_accumulate(s, mk, qt[4*b + j], s);
                    } else {
                        simdgroup_half8x8 mq;
                        simdgroup_load(mq, sq + 64*(4*b + j), G);
                        simdgroup_multiply_accumulate(s, mk, mq, s);
                    }
                }
            }
            simdgroup_store(s, sc + 8*sg, C, ulong2(0, 0), true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax of this simdgroup's rows, lane c holding entry c of the chunk
#pragma clang loop unroll(full)
        for (short ir = 0; ir < RS; ++ir) {
            const short h = sg + NSG*ir;
            const float x = fma(sc[h*C + lane], args.scale, mv);
            const float m = M[ir];
            M[ir] = simd_max(max(m, x));
            const float ms = exp(m - M[ir]);
            const float vs = exp(x - M[ir]);
            sc[h*C + lane] = vs;
            S[ir] = S[ir]*ms + simd_sum(vs);
            if (lane == 0) {
                sd[h] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms) O + P V for this simdgroup's output tiles; a lane's two values of a tile
        // are row fm's
        const float ml = sd[fm];
#pragma clang loop unroll(full)
        for (short t = 0; t < DT; ++t) {
            o[t].thread_elements()[0] *= ml;
            o[t].thread_elements()[1] *= ml;
        }
#pragma clang loop unroll(full)
        for (short jc = 0; jc < C/8; ++jc) {
            const int cv = max(simd_shuffle(cell, 8*jc + fm), 0);
            device const char * pv = v + (uint64_t) cv*args.kv_row*gqa_cells<Q8>::row_scale;
            simdgroup_float8x8 p;
            simdgroup_load(p, sc + 8*jc, C);
#pragma clang loop unroll(full)
            for (short b = 0; b < DT/4; ++b) {
                half2 vb[4];
                gqa_cells<Q8>::load(pv, (DT/4)*sg + b, u, vb);  // runs of 32 dims from 8 DT sg on
#pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    simdgroup_half8x8 mvv;
                    reinterpret_cast<thread half2 &>(mvv.thread_elements()) = vb[j];
                    simdgroup_multiply_accumulate(o[4*b + j], p, mvv, o[4*b + j]);
                }
            }
        }
        // no barrier: the next chunk's scores take the other buffer, and its softmax rewrites sd
        // only past its first barrier, which each simdgroup reaches after this read of sd
    }

    const int row0 = r*args.n_head + g*G;
    if (WHOLE) {
        // y = O / S, 0 for a row that saw no cell, every column mapped back to its dim; sd is
        // free once every simdgroup has read the last chunk's factors
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
#pragma clang loop unroll(full)
            for (short ir = 0; ir < RS; ++ir) {
                sd[sg + NSG*ir] = S[ir] == 0.0f ? 0.0f : 1.0f/S[ir];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (short t = 0; t < DT; ++t) {
            simdgroup_store(o[t], sx, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (short e = lane; e < 64; e += 32) {
                const short h = e/8, c = e%8;
                const int d = 8*DT*sg + 32*(t/4) + 8*(c/2) + 2*(t%4) + c%2;
                // sigmoid_mul's step on the value as it would have stored it
                const float y = sx[e]*sd[h];
                tmp[(uint64_t) (row0 + h)*D + d] = args.gated ? y*sigmoid(q[h*args.q_stride + D + d]) : y;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // fa_gqa's output layout, each column mapped back to its dim
    device float * dst1 = tmp + (uint64_t) ntg.z*args.n_head*D*NWG;
    if (lane == 0) {
#pragma clang loop unroll(full)
        for (short ir = 0; ir < RS; ++ir) {
            const short h = sg + NSG*ir;
            dst1[(uint64_t) (row0 + h)*(2*NWG) + 2*iwg + 0] = S[ir];
            dst1[(uint64_t) (row0 + h)*(2*NWG) + 2*iwg + 1] = M[ir];
        }
    }
#pragma clang loop unroll(full)
    for (short t = 0; t < DT; ++t) {
        simdgroup_store(o[t], sx, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (short e = lane; e < 64; e += 32) {
            const short h = e/8, c = e%8;
            const int d = 8*DT*sg + 32*(t/4) + 8*(c/2) + 2*(t%4) + c%2;
            tmp[((uint64_t) (row0 + h)*(D/4)*NWG + NWG*(d/4) + iwg)*4 + d%4] = sx[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

typedef decltype(fa_gqa_sparse_t<false, false>) fa_gqa_sparse_k;
template [[host_name("fa_gqa_sparse")]]      kernel fa_gqa_sparse_k fa_gqa_sparse_t<false, false>;
template [[host_name("fa_gqa_sparse_q8")]]   kernel fa_gqa_sparse_k fa_gqa_sparse_t<true, false>;
template [[host_name("fa_gqa_sparse_p")]]    kernel fa_gqa_sparse_k fa_gqa_sparse_t<false, true>;
template [[host_name("fa_gqa_sparse_p_q8")]] kernel fa_gqa_sparse_k fa_gqa_sparse_t<true, true>;
