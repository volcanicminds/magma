#include <metal_stdlib>
using namespace metal;

// The output head behind 1-bit codes of its rows (headscreen.h): the input is rotated and rounded
// as the rows were, every row's score is estimated from the codes, and only the rows an estimate
// cannot exclude are multiplied. The codes and their error follow RaBitQ (Gao and Long, "RaBitQ:
// Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest
// Neighbor Search", 2024); the kernels are this engine's. In each, t is the input, r the head's row.

constant int FC_headscreen_nt [[function_constant(FC_HEADSCREEN_NT)]];

#define HS_THREADS 256  // a threadgroup's, in 8 simdgroups of 32

// Threadgroup t: input t turned by three rounds of signs and a Hadamard transform, then rounded to
// MAGMA_HS_BITS signed bits as bit planes. The transform's 11 levels run as radix 8 three times,
// then radix 4.
kernel void headscreen_turn(
        constant magma_kargs_headscreen & args,
        device const float * q,
        device const float * signs,
        device const float * mean,
        device magma_hs_query * out,
        threadgroup float * x [[threadgroup(0)]],
        uint t [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    // A row a sum: thread 0 may still read one when a faster simdgroup writes the next, with no
    // barrier between the two.
    threadgroup float part[4][8];
    q += t*MAGMA_HS_DIM;
    float base = 0, nn = 0;
    for (int i = tid; i < MAGMA_HS_DIM; i += HS_THREADS) {
        base += q[i]*mean[i];
        nn += q[i]*q[i];
        x[i] = q[i];
    }
    base = simd_sum(base);
    nn = simd_sum(nn);
    if (lane == 0) {
        part[0][sg] = base;
        part[1][sg] = nn;
    }
    // Barriers only where a value changes thread: the load, the signs, the radix 4 step and the maximum all
    // give thread tid the values tid + HS_THREADS m.
    for (int round = 0; round < MAGMA_HS_ROUNDS; ++round) {
        for (int i = tid; i < MAGMA_HS_DIM; i += HS_THREADS) x[i] *= signs[round*MAGMA_HS_DIM + i];
        for (int s = 0; s < 9; s += 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int h = 1 << s, lo = tid & (h - 1), at = ((tid >> s) << (s + 3)) | lo;
            float v[8];
            for (int j = 0; j < 8; ++j) v[j] = x[at + j*h];
            for (int w = 1; w < 8; w *= 2)
                for (int j = 0; j < 8; ++j)
                    if (!(j & w)) {
                        const float a = v[j], b = v[j | w];
                        v[j] = a + b;
                        v[j | w] = a - b;
                    }
            for (int j = 0; j < 8; ++j) x[at + j*h] = v[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < 512; c += HS_THREADS) {
            const float v0 = x[c], v1 = x[c + 512], v2 = x[c + 1024], v3 = x[c + 1536];
            const float s0 = v0 + v1, s1 = v0 - v1, s2 = v2 + v3, s3 = v2 - v3;
            const float k = 0.022097086912079608f;  // 1/sqrt(MAGMA_HS_DIM)
            x[c] = (s0 + s2)*k;
            x[c + 512] = (s1 + s3)*k;
            x[c + 1024] = (s0 - s2)*k;
            x[c + 1536] = (s1 - s3)*k;
        }
    }
    float top = 0;
    for (int i = tid; i < MAGMA_HS_DIM; i += HS_THREADS) top = max(top, fabs(x[i]));
    top = simd_max(top);
    if (lane == 0) part[2][sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    base = 0;
    nn = 0;
    top = 0;
    for (int s = 0; s < 8; ++s) {
        base += part[0][s];
        nn += part[1][s];
        top = max(top, part[2][s]);
    }
    const float step = top/float((1 << (MAGMA_HS_BITS - 1)) - 1);
    // 64 words of 32 values: thread tid rounds the 8 values from tid*8, a quarter of a word, and a
    // word's four quarters are neighbours in a simdgroup.
    uint bits[MAGMA_HS_BITS] = {0};
    int sum = 0;
    for (int j = 0; j < 8; ++j) {
        const int v = step > 0 ? int(rint(x[tid*8 + j]/step)) : 0;
        sum += v;
        for (int b = 0; b < MAGMA_HS_BITS; ++b) bits[b] |= ((uint(v) >> b) & 1) << ((tid & 3)*8 + j);
    }
    sum = simd_sum(sum);
    for (int b = 0; b < MAGMA_HS_BITS; ++b) {
        const uint w = bits[b] | simd_shuffle_xor(bits[b], 1);
        const uint word = w | simd_shuffle_xor(w, 2);
        if ((tid & 3) == 0) out[t].planes[b][tid >> 2] = word;
    }
    if (lane == 0) part[3][sg] = float(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float all = 0;
    for (int s = 0; s < 8; ++s) all += part[3][s];
    out[t].step2 = 2*step;
    out[t].sum = all*step;
    out[t].base = base;
    // The error a row's err is multiplied by: the input's length, and the rounding's own error beside
    // it at the rows' usual cosine to their codes of 0.8 (1 - 0.8^2 = 0.36).
    out[t].add = nn > 0 ? args.eps*sqrt(nn)*sqrt(1 + (step*step/12)/(0.36f*nn/MAGMA_HS_DIM)) : 0;
}

// Thread r: row r's estimate for every input, into the logits' table. Threadgroup g: the row of the
// best estimate of its chunk of MAGMA_HS_CHUNK rows, for every input.
kernel void headscreen_scan(
        constant magma_kargs_headscreen & args,
        device const uint4 * codes,
        device const float * scale,
        constant magma_hs_query * qs,
        device float * logits,
        device int * chunk,
        uint r [[thread_position_in_grid]],
        uint g [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float keys[8][32];
    threadgroup int ids[8][32];
    const int words = MAGMA_HS_DIM/128;
    int4 acc[8];
    for (int t = 0; t < FC_headscreen_nt; ++t) acc[t] = 0;
    codes += r*words;
    for (int w = 0; w < words; ++w) {
        const uint4 c = codes[w];
        for (int t = 0; t < FC_headscreen_nt; ++t) {
            constant uint4 * p = (constant uint4 *) qs[t].planes[0] + w;
            for (int b = 0; b < MAGMA_HS_BITS - 1; ++b) acc[t] += int4(popcount(c & p[b*words]) << b);
            acc[t] -= int4(popcount(c & p[(MAGMA_HS_BITS - 1)*words]) << (MAGMA_HS_BITS - 1));
        }
    }
    for (int t = 0; t < FC_headscreen_nt; ++t) {
        const int s = acc[t].x + acc[t].y + acc[t].z + acc[t].w;
        const float e = (qs[t].step2*float(s) - qs[t].sum)*scale[r] + qs[t].base;
        logits[t*args.n_vocab + r] = e;
        const float top = simd_max(e);
        const int id = simd_min(e == top ? int(r) : INT_MAX);
        if (lane == 0) {
            keys[t][sg] = top;
            ids[t][sg] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (int t = 0; t < FC_headscreen_nt; ++t) {
        const float k = lane < nsg ? keys[t][lane] : -FLT_MAX;
        const int i = lane < nsg ? ids[t][lane] : INT_MAX;
        const float top = simd_max(k);
        const int id = simd_min(k == top ? i : INT_MAX);
        // Estimates that are not numbers have no best: the chunk's first row, since headscreen_seed
        // reads and writes at whatever row stands here.
        if (lane == 0) chunk[t*args.n_chunk + g] = id == INT_MAX ? int(g)*MAGMA_HS_CHUNK : id;
    }
}

// Row row's product with q over the lanes of a simdgroup, each getting the whole sum. To the bit
// kernel_mul_mv_q8_0_f32's with its N_SG_Q8_0 simdgroups, whose terms are summed in the same order:
// each of those simdgroups' blocks apart, then the four sums.
static inline float headscreen_row(device const char * head, device const float * q, int row, ushort lane) {
    const int blocks = MAGMA_HS_DIM/QK8_0;
    device const block_q8_0 * x = (device const block_q8_0 *) head + (ulong) row*blocks;
    const short ix = lane/4, il = lane%4;
    device const float * y = q + ix*QK8_0 + il*8;
    float sum[N_SG_Q8_0] = {0};
    for (int ib = ix; ib < blocks; ib += N_SG_Q8_0*8) {
        for (short g = 0; g < N_SG_Q8_0; ++g) {
            float yl[8];
            for (short i = 0; i < 8; ++i) yl[i] = y[i];
            device const block_q8_0 & block = x[ib + g*8];
            device const int8_t * v = block.qs + il*8;
            float s = 0;
            for (short i = 0; i < 8; ++i) s += v[i]*yl[i];
            sum[g] += s*block.d;
            y += 8*QK8_0;
        }
    }
    float part = 0;
    for (short g = 0; g < N_SG_Q8_0; ++g) {
        const float v = simd_sum(sum[g]);
        if (lane == g) part = v;
    }
    return simd_sum(part);
}

// A simdgroup a seed, the best estimate of per_seed chunks: its exact score, also over its estimate
// in the logits' table, so a seed at the floor or over it is always listed.
kernel void headscreen_seed(
        constant magma_kargs_headscreen & args,
        device const char * head,
        device const float * q,
        device const int * chunk,
        device float * logits,
        device float * seed,
        uint g [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int i = int(g)*8 + sg;
    if (i >= args.nt*args.n_seed) return;
    const int t = i/args.n_seed, c0 = (i%args.n_seed)*args.per_seed;
    logits += t*args.n_vocab;
    int row = chunk[t*args.n_chunk + c0];
    for (int c = c0 + 1; c < min(c0 + args.per_seed, args.n_chunk); ++c) {
        const int r = chunk[t*args.n_chunk + c];
        if (logits[r] > logits[row]) row = r;
    }
    const float v = headscreen_row(head, q + t*MAGMA_HS_DIM, row, lane);
    if (lane == 0) {
        seed[i] = v;
        logits[row] = v;
    }
}

// Threadgroup t: the kth best of input t's seeds, the floor; a row under it is not among the kth
// best of all. Also starts the list.
kernel void headscreen_floor(
        constant magma_kargs_headscreen & args,
        device const float * seed,
        device float * bound,
        device atomic_int * count,
        uint t [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]]) {
    if (t == 0 && tid == 0) atomic_store_explicit(count, 0, memory_order_relaxed);
    if (tid >= args.n_seed) return;
    seed += t*args.n_seed;
    const float v = seed[tid];
    int rank = 0;
    for (int i = 0; i < args.n_seed; ++i) rank += seed[i] > v || (seed[i] == v && i < tid);
    if (rank == args.kth - 1) bound[t] = v;
}

// Thread (r, t): row r joins the list when its estimate and error reach input t's floor. The count
// goes on past the list's room, which tells the host the list is not whole.
kernel void headscreen_select(
        constant magma_kargs_headscreen & args,
        device const float * logits,
        device const float * err,
        constant magma_hs_query * qs,
        device const float * bound,
        device atomic_int * count,
        device int2 * list,
        uint2 p [[thread_position_in_grid]]) {
    const bool in = logits[p.y*args.n_vocab + p.x] + qs[p.y].add*err[p.x] >= bound[p.y];
    const int n = simd_sum(int(in));
    if (n == 0) return;
    const int before = simd_prefix_exclusive_sum(int(in));
    int at = 0;
    if (simd_is_first()) at = atomic_fetch_add_explicit(count, n, memory_order_relaxed);
    at = simd_broadcast_first(at) + before;
    if (in && at < args.cap) list[at] = int2(p.y, p.x);
}

// The listed rows shared out among the launch's simdgroups: each row's exact score over its estimate
// in the logits' table.
kernel void headscreen_exact(
        constant magma_kargs_headscreen & args,
        device const char * head,
        device const float * q,
        device const int * count,
        device const int2 * list,
        device float * logits,
        uint g [[threadgroup_position_in_grid]],
        uint ng [[threadgroups_per_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = min(count[0], args.cap);
    for (int i = int(g)*8 + sg; i < n; i += int(ng)*8) {
        const int2 e = list[i];
        const float v = headscreen_row(head, q + e.x*MAGMA_HS_DIM, e.y, lane);
        if (lane == 0) logits[e.x*args.n_vocab + e.y] = v;
    }
}

// Threadgroup t: the best listed row of input t, the lowest on ties, as the engine's argmax.
kernel void headscreen_best(
        constant magma_kargs_headscreen & args,
        device const int * count,
        device const int2 * list,
        device const float * logits,
        device int * best,
        uint t [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float keys[8];
    threadgroup int ids[8];
    logits += t*args.n_vocab;
    float k = -FLT_MAX;
    int id = INT_MAX;
    const int n = min(count[0], args.cap);
    for (int i = tid; i < n; i += HS_THREADS) {
        const int2 e = list[i];
        if (e.x != int(t)) continue;
        const float v = logits[e.y];
        if (v > k || (v == k && e.y < id)) {
            k = v;
            id = e.y;
        }
    }
    const float top = simd_max(k);
    id = simd_min(k == top ? id : INT_MAX);
    if (lane == 0) {
        keys[sg] = top;
        ids[sg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    for (int s = 1; s < 8; ++s)
        if (keys[s] > keys[0] || (keys[s] == keys[0] && ids[s] < ids[0])) {
            keys[0] = keys[s];
            ids[0] = ids[s];
        }
    best[t*args.best_stride] = ids[0];
}
