#include <metal_stdlib>
using namespace metal;

// The small kernels of one token, or of each token of a batched prompt, this engine's own (the
// norms, convolution, rotary, router and combine take the batch's rows): llama.cpp spreads them over several graph
// nodes (rms_norm and mul; soft_max, argsort, get_rows, sum_rows, clamp and div for the router;
// rms_norm and scale for the L2 norm; concat, ssm_conv and silu for the convolution; rms_norm, mul
// and rope_multi for the attention heads; sigmoid and mul for its gate; set_rows for the f16 cache).
// Infinities are avoided on purpose: the library is built with fast math, which assumes none.

// Sum of a[i]*b[i] over the n values of a row, returned to every thread of the threadgroup.
// Threadgroups are a multiple of 32 threads; partial holds 32 floats.
static inline float row_dot(device const float * a, device const float * b, int n, threadgroup float * partial,
                            ushort tid, ushort ntg, ushort lane, ushort sg) {
    float ss = 0.0f;
    for (int i = tid; i < n; i += ntg) ss += a[i]*b[i];
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < ntg/32 ? partial[lane] : 0.0f);
}

// Where row r of a norm kernel starts (magma_kargs_norm): groups of contiguous rows, group_stride
// floats apart.
static inline uint64_t norm_row(constant magma_kargs_norm & args, uint r) {
    return (uint64_t) (r/args.group)*args.group_stride + (uint64_t) (r%args.group)*args.n;
}

// Rows of args.n values: y = x / sqrt(mean(x^2) + eps) * w, row r taking w's row r % w_rows. Grid
// (split, rows): every threadgroup of a row sums the whole row the same way, so all get the same
// scale, and writes its own slice of ceil(n / split) values; y must not overlap x when split > 1
// (the host checks). Threadgroups are a multiple of 32 threads; threadgroup memory holds 32 floats.
kernel void rms_norm_mul(
        constant magma_kargs_norm & args,
        device const float * x,
        device const float * w,
        device       float * y,
        threadgroup  float * partial [[threadgroup(0)]],
        uint2   tg   [[threadgroup_position_in_grid]],
        uint2   ngr  [[threadgroups_per_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort2 ntg2 [[threads_per_threadgroup]],
        ushort  lane [[thread_index_in_simdgroup]],
        ushort  sg   [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x, ntg = ntg2.x;
    const uint row = tg.y;
    x += norm_row(args, row);
    y += norm_row(args, row);
    w += (uint64_t) (row % args.w_rows)*args.n;
    const float scale = 1.0f/sqrt(row_dot(x, x, args.n, partial, tid, ntg, lane, sg)/args.n + args.eps);
    const int slice = (args.n + (int) ngr.x - 1)/(int) ngr.x, lo = (int) tg.x*slice, hi = min(lo + slice, args.n);
    for (int i = lo + tid; i < hi; i += ntg) y[i] = x[i]*scale*w[i];
}

// One threadgroup per row of args.n values: y = x / sqrt(sum(x^2) + eps), the L2 norm llama.cpp's
// build_gdn_l2_norm builds from rms_norm. Grid (1, rows); y may be x.
kernel void l2_norm(
        constant magma_kargs_norm & args,
        device const float * x,
        device       float * y,
        threadgroup  float * partial [[threadgroup(0)]],
        uint2   tg   [[threadgroup_position_in_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort2 ntg2 [[threads_per_threadgroup]],
        ushort  lane [[thread_index_in_simdgroup]],
        ushort  sg   [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x, ntg = ntg2.x;
    const uint row = tg.y;
    x += norm_row(args, row);
    y += norm_row(args, row);
    const float scale = 1.0f/sqrt(row_dot(x, x, args.n, partial, tid, ntg, lane, sg) + args.eps);
    for (int i = tid; i < args.n; i += ntg) y[i] = x[i]*scale;
}

// Causal convolution of n_tok tokens in order, one thread per channel c: for token t, y[t][c] =
// silu of the window (the d_conv - 1 previous inputs held in state, then x[t][c]) times the
// channel's weights w[c][0..d_conv), as llama.cpp's ssm_conv and silu. Then the state, [d_conv -
// 1][n_ch] oldest first, drops its oldest input and keeps x[t][c]. x and y hold n_ch values per
// token. The host bounds d_conv >= 2.
// state holds n_snap windows of d_conv - 1 inputs: the first is the live one, written after the
// last token (taped, after the tape's n_pend rows: magma_kargs_conv), and window s gets the live
// window as it was s tokens before the last. The window
// and the weights stay in registers (through device memory each token's state
// reads waited on its writes): the loops run to MAGMA_CONV_MAX_DC, unrolled, each step guarded by
// d_conv, so no register array takes a runtime index. Each thread reads its own channel of
// state_in and of the tape before it writes any window or tape row, so state_in may be any window
// of state. The fold's rows enter the window as a token's input does, without an output.
// FC_deltanet_tape false (the host's pick for n_pend 0, untaped) compiles the fold and the tape
// out: their code alone cost the one-token decode 0.15 ms a token (5.114r, kerneltime).
constant bool FC_deltanet_tape [[function_constant(FC_DELTANET_TAPE)]];

kernel void deltanet_conv(
        constant magma_kargs_conv & args,
        device const float * x,
        device const float * w,
        device       float * state,
        device       float * y,
        device const float * state_in,
        device       float * tape,
        uint c [[thread_position_in_grid]]) {
    if (c >= (uint) args.n_ch) return;
    constexpr short MW = MAGMA_CONV_MAX_DC - 1;
    const int dc = args.d_conv;
    const int n_pend = FC_deltanet_tape ? args.n_pend : 0;
    const bool taped = FC_deltanet_tape && args.taped;
    const uint64_t window = (uint64_t) (dc - 1)*args.n_ch;
    device const float * wc = w + (uint64_t) c*dc;
    float s[MW + 1], wk[MW];  // s's spare last entry keeps the shift's s[k + 1] inside the array
    FOR_UNROLL (short k = 0; k <= MW; k++) s[k] = 0.0f;
    FOR_UNROLL (short k = 0; k < MW; k++) {
        wk[k] = 0.0f;
        if (k + 1 < dc) {
            s[k]  = state_in[(uint64_t) k*args.n_ch + c];
            wk[k] = wc[k];
        }
    }
    for (int t = 0; t < n_pend; ++t) {
        const float xc = tape[(uint64_t) t*args.n_ch + c];
        FOR_UNROLL (short k = 0; k < MW; k++) {
            if (k + 2 < dc) s[k] = s[k + 1];
            else if (k + 2 == dc) s[k] = xc;
        }
    }
    if (taped) {
        FOR_UNROLL (short k = 0; k < MW; k++) {
            if (k + 1 < dc) state[(uint64_t) k*args.n_ch + c] = s[k];
        }
    }
    const float wl = wc[dc - 1];
    for (int t = 0; t < args.n_tok; ++t) {
        const uint64_t at = (uint64_t) t*args.n_ch + c;
        const float xc = x[at];
        // One fma chain in the window's order, the padding's fma(0, 0, acc) leaving acc as it is:
        // another order, or a multiply and an add apart, changes the last bits and the gates with them.
        float acc = 0.0f;
        FOR_UNROLL (short k = 0; k < MW; k++) acc = fma(s[k], wk[k], acc);
        acc = fma(xc, wl, acc);
        FOR_UNROLL (short k = 0; k < MW; k++) {
            if (k + 2 < dc) s[k] = s[k + 1];
            else if (k + 2 == dc) s[k] = xc;
        }
        y[at] = acc/(1.0f + exp(-acc));
        if (taped) tape[at] = xc;
        const int snap = args.n_tok - 1 - t;
        if (snap > 0 && snap < args.n_snap) {
            FOR_UNROLL (short k = 0; k < MW; k++) {
                if (k + 1 < dc) state[snap*window + (uint64_t) k*args.n_ch + c] = s[k];
            }
        }
    }
    if (!taped) {
        FOR_UNROLL (short k = 0; k < MW; k++) {
            if (k + 1 < dc) state[(uint64_t) k*args.n_ch + c] = s[k];
        }
    }
}

// The DeltaNet's convolution and the L2 norm of its query and key heads in one launch,
// parallel over the tokens: threadgroup (h, r) takes head h's args.head channels, one a
// thread, over tokens r * MAGMA_CONV_L2_RUN onward, its window in registers. Each value takes
// deltanet_conv's fma chain and silu; on the first args.n_norm heads l2_norm's steps follow (a
// simd_sum over each run of 32 values, one over the runs' sums, zeros past them, as row_dot at 256
// threads), so y is bit for bit deltanet_conv's then l2_norm's. Only run 0 reads state_in (the
// window before the batch, MAGMA_CONV_L2_RUN >= d_conv - 1) and it alone writes the live window
// after, each thread its own channel, read before written: state_in may be state, y not x.
kernel void conv_l2(
        constant magma_kargs_conv_l2 & args,
        device const float * x,
        device const float * w,
        device       float * state,
        device       float * y,
        device const float * state_in,
        threadgroup  float * partial [[threadgroup(0)]],
        uint2   tg   [[threadgroup_position_in_grid]],
        ushort  tid  [[thread_index_in_threadgroup]],
        ushort  lane [[thread_index_in_simdgroup]],
        ushort  sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr short MW = MAGMA_CONV_MAX_DC - 1;
    const int dc = args.d_conv, t0 = (int) tg.y*MAGMA_CONV_L2_RUN, t1 = min(t0 + MAGMA_CONV_L2_RUN, args.n_tok);
    const uint c = tg.x*args.head + tid;
    const bool norm = (int) tg.x < args.n_norm;  // the whole threadgroup's: its barriers stay uniform
    device const float * wc = w + (uint64_t) c*dc;
    float s[MW + 1], wk[MW];  // as deltanet_conv's
    FOR_UNROLL (short k = 0; k <= MW; k++) s[k] = 0.0f;
    FOR_UNROLL (short k = 0; k < MW; k++) {
        wk[k] = 0.0f;
        if (k + 1 < dc) {
            const int p = t0 - (dc - 1) + k;  // the input's position, negative in the window before the batch
            s[k]  = p >= 0 ? x[(uint64_t) p*args.n_ch + c] : state_in[(uint64_t) (p + dc - 1)*args.n_ch + c];
            wk[k] = wc[k];
        }
    }
    const float wl = wc[dc - 1];
    for (int t = t0; t < t1; ++t) {
        const uint64_t at = (uint64_t) t*args.n_ch + c;
        const float xc = x[at];
        float acc = 0.0f;
        FOR_UNROLL (short k = 0; k < MW; k++) acc = fma(s[k], wk[k], acc);
        acc = fma(xc, wl, acc);
        FOR_UNROLL (short k = 0; k < MW; k++) {
            if (k + 2 < dc) s[k] = s[k + 1];
            else if (k + 2 == dc) s[k] = xc;
        }
        const float v = acc/(1.0f + exp(-acc));
        if (norm) {
            const float run = simd_sum(0.0f + v*v);
            if (lane == 0) partial[sg] = run;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float scale = 1.0f/sqrt(simd_sum(lane < args.head/32 ? partial[lane] : 0.0f) + args.eps);
            threadgroup_barrier(mem_flags::mem_threadgroup);  // the next token's sums overwrite partial
            y[at] = v*scale;
        } else {
            y[at] = v;
        }
    }
    if (tg.y != 0) return;
    // The live window: the batch's last d_conv - 1 inputs, oldest first; a read of state_in at
    // index n_tok + k comes before the write of index k, so in place the reads find the old window.
    FOR_UNROLL (short k = 0; k < MW; k++) {
        if (k + 1 < dc) {
            const int p = args.n_tok - (dc - 1) + k;
            const float in = p >= 0 ? x[(uint64_t) p*args.n_ch + c] : state_in[(uint64_t) (p + dc - 1)*args.n_ch + c];
            state[(uint64_t) k*args.n_ch + c] = in;
        }
    }
}

// The prompt's gated delta rule, kernel_gated_delta_net_impl<4, 4> with raw gates, one decay per
// head and one state kept, over heads of 128: a threadgroup takes 32 state rows of value head tg.y,
// four lanes a row and 32 of its values a lane in registers, as there. Each block of
// MAGMA_GDN_SCAN_BLOCK tokens is staged in threadgroup memory (the key head's keys and queries, the
// threadgroup's 32 values, the gates computed once a token) while the next block's loads are in
// flight in registers, so no token's steps wait on a device read. A lane's 32 keys or queries sit
// PAD floats after the lane before, so the four lanes' reads fall in different banks. Each value
// takes the impl's arithmetic in its source order, but the GPU compiler orders the fast-math sums
// of the two kernels differently: y and the state agree with the impl's to rounding, not bit for
// bit. Each thread reads its rows of state_in before writing them to state: state_in may be state.
kernel void gdn_scan(
        constant magma_kargs_gdn_scan & args,
        device const float * q,
        device const float * k,
        device const float * v,
        device const float * alpha,
        device const float * beta,
        device const float * dt_bias,
        device const float * a,
        device const float * state_in,
        device       float * state,
        device       float * y,
        threadgroup  float * shm [[threadgroup(0)]],
        uint2   tg  [[threadgroup_position_in_grid]],
        ushort  tid [[thread_index_in_threadgroup]],
        ushort  tx  [[thread_index_in_simdgroup]],
        ushort  sg  [[simdgroup_index_in_threadgroup]]) {
    constexpr short HD = 128, LANES = 4, SEG = HD/LANES, PAD = SEG + 4, BLK = MAGMA_GDN_SCAN_BLOCK;
    constexpr short KQ = LANES*PAD;      // a token's keys, or queries, padded
    constexpr short NKQ = BLK*64/128;    // float4s of keys and queries a thread loads a block
    static_assert(BLK % 2 == 0 && BLK <= 16, "a block's values and gates take the 128 threads once");
    threadgroup float * ks = shm;        // [BLK][KQ]
    threadgroup float * qs = ks + BLK*KQ;
    threadgroup float * vs = qs + BLK*KQ;  // [BLK][32]
    threadgroup float * gs = vs + BLK*32;  // [BLK], exp of the decay
    threadgroup float * bs = gs + BLK;     // [BLK], sigmoid(beta)
    const uint h = tg.y, kh = h % (uint) args.nk;
    const short lane = tx % LANES, r = sg*(32/LANES) + tx/LANES;  // r: the row among the threadgroup's 32
    const uint row = tg.x*32 + r;
    const uint64_t ts = (uint64_t) args.tok_stride, vstride = (uint64_t) args.nv*HD;
    // The impl's scale from its function constant, S_v = 128: a literal folds to another rounding.
    const float scale = 1.0f / sqrt((float) FC_gated_delta_net_ne20);
    const float rg_bias = dt_bias[h], rg_a = a[h];

    float ls[SEG];
    device const float * s_in = state_in + ((uint64_t) h*HD + row)*HD + lane*SEG;
    FOR_UNROLL (short j = 0; j < SEG; j++) ls[j] = s_in[j];

    // A block's loads: thread tid takes float4s tid + 128*i of the keys and queries (64 a token,
    // its 32 keys first); tid < 8*BLK a float4 of the values (8 a token); tid < BLK token tid's
    // raw alpha, the BLK after a raw beta.
    float4 rkq[NKQ];
    float4 rv = 0.0f;
    float rg = 0.0f;
    auto fetch = [&](int t0) {
        FOR_UNROLL (short i = 0; i < NKQ; i++) {
            const short f = tid + 128*i, t = f/64, w = f%64;
            rkq[i] = 0.0f;
            if (t0 + t < args.n_tok) {
                device const float * base = (w < 32 ? k : q) + (uint64_t) (t0 + t)*ts + kh*HD;
                rkq[i] = ((device const float4 *) base)[w%32];
            }
        }
        if (tid < 8*BLK) {
            const short t = tid/8;
            if (t0 + t < args.n_tok) rv = ((device const float4 *) (v + (uint64_t) (t0 + t)*ts + h*HD + tg.x*32))[tid%8];
        }
        if (tid < 2*BLK) {
            const short t = tid % BLK;
            if (t0 + t < args.n_tok) rg = (tid < BLK ? alpha : beta)[(uint64_t) (t0 + t)*args.nv + h];
        }
    };
    auto stage = [&]() {
        FOR_UNROLL (short i = 0; i < NKQ; i++) {
            const short f = tid + 128*i, t = f/64, c = f%32;  // c: the float4 among the head's 32
            threadgroup float * at = (f%64 < 32 ? ks : qs) + t*KQ + (c/(SEG/4))*PAD + (c%(SEG/4))*4;
            *((threadgroup float4 *) at) = rkq[i];
        }
        if (tid < 8*BLK) ((threadgroup float4 *) (vs + (tid/8)*32))[tid%8] = rv;
        if (tid < BLK) {
            const float x = rg + rg_bias;  // the impl's raw gates
            gs[tid] = exp(rg_a * ((x > 20.0f) ? x : log(1.0f + exp(x))));
        } else if (tid < 2*BLK) {
            bs[tid - BLK] = 1.0f / (1.0f + exp(-rg));
        }
    };

    device float * yo = y + (uint64_t) h*HD + row;
    fetch(0);
    for (int t0 = 0; t0 < args.n_tok; t0 += BLK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the block before is read
        stage();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t0 + BLK < args.n_tok) fetch(t0 + BLK);  // in flight during this block's steps
        const short nt = min((int) BLK, args.n_tok - t0);
        for (short t = 0; t < nt; t++) {
            threadgroup const float * kt = ks + t*KQ + lane*PAD;
            threadgroup const float * qt = qs + t*KQ + lane*PAD;
            const float g_exp = gs[t];
            float s_k = 0.0f;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                ls[j] *= g_exp;
                s_k += ls[j]*kt[j];
            }
            for (short o = 1; o < LANES; o <<= 1) s_k += simd_shuffle_xor(s_k, o);
            const float d = (vs[t*32 + r] - s_k)*bs[t];
            float yt = 0.0f;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                ls[j] += kt[j]*d;
                yt += ls[j]*qt[j];
            }
            for (short o = 1; o < LANES; o <<= 1) yt += simd_shuffle_xor(yt, o);
            if (lane == 0) yo[(uint64_t) (t0 + t)*vstride] = yt*scale;
        }
    }
    device float * s_out = state + ((uint64_t) h*HD + row)*HD + lane*SEG;
    FOR_UNROLL (short j = 0; j < SEG; j++) s_out[j] = ls[j];
}

// One threadgroup per head, as rms_norm_mul, then rotary on the first n_rot values at the head's
// position, pos + row / n_head, pairs (i, i + n_rot/2) as ref.c's rope; precise functions, since
// the angle reaches the context length in radians. y may be x: after the reduction each value is
// read and written by one thread only.
template <typename T>
kernel void head_norm_rope(
        constant magma_kargs_head_rope & args,
        device const float * x,
        device const float * w,
        device       T     * y,
        threadgroup  float * partial [[threadgroup(0)]],
        uint   row  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    x += (uint64_t) row*args.x_stride;
    y += (uint64_t) row*args.y_stride;
    const float scale = 1.0f/sqrt(row_dot(x, x, args.n, partial, tid, ntg, lane, sg)/args.n + args.eps);
    const int half_rot = args.n_rot/2;
    const float pos = (float) (args.pos + (int) (row/args.n_head)*args.pos_step);
    for (int i = tid; i < args.n; i += ntg) {
        if (i < half_rot) {
            const float theta = pos*precise::pow(args.base, -2.0f*i/args.n_rot);
            const float c = precise::cos(theta), s = precise::sin(theta);
            const float x0 = x[i]*scale*w[i], x1 = x[i + half_rot]*scale*w[i + half_rot];
            y[i]            = (T) (x0*c - x1*s);
            y[i + half_rot] = (T) (x0*s + x1*c);
        } else if (i >= args.n_rot) {
            y[i] = (T) (x[i]*scale*w[i]);
        }
    }
}

template [[host_name("head_norm_rope_f32")]] kernel void head_norm_rope<float>(
        constant magma_kargs_head_rope &, device const float *, device const float *, device float *,
        threadgroup float *, uint, ushort, ushort, ushort, ushort);
template [[host_name("head_norm_rope_f16")]] kernel void head_norm_rope<half>(
        constant magma_kargs_head_rope &, device const float *, device const float *, device half *,
        threadgroup float *, uint, ushort, ushort, ushort, ushort);

// y[h][i] = x[h][i] * sigmoid(g[h][i]), one value per thread.
kernel void sigmoid_mul(
        constant magma_kargs_gate & args,
        device const float * x,
        device const float * g,
        device       float * y,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint) (args.n*args.n_head)) return;
    y[i] = x[i]*sigmoid(g[(uint64_t) (i/args.n)*args.g_stride + i%args.n]);
}

// kernel_flash_attn_ext_vec_reduce (ggml_fa.metal, its body unchanged) with sigmoid_mul in its
// epilogue: row rid's values times sigmoid of the gate's row rid, the
// same steps as the two launches.
kernel void flash_attn_ext_vec_reduce_gate(
        constant magma_kargs_fa_reduce_gate & args,
        device  const char * htmp,
        device        char * dst,
        device const float * gate,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;
    device const float  * g     = gate + rid*args.g_stride;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            const float4 x = v*S;
            dst4[i] = float4(x[0]*sigmoid(g[4*i + 0]), x[1]*sigmoid(g[4*i + 1]), x[2]*sigmoid(g[4*i + 2]),
                             x[3]*sigmoid(g[4*i + 3]));
        }
    }

#undef NWG
#undef DV
}

// y = (half) x, one value per thread.
kernel void to_f16(
        constant magma_kargs_count & args,
        device const float * x,
        device       half  * y,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint) args.n) return;
    y[i] = (half) x[i];
}

// The 8-bit KV cache's cells, one block_q8_0 (ggml.metal: an f16 step, 32 int8) per thread from 32
// floats: the step d = max|x| / 127 as a half, each value round(x / d) within -127 to 127 (the
// half's rounding may put the largest past 127), all 0 when d rounds to 0; d stays finite, at most
// the largest half. Blocks 0 to n - 1 from k into kq, the next n from v into vq, so one launch
// stores a token's keys and values. With V4 (a quality screen, no memory saved) the values take q4_0's 16 levels
// instead: max, the value of largest magnitude, gives the step d = max / -8 as a half, and each
// value n = min(15, (int) (x / d + 8.5)) as ggml's quantize_row_q4_0_ref takes it, stored as the
// byte n - 8, so the cell decodes to d (n - 8) as a q4_0 block's does.
template <bool V4>
kernel void kv_to_q8_0_t(
        constant magma_kargs_count & args,
        device const float      * k,
        device const float      * v,
        device       block_q8_0 * kq,
        device       block_q8_0 * vq,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint) (2*args.n)) return;
    const bool val = i >= (uint) args.n;
    const uint b = val ? i - (uint) args.n : i;
    device const float * x = (val ? v : k) + (uint64_t) b*QK8_0;
    device block_q8_0  * y = (val ? vq : kq) + b;
    if (V4 && val) {
        float mx = 0.0f;
        for (int j = 0; j < QK8_0; j++) mx = fabs(x[j]) > fabs(mx) ? x[j] : mx;
        const half d = (half) clamp(mx/-8.0f, -65504.0f, 65504.0f);
        const float id = d != 0.0h ? 1.0f/(float) d : 0.0f;
        y->d = d;
        for (int j = 0; j < QK8_0; j++) y->qs[j] = (int8_t) (clamp((int) fma(x[j], id, 8.5f), 0, 15) - 8);  // one rounding, as kcheck's
        return;
    }
    float amax = 0.0f;
    for (int j = 0; j < QK8_0; j++) amax = max(amax, fabs(x[j]));
    const half d = (half) min(amax/127.0f, 65504.0f);
    const float id = d > 0.0h ? 1.0f/(float) d : 0.0f;
    y->d = d;
    for (int j = 0; j < QK8_0; j++) y->qs[j] = (int8_t) clamp(round(x[j]*id), -127.0f, 127.0f);
}

typedef decltype(kv_to_q8_0_t<false>) kv_to_q8_0_k;
template [[host_name("kv_to_q8_0")]]    kernel kv_to_q8_0_k kv_to_q8_0_t<false>;
template [[host_name("kv_to_q8_0_v4")]] kernel kv_to_q8_0_k kv_to_q8_0_t<true>;

// y = silu(g) * u, one value per thread.
kernel void swiglu(
        constant magma_kargs_swiglu & args,
        device const float * g,
        device const float * u,
        device       float * y,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint) args.n) return;
    const float x = g[i];
    y[i] = x/(1.0f + exp(-x))*u[i];
}

// The DeltaNet's RMSNorm and output gate in one launch: rows of args.n values,
// at most MAGMA_NORM_GATE_MAX, one simdgroup a row, y = x / sqrt(mean(x^2) + eps) * w times
// sigmoid(g) (SILU false, sigmoid_mul's) or silu(g) (SILU true, swiglu's), g laid out as x. The
// row's sum takes rms_norm_mul's steps at 256 threads (one value a thread, a simd_sum over each run
// of 32 values, then one over the runs' sums with zeros past them), and every value the two
// launches' operations in their order, so y is bit for bit rms_norm_mul's then the gate's. Fast math
// reorders x * scale * w * gate within one thread (1 ulp apart, the selftest caught it), so, as in
// deltanet_tail, each product crosses to another thread: lane l computes element (32 j + l) ^ 1's
// x * scale times w on its neighbour's x * scale, and the neighbour's result comes back for the
// gate. y may be x or g: a lane reads its values before writing them.
template <bool SILU>
kernel void rms_norm_gate_t(
        constant magma_kargs_norm_gate & args,
        device const float * x,
        device const float * w,
        device const float * g,
        device       float * y,
        uint   tg   [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    const uint row = tg*nsg + sg;
    if (row >= (uint) args.rows) return;  // a whole simdgroup leaves: its simd_sums are its own
    const uint64_t at = (uint64_t) row*args.n;
    x += at;
    g += at;
    y += at;
    constexpr int RUNS = MAGMA_NORM_GATE_MAX/32;
    float v[RUNS], mine = 0.0f;
    for (int j = 0; j < RUNS; j++) {
        const int i = 32*j + lane;
        v[j] = i < args.n ? x[i] : 0.0f;
        const float run = simd_sum(0.0f + v[j]*v[j]);
        if (lane == j) mine = run;
    }
    const float scale = 1.0f/sqrt(simd_sum(mine)/args.n + args.eps);
    for (int j = 0; j < RUNS; j++) {
        if (32*j >= args.n) break;  // the same for the whole simdgroup: its shuffles stay whole
        const int i = 32*j + lane, o = i ^ 1;
        const float xs = simd_shuffle_xor(v[j]*scale, 1);
        const float normed = simd_shuffle_xor(o < args.n ? xs*w[o] : 0.0f, 1);
        if (i < args.n) {
            const float gx = g[i];
            y[i] = SILU ? gx/(1.0f + exp(-gx))*normed : normed*sigmoid(gx);
        }
    }
}

typedef decltype(rms_norm_gate_t<false>) rms_norm_gate_k;
template [[host_name("rms_norm_sigmoid")]] kernel rms_norm_gate_k rms_norm_gate_t<false>;
template [[host_name("rms_norm_silu")]] kernel rms_norm_gate_k rms_norm_gate_t<true>;

// The gated delta net after its convolution in one launch: for each of n_tok
// tokens in order, the L2 norm of the query and key heads, the delta rule, the RMSNorm of the
// value head's output times w, and its gate; bit for bit what l2_norm, kernel_gated_delta_net_f32_4
// (8 lanes a row, function constant S_v), rms_norm_mul and sigmoid_mul or swiglu give in four
// launches, every sum and product in their order. One threadgroup of 16 simdgroups per value head
// h, its key head h % nk as upstream's; state rows sg * 4 + lane / 8 and 64 more with 8 lanes each,
// as the 8-lane delta rule. The norms' sums are row_dot's over 256 threads for a row of 128:
// simdgroup s sums values 32s to 32s + 31, then one simd_sum over the four partial sums with zeros
// after them. Fast math lets the compiler reorder o * scale * w * gate within one thread (it did,
// 1 ulp apart on a third of the values), so o * scale and its product with w each pass through
// threadgroup memory to another thread, which keeps the separate launches' order. state_in may be
// state: each thread reads its part of a row before writing it. One state is kept, and a
// verification's rows wait on the tape to be folded in by the next launch (magma_kargs_dn_tail).
// The host checks hd = 128; threadgroup memory holds 400 floats.
kernel void deltanet_tail(
        constant magma_kargs_dn_tail & args,
        device const float * conv,
        device const float * alpha,
        device const float * beta,
        device const float * dt_bias,
        device const float * a,
        device const float * state_in,
        device       float * state,
        device const float * w,
        device const float * z,
        device       float * y,
        device       float * tape,
        threadgroup  float * sh [[threadgroup(0)]],
        uint   h    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr short LANES = 8, SEG = 128/LANES;
    threadgroup float * qn = sh, * kn = sh + 128, * o = sh + 256, * part = sh + 384;
    const int hd = args.hd, kd = args.nk*hd, kh = (int) h % args.nk, vd = args.nv*hd;
    const short r = sg*(32/LANES) + lane/LANES, l = lane % LANES;
    const float scale = 1.0f / sqrt((float)FC_gated_delta_net_ne20);
    const float rg_bias = dt_bias[h], rg_a = a[h];
    const uint row_at = (h*128 + r)*128 + l*SEG;
    const int n_pend = FC_deltanet_tape ? args.n_pend : 0;  // as deltanet_conv's
    const bool taped = FC_deltanet_tape && args.taped;
    float ls[2][SEG];
    FOR_UNROLL (short p = 0; p < 2; p++) {
        FOR_UNROLL (short j = 0; j < SEG; j++) {
            ls[p][j] = state_in[row_at + p*64*128 + j];
        }
    }
    // The tape's n_pend rows: the delta rule alone, on the inputs the step that wrote them read, so
    // the state comes out bit for bit as after that token. The tape keeps sigmoid(beta)'s
    // denominator and both loops multiply by its reciprocal: a 1 / den of one use is what fast math
    // folds into a division, as in the impl, and a stored sigmoid (a second use) kept it a reciprocal
    // and moved the last bits of 5% of the state. Each thread reads its part of the tape rows
    // before the first token's row overwrites them: a device barrier after the folds.
    for (int u = 0; u < n_pend; u++) {
        device const float * row = tape + (uint64_t) u*MAGMA_DN_TAPE_ROW(args.nv, hd);
        if (tid >= 128 && tid < 256) kn[tid - 128] = row[h*128 + tid - 128];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_exp = row[2*vd + h];
        const float bt = 1.0f / row[2*vd + args.nv + h];
        FOR_UNROLL (short p = 0; p < 2; p++) {
            float s_k = 0.0f;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = l*SEG + j;
                ls[p][j] *= g_exp;
                s_k += ls[p][j]*kn[is];
            }
            for (short offset = 1; offset < LANES; offset <<= 1) {
                s_k += simd_shuffle_xor(s_k, offset);
            }
            const float d = (row[vd + (int) h*hd + r + p*64] - s_k)*bt;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = l*SEG + j;
                ls[p][j] += kn[is]*d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Taped, the state after the fold; a launch of no tokens (a fold alone) stores it here too.
    if (taped || args.n_tok == 0) {
        FOR_UNROLL (short p = 0; p < 2; p++) {
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                state[row_at + p*64*128 + j] = ls[p][j];
            }
        }
    }
    if (n_pend) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (int t = 0; t < args.n_tok; t++) {
        device float * row = tape + (uint64_t) t*MAGMA_DN_TAPE_ROW(args.nv, hd);
        device const float * x = conv + (uint64_t) t*args.tok_stride;
        // The L2 norms: simdgroups 0 to 3 the query head, 4 to 7 the key head.
        if (sg < 8) {
            const float v = x[(sg < 4 ? 0 : kd) + kh*hd + (sg & 3)*32 + lane];
            float ss = 0.0f;
            ss += v*v;
            ss = simd_sum(ss);
            if (lane == 0) part[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            const bool key = tid >= 128;
            const float sc = 1.0f/sqrt(simd_sum(lane < 4 ? part[(key ? 4 : 0) + lane] : 0.0f) + args.eps);
            const int i = tid & 127;
            if (key) {
                const float kv = x[kd + kh*hd + i]*sc;
                kn[i] = kv;
                if (taped) row[h*128 + i] = kv;
            } else {
                qn[i] = x[kh*hd + i]*sc;
            }
        } else if (taped && tid < 384) {
            row[vd + h*128 + tid - 256] = x[2*kd + h*128 + tid - 256];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The delta rule, as kernel_gated_delta_net_impl with raw gates and one decay per head.
        float g0 = alpha[t*args.nv + h];
        const float gx = g0 + rg_bias;
        g0 = rg_a * ((gx > 20.0f) ? gx : log(1.0f + exp(gx)));
        const float g_exp = exp(g0);
        const float den = 1.0f + exp(-beta[t*args.nv + h]);
        const float bt = 1.0f / den;
        if (taped && tid == 0) {
            row[2*vd + h] = g_exp;
            row[2*vd + args.nv + h] = den;
        }
        FOR_UNROLL (short p = 0; p < 2; p++) {
            float s_k = 0.0f;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = l*SEG + j;
                ls[p][j] *= g_exp;
                s_k += ls[p][j]*kn[is];
            }
            for (short offset = 1; offset < LANES; offset <<= 1) {
                s_k += simd_shuffle_xor(s_k, offset);
            }
            const float d = (x[2*kd + (int) h*hd + r + p*64] - s_k)*bt;
            float yv = 0.0f;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = l*SEG + j;
                ls[p][j] += kn[is]*d;
                yv += ls[p][j]*qn[is];
            }
            for (short offset = 1; offset < LANES; offset <<= 1) {
                yv += simd_shuffle_xor(yv, offset);
            }
            if (l == 0) o[r + p*64] = yv*scale;
            // Untaped, the last token's state, stored here so the stores overlap the norm and gate:
            // at the launch's end a one-token call took 1 us more (5.114u against 5.114v).
            if (!taped && t + 1 == args.n_tok) {
                FOR_UNROLL (short j = 0; j < SEG; j++) {
                    state[row_at + p*64*128 + j] = ls[p][j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The RMSNorm of the head's output, then its gate.
        if (sg < 4) {
            const float v = o[sg*32 + lane];
            float ss = 0.0f;
            ss += v*v;
            ss = simd_sum(ss);
            if (lane == 0) part[8 + sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) {
            const float sc = 1.0f/sqrt(simd_sum(lane < 4 ? part[8 + lane] : 0.0f)/hd + args.eps);
            o[tid] = o[tid]*sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 128 && tid < 256) {
            kn[tid - 128] = o[tid - 128]*w[tid - 128];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) {
            const float nm = kn[tid];
            const float g = z[(uint64_t) t*args.z_stride + h*128 + tid];
            y[(uint64_t) (t*args.nv + (int) h)*128 + tid] = args.silu_gate ? g/(1.0f + exp(-g))*nm : nm*sigmoid(g);
        }
    }
}

// Gotcha: the CPU must see the GPU's stores, and the GPU the CPU's, while the command buffer runs,
// which takes system-scope coherence. The public Metal language stops at device scope: system
// scope needs the internals pragma and scope 3, as Apple's MLX does in its own fence kernels. A
// compiler without them fails at magma_gpu_open, never silently.
#pragma METAL internals : enable
namespace metal {
constexpr constant thread_scope magma_thread_scope_system = static_cast<thread_scope>(3);
}

// One simdgroup per token: softmax over its router logits, the n_used most probable experts
// (highest first, ties to the lower id), their probabilities over the sum of the n_norm most
// probable, clamped from below at min_sum. Each lane holds experts lane, lane + 32, ...; the host
// bounds n_expert by MAGMA_ROUTE_MAX_EXPERTS, n_norm by n_expert and 32, n_used by n_norm.
// Streaming's service reads ids and the guess on the CPU at the pause that follows, while the
// command buffer runs: the stores are system-coherent and fenced at system scope before the
// thread ends, as the fence kernels' own: device scope stops short of the CPU. Plain stores read
// whole all the same on an M1 Pro: the hardware's behaviour, not the language's.
#define ROUTE_PER_LANE (MAGMA_ROUTE_MAX_EXPERTS/32)
static inline void route_one(
        constant magma_kargs_route & args,
        device const float   * logits,
        volatile coherent(system) device int32_t * ids,
        volatile coherent(system) device float   * weights,
        ushort lane) {
    float p[ROUTE_PER_LANE];
    float mx = -FLT_MAX;
    for (short k = 0; k < ROUTE_PER_LANE; ++k) {
        const int e = 32*k + lane;
        p[k] = e < args.n_expert ? logits[e] : -FLT_MAX;
        mx = max(mx, p[k]);
    }
    mx = simd_max(mx);
    float sum = 0.0f;
    for (short k = 0; k < ROUTE_PER_LANE; ++k) {
        const int e = 32*k + lane;
        p[k] = e < args.n_expert ? exp(p[k] - mx) : -1.0f;  // -1: no expert, never chosen
        sum += max(p[k], 0.0f);
    }
    sum = simd_sum(sum);
    float wsum = 0.0f, mine = 0.0f;  // lane s keeps slot s (the host bounds n_norm by 32)
    int mine_e = 0;
    for (int s = 0; s < args.n_norm; ++s) {  // past n_used only the sum takes them
        float best = -1.0f;
        int best_e = INT_MAX;
        for (short k = 0; k < ROUTE_PER_LANE; ++k) {
            if (p[k] > best) {  // strict: within a lane the lower id stays on ties
                best = p[k];
                best_e = 32*k + lane;
            }
        }
        const float top = simd_max(best);
        const int top_e = simd_min(best == top ? best_e : INT_MAX);
        if (top_e % 32 == lane) p[top_e/32] = -1.0f;  // taken
        if (lane == s) {
            // Only non-finite logits leave no expert to take (top_e INT_MAX): the clamp keeps the
            // gathered product that reads these ids inside the expert weights.
            mine_e = min(top_e, args.n_expert - 1);
            mine = top/sum;
        }
        wsum += top/sum;
    }
    wsum = max(wsum, args.min_sum);
    if (lane < args.n_used) {
        ids[lane] = mine_e;
        weights[lane] = mine/wsum;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, magma_thread_scope_system);
}

kernel void moe_route(
        constant magma_kargs_route & args,
        device const float   * logits,
        volatile coherent(system) device int32_t * ids,
        volatile coherent(system) device float   * weights,
        uint   tok  [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    route_one(args, logits + (uint64_t) tok*args.n_expert, ids + (uint64_t) tok*args.n_used,
              weights + (uint64_t) tok*args.n_used, lane);
}

// The step's route and the read-ahead guess's in one launch: simdgroups
// below args.n_tok route the step's tokens as moe_route, the ones after them the guesses' logits,
// one a token, into their own slots. Grid n_tok plus the guesses (one, or a wide step's
// n_tok).
kernel void moe_route_pair(
        constant magma_kargs_route & args,
        device const float   * logits,
        volatile coherent(system) device int32_t * ids,
        volatile coherent(system) device float   * weights,
        device const float   * guess_logits,
        volatile coherent(system) device int32_t * guess_ids,
        volatile coherent(system) device float   * guess_weights,
        uint   tok  [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if ((int) tok < args.n_tok) {
        route_one(args, logits + (uint64_t) tok*args.n_expert, ids + (uint64_t) tok*args.n_used,
                  weights + (uint64_t) tok*args.n_used, lane);
    } else {
        const uint64_t g = tok - (uint) args.n_tok;
        route_one(args, guess_logits + g*args.n_expert, guess_ids + g*args.n_used, guess_weights + g*args.n_used,
                  lane);
    }
}

// The MoE block's output, y = sum over the slots in order of weights[s]*down[s] + sigmoid(g)*shared
// with the shared expert's gate g = dot(gate_inp, x), n values each, down holding the token's slots'
// rows one after the other. Grid (ceil(n/4 / threads), n_tok): each thread writes 4 consecutive
// values and every threadgroup of a token computes g itself, so the token spreads over several GPU
// cores instead of one. The host keeps n a multiple of 4 and every row 16-byte aligned.
kernel void moe_combine(
        constant magma_kargs_moe_combine & args,
        device const float4 * down,
        device const float  * weights,
        device const float4 * shared,
        device const float4 * gate_inp,
        device const float4 * x,
        device       float4 * y,
        threadgroup  float  * partial [[threadgroup(0)]],
        uint2   tg   [[threadgroup_position_in_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort2 ntg2 [[threads_per_threadgroup]],
        ushort  lane [[thread_index_in_simdgroup]],
        ushort  sg   [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x, ntg = ntg2.x;
    const int n4 = args.n/4;
    down    += (uint64_t) tg.y*args.n_used*n4;
    weights += (uint64_t) tg.y*args.n_used;
    shared  += (uint64_t) tg.y*n4;
    x       += (uint64_t) tg.y*n4;
    y       += (uint64_t) tg.y*n4;
    // The slots' sum first, so its reads are in flight while the gate's dot runs.
    const int i = (int) tg.x*ntg + tid;
    float4 acc = 0.0f;
    if (i < n4) {
        for (int s = 0; s < args.n_used; ++s) acc += weights[s]*down[(uint64_t) s*n4 + i];
    }
    float g = 0.0f;
    for (int k = tid; k < n4; k += ntg) g += dot(gate_inp[k], x[k]);
    g = simd_sum(g);
    if (lane == 0) partial[sg] = g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = sigmoid(simd_sum(lane < ntg/32 ? partial[lane] : 0.0f));
    if (i < n4) y[i] = acc + gate*shared[i];
}

// y = a + b, one value per thread; y may be a or b.
kernel void add(
        constant magma_kargs_add & args,
        device const float * a,
        device const float * b,
        device       float * y,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint) args.n) return;
    y[i] = a[i] + b[i];
}

// Row r of args.n values from x + r * args.x_stride to y + r * args.y_stride, one value per thread;
// an x_stride of 0 repeats one row. y's rows must not overlap x's.
kernel void copy_rows(
        constant magma_kargs_copy_rows & args,
        device const float * x,
        device       float * y,
        uint i [[thread_position_in_grid]]) {
    const uint n = (uint) args.n;
    if (i >= n * (uint) args.rows) return;
    const uint r = i / n, c = i % n;
    y[(ulong) r * (ulong) args.y_stride + c] = x[(ulong) r * (ulong) args.x_stride + c];
}

// qwen4exp's hyper-connection bottleneck over the down product's outputs, args.rows per token, one
// value per thread: each scaled by 1/hc, then silu on the first rank, written to bot ([n_tok][rank]);
// the injection rows after them keep the scaled value, written to inj ([n_tok][hc]) (build_hc_mix,
// qwen4exp.cpp:360-428). A product left as args.parts partial sums ([parts][n_tok][rows], the
// register tile's split along K) is added first, in part order. One token may run in place, bot =
// lo and inj = lo + rank: each thread reads and writes its own value only.
kernel void hc_bottleneck(
        constant magma_kargs_hc & args,
        device const float * lo,
        device       float * bot,
        device       float * inj,
        uint i [[thread_position_in_grid]]) {
    const uint n = (uint) (args.rows*args.n_tok);
    if (i >= n) return;
    const uint t = i/(uint) args.rows, j = i % (uint) args.rows;
    // The parts' loads issued together (a loop bound by args.parts waited on each in turn, about 2 us
    // a call at 8 parts), then added in order: the same bits as the plain loop.
    float l[MAGMA_HC_PARTS_MAX];
    for (int p = 1; p < MAGMA_HC_PARTS_MAX; ++p) l[p] = p < args.parts ? lo[(uint64_t) p*n + i] : 0.0f;
    float s = lo[i];
    for (int p = 1; p < MAGMA_HC_PARTS_MAX; ++p) if (p < args.parts) s += l[p];
    const float v = s/args.hc;
    if ((int) j < args.rank) bot[t*args.rank + j] = v*sigmoid(v);
    else                     inj[t*args.hc + (j - args.rank)] = v;
}

// qwen4exp's mixed stream, one channel c of n of token t per thread: y[t][c] = the mean over the
// hc streams of x[t][s][c] * sigmoid(g[t][s][c]), x the normed streams and g the gate.
kernel void hc_mixed(
        constant magma_kargs_hc & args,
        device const float * x,
        device const float * g,
        device       float * y,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint) (args.n*args.n_tok)) return;
    const uint t = i/(uint) args.n, c = i % (uint) args.n;
    float acc = 0.0f;
    for (int s = 0; s < args.hc; ++s) {
        const uint64_t at = ((uint64_t) t*args.hc + s)*args.n + c;
        acc += x[at]*sigmoid(g[at]);
    }
    y[i] = acc/args.hc;
}

// The shared expert's gate and up with swiglu's SwiGLU after them in one launch,
// Q8_0 rows for one vector: each threadgroup runs kernel_mul_mv_q8_0_f32_impl's loop and
// helper_mv_reduce_and_write's reduction (ggml.metal, copied, the tuned kernel left as it is) on
// N_R0_Q8_0 rows of the gate and the same rows of the up, one pass over the vector for both, so
// each sum is that kernel's bit for bit; the first lane then writes swiglu's x/(1 + exp(-x))*u.
// Grid: ne01/N_R0_Q8_0 threadgroups of FC_mul_mv_nsg simdgroups; 32*4*2*N_R0_Q8_0 bytes of
// threadgroup memory.
kernel void kernel_mul_mv_q8_0_swiglu_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0g,
        device const char * src0u,
        device const char * src1,
        device       float * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = N_R0_Q8_0, NR = 2*NR0;
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;

    device const float * y = (device const float *) src1;

    // the gate's rows, then the up's
    device const block_q8_0 * ax[NR];
    FOR_UNROLL (short row = 0; row < NR; ++row) {
        ax[row] = (device const block_q8_0 *) ((row < NR0 ? src0g : src0u) + (uint64_t)(r0 + row%NR0)*args.nb01);
    }

    float sumf[NR] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    threadgroup float * shmem_f32[NR];

    for (short row = 0; row < NR; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot[NR];
    for (short row = 0; row < NR; ++row) {
        tot[row] = simd_sum(shmem_f32[row][tiisg]);
    }

    if (tiisg == 0 && sgitg == 0) {
        for (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
            const float x = tot[row];
            dst[r0 + row] = x/(1.0f + exp(-x))*tot[NR0 + row];
        }
    }
}

// qwen4exp's up product of one vector with the mixed stream in its epilogue, for
// a Q8_0 matrix of rows of at most 8 blocks and 4 streams: each simdgroup takes channel c's gate
// rows s*n + c of the 4 streams and computes them as kernel_mul_mv_q8_0_sg_f32 does
// (kernel_mul_mv_q8_0_sg_rows, ggml.metal), so each gate is that kernel's bit for bit; then
// y[c] = the mean over the streams of xn[s][c] * sigmoid(gate), hc_mixed's sum in stream order, the
// gate never written. Grid: n / FC_mul_mv_nsg threadgroups of FC_mul_mv_nsg simdgroups.
kernel void kernel_mul_mv_q8_0_hc_mixed_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device const float * xn,
        device       float * y,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int hc = 4;
    const int n = args.ne01/hc;
    const int c = tgpig.x*FC_mul_mv_nsg + sgitg;
    float g[hc];
    kernel_mul_mv_q8_0_sg_rows<hc>(args, src0, src1, c, n, 0, 0, tiisg, g);
    if (tiisg != 0) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        acc += xn[(uint64_t) s*n + c]*sigmoid(g[s]);
    }
    y[c] = acc/hc;
}

// The same for a Q6_K matrix of rows of one block: each simdgroup takes
// channel c's gate rows s*n + c of the 4 streams, half ix of its lanes streams ix*N_R0_Q6_K to
// ix*N_R0_Q6_K + N_R0_Q6_K - 1, and computes them as kernel_mul_mv_q6_K_k256_f32 computes its
// rows (ggml.metal), whose sums do not depend on which rows share the simdgroup, so each gate is
// that kernel's bit for bit; then hc_mixed's mean in stream order. Grid: n / FC_mul_mv_nsg
// threadgroups of FC_mul_mv_nsg simdgroups.
kernel void kernel_mul_mv_q6_K_hc_mixed_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device const float * xn,
        device       float * y,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int hc = 4;
    constexpr short NR0 = N_R0_Q6_K;
    static_assert(2*NR0 == hc, "the two halves of a simdgroup hold the 4 streams");
    const int n = args.ne01/hc;
    const int c = tgpig.x*FC_mul_mv_nsg + sgitg;
    const q6_K_lane ln = q6_K_lane_of(tiisg);

    half4 w[NR0][4];
    int8_t sc[NR0][4];
    half d[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        device const block_q6_K * xb = (device const block_q6_K *) (src0 + (uint64_t)((ln.ix*NR0 + row)*n + c)*args.nb01);
        q6_K_decode(xb, ln, w[row], sc[row]);
        d[row] = xb->d;
    }
    float4 yl[4];
    q6_K_inputs((device const float *) src1, ln, yl);
    float g[hc];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float sumf = 0.f + q6_K_block(yl, w[row], sc[row], d[row]);
        const float odd = simd_shuffle_xor(sumf, 1);  // the odd half's sums on the even lanes
        g[row]       = simd_sum(ln.ix == 0 ? sumf : 0.f);
        g[NR0 + row] = simd_sum(ln.ix == 0 ? odd : 0.f);
    }
    if (tiisg != 0) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        acc += xn[(uint64_t) s*n + c]*sigmoid(g[s]);
    }
    y[c] = acc/hc;
}

// qwen4exp's up product with the mixed streams in its epilogue, for a batched
// prompt: kernel_mul_mm64's tile (mm64_tile, ggml_mm.metal) whose 64 rows are the gate rows of 16
// channels c0 to c0 + 15 of each of the 4 streams, tile row 16*s + cc being matrix row s*n + c0 +
// cc, n = args.ne0/4 channels a stream; then, for each of its vectors t, y[t][c] = the mean over
// the streams of xn[t][s][c] * sigmoid(gate) as hc_mixed, the gate never leaving threadgroup
// memory. Each gate value is kernel_mul_mm64's for its row and vector bit for bit (same K order,
// same position in its 8-row block, as n and c0 are multiples of 16) and the mean is hc_mixed's
// sum in stream order, so y is the two kernels' bit for bit. Grid: (vector tiles, n/16); 128
// threads; 64*64 floats of threadgroup memory.
template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename S1, typename S1_2x4, typename S1_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm64_hc_mixed(
        constant ggml_metal_kargs_mul_mm & args,
        device const char  * src0,
        device const char  * src1,
        device const float * xn,
        device       float * y,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short HC = 4, CH = 16, NR = 64;
    const int n  = args.ne0/HC;
    const int c0 = tgpig.y*CH;
    const int r1 = tgpig.x*NR;
    const short nr1 = (args.ne1 - r1 < NR) ? (args.ne1 - r1) : NR;
    const short lr0 = tiitg/2;

    simdgroup_float8x8 mc[16];

    mm64_tile<S0, S0_4x4, S0_8x8, S1, S1_2x4, S1_8x8, block_q, nl, dequantize_func, T0, T0_4x4, T1, T1_2x4>(
            args, src0 + args.nb01*((uint64_t)(lr0/CH)*n + c0 + lr0%CH), src1, shmem, r1, nr1, tiitg, sgitg, mc);

    // the gate through threadgroup memory as kernel_mul_mm64's partial tile: G[j*64 + r] is tile
    // row r for vector r1 + j
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg & 1) + (32*(sgitg >> 1))*NR;
    for (short i = 0; i < 16; i++) {
        simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR*(i/4), NR, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float * G = (threadgroup const float *) shmem;
    for (short o = tiitg; o < CH*nr1; o += 128) {
        const short j = o/CH, cc = o%CH;
        const uint64_t t = r1 + j;
        float acc = 0.0f;
        for (short s = 0; s < HC; ++s) {
            acc += xn[(t*HC + s)*n + c0 + cc]*sigmoid(G[j*NR + s*CH + cc]);
        }
        y[t*n + c0 + cc] = acc/HC;
    }
}

typedef decltype(kernel_mul_mm64_hc_mixed<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q8_0, 2, dequantize_q8_0, float, float4x4, float, float2x4>) mul_mm64_hc_mixed_t;

template [[host_name("kernel_mul_mm64_hc_mixed_q8_0_f32")]] kernel mul_mm64_hc_mixed_t kernel_mul_mm64_hc_mixed<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q8_0, 2, dequantize_q8_0, float, float4x4, float, float2x4>;

// qwen4exp's combine, one value of token t's hc streams of n per thread: res[t][s][c] +=
// block[t][c] * 2 sigmoid(inject[t][s]) (build_hc_combine, qwen4exp.cpp:430-458).
kernel void hc_combine(
        constant magma_kargs_hc & args,
        device const float * block,
        device const float * inject,
        device       float * res,
        uint i [[thread_position_in_grid]]) {
    const uint per_tok = (uint) (args.n*args.hc);
    if (i >= per_tok*(uint) args.n_tok) return;
    const uint t = i/per_tok, r = i % per_tok;
    res[i] += block[t*args.n + r % (uint) args.n]*2.0f*sigmoid(inject[t*args.hc + r/(uint) args.n]);
}

// hc_combine, then rms_norm_mul's grouped norm, in one launch for a batched prompt: row r of hc *
// n_tok is token r / hc's stream r % hc; res[r] += block[r / hc] * 2 sigmoid(inject[r]), then y[r]
// = res[r] / sqrt(mean(res[r]^2) + eps) * w[r % hc]. Grid (1, rows), as rms_norm_mul unsplit: each
// thread updates, sums and scales the same values in the same order as the two kernels, so res and
// y are theirs bit for bit. y must not overlap res (the host checks).
kernel void hc_combine_norm(
        constant magma_kargs_norm & args,
        device const float * block,
        device const float * inject,
        device       float * res,
        device const float * w,
        device       float * y,
        threadgroup  float * partial [[threadgroup(0)]],
        uint2   tg   [[threadgroup_position_in_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort2 ntg2 [[threads_per_threadgroup]],
        ushort  lane [[thread_index_in_simdgroup]],
        ushort  sg   [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x, ntg = ntg2.x;
    const uint row = tg.y, hc = (uint) args.w_rows;
    res   += (uint64_t) row*args.n;
    y     += (uint64_t) row*args.n;
    block += (uint64_t) (row/hc)*args.n;
    w     += (uint64_t) (row % hc)*args.n;
    const float gain = 2.0f*sigmoid(inject[row]);
    float ss = 0.0f;
    for (int i = tid; i < args.n; i += ntg) {
        const float v = res[i] + block[i]*gain;
        res[i] = v;
        ss += v*v;
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f/sqrt(simd_sum(lane < ntg/32 ? partial[lane] : 0.0f)/args.n + args.eps);
    for (int i = tid; i < args.n; i += ntg) y[i] = res[i]*scale*w[i];
}

// qwen4exp's n-gram gate, one threadgroup per stream row s of hc * n_tok (token s / hc): v =
// dot(key[s], q[s]) / sqrt(n), gate = sigmoid(sgn(v) sqrt(max(|v|, 1e-6))) with sgn(0) = 0, then
// y[s][c] = value[s / hc][c] * gate over the row's n values (build_ple, qwen4exp.cpp:1423-1518).
// Same launch as rms_norm_mul.
kernel void ple_gate(
        constant magma_kargs_hc & args,
        device const float * key,
        device const float * q,
        device const float * value,
        device       float * y,
        threadgroup  float * partial [[threadgroup(0)]],
        uint   s    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    key   += (uint64_t) s*args.n;
    q     += (uint64_t) s*args.n;
    y     += (uint64_t) s*args.n;
    value += (uint64_t) (s/(uint) args.hc)*args.n;
    const float v = row_dot(key, q, args.n, partial, tid, ntg, lane, sg)/sqrt((float) args.n);
    const float mag = sqrt(max(fabs(v), 1e-6f));
    const float gate = sigmoid(v > 0.0f ? mag : v < 0.0f ? -mag : 0.0f);
    for (int i = tid; i < args.n; i += ntg) y[i] = value[i]*gate;
}

// qwen4exp's n-gram convolution, one channel c of n_ch per thread: acc = x[c] * w[c][taps - 1]
// plus, for tap k < taps - 1, the input (taps - 1 - k) * dil positions back, held in state, times
// w[c][k]; the state, [(taps - 1) * dil][n_ch] oldest first, then drops its oldest position and
// keeps x[c]; res[c] gains gated[c] + silu(acc), the block's two additions to the residual
// (build_ple, qwen4exp.cpp:1485-1518). n_tok tokens in order, x, gated and res [n_tok][n_ch]: each
// token's history holds the tokens before it, in the batch or before it. The host bounds taps >= 2
// and dil >= 1.
kernel void ple_conv(
        constant magma_kargs_ple_conv & args,
        device const float * x,
        device const float * w,
        device       float * state,
        device const float * gated,
        device       float * res,
        uint c [[thread_position_in_grid]]) {
    if (c >= (uint) args.n_ch) return;
    const int hist = (args.taps - 1)*args.dil;
    device const float * wc = w + (uint64_t) c*args.taps;
    for (int t = 0; t < args.n_tok; ++t) {
        const uint64_t at = (uint64_t) t*args.n_ch + c;
        const float xc = x[at];
        float acc = xc*wc[args.taps - 1];
        for (int k = 0; k + 1 < args.taps; ++k) acc += state[(uint64_t) k*args.dil*args.n_ch + c]*wc[k];
        for (int j = 0; j + 1 < hist; ++j) state[(uint64_t) j*args.n_ch + c] = state[(uint64_t) (j + 1)*args.n_ch + c];
        state[(uint64_t) (hist - 1)*args.n_ch + c] = xc;
        res[at] += gated[at] + acc*sigmoid(acc);
    }
}

// qwen4exp's sparse attention, its selection as llama.cpp's build_qsa_sel and
// Metal kernels, ref.c's magma_ref_qsa_* the oracle.
// mean_rows_f16: y[g] = the mean of rows g * n_rows to (g + 1) * n_rows - 1 of n f16 values, for
// n_out groups, summed in row order in f32 and then scaled, as llama.cpp's chain of adds and scale;
// one value per thread.
kernel void mean_rows_f16(
        constant magma_kargs_mean & args,
        device const half  * x,
        device       float * y,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint) (args.n*args.n_out)) return;
    const uint g = i/(uint) args.n, c = i % (uint) args.n;
    device const half * xg = x + (uint64_t) g*args.n_rows*args.n;
    float s = (float) xg[c];
    for (int r = 1; r < args.n_rows; ++r) s += (float) xg[(uint64_t) r*args.n + c];
    y[i] = s*(1.0f/(float) args.n_rows);
}

// qsa_score: score[p] = the sum over n_head query heads of max(q_h . k_p, 0) * scale, for n_pool f16
// pooled keys of n values; llama.cpp's kernel_lightning_indexer with every head weight set to the
// scale. The query is staged as f16 there too, so the products are exact in f32 and only the order
// of the f32 sums differs. The dot products run on simdgroup matrices as attn_gqa.metal's fa_gqa does
// (rtile.metal's lane map, a lane holding elements (fm, fn) and (fm, fn + 1)): a threadgroup takes
// the 8 tokens from 8 y (the grid's y; tokens past n_tok are zeros) and MAGMA_QSA_NSG * 8 T pools, a
// simdgroup 8 T of them as T 8x8 tiles, S^T = K Q^T head by head. T is 4 for a prompt's batch,
// qsa_score, and 1 for a step's few tokens, qsa_score_1, whose one row of tiles would leave most of
// the GPU idle with four; a tile's sums run in the same order in both. The key rows go from device
// memory straight into the lanes' registers, a lane's 8 values of each run of 32 at 8 u to 8 u + 7
// (u = fn / 2), and the queries are staged in threadgroup memory as f16 in the same values' order, 8
// tokens a row. Each element of a product is its own dot product, so a token's scores depend only on
// its own query, not on the other tokens of its tile nor on its column: a batch scores each token as
// a launch of that token alone does, either T (selftest holds it). Per pool and token the heads'
// max(., 0) * scale add in head order. A token's row gets the pools of the tile's last token, past
// its own n_pool(t) too; qsa_list reads only its own.
template <short T>
kernel void qsa_score_t(
        constant magma_kargs_qsa_score & args,
        device const float * q,
        device const half  * k,
        device       float * score,
        threadgroup  half  * sq [[threadgroup(0)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const int n = args.n, n_head = args.n_head, nq = n*n_head, nt = n/8;
    const int t0 = 8*(int) tg.y, n_t = min(8, args.n_tok - t0);
    q += (uint64_t) t0*nq;
    // Tile t of head h holds, at row c, value 32 (t / 4) + 8 (c / 2) + 2 (t % 4) + c % 2 of each token,
    // the 8 tokens' halves side by side: a thread stages one value of all 8.
    for (int j = tid; j < nq; j += 32*MAGMA_QSA_NSG) {
        const int h = j/n, d = j - h*n;
        const int t = 4*(d/32) + (d % 8)/2, c = 2*((d % 32)/8) + d % 2;
        half v[8];
#pragma clang loop unroll(full)
        for (short tok = 0; tok < 8; ++tok) {
            v[tok] = 0.0h;
            if (tok < n_t) v[tok] = (half) q[(uint64_t) tok*nq + j];
        }
        threadgroup half4 * row = (threadgroup half4 *) (sq + ((h*nt + t)*8 + c)*8);
        row[0] = half4(v[0], v[1], v[2], v[3]);
        row[1] = half4(v[4], v[5], v[6], v[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int n_pool = (args.pos + t0 + n_t)/args.pool;
    const int p0 = ((int) tg.x*MAGMA_QSA_NSG + (int) sg)*8*T;
    if (p0 >= n_pool) return;
    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const short fn = (((lane >> 2) & 2) << 1) | ((lane & 1) << 1);
    const short u = fn/2;
    // Rows past the tile's pools read the last one; their scores are not stored.
    device const half * kr[T];
#pragma clang loop unroll(full)
    for (short i = 0; i < T; ++i) {
        kr[i] = k + (uint64_t) min(p0 + 8*i + fm, n_pool - 1)*n + 8*u;
    }
    simdgroup_float8x8 acc[MAGMA_QSA_MAX_HEAD][T];
#pragma clang loop unroll(full)
    for (short h = 0; h < MAGMA_QSA_MAX_HEAD; ++h) {
#pragma clang loop unroll(full)
        for (short i = 0; i < T; ++i) {
            acc[h][i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }
    for (int b = 0; b < n/32; ++b) {
        uint4 w[T];
#pragma clang loop unroll(full)
        for (short i = 0; i < T; ++i) {
            w[i] = *((device const uint4 *) (kr[i] + 32*b));
        }
#pragma clang loop unroll(full)
        for (short h = 0; h < MAGMA_QSA_MAX_HEAD; ++h) {
            if (h >= n_head) continue;
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                simdgroup_half8x8 mq;
                simdgroup_load(mq, sq + (h*nt + 4*b + j)*64, 8);
#pragma clang loop unroll(full)
                for (short i = 0; i < T; ++i) {
                    simdgroup_half8x8 mk;
                    reinterpret_cast<thread half2 &>(mk.thread_elements()) = as_type<half2>(w[i][j]);
                    simdgroup_multiply_accumulate(acc[h][i], mk, mq, acc[h][i]);
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (short i = 0; i < T; ++i) {
        float2 s = 0.0f;
#pragma clang loop unroll(full)
        for (short h = 0; h < MAGMA_QSA_MAX_HEAD; ++h) {
            if (h >= n_head) continue;
            s += max(reinterpret_cast<thread float2 &>(acc[h][i].thread_elements()), float2(0.0f))*args.scale;
        }
        const int p = p0 + 8*i + fm;
        if (p >= n_pool) continue;
        if (fn < n_t)     score[(uint64_t) (t0 + fn)*args.n_pool + p] = s.x;
        if (fn + 1 < n_t) score[(uint64_t) (t0 + fn + 1)*args.n_pool + p] = s.y;
    }
}

typedef decltype(qsa_score_t<4>) qsa_score_k;
template [[host_name("qsa_score")]]   kernel qsa_score_k qsa_score_t<4>;
template [[host_name("qsa_score_1")]] kernel qsa_score_k qsa_score_t<1>;

// A float's bits as an unsigned key in the floats' order, as llama.cpp's ggml_top_k_f2ui.
static inline uint qsa_key(float x) {
    const uint y = as_type<uint>(x);
    return (y & 0x80000000u) != 0u ? y ^ 0xFFFFFFFFu : y | 0x80000000u;
}

// causal_mask: the causal attention masks of a batch's tokens, token t at pos + t, rows n_kv halves
// apart (a multiple of 4): cell j 0 up to the token's position, -MAXHALF past it. Thread (i, t)
// writes cells 4i to 4i + 3 of row t.
kernel void causal_mask(
        constant magma_kargs_causal_mask & args,
        device half4 * mask,
        uint2 i [[thread_position_in_grid]]) {
    const int n4 = args.n_kv/4;
    if ((int) i.x >= n4) return;
    const int last = args.pos + (int) i.y, j = 4*(int) i.x;
    half4 v;
    for (int c = 0; c < 4; ++c) v[c] = j + c <= last ? (half) 0.0f : (half) -65504.0f;
    mask[(uint64_t) i.y*n4 + i.x] = v;
}

// One digit of qsa_list's radix select, its keys counted in histo: the buckets' totals, then the
// bucket holding the desired-th key from the top. Returns whether it holds just the keys still wanted.
static inline bool qsa_digit(
        threadgroup atomic_uint * histo,
        threadgroup uint * total,
        threadgroup uint * found,
        thread uint & prefix,
        thread uint & desired,
        int shift, ushort tid, ushort ntg, ushort lane, ushort sg, ushort nsg) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = tid; j < 256; j += ntg) {
        uint c = 0;
        for (int g = 0; g < (int) nsg; ++g)
            c += (atomic_load_explicit(&histo[g*128 + (j >> 1)], memory_order_relaxed) >> ((j & 1)*16)) & 0xFFFFu;
        total[j] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        // From the top bucket down to the one holding the desired-th key: lane l sums buckets
        // 255 - 8l down to 248 - 8l, and the lane whose sum reaches desired scans its own.
        uint s = 0;
        for (int k = 0; k < 8; ++k) s += total[255 - 8*(int) lane - k];
        uint acc = simd_prefix_exclusive_sum(s);
        if (acc < desired && acc + s >= desired)
            for (int k = 0; k < 8; ++k) {
                const uint j = 255u - 8u*lane - (uint) k, c = total[j];
                if (acc + c >= desired) {
                    found[0] = j;
                    found[1] = acc;
                    found[2] = c;
                    break;
                }
                acc += c;
            }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= found[0] << (uint) shift;
    desired -= found[1];
    const bool whole = found[2] == desired;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return whole;
}

// The most words of a thread's marks: 32 pools a word, 262,144 pools over 1,024 threads.
#define QSA_LIVE_WORDS 8

// qsa_list: the cells the token at pos sees, in order, into its index row (n_idx ints, -1 after the
// last). With n_pool = (pos + 1) / pool whole pools scored, the cells of the n_top best, equal
// scores taken lowest pool first (as llama.cpp's kernel_top_k_f32_i32, which ranks ties in column
// order), and the cells after the last whole pool up to pos; with n_pool <= n_top every cell up to
// pos. One threadgroup: a radix select of the n_top-th largest key on the scores' bits, at most
// four 8-bit passes, fewer when a bucket holds just the keys still wanted (a simdgroup's count of a
// bucket stays under 2^16 while n_pool <= 2047 * the threads, which the host checks), then each
// thread lists a contiguous run of pools, its ties ranked after those of the runs before it, from
// the count of pools kept before it; the host sizes n_idx for the most cells a row can show.
// Threadgroups are a multiple of 32 threads, at most 1024. One threadgroup per token t of a batch,
// at pos + t, its score row args.n_pool floats apart.
// From 8 * n_top pools on, a floor taken from a pool a thread leaves only the pools at or over it to
// the select's passes and the list; with fewer than n_top of them every pool is looked at again, so
// the list never depends on the floor.
kernel void qsa_list(
        constant magma_kargs_qsa_list & args,
        device const float * score,
        device       int   * idx,
        uint   t    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    // Each simdgroup counts into its own histogram, 256 counts of 16 bits two to a word, so that
    // the many equal top bytes of a pass contend within a simdgroup only.
    threadgroup atomic_uint histo[32*128];
    threadgroup uint total[256];
    threadgroup uint found[3];
    threadgroup uint part_above[32], part_ties[32], part_kept[32];
    score += (uint64_t) t*args.n_pool;
    idx   += (uint64_t) t*args.n_idx;
    const int pos = args.pos + (int) t;
    const int n_pool = (pos + 1)/args.pool;
    const bool all = n_pool <= args.n_top;
    threadgroup atomic_uint * mine = histo + sg*128;
    // A thread's run of pools, and the marks of those that may be among the best.
    const int chunk = (n_pool + ntg - 1)/ntg, lo = min((int) tid*chunk, n_pool), hi = min(lo + chunk, n_pool);
    const int n_word = (hi - lo + 31)/32;
    const bool floored = n_pool >= 8*args.n_top && chunk <= 32*QSA_LIVE_WORDS;
    uint live[QSA_LIVE_WORDS];
    if (floored) {
        // The floor, from a pool a thread evenly spaced: the key at the rank the best n_top would have
        // among them, three deviations further down, its top 16 bits.
        const float mean = (float) args.n_top*(float) ntg/(float) n_pool;
        uint below = 0, rank = min((uint) (mean + 3.0f*sqrt(mean) + 2.0f), (uint) ntg);
        const uint key = qsa_key(score[(uint) tid*(uint) n_pool/(uint) ntg]);
        for (int shift = 24; shift >= 16; shift -= 8) {
            for (int i = tid; i < (int) nsg*128; i += ntg) atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (shift == 24 || (key >> 24) == (below >> 24)) {
                const uint d = (key >> (uint) shift) & 0xFFu;
                atomic_fetch_add_explicit(&mine[d >> 1], 1u << ((d & 1u)*16u), memory_order_relaxed);
            }
            qsa_digit(histo, total, found, below, rank, shift, tid, ntg, lane, sg, nsg);
        }
        uint n = 0;
        for (int w = 0; w < n_word; ++w) {
            const int at = lo + 32*w, end = min(32, hi - at);
            uint m = 0;
            for (int k = 0; k < end; ++k) m |= (qsa_key(score[at + k]) >= below ? 1u : 0u) << (uint) k;
            live[w] = m;
            n += popcount(m);
        }
        const uint sg_n = simd_sum(n);
        if (lane == 0) part_kept[sg] = sg_n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint marked = 0;
        for (int g = 0; g < (int) nsg; ++g) marked += part_kept[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Fewer marked than wanted: the floor was too high, every pool is looked at.
        if (marked < (uint) args.n_top)
            for (int w = 0; w < n_word; ++w) live[w] = 0xFFFFFFFFu >> (uint) max(0, 32 - (hi - lo - 32*w));
    }
// Runs BODY for each pool i the thread still looks at, in order.
#define QSA_EACH(BODY) \
    if (floored) { \
        for (int w = 0; w < n_word; ++w) \
            for (uint m = live[w]; m; m &= m - 1u) { const int i = lo + 32*w + (int) ctz(m); BODY } \
    } else { \
        for (int i = lo; i < hi; ++i) { BODY } \
    }
    uint prefix = 0, desired = (uint) args.n_top;
    for (int shift = 24; !all && shift >= 0; shift -= 8) {
        for (int i = tid; i < (int) nsg*128; i += ntg) atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = shift == 24 ? 0u : 0xFFFFFFFFu << (uint) (shift + 8);
        QSA_EACH({
            const uint key = qsa_key(score[i]);
            if ((key & hi_mask) == (prefix & hi_mask)) {
                const uint d = (key >> (uint) shift) & 0xFFu;
                atomic_fetch_add_explicit(&mine[d >> 1], 1u << ((d & 1u)*16u), memory_order_relaxed);
            }
        })
        // A bucket of just the keys still wanted ends the search: every key from its lowest up is kept,
        // with no tie to rank. n_pool > n_top puts a key below it, so prefix is not 0.
        if (qsa_digit(histo, total, found, prefix, desired, shift, tid, ntg, lane, sg, nsg)) {
            --prefix;
            break;
        }
    }
    const uint thr = prefix;
    uint above = 0, ties = 0;
    QSA_EACH({
        const uint key = qsa_key(score[i]);
        above += key > thr ? 1u : 0u;
        ties += key == thr ? 1u : 0u;
    })
    const uint ties_before_lane = simd_prefix_exclusive_sum(ties);
    const uint sg_above = simd_sum(above), sg_ties = simd_sum(ties);
    if (lane == 0) {
        part_above[sg] = sg_above;
        part_ties[sg] = sg_ties;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above_all = 0, rank = ties_before_lane;
    for (int g = 0; g < (int) nsg; ++g) {
        above_all += part_above[g];
        if (g < (int) sg) rank += part_ties[g];
    }
    const uint keep_ties = (uint) args.n_top - min(above_all, (uint) args.n_top);
    // The run's kept pools: all of them, or those above the threshold and its ties ranked in time.
    const uint kept = all ? (uint) (hi - lo) : above + min(ties, keep_ties - min(rank, keep_ties));
    const uint kept_before_lane = simd_prefix_exclusive_sum(kept), sg_kept = simd_sum(kept);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) part_kept[sg] = sg_kept;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint kept_all = 0, at = kept_before_lane;
    for (int g = 0; g < (int) nsg; ++g) {
        kept_all += part_kept[g];
        if (g < (int) sg) at += part_kept[g];
    }
    QSA_EACH({
        const uint key = qsa_key(score[i]);
        bool keep = all || key > thr;
        if (!all && key == thr) {
            keep = rank < keep_ties;
            ++rank;
        }
        if (keep) {
            for (int k = 0; k < args.pool; ++k) idx[at*(uint) args.pool + (uint) k] = i*args.pool + k;
            ++at;
        }
    })
#undef QSA_EACH
    const int tail = n_pool*args.pool, listed = (int) kept_all*args.pool;
    for (int c = tail + tid; c <= pos; c += ntg) idx[listed + c - tail] = c;
    for (int j = listed + pos + 1 - tail + tid; j < args.n_idx; j += ntg) idx[j] = -1;
}

// Across a simdgroup: the largest key, and the lowest id among the lanes holding it.
static inline void argmax_merge(thread int32_t & key, thread int32_t & id) {
    const int32_t top = simd_max(key);
    id = simd_min(key == top ? id : INT_MAX);
    key = top;
}

// Argmax, pass 1: threadgroup g reduces values [g*chunk, min(n, (g+1)*chunk)) to the largest key
// (MAGMA_ARGMAX_KEY) and its lowest index, written to part[2g] and part[2g + 1]. Each thread scans
// its values in index order and keeps the first of equal keys; a thread's first value is always
// taken, so a run of NaN still yields its lowest index. The host makes every chunk non-empty.
kernel void argmax_part(
        constant magma_kargs_argmax & args,
        device const float   * x,
        device       int32_t * part,
        uint   g    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_position_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup int32_t keys[32], ids[32];
    const int lo = (int) g*args.chunk, hi = min(args.n, lo + args.chunk);
    int32_t key = MAGMA_ARGMAX_LOWEST, id = INT_MAX;
    for (int i = lo + tid; i < hi; i += ntg) {
        const int32_t b = as_type<int32_t>(x[i]);
        const int32_t k = MAGMA_ARGMAX_KEY(b);
        if (id == INT_MAX || k > key) {
            key = k;
            id = i;
        }
    }
    argmax_merge(key, id);
    if (lane == 0) {
        keys[sg] = key;
        ids[sg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    key = lane < nsg ? keys[lane] : MAGMA_ARGMAX_LOWEST;
    id = lane < nsg ? ids[lane] : INT_MAX;
    argmax_merge(key, id);
    if (lane == 0) {
        part[2*g] = key;
        part[2*g + 1] = id;
    }
}

// Argmax, pass 2, one simdgroup: the n_part partials of pass 1, in chunk order, to the index of
// the largest key, the lowest on ties, written to best[0].
kernel void argmax_final(
        constant magma_kargs_argmax & args,
        device const int32_t * part,
        device       int32_t * best,
        ushort lane [[thread_index_in_simdgroup]]) {
    int32_t key = MAGMA_ARGMAX_LOWEST, id = INT_MAX;
    for (int g = lane; g < args.n_part; g += 32) {
        if (id == INT_MAX || part[2*g] > key) {
            key = part[2*g];
            id = part[2*g + 1];
        }
    }
    argmax_merge(key, id);
    if (lane == 0) best[0] = id;
}

// The two halves of a pause (magma_batch_pause), one thread each: publish stores the
// value the CPU waits for at word 0, wait spins until the CPU's released value at word 32 reaches
// its own; gpu.m keeps the same indices. A barrier runs them after the dispatches before the
// pause, and the dispatches after it start once wait returns. Publish's fences order its own
// stores only: what the CPU reads at the pause its writers make visible themselves (moe_route).

kernel void magma_fence_publish(
        constant uint & value [[buffer(0)]],
        volatile coherent(system) device uint * fence [[buffer(1)]]) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, magma_thread_scope_system);
    fence[0] = value;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, magma_thread_scope_system);
}

kernel void magma_fence_wait(
        constant uint & value [[buffer(0)]],
        volatile coherent(system) device uint * fence [[buffer(1)]]) {
    while (fence[32] < value) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, magma_thread_scope_system);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, magma_thread_scope_system);
}
