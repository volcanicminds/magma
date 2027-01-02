#include <metal_stdlib>
using namespace metal;

// The DFlash 2 drafter's own kernels: the block's dynamic convolution, the
// heads' norm and rotary into the drafter's caches, and the block's attention over its context.
// They follow Splash 9673ab7's drafter (runtime/metal/kernels/draft.metal, Apache-2.0) in what they
// compute, not in how: Splash keeps bf16 activations between kernels, these keep f32 and cache
// halves. The products run through the engine's matrix kernels.

// One value per thread (magma_kargs_df_conv). y must not be x (row r reads row r - 1); it may be res.
kernel void dflash_conv(
        constant magma_kargs_df_conv & args,
        device const float * x,
        device const float * base,
        device const float * d,
        device const float * res,
        device       float * y,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint) (args.n*args.n_rows)) return;
    const int r = i/args.n, c = i%args.n, ng = args.n/args.group, g = c/args.group;
    device const float * dr = d + (uint64_t) r*4*ng + 2*args.stage*ng;
    device const float * b = base + (uint64_t) 2*args.stage*args.n;
    float acc = x[i]*(b[c] + dr[g]);
    if (r > 0) acc += x[i - args.n]*(b[args.n + c] + dr[ng + g]);
    if (args.add) acc += res[i];
    y[i] = acc;
}

// Threadgroup (head, row) of MAGMA_DF_HEAD / 2 threads (magma_kargs_df_qkv): thread i holds the
// rotary pair (i, i + MAGMA_DF_HEAD / 2). Threadgroup memory holds the two simdgroups' sums. The
// angle is position * theta^(-i / (MAGMA_DF_HEAD / 2)), in f32 with precise pow, cos and sin, as
// Splash's tables on an M1 (Apple7).
kernel void dflash_qkv(
        constant magma_kargs_df_qkv & args,
        device const float * x,
        device const float * q_norm,
        device const float * k_norm,
        device       float * q,
        device       half  * k,
        device       half  * v,
        threadgroup  float * partial [[threadgroup(0)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort i    [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const int D = MAGMA_DF_HEAD, H = MAGMA_DF_HEAD/2;
    const int h = tg.x, row = tg.y, kh = h - args.n_q;
    const bool is_q = h < args.n_q;
    device const float * xr = x + (uint64_t) row*args.row_stride;
    device const float * src = is_q ? xr + h*D : xr + args.k_off + kh*D;
    device const float * w = is_q ? q_norm : k_norm;
    const float a = src[i], b = src[i + H];
    const float ss = simd_sum(a*a + b*b);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f/sqrt((partial[0] + partial[1])/D + args.eps);
    const float a1 = a*inv*w[i], b1 = b*inv*w[i + H];
    const int pos = args.pos0 + row;
    const float ang = (float) pos*precise::pow(args.theta, -(float) i/H);
    const float c = precise::cos(ang), s = precise::sin(ang);
    const float o0 = a1*c - b1*s, o1 = b1*c + a1*s;
    if (is_q) {
        device float * qo = q + ((uint64_t) row*args.n_q + h)*D;
        qo[i] = o0;
        qo[i + H] = o1;
        return;
    }
    const uint slot = args.ring ? (uint) pos % (uint) args.slots : (uint) row;
    const uint64_t at = ((uint64_t) slot*args.n_kv + kh)*D;
    device const float * vs = xr + args.v_off + kh*D;
    k[at + i] = (half) o0;
    k[at + i + H] = (half) o1;
    v[at + i] = (half) vs[i];
    v[at + i + H] = (half) vs[i + H];
}

// Threadgroup (group of MAGMA_DF_ATTN_GROUP query heads, row) of MAGMA_DF_ATTN_NSG simdgroups
// (magma_kargs_df_attn), the group's heads sharing one key head: the visible keys, the cached ones
// then the block's, go to the simdgroups in turn; a simdgroup reads each of its keys and values once
// for the group's heads, keeping an online softmax a head over its share, lane l holding values 4 l
// to 4 l + 3. The shares are merged
// head by head in simdgroup order at the end, so a row's sums depend on its key count alone.
// Threadgroup memory: each simdgroup's maximum, sum and values for one head at a time.
kernel void dflash_attn(
        constant magma_kargs_df_attn & args,
        device const float * q,
        device const half  * kc,
        device const half  * vc,
        device const half  * kb,
        device const half  * vb,
        device       float * y,
        threadgroup  float * shm [[threadgroup(0)]],
        uint2  tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const int D = MAGMA_DF_HEAD, NSG = MAGMA_DF_ATTN_NSG, G = MAGMA_DF_ATTN_GROUP;
    const int h0 = tg.x*G, r = tg.y, kvh = h0/(args.n_q/args.n_kv);
    const int lo = max(args.first, args.n_ctx + r + 1 - args.window), n_c = max(0, args.n_ctx - lo);
    const int n_keys = n_c + r + 1;
    float4 qv[G], acc[G];
    float m[G], l[G];
    for (int g = 0; g < G; g++) {
        qv[g] = *((device const float4 *) (q + ((uint64_t) r*args.n_q + h0 + g)*D) + lane)*args.scale;
        acc[g] = 0.0f;
        m[g] = -FLT_MAX/2;  // no infinity under fast math
        l[g] = 0.0f;
    }
    for (int j = sg; j < n_keys; j += NSG) {
        const uint64_t at = j < n_c ? ((uint64_t) ((uint) (lo + j) % (uint) args.slots)*args.n_kv + kvh)*D
                                    : ((uint64_t) (j - n_c)*args.n_kv + kvh)*D;
        device const half * kp = j < n_c ? kc + at : kb + at;
        device const half * vp = j < n_c ? vc + at : vb + at;
        const float4 kv = float4(*((device const half4 *) kp + lane));
        const float4 vv = float4(*((device const half4 *) vp + lane));
        for (int g = 0; g < G; g++) {
            const float s = simd_sum(dot(qv[g], kv));
            const float m1 = max(m[g], s), corr = exp(m[g] - m1), p = exp(s - m1);
            l[g] = l[g]*corr + p;
            acc[g] = acc[g]*corr + p*vv;
            m[g] = m1;
        }
    }
    threadgroup float * sm = shm;
    threadgroup float * sl = shm + NSG;
    threadgroup float * sa = shm + 2*NSG;
    for (int g = 0; g < G; g++) {
        if (lane == 0) {
            sm[sg] = m[g];
            sl[sg] = l[g];
        }
        *((threadgroup float4 *) (sa + sg*D) + lane) = acc[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < D) {
            // sm[0] is finite: key 0 goes to simdgroup 0 and every row sees at least itself.
            float M = sm[0];
            for (int s = 1; s < NSG; s++) M = max(M, sm[s]);
            float L = 0.0f, o = 0.0f;
            for (int s = 0; s < NSG; s++) {
                const float e = exp(sm[s] - M);  // 0 for a simdgroup with no keys
                L += sl[s]*e;
                o += sa[s*D + tid]*e;
            }
            y[((uint64_t) r*args.n_q + h0 + g)*D + tid] = o/L;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
