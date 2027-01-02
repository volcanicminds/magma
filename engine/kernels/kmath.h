// Math helpers every kernel file shares, Metal only: gpu.m puts the headers before all the .metal
// files, so a helper here is seen by each of them, whatever their order.
#ifndef MAGMA_KMATH_H
#define MAGMA_KMATH_H

#if !defined(__METAL_VERSION__)
#error "kmath.h is for the Metal kernels only"
#endif

#include <metal_stdlib>

// 1 / (1 + exp(-x)) without forming exp of a positive number, so it stays finite.
static inline float sigmoid(float x) {
    const float e = metal::exp(-metal::fabs(x));
    return x >= 0.0f ? 1.0f/(1.0f + e) : e/(1.0f + e);
}

// The elements of an 8x8 simdgroup matrix a lane holds in its registers: (fm, fn) and (fm, fn + 1). The
// layout is observed, not documented: selftest_mma checks it on the device.
static inline ushort mma_row(ushort lane) { return ((lane >> 2) & 4) | ((lane >> 1) & 3); }
static inline ushort mma_col(ushort lane) { return (((lane >> 2) & 2) << 1) | ((lane & 1) << 1); }

// What a threadgroup of a decode step's routed experts computes: a run of moe_runs' list, its pairs' last
// one repeated to NQ, and its expert's slot, which the kernel looks up.
template <short NQ>
struct moe_job {
    int expert, slot, n;
    int at[NQ];
};
template <short NQ>
static inline moe_job<NQ> moe_run_take(device const magma_moe_run & r) {
    moe_job<NQ> j;
    j.expert = r.expert, j.n = r.n;
    _Pragma("clang loop unroll(full)") for (short q = 0; q < NQ; q++) j.at[q] = r.at[metal::min((int) q, j.n - 1)];
    return j;
}
// The pair simdgroup sg writes, below n.
template <short NQ>
static inline int moe_job_at(thread const moe_job<NQ> & j, ushort sg) {
    return j.at[metal::min((short) sg, (short) (NQ - 1))];
}

#endif
