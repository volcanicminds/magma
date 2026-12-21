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

#endif
