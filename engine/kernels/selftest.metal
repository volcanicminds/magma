#include <metal_stdlib>
using namespace metal;

// Build self test: c = a + 2 b. Doubling is exact in f32, so the GPU must match the CPU bit for bit
// whether or not the compiler fuses the multiply and add.
kernel void selftest_axpy(constant uint &n      [[buffer(0)]],
                          device const float *a [[buffer(1)]],
                          device const float *b [[buffer(2)]],
                          device float *c       [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < n) c[i] = a[i] + 2.0f * b[i];
}

// One 8x8 simdgroup product a simdgroup, D = A B + C with A in half and B, C, D in float, as the
// register tile (rtile.metal) runs it: case s reads a[64 s], b[64 s], c[64 s] row major and writes
// d[64 s]. A lane holds elements (fm, fn) and (fm, fn + 1), the tile's lane map. The host checks the
// GPU's own order of the 8 products against its emulation, which a 1-vector path must reproduce.
kernel void selftest_mma(constant uint &n      [[buffer(0)]],
                         device const half *a  [[buffer(1)]],
                         device const float *b [[buffer(2)]],
                         device const float *c [[buffer(3)]],
                         device float *d       [[buffer(4)]],
                         uint i [[thread_position_in_grid]],
                         ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = i / 32;
    if (s >= n) return;
    const ushort fm = ((tiisg >> 2) & 4) | ((tiisg >> 1) & 3);
    const ushort fn = (((tiisg >> 2) & 2) << 1) | ((tiisg & 1) << 1);
    const uint o = 64 * s + 8 * fm + fn;
    simdgroup_matrix<half, 8, 8> A;
    simdgroup_matrix<float, 8, 8> B, C, D;
    A.thread_elements()[0] = a[o];
    A.thread_elements()[1] = a[o + 1];
    B.thread_elements()[0] = b[o];
    B.thread_elements()[1] = b[o + 1];
    C.thread_elements()[0] = c[o];
    C.thread_elements()[1] = c[o + 1];
    simdgroup_multiply_accumulate(D, A, B, C);
    d[o] = D.thread_elements()[0];
    d[o + 1] = D.thread_elements()[1];
}
