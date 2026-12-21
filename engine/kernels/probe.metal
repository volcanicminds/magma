#include <metal_stdlib>
using namespace metal;

// Copies 16 bytes from each offset of a weight buffer, so the host can check that every tensor's
// buffer and offset hold the tensor's bytes. Reads only: weight buffers wrap a read-only mapping.
kernel void probe_bytes(constant uint &n            [[buffer(0)]],
                        device const uchar *src     [[buffer(1)]],
                        device const ulong *offsets [[buffer(2)]],
                        device uchar *dst           [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < n * 16) dst[i] = src[offsets[i / 16] + i % 16];
}
