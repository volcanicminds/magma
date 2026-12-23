// Ported from llama.cpp's ggml/src/ggml-quants.c (dequantize_row_*) at commit
// d7b28968306207fd176e7ff10796ccb6be607865, with the block layouts of ggml-common.h read by byte
// offset. The arithmetic keeps ggml's order of operations; the decoded rows equal gguf-py's
// numpy decoding bit for bit. The activation rounding follows quantize_row_q8_K_ref
// (ggml-quants.c) and the ARM quantize_row_q8_0 (ggml-cpu/arch/arm/quants.c).
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "quant.h"

#include <math.h>
#include <string.h>

#include "gguf.h"
#include "iq1_iq2_tables.h"
#include "iq_tables.h"

#define QK_K 256

float magma_f16(const uint8_t *p) {
    _Float16 h;
    memcpy(&h, p, sizeof h);
    return (float)h;
}

static uint16_t u16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

static uint32_t u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void q8_0(const uint8_t *b, float *y) {  // 34 bytes: d, qs[32]
    const float d = magma_f16(b);
    const int8_t *qs = (const int8_t *)(b + 2);
    for (int j = 0; j < 32; ++j) y[j] = qs[j] * d;
}

// Q4_0, the type of the MTP layers, ported from dequantize_row_q4_0 at commit
// d7b2896 (ggml-quants.c).
static void q4_0(const uint8_t *b, float *y) {  // 18 bytes: d, qs[16]
    const float d = magma_f16(b);
    const uint8_t *qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j + 0] = ((qs[j] & 0x0F) - 8) * d;
        y[j + 16] = ((qs[j] >> 4) - 8) * d;
    }
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

static void q4_k(const uint8_t *b, float *y) {  // 144 bytes: d, dmin, scales[12], qs[128]
    const float d = magma_f16(b), min = magma_f16(b + 2);
    const uint8_t *scales = b + 4, *q = b + 16;
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < QK_K; j += 64) {
        get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = min * m;
        get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

static void q5_k(const uint8_t *b, float *y) {  // 176 bytes: d, dmin, scales[12], qh[32], qs[128]
    const float d = magma_f16(b), min = magma_f16(b + 2);
    const uint8_t *scales = b + 4, *qh = b + 16, *ql = b + 48;
    int is = 0;
    uint8_t sc, m, u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = min * m;
        get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t)(u1 << 2);
        u2 = (uint8_t)(u2 << 2);
    }
}

static void q6_k(const uint8_t *b, float *y) {  // 210 bytes: ql[128], qh[64], scales[16], d
    const float d = magma_f16(b + 208);
    const uint8_t *ql = b, *qh = b + 128;
    const int8_t *sc = (const int8_t *)(b + 192);
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

static void iq2_xs(const uint8_t *b, float *y) {  // 74 bytes: d, qs[32] (uint16), scales[8]
    const float d = magma_f16(b);
    const uint8_t *qs = b + 2, *scales = b + 66;
    float db[2];
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = u16(qs + 2 * (4 * ib32 + l));
            const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (q & 511));
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

static void iq3_xxs(const uint8_t *b, float *y) {  // 98 bytes: d, qs[64], scales_and_signs[32]
    const float d = magma_f16(b);
    const uint8_t *qs = b + 2, *scales_and_signs = b + 2 + QK_K / 4;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        const uint32_t aux32 = u32(scales_and_signs + 4 * ib32);
        const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
            const uint8_t *grid1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t *grid2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

// One half of an IQ3_S group of 64: 32 values from 8 grid pairs, high index bits in qh_byte.
static float *iq3_s_half(float *y, float db, const uint8_t *qs, uint8_t qh_byte, const uint8_t *signs) {
    for (int l = 0; l < 4; ++l) {
        const uint8_t *grid1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh_byte << (8 - 2 * l)) & 256)));
        const uint8_t *grid2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh_byte << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = db * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
            y[j + 4] = db * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
        y += 8;
    }
    return y;
}

static void iq3_s(const uint8_t *b, float *y) {  // 110 bytes: d, qs[64], qh[8], signs[32], scales[4]
    const float d = magma_f16(b);
    const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        const float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf));
        const float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
        y = iq3_s_half(y, db1, qs, qh[0], signs);
        qs += 8;
        signs += 4;
        y = iq3_s_half(y, db2, qs, qh[1], signs);
        qs += 8;
        signs += 4;
        qh += 2;
    }
}

// The type of some of QUASAR's experts, ported from dequantize_row_q2_K at commit d7b2896 (ggml-quants.c).
static void q2_k(const uint8_t *b, float *y) {  // 84 bytes: scales[16], qs[64], d, dmin
    const uint8_t *sc = b, *q = b + 16;
    const float d = magma_f16(b + 80), min = magma_f16(b + 82);
    for (int n = 0; n < QK_K; n += 128) {
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                const float dl = d * (*sc & 0xF), ml = min * (*sc >> 4);
                sc++;
                for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l + 16 * half] >> 2 * j) & 3) - ml;
            }
        }
        q += 32;
    }
}

// The four types of GSQ-RCO's experts not decoded above, ported from
// dequantize_row_iq2_xxs, _iq2_s, _iq1_s and _iq1_m at commit d7b2896 (ggml-quants.c).
static void iq2_xxs(const uint8_t *b, float *y) {  // 66 bytes: d, qs[32] (uint16)
    const float d = magma_f16(b);
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        const uint8_t *aux8 = b + 2 + 8 * ib32;  // aux32[0], the four grid indices
        const uint32_t aux32_1 = u32(aux8 + 4);
        const float db = d * (0.5f + (aux32_1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
            const uint8_t signs = ksigns_iq2xs[(aux32_1 >> 7 * l) & 127];
            for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

static void iq2_s(const uint8_t *b, float *y) {  // 82 bytes: d, qs[64], qh[8], scales[8]
    const float d = magma_f16(b);
    const uint8_t *qs = b + 2, *qh = b + 66, *scales = b + 74;
    const uint8_t *signs = qs + QK_K / 8;
    float db[2];
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint8_t *grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
            for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

static void iq1_s(const uint8_t *b, float *y) {  // 50 bytes: d, qs[32], qh[8] (uint16)
    const float d = magma_f16(b);
    const uint8_t *qs = b + 2, *qh_bytes = b + 34;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const uint16_t qh = u16(qh_bytes + 2 * ib);
        const float dl = d * (2 * ((qh >> 12) & 7) + 1);
        const float delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const int8_t *grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
            for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
            y += 8;
        }
        qs += 4;
    }
}

static void iq1_m(const uint8_t *b, float *y) {  // 56 bytes: qs[32], qh[16], scales[8] (four uint16)
    const uint8_t *qs = b, *qh = b + 32, *scales = b + 48;
    uint16_t sc[4];
    for (int k = 0; k < 4; ++k) sc[k] = u16(scales + 2 * k);
    // iq1m_scale_t: the block's fp16 scale is the top nibble of each of the four words.
    const uint16_t scale = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const uint8_t scale_bytes[2] = { (uint8_t)(scale & 0xff), (uint8_t)(scale >> 8) };
    const float d = magma_f16(scale_bytes);
    float delta[4];
    uint16_t idx[4];
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
        idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
        idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
        idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
        delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const int8_t *grid = (const int8_t *)(iq1s_grid + idx[l]);
            const float dl = l < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

// The four types of Qwen4, ported from dequantize_row_iq4_nl, _iq4_xs and
// ggml_fp16_to_fp32_row, ggml_bf16_to_fp32_row at upstream commit fac2b15 (ggml-quants.c, ggml.c).
static const int8_t kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static void iq4_nl(const uint8_t *b, float *y) {  // 18 bytes: d, qs[16]
    const float d = magma_f16(b);
    const uint8_t *qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j + 0] = d * kvalues_iq4nl[qs[j] & 0xf];
        y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
    }
}

static void iq4_xs(const uint8_t *b, float *y) {  // 136 bytes: d, scales_h, scales_l[4], qs[128]
    const float d = magma_f16(b);
    const uint16_t scales_h = u16(b + 2);
    const uint8_t *scales_l = b + 4, *qs = b + 8;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
        const float dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
        }
        y += 32;
        qs += 16;
    }
}

static void f16(const uint8_t *b, float *y) { *y = magma_f16(b); }

static void bf16(const uint8_t *b, float *y) {
    const uint32_t bits = (uint32_t)u16(b) << 16;
    memcpy(y, &bits, sizeof *y);
}

typedef void (*block_fn)(const uint8_t *, float *);

static block_fn decoder(uint32_t type) {
    switch (type) {
    case MAGMA_T_F16: return f16;
    case MAGMA_T_BF16: return bf16;
    case MAGMA_T_IQ4_NL: return iq4_nl;
    case MAGMA_T_IQ4_XS: return iq4_xs;
    case MAGMA_T_Q8_0: return q8_0;
    case MAGMA_T_Q4_0: return q4_0;
    case MAGMA_T_Q2_K: return q2_k;
    case MAGMA_T_Q4_K: return q4_k;
    case MAGMA_T_Q5_K: return q5_k;
    case MAGMA_T_Q6_K: return q6_k;
    case MAGMA_T_IQ2_XXS: return iq2_xxs;
    case MAGMA_T_IQ2_XS: return iq2_xs;
    case MAGMA_T_IQ2_S: return iq2_s;
    case MAGMA_T_IQ1_S: return iq1_s;
    case MAGMA_T_IQ1_M: return iq1_m;
    case MAGMA_T_IQ3_XXS: return iq3_xxs;
    case MAGMA_T_IQ3_S: return iq3_s;
    default: return NULL;  // F32 is copied; every other type is refused
    }
}

int magma_dequant_ok(uint32_t type) { return type == MAGMA_T_F32 || decoder(type) != NULL; }

int magma_dequant(uint32_t type, const void *src, float *dst, uint64_t n) {
    uint32_t block, bytes;
    if (!magma_dequant_ok(type) || !magma_type_block(type, &block, &bytes) || n % block != 0) return -1;
    if (type == MAGMA_T_F32) {
        memcpy(dst, src, n * sizeof(float));
        return 0;
    }
    const block_fn fn = decoder(type);
    const uint8_t *b = src;
    for (uint64_t i = 0; i < n / block; i++) fn(b + i * bytes, dst + i * block);
    return 0;
}

// As ggml-cpu's ARM quantize_row_q8_0: d = amax / 127 kept as fp16, q = x / d rounded half to even.
static void act_q8_0(const float *x, float *y) {
    float amax = 0;
    for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[j]));
    const float d = amax / 127;
    const float id = d ? 1.0f / d : 0.0f;
    const float dh = (float)(_Float16)d;
    for (int j = 0; j < 32; j++) y[j] = dh * rintf(x[j] * id);
}

// As quantize_row_q8_K_ref: the scale comes from the value of largest magnitude, sign included,
// so that value maps to -127; q is clamped at 127 and d = 1 / iscale stays f32.
static void act_q8_k(const float *x, float *y) {
    float max = 0, amax = 0;
    for (int j = 0; j < 256; j++) {
        const float ax = fabsf(x[j]);
        if (ax > amax) {
            amax = ax;
            max = x[j];
        }
    }
    if (!amax) {
        memset(y, 0, 256 * sizeof(float));
        return;
    }
    const float iscale = -127.f / max;
    const float d = 1 / iscale;
    for (int j = 0; j < 256; j++) y[j] = d * fminf(127.f, rintf(iscale * x[j]));
}

// As ggml_compute_fp32_to_bf16 (ggml-impl.h at fac2b15): round to nearest even, NaN made quiet.
float magma_bf16_round(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    const uint32_t h = (u & 0x7fffffff) > 0x7f800000 ? (u >> 16) | 64 : (u + (0x7fff + ((u >> 16) & 1))) >> 16;
    const uint32_t bits = h << 16;
    float r;
    memcpy(&r, &bits, sizeof r);
    return r;
}

int64_t magma_f32_to_bf16(const void *src, uint64_t n, uint16_t *dst, char *err, size_t err_len) {
    int64_t inexact = 0;
    for (uint64_t i = 0; i < n; i++) {
        float v;
        memcpy(&v, (const char *)src + i * sizeof v, sizeof v);
        const float r = magma_bf16_round(v);
        if (!isfinite(r)) {
            magma_errf(err, err_len, "value %llu, %g, is not finite in BF16", (unsigned long long)i, (double)v);
            return -1;
        }
        uint32_t bits;
        memcpy(&bits, &r, sizeof bits);
        dst[i] = (uint16_t)(bits >> 16);
        inexact += r != v;
    }
    return inexact;
}

static void act_bf16(const float *x, float *y) { *y = magma_bf16_round(*x); }

int magma_act_like_llama_cpu(uint32_t weight_type, const float *x, float *y, uint64_t n) {
    void (*fn)(const float *, float *);
    uint32_t block;
    switch (weight_type) {
    case MAGMA_T_F32:
    case MAGMA_T_F16:  // ggml-cpu's F16 dot product takes f32 activations (vec_dot_type at fac2b15)
        memcpy(y, x, n * sizeof(float));
        return 0;
    case MAGMA_T_BF16: fn = act_bf16; block = 1; break;
    case MAGMA_T_Q8_0:
    case MAGMA_T_Q4_0:
    case MAGMA_T_IQ4_NL: fn = act_q8_0; block = 32; break;
    case MAGMA_T_IQ4_XS:
    case MAGMA_T_Q2_K:
    case MAGMA_T_Q4_K:
    case MAGMA_T_Q5_K:
    case MAGMA_T_Q6_K:
    case MAGMA_T_IQ2_XXS:
    case MAGMA_T_IQ2_XS:
    case MAGMA_T_IQ2_S:
    case MAGMA_T_IQ1_S:
    case MAGMA_T_IQ1_M:
    case MAGMA_T_IQ3_XXS:
    case MAGMA_T_IQ3_S: fn = act_q8_k; block = 256; break;
    default: return -1;  // a type without its activation format here
    }
    if (n % block != 0) return -1;
    for (uint64_t i = 0; i < n / block; i++) fn(x + i * block, y + i * block);
    return 0;
}
