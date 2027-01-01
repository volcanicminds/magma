#include "exl3.h"

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "quant.h"
#include "safetensors.h"

#define TILE 16u
#define TILE_BYTES(bits) (32u * (bits))
#define MCG 0xCBAC1FEDu  // the codebook's multiplier, stored with every matrix
#define MAX_FILES 256u

const char *const magma_exl3_suffix[MAGMA_EXL3_N] = {
    [MAGMA_EXL3_GATE] = "ffn_gate_exps.weight",
    [MAGMA_EXL3_UP] = "ffn_up_exps.weight",
    [MAGMA_EXL3_DOWN] = "ffn_down_exps.weight",
    [MAGMA_EXL3_SU] = "ffn_exl3_in.weight",
    [MAGMA_EXL3_SV_GATE] = "ffn_exl3_gate_out.weight",
    [MAGMA_EXL3_SV_UP] = "ffn_exl3_up_out.weight",
    [MAGMA_EXL3_SU_DOWN] = "ffn_exl3_down_in.weight",
    [MAGMA_EXL3_SV_DOWN] = "ffn_exl3_down_out.weight",
};
const char *const magma_b3_suffix[MAGMA_B3_N] = {
    [MAGMA_B3_IDS] = "ffn_exl3_b3_ids.weight",
    [MAGMA_B3_GATE] = "ffn_exl3_b3_gate.weight",
    [MAGMA_B3_UP] = "ffn_exl3_b3_up.weight",
    [MAGMA_B3_DOWN] = "ffn_exl3_b3_down.weight",
    [MAGMA_B3_SCALES] = "ffn_exl3_b3_scales.weight",
};

uint32_t magma_exl3_bits(uint32_t type) { return type == MAGMA_T_EXL3 ? 2 : type == MAGMA_T_EXL3_3 ? 3 : 0; }
uint32_t magma_exl3_type(uint32_t bits) { return bits == 3 ? MAGMA_T_EXL3_3 : MAGMA_T_EXL3; }

uint32_t magma_exl3_shape(const magma_exl3_dims *d, int k, uint64_t ne[4]) {
    const int wide = k == MAGMA_EXL3_GATE || k == MAGMA_EXL3_UP || k == MAGMA_EXL3_SU || k == MAGMA_EXL3_SV_DOWN;
    ne[0] = wide ? d->n_embd : d->n_ff;
    ne[1] = ne[2] = ne[3] = 1;
    if (k == MAGMA_EXL3_SU) return 1;
    if (k > MAGMA_EXL3_DOWN) {
        ne[1] = d->n_expert;
        return 2;
    }
    ne[1] = wide ? d->n_ff : d->n_embd;
    ne[2] = d->n_expert;
    return 3;
}

struct magma_exl3 {
    magma_safetensors *f;
    size_t n;
};

magma_exl3 *magma_exl3_open(const char *dir, char *err, size_t err_len) {
    magma_exl3 *x = calloc(1, sizeof *x);
    if (!x || !(x->f = calloc(MAX_FILES, sizeof *x->f))) {
        magma_errf(err, err_len, "out of memory");
        magma_exl3_close(x);
        return NULL;
    }
    DIR *d = opendir(dir);
    if (!d) {
        magma_errf(err, err_len, "%s: %s", dir, strerror(errno));
        magma_exl3_close(x);
        return NULL;
    }
    int bad = 0;
    for (const struct dirent *e; !bad && (e = readdir(d));) {
        static const char ext[] = ".safetensors";
        const size_t len = strlen(e->d_name), n_ext = sizeof ext - 1;
        char path[PATH_MAX];
        // A name with a dot first is no part of the model: macOS leaves "._<name>" beside a file on other disks.
        if (e->d_name[0] == '.' || len <= n_ext || strcmp(e->d_name + len - n_ext, ext) != 0) continue;
        if (x->n == MAX_FILES || snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >= (int)sizeof path) {
            magma_errf(err, err_len, "%s: more than %u safetensors files, or a path too long", dir, MAX_FILES);
            bad = 1;
        } else if (!(bad = magma_st_open(&x->f[x->n], path, err, err_len) != 0))
            x->n++;
    }
    closedir(d);
    if (!bad && x->n == 0) {
        magma_errf(err, err_len, "%s: no safetensors file in it", dir);
        bad = 1;
    }
    if (bad) {
        magma_exl3_close(x);
        return NULL;
    }
    return x;
}

void magma_exl3_close(magma_exl3 *x) {
    if (!x) return;
    for (size_t i = 0; x->f && i < x->n; i++) magma_st_close(&x->f[i]);
    free(x->f);
    free(x);
}

// A part of expert e's matrix proj, MAGMA_PROJ_* and so MAGMA_EXL3_GATE to MAGMA_EXL3_DOWN; NULL without it.
static const magma_st_tensor *part(const magma_exl3 *x, uint32_t il, uint32_t e, int proj, const char *what) {
    static const char *const names[] = {"gate", "up", "down"};
    char name[128];
    snprintf(name, sizeof name, "model.language_model.layers.%u.mlp.experts.%u.%s_proj.%s", il, e, names[proj], what);
    for (size_t i = 0; i < x->n; i++) {
        const magma_st_tensor *t = magma_st_find(&x->f[i], name);
        if (t) return t;
    }
    return NULL;
}

int magma_exl3_check(const magma_exl3 *x, uint32_t il, const magma_exl3_dims *d, char *err, size_t err_len) {
    if (!d->n_embd || !d->n_ff || !d->n_expert || d->n_embd % MAGMA_EXL3_BLOCK || d->n_ff % MAGMA_EXL3_BLOCK) {
        magma_errf(err, err_len, "layer %u: %u by %u experts, not multiples of %d", il, d->n_embd, d->n_ff,
                   MAGMA_EXL3_BLOCK);
        return -1;
    }
    const magma_st_tensor *su0 = NULL;
    uint32_t bits = 0;  // of the first matrix, and so of all
    for (uint32_t e = 0; e < d->n_expert; e++)
        for (int p = MAGMA_EXL3_GATE; p <= MAGMA_EXL3_DOWN; p++) {
            const uint32_t in = p == MAGMA_EXL3_DOWN ? d->n_ff : d->n_embd, out = p == MAGMA_EXL3_DOWN ? d->n_embd : d->n_ff;
            const magma_st_tensor *tr = part(x, il, e, p, "trellis"), *su = part(x, il, e, p, "suh"),
                                  *sv = part(x, il, e, p, "svh"), *mcg = part(x, il, e, p, "mcg");
            const char *const proj = magma_exl3_suffix[p];
            if (!tr || !su || !sv) {
                magma_errf(err, err_len, "layer %u, expert %u, %s: its codes or scales are in none of the folder's files",
                           il, e, proj);
                return -1;
            }
            // The multiplier tells this codebook, whose matrices alone carry it, from the format's older one.
            uint32_t m = 0;
            if (mcg && mcg->size == 4) memcpy(&m, mcg->p, 4);
            if (m != MCG) {
                magma_errf(err, err_len, "layer %u, expert %u, %s: not of the mcg codebook, the only one read", il, e, proj);
                return -1;
            }
            if (!bits) bits = tr->n_dims == 3 && tr->shape[2] == TILE_BYTES(3) / 2 ? 3 : 2;
            if (strcmp(tr->dtype, "I16") || tr->n_dims != 3 || tr->shape[0] != in / TILE || tr->shape[1] != out / TILE ||
                tr->shape[2] != TILE_BYTES(bits) / 2 || strcmp(su->dtype, "F16") || su->size != 2ull * in ||
                strcmp(sv->dtype, "F16") || sv->size != 2ull * out) {
                magma_errf(err, err_len, "layer %u, expert %u, %s: not %u by %u at %s with F16 scales", il, e, proj, in, out,
                           e || p ? "the bits of the layer's first" : "2 or 3 bits");
                return -1;
            }
            if (p == MAGMA_EXL3_DOWN) continue;
            if (!su0) su0 = su;
            if (memcmp(su->p, su0->p, su->size) != 0) {
                magma_errf(err, err_len, "layer %u, expert %u, %s: input scales of its own; one a layer is read", il, e, proj);
                return -1;
            }
        }
    return (int)bits;
}

int magma_exl3_read(const magma_exl3 *x, uint32_t il, const magma_exl3_dims *d, int k, uint64_t off, uint64_t n,
                    uint8_t *buf) {
    static const struct {
        int proj;
        const char *what;
    } from[MAGMA_EXL3_N] = {
        [MAGMA_EXL3_GATE] = {MAGMA_EXL3_GATE, "trellis"}, [MAGMA_EXL3_UP] = {MAGMA_EXL3_UP, "trellis"},
        [MAGMA_EXL3_DOWN] = {MAGMA_EXL3_DOWN, "trellis"}, [MAGMA_EXL3_SU] = {MAGMA_EXL3_GATE, "suh"},
        [MAGMA_EXL3_SV_GATE] = {MAGMA_EXL3_GATE, "svh"},  [MAGMA_EXL3_SV_UP] = {MAGMA_EXL3_UP, "svh"},
        [MAGMA_EXL3_SU_DOWN] = {MAGMA_EXL3_DOWN, "suh"},  [MAGMA_EXL3_SV_DOWN] = {MAGMA_EXL3_DOWN, "svh"},
    };
    uint64_t ne[4];
    magma_exl3_shape(d, k, ne);
    const int codes = k <= MAGMA_EXL3_DOWN;
    const uint64_t each = part(x, il, 0, from[k].proj, from[k].what)->size;  // an expert's bytes
    const uint32_t cols = (uint32_t)(ne[0] / TILE), rows = (uint32_t)(ne[1] / TILE);
    const size_t tile = codes ? each / cols / rows : 0;
    uint8_t *tiles = codes ? malloc(each) : NULL;
    if (codes && !tiles) return -1;
    for (uint64_t e = off / each; n > 0; e++) {
        const uint8_t *src = part(x, il, (uint32_t)e, from[k].proj, from[k].what)->p;
        if (codes) {  // the file's tiles lie by inputs, then by outputs
            for (uint32_t i = 0; i < cols; i++)
                for (uint32_t o = 0; o < rows; o++)
                    memcpy(tiles + ((uint64_t)o * cols + i) * tile, src + ((uint64_t)i * rows + o) * tile, tile);
            src = tiles;
        }
        const uint64_t at = off - e * each, take = each - at < n ? each - at : n;
        memcpy(buf, src + at, take);
        buf += take;
        off += take;
        n -= take;
    }
    free(tiles);
    return 0;
}

static void rotate(float *v, uint32_t n) {
    for (uint32_t b = 0; b < n; b += MAGMA_EXL3_BLOCK, v += MAGMA_EXL3_BLOCK) {
        for (uint32_t m = 1; m < MAGMA_EXL3_BLOCK; m <<= 1)
            for (uint32_t i = 0; i < MAGMA_EXL3_BLOCK; i++)
                if (!(i & m)) {
                    const float a = v[i], c = v[i | m];
                    v[i] = a + c;
                    v[i | m] = a - c;
                }
        for (uint32_t i = 0; i < MAGMA_EXL3_BLOCK; i++) v[i] *= sqrtf(1.0f / MAGMA_EXL3_BLOCK);
    }
}

// The 256 values of a tile, v[output][input]. Of a stream's 8 weights in a row, 4 inputs r, r + 1, r + 8
// and r + 9 of output c, then the same of c + 8; r goes by 2 to 6, then c by one.
static void tile_values(const uint8_t *tile, uint32_t bits_w, float v[TILE][TILE]) {
    uint32_t w[TILE_BYTES(3) / 4];
    const uint32_t n = TILE_BYTES(bits_w) / 4;
    memcpy(w, tile, 4 * n);
    for (uint32_t t = 0; t < TILE * TILE; t++) {
        const uint32_t end = bits_w * (t + 1) + 32 * n, a = end - 16;
        const uint64_t two = (uint64_t)w[a / 32 % n] << 32 | w[(a / 32 + 1) % n];
        const uint32_t bits = (((uint32_t)(two >> (48 - a % 32)) & 0xffff) * MCG & 0x8fff8fffu) ^ 0x3b603b60u;
        _Float16 half[2];
        memcpy(half, &bits, sizeof half);
        const uint32_t g = t / 8, k = t % 8, in = 2 * (g % 4) + (k & 1) + 8 * (k >> 1 & 1);
        v[g / 4 + 8 * (k >> 2)][in] = (float)(_Float16)(half[0] + half[1]);
    }
}

int magma_exl3_matvec(const uint8_t *codes, uint32_t bits, const uint8_t *su, const uint8_t *sv, uint32_t ncols,
                      uint32_t nrows, const float *x, float *y) {
    float *in = malloc(ncols * sizeof *in);
    if (!in) return -1;
    for (uint32_t i = 0; i < ncols; i++) in[i] = x[i] * magma_f16(su + 2 * i);
    rotate(in, ncols);
    for (uint32_t o = 0; o < nrows; o += TILE) {
        double sum[TILE] = {0};
        for (uint32_t i = 0; i < ncols; i += TILE, codes += TILE_BYTES(bits)) {
            float v[TILE][TILE];
            tile_values(codes, bits, v);
            for (uint32_t r = 0; r < TILE; r++)
                for (uint32_t c = 0; c < TILE; c++) sum[r] += (double)v[r][c] * in[i + c];
        }
        for (uint32_t r = 0; r < TILE; r++) y[o + r] = (float)sum[r];
    }
    free(in);
    rotate(y, nrows);
    for (uint32_t o = 0; o < nrows; o++) y[o] *= magma_f16(sv + 2 * o);
    return 0;
}
