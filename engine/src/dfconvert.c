// The Q4_K quantization follows make_qkx2_quants and quantize_row_q4_K_ref of llama.cpp d7b2896
// (ggml/src/ggml-quants.c, MIT).
#include "dfconvert.h"

#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bytes.h"
#include "fileio.h"
#include "gguf.h"
#include "json.h"
#include "quant.h"

#define ARCH "dflash2"
#define ALIGN 32u
#define QK_K 256
#define Q4_K_BYTES 144
#define ROWS_A_TASK 16
#define MAX_TARGETS 16
#define MAX_LAYERS 64
#define MAX_TENSORS (MAX_TARGETS + 5 + 14 * MAX_LAYERS)

// Eight floats at once; a sum over a sub-block's 32 keeps eight running sums and adds them in pairs, so
// the result is the same to the bit on every run and on every build.
typedef float f8 __attribute__((ext_vector_type(8)));

static float sum32(const f8 v[4]) {
    const f8 r = v[0] + v[1] + v[2] + v[3];
    return ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
}

static f8 levels(f8 x, float iscale, float mn) {
    const f8 l = __builtin_elementwise_roundeven(iscale * (x - mn));
    return __builtin_elementwise_min(__builtin_elementwise_max(l, (f8)0.0f), (f8)15.0f);
}

// make_qkx2_quants for one sub-block: weights av_x + |x|, 21 scales tried, each refitted by least
// squares, the least weighted squared error kept. min is given back negated, as Q4_K stores it.
static void fit32(const f8 x[4], float *scale_out, float *min_out) {
    f8 w[4], t[4];
    for (int k = 0; k < 4; k++) t[k] = x[k] * x[k];
    const float av = sqrtf(sum32(t) / 32.0f);
    float mn = 0.0f, mx = -INFINITY;
    for (int k = 0; k < 4; k++) {
        w[k] = av + __builtin_elementwise_abs(x[k]);
        mn = fminf(mn, __builtin_reduce_min(x[k]));
        mx = fmaxf(mx, __builtin_reduce_max(x[k]));
    }
    if (mx == mn) {
        *scale_out = 0.0f;
        *min_out = -mn;
        return;
    }
    const float rng = mx - mn, sum_w = sum32(w);
    f8 wx[4];
    for (int k = 0; k < 4; k++) wx[k] = w[k] * x[k];
    const float sum_x = sum32(wx), iscale = 15.0f / rng;
    float scale = 1.0f / iscale, best_min = mn;
    for (int k = 0; k < 4; k++) {
        const f8 e = scale * levels(x[k], iscale, mn) + mn - x[k];
        t[k] = w[k] * (e * e);
    }
    float best = sum32(t);
    for (int step = 0; step <= 20; step++) {
        const float isc = (-1.0f + 0.1f * (float)step + 15.0f) / rng;
        f8 l[4], wl[4];
        for (int k = 0; k < 4; k++) {
            l[k] = levels(x[k], isc, mn);
            wl[k] = w[k] * l[k];
        }
        const float sum_l = sum32(wl);
        for (int k = 0; k < 4; k++) t[k] = wl[k] * l[k];
        const float sum_l2 = sum32(t);
        for (int k = 0; k < 4; k++) t[k] = wl[k] * x[k];
        const float sum_xl = sum32(t), det = sum_w * sum_l2 - sum_l * sum_l;
        if (!(det > 0.0f)) continue;
        float this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
        float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
        if (this_min > 0.0f) {
            this_min = 0.0f;
            this_scale = sum_xl / sum_l2;
        }
        for (int k = 0; k < 4; k++) {
            const f8 e = this_scale * l[k] + this_min - x[k];
            t[k] = w[k] * (e * e);
        }
        const float err = sum32(t);
        if (err < best) {
            best = err;
            scale = this_scale;
            best_min = this_min;
        }
    }
    *scale_out = scale;
    *min_out = -best_min;
}

void magma_quant_q4_k(const float *x, uint8_t *out) {
    f8 v[8][4];
    memcpy(v, x, sizeof v);
    float scale[8], min[8], max_scale = -INFINITY, max_min = -INFINITY;
    for (int s = 0; s < 8; s++) {
        fit32(v[s], &scale[s], &min[s]);
        max_scale = fmaxf(max_scale, scale[s]);
        max_min = fmaxf(max_min, min[s]);
    }
    const float inv_s = max_scale > 0.0f ? 63.0f / max_scale : 0.0f, inv_m = max_min > 0.0f ? 63.0f / max_min : 0.0f;
    uint8_t ls[8], lm[8];
    for (int s = 0; s < 8; s++) {
        ls[s] = (uint8_t)fminf(rintf(inv_s * scale[s]), 63.0f);
        lm[s] = (uint8_t)fminf(rintf(inv_m * min[s]), 63.0f);
    }
    const _Float16 d = (_Float16)(max_scale / 63.0f), dmin = (_Float16)(max_min / 63.0f);
    memcpy(out, &d, 2);
    memcpy(out + 2, &dmin, 2);
    for (int s = 0; s < 4; s++) {
        out[4 + s] = (uint8_t)(ls[s] | (ls[4 + s] >> 4) << 6);
        out[8 + s] = (uint8_t)(lm[s] | (lm[4 + s] >> 4) << 6);
        out[12 + s] = (uint8_t)((ls[4 + s] & 0xF) | (lm[4 + s] & 0xF) << 4);
    }
    uint8_t q[QK_K];
    for (int s = 0; s < 8; s++) {
        const float dq = (float)d * (float)ls[s], mq = (float)dmin * (float)lm[s];
        for (int i = 0; i < 32; i++) {
            const float l = dq != 0.0f ? rintf((x[32 * s + i] + mq) / dq) : 0.0f;
            q[32 * s + i] = (uint8_t)fminf(fmaxf(l, 0.0f), 15.0f);
        }
    }
    for (int p = 0; p < 4; p++)
        for (int i = 0; i < 32; i++) out[16 + 32 * p + i] = (uint8_t)(q[64 * p + i] | q[64 * p + 32 + i] << 4);
}

static float bf16_f32(uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// The checkpoint: its safetensors file mapped, the header's JSON, which tensors were read.
typedef struct {
    const uint8_t *map;
    size_t len;
    uint64_t base;  // file offset of the data
    magma_json_doc *cfg_doc, *st_doc;
    const magma_json *cfg, *df, *st;
    uint8_t *used;
} ckpt;

typedef struct {
    const uint8_t *p;  // BF16, any alignment
    uint32_t n_dims;
    uint64_t shape[4];
} src;

// Rows of a projection: up to three tensors one under the other, or a tensor's columns.
typedef struct {
    const uint8_t *p;
    uint64_t rows, stride;  // stride in values
} seg;

typedef struct {
    char name[64];
    uint32_t type, n_dims;
    uint64_t ne[4], bytes;
    seg s[3];
} dst;

typedef struct {
    ckpt c;
    dst t[MAX_TENSORS];
    size_t n;
    double worst;
    char worst_name[64];
} conv;

static int open_ckpt(ckpt *c, const char *dir, char *err, size_t err_len) {
    char path[PATH_MAX], why[256];
    size_t len;
    if (snprintf(path, sizeof path, "%s/config.json", dir) >= (int)sizeof path) {
        magma_errf(err, err_len, "%s: the path is too long", dir);
        return -1;
    }
    char *text = magma_file_read(path, 1u << 20, &len, err, err_len);
    if (!text) return -1;
    c->cfg_doc = magma_json_parse(text, len, why, sizeof why);
    free(text);
    if (!c->cfg_doc) {
        magma_errf(err, err_len, "%s: %s", path, why);
        return -1;
    }
    c->cfg = magma_json_root(c->cfg_doc);
    c->df = magma_json_get(c->cfg, "dflash_config");
    if (!c->df || c->df->type != MAGMA_J_OBJECT) {
        magma_errf(err, err_len, "%s: no dflash_config, so not a DFlash 2 drafter's", path);
        return -1;
    }
    if (snprintf(path, sizeof path, "%s/model.safetensors", dir) >= (int)sizeof path) {
        magma_errf(err, err_len, "%s: the path is too long", dir);
        return -1;
    }
    const int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        magma_errf(err, err_len, "%s: %s", path, strerror(errno));
        if (fd >= 0) close(fd);
        return -1;
    }
    c->len = (size_t)st.st_size;
    void *map = c->len > 8 ? mmap(NULL, c->len, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (map == MAP_FAILED) {
        magma_errf(err, err_len, "%s: cannot map it", path);
        return -1;
    }
    c->map = map;
    uint64_t head;
    memcpy(&head, c->map, 8);
    if (head > c->len - 8) {
        magma_errf(err, err_len, "%s: cut, or not a safetensors file", path);
        return -1;
    }
    c->base = 8 + head;
    c->st_doc = magma_json_parse((const char *)c->map + 8, head, why, sizeof why);
    c->st = c->st_doc ? magma_json_root(c->st_doc) : NULL;
    if (!c->st || c->st->type != MAGMA_J_OBJECT) {
        magma_errf(err, err_len, "%s: its header: %s", path, c->st ? "not an object" : why);
        return -1;
    }
    if (!(c->used = calloc(c->st->obj.n + 1, 1))) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    return 0;
}

static void close_ckpt(ckpt *c) {
    if (c->map) munmap((void *)c->map, c->len);
    if (c->cfg_doc) magma_json_free(c->cfg_doc);
    if (c->st_doc) magma_json_free(c->st_doc);
    free(c->used);
}

// What this port implements; a field absent where a value is wanted is refused too.
static int check_config(const ckpt *c, char *err, size_t err_len) {
    enum { W_FALSE, W_TRUE, W_NULL, W_NUM, W_STR };
    const magma_json *rope = magma_json_get(c->cfg, "rope_scaling");
    const struct {
        const magma_json *in;
        const char *key;
        int want;
        double num;
        const char *str;
    } w[] = {{c->cfg, "use_gemma_norm", W_FALSE, 0, "false"},
             {c->cfg, "attention_bias", W_FALSE, 0, "false"},
             {c->cfg, "has_embed_tokens", W_FALSE, 0, "false"},
             {c->cfg, "hidden_act", W_STR, 0, "silu"},
             {c->cfg, "rope_is_neox_style", W_TRUE, 0, "true"},
             {c->cfg, "partial_rotary_factor", W_NUM, 1, "1"},
             {rope, "rope_type", W_STR, 0, "default"},
             {rope, "use_fope", W_FALSE, 0, "false"},
             {c->cfg, "attention_sink_bias", W_FALSE, 0, "false"},
             {c->df, "attention_mode", W_STR, 0, "gqa"},
             {c->df, "conv_kernel_size", W_NUM, 2, "2"},
             {c->df, "output_multiplier", W_NUM, 1, "1"},
             {c->df, "final_logit_softcapping", W_NULL, 0, "null"},
             {c->df, "projector_type", W_NULL, 0, "null"},
             {c->df, "attention_sink_bias", W_FALSE, 0, "false"},
             {c->df, "attention_value_scale", W_NULL, 0, "null"}};
    for (size_t k = 0; k < sizeof w / sizeof w[0]; k++) {
        const magma_json *j = magma_json_get(w[k].in, w[k].key);
        int ok = 0;
        switch (w[k].want) {
        case W_FALSE:
        case W_TRUE:
            ok = j && j->type == MAGMA_J_BOOL && !j->b == (w[k].want == W_FALSE);
            break;
        case W_NULL:
            ok = !j || j->type == MAGMA_J_NULL;
            break;
        case W_NUM:
            ok = j && ((j->type == MAGMA_J_INT && (double)j->i == w[k].num) ||
                       (j->type == MAGMA_J_FLOAT && j->f == w[k].num));
            break;
        case W_STR:
            ok = magma_json_is_string(j, w[k].str);
            break;
        }
        if (!ok) {
            magma_errf(err, err_len, "config.json: %s must be %s, the only one this port implements", w[k].key, w[k].str);
            return -1;
        }
    }
    const magma_json *types = magma_json_get(c->cfg, "layer_types");
    int sliding = types && types->type == MAGMA_J_ARRAY;
    for (size_t k = 0; sliding && k < types->arr.n; k++)
        sliding = magma_json_is_string(types->arr.v[k], "sliding_attention");
    if (!sliding) {
        magma_errf(err, err_len, "config.json: layer_types must be sliding_attention layers only");
        return -1;
    }
    return 0;
}

static int get_u32(const magma_json *in, const char *key, uint32_t *v, char *err, size_t err_len) {
    const magma_json *j = magma_json_get(in, key);
    if (!j || j->type != MAGMA_J_INT || j->i < 0 || j->i > UINT32_MAX) {
        magma_errf(err, err_len, "config.json: no whole number %s", key);
        return -1;
    }
    *v = (uint32_t)j->i;
    return 0;
}

static int get_f32(const magma_json *in, const char *key, float *v, char *err, size_t err_len) {
    const magma_json *j = magma_json_get(in, key);
    if (!j || (j->type != MAGMA_J_INT && j->type != MAGMA_J_FLOAT)) {
        magma_errf(err, err_len, "config.json: no number %s", key);
        return -1;
    }
    *v = (float)(j->type == MAGMA_J_INT ? (double)j->i : j->f);
    return 0;
}

// The checkpoint's tensor of that name, its bytes and shape checked, marked as read.
static int get_src(ckpt *c, const char *name, src *s, char *err, size_t err_len) {
    size_t k = 0;
    while (k < c->st->obj.n && strcmp(c->st->obj.k[k]->str.s, name) != 0) k++;
    if (k == c->st->obj.n) {
        magma_errf(err, err_len, "model.safetensors: no tensor %s", name);
        return -1;
    }
    const magma_json *t = c->st->obj.v[k], *shape = magma_json_get(t, "shape"), *at = magma_json_get(t, "data_offsets");
    if (!magma_json_is_string(magma_json_get(t, "dtype"), "BF16")) {
        magma_errf(err, err_len, "model.safetensors: %s is not BF16, the only type read", name);
        return -1;
    }
    int ok = shape && shape->type == MAGMA_J_ARRAY && shape->arr.n >= 1 && shape->arr.n <= 4 && at &&
             at->type == MAGMA_J_ARRAY && at->arr.n == 2 && at->arr.v[0]->type == MAGMA_J_INT &&
             at->arr.v[1]->type == MAGMA_J_INT;
    uint64_t bytes = 2;
    for (size_t d = 0; ok && d < shape->arr.n; d++) {
        const magma_json *n = shape->arr.v[d];
        ok = n->type == MAGMA_J_INT && n->i > 0 && (uint64_t)n->i <= c->len / bytes;
        if (ok) bytes *= s->shape[d] = (uint64_t)n->i;
    }
    if (ok) {
        const int64_t a = at->arr.v[0]->i, b = at->arr.v[1]->i;
        ok = a >= 0 && b >= a && (uint64_t)b <= c->len - c->base && (uint64_t)(b - a) == bytes;
        s->p = c->map + c->base + a;
        s->n_dims = (uint32_t)shape->arr.n;
    }
    if (!ok) {
        magma_errf(err, err_len, "model.safetensors: %s has a shape or a place that does not hold", name);
        return -1;
    }
    c->used[k] = 1;
    return 0;
}

static dst *new_dst(conv *v, const char *name, uint32_t type) {
    dst *t = &v->t[v->n++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->type = type;
    return t;
}

// A tensor kept whole, F32 or BF16, its dimensions in GGUF's order (the row length first).
static int plan_whole(conv *v, const char *name, const char *from, uint32_t type, char *err, size_t err_len) {
    src s;
    if (get_src(&v->c, from, &s, err, err_len) != 0) return -1;
    dst *t = new_dst(v, name, type);
    t->n_dims = s.n_dims;
    uint64_t n = 1;
    for (uint32_t d = 0; d < s.n_dims; d++) n *= t->ne[d] = s.shape[s.n_dims - 1 - d];
    t->bytes = n * (type == MAGMA_T_F32 ? 4 : 2);
    t->s[0] = (seg){s.p, 1, n};
    return 0;
}

// A Q4_K projection of the rows of up to three tensors, cols wide.
static int plan_proj(conv *v, const char *name, const char *const *from, int n, uint64_t cols, uint64_t rows, char *err,
                     size_t err_len) {
    dst t = {0};
    for (int k = 0; k < n; k++) {
        src s;
        if (get_src(&v->c, from[k], &s, err, err_len) != 0) return -1;
        if (s.n_dims != 2 || (cols && s.shape[1] != cols) || s.shape[1] % QK_K) {
            magma_errf(err, err_len, "model.safetensors: %s: Q4_K needs rows of a multiple of %d values, as wide as its "
                       "neighbours'", from[k], QK_K);
            return -1;
        }
        cols = s.shape[1];
        t.s[k] = (seg){s.p, s.shape[0], cols};
        t.ne[1] += s.shape[0];
    }
    if (rows && t.ne[1] != rows) {
        magma_errf(err, err_len, "%s: %llu rows, the config says %llu", name, (unsigned long long)t.ne[1],
                   (unsigned long long)rows);
        return -1;
    }
    t.ne[0] = cols;
    dst *d = new_dst(v, name, MAGMA_T_Q4_K);
    d->n_dims = 2;
    memcpy(d->ne, t.ne, sizeof d->ne);
    memcpy(d->s, t.s, sizeof d->s);
    d->bytes = t.ne[1] * (cols / QK_K) * Q4_K_BYTES;
    return 0;
}

// Bytes of the GGUF header being built, and the metadata entries among them.
typedef struct {
    magma_bytes b;
    uint64_t n_kv;
    int bad;  // out of memory
} head;

static void put(head *h, const void *p, size_t n) { h->bad |= magma_bytes_put(&h->b, p, n) != 0; }
static void put_u32(head *h, uint32_t v) { put(h, &v, 4); }
static void put_u64(head *h, uint64_t v) { put(h, &v, 8); }
static void put_str(head *h, const char *s) {
    put_u64(h, strlen(s));
    put(h, s, strlen(s));
}
static void kv_u32(head *h, const char *key, uint32_t v) {
    put_str(h, key), put_u32(h, MAGMA_V_U32), put_u32(h, v);
    h->n_kv++;
}
static void kv_f32(head *h, const char *key, float v) {
    put_str(h, key), put_u32(h, MAGMA_V_F32), put(h, &v, 4);
    h->n_kv++;
}
static void kv_str(head *h, const char *key, const char *v) {
    put_str(h, key), put_u32(h, MAGMA_V_STRING), put_str(h, v);
    h->n_kv++;
}

static int plan(conv *v, head *kv, const char *model_name, char *err, size_t err_len) {
    ckpt *c = &v->c;
    uint32_t hidden, n_layer, head_dim, n_head, n_head_kv, block, block_df, targets[MAX_TARGETS], n_targets = 0;
    if (check_config(c, err, err_len) || get_u32(c->cfg, "hidden_size", &hidden, err, err_len) ||
        get_u32(c->cfg, "num_hidden_layers", &n_layer, err, err_len) ||
        get_u32(c->cfg, "head_dim", &head_dim, err, err_len) ||
        get_u32(c->cfg, "num_attention_heads", &n_head, err, err_len) ||
        get_u32(c->cfg, "num_key_value_heads", &n_head_kv, err, err_len) ||
        get_u32(c->cfg, "block_size", &block, err, err_len) || get_u32(c->df, "block_size", &block_df, err, err_len))
        return -1;
    if (block != block_df) {
        magma_errf(err, err_len, "config.json: block_size and dflash_config's block_size differ");
        return -1;
    }
    const magma_json *ids = magma_json_get(c->df, "target_layer_ids");
    int ok = ids && ids->type == MAGMA_J_ARRAY && ids->arr.n >= 1 && ids->arr.n <= MAX_TARGETS;
    for (size_t k = 0; ok && k < ids->arr.n; k++) {
        ok = ids->arr.v[k]->type == MAGMA_J_INT && ids->arr.v[k]->i >= 0 && ids->arr.v[k]->i <= UINT32_MAX;
        targets[n_targets++] = ok ? (uint32_t)ids->arr.v[k]->i : 0;
    }
    if (!ok || n_layer < 1 || n_layer > MAX_LAYERS || hidden == 0 || hidden % QK_K) {
        magma_errf(err, err_len, "config.json: 1 to %d target_layer_ids, 1 to %d layers and a hidden_size multiple of "
                   "%d are what this port converts", MAX_TARGETS, MAX_LAYERS, QK_K);
        return -1;
    }

    kv_str(kv, "general.architecture", ARCH);
    kv_str(kv, "general.name", model_name);
    kv_u32(kv, "general.alignment", ALIGN);
    const struct {
        const char *key, *from;
        const magma_json *in;
    } u32s[] = {{"block_count", "num_hidden_layers", c->cfg},
                {"embedding_length", "hidden_size", c->cfg},
                {"feed_forward_length", "intermediate_size", c->cfg},
                {"attention.head_count", "num_attention_heads", c->cfg},
                {"attention.head_count_kv", "num_key_value_heads", c->cfg},
                {"attention.key_length", "head_dim", c->cfg},
                {"attention.sliding_window", "sliding_window", c->cfg},
                {"block_size", "block_size", c->df},
                {"mask_token_id", "mask_token_id", c->df},
                {"conv_group_size", "conv_group_size", c->df},
                {"selector_rank", "selector_rank", c->df},
                {"selector_top_k", "selector_top_k", c->df},
                {"vocab_size", "vocab_size", c->cfg}},
      f32s[] = {{"attention.layer_norm_rms_epsilon", "rms_norm_eps", c->cfg}, {"rope.freq_base", "rope_theta", c->cfg}};
    char name[96], from[3][96];
    for (size_t k = 0; k < sizeof u32s / sizeof u32s[0]; k++) {
        uint32_t u;
        if (get_u32(u32s[k].in, u32s[k].from, &u, err, err_len)) return -1;
        snprintf(name, sizeof name, ARCH ".%s", u32s[k].key);
        kv_u32(kv, name, u);
    }
    for (size_t k = 0; k < sizeof f32s / sizeof f32s[0]; k++) {
        float f;
        if (get_f32(f32s[k].in, f32s[k].from, &f, err, err_len)) return -1;
        snprintf(name, sizeof name, ARCH ".%s", f32s[k].key);
        kv_f32(kv, name, f);
    }
    put_str(kv, ARCH ".target_layers"), put_u32(kv, MAGMA_V_ARRAY), put_u32(kv, MAGMA_V_U32);
    put_u64(kv, n_targets), put(kv, targets, 4ull * n_targets);
    kv->n_kv++;

    // The context projection by target layer: its columns, hidden at a time.
    src fc;
    if (get_src(c, "fc.weight", &fc, err, err_len)) return -1;
    if (fc.n_dims != 2 || fc.shape[0] != hidden || fc.shape[1] != (uint64_t)hidden * n_targets) {
        magma_errf(err, err_len, "model.safetensors: fc.weight is not %u by %u times %u", hidden, n_targets, hidden);
        return -1;
    }
    for (uint32_t j = 0; j < n_targets; j++) {
        snprintf(name, sizeof name, "fc.%u.weight", j);
        dst *t = new_dst(v, name, MAGMA_T_Q4_K);
        t->n_dims = 2;
        t->ne[0] = t->ne[1] = hidden;
        t->bytes = (uint64_t)hidden * (hidden / QK_K) * Q4_K_BYTES;
        t->s[0] = (seg){fc.p + 2ull * j * hidden, hidden, fc.shape[1]};
    }
    if (plan_whole(v, "hidden_norm.weight", "hidden_norm.weight", MAGMA_T_F32, err, err_len) ||
        plan_whole(v, "output_norm.weight", "norm.weight", MAGMA_T_F32, err, err_len) ||
        plan_whole(v, "selector.proj.weight", "candidate_selector.hidden_projection.weight", MAGMA_T_BF16, err, err_len))
        return -1;
    // A layer's tensors in the file's order; a projection's rows are those of its sources, one after the other.
    static const struct {
        const char *to;
        uint32_t type;
        const char *from[3];
    } layer[] = {
        {"attn_norm", MAGMA_T_F32, {"input_layernorm.weight"}},
        {"attn_conv_base", MAGMA_T_F32, {"attention_conv.base_kernel"}},
        {"attn_conv_proj", MAGMA_T_Q4_K, {"attention_conv.kernel_projection.weight"}},
        {"attn_qkv", MAGMA_T_Q4_K, {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"}},
        {"attn_q_norm", MAGMA_T_F32, {"self_attn.q_norm.weight"}},
        {"attn_k_norm", MAGMA_T_F32, {"self_attn.k_norm.weight"}},
        {"attn_output", MAGMA_T_Q4_K, {"self_attn.o_proj.weight"}},
        {"ffn_norm", MAGMA_T_F32, {"post_attention_layernorm.weight"}},
        {"ffn_conv_base", MAGMA_T_F32, {"mlp_conv.base_kernel"}},
        {"ffn_conv_proj", MAGMA_T_Q4_K, {"mlp_conv.kernel_projection.weight"}},
        {"ffn_gate", MAGMA_T_Q4_K, {"mlp.gate_proj.weight"}},
        {"ffn_up", MAGMA_T_Q4_K, {"mlp.up_proj.weight"}},
        {"ffn_down", MAGMA_T_Q4_K, {"mlp.down_proj.weight"}},
    };
    for (uint32_t il = 0; il < n_layer; il++)
        for (size_t k = 0; k < sizeof layer / sizeof layer[0]; k++) {
            const char *f[3];
            int n = 0;
            for (; n < 3 && layer[k].from[n]; n++) {
                snprintf(from[n], sizeof from[n], "layers.%u.%s", il, layer[k].from[n]);
                f[n] = from[n];
            }
            snprintf(name, sizeof name, "blk.%u.%s.weight", il, layer[k].to);
            const uint64_t qkv = ((uint64_t)n_head + 2ull * n_head_kv) * head_dim;
            if (layer[k].type == MAGMA_T_F32 ? plan_whole(v, name, f[0], MAGMA_T_F32, err, err_len)
                                             : plan_proj(v, name, f, n, n == 3 ? hidden : 0, n == 3 ? qkv : 0, err, err_len))
                return -1;
        }
    // Last in the file: the engine maps for the GPU only the tensors before them.
    if (plan_whole(v, "selector.predecessor.weight", "candidate_selector.predecessor_codebook", MAGMA_T_BF16, err, err_len) ||
        plan_whole(v, "selector.successor.weight", "candidate_selector.successor_codebook", MAGMA_T_BF16, err, err_len))
        return -1;
    for (size_t k = 0; k < c->st->obj.n; k++)
        if (!c->used[k] && strcmp(c->st->obj.k[k]->str.s, "__metadata__") != 0) {
            magma_errf(err, err_len, "model.safetensors: %s is a tensor this port does not read", c->st->obj.k[k]->str.s);
            return -1;
        }
    return 0;
}

// Rows of one projection to Q4_K, a task a run of rows, with the squared error against the source.
typedef struct {
    const dst *t;
    uint8_t *out;
    double *err2, *sum2;  // one a task
    int *failed;
} quant_job;

static void quant_task(void *ctx, size_t task) {
    const quant_job *J = ctx;
    const uint64_t cols = J->t->ne[0], row_bytes = cols / QK_K * Q4_K_BYTES;
    float x[QK_K], y[QK_K];
    double e2 = 0, s2 = 0;
    for (uint64_t r = task * ROWS_A_TASK; r < (task + 1) * ROWS_A_TASK && r < J->t->ne[1]; r++) {
        uint64_t at = r;
        const seg *s = J->t->s;
        while (at >= s->rows) at -= (s++)->rows;
        const uint8_t *row = s->p + 2 * at * s->stride;
        for (uint64_t b = 0; b < cols / QK_K; b++) {
            uint8_t *q = J->out + r * row_bytes + b * Q4_K_BYTES;
            for (int i = 0; i < QK_K; i++) {
                uint16_t u;
                memcpy(&u, row + 2 * (b * QK_K + (uint64_t)i), 2);
                x[i] = bf16_f32(u);
            }
            magma_quant_q4_k(x, q);
            if (magma_dequant(MAGMA_T_Q4_K, q, y, QK_K) != 0) __atomic_store_n(J->failed, 1, __ATOMIC_RELAXED);
            for (int i = 0; i < QK_K; i++) {
                e2 += ((double)y[i] - (double)x[i]) * ((double)y[i] - (double)x[i]);
                s2 += (double)x[i] * (double)x[i];
            }
        }
    }
    J->err2[task] = e2;
    J->sum2[task] = s2;
}

// The tensor's bytes in the output's type: straight from the checkpoint's mapping for BF16, else in
// *mem, the caller's to free. NULL when out of memory or a weight is not finite.
static const uint8_t *tensor_bytes(conv *v, const dst *t, uint8_t **mem, char *err, size_t err_len) {
    *mem = NULL;
    if (t->type == MAGMA_T_BF16) return t->s[0].p;
    uint8_t *out = *mem = malloc(t->bytes);
    if (!out) goto no_memory;
    if (t->type == MAGMA_T_F32) {
        for (uint64_t i = 0; i < t->bytes / 4; i++) {
            uint16_t u;
            memcpy(&u, t->s[0].p + 2 * i, 2);
            const float f = bf16_f32(u);
            memcpy(out + 4 * i, &f, 4);
        }
        return out;
    }
    const size_t tasks = (size_t)((t->ne[1] + ROWS_A_TASK - 1) / ROWS_A_TASK);
    double *sums = calloc(2 * tasks, sizeof *sums), e2 = 0, s2 = 0;
    if (!sums) goto no_memory;
    int failed = 0;
    quant_job J = {t, out, sums, sums + tasks, &failed};
    dispatch_apply_f(tasks, DISPATCH_APPLY_AUTO, &J, quant_task);
    for (size_t k = 0; k < tasks; k++) e2 += sums[k], s2 += sums[tasks + k];
    free(sums);
    if (failed || !isfinite(e2) || !isfinite(s2)) {
        magma_errf(err, err_len, "%s: a weight is not finite, or its Q4_K does not decode", t->name);
        return NULL;
    }
    const double rel = sqrt(e2 / fmax(s2, 1e-30));
    if (rel > v->worst) {
        v->worst = rel;
        snprintf(v->worst_name, sizeof v->worst_name, "%s", t->name);
    }
    return out;
no_memory:
    magma_errf(err, err_len, "out of memory");
    return NULL;
}

static uint64_t up(uint64_t n) { return (n + ALIGN - 1) / ALIGN * ALIGN; }

int magma_dfconvert(const char *dir, const char *out, FILE *show, char *err, size_t err_len) {
    conv *v = calloc(1, sizeof *v);
    head kv = {0}, h = {0};
    char part[PATH_MAX], model_name[256], full[PATH_MAX];
    FILE *f = NULL;
    int rc = -1;
    part[0] = '\0';
    if (!v) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    if (!realpath(dir, full)) {
        magma_errf(err, err_len, "%s: %s", dir, strerror(errno));
        goto end;
    }
    snprintf(model_name, sizeof model_name, "%s", strrchr(full, '/') + 1);
    if (open_ckpt(&v->c, dir, err, err_len) || plan(v, &kv, model_name, err, err_len)) goto end;

    put(&h, "GGUF", 4), put_u32(&h, 3), put_u64(&h, v->n), put_u64(&h, kv.n_kv);
    put(&h, kv.b.p, kv.b.n);
    uint64_t off = 0;
    for (size_t k = 0; k < v->n; k++) {
        const dst *t = &v->t[k];
        put_str(&h, t->name), put_u32(&h, t->n_dims), put(&h, t->ne, 8ull * t->n_dims);
        put_u32(&h, t->type), put_u64(&h, off);
        off += up(t->bytes);
    }
    static const uint8_t zeros[ALIGN];
    put(&h, zeros, up(h.b.n) - h.b.n);
    if (kv.bad || h.bad) {
        magma_errf(err, err_len, "out of memory");
        goto end;
    }

    if (!(f = magma_part_open(out, -1, -1, part, err, err_len))) goto end;
    int bad = fwrite(h.b.p, 1, h.b.n, f) != h.b.n;
    for (size_t k = 0; !bad && k < v->n; k++) {
        uint8_t *mem;
        const uint8_t *p = tensor_bytes(v, &v->t[k], &mem, err, err_len);
        const uint64_t n = v->t[k].bytes;
        if (p) bad = fwrite(p, 1, n, f) != n || fwrite(zeros, 1, up(n) - n, f) != up(n) - n;
        free(mem);
        if (!p) goto end;
    }
    if (bad) {
        magma_errf(err, err_len, "%s: %s", part, strerror(errno));
        goto end;
    }
    FILE *done = f;
    f = NULL;
    if (magma_part_keep(done, part, out, err, err_len)) goto end;
    fprintf(show, "%s: %zu tensors, %llu bytes; largest relative RMS error of a projection %.4f (%s)\n", out, v->n,
            (unsigned long long)(h.b.n + off), v->worst, v->worst_name);
    rc = 0;
end:
    if (f) magma_part_drop(f, part);
    magma_bytes_free(&kv.b);
    magma_bytes_free(&h.b);
    close_ckpt(&v->c);
    free(v);
    return rc;
}
