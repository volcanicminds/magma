#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "quant.h"
#include "sys.h"
#include "version.h"

const char *const magma_arch_names[] = { "qwen35moe", "qwen4exp", NULL };

int magma_weight_type_ok(uint32_t type) {
    // The types of Ornith's and Qwen4's compute layers, Q4_0 that of their MTP layers,
    // IQ2_XXS, IQ2_S, IQ1_S and IQ1_M those of GSQ-RCO's experts, Q2_K one of QUASAR's; IQ4_NL and F16 are
    // only in Qwen4's n-gram table and convolution, which the CPU decodes.
    switch (type) {
    case MAGMA_T_F32:
    case MAGMA_T_Q4_0:
    case MAGMA_T_BF16:
    case MAGMA_T_IQ4_XS:
    case MAGMA_T_Q2_K:
    case MAGMA_T_Q4_K:
    case MAGMA_T_Q5_K:
    case MAGMA_T_Q6_K:
    case MAGMA_T_Q8_0:
    case MAGMA_T_IQ2_XXS:
    case MAGMA_T_IQ2_XS:
    case MAGMA_T_IQ2_S:
    case MAGMA_T_IQ1_S:
    case MAGMA_T_IQ1_M:
    case MAGMA_T_IQ3_XXS:
    case MAGMA_T_IQ3_S:
        return 1;
    default:
        return 0;
    }
}

// What a tensor of the file is for: none yet, the GPU, the CPU (magma_dequant), an MTP layer, or nothing
// of the bound model (the experts at 3 bits, read into memory of their own, and the n-gram table --ple replaces).
enum { USE_NONE, USE_GPU, USE_CPU, USE_MTP, USE_APART };

typedef struct {
    magma_model *m;
    uint8_t *used;  // per tensor of the file, USE_*
    char *err;
    size_t err_len;
    int failed;
} binder;

// Finds blk.<il>.<suffix> (or <suffix> when il < 0), checks shape and type (type_ok), marks it used.
static const magma_tensor *need_as(binder *b, int il, const char *suffix, uint32_t n_dims, uint64_t ne0, uint64_t ne1,
                                 uint64_t ne2, int (*type_ok)(uint32_t)) {
    if (b->failed) return NULL;
    char name[96];
    if (il >= 0) snprintf(name, sizeof name, "blk.%d.%s", il, suffix);
    else snprintf(name, sizeof name, "%s", suffix);
    const magma_tensor *t = magma_gguf_tensor(&b->m->gguf, name);
    b->failed = 1;
    if (!t) {
        magma_errf(b->err, b->err_len, "tensor %s is missing", name);
        return NULL;
    }
    const uint64_t want[4] = { ne0, ne1, ne2, 1 };
    if (memcmp(t->ne, want, sizeof want) != 0) {  // ones past the last dimension on both sides
        char got[64], exp[64];
        magma_shape_str(got, sizeof got, t->n_dims, t->ne);
        magma_shape_str(exp, sizeof exp, n_dims, want);
        magma_errf(b->err, b->err_len, "tensor %s has shape %s, expected %s", name, got, exp);
        return NULL;
    }
    if (!type_ok(t->type)) {
        const char *tn = magma_type_name(t->type);
        magma_errf(b->err, b->err_len, "tensor %s has type %s, " MAGMA_TYPE_UNREAD, name,
                   tn ? tn : "unknown");
        return NULL;
    }
    b->failed = 0;
    b->used[t - b->m->gguf.tensors] = USE_GPU;
    return t;
}

// A tensor the GPU multiplies by.
static const magma_tensor *need(binder *b, int il, const char *suffix, uint32_t n_dims, uint64_t ne0, uint64_t ne1,
                              uint64_t ne2) {
    return need_as(b, il, suffix, n_dims, ne0, ne1, ne2, magma_weight_type_ok);
}

static int is_exl3(uint32_t type) { return magma_exl3_bits(type) != 0; }
static int is_f16(uint32_t type) { return type == MAGMA_T_F16; }

// Layer il's routed experts, whose index is the outermost dimension, so that each is a contiguous slice.
// Either every projection has a kernel of its own type, or all three are EXL3's codes with their scales.
static void need_experts(binder *b, magma_layer *L, int il, const magma_hparams *hp) {
    const magma_exl3_dims d = {hp->n_embd, hp->n_ff_exp, hp->n_expert};
    char name[96];
    snprintf(name, sizeof name, "blk.%d.%s", il, magma_exl3_suffix[MAGMA_EXL3_SU]);
    const int exl3 = magma_gguf_tensor(&b->m->gguf, name) != NULL;
    for (int k = 0; k < (exl3 ? MAGMA_EXL3_N : MAGMA_N_PROJ); k++) {
        uint64_t ne[4];
        const uint32_t n_dims = magma_exl3_shape(&d, k, ne);
        const magma_tensor *t = need_as(b, il, magma_exl3_suffix[k], n_dims, ne[0], ne[1], ne[2],
                                        !exl3 ? magma_weight_type_ok : k < MAGMA_N_PROJ ? is_exl3 : is_f16);
        if (!t) return;
        if (exl3) L->exl3[k] = t;
        if (k >= MAGMA_N_PROJ) continue;
        L->exps[k] = t;
        L->expert_bytes[k] = t->size / hp->n_expert;
    }
    if (exl3 && (L->exps[0]->type != L->exps[1]->type || L->exps[0]->type != L->exps[2]->type)) {
        magma_errf(b->err, b->err_len, "blk.%d: EXL3's experts at 2 bits and at 3 in one layer", il);
        b->failed = 1;
        return;
    }
    if (exl3 && ((uint32_t)il >= hp->n_layer || hp->n_embd % MAGMA_EXL3_BLOCK || hp->n_ff_exp % MAGMA_EXL3_BLOCK)) {
        magma_errf(b->err, b->err_len, "blk.%d: EXL3's experts in the MTP layer, or of %u by %u", il, hp->n_embd,
                   hp->n_ff_exp);
        b->failed = 1;
    }
}

// The experts a layer of EXL3's at 2 bits keeps at 3 as well: every tensor of theirs, or none.
static void want_b3(binder *b, magma_layer *L, int il, const magma_hparams *hp) {
    const magma_gguf *g = &b->m->gguf;
    for (int k = 0; k < MAGMA_B3_N; k++) {
        char name[96];
        snprintf(name, sizeof name, "blk.%d.%s", il, magma_b3_suffix[k]);
        const magma_tensor *t = magma_gguf_tensor(g, name);
        if (!t && k == MAGMA_B3_IDS) return;
        const uint64_t n = !t ? 0 : k == MAGMA_B3_IDS ? t->ne[1] : L->b3[MAGMA_B3_IDS]->ne[1], e = hp->n_embd, f = hp->n_ff_exp;
        const uint64_t ne[MAGMA_B3_N][3] = {{2, n, 1}, {e, f, n}, {e, f, n}, {f, e, n}, {3 * f + e, n, 1}};
        const uint32_t type = k == MAGMA_B3_IDS ? MAGMA_T_I32 : k == MAGMA_B3_SCALES ? MAGMA_T_F16 : MAGMA_T_EXL3_3;
        if (!t || t->type != type || !n || n > hp->n_expert || memcmp(t->ne, ne[k], sizeof ne[k]) != 0 ||
            L->exps[MAGMA_PROJ_GATE]->type != MAGMA_T_EXL3) {
            magma_errf(b->err, b->err_len, "%s: missing, of another type or shape, or beside experts not at 2 bits", name);
            b->failed = 1;
            return;
        }
        L->b3[k] = t;
        b->used[t - g->tensors] = USE_APART;  // read into memory of their own (b3.h), not bound
    }
}

// A tensor the CPU decodes (magma_dequant), kept out of the GPU's buffers.
static const magma_tensor *need_cpu(binder *b, int il, const char *suffix, uint32_t n_dims, uint64_t ne0, uint64_t ne1) {
    const magma_tensor *t = need_as(b, il, suffix, n_dims, ne0, ne1, 1, magma_dequant_ok);
    if (t) b->used[t - b->m->gguf.tensors] = USE_CPU;
    return t;
}

static int read_u32(const magma_gguf *g, const char *key, uint32_t *out, char *err, size_t err_len) {
    uint64_t v;
    if (magma_gguf_uint(g, key, &v, err, err_len) != 0) return -1;
    if (v > UINT32_MAX) {
        magma_errf(err, err_len, "metadata key %s is %llu, too large", key, (unsigned long long)v);
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

// "<arch>.<suffix>" into buf, which it returns.
static const char *akey(char *buf, size_t len, const magma_hparams *hp, const char *suffix) {
    snprintf(buf, len, "%s.%s", magma_arch_names[hp->arch], suffix);
    return buf;
}

// An array of want_type with exactly n entries of size bytes each, into out (unaligned in the file).
static int read_array(const magma_gguf *g, const char *key, uint32_t want_type, uint64_t n, size_t size, void *out,
                      char *err, size_t err_len) {
    uint64_t len;
    const uint8_t *data;
    if (magma_gguf_array(g, key, want_type, &len, &data, err, err_len) != 0) return -1;
    if (len != n) {
        magma_errf(err, err_len, "metadata key %s has %llu entries, expected %llu", key, (unsigned long long)len,
                 (unsigned long long)n);
        return -1;
    }
    memcpy(out, data, n * size);
    return 0;
}

// qwen4exp's keys, with the checks of llama.cpp's load_arch_hparams (qwen4exp.cpp:26-174 at fac2b15)
// and those the engine's layout adds: one pooling ratio on exactly the attention layers, one n-gram
// layer, which is a DeltaNet layer, and gathered rows as wide as the residual.
static int read_qwen4_hparams(const magma_gguf *g, magma_hparams *hp, char *err, size_t err_len) {
    char k[96];
    const struct { const char *key; uint32_t *out; } keys[] = {
        { "hyper_connection.count", &hp->hc },
        { "hyper_connection.low_rank", &hp->hc_rank },
        { "attention.indexer.head_count", &hp->idx_n_head },
        { "attention.indexer.key_length", &hp->idx_head_dim },
        { "attention.indexer.top_k", &hp->idx_top_k },
    };
    for (size_t i = 0; i < sizeof keys / sizeof keys[0]; i++)
        if (read_u32(g, akey(k, sizeof k, hp, keys[i].key), keys[i].out, err, err_len) != 0) return -1;
    if (hp->hc < 2 || hp->hc_rank == 0 || hp->idx_n_head == 0 || hp->idx_head_dim == 0 || hp->idx_top_k == 0) {
        magma_errf(err, err_len, "%u residual streams of rank %u, indexer of %u heads of %u keeping %u", hp->hc,
                 hp->hc_rank, hp->idx_n_head, hp->idx_head_dim, hp->idx_top_k);
        return -1;
    }
    int32_t ratio[MAGMA_MAX_LAYERS + 1];
    if (hp->n_layer_all > MAGMA_MAX_LAYERS + 1) {  // read_hparams bounds n_layer; the MTP blocks too
        magma_errf(err, err_len, "%u blocks", hp->n_layer_all);
        return -1;
    }
    if (read_array(g, akey(k, sizeof k, hp, "attention.compress_ratios"), MAGMA_V_I32, hp->n_layer_all, sizeof *ratio,
                   ratio, err, err_len) != 0)
        return -1;
    hp->idx_pool = 0;
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        const int attention = !(hp->recurrent >> il & 1);
        if (attention && hp->idx_pool == 0 && ratio[il] > 0) hp->idx_pool = (uint32_t)ratio[il];
        // Guard: llama.cpp would run an attention layer of ratio 0 dense; no Qwen4 file has one.
        if (attention ? ratio[il] <= 0 || (uint32_t)ratio[il] != hp->idx_pool : ratio[il] != 0) {
            magma_errf(err, err_len, "layer %u (%s) has compress ratio %d; the engine takes one ratio on every "
                     "attention layer and none elsewhere", il, attention ? "attention" : "DeltaNet", ratio[il]);
            return -1;
        }
    }
    if (hp->idx_pool < 2 || hp->idx_top_k % hp->idx_pool != 0) {
        magma_errf(err, err_len, "compress ratio %u for a budget of %u tokens", hp->idx_pool, hp->idx_top_k);
        return -1;
    }

    // Guard: the forward is built for the n-gram block of Qwen4; a file without one is refused.
    int32_t ple_layers[1];
    uint32_t heads_per_ngram, self = 0;
    if (read_array(g, akey(k, sizeof k, hp, "ple.layers"), MAGMA_V_I32, 1, sizeof *ple_layers, ple_layers, err,
                   err_len) != 0)
        return -1;
    if (ple_layers[0] < 0 || (uint32_t)ple_layers[0] >= hp->n_layer || !(hp->recurrent >> ple_layers[0] & 1)) {
        magma_errf(err, err_len, "n-gram layer %d is not a DeltaNet compute layer", ple_layers[0]);
        return -1;
    }
    hp->ple_layer = ple_layers[0];
    const struct { const char *key; uint32_t *out; } ple_keys[] = {
        { "ple.ngram_size", &hp->ple_ngram },
        { "ple.heads_per_ngram", &heads_per_ngram },
        { "ple.conv_kernel", &hp->ple_conv },
        { "ple.eos_token_id", &hp->ple_eos },
        { "embedding_length_per_layer_input", &hp->ple_head_dim },
    };
    for (size_t i = 0; i < sizeof ple_keys / sizeof ple_keys[0]; i++)
        if (read_u32(g, akey(k, sizeof k, hp, ple_keys[i].key), ple_keys[i].out, err, err_len) != 0) return -1;
    // Optional, as in llama.cpp: older files stand the end-of-text id for the token itself.
    if (magma_gguf_find(g, akey(k, sizeof k, hp, "ple.image_token_id")) && read_u32(g, k, &self, err, err_len) != 0)
        return -1;
    hp->ple_self = self ? self : hp->ple_eos;
    if (hp->ple_ngram < 2 || hp->ple_ngram > MAGMA_PLE_MAX_NGRAM || heads_per_ngram == 0 ||
        (uint64_t)(hp->ple_ngram - 1) * heads_per_ngram > MAGMA_PLE_MAX_HEADS || hp->ple_conv < 2 ||
        hp->ple_head_dim == 0) {
        magma_errf(err, err_len, "n-gram block of size %u with %u heads each, %u taps, rows of %u", hp->ple_ngram,
                 heads_per_ngram, hp->ple_conv, hp->ple_head_dim);
        return -1;
    }
    hp->ple_n_heads = (hp->ple_ngram - 1) * heads_per_ngram;
    if ((uint64_t)hp->ple_n_heads * hp->ple_head_dim != hp->n_embd) {
        magma_errf(err, err_len, "%u n-gram rows of %u for a residual of %u", hp->ple_n_heads, hp->ple_head_dim,
                 hp->n_embd);
        return -1;
    }
    uint64_t offset[MAGMA_PLE_MAX_HEADS], vocab[MAGMA_PLE_MAX_HEADS];
    if (read_array(g, akey(k, sizeof k, hp, "ple.layer_multipliers"), MAGMA_V_U64, hp->ple_ngram, sizeof *hp->ple_mult,
                   hp->ple_mult, err, err_len) != 0 ||
        read_array(g, akey(k, sizeof k, hp, "ple.head_offsets"), MAGMA_V_U64, hp->ple_n_heads, sizeof *offset, offset,
                   err, err_len) != 0 ||
        read_array(g, akey(k, sizeof k, hp, "ple.head_vocab_sizes"), MAGMA_V_U64, hp->ple_n_heads, sizeof *vocab, vocab,
                   err, err_len) != 0)
        return -1;
    for (uint32_t h = 0; h < hp->ple_n_heads; h++) {
        // As llama.cpp: the row index of a head is an int32.
        if (vocab[h] == 0 || offset[h] > INT32_MAX || vocab[h] > INT32_MAX || offset[h] + vocab[h] > INT32_MAX) {
            magma_errf(err, err_len, "n-gram head %u range does not fit the int32 row index", h);
            return -1;
        }
        hp->ple_offset[h] = (uint32_t)offset[h];
        hp->ple_vocab[h] = (uint32_t)vocab[h];
    }
    return 0;
}

static int read_hparams(magma_model *m, char *err, size_t err_len) {
    const magma_gguf *g = &m->gguf;
    magma_hparams *hp = &m->hp;
    uint32_t n_key_len, n_value_len, nextn;
    magma_str a;
    if (magma_gguf_string(g, "general.architecture", &a, err, err_len) != 0) return -1;
    hp->arch = magma_str_eq(a, magma_arch_names[MAGMA_ARCH_QWEN4EXP]) ? MAGMA_ARCH_QWEN4EXP : MAGMA_ARCH_QWEN35MOE;
    char k[96];
    const struct { const char *key; uint32_t *out; } keys[] = {
        { "block_count", &hp->n_layer_all },
        { "nextn_predict_layers", &nextn },
        { "embedding_length", &hp->n_embd },
        { "attention.head_count", &hp->n_head },
        { "attention.head_count_kv", &hp->n_head_kv },
        { "attention.key_length", &n_key_len },
        { "attention.value_length", &n_value_len },
        { "expert_count", &hp->n_expert },
        { "expert_used_count", &hp->n_expert_used },
        { "expert_feed_forward_length", &hp->n_ff_exp },
        { "expert_shared_feed_forward_length", &hp->n_ff_shexp },
        { "ssm.conv_kernel", &hp->ssm_d_conv },
        { "ssm.state_size", &hp->ssm_d_state },
        { "ssm.group_count", &hp->ssm_n_group },
        { "ssm.time_step_rank", &hp->ssm_dt_rank },
        { "ssm.inner_size", &hp->ssm_d_inner },
        { "full_attention_interval", &hp->full_attn_interval },
        { "rope.dimension_count", &hp->rope_dims },
    };
    for (size_t i = 0; i < sizeof keys / sizeof keys[0]; i++)
        if (read_u32(g, akey(k, sizeof k, hp, keys[i].key), keys[i].out, err, err_len) != 0) return -1;
    hp->n_expert_norm = hp->n_expert_used;
    if (magma_gguf_float(g, akey(k, sizeof k, hp, "rope.freq_base"), &hp->rope_freq_base, err, err_len) != 0) return -1;
    if (magma_gguf_float(g, akey(k, sizeof k, hp, "attention.layer_norm_rms_epsilon"), &hp->rms_eps, err, err_len) != 0)
        return -1;
    uint64_t n;
    const uint8_t *data;
    if (magma_gguf_array(g, akey(k, sizeof k, hp, "rope.dimension_sections"), MAGMA_V_I32, &n, &data, err, err_len) != 0)
        return -1;
    if (n != 4) {
        magma_errf(err, err_len, "rope.dimension_sections has %llu entries, expected 4", (unsigned long long)n);
        return -1;
    }
    memcpy(hp->rope_sections, data, sizeof hp->rope_sections);
    if (magma_gguf_array(g, "tokenizer.ggml.tokens", MAGMA_V_STRING, &n, &data, err, err_len) != 0) return -1;
    if (n == 0 || n > UINT32_MAX) {
        magma_errf(err, err_len, "vocabulary of %llu tokens", (unsigned long long)n);
        return -1;
    }
    hp->n_vocab = (uint32_t)n;
    if (nextn >= hp->n_layer_all || hp->n_layer_all - nextn > MAGMA_MAX_LAYERS) {
        magma_errf(err, err_len, "%u blocks with %u MTP layers; up to %d compute layers are supported",
                 hp->n_layer_all, nextn, MAGMA_MAX_LAYERS);
        return -1;
    }
    hp->n_layer = hp->n_layer_all - nextn;
    if (n_key_len != n_value_len) {
        magma_errf(err, err_len, "key length %u differs from value length %u", n_key_len, n_value_len);
        return -1;
    }
    hp->head_dim = n_key_len;
    // As llama.cpp (qwen35moe.cpp, qwen4exp.cpp load_arch_hparams): attention.recurrent_layers, when
    // the file has it, flags each block; else every full_attention_interval-th layer is attention.
    if (hp->full_attn_interval == 0) {
        magma_errf(err, err_len, "full_attention_interval is 0");
        return -1;
    }
    hp->recurrent = 0;
    if (magma_gguf_find(g, akey(k, sizeof k, hp, "attention.recurrent_layers"))) {
        if (magma_gguf_array(g, k, MAGMA_V_BOOL, &n, &data, err, err_len) != 0) return -1;
        if (n != hp->n_layer_all) {
            magma_errf(err, err_len, "attention.recurrent_layers has %llu entries for %u blocks", (unsigned long long)n,
                     hp->n_layer_all);
            return -1;
        }
        for (uint32_t il = 0; il < hp->n_layer; il++)
            if (data[il]) hp->recurrent |= 1ULL << il;
    } else {
        for (uint32_t il = 0; il < hp->n_layer; il++)
            if ((il + 1) % hp->full_attn_interval != 0) hp->recurrent |= 1ULL << il;
    }
    hp->ple_layer = -1;
    if (hp->arch == MAGMA_ARCH_QWEN4EXP && read_qwen4_hparams(g, hp, err, err_len) != 0) return -1;
    return magma_hparams_check(hp, err, err_len);
}

int magma_hparams_check(const magma_hparams *hp, char *err, size_t err_len) {
    if (hp->full_attn_interval == 0 || hp->ssm_d_inner != (uint64_t)hp->ssm_d_state * hp->ssm_dt_rank ||
        hp->n_expert == 0 || hp->n_expert_used > hp->n_expert) {
        magma_errf(err, err_len, "inconsistent hyperparameters (attention interval, DeltaNet inner size or expert counts)");
        return -1;
    }
    if (hp->n_head_kv == 0 || hp->n_head % hp->n_head_kv != 0) {
        magma_errf(err, err_len, "%u query heads cannot share %u KV heads evenly", hp->n_head, hp->n_head_kv);
        return -1;
    }
    if (hp->rope_dims % 2 != 0 || hp->rope_dims > hp->head_dim) {
        magma_errf(err, err_len, "rotary on %u dimensions of a %u-wide head", hp->rope_dims, hp->head_dim);
        return -1;
    }
    // qwen4exp's indexer ropes its query heads and pooled keys on the same rope_dims (ref.c's qsa).
    if (hp->arch == MAGMA_ARCH_QWEN4EXP && hp->rope_dims > hp->idx_head_dim) {
        magma_errf(err, err_len, "rotary on %u dimensions of a %u-wide indexer head", hp->rope_dims, hp->idx_head_dim);
        return -1;
    }
    if (hp->ssm_d_conv < 2 || hp->ssm_n_group == 0 || hp->ssm_dt_rank == 0) {
        magma_errf(err, err_len, "DeltaNet with a convolution of %u, %u key heads and %u value heads", hp->ssm_d_conv,
                 hp->ssm_n_group, hp->ssm_dt_rank);
        return -1;
    }
    return 0;
}

static int by_offset(const void *a, const void *b) {
    const magma_tensor *x = *(const magma_tensor *const *)a, *y = *(const magma_tensor *const *)b;
    return x->offset < y->offset ? -1 : x->offset > y->offset;
}

static const char *ple_path;  // magma_model_set_ple; NULL: the table is the model file's own

// Opens --ple's file into m->ple_gguf and binds its n-gram table, [ple_head_dim, at least rows], as
// m->ple_embd, a tensor the CPU decodes. Any architecture is taken: such a file may hold the table
// alone (GSQ-RCO's), or be another model file of the same model (ours).
static int bind_ple_file(magma_model *m, uint64_t rows, char *err, size_t err_len) {
    char why[256];
    if (magma_gguf_open(&m->ple_gguf, ple_path, NULL, why, sizeof why) != 0) {
        magma_errf(err, err_len, "--ple %s: %s", ple_path, why);
        return -1;
    }
    const magma_tensor *t = magma_gguf_tensor(&m->ple_gguf, "per_layer_token_embd.weight");
    if (!t) {
        magma_errf(err, err_len, "--ple %s: no tensor per_layer_token_embd.weight", ple_path);
        return -1;
    }
    if (t->n_dims != 2 || t->ne[0] != m->hp.ple_head_dim || t->ne[1] < rows || !magma_dequant_ok(t->type)) {
        char got[64];
        magma_shape_str(got, sizeof got, t->n_dims, t->ne);
        const char *tn = magma_type_name(t->type);
        magma_errf(err, err_len,
                   "--ple %s: per_layer_token_embd.weight is %s of %s, the model needs rows of %u, at least %llu of "
                   "them, of a type the CPU decodes",
                   ple_path, got, tn ? tn : "an unknown type", m->hp.ple_head_dim, (unsigned long long)rows);
        return -1;
    }
    m->ple_embd = t;
    return 0;
}

// Binds m->gguf, opened with one of magma_arch_names (magma_model_open, the only caller).
static int bind_model(magma_model *m, char *err, size_t err_len) {
    if (read_hparams(m, err, err_len) != 0) return -1;
    const magma_hparams *hp = &m->hp;
    const magma_gguf *g = &m->gguf;
    binder b = { m, calloc(g->n_tensors + 1, 1), err, err_len, 0 };
    if (!b.used) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    const uint64_t E = hp->n_embd, hd = hp->head_dim, nq = (uint64_t)hp->n_head * hd;
    const uint64_t kv = (uint64_t)hp->n_head_kv * hd;
    const uint64_t key_dim = (uint64_t)hp->ssm_d_state * hp->ssm_n_group;
    const uint64_t value_dim = (uint64_t)hp->ssm_d_state * hp->ssm_dt_rank;
    const uint64_t conv_dim = 2 * key_dim + value_dim;
    const uint64_t X = hp->n_expert;

    // qwen4exp: the residual's width over its streams and the mixers' rank (0 for qwen35moe).
    const int q4 = hp->arch == MAGMA_ARCH_QWEN4EXP;
    const uint64_t hc = hp->hc, H = hc * E, R = hp->hc_rank;

    // The token table is read a row a token on the CPU, as qwen4exp's n-gram rows are: the GPU's
    // budget keeps its bytes for experts (0.54 GB of Qwen4's Q8_0, 0.22 of Ornith's IQ3_S), and no
    // row gather on Metal.
    m->tok_embd = need_cpu(&b, -1, "token_embd.weight", 2, E, hp->n_vocab);
    if (!q4) m->output_norm = need(&b, -1, "output_norm.weight", 1, E, 1, 1);
    m->output = need(&b, -1, "output.weight", 2, E, hp->n_vocab, 1);
    if (q4) {
        m->output_hc_norm = need(&b, -1, "output_hc_norm.weight", 1, H, 1, 1);
        m->output_hc_down = need(&b, -1, "output_hc_down.weight", 2, H, R, 1);
        m->output_hc_up = need(&b, -1, "output_hc_up.weight", 2, R, H, 1);
        // The head ranges set the table's least row count; the converter pads it (qwen4exp.cpp:200-216).
        uint64_t rows = 0;
        for (uint32_t h = 0; h < hp->ple_n_heads; h++)
            if ((uint64_t)hp->ple_offset[h] + hp->ple_vocab[h] > rows) rows = (uint64_t)hp->ple_offset[h] + hp->ple_vocab[h];
        const magma_tensor *t = magma_gguf_tensor(g, "per_layer_token_embd.weight");
        if (ple_path) {
            // The table from another file (--ple): the model's own, if any, is left unread.
            if (!b.failed && bind_ple_file(m, rows, err, err_len) != 0) goto fail;
            if (t) b.used[t - g->tensors] = USE_APART;
        } else if (!t) {
            magma_errf(err, err_len, "tensor per_layer_token_embd.weight is missing: a model whose n-gram table "
                                     "ships in its own file opens with --ple <table.gguf>");
            goto fail;
        } else {
            if (t->n_dims == 2 && t->ne[1] < rows) {
                magma_errf(err, err_len, "per_layer_token_embd.weight has %llu rows, too few for the n-gram heads (%llu)",
                           (unsigned long long)t->ne[1], (unsigned long long)rows);
                goto fail;
            }
            if (!b.failed) m->ple_embd = need_cpu(&b, -1, "per_layer_token_embd.weight", 2, hp->ple_head_dim,
                                                  t->n_dims == 2 ? t->ne[1] : rows);
        }
    }
    // A single MTP layer, il == n_layer, is an attention layer bound as the compute layers are.
    m->has_mtp = hp->n_layer_all - hp->n_layer == 1;
    const uint32_t n_bind = hp->n_layer + (uint32_t)m->has_mtp;
    for (uint32_t il = 0; il < n_bind && !b.failed; il++) {
        magma_layer *L = il < hp->n_layer ? &m->layers[il] : &m->mtp;
        int i = (int)il;
        L->kind = il < hp->n_layer && hp->recurrent >> il & 1 ? MAGMA_LAYER_DELTANET : MAGMA_LAYER_ATTENTION;
        if (!q4) {
            L->attn_norm = need(&b, i, "attn_norm.weight", 1, E, 1, 1);
            L->post_norm = need(&b, i, "post_attention_norm.weight", 1, E, 1, 1);
        } else {
            // The merged form of the bottleneck and the injection rows, the only one Qwen4's files have.
            L->hc_attn_norm = need(&b, i, "hc_attn_norm.weight", 1, H, 1, 1);
            L->hc_attn_down = need(&b, i, "hc_attn_down_inject.weight", 2, H, R + hc, 1);
            L->hc_attn_up = need(&b, i, "hc_attn_up.weight", 2, R, H, 1);
            L->hc_ffn_norm = need(&b, i, "hc_ffn_norm.weight", 1, H, 1, 1);
            L->hc_ffn_down = need(&b, i, "hc_ffn_down_inject.weight", 2, H, R + hc, 1);
            L->hc_ffn_up = need(&b, i, "hc_ffn_up.weight", 2, R, H, 1);
        }
        if (L->kind == MAGMA_LAYER_ATTENTION) {
            L->wq = need(&b, i, "attn_q.weight", 2, E, 2 * nq, 1);
            L->wk = need(&b, i, "attn_k.weight", 2, E, kv, 1);
            L->wv = need(&b, i, "attn_v.weight", 2, E, kv, 1);
            L->wo = need(&b, i, "attn_output.weight", 2, nq, E, 1);
            L->q_norm = need(&b, i, "attn_q_norm.weight", 1, hd, 1, 1);
            L->k_norm = need(&b, i, "attn_k_norm.weight", 1, hd, 1, 1);
            if (q4) {
                L->idx_q = need(&b, i, "indexer.q_proj.weight", 2, E, (uint64_t)hp->idx_n_head * hp->idx_head_dim, 1);
                L->idx_k = need(&b, i, "indexer.k_proj.weight", 2, E, hp->idx_head_dim, 1);
                L->idx_q_norm = need(&b, i, "indexer.q_norm.weight", 1, hp->idx_head_dim, 1, 1);
                L->idx_k_norm = need(&b, i, "indexer.k_norm.weight", 1, hp->idx_head_dim, 1, 1);
            }
        } else if (q4) {
            L->wqkvz = need(&b, i, "attn_qkv_gate.weight", 2, E, conv_dim + value_dim, 1);
            L->ssm_conv1d = need(&b, i, "ssm_conv1d.weight", 2, hp->ssm_d_conv, conv_dim, 1);
            L->ssm_dt_bias = need(&b, i, "ssm_dt.bias", 1, hp->ssm_dt_rank, 1, 1);
            L->ssm_a = need(&b, i, "ssm_a", 1, hp->ssm_dt_rank, 1, 1);
            L->ssm_ba = need(&b, i, "ssm_beta_alpha.weight", 2, E, 2 * (uint64_t)hp->ssm_dt_rank, 1);
            L->ssm_norm = need(&b, i, "ssm_norm.weight", 1, hp->ssm_d_state, 1, 1);
            L->ssm_out = need(&b, i, "ssm_out.weight", 2, value_dim, E, 1);
        } else {
            L->wqkv = need(&b, i, "attn_qkv.weight", 2, E, conv_dim, 1);
            L->wqkv_gate = need(&b, i, "attn_gate.weight", 2, E, value_dim, 1);
            L->ssm_conv1d = need(&b, i, "ssm_conv1d.weight", 2, hp->ssm_d_conv, conv_dim, 1);
            L->ssm_dt_bias = need(&b, i, "ssm_dt.bias", 1, hp->ssm_dt_rank, 1, 1);
            L->ssm_a = need(&b, i, "ssm_a", 1, hp->ssm_dt_rank, 1, 1);
            L->ssm_beta = need(&b, i, "ssm_beta.weight", 2, E, hp->ssm_dt_rank, 1);
            L->ssm_alpha = need(&b, i, "ssm_alpha.weight", 2, E, hp->ssm_dt_rank, 1);
            L->ssm_norm = need(&b, i, "ssm_norm.weight", 1, hp->ssm_d_state, 1, 1);
            L->ssm_out = need(&b, i, "ssm_out.weight", 2, value_dim, E, 1);
        }
        if (q4 && i == hp->ple_layer) {
            L->ple_key = need(&b, i, "ple_key.weight", 2, E, H, 1);
            L->ple_value = need(&b, i, "ple_value.weight", 2, E, E, 1);
            L->ple_norm_key = need(&b, i, "ple_norm_key.weight", 1, H, 1, 1);
            L->ple_norm_query = need(&b, i, "ple_norm_query.weight", 1, H, 1, 1);
            L->ple_norm_conv = need(&b, i, "ple_norm_conv.weight", 1, H, 1, 1);
            L->ple_conv1d = need_cpu(&b, i, "ple_conv1d.weight", 2, hp->ple_conv, H);
        }
        L->router = need(&b, i, "ffn_gate_inp.weight", 2, E, X, 1);
        need_experts(&b, L, i, hp);
        if (!b.failed) want_b3(&b, L, i, hp);
        L->shexp_gate_inp = need(&b, i, "ffn_gate_inp_shexp.weight", 1, E, 1, 1);
        L->shexp[MAGMA_PROJ_GATE] = need(&b, i, "ffn_gate_shexp.weight", 2, E, hp->n_ff_shexp, 1);
        L->shexp[MAGMA_PROJ_UP] = need(&b, i, "ffn_up_shexp.weight", 2, E, hp->n_ff_shexp, 1);
        L->shexp[MAGMA_PROJ_DOWN] = need(&b, i, "ffn_down_shexp.weight", 2, hp->n_ff_shexp, E, 1);
    }
    if (m->has_mtp && !b.failed) {
        const int i = (int)hp->n_layer;
        m->mtp_eh_proj = need(&b, i, "nextn.eh_proj.weight", 2, 2 * E, E, 1);
        m->mtp_enorm = need(&b, i, "nextn.enorm.weight", 1, E, 1, 1);
        m->mtp_hnorm = need(&b, i, "nextn.hnorm.weight", 1, q4 ? H : E, 1, 1);
        if (!q4) {
            m->mtp_head_norm = need(&b, i, "nextn.shared_head_norm.weight", 1, E, 1, 1);
        } else {
            m->mtp_hc_head_norm = need(&b, i, "nextn.hc_head_norm.weight", 1, H, 1, 1);
            m->mtp_hc_head_down = need(&b, i, "nextn.hc_head_down.weight", 2, H, R, 1);
            m->mtp_hc_head_up = need(&b, i, "nextn.hc_head_up.weight", 2, R, H, 1);
        }
    }
    if (b.failed) goto fail;

    // Every tensor must have a use or belong to an MTP layer not read; anything else means a misread file.
    m->n_bound = m->n_cpu = m->n_skipped = m->n_mtp = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const magma_tensor *t = &g->tensors[i];
        unsigned layer;
        int pos = 0;
        char name[128];
        snprintf(name, sizeof name, "%.*s", (int)t->name.len, t->name.ptr);
        const int in_mtp = sscanf(name, "blk.%u.%n", &layer, &pos) == 1 && pos > 0 && layer >= hp->n_layer &&
                           layer < hp->n_layer_all;
        if (b.used[i] == USE_APART) continue;
        if (b.used[i]) {
            if (in_mtp) b.used[i] = USE_MTP;
            if (b.used[i] == USE_GPU) m->n_bound++;
            else if (b.used[i] == USE_CPU) m->n_cpu++;
            else m->n_mtp++;
            continue;
        }
        if (in_mtp) {
            m->n_skipped++;
            continue;
        }
        magma_errf(err, err_len, "tensor %s is not used by the engine", name);
        goto fail;
    }
    const int ple_apart = m->ple_gguf.base != NULL;  // the table from --ple's file, last in cpu
    m->n_cpu += (uint32_t)ple_apart;
    m->bound = calloc(m->n_bound + 1, sizeof *m->bound);
    m->cpu = calloc(m->n_cpu + 1, sizeof *m->cpu);
    m->mtp_tensors = calloc(m->n_mtp + 1, sizeof *m->mtp_tensors);
    if (!m->bound || !m->cpu || !m->mtp_tensors) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    for (uint64_t i = 0, k = 0, c = 0, x = 0; i < g->n_tensors; i++) {
        if (b.used[i] == USE_GPU) m->bound[k++] = &g->tensors[i];
        else if (b.used[i] == USE_CPU) m->cpu[c++] = &g->tensors[i];
        else if (b.used[i] == USE_MTP) m->mtp_tensors[x++] = &g->tensors[i];
    }
    if (ple_apart) m->cpu[m->n_cpu - 1] = m->ple_embd;
    qsort(m->bound, m->n_bound, sizeof *m->bound, by_offset);
    qsort(m->mtp_tensors, m->n_mtp, sizeof *m->mtp_tensors, by_offset);
    free(b.used);
    return 0;
fail:
    free(b.used);
    return -1;
}

static uint32_t experts_override;  // magma_model_set_experts; 0: the model's own count

void magma_model_set_experts(uint32_t n) {
    experts_override = n;
}

void magma_model_set_ple(const char *path) {
    ple_path = path;
}

int magma_model_open(magma_model *m, const char *path, char *err, size_t err_len) {
    memset(m, 0, sizeof *m);
    if (magma_gguf_open(&m->gguf, path, magma_arch_names, err, err_len) != 0) return -1;
    if (bind_model(m, err, err_len) != 0) {
        magma_model_close(m);
        return -1;
    }
    // The router keeps its n best experts at the weights they have among the model's own count
    // (n_expert_norm): over the n alone each would grow to fill the dropped ones' share, further
    // from the model. Fewer experts change the output, more would route to experts the model never
    // trained together.
    if (experts_override) {
        if (experts_override > m->hp.n_expert_used) {
            magma_errf(err, err_len, "--experts %u: the model routes %u experts a token, the most it takes",
                       experts_override, m->hp.n_expert_used);
            magma_model_close(m);
            return -1;
        }
        m->hp.n_expert_used = experts_override;
    }
    return 0;
}

void magma_model_close(magma_model *m) {
    free(m->bound);
    free(m->cpu);
    free(m->mtp_tensors);
    magma_gguf_close(&m->gguf);
    magma_gguf_close(&m->ple_gguf);
    memset(m, 0, sizeof *m);
}

const magma_gguf *magma_tensor_file(const magma_model *m, const magma_tensor *t) {
    return t == m->ple_embd && m->ple_gguf.base ? &m->ple_gguf : &m->gguf;
}

const uint8_t *magma_tensor_data(const magma_model *m, const magma_tensor *t) {
    const magma_gguf *g = magma_tensor_file(m, t);
    return g->base + g->data_start + t->offset;
}

uint64_t magma_tensor_row_bytes(const magma_tensor *t) {
    uint32_t block, bytes;
    magma_type_block(t->type, &block, &bytes);
    return t->ne[0] / block * bytes;
}

uint64_t magma_expert_offset(const magma_model *m, uint32_t il, int proj, uint32_t e) {
    const magma_layer *L = &m->layers[il];
    return m->gguf.data_start + L->exps[proj]->offset + (uint64_t)e * L->expert_bytes[proj];
}

uint64_t magma_expert_total(const magma_model *m) {
    uint64_t total = 0;
    for (uint32_t il = 0; il < m->hp.n_layer; il++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) total += m->layers[il].expert_bytes[p] * m->hp.n_expert;
    return total;
}

int magma_is_expert_tensor(const magma_model *m, const magma_tensor *t) {
    for (uint32_t il = 0; il < m->hp.n_layer; il++)
        for (int p = 0; p < MAGMA_N_PROJ; p++)
            if (m->layers[il].exps[p] == t) return 1;
    for (int p = 0; m->has_mtp && p < MAGMA_N_PROJ; p++)
        if (m->mtp.exps[p] == t) return 1;
    return 0;
}

const magma_layer *magma_layer_at(const magma_model *m, uint32_t il) {
    if (il < m->hp.n_layer) return &m->layers[il];
    return il == m->hp.n_layer && m->has_mtp ? &m->mtp : NULL;
}

int magma_is_mtp_tensor(const magma_model *m, const magma_tensor *t) {
    for (uint32_t i = 0; i < m->n_mtp; i++)
        if (m->mtp_tensors[i] == t) return 1;
    return 0;
}

int magma_is_copied_router(const magma_model *m, const magma_tensor *t) {
    for (uint32_t il = 0; il < m->hp.n_layer; il++)
        if (m->layers[il].router == t) return t->type == MAGMA_T_F32;
    return 0;
}

int magma_split_ranges(const uint64_t *start, const uint64_t *len, uint32_t n, uint64_t page, uint64_t max_len,
                     magma_range *out, int max_out, int *range_of, char *err, size_t err_len) {
    int nr = 0;
    uint64_t end = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t s = start[i], e = s + len[i];
        if (i > 0 && s < start[i - 1]) {
            magma_errf(err, err_len, "extents are not sorted");
            return -1;
        }
        if (nr == 0 || s > end + page || round_up(e, page) - out[nr - 1].start > max_len) {
            if (nr > 0) out[nr - 1].len = round_up(end, page) - out[nr - 1].start;
            if (nr == max_out) {
                magma_errf(err, err_len, "more than %d buffers needed", max_out);
                return -1;
            }
            out[nr].start = s / page * page;
            out[nr].len = 0;
            nr++;
            end = s;
            if (round_up(e, page) - out[nr - 1].start > max_len) {
                magma_errf(err, err_len, "a tensor of %llu bytes does not fit a buffer of %llu", (unsigned long long)len[i],
                         (unsigned long long)max_len);
                return -1;
            }
        }
        if (e > end) end = e;
        range_of[i] = nr - 1;
    }
    if (nr > 0) out[nr - 1].len = round_up(end, page) - out[nr - 1].start;
    return nr;
}
