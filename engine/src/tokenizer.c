// Text to token ids and back. Each part names the llama.cpp function it follows
// (src/llama-vocab.cpp, src/unicode.cpp of the reference build); where the reference does
// something subtle, the comment says what.
#include "tokenizer.h"

#include <stdlib.h>
#include <string.h>
#include "bytes.h"
#include "unicode.h"

// llama.cpp's token types as stored in tokenizer.ggml.token_type (enum llama_token_type).
enum { TT_UNDEFINED = 0, TT_NORMAL = 1, TT_UNKNOWN = 2, TT_CONTROL = 3, TT_USER_DEFINED = 4, TT_UNUSED = 5, TT_BYTE = 6 };

typedef struct {
    const uint8_t *ptr;
    uint32_t len;
} span;

typedef struct {
    span left, right;
} merge;

struct magma_tokenizer {
    uint32_t n_vocab;
    span *text;          // per id, pointing into the GGUF
    uint8_t *type;       // per id, TT_*
    uint32_t *tok_slot;  // text to id, open addressing: id + 1, 0 empty
    uint32_t tok_mask;
    merge *merges;          // by rank
    uint32_t *merge_slot;   // pair to rank, open addressing: rank + 1, 0 empty
    uint32_t merge_mask;
    uint32_t *special;  // ids split out before the rest, longest text first
    uint32_t n_special;
    uint8_t special_first[256];  // 1 for a byte some special token's text starts with
    int add_bos, add_eos;
    int ignore_merges;  // a word that is a token in full is that token, without merges
    uint32_t bos, eos;
    uint32_t eog[MAGMA_TOK_MAX_EOG];  // end-of-generation ids, ascending
    uint32_t n_eog;
    uint8_t *piece_data;  // every token's decoded bytes, back to back
    uint64_t *piece_off;  // n_vocab + 1 offsets into piece_data
    uint16_t byte_cpt[256];  // GPT-2 bytes_to_unicode: the code point standing for each byte
    int16_t cpt_byte[324];   // its inverse, -1 where a code point stands for no byte
};

static int is_special_type(uint8_t t) { return t == TT_CONTROL || t == TT_USER_DEFINED || t == TT_UNKNOWN; }

static uint32_t fnv(uint32_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

static uint32_t hash_text(const uint8_t *p, size_t n) { return fnv(2166136261u, p, n); }

// The left length goes into the hash so that "ab"+"c" and "a"+"bc" differ.
static uint32_t hash_pair(const uint8_t *a, size_t an, const uint8_t *b, size_t bn) {
    const uint32_t len = (uint32_t)an;
    return fnv(fnv(fnv(2166136261u, a, an), (const uint8_t *)&len, sizeof len), b, bn);
}

static uint32_t table_mask(uint64_t n) {
    uint64_t size = 1024;
    while (size < 2 * n) size *= 2;
    return (uint32_t)(size - 1);
}

int64_t magma_tok_find(const magma_tokenizer *t, const char *text, size_t len) {
    const uint8_t *p = (const uint8_t *)text;
    for (uint32_t s = hash_text(p, len) & t->tok_mask;; s = (s + 1) & t->tok_mask) {
        const uint32_t v = t->tok_slot[s];
        if (v == 0) return -1;
        const span *x = &t->text[v - 1];
        if (x->len == len && memcmp(x->ptr, p, len) == 0) return v - 1;
    }
}

// llama_vocab::impl::find_bpe_rank: the rank of the merge of a and b, or -1.
static int64_t find_rank(const magma_tokenizer *t, const uint8_t *a, size_t an, const uint8_t *b, size_t bn) {
    for (uint32_t s = hash_pair(a, an, b, bn) & t->merge_mask;; s = (s + 1) & t->merge_mask) {
        const uint32_t v = t->merge_slot[s];
        if (v == 0) return -1;
        const merge *m = &t->merges[v - 1];
        if (m->left.len == an && m->right.len == bn && memcmp(m->left.ptr, a, an) == 0 &&
            memcmp(m->right.ptr, b, bn) == 0)
            return v - 1;
    }
}

// unicode_byte_to_utf8_map: printable Latin-1 bytes stand for themselves, the others for 256 on.
static void build_byte_map(magma_tokenizer *t) {
    memset(t->cpt_byte, 0xFF, sizeof t->cpt_byte);
    uint32_t n = 0;
    for (uint32_t b = 0; b < 256; b++) {
        const int self = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        t->byte_cpt[b] = (uint16_t)(self ? b : 256 + n++);
        t->cpt_byte[t->byte_cpt[b]] = (int16_t)b;
    }
}

// Walks a GGUF string array: element i's text at *p, advancing *p. The parser already checked
// that every element lies inside the file.
static span next_str(const uint8_t **p) {
    uint64_t len;
    memcpy(&len, *p, sizeof len);
    span s = {*p + sizeof len, (uint32_t)len};
    *p += sizeof len + len;
    return s;
}

// llama_decode_text: each code point of a token's text back to the byte it stands for; a code
// point that stands for none is written as llama.cpp writes it.
static int decode_text(const magma_tokenizer *t, span s, magma_bytes *out) {
    size_t off = 0;
    while (off < s.len) {
        const uint32_t cpt = magma_utf8_next(s.ptr, s.len, &off);
        if (cpt < sizeof t->cpt_byte / sizeof t->cpt_byte[0] && t->cpt_byte[cpt] >= 0) {
            const uint8_t b = (uint8_t)t->cpt_byte[cpt];
            if (magma_bytes_put(out, &b, 1)) return -1;
            continue;
        }
        uint8_t u[4];
        const int n = magma_utf8_put(cpt, u);
        char hex[3 * 4 + 1];
        for (int i = 0; i < n; i++) {
            static const char digits[] = "0123456789abcdef";
            hex[2 * i] = digits[u[i] >> 4];
            hex[2 * i + 1] = digits[u[i] & 15];
        }
        if (magma_bytes_puts(out, "[UNK_BYTE_0x") || magma_bytes_put(out, hex, 2 * (size_t)n) ||
            magma_bytes_put(out, s.ptr, s.len) || magma_bytes_puts(out, "]"))
            return -1;
    }
    return 0;
}

// Code points of letters in scripts other than Latin, first and last of each block. What is not
// here counts as Latin's company: Latin itself (to U+024F and U+1E00 to U+1EFF), IPA, combining
// marks, punctuation, currency, arrows, mathematics, box drawing, dingbats, emoji, private use.
static const uint32_t other_scripts[][2] = {
    {0x0370, 0x03FF},   {0x0400, 0x052F},   {0x0530, 0x058F}, {0x0590, 0x05FF}, {0x0600, 0x08FF}, {0x0900, 0x0DFF},
    {0x0E00, 0x0EFF},   {0x0F00, 0x0FFF},   {0x1000, 0x109F}, {0x10A0, 0x10FF}, {0x1100, 0x11FF}, {0x1200, 0x139F},
    {0x13A0, 0x1DBF},   {0x1F00, 0x1FFF},   {0x2C00, 0x2DFF}, {0x2E80, 0x2FFF}, {0x3000, 0x303F}, {0x3040, 0x30FF},
    {0x3100, 0x312F},   {0x3130, 0x318F},   {0x3190, 0x31FF}, {0x3200, 0x33FF}, {0x3400, 0x9FFF}, {0xA000, 0xA4CF},
    {0xA640, 0xA69F},   {0xA800, 0xABFF},   {0xAC00, 0xD7FF}, {0xF900, 0xFAFF}, {0xFB1D, 0xFDFF}, {0xFE30, 0xFE4F},
    {0xFE70, 0xFEFC},   {0xFF00, 0xFFEF},   {0x10000, 0x1CFFF}, {0x1E000, 0x1EFFF}, {0x20000, 0x3FFFF},
};

// Whether bytes hold a letter of other_scripts. A character cut after its first byte counts when
// that byte can only start one of them: 0xCE to 0xE0 (Greek to the Indic scripts) and 0xE3 to
// 0xEE (CJK, Hangul). 0xE1 (Georgian and Hangul's jamo, but Vietnamese's Latin too), 0xE2
// (punctuation and symbols), 0xEF and 0xF0 (emoji and their selectors) do not; neither does the
// tail of a character cut before these bytes.
static int other_script(const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n;) {
        const uint8_t c = b[i];
        const size_t size = c >= 0xC2 && c <= 0xDF ? 2 : c >= 0xE0 && c <= 0xEF ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 1;
        if (size == 1) {
            i++;
            continue;
        }
        int whole = i + size <= n;
        for (size_t k = 1; whole && k < size; k++) whole = (b[i + k] & 0xC0) == 0x80;
        if (!whole) {
            if ((c >= 0xCE && c <= 0xE0) || (c >= 0xE3 && c <= 0xEE)) return 1;
            i++;
            continue;
        }
        uint32_t cp = c & (size == 2 ? 0x1Fu : size == 3 ? 0x0Fu : 0x07u);
        for (size_t k = 1; k < size; k++) cp = cp << 6 | (b[i + k] & 0x3Fu);
        for (size_t r = 0; r < sizeof other_scripts / sizeof other_scripts[0]; r++)
            if (cp >= other_scripts[r][0] && cp <= other_scripts[r][1]) return 1;
        i += size;
    }
    return 0;
}

int magma_tok_latin(const magma_gguf *g, uint32_t n_vocab, uint8_t *latin, char *err, size_t err_len) {
    uint64_t n_tok, n_type;
    const uint8_t *d_tok, *d_type;
    if (magma_gguf_array(g, "tokenizer.ggml.tokens", MAGMA_V_STRING, &n_tok, &d_tok, err, err_len) != 0 ||
        magma_gguf_array(g, "tokenizer.ggml.token_type", MAGMA_V_I32, &n_type, &d_type, err, err_len) != 0)
        return -1;
    if (n_tok != n_vocab || n_type != n_vocab) {
        magma_errf(err, err_len, "%llu tokens and %llu token types for a vocabulary of %u", (unsigned long long)n_tok,
                   (unsigned long long)n_type, n_vocab);
        return -1;
    }
    magma_tokenizer map;  // the byte map alone
    build_byte_map(&map);
    magma_bytes piece = {0};
    for (uint32_t id = 0; id < n_vocab; id++) {
        const span s = next_str(&d_tok);
        int32_t ty;
        memcpy(&ty, d_type + (size_t)id * sizeof ty, sizeof ty);
        if (ty != TT_NORMAL) {  // a special token's text is its own; undefined and unused tokens decode to nothing
            latin[id] = (uint8_t)!(is_special_type((uint8_t)ty) && other_script(s.ptr, s.len));
            continue;
        }
        // the bytes the token stands for; a code point that stands for none is judged as itself
        piece.n = 0;
        size_t off = 0;
        while (off < s.len) {
            const size_t at = off;
            const uint32_t cpt = magma_utf8_next(s.ptr, s.len, &off);
            const int known = cpt < sizeof map.cpt_byte / sizeof map.cpt_byte[0] && map.cpt_byte[cpt] >= 0;
            const uint8_t b = known ? (uint8_t)map.cpt_byte[cpt] : 0;
            if (known ? magma_bytes_put(&piece, &b, 1) : magma_bytes_put(&piece, s.ptr + at, off - at)) {
                magma_bytes_free(&piece);
                magma_errf(err, err_len, "out of memory");
                return -1;
            }
        }
        latin[id] = (uint8_t)!other_script((const uint8_t *)piece.p, piece.n);
    }
    magma_bytes_free(&piece);
    return 0;
}

static int ascending(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

// Whether a proper suffix of a is a prefix of b, or a equals b.
static int overlaps(span a, span b) {
    if (a.len == b.len && memcmp(a.ptr, b.ptr, a.len) == 0) return 1;
    for (uint32_t k = 1; k < a.len && k < b.len; k++)
        if (memcmp(a.ptr + a.len - k, b.ptr, k) == 0) return 1;
    return 0;
}

static int read_flag(const magma_gguf *g, const char *key, int *out, char *err, size_t err_len) {
    const magma_kv *kv = magma_gguf_find(g, key);
    if (!kv) return 0;  // llama.cpp's default for a qwen35 BPE vocabulary: off
    if (kv->type != MAGMA_V_BOOL) {
        magma_errf(err, err_len, "%s is not a bool", key);
        return -1;
    }
    *out = kv->num.u != 0;
    return 0;
}

static int read_id(const magma_gguf *g, const char *key, uint32_t n_vocab, uint32_t *out, char *err, size_t err_len) {
    uint64_t v;
    if (magma_gguf_uint(g, key, &v, err, err_len) != 0) return -1;
    if (v >= n_vocab) {
        magma_errf(err, err_len, "%s is %llu, outside the vocabulary", key, (unsigned long long)v);
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

magma_tokenizer *magma_tok_load(const magma_gguf *g, char *err, size_t err_len) {
    magma_str model, pre;
    if (magma_gguf_string(g, "tokenizer.ggml.model", &model, err, err_len) != 0) return NULL;
    if (!magma_str_eq(model, "gpt2")) {
        magma_errf(err, err_len, "tokenizer.ggml.model is %.*s; only gpt2 (BPE) is ported", (int)model.len, model.ptr);
        return NULL;
    }
    if (magma_gguf_string(g, "tokenizer.ggml.pre", &pre, err, err_len) != 0) return NULL;
    // qwen4 is qwen35's split with ignore_merges (llama-vocab.cpp, the tokenizer_pre choice).
    const int ignore_merges = magma_str_eq(pre, "qwen4");
    if (!magma_str_eq(pre, "qwen35") && !ignore_merges) {
        magma_errf(err, err_len, "tokenizer.ggml.pre is %.*s; only qwen35 and qwen4 are ported", (int)pre.len, pre.ptr);
        return NULL;
    }
    // Decoding here never cleans spaces, llama.cpp's qwen35 default; a file asking for it is refused.
    int clean_spaces = 0;
    if (read_flag(g, "tokenizer.ggml.clean_spaces", &clean_spaces, err, err_len) != 0) return NULL;
    if (clean_spaces) {
        magma_errf(err, err_len, "tokenizer.ggml.clean_spaces is true; only decoding without it is ported");
        return NULL;
    }
    uint64_t n_tok, n_type, n_merge;
    const uint8_t *d_tok, *d_type, *d_merge;
    if (magma_gguf_array(g, "tokenizer.ggml.tokens", MAGMA_V_STRING, &n_tok, &d_tok, err, err_len) != 0 ||
        magma_gguf_array(g, "tokenizer.ggml.token_type", MAGMA_V_I32, &n_type, &d_type, err, err_len) != 0 ||
        magma_gguf_array(g, "tokenizer.ggml.merges", MAGMA_V_STRING, &n_merge, &d_merge, err, err_len) != 0)
        return NULL;
    if (n_tok == 0 || n_tok != n_type || n_tok >= UINT32_MAX / 2 || n_merge >= UINT32_MAX / 2) {
        magma_errf(err, err_len, "%llu tokens, %llu token types, %llu merges", (unsigned long long)n_tok,
                 (unsigned long long)n_type, (unsigned long long)n_merge);
        return NULL;
    }
    magma_tokenizer *t = calloc(1, sizeof *t);
    if (!t) goto oom;
    t->n_vocab = (uint32_t)n_tok;
    t->ignore_merges = ignore_merges;
    t->tok_mask = table_mask(n_tok);
    t->merge_mask = table_mask(n_merge);
    t->text = malloc(n_tok * sizeof *t->text);
    t->type = malloc(n_tok);
    t->tok_slot = calloc((size_t)t->tok_mask + 1, sizeof *t->tok_slot);
    t->merges = malloc((n_merge ? n_merge : 1) * sizeof *t->merges);
    t->merge_slot = calloc((size_t)t->merge_mask + 1, sizeof *t->merge_slot);
    t->special = malloc(n_tok * sizeof *t->special);
    t->piece_off = malloc((n_tok + 1) * sizeof *t->piece_off);
    if (!t->text || !t->type || !t->tok_slot || !t->merges || !t->merge_slot || !t->special || !t->piece_off) goto oom;
    build_byte_map(t);

    for (uint32_t id = 0; id < t->n_vocab; id++) {
        t->text[id] = next_str(&d_tok);
        int32_t v;
        memcpy(&v, d_type + 4 * (size_t)id, sizeof v);
        // llama.cpp reads any other value as undefined.
        t->type[id] = (uint8_t)(v >= TT_UNDEFINED && v <= TT_BYTE ? v : TT_UNDEFINED);
        if (t->type[id] == TT_BYTE) {
            // llama.cpp aborts when it decodes a byte-type token of a BPE vocabulary.
            magma_errf(err, err_len, "token %u is of the byte type, which llama.cpp cannot decode in a BPE vocabulary", id);
            goto fail;
        }
        // token_to_id[word] = id: a text given twice maps to its last id.
        const span *s = &t->text[id];
        uint32_t slot = hash_text(s->ptr, s->len) & t->tok_mask;
        while (t->tok_slot[slot]) {
            const span *x = &t->text[t->tok_slot[slot] - 1];
            if (x->len == s->len && memcmp(x->ptr, s->ptr, s->len) == 0) break;
            slot = (slot + 1) & t->tok_mask;
        }
        t->tok_slot[slot] = id + 1;
    }

    // llama.cpp marks these texts as control when the file does not; the engine takes the types
    // as stored, so a file where they are ordinary tokens is refused. Only the Qwen family's
    // texts are listed: llama.cpp's full lists name other families' tokens, and for Ornith's
    // file the reference's load log reports no such change.
    static const char *const control_texts[] = {"<|im_end|>",  "<|endoftext|>", "<|fim_prefix|>",
                                                "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>",
                                                "<|fim_repo|>", "<|repo_name|>", "<|file_sep|>"};
    for (size_t k = 0; k < sizeof control_texts / sizeof control_texts[0]; k++) {
        const int64_t id = magma_tok_find(t, control_texts[k], strlen(control_texts[k]));
        if (id >= 0 && !is_special_type(t->type[id])) {
            magma_errf(err, err_len, "token %lld %s is not of a special type; llama.cpp would make it a control token",
                     (long long)id, control_texts[k]);
            goto fail;
        }
    }

    // The merges, "left right" split at the first space after the first byte; a merge without
    // one is the empty pair. The first rank of a pair given twice wins (bpe_ranks.emplace).
    for (uint32_t r = 0; r < (uint32_t)n_merge; r++) {
        const span w = next_str(&d_merge);
        const uint8_t *sep = w.len > 1 ? memchr(w.ptr + 1, ' ', w.len - 1) : NULL;
        merge m = {{w.ptr, 0}, {w.ptr, 0}};
        if (sep) {
            m.left.len = (uint32_t)(sep - w.ptr);
            m.right = (span){sep + 1, (uint32_t)(w.len - m.left.len - 1)};
        }
        t->merges[r] = m;
        uint32_t slot = hash_pair(m.left.ptr, m.left.len, m.right.ptr, m.right.len) & t->merge_mask;
        int dup = 0;
        while (t->merge_slot[slot] && !dup) {
            const merge *x = &t->merges[t->merge_slot[slot] - 1];
            dup = x->left.len == m.left.len && x->right.len == m.right.len &&
                  memcmp(x->left.ptr, m.left.ptr, m.left.len) == 0 && memcmp(x->right.ptr, m.right.ptr, m.right.len) == 0;
            if (!dup) slot = (slot + 1) & t->merge_mask;
        }
        if (!dup) t->merge_slot[slot] = r + 1;
    }

    // cache_special_tokens: control, user-defined and unknown tokens, longest text first.
    // llama.cpp's std::sort leaves the order of equal lengths unspecified; it cannot matter when
    // no two of them overlap in a text, which is checked.
    uint64_t *keys = malloc(n_tok * sizeof *keys);  // longer first, then the lower id
    if (!keys) goto oom;
    for (uint32_t id = 0; id < t->n_vocab; id++)
        if (is_special_type(t->type[id])) keys[t->n_special++] = (uint64_t)(UINT32_MAX - t->text[id].len) << 32 | id;
    qsort(keys, t->n_special, sizeof *keys, ascending);
    for (uint32_t i = 0; i < t->n_special; i++) {
        t->special[i] = (uint32_t)keys[i];
        const span s = t->text[t->special[i]];
        if (s.len) t->special_first[s.ptr[0]] = 1;
    }
    free(keys);
    for (uint32_t i = 0; i < t->n_special; i++) {
        for (uint32_t j = i + 1; j < t->n_special && t->text[t->special[j]].len == t->text[t->special[i]].len; j++) {
            const span a = t->text[t->special[i]], b = t->text[t->special[j]];
            if (overlaps(a, b) || overlaps(b, a)) {
                magma_errf(err, err_len, "special tokens %u and %u have the same length and overlap; llama.cpp's order "
                         "between them is unspecified", t->special[i], t->special[j]);
                goto fail;
            }
        }
    }

    if (read_flag(g, "tokenizer.ggml.add_bos_token", &t->add_bos, err, err_len) != 0 ||
        read_flag(g, "tokenizer.ggml.add_eos_token", &t->add_eos, err, err_len) != 0)
        goto fail;
    if ((t->add_bos && read_id(g, "tokenizer.ggml.bos_token_id", t->n_vocab, &t->bos, err, err_len) != 0) ||
        (t->add_eos && read_id(g, "tokenizer.ggml.eos_token_id", t->n_vocab, &t->eos, err, err_len) != 0))
        goto fail;

    // The end-of-generation set of llama_vocab::impl::load: the Qwen family's texts among its
    // list (the end texts and the FIM pad, repo and file separator), then the file's eos, eot
    // and eom ids when given.
    static const char *const eog_texts[] = {"<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|fim_repo|>",
                                            "<|repo_name|>", "<|file_sep|>"};
    static const char *const eog_keys[] = {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                           "tokenizer.ggml.eom_token_id"};
    for (size_t k = 0; k < sizeof eog_texts / sizeof eog_texts[0] + sizeof eog_keys / sizeof eog_keys[0]; k++) {
        int64_t id;
        if (k < sizeof eog_texts / sizeof eog_texts[0]) {
            id = magma_tok_find(t, eog_texts[k], strlen(eog_texts[k]));
        } else {
            const char *key = eog_keys[k - sizeof eog_texts / sizeof eog_texts[0]];
            uint32_t v;
            if (!magma_gguf_find(g, key)) continue;
            if (read_id(g, key, t->n_vocab, &v, err, err_len) != 0) goto fail;
            id = v;
        }
        uint32_t i = 0;
        while (id >= 0 && i < t->n_eog && t->eog[i] < (uint32_t)id) i++;
        if (id < 0 || (i < t->n_eog && t->eog[i] == (uint32_t)id)) continue;
        // eog_texts and eog_keys hold MAGMA_TOK_MAX_EOG entries in all, so the set always fits
        memmove(t->eog + i + 1, t->eog + i, (t->n_eog - i) * sizeof *t->eog);
        t->eog[i] = (uint32_t)id;
        t->n_eog++;
    }

    // cache_token_to_piece, built with special true.
    magma_bytes pieces = {0};
    for (uint32_t id = 0; id < t->n_vocab; id++) {
        t->piece_off[id] = pieces.n;
        const uint8_t ty = t->type[id];
        int bad = 0;
        if (is_special_type(ty)) bad = magma_bytes_put(&pieces, t->text[id].ptr, t->text[id].len);
        else if (ty == TT_NORMAL) bad = decode_text(t, t->text[id], &pieces);
        // undefined and unused tokens decode to nothing
        if (bad) {
            magma_bytes_free(&pieces);
            goto oom;
        }
    }
    t->piece_off[t->n_vocab] = pieces.n;
    t->piece_data = pieces.p ? (uint8_t *)pieces.p : malloc(1);
    if (!t->piece_data) goto oom;
    return t;
oom:
    magma_errf(err, err_len, "out of memory loading the vocabulary");
fail:
    magma_tok_free(t);
    return NULL;
}

void magma_tok_free(magma_tokenizer *t) {
    if (!t) return;
    free(t->text);
    free(t->type);
    free(t->tok_slot);
    free(t->merges);
    free(t->merge_slot);
    free(t->special);
    free(t->piece_data);
    free(t->piece_off);
    free(t);
}

uint32_t magma_tok_n_vocab(const magma_tokenizer *t) { return t->n_vocab; }
uint32_t magma_tok_n_special(const magma_tokenizer *t) { return t->n_special; }

uint32_t magma_tok_eog(const magma_tokenizer *t, const uint32_t **ids) {
    *ids = t->eog;
    return t->n_eog;
}

int magma_tok_is_eog(const magma_tokenizer *t, uint32_t id) {
    for (uint32_t i = 0; i < t->n_eog; i++)
        if (t->eog[i] == id) return 1;
    return 0;
}

int magma_tok_is_control(const magma_tokenizer *t, uint32_t id) { return id < t->n_vocab && t->type[id] == TT_CONTROL; }

const uint8_t *magma_tok_piece(const magma_tokenizer *t, uint32_t id, size_t *len) {
    if (id >= t->n_vocab) return NULL;
    *len = (size_t)(t->piece_off[id + 1] - t->piece_off[id]);
    return t->piece_data + t->piece_off[id];
}

// ---- encoding ----

typedef struct {
    uint32_t start, n;  // bytes of the encoded word
    int32_t prev, next;
} symbol;

typedef struct {
    uint32_t rank;
    int32_t left, right;
    uint32_t left_n, right_n;  // the two symbols' lengths when the pair was queued
} bigram;

// The buffers of one encode call, grown as needed.
typedef struct {
    uint32_t *cpts;
    size_t cpts_cap;
    uint32_t *words;  // word lengths in code points
    size_t words_cap;
    uint8_t *enc;
    size_t enc_cap;
    symbol *sym;
    size_t sym_cap;
    bigram *heap;
    size_t heap_n, heap_cap;
    uint32_t **ids;
    size_t *n_ids, *cap_ids;
} work;

static int grow(void **p, size_t *cap, size_t need, size_t elem) {
    if (need <= *cap) return 0;
    size_t cap2 = *cap ? *cap : 256;
    while (cap2 < need) cap2 *= 2;
    void *more = realloc(*p, cap2 * elem);
    if (!more) return -1;
    *p = more;
    *cap = cap2;
    return 0;
}

static int push_id(work *w, uint32_t id) {
    if (grow((void **)w->ids, w->cap_ids, *w->n_ids + 1, sizeof **w->ids)) return -1;
    (*w->ids)[(*w->n_ids)++] = id;
    return 0;
}

// llm_bigram_bpe::comparator: the lowest rank first, then the leftmost.
static int before(const bigram *a, const bigram *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}

static int heap_push(work *w, bigram b) {
    if (grow((void **)&w->heap, &w->heap_cap, w->heap_n + 1, sizeof *w->heap)) return -1;
    size_t i = w->heap_n++;
    while (i > 0 && before(&b, &w->heap[(i - 1) / 2])) {
        w->heap[i] = w->heap[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    w->heap[i] = b;
    return 0;
}

static bigram heap_pop(work *w) {
    const bigram top = w->heap[0], last = w->heap[--w->heap_n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= w->heap_n) break;
        if (c + 1 < w->heap_n && before(&w->heap[c + 1], &w->heap[c])) c++;
        if (!before(&w->heap[c], &last)) break;
        w->heap[i] = w->heap[c];
        i = c;
    }
    if (w->heap_n) w->heap[i] = last;
    return top;
}

// llm_tokenizer_bpe_session::add_new_bigram
static int add_bigram(const magma_tokenizer *t, work *w, int32_t left, int32_t right) {
    if (left < 0 || right < 0) return 0;
    const symbol *l = &w->sym[left], *r = &w->sym[right];
    const int64_t rank = find_rank(t, w->enc + l->start, l->n, w->enc + r->start, r->n);
    if (rank < 0) return 0;
    return heap_push(w, (bigram){(uint32_t)rank, left, right, l->n, r->n});
}

// llm_tokenizer_bpe_session::tokenize for one byte-encoded word of len bytes in w->enc.
static int bpe_word(const magma_tokenizer *t, work *w, uint32_t len) {
    static const uint8_t utf8_len[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};  // unicode_len_utf8
    if (t->ignore_merges) {  // llm_tokenizer_bpe_session::tokenize, before the merges
        const int64_t id = magma_tok_find(t, (const char *)w->enc, len);
        if (id >= 0) return push_id(w, (uint32_t)id);
    }
    if (grow((void **)&w->sym, &w->sym_cap, len, sizeof *w->sym)) return -1;
    int32_t n = 0;
    for (uint32_t off = 0; off < len;) {
        uint32_t k = utf8_len[w->enc[off] >> 4];
        if (k > len - off) k = len - off;
        w->sym[n] = (symbol){off, k, n - 1, off + k == len ? -1 : n + 1};
        off += k;
        n++;
    }
    w->heap_n = 0;
    for (int32_t i = 1; i < n; i++)
        if (add_bigram(t, w, i - 1, i)) return -1;
    while (w->heap_n) {
        const bigram b = heap_pop(w);
        symbol *l = &w->sym[b.left], *r = &w->sym[b.right];
        // A pair is stale once either symbol has changed: symbols only grow, and a merged-away
        // symbol has length 0, so equal lengths mean the text llama.cpp compares is the same.
        if (l->n == 0 || r->n == 0 || l->n != b.left_n || r->n != b.right_n) continue;
        l->n += r->n;
        r->n = 0;
        l->next = r->next;
        if (r->next >= 0) w->sym[r->next].prev = b.left;
        if (add_bigram(t, w, l->prev, b.left) || add_bigram(t, w, b.left, l->next)) return -1;
    }
    for (int32_t i = 0; i < n; i++) {
        const symbol *s = &w->sym[i];
        if (s->n == 0) continue;
        const int64_t id = magma_tok_find(t, (const char *)w->enc + s->start, s->n);
        if (id >= 0) {
            if (push_id(w, (uint32_t)id)) return -1;
            continue;
        }
        // No token for the symbol: one token per byte where the byte alone is a token.
        for (uint32_t k = 0; k < s->n; k++) {
            const int64_t b = magma_tok_find(t, (const char *)w->enc + s->start + k, 1);
            if (b >= 0 && push_id(w, (uint32_t)b)) return -1;
        }
    }
    return 0;
}

#define OUT_OF_RANGE 0xFFFFFFFFu

static uint32_t cpt_at(const uint32_t *c, size_t n, size_t pos) { return pos < n ? c[pos] : OUT_OF_RANGE; }
static uint16_t flags_at(const uint32_t *c, size_t n, size_t pos) { return pos < n ? magma_unicode_flags(c[pos]) : 0; }

// unicode_regex_split_custom_qwen35, the hand-written form of the qwen35 regex
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// over the n code points of c; writes each word's length to words and returns their count.
static size_t split_qwen35(const uint32_t *c, size_t n, uint32_t *words) {
    enum { LM = MAGMA_U_LETTER | MAGMA_U_MARK, WLMN = MAGMA_U_WHITESPACE | MAGMA_U_LETTER | MAGMA_U_MARK | MAGMA_U_NUMBER };
    size_t n_words = 0, prev = 0, pos = 0;
#define ADD_WORD(end) \
    do { \
        if ((end) > prev) words[n_words++] = (uint32_t)((end) - prev); \
        prev = (end); \
    } while (0)
    while (pos < n) {
        const uint32_t cpt = c[pos];
        const uint16_t f = magma_unicode_flags(cpt);
        // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if (cpt == '\'' && pos + 1 < n) {
            const uint32_t c1 = magma_unicode_lower_ascii(c[pos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                ADD_WORD(pos);
                continue;
            }
            if (pos + 2 < n) {
                const uint32_t c2 = magma_unicode_lower_ascii(c[pos + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += 3;
                    ADD_WORD(pos);
                    continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || (f & MAGMA_U_NUMBER))) {
            if ((f & LM) || (flags_at(c, n, pos + 1) & LM)) {
                pos++;
                while (flags_at(c, n, pos) & LM) pos++;
                ADD_WORD(pos);
                continue;
            }
        }
        // \p{N}
        if (f & MAGMA_U_NUMBER) {
            pos++;
            ADD_WORD(pos);
            continue;
        }
        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*; past the end the flags are 0, which stops the run
        uint16_t f2 = cpt == ' ' ? flags_at(c, n, pos + 1) : f;
        if (!(f2 & WLMN) && f) {
            pos += cpt == ' ';
            while (!(f2 & WLMN) && f2) f2 = flags_at(c, n, ++pos);
            uint32_t c2 = cpt_at(c, n, pos);
            while (c2 == '\r' || c2 == '\n') c2 = cpt_at(c, n, ++pos);
            ADD_WORD(pos);
            continue;
        }
        size_t n_ws = 0, last_rn_end = 0;
        while (flags_at(c, n, pos + n_ws) & MAGMA_U_WHITESPACE) {
            const uint32_t c2 = c[pos + n_ws];
            if (c2 == '\r' || c2 == '\n') last_rn_end = pos + n_ws + 1;
            n_ws++;
        }
        // \s*[\r\n]+
        if (last_rn_end > 0) {
            pos = last_rn_end;
            ADD_WORD(pos);
            continue;
        }
        // \s+(?!\S)
        if (n_ws > 1 && cpt_at(c, n, pos + n_ws) != OUT_OF_RANGE) {
            pos += n_ws - 1;
            ADD_WORD(pos);
            continue;
        }
        // \s+
        if (n_ws > 0) {
            pos += n_ws;
            ADD_WORD(pos);
            continue;
        }
        pos++;
        ADD_WORD(pos);
    }
#undef ADD_WORD
    return n_words;
}

// One fragment of text without special tokens: split, byte-encode each word, merge.
static int encode_raw(const magma_tokenizer *t, work *w, const uint8_t *text, size_t len) {
    if (grow((void **)&w->cpts, &w->cpts_cap, len, sizeof *w->cpts) ||
        grow((void **)&w->words, &w->words_cap, len, sizeof *w->words))
        return -1;
    size_t n = 0;
    for (size_t off = 0; off < len;) w->cpts[n++] = magma_utf8_next(text, len, &off);
    const size_t n_words = split_qwen35(w->cpts, n, w->words);
    size_t at = 0;
    for (size_t k = 0; k < n_words; k++) {
        // unicode_byte_encoding_process: the word's UTF-8, rebuilt from its code points, then
        // each byte as the UTF-8 of the code point standing for it (at most 2 bytes).
        if (grow((void **)&w->enc, &w->enc_cap, 8 * (size_t)w->words[k], 1)) return -1;
        uint32_t m = 0;
        for (size_t i = at; i < at + w->words[k]; i++) {
            uint8_t u[4];
            const int nu = magma_utf8_put(w->cpts[i], u);
            for (int j = 0; j < nu; j++) m += (uint32_t)magma_utf8_put(t->byte_cpt[u[j]], w->enc + m);
        }
        at += w->words[k];
        if (bpe_word(t, w, m)) return -1;
    }
    return 0;
}

typedef struct {
    size_t off, len;  // raw text, when id < 0
    int64_t id;       // a special token
} fragment;

// Whether [off, off + len) shares a byte with a span of plain.
static int touches_plain(const magma_plain_spans *plain, size_t off, size_t len) {
    size_t lo = 0, hi = plain ? plain->n : 0;  // the first span ending past off
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (plain->v[mid].off + plain->v[mid].len <= off)
            lo = mid + 1;
        else
            hi = mid;
    }
    return plain && lo < plain->n && plain->v[lo].off < off + len;
}

int magma_tok_encode(const magma_tokenizer *t, const uint8_t *text, size_t len, int add_special, uint32_t **ids,
                   size_t *n, size_t *cap) {
    return magma_tok_encode_plain(t, text, len, NULL, add_special, ids, n, cap);
}

// Marks in there the special tokens whose text occurs in text at all.
static void specials_there(const magma_tokenizer *t, const uint8_t *text, size_t len, uint8_t *there) {
    for (size_t i = 0; i < len; i++) {
        if (!t->special_first[text[i]]) continue;
        for (uint32_t s = 0; s < t->n_special; s++) {
            const span sp = t->text[t->special[s]];
            if (!there[s] && sp.len && sp.len <= len - i && memcmp(text + i, sp.ptr, sp.len) == 0) there[s] = 1;
        }
    }
}

int magma_tok_encode_plain(const magma_tokenizer *t, const uint8_t *text, size_t len, const magma_plain_spans *plain,
                         int add_special, uint32_t **ids, size_t *n, size_t *cap) {
    work w = {.ids = ids, .n_ids = n, .cap_ids = cap};
    fragment *frag = NULL, *next = NULL;
    size_t n_frag = 0, frag_cap = 0, next_cap = 0;
    int rc = -1;
    uint8_t *there = calloc((size_t)t->n_special + 1, 1);
    if (!there || (add_special && t->add_bos && push_id(&w, t->bos))) goto done;
    if (len > 0) {
        if (grow((void **)&frag, &frag_cap, 1, sizeof *frag)) goto done;
        frag[n_frag++] = (fragment){0, len, -1};
    }
    specials_there(t, text, len, there);
    // tokenizer_st_partition: each special token in turn splits every raw fragment at all its
    // occurrences, leftmost first. No token of this vocabulary strips spaces around it.
    for (uint32_t s = 0; s < t->n_special; s++) {
        const span sp = t->text[t->special[s]];
        if (!there[s]) continue;
        size_t n_next = 0;
        for (size_t i = 0; i < n_frag; i++) {
            if (frag[i].id >= 0) {
                if (grow((void **)&next, &next_cap, n_next + 1, sizeof *next)) goto done;
                next[n_next++] = frag[i];
                continue;
            }
            size_t at = frag[i].off, from = at;
            const size_t end = frag[i].off + frag[i].len;
            for (;;) {
                const uint8_t *hit = memmem(text + from, end - from, sp.ptr, sp.len);
                if (!hit) break;
                const size_t pos = (size_t)(hit - text);
                if (touches_plain(plain, pos, sp.len)) {
                    from = pos + 1;
                    continue;
                }
                if (grow((void **)&next, &next_cap, n_next + 2, sizeof *next)) goto done;
                if (pos > at) next[n_next++] = (fragment){at, pos - at, -1};
                next[n_next++] = (fragment){0, 0, t->special[s]};
                at = from = pos + sp.len;
            }
            if (at < end) {
                if (grow((void **)&next, &next_cap, n_next + 1, sizeof *next)) goto done;
                next[n_next++] = (fragment){at, end - at, -1};
            }
        }
        fragment *tmp = frag;
        frag = next;
        next = tmp;
        const size_t tc = frag_cap;
        frag_cap = next_cap;
        next_cap = tc;
        n_frag = n_next;
    }
    for (size_t i = 0; i < n_frag; i++) {
        if (frag[i].id >= 0 ? push_id(&w, (uint32_t)frag[i].id) : encode_raw(t, &w, text + frag[i].off, frag[i].len))
            goto done;
    }
    if (add_special && t->add_eos && push_id(&w, t->eos)) goto done;
    rc = 0;
done:
    free(there);
    free(frag);
    free(next);
    free(w.cpts);
    free(w.words);
    free(w.enc);
    free(w.sym);
    free(w.heap);
    return rc;
}
