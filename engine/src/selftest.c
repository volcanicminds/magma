// magma selftest: checks that need no model file. Every comparison is also run against a planted
// defect, which it must catch, or it proves nothing.
#include "selftest.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "aheadfit.h"
#include "anthropic.h"
#include "ask.h"
#include "benchmark.h"
#include "budget.h"
#include "cache.h"
#include "bytes.h"
#include "json.h"
#include "chat.h"
#include "dfconvert.h"
#include "exl3.h"
#include "gguf.h"
#include "gpu.h"
#include "http.h"
#include "hwprobe.h"
#include "kargs.h"
#include "kernels.h"
#include "kld.h"
#include "model.h"
#include "models.h"
#include "opts.h"
#include "profile.h"
#include "quant.h"
#include "realign.h"
#include "ref.h"
#include "reply.h"
#include "dflash.h"
#include "draft.h"
#include "experts.h"
#include "fileio.h"
#include "fwd.h"
#include "sampler.h"
#include "server.h"
#include "setup.h"
#include "states.h"
#include "syscheck.h"
#include "paths.h"
#include "sys.h"
#include "tokenizer.h"
#include "unicode.h"
#include "version.h"
#include "wizard.h"

static int report(int ok, const char *what) {
    printf("%s %s\n", ok ? "ok" : "FAIL", what);
    return !ok;
}

// The wired memory reader (magma_wired_bytes) against the rate limit of host_statistics64 (hwprobe.c):
// 16 locks and unlocks of 64 MiB, 25 ms apart, each read right after must have moved by
// at least half of it the right way. A reader through host_statistics64 sees about the first 4.
static int test_wired(void) {
    const size_t len = (size_t)64 << 20;
    const int changes = 16;
    char err[512] = "";
    uint64_t last = 0;
    int seen = 0, locked = 0;
    char missed[128] = "";  // the changes not seen, with what the reader moved by
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    int ok = p != MAP_FAILED && magma_wired_bytes(&last, err, sizeof err) == 0;
    for (int i = 0; ok && i < changes; i++) {
        ok = (locked ? munlock(p, len) : mlock(p, len)) == 0;
        if (!ok) break;
        locked = !locked;
        uint64_t now_b = 0;
        ok = magma_wired_bytes(&now_b, err, sizeof err) == 0;
        const double moved = (double)now_b - (double)last;
        const int saw = locked ? moved >= len / 2.0 : moved <= -(len / 2.0);
        seen += saw;
        if (!saw && strlen(missed) < sizeof missed - 32)
            snprintf(missed + strlen(missed), sizeof missed - strlen(missed), "%s%d %s by %.0f MB",
                     *missed ? ", " : "; missed ", i, locked ? "lock" : "unlock", moved / 1e6);
        last = now_b;
        usleep(25000);
    }
    if (locked) munlock(p, len);
    if (p != MAP_FAILED) munmap(p, len);
    char what[256];
    snprintf(what, sizeof what, "wired memory: %d of %d locks and unlocks of %.3f GB seen, 25 ms apart%s%s%s", seen,
             changes, len / 1e9, missed, *err ? ": " : "", err);
    return report(ok && seen == changes, what);
}

// The fewest and most locks (mlock calls) on a page of [p, p + len), the user wire counts of the
// map entries over it. 0, or -1 when the map could not be read.
static int lock_counts(const void *p, size_t len, unsigned *lo, unsigned *hi) {
    mach_vm_address_t at = (mach_vm_address_t)(uintptr_t)p;
    const mach_vm_address_t end = at + len;
    *lo = UINT32_MAX;
    *hi = 0;
    while (at < end) {
        mach_vm_size_t size = 0;
        natural_t depth = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t n = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &at, &size, &depth, (vm_region_recurse_info_t)&info, &n) !=
            KERN_SUCCESS)
            return -1;
        if (at >= end) break;
        if (info.user_wired_count < *lo) *lo = info.user_wired_count;
        if (info.user_wired_count > *hi) *hi = info.user_wired_count;
        at += size;
    }
    return 0;
}

// magma_mem_lock over 2.5 slices off the page grid: every page locked once, none
// after the unlock. The planted lock in slices of the unrounded range locks the pages where two
// slices meet twice, which one unlock of the range would leave locked.
static int test_mem_lock(void) {
    const size_t page = (size_t)getpagesize(), len = MAGMA_LOCK_SLICE * 5 / 2 + 3 * page;
    uint8_t *m = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (m == MAP_FAILED) return report(0, "memory lock: no memory to lock");
    const uint8_t *p = m + 100;
    const size_t n = MAGMA_LOCK_SLICE * 5 / 2 + page;
    unsigned lo1 = 0, hi1 = 0, lo0 = 0, hi0 = 0, lo_p = 0, hi_p = 0;
    int ok = magma_mem_lock(p, n, 1) == 0 && lock_counts(p, n, &lo1, &hi1) == 0 && lo1 == 1 && hi1 == 1;
    ok = magma_mem_lock(p, n, 0) == 0 && lock_counts(p, n, &lo0, &hi0) == 0 && hi0 == 0 && ok;
    for (size_t done = 0; done < n; done += MAGMA_LOCK_SLICE)
        (void)mlock(p + done, n - done < MAGMA_LOCK_SLICE ? n - done : MAGMA_LOCK_SLICE);
    const int planted = lock_counts(p, n, &lo_p, &hi_p) == 0 && hi_p == 2;
    munmap(m, len);
    char what[256];
    snprintf(what, sizeof what, "memory lock: %.3f GB off the page grid in slices of %.3f GB, each page locked %u to "
             "%u times, then %u; planted unrounded slices lock a page %u times", n / 1e9, MAGMA_LOCK_SLICE / 1e9,
             lo1, hi1, hi0, hi_p);
    return report(ok && planted, what);
}

// The load gate on planted values: it reads Metal's working set, not the setting.
// Working sets of 10,923 and 16,384 MB stand for 16 and 24 GiB Macs at macOS's default (two thirds
// of the memory, estimate: no such default measured here), with the setting at 0 or unread; one MB
// below the floor and at it; no Metal device; then the reader on the live sysctl, where only the read must work.
static int test_limit(void) {
    const uint64_t mb = 1 << 20;
    struct { long limit; uint64_t ws; int want; } cases[] = {
        { 0, 10923 * mb, 0 }, { MAGMA_WIRED_LIMIT_MIN_MB - 1, (MAGMA_WIRED_LIMIT_MIN_MB - 1) * mb, 0 },
        { MAGMA_WIRED_LIMIT_MIN_MB, MAGMA_WIRED_LIMIT_MIN_MB * mb, 1 }, { 0, 16384 * mb, 1 }, { -1, 16384 * mb, 1 },
        { MAGMA_WIRED_LIMIT_MIN_MB, 0, 0 }, { -1, 0, 0 },
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char why[384] = "";
        int got = magma_wired_limit_ok(cases[i].limit, cases[i].ws, why, sizeof why);
        // A refusal that would set the limit must raise it.
        const char *set = strstr(why, "wired_limit_mb=");
        if (got != cases[i].want || (!got && why[0] == '\0') ||
            (set && strtol(set + strlen("wired_limit_mb="), NULL, 10) * (long)mb <= (long)cases[i].ws)) {
            printf("  limit %ld, working set %llu gave %d (%s), want %d\n", cases[i].limit,
                   (unsigned long long)cases[i].ws, got, why, cases[i].want);
            ok = 0;
        }
    }
    int failed = report(ok, "load gate on Metal's working set at 16 and 24 GiB defaults, the floor and no device");
    errno = 0;
    long live = magma_wired_limit_mb();
    if (live < 0) {
        printf("FAIL live wired limit read: %s\n", strerror(errno));
        return 1;
    }
    printf("ok live wired limit read: %ld MB\n", live);
    return failed;
}

// A synthetic GGUF in memory: general.alignment 32 and one tensor "t" of shape [256, rows].
typedef struct {
    uint8_t data[8192];
    size_t len;
} blob;

static void put(blob *b, const void *p, size_t n) {
    memcpy(b->data + b->len, p, n);
    b->len += n;
}
static void put_u32(blob *b, uint32_t v) { put(b, &v, 4); }
static void put_u64(blob *b, uint64_t v) { put(b, &v, 8); }
static void put_str(blob *b, const char *s) {
    put_u64(b, strlen(s));
    put(b, s, strlen(s));
}

// One tensor t of n_dims dimensions; with arch, a general.architecture key after the alignment.
static void make_gguf_shape(blob *b, uint32_t type, uint32_t n_dims, const uint64_t *ne, uint64_t data_bytes,
                            const char *arch) {
    memset(b, 0, sizeof *b);
    put(b, "GGUF", 4);
    put_u32(b, 3);
    put_u64(b, 1);              // tensors
    put_u64(b, arch ? 2 : 1);   // keys
    put_str(b, "general.alignment");
    put_u32(b, MAGMA_V_U32);
    put_u32(b, 32);
    if (arch) {
        put_str(b, "general.architecture");
        put_u32(b, MAGMA_V_STRING);
        put_str(b, arch);
    }
    put_str(b, "t");
    put_u32(b, n_dims);
    put(b, ne, 8ull * n_dims);
    put_u32(b, type);
    put_u64(b, 0);
    b->len = (b->len + 31) / 32 * 32 + data_bytes;  // data section, zeros
}
static void make_gguf(blob *b, uint32_t type, uint64_t ne0, uint64_t rows, uint64_t data_bytes, const char *arch) {
    make_gguf_shape(b, type, 2, (const uint64_t[]){ ne0, rows }, data_bytes, arch);
}

static int test_gguf(void) {
    int failed = 0;
    char err[256];
    magma_gguf g;
    blob b;

    // Each readable type sizes a 256 x 2 tensor from its block layout.
    const struct { uint32_t type; uint64_t bytes; } sizes[] = {
        { MAGMA_T_F32, 2048 }, { MAGMA_T_Q4_0, 288 }, { MAGMA_T_Q8_0, 544 }, { MAGMA_T_Q4_K, 288 }, { MAGMA_T_Q5_K, 352 },
        { MAGMA_T_Q6_K, 420 }, { MAGMA_T_IQ2_XS, 148 }, { MAGMA_T_IQ3_XXS, 196 }, { MAGMA_T_IQ3_S, 220 },
        { MAGMA_T_BF16, 1024 }, { MAGMA_T_F16, 1024 }, { MAGMA_T_IQ4_NL, 288 }, { MAGMA_T_IQ4_XS, 272 },
        { MAGMA_T_IQ2_XXS, 132 }, { MAGMA_T_IQ2_S, 164 }, { MAGMA_T_IQ1_S, 100 }, { MAGMA_T_IQ1_M, 112 },
        { MAGMA_T_Q2_K, 168 },
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
        make_gguf(&b, sizes[i].type, 256, 2, sizes[i].bytes, NULL);
        if (magma_gguf_parse(&g, b.data, b.len, NULL, err, sizeof err) != 0 || g.tensors[0].size != sizes[i].bytes) {
            printf("  type %u: %s\n", sizes[i].type, err);
            ok = 0;
        } else {
            magma_gguf_close(&g);
        }
    }
    failed |= report(ok, "synthetic GGUF parses with the eighteen readable types and their sizes");

    // Ones that pad a shape are dropped, a one between two dimensions is not.
    const struct { uint32_t n_dims; uint64_t ne[4]; uint32_t want; } shapes[] = {
        { 4, { 256, 2, 1, 1 }, 2 }, { 3, { 512, 1, 1 }, 1 }, { 3, { 256, 1, 2 }, 3 }, { 1, { 512 }, 1 },
        { 4, { 1, 1, 1, 1 }, 1 },
    };
    ok = 1;
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        make_gguf_shape(&b, MAGMA_T_F32, shapes[i].n_dims, shapes[i].ne, 2048, NULL);
        if (magma_gguf_parse(&g, b.data, b.len, NULL, err, sizeof err) != 0) {
            printf("  shape %zu: %s\n", i, err);
            ok = 0;
            continue;
        }
        const magma_tensor *t = &g.tensors[0];
        ok &= t->n_dims == shapes[i].want;
        for (uint32_t d = 0; d < 4; d++) ok &= t->ne[d] == (d < shapes[i].n_dims ? shapes[i].ne[d] : 1);
        magma_gguf_close(&g);
    }
    failed |= report(ok, "the ones a file pads its shapes with dropped, a one inside a shape kept");

    // Refusals: an unknown type id, a known type with no reader, a tensor past the end, a cut header.
    // The header is 57 bytes of preamble and metadata, then 41 of tensor info: keeping 90 cuts the info.
    // A row of 2^62 F32 values is 2^64 bytes: the size must not wrap to 0 and pass the bounds check.
    const struct { uint32_t type; uint64_t ne0, bytes; size_t keep; const char *what; } bad[] = {
        { 99, 256, 2048, 0, "unknown type id 99" },
        { 11, 256, 2048, 0, "Q3_K, a type the engine cannot read" },
        { MAGMA_T_F32, 256, 2047, 0, "tensor one byte past the end" },
        { MAGMA_T_F32, 256, 2048, 90, "file cut inside the tensor info" },
        { MAGMA_T_F32, 1ull << 62, 2048, 0, "a row whose byte size overflows 64 bits" },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        make_gguf(&b, bad[i].type, bad[i].ne0, 2, bad[i].bytes, NULL);
        if (bad[i].keep) b.len = bad[i].keep;
        err[0] = '\0';
        int rc = magma_gguf_parse(&g, b.data, b.len, NULL, err, sizeof err);
        char what[256];
        snprintf(what, sizeof what, "refused %s: %s", bad[i].what, rc ? err : "accepted");
        // A type is refused with the version that refused it and where a newer one is; a broken file is not.
        const int points = strstr(err, "magma " MAGMA_VERSION " cannot read") && strstr(err, MAGMA_REPO "/releases");
        failed |= report(rc != 0 && err[0] != '\0' && points == (i < 2), what);
        if (rc == 0) magma_gguf_close(&g);
    }

    // Another model's file is refused by its architecture before its tensors are sized: with no
    // architecture asked for, the same file is refused by its type id 99 instead (the control).
    int arch_ok = 1;
    make_gguf(&b, 99, 256, 2, 2048, "llama");
    arch_ok &= magma_gguf_parse(&g, b.data, b.len, magma_arch_names, err, sizeof err) != 0 && strstr(err, "llama") &&
               strstr(err, "qwen35moe, qwen4exp") && !strstr(err, "id 99");
    arch_ok &= magma_gguf_parse(&g, b.data, b.len, NULL, err, sizeof err) != 0 && strstr(err, "id 99");
    make_gguf(&b, MAGMA_T_F32, 256, 2, 2048, NULL);
    arch_ok &= magma_gguf_parse(&g, b.data, b.len, magma_arch_names, err, sizeof err) != 0;
    for (int a = 0; magma_arch_names[a]; a++) {
        make_gguf(&b, MAGMA_T_F32, 256, 2, 2048, magma_arch_names[a]);
        if (magma_gguf_parse(&g, b.data, b.len, magma_arch_names, err, sizeof err) == 0) magma_gguf_close(&g);
        else arch_ok = 0;
    }
    failed |= report(arch_ok, "architecture: llama refused by name, listing the supported ones, before its unknown "
                              "type, by the type when none is asked for; a file without one refused, qwen35moe and "
                              "qwen4exp files taken");

    // The model's type switch accepts exactly the sixteen weight types among all ids.
    int accepted = 0, iq4_nl = magma_weight_type_ok(MAGMA_T_IQ4_NL);
    for (uint32_t t = 0; t < 256; t++) accepted += magma_weight_type_ok(t);
    failed |= report(accepted == 16 && !iq4_nl && magma_weight_type_ok(MAGMA_T_BF16) && magma_weight_type_ok(MAGMA_T_IQ4_XS) &&
                         magma_weight_type_ok(MAGMA_T_Q4_0) && magma_weight_type_ok(MAGMA_T_IQ1_S) &&
                         magma_weight_type_ok(MAGMA_T_IQ1_M) && magma_weight_type_ok(MAGMA_T_IQ2_XXS) &&
                         magma_weight_type_ok(MAGMA_T_IQ2_S) && magma_weight_type_ok(MAGMA_T_Q2_K),
                     "weight type switch accepts exactly sixteen types, BF16, IQ4_XS, Q4_0, Q2_K and GSQ-RCO's IQ1_S, IQ1_M, "
                     "IQ2_XXS, IQ2_S among them, IQ4_NL (CPU only) not");

    // Ornith's shapes pass; each planted one would index out of bounds or divide by zero later.
    const magma_hparams ornith = {
        .n_head = 16, .n_head_kv = 2, .head_dim = 256, .n_expert = 256, .n_expert_used = 8, .ssm_d_conv = 4,
        .ssm_d_state = 128, .ssm_n_group = 16, .ssm_dt_rank = 32, .ssm_d_inner = 4096, .full_attn_interval = 4,
        .rope_dims = 64,
    };
    magma_hparams bad_hp[6];
    for (int i = 0; i < 6; i++) bad_hp[i] = ornith;
    bad_hp[0].n_head_kv = 0;
    bad_hp[1].n_head_kv = 3;
    bad_hp[2].rope_dims = 512;
    bad_hp[3].rope_dims = 63;
    bad_hp[4].ssm_d_conv = 1;
    bad_hp[5].ssm_n_group = 0;
    int refused = 0;
    for (int i = 0; i < 6; i++) refused += magma_hparams_check(&bad_hp[i], err, sizeof err) != 0;
    failed |= report(magma_hparams_check(&ornith, err, sizeof err) == 0 && refused == 6,
                     "Ornith's shapes pass; 0 or uneven KV heads, rotary wider than the head or odd, "
                     "a convolution of 1 and 0 key heads are refused");
    // qwen4exp's indexer ropes rope_dims values of its 128-wide heads (ref.c's qsa, fwd.c's).
    magma_hparams q4 = ornith;
    q4.arch = MAGMA_ARCH_QWEN4EXP;
    q4.idx_head_dim = 128;
    magma_hparams q4_narrow = q4;
    q4_narrow.idx_head_dim = 32;
    failed |= report(magma_hparams_check(&q4, err, sizeof err) == 0 && magma_hparams_check(&q4_narrow, err, sizeof err) != 0,
                     "qwen4exp: rotary on 64 of a 128-wide indexer head passes, of a 32-wide one is refused");
    return failed;
}

// A vocabulary-only GGUF: normal tokens a, b, c and abc, no merges, the given pre-tokenizer and,
// when clean is 0 or 1, a clean_spaces flag.
static void make_vocab_of(blob *b, const char *pre, int clean, const char *const *toks, const uint32_t *types,
                          uint32_t n) {
    memset(b, 0, sizeof *b);
    put(b, "GGUF", 4);
    put_u32(b, 3);
    put_u64(b, 0);                    // tensors
    put_u64(b, clean >= 0 ? 6 : 5);   // keys
    put_str(b, "tokenizer.ggml.model");
    put_u32(b, MAGMA_V_STRING);
    put_str(b, "gpt2");
    put_str(b, "tokenizer.ggml.pre");
    put_u32(b, MAGMA_V_STRING);
    put_str(b, pre);
    if (clean >= 0) {
        const uint8_t v = (uint8_t)clean;
        put_str(b, "tokenizer.ggml.clean_spaces");
        put_u32(b, MAGMA_V_BOOL);
        put(b, &v, 1);
    }
    put_str(b, "tokenizer.ggml.tokens");
    put_u32(b, MAGMA_V_ARRAY);
    put_u32(b, MAGMA_V_STRING);
    put_u64(b, n);
    for (uint32_t i = 0; i < n; i++) put_str(b, toks[i]);
    put_str(b, "tokenizer.ggml.token_type");
    put_u32(b, MAGMA_V_ARRAY);
    put_u32(b, MAGMA_V_I32);
    put_u64(b, n);
    for (uint32_t i = 0; i < n; i++) put_u32(b, types[i]);
    put_str(b, "tokenizer.ggml.merges");
    put_u32(b, MAGMA_V_ARRAY);
    put_u32(b, MAGMA_V_STRING);
    put_u64(b, 0);
    b->len = (b->len + 31) / 32 * 32;  // empty data section at the default alignment
}

static void make_vocab(blob *b, const char *pre, int clean) {
    static const char *const toks[] = {"a", "b", "c", "abc"};
    static const uint32_t types[] = {1, 1, 1, 1};  // normal
    make_vocab_of(b, pre, clean, toks, types, 4);
}

// The tokens the drafter's list keeps (magma_tok_latin): Latin letters with their accents, the rest
// of ASCII and the special tokens; out go a Cyrillic letter, a CJK character, that character's
// first byte alone and a special token whose own text holds it. The first byte of an accented
// Latin letter stays: the two cut characters differ by that byte alone.
static int test_tok_latin(void) {
    // normal tokens are written as the byte-level vocabulary writes them, a code point a byte
    static const char *const toks[] = {
        "a",
        ("\xC4\xA0" "a1_("),            // " a1_("; two literals, or \xA0a would be one escape
        "\xC3\x83\xC2\xA9",             // e with an acute accent, C3 A9
        "\xC3\x83",                     // its first byte alone
        "\xC3\x90\xC2\xB4",             // a Cyrillic letter, D0 B4
        "\xC3\xA4\xC2\xB8\xC5\x83",     // a CJK character, E4 B8 AD
        "\xC3\xA4",                     // its first byte alone
        "<x>",                          // a control token
        "\xE4\xB8\xAD",                 // a user-defined token whose text is that CJK character
    };
    static const uint32_t types[] = {1, 1, 1, 1, 1, 1, 1, 3, 4};
    static const uint8_t want[] = {1, 1, 1, 1, 0, 0, 0, 1, 0};
    enum { N = sizeof want };
    char err[256];
    blob b;
    magma_gguf g;
    uint8_t got[N];
    memset(got, 0xff, sizeof got);
    make_vocab_of(&b, "qwen35", -1, toks, types, N);
    int ok = magma_gguf_parse(&g, b.data, b.len, NULL, err, sizeof err) == 0;
    ok = ok && magma_tok_latin(&g, N, got, err, sizeof err) == 0 && !memcmp(got, want, sizeof want);
    // a vocabulary of another size is refused
    ok = ok && magma_tok_latin(&g, N + 1, got, err, sizeof err) != 0;
    magma_gguf_close(&g);
    return report(ok, "tokens: the drafter's list keeps Latin text and drops other scripts, cut characters too");
}

// The flags of every code point, as one hash of the values the tables of llama.cpp's source gave when the
// whitespace was a list of its own; one code point's flags changed must change it.
static int test_unicode_flags(void) {
    uint64_t h[2] = {0xcbf29ce484222325ull, 0xcbf29ce484222325ull};
    for (uint32_t c = 0; c < 0x110000; c++) {
        const uint16_t f = magma_unicode_flags(c);
        h[0] = (h[0] ^ f) * 0x100000001b3ull;
        h[1] = (h[1] ^ (c == 0x3000 ? f & ~MAGMA_U_WHITESPACE : f)) * 0x100000001b3ull;
    }
    return report(h[0] == 0x97c824eb121f319full && h[1] != h[0] && magma_unicode_flags(0x110000) == MAGMA_U_UNDEFINED,
                  "unicode: the flags of every code point");
}

// A request's text cannot name a special token: both templates mark what they take from the
// request, and the tokenizer reads no special token there. Without the marks it does (the defect).
static int test_plain_text(void) {
    static const char *const toks[] = {"a", "<", "x", ">", "<x>"};
    static const uint32_t types[] = {1, 1, 1, 1, 3};  // the last one a control token
    char err[256];
    blob b;
    magma_gguf g;
    make_vocab_of(&b, "qwen35", -1, toks, types, 5);
    int ok = magma_gguf_parse(&g, b.data, b.len, NULL, err, sizeof err) == 0;
    magma_tokenizer *t = ok ? magma_tok_load(&g, err, sizeof err) : NULL;
    magma_plain_span at = {4, 3};  // the second <x> of "<x>a<x>a"
    const magma_plain_spans plain = {&at, 1, 1};
    static const uint32_t want[] = {4, 0, 1, 2, 3, 0};
    uint32_t *ids = NULL;
    size_t n = 0, cap = 0;
    ok = t && !magma_tok_encode_plain(t, (const uint8_t *)"<x>a<x>a", 8, &plain, 0, &ids, &n, &cap) && n == 6 &&
         !memcmp(ids, want, sizeof want);
    n = 0;
    ok = ok && !magma_tok_encode_plain(t, (const uint8_t *)"<x>a<x>a", 8, NULL, 0, &ids, &n, &cap) && n == 4 && ids[2] == 4;
    free(ids);
    magma_tok_free(t);
    magma_gguf_close(&g);
    int failed = report(ok, "tokens: no special token inside a plain stretch; without it the same text names one");

    // every string of the request, and nothing of the template, is marked
    static const char body[] =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"S1\"},{\"role\":\"user\",\"content\":\"U1\"},"
        "{\"role\":\"assistant\",\"content\":\"A1\",\"reasoning_content\":\"R1\",\"tool_calls\":[{\"id\":\"c\","
        "\"type\":\"function\",\"function\":{\"name\":\"N1\",\"arguments\":\"{\\\"K1\\\":\\\"V1\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"T1\"},{\"role\":\"user\",\"content\":\"U2\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"N1\",\"description\":\"D1\"}}],"
        "\"preserve_thinking\":true,\"chat_template_kwargs\":{\"preserve_thinking\":true}}";
    static const char *const inside[] = {"S1", "U1", "A1", "R1", "N1", "K1", "V1", "T1", "U2", "D1"};
    for (int kind = 0; kind < 2; kind++) {
        magma_json_doc *d = magma_json_parse(body, sizeof body - 1, err, sizeof err);
        magma_bytes out = {0};
        magma_plain_spans marks = {0};
        const magma_chat_template tmpl = { kind ? MAGMA_CHAT_QWEN4 : MAGMA_CHAT_QWEN35, kind ? "high" : NULL };
        ok = d && !magma_chat_render(&tmpl, magma_json_root(d), &out, NULL, &marks, err, sizeof err);
        for (size_t i = 0; ok && i < sizeof inside / sizeof inside[0]; i++) {
            int marked = 0;
            for (size_t k = 0; k < marks.n; k++)
                marked |= memmem(out.p + marks.v[k].off, marks.v[k].len, inside[i], 2) != NULL;
            ok = marked;
            if (!marked) printf("  %s is not marked\n", inside[i]);
        }
        for (size_t k = 0; ok && k < marks.n; k++)
            ok = !memmem(out.p + marks.v[k].off, marks.v[k].len, "<|im_", 5) &&
                 (!k || marks.v[k - 1].off + marks.v[k - 1].len <= marks.v[k].off);
        if (!d) printf("  %s\n", err);
        free(marks.v);
        magma_bytes_free(&out);
        magma_json_free(d);
        failed |= report(ok, kind ? "chat: Qwen4's prompt marks what comes from the request"
                                  : "chat: Qwen3.5's prompt marks what comes from the request");
    }
    return failed;
}

// A request that names no effort gets the template's own; one that names it is obeyed by both.
static int test_effort(void) {
    static const struct { const char *effort, *body, *want; } cases[] = {
        { "high", "{\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", "effort is set to high" },
        { "xhigh", "{\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", "effort is set to xhigh" },
        { "xhigh", "{\"messages\":[{\"role\":\"user\",\"content\":\"U\"}],\"reasoning_effort\":\"high\"}",
          "effort is set to high" },
        { "high", "{\"messages\":[{\"role\":\"user\",\"content\":\"U\"}],\"reasoning_effort\":\"xhigh\"}",
          "effort is set to xhigh" },
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char err[256] = "";
        const magma_chat_template tmpl = { MAGMA_CHAT_QWEN4, cases[i].effort };
        magma_json_doc *d = magma_json_parse(cases[i].body, strlen(cases[i].body), err, sizeof err);
        magma_bytes out = {0};
        const int one = d && !magma_chat_render(&tmpl, magma_json_root(d), &out, NULL, NULL, err, sizeof err) &&
                        memmem(out.p, out.n, cases[i].want, strlen(cases[i].want)) != NULL;
        if (!one) printf("  case %zu: %s\n", i, err[0] ? err : "another effort");
        ok &= one;
        magma_bytes_free(&out);
        magma_json_free(d);
    }
    return report(ok, "chat: a request without an effort gets its template's, high or xhigh, one with it its own");
}

// The sampling a request gets: Qwen4's second set without thinking, whichever way it is turned off,
// on both endpoints; the first with it, and always for Qwen3.5's template; a value of the command
// line, then one of the request, over either.
static int test_request_sampling(void) {
#define ASK "{\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]"
    static const struct {
        magma_chat_kind kind;
        int anthropic;
        const char *arg, *value, *body;
        float temp, top_p;
        int32_t top_k;
    } cases[] = {
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK "}", 1.0f, 0.95f, 20},
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK ",\"reasoning_effort\":\"low\"}", 1.0f, 0.95f, 20},
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK ",\"chat_template_kwargs\":{\"enable_thinking\":true}}", 1.0f, 0.95f, 20},
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK ",\"chat_template_kwargs\":{\"enable_thinking\":false}}", 0.7f, 0.8f, 20},
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK ",\"chat_template_kwargs\":{\"enable_thinking\":null,\"reasoning_effort\":\"off\"}}",
         0.7f, 0.8f, 20},
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK ",\"reasoning_effort\":\"off\"}", 0.7f, 0.8f, 20},
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK ",\"reasoning_effort\":\"none\"}", 0.7f, 0.8f, 20},
        {MAGMA_CHAT_QWEN4, 1, NULL, NULL, ASK "}", 1.0f, 0.95f, 20},
        {MAGMA_CHAT_QWEN4, 1, NULL, NULL, ASK ",\"chat_template_kwargs\":{\"enable_thinking\":false}}", 0.7f, 0.8f, 20},
        {MAGMA_CHAT_QWEN4, 1, NULL, NULL, ASK ",\"output_config\":{\"effort\":\"off\"}}", 0.7f, 0.8f, 20},
        {MAGMA_CHAT_QWEN35, 0, NULL, NULL, ASK ",\"chat_template_kwargs\":{\"enable_thinking\":false}}", 1.0f, 0.95f, 20},
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK ",\"reasoning_effort\":\"off\",\"temperature\":0.3}", 0.3f, 0.8f, 20},
        {MAGMA_CHAT_QWEN4, 0, NULL, NULL, ASK ",\"reasoning_effort\":\"off\",\"top_p\":0.5,\"top_k\":7}", 0.7f, 0.5f, 7},
        {MAGMA_CHAT_QWEN4, 0, "--temp", "1.0", ASK ",\"reasoning_effort\":\"off\"}", 1.0f, 0.8f, 20},
        {MAGMA_CHAT_QWEN4, 0, "--top-p", "0.9", ASK ",\"reasoning_effort\":\"off\"}", 0.7f, 0.9f, 20},
        {MAGMA_CHAT_QWEN4, 0, "--temp", "0.5", ASK ",\"reasoning_effort\":\"off\",\"temperature\":0}", 0.0f, 0.8f, 20},
        {MAGMA_CHAT_QWEN4, 0, "--temp", "0.5", ASK "}", 0.5f, 0.95f, 20},
    };
#undef ASK
    int ok = 1;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char err[256] = "";
        const char *line[] = {"magma", "serve", "./x", cases[i].arg, cases[i].value};
        magma_args a;
        magma_serve_opt o = {0};
        const int parsed = magma_args_parse(cases[i].arg ? 5 : 3, (char **)line, &a) == 0;
        if (parsed) magma_args_sampling(&a, &o.sampling, &o.sampling_off);
        magma_args_free(&a);
        magma_json_doc *d = magma_json_parse(cases[i].body, strlen(cases[i].body), err, sizeof err);
        magma_bytes chat = {0};
        if (d && cases[i].anthropic) {
            const int bad = magma_anthropic_request(magma_json_root(d), &chat, err, sizeof err);
            magma_json_free(d);
            d = bad ? NULL : magma_json_parse(chat.p, chat.n, err, sizeof err);
        }
        const magma_chat_template tmpl = {cases[i].kind, cases[i].kind == MAGMA_CHAT_QWEN4 ? "high" : NULL};
        magma_sampling s = {0};
        const int one = parsed && d && !magma_serve_sampling(&o, &tmpl, magma_json_root(d), &s, err, sizeof err) &&
                        s.temp == cases[i].temp && s.top_p == cases[i].top_p && s.top_k == cases[i].top_k && s.min_p == 0;
        if (!one) printf("  case %zu: temperature %.2f, top-p %.2f, top-k %d %s\n", i, s.temp, s.top_p, s.top_k, err);
        ok &= one;
        magma_bytes_free(&chat);
        magma_json_free(d);
    }
    return report(ok, "serve: Qwen4 without thinking samples with its own set, by each way and endpoint; values given win");
}

// The pre-tokenizer choice: qwen4 takes a word that is a token in full as that
// token (llama.cpp's ignore_merges), qwen35 spells it with the merges, here none, so byte by byte;
// another pre-tokenizer and a file asking to clean spaces when decoding are refused.
static int test_tokenizer(void) {
    int failed = 0;
    char err[256];
    const struct { const char *pre; int clean; size_t n; uint32_t first; const char *refusal, *what; } cases[] = {
        { "qwen4", -1, 1, 3, NULL, "qwen4: abc, a token in full, is that one token" },
        { "qwen4", 0, 1, 3, NULL, "qwen4 with clean_spaces false: abc is one token" },
        { "qwen35", -1, 3, 0, NULL, "qwen35: abc without merges is a, b, c" },
        { "qwen4", 1, 0, 0, "clean_spaces", "a file with clean_spaces true is refused" },
        { "llama3", -1, 0, 0, "llama3", "a llama3 pre-tokenizer is refused by name" },
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        blob b;
        magma_gguf g;
        make_vocab(&b, cases[i].pre, cases[i].clean);
        err[0] = '\0';
        if (magma_gguf_parse(&g, b.data, b.len, NULL, err, sizeof err) != 0) {
            printf("  %s: %s\n", cases[i].pre, err);
            failed |= report(0, cases[i].what);
            continue;
        }
        magma_tokenizer *t = magma_tok_load(&g, err, sizeof err);
        int ok;
        if (cases[i].refusal) {
            ok = !t && strstr(err, cases[i].refusal) != NULL;
        } else {
            uint32_t *ids = NULL;
            size_t n = 0, cap = 0;
            ok = t && magma_tok_encode(t, (const uint8_t *)"abc", 3, 0, &ids, &n, &cap) == 0 && n == cases[i].n &&
                 ids[0] == cases[i].first;
            if (!t) printf("  %s: %s\n", cases[i].pre, err);
            free(ids);
        }
        magma_tok_free(t);
        magma_gguf_close(&g);
        failed |= report(ok, cases[i].what);
    }
    return failed;
}

static int test_ranges(void) {
    // Page 16, buffers up to 64: the third extent overflows the first buffer, the fourth sits past a hole.
    const uint64_t start[] = { 0, 10, 30, 200 }, len[] = { 10, 20, 40, 8 };
    magma_range r[4];
    int of[4];
    char err[128];
    int n = magma_split_ranges(start, len, 4, 16, 64, r, 4, of, err, sizeof err);
    int ok = n == 3 && r[0].start == 0 && r[0].len == 32 && r[1].start == 16 && r[1].len == 64 && r[2].start == 192 &&
             r[2].len == 16 && of[0] == 0 && of[1] == 0 && of[2] == 1 && of[3] == 2;
    int failed = report(ok, "buffer ranges split on size and on holes");
    const uint64_t big_len[] = { 100 };
    n = magma_split_ranges(start, big_len, 1, 16, 64, r, 4, of, err, sizeof err);
    failed |= report(n < 0, "a tensor larger than a buffer is refused");
    return failed;
}

// The expert cache's bookkeeping on 4 layers of 8 experts, 2 per step: layers 0, 1 and 3 have
// experts of 10 + 10 + 10 bytes, layer 2 of 10 + 10 + 20, so two classes; 1040 bytes in all.
static int test_cache(void) {
    enum { NL = 4, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE], before[NL * NE];
    char err[256];
    magma_cache c;
    // Half the bytes: 520 * 24 / 1040 = 12 slots for the first class, 520 * 8 / 1040 = 4 for the second.
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 520, table, err, sizeof err) == 0;
    if (ok) {
        ok = c.n_class == 2 && c.class_of[0] == 0 && c.class_of[1] == 0 && c.class_of[2] == 1 && c.class_of[3] == 0 &&
             c.rank[1] == 1 && c.rank[2] == 0 && c.rank[3] == 2 && c.cls[0].n_slot == 12 && c.cls[1].n_slot == 4 &&
             magma_cache_slot_bytes(&c) == 12 * 30 + 4 * 40 && magma_cache_expert_bytes(&c) == 1040 &&
             !magma_cache_holds_all(&c) && magma_cache_fill_all(&c) != 0;
        for (int i = 0; i < NL * NE; i++) ok = ok && table[i] == -1;
    }
    failed |= report(ok, "expert cache: two classes by expert size, half the bytes split 12 and 4 slots");
    // Layer 2's four slots, worked by hand. A FIFO, not touching hits, would evict expert 1 at step 4.
    if (ok) {
        const int32_t steps[5][NU] = {{0, 1}, {2, 3}, {1, 4}, {5, 2}, {6, 7}};
        const uint32_t want_n[5] = {2, 2, 1, 1, 2};
        // Per miss: expert, slot, evicted key (layer 2 * 8 + expert, or -1).
        const int32_t want[8][3] = {{0, 0, -1}, {1, 1, -1}, {2, 2, -1}, {3, 3, -1},
                                    {4, 0, 16}, {5, 3, 19}, {6, 1, 17}, {7, 0, 20}};
        magma_cache_miss out[NU];
        int k = 0;
        for (int s = 0; s < 5 && ok; s++) {
            const uint32_t n = magma_cache_step(&c, 2, steps[s], NU, out);
            ok = n == want_n[s];
            for (uint32_t j = 0; j < n && ok; j++, k++)
                ok = out[j].expert == want[k][0] && out[j].slot == want[k][1] && out[j].evicted == want[k][2];
        }
        const int32_t want_slot[NE] = {-1, -1, 2, -1, -1, 3, 1, 0};
        for (int e = 0; e < NE && ok; e++) ok = table[2 * NE + e] == want_slot[e];
        // Layer 0's class is apart: its first step misses both into its own slots 0 and 1.
        ok = ok && magma_cache_step(&c, 0, steps[0], NU, out) == 2 && table[0] == 0 && table[1] == 1 &&
             table[2 * NE + 7] == 0;
    }
    failed |= report(ok, "expert cache: LRU misses, slots and evictions as worked by hand, classes apart");
    if (ok) {
        memcpy(before, table, sizeof table);
        const int32_t high[NU] = {0, NE}, twice[NU] = {3, 3}, three[3] = {0, 1, 2}, minus[NU] = {-1, 0};
        magma_cache_miss out[3];
        int refused = (magma_cache_step(&c, 1, high, NU, out) == MAGMA_CACHE_BAD) +
                      (magma_cache_step(&c, 1, twice, NU, out) == MAGMA_CACHE_BAD) +
                      (magma_cache_step(&c, 1, three, 3, out) == MAGMA_CACHE_BAD) +
                      (magma_cache_step(&c, 1, minus, NU, out) == MAGMA_CACHE_BAD) +
                      (magma_cache_step(&c, NL, twice, 1, out) == MAGMA_CACHE_BAD);
        ok = refused == 5 && memcmp(before, table, sizeof table) == 0;
    }
    failed |= report(ok, "expert cache: an id of 8 or -1, a repeated id, 3 ids and layer 4 refused, nothing changed");
    magma_cache_free(&c);  // init zeroes c first, so safe after a failure too
    // 200 bytes' share of the second class is 200 * 8 / 1040 = 1 slot, fewer than one step's 2: it takes 2, 80
    // bytes, and the first the 4 that the other 120 hold.
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 200, table, err, sizeof err) == 0 && c.cls[0].n_slot == 4 &&
         c.cls[1].n_slot == 2;
    magma_cache_free(&c);
    failed |= report(ok, "expert cache: a class whose share is fewer slots than one step takes a step's, paid by the other");
    // The floor: a step's 2 slots for each class, 2 * 30 + 2 * 40 = 140 bytes.
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 1040, table, err, sizeof err) == 0 && magma_cache_floor(&c) == 140;
    magma_cache_free(&c);
    ok = ok && magma_cache_init(&c, NL, NE, NU, bytes, 140, table, err, sizeof err) == 0 && c.cls[0].n_slot == 2 &&
         c.cls[1].n_slot == 2;
    magma_cache_free(&c);
    ok = ok && magma_cache_init(&c, NL, NE, NU, bytes, 139, table, err, sizeof err) != 0 && err[0] != '\0';
    magma_cache_free(&c);
    // Another shape: 4 layers of experts of 31 bytes and 3 of 40, so 2 * 31 + 2 * 40 = 142.
    {
        const uint64_t odd[7][MAGMA_N_PROJ] = {{10, 10, 11}, {10, 10, 11}, {10, 10, 11}, {10, 10, 11},
                                               {10, 10, 20}, {10, 10, 20}, {10, 10, 20}};
        int32_t odd_table[7 * NE];
        ok = ok && magma_cache_init(&c, 7, NE, NU, odd, UINT64_MAX, odd_table, err, sizeof err) == 0 &&
             magma_cache_floor(&c) == 142;
        magma_cache_free(&c);
        ok = ok && magma_cache_init(&c, 7, NE, NU, odd, 142, odd_table, err, sizeof err) == 0;
        magma_cache_free(&c);
        ok = ok && magma_cache_init(&c, 7, NE, NU, odd, 141, odd_table, err, sizeof err) != 0;
        magma_cache_free(&c);
    }
    // The store's floor on a model of the same shapes, 2 experts a token and so 16 a step, each class
    // keeping the two staging sets' 32 slots it lends a prompt, more than a step's 16 and never
    // needed with them: with 256 experts a layer, 64 slots a class, 64 * 30 + 64 * 40 = 4480 of the
    // total 33280; with 8, a step's 16 cut to the 8 a layer has, sets of 8 and 16 slots a class,
    // past those 8, so the total, 1040.
    magma_model *fm = calloc(1, sizeof *fm);
    uint64_t floor256 = 0, floor8 = 0, floor_area = 0;
    if (fm) {
        fm->hp.n_layer = NL;
        fm->hp.n_expert_used = NU;
        for (int il = 0; il < NL; il++) memcpy(fm->layers[il].expert_bytes, bytes[il], sizeof bytes[il]);
        fm->hp.n_expert = 256;
        ok = ok && magma_experts_floor(fm, 0, &floor256, err, sizeof err) == 0;
        // An area of one byte adds the lend's slack twice, a page a pool of every class, over the total.
        ok = ok && magma_experts_floor(fm, 1, &floor_area, err, sizeof err) == 0;
        fm->hp.n_expert = 8;
        ok = ok && magma_experts_floor(fm, 0, &floor8, err, sizeof err) == 0;
        free(fm);
    }
    ok = ok && fm && floor256 == 4480 && floor8 == 1040 && floor_area == 33280;
    failed |= report(ok, "expert cache: the floor, a step's slots for every class, 140 bytes (139 refused) and 142 for "
                         "other sizes; the store's keeps the staging sets' slots in every class, 4480 of 33280, and "
                         "stops at the total, where room for a prompt's area takes it");
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 1040, table, err, sizeof err) == 0;
    if (ok) {
        magma_cache_miss out[NU];
        const int32_t ids[NU] = {5, 7};
        ok = magma_cache_holds_all(&c) && magma_cache_fill_all(&c) == 0 && table[3 * NE + 5] == 2 * NE + 5 &&
             table[2 * NE + 5] == 5 && table[1 * NE + 7] == NE + 7 && magma_cache_step(&c, 3, ids, NU, out) == 0;
        magma_cache_free(&c);
    }
    failed |= report(ok, "expert cache: the whole budget holds all, filled at rank * 8 + expert, no misses");
    return failed;
}

// A batched prompt's steps (magma_cache_admit) on test_cache's shapes and budget, layer 2's four
// slots worked by hand: misses take the free slots, then go to rest without evicting; the touched
// experts become the most recent, which the order of a later step's evictions shows (without the
// touch, expert 0 would go first).
static int test_cache_admit(void) {
    enum { NL = 4, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE], before[NL * NE], rest[NE];
    char err[256];
    magma_cache c;
    magma_cache_miss out[NE];
    uint32_t n_rest = NE + 1;
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 520, table, err, sizeof err) == 0;
    if (ok) {
        // Step {0, 1} takes slots 0 and 1, 1 the most recent; the batch touches 0, leaving 1 the least.
        const int32_t first[NU] = {0, 1}, batch[5] = {0, 3, 5, 6, 7};
        const int32_t *row = table + 2 * NE;
        ok = magma_cache_step(&c, 2, first, NU, out) == 2 && magma_cache_admit(&c, 2, batch, 5, out, rest, &n_rest) == 2 &&
             out[0].expert == 3 && out[0].slot == 2 && out[0].evicted == -1 && out[1].expert == 5 &&
             out[1].slot == 3 && out[1].evicted == -1 && n_rest == 2 && rest[0] == 6 && rest[1] == 7 && row[0] == 0 &&
             row[1] == 1 && row[3] == 2 && row[5] == 3 && row[6] == -1 && row[7] == -1;
    }
    failed |= report(ok, "expert cache: a batch's misses take the free slots, the rest left over, none evicted");
    if (ok) {
        memcpy(before, table, sizeof table);
        const int32_t full[3] = {2, 4, 5}, next[NU] = {6, 7};
        ok = magma_cache_admit(&c, 2, full, 3, out, rest, &n_rest) == 0 && n_rest == 2 && rest[0] == 2 &&
             rest[1] == 4 && memcmp(before, table, sizeof table) == 0 && magma_cache_step(&c, 2, next, NU, out) == 2 &&
             out[0].expert == 6 && out[0].slot == 1 && out[0].evicted == 2 * NE + 1 && out[1].expert == 7 &&
             out[1].slot == 0 && out[1].evicted == 2 * NE + 0;
    }
    failed |= report(ok, "expert cache: a full class's batch evicts nothing; its touches set the next evictions");
    if (ok) {
        memcpy(before, table, sizeof table);
        const magma_cache_class keep = c.cls[1];
        const int32_t down[NU] = {3, 2}, twice[NU] = {2, 2}, high[NU] = {0, NE}, minus[NU] = {-1, 0};
        const int refused = (magma_cache_admit(&c, 2, down, NU, out, rest, &n_rest) == MAGMA_CACHE_BAD) +
                            (magma_cache_admit(&c, 2, twice, NU, out, rest, &n_rest) == MAGMA_CACHE_BAD) +
                            (magma_cache_admit(&c, 2, high, NU, out, rest, &n_rest) == MAGMA_CACHE_BAD) +
                            (magma_cache_admit(&c, 2, minus, NU, out, rest, &n_rest) == MAGMA_CACHE_BAD) +
                            (magma_cache_admit(&c, NL, high, 1, out, rest, &n_rest) == MAGMA_CACHE_BAD);
        ok = refused == 5 && memcmp(before, table, sizeof table) == 0 && c.cls[1].head == keep.head &&
             c.cls[1].tail == keep.tail && c.cls[1].n_used == keep.n_used;
    }
    failed |= report(ok, "expert cache: a batch decreasing, repeating, of an id of 8 or -1, or of layer 4 refused");
    magma_cache_free(&c);
    return failed;
}

// A last group's takes (magma_cache_take) on test_cache's shapes with 260
// bytes, 6 slots for the first class (layers 0, 1 and 3), worked by hand. Layer 3's expert 0 is
// cached and scored first, at slot 0 with 1 route, as a later layer of the group must not be; layer
// 0's experts 0 to 4 fill slots 1 to 5, with 5, 1, 1, 1 and 0 routes.
static int test_cache_take(void) {
    enum { NL = 4, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE], before[NL * NE], rest[NE];
    char err[256];
    magma_cache c;
    magma_cache_miss out[NE];
    uint32_t n_rest = 0;
    const uint32_t r3[NE] = {1}, r0[NE] = {5, 1, 1, 1, 0}, r1[NE] = {3, 3, 1};
    const int32_t a3[1] = {0}, a0[5] = {0, 1, 2, 3, 4}, a1[3] = {0, 1, 2};
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, table, err, sizeof err) == 0 &&
                         c.cls[0].n_slot == 6;
    if (ok) {
        // Layer 1's misses 0, 1 (3 routes each) and 2 (1) find no free slot. Of the four earlier
        // experts with fewer than 3 routes the three fewest are layer 0's 4 (0 routes, slot 5), then
        // its 1 and 2 (slots 2 and 3), a tie to the lower slot; layer 3's 0 at slot 0 would come
        // second, but its layer is later. 0 takes slot 5, 1 slot 2, and 2 none, a tie with its 1.
        ok = magma_cache_admit(&c, 3, a3, 1, out, rest, &n_rest) == 1 && magma_cache_take(&c, 3, r3, rest, 0, out) == 0 &&
             magma_cache_admit(&c, 0, a0, 5, out, rest, &n_rest) == 5 && magma_cache_take(&c, 0, r0, rest, 0, out) == 0 &&
             magma_cache_admit(&c, 1, a1, 3, out, rest, &n_rest) == 0 && n_rest == 3 &&
             magma_cache_take(&c, 1, r1, rest, n_rest, out) == 2 && out[0].expert == 0 && out[0].slot == 5 &&
             out[0].evicted == 4 && out[1].expert == 1 && out[1].slot == 2 && out[1].evicted == 1 && table[4] == -1 &&
             table[1] == -1 && table[3 * NE] == 0 && c.cls[0].key[5] == NE && c.cls[0].key[2] == NE + 1;
    }
    failed |= report(ok, "expert cache: a last group's misses take the fewest routed earlier layer's slots, ties lower");
    // The taken entries wait for the settle, which writes them; a take before it is refused.
    ok = ok && table[NE] == -1 && table[NE + 1] == -1 && magma_cache_take(&c, 1, r1, rest + 2, 1, out) == MAGMA_CACHE_BAD;
    if (ok) {
        magma_cache_settle(&c);
        ok = table[NE] == 5 && table[NE + 1] == 2;
    }
    failed |= report(ok, "expert cache: a take's slot table entries wait for its settle, a take before it refused");
    if (ok) {
        memcpy(before, table, sizeof table);
        const int32_t cached[1] = {0}, twice[2] = {2, 2}, high[1] = {NE}, minus[1] = {-1};
        const int refused = (magma_cache_take(&c, 1, r1, cached, 1, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_take(&c, 1, r1, twice, 2, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_take(&c, 1, r1, high, 1, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_take(&c, 1, r1, minus, 1, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_take(&c, NL, r1, minus, 0, out) == MAGMA_CACHE_BAD);
        ok = refused == 5 && memcmp(before, table, sizeof table) == 0 && c.n_pend == 0;
    }
    failed |= report(ok, "expert cache: a take of a cached, repeated, 8 or -1 id, or of layer 4, refused");
    if (ok) {
        // A return forgets the scores: layer 0's experts, which 2's 9 routes would beat, are no one's to take.
        const uint32_t r1b[NE] = {0, 0, 9};
        const int32_t two[1] = {2};
        magma_cache_return(&c);
        ok = magma_cache_take(&c, 1, r1b, two, 1, out) == 0 && table[NE + 2] == -1;
    }
    failed |= report(ok, "expert cache: a return forgets the scored layers, so a later take finds none to take");
    magma_cache_free(&c);
    return failed;
}

// A guess's read-ahead (magma_cache_prefetch) on test_cache's shapes with 260 bytes, 6 slots for the
// first class (layers 0, 1 and 3) and 2 for the second (layer 2), worked by hand. Recency lists
// are written most recent first, slot:layer:expert.
static int test_cache_prefetch(void) {
    enum { NL = 4, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE], before[NL * NE];
    char err[256];
    magma_cache c;
    magma_cache_miss out[NE];
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, table, err, sizeof err) == 0 &&
                         c.cls[0].n_slot == 6 && c.cls[1].n_slot == 2;
    if (ok) {
        // Steps leave s3:1:1 s2:1:0 s1:0:1 s0:0:0; the guess takes the free s4 and s5 at the least
        // recent end. Layer 3's step then hits 5 and its miss evicts the unused guess 4 (key 28),
        // where a guess placed as most recent would have left 0:0 to go.
        const int32_t a[NU] = {0, 1}, guess[NU] = {4, 5}, step[NU] = {5, 6};
        ok = magma_cache_step(&c, 0, a, NU, out) == 2 && magma_cache_step(&c, 1, a, NU, out) == 2 &&
             magma_cache_prefetch(&c, 3, guess, NU, NU, 1, a, NU, out) == 2 && out[0].expert == 4 && out[0].slot == 4 &&
             out[0].evicted == -1 && out[1].expert == 5 && out[1].slot == 5 && out[1].evicted == -1 &&
             table[3 * NE + 4] == 4 && table[3 * NE + 5] == 5 && magma_cache_step(&c, 3, step, NU, out) == 1 &&
             out[0].expert == 6 && out[0].slot == 4 && out[0].evicted == 3 * NE + 4 && table[3 * NE + 4] == -1;
    }
    failed |= report(ok, "expert cache: a guess takes free slots at the least recent end, a wrong one goes first");
    if (ok) {
        // s4:3:6 s5:3:5 s3:1:1 s2:1:0 s1:0:1 s0:0:0. Guess {0, 2} keeping layer 3's {5, 6}: 0 is
        // cached and stays where it is, guarded, so 2 evicts 0:1 into s1 at the end. Layer 1's next
        // step {2, 3} then evicts s1 (0:2) and s0 (0:0); had the guess touched 0, s2 (1:0) would go.
        const int32_t guess[NU] = {0, 2}, keep[NU] = {5, 6}, step[NU] = {2, 3};
        ok = magma_cache_prefetch(&c, 0, guess, NU, NU, 3, keep, NU, out) == 1 && out[0].expert == 2 &&
             out[0].slot == 1 && out[0].evicted == 1 && table[0] == 0 && table[1] == -1 && table[2] == 1 &&
             magma_cache_step(&c, 1, step, NU, out) == 2 && out[0].expert == 2 && out[0].slot == 1 &&
             out[0].evicted == 2 && out[1].expert == 3 && out[1].slot == 0 && out[1].evicted == 0 &&
             table[1 * NE + 0] == 2;
    }
    failed |= report(ok, "expert cache: a guess leaves its cached experts untouched and evicts none of its own");
    if (ok) {
        // s0:1:3 s1:1:2 s4:3:6 s5:3:5 s3:1:1 s2:1:0. Guess {6, 7} keeping layer 1's {1, 0}, the two
        // least recent: 6 passes them and evicts 3:5 (key 29) from s5, 7 passes its own 6 and the
        // kept ones and evicts 3:6 (key 30) from s4.
        const int32_t guess[NU] = {6, 7}, keep[NU] = {1, 0};
        ok = magma_cache_prefetch(&c, 0, guess, NU, NU, 1, keep, NU, out) == 2 && out[0].expert == 6 &&
             out[0].slot == 5 && out[0].evicted == 3 * NE + 5 && out[1].expert == 7 && out[1].slot == 4 &&
             out[1].evicted == 3 * NE + 6 && table[1 * NE + 0] == 2 && table[1 * NE + 1] == 3;
    }
    failed |= report(ok, "expert cache: a guess never evicts the experts it is told to keep");
    if (ok) {
        // Layer 2's two slots, s1:2:1 s0:2:0. Keeping 0, guess {2, 3}: 2 evicts 2:1 (key 17) from s1;
        // 3 finds only kept and guessed experts and stops there. Keeping both, nothing moves.
        const int32_t a[NU] = {0, 1}, guess[NU] = {2, 3}, keep_one[1] = {0};
        ok = magma_cache_step(&c, 2, a, NU, out) == 2 &&
             magma_cache_prefetch(&c, 2, guess, NU, NU, 2, keep_one, 1, out) == 1 && out[0].expert == 2 &&
             out[0].slot == 1 && out[0].evicted == 2 * NE + 1 && table[2 * NE + 3] == -1;
        const int32_t keep_both[NU] = {0, 2}, other[NU] = {3, 4};
        memcpy(before, table, sizeof table);
        ok = ok && magma_cache_prefetch(&c, 2, other, NU, NU, 2, keep_both, NU, out) == 0 &&
             memcmp(before, table, sizeof table) == 0;
    }
    failed |= report(ok, "expert cache: a guess stops at the first miss with only kept or guessed slots left");
    if (ok) {
        memcpy(before, table, sizeof table);
        const magma_cache_class keep0 = c.cls[0];
        const int32_t good[NU] = {3, 4}, high[NU] = {0, NE}, twice[NU] = {3, 3}, three[3] = {0, 1, 2},
                      minus[NU] = {-1, 0};
        const int refused = (magma_cache_prefetch(&c, 0, high, NU, NU, 1, good, NU, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_prefetch(&c, 0, twice, NU, NU, 1, good, NU, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_prefetch(&c, 0, three, 3, 3, 1, good, NU, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_prefetch(&c, 0, good, NU, NU, 1, minus, NU, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_prefetch(&c, 0, good, NU, NU, 1, twice, NU, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_prefetch(&c, NL, good, NU, NU, 1, good, NU, out) == MAGMA_CACHE_BAD) +
                            (magma_cache_prefetch(&c, 0, good, NU, NU, NL, good, NU, out) == MAGMA_CACHE_BAD);
        ok = refused == 7 && memcmp(before, table, sizeof table) == 0 && c.cls[0].head == keep0.head &&
             c.cls[0].tail == keep0.tail && c.cls[0].n_used == keep0.n_used;
    }
    failed |= report(ok, "expert cache: a guess or kept step out of range or repeating, or a layer of 4, refused");
    magma_cache_free(&c);
    {
        // A fresh cache: layer 0's step takes s0 and s1. Guess {4, 5} of layer 3 with no read
        // allowed takes nothing; with one, 4 into s2 and not 5; again with one, it passes the
        // cached 4 and takes 5 into s3.
        int32_t fresh[NL * NE];
        const int32_t a[NU] = {0, 1}, guess[NU] = {4, 5};
        ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, fresh, err, sizeof err) == 0;
        if (ok) {
            ok = magma_cache_step(&c, 0, a, NU, out) == 2 &&
                 magma_cache_prefetch(&c, 3, guess, NU, 0, 0, a, NU, out) == 0 && fresh[3 * NE + 4] == -1 &&
                 magma_cache_prefetch(&c, 3, guess, NU, 1, 0, a, NU, out) == 1 && out[0].expert == 4 &&
                 fresh[3 * NE + 4] == 2 && fresh[3 * NE + 5] == -1 &&
                 magma_cache_prefetch(&c, 3, guess, NU, 1, 0, a, NU, out) == 1 && out[0].expert == 5 &&
                 fresh[3 * NE + 5] == 3;
            magma_cache_free(&c);
        }
    }
    failed |= report(ok, "expert cache: a guess allowed n reads takes the n most likely experts the cache lacks");
    return failed;
}

// The use profile on test_cache_prefetch's shapes and budget: 6 slots for layers 0, 1
// and 3, 2 for layer 2. Counts by hand.
static int test_cache_uses(void) {
    enum { NL = 4, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE], keys[NL * NE];
    char err[256];
    magma_cache c;
    magma_cache_miss out[NE];
    int32_t rest[NE];
    uint32_t n_rest;
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, table, err, sizeof err) == 0;
    if (ok) {
        // Two steps of layer 0 count 0, 1 twice and 2; a guess counts nothing; a batch's union counts
        // each of its experts once, the cached (2, 7), the read (0, 1) and those left out (3) alike.
        const int32_t a[NU] = {0, 1}, b[NU] = {1, 2}, guess[NU] = {4, 5}, batch[3] = {0, 1, 2};
        const int32_t first[NU] = {2, 7}, again[4] = {0, 2, 3, 7};
        ok = magma_cache_step(&c, 0, a, NU, out) == 2 && magma_cache_step(&c, 0, b, NU, out) == 1 &&
             magma_cache_prefetch(&c, 3, guess, NU, NU, 0, b, NU, out) == 2 &&
             magma_cache_admit(&c, 2, first, NU, out, rest, &n_rest) == 2 &&
             magma_cache_admit(&c, 2, again, 4, out, rest, &n_rest) == 0 && n_rest == 2 &&
             magma_cache_admit(&c, 1, batch, 3, out, rest, &n_rest) == 1 && n_rest == 2;  // class 0's last slot
        uint32_t want[NL * NE] = {0};
        want[0] = 1, want[1] = 2, want[2] = 1, want[NE + 0] = want[NE + 1] = want[NE + 2] = 1;
        want[2 * NE + 0] = want[2 * NE + 3] = 1, want[2 * NE + 2] = want[2 * NE + 7] = 2;
        ok = ok && memcmp(c.uses, want, sizeof want) == 0;
        magma_cache_free(&c);
    }
    failed |= report(ok, "expert cache: a step and a batch's union count a use of each expert they name, a guess "
                         "none");
    // Class 0 has 7 experts used for 6 slots: 30 (1 use) loses the tie to 25; layer 2 has 3 for
    // 2, and 16 goes. The rest most used first: 20 (9), 10 (7), 0 (5), 23 (4), 1 and 13 (3), 31, 25.
    uint32_t uses[NL * NE] = {0};
    uses[0] = 5, uses[1] = 3, uses[1 * NE + 2] = 7, uses[1 * NE + 5] = 3, uses[3 * NE + 6] = 1, uses[3 * NE + 7] = 2,
    uses[3 * NE + 1] = 1, uses[2 * NE + 4] = 9, uses[2 * NE + 0] = 1, uses[2 * NE + 7] = 4;
    const int32_t want_fresh[] = {20, 10, 0, 23, 1, 13, 31, 25}, want_after[] = {20, 10, 23, 13, 31, 25};
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, table, err, sizeof err) == 0;
    if (ok) {
        ok = magma_cache_pick(&c, uses, keys) == 8 && memcmp(keys, want_fresh, sizeof want_fresh) == 0;
        // Placed in that order at the least recent end (as magma_experts_warm does), the most used
        // are the most recent: class 0's list from its head is 10, 0, 1, 13, 31, 25.
        for (int i = 0; ok && i < 8; i++) {
            const int32_t id = keys[i] % NE;
            ok = magma_cache_prefetch(&c, (uint32_t)keys[i] / NE, &id, 1, 1, 0, NULL, 0, out) == 1 &&
                 out[0].evicted == -1;
        }
        const int32_t order[] = {10, 0, 1, 13, 31, 25};
        int32_t s = c.cls[0].head;
        for (int i = 0; ok && i < 6; s = c.cls[0].next[s], i++) ok = s >= 0 && c.cls[0].key[s] == order[i];
        ok = ok && s == -1 && magma_cache_pick(&c, uses, keys) == 0;
        magma_cache_free(&c);
    }
    failed |= report(ok, "expert cache: a profile's picks, most used first within each class's free slots, the "
                         "most used placed the most recent");
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, table, err, sizeof err) == 0;
    if (ok) {
        // Layer 0's step caches 0 and 1: class 0 has 4 slots left, and they are not picked again.
        const int32_t a[NU] = {0, 1};
        ok = magma_cache_step(&c, 0, a, NU, out) == 2 && magma_cache_pick(&c, uses, keys) == 6 &&
             memcmp(keys, want_after, sizeof want_after) == 0;
        magma_cache_free(&c);
    }
    failed |= report(ok, "expert cache: a profile's picks leave out the cached experts and the slots they hold");
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, table, err, sizeof err) == 0;
    if (ok) {
        // Keeping 1 slot a class: class 0's 5 others take layer 0's first experts, class 1's 1 layer
        // 2's first; after layer 0's step caches 0 and 1, class 0 has 3 left, its next 3. Keeping 6,
        // no class has room.
        uint32_t marks[NL * NE];
        const int32_t a[NU] = {0, 1}, want_fresh_fill[] = {0, 1, 2, 3, 4, 16}, want_after_fill[] = {2, 3, 4, 16};
        uint32_t marked = 0;
        ok = magma_cache_fill_marks(&c, 1, marks) == 6 && magma_cache_pick(&c, marks, keys) == 6 &&
             memcmp(keys, want_fresh_fill, sizeof want_fresh_fill) == 0 && magma_cache_step(&c, 0, a, NU, out) == 2 &&
             magma_cache_fill_marks(&c, 1, marks) == 4 && magma_cache_pick(&c, marks, keys) == 4 &&
             memcmp(keys, want_after_fill, sizeof want_after_fill) == 0 && magma_cache_fill_marks(&c, 6, marks) == 0;
        for (uint32_t i = 0; i < NL * NE; i++) marked += marks[i];
        ok = ok && marked == 0;
        magma_cache_free(&c);
    }
    failed |= report(ok, "expert cache: a fill with no profile takes whole layers in order, keeping a prompt's slots "
                         "free");
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, table, err, sizeof err) == 0;
    if (ok) {
        // Class 0 filled with no use: layer 0's 0 to 3 in slots 0 to 3, layer 3's 0 and 1 in 4 and 5.
        // Layer 0's batch names 1; layer 1's misses 2, 5 and 6 then take the slots of layer 0's 0, 2
        // and 3, and 7 finds none: 1 was named, and layer 3 comes later.
        const int32_t fill[6] = {0, 1, 2, 3, 3 * NE + 0, 3 * NE + 1}, first[1] = {1}, batch[4] = {2, 5, 6, 7};
        int32_t rest[NE];
        uint32_t n_rest = NE + 1;
        for (int i = 0; ok && i < 6; i++) {
            const int32_t id = fill[i] % NE;
            ok = magma_cache_prefetch(&c, (uint32_t)fill[i] / NE, &id, 1, 1, 0, NULL, 0, out) == 1 &&
                 out[0].slot == i;
        }
        const int32_t *row0 = table, *row1 = table + NE, *row3 = table + 3 * NE;
        ok = ok && magma_cache_admit(&c, 0, first, 1, out, rest, &n_rest) == 0 && n_rest == 0 &&
             magma_cache_admit(&c, 1, batch, 4, out, rest, &n_rest) == 3 && out[0].expert == 2 && out[0].slot == 0 &&
             out[0].evicted == 0 && out[1].expert == 5 && out[1].slot == 2 && out[1].evicted == 2 &&
             out[2].expert == 6 && out[2].slot == 3 && out[2].evicted == 3 && n_rest == 1 && rest[0] == 7 &&
             row0[0] == -1 && row0[1] == 1 && row0[2] == -1 && row0[3] == -1 && row1[2] == 0 && row1[5] == 2 &&
             row1[6] == 3 && row1[7] == -1 && row3[0] == 4 && row3[1] == 5;
        magma_cache_free(&c);
    }
    failed |= report(ok, "expert cache: a batch's misses take the slots of an earlier layer's experts no route named, "
                         "lowest first");
    return failed;
}

// Slots lent to a batched prompt's staging sets (magma_cache_lend) on test_cache's shapes and
// budget, 12 slots for the first class and 4 for layer 2's, worked by hand. Recency lists are
// written most recent first, slot:expert, all of layer 2.
static int test_cache_lend(void) {
    enum { NL = 4, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE], before[NL * NE], rest[NE];
    char err[256];
    magma_cache c;
    magma_cache_miss out[NE];
    magma_cache_move moves[2 * 2];
    uint32_t n_rest = NE + 1;
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 520, table, err, sizeof err) == 0;
    // Layer 2's class lends all of its 4 slots, no step running meanwhile, and not a fifth.
    ok = ok && magma_cache_can_lend(&c, 4) == 1 && magma_cache_can_lend(&c, 5) == 0 && magma_cache_can_lend(&c, 0) == 0 &&
         magma_cache_lend(&c, 5, moves) == MAGMA_CACHE_BAD && c.lent == 0 && c.cls[1].n_slot == 4;
    failed |= report(ok, "expert cache: slots are lent up to the fewest a class has, none past them");
    const int32_t *row = table + 2 * NE;
    if (ok) {
        // s3:3 s0:0 s2:2 s1:1 after the three steps: 1 and 2 go, and 3 moves from the lent s3 to
        // the freed s1. Layer 0's class holds 2 experts in 12 slots and only loses the 2 slots.
        const int32_t a[NU] = {0, 1}, b[NU] = {2, 3}, touch[NU] = {0, 3};
        ok = magma_cache_step(&c, 0, a, NU, out) == 2 && magma_cache_step(&c, 2, a, NU, out) == 2 &&
             magma_cache_step(&c, 2, b, NU, out) == 2 && magma_cache_step(&c, 2, touch, NU, out) == 0 &&
             magma_cache_lend(&c, 2, moves) == 1 && moves[0].cls == 1 && moves[0].from == 3 && moves[0].to == 1 &&
             c.lent == 2 && c.cls[0].n_slot == 10 && c.cls[0].n_used == 2 && c.cls[1].n_slot == 2 &&
             c.cls[1].n_used == 2 && row[0] == 0 && row[1] == -1 && row[2] == -1 && row[3] == 1 && table[0] == 0 &&
             table[1] == 1;
    }
    failed |= report(ok, "expert cache: a full class lends its last slots, the least recent gone, one expert moved");
    if (ok) {
        // Lent twice is refused. A batch finds no slot for 5 in the 2 left; back, the 2 slots are
        // free for {4, 5}; then s3:5 s2:4 s1:3 s0:0, so {6, 7} evicts 0 from s0 and 3 from s1.
        const int32_t batch[3] = {0, 3, 5}, next[NU] = {4, 5}, last[NU] = {6, 7};
        memcpy(before, table, sizeof table);
        ok = magma_cache_lend(&c, 2, moves) == MAGMA_CACHE_BAD && memcmp(before, table, sizeof table) == 0 &&
             magma_cache_admit(&c, 2, batch, 3, out, rest, &n_rest) == 0 && n_rest == 1 && rest[0] == 5;
        magma_cache_return(&c);
        ok = ok && c.lent == 0 && c.cls[0].n_slot == 12 && c.cls[1].n_slot == 4 && c.cls[1].n_used == 2 &&
             magma_cache_step(&c, 2, next, NU, out) == 2 && out[0].slot == 2 && out[0].evicted == -1 &&
             out[1].slot == 3 && out[1].evicted == -1 && magma_cache_step(&c, 2, last, NU, out) == 2 &&
             out[0].slot == 0 && out[0].evicted == 2 * NE + 0 && out[1].slot == 1 && out[1].evicted == 2 * NE + 3;
    }
    failed |= report(ok, "expert cache: lent slots come back free, the recency order kept across the move");
    magma_cache_free(&c);
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 520, table, err, sizeof err) == 0;
    if (ok) {
        // s2:2 s0:0 s1:1, one expert over the 2 slots left: 1 goes and 2 moves from s2 to s1. Back,
        // {5, 6} take s2 and s3, and {7, 3} evicts 0 from s0 and 2 from s1.
        const int32_t a[NU] = {0, 1}, b[NU] = {2, 0}, next[NU] = {5, 6}, last[NU] = {7, 3};
        ok = magma_cache_step(&c, 2, a, NU, out) == 2 && magma_cache_step(&c, 2, b, NU, out) == 1 &&
             magma_cache_lend(&c, 2, moves) == 1 && moves[0].cls == 1 && moves[0].from == 2 && moves[0].to == 1 &&
             c.cls[1].n_used == 2 && row[0] == 0 && row[1] == -1 && row[2] == 1;
        magma_cache_return(&c);
        ok = ok && magma_cache_step(&c, 2, next, NU, out) == 2 && out[0].slot == 2 && out[1].slot == 3 &&
             magma_cache_step(&c, 2, last, NU, out) == 2 && out[0].slot == 0 && out[0].evicted == 2 * NE + 0 &&
             out[1].slot == 1 && out[1].evicted == 2 * NE + 2;
        magma_cache_free(&c);
    }
    failed |= report(ok, "expert cache: a class one expert over the slots left drops one and moves one");
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 520, table, err, sizeof err) == 0;
    if (ok) {
        // Layer 2's class lends all 4 slots: its 2 experts go, none moves, a batch finds no slot.
        // Back, the 4 slots are free and a step takes the first 2.
        const int32_t a[NU] = {0, 1}, batch[3] = {0, 3, 5};
        magma_cache_move all[2 * 4];
        ok = magma_cache_step(&c, 2, a, NU, out) == 2 && magma_cache_lend(&c, 4, all) == 0 && c.lent == 4 &&
             c.cls[1].n_slot == 0 && c.cls[1].n_used == 0 && row[0] == -1 && row[1] == -1 &&
             magma_cache_admit(&c, 2, batch, 3, out, rest, &n_rest) == 0 && n_rest == 3;
        magma_cache_return(&c);
        ok = ok && c.cls[1].n_slot == 4 && c.cls[1].n_used == 0 && magma_cache_step(&c, 2, a, NU, out) == 2 &&
             out[0].slot == 0 && out[1].slot == 1;
        magma_cache_free(&c);
    }
    failed |= report(ok, "expert cache: a class lends all its slots, its experts gone, none moved, back free");
    return failed;
}

// Where key is among list's n, or n.
static uint32_t list_find(const int32_t *list, uint32_t n, int32_t key) {
    uint32_t i = 0;
    while (i < n && list[i] != key) i++;
    return i;
}

// Key to list's front, from place at (n when it is new, the list then one longer).
static void list_front(int32_t *list, uint32_t at, int32_t key) {
    memmove(list + 1, list, at * sizeof *list);
    list[0] = key;
}

// The slots split by uses (magma_cache_split) on test_cache's shapes, 24 experts of
// 30 bytes in the first class and layer 2's 8 of 40, worked by hand, then a resize at the same
// budget moving slots from the first class to layer 2's.
static int test_cache_split(void) {
    enum { NL = 4, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE];
    uint32_t uses[NL * NE] = {0}, slots[2];
    char err[256];
    magma_cache c;
    magma_cache_move moves[NL * NE];
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 520, table, err, sizeof err) == 0;
    // No counts: init's split, 12 and 4 at 520 bytes, and 3 slots of layer 2's under a minimum of 4.
    ok = ok && magma_cache_split(&c, NULL, 520, NU, slots) == 0 && slots[0] == 12 && slots[1] == 4 &&
         magma_cache_split(&c, uses, 520, NU, slots) == 0 && slots[0] == 12 && slots[1] == 4 &&
         magma_cache_split(&c, uses, 519, 4, slots) == -1;
    // Layer 2's experts 0 to 5 used 10 times, layer 0's 0 to 3 5 times. At 520 bytes each class
    // first takes 2 slots (140 bytes); layer 2's 4 more used take 160 and layer 0's 2 more 60; the
    // 160 left go to the unused, 20 of 30 bytes and 2 of 40: 4 and 0 slots. So 8 and 6.
    for (int e = 0; e < 6; e++) uses[2 * NE + e] = 10;
    for (int e = 0; e < 4; e++) uses[e] = 5;
    ok = ok && magma_cache_split(&c, uses, 520, NU, slots) == 0 && slots[0] == 8 && slots[1] == 6;
    // At 300 bytes layer 2's 4 more used take the 160 left, layer 0's none: 2 and 6 (by key, 4 and 4).
    ok = ok && magma_cache_split(&c, uses, 300, NU, slots) == 0 && slots[0] == 2 && slots[1] == 6;
    // At 175 bytes, 35 left past the minimums: layer 2's third expert (40 bytes) is passed over and
    // layer 0's (30) takes a slot. 139 bytes cannot hold the minimums, nor 8 slots the 9 asked.
    ok = ok && magma_cache_split(&c, uses, 175, NU, slots) == 0 && slots[0] == 3 && slots[1] == 2 &&
         magma_cache_split(&c, uses, 139, NU, slots) == -1 && magma_cache_split(&c, uses, 520, 9, slots) == -1;
    failed |= report(ok, "expert cache: the slots split by uses, the most used first wherever they sit");
    if (ok) {
        // Within the 12 and 4 slots the classes have (an area's lend): layer 2's
        // class stops at its 4, its third and fourth used taking 80 bytes, layer 0's 2 more 60, and
        // of the 240 left the first class takes 6 slots (20 of 30 bytes' 760), layer 2's its 1
        // capped. So 10 and 4, nothing moved; 5 slots asked of a class of 4 refused.
        memcpy(c.uses, uses, sizeof uses);
        ok = magma_cache_split_within(&c, uses, 520, NU, slots) == 0 && slots[0] == 10 && slots[1] == 4 &&
             magma_cache_split_within(&c, uses, 520, 5, slots) == -1 && magma_cache_split_within(&c, uses, 520, NU, slots) == 0 && magma_cache_apply(&c, slots, moves) == 0 &&
             c.cls[0].n_slot == 10 && c.cls[1].n_slot == 4;
    }
    failed |= report(ok, "expert cache: a shrink by the counts gives no class more slots than it has");
    if (ok) {
        // The same counts in the cache: a resize at the same 520 bytes gives layer 2's class 2 more
        // slots and the first class 2 fewer, all free, so nothing moves.
        ok = magma_cache_resize(&c, 520, NU, moves) == 0 && c.cls[0].n_slot == 8 && c.cls[1].n_slot == 6 &&
             magma_cache_slot_bytes(&c) <= 520;
    }
    failed |= report(ok, "expert cache: a resize at the same budget follows the counts");
    if (ok) {
        // An area's return from the 8 and 6 slots: back to 12 and 6 whatever the counts. Slots for
        // every expert, more than a class has or fewer than a step's are refused, changing nothing.
        const uint32_t back[2] = {12, 6}, every[2] = {24, 8}, over[2] = {12, 9}, under[2] = {NU - 1, 6};
        ok = magma_cache_apply(&c, every, moves) == MAGMA_CACHE_BAD && magma_cache_apply(&c, over, moves) == MAGMA_CACHE_BAD &&
             magma_cache_apply(&c, under, moves) == MAGMA_CACHE_BAD && c.cls[0].n_slot == 8 && c.cls[1].n_slot == 6 &&
             magma_cache_apply(&c, back, moves) == 0 && c.cls[0].n_slot == 12 && c.cls[1].n_slot == 6;
    }
    failed |= report(ok, "expert cache: every class takes back the slots it had, and slots out of range are refused");
    magma_cache_free(&c);
    return failed;
}

// Experts held beside the cache, their slot table entries below -1, on test_cache's shapes and budget: layer 2's 0
// and 1 are never a miss, take no slot, count for no split and keep their entries whatever the cache does.
static int test_cache_beside(void) {
    enum { NL = 4, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE], rest[NE], *row = table + 2 * NE;
    char err[256];
    magma_cache c;
    magma_cache_miss out[NE];
    magma_cache_move moves[NL * NE];
    uint32_t n_rest = 9, slots[2];
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 260, table, err, sizeof err) == 0 && c.cls[1].n_slot == 2;
    if (ok) {
        const int32_t both[NU] = {0, 1}, one[NU] = {0, 2}, other[NU] = {3, 1}, all[4] = {0, 1, 2, 4};
        row[0] = -2, row[1] = -3;
        ok = magma_cache_step(&c, 2, both, NU, out) == 0 && c.cls[1].n_used == 0 &&
             magma_cache_step(&c, 2, one, NU, out) == 1 && out[0].expert == 2 && out[0].slot == 0 &&
             magma_cache_prefetch(&c, 2, other, NU, NU, 0, both, NU, out) == 1 && out[0].expert == 3 && out[0].slot == 1 &&
             // 4 finds both slots with experts of its own layer: the one left without a slot.
             magma_cache_admit(&c, 2, all, 4, out, rest, &n_rest) == 0 && n_rest == 1 && rest[0] == 4 &&
             row[0] == -2 && row[1] == -3 && row[2] == 0 && row[3] == 1 && c.uses[2 * NE] == 0 && c.uses[2 * NE + 1] == 0;
    }
    failed |= report(ok, "expert cache: an expert held beside it is no miss and takes no slot, in a step, a guess and a prompt");
    if (ok) {
        // Their counts would take two of layer 2's slots at 520 bytes: left out, init's split.
        uint32_t uses[NL * NE] = {0};
        uses[2 * NE] = uses[2 * NE + 1] = 10;
        ok = magma_cache_split(&c, uses, 520, NU, slots) == 0 && slots[0] == 12 && slots[1] == 4 &&
             magma_cache_resize(&c, 520, NU, moves) == 0 && row[0] == -2 && row[1] == -3 && magma_cache_empty(&c) == 0 &&
             row[0] == -2 && row[1] == -3 && row[2] == -1 && row[3] == -1;
    }
    failed |= report(ok, "expert cache: a split, a resize and an emptying leave the experts held beside it alone");
    magma_cache_free(&c);
    return failed;
}

// The cache at another budget (magma_cache_resize) on test_cache's shapes, 24 experts of 30 bytes
// in the first class and layer 2's 8 of 40, 12 and 4 slots at 520 bytes: worked by hand, then 2000
// random steps and budgets against a list of each class's experts kept here, most recent first.
// magma_cache_empty: every expert dropped, the slots and the counts kept, the next
// steps filling the slots from the first; refused while slots are lent and with every expert cached.
static int test_cache_empty(void) {
    enum { NL = 2, NE = 8, NU = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}};
    int32_t table[NL * NE], all_table[NL * NE];
    char err[256];
    magma_cache c, all;
    magma_cache_miss out[NE];
    magma_cache_move moves[NL * NE];
    const int32_t a[NU] = {3, 5}, b[NU] = {1, 6};
    int ok = magma_cache_init(&c, NL, NE, NU, bytes, 240, table, err, sizeof err) == 0;
    ok = ok && magma_cache_step(&c, 0, a, NU, out) == 2 && magma_cache_step(&c, 1, b, NU, out) == 2 &&
         magma_cache_step(&c, 1, b, NU, out) == 0;
    const uint32_t slots = ok ? c.cls[0].n_slot : 0, uses = ok ? c.uses[NE + 1] : 0;
    ok = ok && magma_cache_empty(&c) == 0 && c.cls[0].n_used == 0 && c.cls[0].head == -1 && c.cls[0].tail == -1 &&
         c.cls[0].n_slot == slots && c.uses[NE + 1] == uses && uses == 2;
    for (int i = 0; ok && i < NL * NE; i++) ok = table[i] == -1;
    ok = ok && magma_cache_step(&c, 1, b, NU, out) == 2 && out[0].slot == 0 && out[0].evicted == -1 &&
         out[1].slot == 1 && c.cls[0].n_used == 2;
    ok = ok && magma_cache_lend(&c, 2, moves) != MAGMA_CACHE_BAD && magma_cache_empty(&c) == -1 &&
         c.cls[0].n_used == 2;
    magma_cache_return(&c);
    ok = ok && magma_cache_init(&all, NL, NE, NU, bytes, 480, all_table, err, sizeof err) == 0;
    if (ok) {
        ok = magma_cache_fill_all(&all) == 0 && magma_cache_empty(&all) == -1 && all_table[0] >= 0;
        magma_cache_free(&all);
    }
    magma_cache_free(&c);
    return report(ok, "expert cache: emptied, every expert dropped with the slots and the counts kept; refused while "
                      "lent and with every expert cached");
}

static int test_cache_resize(void) {
    enum { NL = 4, NE = 8, NU = 2, NC = 2 };
    const uint64_t bytes[NL][MAGMA_N_PROJ] = {{10, 10, 10}, {10, 10, 10}, {10, 10, 20}, {10, 10, 10}};
    int32_t table[NL * NE], before[NL * NE];
    char err[256];
    magma_cache c;
    magma_cache_miss out[NE];
    magma_cache_move moves[NL * NE];
    int failed = 0, ok = magma_cache_init(&c, NL, NE, NU, bytes, 520, table, err, sizeof err) == 0;
    // At 259 bytes layer 2's class's share is 1 slot: it takes 2, and the first 5 of the other 179 bytes. 139 are
    // under the floor.
    ok = ok && magma_cache_class_slots(&c, 1, 520) == 4 && magma_cache_class_slots(&c, 1, 519) == 3 &&
         magma_cache_class_slots(&c, 0, 520) == 12 && magma_cache_class_slots(&c, 0, 1040) == 24 &&
         magma_cache_class_slots(&c, 0, 5000) == 24 && magma_cache_class_slots(&c, 1, 259) == 2 &&
         magma_cache_class_slots(&c, 0, 259) == 5 && magma_cache_class_slots(&c, 0, 139) == 0 &&
         magma_cache_class_slots(&c, 1, 139) == 0;
    failed |= report(ok, "expert cache: a budget's slots for a class, a step's at least, none under the floor");
    const int32_t *row = table + 2 * NE;
    if (ok) {
        // As in test_cache_lend, s3:3 s0:0 s2:2 s1:1. At 260 bytes layer 2's class keeps 2 of its 4
        // slots: 1 and 2 go, 3 moves from s3 to s1. The first class keeps its 2 experts in 6 slots.
        const int32_t a[NU] = {0, 1}, b[NU] = {2, 3}, touch[NU] = {0, 3};
        ok = magma_cache_step(&c, 0, a, NU, out) == 2 && magma_cache_step(&c, 2, a, NU, out) == 2 &&
             magma_cache_step(&c, 2, b, NU, out) == 2 && magma_cache_step(&c, 2, touch, NU, out) == 0;
        // Without counts a resize splits as init does; test_cache_split covers the split by uses.
        memset(c.uses, 0, sizeof table);
        ok = ok && magma_cache_resize(&c, 260, NU, moves) == 1 && moves[0].cls == 1 && moves[0].from == 3 &&
             moves[0].to == 1 &&
             c.lent == 0 && c.cls[0].n_slot == 6 && c.cls[0].n_used == 2 && c.cls[1].n_slot == 2 &&
             c.cls[1].n_used == 2 && row[0] == 0 && row[1] == -1 && row[2] == -1 && row[3] == 1 && table[0] == 0 &&
             table[1] == 1;
    }
    failed |= report(ok, "expert cache: at half the budget a full class loses its last slots, the least recent gone, "
                         "one expert moved");
    if (ok) {
        // At 780 bytes 18 and 6 slots and no move: {4, 5} and {6, 7} take the free s2 to s5, then
        // s5:7 s4:6 s3:5 s2:4 s1:3 s0:0, so {1, 2} evicts 0 from s0 and 3 from s1.
        const int32_t n1[NU] = {4, 5}, n2[NU] = {6, 7}, n3[NU] = {1, 2};
        ok = magma_cache_resize(&c, 780, NU, moves) == 0 && c.cls[0].n_slot == 18 && c.cls[1].n_slot == 6 &&
             c.cls[1].n_used == 2 && magma_cache_step(&c, 2, n1, NU, out) == 2 && out[0].slot == 2 &&
             out[0].evicted == -1 && out[1].slot == 3 && out[1].evicted == -1 &&
             magma_cache_step(&c, 2, n2, NU, out) == 2 && out[0].slot == 4 && out[1].slot == 5 &&
             out[1].evicted == -1 && magma_cache_step(&c, 2, n3, NU, out) == 2 && out[0].slot == 0 &&
             out[0].evicted == 2 * NE + 0 && out[1].slot == 1 && out[1].evicted == 2 * NE + 3;
    }
    failed |= report(ok, "expert cache: at a larger budget the new slots are free, the recency order kept");
    if (ok) {
        // Refused with nothing changed: every expert's budget, one under the floor, fewer slots
        // asked than a step's, more than layer 2's class gets; then while slots are lent, and
        // with every expert cached.
        memcpy(before, table, sizeof table);
        memset(c.uses, 0, sizeof table);
        magma_cache all;
        int32_t all_table[NL * NE];
        ok = magma_cache_resize(&c, 1040, NU, moves) == MAGMA_CACHE_BAD &&
             magma_cache_resize(&c, 130, NU, moves) == MAGMA_CACHE_BAD &&
             magma_cache_resize(&c, 520, NU - 1, moves) == MAGMA_CACHE_BAD &&
             magma_cache_resize(&c, 520, 5, moves) == MAGMA_CACHE_BAD && memcmp(before, table, sizeof table) == 0 &&
             c.cls[0].n_slot == 18 && c.cls[1].n_slot == 6 && magma_cache_lend(&c, 2, moves) != MAGMA_CACHE_BAD &&
             magma_cache_resize(&c, 520, NU, moves) == MAGMA_CACHE_BAD && c.cls[1].n_slot == 4;
        magma_cache_return(&c);
        ok = ok && magma_cache_init(&all, NL, NE, NU, bytes, 1040, all_table, err, sizeof err) == 0;
        if (ok) {
            ok = magma_cache_resize(&all, 520, NU, moves) == MAGMA_CACHE_BAD && magma_cache_holds_all(&all);
            magma_cache_free(&all);
        }
    }
    failed |= report(ok, "expert cache: a budget out of range, lent slots and a cache of every expert refuse a change");
    magma_cache_free(&c);
    // After each change the cache holds the most recent experts that fit, each where it was or
    // where a move from a lost slot put it; the steps between evict in the list's order.
    static const uint64_t budgets[] = {260, 390, 520, 650, 780, 910, 1039};
    int32_t ref[NC][NL * NE];
    uint32_t ref_n[NC] = {0, 0}, seed = 12345, changes = 0, moved = 0;
    ok = magma_cache_init(&c, NL, NE, NU, bytes, 520, table, err, sizeof err) == 0;
    for (int it = 0; it < 2000 && ok; it++) {
        seed = seed * 1664525u + 1013904223u;
        const uint32_t r = seed >> 8;
        if (r % 5 == 0) {
            const uint64_t budget = budgets[(r >> 4) % (sizeof budgets / sizeof budgets[0])];
            uint32_t was[NC], slots[NC];
            for (uint32_t k = 0; k < NC; k++) was[k] = c.cls[k].n_slot;
            memcpy(before, table, sizeof table);
            // The steps' counts split the slots, whatever the split they give.
            ok = magma_cache_split(&c, c.uses, budget, NU, slots) == 0;
            const uint32_t n = ok ? magma_cache_resize(&c, budget, NU, moves) : MAGMA_CACHE_BAD;
            ok = n != MAGMA_CACHE_BAD && n <= NL * NE;
            for (uint32_t k = 0; k < NC && ok; k++) {
                if (ref_n[k] > slots[k]) ref_n[k] = slots[k];
                ok = c.cls[k].n_slot == slots[k] && c.cls[k].n_used == ref_n[k];
            }
            for (uint32_t i = 0; i < n && ok; i++)
                ok = moves[i].cls < NC && moves[i].to >= 0 && moves[i].from >= (int32_t)c.cls[moves[i].cls].n_slot &&
                     moves[i].from < (int32_t)was[moves[i].cls] && moves[i].to < (int32_t)c.cls[moves[i].cls].n_slot;
            for (int32_t key = 0; key < NL * NE && ok; key++) {
                const uint32_t k = c.class_of[key / NE];
                if (list_find(ref[k], ref_n[k], key) == ref_n[k]) {
                    ok = table[key] == -1;
                    continue;
                }
                ok = before[key] >= 0 && table[key] >= 0 && (uint32_t)table[key] < c.cls[k].n_slot &&
                     c.cls[k].key[table[key]] == key;
                if (!ok || table[key] == before[key]) continue;
                uint32_t i = 0;
                while (i < n && !(moves[i].cls == k && moves[i].from == before[key] && moves[i].to == table[key]))
                    i++;
                ok = i < n;
            }
            changes++;
            moved += ok ? n : 0;
        } else {
            const uint32_t il = (r >> 4) % NL, k = c.class_of[il], e0 = (r >> 8) % NE,
                           e1 = (e0 + 1 + (r >> 12) % (NE - 1)) % NE;
            const int32_t ids[NU] = {(int32_t)e0, (int32_t)e1};
            int32_t want_expert[NU], want_evicted[NU];
            uint32_t n_miss = 0;
            // Hits to the front in the step's order, then each miss, the last gone when the class is full.
            for (int j = 0; j < NU; j++) {
                const int32_t key = (int32_t)(il * NE) + ids[j];
                const uint32_t at = list_find(ref[k], ref_n[k], key);
                if (at < ref_n[k]) list_front(ref[k], at, key);
                else want_expert[n_miss++] = ids[j];
            }
            for (uint32_t j = 0; j < n_miss; j++) {
                want_evicted[j] = ref_n[k] == c.cls[k].n_slot ? ref[k][--ref_n[k]] : -1;
                list_front(ref[k], ref_n[k]++, (int32_t)(il * NE) + want_expert[j]);
            }
            ok = magma_cache_step(&c, il, ids, NU, out) == n_miss;
            for (uint32_t j = 0; j < n_miss && ok; j++)
                ok = out[j].expert == want_expert[j] && out[j].evicted == want_evicted[j];
        }
    }
    // The run must have worked the paths it claims: changes of budget, and experts moved by them.
    ok = ok && changes > 100 && moved > 20;
    failed |= report(ok, "expert cache: 2000 random steps and budgets keep the most recent experts, moved only out of "
                         "lost slots, and the order of eviction");
    magma_cache_free(&c);
    return failed;
}

// Weight decoding: fp16 special values, one Q8_0 block worked by hand, and the type switches of
// decoding and activation rounding, which accept the model's eight types and refuse the rest.
static int test_quant(void) {
    const struct { uint16_t bits; float want; } halves[] = {
        { 0x3C00, 1.0f }, { 0xC000, -2.0f }, { 0x0001, 0x1p-24f }, { 0x7BFF, 65504.0f }, { 0x7C00, INFINITY },
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof halves / sizeof halves[0]; i++) {
        const uint8_t p[2] = { (uint8_t)halves[i].bits, (uint8_t)(halves[i].bits >> 8) };
        ok &= magma_f16(p) == halves[i].want;
    }
    int failed = report(ok, "fp16 to float on normal, subnormal, largest and infinite values");

    uint8_t block[34] = { 0x00, 0x38 };  // d = 0.5 as fp16, then 32 int8 values
    for (int j = 0; j < 32; j++) block[2 + j] = (uint8_t)(int8_t)(j * 8 - 128);
    float y[32];
    size_t bad = 0, planted = 0;
    const int rc = magma_dequant(MAGMA_T_Q8_0, block, y, 32);
    for (int j = 0; j < 32; j++) {
        bad += y[j] != (j * 8 - 128) * 0.5f;
        planted += y[j] != (j * 8 - 128) * 0.25f;
    }
    failed |= report(rc == 0 && bad == 0 && planted > 0, "Q8_0 block decodes as worked by hand; a planted wrong scale differs");

    static float x[256], out[256];
    int decoded = 0, rounded = 0;
    for (uint32_t t = 0; t < 256; t++) {
        decoded += magma_dequant_ok(t);
        rounded += magma_act_like_llama_cpu(t, x, out, 256) == 0;
    }
    const int partial = magma_dequant(MAGMA_T_Q8_0, block, y, 31) == -1 && magma_act_like_llama_cpu(MAGMA_T_Q4_K, x, out, 255) == -1 &&
                        magma_act_like_llama_cpu(MAGMA_T_Q8_0, x, out, 33) == -1;
    failed |= report(decoded == 18 && rounded == 18 && !magma_dequant_ok(3) && partial,
                     "decoding and activation rounding take eighteen types, refuse Q4_1 and partial blocks");

    // Q4_0: low nibbles give the first 16 values, high nibbles the next 16, each q - 8 times d; the
    // plant reads the nibbles interleaved (value 2j from the low nibble, 2j + 1 from the high one).
    uint8_t q4[18] = { 0x00, 0x38 };  // d = 0.5
    for (int j = 0; j < 16; j++) q4[2 + j] = (uint8_t)(j | (15 - j) << 4);
    bad = planted = 0;
    const int rc_q4 = magma_dequant(MAGMA_T_Q4_0, q4, y, 32);
    for (int j = 0; j < 16; j++) {
        bad += y[j] != (j - 8) * 0.5f || y[j + 16] != (7 - j) * 0.5f;
        planted += y[2 * (j / 2) + (j & 1)] != ((j & 1) ? (7 - j / 2) : (j / 2 - 8)) * 0.5f;
    }
    failed |= report(rc_q4 == 0 && bad == 0 && planted > 0, "Q4_0 block decodes as worked by hand; a planted interleaved order differs");

    // Q2_K: the hash is of the values llama.cpp's dequantize_row_q2_K gives for these four blocks; the
    // plant exchanges a block's first two scale bytes.
    uint8_t q2[4 * 84];
    static float y2[4 * 256];
    uint32_t u = 1;
    for (size_t i = 0; i < sizeof q2; i++) {
        u = u * 1103515245u + 12345u;
        q2[i] = (uint8_t)(u >> 16);
    }
    for (int i = 0; i < 4; i++) {
        const _Float16 d[2] = { (_Float16)((i * 37 - 300) / 4096.0f), (_Float16)(i * 91 / 2048.0f) };
        memcpy(q2 + 84 * i + 80, d, sizeof d);
    }
    const int rc_q2 = magma_dequant(MAGMA_T_Q2_K, q2, y2, 4 * 256);
    const int q2_ok = magma_fnv64(y2, sizeof y2) == 0x7f12b84da185a9abull;
    const uint8_t first = q2[0];
    q2[0] = q2[1];
    q2[1] = first;
    const int rc_q2p = magma_dequant(MAGMA_T_Q2_K, q2, y2, 4 * 256);
    failed |= report(rc_q2 == 0 && q2_ok && rc_q2p == 0 && magma_fnv64(y2, sizeof y2) != 0x7f12b84da185a9abull,
                     "Q2_K blocks decode to llama.cpp's values; two exchanged scales differ");

    // IQ4_NL: low nibbles give the first 16 values, high nibbles the next 16, both through the
    // non-linear table (ggml-common.h kvalues_iq4nl); a linear table (q - 8) * 16 is the plant.
    static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    uint8_t nl[18] = { 0x00, 0x38 };  // d = 0.5
    for (int j = 0; j < 16; j++) nl[2 + j] = (uint8_t)(j | (15 - j) << 4);
    bad = planted = 0;
    const int rc_nl = magma_dequant(MAGMA_T_IQ4_NL, nl, y, 32);
    for (int j = 0; j < 16; j++) {
        bad += y[j] != kv[j] * 0.5f || y[j + 16] != kv[15 - j] * 0.5f;
        planted += y[j] != (j - 8) * 16 * 0.5f;
    }
    // BF16 is the top half of a float: 0x3fc0 is 1.5, 0xc080 is -4.
    const uint8_t b16[4] = { 0xc0, 0x3f, 0x80, 0xc0 };
    const int rc_b16 = magma_dequant(MAGMA_T_BF16, b16, out, 2);
    failed |= report(rc_nl == 0 && bad == 0 && planted > 0 && rc_b16 == 0 && out[0] == 1.5f && out[1] == -4.0f,
                     "IQ4_NL block and BF16 values decode as worked by hand; a planted linear table differs");

    // F32 to BF16 (the routers' copies): 1.5 is exact; 1 + 2^-8 and 1 + 3 * 2^-8 sit halfway and
    // go to the even neighbour, 0x3f80 and 0x3f82; 1 + 2^-8 + 2^-20 goes up, 0x3f81. FLT_MAX, which
    // rounds to infinity, and a NaN are refused. The plant: truncation keeps 0x3f81 for the third.
    const uint32_t f32b[6] = { 0x3fc00000, 0x3f808000, 0x3f818000, 0x3f808008, 0x7f7fffff, 0x7fc00000 };
    const uint16_t want16[4] = { 0x3fc0, 0x3f80, 0x3f82, 0x3f81 };
    uint16_t got16[4];
    char why[128];
    const int64_t n_inexact = magma_f32_to_bf16(f32b, 4, got16, why, sizeof why);
    bad = 0;
    for (int i = 0; i < 4; i++) bad += got16[i] != want16[i];
    failed |= report(n_inexact == 3 && bad == 0 && magma_f32_to_bf16(f32b + 4, 1, got16, why, sizeof why) < 0 &&
                         magma_f32_to_bf16(f32b + 5, 1, got16, why, sizeof why) < 0 &&
                         (uint16_t)(f32b[2] >> 16) != want16[2],
                     "F32 to BF16 rounds to nearest, ties to even, as worked by hand, counts 3 of 4 inexact, refuses "
                     "FLT_MAX and a NaN; planted truncation differs");

    // The reference product decodes each row into float[MAGMA_REF_MAX_ROW]; a longer row from a
    // crafted file must be refused, not written past it.
    static float w[MAGMA_REF_MAX_ROW + 1], v[MAGMA_REF_MAX_ROW + 1];
    for (int i = 0; i <= MAGMA_REF_MAX_ROW; i++) w[i] = v[i] = 1.0f;
    const uint8_t *wb = (const uint8_t *)w;
    float full = 0, too_long = -1, q4_1 = -1, part = -1;
    const int rc_full = magma_ref_matvec(MAGMA_T_F32, wb, sizeof w, MAGMA_REF_MAX_ROW, 1, v, &full);
    const int rc_long = magma_ref_matvec(MAGMA_T_F32, wb, sizeof w, MAGMA_REF_MAX_ROW + 1, 1, v, &too_long);
    const int rc_q4_1 = magma_ref_matvec(3, wb, sizeof w, 32, 1, v, &q4_1);  // Q4_1, not decoded
    const int rc_part = magma_ref_matvec(MAGMA_T_Q8_0, wb, sizeof w, 33, 1, v, &part);
    failed |= report(rc_full == 0 && full == MAGMA_REF_MAX_ROW && rc_long == -1 && too_long == -1 && rc_q4_1 == -1 &&
                         q4_1 == -1 && rc_part == -1 && part == -1,
                     "reference product takes rows up to its buffer, refuses longer rows, Q4_1 and partial blocks");
    const magma_tensor fits = { .n_dims = 1, .ne = { MAGMA_REF_MAX_ROW, 1, 1, 1 }, .type = MAGMA_T_F32 };
    const magma_tensor one_row = { .n_dims = 1, .ne = { MAGMA_REF_MAX_ROW + 1, 1, 1, 1 }, .type = MAGMA_T_F32 };
    const magma_tensor rows2 = { .n_dims = 2, .ne = { MAGMA_REF_MAX_ROW + 1, 2, 1, 1 }, .type = MAGMA_T_F32 };
    failed |= report(magma_ref_tensor_ok(&fits) && !magma_ref_tensor_ok(&one_row) && !magma_ref_tensor_ok(&rows2),
                     "reference takes tensors with rows up to its buffer, refuses a longer row in a matrix of one or two");
    return failed;
}

// The GPU's 8x8 simdgroup product with A in half, B and C in float, as the register tile runs it,
// must add its 8 products as an fma chain from C in order: kernel_mul_rt1 (rtile.metal) reproduces
// the tile's bits on that ground. Values: A the tile's codes 1 + q / 64, B and C
// uniform in [-1, 1) scaled by 2^-8 to 2^7, half of C zero (a chain's start).
static uint64_t mma_rng(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static float mma_val(uint64_t *s) {
    const uint64_t r = mma_rng(s);
    const float u = (float)(r >> 40) / (float)(1u << 24) * 2.0f - 1.0f;
    return ldexpf(u, (int)((r >> 8) & 15) - 8);
}
static int test_mma(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL simdgroup product: %s\n", err);
        return 1;
    }
    const uint32_t n = 4096;
    magma_buf *bufs[4] = {magma_buf_new(gpu, n * 64 * sizeof(_Float16)), magma_buf_new(gpu, n * 64 * sizeof(float)),
                          magma_buf_new(gpu, n * 64 * sizeof(float)), magma_buf_new(gpu, n * 64 * sizeof(float))};
    _Float16 *a = magma_buf_ptr(bufs[0]);
    float *b = magma_buf_ptr(bufs[1]), *c = magma_buf_ptr(bufs[2]), *d = magma_buf_ptr(bufs[3]);
    uint64_t s = 1;
    for (uint32_t i = 0; i < n * 64; i++) {
        a[i] = (_Float16)(1.0f + (float)(mma_rng(&s) & 63) / 64.0f);
        b[i] = mma_val(&s);
        c[i] = (i & 1) ? 0.0f : mma_val(&s);
        d[i] = NAN;
    }
    int failed = 1;
    if (magma_gpu_run(gpu, "selftest_mma", bufs, 4, &n, sizeof n, (size_t)n * 32, err, sizeof err) != 0) {
        printf("FAIL simdgroup product run: %s\n", err);
    } else {
        // the order kernel_mul_rt1 relies on, and a planted one (8 to 1) that must differ
        size_t bad = 0, planted = 0;
        for (uint32_t e = 0; e < n * 64; e++) {
            const uint32_t cs = e / 64, m = (e / 8) % 8, col = e % 8;
            float up = c[e], down = c[e];
            for (int k = 0; k < 8; k++) {
                up = fmaf((float)a[cs * 64 + m * 8 + k], b[cs * 64 + k * 8 + col], up);
                down = fmaf((float)a[cs * 64 + m * 8 + 7 - k], b[cs * 64 + (7 - k) * 8 + col], down);
            }
            bad += memcmp(&up, &d[e], sizeof up) != 0;
            planted += memcmp(&down, &d[e], sizeof down) != 0;
        }
        failed = bad != 0 || planted == 0;
        printf("%s simdgroup product (half by float) as an fma chain from the accumulator, products 1 to 8: %zu of "
               "%u values differ; the planted order 8 to 1 differs in %zu\n",
               failed ? "FAIL" : "ok", bad, n * 64, planted);
    }
    for (int i = 0; i < 4; i++) magma_buf_free(bufs[i]);
    magma_gpu_close(gpu);
    return failed;
}

typedef struct {
    magma_buf *buf;
    long before, after;
} ptr_reads;

// Reads a buffer's contents pointer as the streaming service does, from a thread with no pool.
static void *read_ptrs(void *arg) {
    ptr_reads *r = arg;
    r->before = magma_buf_retains(r->buf);
    for (int i = 0; i < 1000; i++) {
        void *volatile p = magma_buf_ptr(r->buf);
        (void)p;
    }
    r->after = magma_buf_retains(r->buf);
    return NULL;
}

static size_t mismatches(const float *got, const float *a, const float *b, size_t n, float scale) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++)
        if (got[i] != a[i] + scale * b[i]) bad++;
    return bad;
}

// One kernel on the GPU against the CPU, bit for bit; a planted wrong reference must differ.
static int test_gpu(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL gpu: %s\n", err);
        return 1;
    }
    const uint32_t n = 1u << 20;
    magma_buf *bufs[3] = { magma_buf_new(gpu, n * sizeof(float)), magma_buf_new(gpu, n * sizeof(float)),
                         magma_buf_new(gpu, n * sizeof(float)) };
    int failed = 1;
    if (bufs[0] && bufs[1] && bufs[2]) {
        float *a = magma_buf_ptr(bufs[0]), *b = magma_buf_ptr(bufs[1]), *c = magma_buf_ptr(bufs[2]);
        for (uint32_t i = 0; i < n; i++) {
            a[i] = (float)i * 0.37f - 1000.0f;
            // Same magnitude as a, so that b changes almost every output and a planted error shows.
            b[i] = 0.5f + (float)(i % 4093) * 0.125f;
            c[i] = -1.0f;
        }
        if (magma_gpu_run(gpu, "selftest_axpy", bufs, 3, &n, sizeof n, n, err, sizeof err) != 0) {
            printf("FAIL gpu run: %s\n", err);
        } else {
            size_t bad = mismatches(c, a, b, n, 2.0f);
            size_t planted = mismatches(c, a, b, n, 1.0f);
            failed = bad != 0 || planted == 0;
            printf("%s gpu kernel on %s: %zu of %u values differ from the CPU; a planted wrong reference "
                   "differs in %zu\n", failed ? "FAIL" : "ok", magma_gpu_name(gpu), bad, n, planted);
        }
        // A read through Metal's contents message retains and autoreleases the buffer: on the
        // streaming thread, which has no pool, the releases pile up for the whole run and all come
        // due at its exit, one object at a time.
        ptr_reads r = { .buf = bufs[0] };
        pthread_t t;
        const int started = pthread_create(&t, NULL, read_ptrs, &r) == 0;
        if (started) pthread_join(t, NULL);
        const int ptr_bad = !started || r.after != r.before;
        printf("%s buffer contents read 1000 times from a thread with no autorelease pool: retain count %ld, then "
               "%ld\n", ptr_bad ? "FAIL" : "ok", r.before, r.after);
        failed |= ptr_bad;
    } else {
        printf("FAIL gpu: buffer allocation\n");
    }
    for (int i = 0; i < 3; i++) magma_buf_free(bufs[i]);
    magma_gpu_close(gpu);
    return failed;
}

// Dispatch timing (magma_gpu_time_dispatches): in one timed batch, axpy over n/16 floats, over n,
// then over n/16 again. The times must come back as two entries, 2 calls and 1, with no invalid
// stamp; the large grid's call must take over 4 times the small one's (16 times the bytes); their
// sum must fit in the batch's GPU span; the outputs must stay exact. A planted defect, the two
// entries' times swapped, must fail the ratio.
static int test_timing(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL timing: %s\n", err);
        return 1;
    }
    const uint32_t n = 1u << 24, small = n / 16;
    magma_buf *bufs[3] = { magma_buf_new(gpu, n * sizeof(float)), magma_buf_new(gpu, n * sizeof(float)),
                         magma_buf_new(gpu, n * sizeof(float)) };
    int failed = 1;
    magma_batch *bt = NULL;
    if (!bufs[0] || !bufs[1] || !bufs[2]) {
        printf("FAIL timing: buffer allocation\n");
    } else if (magma_gpu_time_dispatches(gpu, 1, err, sizeof err) != 0) {
        printf("FAIL timing: %s\n", err);
    } else if (!(bt = magma_batch_begin(gpu))) {
        printf("FAIL timing: out of memory\n");
    } else {
        float *a = magma_buf_ptr(bufs[0]), *b = magma_buf_ptr(bufs[1]), *c = magma_buf_ptr(bufs[2]);
        for (uint32_t i = 0; i < n; i++) {
            a[i] = (float)(i % 65521) * 0.37f - 1000.0f;
            b[i] = 0.5f + (float)(i % 4093) * 0.125f;
            c[i] = -1.0f;
        }
        const magma_arg args[3] = { { bufs[0], 0 }, { bufs[1], 0 }, { bufs[2], 0 } };
        const uint32_t counts[3] = { small, n, small };
        int rc = 0;
        for (int k = 0; k < 3 && !rc; k++) {
            const magma_dispatch d = { .kernel = "selftest_axpy", .consts = &counts[k], .consts_len = sizeof counts[k],
                                     .args = args, .n_args = 3, .grid = { counts[k], 1, 1 },
                                     .group = { 256, 1, 1 }, .per_thread = 1 };
            rc = magma_batch_add(bt, &d, err, sizeof err);
        }
        double start[MAGMA_BATCH_MAX_SEGMENTS], end[MAGMA_BATCH_MAX_SEGMENTS];
        uint32_t n_seg = 0;
        const int rc_end = magma_batch_end_timed(bt, start, end, &n_seg, NULL, err, sizeof err);
        magma_kernel_time t[MAGMA_TIMING_KEYS];
        uint64_t bad = 0;
        double rate = 0;
        const uint32_t n_t = rc || rc_end ? 0 : magma_gpu_kernel_times(gpu, t, &bad, &rate);
        if (rc || rc_end) {
            printf("FAIL timing: %s\n", err);
        } else if (n_t != 2 || t[0].calls != 2 || t[1].calls != 1 || t[0].grid[0] != small || t[1].grid[0] != n ||
                   bad != 0) {
            printf("FAIL timing: %u entries, calls %llu and %llu, %llu invalid stamps\n", n_t,
                   n_t > 0 ? (unsigned long long)t[0].calls : 0ull, n_t > 1 ? (unsigned long long)t[1].calls : 0ull,
                   (unsigned long long)bad);
        } else {
            const double per_small = t[0].seconds / 2, per_large = t[1].seconds;
            const double sum = t[0].seconds + t[1].seconds, span = end[n_seg - 1];
            const size_t wrong = mismatches(c, a, b, n, 2.0f);
            const int planted = per_small > 4 * per_large;  // the swapped times, checked by the same rule
            failed = !(per_large > 4 * per_small) || sum > span * 1.001 || wrong != 0 || planted;
            printf("%s dispatch timing: axpy over %u floats %.1f us a call, over %u floats %.1f us; sum %.1f us in a "
                   "GPU span of %.1f us; GPU clock %.4g ticks a second; %zu outputs wrong; the swapped times %s\n",
                   failed ? "FAIL" : "ok", small, per_small * 1e6, n, per_large * 1e6, sum * 1e6, span * 1e6, rate,
                   wrong, planted ? "pass the ratio" : "fail the ratio");
        }
        if (magma_gpu_time_dispatches(gpu, 0, err, sizeof err) != 0) {
            printf("FAIL timing off: %s\n", err);
            failed = 1;
        }
    }
    for (int i = 0; i < 3; i++) magma_buf_free(bufs[i]);
    magma_gpu_close(gpu);
    return failed;
}

// magma_fwd_guess_take: of a layer's guesses, most routed first, a micro-batch reads
// ahead those expected to be routed at least once, and only when they fill a staging set. With a
// set of 6 slots a full micro-batch after a full one takes every guess, 256 tokens after 512 the
// ones with 2 routes or more, 76 after 512 the ones with 7 or more, and nothing is taken with no
// micro-batch before or from the 5 guesses of a layer that staged less than the set. Two planted
// defects: the rule with no scaling by the tokens must take more than the 76 tokens do, and the
// rule with no set to fill (a set of 5 slots) must take the 5 guesses.
static int test_guess_take(void) {
    const uint32_t routes[6] = { 40, 9, 7, 6, 2, 1 };
    const uint32_t full = magma_fwd_guess_take(routes, 6, 6, 512, 512), half = magma_fwd_guess_take(routes, 6, 6, 256, 512);
    const uint32_t tail = magma_fwd_guess_take(routes, 6, 6, 76, 512), none = magma_fwd_guess_take(routes, 6, 6, 76, 0);
    const uint32_t empty = magma_fwd_guess_take(routes, 0, 6, 512, 512), few = magma_fwd_guess_take(routes, 5, 6, 512, 512);
    const uint32_t ungated = magma_fwd_guess_take(routes, 5, 5, 512, 512);
    uint32_t planted = 0;
    while (planted < 6 && routes[planted] >= 1) planted++;
    const int failed = full != 6 || half != 5 || tail != 3 || none != 0 || empty != 0 || few != 0 || ungated != 5 ||
                       planted == tail;
    printf("%s guess take: of 6 guesses with 40, 9, 7, 6, 2 and 1 routes in 512 tokens and a set of 6 slots, %u read "
           "ahead for 512 tokens, %u for 256, %u for 76, %u with no micro-batch before, %u of no guesses, %u of the "
           "first 5 alone; the rule with no scaling takes %u for 76, the rule with no set to fill %u of the 5\n",
           failed ? "FAIL" : "ok", full, half, tail, none, empty, few, planted, ungated);
    return failed;
}

// magma_fwd_ahead_fit_check and magma_fnv64: a header of a
// read-ahead matrices file is taken only for its own version, shape and model key. The hash must
// give FNV-1a's published values for the empty string and "a". Six planted defects, each one
// field of a good header changed (the magic, the version, the layers, the experts, n_embd, the
// key): every one must be refused.
static int test_ahead_fit_header(void) {
    const uint32_t shape[4] = {MAGMA_AHEAD_FIT_VERSION, 40, 256, 2048};
    const uint64_t key = magma_fnv64("magma", 5);
    uint8_t good[MAGMA_AHEAD_FIT_HEADER];
    char err[256];
    memcpy(good, "MAGMAAHD", 8);
    memcpy(good + 8, shape, sizeof shape);
    memcpy(good + 24, &key, sizeof key);
    const int hash_ok = magma_fnv64("", 0) == 0xcbf29ce484222325ull && magma_fnv64("a", 1) == 0xaf63dc4c8601ec8cull;
    const int taken = magma_fwd_ahead_fit_check(good, 40, 256, 2048, key, err, sizeof err) == 0;
    const size_t field[6] = {0, 8, 12, 16, 20, 24};
    int refused = 0;
    for (int i = 0; i < 6; i++) {
        uint8_t bad[MAGMA_AHEAD_FIT_HEADER];
        memcpy(bad, good, sizeof bad);
        bad[field[i]] ^= 1;
        refused += magma_fwd_ahead_fit_check(bad, 40, 256, 2048, key, err, sizeof err) != 0;
    }
    const int failed = !hash_ok || !taken || refused != 6;
    printf("%s read-ahead matrices header: FNV-1a 64 of \"\" and \"a\" %s, a good header %s, %d of 6 headers with one "
           "field changed refused\n", failed ? "FAIL" : "ok", hash_ok ? "as published" : "wrong",
           taken ? "taken" : "refused", refused);
    return failed;
}

// The prompt states' checksum: CRC-32C's published check value, the hardware
// path against a bitwise one over every length and alignment of a buffer, and chaining. A planted
// defect, one flipped bit, must change the checksum.
static uint32_t crc32c_bitwise(const uint8_t *p, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++) crc = crc >> 1 ^ (0x82F63B78u & -(crc & 1));
    }
    return ~crc;
}

static int test_states_crc(void) {
    uint8_t buf[67];
    for (size_t i = 0; i < sizeof buf; i++) buf[i] = (uint8_t)(i * 131 + 7);
    const int check = magma_crc32c(0, "123456789", 9) == 0xE3069283u;
    int agree = 1, chained = 1;
    for (size_t at = 0; at < 8; at++)
        for (size_t n = 0; at + n <= sizeof buf; n++) {
            agree &= magma_crc32c(0, buf + at, n) == crc32c_bitwise(buf + at, n);
            const size_t half = n / 2;
            chained &= magma_crc32c(magma_crc32c(0, buf + at, half), buf + at + half, n - half) == magma_crc32c(0, buf + at, n);
        }
    const uint32_t before = magma_crc32c(0, buf, sizeof buf);
    buf[40] ^= 4;
    const int planted = magma_crc32c(0, buf, sizeof buf) != before;
    const int failed = !check || !agree || !chained || !planted;
    printf("%s prompt states' CRC-32C: check value %s, hardware and bitwise %s over every length and alignment, "
           "chaining %s, one flipped bit %s\n", failed ? "FAIL" : "ok", check ? "as published" : "wrong",
           agree ? "agree" : "differ", chained ? "holds" : "broken", planted ? "caught" : "missed");
    return failed;
}

// A prompt state of a made-up forward: a fixed part of two pieces, one of odd length, and rows of two
// arrays, one a position and one every fourth. The hand stops before part `stop` of its second pass.
enum { FAKE_POS = 3000, FAKE_FIXED = 5003, FAKE_ROW = 48, FAKE_POOL = 16 };
typedef struct {
    uint8_t fixed[FAKE_FIXED], rows[FAKE_POS * FAKE_ROW], pool[FAKE_POS / 4 * FAKE_POOL];
} fake_state;
typedef struct {
    fake_state *s;
    uint32_t n_pos, stop, passes;
} fake_src;

static int fake_hand(void *src, magma_fwd_state_io io, void *ctx) {
    fake_src *f = src;
    f->passes++;
    const uint32_t each = MAGMA_FWD_STATE_ROWS, parts = magma_fwd_state_parts(&(magma_fwd_state_pos){.n_pos = f->n_pos});
    for (uint32_t i = 0; i < parts; i++) {
        if (f->stop && f->passes == 2 && i == f->stop) return -1;
        struct iovec v[2];
        uint64_t room = MAGMA_FWD_STATE_PAGE;
        if (i == 0) {
            v[0] = (struct iovec){f->s->fixed, 1001};
            v[1] = (struct iovec){f->s->fixed + 1001, FAKE_FIXED - 1001};
        } else {
            const uint32_t from = (i - 1) * each, to = from + each < f->n_pos ? from + each : f->n_pos;
            v[0] = (struct iovec){f->s->rows + from * FAKE_ROW, (to - from) * FAKE_ROW};
            v[1] = (struct iovec){f->s->pool + from / 4 * FAKE_POOL, (to / 4 - from / 4) * FAKE_POOL};
            room = each * FAKE_ROW + each / 4 * FAKE_POOL;
        }
        const magma_fwd_state_part p = {.i = i, .room = room, .v = v, .n = v[1].iov_len ? 2 : 1};
        if (io(ctx, &p) != 0) return -1;
    }
    return 0;
}

static magma_states_head fake_head(uint32_t n_pos) {
    const uint32_t each = MAGMA_FWD_STATE_ROWS, last = (n_pos - 1) / each, rows = n_pos - last * each;
    return (magma_states_head){.version = MAGMA_FWD_STATE_VERSION, .key = 7, .n_pos = n_pos, .n_parts = last + 2,
                               .span = MAGMA_FWD_STATE_PAGE + (uint64_t)last * (each * FAKE_ROW + each / 4 * FAKE_POOL) +
                                       rows * FAKE_ROW + rows / 4 * FAKE_POOL};
}

// Whether the file at path is the state of s's first n_pos positions with this head of ids; else why.
static const char *fake_read(const char *path, const fake_state *s, const uint32_t *ids, uint32_t n_pos) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return "no file";
    fake_state *got = calloc(1, sizeof *got);
    uint32_t *head = NULL;
    uint64_t *sums = NULL;
    int damaged;
    magma_states_head h;
    const char *why = got ? magma_states_file_head(fd, &h) : "out of memory";
    if (!why && h.n_pos != n_pos) why = "other positions";
    if (!why) why = magma_states_file_tail(fd, &h, &sums, &head, &damaged);
    fake_src src = {.s = got, .n_pos = n_pos};
    if (!why) why = magma_states_file_parts(fd, sums, fake_hand, &src);
    if (!why && (memcmp(head, ids, n_pos * sizeof *ids) != 0 || memcmp(got->fixed, s->fixed, sizeof got->fixed) != 0 ||
                 memcmp(got->rows, s->rows, n_pos * FAKE_ROW) != 0 || memcmp(got->pool, s->pool, n_pos / 4 * FAKE_POOL) != 0))
        why = "other bytes";
    free(head);
    free(sums);
    free(got);
    close(fd);
    return why;
}

// The prompt states' files, on a made-up state: one written whole, one that goes on from it and one cut
// back and changed by a bit in the middle write the parts that changed and no more, and each reads back
// the same with the file it started from untouched; a write that stops half-way leaves no file; a
// flipped bit in each kind of byte and a cut file are refused.
static int test_states_file(void) {
    const char *tmp = getenv("TMPDIR");
    char dir[1024], a[1100], b[1100], c[1100], d[1200], err[512];
    snprintf(dir, sizeof dir, "%s/magma-states-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    fake_state *s = malloc(sizeof *s), *cut = malloc(sizeof *cut);
    uint32_t ids[FAKE_POS];
    if (!s || !cut || !mkdtemp(dir)) {
        free(s);
        free(cut);
        return report(0, "prompt states' files: memory and a temporary directory");
    }
    snprintf(a, sizeof a, "%s/a", dir);
    snprintf(b, sizeof b, "%s/b", dir);
    snprintf(c, sizeof c, "%s/c", dir);
    for (size_t i = 0; i < sizeof *s; i++) ((uint8_t *)s)[i] = (uint8_t)(i * 2654435761u >> 13);
    for (uint32_t i = 0; i < FAKE_POS; i++) ids[i] = i * 7919u;
    enum { N_A = 1300, N_B = 1900, N_C = 1500 };  // 3, 4 and 3 parts of rows, the last ones not full
    const uint64_t part = MAGMA_FWD_STATE_ROWS * FAKE_ROW + MAGMA_FWD_STATE_ROWS / 4 * FAKE_POOL,
                   more = MAGMA_FWD_STATE_PAGE + FAKE_FIXED;
    uint64_t sums[3][8], wrote = 0;
    const magma_states_base none = {0}, from_a = {a, sums[0], 4}, from_b = {b, sums[1], 5};
    magma_states_head h = fake_head(N_A);
    fake_src src = {.s = s, .n_pos = N_A};
    const char *why = NULL;
    int ok = magma_states_file_write(a, &none, &h, ids, fake_hand, &src, sums[0], &wrote, err, sizeof err) == 0 &&
             wrote == more + 2 * part + (N_A - 1024) * (FAKE_ROW + FAKE_POOL / 4) + 4 * 8 + N_A * 4 &&
             !(why = fake_read(a, s, ids, N_A));
    snprintf(d, sizeof d, "%s/clone", dir);
    const int clones = clonefile(a, d, 0) == 0;
    unlink(d);
    // On to N_B: another fixed part, the third part of rows filled, a fourth.
    s->fixed[9] ^= 1;
    h = fake_head(N_B);
    src = (fake_src){.s = s, .n_pos = N_B};
    ok = ok && magma_states_file_write(b, &from_a, &h, ids, fake_hand, &src, sums[1], &wrote, err, sizeof err) == 0 &&
         wrote == more + (clones ? 1 : 3) * part + (N_B - 1536) * (FAKE_ROW + FAKE_POOL / 4) + 5 * 8 + N_B * 4 &&
         !(why = fake_read(b, s, ids, N_B));
    s->fixed[9] ^= 1;
    ok = ok && !(why = fake_read(a, s, ids, N_A));
    s->fixed[9] ^= 1;
    // Back to N_C with one bit of position 700 changed.
    memcpy(cut, s, sizeof *s);
    cut->rows[700 * FAKE_ROW + 5] ^= 16;
    h = fake_head(N_C);
    src = (fake_src){.s = cut, .n_pos = N_C};
    ok = ok && magma_states_file_write(c, &from_b, &h, ids, fake_hand, &src, sums[2], &wrote, err, sizeof err) == 0 &&
         wrote == more - (clones ? FAKE_FIXED : 0) + (clones ? 1 : 2) * part + (N_C - 1024) * (FAKE_ROW + FAKE_POOL / 4) +
                      4 * 8 + N_C * 4 &&
         !(why = fake_read(c, cut, ids, N_C)) && !(why = fake_read(b, s, ids, N_B));
    char line[256];
    snprintf(line, sizeof line, "prompt states' files: written whole, gone on and cut back %s, read back the same%s%s",
             clones ? "in the changed parts" : "whole, on a disk without clones", why ? ": " : "", why ? why : "");
    int failed = report(ok, line);
    // A write that stops after the changed part, over the file it goes on from.
    unlink(c);
    src = (fake_src){.s = cut, .n_pos = N_C, .stop = 3};
    ok = magma_states_file_write(b, &from_b, &h, ids, fake_hand, &src, sums[2], &wrote, err, sizeof err) == -1 &&
         strcmp(err, "stopped") == 0 && !(why = fake_read(b, s, ids, N_B));
    snprintf(d, sizeof d, "%s.tmp", b);
    ok = ok && access(d, F_OK) != 0;
    const uint64_t end = magma_states_file_size(&(magma_states_head){.n_pos = N_A, .n_parts = 4, .span = fake_head(N_A).span});
    s->fixed[9] ^= 1;
    const uint64_t at[] = {16, MAGMA_FWD_STATE_PAGE + 10, 2 * MAGMA_FWD_STATE_PAGE + part + 77, end - N_A * 4 - 3, end - 1};
    int refused = 0;
    for (size_t i = 0; i < sizeof at / sizeof *at; i++) {
        const int fd = open(a, O_RDWR);
        uint8_t byte;
        if (fd < 0 || pread(fd, &byte, 1, (off_t)at[i]) != 1) break;
        const uint8_t bad = byte ^ 8;
        if (pwrite(fd, &bad, 1, (off_t)at[i]) == 1) refused += (why = fake_read(a, s, ids, N_A)) && strstr(why, "checksum");
        if (pwrite(fd, &byte, 1, (off_t)at[i]) != 1) refused = -100;
        close(fd);
    }
    ok = ok && refused == 5 && !fake_read(a, s, ids, N_A) && truncate(a, (off_t)end - 1) == 0 && fake_read(a, s, ids, N_A);
    failed |= report(ok, "prompt states' files: a stopped write leaves the earlier file and no other; a flipped bit in "
                         "header, fixed part, rows, checksums or ids and a cut file refused");
    unlink(a);
    unlink(b);
    unlink(c);
    rmdir(dir);
    free(s);
    free(cut);
    return failed;
}

// The use profile's file in a fresh directory: none read as none, a written one
// read back the same, owner-only and with no file beside it; then another model's key, another
// shape, one flipped count and a cut file each refused with its reason and the counts zeroed.
static int test_states_uses(void) {
    enum { NL = 3, NE = 5 };
    const uint64_t key = 0x0123456789abcdefull;
    const char *tmp = getenv("TMPDIR");
    char dir[1024], path[1100], err[512];
    uint32_t w[NL * NE], r[(NL + 1) * NE], zero[(NL + 1) * NE] = {0};  // r has room for the shape of NL + 1
    for (uint32_t i = 0; i < NL * NE; i++) w[i] = i * 7919u + 1;
    memset(r, 0xff, sizeof r);
    snprintf(dir, sizeof dir, "%s/magma-uses-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return report(0, "use profile: a temporary directory");
    snprintf(path, sizeof path, "%s/%016llx.uses", dir, (unsigned long long)key);
    struct stat st;
    int ok = magma_states_uses_read(dir, key, NL, NE, r, err, sizeof err) == 0 &&
             magma_states_uses_write(dir, key, NL, NE, w, err, sizeof err) == 0 &&
             magma_states_uses_read(dir, key, NL, NE, r, err, sizeof err) == 1 && memcmp(r, w, sizeof w) == 0 &&
             stat(path, &st) == 0 && (st.st_mode & 0777) == 0600 &&
             st.st_size == MAGMA_STATES_USES_HEADER + (off_t)sizeof w;
    char beside[1200];
    snprintf(beside, sizeof beside, "%s.tmp", path);
    ok = ok && access(beside, F_OK) != 0;
    int failed = report(ok, "use profile: none read as none, a written one read back the same, owner only, whole");
    int refused = magma_states_uses_read(dir, key ^ 1, NL, NE, r, err, sizeof err) == 0;  // its own file: none
    char other[1100];
    snprintf(other, sizeof other, "%s/%016llx.uses", dir, (unsigned long long)(key ^ 1));
    refused = refused && rename(path, other) == 0 &&
              magma_states_uses_read(dir, key ^ 1, NL, NE, r, err, sizeof err) == -1 && strstr(err, "another model") &&
              memcmp(r, zero, sizeof w) == 0 && rename(other, path) == 0 &&
              magma_states_uses_read(dir, key, NL + 1, NE, r, err, sizeof err) == -1 && strstr(err, "4 and 5");
    FILE *f = fopen(path, "r+b");
    if (f) {  // one count's low byte flipped
        refused = refused && fseek(f, MAGMA_STATES_USES_HEADER + 4 * 5, SEEK_SET) == 0 && fputc(0x5a, f) != EOF;
        fclose(f);
    }
    refused = refused && f && magma_states_uses_read(dir, key, NL, NE, r, err, sizeof err) == -1 &&
              strstr(err, "CRC") && memcmp(r, zero, sizeof w) == 0 &&
              magma_states_uses_write(dir, key, NL, NE, w, err, sizeof err) == 0 &&
              truncate(path, MAGMA_STATES_USES_HEADER + 8) == 0 &&
              magma_states_uses_read(dir, key, NL, NE, r, err, sizeof err) == -1 && strstr(err, "damaged") &&
              memcmp(r, zero, sizeof w) == 0;
    failed |= report(refused, "use profile: another model's, another shape, a flipped count and a cut file refused, "
                              "the counts zeroed");
    unlink(path);
    unlink(other);
    rmdir(dir);
    return failed;
}

// magma_batch_commit and magma_batch_wait: two segments, each an axpy into an output
// of its own, the first closed by magma_batch_flush and the second by magma_batch_commit. After
// magma_batch_wait with 1 behind, the first output must be whole while the batch is still open; with
// 0 behind, the second; the batch must then end as two segments. A dispatch or a flush after the
// commit must be refused and fail its batch. A planted defect, a reference with another factor,
// must differ everywhere.
static int test_commit_wait(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL commit and wait: %s\n", err);
        return 1;
    }
    const uint32_t n = 1u << 22;
    magma_buf *bufs[4] = { magma_buf_new(gpu, n * sizeof(float)), magma_buf_new(gpu, n * sizeof(float)),
                         magma_buf_new(gpu, n * sizeof(float)), magma_buf_new(gpu, n * sizeof(float)) };
    int failed = 1;
    magma_batch *bt = NULL;
    if (!bufs[0] || !bufs[1] || !bufs[2] || !bufs[3] || !(bt = magma_batch_begin(gpu))) {
        printf("FAIL commit and wait: out of memory\n");
    } else {
        float *a = magma_buf_ptr(bufs[0]), *b = magma_buf_ptr(bufs[1]);
        const float *c1 = magma_buf_ptr(bufs[2]), *c2 = magma_buf_ptr(bufs[3]);
        for (uint32_t i = 0; i < n; i++) {
            a[i] = (float)(i % 65521) * 0.37f - 1000.0f;
            b[i] = 0.5f + (float)(i % 4093) * 0.125f;
        }
        memset(magma_buf_ptr(bufs[2]), 0, n * sizeof(float));
        memset(magma_buf_ptr(bufs[3]), 0, n * sizeof(float));
        const magma_arg args1[3] = { { bufs[0], 0 }, { bufs[1], 0 }, { bufs[2], 0 } };
        const magma_arg args2[3] = { { bufs[0], 0 }, { bufs[1], 0 }, { bufs[3], 0 } };
        const magma_dispatch d1 = { .kernel = "selftest_axpy", .consts = &n, .consts_len = sizeof n, .args = args1,
                                  .n_args = 3, .grid = { n, 1, 1 }, .group = { 256, 1, 1 }, .per_thread = 1 };
        magma_dispatch d2 = d1;
        d2.args = args2;
        const int rc = magma_batch_add(bt, &d1, err, sizeof err) || magma_batch_flush(bt, err, sizeof err) ||
                       magma_batch_add(bt, &d2, err, sizeof err) || magma_batch_commit(bt, err, sizeof err);
        magma_batch_wait(bt, 1);
        const size_t first = rc ? n : mismatches(c1, a, b, n, 2.0f);
        magma_batch_wait(bt, 0);
        const size_t second = rc ? n : mismatches(c2, a, b, n, 2.0f), planted = mismatches(c2, a, b, n, 2.5f);
        double start[MAGMA_BATCH_MAX_SEGMENTS], end[MAGMA_BATCH_MAX_SEGMENTS];
        uint32_t n_seg = 0;
        const int rc_end = magma_batch_end_timed(bt, start, end, &n_seg, NULL, err, sizeof err);
        // A batch of its own for each refusal: a refused call fails its batch, which then ends in error.
        int refused = 0;
        for (int k = 0; k < 2; k++) {
            char e2[512];
            magma_batch *b2 = magma_batch_begin(gpu);
            if (!b2) break;
            const int committed = magma_batch_add(b2, &d1, e2, sizeof e2) == 0 && magma_batch_commit(b2, e2, sizeof e2) == 0;
            const int late = k == 0 ? magma_batch_add(b2, &d2, e2, sizeof e2) : magma_batch_flush(b2, e2, sizeof e2);
            refused += committed && late != 0 && magma_batch_end(b2, e2, sizeof e2) != 0;
        }
        failed = rc || rc_end || first != 0 || second != 0 || n_seg != 2 || refused != 2 || planted != n;
        printf("%s commit and wait: %zu of %u values of the first segment missing after the wait behind the "
               "committed one, %zu of the second after the wait for it, %u segments at the end; a dispatch and a "
               "flush after the commit refused (%d of 2); the planted factor differs in %zu\n",
               failed ? "FAIL" : "ok", first, n, second, n_seg, refused, planted);
        if (failed && (rc || rc_end)) printf("     %s\n", err);
    }
    for (int i = 0; i < 4; i++) magma_buf_free(bufs[i]);
    magma_gpu_close(gpu);
    return failed;
}

// b's contents for pause k of test_pause: the dispatch before pause k reads pattern k, the one
// after it pattern k + 1, which the CPU writes during the pause. Neighbouring patterns differ by
// 0.5, so c + 2 b differs by 1, a whole number of ulps at every magnitude c takes here.
static float pause_b(uint32_t k, uint32_t i) { return 0.5f * (float)(k + 1) + (float)(i % 97); }

// selftest_axpy's threads a threadgroup, and the threadgroups the CPU sets at pause k of test_pause's
// last run for the dispatch after it, of the 16 that 4096 values take: none at every sixteenth
// pause, where the dispatch must write nothing; never all of them, the grid as it stands when the
// batch is encoded, and never as many as at the pause before.
enum { AXPY_GROUP = 256 };
static uint32_t pause_groups(uint32_t k) { return (7 * k) % 16; }

// The CPU side of test_pause: at pause k it checks that c_k, written by the dispatch before the
// pause, is complete, writes b's pattern k + 1 for the dispatch after it, and releases the GPU.
typedef struct {
    magma_fence *fence;
    uint32_t first;    // the first pause's value; pause k is at first + 2 k
    uint32_t n_pause;
    const float *a, *c;  // c_k at c + k n
    float *b;
    uint32_t *grid;    // unless NULL, the threadgroups of the dispatch after each pause, written at it
    uint32_t n;
    size_t early;      // values of the c_k not yet written when their pause came
    int timed_out;
    double t_first, t_last;  // when the CPU saw the first pause and released the last
} pause_job;

static void *pause_answer(void *arg) {
    pause_job *P = arg;
    for (uint32_t k = 0; k < P->n_pause; k++) {
        const uint32_t v = P->first + 2 * k;
        const double give_up = now() + 10.0;
        while (magma_fence_reached(P->fence) < v)
            if (now() > give_up) {
                P->timed_out = 1;
                magma_fence_release(P->fence, UINT32_MAX);  // lets go of a pause the GPU reaches later
                return NULL;
            }
        if (k == 0) P->t_first = now();
        const float *ck = P->c + (size_t)k * P->n;
        for (uint32_t i = 0; i < P->n; i++) P->early += ck[i] != P->a[i] + 2.0f * pause_b(k, i);
        for (uint32_t i = 0; i < P->n; i++) P->b[i] = pause_b(k + 1, i);
        if (P->grid) P->grid[0] = pause_groups(k);
        magma_fence_release(P->fence, v + 1);
        P->t_last = now();
    }
    return NULL;
}

static magma_dispatch axpy(const uint32_t *n, const magma_arg *args) {
    return (magma_dispatch){.kernel = "selftest_axpy", .consts = n, .consts_len = sizeof *n, .args = args, .n_args = 3,
                          .grid = {*n, 1, 1}, .group = {AXPY_GROUP, 1, 1}, .per_thread = 1};
}

// One run of test_pause on n floats from a reset fence: for k below n_pause, c_k = a + 2 b, a
// pause, d_k = c_k + 2 b, with a segment boundary before the pause when flush is set. With grid,
// three uint32_t, d_k's dispatch runs on the threadgroups the GPU finds there, which the CPU writes
// at the pause (pause_groups), and the rest of d_k keeps its fill. Fills P and the time from commit
// to end; 0, or -1 with the reason in err.
static int pause_run(magma_gpu *gpu, magma_fence *fence, magma_buf *const buf[4], magma_buf *grid, uint32_t n,
                     uint32_t n_pause, int flush, pause_job *P, double *seconds, char *err, size_t err_len) {
    float *a = magma_buf_ptr(buf[0]), *b = magma_buf_ptr(buf[1]), *c = magma_buf_ptr(buf[2]), *d = magma_buf_ptr(buf[3]);
    for (uint32_t i = 0; i < n; i++) {
        a[i] = (float)i * 0.37f - 1000.0f;
        b[i] = pause_b(0, i);
    }
    for (size_t i = 0; i < (size_t)n_pause * n; i++) c[i] = d[i] = -1.0f;  // never a + 2 b for these a and b
    uint32_t *const groups = grid ? magma_buf_ptr(grid) : NULL;
    if (groups) {
        groups[0] = n / AXPY_GROUP;  // every value, which a grid read when the batch is encoded would run
        groups[1] = groups[2] = 1;
    }
    magma_fence_reset(fence);
    *P = (pause_job){.fence = fence, .first = 1, .n_pause = n_pause, .a = a, .c = c, .b = b, .grid = groups, .n = n};
    pthread_t th;
    if (pthread_create(&th, NULL, pause_answer, P) != 0) {
        snprintf(err, err_len, "no thread");
        return -1;
    }
    magma_batch *bt = magma_batch_begin(gpu);
    int rc = !bt;
    if (!bt) snprintf(err, err_len, "out of memory");
    for (uint32_t k = 0; !rc && k < n_pause; k++) {
        const uint64_t off = (uint64_t)k * n * sizeof(float);
        const magma_arg first[3] = {{buf[0], 0}, {buf[1], 0}, {buf[2], off}},
                      second[3] = {{buf[2], off}, {buf[1], 0}, {buf[3], off}};
        const magma_arg at_pause = {grid, 0};
        const magma_dispatch d1 = axpy(&n, first);
        magma_dispatch d2 = axpy(&n, second);
        if (grid) {
            d2.per_thread = 0;
            d2.grid[0] = n / AXPY_GROUP;
            d2.indirect = &at_pause;
        }
        rc = magma_batch_add(bt, &d1, err, err_len) || (flush && magma_batch_flush(bt, err, err_len)) ||
             magma_batch_pause(bt, fence, P->first + 2 * k, err, err_len) || magma_batch_add(bt, &d2, err, err_len);
    }
    const double t0 = now();
    // A batch that failed before its pauses were committed never reaches them: the thread gives up.
    if (bt) rc |= magma_batch_end(bt, err, err_len);
    *seconds = now() - t0;
    pthread_join(th, NULL);
    return rc ? -1 : 0;
}

// Pauses in a batch (magma_batch_pause): c_k = a + 2 b, a pause, d_k = c_k + 2 b. At
// pause k, c_k must be complete for the CPU, and the b it writes then must be the one the dispatch
// after the pause reads: c_k and d_k against the CPU's values bit for bit, and d_k against the
// planted c_k + 2 b of pattern k, which must differ everywhere. Once on 4M floats with the pause in
// c's command buffer, once in the next one (magma_batch_flush in between); then 64 pauses on 4096
// floats, small enough to stay in the GPU's caches from one dispatch to the next, timed; then the
// same 64 with the dispatch after each pause on a grid read from a buffer (magma_dispatch's
// indirect) that the CPU writes at the pause, other threadgroups at every one: d_k must hold
// c_k + 2 b on those and its fill beyond, which the grid as encoded and the grid of the pause before
// both get wrong. Last, pauses at 0, below the released value and past MAGMA_FENCE_MAX are refused,
// and one just above is taken.
static int test_pause(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL pause: %s\n", err);
        return 1;
    }
    const uint32_t big = 1u << 22, small = 4096, n_small = 64;
    magma_fence *fence = magma_fence_new(gpu);
    magma_buf *buf[4];
    for (int i = 0; i < 4; i++) buf[i] = magma_buf_new(gpu, (size_t)big * sizeof(float));  // 64 x 4096 fit as well
    magma_buf *grid = magma_buf_new(gpu, 3 * sizeof(uint32_t));
    int failed = !fence || !buf[0] || !buf[1] || !buf[2] || !buf[3] || !grid;
    if (failed) printf("FAIL pause: out of memory\n");
    static const char *const what[4] = {"in the same command buffer", "in the next command buffer",
                                        "64 times on 4096 values",
                                        "64 times, each writing the grid of the dispatch after it"};
    for (int run = 0; !failed && run < 4; run++) {
        const uint32_t n = run < 2 ? big : small, n_pause = run < 2 ? 1 : n_small;
        const int gridded = run == 3;
        pause_job P;
        double seconds = 0;
        const int rc = pause_run(gpu, fence, buf, gridded ? grid : NULL, n, n_pause, run == 1, &P, &seconds, err,
                                 sizeof err);
        const float *a = magma_buf_ptr(buf[0]), *c = magma_buf_ptr(buf[2]), *d = magma_buf_ptr(buf[3]);
        // planted: the values that tell the dispatch after a pause from one fed what stood before
        // the pause, the old b or, when gridded, the old grid; told: the pauses with such a value.
        size_t bad = 0, planted = 0, told = 0;
        for (uint32_t k = 0; k < n_pause; k++) {
            const uint32_t live = gridded ? AXPY_GROUP * pause_groups(k) : n,
                           stale = !gridded ? n : k ? AXPY_GROUP * pause_groups(k - 1) : n;
            size_t differ = 0;
            for (uint32_t i = 0; i < n; i++) {
                const size_t j = (size_t)k * n + i;
                const float after = c[j] + 2.0f * pause_b(k + 1, i);
                bad += c[j] != a[i] + 2.0f * pause_b(k, i) || d[j] != (i < live ? after : -1.0f);
                differ += gridded ? d[j] != (i < stale ? after : -1.0f) : d[j] != c[j] + 2.0f * pause_b(k, i);
            }
            planted += differ;
            told += differ > 0;
        }
        const size_t total = (size_t)n_pause * n;
        const int fail = rc || P.timed_out || P.early || bad || (gridded ? told != n_pause : planted != total);
        printf("%s pause %s: %zu of %zu values written before a pause missing at it, %zu wrong after the batch; "
               "the dispatch after a pause differs from the planted old %s in %zu",
               fail ? "FAIL" : "ok", what[run], P.early, total, bad, gridded ? "grid" : "input", planted);
        if (gridded) printf(", at %zu of %u pauses", told, n_pause);
        if (run == 2 && !fail)
            printf("; %.3f ms from commit to end, %.1f us per pause between the CPU seeing the first and releasing "
                   "the last", 1e3 * seconds, 1e6 * (P.t_last - P.t_first) / (n_pause - 1));
        printf("%s\n", P.timed_out ? "; the GPU never reached a pause" : "");
        if (rc) printf("  %s\n", err);
        failed |= fail;
    }
    if (!failed) {
        // The fence stands released at 2 n_small: the last run's last pause, 2 n_small - 1, plus one.
        const uint32_t refused_at[3] = {0, 5, MAGMA_FENCE_MAX + 1u}, taken_at = 2 * n_small + 1;
        int refused = 0, taken = 0;
        for (int i = 0; i < 4; i++) {
            magma_batch *bt = magma_batch_begin(gpu);
            if (!bt) break;
            const int rc = magma_batch_pause(bt, fence, i < 3 ? refused_at[i] : taken_at, err, sizeof err);
            if (i < 3) refused += rc != 0;
            if (i == 3) magma_fence_release(fence, taken_at + 1);  // before the commit: the GPU goes straight on
            const int end = magma_batch_end(bt, err, sizeof err);
            if (i == 3) taken = rc == 0 && end == 0 && magma_fence_reached(fence) == taken_at;
        }
        failed = refused != 3 || !taken;
        printf("%s pause refused at 0, below the released value and past MAGMA_FENCE_MAX (%d of 3); taken just above "
               "it, released ahead: %s\n", failed ? "FAIL" : "ok", refused, taken ? "yes" : "no");
    }
    for (int i = 0; i < 4; i++) magma_buf_free(buf[i]);
    magma_buf_free(grid);
    magma_fence_free(fence);
    magma_gpu_close(gpu);
    return failed;
}

// The GPU argmax and its CPU twin on hand-made cases, each with the index worked by hand: ties
// within a thread, across lanes, simdgroups and chunks go to the lower index; NaN never wins and
// all NaN gives 0; -0 ties with +0; infinities order as numbers; the last chunk is partial. The
// launcher refuses no values, partials one int short and a misaligned offset.
static int test_argmax(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL argmax gpu: %s\n", err);
        return 1;
    }
    enum { N = 5000 };  // chunks of 2048, 2048 and 904
    const uint64_t part_bytes = magma_k_argmax_part_bytes(N);
    magma_buf *xb = magma_buf_new(gpu, N * sizeof(float)), *pb = magma_buf_new(gpu, part_bytes + 16),
            *bb = magma_buf_new(gpu, 16);
    int failed = !xb || !pb || !bb;
    // Base values lie in [-30, -10]; each case then sets up to three values.
    const struct {
        const char *name;
        uint32_t n;
        int fill;  // 0: the base values, 1: NaN everywhere, 2: -infinity everywhere
        int n_set;
        uint32_t at[3];
        float v[3];
        uint32_t want;
    } cases[] = {
        {"unique maximum in the partial chunk", N, 0, 1, {4999}, {5}, 4999},
        {"tie within one thread", N, 0, 2, {263, 7}, {5, 5}, 7},
        {"tie across lanes", N, 0, 2, {5, 2}, {5, 5}, 2},
        {"tie across simdgroups", N, 0, 2, {200, 40}, {5, 5}, 40},
        {"tie across chunks", N, 0, 2, {4000, 100}, {5, 5}, 100},
        {"NaN at 0 and 10", N, 0, 3, {0, 10, 2500}, {NAN, NAN, 5}, 2500},
        {"all NaN", N, 1, 0, {0}, {0}, 0},
        {"-0 before +0 as the largest", N, 0, 2, {9, 4}, {0.0f, -0.0f}, 4},
        {"+infinity over a finite maximum", N, 0, 2, {4500, 20}, {INFINITY, 5}, 4500},
        {"one finite value among -infinity", N, 2, 1, {3000}, {-3.0e38f}, 3000},
        {"all -infinity", N, 2, 0, {0}, {0}, 0},
        {"a single value", 1, 0, 1, {0}, {-3}, 0},
    };
    const int n_cases = (int)(sizeof cases / sizeof cases[0]);
    int passed = 0;
    for (int c = 0; !failed && c < n_cases; c++) {
        float *x = magma_buf_ptr(xb);
        for (uint32_t i = 0; i < N; i++)
            x[i] = cases[c].fill == 1 ? NAN : cases[c].fill == 2 ? -INFINITY : -20.0f + 10.0f * sinf(0.37f * (float)i);
        for (int k = 0; k < cases[c].n_set; k++) x[cases[c].at[k]] = cases[c].v[k];
        int32_t *best = magma_buf_ptr(bb);
        best[0] = -1;
        magma_batch *b = magma_batch_begin(gpu);
        const magma_arg X = {xb, 0}, P = {pb, 0}, B = {bb, 0};
        const int rc = !b || magma_k_argmax(b, cases[c].n, X, P, B, err, sizeof err);
        const int rc_end = b ? magma_batch_end(b, err, sizeof err) : -1;
        const uint32_t cpu = magma_argmax(x, cases[c].n);
        if (rc || rc_end || best[0] != (int32_t)cases[c].want || cpu != cases[c].want) {
            printf("FAIL argmax %s: GPU %d, CPU %u, want %u%s%s\n", cases[c].name, best[0], cpu, cases[c].want,
                   rc || rc_end ? ": " : "", rc || rc_end ? err : "");
            failed = 1;
        } else {
            passed++;
        }
    }
    int refused = 0, accepted = 0;
    const int guarded = !failed;
    if (guarded) {
        magma_batch *b = magma_batch_begin(gpu);
        const magma_arg X = {xb, 0}, B = {bb, 0}, misaligned = {pb, 4};
        const magma_arg tight = {pb, 16};  // the buffer holds part_bytes + 16: exactly part_bytes from here
        magma_buf *small = magma_buf_new(gpu, part_bytes - 4);
        const magma_arg too_small = {small, 0};
        if (b && small) {
            refused += magma_k_argmax(b, 0, X, tight, B, err, sizeof err) != 0;
            refused += magma_k_argmax(b, N, X, too_small, B, err, sizeof err) != 0;
            refused += magma_k_argmax(b, N, X, misaligned, B, err, sizeof err) != 0;
        }
        if (b) magma_batch_end(b, err, sizeof err);  // the batch failed on purpose
        if ((b = magma_batch_begin(gpu))) {
            const int rc = magma_k_argmax(b, N, X, tight, B, err, sizeof err);
            accepted = magma_batch_end(b, err, sizeof err) == 0 && rc == 0;
        }
        magma_buf_free(small);
        failed = refused != 3 || !accepted;
    }
    if (guarded)
        printf("%s argmax: %d of %d cases as worked by hand on the GPU and the CPU; no values, partials one int "
               "short and a misaligned offset refused (%d of 3), an exact fit %s\n",
               failed ? "FAIL" : "ok", passed, n_cases, refused, accepted ? "accepted" : "refused");
    else
        printf("FAIL argmax: %d of %d cases as worked by hand; launch guards not run\n", passed, n_cases);
    magma_buf_free(xb);
    magma_buf_free(pb);
    magma_buf_free(bb);
    magma_gpu_close(gpu);
    return failed;
}

// causal_mask: every cell of each row as the host's causal mask had it,
// 0 up to the row's position and -MAXHALF past it, and nothing written past the last row; a chunk of
// a micro-batch at the first sparse position, and a row whose position ends a group of four cells.
static int test_causal_mask(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL causal mask gpu: %s\n", err);
        return 1;
    }
    const struct {
        uint32_t pos, n_tok, n_kv;
    } cases[] = {{0, 5, 64}, {3, 1, 4}, {2050, 300, 2368}};
    const uint16_t guard = 0x1234;
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof cases / sizeof cases[0]; c++) {
        const uint32_t pos = cases[c].pos, n_tok = cases[c].n_tok, n_kv = cases[c].n_kv;
        const uint64_t cells = (uint64_t)n_tok * n_kv, extra = 64;
        magma_buf *mb = magma_buf_new(gpu, (cells + extra) * sizeof(uint16_t));
        if (!mb) {
            printf("FAIL causal mask: out of memory\n");
            failed = 1;
            break;
        }
        uint16_t *raw = magma_buf_ptr(mb);
        for (uint64_t i = 0; i < cells + extra; i++) raw[i] = guard;
        magma_batch *b = magma_batch_begin(gpu);
        int rc = !b || magma_k_causal_mask(b, pos, n_tok, n_kv, (magma_arg){mb, 0}, err, sizeof err);
        if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
        if (rc) {
            printf("FAIL causal mask %u tokens at %u: %s\n", n_tok, pos, err);
            failed = 1;
        }
        const _Float16 *m = magma_buf_ptr(mb);
        for (uint64_t i = 0; !failed && i < cells; i++) {
            const uint32_t t = (uint32_t)(i / n_kv), j = (uint32_t)(i % n_kv);
            const _Float16 want = j <= pos + t ? (_Float16)0.0f : (_Float16)-65504.0f;
            if (memcmp(&m[i], &want, sizeof want) != 0) {
                printf("FAIL causal mask %u tokens at %u: row %u cell %u is %g, want %g\n", n_tok, pos, t, j,
                       (double)m[i], (double)want);
                failed = 1;
            }
        }
        for (uint64_t i = cells; !failed && i < cells + extra; i++)
            if (raw[i] != guard) {
                printf("FAIL causal mask %u tokens at %u: half %llu past the last row written\n", n_tok, pos,
                       (unsigned long long)(i - cells));
                failed = 1;
            }
        if (!failed) printf("ok causal mask: %u tokens from position %u over %u cells\n", n_tok, pos, n_kv);
        magma_buf_free(mb);
    }
    magma_gpu_close(gpu);
    return failed;
}

// magma_k_flash_attn_causal bit for bit against magma_k_causal_mask then magma_k_flash_attn, which finds
// the block flags in the mask: the outputs, and for the matrix kernel the flags, every mask cell it
// reads, and no cell written before the first query's block in the whole groups of rows. Query counts on
// both sides of the matrix kernel's least and of its groups of 8, positions inside, at the end and at the
// start of a block of 64; flags of all three kinds seen.
static int test_flash_causal(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL flash attention's causal mask gpu: %s\n", err);
        return 1;
    }
    enum { HD = 256, NH = 2, ROWS = OP_FLASH_ATTN_EXT_NQPSG, CELLS = OP_FLASH_ATTN_EXT_NCPSG };
    const struct {
        uint32_t pos, n_q, n_kv;
        int mat;
    } cases[] = {{0, 20, 64, 1},   {0, 200, 256, 1},   {63, 24, 128, 1}, {64, 32, 128, 1},
                 {700, 75, 832, 1}, {1000, 24, 1024, 1}, {5, 19, 32, 0},   {7, 1, 32, 0}};
    const uint16_t guard = 0x1234;
    uint64_t seen[3] = {0};
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof cases / sizeof cases[0]; c++) {
        const uint32_t pos = cases[c].pos, n_q = cases[c].n_q, n_kv = cases[c].n_kv;
        const uint64_t cells = (uint64_t)n_q * n_kv, n_y = (uint64_t)n_q * NH * HD, kv_n = (uint64_t)n_kv * HD;
        const uint64_t tmp_len = magma_k_flash_attn_tmp_bytes(n_q, NH);
        magma_buf *qb = magma_buf_new(gpu, n_y * sizeof(float)), *kb = magma_buf_new(gpu, 2 * kv_n * sizeof(uint16_t));
        magma_buf *mb[2], *tb[2], *yb[2];
        int ok = qb && kb;
        for (int i = 0; i < 2; i++) {
            mb[i] = magma_buf_new(gpu, cells * sizeof(uint16_t));
            tb[i] = magma_buf_new(gpu, tmp_len);
            yb[i] = magma_buf_new(gpu, n_y * sizeof(float));
            ok = ok && mb[i] && tb[i] && yb[i];
        }
        if (!ok) {
            printf("FAIL flash attention's causal mask: out of memory\n");
            failed = 1;
        } else {
            float *q = magma_buf_ptr(qb);
            _Float16 *kv = magma_buf_ptr(kb);
            uint32_t r = 1;
            for (uint64_t i = 0; i < n_y; i++) q[i] = (float)((r = r * 1664525u + 1013904223u) >> 16) / 65536.0f - 0.5f;
            for (uint64_t i = 0; i < 2 * kv_n; i++)
                kv[i] = (_Float16)((float)((r = r * 1664525u + 1013904223u) >> 16) / 65536.0f - 0.5f);
            uint16_t *got = magma_buf_ptr(mb[1]);
            const uint16_t *want = magma_buf_ptr(mb[0]);
            for (uint64_t i = 0; i < cells; i++) got[i] = guard;
            const magma_arg qa = {qb, 0}, k = {kb, 0}, v = {kb, kv_n * sizeof(uint16_t)};
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b ||
                     magma_k_causal_mask(b, pos, n_q, n_kv, (magma_arg){mb[0], 0}, err, sizeof err) ||
                     magma_k_flash_attn(b, HD, NH, 1, HD, n_q, n_kv, 0.0625f, qa, k, v, (magma_arg){mb[0], 0},
                                        (magma_arg){tb[0], 0}, (magma_arg){yb[0], 0}, err, sizeof err) ||
                     magma_k_flash_attn_causal(b, HD, NH, 1, HD, n_q, pos, n_kv, 0.0625f, qa, k, v,
                                               (magma_arg){mb[1], 0}, (magma_arg){tb[1], 0}, (magma_arg){yb[1], 0}, err,
                                               sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            if (rc) {
                printf("FAIL flash attention's causal mask, %u queries at %u: %s\n", n_q, pos, err);
                failed = 1;
            }
            uint64_t d_y = 0, d_blk = 0, d_cell = 0, early = 0;
            const uint32_t *ya = magma_buf_ptr(yb[0]), *yc = magma_buf_ptr(yb[1]);
            for (uint64_t i = 0; i < n_y; i++) d_y += ya[i] != yc[i];
            const char *fa = magma_buf_ptr(tb[0]), *fc = magma_buf_ptr(tb[1]);
            for (uint64_t i = 0; i < cells; i++) {
                const uint32_t t = (uint32_t)(i / n_kv), j = (uint32_t)(i % n_kv);
                const uint64_t blk = (uint64_t)(t / ROWS) * (n_kv / CELLS) + j / CELLS;
                if (cases[c].mat && t % ROWS == 0 && j % CELLS == 0) {
                    d_blk += fa[blk] != fc[blk];
                    if (fa[blk] >= 0 && fa[blk] <= 2) seen[(int)fa[blk]]++;
                }
                if (!cases[c].mat || fa[blk] == 1) d_cell += got[i] != want[i];
                else if (t < n_q / ROWS * ROWS && j < pos / CELLS * CELLS) early += got[i] != guard;
            }
            if (!failed && (d_y || d_blk || d_cell || early)) {
                printf("FAIL flash attention's causal mask, %u queries at %u over %u cells: %llu outputs, %llu flags and "
                       "%llu cells read differ, %llu cells written that no block reads\n",
                       n_q, pos, n_kv, (unsigned long long)d_y, (unsigned long long)d_blk, (unsigned long long)d_cell,
                       (unsigned long long)early);
                failed = 1;
            }
        }
        magma_buf_free(qb);
        magma_buf_free(kb);
        for (int i = 0; i < 2; i++) {
            magma_buf_free(mb[i]);
            magma_buf_free(tb[i]);
            magma_buf_free(yb[i]);
        }
    }
    if (!failed)
        failed = report(seen[0] && seen[1] && seen[2],
                        "flash attention's causal mask and block flags from the positions: the mask pass's, 8 shapes");
    magma_gpu_close(gpu);
    return failed;
}

// magma_k_ple_conv against the convolution written out in doubles on the CPU, in batches shorter than its
// history, as long and longer: each residual within 1e-6 of the sizes of its terms, the state left the last
// inputs bit for bit, and the batch the one-token calls bit for bit. With the taps read one position off the
// same bound must fail.
static int test_ple_conv(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL ple_conv gpu: %s\n", err);
        return 1;
    }
    enum { CH = 1000, TAPS = 4, DIL = 3, HIST = (TAPS - 1) * DIL, MAX_TOK = 40 };
    const uint32_t n_toks[] = {1, 2, HIST, HIST + 1, MAX_TOK};
    const uint64_t io = (uint64_t)MAX_TOK * CH, st = (uint64_t)HIST * CH;
    magma_buf *xb = magma_buf_new(gpu, io * sizeof(float)), *wb = magma_buf_new(gpu, CH * TAPS * sizeof(float)),
              *gb = magma_buf_new(gpu, io * sizeof(float)), *sb[2], *rb[2];
    int ok = xb && wb && gb, failed = 0;
    for (int i = 0; i < 2; i++) {
        sb[i] = magma_buf_new(gpu, st * sizeof(float));
        rb[i] = magma_buf_new(gpu, io * sizeof(float));
        ok = ok && sb[i] && rb[i];
    }
    float *hist = malloc((st + io) * sizeof *hist), *res = malloc(io * sizeof *res);  // the inputs in order: state, then x
    if (!ok || !hist || !res) {
        printf("FAIL ple_conv: out of memory\n");
        failed = 1;
    }
    double worst = 0, off = 0;
    for (size_t c = 0; !failed && c < sizeof n_toks / sizeof n_toks[0]; c++) {
        const uint32_t n = n_toks[c];
        const uint64_t vals = (uint64_t)n * CH;
        float *x = magma_buf_ptr(xb), *w = magma_buf_ptr(wb), *g = magma_buf_ptr(gb);
        uint32_t r = 7 + n;
#define NEXT ((float)((r = r * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f)
        for (uint64_t i = 0; i < st + vals; i++) hist[i] = 3.0f * NEXT;
        for (uint64_t i = 0; i < CH * TAPS; i++) w[i] = NEXT;
        for (uint64_t i = 0; i < vals; i++) g[i] = NEXT, res[i] = NEXT;
#undef NEXT
        memcpy(x, hist + st, vals * sizeof *x);
        for (int i = 0; i < 2; i++) {
            memcpy(magma_buf_ptr(sb[i]), hist, st * sizeof(float));
            memcpy(magma_buf_ptr(rb[i]), res, vals * sizeof(float));
        }
        magma_batch *b = magma_batch_begin(gpu);
        int rc = !b || magma_k_ple_conv(b, CH, TAPS, DIL, n, (magma_arg){xb, 0}, (magma_arg){wb, 0}, (magma_arg){sb[0], 0},
                                        (magma_arg){gb, 0}, (magma_arg){rb[0], 0}, err, sizeof err);
        for (uint64_t t = 0; !rc && t < n; t++) {
            const uint64_t at = t * CH * sizeof(float);
            rc = magma_k_ple_conv(b, CH, TAPS, DIL, 1, (magma_arg){xb, at}, (magma_arg){wb, 0}, (magma_arg){sb[1], 0},
                                  (magma_arg){gb, at}, (magma_arg){rb[1], at}, err, sizeof err);
        }
        if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
        if (rc) {
            printf("FAIL ple_conv, %u tokens: %s\n", n, err);
            failed = 1;
            break;
        }
        const float *y = magma_buf_ptr(rb[0]);
        for (uint32_t t = 0; t < n; t++)
            for (uint32_t ch = 0; ch < CH; ch++) {
                double acc[2] = {0, 0}, size = 0;
                for (uint32_t k = 0; k < TAPS; k++) {
                    const uint32_t row = t + k * DIL;  // of hist
                    acc[0] += (double)hist[(uint64_t)row * CH + ch] * w[ch * TAPS + k];
                    acc[1] += (double)hist[(uint64_t)(row ? row - 1 : 0) * CH + ch] * w[ch * TAPS + k];
                    size += fabs((double)hist[(uint64_t)row * CH + ch] * w[ch * TAPS + k]);
                }
                const uint64_t i = (uint64_t)t * CH + ch;
                size += fabs((double)res[i]) + fabs((double)g[i]);
                for (int o = 0; o < 2; o++) {
                    const double e = fabs(y[i] - ((double)res[i] + g[i] + acc[o] / (1 + exp(-acc[o])))) / size;
                    if (o) off = fmax(off, e);
                    else worst = fmax(worst, e);
                }
            }
        if (memcmp(magma_buf_ptr(sb[0]), hist + vals, st * sizeof(float)) ||
            memcmp(magma_buf_ptr(sb[1]), hist + vals, st * sizeof(float))) {
            printf("FAIL ple_conv, %u tokens: the state is not the last %d inputs\n", n, HIST);
            failed = 1;
        } else if (memcmp(y, magma_buf_ptr(rb[1]), vals * sizeof(float))) {
            printf("FAIL ple_conv, %u tokens: the batch and the one-token calls differ\n", n);
            failed = 1;
        }
    }
    if (!failed) {
        printf("%s ple_conv: %.1e at most of its terms' size from the CPU's doubles, %.1e with the taps one position off\n",
               worst < 1e-6 && off > 1e-2 ? "ok" : "FAIL", worst, off);
        failed = !(worst < 1e-6 && off > 1e-2);
    }
    free(hist);
    free(res);
    magma_buf_free(xb);
    magma_buf_free(wb);
    magma_buf_free(gb);
    for (int i = 0; i < 2; i++) {
        magma_buf_free(sb[i]);
        magma_buf_free(rb[i]);
    }
    magma_gpu_close(gpu);
    return failed;
}

// magma_k_rms_norm_gate bit for bit against magma_k_rms_norm then
// magma_k_sigmoid_mul, or magma_k_swiglu with silu, into its own output and in place, with nothing
// written past the rows: the DeltaNet's heads of 128, a row count off the 8 rows a threadgroup, rows
// shorter than a simdgroup's run and the longest.
static int test_rms_norm_gate(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL rms_norm_gate gpu: %s\n", err);
        return 1;
    }
    const struct {
        uint32_t n, rows;
    } cases[] = {{128, 32 * 37}, {100, 9}, {MAGMA_NORM_GATE_MAX, 3}, {20, 1}};
    const float eps = 1e-6f, guard = 1234.5f;
    enum { EXTRA = 64 };
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof cases / sizeof cases[0]; c++) {
        const uint32_t n = cases[c].n, rows = cases[c].rows;
        const uint64_t cnt = (uint64_t)rows * n, bytes = (cnt + EXTRA) * sizeof(float);
        magma_buf *xb = magma_buf_new(gpu, bytes), *wb = magma_buf_new(gpu, n * sizeof(float)),
                  *gb = magma_buf_new(gpu, bytes), *nb = magma_buf_new(gpu, bytes), *rb = magma_buf_new(gpu, bytes),
                  *yb = magma_buf_new(gpu, bytes), *ib = magma_buf_new(gpu, bytes);
        if (!xb || !wb || !gb || !nb || !rb || !yb || !ib) {
            printf("FAIL rms_norm_gate: out of memory\n");
            failed = 1;
        }
        for (int silu = 0; !failed && silu < 2; silu++) {
            float *x = magma_buf_ptr(xb), *w = magma_buf_ptr(wb), *g = magma_buf_ptr(gb), *y = magma_buf_ptr(yb),
                  *in = magma_buf_ptr(ib), *ref = magma_buf_ptr(rb);
            uint32_t s = 0x9e3779b9u + (uint32_t)(c * 2 + silu);
            for (uint64_t i = 0; i < cnt + EXTRA; i++) {
                s = s * 1664525u + 1013904223u;
                x[i] = ((float)(s >> 8) / 16777216.0f - 0.5f) * 6.0f;
                s = s * 1664525u + 1013904223u;
                g[i] = ((float)(s >> 8) / 16777216.0f - 0.5f) * 16.0f;
                in[i] = x[i];
                y[i] = ref[i] = guard;
            }
            for (uint32_t i = 0; i < n; i++) w[i] = 0.5f + (float)i / (float)n;
            const magma_arg xa = {xb, 0}, wa = {wb, 0}, ga = {gb, 0}, na = {nb, 0}, ra = {rb, 0}, ya = {yb, 0},
                            ia = {ib, 0};
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b || magma_k_rms_norm(b, n, rows, eps, xa, wa, na, err, sizeof err) ||
                     (silu ? magma_k_swiglu(b, (uint32_t)cnt, ga, na, ra, err, sizeof err)
                           : magma_k_sigmoid_mul(b, (uint32_t)cnt, 1, (uint32_t)cnt, na, ga, ra, err, sizeof err)) ||
                     magma_k_rms_norm_gate(b, n, rows, eps, silu, xa, wa, ga, ya, err, sizeof err) ||
                     magma_k_rms_norm_gate(b, n, rows, eps, silu, ia, wa, ga, ia, err, sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            if (rc) {
                printf("FAIL rms_norm_gate %u rows of %u: %s\n", rows, n, err);
                failed = 1;
            }
            for (uint64_t i = 0; !failed && i < cnt + EXTRA; i++) {
                const int past = i >= cnt;
                if (memcmp(&y[i], &ref[i], sizeof y[i]) != 0 || memcmp(&in[i], past ? &x[i] : &ref[i], sizeof in[i])) {
                    printf("FAIL rms_norm_gate %u rows of %u (%s): value %llu%s is %.9g, in place %.9g, the two "
                           "launches' %.9g\n",
                           rows, n, silu ? "silu" : "sigmoid", (unsigned long long)i, past ? " past the rows" : "",
                           (double)y[i], (double)in[i], (double)ref[i]);
                    failed = 1;
                }
            }
            if (!failed)
                printf("ok rms_norm_gate %s: %u rows of %u bit for bit the two launches, in place too\n",
                       silu ? "silu" : "sigmoid", rows, n);
        }
        magma_buf_free(xb);
        magma_buf_free(wb);
        magma_buf_free(gb);
        magma_buf_free(nb);
        magma_buf_free(rb);
        magma_buf_free(yb);
        magma_buf_free(ib);
    }
    magma_gpu_close(gpu);
    return failed;
}

// magma_k_conv_l2 bit for bit against magma_k_conv then
// magma_k_l2_norm, outputs and window, the window read from elsewhere in the state's buffer and
// in place, with nothing written past them: the DeltaNet's shape over a token count off the runs,
// batches shorter than the window, the longest window, heads of 32 and 256, none or all normed.
static int test_conv_l2(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL conv_l2 gpu: %s\n", err);
        return 1;
    }
    const struct {
        uint32_t n_ch, head, n_norm, dc, n_tok;
    } cases[] = {{8192, 128, 32, 4, 37}, {8192, 128, 32, 4, 2}, {8192, 128, 32, 4, 1}, {1024, 128, 4, 8, 5},
                 {1024, 128, 8, 8, 40}, {512, 32, 16, 3, 17}, {1024, 256, 0, 4, 20}, {512, 256, 2, 2, 33}};
    const float eps = 1e-6f, guard = 1234.5f;
    enum { EXTRA = 64 };
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof cases / sizeof cases[0]; c++) {
        const uint32_t n_ch = cases[c].n_ch, head = cases[c].head, n_norm = cases[c].n_norm, dc = cases[c].dc,
                       n_tok = cases[c].n_tok;
        const uint64_t io = (uint64_t)n_tok * n_ch, win = (uint64_t)(dc - 1) * n_ch, st = 2 * win + EXTRA;
        magma_buf *xb = magma_buf_new(gpu, io * sizeof(float)), *wb = magma_buf_new(gpu, (uint64_t)n_ch * dc * sizeof(float)),
                  *sb = magma_buf_new(gpu, st * sizeof(float)), *rsb = magma_buf_new(gpu, st * sizeof(float)),
                  *yb = magma_buf_new(gpu, (io + EXTRA) * sizeof(float)),
                  *ryb = magma_buf_new(gpu, (io + EXTRA) * sizeof(float));
        if (!xb || !wb || !sb || !rsb || !yb || !ryb) {
            printf("FAIL conv_l2: out of memory\n");
            failed = 1;
        }
        for (int in_place = 0; !failed && in_place < 2; in_place++) {
            float *x = magma_buf_ptr(xb), *w = magma_buf_ptr(wb), *s = magma_buf_ptr(sb), *rs = magma_buf_ptr(rsb),
                  *y = magma_buf_ptr(yb), *ry = magma_buf_ptr(ryb);
            uint32_t r = 0x85ebca6bu + (uint32_t)(c * 2 + in_place);
#define RND(scale) (r = r * 1664525u + 1013904223u, ((float)(r >> 8) / 16777216.0f - 0.5f) * (scale))
            for (uint64_t i = 0; i < io; i++) x[i] = RND(4.0f);
            for (uint64_t i = 0; i < (uint64_t)n_ch * dc; i++) w[i] = RND(1.5f);
            for (uint64_t i = 0; i < st; i++) s[i] = rs[i] = i < 2 * win ? RND(4.0f) : guard;
            for (uint64_t i = 0; i < io + EXTRA; i++) y[i] = ry[i] = guard;
#undef RND
            // The window read: the state's second window, or the live one itself.
            const uint64_t in_at = in_place ? 0 : win * sizeof(float);
            const magma_arg xa = {xb, 0}, wa = {wb, 0}, sa = {sb, 0}, rsa = {rsb, 0}, ya = {yb, 0}, rya = {ryb, 0},
                            wina = {sb, in_at}, rwina = {rsb, in_at};
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b || magma_k_conv(b, n_ch, dc, n_tok, xa, wa, rwina, rsa, rya, err, sizeof err) ||
                     (n_norm && magma_k_l2_norm(b, head, n_norm, n_tok, n_ch, eps, rya, rya, err, sizeof err)) ||
                     magma_k_conv_l2(b, n_ch, head, n_norm, dc, n_tok, eps, xa, wa, wina, sa, ya, err, sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            if (rc) {
                printf("FAIL conv_l2 %u tokens of %u channels: %s\n", n_tok, n_ch, err);
                failed = 1;
            }
            for (uint64_t i = 0; !failed && i < io + EXTRA; i++) {
                if (memcmp(&y[i], &ry[i], sizeof y[i]) != 0) {
                    printf("FAIL conv_l2 %u tokens of %u channels in heads of %u (%u normed), window %u%s: value "
                           "%llu%s is %.9g, the two launches' %.9g\n",
                           n_tok, n_ch, head, n_norm, dc, in_place ? ", in place" : "", (unsigned long long)i,
                           i >= io ? " past the outputs" : "", (double)y[i], (double)ry[i]);
                    failed = 1;
                }
            }
            for (uint64_t i = 0; !failed && i < st; i++) {
                if (memcmp(&s[i], &rs[i], sizeof s[i]) != 0) {
                    printf("FAIL conv_l2 %u tokens of %u channels, window %u%s: state value %llu%s is %.9g, the two "
                           "launches' %.9g\n",
                           n_tok, n_ch, dc, in_place ? ", in place" : "", (unsigned long long)i,
                           i >= win ? " past the live window" : "", (double)s[i], (double)rs[i]);
                    failed = 1;
                }
            }
            if (!failed)
                printf("ok conv_l2: %u tokens of %u channels in heads of %u (%u normed), window %u%s, bit for bit the "
                       "two launches\n",
                       n_tok, n_ch, head, n_norm, dc, in_place ? ", in place" : "");
        }
        magma_buf_free(xb);
        magma_buf_free(wb);
        magma_buf_free(sb);
        magma_buf_free(rsb);
        magma_buf_free(yb);
        magma_buf_free(ryb);
    }
    magma_gpu_close(gpu);
    return failed;
}

// The gated delta rule in double for test_gdn_scan, from the state in S (updated in place) over
// the token rows of x, gates g (alpha then beta) and p (dt_bias then a) as the kernels read them;
// Y takes [n_tok][nv][hd]. skip_h >= 0 plants a defect: value head skip_h skips the last token's
// update, its decay kept.
static void gdn_ref(const float *x, const float *g, const float *p, uint32_t nk, uint32_t nv, uint32_t hd,
                    uint32_t n_tok, uint32_t stride, int skip_h, double *S, double *Y) {
    const uint64_t gates = (uint64_t)n_tok * nv;
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t h = 0; h < nv; h++) {
            const uint32_t kh = h % nk;
            const float *q = x + (uint64_t)t * stride + kh * hd, *k = q + (uint64_t)nk * hd,
                        *v = x + (uint64_t)t * stride + 2ull * nk * hd + h * hd;
            const double xg = (double)g[(uint64_t)t * nv + h] + p[h];
            const double decay = exp((double)p[nv + h] * (xg > 20 ? xg : log1p(exp(xg))));
            const double bt = (skip_h == (int)h && t == n_tok - 1) ? 0.0 : 1.0 / (1.0 + exp(-(double)g[gates + (uint64_t)t * nv + h]));
            for (uint32_t row = 0; row < hd; row++) {
                double *s = S + ((uint64_t)h * hd + row) * hd, sk = 0, y = 0;
                for (uint32_t c = 0; c < hd; c++) {
                    s[c] *= decay;
                    sk += s[c] * k[c];
                }
                const double d = (v[row] - sk) * bt;
                for (uint32_t c = 0; c < hd; c++) {
                    s[c] += k[c] * d;
                    y += s[c] * q[c];
                }
                Y[((uint64_t)t * nv + h) * hd + row] = y / sqrt((double)hd);
            }
        }
    }
}

// The largest |a - b| over n values, and the RMS of a - b; b in double when bd is set.
static double max_diff(const float *a, const float *b, const double *bd, uint64_t n, double *rms) {
    double m = 0, s = 0;
    for (uint64_t i = 0; i < n; i++) {
        const double e = fabs((double)a[i] - (bd ? bd[i] : (double)b[i]));
        if (e > m) m = e;
        s += e * e;
    }
    if (rms) *rms = sqrt(s / (double)n);
    return m;
}

static double rms_of(const float *a, uint64_t n) {
    double s = 0;
    for (uint64_t i = 0; i < n; i++) s += (double)a[i] * a[i];
    return sqrt(s / (double)n);
}

// magma_k_gated_delta_net_prompt (gdn_scan) against magma_k_gated_delta_net_l4,
// the four-lane scan it replaces, outputs and state, the state read from another slot and in
// place, with nothing written past them: the DeltaNet's shape over token counts off the blocks,
// one block, one token and a micro-batch, and fewer heads on a token row of its own stride; raw
// gates both sides of softplus's threshold. The GPU compiler orders the two kernels' fast-math sums
// differently, so they agree to rounding, not bit for bit (5.112f3d: at most 1.5e-8 apart, under
// 5e-6 of the values' RMS): every output and state value within GDN_TOL of the four-lane scan's
// RMS of them, and up to 64 tokens gdn_scan's RMS error against gdn_ref at most 1.25 times the
// four-lane scan's (measured within 1%). Planted: gdn_ref with a head skipping the last token's
// update must fall outside GDN_TOL.
#define GDN_TOL 1e-4
static int test_gdn_scan(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL gdn_scan gpu: %s\n", err);
        return 1;
    }
    const struct {
        uint32_t nk, nv, n_tok, stride;
    } cases[] = {{16, 32, 37, 8192}, {16, 32, MAGMA_GDN_SCAN_BLOCK, 8192}, {16, 32, 1, 8192}, {16, 32, 2048, 8192},
                 {2, 4, 13, 1028}};
    const uint32_t hd = 128;
    const float guard = 1234.5f;
    enum { EXTRA = 64 };
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof cases / sizeof cases[0]; c++) {
        const uint32_t nk = cases[c].nk, nv = cases[c].nv, n_tok = cases[c].n_tok, stride = cases[c].stride;
        const uint64_t rows = (uint64_t)n_tok * stride, gates = (uint64_t)n_tok * nv, st = (uint64_t)hd * hd * nv,
                       out = (uint64_t)n_tok * nv * hd;
        magma_buf *xb = magma_buf_new(gpu, rows * sizeof(float)), *gb = magma_buf_new(gpu, 2 * gates * sizeof(float)),
                  *pb = magma_buf_new(gpu, 2 * nv * sizeof(float)),
                  *sb = magma_buf_new(gpu, (2 * st + EXTRA) * sizeof(float)),
                  *rsb = magma_buf_new(gpu, (2 * st + EXTRA) * sizeof(float)),
                  *yb = magma_buf_new(gpu, (out + EXTRA) * sizeof(float)),
                  *ryb = magma_buf_new(gpu, (out + EXTRA) * sizeof(float));
        if (!xb || !gb || !pb || !sb || !rsb || !yb || !ryb) {
            printf("FAIL gdn_scan: out of memory\n");
            failed = 1;
        }
        for (int in_place = 0; !failed && in_place < 2; in_place++) {
            float *x = magma_buf_ptr(xb), *g = magma_buf_ptr(gb), *p = magma_buf_ptr(pb), *s = magma_buf_ptr(sb),
                  *rs = magma_buf_ptr(rsb), *y = magma_buf_ptr(yb), *ry = magma_buf_ptr(ryb);
            uint32_t r = 0x5112f3u + (uint32_t)(c * 2 + in_place);
#define RND(scale) (r = r * 1664525u + 1013904223u, ((float)(r >> 8) / 16777216.0f - 0.5f) * (scale))
            // A token row: its query heads, key heads (near unit norm), value heads, then the rest.
            for (uint64_t i = 0; i < rows; i++) {
                const uint64_t at = i % stride;
                x[i] = at < (uint64_t)nk * hd ? RND(0.5f) : at < 2ull * nk * hd ? RND(0.15f) : RND(2.0f);
            }
            for (uint64_t i = 0; i < 2 * gates; i++) g[i] = i < gates ? RND(48.0f) : RND(6.0f);  // alpha, beta
            for (uint32_t i = 0; i < nv; i++) {
                p[i] = RND(2.0f);                   // dt_bias
                p[nv + i] = RND(1.0f) - 0.8f;  // a, negative
            }
            for (uint64_t i = 0; i < 2 * st + EXTRA; i++) s[i] = rs[i] = i < 2 * st ? RND(1.0f) : guard;
            for (uint64_t i = 0; i < out + EXTRA; i++) y[i] = ry[i] = guard;
#undef RND
            const uint64_t qkv = (uint64_t)nk * hd * sizeof(float), in_at = in_place ? 0 : st * sizeof(float);
            const magma_arg q = {xb, 0}, k = {xb, qkv}, v = {xb, 2 * qkv}, al = {gb, 0},
                            be = {gb, gates * sizeof(float)}, bias = {pb, 0}, a = {pb, nv * sizeof(float)},
                            sa = {sb, 0}, rsa = {rsb, 0}, ina = {sb, in_at}, rina = {rsb, in_at}, ya = {yb, 0},
                            rya = {ryb, 0};
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b ||
                     magma_k_gated_delta_net_l4(b, hd, nk, nv, n_tok, stride, q, k, v, al, be, bias, a, rina, rsa, rya,
                                                err, sizeof err) ||
                     magma_k_gated_delta_net_prompt(b, hd, nk, nv, n_tok, stride, q, k, v, al, be, bias, a, ina, sa, ya,
                                                    err, sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            if (rc) {
                printf("FAIL gdn_scan %u tokens, %u and %u heads: %s\n", n_tok, nk, nv, err);
                failed = 1;
            }
            const char *how = in_place ? ", in place" : "";
            // Nothing written past the outputs or the state; not in place, state_in left as it was.
            for (uint64_t i = out; !failed && i < out + EXTRA; i++) {
                if (memcmp(&y[i], &guard, sizeof guard) != 0 || memcmp(&ry[i], &guard, sizeof guard) != 0) {
                    printf("FAIL gdn_scan %u tokens, %u and %u heads%s: value %llu past the outputs written\n", n_tok,
                           nk, nv, how, (unsigned long long)(i - out));
                    failed = 1;
                }
            }
            for (uint64_t i = st; !failed && i < 2 * st + EXTRA; i++) {
                if (memcmp(&s[i], &rs[i], sizeof s[i]) != 0) {
                    printf("FAIL gdn_scan %u tokens, %u and %u heads%s: state value %llu, past the state, is %.9g, "
                           "the four-lane scan's %.9g\n",
                           n_tok, nk, nv, how, (unsigned long long)i, (double)s[i], (double)rs[i]);
                    failed = 1;
                }
            }
            const double y_rms = rms_of(ry, out), s_rms = rms_of(rs, st);
            const double dy = max_diff(y, ry, NULL, out, NULL), ds = max_diff(s, rs, NULL, st, NULL);
            if (!failed && (!(dy <= GDN_TOL * y_rms) || !(ds <= GDN_TOL * s_rms))) {
                printf("FAIL gdn_scan %u tokens, %u and %u heads%s: outputs up to %.3g from the four-lane scan's "
                       "(their RMS %.3g), state up to %.3g (%.3g), over %.2g of the RMS\n",
                       n_tok, nk, nv, how, dy, y_rms, ds, s_rms, GDN_TOL);
                failed = 1;
            }
            char ref[192] = "";
            if (!failed && !in_place && n_tok <= 64) {
                double *S = malloc(st * sizeof *S), *Y = malloc(out * sizeof *Y), *SP = malloc(st * sizeof *SP),
                       *YP = malloc(out * sizeof *YP);
                if (!S || !Y || !SP || !YP) {
                    printf("FAIL gdn_scan: out of memory\n");
                    failed = 1;
                } else {
                    for (uint64_t i = 0; i < st; i++) S[i] = SP[i] = rs[st + i];  // state_in, untouched in its slot
                    gdn_ref(x, g, p, nk, nv, hd, n_tok, stride, -1, S, Y);
                    gdn_ref(x, g, p, nk, nv, hd, n_tok, stride, (int)nv - 1, SP, YP);
                    double ey, ery, es, ers;
                    max_diff(y, NULL, Y, out, &ey);
                    max_diff(ry, NULL, Y, out, &ery);
                    max_diff(s, NULL, S, st, &es);
                    max_diff(rs, NULL, S, st, &ers);
                    const double planted = max_diff(y, NULL, YP, out, NULL);
                    if (!(ey <= 1.25 * ery) || !(es <= 1.25 * ers) || !(planted > GDN_TOL * y_rms)) {
                        printf("FAIL gdn_scan %u tokens, %u and %u heads: RMS error against double, outputs %.4g "
                               "(the four-lane scan's %.4g), state %.4g (%.4g); a planted skipped update %.3g "
                               "apart\n",
                               n_tok, nk, nv, ey, ery, es, ers, planted);
                        failed = 1;
                    } else {
                        snprintf(ref, sizeof ref,
                                 "; RMS error against double %.3g and %.3g times the four-lane scan's, a planted "
                                 "skipped update %.2g apart",
                                 ey / ery, es / ers, planted);
                    }
                }
                free(S);
                free(Y);
                free(SP);
                free(YP);
            }
            if (!failed)
                printf("ok gdn_scan: %u tokens, %u key and %u value heads, rows %u apart%s: outputs and state within "
                       "%.2g and %.2g of the four-lane scan's RMS%s\n",
                       n_tok, nk, nv, stride, how, dy / y_rms, ds / s_rms, ref);
        }
        magma_buf_free(xb);
        magma_buf_free(gb);
        magma_buf_free(pb);
        magma_buf_free(sb);
        magma_buf_free(rsb);
        magma_buf_free(yb);
        magma_buf_free(ryb);
    }
    magma_gpu_close(gpu);
    return failed;
}

// magma_k_matmul_id_map: the tile list and every expert's entries as the
// host groups them, in token order and then slot order, with skipped (-1) and out-of-range slots and
// an expert repeated inside a token, and nothing written past the scratch; a prompt unit, a verify
// step, one token, a count off the kernel's chunks, and 20 and 1,024 experts.
static int test_mm_id_map(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL matmul_id map gpu: %s\n", err);
        return 1;
    }
    const struct {
        uint32_t n_tok, n_used, n_expert;
    } cases[] = {{2048, 8, 256}, {8, 8, 256}, {1, 8, 256}, {300, 4, 128}, {700, 8, 1024}, {5, 2, 20}};
    const uint32_t guard = 0xA5A5A5A5u, extra = 16;
    uint64_t s = 0x5108b7;
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof cases / sizeof cases[0]; c++) {
        const uint32_t n_tok = cases[c].n_tok, nu = cases[c].n_used, ne = cases[c].n_expert;
        const uint64_t n_ent = (uint64_t)n_tok * nu, bytes = magma_k_matmul_id_scratch_bytes(n_tok, nu, ne);
        // the entries follow the tile list and end the scratch, each expert's slice one longer
        const uint64_t ent_off = bytes - (n_ent + ne) * sizeof(int32_t);
        magma_buf *ib = magma_buf_new(gpu, n_ent * sizeof(int32_t));
        magma_buf *sb = magma_buf_new(gpu, bytes + extra * sizeof(uint32_t));
        uint32_t *cnt = calloc(ne, sizeof *cnt), *bas = calloc(ne, sizeof *bas);
        if (!ib || !sb || !cnt || !bas) {
            printf("FAIL matmul_id map: out of memory\n");
            failed = 1;
        }
        int32_t *ids = failed ? NULL : magma_buf_ptr(ib);
        for (uint64_t i = 0; ids && i < n_ent; i++) {
            const uint64_t r = mma_rng(&s);
            if ((r & 15) == 0)
                ids[i] = (r >> 4) & 1 ? -1 : (int32_t)(ne + (r >> 8) % 3);
            else if ((r & 15) == 1 && i % nu)
                ids[i] = ids[i - i % nu];
            else
                ids[i] = (int32_t)((r >> 8) % ne);
        }
        uint32_t *raw = failed ? NULL : magma_buf_ptr(sb);
        for (uint64_t i = 0; raw && i < bytes / sizeof(uint32_t) + extra; i++) raw[i] = guard;
        if (!failed) {
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b || magma_k_matmul_id_map(b, n_tok, nu, ne, (magma_arg){ib, 0}, (magma_arg){sb, 0}, err,
                                                 sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            if (rc) {
                printf("FAIL matmul_id map %u tokens, %u of %u experts: %s\n", n_tok, nu, ne, err);
                failed = 1;
            }
        }
        uint32_t base = 0, tile = 0;
        for (uint64_t i = 0; !failed && i < n_ent; i++)
            if ((uint32_t)ids[i] < ne) cnt[ids[i]]++;
        for (uint32_t e = 0; !failed && e < ne; e++) {
            bas[e] = base;
            for (uint32_t k = 0; !failed && k < cnt[e]; k += 32, tile++) {
                const uint32_t want[3] = {e, base + k, cnt[e] - k < 32 ? cnt[e] - k : 32};
                const uint32_t *got = raw + 1 + 3 * (uint64_t)tile;
                if (memcmp(got, want, sizeof want) != 0) {
                    printf("FAIL matmul_id map %u tokens, %u of %u experts: tile %u is (%u, %u, %u), want (%u, %u, %u)\n",
                           n_tok, nu, ne, tile, got[0], got[1], got[2], want[0], want[1], want[2]);
                    failed = 1;
                }
            }
            base += cnt[e] + 1;
        }
        if (!failed && raw[0] != tile) {
            printf("FAIL matmul_id map %u tokens, %u of %u experts: %u tiles, want %u\n", n_tok, nu, ne, raw[0], tile);
            failed = 1;
        }
        const int32_t *ent = failed ? NULL : (const int32_t *)((const char *)raw + ent_off);
        for (uint64_t i = 0; ent && i < n_ent; i++) {
            const int32_t e = ids[i];
            if ((uint32_t)e >= ne) continue;
            if (ent[bas[e]] != (int32_t)i) {
                printf("FAIL matmul_id map %u tokens, %u of %u experts: expert %d's entry %u is %d, want %llu\n", n_tok,
                       nu, ne, e, bas[e], ent[bas[e]], (unsigned long long)i);
                failed = 1;
                break;
            }
            bas[e]++;
        }
        for (uint64_t i = bytes / sizeof(uint32_t); !failed && i < bytes / sizeof(uint32_t) + extra; i++)
            if (raw[i] != guard) {
                printf("FAIL matmul_id map %u tokens, %u of %u experts: word %llu past the scratch written\n", n_tok,
                       nu, ne, (unsigned long long)(i - bytes / sizeof(uint32_t)));
                failed = 1;
            }
        if (!failed) printf("ok matmul_id map: %u tokens, %u of %u experts, %u tiles\n", n_tok, nu, ne, tile);
        free(cnt);
        free(bas);
        magma_buf_free(ib);
        magma_buf_free(sb);
    }
    magma_gpu_close(gpu);
    return failed;
}

// The fused gate and up expert product, reading x's f16 copy and writing
// f16, against the gate and up gathered products of x and swiglu over the same grouping, then
// rounded to f16 on the GPU as the down product's stage rounds them: the same bytes in every row of
// a cached expert, and the rows of the others left as they were, over shapes whose tiles hold 1 to
// 32 entries.
// mm_gu_diff counts the values of got that differ from want on a cached expert's row (tbl[id] a
// slot) or from guard on another's, with the first such index and the cached rows counted.
static uint64_t mm_gu_diff(const uint32_t *got, const uint32_t *want, const int32_t *ids, const int32_t *tbl,
                           uint64_t n_ent, uint32_t nr, uint32_t guard, uint64_t *first, uint64_t *n_rows) {
    uint64_t n_bad = 0;
    *n_rows = 0;
    for (uint64_t i = 0; i < n_ent; i++) {
        const int cached = tbl[ids[i]] >= 0;
        *n_rows += cached;
        for (uint32_t j = 0; j < nr; j++) {
            const uint64_t k = i * nr + j;
            if (got[k] != (cached ? want[k] : guard) && n_bad++ == 0) *first = k;
        }
    }
    return n_bad;
}

// Whether mm_gu_diff, finding got equal to want, catches two planted defects, one cached value a
// bit off, then an uncached expert's row written; got and want are restored.
static int mm_gu_planted(uint32_t *got, uint32_t *want, const int32_t *ids, const int32_t *tbl, uint64_t n_ent,
                         uint32_t nr, uint32_t guard) {
    uint64_t k_c = UINT64_MAX, k_u = UINT64_MAX, f2, r2;
    for (uint64_t i = 0; i < n_ent; i++) {
        if (tbl[ids[i]] >= 0 && k_c == UINT64_MAX) k_c = i * nr;
        if (tbl[ids[i]] < 0 && k_u == UINT64_MAX) k_u = i * nr;
    }
    int caught = 1;
    if (k_c != UINT64_MAX) {
        want[k_c] ^= 1;
        caught &= mm_gu_diff(got, want, ids, tbl, n_ent, nr, guard, &f2, &r2) == 1 && f2 == k_c;
        want[k_c] ^= 1;
    }
    if (k_u != UINT64_MAX) {
        got[k_u] = 0;
        caught &= mm_gu_diff(got, want, ids, tbl, n_ent, nr, guard, &f2, &r2) == 1 && f2 == k_u;
        got[k_u] = guard;
    }
    return caught;
}

static _Float16 mm_h16(uint32_t bits) {
    const uint16_t b = (uint16_t)bits;
    _Float16 h;
    memcpy(&h, &b, sizeof h);
    return h;
}

// The gathered kernels' weight types with a tile of their own, and their block bytes.
static const struct {
    uint32_t type, bb;
} MM_GU_BLOCKS[] = {
    {MAGMA_T_IQ2_XS, 74},  {MAGMA_T_IQ2_S, 82}, {MAGMA_T_IQ2_XXS, 66}, {MAGMA_T_IQ3_S, 110}, {MAGMA_T_IQ3_XXS, 98},
    {MAGMA_T_IQ4_XS, 136}, {MAGMA_T_IQ1_S, 50}, {MAGMA_T_IQ1_M, 56},   {MAGMA_T_Q2_K, 84},   {MAGMA_T_Q4_K, 144},
};
#define MM_GU_N_BLOCKS (sizeof MM_GU_BLOCKS / sizeof MM_GU_BLOCKS[0])

static uint32_t mm_gu_bb(uint32_t type) {
    for (size_t i = 0; i < MM_GU_N_BLOCKS; i++)
        if (MM_GU_BLOCKS[i].type == type) return MM_GU_BLOCKS[i].bb;
    return 0;
}

// Blocks of any bytes but their f16 scales, small and finite: d first, Q4_K's dmin after it, Q2_K's
// two last, IQ1_M's in the top nibbles of its 4 last words.
static void mm_gu_fill(uint8_t *p, uint64_t len, uint32_t type, uint64_t *s) {
    const uint32_t bb = mm_gu_bb(type);
    for (uint64_t i = 0; i < len; i += bb) {
        for (uint32_t j = 0; j < bb; j++) p[i + j] = (uint8_t)mma_rng(s);
        uint16_t d[2];
        for (int k = 0; k < 2; k++) {
            const _Float16 h = (_Float16)ldexpf(1.0f + (float)(mma_rng(s) & 255) / 256.0f, -10);
            memcpy(&d[k], &h, sizeof h);
        }
        if (type == MAGMA_T_IQ1_M)
            for (int k = 0; k < 4; k++) p[i + bb - 7 + 2 * k] = (uint8_t)((p[i + bb - 7 + 2 * k] & 15) | (d[0] >> 4 * k & 15) << 4);
        else
            memcpy(p + i + (type == MAGMA_T_Q2_K ? bb - 4 : 0), d, type == MAGMA_T_Q2_K || type == MAGMA_T_Q4_K ? 4 : 2);
    }
}

static int test_mm_id_swiglu(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL matmul_id swiglu gpu: %s\n", err);
        return 1;
    }
    // the pair in use over its shapes and one more, then every pair of types on a small one
    typedef struct {
        uint32_t type_g, type_u, n_tok, n_used, n_expert, ncols, nrows, n_slot;
    } mm_gu_case;
    static const mm_gu_case shapes[] = {
        {MAGMA_T_IQ2_XS, MAGMA_T_IQ2_XS, 2048, 8, 256, 2048, 512, 61},
        {MAGMA_T_IQ2_XS, MAGMA_T_IQ2_XS, 37, 8, 256, 2048, 512, 61},
        {MAGMA_T_IQ2_XS, MAGMA_T_IQ2_XS, 300, 4, 20, 768, 64, 7},
        {MAGMA_T_IQ2_XS, MAGMA_T_IQ2_XS, 1, 8, 256, 256, 64, 3},
        {MAGMA_T_IQ2_XS, MAGMA_T_IQ3_S, 2048, 8, 256, 2048, 512, 61},
        {MAGMA_T_IQ2_XS, MAGMA_T_IQ3_S, 300, 4, 20, 768, 64, 7},
        {MAGMA_T_IQ3_S, MAGMA_T_IQ4_XS, 37, 8, 256, 2048, 512, 61},
        {MAGMA_T_IQ3_S, MAGMA_T_IQ4_XS, 300, 4, 20, 768, 64, 7},
    };
    const size_t n_shapes = sizeof shapes / sizeof shapes[0];
    const uint32_t guard = 0xA5A5A5A5u;
    uint64_t s = 0x5108c2;
    int failed = 0;
    for (size_t c = 0; !failed && c < n_shapes + MM_GU_N_BLOCKS * MM_GU_N_BLOCKS; c++) {
        const size_t pair = c < n_shapes ? 0 : c - n_shapes;
        const mm_gu_case k = c < n_shapes ? shapes[c]
                                          : (mm_gu_case){MM_GU_BLOCKS[pair / MM_GU_N_BLOCKS].type,
                                                         MM_GU_BLOCKS[pair % MM_GU_N_BLOCKS].type, 90, 4, 20, 512, 128, 7};
        const uint32_t tyg = k.type_g, tyu = k.type_u, n_tok = k.n_tok, nu = k.n_used, ne = k.n_expert, nc = k.ncols,
                       nr = k.nrows, ns = k.n_slot;
        const uint64_t ebg = (uint64_t)nr * (nc / 256) * mm_gu_bb(tyg), ebu = (uint64_t)nr * (nc / 256) * mm_gu_bb(tyu),
                       n_ent = (uint64_t)n_tok * nu, n_out = n_ent * nr;
        magma_buf *wg = magma_buf_new(gpu, ns * ebg), *wu = magma_buf_new(gpu, ns * ebu),
                  *xb = magma_buf_new(gpu, (uint64_t)n_tok * nc * sizeof(float)),
                  *hb = magma_buf_new(gpu, (uint64_t)n_tok * nc * sizeof(uint16_t)),
                  *ib = magma_buf_new(gpu, n_ent * sizeof(int32_t)), *tb = magma_buf_new(gpu, ne * sizeof(int32_t)),
                  *sb = magma_buf_new(gpu, magma_k_matmul_id_scratch_bytes(n_tok, nu, ne)),
                  *eg = magma_buf_new(gpu, n_out * sizeof(float)), *eu = magma_buf_new(gpu, n_out * sizeof(float)),
                  *yb = magma_buf_new(gpu, n_out * sizeof(uint16_t)), *wh = magma_buf_new(gpu, n_out * sizeof(uint16_t));
        uint32_t *want = malloc(n_out * sizeof(uint32_t)), *got = malloc(n_out * sizeof(uint32_t));
        if (!wg || !wu || !xb || !hb || !ib || !tb || !sb || !eg || !eu || !yb || !wh || !want || !got) {
            printf("FAIL matmul_id swiglu: out of memory\n");
            failed = 1;
        }
        if (!failed) {
            mm_gu_fill(magma_buf_ptr(wg), ns * ebg, tyg, &s);
            mm_gu_fill(magma_buf_ptr(wu), ns * ebu, tyu, &s);
        }
        float *x = failed ? NULL : magma_buf_ptr(xb);
        for (uint64_t i = 0; x && i < (uint64_t)n_tok * nc; i++)
            x[i] = (float)((int)(mma_rng(&s) % 4001) - 2000) / 1000.0f;
        int32_t *ids = failed ? NULL : magma_buf_ptr(ib), *tbl = failed ? NULL : magma_buf_ptr(tb);
        for (uint64_t i = 0; ids && i < n_ent; i++) ids[i] = (int32_t)(mma_rng(&s) % ne);
        // a fifth of the experts outside the slot table, as a staging round leaves them
        for (uint32_t e = 0; tbl && e < ne; e++) tbl[e] = e % 5 == 4 ? -1 : (int32_t)(e % ns);
        for (int o = 0; !failed && o < 2; o++) {
            uint32_t *p = magma_buf_ptr(o == 0 ? eg : eu);
            for (uint64_t i = 0; i < n_out; i++) p[i] = guard;
        }
        uint16_t *yh = failed ? NULL : magma_buf_ptr(yb);
        for (uint64_t i = 0; yh && i < n_out; i++) yh[i] = (uint16_t)guard;
        if (!failed) {
            const magma_arg a_w[] = {{wg, 0}, {wu, 0}}, a_x = {xb, 0}, a_h = {hb, 0}, a_ids = {ib, 0},
                            a_tbl = {tb, 0}, a_s = {sb, 0}, a_g = {eg, 0}, a_u = {eu, 0}, a_y = {yb, 0},
                            a_wh = {wh, 0};
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b || magma_k_matmul_id_map(b, n_tok, nu, ne, a_ids, a_s, err, sizeof err) ||
                     magma_k_matmul_id(b, tyg, nc, nr, ns, ebg, n_tok, nu, ne, 1, a_w[0], a_x, a_tbl, a_s, a_g, err,
                                       sizeof err) ||
                     magma_k_matmul_id(b, tyu, nc, nr, ns, ebu, n_tok, nu, ne, 1, a_w[1], a_x, a_tbl, a_s, a_u, err,
                                       sizeof err) ||
                     magma_k_swiglu(b, (uint32_t)n_out, a_g, a_u, a_g, err, sizeof err) ||
                     magma_k_to_f16(b, (uint32_t)n_out, a_g, a_wh, err, sizeof err) ||
                     magma_k_to_f16(b, n_tok * nc, a_x, a_h, err, sizeof err) ||
                     magma_k_matmul_id_swiglu(b, tyg, tyu, nc, nr, ns, ebg, ebu, n_tok, nu, ne, a_w[0], a_w[1], a_h,
                                              a_tbl, a_s, a_y, err, sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            if (rc) {
                printf("FAIL matmul_id swiglu types %u and %u, %u tokens, %u of %u experts, %u x %u: %s\n", tyg, tyu,
                       n_tok, nu, ne, nr, nc, err);
                failed = 1;
            }
        }
        // the f16 values widened, so the guard is the f16 guard's
        const uint16_t *wh16 = failed ? NULL : magma_buf_ptr(wh);
        for (uint64_t i = 0; wh16 && i < n_out; i++) want[i] = wh16[i], got[i] = yh[i];
        const uint32_t guard16 = (uint16_t)guard;
        uint64_t first = 0, n_rows = 0;
        const uint64_t n_bad = !failed ? mm_gu_diff(got, want, ids, tbl, n_ent, nr, guard16, &first, &n_rows) : 0;
        if (!failed && !n_bad && !mm_gu_planted(got, want, ids, tbl, n_ent, nr, guard16)) {
            printf("FAIL matmul_id swiglu types %u and %u, %u tokens: the comparison misses a planted defect\n", tyg,
                   tyu, n_tok);
            failed = 1;
        }
        if (!failed && n_bad) {
            const _Float16 hw = mm_h16(want[first]), hg = mm_h16(got[first]);
            printf("FAIL matmul_id swiglu types %u and %u, %u tokens, %u of %u experts, %u x %u: %llu of %llu values "
                   "differ, first at entry %llu row %llu: %04x (%g), want %04x (%g)%s\n",
                   tyg, tyu, n_tok, nu, ne, nr, nc, (unsigned long long)n_bad, (unsigned long long)n_out,
                   (unsigned long long)(first / nr), (unsigned long long)(first % nr), got[first], (double)hg,
                   want[first], (double)hw, tbl[ids[first / nr]] >= 0 ? "" : " (an uncached expert's row, want it unwritten)");
            failed = 1;
        }
        if (!failed)
            printf("ok matmul_id swiglu: types %u and %u, %u tokens, %u of %u experts, %u x %u, %llu cached rows bit "
                   "for bit\n",
                   tyg, tyu, n_tok, nu, ne, nr, nc, (unsigned long long)n_rows);
        free(want);
        free(got);
        magma_buf *all[] = {wg, wu, xb, hb, ib, tb, sb, eg, eu, yb, wh};
        for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) magma_buf_free(all[i]);
    }
    magma_gpu_close(gpu);
    return failed;
}

// The gathered one-token products of the experts' low-bit types (iq_rows.metal): each type's single
// launch against magma_k_matvec's own kernel of the type on each slot's matrix, to rounding, for
// whole and split rows; the pair launch against the singles and the fused gate, up and SwiGLU of
// every two types against the singles through magma_k_swiglu, bit for bit, uncached experts' zeros
// included.
static int test_mv_id_rows(void) {
    enum { N_TY = 9, NU = 4, NTOK = 2, NS = 3, NE = 5, NR = 64, NENT = NU * NTOK, N_OUT = NENT * NR };
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL matvec_id rows gpu: %s\n", err);
        return 1;
    }
    static const uint32_t cols[] = {2048, 1024, 512, 256};
    uint64_t s = 0x1a71;
    int failed = 0;
    for (size_t ic = 0; !failed && ic < sizeof cols / sizeof cols[0]; ic++) {
        const uint32_t nc = cols[ic];
        magma_buf *w[N_TY][2] = {{0}}, *xb = magma_buf_new(gpu, NTOK * nc * sizeof(float)),
                  *ib = magma_buf_new(gpu, NENT * sizeof(int32_t)), *tb = magma_buf_new(gpu, NE * sizeof(int32_t)),
                  *yb = magma_buf_new(gpu, 6 * N_OUT * sizeof(float));
        failed = !xb || !ib || !tb || !yb;
        for (int t = 0; !failed && t < N_TY; t++)
            for (int k = 0; !failed && k < 2; k++) {
                const uint64_t len = (uint64_t)NS * NR * (nc / 256) * MM_GU_BLOCKS[t].bb;
                failed = !(w[t][k] = magma_buf_new(gpu, len));
                if (!failed) mm_gu_fill(magma_buf_ptr(w[t][k]), len, MM_GU_BLOCKS[t].type, &s);
            }
        if (failed) printf("FAIL matvec_id rows: out of memory\n");
        if (!failed) {
            float *x = magma_buf_ptr(xb);
            for (uint32_t i = 0; i < NTOK * nc; i++) x[i] = (float)((int)(mma_rng(&s) % 4001) - 2000) / 1000.0f;
            int32_t *ids = magma_buf_ptr(ib), *tbl = magma_buf_ptr(tb);
            for (int e = 0; e < NE; e++) tbl[e] = e == 3 ? -1 : e % NS;
            for (int i = 0; i < NENT; i++) ids[i] = i % NE;
        }
        const magma_arg ax = {xb, 0}, ai = {ib, 0}, at_ = {tb, 0};
        // y: 0 and 1 the singles of gate and up, 2 and 3 the pair's or the dense products, 4 SwiGLU, 5 fused
        magma_arg ay[6];
        for (int k = 0; k < 6; k++) ay[k] = (magma_arg){yb, (uint64_t)k * N_OUT * sizeof(float)};
        const float *y = failed ? NULL : magma_buf_ptr(yb);
        for (int g = 0; !failed && g < N_TY; g++) {
            const uint32_t tg = MM_GU_BLOCKS[g].type;
            const uint64_t eg = (uint64_t)NR * (nc / 256) * MM_GU_BLOCKS[g].bb;
            const magma_arg wg = {w[g][0], 0}, wg2 = {w[g][1], 0};
            const int32_t *ids = magma_buf_ptr(ib), *tbl = magma_buf_ptr(tb);
            memset(magma_buf_ptr(yb), 0xA5, 6 * N_OUT * sizeof(float));
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b || magma_k_matvec_id(b, tg, nc, NR, NS, eg, NU, NTOK, 1, wg, ax, ai, at_, NE, ay[0], err, sizeof err) ||
                     magma_k_matvec_id(b, tg, nc, NR, NS, eg, NU, NTOK, 1, wg2, ax, ai, at_, NE, ay[1], err, sizeof err) ||
                     magma_k_matvec_id_pair(b, tg, nc, NR, NS, eg, NU, NTOK, wg, wg2, ax, ai, at_, NE, ay[2], ay[3], err,
                                            sizeof err);
            for (int i = 0; !rc && i < NENT; i++)
                if (tbl[ids[i]] >= 0)
                    rc = magma_k_matvec(b, tg, nc, NR, (magma_arg){w[g][0], (uint64_t)tbl[ids[i]] * eg},
                                        (magma_arg){xb, (uint64_t)(i / NU) * nc * sizeof(float)},
                                        (magma_arg){yb, (4 * N_OUT + (uint64_t)i * NR) * sizeof(float)}, err, sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            double worst = 0, norm = 0;
            uint64_t n_bad = 0;
            for (int i = 0; !rc && i < N_OUT; i++) {
                const int cached = tbl[ids[i / NR]] >= 0;
                const double want = cached ? y[4 * N_OUT + i] : 0, d = fabs((double)y[i] - want);
                worst = !(d <= worst) ? d : worst;
                norm = fmax(norm, fabs(want));
                n_bad += memcmp(&y[i], &y[2 * N_OUT + i], 4) != 0 || memcmp(&y[N_OUT + i], &y[3 * N_OUT + i], 4) != 0;
            }
            if (rc || n_bad || !(worst <= 1e-5 * norm)) {
                printf("FAIL matvec_id rows type %u, %u columns: %s, off by %g of %g, %llu pair values differ\n", tg, nc,
                       rc ? err : "wrong", worst, norm, (unsigned long long)n_bad);
                failed = 1;
                break;
            }
            printf("ok matvec_id rows: type %u, %u columns, within %.1e of the dense kernel's largest value, pair bit for "
                   "bit\n", tg, nc, worst / norm);
            for (int u = 0; !failed && u < N_TY; u++) {
                const uint32_t tu = MM_GU_BLOCKS[u].type;
                const uint64_t eu = (uint64_t)NR * (nc / 256) * MM_GU_BLOCKS[u].bb;
                if (!magma_k_matvec_id_swiglu_has(tg, tu, nc, NR)) {
                    if (nc < 1024) continue;
                    printf("FAIL matvec_id swiglu types %u and %u: no fused kernel at %u columns\n", tg, tu, nc);
                    failed = 1;
                    break;
                }
                const magma_arg wu = {w[u][1], 0};
                b = magma_batch_begin(gpu);
                rc = !b || magma_k_matvec_id(b, tu, nc, NR, NS, eu, NU, NTOK, 1, wu, ax, ai, at_, NE, ay[1], err, sizeof err) ||
                     magma_k_swiglu(b, N_OUT, ay[0], ay[1], ay[4], err, sizeof err) ||
                     magma_k_matvec_id_swiglu(b, tg, tu, nc, NR, NS, eg, eu, NU, NTOK, wg, wu, ax, ai, at_, NE, ay[5], err,
                                              sizeof err);
                if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
                uint64_t bad = 0;
                for (int i = 0; !rc && i < N_OUT; i++) bad += memcmp(&y[4 * N_OUT + i], &y[5 * N_OUT + i], 4) != 0;
                if (rc || bad) {
                    printf("FAIL matvec_id swiglu types %u and %u, %u columns: %s, %llu of %d values differ\n", tg, tu, nc,
                           rc ? err : "wrong", (unsigned long long)bad, N_OUT);
                    failed = 1;
                } else {
                    printf("ok matvec_id swiglu: types %u and %u, %u columns, %d values bit for bit\n", tg, tu, nc, N_OUT);
                }
            }
        }
        for (int t = 0; t < N_TY; t++) magma_buf_free(w[t][0]), magma_buf_free(w[t][1]);
        magma_buf *all[] = {xb, ib, tb, yb};
        for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) magma_buf_free(all[i]);
    }
    magma_gpu_close(gpu);
    return failed;
}

// The gathered product over an f16 input, reading x's f16 copy,
// against magma_k_matmul_id over x, one input vector a token and slot as the down product has them:
// the same bytes in every row of a cached expert and the others' rows left as they were, for the
// down kernel's formats and kernel_mul_mm_id's f16 variant (IQ2_XS on rows
// the down kernel does not tile), over shapes whose tiles hold 1 to 32 entries.
static int test_mm_id_h(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL matmul_id_h gpu: %s\n", err);
        return 1;
    }
    const struct {
        uint32_t type, n_tok, n_used, n_expert, ncols, nrows, n_slot;
    } cases[] = {
        {MAGMA_T_IQ2_XS, 2048, 8, 256, 512, 2048, 61}, {MAGMA_T_IQ2_XS, 37, 8, 256, 512, 2048, 61},
        {MAGMA_T_IQ2_XS, 300, 4, 20, 256, 384, 7},     {MAGMA_T_IQ2_XS, 1, 8, 256, 512, 128, 3},
        {MAGMA_T_IQ2_XS, 300, 4, 20, 256, 64, 7},      {MAGMA_T_IQ3_S, 37, 8, 256, 512, 2048, 61},
        {MAGMA_T_IQ4_XS, 37, 8, 256, 512, 2048, 61},   {MAGMA_T_IQ3_S, 2048, 8, 256, 512, 2048, 61},
        {MAGMA_T_IQ4_XS, 300, 4, 20, 256, 384, 7},     {MAGMA_T_IQ2_S, 37, 8, 256, 512, 2048, 61},
        {MAGMA_T_IQ2_XXS, 37, 8, 256, 512, 2048, 61},  {MAGMA_T_IQ3_XXS, 37, 8, 256, 512, 2048, 61},
        {MAGMA_T_IQ1_S, 37, 8, 256, 512, 2048, 61},    {MAGMA_T_IQ1_M, 37, 8, 256, 512, 2048, 61},
        {MAGMA_T_Q2_K, 37, 8, 256, 512, 2048, 61},     {MAGMA_T_Q4_K, 37, 8, 256, 512, 2048, 61},
    };
    const uint32_t guard = 0xA5A5A5A5u;
    uint64_t s = 0x5108c3;
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof cases / sizeof cases[0]; c++) {
        const uint32_t ty = cases[c].type, bb = mm_gu_bb(ty), n_tok = cases[c].n_tok, nu = cases[c].n_used,
                       ne = cases[c].n_expert, nc = cases[c].ncols, nr = cases[c].nrows, ns = cases[c].n_slot;
        const uint64_t eb = (uint64_t)nr * (nc / 256) * bb, n_ent = (uint64_t)n_tok * nu, n_out = n_ent * nr,
                       n_x = n_ent * nc;
        magma_buf *wb = magma_buf_new(gpu, ns * eb), *xb = magma_buf_new(gpu, n_x * sizeof(float)),
                  *hb = magma_buf_new(gpu, n_x * sizeof(uint16_t)), *ib = magma_buf_new(gpu, n_ent * sizeof(int32_t)),
                  *tb = magma_buf_new(gpu, ne * sizeof(int32_t)),
                  *sb = magma_buf_new(gpu, magma_k_matmul_id_scratch_bytes(n_tok, nu, ne)),
                  *wantb = magma_buf_new(gpu, n_out * sizeof(float)), *gotb = magma_buf_new(gpu, n_out * sizeof(float));
        if (!wb || !xb || !hb || !ib || !tb || !sb || !wantb || !gotb) {
            printf("FAIL matmul_id_h: out of memory\n");
            failed = 1;
        }
        uint8_t *p = failed ? NULL : magma_buf_ptr(wb);
        if (p) mm_gu_fill(p, ns * eb, ty, &s);
        float *x = failed ? NULL : magma_buf_ptr(xb);
        for (uint64_t i = 0; x && i < n_x; i++) x[i] = (float)((int)(mma_rng(&s) % 4001) - 2000) / 1000.0f;
        int32_t *ids = failed ? NULL : magma_buf_ptr(ib), *tbl = failed ? NULL : magma_buf_ptr(tb);
        for (uint64_t i = 0; ids && i < n_ent; i++) ids[i] = (int32_t)(mma_rng(&s) % ne);
        // a fifth of the experts outside the slot table, as a staging round leaves them
        for (uint32_t e = 0; tbl && e < ne; e++) tbl[e] = e % 5 == 4 ? -1 : (int32_t)(e % ns);
        uint32_t *want = failed ? NULL : magma_buf_ptr(wantb), *got = failed ? NULL : magma_buf_ptr(gotb);
        for (uint64_t i = 0; want && i < n_out; i++) want[i] = got[i] = guard;
        if (!failed) {
            const magma_arg a_w = {wb, 0}, a_x = {xb, 0}, a_h = {hb, 0}, a_ids = {ib, 0}, a_tbl = {tb, 0},
                            a_s = {sb, 0}, a_want = {wantb, 0}, a_got = {gotb, 0};
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b || magma_k_matmul_id_map(b, n_tok, nu, ne, a_ids, a_s, err, sizeof err) ||
                     magma_k_matmul_id(b, ty, nc, nr, ns, eb, n_tok, nu, ne, 0, a_w, a_x, a_tbl, a_s, a_want, err,
                                       sizeof err) ||
                     magma_k_to_f16(b, (uint32_t)n_x, a_x, a_h, err, sizeof err) ||
                     magma_k_matmul_id_h(b, ty, nc, nr, ns, eb, n_tok, nu, ne, 0, a_w, a_h, a_tbl, a_s, a_got, err,
                                         sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            if (rc) {
                printf("FAIL matmul_id_h type %u, %u tokens, %u of %u experts, %u x %u: %s\n", ty, n_tok, nu, ne, nr,
                       nc, err);
                failed = 1;
            }
        }
        uint64_t first = 0, n_rows = 0;
        const uint64_t n_bad = !failed ? mm_gu_diff(got, want, ids, tbl, n_ent, nr, guard, &first, &n_rows) : 0;
        if (!failed && !n_bad && !mm_gu_planted(got, want, ids, tbl, n_ent, nr, guard)) {
            printf("FAIL matmul_id_h type %u, %u tokens: the comparison misses a planted defect\n", ty, n_tok);
            failed = 1;
        }
        if (!failed && n_bad) {
            float fw, fg;
            memcpy(&fw, want + first, sizeof fw);
            memcpy(&fg, got + first, sizeof fg);
            printf("FAIL matmul_id_h type %u, %u tokens, %u of %u experts, %u x %u: %llu of %llu values differ, first "
                   "at entry %llu row %llu: %08x (%g), want %08x (%g)%s\n",
                   ty, n_tok, nu, ne, nr, nc, (unsigned long long)n_bad, (unsigned long long)n_out,
                   (unsigned long long)(first / nr), (unsigned long long)(first % nr), got[first], fg, want[first], fw,
                   tbl[ids[first / nr]] >= 0 ? "" : " (an uncached expert's row, want it unwritten)");
            failed = 1;
        }
        if (!failed)
            printf("ok matmul_id_h: type %u, %u tokens, %u of %u experts, %u x %u, %llu cached rows bit for bit\n", ty,
                   n_tok, nu, ne, nr, nc, (unsigned long long)n_rows);
        magma_buf *all[] = {wb, xb, hb, ib, tb, sb, wantb, gotb};
        for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) magma_buf_free(all[i]);
    }
    magma_gpu_close(gpu);
    return failed;
}

// qwen4exp's sparse kernels over a batch: qsa_score and qsa_list for n_tok tokens at once give each
// token the scores and index list of its own one-token dispatch, bit for bit, the reference's scores
// within their tolerance and the reference's selection from the GPU's scores, its visible cells in
// order then -1. The batches start below the first sparse position, and copied pools make ties
// across the threshold. The one-token dispatches and the small batch run qsa_score_1, Qwen4's batch
// of 250 qsa_score.
static int test_qsa_batch(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL qsa batch gpu: %s\n", err);
        return 1;
    }
    const struct {
        const char *name;
        uint32_t n, n_head, pool, n_top, pos, n_tok;
    } cases[] = {
        {"small", 32, 2, 4, 8, 30, 40},
        {"Qwen4's shape across its first sparse position", 128, 4, 4, 512, 2050, 250},
        {"Qwen4's shape with several pools a thread", 128, 4, 4, 512, 40000, 6},
    };
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof cases / sizeof cases[0]; c++) {
        const uint32_t n = cases[c].n, nh = cases[c].n_head, pool = cases[c].pool, n_top = cases[c].n_top,
                       pos = cases[c].pos, n_tok = cases[c].n_tok;
        // The one-token rows start 16-byte aligned, as the launchers require of an offset.
        const uint32_t n_pool = (pos + n_tok) / pool, nq = n * nh, s1_row = (n_pool + 3) / 4 * 4;
        const uint32_t n_sel = n_top * pool + pool - 1, i_row = (uint32_t)(magma_k_flash_attn_idx_bytes(1, n_sel) / 4);
        const float scale = 1.0f / sqrtf((float)n);
        magma_buf *qb = magma_buf_new(gpu, (uint64_t)n_tok * nq * sizeof(float)),
                *kb = magma_buf_new(gpu, (uint64_t)n_pool * n * sizeof(_Float16)),
                *sb = magma_buf_new(gpu, (uint64_t)n_tok * n_pool * sizeof(float)),
                *s1 = magma_buf_new(gpu, (uint64_t)n_tok * s1_row * sizeof(float)),
                *ib = magma_buf_new(gpu, magma_k_flash_attn_idx_bytes(n_tok, n_sel)),
                *i1 = magma_buf_new(gpu, magma_k_flash_attn_idx_bytes(n_tok, n_sel));
        float *qf = malloc((size_t)nq * sizeof(float)), *kf = malloc((size_t)n_pool * n * sizeof(float)),
              *ref = malloc(n_pool * sizeof(float)), *sorted = malloc(n_pool * sizeof(float));
        uint8_t *vis = malloc(pos + n_tok);
        int32_t *want = malloc((size_t)i_row * sizeof(int32_t));
        if (!qb || !kb || !sb || !s1 || !ib || !i1 || !qf || !kf || !ref || !sorted || !vis || !want) {
            printf("FAIL qsa batch %s: out of memory\n", cases[c].name);
            failed = 1;
        }
        float *q = failed ? NULL : magma_buf_ptr(qb);
        _Float16 *k = failed ? NULL : magma_buf_ptr(kb);
        for (uint32_t i = 0; !failed && i < n_tok * nq; i++) q[i] = sinf(0.61f * (float)i + 0.3f * (float)(i % 7));
        for (uint32_t i = 0; !failed && i < n_pool * n; i++) {
            const uint32_t p = i / n;
            // Every fifth pool repeats pool 3: equal scores for every token, some across the threshold.
            const uint32_t src = p > 3 && p % 5 == 0 ? 3 * n + i % n : i;
            k[i] = (_Float16)cosf(0.37f * (float)src + 0.11f * (float)(src % 13));
            kf[i] = (float)k[i];
        }
        magma_batch *b = failed ? NULL : magma_batch_begin(gpu);
        int rc = !failed && !b;
        if (b && !rc)
            rc = magma_k_qsa_score(b, n, nh, pool, pos, n_tok, scale, (magma_arg){qb, 0}, (magma_arg){kb, 0},
                                 (magma_arg){sb, 0}, err, sizeof err) ||
                 magma_k_qsa_list(b, n_top, pool, pos, n_tok, n_sel, (magma_arg){sb, 0}, (magma_arg){ib, 0}, err,
                                sizeof err);
        for (uint32_t t = 0; b && !rc && t < n_tok; t++) {
            const magma_arg qt = {qb, (uint64_t)t * nq * sizeof(float)}, st = {s1, (uint64_t)t * s1_row * sizeof(float)},
                          it = {i1, (uint64_t)t * i_row * sizeof(int32_t)};
            rc = magma_k_qsa_score(b, n, nh, pool, pos + t, 1, scale, qt, (magma_arg){kb, 0}, st, err, sizeof err) ||
                 magma_k_qsa_list(b, n_top, pool, pos + t, 1, n_sel, st, it, err, sizeof err);
        }
        if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
        if (!failed && rc) {
            printf("FAIL qsa batch %s: %s\n", cases[c].name, err);
            failed = 1;
        }
        uint32_t sparse = 0, ties = 0;
        double worst = 0;
        for (uint32_t t = 0; !failed && t < n_tok; t++) {
            const uint32_t at = pos + t, np = (at + 1) / pool;
            const float *srow = (const float *)magma_buf_ptr(sb) + (uint64_t)t * n_pool,
                        *s1row = (const float *)magma_buf_ptr(s1) + (uint64_t)t * s1_row;
            for (uint32_t i = 0; i < nq; i++) qf[i] = (float)(_Float16)q[(uint64_t)t * nq + i];
            magma_ref_qsa_scores(qf, nh, n, kf, np, ref);
            for (uint32_t p = 0; !failed && p < np; p++) {
                double bound = 0;
                for (uint32_t h = 0; h < nh; h++)
                    for (uint32_t i = 0; i < n; i++) bound += fabs((double)qf[h * n + i] * kf[(size_t)p * n + i]);
                const double rel = fabs((double)srow[p] - ref[p]) / (bound * scale);
                if (rel > worst) worst = rel;
                if (memcmp(&srow[p], &s1row[p], sizeof(float)) != 0 || rel > 1e-5) {
                    printf("FAIL qsa batch %s: token %u, pool %u scores %.9g batched, %.9g alone, %.9g here\n",
                           cases[c].name, t, p, (double)srow[p], (double)s1row[p], (double)ref[p]);
                    failed = 1;
                }
            }
            magma_ref_qsa_select(srow, n_top, pool, at, sorted, vis);
            if (np > n_top) {
                sparse++;
                ties += sorted[n_top - 1] == sorted[n_top];
            }
            const int32_t *irow = (const int32_t *)magma_buf_ptr(ib) + (uint64_t)t * i_row,
                          *i1row = (const int32_t *)magma_buf_ptr(i1) + (uint64_t)t * i_row;
            // The visible cells in order, then -1 to the row's end; the selection shows at most n_sel.
            uint32_t n_want = 0;
            for (uint32_t i = 0; i <= at; i++)
                if (vis[i] && n_want < i_row) want[n_want++] = (int32_t)i;
            for (uint32_t j = n_want; j < i_row; j++) want[j] = -1;
            for (uint32_t j = 0; !failed && j < i_row; j++)
                if (irow[j] != want[j] || i1row[j] != want[j]) {
                    printf("FAIL qsa batch %s: token %u, index entry %u is %d batched, %d alone, %d by the selection\n",
                           cases[c].name, t, j, irow[j], i1row[j], want[j]);
                    failed = 1;
                }
        }
        if (!failed)
            printf("ok qsa batch %s: %u tokens from position %u, %u sparse (%u with a tie across the threshold), "
                   "scores and index lists equal to one-token dispatches bit for bit, scores within %.2g of the "
                   "reference's, lists its selection\n",
                   cases[c].name, n_tok, pos, sparse, ties, worst);
        free(qf);
        free(kf);
        free(ref);
        free(sorted);
        free(vis);
        free(want);
        magma_buf_free(qb);
        magma_buf_free(kb);
        magma_buf_free(sb);
        magma_buf_free(s1);
        magma_buf_free(ib);
        magma_buf_free(i1);
    }
    magma_gpu_close(gpu);
    return failed;
}

// qsa_list on made score rows against the reference's selection, over pool counts around the one its
// floor starts at and up to 512K tokens, two and three words of marks a thread included. The rows:
// scattered values, the best pools side by side, all equal, few distinct values, rising, and two that
// mislead the floor, taken from 1,024 pools evenly spaced: those pools the highest, fewer or more of
// them than the list keeps, and those pools the lowest.
static int test_qsa_list(void) {
    enum { N_TOP = 512, POOL = 4, N_TOK = 2, N_SAMPLE = 1024, N_KIND = 8 };
    static const char *kind[N_KIND] = {"scattered", "side by side", "all equal", "few values", "rising",
                                       "100 sampled pools the highest", "every sampled pool the highest",
                                       "every sampled pool the lowest"};
    static const uint32_t pools[] = {513, 1024, 4095, 4096, 4097, 10000, 32704, 32769, 65472, 65537, 131071};
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL qsa list gpu: %s\n", err);
        return 1;
    }
    uint64_t s = 0x156a;
    int failed = 0;
    for (size_t c = 0; !failed && c < sizeof pools / sizeof pools[0]; c++) {
        // The second token closes one pool more than the first sees.
        const uint32_t n_pool = pools[c], pos = n_pool * POOL - N_TOK, n_sel = N_TOP * POOL + POOL - 1,
                       i_row = (uint32_t)(magma_k_flash_attn_idx_bytes(1, n_sel) / 4);
        magma_buf *sb = magma_buf_new(gpu, (uint64_t)N_TOK * n_pool * sizeof(float)),
                *ib = magma_buf_new(gpu, magma_k_flash_attn_idx_bytes(N_TOK, n_sel));
        float *sorted = malloc(n_pool * sizeof(float));
        uint8_t *vis = malloc((size_t)pos + N_TOK);
        if (!sb || !ib || !sorted || !vis) {
            printf("FAIL qsa list: out of memory\n");
            failed = 1;
        }
        for (int k = 0; !failed && k < N_KIND; k++) {
            float *x = magma_buf_ptr(sb);
            for (uint32_t t = 0; t < N_TOK; t++, x += n_pool) {
                const uint32_t np = (pos + t + 1) / POOL;
                for (uint32_t i = 0; i < n_pool; i++) {
                    const float r = (float)(mma_rng(&s) % 1000003) / 1000003.0f - 0.5f;
                    x[i] = k == 1 ? (i - n_pool / 3 < 700 ? 2.0f + r : r)
                         : k == 2 ? 0.25f
                         : k == 3 ? (float)(mma_rng(&s) % 5) - 2.5f
                         : k == 4 ? (float)i - 0.5f * (float)n_pool + 0.25f
                                  : r;
                }
                for (uint32_t j = 0; k >= 5 && j < (k == 5 ? 100 : N_SAMPLE); j++) {
                    const uint32_t at = k == 5 ? j * 10 : j;
                    x[(uint64_t)at * np / N_SAMPLE] += k == 7 ? -4.0f : 4.0f;
                }
            }
            const magma_arg a_s = {sb, 0}, a_i = {ib, 0};
            magma_batch *b = magma_batch_begin(gpu);
            int rc = !b || magma_k_qsa_list(b, N_TOP, POOL, pos, N_TOK, n_sel, a_s, a_i, err, sizeof err);
            if (b && magma_batch_end(b, err, sizeof err) != 0) rc = 1;
            if (rc) {
                printf("FAIL qsa list, %u pools, %s: %s\n", n_pool, kind[k], err);
                failed = 1;
            }
            for (uint32_t t = 0; !failed && t < N_TOK; t++) {
                const int32_t *got = (const int32_t *)magma_buf_ptr(ib) + (uint64_t)t * i_row;
                magma_ref_qsa_select((const float *)magma_buf_ptr(sb) + (uint64_t)t * n_pool, N_TOP, POOL, pos + t,
                                     sorted, vis);
                uint32_t j = 0;
                for (uint32_t i = 0; !failed && i <= pos + t; i++)
                    if (vis[i]) failed = j >= i_row || got[j++] != (int32_t)i;
                for (; !failed && j < i_row; j++) failed = got[j] != -1;
                if (failed)
                    printf("FAIL qsa list, %u pools, %s: token %u differs from the selection at entry %u\n", n_pool,
                           kind[k], t, j ? j - 1 : 0);
            }
        }
        if (!failed) printf("ok qsa list: %u pools, %d kinds of scores, the selection's cells in order\n", n_pool, N_KIND);
        free(sorted);
        free(vis);
        magma_buf_free(sb);
        magma_buf_free(ib);
    }
    magma_gpu_close(gpu);
    return failed;
}

// The DeltaNet launchers refuse what their kernels would read or write past: heads other than
// 128, no heads, a window under 2, an argument 16 bytes short; Ornith's shapes are accepted.
static int test_guards(void) {
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        printf("FAIL gpu: %s\n", err);
        return 1;
    }
    const uint32_t hd = 128, nk = 16, nv = 32, nch = 8192, dc = 4;
    const size_t state = (size_t)nv * hd * hd * sizeof(float), conv_state = (size_t)(dc - 1) * nch * sizeof(float);
    magma_buf *buf = magma_buf_new(gpu, state);  // the delta rule state, the largest argument
    magma_batch *b = buf ? magma_batch_begin(gpu) : NULL;
    int failed = 1;
    if (b) {
        memset(magma_buf_ptr(buf), 0, state);
        const magma_arg A = {buf, 0}, short_state = {buf, 16}, short_conv = {buf, state - conv_state + 16};
        int refused = 0;
        refused += magma_k_gated_delta_net(b, 64, nk, nv, 1, 0, A, A, A, A, A, A, A, A, A, A, err, sizeof err) != 0;
        refused += magma_k_gated_delta_net(b, hd, 0, nv, 1, 0, A, A, A, A, A, A, A, A, A, A, err, sizeof err) != 0;
        refused += magma_k_gated_delta_net(b, hd, nk, nv, 0, 0, A, A, A, A, A, A, A, A, A, A, err, sizeof err) != 0;
        refused +=
            magma_k_gated_delta_net(b, hd, nk, nv, 1, 0, A, A, A, A, A, A, A, short_state, A, A, err, sizeof err) != 0;
        refused +=
            magma_k_gated_delta_net(b, hd, nk, nv, 1, 0, A, A, A, A, A, A, A, A, short_state, A, err, sizeof err) != 0;
        refused += magma_k_conv(b, nch, 1, 1, A, A, A, A, A, err, sizeof err) != 0;
        refused += magma_k_conv(b, nch, MAGMA_CONV_MAX_DC + 1, 1, A, A, A, A, A, err, sizeof err) != 0;
        refused += magma_k_conv(b, nch, dc, 1, A, A, short_conv, A, A, err, sizeof err) != 0;
        refused += magma_k_conv(b, nch, dc, 1, A, A, A, short_conv, A, err, sizeof err) != 0;
        refused += magma_k_l2_norm(b, hd, nv * hd + 1, 1, 0, 1e-6f, A, A, err, sizeof err) != 0;
        // Ornith's attention: 16 query heads of 256 over 2 KV heads, a query row of 512 with its gate.
        const uint32_t ah = 256, anh = 16, ankv = 2, aqs = 2 * ah, n_rot = 64;
        const float scale = 0.0625f, base = 1e7f;
        const magma_arg short_tmp = {buf, state - magma_k_flash_attn_tmp_bytes(1, anh) + 16};
        const magma_arg short_half = {buf, state - (uint64_t)ankv * ah * 2 + 16};
        refused += magma_k_flash_attn(b, 128, anh, ankv, aqs, 1, 32, scale, A, A, A, A, A, A, err, sizeof err) != 0;
        refused += magma_k_flash_attn(b, ah, anh, 3, aqs, 1, 32, scale, A, A, A, A, A, A, err, sizeof err) != 0;
        refused += magma_k_flash_attn(b, ah, anh, ankv, aqs, 1, 33, scale, A, A, A, A, A, A, err, sizeof err) != 0;
        refused += magma_k_flash_attn(b, ah, anh, ankv, aqs, 0, 32, scale, A, A, A, A, A, A, err, sizeof err) != 0;
        refused +=
            magma_k_flash_attn(b, ah, anh, ankv, aqs, 1, 32, scale, A, A, A, A, short_tmp, A, err, sizeof err) != 0;
        // A verification's queries: more than MAGMA_FA_MAX_STEP, a cache past the last one's blocks, dense
        // first queries without index lists or all of them dense.
        refused += magma_k_flash_attn_steps(b, ah, anh, ankv, aqs, MAGMA_FA_MAX_STEP + 1, 0, 32, 0, 0, scale, A, A, A,
                                          A, A, A, A, 0, err, sizeof err) != 0;
        refused += magma_k_flash_attn_steps(b, ah, anh, ankv, aqs, 2, 0, 64, 0, 0, scale, A, A, A, A, A, A, A, 0, err,
                                          sizeof err) != 0;
        refused += magma_k_flash_attn_steps(b, ah, anh, ankv, aqs, 2, 30, 32, 0, 1, scale, A, A, A, A, A, A, A, 0, err,
                                          sizeof err) != 0;
        refused += magma_k_flash_attn_steps(b, ah, anh, ankv, aqs, 2, 30, 32, 31, 2, scale, A, A, A, A, A, A, A, 0, err,
                                          sizeof err) != 0;
        // The gate in the sparse write: a lone query's split read, query rows
        // with no room for it.
        refused += magma_k_flash_attn_sparse(b, ah, anh, ankv, aqs, 1, 64, 32, scale, A, A, A, A, A, A, A, 1, err,
                                           sizeof err) != 0;
        refused += magma_k_flash_attn_sparse(b, ah, anh, ankv, ah, 2, 64, 32, scale, A, A, A, A, A, A, A, 1, err,
                                           sizeof err) != 0;
        refused += magma_k_head_norm_rope(b, ah, ankv, 1, ah, ah, 63, 0, base, 1e-6f, 0, A, A, A, err, sizeof err) != 0;
        refused += magma_k_head_norm_rope(b, ah, ankv, 1, ah, ah, n_rot, 0, base, 1e-6f, 1, A, A, short_half, err,
                                        sizeof err) != 0;
        // The batched forms: two tokens a DeltaNet convolution row apart, two queries.
        const int accepted =
            magma_k_gated_delta_net(b, hd, nk, nv, 1, 0, A, A, A, A, A, A, A, A, A, A, err, sizeof err) == 0 &&
            magma_k_gated_delta_net(b, hd, nk, nv, 2, nch, A, A, A, A, A, A, A, A, A, A, err, sizeof err) == 0 &&
            magma_k_conv(b, nch, dc, 1, A, A, A, A, A, err, sizeof err) == 0 &&
            magma_k_conv(b, nch, dc, 2, A, A, A, A, A, err, sizeof err) == 0 &&
            magma_k_l2_norm(b, hd, 2 * nk, 1, 0, 1e-6f, A, A, err, sizeof err) == 0 &&
            magma_k_l2_norm(b, hd, 2 * nk, 2, nch, 1e-6f, A, A, err, sizeof err) == 0 &&
            magma_k_head_norm_rope(b, ah, anh, 1, aqs, aqs, n_rot, 5, base, 1e-6f, 0, A, A, A, err, sizeof err) == 0 &&
            magma_k_head_norm_rope(b, ah, ankv, 2, ah, ah, n_rot, 5, base, 1e-6f, 1, A, A, A, err, sizeof err) == 0 &&
            magma_k_to_f16(b, ankv * ah, A, A, err, sizeof err) == 0 &&
            magma_k_flash_attn(b, ah, anh, ankv, aqs, 1, 64, scale, A, A, A, A, A, A, err, sizeof err) == 0 &&
            magma_k_flash_attn(b, ah, anh, ankv, aqs, 2, 64, scale, A, A, A, A, A, A, err, sizeof err) == 0 &&
            magma_k_flash_attn_steps(b, ah, anh, ankv, aqs, 2, 31, 64, 0, 0, scale, A, A, A, A, A, A, A, 0, err,
                                   sizeof err) == 0 &&
            magma_k_flash_attn_sparse(b, ah, anh, ankv, aqs, 2, 64, 32, scale, A, A, A, A, A, A, A, 1, err,
                                    sizeof err) == 0 &&
            magma_k_sigmoid_mul(b, ah, anh, aqs, A, A, A, err, sizeof err) == 0;
        const int ran = magma_batch_end(b, err, sizeof err) == 0;  // the accepted ones, on zeros
        failed = report(refused == 23 && accepted && ran,
                        "DeltaNet and attention launchers refuse heads of 64 or 128, no heads, no tokens or queries, "
                        "a window of 1 or past MAGMA_CONV_MAX_DC, uneven head groups, a cache not in whole blocks, odd rotary, short "
                        "arguments, too many verification queries, a cache past their blocks or misplaced dense ones, "
                        "no kept states or "
                        "more than the tokens or the buffer holds, a sparse gate on one query or no room; batches of "
                        "two accepted");
    } else {
        printf("FAIL gpu: buffer allocation\n");
    }
    if (buf) magma_buf_free(buf);
    magma_gpu_close(gpu);
    return failed;
}

// The softmax of n logits in double, its log probabilities into lp.
static void log_probs(const float *logits, int n, double *lp) {
    double max = logits[0], sum = 0;
    for (int i = 1; i < n; i++) max = logits[i] > max ? logits[i] : max;
    for (int i = 0; i < n; i++) sum += exp(logits[i] - max);
    for (int i = 0; i < n; i++) lp[i] = logits[i] - max - log(sum);
}

// llama-perplexity's KL scoring: a distribution against its own record scores near zero with the
// same top token and its own log likelihood; a shifted one with another top token, the planted
// defect, scores the divergence computed directly in double. Then the base file reader on a small
// file, and on a copy one byte short, which it must refuse.
static int test_kld(void) {
    enum { NV = 1001, N_CTX = 4, N_CHUNK = 2 };
    static float base[NV], ours[NV];
    static double lp_base[NV], lp_ours[NV];
    static uint16_t rec[2 * ((NV + 1) / 2) + 4], got[2 * ((NV + 1) / 2) + 4];
    uint32_t s = 12345;
    for (int i = 0; i < NV; i++) {
        s = s * 1664525u + 1013904223u;
        base[i] = (float)(s >> 8) / (1 << 24) * 24.0f - 12.0f;  // some below the cut of 16
        ours[i] = base[i] + (i % 3 == 0 ? 1.5f : 0.0f);
    }
    base[7] = 14.0f;
    ours[7] = 13.0f;
    ours[11] = 15.0f;
    magma_kld_encode(NV, base, rec);
    log_probs(base, NV, lp_base);
    log_probs(ours, NV, lp_ours);
    double direct = 0;
    for (int i = 0; i < NV; i++)
        if (lp_base[i] > -16) direct += exp(lp_base[i]) * (lp_base[i] - lp_ours[i]);
    magma_kld k = {0};
    float dp_self, dp_shift;
    const double self = magma_kld_add(&k, NV, base, rec, 7, &dp_self);
    const double nll_self = k.sum_nll_base;
    const double shifted = magma_kld_add(&k, NV, ours, rec, 7, &dp_shift);
    // Rounding the record to the nearest step keeps the self divergence near 0; truncating would
    // shift it by about half a step, 1.2e-4 in log probability.
    const int scored = fabs(self) < 2e-5 && fabsf(dp_self) < 1e-3f && fabs(nll_self + lp_base[7]) < 1e-3 &&
                       fabs(shifted - direct) < 1e-3 && shifted > 1e-3 && k.n_same_top == 1 && k.count == 2 &&
                       fabs(k.sum_nll - k.sum_nll_base - (lp_base[7] - lp_ours[7])) < 1e-3;
    printf("   kld: self %.2e, shifted %.6f against %.6f computed directly\n", self, shifted, direct);
    int failed = report(scored, "kld: a record scores itself near 0, a shifted distribution its direct divergence");

    const char *dir = getenv("TMPDIR");
    char path[1024];
    snprintf(path, sizeof path, "%s/magma-kld-XXXXXX", dir && *dir ? dir : "/tmp");
    const int fd = mkstemp(path);
    FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
    int32_t tokens[N_CTX * N_CHUNK];
    for (int i = 0; i < N_CTX * N_CHUNK; i++) tokens[i] = i * 97 % NV;
    const int32_t head[3] = {N_CTX, NV, N_CHUNK};
    int wrote = f && fwrite("_logits_", 1, 8, f) == 8 && fwrite(head, sizeof head, 1, f) == 1 &&
                fwrite(tokens, sizeof tokens, 1, f) == 1;
    for (int c = 0; c < N_CHUNK && wrote; c++) wrote = fwrite(rec, sizeof rec, 1, f) == 1;
    wrote = f && fclose(f) == 0 && wrote;
    magma_kld_base b;
    char err[256];
    int read_ok = wrote && magma_kld_base_open(&b, path, err, sizeof err) == 0;
    if (read_ok) {
        read_ok = b.n_ctx == N_CTX && b.n_vocab == NV && b.n_chunk == N_CHUNK &&
                  memcmp(b.tokens, tokens, sizeof tokens) == 0;
        for (int c = 0; c < N_CHUNK && read_ok; c++)
            read_ok = magma_kld_base_read(&b, got, err, sizeof err) == 0 && memcmp(got, rec, sizeof rec) == 0;
        read_ok = read_ok && magma_kld_base_read(&b, got, err, sizeof err) != 0;  // no record past the last
        magma_kld_base_close(&b);
    }
    const int refused = wrote && truncate(path, 8 + sizeof head + sizeof tokens + N_CHUNK * sizeof rec - 1) == 0 &&
                        magma_kld_base_open(&b, path, err, sizeof err) != 0;
    if (fd >= 0) unlink(path);
    failed |= report(read_ok && refused, "kld: the base file reads back; a file one byte short is refused");
    return failed;
}

// The hardware profile's format: a hand-made profile parses to its values and
// chooses the fewest threads within MAGMA_PROFILE_NEAR of the best, from read and fill lines apart;
// each planted fault is refused (an unknown key, a key twice, one missing, a wrong value, a read,
// fill or wait measured twice, too many threads, no reads, no waits); a profile above the live
// values is refused in each of its three limits and one below is taken; a written profile reads
// back the same.
static int test_profile(void) {
    static const char good[] = "# comment\n"
                               "ram_bytes 17179869184\n"
                               "gpu_max_buffer_bytes 9534832640   # trailing comment\n"
                               "gpu_working_set_bytes 11453251584\n"
                               "cache Ornith.gguf 7700000000 6000000000 250000000\n"
                               "cache other.gguf 3000000000 3000000000 0\n"
                               "wait 0 0.35\n"
                               "wait 2.5 0.72\n"
                               "pause_us 28.5\n"
                               "read 8388608 1 5.0\n"
                               "read 8388608 2 6.5\n"
                               "read 8388608 4 6.8\n"
                               "read 1048576 4 6.35\n"
                               "read 1048576 8 6.67\n"
                               "fill 8388608 2 2.9\n"
                               "fill 8388608 4 3.4\n"
                               "fill 8388608 8 3.5\n";
    char err[512];
    magma_profile p, q;
    uint32_t threads = 0, threads_1m = 0, threads_fill = 0;
    double gbps = 0, gbps_1m = 0, gbps_fill = 0;
    // Reads: 6.5 is within 5% of 6.8 at 8 MiB, so 2 threads; 6.35 is 4.8% under 6.67 at 1 MiB, so 4.
    // Fills: 2.9 is 17% under 3.5, 3.4 within 5%, so 4; none at 1 MiB, where only reads were measured.
    const int parsed =
        magma_profile_parse(&p, good, err, sizeof err) == 0 && p.ram_bytes == 17179869184ull &&
        p.gpu_max_buffer_bytes == 9534832640ull && p.gpu_working_set_bytes == 11453251584ull && p.n_wait == 2 &&
        p.wait[0].idle_ms == 0 && p.wait[0].ms == 0.35 && p.wait[1].idle_ms == 2.5 && p.wait[1].ms == 0.72 &&
        p.pause_us == 28.5 && p.n_read == 8 && p.n_cache == 2 &&
        magma_profile_find_cache(&p, "/models/a/Ornith.gguf") == &p.cache[0] && p.cache[0].recommended == 7700000000ull &&
        p.cache[0].minimum == 6000000000ull && p.cache[0].gpu_overhead == 250000000ull &&
        p.cache[1].gpu_overhead == 0 && magma_profile_find_cache(&p, "Ornith") == NULL &&
        magma_profile_threads(&p, 8388608, 0, &threads, &gbps, err, sizeof err) == 0 && threads == 2 && gbps == 6.5 &&
        magma_profile_threads(&p, 1048576, 0, &threads_1m, &gbps_1m, err, sizeof err) == 0 && threads_1m == 4 &&
        magma_profile_threads(&p, 8388608, 1, &threads_fill, &gbps_fill, err, sizeof err) == 0 && threads_fill == 4 &&
        gbps_fill == 3.4 && magma_profile_threads(&p, 1048576, 1, &threads, &gbps, err, sizeof err) != 0 &&
        magma_profile_threads(&p, 4096, 0, &threads, &gbps, err, sizeof err) != 0;
    int failed = report(parsed, "profile: a hand-made profile parses, its models' caches with their "
                                "GPU overhead (0 too) found by file name; reads on 2 threads at 8 MiB and 4 at 1 MiB, "
                                "fills on 4 at 8 MiB, none at 4 KiB nor fills at 1 MiB");

#define HEAD "ram_bytes 1\ngpu_max_buffer_bytes 1\ngpu_working_set_bytes 1\npause_us 1\nwait 0 1\n"
    static const char *const planted[] = {
        HEAD "read 1 1 1\nswap 1\n",
        // An older profile's reserve is refused: auto reads the memory in use at each start (budget.h).
        HEAD "read 1 1 1\nreserve_bytes 1\n",
        "ram_bytes 1\n" HEAD "read 1 1 1\n",
        "ram_bytes 1\ngpu_max_buffer_bytes 1\npause_us 1\nwait 0 1\nread 1 1 1\n",
        "ram_bytes 1\ngpu_max_buffer_bytes 1\ngpu_working_set_bytes 1\nwait 0 1\nread 1 1 1\n",
        HEAD "read 1 1 1\ncache m.gguf 2 1 0\ncache m.gguf 2 1 0\n",
        HEAD "read 1 1 1\ncache m.gguf 1 2 0\n",
        HEAD "read 1 1 1\ncache m.gguf 0 0 0\n",
        HEAD "read 1 1 1\ncache m.gguf 2 1\n",
        HEAD "read 1 1 1\ncache m.gguf 2 1 -1\n",
        HEAD "read 1 1 1\ncache m.gguf 2 1 0x10\n",
        HEAD "read 1 1 1\nwait 1 -1\n",
        HEAD "read 1 1 1\nwait -1 1\n",
        HEAD "read 1 1 1\nwait 0 2\n",
        HEAD "read 1 1 1\nread 1 1 2\n",
        HEAD "read 1 1 1\nfill 1 1 1\nfill 1 1 2\n",
        HEAD "read 1 17 1\n",
        HEAD,
        "ram_bytes 1\ngpu_max_buffer_bytes 1\ngpu_working_set_bytes 1\npause_us 1\nread 1 1 1\n",
        "ram_bytes 0x10\ngpu_max_buffer_bytes 1\ngpu_working_set_bytes 1\npause_us 1\nwait 0 1\nread 1 1 1\n",
    };
    const int n_planted = (int)(sizeof planted / sizeof *planted);
    int refused = 0;
    for (int i = 0; i < n_planted; i++) refused += magma_profile_parse(&q, planted[i], err, sizeof err) != 0;
    // The planted texts differ from a valid one only in their fault: the same text without it parses,
    // a read and a fill of the same size and threads included.
    const int control = magma_profile_parse(&q, HEAD "read 1 1 1\nread 1 16 2\nfill 1 1 1\nwait 1 2\n"
                                              "cache m.gguf 2 1 0\ncache n.gguf 1 1 1\n", err, sizeof err) == 0;
#undef HEAD
    // A name the parser cannot give (a blank, a '#') is refused when set; setting a model again
    // replaces its line.
    const int named = magma_profile_set_cache(&q, "/a/b c.gguf", 2, 1, 0, err, sizeof err) != 0 &&
                      magma_profile_set_cache(&q, "/a/#c.gguf", 2, 1, 0, err, sizeof err) != 0 &&
                      magma_profile_set_cache(&q, "/a/", 2, 1, 0, err, sizeof err) != 0 &&
                      magma_profile_set_cache(&q, "/b/m.gguf", 5, 4, 3, err, sizeof err) == 0 && q.n_cache == 2 &&
                      q.cache[0].recommended == 5 && q.cache[0].minimum == 4 && q.cache[0].gpu_overhead == 3;
    failed |= report(refused == n_planted && control && named,
                     "profile: unknown key (the old reserve too), key twice, key missing (working set, pause), "
                     "negative wait, negative "
                     "idle, wait twice, read twice, fill twice, 17 threads, no reads, no waits, a hex value, a "
                     "model's cache twice, its minimum above the recommended, zero, a field missing, a negative or "
                     "hex GPU overhead refused; the same text without a fault taken; a cache line's name with a "
                     "blank, a '#' or empty refused, a model set again replaced");

    const uint64_t ram = p.ram_bytes, buf = p.gpu_max_buffer_bytes, ws = p.gpu_working_set_bytes;
    const int checked = magma_profile_check(&p, ram, buf, ws, err, sizeof err) == 0 &&
                        magma_profile_check(&p, ram + 1, buf + 1, ws + 1, err, sizeof err) == 0 &&
                        magma_profile_check(&p, ram - 1, buf, ws, err, sizeof err) != 0 &&
                        magma_profile_check(&p, ram, buf - 1, ws, err, sizeof err) != 0 &&
                        !strstr(err, "wired_limit_mb") &&
                        magma_profile_check(&p, ram, buf, ws - 1, err, sizeof err) != 0 && strstr(err, "wired_limit_mb=");
    failed |= report(checked, "profile: equal to or below this Mac taken, above it in memory, buffer or working set "
                              "refused, the working set alone naming iogpu.wired_limit_mb");

    const char *dir = getenv("TMPDIR");
    char path[1024];
    snprintf(path, sizeof path, "%s/magma-profile-XXXXXX", dir && *dir ? dir : "/tmp");
    const int fd = mkstemp(path);
    int same = 0;
    if (fd >= 0) {
        close(fd);
        same = magma_profile_write(&p, path, err, sizeof err) == 0 && magma_profile_load(&q, path, err, sizeof err) == 0 &&
               q.ram_bytes == p.ram_bytes && q.gpu_max_buffer_bytes == p.gpu_max_buffer_bytes &&
               q.gpu_working_set_bytes == p.gpu_working_set_bytes && fabs(q.pause_us - p.pause_us) < 1e-2 &&
               q.n_read == p.n_read && q.n_wait == p.n_wait &&
               q.n_cache == p.n_cache && memcmp(q.cache, p.cache, p.n_cache * sizeof *p.cache) == 0;
        for (uint32_t i = 0; same && i < p.n_wait; i++)
            same = fabs(q.wait[i].idle_ms - p.wait[i].idle_ms) < 1e-2 && fabs(q.wait[i].ms - p.wait[i].ms) < 1e-4;
        for (uint32_t i = 0; same && i < p.n_read; i++)
            same = q.read[i].block == p.read[i].block && q.read[i].threads == p.read[i].threads &&
                   q.read[i].fresh == p.read[i].fresh && fabs(q.read[i].gbps - p.read[i].gbps) < 1e-3;
        unlink(path);
    }
    failed |= report(same, "profile: a written profile reads back the same");

    // A profile replaced whole or not at all. In a read-only directory the check and the
    // write both fail and the old profile reads back unchanged; made writable again, the write replaces
    // it, keeps its mode and leaves no file beside it; a link in its place is refused and left a link.
    char dpath[1024], fpath[1100], lpath[1100];
    snprintf(dpath, sizeof dpath, "%s/magma-profiles-XXXXXX", dir && *dir ? dir : "/tmp");
    int whole = 0;
    if (mkdtemp(dpath)) {
        snprintf(fpath, sizeof fpath, "%s/profile.txt", dpath);
        snprintf(lpath, sizeof lpath, "%s/link.txt", dpath);
        magma_profile r = p;
        r.ram_bytes = p.ram_bytes / 2;
        struct stat st;
        whole = magma_profile_write(&p, fpath, err, sizeof err) == 0 && chmod(fpath, 0640) == 0 &&
                chmod(dpath, 0555) == 0 && magma_file_writable(fpath, err, sizeof err) != 0 &&
                magma_profile_write(&r, fpath, err, sizeof err) != 0 &&
                magma_profile_load(&q, fpath, err, sizeof err) == 0 && q.ram_bytes == p.ram_bytes;
        whole = chmod(dpath, 0700) == 0 && whole && magma_file_writable(fpath, err, sizeof err) == 0 &&
                magma_profile_write(&r, fpath, err, sizeof err) == 0 &&
                magma_profile_load(&q, fpath, err, sizeof err) == 0 && q.ram_bytes == r.ram_bytes &&
                stat(fpath, &st) == 0 && (st.st_mode & 0777) == 0640;
        DIR *d = opendir(dpath);
        int n_files = 0;
        for (struct dirent *de; d && (de = readdir(d));) n_files += de->d_name[0] != '.';
        if (d) closedir(d);
        whole = whole && n_files == 1 && symlink(fpath, lpath) == 0 &&
                magma_file_writable(lpath, err, sizeof err) != 0 && strstr(err, "not a regular file") &&
                magma_profile_write(&p, lpath, err, sizeof err) != 0 && lstat(lpath, &st) == 0 && S_ISLNK(st.st_mode);
        unlink(lpath);
        unlink(fpath);
        rmdir(dpath);
    }
    failed |= report(whole, "profile: a write into a read-only directory refused, its check too, the old profile "
                            "read back unchanged; once writable replaced, its mode kept, no file left beside it; a "
                            "link in its place refused and left a link");
    return failed;
}

// A command line read, given its model from the map at path and checked; magma_args_check's return, or 3
// when the map refuses it.
static int with_map(magma_models *m, const char *path, int argc, const char *const *argv, magma_args *a, char *err,
                    size_t err_len) {
    memset(m, 0, sizeof *m);
    const int rc = magma_args_read(argc, (char **)argv, a);
    if (rc != 0) return rc;
    return magma_models_apply(m, path, a, err, err_len) != 0 ? 3 : magma_args_check(a);
}

static int text_is(const magma_args *a, magma_opt o, const char *want) {
    const char *s = magma_args_text(a, o);
    return s && strcmp(s, want) == 0;
}

// The questions (ask.h) with every default taken: other questions go on, one asked again ends them, as
// its default was refused; the same question asked twice of an input takes both answers.
static int test_ask(void) {
    FILE *out = fopen("/dev/null", "w"), *in = tmpfile();
    if (!out || !in) {
        if (out) fclose(out);
        if (in) fclose(in);
        return report(0, "questions: a temporary file");
    }
    magma_ask_io io = magma_ask_open(in, out);
    io.defaults = 1;
    const char *a = magma_ask(&io, "Folder", "x"), *b = magma_ask(&io, "Port", "y"), *c = magma_ask(&io, "Port", "y");
    int ok = a && !strcmp(a, "x") && b && !strcmp(b, "y") && !c;
    fputs("1\n2\n", in);
    rewind(in);
    io = magma_ask_open(in, out);
    for (int k = 1; k <= 2; k++) {
        const char *s = magma_ask(&io, "Port", "y");
        ok &= s && atoi(s) == k;
    }
    fclose(in);
    fclose(out);
    return report(ok, "questions: a default refused ends them, an answer refused is asked again");
}

// The files magma prepares: a drafter's Q4_K blocks (dfconvert.h) and the realigned copy (realign.h).
static int test_convert(void) {
    int failed = 0;
    // 256 values of a fixed sequence, 256 a sixty-fourth as large, 256 zeros, 256 equal and negative.
    float x[1024] = {0};
    uint32_t u = 1;
    for (int i = 0; i < 512; i++) {
        u = u * 1103515245u + 12345u;
        x[i] = (float)((int)(u >> 16 & 0x7fff) - 16384) / 8192.0f * (i < 256 ? 1.0f : 1.0f / 64.0f);
    }
    for (int i = 768; i < 1024; i++) x[i] = -0.5f;
    uint8_t q[4 * 144];
    for (int b = 0; b < 4; b++) magma_quant_q4_k(x + 256 * b, q + 144 * b);
    // The hash is of the blocks a numpy port of llama.cpp's quantize_row_q4_K_ref writes for these values.
    failed |= report(magma_fnv64(q, sizeof q) == 0x2e79bf8972305d8full, "Q4_K blocks equal to the numpy reference's");

    const char *tmp = getenv("TMPDIR");
    char dir[1024], in[1100], out[1100], part[1110], err[1024] = "";
    snprintf(dir, sizeof dir, "%s/magma-convert-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return report(0, "realign: a temporary directory");
    snprintf(in, sizeof in, "%s/in.gguf", dir);
    snprintf(out, sizeof out, "%s/out.gguf", dir);
    snprintf(part, sizeof part, "%s.part", out);
    blob b;
    make_gguf(&b, MAGMA_T_F32, 256, 2, 2048, "test");
    for (int i = 0; i < 2048; i++) b.data[b.len - 2048 + (size_t)i] = (uint8_t)(i * 7);
    FILE *null = fopen("/dev/null", "w");
    uint64_t slices, on_grid;
    magma_gguf g;
    // A source named as the copy's temporary file is refused, and still whole after it.
    size_t kept_len = 0;
    char *kept = NULL;
    const int refused = null && magma_file_replace(part, b.data, b.len, err, sizeof err) == 0 &&
                        magma_realign(part, out, null, err, sizeof err) != 0 && strstr(err, "is the file read") &&
                        (kept = magma_file_read(part, b.len, &kept_len, err, sizeof err)) != NULL &&
                        kept_len == b.len && memcmp(kept, b.data, b.len) == 0;
    failed |= report(refused, "a GGUF named as its copy's temporary file refused and left whole");
    free(kept);
    unlink(part);
    int ok = null && magma_file_replace(in, b.data, b.len, err, sizeof err) == 0 &&
             magma_realign(in, out, null, err, sizeof err) == 0 && magma_gguf_open(&g, out, NULL, err, sizeof err) == 0;
    if (ok) {
        ok = g.alignment == 4096 && g.data_start % 4096 == 0 && access(part, F_OK) != 0;
        magma_gguf_close(&g);
    }
    if (!ok) printf("  %s\n", err);
    // The counts are optional: setup checks a copy it finds with neither.
    ok = ok && magma_realign_check(in, out, NULL, NULL, err, sizeof err) == 0;
    failed |= report(ok, "a GGUF realigned to 4 KiB, its bytes the original's");
    // One byte changed in the copy's data is found, and a copy there already is not written over.
    const int fd = open(out, O_RDWR);
    const uint8_t wrong = 0xA5;
    int found = fd >= 0 && pwrite(fd, &wrong, 1, 4096 + 1000) == 1 && close(fd) == 0 &&
                magma_realign_check(in, out, &slices, &on_grid, err, sizeof err) != 0 && strstr(err, "bytes differ") &&
                magma_realign(in, out, null, err, sizeof err) != 0 && strstr(err, "there already");
    failed |= report(found, "a changed byte in the copy found, an existing file not written over");
    if (null) fclose(null);
    unlink(in);
    unlink(out);
    rmdir(dir);
    return failed;
}

// A model of blocks 0 to n_blocks - 1, two experts of 4 rows of 32 values each, and one tensor more; the
// data's bytes count up from first.
static void make_moe_gguf(blob *b, uint32_t type, int n_blocks, const char *arch, uint8_t first) {
    static const char *const proj[] = {"gate", "up", "down"};
    const uint64_t size = (type == MAGMA_T_F32 ? 128 : type == MAGMA_T_Q4_0 ? 18 : 34) * 4 * 2, step = (size + 31) / 32 * 32;
    memset(b, 0, sizeof *b);
    put(b, "GGUF", 4);
    put_u32(b, 3);
    put_u64(b, (uint64_t)n_blocks * 3 + 1);
    put_u64(b, 1);
    put_str(b, "general.architecture");
    put_u32(b, MAGMA_V_STRING);
    put_str(b, arch);
    for (int i = 0; i <= n_blocks * 3; i++) {
        char name[64] = "t";
        if (i < n_blocks * 3) snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", i / 3, proj[i % 3]);
        put_str(b, name);
        put_u32(b, 3);
        put(b, (const uint64_t[]){32, 4, 2}, 24);
        put_u32(b, type);
        put_u64(b, step * (uint64_t)i);
    }
    b->len = (b->len + 31) / 32 * 32;
    for (uint64_t i = 0; i < step * ((uint64_t)n_blocks * 3 + 1); i++) b->data[b->len++] = (uint8_t)(first + i * 7);
}

// A mix (realign.h): the named blocks' experts are the second file's, all the rest the model's.
static int test_mix(void) {
    int failed = 0;
    const char *tmp = getenv("TMPDIR");
    char dir[1024], in[1100], donor[1100], other[1100], out[1100], part[1110], err[1024] = "";
    snprintf(dir, sizeof dir, "%s/magma-mix-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return report(0, "mix: a temporary directory");
    snprintf(in, sizeof in, "%s/in.gguf", dir);
    snprintf(donor, sizeof donor, "%s/donor.gguf", dir);
    snprintf(other, sizeof other, "%s/other.gguf", dir);
    snprintf(out, sizeof out, "%s/out.gguf", dir);
    snprintf(part, sizeof part, "%s.part", out);
    blob a, d, o;
    make_moe_gguf(&a, MAGMA_T_F32, 2, "test", 0);
    make_moe_gguf(&d, MAGMA_T_Q4_0, 2, "test", 100);
    make_moe_gguf(&o, MAGMA_T_Q4_0, 2, "tset", 100);
    FILE *null = fopen("/dev/null", "w");
    magma_gguf g, ga, gd;
    int ok = null && magma_file_replace(in, a.data, a.len, err, sizeof err) == 0 &&
             magma_file_replace(donor, d.data, d.len, err, sizeof err) == 0 &&
             magma_file_replace(other, o.data, o.len, err, sizeof err) == 0 &&
             magma_mix(in, donor, "1", out, null, err, sizeof err) == 0 && access(part, F_OK) != 0;
    // Read here with the parser alone, not with the check the command itself runs.
    uint64_t last = 0;  // where block 1's gate begins in the mix
    if (ok && magma_gguf_open(&g, out, NULL, err, sizeof err) == 0) {
        ok = magma_gguf_parse(&ga, a.data, a.len, NULL, err, sizeof err) == 0;
        if (ok && magma_gguf_parse(&gd, d.data, d.len, NULL, err, sizeof err) != 0) {
            magma_gguf_close(&ga);
            ok = 0;
        }
        if (ok) {
            uint8_t got[1024];
            ok = g.n_tensors == 7 && magma_gguf_find(&g, MAGMA_MIX_KEY) && !magma_gguf_find(&ga, MAGMA_MIX_KEY);
            for (uint64_t i = 0; ok && i < 7; i++) {
                const int mixed = i >= 3 && i < 6;
                const magma_tensor *w = mixed ? &gd.tensors[i] : &ga.tensors[i], *t = &g.tensors[i];
                const uint8_t *want = mixed ? d.data + gd.data_start + w->offset : a.data + ga.data_start + w->offset;
                ok = t->type == w->type && t->size == w->size && t->size <= sizeof got && t->offset % 4096 == 0 &&
                     pread(g.fd, got, t->size, (off_t)(g.data_start + t->offset)) == (ssize_t)t->size &&
                     memcmp(got, want, t->size) == 0;
            }
            last = g.data_start + g.tensors[3].offset;
            // Block 0 is the same in both files, and so is all the states' key took before mixes: block 1 tells
            // them apart. Without the mix's entry the two keys are one.
            magma_model *ma = calloc(1, sizeof *ma), *mg = calloc(1, sizeof *mg);
            int keys = ma && mg;
            for (int i = 0; keys && i < 2; i++) {
                magma_model *m = i ? mg : ma;
                m->gguf = i ? g : ga;
                m->hp.n_layer = 2;
                m->layers[1].router = &m->gguf.tensors[6];
                for (int il = 0; il < 2; il++) m->layers[il].exps[MAGMA_PROJ_GATE] = &m->gguf.tensors[il * 3];
            }
            if (keys) {
                const uint64_t ka = magma_model_states_key(ma), kg = magma_model_states_key(mg);
                mg->gguf.n_kv--;
                keys = ka != kg && magma_model_states_key(mg) == ka;
            }
            free(ma);
            free(mg);
            failed |= report(keys, "a mix's prompt states have a key of their own, though block 0 is the model's");
            magma_gguf_close(&ga);
            magma_gguf_close(&gd);
        }
        magma_gguf_close(&g);
    } else {
        ok = 0;
    }
    if (!ok) printf("  %s\n", err);
    failed |= report(ok, "a mix: block 1's experts the second file's, all the rest the model's");

    ok = magma_mix_check(in, donor, "0-1", out, NULL, NULL, err, sizeof err) != 0 &&
         magma_mix_check(in, donor, "0", out, NULL, NULL, err, sizeof err) != 0 &&
         magma_realign_check(in, out, NULL, NULL, err, sizeof err) != 0 &&
         magma_mix_check(in, donor, "1,1", out, NULL, NULL, err, sizeof err) == 0;
    const int fd = open(out, O_RDWR);
    const uint8_t wrong = 0xA5;
    ok = ok && fd >= 0 && pwrite(fd, &wrong, 1, (off_t)last + 10) == 1 &&
         magma_mix_check(in, donor, "1", out, NULL, NULL, err, sizeof err) != 0 && strstr(err, "bytes differ");
    if (fd >= 0) close(fd);
    unlink(out);
    failed |= report(ok, "a mix of other blocks than the ones named, or with a changed byte, found");

    // Every refusal leaves no file behind.
    static const char *const lists[] = {"", "a", "1-0", "1,", ",1", "0--1", "-1", "0-", "0 1", "2", "0-5"};
    ok = null != NULL;
    for (size_t i = 0; i < sizeof lists / sizeof *lists; i++)
        if (null && (magma_mix(in, donor, lists[i], out, null, err, sizeof err) == 0 || access(out, F_OK) == 0 ||
                     access(part, F_OK) == 0)) {
            printf("  layers \"%s\" accepted\n", lists[i]);
            unlink(out);
            ok = 0;
        }
    ok = ok && magma_mix(in, other, "1", out, null, err, sizeof err) != 0 && strstr(err, "one architecture");
    // Experts of a type with no routed kernel would make a file that no command runs.
    make_moe_gguf(&o, MAGMA_T_Q8_0, 2, "test", 100);
    ok = ok && magma_file_replace(other, o.data, o.len, err, sizeof err) == 0 &&
         magma_mix(in, other, "1", out, null, err, sizeof err) != 0 && strstr(err, "4 bits or fewer") &&
         access(out, F_OK) != 0 && access(part, F_OK) != 0;
    // The second file named as the mix's temporary file: refused, and still whole.
    size_t kept_len = 0;
    char *kept = NULL;
    ok = ok && magma_file_replace(part, d.data, d.len, err, sizeof err) == 0 &&
         magma_mix(in, part, "1", out, null, err, sizeof err) != 0 && strstr(err, "is the file read") &&
         (kept = magma_file_read(part, d.len, &kept_len, err, sizeof err)) != NULL && kept_len == d.len &&
         memcmp(kept, d.data, d.len) == 0;
    free(kept);
    failed |= report(ok, "a mix refused: bad layers, another architecture, experts magma does not run, the second file as the temporary one");
    if (null) fclose(null);
    unlink(part);
    unlink(in);
    unlink(donor);
    unlink(other);
    rmdir(dir);
    return failed;
}

// EXL3's experts (exl3.h): two experts of 128 by 128 in block 1 of a small model, from a folder's one file.
enum { EX_DIM = 128, EX_CODES = EX_DIM * EX_DIM / 4, EX_CODES_3 = EX_DIM * EX_DIM / 8 * 3, EX_EXPERTS = 2 };

static uint8_t ex_byte(int e, int p, int part, int i) {
    return (uint8_t)((uint32_t)(i + 1) * (2654435761u + 2u * (uint32_t)(e * 64 + p * 8 + part)) >> 19);
}

// The folder's file, its codes at bits a weight, the last matrix's at last. The scales are fp16 of 0.5 and
// up; gate and up have one input scale.
static size_t make_exl3_file(uint8_t *f, uint32_t mcg, int own_su, int bits, int last) {
    static const char *const proj[] = {"gate", "up", "down"}, *const what[] = {"trellis", "suh", "svh", "mcg"};
    static const char *const shape[] = {"[8,8,32]", "[128]", "[128]", "[]"};
    enum { PARTS = EX_EXPERTS * 3 * 4 };
    size_t size[PARTS];
    for (int k = 0; k < PARTS; k++)
        size[k] = k % 4 == 3 ? 4 : k % 4 ? 2 * EX_DIM : (k == PARTS - 4 ? last : bits) == 3 ? EX_CODES_3 : EX_CODES;
    char *h = (char *)f + 8;
    size_t n = 0, at = 0;
    n += (size_t)sprintf(h, "{\"__metadata__\":{\"format\":\"pt\"}");
    for (int k = 0; k < PARTS; at += size[k++])
        n += (size_t)sprintf(h + n, ",\"model.language_model.layers.1.mlp.experts.%d.%s_proj.%s\":{\"dtype\":\"%s\","
                             "\"shape\":%s,\"data_offsets\":[%zu,%zu]}", k / 12, proj[k / 4 % 3], what[k % 4],
                             k % 4 == 3 ? "I32" : k % 4 ? "F16" : "I16", size[k] == EX_CODES_3 ? "[8,8,48]" : shape[k % 4], at,
                             at + size[k]);
    h[n++] = '}';
    memcpy(f, &(uint64_t){n}, 8);
    n += 8;
    for (int k = 0; k < PARTS; k++) {
        const int e = k / 12, p = k / 4 % 3, part = k % 4;
        if (part == 3) memcpy(f + n, &mcg, 4);
        for (size_t i = 0; part == 0 && i < size[k]; i++) f[n + i] = ex_byte(e, p, 0, (int)i);
        for (int i = 0; part % 3 && i < EX_DIM; i++) {
            const int shared = part == 1 && p < 2 && !own_su;
            const uint16_t v = (uint16_t)(0x3800 | ex_byte(shared ? 0 : e, shared ? 0 : p, part, i));
            memcpy(f + n + 2 * (size_t)i, &v, 2);
        }
        n += size[k];
    }
    return n;
}

// y = W x of expert e's matrix p from the format's own words: weight t of a tile by inputs, then by
// outputs, is the 16 bits of the stream that end with its own, its value rounded to fp16; the rotations as signs, row by row.
static void ex_expected(int e, int p, int bits, const float *x, double *y) {
    static double c[EX_DIM][EX_DIM];  // [output][input]
    for (int tile = 0; tile < 64; tile++) {
        uint32_t w[24];
        uint8_t b[96];
        const int n = 32 * bits;
        for (int i = 0; i < n; i++) b[i] = ex_byte(e, p, 0, tile * n + i);
        memcpy(w, b, (size_t)n);
        for (int t = 0; t < 256; t++) {
            uint32_t v = 0;
            for (int j = 0; j < 16; j++) {
                const int bit = (bits * (t + 1) - 16 + j + 8 * n) % (8 * n);
                v = v << 1 | (w[bit / 32] >> (31 - bit % 32) & 1);
            }
            v = (v * 0xCBAC1FEDu & 0x8fff8fffu) ^ 0x3b603b60u;
            const uint8_t *half = (const uint8_t *)&v;
            const int in = t / 8 % 4 * 2 + (const int[]){0, 1, 8, 9}[t % 4], out = t / 32 + t % 8 / 4 * 8;
            c[tile % 8 * 16 + out][tile / 8 * 16 + in] = (double)(_Float16)(magma_f16(half) + magma_f16(half + 2));
        }
    }
    double r[EX_DIM] = {0};
    for (int i = 0; i < EX_DIM; i++)
        for (int k = 0; k < EX_DIM; k++) {
            const uint16_t su = (uint16_t)(0x3800 | ex_byte(p < 2 ? 0 : e, p < 2 ? 0 : p, 1, k));
            r[i] += (__builtin_popcount(i & k) & 1 ? -1 : 1) * (double)x[k] * magma_f16((const uint8_t *)&su);
        }
    for (int o = 0; o < EX_DIM; o++) {
        y[o] = 0;
        for (int k = 0; k < EX_DIM; k++) {
            double sum = 0;
            for (int i = 0; i < EX_DIM; i++) sum += c[k][i] * r[i];
            y[o] += (__builtin_popcount(o & k) & 1 ? -1 : 1) * sum;
        }
        const uint16_t sv = (uint16_t)(0x3800 | ex_byte(e, p, 2, o));
        y[o] *= magma_f16((const uint8_t *)&sv) / EX_DIM;
    }
}

static int write_file(const char *path, const void *p, size_t n) {
    char err[512];
    return magma_file_replace(path, p, n, err, sizeof err);
}

// A model of two blocks' experts and one tensor more, all of [128, 128, 2] in type, F32 or Q4_0, into out;
// its bytes are multiples of step. With b3, block 1's tensors of experts at 3 bits beside its own after
// them, by name alone. Its length.
static size_t make_exl3_model(uint8_t *out, uint32_t type, int step, int b3) {
    const int n = b3 ? 7 + MAGMA_B3_N : 7;
    const size_t size = type == MAGMA_T_F32 ? 131072 : 18432;
    blob b;
    memset(&b, 0, sizeof b);
    put(&b, "GGUF", 4);
    put_u32(&b, 3);
    put_u64(&b, (uint64_t)n);
    put_u64(&b, 1);
    put_str(&b, "general.architecture");
    put_u32(&b, MAGMA_V_STRING);
    put_str(&b, "test");
    for (int i = 0; i < n; i++) {
        char name[64] = "t";
        if (i < 6) snprintf(name, sizeof name, "blk.%d.%s", i / 3, magma_exl3_suffix[i % 3]);
        if (i > 6) snprintf(name, sizeof name, "blk.1.%s", magma_b3_suffix[i - 7]);
        put_str(&b, name);
        put_u32(&b, 3);
        put(&b, (const uint64_t[]){EX_DIM, EX_DIM, EX_EXPERTS}, 24);
        put_u32(&b, type);
        put_u64(&b, size * (uint64_t)i);
    }
    memcpy(out, b.data, b.len);
    const size_t head = (b.len + 31) / 32 * 32;
    for (size_t i = 0; i < (size_t)n * size; i++) out[head + i] = (uint8_t)(i * (size_t)step);
    return head + (size_t)n * size;
}

// Whether the two files hold the same bytes, more than none.
static int same_files(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    long n = 0;
    int same = fa && fb, ca = 0;
    while (same && (ca = getc(fa)) != EOF) {
        same = ca == getc(fb);
        n++;
    }
    same = same && getc(fb) == EOF && n > 0;
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

// Whether the model at path has block 1's experts as codes at bits a weight whose products are the format's
// and a changed bit's are not, and block 0's own, its gate the bytes at own. Its first codes' place in *gate_at.
static int ex_products(const char *path, const uint8_t *own_gate, int bits, uint64_t *gate_at) {
    char err[1024] = "";
    const size_t size = bits == 3 ? EX_CODES_3 : EX_CODES;
    int ok = 1;
    magma_gguf g;
    if (magma_gguf_open(&g, path, NULL, err, sizeof err) == 0) {
        ok = g.n_tensors == 12;
        const magma_tensor *t[MAGMA_EXL3_N];
        for (int k = 0; ok && k < MAGMA_EXL3_N; k++) {
            char name[64];
            snprintf(name, sizeof name, "blk.1.%s", magma_exl3_suffix[k]);
            t[k] = magma_gguf_tensor(&g, name);
            ok = t[k] && t[k]->type == (k < 3 ? magma_exl3_type((uint32_t)bits) : (uint32_t)MAGMA_T_F16) && t[k]->offset % 4096 == 0;
        }
        const magma_tensor *own = magma_gguf_tensor(&g, "blk.0.ffn_gate_exps.weight");
        ok = ok && own && own->type == MAGMA_T_F32 && memcmp(g.base + g.data_start + own->offset, own_gate, own->size) == 0;
        if (ok) *gate_at = g.data_start + t[0]->offset;
        double worst = 0, planted = 0;
        for (int e = 0; ok && e < EX_EXPERTS; e++)
            for (int p = 0; ok && p < 3; p++) {
                const uint8_t *at = g.base + g.data_start;
                static uint8_t codes[EX_CODES_3];
                float x[EX_DIM], y[EX_DIM], z[EX_DIM];
                double want[EX_DIM], d = 0, dz = 0, norm = 0;
                for (int i = 0; i < EX_DIM; i++) x[i] = (float)(ex_byte(e, p, 5, i) - 128) / 64.0f;
                ex_expected(e, p, bits, x, want);
                memcpy(codes, at + t[p]->offset + (size_t)e * size, size);
                const uint8_t *su = at + t[p < 2 ? MAGMA_EXL3_SU : MAGMA_EXL3_SU_DOWN]->offset + (p < 2 ? 0 : 2 * EX_DIM * e),
                              *sv = at + t[p == 0 ? MAGMA_EXL3_SV_GATE : p == 1 ? MAGMA_EXL3_SV_UP : MAGMA_EXL3_SV_DOWN]->offset +
                                    2 * EX_DIM * e;
                ok = magma_exl3_matvec(codes, (uint32_t)bits, su, sv, EX_DIM, EX_DIM, x, y) == 0;
                codes[777] ^= 0x10;
                ok = ok && magma_exl3_matvec(codes, (uint32_t)bits, su, sv, EX_DIM, EX_DIM, x, z) == 0;
                for (int i = 0; i < EX_DIM; i++) {
                    d += (y[i] - want[i]) * (y[i] - want[i]);
                    dz += (z[i] - want[i]) * (z[i] - want[i]);
                    norm += want[i] * want[i];
                }
                worst = fmax(worst, sqrt(d / norm));
                planted = p == 0 && e == 0 ? sqrt(dz / norm) : fmin(planted, sqrt(dz / norm));
            }
        ok = ok && worst < 1e-5 && planted > 1e-3;
        if (!ok) printf("  %llu tensors, relative error %.2g, planted %.2g\n", (unsigned long long)g.n_tensors, worst, planted);
        magma_gguf_close(&g);
    } else {
        ok = 0;
        printf("  %s\n", err);
    }
    return ok;
}

// A mix with a folder of EXL3's files: the codes in the kernels' order and the scales as tensors after the
// model's own, whose products are the format's; every refusal by name.
static int test_mix_exl3(void) {
    static uint8_t f[98304], model[4096 + 7 * 131072], donor[4096 + 7 * 18432], two[4096 + (7 + MAGMA_B3_N) * 131072];
    int failed = 0;
    const char *tmp = getenv("TMPDIR");
    char dir[1024], in[1100], both[1100], folder[1100], file[1200], beside[1200], out[1100], again[1110], q4[1100], direct[1100], err[1024] = "";
    snprintf(dir, sizeof dir, "%s/magma-exl3-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return report(0, "exl3: a temporary directory");
    snprintf(in, sizeof in, "%s/in.gguf", dir);
    snprintf(both, sizeof both, "%s/both.gguf", dir);
    snprintf(folder, sizeof folder, "%s/exl3", dir);
    snprintf(file, sizeof file, "%s/model.safetensors", folder);
    snprintf(beside, sizeof beside, "%s/._model.safetensors", folder);  // as macOS leaves on other disks
    snprintf(out, sizeof out, "%s/out.gguf", dir);
    snprintf(again, sizeof again, "%s/again.gguf", dir);
    snprintf(q4, sizeof q4, "%s/q4.gguf", dir);
    snprintf(direct, sizeof direct, "%s/direct.gguf", dir);
    const size_t model_len = make_exl3_model(model, MAGMA_T_F32, 7, 0), donor_len = make_exl3_model(donor, MAGMA_T_Q4_0, 11, 0),
                 head = model_len - 7 * 131072;
    const size_t len = make_exl3_file(f, 0xCBAC1FEDu, 0, 2, 2);
    FILE *null = fopen("/dev/null", "w");
    int ok = null && mkdir(folder, 0700) == 0 && write_file(in, model, model_len) == 0 &&
             write_file(file, f, len) == 0 && write_file(beside, f, 100) == 0 &&
             magma_mix(in, folder, "1", out, null, err, sizeof err) == 0;
    uint64_t gate_at = 0;
    ok = ok && ex_products(out, model + head, 2, &gate_at);
    if (!ok) printf("  %s\n", err);
    failed |= report(ok, "EXL3's experts into a model: codes and scales give the format's products, a changed bit does not");

    ok = null && magma_mix(in, out, "1", again, null, err, sizeof err) != 0 && strstr(err, "in the second file") &&
         access(again, F_OK) != 0;
    if (!ok) printf("  %s\n", err);
    failed |= report(ok, "a mix refused: EXL3's from a GGUF");

    // At 3 bits, over the model's own experts and over EXL3's at 2: one file.
    uint64_t at3 = 0;
    ok = null && write_file(file, f, make_exl3_file(f, 0xCBAC1FEDu, 0, 3, 3)) == 0 &&
         magma_mix(in, folder, "1", direct, null, err, sizeof err) == 0 && ex_products(direct, model + head, 3, &at3) &&
         magma_mix(out, folder, "1", again, null, err, sizeof err) == 0 && same_files(direct, again) &&
         !same_files(out, again);
    unlink(direct);
    unlink(again);
    ok = ok && write_file(file, f, make_exl3_file(f, 0xCBAC1FEDu, 0, 3, 2)) == 0 &&
         magma_mix(in, folder, "1", again, null, err, sizeof err) != 0 && strstr(err, "the bits of the layer's first") &&
         access(again, F_OK) != 0 && write_file(file, f, make_exl3_file(f, 0xCBAC1FEDu, 0, 2, 2)) == 0;
    if (!ok) printf("  %s\n", err);
    failed |= report(ok, "EXL3's experts at 3 bits: the format's products, over EXL3's at 2 too; two bits in a layer refused");

    magma_gguf g;
    // A GGUF's experts over EXL3's: the file is the one the model itself gives with them, no scale left.
    ok = null && write_file(q4, donor, donor_len) == 0 && magma_mix(in, q4, "1", direct, null, err, sizeof err) == 0 &&
         magma_mix(out, q4, "1", again, null, err, sizeof err) == 0 && same_files(direct, again) &&
         magma_mix_check(out, q4, "1", again, NULL, NULL, err, sizeof err) == 0 &&
         magma_mix_check(out, q4, "0", again, NULL, NULL, err, sizeof err) != 0;
    unlink(again);
    ok = ok && magma_mix(out, q4, "0", again, null, err, sizeof err) == 0 && !same_files(direct, again) &&
         magma_gguf_open(&g, again, NULL, err, sizeof err) == 0;
    if (ok) {
        ok = g.n_tensors == 12;
        magma_gguf_close(&g);
    }
    if (!ok) printf("  %s\n", err);
    failed |= report(ok, "a mix of a GGUF's experts over EXL3's: the block's scales go, another block's stay");
    unlink(again);

    // From a model whose block 1 has experts at 3 bits too, either donor's experts leave them out: the file is
    // the one of the model without. Another block's mix keeps them.
    ok = null && write_file(both, two, make_exl3_model(two, MAGMA_T_F32, 7, 1)) == 0 &&
         magma_mix(both, q4, "1", again, null, err, sizeof err) == 0 && same_files(direct, again) &&
         magma_mix_check(both, q4, "1", again, NULL, NULL, err, sizeof err) == 0;
    unlink(again);
    ok = ok && magma_mix(both, folder, "1", again, null, err, sizeof err) == 0 && same_files(out, again) &&
         magma_mix_check(both, folder, "1", again, NULL, NULL, err, sizeof err) == 0;
    unlink(again);
    ok = ok && magma_mix(both, q4, "0", again, null, err, sizeof err) == 0 && magma_gguf_open(&g, again, NULL, err, sizeof err) == 0;
    if (ok) {
        ok = g.n_tensors == 7 + MAGMA_B3_N && magma_gguf_tensor(&g, "blk.1.ffn_exl3_b3_ids.weight");
        magma_gguf_close(&g);
    }
    if (!ok) printf("  %s\n", err);
    failed |= report(ok, "a mix over a block with experts at 3 bits beside its own leaves them out, another block's stay");
    unlink(again);
    unlink(both);
    unlink(direct);
    unlink(q4);

    const int fd = open(out, O_RDWR);
    uint8_t byte = 0;
    ok = fd >= 0 && pread(fd, &byte, 1, (off_t)gate_at + 5000) == 1 && (byte ^= 1, 1) &&
         pwrite(fd, &byte, 1, (off_t)gate_at + 5000) == 1 &&
         magma_mix_check(in, folder, "1", out, NULL, NULL, err, sizeof err) != 0 && strstr(err, "bytes differ") != NULL;
    if (fd >= 0) close(fd);
    unlink(out);
    failed |= report(ok, "EXL3's experts into a model: a changed byte in the copy found");

    ok = null && magma_mix(in, folder, "0", out, null, err, sizeof err) != 0 && strstr(err, "none of the folder's files") &&
         write_file(file, f, make_exl3_file(f, 1, 0, 2, 2)) == 0 && magma_mix(in, folder, "1", out, null, err, sizeof err) != 0 &&
         strstr(err, "mcg codebook") && write_file(file, f, make_exl3_file(f, 0xCBAC1FEDu, 1, 2, 2)) == 0 &&
         magma_mix(in, folder, "1", out, null, err, sizeof err) != 0 && strstr(err, "input scales") &&
         write_file(file, f, len - 1) == 0 && magma_mix(in, folder, "1", out, null, err, sizeof err) != 0 &&
         unlink(file) == 0 && magma_mix(in, folder, "1", out, null, err, sizeof err) != 0 && strstr(err, "no safetensors file") &&
         access(out, F_OK) != 0;
    if (!ok) printf("  %s\n", err);
    failed |= report(ok, "EXL3's experts into a model refused: a layer not there, another codebook, input scales of an "
                         "expert's own, a cut file, an empty folder");
    if (null) fclose(null);
    unlink(out);
    unlink(file);
    unlink(beside);
    unlink(again);
    rmdir(folder);
    unlink(in);
    rmdir(dir);
    return failed;
}

// The read-ahead's fit (aheadfit.h): the solution w meets the ridge's own equation, (x'x + a I) w' =
// x'y with a the ridge's share of x'x's mean diagonal, summed here row by row over more rows than the
// fit takes at a time.
static int test_aheadfit(void) {
    enum { N = 1100, IN = 24, OUT = 3 };
    static float x[N * IN], y[N * OUT];
    uint32_t u = 7;
    for (int i = 0; i < N * IN; i++) {
        u = u * 1103515245u + 12345u;
        x[i] = (float)((int)(u >> 16 & 0x7fff) - 16384) / 8192.0f;
    }
    for (int r = 0; r < N; r++)
        for (int o = 0; o < OUT; o++) y[r * OUT + o] = x[r * IN + o] - 2 * x[r * IN + 5 + o] + (r % 3 == 0 ? 0.5f : 0);
    double w[OUT * IN], mean = 0, worst[2] = {0};
    char err[200] = "";
    int ok = 1;
    for (int i = 0; i < N * IN; i++) mean += (double)x[i] * x[i] / IN;
    // The second fit, a row short, is the defect the equation must find.
    for (int short_by = 0; ok && short_by < 2; short_by++) {
        ok = magma_aheadfit_ridge(x, y, N - (uint32_t)short_by, IN, OUT, w, err, sizeof err) == 0;
        for (int o = 0; ok && o < OUT; o++)
            for (int i = 0; i < IN; i++) {
                double left = MAGMA_AHEADFIT_RIDGE * mean * w[o * IN + i];
                for (int r = 0; r < N; r++) {
                    double guess = 0;
                    for (int j = 0; j < IN; j++) guess += w[o * IN + j] * x[r * IN + j];
                    left += x[r * IN + i] * (guess - y[r * OUT + o]);
                }
                worst[short_by] = fmax(worst[short_by], fabs(left) / mean);
            }
    }
    if (!ok) printf("  %s\n", err);
    int failed = report(ok && worst[0] < 1e-12 && worst[1] > 1e-6, "the read-ahead's fit solves its ridge equation");
    memset(x, 0, sizeof x);
    failed |= report(magma_aheadfit_ridge(x, y, N, IN, OUT, w, err, sizeof err) != 0 && *err,
                     "rows of zeros refused by the read-ahead's fit");
    return failed;
}

// What magma_benchmark_share handed over to be published.
typedef struct {
    int calls;
    char title[256], url[2048], path[64];
} benchmark_sent;

static void benchmark_record(void *ctx, const char *title, const char *url, const char *path, FILE *out) {
    benchmark_sent *s = ctx;
    (void)out;
    s->calls++;
    snprintf(s->title, sizeof s->title, "%s", title);
    snprintf(s->url, sizeof s->url, "%s", url);
    snprintf(s->path, sizeof s->path, "%s", path);
}

// The results' check in the benchmark: magma kl's lines read back, each text's figures on the terminal and
// in the report with no verdict of their own, one verdict at the end, a text missing refused, a reason for no check said.
static int test_benchmark_checks(const magma_benchmark_facts *with) {
    static const char *const names[MAGMA_CHECK_TEXTS] = {"code", "italian", "english", "tools", "writing"};
    magma_benchmark_facts f = *with;
    char said[2048] = "", title[256];
    magma_bytes b = {0};
    int ok = 1;
    for (int differs = 0; differs < 2 && ok; differs++) {
        FILE *kl = tmpfile(), *out = tmpfile();
        for (int k = 0; k < MAGMA_CHECK_TEXTS && kl; k++) {
            magma_check_result r = {.same = 0.8125, .want_same = 0.8125, .kl = 0.186981, .want_kl = 0.186981};
            snprintf(r.name, sizeof r.name, "%s", names[k]);
            if (differs && k == 1) r.kl = 0.412345;
            magma_check_print(&r, kl);
        }
        if ((ok = kl && out)) {
            rewind(kl);
            said[fread(said, 1, sizeof said - 1, kl)] = '\0';
            ok = magma_benchmark_checks(said, &f) == 0 && f.n_check == MAGMA_CHECK_TEXTS;
            for (int k = 0; k < f.n_check; k++) magma_benchmark_check_line(&f.check[k], out);
            rewind(out);
            said[fread(said, 1, sizeof said - 1, out)] = '\0';
            b.n = 0;
            magma_benchmark_title(&f, title);
            ok = ok && magma_benchmark_report(&b, &f) == 0 && magma_bytes_put(&b, "", 1) == 0 &&
                 strstr(said, "- code: KL 0.186981, expected 0.186981, difference +0.0%\n") &&
                 strstr(said, differs ? "- italian: KL 0.412345, expected 0.186981, difference +120.5%\n"
                                      : "- italian: KL 0.186981, expected 0.186981, difference +0.0%\n") &&
                 strstr(title, differs ? "results differ" : "results within the limits") &&
                 strstr(b.p, differs ? "| Italian | 81.2% | 81.2% | 0.412345 | 0.186981 | +120.5% |\n"
                                     : "| Italian | 81.2% | 81.2% | 0.186981 | 0.186981 | +0.0% |\n") &&
                 strstr(b.p, differs ? "**Results differ: the KL is 24.1% from its expected value on average, the limit is 8%.** "
                                       "This Mac's GPU may compute something wrong: please share this report.\n"
                                     : "**Everything within the limits: the KL is 0.0% from its expected value on average, "
                                       "the limit is 8%.**\n");
        }
        if (kl) fclose(kl);
        if (out) fclose(out);
    }
    ok = ok && magma_benchmark_checks("check code: same first choice 1.00%, expected 1.00%; KL 0.1, expected 0.1\n", &f) != 0 &&
         magma_benchmark_checks("results not checked: no reference for this model (key 12)\n", &f) == 0 && !f.n_check &&
         strcmp(f.not_checked, "no reference for this model") == 0;
    magma_bytes_free(&b);
    return report(ok, "benchmark: the results' check read, said and reported, one that differs and one not done too");
}

// The short check's reference and score (check.h): a file read back, one cut anywhere or with an id past the
// vocabulary refused; a model equal to the reference at 0 and one that is not at the divergence's own value;
// the steps of a text with no prompt; the verdict on what rounding and planted defects gave, and on a number that is not one.
static int test_check(void) {
    enum { NV = 64, N = 40, FIRST = 8 };
    magma_bytes b = {0};
    const uint32_t head[3] = {NV, MAGMA_CHECK_TOP, MAGMA_CHECK_TEXTS};
    float logits[NV];
    double sum = 0;
    for (int i = 0; i < NV; i++) logits[i] = (float)(3 - 0.25 * i), sum += exp(logits[i]);
    int bad = magma_bytes_put(&b, "MAGMACHK", 8) || magma_bytes_put(&b, head, sizeof head);
    for (int k = 0; k < MAGMA_CHECK_TEXTS; k++) {
        char name[16] = "text";
        const uint32_t size[3] = {k == MAGMA_CHECK_TEXTS - 1 ? 0 : FIRST, FIRST, N};
        bad = bad || magma_bytes_put(&b, name, sizeof name) || magma_bytes_put(&b, size, sizeof size);
        for (uint32_t i = 0; i < N; i++) bad = bad || magma_bytes_put(&b, &i, sizeof i);
        for (int i = 0; i < (N - FIRST) * MAGMA_CHECK_TOP; i++) {
            const magma_check_prob p = {(uint32_t)i % MAGMA_CHECK_TOP, (float)(logits[i % MAGMA_CHECK_TOP] - log(sum))};
            bad = bad || magma_bytes_put(&b, &p, sizeof p);
        }
    }
    magma_check_ref r, cut;
    char err[256] = "";
    int ok = !bad && magma_check_ref_read(&r, b.p, b.n, err, sizeof err) == 0;
    if (!ok) {
        printf("  %s\n", err);
        magma_bytes_free(&b);
        return report(0, "the short check's reference read");
    }
    for (size_t n = 0; n < b.n && ok; n += n < 64 ? 1 : 997) ok = magma_check_ref_read(&cut, b.p, n, err, sizeof err) != 0;
    const uint32_t past = NV;
    memcpy(b.p + 8 + sizeof head + 16 + 12, &past, sizeof past);
    ok = ok && magma_check_ref_read(&cut, b.p, b.n, err, sizeof err) != 0;
    int failed = report(ok, "the short check's reference read, one cut or with an id past the vocabulary refused");
    magma_check_sum same = {0}, off = {0};
    const magma_check_text *t = &r.text[MAGMA_CHECK_TEXTS - 1];
    magma_check_add(&same, logits, NV, t->top);
    float other[NV];
    double q = 0, want = 0, rest_p = 1, rest_q = 1;
    for (int i = 0; i < NV; i++) other[i] = i == 1 ? 5 : logits[i], q += exp(other[i]);
    for (int i = 0; i < MAGMA_CHECK_TOP; i++) {
        const double pi = exp(logits[i]) / sum, qi = exp(other[i]) / q;
        want += pi * log(pi / qi), rest_p -= pi, rest_q -= qi;
    }
    want += rest_p * log(rest_p / rest_q);
    magma_check_add(&off, other, NV, t->top);
    ok = same.same == 1 && fabs(same.kl) < 1e-6 && off.same == 0 && want > 0.1 && fabs(off.kl - want) < 1e-6;
    uint32_t pos = 0;
    for (uint32_t n = 1; pos < N; pos += n, n = n % 8 + 1) ok = ok && magma_check_step(t, pos) == (n < N - pos ? n : N - pos);
    ok = ok && magma_check_step(&r.text[0], FIRST) == 8 && magma_check_step(&r.text[0], N - 3) == 3;
    const magma_check_want w = {1, 0.2};
    const magma_check_sum s = {.n = 10, .same = 8, .kl = 2.5};
    const magma_check_result scored = magma_check_score(t, &s, w);
    ok = ok && scored.same == 0.8 && scored.want_same == 1 && fabs(magma_check_off(&scored) - 0.25) < 1e-9;
    // The KL over the expected one: a last bit changed on the two Qwen4 files, then weights 3% and 10% off.
    static const struct {
        double kl[MAGMA_CHECK_TEXTS];
        int within;
    } seen[] = {{{1, 1, 1, 1, 1}, 1},
                {{1.019, 1.002, 0.976, 1.165, 0.998}, 1},
                {{0.936, 0.946, 0.985, 0.906, 1.003}, 1},
                {{1.090, 0.989, 1.081, 0.719, 1.089}, 0},
                {{1.538, 1.148, 1.390, 0.761, 1.488}, 0},
                {{1, 1, NAN, 1, 1}, 0}};
    for (size_t i = 0; i < sizeof seen / sizeof *seen; i++) {
        magma_check_result five[MAGMA_CHECK_TEXTS];
        char said[MAGMA_CHECK_SAID];
        for (int k = 0; k < MAGMA_CHECK_TEXTS; k++) five[k] = (magma_check_result){.kl = 0.2 * seen[i].kl[k], .want_kl = 0.2};
        ok = ok && magma_check_verdict(five, said) == seen[i].within && strstr(said, "the limit is 8%.") &&
             (strncmp(said, "Everything within the limits", 28) == 0) == seen[i].within;
    }
    magma_check_ref_free(&r);
    magma_bytes_free(&b);
    failed |= report(ok, "the short check's divergence, steps and verdict");
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s/qwen4-35b-a3b.bin", magma_check_dir());
    ok = magma_check_ref_open(&r, path, err, sizeof err) == 0;
    for (int k = 0; ok && k < MAGMA_CHECK_TEXTS; k++) ok = r.text[k].n > r.text[k].n_prompt;
    magma_check_ref_free(&r);
    return report(ok, "the short check's own reference opens") | failed;
}

// magma benchmark's text is the one of every version since 0.1.6, the command's first, byte for byte: a changed text
// changes the drafts accepted, and with them the speed a report shows.
static int test_benchmark_text(void) {
    char err[256] = "";
    size_t len = 0;
    char *text = magma_file_read(magma_benchmark_text(), 1 << 20, &len, err, sizeof err);
    const int ok = text && len == 30397 && magma_fnv64(text, len) == 0x5bb48899af4bda07ull;
    if (!text) printf("%s\n", err);
    free(text);
    return report(ok, "magma benchmark's text is unchanged");
}

// magma benchmark's reading of a round and its report: the figures of a run's output as printed, one with
// a line missing refused; a path's folders never in the report, a name of the Mac or its user withheld
// wherever it sits in the file's name, and Markdown's own characters left out.
static int test_benchmark(void) {
    static const char run[] = "memory: auto budget 9.67 GB; forward 0.50, 1021 experts at 3 bits 1.24, GPU overhead 0.10\n"
                              "expert cache: 7.45 GB of slots for 10.05 GB of experts, empty, streaming\n"
                              "Metal holds 9.86 GB after the open, wired memory +9.88 GB since the open\n"
                              "Metal holds 9.99 GB at the end, wired memory +9.88 GB since the open\n"
                              "expert cache: 7099 experts read as whole layers, 7.10 GB in 1.52 s\n"
                              "gen 0 19 p 0.3 second 18 p 0.3 '4'\n"
                              "prompt 7936 tokens in 15.2 s, 520.4 tok/s; 256 generated in 3.6 s, 14.10 ms per token\n"
                              "76 steps after the prompt, 244 tokens drafted, 183 accepted (75.0%), 3.355 tokens a step\n";
    static const char whole[] = "expert cache: 10.05 GB read in 3.31 s\n"
                                "Metal holds 12.40 GB after the open, wired memory +12.41 GB since the open\n"
                                "prompt 7936 tokens in 15.2 s, 520.4 tok/s; 256 generated in 3.6 s, 14.1 ms per token\n";
    magma_benchmark_round r, w, none;
    int ok = magma_benchmark_parse(run, &r) == 0 && r.n_prompt == 7936 && r.n_reply == 256 && r.read == 520.4 &&
             fabs(r.decode - 70.92) < 0.01 && r.cached == 7.45 && r.experts == 10.05 && r.held == 9.86 &&
             r.n_b3 == 1021 && fabs(r.accepted - 0.75) < 1e-9 && magma_benchmark_parse(whole, &w) == 0 && w.n_b3 == 0 &&
             w.accepted < 0 && w.cached == 10.05 && w.experts == 10.05 && w.held == 12.40 &&
             magma_benchmark_parse(strstr(run, "Metal"), &none) != 0 && magma_benchmark_parse("", &none) != 0;
    int failed = report(ok, "benchmark: a round's figures read from a run's output, one with a line missing refused");
    static const char *const words[] = {"jane", "studio-of-jane", ""};
    magma_benchmark_facts f = {.model_bytes = 24546591008u, .ram_bytes = 17179869184u, .gpu_cores = 16,
                               .arch = "qwen4exp", .mac = "MacBookPro18,1", .chip = "Apple M1 Pro", .macos = "27.2",
                               .options = "`--experts 7`", .round = {r, r},
                               .not_checked = "no reference for this model"};
    static const struct {
        const char *path, *want;
    } files[] = {{"/Users/jane/models/Qwen4-IQ2_S.gguf", "| Model | Qwen4-IQ2_S.gguf |"},
                 {"/m/for-Jane-IQ2_S.gguf", "| Model | name withheld"},
                 {"x|[y](http:z).gguf", "| Model | xyhttpz.gguf |"}};
    ok = 1;
    for (size_t k = 0; k < sizeof files / sizeof *files; k++) {
        magma_bytes b = {0};
        magma_benchmark_model(files[k].path, words, 3, f.model);
        ok = ok && magma_benchmark_report(&b, &f) == 0 && magma_bytes_put(&b, "", 1) == 0 && strstr(b.p, files[k].want) &&
             !strcasestr(b.p, "jane") && !strstr(b.p, "/m") && !strstr(b.p, "models") &&
             strstr(b.p, "| 2 | 520 tok/s | 70.9 tok/s | 75% |") &&
             strstr(b.p, "| 9.86 GB, 74% of the experts in it, 1021 at 3 bits |") &&
             strncmp(b.p, "**520 tok/s read, 71 tok/s written**\n", 37) == 0 &&
             strstr(b.p, "\n**Results not checked: no reference for this model.**\n");
        magma_bytes_free(&b);
    }
    failed |= report(ok, "benchmark: a report with no folder and no name of the Mac or its user");
    failed |= test_benchmark_checks(&f);
    // Only an explicit ok publishes, once, with the title shown and the report as the whole text.
    static const struct {
        const char *answer;
        int sent;
    } answers[] = {{"", 0}, {"\n", 0}, {"no\n", 0}, {"n\n", 0}, {"okay then\n", 0}, {"not ok\n", 0}, {"o\n", 0},
                   {"ok\n", 1}, {" OK \n", 1}, {"yes\n", 1}, {"y\n", 1}};
    static const char text[] = "| Mac | 100% & more |\n# \303\251?";
    magma_bytes body = {0};
    ok = magma_bytes_puts(&body, text) == 0;
    for (size_t k = 0; k < sizeof answers / sizeof *answers && ok; k++) {
        FILE *in = tmpfile(), *out = tmpfile();
        benchmark_sent got = {0};
        char said[1024] = "";
        if ((ok = in && out)) {
            fputs(answers[k].answer, in);
            rewind(in);
            magma_ask_io io = magma_ask_open(in, out);
            const int sent = magma_benchmark_share(&io, &f, &body, "/m/r.md", benchmark_record, &got);
            rewind(out);
            said[fread(said, 1, sizeof said - 1, out)] = '\0';
            ok = sent == answers[k].sent && got.calls == sent && strstr(said, "public issue") &&
                 strstr(said, "under your GitHub name") && (strstr(said, "Nothing was sent.") != NULL) == !sent;
        }
        if (ok && got.calls)
            ok = strstr(said, got.title) && strcmp(got.path, "/m/r.md") == 0 &&
                 strcmp(got.url, "https://github.com/volcanicminds/magma/issues/new?title=Benchmark%3A%20"
                                 "Apple%20M1%20Pro%2C%2016%20GB%2C%20magma%20" MAGMA_VERSION
                                 "%3A%20520%20read%2C%2071%20written%2C%20results%20not%20checked"
                                 "&body=%7C%20Mac%20%7C%20100%25%20%26%20more%20%7C%0A%23%20%C3%A9%3F") == 0;
        if (in) fclose(in);
        if (out) fclose(out);
    }
    magma_bytes_free(&body);
    return report(ok, "benchmark: published after an ok only, with the report as its whole text") | failed;
}

// The map of the user's models (models.h) and the command lines it completes.
// The latest release's address against this version: what setup tells the user, and what it never prints.
static int test_release(void) {
#define TAG "https://" MAGMA_REPO "/releases/tag/"
    static const struct { const char *url, *ours, *want; } v[] = {
        {TAG "v0.2.6", "0.2.5", "0.2.6"},      {TAG "v0.2.6", "0.2.6-dev", "0.2.6"}, {TAG "v0.10.0", "0.9.9", "0.10.0"},
        {TAG "v1.0.0", "0.2.5", "1.0.0"},      {TAG "v0.2.5", "0.2.5", NULL},        {TAG "v0.2.5", "0.2.6-dev", NULL},
        {TAG "v0.2.9", "0.10.0", NULL},        {TAG "v0.9.9", "1.0.0", NULL},        {"", "0.2.5", NULL},
        {TAG "v9.9", "0.2.5", NULL},           {TAG "v9.9.9-rc1", "0.2.5", NULL},    {TAG "9.9.9", "0.2.5", NULL},
        {TAG "v99999.0.0", "0.2.5", NULL},     {TAG "v9.9.9\033[2J", "0.2.5", NULL}, {TAG, "0.2.5", NULL},
        {"https://" MAGMA_REPO "/releases", "0.2.5", NULL}};
#undef TAG
    int ok = 1;
    for (size_t k = 0; k < sizeof v / sizeof *v; k++) {
        char got[32] = "";
        const int newer = magma_release_newer(v[k].url, v[k].ours, got);
        ok = ok && newer == (v[k].want != NULL) && strcmp(got, newer ? v[k].want : "") == 0;
    }
    return report(ok, "release: a newer one told by its numbers, a -dev older than its release, any other address refused");
}

// magma_json_escape against a character by character one, and read back by the parser.
static int test_json_escape(void) {
    enum { MOST = 400 };
    int same = 1, back = 1, seen = 0;
    uint32_t rng = 3;
    for (int c = 0; c < 3000 && same && back; c++) {
        char text[MOST];
        magma_bytes got = {0}, want = {0}, doc = {0};
        const size_t n = (size_t)c % MOST;
        for (size_t i = 0; i < n; i++) {
            rng = rng * 1664525u + 1013904223u;
            const uint32_t r = rng >> 16;
            // Runs of plain text between the escaped ones; c % 3 == 0: every byte value, UTF-8 or not.
            text[i] = (char)(c % 3 == 0 ? r & 0xff : r % 5 ? 'a' + r % 26 : "\"\\\n\t\r\b\f\x01\x1f\x7f"[r / 5 % 10]);
        }
        int oom = magma_json_escape(&got, text, n);
        for (size_t i = 0; i < n; i++) {
            static const char from[] = "\"\\\b\f\n\r\t", to[] = "\"\\bfnrt";
            const unsigned char b = (unsigned char)text[i];
            const char *e = b ? strchr(from, b) : NULL;
            char u[8];
            if (e) snprintf(u, sizeof u, "\\%c", to[e - from]);
            else if (b < 0x20) snprintf(u, sizeof u, "\\u%04x", b);
            oom |= e || b < 0x20 ? magma_bytes_puts(&want, u) : magma_bytes_put(&want, &text[i], 1);
        }
        same = !oom && got.n == want.n && (!n || !memcmp(got.p, want.p, n));
        if (c % 3) {
            char err[128];
            oom = magma_bytes_puts(&doc, "\"") || magma_bytes_put(&doc, got.n ? got.p : "", got.n) || magma_bytes_puts(&doc, "\"");
            magma_json_doc *d = oom ? NULL : magma_json_parse(doc.p, doc.n, err, sizeof err);
            const magma_json *j = d ? magma_json_root(d) : NULL;
            back = j && j->type == MAGMA_J_STRING && j->str.len == n && !memcmp(j->str.s, text, n);
            magma_json_free(d);
        }
        // planted: a byte of the text changed
        if (n) {
            magma_bytes off = {0};
            text[n / 2] = text[n / 2] == 'z' ? 'y' : 'z';
            seen += !magma_json_escape(&off, text, n) && (off.n != got.n || memcmp(off.p, got.p, got.n) != 0);
            magma_bytes_free(&off);
        }
        magma_bytes_free(&got);
        magma_bytes_free(&want);
        magma_bytes_free(&doc);
    }
    return report(same && back && seen > 2900, "json: text escaped as character by character, and read back the same");
}

// The files found beside a model, and the drafter a command line gives: its own, the one beside the model, none.
static int test_beside(void) {
    const char *tmp = getenv("TMPDIR");
    char dir[900], gguf[1000], file[PATH_MAX], beside[PATH_MAX], deep[PATH_MAX + 8];
    snprintf(dir, sizeof dir, "%s/magma-beside-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return report(0, "beside: a temporary directory");
    snprintf(gguf, sizeof gguf, "%s/m.gguf", dir);
    snprintf(file, sizeof file, "%s.dflash", gguf);
    memset(deep, 'a', sizeof deep);
    deep[PATH_MAX - 7] = '\0';  // with .dflash and the 0 after it, one byte past PATH_MAX
    int names = strcmp(magma_path_base(gguf), "m.gguf") == 0 && strcmp(magma_path_base("m"), "m") == 0 &&
                strcmp(magma_path_base("/m/"), "") == 0 && !magma_path_beside(gguf, ".dflash", beside) &&
                strcmp(beside, file) == 0 && !magma_path_beside(gguf, ".dflash", NULL) &&
                !magma_path_beside(deep, ".dflash", beside) && !*beside && magma_file_size(file) == 0 &&
                magma_file_size(dir) == 0;
    // Per command line: the drafter with none beside the model, and with one (b: that one).
    static const struct { const char *opt[2], *alone, *with; } v[] = {
        {{NULL, NULL}, NULL, "b"}, {{"--dflash", "/d"}, "/d", "/d"}, {{"--no-draft", NULL}, NULL, NULL},
        {{"--mtp", NULL}, NULL, NULL}, {{"--draft", "4"}, NULL, NULL}, {{"--exact", NULL}, NULL, "b"}};
    int chosen = 1;
    for (int there = 0; there < 2; there++) {
        if (there) {
            FILE *f = fopen(file, "w");
            names = names && f && fputs("abc", f) >= 0 && fclose(f) == 0 && magma_file_size(file) == 3 &&
                    magma_path_beside(gguf, ".dflash", NULL) && !magma_path_beside(gguf, ".ahead", NULL);
        }
        for (size_t k = 0; k < sizeof v / sizeof *v; k++) {
            char *argv[8] = {"magma", "generate", gguf, "8", "/ids"};
            int argc = 5;
            for (int o = 0; o < 2 && v[k].opt[o]; o++) argv[argc++] = (char *)v[k].opt[o];
            magma_args a;
            const int parsed = magma_args_parse(argc, argv, &a) == 0;
            const char *got = parsed ? magma_args_drafter(&a, gguf, beside) : NULL, *want = there ? v[k].with : v[k].alone;
            if (want && !strcmp(want, "b")) want = file;
            chosen = chosen && parsed && !got == !want && (!got || strcmp(got, want) == 0);
            magma_args_free(&a);
        }
    }
    unlink(file);
    rmdir(dir);
    return report(names, "beside: a file named as the model with a suffix, a path too long for one, sizes of files only") |
           report(chosen, "beside: the drafter given, else the one beside the model unless another draft or none is asked");
}

// The settings file: every option of serve written and read back into the same command line.
static int test_settings(void) {
    const char *tmp = getenv("TMPDIR");
    char dir[1024], path[1100], old[1100], err[512] = "";
    snprintf(dir, sizeof dir, "%s/magma-settings-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return report(0, "settings: a temporary directory");
    snprintf(path, sizeof path, "%s/a \"b\".json", dir);
    snprintf(old, sizeof old, "%s/old.json", dir);
    char *argv[] = {"magma", "--cache", "6.5", "--experts", "4", "serve", "/m/a \"model\" \\ \xC3\xA9.gguf", "--ctx", "16384",
                    "--port", "8081", "--temp", "0.25", "--state-dir", "/tmp/x y", "--state-gb", "1.5", "--docker"};
    magma_args a, b;
    int argc = 0, ok = magma_args_parse((int)(sizeof argv / sizeof argv[0]), argv, &a) == 0;
    char **back = NULL;
    if (!ok) return report(0, "settings: a command line to write");
    // The file replaced, not written in place: a second name of the old one still reads it whole.
    FILE *f = fopen(path, "w");
    const int linked = f && fputs("old", f) >= 0 && fclose(f) == 0 && link(path, old) == 0;
    ok = magma_settings_write(path, &a, err, sizeof err) == 0 &&
         magma_settings_argv(path, "magma", &argc, &back, err, sizeof err) == 0;
    int same = ok && magma_args_parse(argc, back, &b) == 0;
    if (same) {
        same = b.cmd == a.cmd && b.n_pos == a.n_pos && !strcmp(a.pos[0], b.pos[0]);
        for (int o = MAGMA_OPT_NONE + 1; o < MAGMA_OPT_COUNT; o++) {
            if (!magma_cmd_takes(a.cmd, (magma_opt)o) || magma_opts[o].state == MAGMA_OPT_DIAGNOSTIC) continue;
            const char *x = magma_args_text(&a, (magma_opt)o), *y = magma_args_text(&b, (magma_opt)o);
            const int eq = magma_args_num(&a, (magma_opt)o) == magma_args_num(&b, (magma_opt)o) &&
                           (magma_opts[o].type != MAGMA_T_TEXT || (!x == !y && (!x || !strcmp(x, y))));
            if (!eq) printf("  %s: %s, read back %s\n", magma_opts[o].name, x ? x : "none", y ? y : "none");
            same &= eq;
        }
        magma_args_free(&b);
    }
    if (!same) printf("  %s\n", err);
    int failed = report(same, "settings: a command line written to its file reads back the same");
    size_t old_len = 0;
    char *old_text = linked ? magma_file_read(old, 64, &old_len, err, sizeof err) : NULL;
    failed |= report(old_text && old_len == 3 && !memcmp(old_text, "old", 3),
                     "settings: the old file is replaced whole, never written over");
    free(old_text);
    unlink(old);
    for (int i = 0; back && i < argc; i++) free(back[i]);
    free(back);
    magma_args_free(&a);
    unlink(path);
    rmdir(dir);
    return failed;
}

// Whether two options set in a exclude each other.
static int args_clash(const magma_args *a) {
    for (int o = 1; o < MAGMA_OPT_COUNT; o++)
        if (a->v[o].set && magma_args_bars(a, (magma_opt)o)) return 1;
    return 0;
}

static void args_set(magma_args *a, magma_opt o) {
    if (o == MAGMA_OPT_NONE) return;
    a->v[o] = (magma_optval){.set = 1, .num = 1, .text = "1"};
    args_set(a, magma_opt_needed(o));
}

// The wizard's questions over the options of an older command line: every option of serve kept beside every
// answer, but where the answer excludes it, and the arguments always valid.
static int test_server_carry(void) {
    static const magma_opt answers[] = {MAGMA_OPT_CTX, MAGMA_OPT_MEMORY, MAGMA_OPT_KEEP_FREE, MAGMA_OPT_CACHE,
                                        MAGMA_OPT_KV_Q8, MAGMA_OPT_KV_F16, MAGMA_OPT_EXPERTS, MAGMA_OPT_MTP,
                                        MAGMA_OPT_DOCKER, MAGMA_OPT_STATE_IDLE};
    const char *pos[] = {"/m/a.gguf"};
    FILE *quiet = fopen("/dev/null", "w");
    int ok = quiet != NULL, kept = 0, left_out = 0, follow = 0;
    for (size_t k = 0; ok && k < sizeof answers / sizeof answers[0]; k++)
        for (int o = MAGMA_OPT_NONE + 1; o < MAGMA_OPT_COUNT; o++) {
            if (!magma_cmd_takes(MAGMA_CMD_SERVE, (magma_opt)o) || magma_opts[o].state != MAGMA_OPT_CURRENT) continue;
            magma_args prev = {.cmd = MAGMA_CMD_SERVE, .n_pos = 1, .pos = (void *)pos}, a = prev;
            args_set(&prev, (magma_opt)o);
            args_set(&a, answers[k]);
            magma_args both = a;  // planted: the option kept whatever the answer
            args_set(&both, (magma_opt)o);
            const int had = a.v[o].set;
            magma_server_carry(&a, &prev, quiet);
            ok = ok && magma_args_check(&a) == 0;
            if (had || !a.v[o].set) {
                left_out += !had && args_clash(&both);
                follow += o == MAGMA_OPT_NO_FOLLOW;
            } else {
                kept++;
                ok = ok && !args_clash(&both);
            }
        }
    if (quiet) fclose(quiet);
    if (!ok || left_out < 5 || follow != 3) printf("  kept %d, left out %d, --no-follow %d times\n", kept, left_out, follow);
    return report(ok && kept > 20 && left_out >= 5 && follow == 3,
                  "wizard: an older option is kept beside the answers, and left out where one excludes it");
}

static int test_models(void) {
    const char *tmp = getenv("TMPDIR");
    char dir[1024], path[1100], err[1024] = "";
    snprintf(dir, sizeof dir, "%s/magma-models-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return report(0, "models: a temporary directory");
    snprintf(path, sizeof path, "%s/models.json", dir);

    // Names taken from file names; a taken one gets a number.
    static const char *const files[][2] = {
        {"/m/Qwen4-35B-A3B-IQ2_S.gguf", "qwen4"},      {"/m/Ornith-1.5-IQ2_S-split.gguf", "ornith-1.5"},
        {"/m/My Model (new)-Q4_K_M.GGUF", "my-model--new"}, {"/m/35B-F16.gguf", "35b-f16"},
        {"/m/Qwen4-Coder-30B.gguf", "qwen4-coder"},    {"/m/---.gguf", "model"},
        {"/m/Big-Fish-BF16.gguf", "big-fish"}};
    magma_models m = {0}, q;
    int names = 1;
    char name[MAGMA_MODEL_NAME];
    for (size_t k = 0; k < sizeof files / sizeof files[0]; k++) {
        magma_model_name_from(&m, files[k][0], name);
        names = names && strcmp(name, files[k][1]) == 0 && magma_model_name_ok(name);
    }
    names = names && !magma_model_name_ok("Qwen4") && !magma_model_name_ok("") && !magma_model_name_ok("./qwen4") &&
            !magma_model_name_ok("qwen4.gguf") && !magma_model_name_ok("-c") && !magma_model_name_ok("a b");

    // Two models written and read back, the first the default.
    magma_entry *e = magma_models_add(&m, "qwen4", err, sizeof err);
    int same = e != NULL;
    if (e) {
        snprintf(e->gguf, sizeof e->gguf, "/m/Qwen4 \"a\" 35B.gguf");
        snprintf(e->drafter, sizeof e->drafter, "/m/q.dflash");
        snprintf(e->ahead, sizeof e->ahead, "/m/q.ahead");
        e->own = MAGMA_OWN_DRAFTER | MAGMA_OWN_AHEAD;
        same = magma_entry_set(e, MAGMA_OPT_CTX, "65536") == 0 && magma_entry_set(e, MAGMA_OPT_MEMORY, "8.5") == 0 &&
               magma_entry_set(e, MAGMA_OPT_KV_Q8, "true") == 0 && magma_entry_set(e, MAGMA_OPT_PORT, "9001") == 0;
    }
    magma_model_name_from(&m, "/other/qwen4-9B.gguf", name);
    names = names && strcmp(name, "qwen4-2") == 0 && !magma_models_add(&m, "qwen4", err, sizeof err);
    e = magma_models_add(&m, "ornith", err, sizeof err);
    same = same && e != NULL;
    if (e) snprintf(e->gguf, sizeof e->gguf, "/m/ornith.gguf");
    same = same && magma_models_save(&m, path, err, sizeof err) == 0 &&
           magma_models_load(&q, path, err, sizeof err) == 0 && q.n == 2 && strcmp(q.def, "qwen4") == 0;
    if (same) {
        const magma_entry *a = &m.v[0], *b = &q.v[0];
        same = strcmp(a->gguf, b->gguf) == 0 && strcmp(a->drafter, b->drafter) == 0 &&
               strcmp(a->ahead, b->ahead) == 0 && a->own == b->own && !*q.v[1].drafter && !q.v[1].own;
        for (int o = 0; o < MAGMA_OPT_COUNT; o++)
            same = same && !a->opt[o] == !b->opt[o] && (!a->opt[o] || strcmp(a->opt[o], b->opt[o]) == 0) &&
                   !q.v[1].opt[o];
        // The default changed on the map's file, but not to a name it lacks; then removed: the first left
        // takes its place.
        FILE *quiet = fopen("/dev/null", "w");
        magma_models r = {0};
        same = same && quiet && magma_models_default_cmd(path, "ornith", quiet) == 0 &&
               magma_models_load(&r, path, err, sizeof err) == 0 && r.n == 2 && strcmp(r.def, "ornith") == 0 &&
               magma_models_default_cmd(path, "qwen4", quiet) == 0;
        magma_models_free(&r);
        if (quiet) fclose(quiet);
        magma_models_remove(&q, &q.v[0]);
        same = same && q.n == 1 && strcmp(q.def, "ornith") == 0;
        magma_models_free(&q);
    }
    int failed = report(names, "models: short names from file names, a taken one numbered, those that read as a path or "
                               "an option refused");
    failed |= report(same, "models: a map written reads back the same; the default changed by name, and removed, the "
                           "next takes its place");

    // Command lines: the kept options yield to the typed ones and to what those exclude.
    magma_args a;
    int by_name = 1;
    static const char *const plain[] = {"magma", "serve", "qwen4"};
    by_name = by_name && with_map(&q, path, 3, plain, &a, err, sizeof err) == 0 &&
              strcmp(a.pos[0], "/m/Qwen4 \"a\" 35B.gguf") == 0 && magma_args_num(&a, MAGMA_OPT_CTX) == 65536 &&
              magma_args_num(&a, MAGMA_OPT_MEMORY) == 8.5 && magma_args_kv(&a) == 1 &&
              text_is(&a, MAGMA_OPT_DFLASH, "/m/q.dflash") && text_is(&a, MAGMA_OPT_AHEAD_FIT, "/m/q.ahead");
    magma_args_free(&a);
    magma_models_free(&q);
    static const char *const typed[] = {"magma", "--keep-free", "6", "serve", "qwen4", "-c", "4096",
                                        "--kv-f16", "--mtp", "--no-ahead-fit"};
    by_name = by_name && with_map(&q, path, 10, typed, &a, err, sizeof err) == 0 &&
              magma_args_num(&a, MAGMA_OPT_CTX) == 4096 && magma_args_num(&a, MAGMA_OPT_PORT) == 9001 &&
              !magma_args_has(&a, MAGMA_OPT_MEMORY) && magma_args_num(&a, MAGMA_OPT_KEEP_FREE) == 6 &&
              magma_args_kv(&a) == 0 && !magma_args_has(&a, MAGMA_OPT_DFLASH) &&
              !magma_args_has(&a, MAGMA_OPT_AHEAD_FIT);
    magma_args_free(&a);
    magma_models_free(&q);
    // No model: the default. Another command: the model and its files, not the server's options.
    static const char *const none[] = {"magma", "serve", "--port", "9002"};
    by_name = by_name && with_map(&q, path, 4, none, &a, err, sizeof err) == 0 && a.n_pos == 1 &&
              strcmp(a.pos[0], "/m/Qwen4 \"a\" 35B.gguf") == 0 && magma_args_num(&a, MAGMA_OPT_PORT) == 9002;
    magma_args_free(&a);
    magma_models_free(&q);
    static const char *const other[] = {"magma", "generate", "qwen4", "8", "p.ids"};
    by_name = by_name && with_map(&q, path, 5, other, &a, err, sizeof err) == 0 &&
              text_is(&a, MAGMA_OPT_DFLASH, "/m/q.dflash") && !magma_args_has(&a, MAGMA_OPT_MEMORY) &&
              magma_args_kv(&a) == -1;
    magma_args_free(&a);
    magma_models_free(&q);
    // A path as before, the map not read; a name of no model refused.
    static const char *const file[] = {"magma", "serve", "./qwen4"}, *const unknown[] = {"magma", "serve", "qwen5"};
    by_name = by_name && with_map(&q, path, 3, file, &a, err, sizeof err) == 0 && strcmp(a.pos[0], "./qwen4") == 0 &&
              !magma_args_has(&a, MAGMA_OPT_CTX) && q.n == 0;
    magma_args_free(&a);
    magma_models_free(&q);
    by_name = by_name && with_map(&q, path, 3, unknown, &a, err, sizeof err) == 3 && strstr(err, "no model of that name");
    magma_args_free(&a);
    magma_models_free(&q);
    failed |= report(by_name, "models: serve by name takes the kept options but where the command line sets them or "
                              "excludes them, serve alone the default model, other commands the model and its files, a "
                              "path nothing");

    // Damaged maps, each refused with its reason.
    static const char *const bad[][2] = {
        {"{", ""},
        {"{\"magma\": \"settings\", \"version\": 1, \"models\": {}}", "version 1"},
        {"{\"magma\": \"models\", \"version\": 2, \"models\": {}}", "version 1"},
        {"{\"magma\": \"models\", \"version\": 1, \"models\": {}, \"more\": 1}", "unknown key more"},
        {"{\"magma\": \"models\", \"version\": 1, \"default\": \"b\", \"models\": {\"a\": {\"gguf\": \"/a\"}}}", "default"},
        {"{\"magma\": \"models\", \"version\": 1, \"models\": {\"a\": {}}}", "no gguf"},
        {"{\"magma\": \"models\", \"version\": 1, \"models\": {\"a\": {\"gguf\": \"a.gguf\"}}}", "absolute"},
        {"{\"magma\": \"models\", \"version\": 1, \"models\": {\"A\": {\"gguf\": \"/a\"}}}", "lower case"},
        {"{\"magma\": \"models\", \"version\": 1, \"models\": {\"a\": {\"gguf\": \"/a\", \"options\": {\"ctx\": 1}}}}",
         "ctx"},
        {"{\"magma\": \"models\", \"version\": 1, \"models\": {\"a\": {\"gguf\": \"/a\", \"options\": {\"no\": 1}}}}",
         "no option no"},
        {"{\"magma\": \"models\", \"version\": 1, \"models\": {\"a\": {\"gguf\": \"/a\", \"own\": [\"b\"]}}}", "own"}};
    int refused = 1;
    for (size_t k = 0; k < sizeof bad / sizeof bad[0]; k++) {
        err[0] = '\0';
        refused = refused && magma_file_replace(path, bad[k][0], strlen(bad[k][0]), err, sizeof err) == 0 &&
                  magma_models_load(&q, path, err, sizeof err) != 0 && q.n == 0 && strstr(err, path) &&
                  strstr(err, bad[k][1]);
    }
    unlink(path);
    refused = refused && magma_models_load(&q, path, err, sizeof err) == 0 && q.n == 0;
    failed |= report(refused, "models: a map damaged, of another version, or with a key, a name, a path or an option it "
                              "cannot hold refused with its reason; none there is an empty one");
    magma_models_free(&m);
    rmdir(dir);

    // An option given before the command is taken after it too (magma_args_read), so no command may take
    // two of one name.
    int clash = 0;
    for (int c = 0; c < MAGMA_CMD_COUNT; c++)
        for (int x = 1; x < MAGMA_OPT_COUNT; x++)
            for (int y = x + 1; y < MAGMA_OPT_COUNT; y++)
                clash |= magma_cmd_takes((magma_cmd)c, (magma_opt)x) && magma_cmd_takes((magma_cmd)c, (magma_opt)y) &&
                         strcmp(magma_opts[x].name, magma_opts[y].name) == 0;
    static const char *const after[] = {"magma", "serve", "./x", "--memory", "8"};
    const int moved = magma_args_parse(5, (char **)after, &a) == 0 && magma_args_num(&a, MAGMA_OPT_MEMORY) == 8;
    magma_args_free(&a);
    failed |= report(!clash && moved, "options: those of before the command read after it too, no two of one name");

    // The help's two lists keep to 80 columns and have every command between them, each once.
    char line[1024], word[64];
    int seen[2][MAGMA_CMD_COUNT] = {{0}}, wide = 0;
    for (int adv = 0; adv < 2; adv++) {
        FILE *f = tmpfile();
        if (!f) return report(0, "help: no temporary file");
        magma_help(f, adv ? MAGMA_HELP_ADVANCED : MAGMA_HELP_OVERVIEW);
        rewind(f);
        while (fgets(line, sizeof line, f)) {
            wide |= strcspn(line, "\n") > 80;
            if (strncmp(line, "  ", 2) != 0 || sscanf(line, "%63[^ :\n]", word) == 1) continue;
            if (sscanf(line, " %63[^ :\n]", word) == 1 && magma_cmd_find(word) != MAGMA_CMD_COUNT)
                seen[adv][magma_cmd_find(word)]++;
        }
        fclose(f);
    }
    int every = 1;
    for (int c = 0; c < MAGMA_CMD_COUNT; c++) every &= seen[0][c] + seen[1][c] == 1;
    failed |= report(!wide && every && seen[0][MAGMA_CMD_SETUP] && seen[0][MAGMA_CMD_SERVE] && seen[0][MAGMA_CMD_LS] &&
                         seen[0][MAGMA_CMD_BENCHMARK] && magma_cmd_find("list") == MAGMA_CMD_LS &&
                         magma_cmd_find("nope") == MAGMA_CMD_COUNT,
                     "help: the everyday commands and the advanced ones in 80 columns, every command in one of the two");
    return failed;
}

// The memory budget on a hand-made 16 GiB profile, 1.5 GB of fixed part
// and 9.538 GB of experts: "at most 8 GiB" and "keep 8 GiB free" give the same budget; auto takes
// the share macOS counts as free of the profile's memory less MAGMA_AUTO_FREE and MAGMA_AUTO_RUN_EXTRA
// whatever the recommended cache, gives a cache under the model's minimum on an 8 GiB profile at
// 70% free (flagged), every expert at 95% free and stops at a lower working set at 100% free with
// larger experts; a budget at or below the fixed part is refused with the figure needed, auto's
// too; a cache under the model's minimum is flagged; the working set caps the budget; auto with a
// share above 100 or with a free memory leaving nothing, keeping all of it free and an unknown mode
// are refused. Without the model's cache line (a Mac's first run) the default GPU
// overhead is counted, auto runs, and on 24 and 32 GiB profiles at 70% free it caches every expert of
// Ornith and of Qwen4 at 32K (their fixed parts measured here, 1.85 and 3.16 GB, with the default
// added on top; experts 9.54 and 10.05 GB; working sets of two thirds of the memory, estimate). The pick takes the first caches at 90% and 75% of the speed
// on a hand curve and refuses one that never reaches 90% or caches not ascending.
static int test_budget(void) {
    const uint64_t gib = 1073741824ull, fixed = 1500000000ull, experts = 9538000000ull;
    const unsigned free_pct = 70;
    magma_profile p, small, lean;
    memset(&p, 0, sizeof p);
    p.ram_bytes = 16 * gib;
    p.gpu_working_set_bytes = 13960000000ull;
    small = p;
    small.ram_bytes = 8 * gib;
    small.gpu_working_set_bytes = 5700000000ull;
    lean = p;
    lean.gpu_working_set_bytes = 10000000000ull;
    const magma_profile_cache c = {"m.gguf", 7700000000ull, 6000000000ull, 0};
    const magma_budget_opt at_most = {MAGMA_BUDGET_AT_MOST, 8 * gib}, keep = {MAGMA_BUDGET_KEEP_FREE, 8 * gib},
                         autom = {MAGMA_BUDGET_AUTO, 0}, every = {MAGMA_BUDGET_CACHE, UINT64_MAX},
                         tiny = {MAGMA_BUDGET_AT_MOST, 1000000000ull}, at_fixed = {MAGMA_BUDGET_AT_MOST, fixed},
                         under_min = {MAGMA_BUDGET_AT_MOST, fixed + 5000000000ull},
                         huge = {MAGMA_BUDGET_AT_MOST, 20 * gib}, keep_all = {MAGMA_BUDGET_KEEP_FREE, 16 * gib},
                         unknown = {(magma_budget_mode)99, 1};
    char err[512], tiny_err[512] = "", auto_err[512] = "", nothing_err[512] = "";
    magma_budget a, k, au, sm, wh, wc, ev, um, um_free, hu, x;
    // A Mac's first run: no cache line.
    magma_profile p24 = p, p32 = p;
    p24.ram_bytes = 24 * gib;
    p24.gpu_working_set_bytes = 16 * gib;
    p32.ram_bytes = 32 * gib;
    p32.gpu_working_set_bytes = 32 * gib / 3 * 2;
    const uint64_t dflt = magma_budget_overhead(NULL), orn_fixed = 1850000000ull + dflt, orn_experts = 9540000000ull,
                   q4_fixed = 3160000000ull + dflt, q4_experts = 10050000000ull;
    int first_run = dflt == MAGMA_DEFAULT_GPU_OVERHEAD + MAGMA_OVERHEAD_SPREAD &&
                    magma_budget_overhead(&c) == MAGMA_OVERHEAD_SPREAD &&
                    magma_budget_plan(&autom, &p, NULL, free_pct, fixed + dflt, experts, 0, 0, &x, err, sizeof err) == 0 &&
                    !x.below_minimum && !x.all;
    const magma_profile *bigger[] = {&p24, &p32};
    for (int i = 0; i < 2; i++) {
        magma_budget o, q;
        first_run = first_run &&
                    magma_budget_plan(&autom, bigger[i], NULL, free_pct, orn_fixed, orn_experts, 0, 0, &o, err, sizeof err) == 0 &&
                    o.all && !o.capped && o.budget == orn_fixed + orn_experts &&
                    magma_budget_plan(&autom, bigger[i], NULL, free_pct, q4_fixed, q4_experts, 0, 0, &q, err, sizeof err) == 0 &&
                    q.all && !q.capped && q.budget == q4_fixed + q4_experts;
    }
    const int planned = first_run &&
        magma_budget_plan(&at_most, &p, &c, free_pct, fixed, experts, 0, 0, &a, err, sizeof err) == 0 &&
        magma_budget_plan(&keep, &p, &c, 0, fixed, experts, 0, 0, &k, err, sizeof err) == 0 && a.budget == 8 * gib &&
        k.budget == a.budget && k.cache == a.cache && a.cache == 8 * gib - fixed && !a.below_minimum &&
        // 70% of 16 GiB, 12.03 GB, less 2.5 and 1.2: 8.33 GB, a cache of 6.83 GB, under the 7.7 recommended.
        magma_budget_plan(&autom, &p, &c, free_pct, fixed, experts, 0, 0, &au, err, sizeof err) == 0 &&
        au.budget == p.ram_bytes / 100 * free_pct - MAGMA_AUTO_FREE - MAGMA_AUTO_RUN_EXTRA &&
        au.cache == au.budget - fixed && !au.all && !au.capped && !au.below_minimum &&
        // 70% of 8 GiB, 6.01 GB, less 3.7: 2.31 GB, a cache of 0.81 GB, under the minimum.
        magma_budget_plan(&autom, &small, &c, free_pct, fixed, experts, 0, 0, &sm, err, sizeof err) == 0 &&
        sm.budget == small.ram_bytes / 100 * free_pct - MAGMA_AUTO_FREE - MAGMA_AUTO_RUN_EXTRA &&
        sm.cache == sm.budget - fixed && sm.below_minimum &&
        // 95% free leaves 12.62 GB, more than the 11.04 GB of every expert with the fixed part.
        magma_budget_plan(&autom, &p, &c, 95, fixed, experts, 0, 0, &wh, err, sizeof err) == 0 && wh.all &&
        wh.cache == experts && wh.budget == fixed + experts && !wh.capped &&
        // 100% free leaves 13.48 GB: experts of 20 GB stop at a 10 GB working set.
        magma_budget_plan(&autom, &lean, &c, 100, fixed, 20000000000ull, 0, 0, &wc, err, sizeof err) == 0 &&
        wc.capped && wc.budget == lean.gpu_working_set_bytes && !wc.all &&
        magma_budget_plan(&every, &p, &c, free_pct, fixed, experts, 0, 0, &ev, err, sizeof err) == 0 && ev.all &&
        !ev.below_minimum &&
        magma_budget_plan(&under_min, &p, &c, free_pct, fixed, experts, 0, 0, &um, err, sizeof err) == 0 && um.below_minimum &&
        magma_budget_plan(&under_min, &p, NULL, free_pct, fixed, experts, 0, 0, &um_free, err, sizeof err) == 0 &&
        !um_free.below_minimum &&
        magma_budget_plan(&huge, &p, &c, free_pct, fixed, experts, 0, 0, &hu, err, sizeof err) == 0 && hu.capped &&
        hu.budget == p.gpu_working_set_bytes && hu.all;
    const int refused =
        magma_budget_plan(&tiny, &p, &c, free_pct, fixed, experts, 0, 0, &x, tiny_err, sizeof tiny_err) != 0 &&
        strstr(tiny_err, "give more than 1.50 GB (1.40 GiB)") != NULL &&
        magma_budget_plan(&at_fixed, &p, &c, free_pct, fixed, experts, 0, 0, &x, err, sizeof err) != 0 &&
        magma_budget_plan(&autom, &p, &c, 101, fixed, experts, 0, 0, &x, err, sizeof err) != 0 &&
        // 21% of 16 GiB, 3.61 GB, is under the 3.7 GB auto keeps aside; 0% too.
        magma_budget_plan(&autom, &p, &c, 21, fixed, experts, 0, 0, &x, nothing_err, sizeof nothing_err) != 0 &&
        strstr(nothing_err, "leave nothing") != NULL &&
        magma_budget_plan(&autom, &p, &c, 0, fixed, experts, 0, 0, &x, err, sizeof err) != 0 &&
        // 22%, 3.78 GB, leaves 0.08 GB, under the fixed part.
        magma_budget_plan(&autom, &p, &c, 22, fixed, experts, 0, 0, &x, auto_err, sizeof auto_err) != 0 &&
        strstr(auto_err, "give more than 1.50 GB") != NULL &&
        magma_budget_plan(&keep_all, &p, &c, free_pct, fixed, experts, 0, 0, &x, err, sizeof err) != 0 &&
        magma_budget_plan(&unknown, &p, &c, free_pct, fixed, experts, 0, 0, &x, err, sizeof err) != 0;
    int failed = report(planned && refused,
                        "budget: at most 8 GiB equals keep 8 GiB free; auto takes macOS's free share less 2.5 and "
                        "1.2 GB, under the minimum on 8 GiB (flagged), every expert at 95% free, capped at the "
                        "working set; at or below the fixed part refused with its figure, auto's too; without a "
                        "cache line the default GPU overhead counted and auto runs, caching every expert of Ornith and "
                        "of Qwen4 at 32K on 24 and 32 GiB; auto past 100% or without room, keeping all free and an "
                        "unknown mode refused");
    // The store's floor: a cache 1 byte under 1.64 GB refused with the least to give
    // rounded up, a cache at it kept; every expert passes whatever the floor.
    const uint64_t q4_floor = 1640000001ull;
    const magma_budget_opt under_floor = {MAGMA_BUDGET_AT_MOST, fixed + q4_floor - 1},
                         at_floor = {MAGMA_BUDGET_CACHE, q4_floor};
    char floor_err[512] = "";
    magma_budget fl;
    const int floored =
        magma_budget_plan(&under_floor, &p, &c, free_pct, fixed, experts, q4_floor, 0, &x, floor_err, sizeof floor_err) != 0 &&
        strstr(floor_err, "under the 1.65 GB") != NULL && strstr(floor_err, "give at least 3.15 GB") != NULL &&
        strstr(floor_err, "a cache of at least 1.65 GB") != NULL &&
        magma_budget_plan(&at_floor, &p, &c, free_pct, fixed, experts, q4_floor, 0, &fl, err, sizeof err) == 0 &&
        fl.cache == q4_floor && !fl.all &&
        magma_budget_plan(&every, &p, &c, free_pct, fixed, experts, experts, 0, &fl, err, sizeof err) == 0 && fl.all;
    failed |= report(floored, "budget: a cache under the store's floor refused, giving the least budget and cache "
                              "rounded up; at the floor kept, every expert past it");
    // The prompt's scratch a streaming cache lends: every expert takes it
    // beside them, held by the forward; a budget between the two streams with the largest cache that
    // does; auto stops at both; a floor at the total asks for both.
    const uint64_t lend = 370000000ull;
    const magma_budget_opt between = {MAGMA_BUDGET_AT_MOST, fixed + experts},
                           with_lend = {MAGMA_BUDGET_AT_MOST, fixed + experts + lend};
    char lend_err[512] = "";
    magma_budget lb, lw, le, la;
    const int lent =
        magma_budget_plan(&between, &p, &c, free_pct, fixed, experts, 0, lend, &lb, err, sizeof err) == 0 && !lb.all &&
        lb.cache == experts - 1 && lb.held == 0 &&
        magma_budget_plan(&with_lend, &p, &c, free_pct, fixed, experts, 0, lend, &lw, err, sizeof err) == 0 && lw.all &&
        lw.cache == experts && lw.held == lend &&
        magma_budget_plan(&every, &p, &c, free_pct, fixed, experts, 0, lend, &le, err, sizeof err) == 0 && le.all &&
        le.budget == fixed + experts + lend && le.held == lend &&
        magma_budget_plan(&autom, &p, &c, 95, fixed, experts, 0, lend, &la, err, sizeof err) == 0 && la.all &&
        la.budget == fixed + experts + lend &&
        magma_budget_plan(&between, &p, &c, free_pct, fixed, experts, experts, lend, &x, lend_err, sizeof lend_err) != 0 &&
        strstr(lend_err, "give at least 11.41 GB") != NULL && strstr(lend_err, "a cache of at least 9.91 GB") != NULL;
    failed |= report(lent, "budget: the prompt's scratch held beside every expert, a budget short of it streaming at "
                           "the experts less a byte, auto stopping at both, a floor at the total asking for both");
    // The cache that follows the free memory, 8 GB of it from 2 to 9 GB: it stays
    // from 2.15 to 3.0 GB free, both ends included, and moves by the distance from 2.75 GB past
    // them, up by 0.5 GB at the most, held at the floor and the ceiling; a step under 0.1 GB and a
    // cache already past a limit stay.
    const uint64_t fc = 8000000000ull, lo = 2000000000ull, hi = 9000000000ull;
    const int followed =
        magma_budget_follow(fc, 2150000000ull, lo, hi) == fc && magma_budget_follow(fc, 3000000000ull, lo, hi) == fc &&
        magma_budget_follow(fc, 2600000000ull, lo, hi) == fc &&
        magma_budget_follow(fc, 2149999999ull, lo, hi) == 7399999999ull &&
        magma_budget_follow(fc, 3000000001ull, lo, hi) == 8250000001ull &&
        magma_budget_follow(fc, 0, lo, hi) == 5250000000ull &&
        magma_budget_follow(fc, 3249999999ull, lo, hi) == 8499999999ull &&
        magma_budget_follow(fc, 5000000000ull, lo, hi) == 8500000000ull &&
        magma_budget_follow(8800000000ull, 5000000000ull, lo, hi) == hi &&
        magma_budget_follow(2300000000ull, 1000000000ull, lo, hi) == lo &&
        magma_budget_follow(2050000000ull, 1000000000ull, lo, hi) == 2050000000ull &&
        magma_budget_follow(8950000000ull, 5000000000ull, lo, hi) == 8950000000ull &&
        magma_budget_follow(1500000000ull, 1000000000ull, lo, hi) == 1500000000ull &&
        magma_budget_follow(9500000000ull, 5000000000ull, lo, hi) == 9500000000ull;
    failed |= report(followed, "budget: a cache following the free memory stays between 2.15 and 3.0 GB free, moves "
                               "toward 2.75 GB past them, up by 0.5 GB at the most, within its floor and ceiling, by "
                               "0.1 GB at the least");

    // A token of 30 ms and a wait of 0.5 ms: shares 0.60, 0.79, 0.91 and 0.95, so the minimum is the
    // second cache and the recommended the third.
    const uint64_t caches[] = {1000000000ull, 2000000000ull, 3000000000ull, 4000000000ull},
                   unsorted[] = {1000000000ull, 3000000000ull, 2000000000ull, 4000000000ull};
    const double waits[] = {40, 16, 6, 3}, slow[] = {40, 30, 20, 10};
    uint64_t rec = 0, min = 0, r2, m2;
    const int picked = magma_budget_pick(caches, waits, 4, 30, 0.5, &rec, &min, err, sizeof err) == 0 &&
                       rec == caches[2] && min == caches[1] &&
                       magma_budget_pick(caches, slow, 4, 30, 0.5, &r2, &m2, err, sizeof err) != 0 &&
                       magma_budget_pick(unsorted, waits, 4, 30, 0.5, &r2, &m2, err, sizeof err) != 0 &&
                       magma_budget_pick(caches, waits, 0, 30, 0.5, &r2, &m2, err, sizeof err) != 0;
    failed |= report(picked, "budget: the pick takes the first caches at 90% and 75% of the speed; a curve under 90%, "
                             "caches not ascending and no caches refused");
    return failed;
}

// The RNG against libc++ (values printed by std::mt19937 and uniform_real_distribution<double>
// built with Apple clang, the toolchain of the reference build), the sampler's
// filters by their frequencies, and the reasoning budget's forcing.
// magma_draft_votes over tok[0..n) by a scan of every place.
static void votes_plain(const uint32_t *tok, uint32_t n, const uint32_t *more, uint32_t m, const uint32_t *id,
                        uint32_t n_id, uint32_t (*votes)[MAGMA_DRAFT_LENGTHS], uint32_t *all) {
    memset(votes, 0, n_id * sizeof *votes);
    memset(all, 0, MAGMA_DRAFT_LENGTHS * sizeof *all);
    uint32_t seen = 0;
    for (uint32_t i = n - 1; i-- > 0 && seen < MAGMA_DRAFT_PLACES;) {
        uint32_t len = 0;
        while (len < MAGMA_DRAFT_LONGEST && len <= i && len < n + m &&
               tok[i - len] == (len < m ? more[m - 1 - len] : tok[n + m - 1 - len]))
            len++;
        seen += len > 0;
        for (uint32_t g = 0; g < MAGMA_DRAFT_LENGTHS; g++) {
            all[g] += len >= MAGMA_DRAFT_LENGTH[g];
            for (uint32_t k = 0; k < n_id; k++) votes[k][g] += len >= MAGMA_DRAFT_LENGTH[g] && tok[i + 1] == id[k];
        }
    }
}

// A text that grows, is cut back and turns to another, as a chat's turns do: its votes against
// votes_plain's at every step, over few tokens (long matches) and over more.
static int test_draft_text(void) {
    enum { MOST = 3000, STEPS = 400, IDS = 5 };
    static uint32_t tok[MOST + 1];
    char err[256] = "";
    int same = 1, set = 1;
    uint32_t longest = 0, full = 0, rng = 1;
    for (uint32_t words = 3; words <= 48; words *= 4) {
        magma_draft_text t = {0};
        uint32_t n = 0;
        for (uint32_t step = 0; step < STEPS && set; step++) {
            // One step in eight goes on from a place a little earlier, one in 128 from any.
            if (n && step % 8 == 7) n -= (rng >> 8) % (step % 128 == 127 ? n : n / 8 + 1);
            for (uint32_t add = 1 + step % 23; add && n < MOST; add--) {
                rng = rng * 1664525u + 1013904223u;
                tok[n++] = (rng >> 16) % words;
            }
            set = magma_draft_text_set(&t, words, tok, n - 1, tok[n - 1], err, sizeof err) == 0;
            uint32_t more[4], id[IDS], v[IDS][MAGMA_DRAFT_LENGTHS], w[IDS][MAGMA_DRAFT_LENGTHS],
                a[MAGMA_DRAFT_LENGTHS], b[MAGMA_DRAFT_LENGTHS];
            for (uint32_t i = 0; i < 4; i++) more[i] = (rng >> (i + 3)) % words;
            for (uint32_t i = 0; i < IDS; i++) id[i] = i;
            for (uint32_t m = 0; m <= 4 && set; m++) {
                magma_draft_votes(&t, more, m, id, IDS, v, a);
                votes_plain(tok, n, more, m, id, IDS, w, b);
                same &= !memcmp(v, w, sizeof v) && !memcmp(a, b, sizeof a);
                longest += a[MAGMA_DRAFT_LENGTHS - 1] > 0;
                full += a[0] == MAGMA_DRAFT_PLACES;
            }
        }
        magma_draft_text_free(&t);
    }
    int failed = report(set && same && longest && full,
                        "draft: a text grown, cut back and changed votes as a scan of all its places");
    if (failed)
        printf("  set %d %s, votes %s, %u with a longest match, %u with every place\n", set, err,
               same ? "equal" : "different", longest, full);
    magma_draft_text t = {0};
    const uint32_t over[] = {1, 7};
    failed |= report(magma_draft_text_set(&t, 7, over, 2, 1, err, sizeof err) != 0 &&
                         magma_draft_text_set(&t, 7, over, 1, 2, err, sizeof err) == 0 && t.n == 2,
                     "draft: a token past the vocabulary refused, the text usable after it");
    magma_draft_text_free(&t);
    return failed;
}

// magma_draft_ngram's definition written out: the longest n with an earlier occurrence, the latest one.
// back: how many of the last places are left out, 0 for the definition, 1 for a planted defect.
static uint32_t ngram_plain(const uint32_t *h, uint32_t n_hist, uint32_t n_max, uint32_t n_min, uint32_t most,
                            uint32_t back, uint32_t *out) {
    for (uint32_t n = n_max; n >= n_min && n; n--)
        for (uint32_t end = n_hist > back ? n_hist - 1 - back : 0; end >= n; end--) {
            uint32_t k = 0;
            while (k < n && h[end - n + k] == h[n_hist - n + k]) k++;
            if (k < n) continue;
            uint32_t len = 0;
            while (len < most && end + len < n_hist) {
                out[len] = h[end + len];
                len++;
            }
            return len;
        }
    return 0;
}

// magma_draft_ngram on random histories of few words, so that n-grams of every length recur.
static int test_draft_ngram(void) {
    enum { MOST = 60, CASES = 60000 };
    int same = 1;
    uint32_t rng = 7, found[6] = {0}, other = 0;
    for (uint32_t c = 0; c < CASES && same; c++) {
        uint32_t h[MOST], a[8] = {0}, b[8] = {0}, w[8] = {0};
        const uint32_t n_hist = c % (MOST + 1), words = 2 + c / 7 % 9, n_max = 1 + c % 5, n_min = c / 5 % (n_max + 1),
                       most = 1 + c / 3 % 8;
        for (uint32_t i = 0; i < n_hist; i++) {
            rng = rng * 1664525u + 1013904223u;
            h[i] = (rng >> 16) % words;
        }
        const uint32_t n = magma_draft_ngram(h, n_hist, n_max, n_min, most, a);
        // No n-gram of 0 tokens: n_min 0 drafts nothing.
        const uint32_t m = n_min ? ngram_plain(h, n_hist, n_max, n_min, most, 0, b) : 0;
        const uint32_t x = n_min ? ngram_plain(h, n_hist, n_max, n_min, most, 1, w) : 0;
        same = n == m && !memcmp(a, b, sizeof a);
        found[n_max] += n > 0;
        other += x != n || memcmp(a, w, sizeof a) != 0;
    }
    int all = 1;
    for (uint32_t n = 1; n <= 5; n++) all &= found[n] > 0;
    return report(same && all && other, "draft: an n-gram's follow-up as its definition finds it, a planted missed place seen");
}

// magma_draft_ngram on hand-made histories.
static int test_draft(void) {
    int failed = 0;
    uint32_t out[4] = {0};
    static const uint32_t h1[] = {1, 2, 3, 4, 9, 1, 2, 3, 4};
    uint32_t n = magma_draft_ngram(h1, 9, 4, 3, 3, out);
    failed |= report(n == 3 && out[0] == 9 && out[1] == 1 && out[2] == 2, "draft: a 4-gram's follow-up, 3 tokens");
    static const uint32_t h2[] = {5, 6, 7, 1, 5, 6, 7, 2, 5, 6, 7};
    n = magma_draft_ngram(h2, 11, 3, 3, 2, out);
    failed |= report(n == 2 && out[0] == 2 && out[1] == 5, "draft: the latest occurrence wins");
    static const uint32_t h3[] = {5, 2, 3, 4, 6, 1, 2, 3, 4};
    n = magma_draft_ngram(h3, 9, 4, 3, 1, out);
    failed |= report(n == 1 && out[0] == 6, "draft: no 4-gram recurs, the 3-gram does");
    static const uint32_t h4[] = {1, 1, 1, 1};
    n = magma_draft_ngram(h4, 4, 3, 3, 3, out);
    failed |= report(n == 1 && out[0] == 1, "draft: never past the history's end");
    static const uint32_t h5[] = {1, 2, 3};
    failed |= report(magma_draft_ngram(h5, 3, 3, 3, 3, out) == 0, "draft: a lookup never finds itself");
    static const uint32_t h6[] = {1, 2, 3, 4, 5, 6, 2, 9, 4};
    failed |= report(magma_draft_ngram(h6, 9, 4, 2, 3, out) == 0, "draft: no n-gram of 2 to 4 recurs, no draft");
    failed |= report(magma_draft_ngram(h1, 9, 4, 0, 3, out) == 0, "draft: n-grams of 0 tokens refused");
    static const uint32_t h7[] = {8, 1, 2, 3, 4, 5, 6, 9, 2, 3, 7, 1, 2};
    magma_draft_text t = {0};
    char err[256];
    int set = magma_draft_text_set(&t, 16, h7, 13, 3, err, sizeof err) == 0;
    failed |= report(set && magma_draft_copy(&t, 3, 3, 4, out) == 4 && out[0] == 4 && out[1] == 5 && out[2] == 6 && out[3] == 9,
                     "draft: a copy goes on from the latest place that shares its last 3 tokens");
    failed |= report(magma_draft_copy(&t, 2, 2, 2, out) == 2 && out[0] == 7 && out[1] == 1, "draft: a copy at 2 tokens, a later place");
    failed |= report(magma_draft_copy(&t, 4, 4, 4, out) == 0 && magma_draft_copy(&t, 0, 4, 4, out) == 0 &&
                         magma_draft_copy(&t, 3, 14, 4, out) == 0,
                     "draft: no copy where no place shares enough tokens");
    failed |= report(magma_draft_copy(&t, 2, 3, 4, out) == 0,
                     "draft: no copy from an older place when the latest shares too few tokens");
    static const uint32_t h8[] = {1, 2, 3, 1, 2, 3, 1, 2};
    set = magma_draft_text_set(&t, 16, h8, 8, 3, err, sizeof err) == 0;
    failed |= report(set && magma_draft_copy(&t, 2, 4, 4, out) == 4 && out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 1,
                     "draft: a copy repeats a period shorter than itself");
    magma_draft_text_free(&t);
    return failed | test_draft_text() | test_draft_ngram();
}

// The sampler's order written out: larger logit first, equal logits by lower id.
static int cmp_cand_ref(const void *a, const void *b) {
    const magma_cand *x = a, *y = b;
    if (x->logit != y->logit) return x->logit > y->logit ? -1 : 1;
    return x->id < y->id ? -1 : x->id > y->id;
}

// Logits for magma_cand_sort: values that use every byte of the key, a quarter of them rounded
// into ties, zeros of both signs, infinities and denormals.
static float sort_logit(uint32_t i) {
    const uint32_t r = i * 2654435761u >> 8;
    const float l = (float)r / 16777216.0f * 40.0f - 20.0f;
    if (i % 1000 == 1) return 0.0f;
    if (i % 1000 == 2) return -0.0f;
    if (i % 5000 == 3) return INFINITY;
    if (i % 5000 == 4) return -INFINITY;
    if (i % 3000 == 5) return 1e-42f;
    if (i % 3000 == 6) return -1e-42f;
    return i % 4 == 0 ? roundf(l) : l;
}

// magma_top_scan's plain loop, every value compared: the oracle for its skipped blocks.
static uint32_t top_scan_plain(const float *x, uint32_t len, uint32_t base, uint32_t K, uint32_t n, float *val,
                               uint32_t *id) {
    for (uint32_t j = 0; j < len; j++) {
        const float v = x[j];
        if (n == K && !(v > val[K - 1])) continue;
        uint32_t i = n < K ? n++ : K - 1;
        while (i > 0 && v > val[i - 1]) {
            val[i] = val[i - 1];
            id[i] = id[i - 1];
            i--;
        }
        val[i] = v;
        id[i] = base + j;
    }
    return n;
}

// magma_top_scan against top_scan_plain over two ranges, as a draft's row is scanned: ties,
// infinities and NaNs, lengths around the block of 16, rows rising and falling, a NaN beside the
// largest value of its block, and k of 1, the draft's 16, the server's default 20 and 64.
static int test_top_scan(void) {
    enum { LEN = 4099, K_MAX = 64 };
    static float x[2 * LEN];
    static const uint32_t lens[] = {0, 1, 15, 16, 17, 33, 100, 1000, LEN};
    static const uint32_t ks[] = {1, MAGMA_DF_TOP, 20, K_MAX};
    magma_mt m;
    magma_mt_seed(&m, 11u);
    uint32_t cases = 0, wrong = 0;
    for (uint32_t kk = 0; kk < sizeof ks / sizeof ks[0]; kk++)
    for (uint32_t kind = 0; kind < 5; kind++)
        for (uint32_t a = 0; a < sizeof lens / sizeof lens[0]; a++)
            for (uint32_t b = 0; b < sizeof lens / sizeof lens[0]; b += 2) {
                const uint32_t k = ks[kk];
                const uint32_t la = lens[a], lb = lens[b];
                for (uint32_t i = 0; i < la + lb; i++) {
                    const uint32_t r = magma_mt_next(&m);
                    float v = kind == 0   ? (float)(r % 7)
                              : kind == 1 ? (float)i
                              : kind == 2 ? -(float)i
                                          : (float)magma_mt_uniform(&m) * 40.0f - 20.0f;
                    if (kind == 3 && r % 97 == 0) v = NAN;
                    if (kind == 3 && r % 89 == 0) v = r & 1 ? INFINITY : -INFINITY;
                    x[i] = v;
                }
                // The row's largest value beside a NaN, in the third block of 16.
                if (kind == 4 && la >= 48) {
                    x[33] = NAN;
                    x[34] = 1e30f;
                }
                float want_v[K_MAX], got_v[K_MAX];
                uint32_t want_i[K_MAX], got_i[K_MAX];
                uint32_t nw = top_scan_plain(x, la, 0, k, 0, want_v, want_i);
                nw = top_scan_plain(x + la, lb, la + 5, k, nw, want_v, want_i);
                uint32_t ng = magma_top_scan(x, la, 0, k, 0, got_v, got_i);
                ng = magma_top_scan(x + la, lb, la + 5, k, ng, got_v, got_i);
                cases++;
                wrong += nw != ng || memcmp(want_v, got_v, nw * sizeof(float)) != 0 ||
                         memcmp(want_i, got_i, nw * sizeof(uint32_t)) != 0;
            }
    char what[128];
    snprintf(what, sizeof what, "sampler: the top scan against the plain loop, %u of %u cases equal", cases - wrong,
             cases);
    return report(wrong == 0, what);
}

static int allow_all(void *ctx, uint32_t id) {
    (void)ctx;
    (void)id;
    return 1;
}

// magma_sample's scan of the logits against its copy and heap (taken under an allow that refuses
// nothing): the same id drawn with the same seed and the same candidates left in cand, over a
// vocabulary of Qwen4's size, near-normal logits with a quarter rounded into ties, a few peaks,
// zeros of both signs and -inf; top-k from 1 to the scan's limit of 64, at temperature 0 and above.
static int test_sample_scan(void) {
    enum { VOCAB = 248320, DRAWS = 8, K_MAX = 64 };
    float *logits = malloc(VOCAB * sizeof *logits);
    magma_cand *cand = malloc(2 * (size_t)VOCAB * sizeof *cand);
    if (!logits || !cand) {
        free(logits);
        free(cand);
        return report(0, "sampler: memory for the scan's check");
    }
    magma_cand kept[K_MAX];
    static const magma_sampling set[] = {
        {.temp = 1.0f, .top_p = 0.95f, .min_p = 0.0f, .top_k = 20},
        {.temp = 0.7f, .top_p = 0.8f, .min_p = 0.05f, .top_k = 40},
        {.temp = 1.0f, .top_p = 1.0f, .min_p = 0.0f, .top_k = 64},
        {.temp = 1.0f, .top_p = 1.0f, .min_p = 0.0f, .top_k = 1},
        {.temp = 0.0f, .top_p = 0.95f, .min_p = 0.0f, .top_k = 20},
    };
    magma_mt g;
    magma_mt_seed(&g, 23u);
    uint32_t draws = 0, differ = 0;
    for (uint32_t set_i = 0; set_i < sizeof set / sizeof set[0]; set_i++)
        for (uint32_t d = 0; d < DRAWS; d++) {
            for (uint32_t i = 0; i < VOCAB; i++) {
                // the sum of a draw's 4 bytes: near-normal, deviation about 2.3
                const uint32_t r = magma_mt_next(&g);
                const float l = (float)((r & 255) + (r >> 8 & 255) + (r >> 16 & 255) + (r >> 24)) / 64.0f - 8.0f;
                logits[i] = i % 4 == 0 ? roundf(l) : l;
            }
            for (uint32_t p = 0; p < 5; p++) logits[magma_mt_next(&g) % VOCAB] = 10.0f + (float)p;
            logits[magma_mt_next(&g) % VOCAB] = 12.0f;  // ties with the peaks' 12
            logits[7] = 0.0f;
            logits[8] = -0.0f;
            logits[9] = -INFINITY;
            magma_mt a, b;
            magma_mt_seed(&a, 100u + d);
            magma_mt_seed(&b, 100u + d);
            const uint32_t k = set[set_i].temp <= 0.0f ? 1 : (uint32_t)set[set_i].top_k;
            const uint32_t scanned = magma_sample(&set[set_i], &a, logits, VOCAB, NULL, NULL, cand);
            memcpy(kept, cand, k * sizeof *cand);
            const uint32_t copied = magma_sample(&set[set_i], &b, logits, VOCAB, allow_all, NULL, cand);
            draws++;
            differ += scanned != copied || memcmp(kept, cand, k * sizeof *cand) != 0 ||
                      magma_mt_next(&a) != magma_mt_next(&b);
        }
    free(logits);
    free(cand);
    char what[128];
    snprintf(what, sizeof what, "sampler: the scan of the logits against the copy and heap, %u of %u draws equal",
             draws - differ, draws);
    return report(differ == 0, what);
}

// The penalties (magma_penalties) against llama.cpp's rule written out: its window counted afresh and
// its arithmetic on a copy of every logit, then the same chain without penalties. The sampler reads
// logits whose places past the best MAGMA_PEN_TOP hold less than their value, as the screened head
// leaves them when magma_pen_top asks for those alone, and asks for the whole ones. Texts of few
// tokens, so many of the best are penalised; sets with every logit below 0 and with the best on both
// sides of it, where the repeat penalty multiplies. Each step draws three ways: the plain draw, the
// one by shared noise, and the one under a mask on whole logits (the grammar's resample).
typedef struct {
    float *held;
    const float *exact;
    uint32_t n, calls;
} pen_head;

static void pen_whole(void *ctx) {
    pen_head *h = ctx;
    memcpy(h->held, h->exact, h->n * sizeof *h->held);
    h->calls++;
}

static int pen_mask(void *ctx, uint32_t id) {
    (void)ctx;
    return id % 3 != 1;
}

// exact as the head hands it over: screened, the best MAGMA_PEN_TOP as they are and the others lower.
static void pen_held(float *held, const float *exact, uint32_t n, int screened) {
    memcpy(held, exact, n * sizeof *held);
    if (!screened) return;
    float val[MAGMA_PEN_TOP];
    uint32_t id[MAGMA_PEN_TOP];
    magma_top_scan(exact, n, 0, MAGMA_PEN_TOP, 0, val, id);
    for (uint32_t i = 0; i < n; i++)
        if (exact[i] < val[MAGMA_PEN_TOP - 1]) held[i] -= 1.0f;
}

static int test_penalties(void) {
    enum { VOCAB = 3000, TOKENS = 400, STEPS = 120, MILD = 4 };
    static const struct {
        magma_sampling smp;
        float repeat, freq, present;
        uint32_t last_n;
        float lower;  // every logit lowered by this much
    } set[] = {
        // the first MILD: penalties as they are used, which must seldom ask for every logit
        {{.temp = 0.7f, .top_p = 0.8f, .top_k = 20}, 1.0f, 0.0f, 1.5f, 64, 0.0f},
        {{.temp = 1.0f, .top_p = 1.0f, .top_k = 20}, 1.0f, 0.5f, 0.0f, 64, 0.0f},
        {{.temp = 1.0f, .top_p = 0.95f, .top_k = 20}, 1.3f, 0.0f, 0.0f, 64, 16.0f},  // every logit below 0
        {{.temp = 0.8f, .top_p = 0.95f, .top_k = 20}, 1.2f, 0.1f, 0.0f, 64, 6.0f},   // the best on both sides of 0
        {{.temp = 1.0f, .top_p = 0.95f, .min_p = 0.05f, .top_k = 40}, 1.3f, 0.1f, 0.4f, 200, 0.0f},
        {{.temp = 0.0f, .top_p = 0.95f, .top_k = 20}, 1.0f, 0.0f, 2.0f, 16, 0.0f},
        {{.temp = 1.0f, .top_p = 0.95f, .top_k = 20}, 1.0f, 0.0f, 9.0f, 300, 0.0f},
        {{.temp = 1.0f, .top_p = 0.95f, .top_k = 20}, 0.8f, 0.0f, -1.0f, 64, 0.0f},
        {{.temp = 1.0f, .top_p = 0.95f, .top_k = 50}, 1.0f, 0.0f, 1.5f, 64, 0.0f},  // past MAGMA_PEN_K_MAX
        {{.temp = 1.0f, .top_p = 0.95f, .top_k = 0}, 1.0f, 0.0f, 1.5f, 64, 0.0f},
    };
    static float exact[VOCAB], held[VOCAB], by_rule[VOCAB];
    static uint32_t count[VOCAB], met[VOCAB], text[TOKENS + STEPS];
    static magma_cand cand[2 * VOCAB];
    magma_mt g;
    magma_mt_seed(&g, 29u);
    uint32_t picks = 0, differ = 0, steps = 0, off_by_one = 0, unlike = 0, calls = 0, shortlists = 0, mild_calls = 0, mild = 0;
    for (uint32_t k = 0; k < sizeof set / sizeof set[0]; k++) {
        pen_head head = {held, exact, VOCAB, 0};
        magma_penalties p = {set[k].repeat, set[k].freq, set[k].present, set[k].last_n, count, pen_whole, &head};
        magma_sampling with = set[k].smp;
        with.pen = &p;
        // as the server asks the head: the best alone at temperature 0, else top-k's
        const uint32_t top = set[k].smp.temp <= 0 ? 1 : set[k].smp.top_k > 0 ? (uint32_t)set[k].smp.top_k : 0;
        const int screened = magma_pen_top(&p, top) != 0;
        memset(count, 0, sizeof count);
        for (uint32_t i = 0; i < TOKENS; i++) text[i] = magma_mt_next(&g) % 150;
        magma_pen_start(&p, text, TOKENS);
        for (uint32_t n = TOKENS; n < TOKENS + STEPS; n++) {
            for (uint32_t i = 0; i < VOCAB; i++) {
                const uint32_t r = magma_mt_next(&g);
                exact[i] = (float)((r & 255) + (r >> 8 & 255) + (r >> 16 & 255) + (r >> 24)) / 64.0f - (i < 150 ? 5.0f : 8.0f) -
                           set[k].lower;
            }
            uint32_t want[2], want_noise = 0, want_mask = 0;  // the rule's pick, and with a window one token short
            for (uint32_t w = 0; w < 2; w++) {
                memset(met, 0, sizeof met);
                for (uint32_t t = n - set[k].last_n + w; t < n; t++) met[text[t]]++;
                for (uint32_t i = 0; i < VOCAB; i++) {
                    float l = exact[i];
                    if (met[i]) {
                        if (l <= 0) l *= set[k].repeat;
                        else l /= set[k].repeat;
                        l -= (float)met[i] * set[k].freq + (float)(met[i] > 0) * set[k].present;
                    }
                    by_rule[i] = l;
                }
                magma_mt a;
                magma_mt_seed(&a, 1000u + n);
                want[w] = magma_sample(&set[k].smp, &a, by_rule, VOCAB, allow_all, NULL, cand);
                if (w) continue;
                want_noise = magma_sample_noise(&set[k].smp, 31, n, by_rule, VOCAB, allow_all, NULL, cand);
                magma_mt_seed(&a, 1000u + n);
                want_mask = magma_sample(&set[k].smp, &a, by_rule, VOCAB, pen_mask, NULL, cand);
            }
            magma_mt b;
            magma_mt_seed(&b, 1000u + n);
            pen_held(held, exact, VOCAB, screened);
            const uint32_t got = magma_sample(&with, &b, held, VOCAB, NULL, NULL, cand);
            pen_held(held, exact, VOCAB, screened);
            const uint32_t got_noise = magma_sample_noise(&with, 31, n, held, VOCAB, NULL, NULL, cand);
            magma_mt_seed(&b, 1000u + n);
            const uint32_t got_mask = magma_sample(&with, &b, exact, VOCAB, pen_mask, NULL, cand);
            magma_mt_seed(&b, 1000u + n);
            unlike += magma_sample(&set[k].smp, &b, exact, VOCAB, NULL, NULL, cand) != want[0];
            steps++;
            picks += 3;
            differ += (got != want[0]) + (got_noise != want_noise) + (got_mask != want_mask);
            off_by_one += want[1] != want[0];
            text[n] = n % 3 ? magma_mt_next(&g) % 150 : got;
            magma_pen_add(&p, text, n + 1);
        }
        calls += head.calls;
        if (screened) shortlists += 2 * STEPS;
        if (k < MILD) mild_calls += head.calls, mild += 2 * STEPS;
        if (k < MILD && !screened) differ++;  // the mild sets are there for the screened head
    }
    char what[260];
    snprintf(what, sizeof what,
             "sampler: penalties, %u of %u picks llama.cpp's; %u of %u steps differ without them, %u with a window one short; "
             "every logit asked for at %u of %u screened draws, %u of %u under mild penalties",
             picks - differ, picks, unlike, steps, off_by_one, calls, shortlists, mild_calls, mild);
    int failed = report(differ == 0 && unlike > steps / 4 && off_by_one > 0 && calls > 0 && calls < shortlists / 2 &&
                            mild_calls * 20 <= mild,
                        what);
    const magma_penalties none = {1.0f, 0.0f, 0.0f, 64, count, NULL, NULL}, no_window = {1.0f, 0.0f, 1.5f, 0, count, NULL, NULL},
                          lowers = {1.1f, 0.2f, 1.5f, 64, count, NULL, NULL}, raises = {1.0f, 0.0f, -0.5f, 64, count, NULL, NULL};
    failed |= report(!magma_pen_on(&none) && !magma_pen_on(&no_window) && magma_pen_on(&lowers),
                     "sampler: penalties of 1, 0 and 0, or over no token, are off");
    return failed | report(magma_pen_top(&lowers, 1) == MAGMA_PEN_TOP && magma_pen_top(&lowers, MAGMA_PEN_K_MAX) == MAGMA_PEN_TOP &&
                               magma_pen_top(&lowers, MAGMA_PEN_K_MAX + 1) == 0 && magma_pen_top(&lowers, 0) == 0 &&
                               magma_pen_top(&lowers, UINT32_MAX) == 0 && magma_pen_top(&raises, 20) == 0,
                           "sampler: penalties look among the best 64 up to a top-k of 40, and among all when they can raise a logit");
}

// The draw by noise (magma_sample_noise) and the drafter's pick with the same one: the tokens must
// come out as often as the target's probabilities say, and two positions apart from each other.
static int test_shared_draw(void) {
    enum { N = 40000, V = 5 };
    static const float logits[V] = {1.0f, 3.0f, 2.0f, 0.5f, 2.5f}, sharper[V] = {1.1f, 3.3f, 2.2f, 0.55f, 2.75f};
    static const uint32_t ids[V] = {0, 1, 2, 3, 4};
    // top-k 4 at temperature 0.8: softmax of 3, 2.5, 2 and 1 over it
    const magma_sampling s = {.temp = 0.8f, .top_p = 1.0f, .min_p = 0.0f, .top_k = 4};
    double p[V] = {0}, sum = 0, off = 0, off_planted = 0, off_pairs = 0;
    for (int i = 0; i < V; i++) sum += p[i] = i == 3 ? 0 : exp(logits[i] / 0.8);
    for (int i = 0; i < V; i++) p[i] /= sum;
    int count[V] = {0}, planted[V] = {0}, pair[V][V] = {{0}}, same = 0, greedy = 0, apart = 0;
    magma_cand cand[2 * V];
    const magma_df_draw w = {77, 0.8f}, other = {78, 0.8f};
    uint32_t last = 0;
    for (uint32_t t = 0; t < N; t++) {
        const uint32_t id = magma_sample_noise(&s, 77, t, logits, V, NULL, NULL, cand);
        count[id]++;
        planted[magma_sample_noise(&s, 77, t, sharper, V, NULL, NULL, cand)]++;
        if (t) pair[last][id]++;
        last = id;
        same += magma_dflash_pick(logits, ids, V, &w, t, NULL) == id;
        apart += magma_dflash_pick(logits, ids, V, &other, t, NULL) == id;
        greedy += magma_dflash_pick(logits, ids, V, NULL, t, NULL) == id;
    }
    for (int i = 0; i < V; i++) {
        off = fmax(off, fabs(count[i] / (double)N - p[i]));
        off_planted = fmax(off_planted, fabs(planted[i] / (double)N - p[i]));
        for (int j = 0; j < V; j++) off_pairs = fmax(off_pairs, fabs(pair[i][j] / (double)(N - 1) - p[i] * p[j]));
    }
    // three standard errors of a frequency near a half are 0.0075
    char what[200];
    int failed = 0;
    snprintf(what, sizeof what, "shared draw: each token as often as its probability (off by %.4f), and each pair (%.4f)", off,
             off_pairs);
    failed |= report(off < 0.0075 && off_pairs < 0.0075, what);
    snprintf(what, sizeof what, "shared draw: planted logits a tenth sharper are caught (off by %.4f)", off_planted);
    failed |= report(off_planted > 0.0075, what);
    snprintf(what, sizeof what, "shared draw: the drafter's pick is the token drawn %.3f of the time, the likeliest %.3f, with "
             "another key %.3f", same / (double)N, greedy / (double)N, apart / (double)N);
    failed |= report(same > greedy + 0.05 * N && apart < greedy, what);
    return failed;
}

static int allow_only(void *ctx, uint32_t id) { return id == *(const uint32_t *)ctx; }

static int test_sampler(void) {
    int failed = 0;
    magma_mt m;
    magma_mt_seed(&m, 5489u);
    for (int i = 1; i < 10000; i++) magma_mt_next(&m);
    failed |= report(magma_mt_next(&m) == 4123659995u, "mt19937: the 10000th draw of seed 5489 (C++ standard)");
    static const double want[] = {0.79654298428784598, 0.18343478789336848, 0.77969099761266125, 0.59685016158005655};
    magma_mt_seed(&m, 42u);
    int same = 1;
    for (int i = 0; i < 4; i++) same &= magma_mt_uniform(&m) == want[i];
    failed |= report(same, "uniform_real_distribution<double>: seed 42 matches libc++");
    magma_mt_seed(&m, 43u);
    failed |= report(magma_mt_uniform(&m) != want[0], "uniform: planted wrong seed is caught");

    // top-k 2 keeps ids 1 and 2 (softmax 0.731, 0.269); top-p 0.95 keeps both
    const float logits[4] = {1.0f, 3.0f, 2.0f, 0.5f};
    magma_cand cand[8];
    magma_sampling s = {.temp = 1.0f, .top_p = 0.95f, .min_p = 0.0f, .top_k = 2};
    int count[4] = {0};
    magma_mt_seed(&m, 7u);
    for (int i = 0; i < 20000; i++) count[magma_sample(&s, &m, logits, 4, NULL, NULL, cand)]++;
    const double p1 = count[1] / 20000.0;
    failed |= report(count[0] == 0 && count[3] == 0 && fabs(p1 - 0.7311) < 0.01, "sampler: top-k 2 at temperature 1");
    s.top_k = 3;
    int seen0 = 0;
    for (int i = 0; i < 20000; i++) seen0 |= magma_sample(&s, &m, logits, 4, NULL, NULL, cand) == 0;
    failed |= report(seen0, "sampler: planted top-k 3 lets id 0 through");
    s.top_p = 0.7f;  // 0.665 < 0.7 after the first of three, so two stay
    s.top_k = 3;
    int seen2 = 0, seen0b = 0;
    for (int i = 0; i < 20000; i++) {
        const uint32_t id = magma_sample(&s, &m, logits, 4, NULL, NULL, cand);
        seen2 |= id == 2;
        seen0b |= id == 0;
    }
    failed |= report(seen2 && !seen0b, "sampler: top-p 0.7 keeps two of three");
    s.temp = 0.0f;
    failed |= report(magma_sample(&s, &m, logits, 4, NULL, NULL, cand) == 1, "sampler: temperature 0 is the argmax");
    // top-k off: temperature 0 gives the lower id of two equal
    // largest logits and still takes its one draw; temperature 1 draws from the softmax of all
    // four, 0.631 for id 1
    const float tied[4] = {0.5f, 3.0f, 3.0f, 1.0f};
    s = (magma_sampling){.temp = 0.0f, .top_p = 0.95f, .min_p = 0.0f, .top_k = 0};
    magma_mt_seed(&m, 42u);
    const uint32_t tie_id = magma_sample(&s, &m, tied, 4, NULL, NULL, cand);
    failed |= report(tie_id == 1 && magma_mt_uniform(&m) == want[1], "sampler: temperature 0 with top-k off, the lower id of a tie and one draw");
    // A forced token is taken without the sampler, with its one draw (server.c): the same as here.
    int alone = 1;
    for (int k = 0; k < 8; k++) {
        const uint32_t only = (uint32_t)k % 4;
        const magma_sampling one = {.temp = k & 1 ? 1.0f : 0.0f, .top_p = k & 2 ? 0.5f : 1.0f, .min_p = k & 4 ? 0.1f : 0.0f,
                                    .top_k = k & 2 ? 20 : 0};
        magma_mt_seed(&m, 42u);
        alone &= magma_sample(&one, &m, logits, 4, allow_only, (void *)&only, cand) == only && magma_mt_uniform(&m) == want[1];
    }
    failed |= report(alone, "sampler: a token allowed alone is taken with one draw, whatever the settings");
    s = (magma_sampling){.temp = 1.0f, .top_p = 1.0f, .min_p = 0.0f, .top_k = 0};
    memset(count, 0, sizeof count);
    magma_mt_seed(&m, 7u);
    for (int i = 0; i < 20000; i++) count[magma_sample(&s, &m, logits, 4, NULL, NULL, cand)]++;
    failed |= report(count[0] && count[3] && fabs(count[1] / 20000.0 - 0.6308) < 0.01, "sampler: top-k off at temperature 1 draws from all four");
    // the whole sort against qsort on the order written out; given descending ids it must leave
    // the ties in that order, which the comparison has to see
    enum { N_SORT = 70000 };
    magma_cand *sorted = malloc(3 * N_SORT * sizeof *sorted);
    if (!sorted) return report(0, "sampler: memory for the whole sort's check"), 1;
    magma_cand *const ref = sorted + 2 * N_SORT;
    for (uint32_t i = 0; i < N_SORT; i++) sorted[i] = ref[i] = (magma_cand){i, sort_logit(i)};
    qsort(ref, N_SORT, sizeof *ref, cmp_cand_ref);
    magma_cand_sort(sorted, N_SORT, sorted + N_SORT);
    failed |= report(memcmp(sorted, ref, N_SORT * sizeof *sorted) == 0, "sampler: the whole sort is the top-k's order on 70,000 candidates");
    for (uint32_t i = 0; i < N_SORT; i++) sorted[i] = (magma_cand){N_SORT - 1 - i, sort_logit(N_SORT - 1 - i)};
    magma_cand_sort(sorted, N_SORT, sorted + N_SORT);
    failed |= report(memcmp(sorted, ref, N_SORT * sizeof *sorted) != 0, "sampler: planted descending ids leave the ties out of order");
    free(sorted);

    // budget 3 with start 10, ends {11,12} {12} {13}, forced {11,12}; the prompt gives 10 and 20
    magma_rb_seq ends[3] = {{{11, 12}, 2}, {{12}, 1}, {{13}, 1}};
    magma_rbudget b;
    for (int planted = 0; planted < 2; planted++) {
        magma_rb_init(&b, planted ? 4 : 3, 10, ends, 3, ends[0].seq, ends[0].n);
        magma_rb_accept(&b, 10, 1);
        magma_rb_accept(&b, 20, 1);
        magma_rb_accept(&b, 21, 1);
        const int free_before = magma_rb_forced(&b) < 0;
        magma_rb_accept(&b, 22, 1);
        const int64_t f1 = magma_rb_forced(&b);
        if (!planted) {
            magma_rb_accept(&b, 11, 1);
            const int64_t f2 = magma_rb_forced(&b);
            magma_rb_accept(&b, 12, 1);
            failed |= report(free_before && f1 == 11 && f2 == 12 && b.state == MAGMA_RB_DONE && magma_rb_forced(&b) < 0,
                             "reasoning budget: 3 tokens, the prompt's newline counted, then </think> forced");
        } else {
            failed |= report(f1 < 0, "reasoning budget: planted budget 4 forces nothing yet");
        }
    }
    magma_rb_init(&b, 3, 10, ends, 3, ends[0].seq, ends[0].n);
    magma_rb_accept(&b, 10, 1);
    magma_rb_accept(&b, 20, 1);
    magma_rb_accept(&b, 21, 0);
    magma_rb_accept(&b, 22, 0);
    const int waits = magma_rb_forced(&b) < 0 && b.state == MAGMA_RB_WAITING_UTF8;
    magma_rb_accept(&b, 23, 1);
    failed |= report(waits && magma_rb_forced(&b) == 11, "reasoning budget: waits for whole UTF-8 before forcing");
    magma_rb_init(&b, 3, 10, ends, 3, ends[0].seq, ends[0].n);
    magma_rb_accept(&b, 10, 1);
    magma_rb_accept(&b, 13, 1);
    failed |= report(b.state == MAGMA_RB_DONE && b.end_match == 2, "reasoning budget: <tool_call> ends the reasoning");
    // a message's tokens 30 and 31 before the end tag {11,12}, as llama-server's --reasoning-budget-message
    static const uint32_t msg_forced[4] = {30, 31, 11, 12};
    magma_rb_init(&b, 1, 10, ends, 3, msg_forced, 4);
    magma_rb_accept(&b, 10, 1);
    magma_rb_accept(&b, 20, 1);
    int64_t got[5];
    for (int i = 0; i < 4; i++) {
        got[i] = magma_rb_forced(&b);
        if (got[i] >= 0) magma_rb_accept(&b, (uint32_t)got[i], 1);
    }
    got[4] = magma_rb_forced(&b);
    failed |= report(got[0] == 30 && got[1] == 31 && got[2] == 11 && got[3] == 12 && got[4] < 0 &&
                         b.state == MAGMA_RB_DONE && b.end_match == 0,
                     "reasoning budget: the message's 2 tokens forced before </think>, then done on it");
    // budget 0 under a prompt that closes the reasoning itself: its </think> ends the forcing
    magma_rb_init(&b, 0, 10, ends, 3, msg_forced, 4);
    magma_rb_accept(&b, 10, 1);
    const int64_t at_open = magma_rb_forced(&b);
    magma_rb_accept(&b, 12, 1);
    failed |= report(at_open == 30 && b.state == MAGMA_RB_DONE && b.end_match == 1 && magma_rb_forced(&b) < 0,
                     "reasoning budget: budget 0 and the prompt's </think> force none of the message");
    return failed;
}

static const char REPLY_TOOLS[] =
    "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{"
    "\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},"
    "\"required\":[\"path\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{"
    "\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"path\",\"content\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\",\"properties\":{"
    "\"n\":{\"type\":[\"number\",\"null\"]},\"s\":{\"type\":[\"string\",\"boolean\"]}}}}}]";

// Feeds text to a fresh grammar in pieces of `step` bytes; 1 when accepted and complete, 0 when
// accepted but incomplete, -1 when refused.
static int tc_run(const magma_tools *t, const char *text, size_t step) {
    magma_tc g;
    magma_tc_start(&g, t, 0);
    const size_t n = strlen(text);
    for (size_t i = 0; i < n; i += step)
        if (magma_tc_feed(&g, (const uint8_t *)text + i, i + step < n ? step : n - i, MAGMA_TAG_NONE) != 0) return -1;
    return magma_tc_done(&g);
}

static int reply_quiet;  // a planted defect's mismatch is expected: no diagnostic

// The parse of text (n bytes, tag as magma_reply_parse's) equal to the reasoning, the content and
// the calls written as "NAME ARGS;" each.
static int parse_is(magma_chat_kind kind, const magma_tools *t, const char *text, size_t n, const uint8_t *tag,
                    int complete, const char *reasoning, const char *content, const char *calls) {
    magma_reply r = {0};
    if (magma_reply_parse(kind, text, n, tag, complete, t, &r) != 0) return 0;
    magma_bytes c = {0};
    for (uint32_t i = 0; i < r.n_call; i++) {
        magma_bytes_put(&c, r.call[i].name.p, r.call[i].name.n);
        magma_bytes_put(&c, " ", 1);
        magma_bytes_put(&c, r.call[i].args.p, r.call[i].args.n);
        magma_bytes_put(&c, ";", 1);
    }
    const int ok = r.reasoning.n == strlen(reasoning) && !memcmp(r.reasoning.p, reasoning, r.reasoning.n) &&
                   r.content.n == strlen(content) && !memcmp(r.content.p, content, r.content.n) &&
                   c.n == strlen(calls) && !memcmp(c.p, calls, c.n);
    if (!ok && !reply_quiet)
        printf("  got reasoning [%.*s] content [%.*s] calls [%.*s]\n", (int)r.reasoning.n, r.reasoning.p,
               (int)r.content.n, r.content.p, (int)c.n, c.p);
    magma_bytes_free(&c);
    magma_reply_free(&r);
    return ok;
}

static int reply_is(const magma_tools *t, const char *text, const char *reasoning, const char *content,
                    const char *calls) {
    return parse_is(MAGMA_CHAT_QWEN35, t, text, strlen(text), NULL, 1, reasoning, content, calls);
}

// Qwen4's text from spec, in which the bytes 1 to 4 stand for those tags' tokens (reply.h): their
// pieces into text, their tags into tag. The length.
static size_t q4_spell(const char *spec, char *text, uint8_t *tag, size_t cap) {
    static const char *const piece[] = {"", "<tool_call>", "</tool_call>", "<think>", "</think>"};
    size_t n = 0;
    for (const char *c = spec; *c; c++) {
        const uint8_t t = (uint8_t)*c <= MAGMA_TAG_THINK_END ? (uint8_t)*c : MAGMA_TAG_NONE;
        const char *p = t ? piece[t] : c;
        const size_t pn = t ? strlen(p) : 1;
        if (n + pn > cap) return 0;
        memcpy(text + n, p, pn);
        memset(tag + n, MAGMA_TAG_NONE, pn);
        tag[n] = t;
        n += pn;
    }
    return n;
}

static int q4_is(const magma_tools *t, const char *spec, int complete, const char *reasoning, const char *content,
                 const char *calls) {
    char text[512];
    uint8_t tag[512];
    const size_t n = q4_spell(spec, text, tag, sizeof text);
    return n && parse_is(MAGMA_CHAT_QWEN4, t, text, n, tag, complete, reasoning, content, calls);
}

// Feeds Qwen4's grammar spec's tokens, one tag token or one byte at a time: 1 accepted and
// complete, 0 accepted, -1 refused.
static int q4_tc_run(const magma_tools *t, const char *spec) {
    char text[512];
    uint8_t tag[512];
    const size_t n = q4_spell(spec, text, tag, sizeof text);
    magma_tc g;
    magma_tc_start(&g, t, 1);
    for (size_t i = 0; i < n;) {
        static const uint8_t len[] = {1, 11, 12, 7, 8};
        if (magma_tc_feed(&g, (const uint8_t *)text + i, len[tag[i]], tag[i]) != 0) return -1;
        i += len[tag[i]];
    }
    return magma_tc_done(&g);
}

// Qwen4's reply parse and grammar, where the tags are tokens (upstream llama.cpp at fac2b15,
// common/parsers/qwen3-coder.cpp), on cases worked from its source and matching what its own
// parser gives for the same replies; each has its counterpart next to it.
static int test_reply_qwen4(const magma_tools *t) {
    int failed = 0;
    failed |= report(q4_is(NULL, "\x03why\n\x04Hi", 1, "why", "Hi", ""), "qwen4 parse: one newline before </think> is left out");
    failed |= report(q4_is(NULL, "<think>why\n</think>Hi", 1, "", "<think>why\n</think>Hi", ""),
                     "qwen4 parse: tags spelled in ordinary tokens are text");
    failed |= report(q4_is(NULL, "\x03long\n", 0, "long", "", "") && q4_is(NULL, "\x03long\n", 1, "long\n", "", ""),
                     "qwen4 parse: a growing reply holds back a cut delimiter, a finished one keeps it as text");
    failed |= report(q4_is(t, "\x03r\x04Look.\n\n\x01\n<function=read>\n</function>\n\x02", 1, "r", "Look.", "read {};") &&
                         q4_is(t, "\x03r\x04Look.\n\n\n\x01\n<function=read>\n</function>\n\x02", 1, "r", "Look.\n", "read {};"),
                     "qwen4 parse: content stops ahead of up to two newlines before a call");
    failed |= report(q4_is(t, "\x03r\x04\x01\n<function=read>\n</function>\n</tool_call>", 1, "r", "", ""),
                     "qwen4 parse: a call closed by </tool_call> as text is dropped");
    failed |= report(q4_is(t, "\x03r\x04\x01\n<function=read_file", 0, "r", "", "") &&
                         q4_is(t, "\x03r\x04\x01\n<function=read_file>", 0, "r", "", "read_file {;"),
                     "qwen4 parse: a call shows only once its <function=NAME> is whole");
    failed |= report(q4_is(t, "\x03r\x04\x01\n<function=read_file>\n<parameter=pa", 0, "r", "", "read_file {;") &&
                         q4_is(t, "\x03r\x04\x01\n<function=read_file>\n<parameter=path", 0, "r", "", "read_file {;") &&
                         q4_is(t, "\x03r\x04\x01\n<function=read_file>\n<parameter=path>", 0, "r", "", "read_file {\"path\":;") &&
                         q4_is(t, "\x03r\x04\x01\n<function=read_file>\n<parameter=path>\n", 0, "r", "", "read_file {\"path\":;") &&
                         q4_is(t, "\x03r\x04\x01\n<function=read_file>\n<parameter=path>\nx", 0, "r", "", "read_file {\"path\":\"x;"),
                     "qwen4 parse: an argument shows once its <parameter=NAME> is whole, a string's quote once the text "
                     "after it cannot be the argument's close");
    failed |= report(q4_is(t, "\x03r\x04\x01\n<function=read>\n<parameter=s>\ntru", 0, "r", "", "read {\"s\":;") &&
                         q4_is(t, "\x03r\x04\x01\n<function=read>\n<parameter=s>\ntrx", 0, "r", "", "read {\"s\":\"trx;"),
                     "qwen4 parse: a cut string-or-boolean value waits while it could still be a boolean");
    failed |= report(q4_is(t, "\x03r\x04\x01\n<function=read_file>\n<parameter=path>\n\xff\n</parameter>\n</function>\n\x02", 1,
                           "r", "", "read_file {\"path\":\"\xEF\xBF\xBD\"};"),
                     "qwen4 parse: invalid UTF-8 in a value reads as U+FFFD");
    const char *call = "\x01\n<function=read>\n</function>\n";
    char spec[128];
    snprintf(spec, sizeof spec, "%s\x02", call);
    failed |= report(q4_tc_run(t, spec) == 1, "qwen4 grammar: a call closed by the </tool_call> token");
    snprintf(spec, sizeof spec, "%s</tool_call>", call);
    failed |= report(q4_tc_run(t, spec) == -1, "qwen4 grammar: </tool_call> as text is refused");
    snprintf(spec, sizeof spec, "%s\x02\n%s\x02", call, call);
    failed |= report(q4_tc_run(t, spec) == 1, "qwen4 grammar: a second call opened by the <tool_call> token");
    snprintf(spec, sizeof spec, "%s\x02\n<tool_call>", call);
    failed |= report(q4_tc_run(t, spec) == -1, "qwen4 grammar: a second <tool_call> as text is refused");
    failed |= report(q4_tc_run(t, "\x01\n<function=write_file>\n<parameter=path>\nx\n</parameter>\n<parameter=content>\na\x02"
                                  "b\n</parameter>\n</function>\n\x02") == 1,
                     "qwen4 grammar: a string value takes the </tool_call> token");

    // UTF-8 as llama_grammar_decode_utf8 reads it, cases worked from its source and matching the masks
    // llama.cpp's own grammar gives. Before <tool_call> the grammar steps
    // a token at a time: it refuses a piece only where the decode cannot read on from the previous one.
    magma_tc scan = {0};
    const int scan_ok = magma_tc_scan_allows(&scan, (const uint8_t *)"\x80", 1) != 0 &&
                        magma_tc_scan_allows(&scan, (const uint8_t *)"\xc0", 1) == 0 &&
                        magma_tc_scan(&scan, (const uint8_t *)"a\xf0\x93", 3) == 0 &&
                        magma_tc_scan_allows(&scan, (const uint8_t *)"A", 1) != 0 &&
                        magma_tc_scan_allows(&scan, (const uint8_t *)"<tool_call>", 11) != 0 &&
                        magma_tc_scan(&scan, (const uint8_t *)"\x80\x80", 2) == 0 &&
                        magma_tc_scan_allows(&scan, (const uint8_t *)"\x80", 1) != 0 &&
                        magma_tc_scan_allows(&scan, (const uint8_t *)"b\0\x80", 3) == 0;
    failed |= report(scan_ok, "qwen4 grammar: before <tool_call> a piece is refused only where UTF-8 cannot read on, "
                              "read up to a NUL");
    // In a string it steps by code points (q4_tc_run feeds a byte a piece): a lead byte carried to the next
    // piece must meet a continuation byte, and a piece may not end on 0xC0 or 0xC1, which only start
    // overlong code points.
#define WF "\x01\n<function=write_file>\n<parameter=path>\n"
    failed |= report(q4_tc_run(t, WF "\xc3\xa9\xf0\x93\x80\x80\n</parameter>\n<parameter=content>\nb\n</parameter>\n"
                                     "</function>\n\x02") == 1 &&
                         q4_tc_run(t, WF "\xc3" "A") == -1 && q4_tc_run(t, WF "\xc2") == 0 && q4_tc_run(t, WF "\xc0") == -1,
                     "qwen4 grammar: a string's code points split across pieces, each beside a refusal");
#undef WF
    // An overlong code point counts as the character it encodes: C0 BC is '<' and starts </parameter>.
    static const char *const over[][2] = {{"\xc0\xbc", "/parameter>\nzz"}, {"\xc0\xbd", "/parameter>\nzz"}};
    int over_got[2];
    for (int k = 0; k < 2; k++) {
        magma_tc g;
        magma_tc_start(&g, t, 1);
        static const char head[] = "\n<function=write_file>\n<parameter=path>\nx\n";
        over_got[k] = magma_tc_feed(&g, (const uint8_t *)"<tool_call>", 11, MAGMA_TAG_TOOL_CALL) == 0 &&
                      magma_tc_feed(&g, (const uint8_t *)head, sizeof head - 1, MAGMA_TAG_NONE) == 0 &&
                      magma_tc_feed(&g, (const uint8_t *)over[k][0], 2, MAGMA_TAG_NONE) == 0 &&
                      magma_tc_feed(&g, (const uint8_t *)over[k][1], strlen(over[k][1]), MAGMA_TAG_NONE) == 0;
    }
    failed |= report(over_got[0] == 0 && over_got[1] == 1,
                     "qwen4 grammar: an overlong '<' in a string starts the delimiter, an overlong '=' does not");
    return failed;
}

// Qwen4's JSON values, worked from upstream's json() parsers and matching
// what they give for the same replies; each has its counterpart next to it.
static int test_reply_qwen4_json(void) {
    static const char tools[] = "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\","
                                "\"properties\":{\"a\":{\"type\":\"array\"},\"m\":{},\"o\":{\"type\":[\"string\",\"object\"]}},"
                                "\"required\":[\"a\"]}}}]";
    char err[256];
    magma_json_doc *doc = magma_json_parse(tools, strlen(tools), err, sizeof err);
    magma_tools t;
    if (!doc || magma_tools_read(MAGMA_CHAT_QWEN4, magma_json_root(doc), &t, err, sizeof err) != 0) {
        magma_json_free(doc);
        return report(0, err);
    }
    int failed = 0;
#define JV(a) "\x03r\x04\x01\n<function=f>\n<parameter=a>\n" a
#define JE "\n</parameter>\n</function>\n\x02"
    failed |= report(q4_is(&t, JV("[1, {\"k\": [true, null]}, -0.5e+2]" JE), 1, "r", "", "f {\"a\":[1, {\"k\": [true, null]}, -0.5e+2]};") &&
                         q4_is(&t, JV(" [1]" JE), 1, "r", "", "") && q4_is(&t, JV("[1] " JE), 1, "r", "", "") &&
                         q4_is(&t, JV("[01]" JE), 1, "r", "", ""),
                     "qwen4 json: a JSON value is taken as written, none with a space around it or a bad number");
    failed |= report(q4_is(&t, JV("{\"x\": \"y\"}" JE), 1, "r", "", "f {\"a\":{\"x\": \"y\"}};"),
                     "qwen4 json: any JSON value parses whatever the schema's type");
    failed |= report(q4_is(&t, JV("[\"x\ty\x1f\", \"\\\\t\"]" JE), 1, "r", "", "f {\"a\":[\"x\\ty\\u001f\", \"\\\\t\"]};") &&
                         q4_is(&t, JV("[1,\n\t2]" JE), 1, "r", "", "f {\"a\":[1,\n\t2]};"),
                     "qwen4 json: control characters are escaped inside strings, kept outside them");
    failed |= report(q4_is(&t, JV("[\"a\n</parameter>\nb\"]" JE), 1, "r", "", "f {\"a\":[\"a\\n</parameter>\\nb\"]};"),
                     "qwen4 json: a string holds the argument's close");
    failed |= report(q4_is(&t, JV("[\"ab\\"), 0, "r", "", "f {\"a\":[\"ab;") &&
                         q4_is(&t, JV("[\"\\u00"), 0, "r", "", "f {\"a\":[\";") &&
                         q4_is(&t, JV("[1, 2 "), 0, "r", "", "f {\"a\":[1, 2 ;") &&
                         q4_is(&t, JV("[tr"), 0, "r", "", "f {\"a\":[tr;") &&
                         q4_is(&t, JV("[\"ab\\q\""), 0, "r", "", "") && q4_is(&t, JV("[\"\\u0g"), 0, "r", "", ""),
                     "qwen4 json: a cut value shows up to a cut escape, a bad escape drops the call");
    failed |= report(q4_is(&t, JV("[]\n</parameter>\n<parameter=o>\n{\"k\": 1}" JE), 1, "r", "", "f {\"a\":[],\"o\":{\"k\": 1}};") &&
                         q4_is(&t, JV("[]\n</parameter>\n<parameter=o>\n{\"k\": 1} x" JE), 1, "r", "",
                               "f {\"a\":[],\"o\":\"{\\\"k\\\": 1} x\"};") &&
                         q4_is(&t, JV("[]\n</parameter>\n<parameter=o>\n{\"k\": 1}\n</par"), 0, "r", "", "f {\"a\":[],\"o\":;") &&
                         q4_is(&t, JV("[]\n</parameter>\n<parameter=m>\n7" JE), 1, "r", "", "f {\"a\":[],\"m\":7};") &&
                         q4_is(&t, JV("[]\n</parameter>\n<parameter=m>\n7 apples" JE), 1, "r", "", "f {\"a\":[],\"m\":\"7 apples\"};"),
                     "qwen4 json: a string-or-object value is JSON when the close follows, else a string");
    // RULE_RECURSIVE_LIMIT: json-value entered 64 times inside itself is the most
    char spec[256], text[256];
    uint8_t tag[256];
    int rc[2];
    for (int k = 0; k < 2; k++) {
        int n = snprintf(spec, sizeof spec, "%s", JV(""));
        for (int i = 0; i < 64; i++) spec[n++] = '[';
        if (k) spec[n++] = '1';
        for (int i = 0; i < 64; i++) spec[n++] = ']';
        snprintf(spec + n, sizeof spec - n, "%s", JE);
        magma_reply r = {0};
        rc[k] = magma_reply_parse(MAGMA_CHAT_QWEN4, text, q4_spell(spec, text, tag, sizeof text), tag, 1, &t, &r);
        if (!k) rc[k] = rc[k] == 0 && r.n_call == 1 ? 0 : -9;
        magma_reply_free(&r);
    }
    failed |= report(rc[0] == 0 && rc[1] == 2, "qwen4 json: a value nested 65 deep fails the reply, 64 does not");
#undef JV
#undef JE
    magma_tools_free(&t);
    magma_json_free(doc);
    return failed;
}

static int bytes_same(const magma_bytes *a, const magma_bytes *b) {
    return a->n == b->n && (!a->n || !memcmp(a->p, b->p, a->n));
}

static int reply_same(const magma_reply *a, const magma_reply *b) {
    int same = bytes_same(&a->reasoning, &b->reasoning) && bytes_same(&a->content, &b->content) &&
               a->n_call == b->n_call;
    for (uint32_t i = 0; same && i < a->n_call; i++)
        same = bytes_same(&a->call[i].name, &b->call[i].name) && bytes_same(&a->call[i].args, &b->call[i].args) &&
               a->call[i].closed == b->call[i].closed;
    return same;
}

// The resumed parse (magma_reply_stream_parse) against the whole one with complete 0 on every
// prefix of text but those that cut a tag's piece (the server grows a reply by whole tokens'
// pieces); prefixes that cut a UTF-8 character included. 1 when every one is the same.
static int stream_same(magma_chat_kind kind, const magma_tools *t, const char *text, size_t n, const uint8_t *tag) {
    static const uint8_t len[] = {1, 11, 12, 7, 8};
    magma_reply_stream st = {0};
    int ok = 1;
    for (size_t k = 0; ok && k <= n; k++) {
        int cut = 0;
        for (size_t j = k > 12 ? k - 12 : 0; tag && j < k; j++) cut |= tag[j] && k < j + len[tag[j]];
        if (cut) continue;
        magma_reply whole = {0};
        const int a = magma_reply_parse(kind, text, k, tag, 0, t, &whole);
        const int b = magma_reply_stream_parse(&st, kind, text, k, tag, t);
        ok = a == b && (a != 0 || reply_same(&whole, &st.rep));
        if (!ok && !reply_quiet)
            printf("  prefix of %zu bytes: whole %d reasoning [%.*s] content [%.*s] %u calls; resumed %d reasoning "
                   "[%.*s] content [%.*s] %u calls\n",
                   k, a, (int)whole.reasoning.n, whole.reasoning.p, (int)whole.content.n, whole.content.p,
                   whole.n_call, b, (int)st.rep.reasoning.n, st.rep.reasoning.p, (int)st.rep.content.n,
                   st.rep.content.p, st.rep.n_call);
        magma_reply_free(&whole);
    }
    magma_reply_stream_free(&st);
    return ok;
}

// What a reader of closed calls gets from the parses magma_reply_stream_due asks for, against a parse
// of every prefix: the same reasoning, content and closed calls at each. short_by drops bytes from the
// window it looks back over, the planted defect. 1 when all are the same; *skipped counts the parses saved.
static int due_same(magma_chat_kind kind, const magma_tools *t, const char *text, size_t n, const uint8_t *tag,
                    size_t short_by, size_t *skipped) {
    static const uint8_t len[] = {1, 11, 12, 7, 8};
    magma_reply_stream all = {0}, due = {0};
    int ok = 1;
    for (size_t k = 0; ok && k <= n; k++) {
        int cut = 0;
        for (size_t j = k > 12 ? k - 12 : 0; tag && j < k; j++) cut |= tag[j] && k < j + len[tag[j]];
        if (cut) continue;
        const int ask = magma_reply_stream_due(&due, text, k);
        due.seen += short_by;
        const int a = magma_reply_stream_parse(&all, kind, text, k, tag, t);
        if (ask) ok = magma_reply_stream_parse(&due, kind, text, k, tag, t) == a;
        else ++*skipped;
        uint32_t na = 0, nd = 0;
        while (na < all.rep.n_call && all.rep.call[na].closed) na++;
        while (nd < due.rep.n_call && due.rep.call[nd].closed) nd++;
        ok = ok && na == nd && bytes_same(&all.rep.reasoning, &due.rep.reasoning) &&
             bytes_same(&all.rep.content, &due.rep.content);
        for (uint32_t i = 0; ok && i < na; i++)
            ok = bytes_same(&all.rep.call[i].name, &due.rep.call[i].name) &&
                 bytes_same(&all.rep.call[i].args, &due.rep.call[i].args);
    }
    magma_reply_stream_free(&all);
    magma_reply_stream_free(&due);
    return ok;
}

// A streamed reply's parse resumed after each token is the whole parse.
static int test_reply_stream(const magma_tools *t, const magma_tools *t4) {
    int failed = 0;
    magma_tools par = *t, par4 = *t4;
    par.parallel = par4.parallel = 1;
    static const char *const plain[] = {
        "<think>\nlong thought, \xC3\xA9 and \xff and a cut \xE2\x82 sequence</think>\n\nHello \xC3\xA9 world\xC3",
        "<think>\n  \n</think>\n\nafter a blank reasoning",
        ("<think>a</\xff" "b and more"),
        "no reasoning at all \xF0\x9F\x99\x82 then text",
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof plain / sizeof *plain; i++)
        ok &= stream_same(MAGMA_CHAT_QWEN35, NULL, plain[i], strlen(plain[i]), NULL);
    failed |= report(ok, "stream parse: Ornith's growing replies without tools as parsed whole, every prefix");
    static const char *const called[] = {
        "<think>\nplan \xC3\xA9</think>\n\nText before.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.t\n"
        "</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read>\n</function>\n</tool_call>",
        "<think>\nplan<tool_call>\n<function=read>\n</function>\n</tool_call>",
        "content first <tool_call>\n<function=write_file>\n<parameter=path>\np\n</parameter>\n<parameter=content>\n"
        "x \xC3\xA9 y\n</parameter>\n</function>\n</tool_call>",
    };
    ok = 1;
    for (size_t i = 0; i < sizeof called / sizeof *called; i++)
        ok &= stream_same(MAGMA_CHAT_QWEN35, t, called[i], strlen(called[i]), NULL) &&
              stream_same(MAGMA_CHAT_QWEN35, &par, called[i], strlen(called[i]), NULL);
    failed |= report(ok, "stream parse: Ornith's growing replies with calls as parsed whole, every prefix");
    size_t skipped = 0, skip_short = 0;
    int due = 1, due_short = 1;
    for (size_t i = 0; i < sizeof called / sizeof *called; i++) {
        due &= due_same(MAGMA_CHAT_QWEN35, t, called[i], strlen(called[i]), NULL, 0, &skipped) &&
               due_same(MAGMA_CHAT_QWEN35, &par, called[i], strlen(called[i]), NULL, 0, &skipped);
        due_short &= due_same(MAGMA_CHAT_QWEN35, t, called[i], strlen(called[i]), NULL, 1, &skip_short);
    }
    static const char *const q4[] = {
        "\x03why \xC3\xA9\n\x04Hi there\n\n\x01\n<function=read>\n</function>\n\x02",
        "\x03 r\n\nmore\n\x04\n\ncontent \xff end",
        "\x03r\x04Look.\n\n\x01\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n\x02\n\x01\n"
        "<function=read>\n</function>\n\x02",
        "\x03plan\x01\n<function=write_file>\n<parameter=path>\nx\n</parameter>\n<parameter=content>\na\x02"
        "b\n</parameter>\n</function>\n\x02",
        "<think>why\n</think>Hi, tags as text",
    };
    ok = 1;
    for (size_t i = 0; i < sizeof q4 / sizeof *q4; i++) {
        char text[512];
        uint8_t tag[512];
        const size_t n = q4_spell(q4[i], text, tag, sizeof text);
        ok &= n && stream_same(MAGMA_CHAT_QWEN4, NULL, text, n, tag) && stream_same(MAGMA_CHAT_QWEN4, t4, text, n, tag) &&
              stream_same(MAGMA_CHAT_QWEN4, &par4, text, n, tag);
        due &= n && due_same(MAGMA_CHAT_QWEN4, NULL, text, n, tag, 0, &skipped) &&
               due_same(MAGMA_CHAT_QWEN4, t4, text, n, tag, 0, &skipped) &&
               due_same(MAGMA_CHAT_QWEN4, &par4, text, n, tag, 0, &skipped);
    }
    failed |= report(ok, "stream parse: Qwen4's growing replies, tags as tokens, as parsed whole, every prefix");
    failed |= report(due && skipped > 100, "stream parse: the parses left out of an open call change nothing that is sent, every prefix");
    failed |= report(!due_short, "stream parse: a planted window one byte short misses a call's end");
    // planted: a text that does not extend the last one leaves the resumed scan's stale bytes
    magma_reply_stream st = {0};
    magma_reply whole = {0};
    const char *before = "<think>\nabc", *after = "<think>\nxyzw";
    const int planted = magma_reply_stream_parse(&st, MAGMA_CHAT_QWEN35, before, strlen(before), NULL, NULL) == 0 &&
                        magma_reply_stream_parse(&st, MAGMA_CHAT_QWEN35, after, strlen(after), NULL, NULL) == 0 &&
                        magma_reply_parse(MAGMA_CHAT_QWEN35, after, strlen(after), NULL, 0, NULL, &whole) == 0 &&
                        !reply_same(&whole, &st.rep);
    failed |= report(planted, "stream parse: a planted resume on a changed text differs from the whole parse");
    magma_reply_free(&whole);
    magma_reply_stream_free(&st);
    return failed;
}

// The schema reader on cases worked by hand from upstream's json-schema.cpp: the value types of
// the root, or the message of the refusal.
static int test_schema(void) {
    static const struct {
        const char *schema;
        unsigned types;
        const char *err;
    } cases[] = {
        {"{}", MAGMA_TY_ALL, NULL},
        {"true", MAGMA_TY_ALL, NULL},
        {"{\"type\":[\"string\",\"null\"],\"maxLength\":3}", MAGMA_TY_STRING | MAGMA_TY_NULL, NULL},
        {"{\"allOf\":[{\"type\":\"integer\"},{\"type\":\"number\"}]}", MAGMA_TY_INTEGER, NULL},
        {"{\"type\":\"number\"}", MAGMA_TY_NUMBER | MAGMA_TY_INTEGER, NULL},
        {"{\"enum\":[\"a\",1,1.5,null]}", MAGMA_TY_STRING | MAGMA_TY_INTEGER | MAGMA_TY_NUMBER | MAGMA_TY_NULL, NULL},
        {"{\"const\":[1]}", MAGMA_TY_ARRAY, NULL},
        {"{\"minLength\":1}", MAGMA_TY_STRING, NULL},
        {"{\"additionalProperties\":false}", MAGMA_TY_OBJECT, NULL},
        {"{\"additionalProperties\":true}", MAGMA_TY_ALL, NULL},
        {"{\"type\":\"object\",\"allOf\":[{\"type\":\"string\"}]}", MAGMA_TY_STRING, NULL},
        {"{\"$defs\":{\"n\":{\"type\":\"object\",\"properties\":{\"next\":{\"$ref\":\"#/$defs/n\"}}}},"
         "\"$ref\":\"#/$defs/n\"}",
         MAGMA_TY_OBJECT, NULL},
        {"{\"$defs\":{\"a\":{\"$ref\":\"#/$defs/a\"}},\"$ref\":\"#/$defs/a\"}", 0, NULL},
        {"{\"x\":[{\"type\":\"boolean\"}],\"$ref\":\"#/x/0\"}", MAGMA_TY_BOOLEAN, NULL},
        {"{\"type\":\"\"}", MAGMA_TY_ALL, NULL},
        {"false", 0, "JSON schema error at #: false schema is not supported"},
        {"{\"properties\":{\"a\":1}}", 0, "JSON schema error at #/properties/a: schema must be an object"},
        {"{\"$ref\":\"other.json#/a\"}", 0,
         "JSON schema error at #: unsupported $ref other.json#/a, only references into the same document are supported"},
        {"{\"$ref\":\"#/$defs/none\"}", 0, "JSON schema error at #: cannot resolve $ref #/$defs/none, $defs not found"},
        {"{\"x\":[{}],\"$ref\":\"#/x/1\"}", 0, "JSON schema error at #: cannot resolve $ref #/x/1, 1 is out of range"},
        {"{\"x\":[{}],\"$ref\":\"#/x/a\"}", 0, "JSON schema error at #: cannot resolve $ref #/x/a, a is out of range"},
        {"{\"$ref\":3}", 0, "JSON schema error at #: $ref must be a string"},
        {"{\"x\":{\"type\":\"integer\",\"minimum\":\"1\"},\"$ref\":\"#/x\"}", 0,
         "JSON schema error at #/x: minimum must be a number"},
        {"{\"anyOf\":[]}", 0, "JSON schema error at #/anyOf: must not be empty"},
        {"{\"oneOf\":{}}", 0, "JSON schema error at #/oneOf: must be an array of schemas"},
        {"{\"type\":\"string\",\"allOf\":[{},false]}", 0, "JSON schema error at #/allOf/1: false schema is not supported"},
        {"{\"type\":[]}", 0, "JSON schema error at #: type must not be empty"},
        {"{\"type\":[\"string\",5]}", 0, "JSON schema error at #/type/1: type must be a string or an array of strings"},
        {"{\"type\":\"text\"}", 0, "JSON schema error at #: unrecognized type text"},
        {"{\"enum\":[]}", 0, "JSON schema error at #: enum must be a non-empty array"},
        {"{\"type\":\"string\",\"maxLength\":-1}", 0, "JSON schema error at #: maxLength must be a non-negative integer"},
        {"{\"type\":\"string\",\"maxLength\":2.0}", 0, "JSON schema error at #: maxLength must be a non-negative integer"},
        {"{\"type\":\"array\",\"items\":{\"type\":\"string\",\"pattern\":1}}", 0,
         "JSON schema error at #/items: pattern must be a string"},
        {"{\"pattern\":1,\"format\":1}", 0, "JSON schema error at #: pattern must be a string"},
        {"{\"format\":1}", 0, "JSON schema error at #: format must be a string"},
        {"{\"properties\":[]}", 0, "JSON schema error at #: properties must be an object"},
        {"{\"additionalProperties\":1}", 0, "JSON schema error at #: additionalProperties must be a boolean or a schema"},
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        char err[512] = "";
        magma_json_doc *j = magma_json_parse(cases[i].schema, strlen(cases[i].schema), err, sizeof err);
        magma_schema_budget budget = {MAGMA_SCHEMA_NODES, MAGMA_SCHEMA_STEPS};
        magma_schema_doc *d = j ? magma_schema_build(magma_json_root(j), &budget, err, sizeof err) : NULL;
        unsigned types = 0;
        const int got = d && magma_schema_types(magma_schema_root(d), &budget, &types, err, sizeof err) == 0;
        const int one = cases[i].err ? !d && strcmp(err, cases[i].err) == 0 : got && types == cases[i].types;
        if (!one) fprintf(stderr, "  schema %s: types %u, '%s'\n", cases[i].schema, types, err);
        ok &= one;
        magma_schema_free(d);
        magma_json_free(j);
    }
    int failed = report(ok, "schema: value types and upstream's refusals, case by case");
    // bounds folded as upstream's: exclusive ones moved in, fractions rounded toward the inside
    const char *ints = "{\"properties\":{\"a\":{\"type\":\"integer\",\"exclusiveMinimum\":0.5,\"maximum\":9.7},"
                       "\"b\":{\"type\":\"integer\",\"minimum\":-1.5,\"exclusiveMaximum\":3}},\"required\":[\"b\",\"c\"]}";
    char err[512];
    magma_schema_budget budget = {MAGMA_SCHEMA_NODES, MAGMA_SCHEMA_STEPS};
    magma_json_doc *j = magma_json_parse(ints, strlen(ints), err, sizeof err);
    magma_schema_doc *d = j ? magma_schema_build(magma_json_root(j), &budget, err, sizeof err) : NULL;
    const magma_schema *r = d ? magma_schema_root(d) : NULL;
    failed |= report(r && r->kind == MAGMA_SK_OBJECT && r->n_prop == 2 && !r->prop[0].required && r->prop[1].required &&
                         r->prop[0].schema->min == 1 && r->prop[0].schema->max == 9 && r->prop[1].schema->min == -1 &&
                         r->prop[1].schema->max == 2 && r->additional == NULL,
                     "schema: integer bounds folded, required properties marked, no additional ones");
    magma_schema_free(d);
    magma_json_free(j);
    // nodes nested through references deeper than upstream's limit are refused, 128 levels read:
    // the root is the first level, d[k] the (k+2)th
    for (int depth = 126; depth <= 127; depth++) {
        magma_bytes b = {0};
        magma_bytes_puts(&b, "{\"d\":[");
        for (int k = 0; k < depth; k++) {
            char one[48];
            snprintf(one, sizeof one, "%s{\"$ref\":\"#/d/%d\"}", k ? "," : "", k + 1);
            magma_bytes_puts(&b, one);
        }
        magma_bytes_puts(&b, ",{\"type\":\"null\"}],\"$ref\":\"#/d/0\"}");
        j = magma_json_parse(b.p, b.n, err, sizeof err);
        budget = (magma_schema_budget){MAGMA_SCHEMA_NODES, MAGMA_SCHEMA_STEPS};
        d = j ? magma_schema_build(magma_json_root(j), &budget, err, sizeof err) : NULL;
        const int want = depth == 126;
        failed |= report(want ? d != NULL : !d && strcmp(err, "JSON schema is nested more than 128 levels deep") == 0,
                         want ? "schema: 128 levels nested through references are read"
                              : "schema: 129 levels nested through references are refused");
        magma_schema_free(d);
        magma_json_free(j);
        magma_bytes_free(&b);
    }
    // work exponential in a small schema's depth is cut at the budget: a type array builds the
    // object it sits in once per type, here 3 nodes doubled at each of 18 levels, about 786,000
    // against 262,144; an anyOf of two references to the next level, 24 levels deep, walks 2^24
    // paths for its types
    for (int kind = 0; kind < 2; kind++) {
        magma_bytes b = {0};
        const int levels = kind ? 24 : 18;
        if (!kind) {
            for (int k = 0; k < levels; k++) magma_bytes_puts(&b, "{\"type\":[\"object\",\"object\"],\"properties\":{\"a\":");
            magma_bytes_puts(&b, "{\"type\":\"string\"}");
            for (int k = 0; k < levels; k++) magma_bytes_puts(&b, "}}");
        } else {
            magma_bytes_puts(&b, "{\"$ref\":\"#/d/0\",\"d\":[");
            for (int k = 0; k < levels; k++) {
                char one[96];
                snprintf(one, sizeof one, "{\"anyOf\":[{\"$ref\":\"#/d/%d\"},{\"$ref\":\"#/d/%d\"}]},", k + 1, k + 1);
                magma_bytes_puts(&b, one);
            }
            magma_bytes_puts(&b, "{\"type\":\"integer\"}]}");
        }
        j = magma_json_parse(b.p, b.n, err, sizeof err);
        budget = (magma_schema_budget){MAGMA_SCHEMA_NODES, MAGMA_SCHEMA_STEPS};
        d = j ? magma_schema_build(magma_json_root(j), &budget, err, sizeof err) : NULL;
        unsigned types = 0;
        const int types_ok = d && magma_schema_types(magma_schema_root(d), &budget, &types, err, sizeof err) == 0;
        char want[160];
        if (kind) snprintf(want, sizeof want, "more than %u steps to read one request's schemas", MAGMA_SCHEMA_STEPS);
        else snprintf(want, sizeof want, ": more than %u schema nodes in one request", MAGMA_SCHEMA_NODES);
        // the node budget's refusal names the path it was met at, deep in the copies
        const size_t el = strlen(err), wl = strlen(want);
        const int one = kind ? d && !types_ok && strcmp(err, want) == 0
                             : !d && strncmp(err, "JSON schema error at #/type/", 28) == 0 && el > wl &&
                                   strcmp(err + el - wl, want) == 0;
        if (!one) fprintf(stderr, "  budget case %d: '%s'\n", kind, err);
        failed |= report(one, kind ? "schema: a walk of 2^24 paths through references is cut at the budget's steps"
                                   : "schema: type arrays doubling 18 levels deep are cut at the budget's nodes");
        magma_schema_free(d);
        magma_json_free(j);
        magma_bytes_free(&b);
    }
    return failed;
}

// Feeds pieces (split at '|') to rule name of text followed by tail: 1 taken whole (an empty stack
// at the end), 0 taken, -1 refused at some piece, -2 when the grammar does not parse.
static int gbnf_run(const char *text, const char *name, const char *tail, const char *pieces) {
    char err[256];
    magma_grammar *g = magma_grammar_parse(text, err, sizeof err);
    if (!g) return -2;
    const int64_t r = magma_grammar_rule(g, name, strlen(name));
    const int64_t rule = r < 0 ? -1 : magma_grammar_then(g, (uint32_t)r, tail, strlen(tail));
    magma_grammar_pos p;
    int rc = rule < 0 || magma_grammar_start(g, (uint32_t)rule, &p) != 0 ? -2 : 0;
    for (const char *c = pieces; rc == 0 && *c;) {
        magma_utf8_piece(&p.u);
        for (; *c && *c != '|' && rc == 0; c++) {
            const int b = magma_grammar_byte(g, &p, (uint8_t)*c);
            if (b < 0) rc = -1;
            if (b == 1 && c[1] && c[1] != '|') rc = -1;  // more text after the rule's end
            if (b == 1) rc = 1;
        }
        if (rc >= 0 && !magma_grammar_end_ok(g, &p)) rc = -1;
        if (rc == 0 && magma_grammar_keep(g, &p) != 0) rc = -2;
        if (*c == '|') c++;
        if (rc == 1 && *c) rc = -1;
    }
    magma_grammar_free(g);
    return rc;
}

// The parse error of text, "" when it parses.
static const char *gbnf_error(const char *text, char *err, size_t n) {
    magma_grammar *g = magma_grammar_parse(text, err, n);
    if (g) err[0] = 0;
    magma_grammar_free(g);
    return err;
}

// GBNF parsed and matched as llama.cpp's llama-grammar.cpp at fac2b15, on
// cases worked from its source.
static int test_grammar(void) {
    int failed = 0;
    char err[256];
    // the limits upstream throws at
    magma_bytes b = {0};
    int ok = 1;
    for (int n = 256; n <= 257; n++) {
        b.n = 0;
        magma_bytes_puts(&b, "a ::= ");
        for (int i = 0; i < n; i++) magma_bytes_puts(&b, "(");
        magma_bytes_puts(&b, "\"x\"");
        for (int i = 0; i < n; i++) magma_bytes_puts(&b, ")");
        magma_bytes_put(&b, "", 1);
        gbnf_error(b.p, err, sizeof err);
        ok &= n == 256 ? !err[0] : strstr(err, "recursion depth limit exceeded (max 256)") != NULL;
    }
    for (int n = 256; n <= 257; n++) {
        b.n = 0;
        for (int i = 0; i < n; i++) {
            char line[64];
            snprintf(line, sizeof line, "r%d ::= r%d \"x\"\n", i, i + 1);
            magma_bytes_puts(&b, line);
        }
        char last[32];
        snprintf(last, sizeof last, "r%d ::= \"x\"\n", n);
        magma_bytes_puts(&b, last);
        magma_bytes_put(&b, "", 1);
        gbnf_error(b.p, err, sizeof err);
        ok &= n == 256 ? !err[0] : strstr(err, "chained more than 256 levels deep") != NULL;
    }
    magma_bytes_free(&b);
    static const struct {
        const char *text, *err;
    } bad[] = {
        {"a ::= \"x\"{2000}", ""},
        {"a ::= \"x\"{2001}", "number of repetitions exceeds sane defaults"},
        {"a ::= \"x\"{0,2001}", ""},
        {"a ::= ((\"x\") \"y\"){1000}", ""},
        {"a ::= ((\"x\") \"y\"){1001}", "multiplied by the new repetition exceeds sane defaults"},
        {"a ::= \"x\"{3,2}", "incorrect number of repetitions"},
        {"a ::= \"x\"{99999999999999999999}", "stoull: out of range"},
        {"a ::= a \"x\" | \"y\"", "left recursion detected for nonterminal at index 0"},
        {"a ::= b? a \"x\" | \"y\"\nb ::= \"z\"", "left recursion detected"},
        {"a ::= b", "Undefined rule identifier 'b'"},
        {"a ::= <[5]>", "token rules are not supported by this engine"},
        {"a ::= [\\q]", "unknown escape"},
        {"a ::= \"\\x4\"", "expecting 2 hex chars"},
        {"a ::= \"x\" # comment\n# more\nb ::= [^\\n\\]-]+ .", ""},
        {"", "the grammar has no rules"},
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        gbnf_error(bad[i].text, err, sizeof err);
        const int one = bad[i].err[0] ? strstr(err, bad[i].err) != NULL : !err[0];
        if (!one) printf("  grammar '%s': '%s'\n", bad[i].text, err);
        ok &= one;
    }
    failed |= report(ok, "grammar: upstream's parse errors and limits (nesting 256, chains 256, repetitions 2000)");

    // verdicts, pieces split at '|'
#define INT_RULE "a ::= (\"-\" [1-9] [0-9]{0,15} | [0-5])\n"
    static const struct {
        const char *text, *pieces;
        int want;
    } cases[] = {
        {INT_RULE, "3\n", 1},
        {INT_RULE, "3", 0},
        {INT_RULE, "6", -1},
        {INT_RULE, "-0", -1},
        {INT_RULE, "-1234567890123456\n", 1},
        {INT_RULE, "-12345678901234567", -1},
        {INT_RULE, "3\n|", 1},
        {INT_RULE, "33", -1},
        // left factored: four alternates sharing "a"
        {"a ::= \"ab\" | \"ac\" | \"ad\" | \"ae\"", "a|d\n", 1},
        {"a ::= \"ab\" | \"ac\" | \"ad\" | \"ae\"", "af", -1},
        {"a ::= b | c | d | e\nb ::= \"xb\"\nc ::= \"xc\"\nd ::= \"xd\"\ne ::= \"xe\"", "xe\n", 1},
        // empty alternates, optional and repeated groups
        {"a ::= (\"x\" | ) \"y\"*", "yyy\n", 1},
        {"a ::= (\"x\" | ) \"y\"*", "xx", -1},
        {"a ::= \"x\"{2,3}", "xxx\n", 1},
        {"a ::= \"x\"{2,3}", "x\n", -1},
        {"a ::= \"x\"{2,3}", "xxxx", -1},
        {"a ::= [^a-c]+", "dz\n", 1},
        {"a ::= [^a-c]+", "b", -1},
        {"a ::= . \"!\"", "\xe2\x82\xac!\n", 1},
        // UTF-8: a piece may end inside a code point its stacks admit
        {"a ::= [\xc3\xa0-\xc3\xbf] \"x\"", "\xc3|\xa9x\n", 1},
        {"a ::= [\xc3\xa0-\xc3\xbf] \"x\"", "\xc2", -1},
        {"a ::= [\\x80-\xc3\xbf] \"x\"", "\xc0", -1},
        {"a ::= [\\x80-\xc3\xbf] \"x\"", "\xc2", 0},
        {"a ::= [^x]", "\xe2\x82", 0},
        // continuation bytes are checked only across pieces, as llama_grammar_decode_utf8
        {"a ::= [\xc3\x80-\xc3\xbf]", "\xc3" "A\n", 1},
        {"a ::= [\xc3\x80-\xc3\xbf]", "\xc3|A", -1},
        {"a ::= [\xc3\x80-\xc3\xbf]", "\x80", -1},
    };
    ok = 1;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        const int got = gbnf_run(cases[i].text, "a", "\n", cases[i].pieces);
        if (got != cases[i].want) printf("  grammar case %zu: got %d, want %d\n", i, got, cases[i].want);
        ok &= got == cases[i].want;
    }
    failed |= report(ok, "grammar: verdicts on numbers, factored and repeated rules, partial UTF-8, each beside a refusal");
#undef INT_RULE

    // Qwen4's tool calls hold such values to their parameter's rule
    static const char tools[] =
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"a\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":12},\"b\":{\"enum\":[1.5,true,null]}},"
        "\"required\":[\"a\"]}}}]";
    static const struct {
        const char *spec;
        int want;
    } calls[] = {
        {"\x01\n<function=f>\n<parameter=a>\n12\n</parameter>\n</function>\n\x02", 1},
        {"\x01\n<function=f>\n<parameter=a>\n13", -1},
        {"\x01\n<function=f>\n<parameter=a>\n0", -1},
        {"\x01\n<function=f>\n<parameter=a>\n7\n</parameter>\n<parameter=b>\n1.5\n</parameter>\n</function>\n\x02", 1},
        {"\x01\n<function=f>\n<parameter=a>\n7\n</parameter>\n<parameter=b>\nnull\n</parameter>\n</function>\n\x02", 1},
        {"\x01\n<function=f>\n<parameter=a>\n7\n</parameter>\n<parameter=b>\n2", -1},
        {"\x01\n<function=f>\n<parameter=a>\n7\n</parameter>\n<parameter=b>\n\x01", -1},
    };
    magma_json_doc *doc = magma_json_parse(tools, sizeof tools - 1, err, sizeof err);
    magma_tools t = {0};
    ok = doc && magma_tools_read(MAGMA_CHAT_QWEN4, magma_json_root(doc), &t, err, sizeof err) == 0 && t.gbnf;
    for (size_t i = 0; ok && i < sizeof calls / sizeof *calls; i++) {
        const int got = q4_tc_run(&t, calls[i].spec);
        if (got != calls[i].want) printf("  grammar call %zu: got %d, want %d\n", i, got, calls[i].want);
        ok &= got == calls[i].want;
    }
    magma_tools_free(&t);
    magma_json_free(doc);
    failed |= report(ok, "grammar: Qwen4's calls hold a bounded integer and an enum of a number, true and null");
    return failed;
}

// The tool-call grammar and the reply parser on cases worked by hand from the reference build's
// qwen3-coder parser; each acceptance has a refusal next to it.
static int test_reply(void) {
    int failed = 0;
    char err[256];
    magma_json_doc *doc = magma_json_parse(REPLY_TOOLS, strlen(REPLY_TOOLS), err, sizeof err);
    magma_tools t, t4;
    if (!doc || magma_tools_read(MAGMA_CHAT_QWEN35, magma_json_root(doc), &t, err, sizeof err) != 0) return report(0, err);
    if (magma_tools_read(MAGMA_CHAT_QWEN4, magma_json_root(doc), &t4, err, sizeof err) != 0) return report(0, err);
    failed |= report(t.n == 3 && t.tool[0].n_required == 1 && t.tool[0].param[1].types == MAGMA_TY_INTEGER &&
                         t.tool[1].n_required == 2,
                     "tools: read with types and required places");
    const char *call = "<tool_call>\n<function=read_file>\n<parameter=path>\na \"b\".txt\n</parameter>\n"
                       "<parameter=start_line>\n-12\n</parameter>\n</function>\n</tool_call>";
    int ok = 1;
    for (size_t step = 1; step <= 7; step++) ok &= tc_run(&t, call, step) == 1;
    failed |= report(ok, "grammar: a call fed in pieces of 1 to 7 bytes is accepted and complete");
    static const struct {
        const char *text;
        int want;
        const char *what;
    } cases[] = {
        {"<tool_call>\n<function=read_files>\n", -1, "an unknown tool"},
        {"<tool_call>\n<function=read>\n</function>\n</tool_call>", 1, "a name that is a prefix of another"},
        {"<tool_call>\n<function=read_file>\n</function>\n", -1, "a missing required parameter"},
        {"<tool_call>\n<function=read_file>\n<parameter=start_line>\n", -1, "an optional before the required"},
        {"<tool_call>\n<function=write_file>\n<parameter=content>\nx\n</parameter>\n<parameter=path>\np\n</parameter>\n"
         "</function>\n</tool_call>",
         1, "required parameters in any order"},
        {"<tool_call>\n<function=write_file>\n<parameter=path>\na\n</parameter>\n<parameter=path>\n", -1,
         "a required parameter twice"},
        {"<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter\n</parameter>\n</function>\n", 0,
         "a string holding a cut delimiter"},
        {"<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n<parameter=end_line>\n012", -1,
         "an integer with a leading zero"},
        {"<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n<parameter=end_line>\n1.5", -1,
         "a fraction for an integer"},
        {"<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n<parameter=end_line>\n12345678901234567",
         -1, "an integer of 17 digits"},
        {"<tool_call>\n<function=read>\n<parameter=n>\n-0.5e+10\n</parameter>\n<parameter=n>\nnull\n</parameter>\n"
         "</function>\n</tool_call>",
         1, "a number, then null, an optional parameter repeated"},
        {"<tool_call>\n<function=read>\n<parameter=n>\ntrue", -1, "a boolean where none is allowed"},
        {"<tool_call>\n<function=read>\n</function>\n</tool_call>\n\n \t<tool_call>\n<function=read>\n</function>\n"
         "</tool_call> ",
         1, "two calls, spaces between and after"},
        {"<tool_call>\n<function=read>\n</function>\n</tool_call>  ", -1, "two blanks after a call"},
        {"<tool_call>\n<function=read>\n</function>\n</tool_call>x", -1, "text after a call"},
        {"<tool_call>\n<function=read_file>\n<parameter=path>\n\xc3\xa8\x80\n</parameter>\n</function>\n</tool_call>",
         -1, "a stray continuation byte in a string"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char what[160];
        snprintf(what, sizeof what, "grammar: %s", cases[i].what);
        failed |= report(tc_run(&t, cases[i].text, 3) == cases[i].want, what);
    }
    t.parallel = 0;
    failed |= report(tc_run(&t, "<tool_call>\n<function=read>\n</function>\n</tool_call>\n<", 1) == -1,
                     "grammar: no second call when parallel calls are off");
    t.parallel = 1;

    failed |= report(reply_is(NULL, "<think>\nwhy\n</think>\n\nHello \n", "why\n", "Hello \n", ""),
                     "parse: reasoning keeps its last newline, content its trailing space");
    failed |= report(reply_is(&t, "<think>\nhmm\n</think>\n\nOk.\n\n", "hmm\n", "Ok.\n\n", ""),
                     "parse: content without calls");
    failed |= report(reply_is(&t,
                              "<think>\nr\n</think>\n\nLet me look.\n\n<tool_call>\n<function=read_file>\n"
                              "<parameter=path>\na \"b\"\n\tc\n</parameter>\n<parameter=start_line>\n3\n</parameter>\n"
                              "</function>\n</tool_call>\n<tool_call>\n<function=read>\n<parameter=s>\ntrue\n</parameter>\n"
                              "<parameter=s>\ntrue!\n</parameter>\n</function>\n</tool_call>trailing",
                              "r\n", "Let me look.\n\n",
                              "read_file {\"path\":\"a \\\"b\\\"\\n\\tc\",\"start_line\":3};"
                              "read {\"s\":true,\"s\":\"true!\"};"),
                     "parse: two calls, raw and string values, text after them dropped");
    // one required parameter is a plain sequence in llama.cpp's permute: it must come first
    failed |= report(reply_is(&t,
                              "<think>\n</think>\n\nOk <tool_call>\n<function=read_file>\n<parameter=start_line>\n3\n"
                              "</parameter>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>",
                              "", "Ok ", ""),
                     "parse: an optional before the only required drops the call");
    failed |= report(reply_is(&t, "<think>\nlong thought", "long thought", "", ""),
                     "parse: a reasoning without its end takes the rest");
    failed |= report(reply_is(&t, "<think>\n\n</think>\n\n<tool_call>\n<function=nope>\n</function>\n</tool_call>", "",
                              "", ""),
                     "parse: an unknown tool's call is dropped");
    failed |= report(reply_is(&t, "<think>\nx</think>ab<tool_c", "x", "ab", ""),
                     "parse: a cut <tool_call> is held back");
    failed |= report(reply_is(&t,
                              "<think>\nx</think><tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.t\n</param",
                              "x", "", "read_file {\"path\":\"src/a.t;"),
                     "parse: a call cut inside a value keeps it unterminated");
    failed |= report(reply_is(&t, "<think>\nplan<tool_call>\n<function=read>\n</function>\n</tool_call>", "plan", "",
                              "read {};"),
                     "parse: <tool_call> ends a reasoning");
    reply_quiet = 1;
    failed |= report(!reply_is(&t, "<think>\nwhy\n</think>\n\nHello", "why", "Hello", ""),
                     "parse: planted trimmed reasoning is caught");
    reply_quiet = 0;
    magma_reply r = {0};
    const char *bad = "<tool_call>\n<function=read_file>\n<parameter=path>\n\xff\n</parameter>\n</function>\n</tool_call>";
    failed |= report(magma_reply_parse(MAGMA_CHAT_QWEN35, bad, strlen(bad), NULL, 1, &t, &r) == 1,
                     "parse: invalid UTF-8 in a value fails");
    magma_reply_free(&r);
    failed |= report(reply_is(NULL, "<think>\na\xff" "b</think>c", "a\xEF\xBF\xBD" "b", "c", ""),
                     "parse: invalid UTF-8 in a reasoning reads as U+FFFD");
    // common_trie::check_at reads code points: one that does not decode after a delimiter's start
    // ends the match as a partial one, which until takes as the delimiter (PrismML's and upstream's
    // alike); the reasoning's close then fails there, so the whole text is content
    failed |= report(reply_is(NULL, "<think>a</\xff" "b", "", "<think>a</\xEF\xBF\xBD" "b", ""),
                     "parse: a delimiter's start cut by invalid UTF-8 stops a reasoning");
    failed |= test_reply_qwen4(&t4);
    failed |= test_reply_qwen4_json();
    failed |= test_reply_stream(&t, &t4);
    magma_tools_free(&t);
    magma_tools_free(&t4);
    magma_json_free(doc);

    static const char *const refused[] = {
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"properties\":{\"a\":{\"type\":\"object\"}}}}}]",
        ("[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"properties\":{\"a\":{\"type\":\"integer\","
         "\"minimum\":1}}}}}]"),
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"properties\":{\"a\":{\"anyOf\":[]}}}}}]",
    };
    int all = 1;
    for (size_t i = 0; i < sizeof refused / sizeof refused[0]; i++) {
        doc = magma_json_parse(refused[i], strlen(refused[i]), err, sizeof err);
        all &= doc && magma_tools_read(MAGMA_CHAT_QWEN35, magma_json_root(doc), &t, err, sizeof err) != 0;
        magma_json_free(doc);
    }
    failed |= report(all, "tools: object, constrained integer and anyOf parameters are refused");
    // Qwen4 reads the schema of the whole parameters, as upstream's foreach_parameter
    static const struct {
        const char *params;
        int n_param;  // -1: refused with err
        const char *err;
    } q4[] = {
        {"{}", 0, NULL},
        {"null", 0, NULL},
        {"{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"a\":{}}}]}", 0, NULL},
        {"{\"properties\":{\"a\":{\"enum\":[\"x\",2]},\"b\":{\"$ref\":\"#/$defs/n\"}},\"$defs\":{\"n\":"
         "{\"type\":[\"string\",\"null\"]}}}",
         2, NULL},
        {"{\"properties\":{\"a\":{\"anyOf\":[]}}}", -1,
         "tool 'f': JSON schema error at #/properties/a/anyOf: must not be empty"},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":1}}}", 1, NULL},
        {"{\"properties\":{\"a\":{\"type\":[\"array\",\"null\"]}}}", 1, NULL},
    };
    all = 1;
    for (size_t i = 0; i < sizeof q4 / sizeof *q4; i++) {
        char text[512];
        snprintf(text, sizeof text, "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":%s}}]",
                 q4[i].params);
        doc = magma_json_parse(text, strlen(text), err, sizeof err);
        const int rc = doc ? magma_tools_read(MAGMA_CHAT_QWEN4, magma_json_root(doc), &t, err, sizeof err) : -2;
        const int one = q4[i].n_param < 0 ? rc == -1 && strcmp(err, q4[i].err) == 0
                                          : rc == 0 && t.n == 1 && t.tool[0].n_param == (uint32_t)q4[i].n_param;
        if (!one) fprintf(stderr, "  tools %s: rc %d, '%s'\n", q4[i].params, rc, rc ? err : "");
        all &= one;
        if (rc == 0) {
            if (q4[i].n_param == 2)
                all &= t.tool[0].param[0].types == (MAGMA_TY_STRING | MAGMA_TY_INTEGER) &&
                       t.tool[0].param[1].types == (MAGMA_TY_STRING | MAGMA_TY_NULL) && t.tool[0].param[1].schema &&
                       t.tool[0].param[1].schema->kind == MAGMA_SK_REF;
            magma_tools_free(&t);
        }
        magma_json_free(doc);
    }
    failed |= report(all, "tools: Qwen4's read through the parameters' schema, upstream's refusals passed on");

    // Qwen4's grammar of the values that cannot be strings, byte for byte as upstream's converter
    // writes it
#define SPACE_RULE "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n"
#define STRING_RULES "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})\n"
    static const struct {
        const char *v, *grammar, *warnings;
    } conv[] = {
        {"{\"type\":\"integer\",\"minimum\":-10,\"maximum\":10}",
         SPACE_RULE "tool-0-arg-0-schema ::= (\"-\" ([0-9] | \"10\") | [0-9] | \"10\")\n", ""},
        {"{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"string\"}},\"required\":[\"a\"]}",
         STRING_RULES "integer ::= (\"-\"? integral-part)\nintegral-part ::= [0] | [1-9] [0-9]{0,15}\n" SPACE_RULE
         "string ::= \"\\\"\" char* \"\\\"\"\ntool-0-arg-0-schema ::= \"{\" space tool-0-arg-0-schema-a-kv ( \",\" space "
         "( tool-0-arg-0-schema-b-kv ) )? space \"}\"\ntool-0-arg-0-schema-a-kv ::= \"\\\"a\\\"\" space \":\" space "
         "integer\ntool-0-arg-0-schema-b-kv ::= \"\\\"b\\\"\" space \":\" space string\n",
         ""},
        {"{\"type\":\"array\",\"items\":{\"type\":\"string\",\"pattern\":\"^(?=x)a$\"}}",
         STRING_RULES SPACE_RULE "string ::= \"\\\"\" char* \"\\\"\"\ntool-0-arg-0-schema ::= \"[\" space "
         "(tool-0-arg-0-schema-item (\",\" space tool-0-arg-0-schema-item)*)? space \"]\"\ntool-0-arg-0-schema-item ::= "
         "string\n",
         "pattern ^(?=x)a$ is not supported (unsupported group syntax), accepting any string"},
        // nlohmann's dump of a double, as the grammar quotes a constant
        {"{\"const\":1000000000000000.0}", SPACE_RULE "tool-0-arg-0-schema ::= \"1e+15\"\n", ""},
        {"{\"const\":-0.0}", SPACE_RULE "tool-0-arg-0-schema ::= \"-0.0\"\n", ""},
        {"{\"const\":100.0}", SPACE_RULE "tool-0-arg-0-schema ::= \"100.0\"\n", ""},
        {"{\"const\":1e-05}", SPACE_RULE "tool-0-arg-0-schema ::= \"1e-05\"\n", ""},
    };
#undef SPACE_RULE
#undef STRING_RULES
    all = 1;
    for (size_t i = 0; i < sizeof conv / sizeof *conv; i++) {
        char text[1024];
        snprintf(text, sizeof text,
                 "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":"
                 "{\"v\":%s},\"required\":[\"v\"]}}}]",
                 conv[i].v);
        doc = magma_json_parse(text, strlen(text), err, sizeof err);
        const int rc = doc ? magma_tools_read_unguarded(MAGMA_CHAT_QWEN4, magma_json_root(doc), &t, err, sizeof err) : -2;
        const int one = rc == 0 && t.n == 1 && t.tool[0].n_param == 1 && t.tool[0].param[0].start &&
                        !strcmp(t.tool[0].param[0].start, "tool-0-arg-0-schema") &&
                        t.grammar.n == strlen(conv[i].grammar) && !memcmp(t.grammar.p, conv[i].grammar, t.grammar.n) &&
                        t.warnings.n == strlen(conv[i].warnings) &&
                        !memcmp(t.warnings.p, conv[i].warnings, t.warnings.n);
        if (!one)
            fprintf(stderr, "  grammar of %s: rc %d, '%s', '%.*s'\n", conv[i].v, rc, rc ? err : "",
                    rc ? 0 : (int)t.grammar.n, rc ? "" : t.grammar.p);
        all &= one;
        if (rc == 0) magma_tools_free(&t);
        magma_json_free(doc);
    }
    failed |= report(all, "tools: Qwen4's GBNF of non-string values as upstream's converter, warnings and constants too");

    // Optional properties cost linear work (upstream walks every suffix of them again): 3000 of them
    // pass; property names of 10000 characters 40 levels deep, a grammar of about 30 MB upstream, are
    // refused by the request's step budget
    magma_bytes big = {0};
    int oom = magma_bytes_puts(&big, "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\","
                                     "\"properties\":{\"v\":{\"type\":\"object\",\"properties\":{");
    for (int k = 0; k < 3000 && !oom; k++) {
        char prop[48];
        snprintf(prop, sizeof prop, "%s\"p%d\":{\"type\":\"null\"}", k ? "," : "", k);
        oom = magma_bytes_puts(&big, prop);
    }
    oom = oom || magma_bytes_puts(&big, "}}},\"required\":[\"v\"]}}}]");
    doc = oom ? NULL : magma_json_parse(big.p, big.n, err, sizeof err);
    int rc = doc ? magma_tools_read_unguarded(MAGMA_CHAT_QWEN4, magma_json_root(doc), &t, err, sizeof err) : -2;
    int wide = rc == 0 && t.grammar.n > 3000 * 30;
    if (rc == 0) magma_tools_free(&t);
    magma_json_free(doc);
    big.n = 0;
    oom = magma_bytes_puts(&big, "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\","
                                 "\"properties\":{\"v\":");
    char *name = malloc(10001);
    oom = oom || !name;
    if (name) {
        memset(name, 'k', 10000);
        name[10000] = 0;
    }
    for (int k = 0; k < 40 && !oom; k++) {
        name[0] = (char)('a' + k % 26);
        oom = magma_bytes_puts(&big, "{\"type\":\"object\",\"properties\":{\"") || magma_bytes_puts(&big, name) ||
              magma_bytes_puts(&big, "\":");
    }
    oom = oom || magma_bytes_puts(&big, "{\"type\":\"integer\"}");
    for (int k = 0; k < 40 && !oom; k++) oom = magma_bytes_puts(&big, "}}");
    oom = oom || magma_bytes_puts(&big, "},\"required\":[\"v\"]}}}]");
    free(name);
    doc = oom ? NULL : magma_json_parse(big.p, big.n, err, sizeof err);
    rc = doc ? magma_tools_read_unguarded(MAGMA_CHAT_QWEN4, magma_json_root(doc), &t, err, sizeof err) : -2;
    char want[96];
    snprintf(want, sizeof want, "more than %u steps to read one request's schemas", MAGMA_SCHEMA_STEPS);
    const int deep = rc == -1 && !strcmp(err, want);
    if (rc == 0) magma_tools_free(&t);
    magma_json_free(doc);
    magma_bytes_free(&big);
    if (!wide || !deep) fprintf(stderr, "  schema work: 3000 optional %d, long names deep %d ('%s')\n", wide, deep, err);
    failed |= report(wide && deep, "tools: 3000 optional properties convert, a grammar over the step budget is refused");
    return failed;
}

// A client for test_http on its own thread: sends msg (a byte every gap_s seconds when gap_s > 0),
// half-closes when asked, then reads until the server closes or half a second passes.
typedef struct {
    int port;
    const char *msg;
    size_t more;  // bytes sent after msg, in one write
    double gap_s;
    int half_close;
    int status;  // the response's status, 0 when none came
    int closed;  // the server closed the connection within the wait
    int reset;   // it was reset while msg or more was written, or while the answer was read
} http_client;

static void *http_client_run(void *p) {
    http_client *c = p;
    const int fd = socket(AF_INET, SOCK_STREAM, 0), on = 1;
    if (fd < 0) return NULL;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)c->port)};
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) == 0) {
        const size_t n = strlen(c->msg);
        for (size_t i = 0; i < n;) {
            const ssize_t w = write(fd, c->msg + i, c->gap_s > 0 ? 1 : n - i);
            if (w <= 0) break;  // the server has closed
            i += (size_t)w;
            if (c->gap_s > 0) nanosleep(&(struct timespec){0, (long)(c->gap_s * 1e9)}, NULL);
        }
        char *more = c->more ? calloc(1, c->more) : NULL;
        for (size_t i = 0; more && i < c->more;) {
            const ssize_t w = write(fd, more + i, c->more - i);
            if (w <= 0) {
                c->reset = 1;
                break;
            }
            i += (size_t)w;
        }
        free(more);
        if (c->half_close) shutdown(fd, SHUT_WR);
        char buf[4096], sink[512];
        size_t got = 0;
        struct pollfd pfd = {.fd = fd, .events = POLLIN};
        while (poll(&pfd, 1, 500) > 0) {
            const ssize_t r = got < sizeof buf - 1 ? read(fd, buf + got, sizeof buf - 1 - got) : read(fd, sink, sizeof sink);
            if (r <= 0) {  // end of stream, or a reset after the server closed with bytes unread
                c->closed = 1;
                c->reset |= r < 0;
                break;
            }
            if (got < sizeof buf - 1) got += (size_t)r;
        }
        buf[got] = 0;
        sscanf(buf, "HTTP/1.1 %d", &c->status);
    }
    close(fd);
    return NULL;
}

// The HTTP layer's guards on a real loopback socket: only
// loopback addresses are listened on; Host must name the server (DNS rebinding); POST bodies must
// be JSON (cross-site posts); a failed request releases its connection and body; the read deadline
// covers the whole request, so a client sending a byte at a time is cut, where a timeout per read
// would wait for it. The first two cases are the controls: a held connection is seen open, a good
// request is read whole.
static int test_http(void) {
    char err[256];
    magma_http_server srv;
    int failed = report(magma_http_listen(&srv, "0.0.0.0", 0, 1, err, sizeof err) != 0 && strstr(err, "loopback"),
                        "http: a non-loopback address is refused");
    if (magma_http_listen(&srv, "127.0.0.1", 0, 1, err, sizeof err) != 0) return report(0, err);
    const int p = srv.port;
    static const struct {
        const char *fmt;  // %d: the port
        int rc, status;   // status -1: not checked (a reset may swallow the answer)
        double gap_s;
        int half_close;
        const char *what;
        int docker;  // srv.docker for the case (serve --docker)
    } cases[] = {
        {"GET /health HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n\r\n", 1, 0, 0, 0,
         "http: a request to the address is read, its connection held until answered", 0},
        {"POST /tokenize HTTP/1.1\r\nHost: localhost:%d\r\nContent-Type: application/json; charset=utf-8\r\n"
         "Content-Length: 2\r\n\r\n{}", 1, 0, 0, 0, "http: a JSON POST to localhost is read with its body", 0},
        {"GET /v1/models HTTP/1.1\r\nHost: host.docker.internal:%d\r\n\r\n", 1, 0, 0, 0,
         "http: with --docker, a request from a Docker container, Host host.docker.internal, is read", 1},
        {"GET /v1/models HTTP/1.1\r\nHost: host.docker.internal:%d\r\n\r\n", -1, 400, 0, 0,
         "http: without --docker, Host host.docker.internal is refused (a hostile network's DNS rebinding)", 0},
        {"GET /health HTTP/1.1\r\nHost: rebound.example:%d\r\n\r\n", -1, 400, 0, 0,
         "http: a Host of another name is refused (DNS rebinding)", 1},
        {"GET /health HTTP/1.1\r\nHost: host.docker.internal.rebound.example:%d\r\n\r\n", -1, 400, 0, 0,
         "http: with --docker, a name that only starts with host.docker.internal is refused", 1},
        {"GET /health HTTP/1.1\r\nHost: 127.0.0.1:%d0\r\n\r\n", -1, 400, 0, 0, "http: a Host with another port is refused", 0},
        {"GET /health HTTP/1.0\r\nX-Port: %d\r\n\r\n", -1, 400, 0, 0, "http: a request without Host is refused", 0},
        {"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}", -1,
         415, 0, 0, "http: a text/plain POST is refused (cross-site posts)", 0},
        {"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Length: 2\r\n\r\n{}", -1, 415, 0, 0,
         "http: a POST without Content-Type is refused", 0},
        {"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/jsonx\r\nContent-Length: 2\r\n\r\n{}",
         -1, 415, 0, 0, "http: application/jsonx is not JSON", 0},
        {"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: 10\r\n\r\n{\"a",
         -1, 0, 0, 1, "http: a body cut short releases the connection and the body", 0},
        {"GET /health HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nUser-Agent: one byte at a time\r\n\r\n", -1, -1, 0.05, 0,
         "http: a client sending a byte at a time is cut at the request's deadline", 0},
    };
    int gone_ok = 1, gone_seen = 0, gone_want = 0;  // gone_want: the cases read whole, each looked at
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) gone_want += cases[i].rc == 1;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char msg[512];
        snprintf(msg, sizeof msg, cases[i].fmt, p);
        http_client c = {.port = p, .msg = msg, .gap_s = cases[i].gap_s, .half_close = cases[i].half_close};
        pthread_t th;
        if (pthread_create(&th, NULL, http_client_run, &c) != 0) {
            failed |= report(0, "http: client thread");
            continue;
        }
        magma_http_req r;
        srv.docker = cases[i].docker;
        const double t0 = now();
        const int rc = magma_http_next(&srv, &r, err, sizeof err);
        const double took = now() - t0;
        int ok = rc == cases[i].rc;
        if (rc == 1) {
            // The client waits for the answer, then closes when its wait ends (magma_http_gone).
            // Its close reaches the server a moment later: the look waits for it.
            gone_ok &= !magma_http_gone(&r);
            pthread_join(th, NULL);
            poll(&(struct pollfd){.fd = r.fd, .events = POLLIN}, 1, 1000);
            gone_ok &= magma_http_gone(&r);
            gone_seen++;
            ok &= !c.closed && (i != 1 || (r.body && r.body_n == 2 && strcmp(r.body, "{}") == 0));
            magma_http_done(&r);
        } else {
            ok &= r.fd == -1 && !r.body;
            pthread_join(th, NULL);
            ok &= c.closed && (cases[i].status < 0 || c.status == cases[i].status);
        }
        if (cases[i].gap_s > 0) ok &= took < 1.5;
        failed |= report(ok, cases[i].what);
    }
    failed |= report(gone_ok && gone_seen == gone_want, "http: a client waiting for its answer is open, one that closed is gone");
    // Refused on the header alone with the body on its way: a close with bytes unread is a reset, and a
    // client that fails in its write, or in a read, drops the answer.
    static const struct {
        const char *fmt;
        int status;
    } refused[] = {
        {"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: text/plain\r\nContent-Length: 90000\r\n\r\n", 415},
        {"POST /v1/models HTTP/1.1\r\nHost: host.docker.internal:%d\r\nContent-Length: 90000\r\n\r\n", 400},
        {"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
         "Content-Length: 99999999\r\n\r\n", 413},
    };
    static const size_t more[] = {90000, 900000};  // past one read of the header; the second past a socket's room too

    int told = 1;
    srv.docker = 0;
    for (size_t k = 0; k < 2 * (sizeof refused / sizeof refused[0]); k++) {
        const size_t i = k / 2;
        char msg[512];
        snprintf(msg, sizeof msg, refused[i].fmt, p);
        http_client c = {.port = p, .msg = msg, .more = more[k % 2]};
        pthread_t th;
        if (pthread_create(&th, NULL, http_client_run, &c) != 0) return report(0, "http: client thread");
        magma_http_req r;
        const double t0 = now();
        const int rc = magma_http_next(&srv, &r, err, sizeof err);
        const double took = now() - t0;
        pthread_join(th, NULL);
        const int ok = rc == -1 && r.fd == -1 && c.status == refused[i].status && !c.reset && took < 1.5;
        if (!ok)
            printf("  rc %d, status %d in place of %d, %s, %.2f s\n", rc, c.status, refused[i].status,
                   c.reset ? "reset" : "not reset", took);
        told &= ok;
    }
    failed |= report(told, "http: a request refused with its body unread gets the answer, not a reset");
    magma_http_close(&srv);
    return failed;
}

// The reading end of test_http_events: everything sent to fd, from its first read after wait_s on.
typedef struct {
    int fd;
    double wait_s;
    magma_bytes got;
} slow_reader;

static void *slow_read(void *p) {
    slow_reader *r = p;
    usleep((useconds_t)(r->wait_s * 1e6));
    char buf[16384];
    for (ssize_t n; (n = read(r->fd, buf, sizeof buf)) > 0;)
        if (magma_bytes_put(&r->got, buf, (size_t)n)) break;
    return NULL;
}

// The bytes of an answer, a stream's head and its events, named, unnamed and empty, one past the socket's
// room to a client that starts reading after the write's own limit: that write comes back short and goes on.
static int test_http_events(void) {
    enum { LONG = 900000 };
    static const struct timeval limit = {0, 200000};
    int fd[2];
    char *text = malloc(LONG);
    if (!text || socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) {
        free(text);
        return report(0, "http events: no socket pair");
    }
    for (size_t i = 0; i < LONG; i++) text[i] = (char)('a' + i % 23);
    slow_reader r = {.fd = fd[1], .wait_s = 0.3};
    pthread_t th;
    int ok = setsockopt(fd[0], SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof limit) == 0 &&
             pthread_create(&th, NULL, slow_read, &r) == 0;
    if (!ok) {
        close(fd[0]);
        close(fd[1]);
        free(text);
        return report(0, "http events: no reader");
    }
    magma_http_req q = {.fd = fd[0]};
    const double t0 = now();
    ok = magma_http_sse_begin(&q) == 0 && magma_http_sse_event(&q, "named", text, LONG) == 0;
    const double took = now() - t0;
    ok &= magma_http_sse_send(&q, "{}", 2) == 0 && magma_http_sse_event(&q, "empty", "", 0) == 0 &&
          magma_http_reply(&q, 200, "text/plain", text, 5) == 0;
    magma_http_done(&q);
    pthread_join(th, NULL);
    close(fd[1]);
    magma_bytes want = {0};
    ok &= !magma_bytes_puts(&want, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                   "Connection: close\r\n\r\nevent: named\ndata: ") &&
          !magma_bytes_put(&want, text, LONG) &&
          !magma_bytes_puts(&want, "\n\ndata: {}\n\nevent: empty\ndata: \n\n"
                                   "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\n"
                                   "Connection: close\r\n\r\nabcde");
    ok = ok && r.got.n == want.n && memcmp(r.got.p, want.p, want.n) == 0;
    magma_bytes_free(&want);
    magma_bytes_free(&r.got);
    free(text);
    return report(ok && took > 0.25, "http events: a stream's bytes whole through a write that comes back short");
}

// The thermal state a check plants with the rule on it, and the power assertion as the system
// lists it.
static int test_thermal_awake(void) {
    static const struct {
        const char *text;
        int state, cool;
    } cases[] = {{"0", 0, 1}, {"1", 1, 1}, {"2", 2, 0}, {"3", 3, 0}, {"4", -1, 0}, {"", -1, 0}};
    const char *dir = getenv("TMPDIR");
    char path[1024], err[256];
    snprintf(path, sizeof path, "%s/magma-thermal-XXXXXX", dir && *dir ? dir : "/tmp");
    const int fd = mkstemp(path);
    int ok = fd >= 0 && setenv("MAGMA_THERMAL_FILE", path, 1) == 0;
    for (size_t i = 0; ok && i < sizeof cases / sizeof *cases; i++) {
        const size_t n = strlen(cases[i].text);
        ok = ftruncate(fd, 0) == 0 && pwrite(fd, cases[i].text, n, 0) == (ssize_t)n;
        const int s = magma_thermal_state();
        ok = ok && s == cases[i].state && magma_thermal_cool(s) == cases[i].cool &&
             (magma_thermal_name(s) != NULL) == (s >= 0);
    }
    unsetenv("MAGMA_THERMAL_FILE");
    if (fd >= 0) {
        close(fd);
        unlink(path);
    }
    const int real = magma_thermal_state();
    int failed = report(ok && real >= 0 && real <= 3,
                        "thermal: a planted state is read, nominal and fair alone are cool, the system's own without one");

    const int before = magma_awake_held();
    const int took = magma_awake_begin("magma: self test", err, sizeof err) == 0 &&
                     magma_awake_begin("magma: self test", err, sizeof err) == 0;
    const int during = magma_awake_held();
    magma_awake_end();
    const int after = magma_awake_held();
    magma_awake_end();
    failed |= report(!before && took && during && !after,
                     "awake: the system lists the assertion while it is held, taken twice and released once");
    return failed;
}

// magma_read_aligned on an uncached file of 3 blocks and 801 bytes: slices off the block grid at
// one end or both, one on it, one ending with the file inside its last block, and one a byte past
// the end, each against the bytes written and with the byte after the slice left alone.
static int test_read_aligned(void) {
    enum { SIZE = 3 * MAGMA_READ_BLOCK + 801 };
    static const struct {
        uint64_t off, len;
        int err;
    } cases[] = {{800, 8192, 0}, {4095, 2, 0},  {4096, 4096, 0},      {0, 100, 0},
                 {12000, 1089, 0}, {0, SIZE, 0}, {12000, 1090, EIO}, {SIZE, 1, EIO}};
    const char *dir = getenv("TMPDIR");
    char path[1024];
    snprintf(path, sizeof path, "%s/magma-read-XXXXXX", dir && *dir ? dir : "/tmp");
    const int fd = mkstemp(path);
    uint8_t *want = malloc(SIZE), *got = malloc(SIZE + 1);
    void *bounce = NULL;
    int ok = fd >= 0 && want && got &&
             posix_memalign(&bounce, MAGMA_READ_PAGE, (size_t)magma_read_aligned_bytes(SIZE)) == 0;
    if (ok) {
        for (uint32_t i = 0; i < SIZE; i++) want[i] = (uint8_t)(i * 131 + (i >> 8));
        ok = pwrite(fd, want, SIZE, 0) == SIZE && fcntl(fd, F_NOCACHE, 1) != -1;
    }
    ok = ok && magma_read_aligned_bytes(1) == 3 * MAGMA_READ_BLOCK && magma_read_aligned_bytes(4096) == 3 * MAGMA_READ_BLOCK &&
         magma_read_aligned_bytes(4097) == 4 * MAGMA_READ_BLOCK;
    for (size_t i = 0; ok && i < sizeof cases / sizeof *cases; i++) {
        memset(got, 0xa5, SIZE + 1);
        const int e = magma_read_aligned(fd, got, cases[i].len, cases[i].off, bounce);
        ok = e == cases[i].err && (e || memcmp(got, want + cases[i].off, (size_t)cases[i].len) == 0) &&
             got[e ? 0 : cases[i].len] == 0xa5;
    }
    if (fd >= 0) {
        close(fd);
        unlink(path);
    }
    free(want);
    free(got);
    free(bounce);
    return report(ok, "aligned read: slices off the block grid, on it and ending with the file read back whole, "
                      "one past the end refused, nothing written after a slice");
}

// Anthropic's Messages request as the OpenAI chat body, against bodies written out
// from llama-server's server_chat_convert_anthropic_to_oai (llama.cpp b3f8560): the billing header's
// stamp, the system blocks joined, a string content passed whole, thinking, text and tool_use blocks
// as one message followed by the tool_result blocks, max_tokens' default, extra_params over the
// converted members; and the refusals.
static int test_anthropic(void) {
    static const struct {
        const char *in, *out;  // out NULL: refused, with the message
        const char *err;
    } cases[] = {
        {"{\"model\":\"m\",\"max_tokens\":64,\"system\":[{\"type\":\"text\",\"text\":\"x-anthropic-billing-header: "
         "cc_version=1.0.0.abc; cc_entrypoint=cli; cch=12345;\"},{\"type\":\"text\",\"text\":\"You are Claude Code.\","
         "\"cache_control\":{\"type\":\"ephemeral\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":"
         "\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"plan\",\"signature\":\"s\"},{\"type\":\"text\","
         "\"text\":\"ok\"},{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"Read\",\"input\":{\"path\":\"a\",\"n\":2}}]},"
         "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":[{\"type\":\"text\","
         "\"text\":\"A\"},{\"type\":\"text\",\"text\":\"B\"}]},{\"type\":\"text\",\"text\":\"next\"}]}],\"tools\":[{\"name\":"
         "\"Read\",\"description\":\"reads\",\"input_schema\":{\"type\":\"object\"}}],\"tool_choice\":{\"type\":\"auto\"},"
         "\"stream\":true,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":1024},\"metadata\":{\"user_id\":\"u\"}}",
         "{\"messages\":[{\"role\":\"system\",\"content\":\"x-anthropic-billing-header: cc_version=1.0.0.abc; "
         "cc_entrypoint=cli; cch=fffff;You are Claude Code.\"},{\"role\": \"user\", \"content\": \"hi\"},{\"role\":"
         "\"assistant\",\"content\":\"ok\",\"tool_calls\":[{\"id\":\"t1\",\"type\":\"function\",\"function\":{\"name\":"
         "\"Read\",\"arguments\":\"{\\\"path\\\": \\\"a\\\", \\\"n\\\": 2}\"}}],\"reasoning_content\":\"plan\"},{\"role\":"
         "\"user\",\"content\":\"next\"},{\"role\":\"tool\",\"tool_call_id\":\"t1\",\"content\":\"AB\"}],\"tools\":[{\"type\":"
         "\"function\",\"function\":{\"name\":\"Read\",\"description\":\"reads\",\"parameters\":{\"type\": \"object\"}}}],"
         "\"tool_choice\":\"auto\",\"max_tokens\":64,\"stream\":true,\"thinking_budget_tokens\":1024}",
         NULL},
        {"{\"messages\":[{\"role\":\"assistant\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},"
         "{\"type\":\"text\",\"text\":\"b\"}]}],\"stop_sequences\":[],\"extra_params\":{\"seed\":7,\"max_tokens\":9},"
         "\"output_config\":{\"effort\":\"high\"},\"thinking\":{\"type\":\"adaptive\"}}",
         "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\",\"text\":"
         "\"b\"}]}],\"stop\":[],\"reasoning_effort\":\"high\",\"seed\":7,\"max_tokens\":9}",
         NULL},
        {"{\"messages\":[{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"x\",\"name\":\"f\"}]},"
         "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"x\"}]}],\"tool_choice\":{\"type\":"
         "\"tool\",\"name\":\"f\"}}",
         "{\"messages\":[{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"x\",\"type\":\"function\","
         "\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"x\",\"content\":\"\"}],"
         "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}},\"max_tokens\":4096}",
         NULL},
        // an image whose source llama-server does not read is dropped, as there
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"file\"}},{\"type\":"
         "\"text\",\"text\":\"t\"}]}]}",
         "{\"messages\":[{\"role\":\"user\",\"content\":\"t\"}],\"max_tokens\":4096}", NULL},
        {"{\"model\":\"m\"}", NULL, "'messages' is required"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\","
         "\"media_type\":\"image/png\",\"data\":\"AA==\"}}]}]}",
         NULL, "image content is not supported by this engine"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"x\",\"content\":"
         "[{\"type\":\"tool_reference\",\"tool_name\":\"f\"}]}]}]}",
         NULL, "tool_reference content is not supported by this engine"},
        {"{\"messages\":[],\"tools\":[{\"name\":\"f\",\"defer_loading\":true}]}", NULL,
         "deferred tools (defer_loading) are not supported by this engine"},
        {"{\"messages\":[],\"tools\":[{\"name\":\"f\",\"defer_loading\":\"yes\"}]}", NULL,
         "Expected 'defer_loading' to be a boolean"},
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        char err[256] = "", perr[160];
        magma_bytes out = {0};
        magma_json_doc *d = magma_json_parse(cases[i].in, strlen(cases[i].in), perr, sizeof perr);
        const int rc = d ? magma_anthropic_request(magma_json_root(d), &out, err, sizeof err) : -3;
        const int good = cases[i].out ? rc == 0 && out.n == strlen(cases[i].out) && !memcmp(out.p, cases[i].out, out.n)
                                      : rc == -1 && !strcmp(err, cases[i].err);
        if (!good) {
            printf("  anthropic case %zu: rc %d, %s\n  got  %.*s\n", i, rc, err, (int)out.n, out.p ? out.p : "");
            ok = 0;
        }
        magma_bytes_free(&out);
        magma_json_free(d);
    }
    return report(ok, "anthropic: Messages requests as llama-server converts them, the billing header's stamp, "
                      "the refusals");
}

int magma_selftest(void) {
    int failed = test_sampler();
    failed |= test_shared_draw();
    failed |= test_anthropic();
    failed |= test_schema();
    failed |= test_grammar();
    failed |= test_reply();
    failed |= test_http();
    failed |= test_http_events();
    failed |= test_limit();
    failed |= test_wired();
    failed |= test_mem_lock();
    failed |= test_thermal_awake();
    failed |= test_profile();
    failed |= test_convert();
    failed |= test_mix();
    failed |= test_mix_exl3();
    failed |= test_aheadfit();
    failed |= test_ask();
    failed |= test_models();
    failed |= test_json_escape();
    failed |= test_beside();
    failed |= test_settings();
    failed |= test_server_carry();
    failed |= test_check();
    failed |= test_benchmark_text();
    failed |= test_benchmark();
    failed |= test_release();
    failed |= test_budget();
    failed |= test_draft();
    failed |= test_top_scan();
    failed |= test_sample_scan();
    failed |= test_penalties();
    failed |= test_gguf();
    failed |= test_tokenizer();
    failed |= test_unicode_flags();
    failed |= test_plain_text();
    failed |= test_tok_latin();
    failed |= test_effort();
    failed |= test_request_sampling();
    failed |= test_ranges();
    failed |= test_cache();
    failed |= test_cache_admit();
    failed |= test_cache_take();
    failed |= test_cache_prefetch();
    failed |= test_cache_uses();
    failed |= test_cache_lend();
    failed |= test_cache_split();
    failed |= test_cache_beside();
    failed |= test_cache_resize();
    failed |= test_cache_empty();
    failed |= test_read_aligned();
    failed |= test_quant();
    failed |= test_kld();
    failed |= test_states_crc();
    failed |= test_states_file();
    failed |= test_states_uses();
    failed |= test_gpu();
    failed |= test_mma();
    failed |= test_timing();
    failed |= test_commit_wait();
    failed |= test_guess_take();
    failed |= test_ahead_fit_header();
    failed |= test_pause();
    failed |= test_argmax();
    failed |= test_causal_mask();
    failed |= test_flash_causal();
    failed |= test_ple_conv();
    failed |= test_rms_norm_gate();
    failed |= test_conv_l2();
    failed |= test_gdn_scan();
    failed |= test_mm_id_map();
    failed |= test_mm_id_swiglu();
    failed |= test_mv_id_rows();
    failed |= test_mm_id_h();
    failed |= test_qsa_batch();
    failed |= test_qsa_list();
    failed |= test_guards();
    printf("selftest: %s\n", failed ? "FAILED" : "passed");
    return failed;
}
