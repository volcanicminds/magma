// magma: command line of the engine.
// Commands that touch the GPU or the models must run outside a sandbox that hides them.
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "aheadfit.h"
#include "benchmark.h"
#include "budget.h"
#include "chat.h"
#include "check.h"
#include "dfconvert.h"
#include "experts.h"
#include "dfref.h"
#include "draft.h"
#include "fileio.h"
#include "fwd.h"
#include "gpu.h"
#include "hwprobe.h"
#include "kcheck.h"
#include "kernels.h"
#include "kld.h"
#include "model.h"
#include "models.h"
#include "opts.h"
#include "paths.h"
#include "ple.h"
#include "qsacheck.h"
#include "quant.h"
#include "realign.h"
#include "ref.h"
#include "refgpu.h"
#include "reply.h"
#include "selftest.h"
#include "server.h"
#include "states.h"
#include "syscheck.h"
#include "tokenizer.h"
#include "weights.h"
#include "setup.h"
#include "wizard.h"

// The hardware profile the engine reads at start, magma_profile_default() unless the option --profile
// names another; set by use_engine_options, before any command runs.
static const char *profile_path;

extern char **environ;  // passed to the child of recommend's streaming measure

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

// The CPU time of every thread of the process, user and system.
static double cpu_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

// What the system did for the process since its start: its CPU time in the kernel, the page
// faults (those that waited on the disk apart), the times a thread lost its core with work left,
// and the bytes the disk delivered to it: the expert reads and the pages of every mapping (the
// n-gram and token tables), never what the page cache served. A stretch whose wall time is above
// the GPU's reads its cause here.
typedef struct {
    double kernel_s, disk_read;
    long faults, disk_faults, preempted;
} sys_use;

static sys_use sys_used(void) {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return (sys_use){(double)r.ru_stime.tv_sec + r.ru_stime.tv_usec / 1e6, magma_disk_read_bytes(),
                     r.ru_minflt + r.ru_majflt, r.ru_majflt, r.ru_nivcsw};
}

// Refuses a command that loads the whole model without a memory budget when Metal's working set
// cannot hold it; prints the reason and the fix.
static int limit_allows_load(void) {
    char why[384];
    errno = 0;
    long limit = magma_wired_limit_mb();
    if (limit < 0) fprintf(stderr, "sysctl iogpu.wired_limit_mb: %s\n", strerror(errno));
    if (magma_wired_limit_ok(limit, magma_metal_working_set(), why, sizeof why)) return 1;
    fprintf(stderr, "refused: %s\n", why);
    return 0;
}

// Prints the thermal state to stderr; 0 with the refusal when a heavy command may not start
// (magma_thermal_cool).
static int thermal_allows_run(const char *when) {
    const int s = magma_thermal_state();
    const char *name = magma_thermal_name(s);
    fprintf(stderr, "thermal state %s: %s\n", when, name ? name : "unknown");
    if (magma_thermal_cool(s)) return 1;
    fprintf(stderr, "refused: the Mac is %s; let it cool and run again\n", name ? name : "in an unknown thermal state");
    return 0;
}

// The engine's name and its origin, the first line of info and of the usage text.
#define MAGMA_ABOUT "magma, the Volcanic Minds inference engine for Apple silicon"

static int cmd_info(void) {
    printf("%s\n", MAGMA_ABOUT);
    int ok = limit_allows_load();
    if (ok) printf("wired limit: %ld MB (0 is macOS's default); Metal's working set holds the whole model\n",
                   magma_wired_limit_mb());
    const char *thermal = magma_thermal_name(magma_thermal_state());
    printf("thermal state: %s\n", thermal ? thermal : "unknown");
    char err[512];
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        fprintf(stderr, "gpu: %s\n", err);
        return 1;
    }
    printf("device: %s, recommended working set %.2f GB, largest buffer %.2f GB\n", magma_gpu_name(gpu),
           magma_gpu_working_set(gpu) / 1e9, magma_gpu_max_buffer(gpu) / 1e9);
    magma_gpu_close(gpu);
    return ok ? 0 : 1;
}

// Tensor table, one line per role and type:
// role (the name without blk.N., kept for MTP layers), type, count, GB, distinct shapes.
typedef struct {
    char role[96];
    const char *type;
    unsigned count;
    uint64_t bytes;
    char shapes[4][48];
    int n_shapes;
} group;

static int cmp_str(const void *a, const void *b) { return strcmp(a, b); }

static void print_table(const magma_model *m) {
    static group groups[256];
    int n = 0;
    uint64_t total = 0;
    for (uint64_t i = 0; i < m->gguf.n_tensors; i++) {
        const magma_tensor *t = &m->gguf.tensors[i];
        char name[128], role[96], shape[48];
        snprintf(name, sizeof name, "%.*s", (int)t->name.len, t->name.ptr);
        unsigned layer;
        int pos = 0;
        if (sscanf(name, "blk.%u.%n", &layer, &pos) == 1 && pos > 0)
            snprintf(role, sizeof role, "%s", layer >= m->hp.n_layer ? name : name + pos);
        else
            snprintf(role, sizeof role, "%s", name);
        magma_shape_str(shape, sizeof shape, t->n_dims, t->ne);
        const char *type = magma_type_name(t->type);
        int g = 0;
        while (g < n && !(strcmp(groups[g].role, role) == 0 && groups[g].type == type)) g++;
        if (g == n) {
            if (n == (int)(sizeof groups / sizeof groups[0])) continue;
            memset(&groups[n], 0, sizeof groups[n]);
            snprintf(groups[n].role, sizeof groups[n].role, "%s", role);
            groups[n].type = type;
            n++;
        }
        groups[g].count++;
        groups[g].bytes += t->size;
        total += t->size;
        int s = 0;
        while (s < groups[g].n_shapes && strcmp(groups[g].shapes[s], shape) != 0) s++;
        if (s == groups[g].n_shapes && s < 4)
            snprintf(groups[g].shapes[groups[g].n_shapes++], sizeof groups[g].shapes[0], "%s", shape);
    }
    printf("\nrole | type | count | GB | shapes\n");
    for (int g = 0; g < n; g++) {
        qsort(groups[g].shapes, (size_t)groups[g].n_shapes, sizeof groups[g].shapes[0], cmp_str);
        printf("%s | %s | %u | %.3f | ", groups[g].role, groups[g].type, groups[g].count, groups[g].bytes / 1e9);
        for (int s = 0; s < groups[g].n_shapes; s++) printf("%s%s", s ? ", " : "", groups[g].shapes[s]);
        printf("\n");
    }
    printf("total %.3f GB\n", total / 1e9);
}

static void print_model(const char *path, const magma_model *m) {
    const magma_hparams *hp = &m->hp;
    const magma_gguf *g = &m->gguf;
    printf("file: %s, GGUF v%u, %llu metadata keys, %llu tensors, data from byte %llu, alignment %llu\n", path,
           g->version, (unsigned long long)g->n_kv, (unsigned long long)g->n_tensors,
           (unsigned long long)g->data_start, (unsigned long long)g->alignment);
    unsigned n_attn = 0;
    char attn[256] = "";
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        if (m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        size_t k = strlen(attn);
        snprintf(attn + k, sizeof attn - k, "%s%u", n_attn ? " " : "", il);
        n_attn++;
    }
    printf("layers: %u compute (%u DeltaNet, %u attention at %s), %u MTP (%u tensors bound for the draft, %u not "
           "bound)\n", hp->n_layer, hp->n_layer - n_attn, n_attn, attn, hp->n_layer_all - hp->n_layer, m->n_mtp,
           m->n_skipped);
    printf("shapes: embedding %u, %u query and %u KV heads of %u, rotary on %u with base %.0f and sections %d %d %d %d, "
           "DeltaNet state %u with %u key and %u value heads, conv %u; vocabulary %u\n",
           hp->n_embd, hp->n_head, hp->n_head_kv, hp->head_dim, hp->rope_dims, hp->rope_freq_base,
           hp->rope_sections[0], hp->rope_sections[1], hp->rope_sections[2], hp->rope_sections[3], hp->ssm_d_state,
           hp->ssm_n_group, hp->ssm_dt_rank, hp->ssm_d_conv, hp->n_vocab);
    // Expert slice sizes by type, counted over layers and projections.
    struct { const char *type; uint64_t bytes; unsigned n; } slices[8];
    int ns = 0;
    for (uint32_t il = 0; il < hp->n_layer; il++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const char *type = magma_type_name(m->layers[il].exps[p]->type);
            uint64_t bytes = m->layers[il].expert_bytes[p];
            int s = 0;
            while (s < ns && !(slices[s].type == type && slices[s].bytes == bytes)) s++;
            if (s == ns && ns < 8) slices[ns++] = (typeof(slices[0])){ type, bytes, 0 };
            if (s < ns) slices[s].n++;
        }
    printf("experts: %u per layer, %u used; slices:", hp->n_expert, hp->n_expert_used);
    for (int s = 0; s < ns; s++)
        printf("%s %s %llu bytes in %u projections", s ? "," : "", slices[s].type, (unsigned long long)slices[s].bytes,
               slices[s].n);
    const uint32_t n_b3 = magma_b3_count(m);
    if (n_b3)
        printf("; %u of them at 3 bits too, %.3f GB, the best held beside the expert cache", n_b3,
               magma_b3_bytes(m, n_b3) / 1e9);
    uint64_t bound = 0, cpu = 0;
    for (uint32_t i = 0; i < m->n_bound; i++) bound += m->bound[i]->size;
    for (uint32_t i = 0; i < m->n_cpu; i++) cpu += m->cpu[i]->size;
    printf("\nbound: %u tensors, %.3f GB for the GPU; %u, %.3f GB, read by the CPU\n", m->n_bound, bound / 1e9,
           m->n_cpu, cpu / 1e9);
    if (hp->arch != MAGMA_ARCH_QWEN4EXP) return;
    printf("qwen4exp: %u residual streams, mixers of rank %u; indexer of %u heads of %u keeping %u tokens, keys "
           "pooled by %u; n-gram block on layer %d: size %u, %u heads of %u, %u taps, end of text %u, self %u\n",
           hp->hc, hp->hc_rank, hp->idx_n_head, hp->idx_head_dim, hp->idx_top_k, hp->idx_pool, hp->ple_layer,
           hp->ple_ngram, hp->ple_n_heads, hp->ple_head_dim, hp->ple_conv, hp->ple_eos, hp->ple_self);
}

static int cmd_inspect(const char *path) {
    char err[512];
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    print_model(path, &m);
    // Expert slices laid end to end: the last expert of each projection ends where its tensor ends.
    int ok = 1;
    for (uint32_t il = 0; il < m.hp.n_layer; il++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const magma_tensor *t = m.layers[il].exps[p];
            uint64_t end = magma_expert_offset(&m, il, p, m.hp.n_expert - 1) + m.layers[il].expert_bytes[p];
            ok &= end == m.gguf.data_start + t->offset + t->size;
        }
    printf("%s expert slices tile their tensors in every layer\n", ok ? "ok" : "FAIL");
    print_table(&m);
    magma_model_close(&m);
    return ok ? 0 : 1;
}

// Decodes the first, middle and last row of every bound tensor, the CPU's included, into <prefix>.f32 and lists them in
// <prefix>.txt (name, row, length, type), to compare with gguf-py's decoding.
static int cmd_rows(const char *path, const char *prefix) {
    char err[512], name[1024];
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    snprintf(name, sizeof name, "%s.f32", prefix);
    FILE *fv = fopen(name, "wb");
    snprintf(name, sizeof name, "%s.txt", prefix);
    FILE *fi = fopen(name, "w");
    float *row = NULL;
    uint64_t n_rows = 0, n_values = 0;
    int ok = fv && fi;
    if (!ok) fprintf(stderr, "cannot write %s.f32 and %s.txt: %s\n", prefix, prefix, strerror(errno));
    const uint32_t n_tensors = m.n_bound + m.n_cpu;  // the GPU's, then the CPU's
    for (uint32_t i = 0; ok && i < n_tensors; i++) {
        const magma_tensor *t = i < m.n_bound ? m.bound[i] : m.cpu[i - m.n_bound];
        uint32_t block, bytes;
        magma_type_block(t->type, &block, &bytes);
        const uint64_t ne0 = t->ne[0], rows = t->ne[1] * t->ne[2] * t->ne[3], rb = ne0 / block * bytes;
        const uint64_t pick[3] = { 0, rows / 2, rows - 1 };
        float *grown = realloc(row, ne0 * sizeof *row);
        if (!grown) {
            fprintf(stderr, "out of memory\n");
            ok = 0;
            break;
        }
        row = grown;
        for (int p = 0; p < 3 && ok; p++) {
            if (p > 0 && pick[p] == pick[p - 1]) continue;
            const uint8_t *src = magma_tensor_data(&m, t) + pick[p] * rb;
            if (magma_dequant(t->type, src, row, ne0) != 0) {
                fprintf(stderr, "cannot decode %.*s (%s)\n", (int)t->name.len, t->name.ptr, magma_type_name(t->type));
                ok = 0;
                break;
            }
            ok = fwrite(row, sizeof *row, ne0, fv) == ne0 &&
                 fprintf(fi, "%.*s %llu %llu %s\n", (int)t->name.len, t->name.ptr, (unsigned long long)pick[p],
                         (unsigned long long)ne0, magma_type_name(t->type)) > 0;
            n_rows++;
            n_values += ne0;
        }
    }
    if (fv && fclose(fv) != 0) ok = 0;
    if (fi && fclose(fi) != 0) ok = 0;
    free(row);
    printf("%s %llu rows of %u tensors, %llu values, written to %s.f32\n", ok ? "ok" : "FAIL",
           (unsigned long long)n_rows, n_tensors, (unsigned long long)n_values, prefix);
    magma_model_close(&m);
    return ok ? 0 : 1;
}

// The address of every TEXT_MARK-th string of tokenizer.ggml.tokens, for token_text; NULL when it cannot be had.
#define TEXT_MARK 64
static const uint8_t **token_marks(const magma_gguf *g) {
    uint64_t n;
    const uint8_t *p;
    char err[128];
    if (magma_gguf_array(g, "tokenizer.ggml.tokens", MAGMA_V_STRING, &n, &p, err, sizeof err) != 0) return NULL;
    const uint8_t **mark = calloc(n / TEXT_MARK + 1, sizeof *mark), *end = g->base + g->len;
    for (uint64_t i = 0; mark && i < n; i++) {
        uint64_t len;
        if (i % TEXT_MARK == 0) mark[i / TEXT_MARK] = p;
        if (end - p < 8 || (memcpy(&len, p, 8), (uint64_t)(end - p) - 8 < len)) {
            free(mark);
            return NULL;
        }
        p += 8 + len;
    }
    return mark;
}

// Text of a token from tokenizer.ggml.tokens, for display; "?" when absent. Walked from the nearest of
// token_marks' addresses, from the first string with a NULL mark.
static magma_str token_text(const magma_gguf *g, const uint8_t *const *mark, uint32_t id) {
    magma_str s = { "?", 1 };
    uint64_t n;
    const uint8_t *p;
    char err[128];
    if (magma_gguf_array(g, "tokenizer.ggml.tokens", MAGMA_V_STRING, &n, &p, err, sizeof err) != 0 || id >= n) return s;
    const uint8_t *end = g->base + g->len;
    if (mark) p = mark[id / TEXT_MARK];
    for (uint32_t i = mark ? id / TEXT_MARK * TEXT_MARK : 0;; i++) {
        uint64_t len;
        if (end - p < 8) return s;
        memcpy(&len, p, 8);
        p += 8;
        if ((uint64_t)(end - p) < len) return s;
        if (i == id) return (magma_str){ (const char *)p, len };
        p += len;
    }
}

static void print_trace(void *ctx, const char *name, int il, const float *x, uint32_t n) {
    (void)ctx;
    double sum = 0, sq = 0;
    for (uint32_t i = 0; i < n; i++) {
        sum += x[i];
        sq += (double)x[i] * x[i];
    }
    // The three first and three last values, as llama-eval-callback prints them per token; all of
    // them up to 8 (the expert ids), so a choice can be compared as a set.
    printf("trace %s-%d n=%u sum=%.6f rms=%.6g edge=", name, il, n, sum, n ? sqrt(sq / n) : 0.0);
    const uint32_t shown = n <= 8 ? n : 6;
    for (uint32_t i = 0; i < shown; i++) {
        const uint32_t k = n <= 8 || i < 3 ? i : n - 6 + i;
        printf("%s%.6g", i ? "," : "", x[k]);
    }
    printf("\n");
}

// --act-dump's records, the routed expert products' inputs as the CPU reference computes them: per
// vector int32 kind (0: exp_in, gate and up's input; 1: exp_act, one expert's down input, in the
// order of 2; 2: ffn_moe_topk, the 8 expert ids as floats), int32 layer, uint32 n, then n floats.
// A write error shows in ferror at the close.
static void dump_trace(void *ctx, const char *name, int il, const float *x, uint32_t n) {
    const int32_t kind = strcmp(name, "exp_in") == 0    ? 0
                         : strcmp(name, "exp_act") == 0 ? 1
                         : strcmp(name, "ffn_moe_topk") == 0 ? 2
                                                             : -1;
    if (kind < 0) return;
    const int32_t head[3] = {kind, il, (int32_t)n};
    fwrite(head, sizeof head, 1, ctx);
    fwrite(x, sizeof *x, n, ctx);
}

// Runs the CPU reference over the prompt token ids, then n_gen greedy tokens; prints the five most
// likely tokens after the prompt and the time per token. like_cpu rounds as llama.cpp's CPU run.
// act_dump, when not NULL, names the file of dump_trace's records (CPU only, without --trace).
// modes put parts of the layers on the GPU too (magma_refgpu_modes); routes, when not NULL, names
// the route trace file they write. mtp runs the MTP draft at every position before the trunk, on
// the trunk's hidden state of the position before, and counts how often its greedy pick is the
// trunk's at the same position, over the prompt and the generated tokens apart.
static int cmd_ref(const char *path, int trace, int like_cpu, int mtp, const magma_refgpu_modes *modes,
                   const char *routes, const char *act_dump, uint32_t n_gen, int n_prompt, char **prompt) {
    char err[512];
    const int gpu = modes->deltanet != MAGMA_REFGPU_OFF || modes->attention != MAGMA_REFGPU_OFF ||
                    modes->moe != MAGMA_REFGPU_OFF || modes->layer != MAGMA_REFGPU_OFF;
    // The GPU layers trace through their own callback, and the reference holds one.
    if (act_dump && (gpu || trace)) {
        fprintf(stderr, "--act-dump does not combine with --trace or the GPU layers\n");
        return 2;
    }
    // The GPU kernels do not round activations: a check against a rounding reference would fail.
    if (gpu && like_cpu) {
        fprintf(stderr, "--like-llama-cpu does not combine with the GPU layers\n");
        return 2;
    }
    // The next-layer predictor in the route trace runs inside the GPU's whole layer.
    if (routes && modes->layer == MAGMA_REFGPU_OFF) {
        fprintf(stderr, "--route-trace needs --gpu-layers or --check-layers\n");
        return 2;
    }
    if (gpu && !limit_allows_load()) return 1;
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    const uint32_t n_ctx = (uint32_t)n_prompt + n_gen;
    magma_ref *r = magma_ref_new(&m, n_ctx, err, sizeof err);
    float *logits = malloc((size_t)m.hp.n_vocab * sizeof *logits);
    float *dlogits = mtp ? malloc((size_t)m.hp.n_vocab * sizeof *dlogits) : NULL;
    float *zeros = mtp ? calloc(magma_hidden_len(&m.hp), sizeof *zeros) : NULL;
    int ok = r && logits && (!mtp || (dlogits && zeros));
    if (!ok) fprintf(stderr, "%s\n", r ? "out of memory" : err);
    uint32_t agree[2] = {0, 0}, drafts[2] = {0, 0};  // over the prompt, over the generated tokens
    FILE *route_file = NULL;
    if (ok && routes && !(route_file = fopen(routes, "w"))) {
        fprintf(stderr, "%s: cannot write\n", routes);
        ok = 0;
    }
    magma_refgpu *g = NULL;
    if (ok && gpu) {
        g = magma_refgpu_new(r, &m, modes, route_file, trace ? print_trace : NULL, NULL, profile_path, err, sizeof err);
        if (!g) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
        }
    } else if (ok && trace) {
        magma_ref_set_trace(r, print_trace, NULL);
    }
    FILE *dump_file = NULL;
    if (ok && act_dump) {
        if ((dump_file = fopen(act_dump, "wb")))
            magma_ref_set_trace(r, dump_trace, dump_file);
        else {
            fprintf(stderr, "%s: cannot write\n", act_dump);
            ok = 0;
        }
    }
    if (ok) magma_ref_set_like_llama_cpu(r, like_cpu);
    uint32_t token = 0, gen = 0, steps = 0;
    double t0 = now();
    for (uint32_t i = 0; ok; i++) {
        if (i < (uint32_t)n_prompt) {
            char *end;
            errno = 0;
            unsigned long v = strtoul(prompt[i], &end, 10);
            if (errno || *end || end == prompt[i] || v > UINT32_MAX) {
                fprintf(stderr, "not a token id: %s\n", prompt[i]);
                ok = 0;
                break;
            }
            token = (uint32_t)v;
        }
        uint32_t draft = UINT32_MAX;
        if (mtp) {
            const float *h = i ? magma_ref_hidden(r) : zeros;
            if (magma_ref_mtp(r, h, token, i, dlogits, NULL, err, sizeof err) != 0) {
                fprintf(stderr, "%s\n", err);
                ok = 0;
                break;
            }
            draft = 0;
            for (uint32_t v = 1; v < m.hp.n_vocab; v++) draft = dlogits[v] > dlogits[draft] ? v : draft;
        }
        if (magma_ref_step(r, token, logits, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
            break;
        }
        steps++;
        uint32_t best = 0;
        for (uint32_t v = 1; v < m.hp.n_vocab; v++) best = logits[v] > logits[best] ? v : best;
        if (mtp) {
            const int gen_pos = i >= (uint32_t)n_prompt;  // token is a greedy pick of the trunk
            drafts[gen_pos]++;
            agree[gen_pos] += draft == best;
            printf("mtp %u token %u draft %u logit %.4f trunk %u\n", i, token, draft, dlogits[draft], best);
        }
        if (i + 1 == (uint32_t)n_prompt) {
            uint32_t top[5];
            for (int k = 0; k < 5; k++) {
                top[k] = UINT32_MAX;
                for (uint32_t v = 0; v < m.hp.n_vocab; v++) {
                    int taken = 0;
                    for (int q = 0; q < k; q++) taken |= top[q] == v;
                    if (!taken && (top[k] == UINT32_MAX || logits[v] > logits[top[k]])) top[k] = v;
                }
                const magma_str s = token_text(&m.gguf, NULL, top[k]);
                printf("top %d: %u '%.*s' logit %.4f\n", k + 1, top[k], (int)s.len, s.ptr, logits[top[k]]);
            }
        }
        if (i + 1 >= (uint32_t)n_prompt) {
            if (gen == n_gen) break;
            const magma_str s = token_text(&m.gguf, NULL, best);
            printf("next %u '%.*s'\n", best, (int)s.len, s.ptr);
            fflush(stdout);
            if (++gen == n_gen) break;
        }
        token = best;
    }
    if (ok) printf("%u steps in %.2f s, %.2f s per token\n", steps, now() - t0, (now() - t0) / steps);
    if (ok && mtp)
        printf("mtp drafts agreeing with the trunk: prompt %u of %u, generated %u of %u (%.1f%%)\n", agree[0],
               drafts[0], agree[1], drafts[1], drafts[1] ? 100.0 * agree[1] / drafts[1] : 0.0);
    if (ok && g && magma_refgpu_report(g) != 0) ok = 0;
    magma_refgpu_free(g);
    if (route_file && fclose(route_file) != 0) {
        fprintf(stderr, "%s: write failed\n", routes);
        ok = 0;
    }
    if (dump_file && (ferror(dump_file) | fclose(dump_file)) != 0) {
        fprintf(stderr, "%s: write failed\n", act_dump);
        ok = 0;
    }
    free(logits);
    free(dlogits);
    free(zeros);
    magma_ref_free(r);
    magma_model_close(&m);
    return ok ? 0 : 1;
}

// The draft driver's counts since the last engine_finish: drafts run, drafted tokens checked in a
// step and accepted there, MTP drafts under the floor with two or more tokens left, plain forwards,
// and the drafts' wall time. The MTP driver checks one token a step, so its steps are checked plus
// plain; the DFlash driver checks a draft's tokens in one step, so its steps are drafts plus copies
// plus plain.
// DFlash only: rank[k], a step's first rejected proposal where the target's pick was the drafter's
// candidate k by logit (MAGMA_DF_TOP: none of them), turned, accepted proposals the selector's
// edge chose over the top logit, and vocab[s], drafts over the drafter's subset s (narrowest first,
// magma_dflash_vocab), the last over the whole vocabulary.
typedef struct {
    uint32_t drafts, checked, accepted, floor, plain;
    uint32_t copies, copied;  // DFlash: steps of tokens copied from the text (DF_COPY_MATCH), those accepted
    uint32_t rank[MAGMA_DF_TOP + 1], turned, vocab[4];
    uint32_t rows[MAGMA_DF_BLOCK + 1];  // DFlash: cycles by their step's rows, 1 a draft left unchecked
    double t;
    double t_host;  // DFlash: the part of t after the draft's batch returned, the chain on the host
} mtp_stats;

// The steps engine_step and engine_steps ran, by their tokens: count, wall time with the slowest
// step's, experts the store read and the GPU's waits on the SSD (magma_experts_load_stats); and
// engine_keep's calls and time. A step's time holds its change of the expert
// cache, when one came (engine_follow).
typedef struct {
    uint32_t n[MAGMA_FWD_MAX_STEP + 1], keeps;
    double t[MAGMA_FWD_MAX_STEP + 1], slowest[MAGMA_FWD_MAX_STEP + 1], t_keep;
    uint64_t read[MAGMA_FWD_MAX_STEP + 1], waits[MAGMA_FWD_MAX_STEP + 1];
} step_stats;

// The model on the GPU with a forward of n_ctx positions.
typedef struct {
    magma_model m;
    const uint8_t **marks;  // token_marks, for the picks `generate` prints; NULL without
    int opened, mapped;
    magma_gpu *gpu;
    magma_weights w;
    magma_experts *x;
    magma_fwd *f;
    char ahead_fit[1024]; // the read-ahead's matrices file in use (engine_ahead_fit), "" for none
    uint64_t wired0;    // the system's wired memory before the open, 0 when unread
    unsigned free_percent; // the share of memory macOS counted as free before the open, auto's base
    double wired_peak; // the largest rise of it read after a step or a prompt, 0 before any
    uint64_t budget;    // the memory budget planned at the open (engine_budget), moved by engine_follow
    // The least the budget in force stood over the wired rise at those readings, under 0 when the
    // rise passed it. After engine_follow shrinks the cache the budget before it, budget_before,
    // stays in force until budget_before_until (now()'s clock), the time the memory given back
    // takes to leave the wired count.
    double budget_margin, budget_before_until;
    uint64_t budget_margin_of;  // the budget in force at the reading closest to it, and that reading's wall clock
    time_t budget_margin_wall;
    uint64_t budget_before;
    // The expert cache following the free memory (engine_follow), on when follow:
    // cache bytes of it now, at cache_open at the open, kept from cache_least to cache_most, the
    // budget moving with it over the fixed part; cache_low and cache_high the least and the most
    // it was. No reading of the free memory before follow_read_at; every reading since
    // follow_grow_from (0 when the last one did not) called for growth, on now()'s clock.
    int follow;
    uint64_t cache, cache_open, cache_least, cache_most, cache_low, cache_high, ram_bytes, follow_calls;
    double follow_read_at, follow_grow_from;
    // The KV cache growing with the conversation (engine_room), on when grows: the expert cache holds
    // what the context's part not reached yet leaves, so cache, cache_least and cache_most are kept
    // without follow too. fixed_rest is the budget's fixed part but the KV cache; working_set Metal's.
    int grows;
    uint64_t fixed_rest, working_set;
    FILE *mtp_trace;    // where engine_mtp writes each draft's routing, or NULL
    FILE *mtp_sweep;    // when set, every pick gets a draft, written there, and none is checked
    // The MTP speculative driver (engine_advance), on when mtp: drafts under mtp_floor are not
    // checked. row is where the next pick's logits are: -1 magma_fwd_logits, else that row of the
    // last step's; pending when that step's second token, draft, is not checked yet.
    int mtp, pending, row;
    double mtp_floor;
    uint32_t draft;
    mtp_stats st;
    step_stats steps;
    magma_headscreen *screen;  // the output head's codes (open_screen), or NULL
    // The DFlash 2 drafter (open_dflash), fed by the forward's captures, or NULL. When pending, the
    // last verify step's df_rows tokens: the anchor, then the drafted ones (engine_advance_dflash).
    magma_dflash *df;
    uint32_t df_tok[MAGMA_DF_BLOCK], df_rows;
    // When set, every pick gets a draft whose candidates are written there, and none is checked.
    FILE *df_sweep;
    // Host work on the target's logits that the caller left for later (engine_deferred), or NULL:
    // it runs while the GPU drafts, whose batch does not write them, or runs a token's layers, before
    // its head is committed, and in any case before the next target forward writes them. Nonzero
    // fails the call that ran it.
    int (*deferred)(void *ctx);
    void *deferred_ctx;
    // A cycle's rows, the anchor's included: with df_cap, min(df_cap, the draft's tokens + 1);
    // without, chosen each cycle (df_rows_chosen) from the moving mean of a step's wall ms by its
    // rows, df_cost[k] over df_seen[k] steps, and of a draft's, df_draft over df_drafts_timed;
    // df_cycles counts the cycles for the exploration's turns; df_warm is 0 from a prompt to the
    // end of the next cycle, which is not timed.
    uint32_t df_cap;
    int df_warm;
    double df_cost[MAGMA_DF_BLOCK + 1], df_draft;
    uint32_t df_seen[MAGMA_DF_BLOCK + 1], df_drafts_timed, df_cycles;
    // A drafted cycle whose verdict the acceptance model has not had (df_observe): df_m tokens
    // proposed. df_refits refits took df_refit_s.
    int df_open;
    uint32_t df_m, df_refits;
    double df_refit_s;
    // The draft skipped while it loses (df_observe, without df_cap): df_yield_tok and df_yield_ms
    // are the moving means of a drafted cycle's tokens and of its ms, at its rows' cost (df_k, the
    // open cycle's) plus a draft's, over df_yields cycles up to DF_YIELD_SPAN, so their ratio weighs
    // each cycle by its time. Below a token alone's (1 / the 1-row cost) once DF_YIELD_WARM cycles
    // are in, the next df_alone tokens go alone without a draft, 1 << df_shift of them, the count
    // doubling to DF_ALONE_MOST while it stays below; df_skipped counts them.
    double df_yield_tok, df_yield_ms;
    uint32_t df_k, df_yields, df_alone, df_shift, df_skipped;
    int df_copied;  // the pending step's tokens are a copy's (DF_COPY_MATCH), not a draft's
    // The queue (engine_step_queued), on when queue: queue_b the batch of the next
    // position's forward, encoded before its token is known, or NULL; held the last step's batch,
    // its head already read, ended by the next step or engine_settle.
    int queue;
    magma_batch *queue_b, *held;
    uint32_t n_b3;  // the experts held at 3 bits beside the cache (b3.h)
} engine;

// The rise of the system's wired memory since the open began, bytes (other processes move it too):
// 0, or -1 when unread. Metal wires a buffer once the GPU uses it.
static int wired_rise(const engine *e, double *rise) {
    uint64_t wired;
    if (!e->wired0 || magma_wired_bytes(&wired, NULL, 0) != 0) return -1;
    *rise = (double)wired - (double)e->wired0;
    return 0;
}

// Keeps the largest rise in wired_peak: read after each step and prompt, while Metal still holds
// the run's buffers wired (it may unwire them a second or two after the GPU stops).
static void wired_sample(engine *e) {
    double rise;
    if (wired_rise(e, &rise) != 0) return;
    if (rise > e->wired_peak) e->wired_peak = rise;
    const uint64_t budget =
        now() < e->budget_before_until && e->budget_before > e->budget ? e->budget_before : e->budget;
    if ((double)budget - rise < e->budget_margin) {
        e->budget_margin = (double)budget - rise;
        e->budget_margin_of = budget;
        e->budget_margin_wall = time(NULL);
    }
}

// The wall clock as HH:MM:SS, for lines read against a run's samples.
static const char *wall_clock(time_t wall, char *out, size_t out_len) {
    struct tm tm;
    if (strftime(out, out_len, "%H:%M:%S", localtime_r(&wall, &tm)) == 0 && out_len) out[0] = 0;
    return out;
}

// What the engine holds: Metal's allocation and the wired memory's rise.
static void print_held(const engine *e, const char *when) {
    double rise;
    fprintf(stderr, "Metal holds %.2f GB%s", magma_gpu_allocated(e->gpu) / 1e9, when);
    if (wired_rise(e, &rise) == 0) fprintf(stderr, ", wired memory %+.2f GB since the open", rise / 1e9);
}

// The memory budget (the options --memory, --keep-free and --cache, auto without
// them), whether the forward pauses after each router even with every expert cached
// (magma_fwd_stream, the option --pauses) and whether prompts go one token at a
// time (the option --token-prefill) instead of in batches.
static magma_budget_opt budget_opt = {MAGMA_BUDGET_AUTO, 0};
static int cache_pauses, token_prefill;
// With auto's budget the expert cache follows the memory free during the run
// (engine_follow), unless --no-follow. --follow-wobble <GB>: a check's stand-in for the memory's moves,
// the cache that much smaller and back at alternate steps and prompts, with any budget.
static int no_follow_opt;
static int no_queue_opt;  // --no-queue: every one-token step encoded after the last pick
static uint64_t follow_wobble;
// engine_follow reads the free memory at most every MAGMA_FOLLOW_EVERY, waits MAGMA_FOLLOW_SETTLE
// after a change before the next reading (a shrunk pool's memory left the wired count within 0.5 s
// while the GPU worked) and grows the cache only after every reading
// for MAGMA_FOLLOW_GROW_QUIET since the last change called for growth: memory shows free for a few
// seconds each time the system swaps another program out, and that program takes it back (a cache
// that grew 5 s after a change changed 14 times in 50 s under a program at work).
// Seconds.
#define MAGMA_FOLLOW_EVERY 0.5
#define MAGMA_FOLLOW_SETTLE 1.0
#define MAGMA_FOLLOW_GROW_QUIET 30.0
// What engine_open sets up on the forward before planning the budget, so the fixed part counts it
// (magma_fwd_bytes): steps of open_step tokens (0: none) and the MTP draft, for generate's --draft
// and --mtp, and open_seqs sequences (0: one; magma_fwd_set_seqs). open_b3: the most experts it holds at 3 bits (b3.h).
static uint32_t open_step;
static uint32_t open_b3 = UINT32_MAX;
static int open_mtp;
static uint32_t open_seqs;
// The DFlash 2 drafter's file engine_open opens beside the forward, its bytes in the
// budget's fixed part, for generate's and serve's drafter (engine_drafter); NULL for none.
static const char *open_dflash;
// 1: engine_open makes the output head's codes in the fast mode (engine_screen_open), for generate
// and serve, which read the best few logits of a row; unless --whole-head.
static int open_screen;
static int whole_head_opt;
// 1: engine_open makes a KV cache of KV_STEP positions that grows with the conversation up to the
// whole context (engine_room), for serve, whose context is what a conversation may reach; unless
// --whole-kv, a context of one step, a cache the user sized (--cache) or --follow-wobble's check.
static int open_grow;
static int whole_kv_opt;
// The positions the KV cache grows and shrinks by: 0.38 GB at 8 bits on Qwen4-35B-A3B.
#define KV_STEP 32768u
// 1: engine_open fills a cache that streams with whole layers (magma_experts_fill); serve sets 0, as
// it fills after its listen (uses_warm in server.c).
static int open_fill = 1;
// --ahead <n>: the most guessed experts streaming reads ahead per layer (magma_fwd_set_ahead), 0 for
// none; -1 keeps the forward's default. --ahead-wide <n>: the same for a step of more tokens
// (magma_fwd_set_ahead_wide).
static int ahead_opt = -1, ahead_wide_opt = -1;
// --ahead-fit <file>: the read-ahead guesses with that file's fitted matrices
// (magma_fwd_set_ahead_fit, part of the forward's bytes); NULL: with the file found beside the
// model (engine_ahead_fit), else with the next layer's router. --no-ahead-fit: with the router.
static const char *ahead_fit_opt;
static int no_ahead_fit_opt;
// --ple <gguf>: the n-gram table's file (magma_model_set_ple), kept to hand to recommend's child.
static const char *ple_opt;
// --pause-spin <us> | all: how long before a pause's expected time streaming's service thread stops
// sleeping and spins (magma_fwd_set_pause_spin), all for the whole wait; unset keeps the default,
// the whole wait.
static int pause_spin_set;
static double pause_spin_s;
// --pause-split <n>: the fewest tokens of a step whose EXL3 layers go on with the experts the cache
// holds while a pause reads the others (magma_fwd_set_pause_split), 0 for never; -1 keeps the forward's
// default.
static int pause_split_opt = -1;
// The KV cache's format (magma_fwd_new, magma_args_kv): --kv-q8 asks for 8 bits (qwen4exp only),
// --kv-v4 for 8 bits with the values at 16 levels (4 bits), --kv-f16 for f16; with none (-1), kv_q8_pick
// decides.
static int kv_opt = -1;
// The forward's fast mode (magma_fwd_set_fast): --fast, or a drafter in use without --exact
// (engine_drafter).
static int fast_opt;
// magma kl's checks of qwen4exp's sparse attention: --check-qsa compares every
// token's selection with the reference's formulas (qsacheck.h), --dense-attention turns the
// selection off (magma_fwd_set_dense), in magma prefillcheck too.
static int check_qsa, dense_attention;
static magma_qsa_check *qsa_check;

// The forward's KV cache format: as asked, else magma_fwd_kv_q8_default's.
static int kv_q8_pick(const magma_hparams *hp, uint32_t n_ctx) {
    if (kv_opt >= 0) return kv_opt;
    return magma_fwd_kv_q8_default(hp, n_ctx) ? MAGMA_KV_Q8 : MAGMA_KV_F16;
}

static const char *budget_mode_name(magma_budget_mode mode) {
    switch (mode) {
        case MAGMA_BUDGET_AUTO: return "auto";
        case MAGMA_BUDGET_AT_MOST: return "at most";
        case MAGMA_BUDGET_KEEP_FREE: return "keep free";
        case MAGMA_BUDGET_CACHE: return "cache given";
    }
    return "unknown";  // unreachable: the switch names every mode
}

// A stretch's load, read at its start and end: what the system counted, the
// process's CPU time and the bytes the expert reads asked of the SSD.
typedef struct {
    sys_use sys;
    double cpu, expert_bytes;
} load_mark;

static load_mark load_now(const engine *e) {
    return (load_mark){sys_used(), cpu_seconds(), e->x ? (double)magma_experts_load_stats(e->x).bytes : 0};
}

static void load_print(const char *what, load_mark a, load_mark b, uint32_t n_tokens) {
    const double cpu = b.cpu - a.cpu;
    printf("%s's load: %.1f MB delivered by the disk, %.1f MB of them by the expert reads; CPU %.2f s (%.2f in the "
           "kernel), %.2f ms a token over %u\n",
           what, (b.sys.disk_read - a.sys.disk_read) / 1e6, (b.expert_bytes - a.expert_bytes) / 1e6, cpu,
           b.sys.kernel_s - a.sys.kernel_s, n_tokens ? 1e3 * cpu / n_tokens : 0.0, n_tokens);
}

static void engine_queue_drop(engine *e);
static void engine_close(engine *e) {
    engine_queue_drop(e);
    if (e->f && magma_fwd_streaming(e->f)) {
        const magma_experts_stats s = magma_experts_load_stats(e->x);
        fprintf(stderr,
                "streaming: %llu layer steps, %llu experts read, %.3f GB in %.2f s (%.2f GB/s); batched prompts: "
                "%llu staging rounds, %llu experts staged, %llu of them into cache slots taken in %.3f s (%llu read "
                "late), %llu more read ahead of their routes in %.2f s, %llu of them used; slots lent %llu times, "
                "%llu cached experts dropped and %llu moved for them; an area lent %llu times, %.3f GB in all, "
                "%llu cached experts dropped and %llu moved for it, lends and returns in %.3f s\n",
                (unsigned long long)s.steps, (unsigned long long)s.experts, s.bytes / 1e9, s.seconds,
                s.seconds > 0 ? s.bytes / 1e9 / s.seconds : 0.0, (unsigned long long)s.rounds,
                (unsigned long long)s.staged, (unsigned long long)s.taken, s.take_seconds,
                (unsigned long long)s.taken_late, (unsigned long long)s.staged_ahead, s.staged_ahead_seconds,
                (unsigned long long)s.staged_used, (unsigned long long)s.lends, (unsigned long long)s.lend_evicted,
                (unsigned long long)s.lend_moved, (unsigned long long)s.area_lends, s.area_bytes / 1e9,
                (unsigned long long)s.area_evicted, (unsigned long long)s.area_moved, s.area_seconds);
        if (s.prefetched > 0)
            fprintf(stderr,
                    "read-ahead: %llu of the experts read were guessed, in %.2f s, %llu of them used at the next "
                    "step (%.1f%%), %llu read-aheads ended with the GPU waiting\n",
                    (unsigned long long)s.prefetched, s.prefetch_seconds, (unsigned long long)s.used,
                    100.0 * s.used / s.prefetched, (unsigned long long)magma_fwd_ahead_overran(e->f));
        if (magma_fwd_pause_split(e->f) > 0) {
            uint64_t waits, pairs;
            magma_fwd_pause_split_stats(e->f, &waits, &pairs);
            fprintf(stderr, "split pauses from %u tokens: %llu read with the GPU at work, %llu pairs after them\n",
                    magma_fwd_pause_split(e->f), (unsigned long long)waits, (unsigned long long)pairs);
        }
        uint64_t share[MAGMA_FWD_MAX_STEP + 1], layers, tokens, uses = 0, distinct = 0;
        magma_fwd_step_share(e->f, share, &layers, &tokens);
        for (uint32_t k = 1; k <= MAGMA_FWD_MAX_STEP; k++) {
            uses += k * share[k];
            distinct += share[k];
        }
        if (layers > 0) {
            fprintf(stderr,
                    "steps of more tokens: %llu layer steps, %.2f tokens each; %llu expert uses on %llu experts, "
                    "%.2f tokens an expert; of the uses, by the tokens sharing their expert:",
                    (unsigned long long)layers, (double)tokens / layers, (unsigned long long)uses,
                    (unsigned long long)distinct, (double)uses / distinct);
            for (uint32_t k = 1; k <= MAGMA_FWD_MAX_STEP; k++)
                fprintf(stderr, " %u %.1f%%", k, 100.0 * k * share[k] / uses);
            fputc('\n', stderr);
        }
        if (e->follow || (e->grows && s.resizes))
            fprintf(stderr,
                    "%s: the expert cache changed %llu times in %.3f s, from %.2f GB at the open to %.2f GB at "
                    "the end, between %.2f and %.2f GB; %llu cached experts dropped and %llu moved for it\n",
                    e->follow ? "follow" : "room", (unsigned long long)s.resizes, s.resize_seconds,
                    e->cache_open / 1e9, e->cache / 1e9,
                    e->cache_low / 1e9, e->cache_high / 1e9, (unsigned long long)s.resize_evicted,
                    (unsigned long long)s.resize_moved);
    }
    if (e->f) {
        const char *thermal = magma_thermal_name(magma_thermal_state());
        // After the run, with the pipelines and command buffers it made, which the open does not see.
        print_held(e, " at the end");
        if (e->wired_peak > 0) {
            // The budget is a ceiling on the wired memory's rise, checked here;
            // one that follows the free memory is compared at each reading.
            const double margin = e->budget_margin / 1e9;
            fprintf(stderr, ", up to %+.2f GB through the run, %.3f GB %s the budget", e->wired_peak / 1e9,
                    fabs(margin), margin >= 0 ? "under" : "over");
            char at[16];
            if (e->follow && e->budget_margin_wall)
                fprintf(stderr, " in force at the closest reading (%.2f GB at %s)", e->budget_margin_of / 1e9,
                        wall_clock(e->budget_margin_wall, at, sizeof at));
        }
        fprintf(stderr, "; thermal state at the end: %s\n", thermal ? thermal : "unknown");
        struct rusage r;
        getrusage(RUSAGE_SELF, &r);
        fprintf(stderr, "process since the start: %.3f GB delivered by the disk, CPU %.2f s in user mode and %.2f s "
                        "in the kernel\n", magma_disk_read_bytes() / 1e9, r.ru_utime.tv_sec + r.ru_utime.tv_usec / 1e6,
                r.ru_stime.tv_sec + r.ru_stime.tv_usec / 1e6);
    }
    // Timed by part, so a slow exit names the part that holds it.
    const int ran = e->f != NULL;
    double t[6];
    t[0] = now();
    magma_fwd_free(e->f);
    magma_dflash_close(e->df);
    magma_headscreen_free(e->screen);
    t[1] = now();
    magma_experts_free(e->x);
    t[2] = now();
    if (e->mapped) magma_weights_unmap(&e->w);
    t[3] = now();
    if (e->gpu) magma_gpu_close(e->gpu);
    t[4] = now();
    free(e->marks);  // into the model's file
    if (e->opened) magma_model_close(&e->m);
    t[5] = now();
    if (ran)
        fprintf(stderr, "teardown: %.3f s (forward %.3f, expert cache %.3f, weights %.3f, GPU %.3f, model %.3f)\n",
                t[5] - t[0], t[1] - t[0], t[2] - t[1], t[3] - t[2], t[4] - t[3], t[5] - t[4]);
    magma_awake_end();
}

// The most the expert cache may hold with the KV cache's size now: not past Metal's working set nor
// up to every expert, which is another cache (b.all in engine_budget).
static uint64_t cache_most_now(const engine *e) {
    uint64_t least, most;
    magma_experts_resize_range(e->x, &least, &most);
    const uint64_t fixed = e->fixed_rest + magma_fwd_kv_bytes(e->f, magma_fwd_kv_room(e->f)),
                   set = e->working_set > fixed ? e->working_set - fixed : 0, partial = magma_expert_total(&e->m) - 1;
    if (most > set) most = set;
    return most < partial ? most : partial;
}

// Plans the memory budget of budget_opt once the weights are mapped and the forward is built (the
// fixed part), makes the expert cache it leaves (reading every expert when it holds them all) and
// prints the budget to stderr. With a KV cache that grows (open_grow) the plan counts the whole
// context's, so what opens can also fill its context, and the expert cache takes what the
// conversation has not reached. 0, or -1 with the reason in err.
static int engine_budget(engine *e, const char *path, const magma_profile *prof, uint32_t fill_threads, char *err,
                         size_t err_len) {
    // The GPU overhead is wired beside Metal's buffers, so the budget holds it too: magma recommend
    // measures it with the model's cache line, and a model without one, as on a Mac's first run,
    // counts the default.
    const magma_profile_cache *c = magma_profile_find_cache(prof, path);
    const uint32_t n_ctx = magma_fwd_n_ctx(e->f);
    const uint64_t kv = magma_fwd_kv_bytes(e->f, n_ctx), weights = magma_weights_bytes(&e->w),
                   drafter = e->df ? magma_dflash_bytes(e->df) : 0,
                   screen = e->screen ? magma_headscreen_bytes(e->screen) : 0, overhead = magma_budget_overhead(c),
                   experts = magma_expert_total(&e->m), lend = magma_fwd_prompt_bytes(e->f);
    // later: the bytes the KV cache still grows by, the expert cache's until then.
    uint64_t later = kv - magma_fwd_kv_bytes(e->f, magma_fwd_kv_room(e->f)), fwd = magma_fwd_bytes(e->f),
             fixed = weights + fwd + drafter + screen + overhead;
    char drafter_part[48] = "", screen_part[48] = "", b3_part[64] = "";
    if (e->df) snprintf(drafter_part, sizeof drafter_part, ", drafter %.2f", drafter / 1e9);
    if (e->screen) snprintf(screen_part, sizeof screen_part, ", output head's codes %.2f", screen / 1e9);
    uint64_t cache_floor;
    if (magma_experts_floor(&e->m, lend, &cache_floor, err, err_len) != 0) return -1;
    magma_budget b;
    // The experts at 3 bits beside the cache, where the file has them: memory no conversation takes back.
    uint32_t n_b3;
    uint64_t b3;
    if (magma_b3_budget(&e->m, &budget_opt, prof, c, e->free_percent, fixed, later, experts, cache_floor, lend, open_b3, &b,
                      &n_b3, &b3, err, err_len) != 0)
        return -1;
    fixed += b3;
    e->n_b3 = n_b3;
    if (n_b3) snprintf(b3_part, sizeof b3_part, ", %u experts at 3 bits %.2f", n_b3, b3 / 1e9);
    if (b.all && later) {  // every expert fits beside the whole context: nothing to gain by growing
        if (magma_fwd_kv_resize(e->f, n_ctx, err, err_len) != 0) return -1;
        fwd += later;
        fixed += later;
        later = 0;
    }
    const uint64_t cache = !later ? b.cache : b.cache + later < experts ? b.cache + later : experts - 1;
    e->budget = b.budget;
    e->budget_margin = (double)b.budget;
    // The prompt's scratch: the forward's beside a cache of every expert (magma_fwd_set_experts holds
    // it), else lent by the cache to each prompt.
    char lend_part[96] = "";
    if (lend)
        snprintf(lend_part, sizeof lend_part,
                 b.all ? " with the prompt's scratch of %.2f" : "; the prompt's scratch of %.2f GB lent by the cache",
                 lend / 1e9);
    fprintf(stderr, "memory: %s budget %.2f GB%s; fixed part %.2f GB (weights but the routed experts %.2f, forward "
            "%.2f%s%s%s%s, GPU overhead %.2f with a margin of %.2f for its spread%s); expert cache %.2f GB of %.2f GB%s%s",
            budget_mode_name(budget_opt.mode), b.budget / 1e9, b.capped ? " (lowered to Metal's working set)" : "",
            (fixed + b.held) / 1e9, weights / 1e9, (fwd + b.held) / 1e9, b.all ? lend_part : "", drafter_part,
            screen_part, b3_part, overhead / 1e9, MAGMA_OVERHEAD_SPREAD / 1e9,
            c ? "" : ", a default as this model's is unmeasured",
            cache / 1e9, experts / 1e9, b.all ? ", every expert" : "", b.all ? "" : lend_part);
    if (later)
        fprintf(stderr, "; room for %u positions now and for up to %u as the conversation grows, %.2f GB more of KV "
                "cache and the expert cache then %.2f GB (--whole-kv: all from the start)",
                magma_fwd_kv_room(e->f), n_ctx, later / 1e9, b.cache / 1e9);
    if (c)
        fprintf(stderr, "; this model's recommended cache %.2f GB, minimum %.2f GB", c->recommended / 1e9,
                c->minimum / 1e9);
    if (budget_opt.mode == MAGMA_BUDGET_AUTO)
        fprintf(stderr, "; free at the start as macOS counts it %u%% of %.2f GB (%.2f GB), %.2f GB left free and "
                "%.2f GB for the run beyond its budget",
                e->free_percent, prof->ram_bytes / 1e9, prof->ram_bytes / 100 * e->free_percent / 1e9,
                MAGMA_AUTO_FREE / 1e9, MAGMA_AUTO_RUN_EXTRA / 1e9);
    fprintf(stderr, "\n");
    if (b.below_minimum)
        fprintf(stderr, "warning: an expert cache of %.2f GB%s is below this model's minimum of %.2f GB: decode keeps "
                "less than %.0f%% of its speed with every expert cached\n", b.cache / 1e9,
                later ? ", what a conversation as long as the context leaves," : "", c->minimum / 1e9,
                100 * MAGMA_MINIMUM_SHARE);
    if (!c && !b.all)
        fprintf(stderr, "warning: the profile has no cache line for this model, so its minimum expert cache is "
                "unknown and the cache of %.2f GB streams the rest from the SSD; magma recommend measures it\n",
                cache / 1e9);
    // At or above the experts' total the cache holds them all; below it, its slots fit the budget.
    if (!(e->x = magma_experts_new(e->gpu, &e->m, b.all ? UINT64_MAX : cache, n_b3, fill_threads, err, err_len)))
        return -1;
    const magma_cache *oc = magma_experts_cache(e->x);
    uint64_t bytes;
    double s;
    magma_experts_fill_stats(e->x, &bytes, &s);
    if (magma_cache_holds_all(oc))
        fprintf(stderr, "expert cache: %.2f GB read in %.2f s\n", bytes / 1e9, s);
    else
        fprintf(stderr, "expert cache: %.2f GB of slots for %.2f GB of experts, empty, streaming\n",
                magma_cache_slot_bytes(oc) / 1e9, magma_cache_expert_bytes(oc) / 1e9);
    uint64_t least, most;
    magma_experts_resize_range(e->x, &least, &most);
    const int follows = budget_opt.mode == MAGMA_BUDGET_AUTO && !no_follow_opt;
    if (most) {
        e->fixed_rest = fixed - (kv - later);
        e->working_set = prof->gpu_working_set_bytes;
        e->grows = later > 0;
        e->cache = e->cache_open = e->cache_low = e->cache_high = cache;
        e->cache_least = least;
        e->cache_most = most = cache_most_now(e);
    }
    if (!follows && !follow_wobble) return 0;
    if (!most) {
        fprintf(stderr, "follow: the cache holds every expert, so it stays as it is\n");
        return 0;
    }
    if (follow_wobble && (cache < least || cache - least < follow_wobble)) {
        magma_errf(err, err_len, "--follow-wobble: %.2f GB less of a cache of %.2f GB is under the %.2f GB it needs",
                 follow_wobble / 1e9, cache / 1e9, least / 1e9);
        return -1;
    }
    e->follow = 1;
    e->ram_bytes = prof->ram_bytes;
    if (follow_wobble)
        fprintf(stderr, "follow: the expert cache goes %.2f GB smaller and back at alternate steps and prompts\n",
                follow_wobble / 1e9);
    else
        fprintf(stderr, "follow: the expert cache follows the free memory from %.2f to %.2f GB, smaller under %.2f GB "
                "free and larger over %.2f GB, toward %.2f GB free\n", least / 1e9, most / 1e9,
                (MAGMA_AUTO_FREE - MAGMA_FOLLOW_LOW) / 1e9, (MAGMA_AUTO_FREE + MAGMA_FOLLOW_HIGH) / 1e9,
                (MAGMA_AUTO_FREE + MAGMA_FOLLOW_REST) / 1e9);
    return 0;
}

// Moves the expert cache with the memory free now (magma_budget_follow), or by
// --follow-wobble's alternation: called at a step's or a prompt's start, when no GPU work reads the
// pools. It grows only with may_grow, which a prompt does not give: no reading comes while a
// prompt runs, minutes for a long one, so the memory free at its start is not spent on it. 0, or
// -1 when a pool could not be made anew.
static int engine_follow(engine *e, int may_grow) {
    if (!e->follow) return 0;
    const double t = now();
    uint64_t want, free_bytes = 0;
    if (follow_wobble) {
        want = e->follow_calls++ % 2 ? e->cache_open : e->cache_open - follow_wobble;
    } else {
        if (t < e->follow_read_at) return 0;
        e->follow_read_at = t + MAGMA_FOLLOW_EVERY;
        char err[256];
        unsigned percent;
        if (magma_memory_free_percent(&percent, err, sizeof err) != 0) {
            fprintf(stderr, "warning: follow: %s; the expert cache stays at %.2f GB\n", err, e->cache / 1e9);
            e->follow_read_at = INFINITY;
            return 0;
        }
        free_bytes = e->ram_bytes / 100 * percent;
        want = magma_budget_follow(e->cache, free_bytes, e->cache_least, e->cache_most);
        if (want > e->cache) {
            if (e->follow_grow_from == 0) e->follow_grow_from = t;
            if (!may_grow || t - e->follow_grow_from < MAGMA_FOLLOW_GROW_QUIET) return 0;
        } else {
            e->follow_grow_from = 0;
        }
    }
    if (want == e->cache) return 0;
    char err[512];
    const int rc = magma_experts_resize(e->x, want, err, sizeof err);
    if (rc < 0) {
        fprintf(stderr, "follow: %s\n", err);
        return -1;
    }
    if (rc == 0) return 0;
    const double done = now();
    if (!follow_wobble) {
        // One line a change, with the wall clock: a run's samples and what pressed are read against it.
        char at[16];
        double rise = 0;
        wired_rise(e, &rise);
        fprintf(stderr,
                "follow: %s %.2f GB free, the expert cache from %.2f to %.2f GB in %.0f ms, wired memory %+.2f GB "
                "since the open\n",
                wall_clock(time(NULL), at, sizeof at), free_bytes / 1e9, e->cache / 1e9, want / 1e9, 1e3 * (done - t),
                rise / 1e9);
    }
    if (want < e->cache) {
        if (!(t < e->budget_before_until && e->budget_before > e->budget)) e->budget_before = e->budget;
        e->budget_before_until = done + MAGMA_FOLLOW_SETTLE;
    }
    e->budget = e->budget - e->cache + want;
    e->cache = want;
    if (want < e->cache_low) e->cache_low = want;
    if (want > e->cache_high) e->cache_high = want;
    e->follow_read_at = done + MAGMA_FOLLOW_SETTLE;
    e->follow_grow_from = 0;
    return 0;
}

// Whether the KV cache must grow before a token at position end - 1.
static int room_due(const engine *e, uint64_t end) { return e->grows && end > magma_fwd_kv_room(e->f); }

static int engine_settle(engine *e);

// Gives the KV cache room for positions, by steps of KV_STEP: the expert cache gives up the bytes it
// grows by, so the budget holds; when it is at its least the budget rises by the rest, said on
// stderr. With may_shrink, a request's start, a room at least two steps too large goes back to the
// expert cache; one step is kept, for the reply that would ask for it again. Ends the batches in
// flight. 0, or -1 with the reason printed.
static int engine_room(engine *e, uint64_t positions, int may_shrink) {
    if (!e->grows) return 0;
    const uint32_t n_ctx = magma_fwd_n_ctx(e->f), have = magma_fwd_kv_room(e->f);
    const uint64_t up = positions ? (positions + KV_STEP - 1) / KV_STEP * KV_STEP : KV_STEP;
    const uint32_t want = up < n_ctx ? (uint32_t)up : n_ctx;
    if (want == have) return 0;
    if (want < have && (!may_shrink || have - want < 2 * KV_STEP || magma_fwd_position(e->f) > want)) return 0;
    if (engine_settle(e) != 0) return -1;
    char err[512], at[16];
    const double t = now();
    const uint64_t fixed = e->fixed_rest + magma_fwd_kv_bytes(e->f, want), was = e->cache;
    uint64_t least, most, cache = e->budget > fixed ? e->budget - fixed : 0;
    magma_experts_resize_range(e->x, &least, &most);
    int rc = 0;
    if (want < have) {
        rc = magma_fwd_kv_resize(e->f, want, err, sizeof err);
        most = rc ? 0 : cache_most_now(e);
        if (cache > most) cache = most;
        if (cache < was) cache = was;
    } else {
        if (cache > was) cache = was;  // a cache of all the experts but one leaves some of the budget
        if (cache < least) cache = least < was ? least : was;
    }
    if (rc == 0 && cache != was) {
        rc = magma_experts_resize(e->x, cache, err, sizeof err);
        if (rc == 1) e->cache = cache;  // 0: refused, the cache as it was
        rc = rc < 0 ? -1 : 0;
    }
    if (rc == 0 && want > have) rc = magma_fwd_kv_resize(e->f, want, err, sizeof err);
    if (rc != 0) {
        fprintf(stderr, "room for %u positions: %s\n", want, err);
        return -1;
    }
    e->cache_most = cache_most_now(e);
    if (e->cache < e->cache_low) e->cache_low = e->cache;
    if (e->cache > e->cache_high) e->cache_high = e->cache;
    const double done = now();
    // What one of the two gave back leaves the wired count a moment after the other took it.
    const uint64_t kv_was = magma_fwd_kv_bytes(e->f, have), kv = magma_fwd_kv_bytes(e->f, want);
    e->budget_before = e->budget + (kv > kv_was ? kv - kv_was : kv_was - kv);
    e->budget_before_until = done + MAGMA_FOLLOW_SETTLE;
    e->follow_read_at = done + MAGMA_FOLLOW_SETTLE;
    fprintf(stderr, "room: %s KV cache for %u positions, it was %u, %.2f GB; the expert cache from %.2f to %.2f GB, in "
            "%.0f ms\n",
            wall_clock(time(NULL), at, sizeof at), want, have, kv / 1e9, was / 1e9, e->cache / 1e9, 1e3 * (done - t));
    if (fixed + e->cache > e->budget) {
        fprintf(stderr, "warning: the expert cache cannot give all of it: the budget goes from %.2f to %.2f GB\n",
                e->budget / 1e9, (fixed + e->cache) / 1e9);
        e->budget = fixed + e->cache;
    }
    return 0;
}

// Opens the model, maps its weights, builds the forward, makes the expert cache the memory budget
// leaves (engine_budget) and hands it to the forward, which streams with a partial cache or with
// cache_pauses; prints the budget, the cache and Metal's allocation to stderr, the reason on
// failure.
// Gives the forward the read-ahead's matrices: --ahead-fit's file, else the model
// file's path with .ahead added when that file exists, unless --no-ahead-fit. A file found there
// that does not fit the model stops the open as a given one does, rather than guessing with the
// router without a word.
static int engine_ahead_fit(engine *e, const char *path, char *err, size_t err_len) {
    char beside[sizeof e->ahead_fit];
    const char *fit = ahead_fit_opt;
    if (!fit && !no_ahead_fit_opt) {
        const int n = snprintf(beside, sizeof beside, "%s.ahead", path);
        if (n > 0 && (size_t)n < sizeof beside && access(beside, F_OK) == 0) fit = beside;
    }
    if (!fit) return 0;
    if (magma_fwd_set_ahead_fit(e->f, fit, err, err_len) != 0) {
        const size_t used = strlen(err);
        if (fit == beside && used < err_len)
            snprintf(err + used, err_len - used, "; it sits beside the model: "
                                                 "--no-ahead-fit leaves it out");
        return -1;
    }
    snprintf(e->ahead_fit, sizeof e->ahead_fit, "%s", fit);
    return 0;
}

// The plan of the forward's and the weights' bytes made without a GPU (magma_fwd_plan_bytes,
// magma_weights_plan_bytes), with which magma wizard offers only the contexts that fit, against
// what the open built: a difference is a bug in the plan, stopped here rather than left to a
// wizard's wrong offer.
static int engine_plan_check(engine *e, uint32_t n_ctx, uint64_t max_buffer, char *err, size_t err_len) {
    uint64_t fwd, lend, weights;
    if (magma_fwd_plan_bytes(&e->m, n_ctx, magma_fwd_kv_q8(e->f), open_step, open_mtp, *e->ahead_fit != 0, open_seqs,
                             dense_attention, &fwd, &lend, err, err_len) != 0 ||
        magma_weights_plan_bytes(&e->m, max_buffer, &weights, err, err_len) != 0)
        return -1;
    // The plan is the whole context's; a KV cache that grows has only its first positions now.
    const uint64_t built = magma_fwd_bytes(e->f) + magma_fwd_kv_bytes(e->f, n_ctx) -
                           magma_fwd_kv_bytes(e->f, magma_fwd_kv_room(e->f));
    if (fwd == built && lend == magma_fwd_prompt_bytes(e->f) && weights == magma_weights_bytes(&e->w)) return 0;
    magma_errf(err, err_len,
               "the plan without a GPU gives %llu bytes of forward, %llu of prompt scratch and %llu of weights, the "
               "open %llu, %llu and %llu",
               (unsigned long long)fwd, (unsigned long long)lend, (unsigned long long)weights,
               (unsigned long long)built, (unsigned long long)magma_fwd_prompt_bytes(e->f),
               (unsigned long long)magma_weights_bytes(&e->w));
    return -1;
}

// The file named as the model with .dflash added (engine_drafter), "" when that name is too long.
static char dflash_beside[1024];
// --draft-ranges: the drafter's vocabulary without its listed tokens (magma_dflash_use_listed).
static int draft_ranges_opt;

// Opens open_dflash's drafter on the forward, which then feeds it its captures. 0, or -1 with the
// reason in err. A drafter found beside the model that does not fit stops the open as a given one
// does, as the read-ahead's file found there (engine_ahead_fit).
static int engine_dflash_open(engine *e, char *err, size_t err_len) {
    if (!(e->df = magma_dflash_open(e->gpu, open_dflash, &e->m, magma_fwd_output_arg(e->f), err, err_len))) {
        const size_t used = strlen(err);
        if (strcmp(open_dflash, dflash_beside) == 0 && used < err_len)
            snprintf(err + used, err_len - used, "; it sits beside the model: --no-draft leaves it out");
        return -1;
    }
    if (draft_ranges_opt) {
        magma_dflash_use_listed(e->df, 0);
        fprintf(stderr, "drafter: its vocabulary by the two ranges alone\n");
    }
    return magma_fwd_set_dflash(e->f, e->df, err, err_len);
}

// The output head's codes on the forward (open_screen), when the head can have them: their bytes go
// in the budget's fixed part. The head stays whole until magma_fwd_set_top. 0, or -1 with the reason
// in err.
static int engine_screen_open(engine *e, char *err, size_t err_len) {
    if (!open_screen || !fast_opt || whole_head_opt || !magma_headscreen_has(&e->m)) return 0;
    if (!(e->screen = magma_headscreen_new(e->gpu, &e->m, magma_fwd_output_arg(e->f), err, err_len))) return -1;
    magma_fwd_set_screen(e->f, e->screen);
    return 0;
}

// The DFlash 2 drafter generate and serve draft with: --dflash's file, else the
// file named as the model with .dflash added when it sits beside it (a link to the drafter does),
// unless --no-draft or another draft (--mtp, --draft) is asked; NULL for none, said on stdout after
// prefix. A drafter makes the fast mode the default; --exact keeps every pick plain decoding's.
static const char *engine_drafter(const magma_args *a, const char *path, const char *prefix) {
    const char *d = magma_args_text(a, MAGMA_OPT_DFLASH);
    const int other = magma_args_has(a, MAGMA_OPT_MTP) || magma_args_has(a, MAGMA_OPT_DRAFT);
    const int n = snprintf(dflash_beside, sizeof dflash_beside, "%s.dflash", path);
    if (n <= 0 || (size_t)n >= sizeof dflash_beside) dflash_beside[0] = '\0';
    if (!d && !other && !magma_args_has(a, MAGMA_OPT_NO_DRAFT) && dflash_beside[0] &&
        access(dflash_beside, F_OK) == 0)
        d = dflash_beside;
    if (!d && !other && magma_args_has(a, MAGMA_OPT_NO_DRAFT))
        printf("%sno drafter (--no-draft): a token a step\n", prefix);
    else if (!d && !other)
        printf("%sno drafter beside the model (%s): a token a step\n", prefix, dflash_beside);
    if (d && !magma_args_has(a, MAGMA_OPT_EXACT)) fast_opt = 1;
    return d;
}

// The drafter's proposals for the tokens after anchor, the target's pick at pos, before[0..pos) the
// tokens before it: one draft in a batch of its own (magma_dflash_draft, which first commits the
// rows the last step kept) over magma_dflash_vocab's vocabulary, at most n of its MAGMA_DF_BLOCK - 1
// tokens written to out. How many, or -1 with the reason printed.
// A cost's moving mean in ms: the plain mean of its first DF_COST_SPAN samples, then each new one
// weighing 1 / DF_COST_SPAN, so it follows the context's growth.
#define DF_COST_SPAN 16

static void cost_add(double *mean, uint32_t *seen, double ms) {
    (*seen)++;
    *mean += (ms - *mean) / (*seen < DF_COST_SPAN ? *seen : DF_COST_SPAN);
}

// Runs the work left on the target's logits (e->deferred), if any: 0, or -1 when it failed, its
// reason printed by the work.
static int engine_deferred(engine *e) { return e->deferred && e->deferred(e->deferred_ctx) != 0 ? -1 : 0; }

// Drafts the tokens after anchor at pos into out, at most n of them, and when est is not NULL the
// chance the target takes each prefix of them (magma_dflash_propose). How many, or -1 with the
// reason printed.
static int engine_dflash(engine *e, const uint32_t *before, uint32_t anchor, uint32_t pos, uint32_t n, uint32_t *out,
                         float *est) {
    char err[512], end_err[512];
    const double t0 = now();
    const uint32_t s = magma_dflash_vocab(e->df, before, pos, anchor);
    magma_batch *b = magma_batch_begin(e->gpu);
    if (!b) {
        fprintf(stderr, "out of memory\n");
        return -1;
    }
    int rc = magma_dflash_draft(e->df, b, anchor, pos, magma_dflash_subset(e->df, s), err, sizeof err);
    // The deferred work runs while the GPU drafts: the host waits for the draft otherwise.
    if (!rc && e->deferred) rc = magma_batch_commit(b, err, sizeof err);
    const int rc_work = rc ? 0 : engine_deferred(e);
    const int rc_end = magma_batch_end(b, end_err, sizeof end_err);  // frees the batch even after a failure
    if (rc_work) return -1;
    if (rc || rc_end) {
        fprintf(stderr, "the draft at position %u: %s\n", pos, rc ? err : end_err);
        return -1;
    }
    const double t1 = now();
    uint32_t p[MAGMA_DF_BLOCK - 1];
    float c[MAGMA_DF_BLOCK - 1];
    const uint32_t m = magma_dflash_propose(e->df, p, est ? c : NULL), k = n < m ? n : m;
    memcpy(out, p, (size_t)k * sizeof *out);
    if (est) memcpy(est, c, (size_t)k * sizeof *est);
    e->st.drafts++;
    e->st.vocab[s < magma_dflash_subsets(e->df) ? s : 3]++;
    const double t2 = now(), t = t2 - t0;
    e->st.t += t;
    e->st.t_host += t2 - t1;
    if (e->df_warm) cost_add(&e->df_draft, &e->df_drafts_timed, 1e3 * t);  // the first after a prompt commits it
    return (int)k;
}

static int engine_open(engine *e, const char *path, uint32_t n_ctx) {
    char err[512];
    memset(e, 0, sizeof *e);
    e->row = -1;
    const double t_open = now();
    // No floor on Metal's working set: the budget stays within it (engine_budget).
    if (!thermal_allows_run("at the start")) return -1;
    // Held until engine_close: an open model computes, and an idle sleep would stop the GPU under it.
    if (magma_awake_begin("magma: a model is open", err, sizeof err) != 0)
        fprintf(stderr, "warning: %s; an idle sleep can stop the run\n", err);
    if (magma_wired_bytes(&e->wired0, err, sizeof err) != 0 || magma_memory_free_percent(&e->free_percent, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return -1;
    }
    if (magma_model_open(&e->m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return -1;
    }
    e->opened = 1;
    magma_profile prof;
    uint32_t fill_threads;
    // Where the start's time goes: the model file, the kernels' compile, the weights, the forward's
    // buffers, then the budget with the expert cache's buffers.
    const double t_model = now();
    double t_gpu = 0, t_weights = 0, t_fwd = 0;
    if (!(e->gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err))) {
        fprintf(stderr, "gpu: %s\n", err);
    } else if ((t_gpu = now(), magma_profile_use(e->gpu, profile_path, MAGMA_FILL_CHUNK, &prof, &fill_threads, err,
                                                 sizeof err)) != 0 ||
               magma_weights_map(&e->w, e->gpu, &e->m, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
    } else {
        e->mapped = 1;
        t_weights = now();
        const uint32_t kv_first = open_grow && !whole_kv_opt && n_ctx > KV_STEP && budget_opt.mode != MAGMA_BUDGET_CACHE &&
                                          !follow_wobble ? KV_STEP : 0;
        if ((e->f = magma_fwd_new(e->gpu, &e->m, &e->w, NULL, n_ctx, kv_first, kv_q8_pick(&e->m.hp, n_ctx), err,
                                  sizeof err)) &&
            (!open_step || magma_fwd_set_step(e->f, open_step, err, sizeof err) == 0) &&
            (!open_mtp || magma_fwd_set_mtp(e->f, err, sizeof err) == 0) &&
            engine_ahead_fit(e, path, err, sizeof err) == 0 &&
            (open_seqs < 2 || magma_fwd_set_seqs(e->f, open_seqs, err, sizeof err) == 0) &&
            // Before the budget, which counts the mask rows dense mode adds (magma_fwd_bytes).
            (!dense_attention || magma_fwd_set_dense(e->f, 1, err, sizeof err) == 0) &&
            engine_plan_check(e, n_ctx, prof.gpu_max_buffer_bytes, err, sizeof err) == 0 &&
            (!open_dflash || engine_dflash_open(e, err, sizeof err) == 0) &&
            engine_screen_open(e, err, sizeof err) == 0 && (t_fwd = now(), 1) &&
            engine_budget(e, path, &prof, fill_threads, err, sizeof err) == 0 &&
            magma_fwd_set_experts(e->f, e->x, err, sizeof err) == 0 &&
            (!cache_pauses || magma_fwd_stream(e->f, err, sizeof err) == 0)) {
            if (cache_pauses) fprintf(stderr, "pauses after every router\n");
            if (magma_fwd_router_rounded(e->f))
                fprintf(stderr, "warning: %llu router values rounded to BF16, the routes may differ from the file's\n",
                        (unsigned long long)magma_fwd_router_rounded(e->f));
            fprintf(stderr, magma_fwd_kv_q8(e->f) == MAGMA_KV_V4
                                ? "KV cache at 8 bits (q8_0 blocks), the values at q4_0's 16 levels, f16 for the dense "
                                  "positions only\n"
                            : magma_fwd_kv_q8(e->f) ? "KV cache at 8 bits (q8_0 blocks), f16 for the dense positions only\n"
                                                    : "KV cache at f16\n");
            magma_fwd_set_fast(e->f, fast_opt);
            fprintf(stderr, fast_opt ? "fast mode: dense products of IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 and BF16 through the "
                                       "register tile\n"
                                     : "exact mode: every pick plain decoding's\n");
            if (e->screen)
                fprintf(stderr, "output head: only the rows that can hold the best logits multiplied, told by 1-bit codes "
                                "of %.2f GB (--whole-head: every row)\n", magma_headscreen_bytes(e->screen) / 1e9);
            if (ahead_opt >= 0) magma_fwd_set_ahead(e->f, (uint32_t)ahead_opt);
            if (ahead_wide_opt >= 0) magma_fwd_set_ahead_wide(e->f, (uint32_t)ahead_wide_opt);
            if (pause_spin_set) {
                magma_fwd_set_pause_spin(e->f, pause_spin_s);
                if (!magma_fwd_streaming(e->f)) fprintf(stderr, "--pause-spin: no streaming, nothing to wait for\n");
                else if (pause_spin_s < 0) fprintf(stderr, "the service thread spins for every pause's whole wait\n");
                else fprintf(stderr, "the service thread spins from %.0f us before a pause\n", 1e6 * pause_spin_s);
            }
            if (pause_split_opt >= 0) magma_fwd_set_pause_split(e->f, (uint32_t)pause_split_opt);
            if (magma_fwd_pause_split(e->f) > 0)
                fprintf(stderr, "split pauses: a step of %u tokens or more starts each layer of EXL3 experts on those "
                                "the cache holds while its pause reads the others\n", magma_fwd_pause_split(e->f));
            else if (pause_split_opt == 0) fprintf(stderr, "split pauses off\n");
            if (magma_fwd_streaming(e->f) && !magma_cache_holds_all(magma_experts_cache(e->x))) {
                const uint32_t n = magma_fwd_ahead(e->f);
                if (n == 0) fprintf(stderr, "read-ahead off\n");
                else
                    fprintf(stderr, "read-ahead: at most %u of each next layer's guessed experts the cache lacks, "
                                    "most likely first%s%s\n", n, *e->ahead_fit ? ", guessed with the matrices of " : "",
                            e->ahead_fit);
                const uint32_t w = magma_fwd_ahead_wide(e->f);
                if (w == 0) fprintf(stderr, "read-ahead on steps of more tokens off\n");
                else
                    fprintf(stderr, "read-ahead on steps of more tokens: at most %u of the union of their guesses the "
                                    "cache lacks, those more tokens name first\n", w);
            } else if (*e->ahead_fit) {
                fprintf(stderr, "read-ahead: none, as nothing streams, so the matrices of %s go unused\n", e->ahead_fit);
            }
            const double t_fill = now();
            if (open_fill && e->x) {
                uint64_t bytes;
                const int64_t n = magma_experts_fill(e->x, NULL, NULL, &bytes, err, sizeof err);
                if (n < 0) {
                    fprintf(stderr, "%s\n", err);
                    engine_close(e);
                    return -1;
                }
                if (n > 0)
                    fprintf(stderr, "expert cache: %lld experts read as whole layers, %.2f GB in %.2f s\n",
                            (long long)n, bytes / 1e9, now() - t_fill);
            }
            // The open's buffers are wired here, in the open's time, and not at the first batch's
            // start, which would charge their residency to the first prompt or step.
            const double t_res = now();
            magma_gpu_settle(e->gpu);
            print_held(e, " after the open");
            fprintf(stderr, "\n");
            fprintf(stderr, "open: %.2f s (model file %.2f, kernels %.2f, weights %.2f, forward %.2f, budget and expert "
                            "cache %.2f, its fill %.2f, residency %.2f)\n",
                    now() - t_open, t_model - t_open, t_gpu - t_model, t_weights - t_gpu, t_fwd - t_weights,
                    t_fill - t_fwd, t_res - t_fill, now() - t_res);
            return 0;
        }
        fprintf(stderr, "%s\n", err);
    }
    engine_close(e);
    return -1;
}

// Adds a step of n tokens begun at t0 with the store's counts x0 to e->steps.
static void steps_count(engine *e, uint32_t n, double t0, const magma_experts_stats *x0) {
    const magma_experts_stats x1 = magma_experts_load_stats(e->x);
    const double t = now() - t0;
    e->steps.n[n]++;
    e->steps.t[n] += t;
    if (t > e->steps.slowest[n]) e->steps.slowest[n] = t;
    e->steps.read[n] += x1.experts - x0->experts;
    e->steps.waits[n] += x1.waits - x0->waits;
}

// Drops the queue's batches after a failure or at the close: a queued forward gets
// no token and runs on whatever io holds, so the forward must then be reset (magma_fwd_queue_abort).
static void engine_queue_drop(engine *e) {
    char err[512];
    if (e->queue_b) {
        magma_fwd_queue_abort(e->f);
        magma_batch_end(e->queue_b, err, sizeof err);
        e->queue_b = NULL;
    }
    if (e->held) {
        magma_batch_end(e->held, err, sizeof err);
        e->held = NULL;
    }
}

// Ends the last queued step's batch, whose head was already read, before any other GPU work: 0, or
// -1 with the reason printed, also when a queued forward still awaits its token (engine_step_queued).
static int engine_settle(engine *e) {
    if (e->queue_b) {
        fprintf(stderr, "the queued forward at position %u awaits its token\n", magma_fwd_position(e->f) - 1);
        return -1;
    }
    if (!e->held) return 0;
    char err[512];
    const int rc = magma_batch_end(e->held, err, sizeof err);
    e->held = NULL;
    if (rc || magma_fwd_stream_status(e->f, err, sizeof err)) {
        fprintf(stderr, "position %u: %s\n", magma_fwd_position(e->f) - 1, err);
        return -1;
    }
    return 0;
}

// Turns the queue on for plain decoding, one token a step: not with --no-queue, a
// draft of any kind or the sparse attention check, which reads each step's batch as it ends; off
// again when the forward cannot queue (magma_fwd_can_queue: a profile, router inputs). 0, or -1
// with the reason printed.
static int engine_queue_on(engine *e, int drafting) {
    char err[512];
    if (no_queue_opt || drafting || e->mtp || e->df || qsa_check) return 0;
    if (magma_fwd_set_queue(e->f, 1, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return -1;
    }
    e->queue = magma_fwd_can_queue(e->f);
    return e->queue ? 0 : magma_fwd_set_queue(e->f, 0, NULL, 0);
}

// Whether engine_follow would move the cache at the next step: the step then starts with no GPU
// work in flight, so nothing is queued before it.
static int follow_due(const engine *e) { return e->follow && (follow_wobble || now() >= e->follow_read_at); }

// One token's step with the queue: token at pos goes to the forward queued for it,
// or with none to one encoded now; the last step's batch ends, the deferred work runs and the head
// is committed; then, while the GPU runs the forward, the next position's is queued when at least
// left >= 2 tokens remain and no cache move (engine_follow, engine_room) is due. Returns once the
// head has written the logits and the pick (magma_fwd_queue_wait), its batch held for the next step
// or engine_settle. The picks and logits are engine_step's, bit for bit (magma queuecheck). 0, or -1
// with the reason printed, the queue's batches then dropped and the forward to be reset.
static int engine_step_queued(engine *e, uint32_t token, uint32_t pos, uint32_t left) {
    char err[512] = "";
    const double t0 = now();
    const magma_experts_stats x0 = magma_experts_load_stats(e->x);
    magma_batch *b = e->queue_b, *next = NULL;
    e->queue_b = NULL;
    int rc = 0;
    if (b) {
        if (magma_fwd_position(e->f) != pos + 1) {
            snprintf(err, sizeof err, "the queued forward is at position %u", magma_fwd_position(e->f) - 1);
            magma_fwd_queue_abort(e->f);
            rc = -1;
        } else {
            rc = magma_fwd_queue_feed(e->f, token, err, sizeof err);
        }
    }
    if (e->held) {  // the last step's head was read: its batch ends at once
        char end_err[512];
        const int rc_end = magma_batch_end(e->held, end_err, sizeof end_err);
        e->held = NULL;
        if (!rc && rc_end) {
            snprintf(err, sizeof err, "%s", end_err);
            rc = -1;
        }
        if (!rc) rc = magma_fwd_stream_status(e->f, err, sizeof err);
    }
    if (!rc && !b) {
        // Nothing in flight: no batch held or queued.
        if (engine_room(e, (uint64_t)pos + 1, 0) != 0 || engine_follow(e, 1) != 0) return -1;
        b = magma_batch_begin(e->gpu);
        if (!b) {
            fprintf(stderr, "out of memory\n");
            return -1;
        }
        rc = magma_fwd_token(e->f, b, token, pos, 0, err, sizeof err);
    }
    // The deferred work reads the last logits: the head, which overwrites them, is committed after.
    const int rc_work = rc ? 0 : engine_deferred(e);
    if (!rc && !rc_work) rc = b ? magma_batch_commit(b, err, sizeof err) : -1;
    if (!rc && !rc_work && left >= 2 && !follow_due(e) && !room_due(e, (uint64_t)pos + 2) && magma_fwd_can_queue(e->f)) {
        next = magma_batch_begin(e->gpu);
        if (!next) {
            snprintf(err, sizeof err, "out of memory");
            rc = -1;
        } else {
            rc = magma_fwd_queue(e->f, next, pos + 1, err, sizeof err);
        }
    }
    if (!rc && !rc_work) rc = magma_fwd_queue_wait(e->f, b, err, sizeof err);
    if (rc || rc_work) {
        if (next && magma_fwd_queue_pending(e->f)) magma_fwd_queue_abort(e->f);
        char end_err[512];
        if (b) magma_batch_end(b, end_err, sizeof end_err);
        if (next) magma_batch_end(next, end_err, sizeof end_err);
        if (rc) fprintf(stderr, "position %u: %s\n", pos, err);
        return -1;
    }
    e->held = b;
    e->queue_b = next;
    magma_fwd_head_settle(e->f, 1);  // the queued forward's head is not committed yet
    wired_sample(e);
    steps_count(e, 1, t0, &x0);
    return 0;
}

// Runs the whole forward of token at pos in one batch, with the next-layer predictor when
// predict; the logits are then magma_fwd_logits's.
static int engine_step(engine *e, uint32_t token, uint32_t pos, int predict) {
    char err[512], end_err[512];
    if (engine_settle(e) != 0) return -1;
    const double t0 = now();
    if (engine_room(e, (uint64_t)pos + 1, 0) != 0 || engine_follow(e, 1) != 0) return -1;
    const magma_experts_stats x0 = magma_experts_load_stats(e->x);
    magma_batch *b = magma_batch_begin(e->gpu);
    if (!b) {
        fprintf(stderr, "out of memory\n");
        return -1;
    }
    const int rc = magma_fwd_token(e->f, b, token, pos, predict, err, sizeof err);
    // The deferred work runs while the GPU runs the layers: the head, which overwrites the logits it
    // reads, is committed only by the batch's end (magma_fwd_token).
    const int rc_work = rc ? 0 : engine_deferred(e);
    const int rc_end = magma_batch_end(b, end_err, sizeof end_err);  // frees the batch even after a failure
    if (rc_work) return -1;
    if (rc || rc_end || magma_fwd_stream_status(e->f, err, sizeof err)) {
        fprintf(stderr, "position %u: %s\n", pos, rc || !rc_end ? err : end_err);
        return -1;
    }
    magma_fwd_head_settle(e->f, 1);
    if (qsa_check && magma_qsa_check_step(qsa_check, e->f, pos, err, sizeof err) != 0) {
        fprintf(stderr, "sparse attention check: %s\n", err);
        return -1;
    }
    wired_sample(e);
    steps_count(e, 1, t0, &x0);
    return 0;
}

// Runs a speculative step of the n tokens at pos onward in one batch (magma_fwd_steps).
static int engine_steps(engine *e, const uint32_t *tokens, uint32_t n, uint32_t pos) {
    char err[512], end_err[512];
    if (engine_settle(e) != 0) return -1;
    if (engine_deferred(e) != 0) return -1;  // the step overwrites the logits it reads
    const double t0 = now();
    if (engine_room(e, (uint64_t)pos + n, 0) != 0 || engine_follow(e, 1) != 0) return -1;
    const magma_experts_stats x0 = magma_experts_load_stats(e->x);
    magma_batch *b = magma_batch_begin(e->gpu);
    if (!b) {
        fprintf(stderr, "out of memory\n");
        return -1;
    }
    const int rc = magma_fwd_steps(e->f, b, tokens, n, pos, err, sizeof err);
    const int rc_end = magma_batch_end(b, end_err, sizeof end_err);  // frees the batch even after a failure
    if (rc || rc_end || magma_fwd_stream_status(e->f, err, sizeof err)) {
        fprintf(stderr, "a step of %u tokens at position %u: %s\n", n, pos, rc || !rc_end ? err : end_err);
        return -1;
    }
    magma_fwd_head_settle(e->f, n);
    wired_sample(e);
    steps_count(e, n, t0, &x0);
    return 0;
}

// Runs one token of each of n sequences in one batch (magma_fwd_seqs_step): token
// t, tokens[t], is sequence seqs[t]'s, its logits then magma_fwd_step_logits(t)'s.
static int engine_seqs_step(engine *e, const uint32_t *seqs, const uint32_t *tokens, uint32_t n) {
    char err[512], end_err[512];
    if (engine_settle(e) != 0) return -1;
    if (engine_deferred(e) != 0) return -1;  // the step overwrites the logits it reads
    if (engine_follow(e, 1) != 0) return -1;
    magma_batch *b = magma_batch_begin(e->gpu);
    if (!b) {
        fprintf(stderr, "out of memory\n");
        return -1;
    }
    const int rc = magma_fwd_seqs_step(e->f, b, seqs, tokens, n, err, sizeof err);
    const int rc_end = magma_batch_end(b, end_err, sizeof end_err);  // frees the batch even after a failure
    if (rc || rc_end || magma_fwd_stream_status(e->f, err, sizeof err)) {
        fprintf(stderr, "a step of %u sequences: %s\n", n, rc || !rc_end ? err : end_err);
        return -1;
    }
    wired_sample(e);
    return 0;
}

// Selects sequence s (magma_fwd_select): 0, or -1 with the reason printed.
static int engine_select(engine *e, uint32_t s) {
    char err[512];
    if (magma_fwd_select(e->f, s, err, sizeof err) == 0) return 0;
    fprintf(stderr, "%s\n", err);
    return -1;
}

// Keeps the first k tokens of the last step (magma_fwd_step_keep), its time counted in e->steps.
static int engine_keep(engine *e, uint32_t k, char *err, size_t err_len) {
    const double t0 = now();
    const int rc = magma_fwd_step_keep(e->f, k, err, err_len);
    e->steps.keeps++;
    e->steps.t_keep += now() - t0;
    return rc;
}

// Runs the MTP draft of the token after `token`, the pick at the forward's position, in a batch of
// its own (magma_fwd_mtp_next). Its pick into *pick, its top probability into *conf when the floor
// asks for it (1 otherwise), its wall time with that softmax added to the driver's.
static int engine_mtp(engine *e, uint32_t token, uint32_t *pick, double *conf) {
    char err[512], end_err[512];
    const double t0 = now();
    const uint32_t pos = magma_fwd_position(e->f);
    magma_batch *b = magma_batch_begin(e->gpu);
    if (!b) {
        fprintf(stderr, "out of memory\n");
        return -1;
    }
    const int rc = magma_fwd_mtp_next(e->f, b, token, err, sizeof err);
    const int rc_end = magma_batch_end(b, end_err, sizeof end_err);  // frees the batch even after a failure
    if (rc || rc_end) {
        fprintf(stderr, "the MTP draft at position %u: %s\n", pos, rc || !rc_end ? err : end_err);
        return -1;
    }
    *pick = magma_fwd_mtp_best(e->f);
    *conf = e->mtp_floor > 0 || e->mtp_sweep ? magma_fwd_mtp_confidence(e->f) : 1;
    if (e->mtp_trace) magma_fwd_write_route(e->f, pos, e->m.hp.n_layer, e->mtp_trace);
    if (e->mtp_sweep) fprintf(e->mtp_sweep, "%u %u %u %.6f\n", pos, token, *pick, *conf);
    e->st.drafts++;
    e->st.t += now() - t0;
    return 0;
}

// The logits of the next pick, after a prompt or engine_advance: plain decoding's, wherever the
// driver left them.
static const float *engine_logits(const engine *e) {
    return e->row < 0 ? magma_fwd_logits(e->f) : magma_fwd_step_logits(e->f, (uint32_t)e->row);
}

static uint32_t engine_best(const engine *e) {
    return e->row < 0 ? magma_fwd_best(e->f) : magma_fwd_step_best(e->f, (uint32_t)e->row);
}

// Feeds token, picked from engine_logits, at pos, with left tokens still to pick after it; the
// next pick's logits are then engine_logits's. Without the MTP driver, a plain forward. With it
// on, when the last step's draft is token, that step already holds token's logits
// and no forward runs; otherwise the MTP layer drafts the token after it, and a draft at or over
// the floor with two or more tokens left goes with token in a 2-token step (magma_fwd_steps), its
// check left to the next call or engine_finish, else token goes alone. Any sampler thus gets plain
// decoding's logits at every position. With mtp_sweep every token goes alone after its draft, so
// the drafts written are those of every position. before[0..pos) are the tokens before token, of
// which the DFlash driver reads the last to pick its draft's vocabulary (engine_dflash). 0, or -1
// with the reason printed.
static int engine_advance_dflash(engine *e, const uint32_t *before, uint32_t token, uint32_t pos, uint32_t left);
static int engine_advance(engine *e, const uint32_t *before, uint32_t token, uint32_t pos, uint32_t left) {
    if (e->df) return engine_advance_dflash(e, before, token, pos, left);
    if (!e->mtp) return e->queue ? engine_step_queued(e, token, pos, left) : engine_step(e, token, pos, 0);
    char err[512];
    if (e->pending) {
        const uint32_t keep = token == e->draft ? 2 : 1;
        e->pending = 0;
        if (engine_keep(e, keep, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            return -1;
        }
        if (keep == 2) {
            e->st.accepted++;
            e->row = 1;
            return 0;
        }
    }
    uint32_t pick;
    double conf;
    if (engine_mtp(e, token, &pick, &conf) != 0) return -1;
    if (left >= 2 && conf >= e->mtp_floor && !e->mtp_sweep) {
        const uint32_t tok[2] = {token, pick};
        if (engine_steps(e, tok, 2, pos) != 0) return -1;
        e->st.checked++;
        e->pending = 1;
        e->draft = pick;
        e->row = 0;
        return 0;
    }
    if (left >= 2 && !e->mtp_sweep) e->st.floor++;
    if (engine_step(e, token, pos, 0) != 0) return -1;
    e->st.plain++;
    e->row = -1;
    return 0;
}

// engine_advance with the DFlash driver. While the last verify step is pending,
// token, picked from its row e->row, is checked against the step's next drafted token: equal, that
// row is token's and no forward runs. Otherwise the step keeps its rows through the one token was
// picked from (magma_fwd_step_keep), and the drafter proposes the tokens after token, at most left - 1
// of them, the first of which are checked with token in one step, as many as df_cap allows or
// df_rows_chosen picks (none: token goes alone, the draft unused); with one token left, or while the
// drafted cycles yield less than tokens alone (df_observe), token goes alone. Any sampler thus
// gets plain decoding's logits at every position. With df_sweep every token goes alone after its
// draft, whose candidates (magma_dflash_candidates) are written after the position and the token
// as uint32_t, so a tree's yield can be priced on the whole text.
// The counts of rows the exploration checks by turn, so each count between them has costs timed
// on both sides: the first cycles take them in order, then every DF_EXPLORE_EVERY-th cycle the next.
static const uint32_t DF_EXPLORE[] = {MAGMA_DF_BLOCK, 2, 1};
#define DF_EXPLORE_EVERY 32

// What df_cost_of answers from: at 1 row the moving mean (a forward of its own, engine_step); from 2 rows
// up the line through the moving means of the counts timed, each weighing its steps up to
// DF_COST_SPAN, so a count timed once, perhaps in a step that read many experts, moves it little
// (from 2 to 8 rows the step's cost is linear: 42.09, 54.38, 65.85, 77.56 ms, 5.77t).
typedef struct {
    double one;  // -1: 1 row not timed
    double at0, slope;
    int line;  // 0: fewer than two counts from 2 up timed
} df_costs;

static df_costs df_costs_now(const engine *e) {
    df_costs c = {.one = e->df_seen[1] ? e->df_cost[1] : -1};
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    uint32_t counts = 0;
    for (uint32_t j = 2; j <= MAGMA_DF_BLOCK; j++) {
        if (!e->df_seen[j]) continue;
        const double w = e->df_seen[j] < DF_COST_SPAN ? e->df_seen[j] : DF_COST_SPAN;
        sw += w;
        sx += w * j;
        sy += w * e->df_cost[j];
        sxx += w * j * j;
        sxy += w * j * e->df_cost[j];
        counts++;
    }
    if (counts < 2) return c;
    c.line = 1;
    c.slope = (sw * sxy - sx * sy) / (sw * sxx - sx * sx);
    c.at0 = (sy - c.slope * sx) / sw;
    return c;
}

// A step's ms at k rows, -1 when c cannot say.
static double df_cost_of(const df_costs *c, uint32_t k) {
    if (k == 1) return c->one;
    return c->line ? c->at0 + c->slope * k : -1;
}

// The rows of a cycle whose draft proposed m tokens, est[i] the chance the target takes the first
// i + 1 (engine_dflash): the count from 1 (no proposal checked) to m + 1 with the most expected
// tokens a ms, the draft's ms included, fewer on a tie; in the exploration's turns its count
// instead; m + 1 while no count's cost can be had.
static uint32_t df_rows_chosen(engine *e, uint32_t m, const float *est) {
    const uint32_t c = e->df_cycles++, turns = sizeof DF_EXPLORE / sizeof DF_EXPLORE[0];
    const uint32_t turn = c < turns ? c : c % DF_EXPLORE_EVERY == 0 ? (c / DF_EXPLORE_EVERY) % turns : turns;
    if (turn < turns && DF_EXPLORE[turn] <= m + 1) return DF_EXPLORE[turn];
    const df_costs costs = df_costs_now(e);
    uint32_t best = m + 1;
    double best_rate = -1, expect = 1;
    for (uint32_t k = 1; k <= m + 1; k++) {
        if (k > 1) expect += est[k - 2];
        const double cost = df_cost_of(&costs, k);
        if (cost < 0) continue;
        const double rate = expect / (cost + e->df_draft);
        if (rate > best_rate) {
            best_rate = rate;
            best = k;
        }
    }
    return best;
}

// Priced offline on sweeps of recorded drafts (the ratio of the means over a span of 64 and a warm-up
// of 16, a skip of at most 4, the refit every 4 cycles, 36 perturbed replays): a longer skip (16)
// or the cycle's own verdict wins on the plain mode's prose by 1 to 3.6% but
// loses on code by 1.2 to 3.5%, the skip of 16 also on the fast mode's prose by 2%. The ratio of the means
// rather than the mean of each cycle's ratio: cycles checking 1 or 2 rows, short and below a token
// alone's yield, would weigh like a long one and skip the draft where code's acceptance is marginal.
#define DF_YIELD_SPAN 64
#define DF_YIELD_WARM 16
#define DF_ALONE_MOST 4

// The open cycle's verdict, once the target's pick at its row r is token. For the acceptance model:
// its proposals through r, the first r taken and the one at r by whether it is token (checked, it
// is not; past the checked rows, the target's pick there still says whether it would have been).
// For the draft's skip: its r + 1 tokens a ms into df_yield, and the tokens that go alone next.
static void df_observe(engine *e, uint32_t r, uint32_t token) {
    if (!e->df_open) return;
    e->df_open = 0;
    const double t0 = now();
    if (magma_dflash_observe(e->df, r + 1 < e->df_m ? r + 1 : e->df_m, r + (r < e->df_m && token == e->df_tok[r + 1]))) {
        e->df_refits++;
        e->df_refit_s += now() - t0;
    }
    const df_costs costs = df_costs_now(e);
    const double cost = df_cost_of(&costs, e->df_k), alone = df_cost_of(&costs, 1);
    if (e->df_cap || cost < 0 || alone < 0) return;
    e->df_yields++;
    const double w = e->df_yields < DF_YIELD_SPAN ? e->df_yields : DF_YIELD_SPAN;
    e->df_yield_tok += (r + 1 - e->df_yield_tok) / w;
    e->df_yield_ms += (cost + e->df_draft - e->df_yield_ms) / w;
    if (e->df_yields >= DF_YIELD_WARM && e->df_yield_tok * alone < e->df_yield_ms) {
        e->df_alone = 1u << e->df_shift;
        if (e->df_alone < DF_ALONE_MOST) e->df_shift++;
    } else {
        e->df_shift = 0;
    }
}

// Where the text's last DF_COPY_MATCH tokens stood before, a step checks what followed them there and
// the draft is left out: text that repeats its context (a file rewritten, a command run again) goes on
// for 7.0 to 7.5 tokens of 8 after 32 equal ones, more a ms than a draft and its step on most text, but
// for 5.7 after 16 to 31, less. The place is the latest that shares DF_COPY_NEAR tokens: when that one
// shares fewer than DF_COPY_MATCH the text has gone on in two ways, and a copy from an older one gives
// about 4 tokens.
#define DF_COPY_NEAR 16
#define DF_COPY_MATCH 32

static int engine_advance_dflash(engine *e, const uint32_t *before, uint32_t token, uint32_t pos, uint32_t left) {
    char err[512];
    if (e->df_sweep) {
        if (left > 1) {
            if (magma_dflash_text(e->df, before, pos, token, err, sizeof err) != 0) {
                fprintf(stderr, "%s\n", err);
                return -1;
            }
            if (engine_dflash(e, before, token, pos, left - 1, e->df_tok + 1, NULL) < 0) return -1;
            magma_df_candidates c;
            magma_dflash_candidates(e->df, &c);
            const uint32_t head[2] = {pos, token};
            if (fwrite(head, sizeof head, 1, e->df_sweep) != 1 || fwrite(&c, sizeof c, 1, e->df_sweep) != 1) {
                fprintf(stderr, "the draft sweep at position %u: %s\n", pos, strerror(errno));
                return -1;
            }
        }
        if (engine_step(e, token, pos, 0) != 0) return -1;
        e->st.plain++;
        e->row = -1;
        return 0;
    }
    if (e->pending) {
        const uint32_t r = (uint32_t)e->row;
        if (r + 1 < e->df_rows) {
            const uint32_t *top = magma_dflash_top(e->df, r);
            if (token == e->df_tok[r + 1]) {
                if (e->df_copied) e->st.copied++;
                else e->st.turned += token != top[0];
                e->st.accepted++;
                e->row = (int)r + 1;
                return 0;
            }
            uint32_t k = 0;
            while (k < MAGMA_DF_TOP && top[k] != token) k++;
            if (!e->df_copied) e->st.rank[k]++;
        }
        df_observe(e, r, token);
        e->pending = 0;
        if (engine_keep(e, r + 1, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            return -1;
        }
    }
    df_observe(e, 0, token);  // a cycle that checked none: the target's pick at its anchor
    e->df_copied = 0;
    if (left > 1 && magma_dflash_text(e->df, before, pos, token, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return -1;
    }
    if (left > 1 && e->df_warm && !e->df_cap) {
        const uint32_t n = left - 1 < MAGMA_DF_BLOCK - 1 ? left - 1 : MAGMA_DF_BLOCK - 1;
        if (magma_dflash_copy(e->df, DF_COPY_NEAR, DF_COPY_MATCH, n, e->df_tok + 1) == n) {
            const double t0 = now();
            e->df_tok[0] = token;
            e->df_rows = n + 1;
            if (engine_steps(e, e->df_tok, n + 1, pos) != 0) return -1;
            cost_add(&e->df_cost[n + 1], &e->df_seen[n + 1], 1e3 * (now() - t0));
            e->st.copies++;
            e->st.checked += n;
            e->df_copied = 1;
            e->pending = 1;
            e->row = 0;
            return 0;
        }
    }
    if (e->df_alone) {  // the draft skipped while it loses (df_observe)
        e->df_alone--;
        e->df_skipped++;
        const double t0 = now();
        if (engine_step(e, token, pos, 0) != 0) return -1;
        cost_add(&e->df_cost[1], &e->df_seen[1], 1e3 * (now() - t0));
        e->st.plain++;
        e->row = -1;
        return 0;
    }
    const uint32_t most = e->df_cap ? e->df_cap - 1 : MAGMA_DF_BLOCK - 1;
    float est[MAGMA_DF_BLOCK - 1];
    const int m = left > 1 ? engine_dflash(e, before, token, pos, left - 1 < most ? left - 1 : most, e->df_tok + 1,
                                           e->df_cap ? NULL : est)
                           : 0;
    if (m < 0) return -1;
    // The first cycle after a prompt reads many experts (125 at 8 rows against 29 later, 5.77u): its
    // costs are not a cycle's, so it checks every proposal and is not timed.
    const int warm = e->df_warm;
    e->df_warm = 1;
    const uint32_t rows = m == 0 ? 1 : e->df_cap || !warm ? (uint32_t)m + 1 : df_rows_chosen(e, (uint32_t)m, est);
    if (m > 0) {
        e->st.rows[rows]++;
        e->df_open = 1;
        e->df_m = (uint32_t)m;
        e->df_k = rows;
    }
    const double t0 = now();
    if (rows > 1) {
        e->df_tok[0] = token;
        e->df_rows = rows;
        if (engine_steps(e, e->df_tok, rows, pos) != 0) return -1;
        if (warm) cost_add(&e->df_cost[rows], &e->df_seen[rows], 1e3 * (now() - t0));
        e->st.checked += rows - 1;
        e->pending = 1;
        e->row = 0;
        return 0;
    }
    if (engine_step(e, token, pos, 0) != 0) return -1;
    if (warm) cost_add(&e->df_cost[1], &e->df_seen[1], 1e3 * (now() - t0));
    // A drafted cycle checking none is still one step (drafts plus plain, mtp_stats).
    if (m == 0) e->st.plain++;
    e->row = -1;
    return 0;
}

// Ends a generation with a draft driver: keeps the rows of a pending step through the one the last
// pick came from (the MTP driver's first, its draft never checked), and with MTP writes the draft's
// cells a kept step left (magma_fwd_mtp_sync), so the forward holds every fed token and a checkpoint
// saved next has them all. *st, when not NULL, gets the counts since the last call, which then
// restart. 0, or -1 with the reason printed.
static int engine_finish(engine *e, mtp_stats *st) {
    char err[512];
    int rc = 0, rc_queue = 0;
    // A forward still queued gets no token: the sequence is then broken and must be reset.
    if (e->queue_b) {
        fprintf(stderr, "ending a generation whose next forward was queued: the sequence needs a reset\n");
        engine_queue_drop(e);
        rc_queue = -1;
    }
    if (engine_settle(e) != 0) rc_queue = -1;
    e->df_open = 0;  // the generation ended before the target's pick that settles it
    if (e->pending) {
        e->pending = 0;
        rc = engine_keep(e, (uint32_t)e->row + 1, err, sizeof err);
    }
    if (!rc && e->mtp) rc = magma_fwd_mtp_sync(e->f, err, sizeof err);
    if (rc) fprintf(stderr, "ending the draft's generation: %s\n", err);
    if (st) *st = e->st;
    e->st = (mtp_stats){0};
    return rc || rc_queue ? -1 : 0;
}

// Feeds the n tokens at positions pos onward in batches (magma_fwd_prompt), or with token_prefill
// one engine_step each; the last token's logits are then magma_fwd_logits's and engine_logits's.
// 0, 1 when the forward's stop check ended the batches early (the one-token feed never checks), or -1.
static int engine_prompt(engine *e, const uint32_t *tokens, uint32_t n, uint32_t pos) {
    if (engine_settle(e) != 0) return -1;
    if (e->pending) {
        fprintf(stderr, "a prompt at position %u after a step whose draft is not checked (engine_finish)\n", pos);
        return -1;
    }
    e->row = -1;
    e->df_warm = 0;
    e->df_open = 0;  // the last cycle's verdict, if any, never came
    e->df_alone = 0;  // a prompt's first cycle drafts (df_warm)
    if (token_prefill) {
        for (uint32_t i = 0; i < n; i++)
            if (engine_step(e, tokens[i], pos + i, 0) != 0) return -1;
        return 0;
    }
    char err[512];
    // Once for the whole prompt: its batches lend the cache's slots, and a cache that lends does
    // not change (magma_experts_resize).
    if (engine_room(e, (uint64_t)pos + n, 0) != 0 || engine_follow(e, 0) != 0) return -1;
    const int rc = magma_fwd_prompt(e->f, tokens, n, pos, err, sizeof err);
    if (rc < 0) {
        fprintf(stderr, "a prompt of %u tokens at position %u: %s\n", n, pos, err);
        return -1;
    }
    if (rc == 0) magma_fwd_head_settle(e->f, 1);
    wired_sample(e);
    return rc;  // 1: stopped by the forward's check (magma_fwd_set_stop)
}

// The token llama.cpp puts first in each perplexity chunk when the vocabulary asks for one:
// *bos, or -1. A missing flag is refused: llama.cpp's default depends on the tokenizer.
static int bos_token(const magma_gguf *g, int64_t *bos, char *err, size_t err_len) {
    *bos = -1;
    const magma_kv *kv = magma_gguf_find(g, "tokenizer.ggml.add_bos_token");
    if (!kv || kv->type != MAGMA_V_BOOL) {
        magma_errf(err, err_len, "tokenizer.ggml.add_bos_token is %s", kv ? "not a bool" : "missing");
        return -1;
    }
    if (!kv->num.u) return 0;
    uint64_t id;
    if (magma_gguf_uint(g, "tokenizer.ggml.bos_token_id", &id, err, err_len) != 0) return -1;
    *bos = (int64_t)id;
    return 0;
}

// Scores the GPU forward against a llama-perplexity base file (kld.h) over its first n_chunk
// chunks, all when 0: per chunk a new sequence, its positions below n_ctx / 2 fed as a prompt
// (engine_prompt), then from there one token at a time, each next-token distribution against the
// base's record. With reference, the CPU reference instead, one token at a time
// from the first position and a new reference per chunk. Prints llama-perplexity's chunk lines and
// summary.
static int cmd_kl(const char *path, const char *base_path, uint32_t max_chunks, int reference) {
    char err[512] = "";
    magma_kld_base base;
    if (magma_kld_base_open(&base, base_path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    const uint32_t n_ctx = base.n_ctx, first = magma_kld_first(n_ctx), per_chunk = n_ctx - 1 - first;
    const uint32_t n_chunk = max_chunks && max_chunks < base.n_chunk ? max_chunks : base.n_chunk;
    engine e;
    magma_model rm;
    if (reference ? magma_model_open(&rm, path, err, sizeof err) != 0 : engine_open(&e, path, n_ctx) != 0) {
        if (err[0]) fprintf(stderr, "%s\n", err);
        magma_kld_base_close(&base);
        return 1;
    }
    const magma_model *model = reference ? &rm : &e.m;
    const uint32_t n_vocab = model->hp.n_vocab;
    magma_ref *ref = NULL;
    float *ref_logits = reference ? malloc((size_t)n_vocab * sizeof *ref_logits) : NULL;
    const size_t n = (size_t)n_chunk * per_chunk;
    uint16_t *record = malloc(base.record_len * sizeof *record);
    float *kld_values = malloc(n * sizeof *kld_values), *p_diff_values = malloc(n * sizeof *p_diff_values);
    uint32_t *prompt = malloc((first ? first : 1) * sizeof *prompt);
    int64_t bos = -1;
    int ok = record && kld_values && p_diff_values && prompt && (!reference || ref_logits);
    if (!ok) {
        fprintf(stderr, "out of memory\n");
    } else if (base.n_vocab != n_vocab) {
        fprintf(stderr, "%s: a vocabulary of %u tokens, the model's has %u\n", base_path, base.n_vocab, n_vocab);
        ok = 0;
    } else if (bos_token(&model->gguf, &bos, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    } else if ((check_qsa || dense_attention) && model->hp.arch != MAGMA_ARCH_QWEN4EXP) {
        fprintf(stderr, "--check-qsa and --dense-attention need a qwen4exp model\n");
        ok = 0;
    } else if (check_qsa && !(qsa_check = magma_qsa_check_new(model, n_ctx, dense_attention, err, sizeof err))) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    // engine_open set the forward's dense mode with --dense-attention.
    if (ok && (check_qsa || dense_attention))
        printf("sparse attention %s%s\n", dense_attention ? "off, dense at every length" : "on",
               check_qsa ? ", checked token by token" : "");
    if (ok)
        printf("%u of %u chunks of %u tokens, scored from position %u, BOS %s, the positions before it %s\n",
               n_chunk, base.n_chunk, n_ctx, first, bos >= 0 ? "first" : "not added",
               reference ? "one token at a time on the CPU reference"
               : token_prefill ? "one token at a time" : "as a batched prompt");
    if (ok)
        printf("chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS  "
               "          Same top p\n");
    magma_kld k = {0};
    size_t at = 0;
    const double t0 = now();
    for (uint32_t c = 0; ok && c < n_chunk; c++) {
        const int32_t *tok = base.tokens + (size_t)c * n_ctx;
        for (uint32_t pos = 0; pos < first; pos++) prompt[pos] = pos == 0 && bos >= 0 ? (uint32_t)bos : (uint32_t)tok[pos];
        if (reference) {
            magma_ref_free(ref);
            if (!(ref = magma_ref_new(model, n_ctx, err, sizeof err))) {
                fprintf(stderr, "%s\n", err);
                ok = 0;
            }
            for (uint32_t pos = 0; ok && pos < first; pos++)
                if (magma_ref_step(ref, prompt[pos], ref_logits, err, sizeof err) != 0) {
                    fprintf(stderr, "position %u: %s\n", pos, err);
                    ok = 0;
                }
        } else {
            magma_fwd_reset(e.f);
            if (first && engine_prompt(&e, prompt, first, 0) != 0) ok = 0;
        }
        // The last position's distribution is not scored: its next token is in the next chunk.
        for (uint32_t pos = first; ok && pos + 1 < n_ctx; pos++) {
            const uint32_t t = pos == 0 && bos >= 0 ? (uint32_t)bos : (uint32_t)tok[pos];
            if (reference ? magma_ref_step(ref, t, ref_logits, err, sizeof err) != 0 : engine_step(&e, t, pos, 0) != 0) {
                if (reference) fprintf(stderr, "position %u: %s\n", pos, err);
                ok = 0;
            } else {
                if (magma_kld_base_read(&base, record, err, sizeof err) != 0) {
                    fprintf(stderr, "%s\n", err);
                    ok = 0;
                } else {
                    kld_values[at] = (float)magma_kld_add(&k, n_vocab, reference ? ref_logits : magma_fwd_logits(e.f),
                                                        record, (uint32_t)tok[pos + 1], &p_diff_values[at]);
                    at++;
                }
            }
        }
        if (ok) magma_kld_print_chunk(&k, (int)c + 1, stdout);
        fflush(stdout);
    }
    const double dt = now() - t0;
    if (ok) {
        magma_kld_print(&k, kld_values, p_diff_values, at, stdout);
        const double steps = (double)n_chunk * (n_ctx - 1);
        printf("%.0f tokens in %.1f s, %.1f ms per token\n", steps, dt, 1e3 * dt / steps);
    }
    if (qsa_check) {
        magma_qsa_check_report(qsa_check, stdout);
        magma_qsa_check_free(qsa_check);
        qsa_check = NULL;
    }
    free(prompt);
    free(record);
    free(kld_values);
    free(p_diff_values);
    if (reference) {
        magma_ref_free(ref);
        free(ref_logits);
        magma_model_close(&rm);
    } else {
        engine_close(&e);
    }
    magma_kld_base_close(&base);
    return ok ? 0 : 1;
}

// Greedy tokens after the prompt that magma prefillcheck compares one by one.
#define PREFILL_CHECK_DECODE 8
// The most its distributions may differ, mean KL: llama.cpp's own batched prompt against its
// one-token decode at 512 tokens, 0.012424.
#define PREFILL_CHECK_MAX_KL 0.0124
// The KL alone lets through a query rotated one position too far in the batch (mean 0.0050
// against 0.0016 clean), so the states are checked too, where the batch's own
// rounding has not yet compounded through the layers and the routing: from layer 0 to the one
// after the first attention layer, which covers the first output of every block kind. Relative L2
// error at most about 10 f16 roundings (2^-11 each); set after one clean run (largest 2e-3) and
// that planted defect (1e-2 from layer 4).
#define PREFILL_CHECK_MAX_STATE 5e-3
// Timed batched prompts after the check, as llama-bench's -r 5.
#define PREFILL_CHECK_SPEED_RUNS 5

// The token mixer state of every layer copied as f32, for magma prefillcheck: per layer the
// convolution window, delta rule state, keys and values (magma_fwd_mixer); qwen4exp's indexer keys,
// the last positions' it holds, and pooled keys (magma_fwd_qsa) and, on its layer, the n-gram convolution's history
// (magma_fwd_ngram); NULL where absent. The n-gram block's token history, which must match exactly.
enum { MIXER_KINDS = 7 };
typedef struct {
    float *v[MAGMA_MAX_LAYERS][MIXER_KINDS];
    uint64_t n[MAGMA_MAX_LAYERS][MIXER_KINDS];
    int32_t prev[MAGMA_PLE_MAX_NGRAM];
    uint32_t n_prev;
} mixer_copy;

static void mixer_copy_free(mixer_copy *c) {
    for (uint32_t il = 0; il < MAGMA_MAX_LAYERS; il++)
        for (int k = 0; k < MIXER_KINDS; k++) free(c->v[il][k]);
    memset(c, 0, sizeof *c);
}

// The norm of got - ref over ref's: magma_rel_err's largest difference over the RMS overstates
// states with outliers, whose largest values carry the largest rounding.
static double rel_l2(const float *got, const float *ref, uint64_t n) {
    double num = 0, den = 0;
    for (uint64_t i = 0; i < n; i++) {
        const double d = (double)got[i] - ref[i];
        num += d * d;
        den += (double)ref[i] * ref[i];
    }
    return den > 0 ? sqrt(num / den) : sqrt(num);
}

// qwen4exp: whether each attention layer kept each of the n_pool whole pools for the token at pos,
// sel [attention layer][n_pool], when that token was the last encoded and encoded sparse. 0, or -1
// when it was dense.
static int sparse_selection(const magma_fwd *f, const magma_model *m, uint32_t pos, uint32_t n_pool, uint8_t *sel) {
    uint32_t j = 0;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        if (m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        magma_fwd_qsa s;
        if (magma_fwd_qsa_state(f, il, &s) != 0 || s.pos != pos || s.n_pool < n_pool) return -1;
        uint8_t *row = sel + (size_t)j * n_pool;
        memset(row, 0, n_pool);
        for (uint32_t i = 0; i < s.n_list && s.list[i] >= 0; i++) {
            const uint32_t p = (uint32_t)s.list[i] / m->hp.idx_pool;
            if (p < n_pool) row[p] = 1;  // past the whole pools, the tail
        }
        j++;
    }
    return 0;
}

static int mixer_copy_take(mixer_copy *c, magma_fwd *f, const magma_hparams *hp, char *err, size_t err_len) {
    memset(c, 0, sizeof *c);
    magma_fwd_ngram g;
    const int ngram = magma_fwd_ngram_state(f, &g) == 0;
    if (ngram) {
        c->n_prev = g.n_prev;
        memcpy(c->prev, g.prev, g.n_prev * sizeof *g.prev);
    }
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        magma_fwd_mixer s;
        magma_fwd_qsa q;
        if (magma_fwd_mixer_state(f, il, &s, err, err_len) != 0) return -1;
        const int idx = magma_fwd_qsa_state(f, il, &q) == 0, ple = ngram && (int32_t)il == hp->ple_layer;
        const float *f32[MIXER_KINDS] = {s.conv, s.state, NULL, NULL, NULL, NULL, ple ? g.conv : NULL};
        const _Float16 *f16[MIXER_KINDS] = {NULL, NULL, s.k, s.v, idx ? q.raw : NULL, idx ? q.pooled : NULL, NULL};
        const uint64_t n[MIXER_KINDS] = {s.conv_n,
                                         s.state_n,
                                         s.kv_n,
                                         s.kv_n,
                                         idx ? (uint64_t)q.n_raw * hp->idx_head_dim : 0,
                                         idx ? (uint64_t)q.n_pool * hp->idx_head_dim : 0,
                                         ple ? g.conv_n : 0};
        for (int k = 0; k < MIXER_KINDS; k++) {
            if (!n[k]) continue;
            if (!(c->v[il][k] = malloc(n[k] * sizeof(float)))) {
                snprintf(err, err_len, "out of memory");
                return -1;
            }
            c->n[il][k] = n[k];
            // The 8-bit KV cache's keys and values: q8_0 blocks, an f16 step then 32 int8.
            const uint8_t *q8 = k == 2 ? s.kq : k == 3 ? s.vq : NULL;
            for (uint64_t i = 0; i < n[k]; i++) {
                if (q8) {
                    const uint8_t *blk = q8 + i / MAGMA_Q8_BLOCK * MAGMA_Q8_BLOCK_BYTES;
                    _Float16 step;
                    memcpy(&step, blk, sizeof step);
                    c->v[il][k][i] = (float)step * (float)(int8_t)blk[sizeof step + i % MAGMA_Q8_BLOCK];
                } else {
                    c->v[il][k][i] = f32[k] ? f32[k][i] : (float)f16[k][i];
                }
            }
        }
    }
    return 0;
}

// The prompt as one batched prompt, or as two from first tokens on when first is not 0, so a
// boundary between calls may fall inside an indexer pool and the n-gram history.
static int prefill_prompt(magma_fwd *f, const uint32_t *prompt, uint32_t n, uint32_t first, char *err, size_t err_len) {
    if (!first) return magma_fwd_prompt(f, prompt, n, 0, err, err_len);
    return magma_fwd_prompt(f, prompt, first, 0, err, err_len) ||
                   magma_fwd_prompt(f, prompt + first, n - first, first, err, err_len)
               ? -1
               : 0;
}

// Checks the batched prompt against the one-token forward on the first n tokens of a
// llama-perplexity base file's first chunk (a streaming cache stages what it lacks): the last token's distribution
// and those of PREFILL_CHECK_DECODE greedy tokens after it (KL as kl's, with the one-token run as
// the base), and each layer's mixer state, the early layers' within PREFILL_CHECK_MAX_STATE. A
// control, the prompt with its last token changed, must differ by more than the KL limit; with
// first, the batched prompt in two calls (prefill_prompt), and qwen4exp's n-gram token history
// equal. The caches' rows the batched prompts must write are poisoned first (magma_fwd_poison_caches).
// On qwen4exp past its first sparse position, the pools each attention layer keeps in one run only
// are printed, not gated: near ties flip with the summation order. Prints both prompts' speed, the
// batched one in one call.
static int cmd_prefillcheck(const char *path, const char *base_path, uint32_t n, uint32_t first) {
    char err[512];
    magma_kld_base base;
    if (magma_kld_base_open(&base, base_path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    if (n < 2 || n > base.n_ctx || first >= n) {
        fprintf(stderr, "a prompt of %u tokens, the first call %u: from 2 to the base's %u, the first call shorter\n",
                n, first, base.n_ctx);
        magma_kld_base_close(&base);
        return 1;
    }
    engine e;
    if (engine_open(&e, path, n + PREFILL_CHECK_DECODE) != 0) {
        magma_kld_base_close(&base);
        return 1;
    }
    if (dense_attention) {
        if (e.m.hp.arch != MAGMA_ARCH_QWEN4EXP) {
            fprintf(stderr, "--dense-attention needs a qwen4exp model\n");
            engine_close(&e);
            magma_kld_base_close(&base);
            return 1;
        }
        printf("sparse attention off, dense at every length\n");  // engine_open set it
    }
    enum { D = PREFILL_CHECK_DECODE };
    const uint32_t n_vocab = e.m.hp.n_vocab, n_layer = e.m.hp.n_layer;
    const size_t rec_len = magma_kld_record_len(n_vocab);
    uint32_t *prompt = malloc(n * sizeof *prompt), best[D + 1];
    uint16_t *rec = malloc((D + 1) * rec_len * sizeof *rec);
    mixer_copy a = {0}, bm = {0};
    // qwen4exp: each run's sparse selection at the first generated token (position n), which the
    // KL above reads through; selection flips between the runs show how far rounding moved it.
    uint32_t n_attn = 0;
    for (uint32_t il = 0; il < n_layer; il++) n_attn += e.m.layers[il].kind == MAGMA_LAYER_ATTENTION;
    const uint32_t sel_pool = e.m.hp.arch == MAGMA_ARCH_QWEN4EXP ? (n + 1) / e.m.hp.idx_pool : 0;
    uint8_t *sel_a = sel_pool ? malloc((size_t)n_attn * sel_pool) : NULL,
            *sel_b = sel_pool ? malloc((size_t)n_attn * sel_pool) : NULL;
    int have_a = 0, have_b = 0;
    int64_t bos = -1;
    int ok = prompt && rec && (!sel_pool || (sel_a && sel_b));
    if (!ok) fprintf(stderr, "out of memory\n");
    if (ok && base.n_vocab != n_vocab) {
        fprintf(stderr, "%s: a vocabulary of %u tokens, the model's has %u\n", base_path, base.n_vocab, n_vocab);
        ok = 0;
    }
    if (ok && bos_token(&e.m.gguf, &bos, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    for (uint32_t i = 0; ok && i < n; i++) prompt[i] = i == 0 && bos >= 0 ? (uint32_t)bos : (uint32_t)base.tokens[i];
    // The one-token run: the prompt, then D greedy tokens, each distribution kept as a base record.
    double t0 = now(), t_token = 0, t_batch = 0;
    for (uint32_t i = 0; ok && i < n; i++) ok = engine_step(&e, prompt[i], i, 0) == 0;
    if (ok) {
        t_token = now() - t0;
        magma_kld_encode(n_vocab, magma_fwd_logits(e.f), rec);
        best[0] = magma_fwd_best(e.f);
        if (mixer_copy_take(&a, e.f, &e.m.hp, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
        }
    }
    for (uint32_t d = 0; ok && d < D; d++) {
        ok = engine_step(&e, best[d], n + d, 0) == 0;
        if (ok && d == 0 && sel_pool) have_a = sparse_selection(e.f, &e.m, n, sel_pool, sel_a) == 0;
        if (ok) {
            magma_kld_encode(n_vocab, magma_fwd_logits(e.f), rec + (d + 1) * rec_len);
            best[d + 1] = magma_fwd_best(e.f);
        }
    }
    // The control first: a batched prompt that must differ, which also builds the pipelines before
    // the timed one.
    double control = 0;
    if (ok) {
        magma_fwd_reset(e.f);
        magma_fwd_poison_caches(e.f, n);
        const uint32_t kept = prompt[n - 1];
        prompt[n - 1] = (kept + 1) % n_vocab;
        if (prefill_prompt(e.f, prompt, n, first, err, sizeof err) != 0) {
            fprintf(stderr, "control prompt: %s\n", err);
            ok = 0;
        } else {
            magma_kld k = {0};
            float pd;
            control = magma_kld_add(&k, n_vocab, magma_fwd_logits(e.f), rec, best[0], &pd);
        }
        prompt[n - 1] = kept;
    }
    magma_kld k = {0};
    double kl[D + 1], kl_sum = 0;
    uint32_t same = 0;
    if (ok) {
        magma_fwd_reset(e.f);
        magma_fwd_poison_caches(e.f, n);  // the token run's rows would hide a row the prompt leaves unwritten
        t0 = now();
        if (prefill_prompt(e.f, prompt, n, first, err, sizeof err) != 0) {
            fprintf(stderr, "prompt: %s\n", err);
            ok = 0;
        }
        t_batch = now() - t0;
    }
    if (ok && mixer_copy_take(&bm, e.f, &e.m.hp, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    for (uint32_t j = 0; ok && j <= D; j++) {
        if (j > 0) ok = engine_step(&e, best[j - 1], n + j - 1, 0) == 0;
        if (!ok) break;
        if (j == 1 && sel_pool) have_b = sparse_selection(e.f, &e.m, n, sel_pool, sel_b) == 0;
        float pd;
        kl[j] = magma_kld_add(&k, n_vocab, magma_fwd_logits(e.f), rec + j * rec_len, best[j], &pd);
        kl_sum += kl[j];
        same += magma_fwd_best(e.f) == best[j];
    }
    int pass = 0, pass_sel = 1;
    if (ok) {
        if (first) printf("batched prompt in two calls: %u tokens, then %u from position %u\n", first, n - first, first);
        printf("prompt of %u tokens, then %d greedy tokens; KL of the batched prompt from the one-token run:", n, D);
        for (uint32_t j = 0; j <= D; j++) printf(" %.6f", kl[j]);
        const double mean = kl_sum / (D + 1);
        printf("\nmean %.6f (at most %.4f), same top token %u of %d\n", mean, PREFILL_CHECK_MAX_KL, same, D + 1);
        printf("control, the last prompt token changed: KL %.6f (must exceed %.4f)\n", control, PREFILL_CHECK_MAX_KL);
        static const char *const what[MIXER_KINDS] = {
            "convolution window", "delta rule state", "keys", "values", "indexer keys", "pooled keys",
            "n-gram history"};
        // The gated layers: up to the one after the first attention layer (all without one).
        uint32_t early_end = n_layer - 1;
        for (uint32_t il = 0; il < n_layer; il++)
            if (e.m.layers[il].kind == MAGMA_LAYER_ATTENTION) {
                early_end = il + 1 < n_layer ? il + 1 : il;
                break;
            }
        double early = 0;
        uint32_t early_at = 0;
        int early_kind = 0;
        for (int kind = 0; kind < MIXER_KINDS; kind++) {
            double worst = -1, worst_max = -1;
            uint32_t at = 0, layers = 0, present = 0;
            for (uint32_t il = 0; il < n_layer; il++) present += a.n[il][kind] != 0;
            if (!present) continue;  // a state this model does not have
            printf("info %s by layer:", what[kind]);
            for (uint32_t il = 0; il < n_layer; il++) {
                if (!a.n[il][kind]) continue;
                // A state of another length, which no run should leave, counts as the worst.
                const int same_len = bm.n[il][kind] == a.n[il][kind];
                const double r = same_len ? rel_l2(bm.v[il][kind], a.v[il][kind], a.n[il][kind]) : INFINITY;
                const double r_max = same_len ? magma_rel_err(bm.v[il][kind], a.v[il][kind], a.n[il][kind]) : INFINITY;
                printf(" %u:%.0e", il, r);
                layers++;
                if (r > worst) {
                    worst = r;
                    at = il;
                }
                if (r_max > worst_max) worst_max = r_max;
                if (il <= early_end && !(r <= early)) {  // NaN counts as the worst
                    early = isnan(r) ? INFINITY : r;
                    early_at = il;
                    early_kind = kind;
                }
            }
            printf("\n     of %u layers: largest relative L2 error %.2e (layer %u), largest difference over RMS "
                   "%.2e\n", layers, worst, at, worst_max);
        }
        printf("states of layers 0 to %u: largest relative L2 error %.2e (%s of layer %u, at most %.0e)\n", early_end,
               early, what[early_kind], early_at, PREFILL_CHECK_MAX_STATE);
        const int prev_same = a.n_prev == bm.n_prev && !memcmp(a.prev, bm.prev, a.n_prev * sizeof *a.prev);
        if (a.n_prev || bm.n_prev) printf("n-gram token history: %s\n", prev_same ? "equal" : "DIFFERS");
        if (have_a && have_b) {  // informative: the gate is the KL and the states above
            printf("sparse selection at position %u, pools of %u kept by one run only, by layer:", n, sel_pool);
            for (uint32_t il = 0, j = 0; il < n_layer; il++) {
                if (e.m.layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
                uint32_t diff = 0;
                for (uint32_t p = 0; p < sel_pool; p++)
                    diff += sel_a[(size_t)j * sel_pool + p] != sel_b[(size_t)j * sel_pool + p];
                printf(" %u:%u", il, diff);
                j++;
            }
            printf("\n");
        } else if (have_a != have_b) {
            printf("sparse selection at position %u: one run only encoded it sparse\n", n);
            pass_sel = 0;
        }
        printf("prompt speed: batched %.1f tok/s (%.3f s), one token at a time %.1f tok/s (%.3f s)\n", n / t_batch,
               t_batch, n / t_token, t_token);
        pass = mean <= PREFILL_CHECK_MAX_KL && control > PREFILL_CHECK_MAX_KL && early <= PREFILL_CHECK_MAX_STATE &&
               prev_same && pass_sel;
    }
    // Speed samples as llama-bench's -r: the same prompt again from a reset. With a streaming cache
    // the runs also read experts, reported per run below.
    double t_sum = 0;
    const magma_experts_stats s0 = magma_experts_load_stats(e.x);
    for (int r = 0; ok && r < PREFILL_CHECK_SPEED_RUNS; r++) {
        magma_fwd_reset(e.f);
        t0 = now();
        if (magma_fwd_prompt(e.f, prompt, n, 0, err, sizeof err) != 0) {
            fprintf(stderr, "prompt: %s\n", err);
            ok = 0;
            break;
        }
        const double dt = now() - t0;
        t_sum += dt;
        printf("%s %.1f", r == 0 ? "batched prompt again, tok/s:" : "", n / dt);
        if (r + 1 == PREFILL_CHECK_SPEED_RUNS)
            printf("; mean %.1f over %d runs\n", n * PREFILL_CHECK_SPEED_RUNS / t_sum, PREFILL_CHECK_SPEED_RUNS);
    }
    if (ok && magma_fwd_streaming(e.f)) {
        const magma_experts_stats s1 = magma_experts_load_stats(e.x);
        const double runs = PREFILL_CHECK_SPEED_RUNS;
        printf("reads per run: %.3f GB in %.3f s, %.1f experts, %.1f staging rounds, %.1f experts staged, %.1f more "
               "read ahead of their routes, %.1f of them used\n",
               (s1.bytes - s0.bytes) / 1e9 / runs, (s1.seconds - s0.seconds) / runs, (s1.experts - s0.experts) / runs,
               (s1.rounds - s0.rounds) / runs, (s1.staged - s0.staged) / runs,
               (s1.staged_ahead - s0.staged_ahead) / runs, (s1.staged_used - s0.staged_used) / runs);
    }
    if (ok) printf("%s\n", pass ? "ok" : "FAIL");
    mixer_copy_free(&a);
    mixer_copy_free(&bm);
    free(sel_a);
    free(sel_b);
    free(rec);
    free(prompt);
    engine_close(&e);
    magma_kld_base_close(&base);
    return ok && pass ? 0 : 1;
}

// top2's softmax sum in chunks over the CPU's cores: each chunk's sum, of exp(logit - top) in
// double precision, lands in its own slot and the slots are added in chunk order, so the sum is the
// same on every run whatever the cores' timing.
#define TOP2_CHUNK 4096u
#define TOP2_MAX_CHUNKS 128u
typedef struct {
    const float *logits;
    uint32_t n;
    double top, sum[TOP2_MAX_CHUNKS];
} top2_job;

static void top2_sum(void *ctx, size_t c) {
    top2_job *j = ctx;
    const uint32_t s = (uint32_t)c * TOP2_CHUNK;
    const int k = (int)(j->n - s < TOP2_CHUNK ? j->n - s : TOP2_CHUNK);
    const double neg = -j->top;
    double d[TOP2_CHUNK];
    vDSP_vspdp(j->logits + s, 1, d, 1, (vDSP_Length)k);
    vDSP_vsaddD(d, 1, &neg, d, 1, (vDSP_Length)k);
    vvexp(d, d, &k);
    vDSP_sveD(d, 1, &j->sum[c], (vDSP_Length)k);
}

// The two most likely tokens of the logits, the first index on ties as the greedy pick (vDSP_maxvi
// returns the first index of the maximum), and their probabilities. It runs after every token
// `generate` prints, so it is vectorized and its sum spread over the cores: 0.15 ms over Qwen4's
// 248,320 logits against 1.47 for the plain loop, the same ids and printed probabilities on 3,000
// cases with ties. With the output head screened for the pick alone, the pick's logit is exact, the
// runner-up's too unless it is far below (some 5 error sizes, 7 logits), and the sum takes the other
// rows' estimates: over 512 tokens the printed probabilities moved by 0.0053 at most, 0.0001 on
// average. 0, or -1 for a vocabulary under 2 tokens or over TOP2_MAX_CHUNKS chunks.
static int top2(const float *logits, uint32_t n, uint32_t id[2], double p[2]) {
    const uint32_t nc = (n + TOP2_CHUNK - 1) / TOP2_CHUNK;
    if (n < 2 || nc > TOP2_MAX_CHUNKS) return -1;
    float m, ma = -INFINITY, mb = -INFINITY;
    vDSP_Length i0, a = 0, b = 0;
    vDSP_maxvi(logits, 1, &m, &i0, n);
    if (i0 > 0) vDSP_maxvi(logits, 1, &ma, &a, i0);
    if (i0 + 1 < n) {
        vDSP_maxvi(logits + i0 + 1, 1, &mb, &b, n - i0 - 1);
        b += i0 + 1;
    }
    id[0] = (uint32_t)i0;
    id[1] = (uint32_t)(i0 > 0 && ma >= mb ? a : b);  // the runner-up's first index too
    top2_job j = {.logits = logits, .n = n, .top = logits[i0]};
    dispatch_apply_f(nc, DISPATCH_APPLY_AUTO, &j, top2_sum);
    double sum = 0;
    for (uint32_t c = 0; c < nc; c++) sum += j.sum[c];
    p[0] = 1 / sum;
    p[1] = exp((double)logits[id[1]] - j.top) / sum;
    return 0;
}

// Reads whitespace-separated token ids. NULL with the reason printed.
static uint32_t *read_ids(const char *path, uint32_t *n) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    uint32_t cap = 1024, *ids = malloc(cap * sizeof *ids);
    unsigned long v;
    *n = 0;
    while (ids && fscanf(f, "%lu", &v) == 1 && v <= UINT32_MAX) {
        if (*n == cap) {
            uint32_t *more = realloc(ids, 2 * (size_t)cap * sizeof *ids);
            if (!more) {
                free(ids);
                ids = NULL;
                break;
            }
            ids = more;
            cap *= 2;
        }
        ids[(*n)++] = (uint32_t)v;
    }
    const int clean = ids && feof(f) && !ferror(f) && *n > 0;
    fclose(f);
    if (!clean) {
        fprintf(stderr, "%s: %s\n", path, ids ? "not a list of token ids" : "out of memory");
        free(ids);
        return NULL;
    }
    return ids;
}

// magma [--kv-q8 | --kv-f16] kvkl <gguf> <token ids file> <depth> <window> <records file> write | score
// measures what an engine option changes in the predictions at a depth, the 8-bit KV
// cache's first. One pass over the file's first depth + window tokens: a prompt of depth tokens,
// then window decode steps. write puts each step's distribution in the records file as
// llama-perplexity writes a base (magma_kld_encode); score reads them back and scores this run's
// against them as magma kl scores a base. So: write with --kv-f16, score with --kv-q8 (with no
// option the cache follows the context, kv_q8_pick); a score with --kv-f16 is the measure's floor,
// which the records' 16 bits set. One pass a process: a
// second engine in the same process finds the first one's Metal memory still held.
static int cmd_kvkl(const char *path, const char *ids_path, uint32_t depth, uint32_t window, const char *rec_path,
                    int score) {
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    const uint32_t end = depth + window;
    if (window == 0 || n_ids < end + 1) {
        fprintf(stderr, "%s: %u tokens, a window of 1 or more after %u needs %u\n", ids_path, n_ids, depth, end + 1);
        free(ids);
        return 1;
    }
    float *kld_values = malloc(window * sizeof(float)), *p_diff_values = malloc(window * sizeof(float));
    uint16_t *record = NULL;
    magma_kld k = {0};
    int ok = kld_values && p_diff_values;
    if (!ok) fprintf(stderr, "out of memory\n");
    engine e;
    if (ok && engine_open(&e, path, end) != 0) ok = 0;
    if (ok) {
        const uint32_t n_vocab = e.m.hp.n_vocab;
        const size_t rec_len = magma_kld_record_len(n_vocab);
        if (!(record = malloc(rec_len * sizeof *record))) fprintf(stderr, "out of memory\n");
        FILE *fp = record ? fopen(rec_path, score ? "rb" : "wb") : NULL;
        if (record && !fp) fprintf(stderr, "cannot open %s\n", rec_path);
        const double t0 = now();
        ok = fp && (depth == 0 || engine_prompt(&e, ids, depth, 0) == 0);
        const double t1 = now();
        for (uint32_t i = 0; ok && i < window; i++) {
            const uint32_t pos = depth + i;
            if (engine_step(&e, ids[pos], pos, 0) != 0) {
                ok = 0;
            } else if (!score) {
                magma_kld_encode(n_vocab, magma_fwd_logits(e.f), record);
                ok = fwrite(record, sizeof *record, rec_len, fp) == rec_len;
                if (!ok) fprintf(stderr, "%s: write failed\n", rec_path);
            } else if (fread(record, sizeof *record, rec_len, fp) != rec_len) {
                fprintf(stderr, "%s: short read\n", rec_path);
                ok = 0;
            } else {
                kld_values[i] =
                    (float)magma_kld_add(&k, n_vocab, magma_fwd_logits(e.f), record, ids[pos + 1], &p_diff_values[i]);
            }
        }
        const double t2 = now();
        if (fp && fclose(fp) != 0) {
            fprintf(stderr, "%s: close failed\n", rec_path);
            ok = 0;
        }
        if (ok)
            printf("%s, %s KV cache: prompt of %u tokens %.1f s, %u steps %.1f s, %.2f tok/s\n",
                   score ? "scored" : "records written",
                   magma_fwd_kv_q8(e.f) == MAGMA_KV_V4 ? "8-bit, values at 16 levels (4 bits),"
                   : magma_fwd_kv_q8(e.f)              ? "8-bit"
                                                       : "f16",
                   depth, t1 - t0, window, t2 - t1,
                   window / (t2 - t1));
        fflush(stdout);
        engine_close(&e);
    }
    if (ok && score) magma_kld_print(&k, kld_values, p_diff_values, window, stdout);
    free(record);
    free(kld_values);
    free(p_diff_values);
    free(ids);
    return ok ? 0 : 1;
}

// Runs text t from an empty context and adds its scored positions to s. 0 or -1.
static int check_text(engine *e, const magma_check_text *t, magma_check_sum *s) {
    magma_fwd_reset(e->f);
    if (t->n_prompt && engine_prompt(e, t->ids, t->n_prompt, 0) != 0) return -1;
    for (uint32_t pos = t->n_prompt, n; pos < t->n; pos += n) {
        n = magma_check_step(t, pos);
        if ((n == 1 ? engine_step(e, t->ids[pos], pos, 0) : engine_steps(e, t->ids + pos, n, pos)) != 0) return -1;
        for (uint32_t k = 0; k < n; k++)
            if (pos + k >= t->first)
                magma_check_add(s, n == 1 ? magma_fwd_logits(e->f) : magma_fwd_step_logits(e->f, k), e->m.hp.n_vocab,
                              t->top + (size_t)(pos + k - t->first) * MAGMA_CHECK_TOP);
    }
    return 0;
}

// magma kl <gguf>: the model's results on the five short texts of check.h against the values its file gets when
// nothing is wrong. changed: an option given that makes them others on purpose, 0 for none. 1 on a failure only:
// a result that differs, and a model with none to compare with, are said in what it prints.
static int cmd_check(const char *path, int changed) {
    char err[1024], ref_path[PATH_MAX];
    if (changed) {
        printf("results not checked: %s changes them\n", magma_opts[changed].name);
        return 0;
    }
    magma_gguf g;
    if (magma_gguf_open(&g, path, magma_arch_names, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    const uint64_t key = magma_check_key(&g);
    magma_gguf_close(&g);
    const magma_check_file *file = magma_check_find(key);
    if (!file) {
        printf("results not checked: no reference for this model (key %016llx)\n", (unsigned long long)key);
        return 0;
    }
    magma_check_ref ref;
    snprintf(ref_path, sizeof ref_path, "%s/%s", magma_check_dir(), magma_check_ref_name(file));
    if (magma_check_ref_open(&ref, ref_path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    engine e;
    open_step = MAGMA_FWD_MAX_STEP;
    open_b3 = magma_check_b3(file);
    int ok = engine_open(&e, path, MAGMA_CHECK_CTX) == 0;
    open_step = 0;
    open_b3 = UINT32_MAX;
    if (ok) {
        if (ref.n_vocab != e.m.hp.n_vocab) {
            fprintf(stderr, "%s: a vocabulary of %u tokens, the model's has %u\n", ref_path, ref.n_vocab, e.m.hp.n_vocab);
            ok = 0;
        }
        // The values hold for that many: the results move with the experts held.
        const int room = e.n_b3 == magma_check_b3(file);
        if (ok && !room) printf("results not checked: the expert cache is too small for them\n");
        const double t0 = now();
        uint32_t n = 0;
        for (int k = 0; ok && room && k < MAGMA_CHECK_TEXTS; k++) {
            magma_check_sum s = {0};
            if (!(ok = check_text(&e, &ref.text[k], &s) == 0)) break;
            const magma_check_result r = magma_check_judge(&ref.text[k], &s, magma_check_expect(file, k));
            magma_check_print(&r, stdout);
            fflush(stdout);
            n += ref.text[k].n;
        }
        if (ok && room) printf("%u tokens checked in %.1f s, %u experts held at 3 bits\n", n, now() - t0, e.n_b3);
        engine_close(&e);
    }
    magma_check_ref_free(&ref);
    return ok ? 0 : 1;
}

// Prints, for each token of ids_path taken as one sequence from its start, its position, its id
// and the rows of the n-gram table it reads (magma_ple_rows), to check the hash against another implementation's.
static int cmd_ngram(const char *path, const char *ids_path) {
    char err[512];
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    uint32_t n = 0, *ids = m.hp.ple_layer < 0 ? NULL : read_ids(ids_path, &n);
    if (m.hp.ple_layer < 0) fprintf(stderr, "%s has no n-gram block\n", path);
    for (uint32_t i = 0; ids && i < n; i++)
        if (ids[i] > INT32_MAX) {  // llama.cpp's token ids are int32: a larger one has no meaning there
            fprintf(stderr, "%s: id %u at position %u is past 2^31 - 1\n", ids_path, ids[i], i);
            free(ids);
            ids = NULL;
        }
    for (uint32_t i = 0; ids && i < n; i++) {
        int32_t prev[MAGMA_PLE_MAX_NGRAM - 1];
        uint32_t rows[MAGMA_PLE_MAX_HEADS];
        const uint32_t n_prev = m.hp.ple_ngram - 1;
        for (uint32_t k = 0; k < n_prev; k++) {  // oldest first
            const uint32_t back = n_prev - k;
            prev[k] = i >= back ? (int32_t)ids[i - back] : -1;
        }
        magma_ple_rows(&m.hp, ids[i], prev, rows);
        printf("%u %u", i, ids[i]);
        for (uint32_t h = 0; h < m.hp.ple_n_heads; h++) printf(" %u", rows[h]);
        printf("\n");
    }
    const int ok = ids != NULL;
    free(ids);
    magma_model_close(&m);
    return ok ? 0 : 1;
}

// The n-grams the draft looks up in the context (magma_draft_ngram): 4 tokens, then 3, the best of
// the settings tried on the generated text of a conversation about code.
#define DRAFT_NGRAM_MAX 4
#define DRAFT_NGRAM_MIN 3

// Prints generated token gen, the GPU's pick of logits, with its probability and the runner-up's;
// -1 when the CPU's pick differs (pos the position whose logits they are).
static int print_pick(const engine *e, const float *logits, uint32_t pick, uint32_t gen, uint32_t pos) {
    uint32_t id[2];
    double p[2];
    if (top2(logits, e->m.hp.n_vocab, id, p) != 0) {
        fprintf(stderr, "position %u: no pick check over a vocabulary of %u tokens\n", pos, e->m.hp.n_vocab);
        return -1;
    }
    if (pick != id[0]) {
        fprintf(stderr, "position %u: the GPU picks token %u, the CPU %u\n", pos, pick, id[0]);
        return -1;
    }
    const magma_str s = token_text(&e->m.gguf, e->marks, id[0]);
    printf("gen %u %u p %.6f second %u p %.6f '%.*s'\n", gen, id[0], p[0], id[1], p[1], (int)s.len, s.ptr);
    fflush(stdout);
    return 0;
}

// The picks whose print_pick runs while the GPU drafts or runs a token's layers (engine_deferred), in
// order: the DFlash driver's and the plain one-token steps'. A verify step's rows at most wait, since
// every target forward prints them before its head is committed.
typedef struct {
    const float *logits;
    uint32_t pick, gen, pos;
} pick_at;
typedef struct {
    const engine *e;
    uint32_t n;
    pick_at at[MAGMA_DF_BLOCK];
} pick_queue;

static int picks_print(void *ctx) {
    pick_queue *q = ctx;
    const uint32_t n = q->n;
    q->n = 0;
    for (uint32_t i = 0; i < n; i++)
        if (print_pick(q->e, q->at[i].logits, q->at[i].pick, q->at[i].gen, q->at[i].pos) != 0) return -1;
    return 0;
}

// print_pick left to picks_print; full, the queue is printed first.
static int pick_later(pick_queue *q, const float *logits, uint32_t pick, uint32_t gen, uint32_t pos) {
    if (q->n == sizeof q->at / sizeof q->at[0] && picks_print(q) != 0) return -1;
    q->at[q->n++] = (pick_at){logits, pick, gen, pos};
    return 0;
}

// A batched prompt's host and GPU times (magma_fwd_prompt_times). The host's four parts are in
// sequence, except that with staging slots the waits inside the encoding count in both encoding and
// waiting; the GPU's two from the first commit.
static void print_prompt_times(const magma_fwd_prompt_time *pt) {
    printf("  host: before each group's layers %.2f s, encoding them %.2f s (reading experts %.2f s of it, "
           "%.2f s ahead of their routes; waiting for the n-gram rows %.2f s of it), waiting %.2f s; GPU: queued "
           "%.2f s, span %.2f s\n",
           pt->prep, pt->encode, pt->read, pt->read_ahead, pt->ahead, pt->wait, pt->queued, pt->span);
    printf("  GPU idle: between command buffers inside the span %.2f s; between its %u batches %.2f s, %.2f s of "
           "it at group starts, the host's wakes after the ends %.2f s, the cache's admissions %.2f s (%u "
           "experts read)\n",
           pt->gaps, pt->batches, pt->between, pt->starts, pt->woke, pt->admit, pt->admitted);
    printf("  groups: %u MoE layers over more than one micro-batch, %u of them staged in more than one round\n",
           pt->group_layers, pt->group_rounds);
}

// The generated token at index i: the forced file's when there is one, else the pick; *agree counts
// the forced tokens that are the pick.
static uint32_t gen_token(const uint32_t *forced, uint32_t i, uint32_t pick, uint32_t *agree) {
    if (!forced) return pick;
    *agree += forced[i] == pick;
    return forced[i];
}

// Runs the prompt token ids of ids_path through the GPU forward (engine_prompt), then n_gen greedy
// tokens, with a context of ctx positions (prompt and generation when 0); prints each generated
// token with its probability and the runner-up's, then the times. With draft > 0 it decodes
// speculatively: each step decodes the last pick and up to draft tokens that the
// context's n-grams propose (magma_draft_ngram) in one batch (magma_fwd_steps) and keeps the pick plus
// the drafted tokens that equal the model's picks before them (magma_fwd_step_keep), so the tokens
// and every printed probability are plain decoding's. With mtp the draft is the
// model's MTP layer's, one token a step, through the MTP driver (engine_advance): the batched prompt
// fills its cache, and each pick fed is either the last step's draft, already decoded, or gets a
// draft decoded with it in one 2-token step. mtp_head cuts the draft's head to the output matrix's
// first rows (all at n_vocab or more); a draft whose top probability over them is under mtp_floor
// is not checked, the pick then decoded alone. mtp_sweep, a file, gets the draft of every position
// as "<position> <token fed> <draft> <top probability>" lines, and no draft is checked. With dflash,
// a DFlash 2 drafter's file, each cycle drafts the 7 tokens after the last pick
// from the target's captured states and checks them all in one step, through the DFlash driver
// (engine_advance_dflash); df_sweep, a file, gets the candidates of a draft at every position, and
// no draft is checked; df_rows, from 2 to MAGMA_DF_BLOCK (0 for all), caps a cycle's verify rows,
// the anchor's included. With force_path, an ids file, the generated tokens are its first n_gen
// rather than the picks (gen_token), so a draft is scored against that text.
static int cmd_generate(const char *path, uint32_t ctx, uint32_t n_gen, uint32_t draft, int mtp, uint32_t mtp_head,
                        double mtp_floor, const char *mtp_trace, const char *mtp_sweep, const char *dflash,
                        const char *df_sweep, uint32_t df_rows, const char *force_path, const char *ids_path) {
    uint32_t n_prompt, n_forced = 0;
    uint32_t *prompt = read_ids(ids_path, &n_prompt);
    if (!prompt) return 1;
    // With --force, the generated tokens are the file's rather than the picks, so a draft is scored
    // against another engine's text: the picks are still made and counted.
    uint32_t *forced = force_path ? read_ids(force_path, &n_forced) : NULL;
    if (force_path && (!forced || n_forced < n_gen)) {
        if (forced) fprintf(stderr, "%s: %u tokens, fewer than the %u to generate\n", force_path, n_forced, n_gen);
        free(forced);
        free(prompt);
        return 1;
    }
    const uint64_t need = (uint64_t)n_prompt + n_gen;
    if (ctx == 0) ctx = need <= UINT32_MAX ? (uint32_t)need : 0;
    if (ctx == 0 || ctx < need) {
        fprintf(stderr, "%u prompt and %u generated tokens do not fit a context of %u\n", n_prompt, n_gen, ctx);
        free(forced);
        free(prompt);
        return 1;
    }
    uint32_t *hist = malloc((size_t)need * sizeof *hist);  // the prompt, then every pick
    if (!hist) {
        fprintf(stderr, "out of memory\n");
        free(forced);
        free(prompt);
        return 1;
    }
    memcpy(hist, prompt, (size_t)n_prompt * sizeof *hist);
    // The MTP draft's cache is filled by the batched prompt (magma_fwd_prompt), not token by token.
    if (mtp && token_prefill) {
        fprintf(stderr, "--mtp needs the batched prompt, without --token-prefill\n");
        free(hist);
        free(forced);
        free(prompt);
        return 1;
    }
    // The steps' states, the MTP layer and the drafter go in the budget's fixed part (engine_open).
    open_step = dflash ? MAGMA_DF_BLOCK : draft || mtp ? (mtp ? MAGMA_FWD_MTP_STEP : draft + 1) : 0;
    open_mtp = mtp;
    open_dflash = dflash;
    open_screen = 1;
    engine e;
    const int opened = engine_open(&e, path, ctx);
    open_step = 0;
    open_mtp = 0;
    open_dflash = NULL;
    open_screen = 0;
    // The pick alone: a floor low enough for every runner-up print_pick prints lists many more rows.
    if (opened == 0) magma_fwd_set_top(e.f, 1);
    if (opened != 0) {
        free(hist);
        free(forced);
        free(prompt);
        return 1;
    }
    char err[512];
    int ok = 1;
    if (mtp && magma_fwd_set_mtp_head(e.f, mtp_head < e.m.hp.n_vocab ? mtp_head : e.m.hp.n_vocab, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    e.mtp = mtp;
    e.mtp_floor = mtp_floor;
    if (ok && mtp_trace && !(e.mtp_trace = fopen(mtp_trace, "w"))) {
        fprintf(stderr, "%s: %s\n", mtp_trace, strerror(errno));
        ok = 0;
    }
    if (ok && mtp_sweep && !(e.mtp_sweep = fopen(mtp_sweep, "w"))) {
        fprintf(stderr, "%s: %s\n", mtp_sweep, strerror(errno));
        ok = 0;
    }
    if (ok && df_sweep && !(e.df_sweep = fopen(df_sweep, "wb"))) {
        fprintf(stderr, "%s: %s\n", df_sweep, strerror(errno));
        ok = 0;
    }
    if (ok) printf("%u prompt tokens, %u to generate, context %u\n", n_prompt, n_gen, ctx);
    if (ok && draft)
        printf("drafting up to %u tokens a step from the context's n-grams of %u down to %u tokens\n", draft,
               DRAFT_NGRAM_MAX, DRAFT_NGRAM_MIN);
    if (ok && mtp)
        printf("drafting one token a step with the MTP layer, %.3f GB in the budget's fixed part, its head on %u "
               "rows, floor %.2f\n",
               magma_fwd_mtp_bytes(e.f) / 1e9, magma_fwd_mtp_head(e.f), mtp_floor);
    if (ok && e.df) {
        e.df_cap = df_rows;
        if (df_rows)
            printf("each cycle checks at most %u rows\n", df_rows);
        else
            printf("each cycle's rows chosen for the most expected tokens a ms (df_rows_chosen)\n");
        // No draft sees a prompt position a window or more before the first anchor's.
        const uint32_t window = magma_dflash_hparams(e.df)->window;
        if (n_prompt > window) magma_dflash_skip_before(e.df, n_prompt - window);
        printf("drafting %u tokens a cycle with the DFlash 2 drafter of %s, %.3f GB in the budget's fixed part\n",
               MAGMA_DF_BLOCK - 1, dflash, magma_dflash_bytes(e.df) / 1e9);
    }
    magma_fwd_prompt_time pt;
    if (ok) magma_fwd_prompt_times(e.f, &pt);  // zeroes them
    const load_mark l0 = load_now(&e);
    const double t0 = now();
    ok = ok && engine_prompt(&e, prompt, n_prompt, 0) == 0;
    const double t_prompt = now() - t0;
    const load_mark l1 = load_now(&e);
    if (ok && !token_prefill) {
        magma_fwd_prompt_times(e.f, &pt);
        printf("prompt times:\n");
        print_prompt_times(&pt);
    }
    uint32_t n_hist = n_prompt, n_steps = 0, n_drafted = 0, n_accepted = 0, agree = 0;
    const step_stats s0 = e.steps;
    const magma_fwd_ple_time p0 = magma_fwd_ple_waits(e.f);
    memset(e.steps.slowest, 0, sizeof e.steps.slowest);  // the generation's own slowest steps
    if (ok) e.marks = token_marks(&e.m.gguf);
    ok = ok && print_pick(&e, magma_fwd_logits(e.f), magma_fwd_best(e.f), 0, n_prompt - 1) == 0;
    if (ok) hist[n_hist++] = gen_token(forced, 0, magma_fwd_best(e.f), &agree);
    pick_queue later = {.e = &e};
    if (e.df || !mtp) {  // the MTP driver alone checks each pick at once
        e.deferred = picks_print;
        e.deferred_ctx = &later;
    }
    if (ok && engine_queue_on(&e, draft != 0) != 0) ok = 0;
    if (ok && e.queue) printf("queue: each step's next forward encoded while the GPU runs it (--no-queue: after)\n");
    while (ok && n_hist - n_prompt < n_gen) {
        // The last pick goes at pos; a step keeps at most the tokens still to generate.
        const uint32_t pos = n_hist - 1, left = n_gen - (n_hist - n_prompt);
        if (mtp || e.df) {  // the driver feeds the last pick and leaves the next one's logits
            ok = engine_advance(&e, hist, hist[pos], pos, left) == 0 &&
                 (e.df ? pick_later(&later, engine_logits(&e), engine_best(&e), n_hist - n_prompt, pos)
                       : print_pick(&e, engine_logits(&e), engine_best(&e), n_hist - n_prompt, pos)) == 0;
            if (ok) {
                hist[n_hist] = gen_token(forced, n_hist - n_prompt, engine_best(&e), &agree);
                n_hist++;
            }
            continue;
        }
        uint32_t tok[MAGMA_FWD_MAX_STEP];
        tok[0] = hist[pos];
        const uint32_t m = draft ? magma_draft_ngram(hist, n_hist, DRAFT_NGRAM_MAX, DRAFT_NGRAM_MIN,
                                                   draft < left - 1 ? draft : left - 1, tok + 1)
                                 : 0;
        n_steps++;
        if (m == 0) {
            ok = (e.queue ? engine_step_queued(&e, tok[0], pos, left) : engine_step(&e, tok[0], pos, 0)) == 0 &&
                 pick_later(&later, magma_fwd_logits(e.f), magma_fwd_best(e.f), n_hist - n_prompt, pos) == 0;
            if (ok) {
                hist[n_hist] = gen_token(forced, n_hist - n_prompt, magma_fwd_best(e.f), &agree);
                n_hist++;
            }
            continue;
        }
        ok = engine_steps(&e, tok, m + 1, pos) == 0;
        n_drafted += m;
        // Token t's logits pick the token after it: drafted token t + 1 is right when it is that pick.
        uint32_t keep = 0;
        for (uint32_t t = 0; ok && t <= m; t++) {
            const uint32_t pick = magma_fwd_step_best(e.f, t);
            ok = print_pick(&e, magma_fwd_step_logits(e.f, t), pick, n_hist - n_prompt, pos + t) == 0;
            if (!ok) break;
            const uint32_t taken = gen_token(forced, n_hist - n_prompt, pick, &agree);
            hist[n_hist++] = taken;
            keep++;
            if (t == m || taken != tok[t + 1]) break;
        }
        n_accepted += keep - 1;
        if (ok && engine_keep(&e, keep, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
        }
    }
    if (!ok) engine_queue_drop(&e);
    else if (engine_settle(&e) != 0) ok = 0;
    if (picks_print(&later) != 0) ok = 0;  // the last picks, and those before a failure
    e.deferred = NULL;
    const double t_end = now();  // engine_finish's cells are no part of the generation's time
    const load_mark l2 = load_now(&e);
    const step_stats s1 = e.steps;
    const magma_fwd_ple_time p1 = magma_fwd_ple_waits(e.f);
    mtp_stats st = {0};
    if (ok && (mtp || e.df)) {
        ok = engine_finish(&e, &st) == 0;
        n_steps = (mtp ? st.checked : st.drafts + st.copies) + st.plain;
        n_drafted = st.checked;
        n_accepted = st.accepted;
    }
    if (ok) {
        const double t_gen = t_end - t0 - t_prompt;
        printf("prompt %u tokens in %.1f s, %.1f tok/s; %u generated in %.1f s, %.2f ms per token\n", n_prompt,
               t_prompt, n_prompt / t_prompt, n_gen, t_gen, n_gen > 1 ? 1e3 * t_gen / (n_gen - 1) : 0);
        if (forced)
            printf("generated tokens forced from %s: %u of %u the target's own pick\n", force_path, agree, n_gen);
        if (draft || mtp || e.df)
            printf("%u steps after the prompt, %u tokens drafted, %u accepted (%.1f%%), %.3f tokens a step\n",
                   n_steps, n_drafted, n_accepted, n_drafted ? 100.0 * n_accepted / n_drafted : 0,
                   n_steps ? (double)(n_gen - 1) / n_steps : 0);
        if (mtp) printf("%u MTP drafts in %.2f s of the generation's, %u under the floor\n", st.drafts, st.t, st.floor);
        if (e.df) {
            printf("%u DFlash drafts in %.2f s of the generation's, %.2f ms each, %.3f of them the chain on the host; "
                   "vocabulary: %u narrow, %u listed, %u wide, %u whole\n",
                   st.drafts, st.t, st.drafts ? 1e3 * st.t / st.drafts : 0,
                   st.drafts ? 1e3 * st.t_host / st.drafts : 0, st.vocab[0], st.vocab[1], st.vocab[2], st.vocab[3]);
            printf("%u steps of tokens copied from the text, %u of them accepted\n", st.copies, st.copied);
            uint32_t misses = 0, deep = 0;
            for (uint32_t k = 0; k <= MAGMA_DF_TOP; k++) misses += st.rank[k];
            for (uint32_t k = 4; k < MAGMA_DF_TOP; k++) deep += st.rank[k];
            printf("%u first misses, the target's pick the drafter's candidate by logit: 1st %u (the edge turned "
                   "from it), 2nd %u, 3rd %u, 4th %u, 5th to %uth %u, none %u; %u accepted proposals the edge "
                   "turned to\n",
                   misses, st.rank[0], st.rank[1], st.rank[2], st.rank[3], MAGMA_DF_TOP, deep, st.rank[MAGMA_DF_TOP],
                   st.turned);
            printf("cycles by their step's rows (1: the draft unchecked):");
            for (uint32_t k = 1; k <= MAGMA_DF_BLOCK; k++) printf(" %u %u%s", k, st.rows[k], k < MAGMA_DF_BLOCK ? "," : "");
            printf("; the moving ms of a step by its rows:");
            for (uint32_t k = 1; k <= MAGMA_DF_BLOCK; k++)
                if (e.df_seen[k]) printf(" %u %.2f (%u),", k, e.df_cost[k], e.df_seen[k]);
            printf(" a draft %.2f\n", e.df_draft);
            const double *t = magma_dflash_model(e.df);
            printf("the acceptance model after %u refits (%.2f ms in all): slope %.4f, intercepts by row", e.df_refits,
                   1e3 * e.df_refit_s, t[0]);
            for (uint32_t k = 1; k < MAGMA_DF_BLOCK; k++) printf(" %.4f", t[k]);
            printf("\n");
            if (!e.df_cap)
                printf("the draft skipped for %u tokens; drafted cycles at the end %.4f tokens a ms (moving means over %u), a "
                       "token alone %.4f\n",
                       e.df_skipped, e.df_yields ? e.df_yield_tok / e.df_yield_ms : 0.0, e.df_yields,
                       e.df_seen[1] ? 1 / e.df_cost[1] : 0.0);
        }
        // Where the generation's time went: the rest is the picks printed and host work.
        double rest = t_gen - (s1.t_keep - s0.t_keep) - st.t;
        printf("generation's time:");
        for (uint32_t k = 1; k <= MAGMA_FWD_MAX_STEP; k++) {
            const uint32_t n = s1.n[k] - s0.n[k];
            const double t = s1.t[k] - s0.t[k];
            rest -= t;
            if (n)
                printf(" steps of %u token%s %u in %.2f s (%.2f ms, %.1f experts read, %.1f waits each, the "
                       "slowest %.2f ms);",
                       k, k > 1 ? "s" : "", n, t, 1e3 * t / n, (double)(s1.read[k] - s0.read[k]) / n,
                       (double)(s1.waits[k] - s0.waits[k]) / n, 1e3 * s1.slowest[k]);
        }
        // Scripts may read "MTP drafts <s> s" and "the rest <s> s" here: keep the wording.
        printf(" keeps %u in %.2f s; %s drafts %.2f s; the rest %.2f s\n", s1.keeps - s0.keeps, s1.t_keep - s0.t_keep,
               e.df ? "DFlash" : "MTP", st.t, rest);
        // The host's wait for the n-gram rows, part of the one-token steps' time.
        if (p1.n > p0.n)
            printf("n-gram rows: %llu waits, %.3f ms each, the longest since the open %.3f ms\n",
                   (unsigned long long)(p1.n - p0.n), 1e3 * (p1.t - p0.t) / (double)(p1.n - p0.n), 1e3 * p1.longest);
        if (e.queue) {
            uint64_t qw, qs, ql;
            double qt, qo;
            magma_fwd_queue_stats(e.f, &qw, &qs, &ql, &qt, &qo);
            if (qw)
                printf("queue: %llu head waits, %llu of them slept first, %llu woke after the publish, the sleeps %.3f "
                       "ms after their timers each; spinning %.3f ms each\n",
                       (unsigned long long)qw, (unsigned long long)qs, (unsigned long long)ql,
                       qs ? 1e3 * qo / (double)qs : 0.0, 1e3 * qt / (double)qw);
        }
        load_print("prompt", l0, l1, n_prompt);
        load_print("generation", l1, l2, n_gen);
    }
    if (e.mtp_trace && fclose(e.mtp_trace) != 0) {
        fprintf(stderr, "%s: %s\n", mtp_trace, strerror(errno));
        ok = 0;
    }
    if (e.mtp_sweep && fclose(e.mtp_sweep) != 0) {
        fprintf(stderr, "%s: %s\n", mtp_sweep, strerror(errno));
        ok = 0;
    }
    if (e.df_sweep && fclose(e.df_sweep) != 0) {
        fprintf(stderr, "%s: %s\n", df_sweep, strerror(errno));
        ok = 0;
    }
    engine_close(&e);
    free(hist);
    free(forced);
    free(prompt);
    return ok ? 0 : 1;
}

#define SPEED_WINDOW 64    // timed steps at each depth
#define SPEED_PROFILED 8   // profiled steps after them
#define SPEED_PROGRESS 4096

// Decode speed. Feeds the token ids of ids_path one at a time, each step
// as a greedy decoder's: the forward with its argmax on the GPU, in command buffers of 1, 2, 4
// and up to `split` layers (magma_fwd_set_split), then the pick read back (discarded: the next token
// is the text's, so the routing is that of real text) and checked against magma_argmax off the
// clock. At each depth, SPEED_WINDOW steps are timed (wall time, the GPU's span and busy time, CPU
// waits on the GPU, where the time beyond the span sits and the GPU's idle time before each
// command buffer), then SPEED_PROFILED steps run with a segment per mixer and MoE block for the GPU time by layer
// kind; segments cost command buffers, so their span is compared with the plain GPU time. With
// prefill the positions before each window are fed as a batched prompt (engine_prompt), which
// leaves the cache and states a step-by-step run would, in a fraction of the time; the progress
// lines by ranges of positions are then left out. Each prompt prints its host and GPU times, and
// with prefill 2 (--prefill-kinds) the GPU time by layer kind, a command buffer per segment.
static int cmd_speed(const char *path, const char *ids_path, uint32_t split, int prefill, const uint32_t *depths,
                     int n_depths) {
    static const char *const kind_name[MAGMA_SEG_N] = {"DeltaNet mixers", "attention indexer", "attention rest",
                                                     "flash attention", "MoE blocks",        "output head"};
    const uint32_t per_depth = SPEED_WINDOW + SPEED_PROFILED, end = depths[n_depths - 1] + per_depth;
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids < end) {
        fprintf(stderr, "%s: %u tokens, the deepest window needs %u\n", ids_path, n_ids, end);
        free(ids);
        return 1;
    }
    engine e;
    if (engine_open(&e, path, end) != 0) {
        free(ids);
        return 1;
    }
    magma_fwd_set_split(e.f, split);
    printf("%u steps, context %u, windows of %u timed and %u profiled steps, command buffers of 1, 2, 4 and up "
           "to %u layers (0: one per token)\n", end, end, SPEED_WINDOW, SPEED_PROFILED, split);
    const uint32_t n_vocab = e.m.hp.n_vocab;
    double seg_start[MAGMA_BATCH_MAX_SEGMENTS], seg_end[MAGMA_BATCH_MAX_SEGMENTS];
    // One step before the clock starts builds the pipelines, then the sequence starts afresh.
    int ok = engine_step(&e, ids[0], 0, 0) == 0, d = 0;
    magma_fwd_reset(e.f);
    // Per window, in seconds: the step, its encoding (early commits included), from the end of
    // encoding to the end of the wait, reading the pick, the GPU's span from the first command
    // buffer's start to the last one's end, and its busy time, the command buffers' times summed.
    // Then where the step's time beyond the span sits (magma_batch_clock): from the step's start to
    // the first commit, from the commit to the driver, from the driver to the GPU's start, and from
    // the GPU's end to the host's return. Last, the bytes the expert reads asked of the SSD.
    double wall = 0, encode = 0, run = 0, pick = 0, gpu = 0, busy = 0, cpu = 0, expert_bytes = 0;
    sys_use sys = {0};
    double to_commit = 0, to_driver = 0, to_start = 0, to_woke = 0, idle[MAGMA_BATCH_MAX_SEGMENTS] = {0};
    // With two segments or more: the first flush's own time, the host's encoding of the second
    // segment, and the second's commit after the first one's end on the GPU (negative: before).
    double flush1 = 0, encode2 = 0, late2 = 0;
    uint32_t n_cb = 0;
    // Per window of profiled steps: the segments' GPU times, and the spans from the first segment's
    // start to the last one's end, gaps included.
    double prof_total = 0, prof_span = 0, prof_kind[MAGMA_SEG_N] = {0}, t_progress = now();
    uint32_t prof_count[MAGMA_SEG_N] = {0}, n_seg_last = 0;
    uint64_t waits = 0, reads = 0, guessed = 0, dispatches = 0, slept = 0, late = 0;
    double over = 0;  // the service thread's wakes after their timers, seconds
    for (uint32_t pos = 0; ok && pos < end; pos++) {
        while (d < n_depths && pos >= depths[d] + per_depth) d++;
        if (prefill && d < n_depths && pos < depths[d]) {
            magma_fwd_prompt_time pt;
            magma_fwd_prompt_times(e.f, &pt);  // zeroes them
            magma_fwd_set_profile(e.f, prefill == 2);
            const double tp = now();
            const int rc = engine_prompt(&e, ids + pos, depths[d] - pos, pos);
            const double s = now() - tp;
            magma_fwd_set_profile(e.f, 0);
            if (rc != 0) {
                ok = 0;
                break;
            }
            printf("positions %u to %u as a batched prompt: %.1f s, %.1f tok/s\n", pos, depths[d] - 1, s,
                   (depths[d] - pos) / s);
            if (!token_prefill) {
                magma_fwd_prompt_times(e.f, &pt);
                print_prompt_times(&pt);
                if (prefill == 2) {
                    double sum = 0;
                    printf("  GPU by kind, a command buffer per segment:");
                    for (int k = 0; k < MAGMA_SEG_N; k++) {
                        sum += pt.gpu[k];
                        if (pt.gpu[k] > 0) printf(" %s %.2f s,", kind_name[k], pt.gpu[k]);
                    }
                    printf(" %.2f s in all\n", sum);
                }
            }
            fflush(stdout);
            pos = depths[d] - 1;  // the loop's increment lands on the window's first step
            continue;
        }
        const int in_window = d < n_depths && pos >= depths[d] && pos < depths[d] + SPEED_WINDOW;
        const int profiled = d < n_depths && pos >= depths[d] + SPEED_WINDOW && pos < depths[d] + per_depth;
        char err[512], end_err[512];
        const magma_experts_stats x0 = magma_experts_load_stats(e.x);
        const uint64_t w0 = magma_gpu_waits(e.gpu), disp0 = magma_gpu_dispatches(e.gpu);
        const double t0 = now(), cpu0 = cpu_seconds(), host0 = magma_gpu_now();
        const sys_use sys0 = sys_used();
        uint64_t slept0, late0;
        double over0;
        magma_fwd_pause_stats(e.f, &slept0, &late0, &over0);
        magma_batch *b = magma_batch_begin(e.gpu);
        if (!b) {
            fprintf(stderr, "out of memory\n");
            ok = 0;
            break;
        }
        magma_fwd_set_profile(e.f, profiled);
        uint32_t n_seg = 0;
        magma_batch_clock clock;
        const int rc = magma_fwd_token(e.f, b, ids[pos], pos, 0, err, sizeof err);
        const double t_encoded = now();
        const int rc_end = magma_batch_end_timed(b, seg_start, seg_end, &n_seg, &clock, end_err, sizeof end_err);
        const double t_ran = now();
        magma_fwd_set_profile(e.f, 0);
        if (rc || rc_end || magma_fwd_stream_status(e.f, err, sizeof err)) {
            fprintf(stderr, "position %u: %s\n", pos, rc || !rc_end ? err : end_err);
            ok = 0;
            break;
        }
        const uint32_t best = magma_fwd_best(e.f);
        const double t1 = now(), cpu1 = cpu_seconds();
        const sys_use sys1 = sys_used();
        const uint32_t cpu_best = magma_argmax(magma_fwd_logits(e.f), n_vocab);  // the check below, in no figure
        if (best != cpu_best) {
            fprintf(stderr, "position %u: the GPU picks token %u, the CPU %u\n", pos, best, cpu_best);
            ok = 0;
            break;
        }
        if (in_window) {
            wall += t1 - t0;
            encode += t_encoded - t0;
            run += t_ran - t_encoded;
            pick += t1 - t_ran;
            gpu += seg_end[n_seg - 1];
            for (uint32_t i = 0; i < n_seg; i++) busy += seg_end[i] - seg_start[i];
            to_commit += clock.commit[0] - host0;
            to_driver += clock.kernel - clock.commit[0];
            if (n_seg > 1) {
                flush1 += clock.flushed - clock.commit[0];
                encode2 += clock.commit[1] - clock.flushed;
                late2 += clock.commit[1] - (clock.start + seg_end[0]);
            }
            to_start += clock.start - clock.kernel;
            to_woke += clock.woke - clock.end;
            for (uint32_t i = 1; i < n_seg; i++) idle[i] += seg_start[i] - seg_end[i - 1];
            n_cb = n_seg;
            waits += magma_gpu_waits(e.gpu) - w0;
            dispatches += magma_gpu_dispatches(e.gpu) - disp0;
            cpu += cpu1 - cpu0;
            sys.kernel_s += sys1.kernel_s - sys0.kernel_s;
            sys.faults += sys1.faults - sys0.faults;
            sys.disk_faults += sys1.disk_faults - sys0.disk_faults;
            sys.preempted += sys1.preempted - sys0.preempted;
            sys.disk_read += sys1.disk_read - sys0.disk_read;
            const magma_experts_stats x1 = magma_experts_load_stats(e.x);
            reads += x1.experts - x0.experts;
            expert_bytes += (double)(x1.bytes - x0.bytes);
            guessed += x1.prefetched - x0.prefetched;
            uint64_t slept1, late1;
            double over1;
            magma_fwd_pause_stats(e.f, &slept1, &late1, &over1);
            slept += slept1 - slept0;
            late += late1 - late0;
            over += over1 - over0;
        } else if (profiled) {
            uint32_t n_kinds;
            const magma_fwd_seg *kinds = magma_fwd_segments(e.f, &n_kinds);
            if (n_kinds != n_seg) {
                fprintf(stderr, "position %u: %u segment kinds for %u segments\n", pos, n_kinds, n_seg);
                ok = 0;
                break;
            }
            for (uint32_t i = 0; i < n_seg; i++) {
                prof_kind[kinds[i]] += seg_end[i] - seg_start[i];
                prof_count[kinds[i]]++;
                prof_total += seg_end[i] - seg_start[i];
            }
            prof_span += seg_end[n_seg - 1];
            n_seg_last = n_seg;
        }
        if (!prefill && (pos + 1) % SPEED_PROGRESS == 0) {
            const double t = now();
            printf("positions %u to %u: %.2f ms per step\n", pos + 1 - SPEED_PROGRESS, pos,
                   1e3 * (t - t_progress) / SPEED_PROGRESS);
            fflush(stdout);
            t_progress = t;
        }
        if (d < n_depths && pos + 1 == depths[d] + per_depth) {
            const double ms = 1e3 * wall / SPEED_WINDOW, gpu_ms = 1e3 * gpu / SPEED_WINDOW;
            const char *thermal = magma_thermal_name(magma_thermal_state());
            printf("depth %u (best token %u): %.2f ms per step, %.1f tok/s, %.2f waits per step, thermal state %s\n",
                   depths[d], best, ms, 1e3 / ms, (double)waits / SPEED_WINDOW, thermal ? thermal : "unknown");
            printf("  per step: encoding %.2f ms, end of encoding to end of wait %.2f, GPU span %.2f (busy %.2f in "
                   "%u command buffers), reading the pick %.3f\n",
                   1e3 * encode / SPEED_WINDOW, 1e3 * run / SPEED_WINDOW, gpu_ms, 1e3 * busy / SPEED_WINDOW, n_cb,
                   1e3 * pick / SPEED_WINDOW);
            printf("  per step beyond the span: start to first commit %.2f ms, commit to driver %.2f, driver to GPU "
                   "start %.2f, GPU end to host return %.2f\n",
                   1e3 * to_commit / SPEED_WINDOW, 1e3 * to_driver / SPEED_WINDOW, 1e3 * to_start / SPEED_WINDOW,
                   1e3 * to_woke / SPEED_WINDOW);
            printf("  per step, the GPU idle before command buffer 2 to %u, ms:", n_cb);
            for (uint32_t i = 1; i < n_cb; i++) printf(" %.2f", 1e3 * idle[i] / SPEED_WINDOW);
            printf("; the first flush %.2f, encoding the second command buffer %.2f, its commit %.2f after the "
                   "first one's end\n", 1e3 * flush1 / SPEED_WINDOW, 1e3 * encode2 / SPEED_WINDOW,
                   1e3 * late2 / SPEED_WINDOW);
            printf("  per step: CPU time of the process %.2f ms, experts read %.2f (%.2f of them read ahead), "
                   "dispatches %.1f\n",
                   1e3 * cpu / SPEED_WINDOW, (double)reads / SPEED_WINDOW, (double)guessed / SPEED_WINDOW,
                   (double)dispatches / SPEED_WINDOW);
            if (magma_fwd_streaming(e.f))
                printf("  per step, the service thread: slept in %.1f of the waits for a pause and woke %.0f us after "
                       "its timer on average, with the GPU already at the pause in %.2f\n",
                       (double)slept / SPEED_WINDOW, slept > 0 ? 1e6 * over / (double)slept : 0.0,
                       (double)late / SPEED_WINDOW);
            printf("  per step, the system's part: %.2f ms of that CPU time in the kernel, %.1f page faults (%.2f "
                   "that waited on the disk), %.1f times a thread lost its core with work left\n",
                   1e3 * sys.kernel_s / SPEED_WINDOW, (double)sys.faults / SPEED_WINDOW,
                   (double)sys.disk_faults / SPEED_WINDOW, (double)sys.preempted / SPEED_WINDOW);
            printf("  per step, the disk: %.3f MB delivered to the process, %.3f MB of them by the expert reads\n",
                   sys.disk_read / SPEED_WINDOW / 1e6, expert_bytes / SPEED_WINDOW / 1e6);
            // Gaps between segments may lower the GPU's clock (gpu.h): the ratio to the plain GPU
            // time tells how far the segments ran slower than the timed steps.
            const double seg_ms = 1e3 * prof_total / SPEED_PROFILED;
            printf("  profiled, %u steps of %u segments, per step: segments %.2f ms, %.2f times the plain GPU time; "
                   "span with gaps %.2f\n", SPEED_PROFILED, n_seg_last, seg_ms, seg_ms / gpu_ms,
                   1e3 * prof_span / SPEED_PROFILED);
            for (int k = 0; k < MAGMA_SEG_N; k++) {
                const double each = prof_count[k] ? 1e3 * prof_kind[k] / prof_count[k] : 0;
                printf("    %-17s %2u x %.3f = %6.2f ms, %4.1f%%\n", kind_name[k], prof_count[k] / SPEED_PROFILED, each,
                       1e3 * prof_kind[k] / SPEED_PROFILED, 100 * prof_kind[k] / prof_total);
            }
            fflush(stdout);
            wall = encode = run = pick = gpu = busy = prof_total = prof_span = cpu = expert_bytes = 0;
            sys = (sys_use){0};
            to_commit = to_driver = to_start = to_woke = flush1 = encode2 = late2 = 0;
            memset(idle, 0, sizeof idle);
            waits = reads = guessed = dispatches = slept = late = 0;
            over = 0;
            memset(prof_kind, 0, sizeof prof_kind);
            memset(prof_count, 0, sizeof prof_count);
        }
    }
    engine_close(&e);
    free(ids);
    return ok ? 0 : 1;
}

#define STEPCOST_WARM 64    // decode steps before the timed rounds, which leave the expert cache as decode does
#define STEPCOST_ROUNDS 16  // timed rounds
// The step sizes timed on the prompt path, 1 first: up to 4 as a short draft checks,
// 8 and 16 as a long-block drafter such as DFlash 2 does.
static const uint32_t stepcost_n[] = {1, 2, 3, 4, 8, 16};
#define STEPCOST_SIZES (sizeof stepcost_n / sizeof stepcost_n[0])

static int cmp_f64(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// magma_fwd_save with its failure on stderr: 1 when saved, else 0.
static int save_said(magma_fwd *f, magma_fwd_checkpoint *c) {
    char err[512];
    if (magma_fwd_save(f, c, err, sizeof err) == 0) return 1;
    fprintf(stderr, "save: %s\n", err);
    return 0;
}

// The cost of a step that checks n tokens at once, as a speculative decoder's verification
// does. A batched prompt to depth and STEPCOST_WARM decode steps (engine_step) lead to
// the timed position; there each round times a decode step of the text's next token and the
// batched prompt path (engine_prompt) with its next tokens in each of stepcost_n's sizes, restoring
// the state after each, in an order that rotates by round so no kind always runs first. The prompt
// path's matmuls work in tiles of 32 tokens, so its 1-token time is above the decode step's, and
// with a cache that lacks experts it waits for the CPU once per MoE layer to stage the batch's
// misses: its times bound an optimised verification step from above. With such a cache the
// first round loads the misses and the later ones mostly hit, so the first round prints apart.
static int cmd_stepcost(const char *path, const char *ids_path, uint32_t depth) {
    // Kind 0: the decode step; kind k: the prompt path with stepcost_n[k - 1] tokens.
    enum { KINDS = 1 + STEPCOST_SIZES };
    const uint32_t pos = depth + STEPCOST_WARM, end = pos + stepcost_n[STEPCOST_SIZES - 1];
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids < end) {
        fprintf(stderr, "%s: %u tokens, the timed position needs %u\n", ids_path, n_ids, end);
        free(ids);
        return 1;
    }
    engine e;
    if (engine_open(&e, path, end) != 0) {
        free(ids);
        return 1;
    }
    magma_fwd_checkpoint *c = magma_fwd_checkpoint_new(e.f);
    if (!c) fprintf(stderr, "out of memory\n");
    // One step before the clock starts builds the pipelines, then the sequence starts afresh.
    int ok = c && engine_step(&e, ids[0], 0, 0) == 0;
    magma_fwd_reset(e.f);
    ok = ok && (depth == 0 || engine_prompt(&e, ids, depth, 0) == 0);
    for (uint32_t i = 0; ok && i < STEPCOST_WARM; i++) ok = engine_step(&e, ids[depth + i], depth + i, 0) == 0;
    // Per round and kind: the wall time in seconds, the experts read from the SSD and the pick.
    double t[STEPCOST_ROUNDS][KINDS];
    uint64_t loaded[STEPCOST_ROUNDS][KINDS];
    uint32_t pick[STEPCOST_ROUNDS][KINDS];
    char err[512];
    for (int r = 0; ok && r < STEPCOST_ROUNDS; r++)
        for (int j = 0; ok && j < KINDS; j++) {
            const int k = (r + j) % KINDS;
            if (!(ok = save_said(e.f, c))) break;
            const uint64_t x0 = magma_experts_load_stats(e.x).experts;
            const double t0 = now();
            ok = (k == 0 ? engine_step(&e, ids[pos], pos, 0) : engine_prompt(&e, ids + pos, stepcost_n[k - 1], pos)) == 0;
            t[r][k] = now() - t0;
            loaded[r][k] = magma_experts_load_stats(e.x).experts - x0;
            pick[r][k] = magma_fwd_best(e.f);
            if (ok && magma_fwd_restore(e.f, c, err, sizeof err) != 0) {
                fprintf(stderr, "restore: %s\n", err);
                ok = 0;
            }
        }
    if (ok) {
        // The decode step and the 1-token prompt see the same state and token: their picks must agree,
        // and every round's pick must be the first round's, or a restore left the state elsewhere.
        for (int r = 0; r < STEPCOST_ROUNDS; r++)
            for (int k = 0; k < KINDS; k++)
                if (k <= 1 ? pick[r][k] != pick[0][0] : pick[r][k] != pick[0][k]) {
                    fprintf(stderr, "round %d, kind %d: pick %u, expected %u\n", r, k, pick[r][k],
                            k <= 1 ? pick[0][0] : pick[0][k]);
                    ok = 0;
                }
    }
    if (ok) {
        printf("position %u (a prompt to %u, then %u decode steps), %u rounds; kind: median, min and max ms over "
               "rounds 2 on, first round, experts read in the first round and in each later one on average\n",
               pos, depth, STEPCOST_WARM, STEPCOST_ROUNDS);
        double med[KINDS];
        enum { LATER = STEPCOST_ROUNDS - 1 };
        for (int k = 0; k < KINDS; k++) {
            double v[LATER];
            uint64_t later = 0;
            for (int r = 1; r < STEPCOST_ROUNDS; r++) {
                v[r - 1] = t[r][k] * 1e3;
                later += loaded[r][k];
            }
            qsort(v, LATER, sizeof v[0], cmp_f64);
            med[k] = LATER % 2 ? v[LATER / 2] : (v[LATER / 2 - 1] + v[LATER / 2]) / 2;
            if (k == 0)
                printf("  decode step, 1 token:  ");
            else
                printf("  prompt path, %2u token%s:", stepcost_n[k - 1], stepcost_n[k - 1] == 1 ? " " : "s");
            printf(" %7.2f  %7.2f  %7.2f  first %7.2f  experts %llu, %.1f\n", med[k], v[0], v[LATER - 1],
                   t[0][k] * 1e3, (unsigned long long)loaded[0][k], (double)later / LATER);
        }
        printf("  ratios of the medians: against the decode step");
        for (int k = 1; k < KINDS; k++)
            printf(" %u: %.2f%s", stepcost_n[k - 1], med[k] / med[0], k + 1 < KINDS ? "," : "");
        printf("; against the 1-token prompt");
        for (int k = 2; k < KINDS; k++)
            printf(" %u: %.2f%s", stepcost_n[k - 1], med[k] / med[1], k + 1 < KINDS ? "," : "\n");
    }
    magma_fwd_checkpoint_free(c);
    engine_close(&e);
    free(ids);
    return ok ? 0 : 1;
}

#define KERNELTIME_WARM 64   // decode steps before the measured positions
#define KERNELTIME_STEPS 16  // measured positions, each stepped plain and timed

// A decode step of the n tokens at pos onward, as engine_step (n 1) or engine_steps, giving the
// GPU's span over its command buffers and the first token's pick.
static int step_span(engine *e, const uint32_t *tokens, uint32_t n, uint32_t pos, double *span, uint32_t *pick) {
    char err[512], end_err[512];
    double start[MAGMA_BATCH_MAX_SEGMENTS], end[MAGMA_BATCH_MAX_SEGMENTS];
    uint32_t n_seg = 0;
    magma_batch *b = magma_batch_begin(e->gpu);
    if (!b) {
        fprintf(stderr, "out of memory\n");
        return -1;
    }
    const int rc = n == 1 ? magma_fwd_token(e->f, b, tokens[0], pos, 0, err, sizeof err)
                          : magma_fwd_steps(e->f, b, tokens, n, pos, err, sizeof err);
    const int rc_end = magma_batch_end_timed(b, start, end, &n_seg, NULL, end_err, sizeof end_err);
    if (rc || rc_end || magma_fwd_stream_status(e->f, err, sizeof err)) {
        fprintf(stderr, "position %u: %s\n", pos, rc || !rc_end ? err : end_err);
        return -1;
    }
    *span = end[n_seg - 1];
    *pick = n == 1 ? magma_fwd_best(e->f) : magma_fwd_step_best(e->f, 0);
    return 0;
}

static int cmp_kernel_time(const void *a, const void *b) {
    const double x = ((const magma_kernel_time *)a)->seconds, y = ((const magma_kernel_time *)b)->seconds;
    return (x < y) - (x > y);  // the longest first
}

// Per one of `per` steps (or drafts): GPU time, share of total, calls, time a call.
static void print_kernel_times(const magma_kernel_time *t, uint32_t n, double total, uint32_t per, int grids) {
    for (uint32_t i = 0; i < n; i++) {
        printf("  %7.3f ms %5.1f%% %7.1f calls %8.2f us a call  %s", t[i].seconds / per * 1e3,
               100 * t[i].seconds / total, (double)t[i].calls / per, t[i].seconds / t[i].calls * 1e6, t[i].kernel);
        if (grids) printf(" grid %u,%u,%u", t[i].grid[0], t[i].grid[1], t[i].grid[2]);
        printf("\n");
    }
}

// The values of a and b whose bits differ.
static uint64_t count_diff(const float *a, const float *b, uint64_t n) {
    uint64_t d = 0;
    for (uint64_t i = 0; i < n; i++) d += memcmp(a + i, b + i, sizeof *a) != 0;
    return d;
}

// The halves of a and b whose bits differ, over rows of len; the first such row into *first, rows when none.
static uint64_t diff_rows(const _Float16 *a, const _Float16 *b, uint64_t rows, uint64_t len, uint64_t *first) {
    uint64_t d = 0;
    *first = rows;
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t i = r * len; i < (r + 1) * len; i++)
            if (memcmp(a + i, b + i, sizeof *a)) {
                if (!d) *first = r;
                d++;
            }
    return d;
}

// The MTP draft's cache cells as generate --mtp writes them, against the cells the drafts one position
// at a time (magma_fwd_mtp) write from the same trunk states: keys and values, and qwen4exp's indexer
// keys raw and pooled, bit for bit, as both run the same kernels on the same inputs. First the n prompt
// tokens from a reset, in a batched prompt (magma_fwd_prompt) whose states are the batch's
// (magma_fwd_prompt_hidden): batched and one-token trunks round differently. Then decode rounds over up
// to n_gen positions after it, each the draft of its first token (magma_fwd_mtp_next) and a step of
// MAGMA_FWD_MAX_STEP tokens kept for MAGMA_FWD_MAX_STEP, then one less down to 1 in turn, so the next
// draft, or magma_fwd_mtp_sync after the last, writes the cells of the kept tokens after the first from
// the step's states (magma_fwd_step_hidden). The decode tokens are the prompt's again from its start: a
// cell does not depend on its token being a pick. The engine needs steps of MAGMA_FWD_MAX_STEP tokens.
// Prints the differing halves of each; 0 when none differ, 1 when some do, -1 when the forward failed.
static int mtp_cells_check(engine *e, const uint32_t *ids, uint32_t n, uint32_t n_gen) {
    const magma_hparams *hp = &e->m.hp;
    const uint32_t L = hp->n_layer, hl = magma_hidden_len(hp), S = MAGMA_FWD_MAX_STEP, n_all = n + n_gen;
    float *hs = malloc((size_t)n_all * hl * sizeof(float));
    uint32_t *tok = malloc((size_t)n_all * sizeof *tok);
    _Float16 *cell[4] = {NULL};
    char err[512], end_err[512];
    int rc = hs && tok ? 0 : -1;
    if (rc) fprintf(stderr, "out of memory\n");
    for (uint32_t p = 0; !rc && p < n_all; p++) tok[p] = ids[p < n ? p : (p - n) % n];
    magma_fwd_reset(e->f);
    // The batch's states sit in the prompt's scratch, which a lent area takes back with the prompt.
    if (!rc && magma_fwd_hold_prompt(e->f, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        rc = -1;
    }
    const double t0 = now();
    for (uint32_t done = 0; !rc && done < n;) {
        const uint32_t c = n - done < MAGMA_FWD_UBATCH ? n - done : MAGMA_FWD_UBATCH;
        if (magma_fwd_prompt(e->f, tok + done, c, done, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            rc = -1;
            break;
        }
        for (uint32_t t = 0; t < c && !rc; t++) {
            const float *h = magma_fwd_prompt_hidden(e->f, t);
            if (h) memcpy(hs + (size_t)(done + t) * hl, h, (size_t)hl * sizeof(float));
            else rc = -1;
        }
        done += c;
    }
    const double t1 = now();
    uint32_t pos = n;
    for (uint32_t k = S; !rc && pos + S <= n_all; k = k > 1 ? k - 1 : S) {
        magma_batch *b = magma_batch_begin(e->gpu);
        if (!b) {
            fprintf(stderr, "out of memory\n");
            rc = -1;
            break;
        }
        const int rc_next = magma_fwd_mtp_next(e->f, b, tok[pos], err, sizeof err);
        const int rc_end = magma_batch_end(b, end_err, sizeof end_err);
        if (rc_next || rc_end) {
            fprintf(stderr, "the draft at position %u: %s\n", pos, rc_next ? err : end_err);
            rc = -1;
            break;
        }
        if (engine_steps(e, tok + pos, S, pos) != 0) {
            rc = -1;
            break;
        }
        if (magma_fwd_step_keep(e->f, k, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            rc = -1;
            break;
        }
        for (uint32_t t = 0; t < k && !rc; t++) {
            const float *h = magma_fwd_step_hidden(e->f, t);
            if (h) memcpy(hs + (size_t)(pos + t) * hl, h, (size_t)hl * sizeof(float));
            else rc = -1;
        }
        pos += k;
    }
    if (!rc && magma_fwd_mtp_sync(e->f, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        rc = -1;
    }
    const double t2 = now();
    magma_fwd_mixer s;
    magma_fwd_qsa q;
    const int q4 = magma_fwd_qsa_state(e->f, L, &q) == 0;
    if (!rc && (magma_fwd_mixer_state(e->f, L, &s, err, sizeof err) != 0 || !s.k || magma_fwd_position(e->f) != pos))
        rc = -1;
    if (rc && hs && tok) fprintf(stderr, "the MTP draft's cells: the forward gave no state or no cells\n");
    const uint64_t kv = rc ? 0 : s.kv_n / pos, ik = hp->idx_head_dim, np = q4 ? pos / hp->idx_pool : 0;
    const size_t len[4] = {(size_t)pos * kv, (size_t)pos * kv, q4 ? (size_t)q.n_raw * ik : 0, (size_t)np * ik};
    for (int t = 0; t < 4 && !rc; t++) {
        if (!len[t]) continue;
        const _Float16 *src[4] = {s.k, s.v, q.raw, q.pooled};
        if (!(cell[t] = malloc(len[t] * sizeof(_Float16)))) {
            fprintf(stderr, "out of memory\n");
            rc = -1;
        } else memcpy(cell[t], src[t], len[t] * sizeof(_Float16));
    }
    for (uint32_t t = 0; t < pos && !rc; t++) {
        magma_batch *b = magma_batch_begin(e->gpu);
        if (!b) {
            fprintf(stderr, "out of memory\n");
            rc = -1;
            break;
        }
        const int rc_mtp = magma_fwd_mtp(e->f, b, t ? hs + (size_t)(t - 1) * hl : NULL, tok[t], t, err, sizeof err);
        const int rc_end = magma_batch_end(b, end_err, sizeof end_err);
        if (rc_mtp || rc_end) {
            fprintf(stderr, "draft at position %u: %s\n", t, rc_mtp ? err : end_err);
            rc = -1;
        }
    }
    if (!rc && (magma_fwd_mixer_state(e->f, L, &s, err, sizeof err) != 0 ||
                (q4 && magma_fwd_qsa_state(e->f, L, &q) != 0)))
        rc = -1;
    if (!rc) {
        const _Float16 *draft[4] = {s.k, s.v, q.raw, q.pooled};
        const uint64_t row[4] = {kv, kv, ik, ik};
        const char *name[4] = {"keys", "values", "indexer keys", "pooled keys"};
        printf("the draft's cells of %u prompt tokens, batched in %.1f s, and %u decoded in steps of %u kept %u down to 1 "
               "in turn, in %.1f s, against one draft at a time on the same states in %.1f s: ",
               n, t1 - t0, pos - n, S, S, t2 - t1, now() - t2);
        for (int t = 0; t < 4; t++) {
            if (!len[t]) continue;
            uint64_t first;
            const uint64_t d = diff_rows(draft[t], cell[t], len[t] / row[t], row[t], &first);
            printf("%s%s %llu of %llu halves differ", t ? ", " : "", name[t], (unsigned long long)d,
                   (unsigned long long)len[t]);
            if (d) {
                printf(" (from %s %llu)", t == 3 ? "pool" : t == 2 ? "ring row" : "position", (unsigned long long)first);
                rc = 1;
            }
        }
        printf("\n");
        if (rc) fprintf(stderr, "the MTP cells of the batched prompt or the steps differ from the drafts'\n");
    }
    for (int t = 0; t < 4; t++) free(cell[t]);
    free(hs);
    free(tok);
    return rc;
}

// magma mtpcheck: the GPU's MTP draft (magma_fwd_mtp) against the CPU reference's
// (magma_ref_mtp, its attention rounded to f16 as the GPU's) at every position of the prompt in the ids
// file and of n_gen greedy tokens after it, both fed the GPU trunk's hidden state of the position
// before, so that the comparison holds the MTP layer alone. Per position: the two drafts' picks, the
// relative L2 error of the GPU's logits and normed state against the reference's, and whether the
// draft names the trunk's pick, which is upstream's greedy acceptance with one drafted token. Then the
// draft cells of a batched prompt and of kept steps against the drafts' (mtp_cells_check). Exit 1 when a logit error passes
// MTPCHECK_MAX_ERR, the picks of the two drafts differ or a cell differs. Qwen4's indexer hides pools only
// from position 2,051, one at first and about half at 4K: a defect of the sparse draft needs that depth.
#define MTPCHECK_MAX_ERR 1e-2  // an IQ2_S layer's f32 sums differ about 1e-3; a wiring defect, order 1
static int cmd_mtpcheck(const char *path, const char *ids_path, uint32_t n_gen) {
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids == 0 || n_gen == 0) {
        fprintf(stderr, "%s: %u tokens, and %u to generate: the check needs one of each\n", ids_path, n_ids, n_gen);
        free(ids);
        return 1;
    }
    const uint32_t n_ctx = n_ids + n_gen;
    engine e;
    open_step = MAGMA_FWD_MAX_STEP;  // mtp_cells_check's steps
    const int opened = engine_open(&e, path, n_ctx);
    open_step = 0;
    if (opened != 0) {
        free(ids);
        return 1;
    }
    char err[512], end_err[512];
    const uint32_t nv = e.m.hp.n_vocab, n = magma_hidden_len(&e.m.hp);
    float *gpu_logits = malloc((size_t)nv * sizeof(float)), *ref_logits = malloc((size_t)nv * sizeof(float)),
          *h = calloc(n, sizeof(float)), *ref_h = malloc((size_t)n * sizeof(float));
    int ok = gpu_logits && ref_logits && h && ref_h;
    if (!ok) fprintf(stderr, "out of memory\n");
    magma_ref *r = ok ? magma_ref_new(&e.m, n_ctx, err, sizeof err) : NULL;
    if (ok && !r) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    if (r) magma_ref_set_f16_attention(r, 1);
    const uint64_t held = magma_gpu_allocated(e.gpu);
    if (ok && magma_fwd_set_mtp(e.f, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    if (ok) {
        fprintf(stderr, "MTP draft: Metal %+.3f GB; ", ((double)magma_gpu_allocated(e.gpu) - (double)held) / 1e9);
        print_held(&e, "");
        fprintf(stderr, "\n");
    }
    double worst = 0, worst_h = 0, sum = 0;
    uint32_t n_pos = 0, pick_diff = 0, agree[2] = {0}, drafts[2] = {0};
    uint32_t token = ids[0];
    const double t0 = now();
    for (uint32_t i = 0; ok && i + 1 < n_ctx; i++) {
        magma_batch *b = magma_batch_begin(e.gpu);
        if (!b) {
            fprintf(stderr, "out of memory\n");
            ok = 0;
            break;
        }
        const int rc = magma_fwd_mtp(e.f, b, i ? h : NULL, token, i, err, sizeof err);
        const int rc_end = magma_batch_end(b, end_err, sizeof end_err);
        if (rc || rc_end) {
            fprintf(stderr, "position %u: %s\n", i, rc ? err : end_err);
            ok = 0;
            break;
        }
        memcpy(gpu_logits, magma_fwd_mtp_logits(e.f), (size_t)nv * sizeof(float));
        const uint32_t gpu_pick = magma_fwd_mtp_best(e.f);
        if (magma_ref_mtp(r, h, token, i, ref_logits, ref_h, err, sizeof err) != 0) {
            fprintf(stderr, "position %u: %s\n", i, err);
            ok = 0;
            break;
        }
        const uint32_t ref_pick = magma_argmax(ref_logits, nv);
        const double rel = rel_l2(gpu_logits, ref_logits, nv), rel_h = rel_l2(magma_fwd_mtp_hidden(e.f), ref_h, n);
        if (engine_step(&e, token, i, 0) != 0) {
            ok = 0;
            break;
        }
        const uint32_t trunk = magma_fwd_best(e.f);
        memcpy(h, magma_fwd_hidden(e.f), (size_t)n * sizeof(float));
        const int gen = i >= n_ids;
        drafts[gen]++;
        agree[gen] += gpu_pick == trunk;
        pick_diff += gpu_pick != ref_pick;
        worst = rel > worst ? rel : worst;
        worst_h = rel_h > worst_h ? rel_h : worst_h;
        sum += rel;
        n_pos++;
        printf("position %u token %u: draft %u, reference %u, trunk %u; relative error of the logits %.2e, of the "
               "state %.2e\n",
               i, token, gpu_pick, ref_pick, trunk, rel, rel_h);
        token = i + 1 < n_ids ? ids[i + 1] : trunk;
    }
    if (ok) {
        printf("%u positions in %.1f s; logits' relative error: worst %.2e, mean %.2e; state's worst %.2e; picks "
               "differing from the reference: %u\n",
               n_pos, now() - t0, worst, sum / n_pos, worst_h, pick_diff);
        printf("GPU drafts agreeing with the trunk: prompt %u of %u, generated %u of %u (%.1f%%)\n", agree[0],
               drafts[0], agree[1], drafts[1], drafts[1] ? 100.0 * agree[1] / drafts[1] : 0.0);
        if (worst > MTPCHECK_MAX_ERR || pick_diff) {
            fprintf(stderr, "the GPU's draft differs from the reference's: worst error %.2e (bound %.0e), %u picks\n",
                    worst, MTPCHECK_MAX_ERR, pick_diff);
            ok = 0;
        }
    }
    if (ok && mtp_cells_check(&e, ids, n_ids, n_gen) != 0) ok = 0;
    magma_ref_free(r);
    free(gpu_logits);
    free(ref_logits);
    free(h);
    free(ref_h);
    free(ids);
    engine_close(&e);
    return ok ? 0 : 1;
}

// magma dflashcheck: the GPU's DFlash 2 draft (magma_dflash_draft) against
// the CPU reference's (magma_dfref_draft: double over the same dequantized weights, the keys and
// values rounded to f16 as cached), both reading the target's captures the drafter's debug table
// holds. The prompt in the ids file goes in batched, its context rows committed per micro-batch; the
// draft after it is checked; then the anchor and the 7 proposals go through a verify step, the
// matching prefix is kept (magma_fwd_step_keep), and the draft after it, whose context ends with the
// step's kept rows, is checked too. Per draft and row: the relative L2 error of the logits and of
// the selector's row, the two top-1 picks; then the two proposal chains. A reference with a planted
// wiring defect (query head h on key head h % n_head_kv) must fail the bound, or the check is blind.
// The vocabulary subsets too: the rule on made-up tokens (dflash_vocab_check), and at each anchor a
// draft over each subset against the whole one's rows bit for bit (dflash_subset_check).
// Then the draft's cost at the last anchor, by kernel and grid (dflash_kernel_times), over the
// whole vocabulary and over the narrowest subset.
// Exit 1 when an error passes DFCHECK_MAX_ERR, the chains differ or the planted defect passes.
#define DFCHECK_MAX_ERR 1e-2  // the drafter's f32 sums against double, order 1e-3; a wiring defect, order 1
#define DFCHECK_TIMED 16      // drafts priced by wall time, then as many timed per dispatch

// A draft vocabulary in words, for a report line.
static void vocab_name(const magma_dflash *d, magma_df_vocab v, char *out, size_t len) {
    uint32_t n_list = 0;
    magma_dflash_listed(d, &n_list);
    if (v.listed) snprintf(out, len, "the %u listed tokens", n_list);
    else snprintf(out, len, "the tokens below %u and from %u", v.lead, v.trail);
}

// The draft's cost at (anchor, pos) over v after the check: DFCHECK_TIMED drafts, each a batch of
// its own, priced by wall time and their proposals' chain on the host apart, then as many with each
// dispatch timed on the GPU, by kernel and grid. A draft again at the same position writes the same
// block over the same context, so the repeats leave the drafter as one draft would. Returns 0, or
// -1 with the reason printed.
static int dflash_kernel_times(engine *e, magma_dflash *d, uint32_t anchor, uint32_t pos, magma_df_vocab v) {
    char err[512], end_err[512];
    double wall = 0, chain = 0;
    uint64_t timed = 0;
    int ok = 1;
    for (uint32_t k = 0; ok && k < 2; k++) {
        if (k == 1 && magma_gpu_time_dispatches(e->gpu, 1, err, sizeof err) != 0) {
            fprintf(stderr, "dispatch timing: %s\n", err);
            return -1;
        }
        for (uint32_t i = 0; ok && i < DFCHECK_TIMED; i++) {
            magma_batch *b = magma_batch_begin(e->gpu);
            if (!b) {
                fprintf(stderr, "out of memory\n");
                ok = 0;
                break;
            }
            const uint64_t d0 = magma_gpu_dispatches(e->gpu);
            const double t0 = now();
            const int rc = magma_dflash_draft(d, b, anchor, pos, v, err, sizeof err);
            const int rc_end = magma_batch_end(b, end_err, sizeof end_err);
            if (k == 0) {
                const double t1 = now();
                uint32_t p[MAGMA_DF_BLOCK - 1];
                if (!rc && !rc_end) magma_dflash_propose(d, p, NULL);
                wall += t1 - t0;
                chain += now() - t1;
            } else
                timed += magma_gpu_dispatches(e->gpu) - d0;
            if (rc || rc_end) {
                fprintf(stderr, "the timed draft at position %u: %s\n", pos, rc ? err : end_err);
                ok = 0;
            }
        }
        if (k == 1 && magma_gpu_time_dispatches(e->gpu, 0, err, sizeof err) != 0) {
            fprintf(stderr, "dispatch timing: %s\n", err);
            ok = 0;
        }
    }
    static magma_kernel_time t[MAGMA_TIMING_KEYS];
    uint64_t bad = 0, calls = 0;
    double rate = 0, total = 0;
    const uint32_t n_t = magma_gpu_kernel_times(e->gpu, t, &bad, &rate);
    if (!ok) return -1;
    for (uint32_t i = 0; i < n_t; i++) {
        calls += t[i].calls;
        total += t[i].seconds;
    }
    // Every timed dispatch is counted once, as a call or as an invalid stamp.
    if (n_t == 0 || calls + bad != timed) {
        fprintf(stderr, "dispatch timing: %llu calls and %llu invalid stamps for %llu dispatches\n",
                (unsigned long long)calls, (unsigned long long)bad, (unsigned long long)timed);
        return -1;
    }
    qsort(t, n_t, sizeof t[0], cmp_kernel_time);
    char over[96];
    vocab_name(d, v, over, sizeof over);
    printf("%u drafts at position %u over %s: wall time %.3f ms a draft, then %.3f ms "
           "of chain on the host; %.1f dispatches a draft, their timed GPU time %.3f ms; %llu invalid stamps\n",
           DFCHECK_TIMED, pos, over, wall / DFCHECK_TIMED * 1e3, chain / DFCHECK_TIMED * 1e3,
           (double)timed / DFCHECK_TIMED, total / DFCHECK_TIMED * 1e3, (unsigned long long)bad);
    printf("by kernel and grid, per draft: GPU time, share of the timed total, calls, time a call\n");
    print_kernel_times(t, n_t, total, DFCHECK_TIMED, 1);
    return 0;
}
// The draft over each of the drafter's subsets at (anchor, pos), after the whole vocabulary's draft
// there, whose logits whole_l holds and proposals whole_p: its logits must be the whole head's rows
// of its tokens bit for bit (the same comparison one token off must fail, or it is blind), and its
// proposals the chain over those rows. pack is scratch of whole_l's size. Prints a line a subset;
// returns how many subsets failed, or -1 when a draft failed (the reason printed).
static int dflash_subset_check(engine *e, magma_dflash *d, uint32_t anchor, uint32_t pos, const float *whole_l,
                               const uint32_t *whole_p, float *pack) {
    char err[512], end_err[512];
    const uint32_t V = magma_dflash_hparams(d)->n_vocab, B = MAGMA_DF_BLOCK;
    int fails = 0;
    uint32_t n_list = 0;
    const uint32_t *list = magma_dflash_listed(d, &n_list);
    for (uint32_t s = 0; s < magma_dflash_subsets(d); s++) {
        const magma_df_vocab v = magma_dflash_subset(d, s);
        const uint32_t lead = v.listed ? 0 : v.lead, tail = v.listed ? 0 : V - v.trail;
        magma_batch *b = magma_batch_begin(e->gpu);
        if (!b) {
            fprintf(stderr, "out of memory\n");
            return -1;
        }
        const double t0 = now();
        const int rc = magma_dflash_draft(d, b, anchor, pos, v, err, sizeof err);
        const int rc_end = magma_batch_end(b, end_err, sizeof end_err);
        const double t_gpu = now() - t0;
        if (rc || rc_end) {
            fprintf(stderr, "the draft over subset %u at position %u: %s\n", s, pos, rc ? err : end_err);
            return -1;
        }
        const float *gl, *gs;
        magma_dflash_debug_draft(d, &gl, &gs);
        uint32_t gp[MAGMA_DF_BLOCK - 1], cp[MAGMA_DF_BLOCK - 1];
        magma_dflash_propose(d, gp, NULL);
        // The whole draft's rows of v's tokens, laid out as a draft over v's.
        for (uint32_t p = 0; p + 1 < B; p++) {
            const float *w = whole_l + (uint64_t)p * V;
            if (v.listed) {
                float *to = pack + (uint64_t)p * n_list;
                for (uint32_t i = 0; i < n_list; i++) to[i] = w[list[i]];
                continue;
            }
            memcpy(pack + (uint64_t)p * lead, w, (size_t)lead * sizeof(float));
            memcpy(pack + (uint64_t)(B - 1) * lead + (uint64_t)p * tail, w + v.trail, (size_t)tail * sizeof(float));
        }
        const uint64_t n = (uint64_t)(B - 1) * (v.listed ? n_list : lead + tail);
        uint64_t differ = 0, off = 0;
        for (uint64_t i = 0; i < n; i++) differ += memcmp(gl + i, pack + i, sizeof(float)) != 0;
        // one token off: each token's value against the whole head's for the token after it
        if (v.listed) {
            for (uint32_t i = 0; i < n_list; i++)
                off += list[i] + 1 < V && memcmp(gl + i, whole_l + list[i] + 1, sizeof(float)) != 0;
        } else
            for (uint64_t i = 0; i + 1 < (uint64_t)lead; i++) off += memcmp(gl + i, whole_l + i + 1, sizeof(float)) != 0;
        magma_dflash_chain(d, anchor, v, pack, gs, 0, NULL, 0, cp, NULL, NULL);
        uint32_t chain = 0, moved = 0;
        for (uint32_t p = 0; p + 1 < B; p++) {
            chain += gp[p] != cp[p];
            moved += gp[p] != whole_p[p];
        }
        char over[96];
        vocab_name(d, v, over, sizeof over);
        printf("  subset %u, %s: GPU %.1f ms; logits differing from the whole head's %llu "
               "of %llu, one token off %llu; proposals differing from the chain over those rows %u, from the whole "
               "vocabulary's %u\n",
               s, over, t_gpu * 1e3, (unsigned long long)differ, (unsigned long long)n,
               (unsigned long long)off, chain, moved);
        fails += differ != 0 || off == 0 || chain != 0;
    }
    return fails;
}

// magma_dflash_vocab on made-up tokens against the rule: with three subsets, the narrow range at s 0,
// the listed tokens at 1, the wider range at 2, the whole vocabulary at 3. The tokens are found in
// the drafter's own list: one in every subset, one of the wider range alone (CJK), one listed and
// past both ranges, one in no subset. The cases at the window's edge (a token out of the narrow
// subset 63 and 64 places back) catch a window off by one, and the last ones a subset taken for
// the anchor alone or for the tokens before it alone. Prints the failures; returns how many.
static int dflash_vocab_check(magma_dflash *d) {
    if (magma_dflash_subsets(d) != 3) return 0;
    const magma_df_vocab nar = magma_dflash_subset(d, 0), wide = magma_dflash_subset(d, 2);
    const uint32_t V = magma_dflash_hparams(d)->n_vocab, N = 100, none = UINT32_MAX;
    uint32_t n_list = 0, in = none, cjk = none, high = none, out = none, special = none;
    const uint32_t *list = magma_dflash_listed(d, &n_list);
    if (!magma_dflash_subset(d, 1).listed || nar.listed || wide.listed) {
        fprintf(stderr, "the draft's vocabulary: the subsets are not a range, the list and a range\n");
        return 1;
    }
    // the list ascends: a token is listed when the walk meets it
    for (uint32_t t = 0, i = 0; t < V; t++) {
        while (i < n_list && list[i] < t) i++;
        const int listed = i < n_list && list[i] == t;
        if (listed && t < nar.lead && t >= 1000 && in == none) in = t;
        if (!listed && t >= nar.lead && t < wide.lead && cjk == none) cjk = t;
        if (listed && t >= wide.lead && t < wide.trail && high == none) high = t;
        if (!listed && t >= wide.lead && t < wide.trail && out == none) out = t;
        if (listed && t >= wide.trail && special == none) special = t;
    }
    if (in == none || cjk == none || high == none || out == none || special == none) {
        fprintf(stderr, "the draft's vocabulary: no token of a kind the cases need (%u %u %u %u %u)\n", in, cjk, high,
                out, special);
        return 1;
    }
    uint32_t t[100];
    struct {
        uint32_t at, token, n, anchor, want;
        const char *what;
    } c[] = {
        {N, 0, N, in, 0, "every token narrow"},
        {N - 63, cjk, N, in, 2, "a CJK token 63 places back"},
        {N - 64, cjk, N, in, 0, "a CJK token 64 places back"},
        {N - 63, high, N, in, 1, "a listed token past the ranges 63 places back"},
        {N - 64, high, N, in, 0, "a listed token past the ranges 64 places back"},
        {N - 1, out, N, in, 3, "a token of no subset just before"},
        {N, 0, N, special, 0, "a special token as the anchor"},
        {N, 0, N, cjk, 2, "a CJK anchor"},
        {N, 0, N, high, 1, "a listed anchor past the ranges"},
        {N, 0, N, out, 3, "an anchor of no subset"},
        {N, 0, 10, in, 0, "ten narrow tokens"},
        {0, cjk, 10, in, 2, "ten tokens, the first CJK"},
        {0, high, 10, in, 1, "ten tokens, the first listed and past the ranges"},
        {N, 0, 0, in, 0, "no tokens before"},
        {N - 1, cjk, N, high, 3, "a CJK token before a listed anchor past the ranges"},
        {N - 1, high, N, cjk, 3, "a listed token past the ranges before a CJK anchor"},
    };
    int fails = 0;
    for (size_t i = 0; i < sizeof c / sizeof c[0]; i++) {
        for (uint32_t j = 0; j < N; j++) t[j] = in;
        if (c[i].at < N) t[c[i].at] = c[i].token;
        const uint32_t got = magma_dflash_vocab(d, t, c[i].n, c[i].anchor);
        if (got != c[i].want) {
            fprintf(stderr, "the draft's vocabulary, %s: subset %u, the rule's %u\n", c[i].what, got, c[i].want);
            fails++;
        }
    }
    // with the listed subset passed by, the rule is the two ranges': the listed cases turn whole
    magma_dflash_use_listed(d, 0);
    for (uint32_t j = 0; j < N; j++) t[j] = in;
    t[N - 1] = high;
    const uint32_t off = magma_dflash_vocab(d, t, N, in), off_cjk = magma_dflash_vocab(d, t, N - 1, cjk);
    magma_dflash_use_listed(d, 1);
    if (off != 3 || off_cjk != 2) {
        fprintf(stderr, "the draft's vocabulary with the listed subset off: subsets %u and %u, the rule's 3 and 2\n",
                off, off_cjk);
        fails++;
    }
    printf("the draft's vocabulary rule: %zu cases, %d failing; tokens %u, %u, %u, %u, %u; %u listed of %u\n",
           sizeof c / sizeof c[0] + 1, fails, in, cjk, high, out, special, n_list, V);
    return fails;
}

static int cmd_dflashcheck(const char *path, const char *draft_path, const char *ids_path) {
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids == 0) {
        fprintf(stderr, "%s: no tokens\n", ids_path);
        free(ids);
        return 1;
    }
    const uint32_t B = MAGMA_DF_BLOCK, n_ctx = n_ids + 2 * B;
    engine e;
    open_step = MAGMA_FWD_MAX_STEP;  // the verify step
    const int opened = engine_open(&e, path, n_ctx);
    open_step = 0;
    if (opened != 0) {
        free(ids);
        return 1;
    }
    char err[512], end_err[512];
    const uint64_t held = magma_gpu_allocated(e.gpu);
    magma_dflash *d = magma_dflash_open(e.gpu, draft_path, &e.m, magma_fwd_output_arg(e.f), err, sizeof err);
    int ok = d && magma_dflash_debug(d, n_ctx, err, sizeof err) == 0;
    if (!ok) fprintf(stderr, "%s\n", err);
    const magma_dflash_hp *h = d ? magma_dflash_hparams(d) : NULL;
    const uint64_t V = h ? h->n_vocab : 0, R = h ? h->sel_rank : 0;
    float *ref_l = malloc((B - 1) * V * sizeof(float) + 1), *ref_s = malloc((B - 1) * R * sizeof(float) + 1),
          *bad_l = malloc((B - 1) * V * sizeof(float) + 1), *bad_s = malloc((B - 1) * R * sizeof(float) + 1),
          *whole_l = malloc((B - 1) * V * sizeof(float) + 1), *pack = malloc((B - 1) * V * sizeof(float) + 1);
    if (ok && !(ref_l && ref_s && bad_l && bad_s && whole_l && pack)) {
        fprintf(stderr, "out of memory\n");
        ok = 0;
    }
    const magma_df_vocab whole = {(uint32_t)V, (uint32_t)V, 0};
    int sub_fails = ok ? dflash_vocab_check(d) : 0;
    if (ok) {
        fprintf(stderr, "drafter: %.3f GB of weights and buffers, Metal %+.3f GB\n", magma_dflash_bytes(d) / 1e9,
                ((double)magma_gpu_allocated(e.gpu) - (double)held) / 1e9);
        char err[512];
        if (magma_fwd_set_dflash(e.f, d, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
        }
    }
    if (ok && engine_prompt(&e, ids, n_ids, 0) != 0) ok = 0;
    uint32_t anchor = ok ? magma_fwd_best(e.f) : 0, pos = n_ids;
    double worst = 0, worst_bad = INFINITY;
    uint32_t chain_diff = 0;
    for (int round = 0; ok && round < 2; round++) {
        magma_batch *b = magma_batch_begin(e.gpu);
        if (!b) {
            fprintf(stderr, "out of memory\n");
            ok = 0;
            break;
        }
        const double t0 = now();
        const int rc = magma_dflash_draft(d, b, anchor, pos, whole, err, sizeof err);
        const int rc_end = magma_batch_end(b, end_err, sizeof end_err);
        const double t_gpu = now() - t0;
        if (rc || rc_end) {
            fprintf(stderr, "the draft at position %u: %s\n", pos, rc ? err : end_err);
            ok = 0;
            break;
        }
        uint32_t first, n_c, n_held, gp[MAGMA_DF_BLOCK - 1], rp[MAGMA_DF_BLOCK - 1];
        magma_dflash_context(d, &first, &n_c, &n_held);
        const float *gl, *gs;
        magma_dflash_debug_draft(d, &gl, &gs);
        magma_dflash_propose(d, gp, NULL);
        const double t1 = now();
        if (magma_dfref_draft(d, &e.m, first, n_c, anchor, 0, ref_l, ref_s, err, sizeof err) != 0 ||
            magma_dfref_draft(d, &e.m, first, n_c, anchor, 1, bad_l, bad_s, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
            break;
        }
        magma_dflash_chain(d, anchor, whole, ref_l, ref_s, 0, NULL, 0, rp, NULL, NULL);
        printf("draft %d at position %u, anchor %u, context [%u, %u): GPU %.1f ms, references %.1f s\n", round, pos,
               anchor, first, n_c, t_gpu * 1e3, now() - t1);
        double bad = 0;
        for (uint32_t p = 0; p + 1 < B; p++) {
            const double el = rel_l2(gl + p * V, ref_l + p * V, V), es = rel_l2(gs + p * R, ref_s + p * R, R),
                         bl = rel_l2(gl + p * V, bad_l + p * V, V);
            worst = el > worst ? el : worst;
            worst = es > worst ? es : worst;
            bad = bl > bad ? bl : bad;
            printf("  row %u: logits %.2e, selector %.2e, planted defect %.2e; top-1 GPU %u, reference %u; chain GPU "
                   "%u, reference %u\n",
                   p + 1, el, es, bl, magma_argmax(gl + p * V, (uint32_t)V), magma_argmax(ref_l + p * V, (uint32_t)V),
                   gp[p], rp[p]);
            chain_diff += gp[p] != rp[p];
        }
        worst_bad = bad < worst_bad ? bad : worst_bad;
        // The subsets' drafts at the same anchor, against this one's rows; gl is overwritten by them.
        memcpy(whole_l, gl, (size_t)(B - 1) * V * sizeof(float));
        const int sf = dflash_subset_check(&e, d, anchor, pos, whole_l, gp, pack);
        if (sf < 0) {
            ok = 0;
            break;
        }
        sub_fails += sf;
        // The verify step: the anchor and the proposals, the prefix the target agrees with kept.
        uint32_t step[MAGMA_DF_BLOCK] = {anchor};
        memcpy(step + 1, gp, sizeof gp);
        if (engine_steps(&e, step, B, pos) != 0) {
            ok = 0;
            break;
        }
        uint32_t a = 0;
        while (a + 1 < B && gp[a] == magma_fwd_step_best(e.f, a)) a++;
        const uint32_t next = magma_fwd_step_best(e.f, a);
        if (engine_keep(&e, a + 1, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
            break;
        }
        printf("  verify: %u of %u proposals accepted, next anchor %u at position %u\n", a, B - 1, next, pos + a + 1);
        anchor = next;
        pos += a + 1;
    }
    if (ok) {
        printf("worst relative error %.2e (bound %.0e), chain tokens differing %u; the planted defect's least worst "
               "error %.2e\n",
               worst, DFCHECK_MAX_ERR, chain_diff, worst_bad);
        if (worst > DFCHECK_MAX_ERR || chain_diff) {
            fprintf(stderr, "the GPU's draft differs from the reference's\n");
            ok = 0;
        }
        if (worst_bad <= DFCHECK_MAX_ERR) {
            fprintf(stderr, "the planted defect passes the bound: the check is blind\n");
            ok = 0;
        }
        if (sub_fails) {
            fprintf(stderr, "the drafts over a subset of the vocabulary fail %d checks\n", sub_fails);
            ok = 0;
        }
    }
    if (ok && dflash_kernel_times(&e, d, anchor, pos, whole) != 0) ok = 0;
    for (uint32_t s = 0; ok && d && s < magma_dflash_subsets(d); s++)
        if (dflash_kernel_times(&e, d, anchor, pos, magma_dflash_subset(d, s)) != 0) ok = 0;
    if (d) magma_fwd_set_dflash(e.f, NULL, NULL, 0);  // unsetting never fails
    magma_dflash_close(d);
    free(ref_l);
    free(ref_s);
    free(bad_l);
    free(bad_s);
    free(whole_l);
    free(pack);
    free(ids);
    engine_close(&e);
    return ok ? 0 : 1;
}

// magma stepcheck: speculative steps (magma_fwd_steps, magma_fwd_step_keep) against the
// same tokens one at a time. For each prefix, a batched prompt then the ops below, run twice from
// a reset: first as steps, then one token at a time, a step's n tokens decoded from a checkpoint
// that is then restored and its kept tokens decoded again. Every token's logits and pick of the
// two runs must agree bit for bit. Each op takes n fresh tokens of the ids file
// while the position advances by its kept count, so the next op writes other tokens over the
// rejected positions; a single token after a step keeping one reads the rejected cells only if
// magma_fwd_step_keep left them visible. In the fast mode, whose shared experts round by the step's
// tokens, the picks alone must agree. With a cache that lacks experts both runs stream, a step
// loading the union of its tokens' experts; the steps run first, so that they find the experts of
// their tokens uncached rather than left by the other run. Prints per op the differing values and the wall times,
// exit 1 on one that must not be.
#define STEPCHECK_CTX 2112
// The queue's check: from each prefix, QUEUECHECK_N tokens teacher-forced one at a
// time through engine_step with the queue off, then through engine_step_queued, logits and picks
// compared bit for bit. The queued run goes in parts: the last step of each queues nothing, so the
// next part starts from a forward encoded at once, and one plain engine_step, its head published,
// sits between two queued parts. Prefixes as stepcheck's: crossing a block of 32; past 2048, the
// long kernels and qwen4exp's first sparse position, 2051.
#define QUEUECHECK_N 40
static int cmd_queuecheck(const char *path, const char *ids_path) {
    static const uint32_t prefixes[] = {29, 2045};
    static const uint32_t parts[] = {17, 1, 22};  // queued, plain, queued
    enum { N_PREFIX = sizeof prefixes / sizeof prefixes[0], N_PARTS = sizeof parts / sizeof parts[0] };
    _Static_assert(17 + 1 + 22 == QUEUECHECK_N, "queuecheck's parts cover its tokens");
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids < prefixes[N_PREFIX - 1] + QUEUECHECK_N) {
        fprintf(stderr, "%s: %u tokens, the check needs %u\n", ids_path, n_ids, prefixes[N_PREFIX - 1] + QUEUECHECK_N);
        free(ids);
        return 1;
    }
    engine e;
    if (engine_open(&e, path, STEPCHECK_CTX) != 0) {
        free(ids);
        return 1;
    }
    char err[512];
    const uint32_t nv = e.m.hp.n_vocab, n = QUEUECHECK_N;
    float *ref = malloc((size_t)n * nv * sizeof *ref), *got = malloc((size_t)n * nv * sizeof *got);
    uint32_t ref_pick[QUEUECHECK_N], got_pick[QUEUECHECK_N];
    int ok = ref && got;
    if (!ok) fprintf(stderr, "out of memory\n");
    if (ok && magma_fwd_set_queue(e.f, 1, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    if (ok && !magma_fwd_can_queue(e.f)) {
        fprintf(stderr, "the forward cannot queue (magma_fwd_can_queue)\n");
        ok = 0;
    }
    ok = ok && magma_fwd_set_queue(e.f, 0, NULL, 0) == 0;
    ok = ok && engine_step(&e, ids[0], 0, 0) == 0;  // builds the pipelines
    uint64_t n_diff = 0, n_pick_diff = 0, n_checked = 0;
    double t_ref = 0, t_got = 0;
    for (size_t pi = 0; ok && pi < N_PREFIX; pi++) {
        const uint32_t P = prefixes[pi];
        magma_fwd_reset(e.f);
        ok = engine_prompt(&e, ids, P, 0) == 0;
        double t0 = now();
        for (uint32_t t = 0; ok && t < n; t++) {
            ok = engine_step(&e, ids[P + t], P + t, 0) == 0;
            if (ok) memcpy(ref + (size_t)t * nv, magma_fwd_logits(e.f), (size_t)nv * sizeof *ref);
            if (ok) ref_pick[t] = magma_fwd_best(e.f);
        }
        t_ref += now() - t0;
        magma_fwd_reset(e.f);
        ok = ok && engine_prompt(&e, ids, P, 0) == 0;
        if (ok && magma_fwd_set_queue(e.f, 1, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
        }
        e.queue = ok;
        t0 = now();
        uint32_t t = 0;
        for (uint32_t k = 0; ok && k < N_PARTS; k++)
            for (uint32_t i = 0; ok && i < parts[k]; i++, t++) {
                ok = (k % 2 ? engine_step(&e, ids[P + t], P + t, 0)
                            : engine_step_queued(&e, ids[P + t], P + t, parts[k] - i)) == 0;
                if (ok) memcpy(got + (size_t)t * nv, magma_fwd_logits(e.f), (size_t)nv * sizeof *got);
                if (ok) got_pick[t] = magma_fwd_best(e.f);
            }
        ok = ok && engine_settle(&e) == 0;
        t_got += now() - t0;
        if (!ok) engine_queue_drop(&e);
        e.queue = 0;
        if (magma_fwd_set_queue(e.f, 0, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            ok = 0;
        }
        // Control: the first two tokens' logits differ.
        if (ok && count_diff(ref, ref + nv, nv) == 0) {
            fprintf(stderr, "control: the first two tokens' logits are equal\n");
            ok = 0;
        }
        uint64_t d = 0, dp = 0;
        for (uint32_t u = 0; ok && u < n; u++) {
            const uint64_t du = count_diff(got + (size_t)u * nv, ref + (size_t)u * nv, nv);
            if (du && !d) printf("prefix %u: position %u is the first whose logits differ\n", P, P + u);
            d += du;
            dp += got_pick[u] != ref_pick[u];
        }
        if (ok)
            printf("prefix %u: %u tokens, %llu of %llu logits and %llu of %u picks differ\n", P, n,
                   (unsigned long long)d, (unsigned long long)n * nv, (unsigned long long)dp, n);
        n_diff += d;
        n_pick_diff += dp;
        n_checked += (uint64_t)n * nv;
    }
    if (ok) {
        printf("%llu of %llu logits and %llu picks differ\n", (unsigned long long)n_diff,
               (unsigned long long)n_checked, (unsigned long long)n_pick_diff);
        printf("%.2f ms a token queued, %.2f ms plain (wall, %u tokens each)\n", t_got / (N_PREFIX * n) * 1e3,
               t_ref / (N_PREFIX * n) * 1e3, (unsigned)(N_PREFIX * n));
    }
    free(got);
    free(ref);
    free(ids);
    engine_close(&e);
    return ok && n_diff == 0 && n_pick_diff == 0 ? 0 : 1;
}

static int cmd_stepcheck(const char *path, const char *ids_path) {
    // Crossing a block of 32; past 2048, the long kernels; steps across qwen4exp's first sparse
    // position, 2051, whose earlier tokens attend densely.
    static const uint32_t prefixes[] = {29, 2045, 2048};
    enum { N_PREFIX = sizeof prefixes / sizeof prefixes[0] };
    static const struct {
        uint32_t n, keep;
    } ops[] = {{4, 2}, {4, 1}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {3, 1}, {1, 1}, {2, 1},
               {8, 3}, {5, 5}, {8, 8}, {6, 1}, {7, 7}, {8, 1}};
    _Static_assert(MAGMA_FWD_MAX_STEP >= 8, "stepcheck's ops take steps of up to 8 tokens");
    enum { N_OPS = sizeof ops / sizeof ops[0] };
    uint32_t n_ids, n_src = 0;
    for (int o = 0; o < N_OPS; o++) n_src += ops[o].n;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids < prefixes[N_PREFIX - 1] + n_src) {
        fprintf(stderr, "%s: %u tokens, the check needs %u\n", ids_path, n_ids, prefixes[N_PREFIX - 1] + n_src);
        free(ids);
        return 1;
    }
    engine e;
    if (engine_open(&e, path, STEPCHECK_CTX) != 0) {
        free(ids);
        return 1;
    }
    char err[512];
    const uint32_t nv = e.m.hp.n_vocab;
    float *ref = malloc((size_t)n_src * nv * sizeof *ref), *got = malloc((size_t)n_src * nv * sizeof *got),
          *last = malloc((size_t)nv * sizeof *last);
    uint32_t *ref_pick = malloc(n_src * sizeof *ref_pick), *got_pick = malloc(n_src * sizeof *got_pick);
    magma_fwd_checkpoint *c = magma_fwd_checkpoint_new(e.f);
    int ok = ref && got && last && ref_pick && got_pick && c;
    if (!ok) fprintf(stderr, "out of memory\n");
    const uint64_t held = magma_gpu_allocated(e.gpu);
    if (ok && magma_fwd_set_step(e.f, MAGMA_FWD_MAX_STEP, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    if (ok) {
        fprintf(stderr, "steps of up to %u tokens: Metal %+.3f GB; ", magma_fwd_max_step(e.f),
                ((double)magma_gpu_allocated(e.gpu) - (double)held) / 1e9);
        print_held(&e, "");
        fprintf(stderr, "\n");
    }
    // One token and one step before the checks build the pipelines.
    ok = ok && engine_step(&e, ids[0], 0, 0) == 0 && engine_steps(&e, ids + 1, MAGMA_FWD_MAX_STEP, 1) == 0;
    uint64_t n_diff = 0, n_pick_diff = 0, n_checked = 0;
    double t_alone[MAGMA_FWD_MAX_STEP + 1] = {0}, t_step[MAGMA_FWD_MAX_STEP + 1] = {0}, op_ms[N_OPS];
    uint32_t n_timed[MAGMA_FWD_MAX_STEP + 1] = {0};
    for (size_t pi = 0; ok && pi < N_PREFIX; pi++) {
        const uint32_t P = prefixes[pi];
        // First run: steps.
        magma_fwd_reset(e.f);
        ok = engine_prompt(&e, ids, P, 0) == 0;
        if (ok) memcpy(last, magma_fwd_logits(e.f), (size_t)nv * sizeof *last);
        uint32_t pos = P, src = P, r = 0;
        for (int o = 0; ok && o < N_OPS; o++) {
            const uint32_t n = ops[o].n, k = ops[o].keep;
            const double t0 = now();
            ok = (n == 1 ? engine_step(&e, ids[src], pos, 0) : engine_steps(&e, ids + src, n, pos)) == 0;
            op_ms[o] = (now() - t0) * 1e3;
            for (uint32_t t = 0; ok && t < n; t++) {
                memcpy(got + (size_t)(r + t) * nv, n == 1 ? magma_fwd_logits(e.f) : magma_fwd_step_logits(e.f, t),
                       (size_t)nv * sizeof *got);
                got_pick[r + t] = n == 1 ? magma_fwd_best(e.f) : magma_fwd_step_best(e.f, t);
            }
            if (ok && n > 1 && magma_fwd_step_keep(e.f, k, err, sizeof err) != 0) {
                fprintf(stderr, "%s\n", err);
                ok = 0;
            }
            if (ok && n > 1) {
                t_step[n] += op_ms[o] / 1e3;
                n_timed[n]++;
            }
            pos += k;
            src += n;
            r += n;
        }
        // Second run: one token at a time.
        magma_fwd_reset(e.f);
        ok = ok && engine_prompt(&e, ids, P, 0) == 0;
        if (ok && count_diff(last, magma_fwd_logits(e.f), nv) != 0) {
            fprintf(stderr, "prefix %u: the prompt's logits differ between the runs\n", P);
            ok = 0;
        }
        pos = P, src = P, r = 0;
        for (int o = 0; ok && o < N_OPS; o++) {
            const uint32_t n = ops[o].n, k = ops[o].keep;
            if (n > 1 && !(ok = save_said(e.f, c))) break;
            const double t0 = now();
            for (uint32_t t = 0; ok && t < n; t++) {
                ok = engine_step(&e, ids[src + t], pos + t, 0) == 0;
                if (ok) memcpy(ref + (size_t)(r + t) * nv, magma_fwd_logits(e.f), (size_t)nv * sizeof *ref);
                if (ok) ref_pick[r + t] = magma_fwd_best(e.f);
            }
            if (ok && n > 1) {
                t_alone[n] += now() - t0;
                if (magma_fwd_restore(e.f, c, err, sizeof err) != 0) {
                    fprintf(stderr, "%s\n", err);
                    ok = 0;
                }
                for (uint32_t t = 0; ok && t < k; t++) ok = engine_step(&e, ids[src + t], pos + t, 0) == 0;
            }
            pos += k;
            src += n;
            r += n;
        }
        // Control: the first two tokens' logits differ.
        if (ok && count_diff(ref, ref + nv, nv) == 0) {
            fprintf(stderr, "control: the first two tokens' logits are equal\n");
            ok = 0;
        }
        pos = P, r = 0;
        for (int o = 0; ok && o < N_OPS; o++) {
            const uint32_t n = ops[o].n, k = ops[o].keep;
            uint64_t d = 0, dp = 0;
            for (uint32_t t = 0; t < n; t++) {
                d += count_diff(got + (size_t)(r + t) * nv, ref + (size_t)(r + t) * nv, nv);
                dp += got_pick[r + t] != ref_pick[r + t];
            }
            n_diff += d;
            n_pick_diff += dp;
            n_checked += (uint64_t)n * nv;
            printf("prefix %u, position %u: %u token%s keeping %u: %llu of %llu logits and %llu of %u picks differ, "
                   "%.1f ms\n",
                   P, pos, n, n == 1 ? "" : "s", k, (unsigned long long)d, (unsigned long long)n * nv,
                   (unsigned long long)dp, n, op_ms[o]);
            pos += k;
            r += n;
        }
    }
    if (ok) {
        printf("%llu of %llu logits and %llu picks differ\n", (unsigned long long)n_diff,
               (unsigned long long)n_checked, (unsigned long long)n_pick_diff);
        for (uint32_t n = 2; n <= MAGMA_FWD_MAX_STEP; n++)
            if (n_timed[n])
                printf("%u tokens: %.1f ms a step, %.1f ms one at a time (mean of %u)\n", n,
                       t_step[n] / n_timed[n] * 1e3, t_alone[n] / n_timed[n] * 1e3, n_timed[n]);
    }
    magma_fwd_checkpoint_free(c);
    free(got_pick);
    free(ref_pick);
    free(last);
    free(got);
    free(ref);
    free(ids);
    engine_close(&e);
    return ok && (n_diff == 0 || fast_opt) && n_pick_diff == 0 ? 0 : 1;
}

// A state's parts in memory, each at its room, for magma_fwd_state_write and magma_fwd_state_read.
typedef struct {
    uint8_t *p;
    uint64_t at, len;  // where the next part goes, the bytes at p
    int out;           // from p into the forward
} mem_state;

static int mem_part(void *ctx, const magma_fwd_state_part *p) {
    mem_state *s = ctx;
    uint64_t at = s->at;
    for (int k = 0; k < p->n; k++) {
        const uint64_t n = p->v[k].iov_len;
        if (at > s->len || n > s->len - at) return -1;
        memcpy(s->out ? p->v[k].iov_base : s->p + at, s->out ? s->p + at : p->v[k].iov_base, n);
        at += n;
    }
    s->at += p->room;
    return at <= s->at ? 0 : -1;
}

// magma restorecheck: a state taken back leaves nothing behind. From each prefix, at every place in
// one of qwen4exp's indexer pools, a prompt of RESTORE_NEXT tokens and RESTORE_STEPS single ones run
// three times: straight on; after a prompt of RESTORE_OVER tokens written over the raw indexer keys
// the forward holds and a restore; and after the caches are poisoned and the state read back from the
// bytes a state file holds. The logits, and after the prompt the pooled keys of every attention layer
// and of the MTP draft where the model has one, must equal the first run's bit for bit. Exit 1 on any
// difference.
#define RESTORE_NEXT 6
#define RESTORE_STEPS 4
#define RESTORE_OVER 2100  // past the raw keys' ring, a micro-batch and a pool
static int cmd_restorecheck(const char *path, const char *ids_path) {
    static const uint32_t prefixes[] = {30, 2302, 2303, 2304, 2305};
    enum { N_PREFIX = sizeof prefixes / sizeof prefixes[0], RUNS = 3, ROWS = 1 + RESTORE_STEPS };
    static const char *const run_name[RUNS] = {"straight on", "restored", "read back"};
    _Static_assert(RESTORE_OVER > MAGMA_FWD_UBATCH && RESTORE_NEXT + RESTORE_STEPS < RESTORE_OVER, "the ring is overwritten");
    const uint32_t need = prefixes[N_PREFIX - 1] + RESTORE_OVER;
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids < need) {
        fprintf(stderr, "%s: %u tokens, the check needs %u\n", ids_path, n_ids, need);
        free(ids);
        return 1;
    }
    engine e;
    if (engine_open(&e, path, need + 1) != 0) {
        free(ids);
        return 1;
    }
    char err[512];
    const uint32_t nv = e.m.hp.n_vocab, nl = e.m.hp.n_layer;
    int ok = 1;
    if (e.m.has_mtp && !e.m.n_skipped && magma_fwd_set_mtp(e.f, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    const size_t pools = e.m.hp.arch == MAGMA_ARCH_QWEN4EXP
                             ? (size_t)((prefixes[N_PREFIX - 1] + RESTORE_NEXT) / e.m.hp.idx_pool) * e.m.hp.idx_head_dim : 0;
    float *ref = malloc((size_t)ROWS * nv * sizeof *ref);
    _Float16 *ref_pool = malloc(((size_t)(nl + 1) * pools + 1) * sizeof *ref_pool);
    magma_fwd_checkpoint *c = ok ? magma_fwd_checkpoint_new(e.f) : NULL;  // after set_mtp: it sizes the draft's row
    if (ok && (!ref || !ref_pool || !c)) {
        fprintf(stderr, "out of memory\n");
        ok = 0;
    }
    uint64_t n_diff = 0;
    for (uint32_t i = 0; ok && i < N_PREFIX; i++) {
        const uint32_t n = prefixes[i];
        mem_state st = {0};
        magma_fwd_state_pos at;
        magma_fwd_reset(e.f);
        ok = engine_prompt(&e, ids, n, 0) == 0 && save_said(e.f, c);
        if (ok && (magma_fwd_state_of(e.f, c, &at, err, sizeof err) != 0 ||
                   !(st.p = malloc(st.len = magma_fwd_state_bytes(e.f, &at))) ||
                   magma_fwd_state_write(e.f, c, mem_part, &st, err, sizeof err) != 0)) {
            fprintf(stderr, "the state at position %u: %s\n", n, st.p ? err : "out of memory");
            ok = 0;
        }
        for (int r = 0; ok && r < RUNS; r++) {
            int rc = 0;
            if (r == 1) {  // a checkpoint is good for one restore: taken again, then written over
                rc = magma_fwd_restore(e.f, c, err, sizeof err);
                if (!rc) ok = save_said(e.f, c) && engine_prompt(&e, ids + n, RESTORE_OVER, n) == 0;
                if (!rc && ok) rc = magma_fwd_restore(e.f, c, err, sizeof err);
            } else if (r == 2) {
                magma_fwd_reset(e.f);
                magma_fwd_poison_caches(e.f, need);
                st.at = 0;
                st.out = 1;
                rc = magma_fwd_state_read(e.f, &at, mem_part, &st, err, sizeof err);
            }
            if (rc) {
                fprintf(stderr, "position %u, %s: %s\n", n, run_name[r], err);
                ok = 0;
            }
            uint64_t diff = 0, diff_pool = 0;
            for (uint32_t t = 0; ok && t < ROWS; t++) {
                ok = (t == 0 ? engine_prompt(&e, ids + n, RESTORE_NEXT, n)
                             : engine_step(&e, ids[n + RESTORE_NEXT + t - 1], n + RESTORE_NEXT + t - 1, 0)) == 0;
                if (!ok) break;
                const float *l = magma_fwd_logits(e.f);
                if (r == 0) memcpy(ref + (size_t)t * nv, l, nv * sizeof *l);
                for (uint32_t v = 0; r && v < nv; v++) diff += memcmp(&l[v], &ref[(size_t)t * nv + v], sizeof *l) != 0;
                if (t) continue;
                for (uint32_t il = 0; il <= nl; il++) {
                    magma_fwd_qsa q;
                    if (magma_fwd_qsa_state(e.f, il, &q) != 0) continue;
                    const size_t len = (size_t)q.n_pool * e.m.hp.idx_head_dim;
                    _Float16 *want = ref_pool + il * pools;
                    if (r == 0) memcpy(want, q.pooled, len * sizeof *want);
                    for (size_t v = 0; r && v < len; v++) diff_pool += memcmp(&q.pooled[v], &want[v], sizeof *want) != 0;
                }
            }
            if (ok && r)
                printf("position %u, %s: %llu of %llu logits and %llu pooled halves differ\n", n, run_name[r],
                       (unsigned long long)diff, (unsigned long long)ROWS * nv, (unsigned long long)diff_pool);
            n_diff += diff + diff_pool;
        }
        // A reset voids every checkpoint, one taken after a state read back too.
        if (ok) {
            magma_fwd_reset(e.f);
            st.at = 0;
            st.out = 1;
            ok = magma_fwd_state_read(e.f, &at, mem_part, &st, err, sizeof err) == 0 && save_said(e.f, c);
            magma_fwd_reset(e.f);
            const int stale = ok && magma_fwd_restore(e.f, c, err, sizeof err) == 0;
            if (stale) printf("position %u: a checkpoint of before the reset is restored\n", n);
            n_diff += (uint64_t)stale;
        }
        if (ok) printf("position %u: a state of %llu bytes\n", n, (unsigned long long)st.len);
        free(st.p);
    }
    if (ok) printf("%s\n", n_diff ? "FAIL" : "ok");
    if (c) magma_fwd_checkpoint_free(c);
    free(ref_pool);
    free(ref);
    free(ids);
    engine_close(&e);
    return ok && !n_diff ? 0 : 1;
}

// Several sequences in one step: sequence s's prompt starts SEQ_SHIFT * s tokens
// into the ids file, so that each reads its own text.
#define SEQ_SHIFT 101

// magma seqcheck: MAGMA_FWD_MAX_SEQS sequences decoded together
// (magma_fwd_seqs_step) against each decoded alone. First together: each sequence's prompt on its
// own sequence, then SEQCHECK_GEN greedy tokens each, in rounds of the unfinished sequences, in
// reverse order every other round, at most turns[] of them, one alone by magma_fwd_token on its
// selected sequence; then alone: the forward back to one sequence, each prompt and its tokens
// again. Every token's logits and pick must agree bit for bit, as the exact mode makes them
// (magma_fwd_set_fast). Before the rounds, a checkpoint of sequence 0 must be refused on sequence 1.
// Prints per sequence the differing values, then the round times by size; exit 1 on any difference.
#define SEQCHECK_CTX 2112
#define SEQCHECK_GEN 24
static int cmd_seqcheck(const char *path, const char *ids_path) {
    // As stepcheck's: within a block of 32; past 2048, the long kernels; across qwen4exp's first
    // sparse position, 2051, from before and after it.
    static const uint32_t prompt[] = {29, 2045, 2050, 517}, turns[] = {4, 4, 2, 4, 1, 3, 4, 2};
    enum { S = MAGMA_FWD_MAX_SEQS, G = SEQCHECK_GEN, TURNS = sizeof turns / sizeof turns[0] };
    _Static_assert(sizeof prompt / sizeof prompt[0] == S, "a prompt for each sequence");
    uint32_t n_ids, need = 0;
    for (uint32_t s = 0; s < S; s++)
        if (SEQ_SHIFT * s + prompt[s] > need) need = SEQ_SHIFT * s + prompt[s];
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids < need) {
        fprintf(stderr, "%s: %u tokens, the check needs %u\n", ids_path, n_ids, need);
        free(ids);
        return 1;
    }
    engine e;
    open_seqs = S;
    const int opened = engine_open(&e, path, SEQCHECK_CTX);
    open_seqs = 0;
    if (opened != 0) {
        free(ids);
        return 1;
    }
    char err[512];
    const uint32_t nv = e.m.hp.n_vocab;
    float *got = malloc((size_t)S * G * nv * sizeof *got);
    magma_fwd_checkpoint *c = magma_fwd_checkpoint_new(e.f);
    int ok = got && c;
    if (!ok) fprintf(stderr, "out of memory\n");
    if (ok) {
        fprintf(stderr, "%u sequences: ", S);
        print_held(&e, "");
        fprintf(stderr, "\n");
    }
    uint32_t pick[S][G], next[S], done[S] = {0};
    // Together: the prompts, each on its own sequence.
    for (uint32_t s = 0; ok && s < S; s++) {
        ok = engine_select(&e, s) == 0 && engine_prompt(&e, ids + SEQ_SHIFT * s, prompt[s], 0) == 0;
        if (ok) next[s] = magma_fwd_best(e.f);
    }
    if (ok) {
        ok = engine_select(&e, 0) == 0;
        ok = ok && save_said(e.f, c);
        ok = ok && engine_select(&e, 1) == 0;
        if (ok && magma_fwd_restore(e.f, c, err, sizeof err) == 0) {
            fprintf(stderr, "a checkpoint of sequence 0 was restored on sequence 1\n");
            ok = 0;
        } else if (ok) {
            printf("a checkpoint of sequence 0 on sequence 1: %s\n", err);
        }
    }
    double t_round[S + 1] = {0};
    uint32_t n_round[S + 1] = {0};
    for (uint32_t turn = 0; ok; turn++) {
        uint32_t act[S], tok[S], n = 0;
        for (uint32_t i = 0; i < S; i++) {
            const uint32_t s = turn % 2 ? S - 1 - i : i;
            if (done[s] < G) act[n++] = s;
        }
        if (n == 0) break;
        if (n > turns[turn % TURNS]) n = turns[turn % TURNS];
        for (uint32_t t = 0; t < n; t++) tok[t] = next[act[t]];
        const double t0 = now();
        if (n == 1)
            ok = engine_select(&e, act[0]) == 0 && engine_step(&e, tok[0], magma_fwd_position(e.f), 0) == 0;
        else
            ok = engine_seqs_step(&e, act, tok, n) == 0;
        t_round[n] += now() - t0;
        n_round[n]++;
        for (uint32_t t = 0; ok && t < n; t++) {
            const uint32_t s = act[t];
            memcpy(got + ((size_t)s * G + done[s]) * nv, n == 1 ? magma_fwd_logits(e.f) : magma_fwd_step_logits(e.f, t),
                   (size_t)nv * sizeof *got);
            next[s] = pick[s][done[s]] = n == 1 ? magma_fwd_best(e.f) : magma_fwd_step_best(e.f, t);
            done[s]++;
        }
    }
    // Control: the first two sequences' first logits differ.
    if (ok && count_diff(got, got + (size_t)G * nv, nv) == 0) {
        fprintf(stderr, "control: the first two sequences' first logits are equal\n");
        ok = 0;
    }
    // Alone: one sequence, each prompt and its tokens again.
    if (ok && magma_fwd_set_seqs(e.f, 1, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    uint64_t n_diff = 0, n_pick_diff = 0;
    for (uint32_t s = 0; ok && s < S; s++) {
        magma_fwd_reset(e.f);
        ok = engine_prompt(&e, ids + SEQ_SHIFT * s, prompt[s], 0) == 0;
        uint32_t tok = ok ? magma_fwd_best(e.f) : 0;
        uint64_t d = 0, dp = 0;
        for (uint32_t g = 0; ok && g < G; g++) {
            ok = engine_step(&e, tok, prompt[s] + g, 0) == 0;
            if (!ok) break;
            d += count_diff(got + ((size_t)s * G + g) * nv, magma_fwd_logits(e.f), nv);
            tok = magma_fwd_best(e.f);
            dp += tok != pick[s][g];
        }
        if (!ok) break;
        n_diff += d;
        n_pick_diff += dp;
        printf("sequence %u, prompt of %u: %llu of %llu logits and %llu of %u picks differ\n", s, prompt[s],
               (unsigned long long)d, (unsigned long long)G * nv, (unsigned long long)dp, G);
    }
    if (ok) {
        printf("%llu logits and %llu picks differ\n", (unsigned long long)n_diff, (unsigned long long)n_pick_diff);
        for (uint32_t n = 1; n <= S; n++)
            if (n_round[n])
                printf("rounds of %u: %.1f ms (mean of %u)\n", n, t_round[n] / n_round[n] * 1e3, n_round[n]);
    }
    magma_fwd_checkpoint_free(c);
    free(got);
    free(ids);
    engine_close(&e);
    return ok && n_diff == 0 && n_pick_diff == 0 ? 0 : 1;
}

// magma seqspeed: the tokens a second of n sequences decoded together against one,
// at depth. Each sequence's prompt to depth, SEQSPEED_WARM steps of all n, then SEQSPEED_BLOCKS
// blocks of SEQSPEED_STEPS steps in turn, of sequence 0 alone (magma_fwd_token) and of all n
// (magma_fwd_seqs_step), each token the greedy pick of its sequence's last. Prints per block the
// mean ms a step, the tokens a second and the experts read a step, then both kinds' means and the
// ratio of their tokens a second.
#define SEQSPEED_WARM 8
#define SEQSPEED_STEPS 32
#define SEQSPEED_BLOCKS 4
static int cmd_seqspeed(const char *path, const char *ids_path, uint32_t depth, uint32_t n) {
    const uint32_t need = SEQ_SHIFT * (n - 1) + depth,
                   ctx = depth + SEQSPEED_WARM + SEQSPEED_BLOCKS * SEQSPEED_STEPS;  // sequence 0's steps
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids < need) {
        fprintf(stderr, "%s: %u tokens, %u sequences to depth %u need %u\n", ids_path, n_ids, n, depth, need);
        free(ids);
        return 1;
    }
    engine e;
    open_seqs = n;
    const int opened = engine_open(&e, path, ctx);
    open_seqs = 0;
    if (opened != 0) {
        free(ids);
        return 1;
    }
    fprintf(stderr, "%u sequences: ", n);
    print_held(&e, "");
    fprintf(stderr, "\n");
    uint32_t seqs[MAGMA_FWD_MAX_SEQS], next[MAGMA_FWD_MAX_SEQS];
    int ok = 1;
    for (uint32_t s = 0; ok && s < n; s++) {
        seqs[s] = s;
        const double t0 = now();
        ok = engine_select(&e, s) == 0 && engine_prompt(&e, ids + SEQ_SHIFT * s, depth, 0) == 0;
        if (ok) next[s] = magma_fwd_best(e.f);
        if (ok) fprintf(stderr, "sequence %u: prompt of %u tokens in %.1f s\n", s, depth, now() - t0);
    }
    ok = ok && engine_select(&e, 0) == 0;
    for (uint32_t i = 0; ok && i < SEQSPEED_WARM; i++) {
        ok = engine_seqs_step(&e, seqs, next, n) == 0;
        for (uint32_t s = 0; ok && s < n; s++) next[s] = magma_fwd_step_best(e.f, s);
    }
    double t_kind[2] = {0}, read_kind[2] = {0};
    for (uint32_t blk = 0; ok && blk < SEQSPEED_BLOCKS; blk++) {
        const int together = blk % 2;
        const uint32_t pos = magma_fwd_position(e.f);
        const magma_experts_stats x0 = magma_experts_load_stats(e.x);
        const double t0 = now();
        for (uint32_t i = 0; ok && i < SEQSPEED_STEPS; i++) {
            if (together) {
                ok = engine_seqs_step(&e, seqs, next, n) == 0;
                for (uint32_t s = 0; ok && s < n; s++) next[s] = magma_fwd_step_best(e.f, s);
            } else {
                ok = engine_step(&e, next[0], magma_fwd_position(e.f), 0) == 0;
                if (ok) next[0] = magma_fwd_best(e.f);
            }
        }
        if (!ok) break;
        const double t = now() - t0;
        const magma_experts_stats x1 = magma_experts_load_stats(e.x);
        const double read = (double)(x1.experts - x0.experts) / SEQSPEED_STEPS;
        const uint32_t k = together ? n : 1;
        t_kind[together] += t;
        read_kind[together] += read;
        printf("block %u, %u sequence%s from position %u: %.1f ms a step, %.2f tokens/s, %.0f experts read a step\n",
               blk, k, k == 1 ? "" : "s", pos, t / SEQSPEED_STEPS * 1e3, k * SEQSPEED_STEPS / t, read);
    }
    if (ok) {
        const uint32_t per = SEQSPEED_BLOCKS / 2 * SEQSPEED_STEPS;
        const double one = per / t_kind[0], all = (double)n * per / t_kind[1];
        printf("depth %u: 1 sequence %.1f ms a step, %.2f tokens/s, %.0f experts read; %u sequences %.1f ms a step, "
               "%.2f tokens/s in all, %.0f experts read; ratio %.3f\n",
               depth, t_kind[0] / per * 1e3, one, read_kind[0] / (SEQSPEED_BLOCKS / 2), n, t_kind[1] / per * 1e3, all,
               read_kind[1] / (SEQSPEED_BLOCKS / 2), all / one);
    }
    free(ids);
    engine_close(&e);
    return ok ? 0 : 1;
}

// The GPU time of each kernel in a decode step. A batched prompt to depth and
// KERNELTIME_WARM decode steps lead to the measured positions; each is stepped plain and with
// dispatch timing (magma_gpu_time_dispatches), the state restored between the two, in an order that
// alternates by position, and the two picks must agree. Prints the GPU span per step of both,
// whose difference is what the timing's encoders cost, then the timed GPU time per step by
// kernel and by kernel and grid, the longest first. With n > 1 each measured step is a
// speculative step of the n tokens from its position, keeping the first.
static int cmd_kerneltime(const char *path, const char *ids_path, uint32_t depth, uint32_t n) {
    const uint32_t pos = depth + KERNELTIME_WARM, end = pos + KERNELTIME_STEPS + n - 1;
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    if (n_ids < end) {
        fprintf(stderr, "%s: %u tokens, the measured positions need %u\n", ids_path, n_ids, end);
        free(ids);
        return 1;
    }
    engine e;
    if (engine_open(&e, path, end) != 0) {
        free(ids);
        return 1;
    }
    char err[512];
    int ok = 1;
    if (n > 1 && magma_fwd_set_step(e.f, n, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    magma_fwd_checkpoint *c = ok ? magma_fwd_checkpoint_new(e.f) : NULL;  // after set_step: it sizes the states
    if (ok && !c) fprintf(stderr, "out of memory\n");
    // One step before the measures builds the pipelines, then the sequence starts afresh.
    ok = c && engine_step(&e, ids[0], 0, 0) == 0 && (n == 1 || engine_steps(&e, ids + 1, n, 1) == 0);
    magma_fwd_reset(e.f);
    ok = ok && (depth == 0 || engine_prompt(&e, ids, depth, 0) == 0);
    for (uint32_t i = 0; ok && i < KERNELTIME_WARM; i++) ok = engine_step(&e, ids[depth + i], depth + i, 0) == 0;
    double span[2] = { 0, 0 };  // seconds summed over the positions: plain, timed
    uint64_t timed_dispatches = 0;
    for (uint32_t r = 0; ok && r < KERNELTIME_STEPS; r++) {
        uint32_t pick[2] = { 0, 0 };
        for (uint32_t j = 0; ok && j < 2; j++) {
            const uint32_t k = (r + j) % 2;
            if (j == 0) {
                if (!(ok = save_said(e.f, c))) break;
            } else if (magma_fwd_restore(e.f, c, err, sizeof err) != 0) {
                fprintf(stderr, "restore: %s\n", err);
                ok = 0;
                break;
            }
            if (k == 1 && magma_gpu_time_dispatches(e.gpu, 1, err, sizeof err) != 0) {
                fprintf(stderr, "dispatch timing: %s\n", err);
                ok = 0;
                break;
            }
            const uint64_t d0 = magma_gpu_dispatches(e.gpu);
            double s = 0;
            ok = step_span(&e, ids + pos + r, n, pos + r, &s, &pick[k]) == 0;
            if (ok && n > 1 && magma_fwd_step_keep(e.f, 1, err, sizeof err) != 0) {
                fprintf(stderr, "%s\n", err);
                ok = 0;
            }
            span[k] += s;
            if (k == 1) {
                timed_dispatches += magma_gpu_dispatches(e.gpu) - d0;
                if (magma_gpu_time_dispatches(e.gpu, 0, err, sizeof err) != 0) {
                    fprintf(stderr, "dispatch timing: %s\n", err);
                    ok = 0;
                }
            }
        }
        if (ok && pick[0] != pick[1]) {
            fprintf(stderr, "position %u: the plain step picks %u, the timed one %u\n", pos + r, pick[0], pick[1]);
            ok = 0;
        }
    }
    static magma_kernel_time t[MAGMA_TIMING_KEYS], by_name[MAGMA_TIMING_KEYS];
    uint64_t bad = 0, calls = 0;
    double rate = 0, total = 0;
    const uint32_t n_t = ok ? magma_gpu_kernel_times(e.gpu, t, &bad, &rate) : 0;
    uint32_t n_name = 0;
    for (uint32_t i = 0; i < n_t; i++) {
        calls += t[i].calls;
        total += t[i].seconds;
        uint32_t j = 0;
        while (j < n_name && strcmp(by_name[j].kernel, t[i].kernel) != 0) j++;
        if (j == n_name) {
            by_name[n_name] = t[i];
            memset(by_name[n_name].grid, 0, sizeof by_name[n_name].grid);
            by_name[n_name].calls = 0;
            by_name[n_name++].seconds = 0;
        }
        by_name[j].calls += t[i].calls;
        by_name[j].seconds += t[i].seconds;
    }
    // Every timed dispatch is counted once, as a call or as an invalid stamp.
    if (ok && (n_t == 0 || calls + bad != timed_dispatches)) {
        fprintf(stderr, "dispatch timing: %llu calls and %llu invalid stamps for %llu dispatches\n",
                (unsigned long long)calls, (unsigned long long)bad, (unsigned long long)timed_dispatches);
        ok = 0;
    }
    if (ok) {
        const double plain = span[0] / KERNELTIME_STEPS, timed = span[1] / KERNELTIME_STEPS;
        printf("positions %u to %u (a prompt to %u, then %u decode steps), each stepped plain and timed in "
               "alternating order\n", pos, pos + KERNELTIME_STEPS - 1, depth, KERNELTIME_WARM);
        if (n > 1) printf("each step decodes %u tokens from its position and keeps the first\n", n);
        printf("GPU span per step: plain %.3f ms, timed %.3f ms (%+.1f%%); %.1f dispatches per step, their timed "
               "GPU time %.3f ms; %llu invalid stamps; GPU clock %.6g ticks a second\n", plain * 1e3, timed * 1e3,
               100 * (timed / plain - 1), (double)timed_dispatches / KERNELTIME_STEPS, total / KERNELTIME_STEPS * 1e3,
               (unsigned long long)bad, rate);
        qsort(by_name, n_name, sizeof by_name[0], cmp_kernel_time);
        qsort(t, n_t, sizeof t[0], cmp_kernel_time);
        printf("by kernel, per step: GPU time, share of the timed total, calls, time a call\n");
        print_kernel_times(by_name, n_name, total, KERNELTIME_STEPS, 0);
        const uint32_t top = n_t < 30 ? n_t : 30;
        printf("by kernel and grid, the %u longest of %u\n", top, n_t);
        print_kernel_times(t, top, total, KERNELTIME_STEPS, 1);
    }
    magma_fwd_checkpoint_free(c);
    engine_close(&e);
    free(ids);
    return ok ? 0 : 1;
}

// One turn of a replay stream: n tokens fed from position start,
// which is 0 for the first turn and the previous turn's save for the others; the state at
// position save is what the next turn continues from, as llama-server continues a conversation's
// turns from its prompt cache; -1 for the last turn.
typedef struct {
    uint32_t start, n;
    int64_t save;
    uint32_t *ids;
} replay_turn;

#define REPLAY_MAX_TURNS 4096
#define REPLAY_HIDDEN_EVERY 8  // router inputs saved for stream tokens 0, 8, 16 and on
#define REPLAY_PROGRESS 4096

static void free_turns(replay_turn *t, uint32_t n) {
    for (uint32_t k = 0; t && k < n; k++) free(t[k].ids);
    free(t);
}

// Reads "magma-stream <turns>", then per turn "turn <start> <save> <n>" and n token ids. Sets the
// context the stream needs and its token count. NULL with the reason printed.
static replay_turn *read_stream(const char *path, uint32_t *n_turns, uint32_t *n_ctx, uint64_t *n_tokens) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    unsigned long nt = 0;
    replay_turn *t = NULL;
    const char *why = NULL;
    uint64_t end_max = 0, total = 0;
    uint32_t k = 0;
    if (fscanf(f, "magma-stream %lu", &nt) != 1 || nt == 0 || nt > REPLAY_MAX_TURNS) {
        why = "no magma-stream header with 1 to 4096 turns";
    } else if (!(t = calloc(nt, sizeof *t))) {
        why = "out of memory";
    }
    for (; !why && k < nt; k++) {
        unsigned long start, n, v;
        long long save;
        if (fscanf(f, " turn %lu %lld %lu", &start, &save, &n) != 3 || n == 0 || start + n > UINT32_MAX) {
            why = "a turn line is not \"turn <start> <save> <tokens>\"";
            break;
        }
        // Each turn continues from the state its predecessor saved, so it starts where that was.
        const long long prev_save = k ? t[k - 1].save : 0;
        if ((long long)start != prev_save) {
            why = "a turn does not start at the previous turn's save (0 for the first)";
            break;
        }
        if (k + 1 == nt ? save != -1 : (save < (long long)start || save > (long long)(start + n))) {
            why = "a save lies outside its turn, or the last turn has one";
            break;
        }
        t[k] = (replay_turn){(uint32_t)start, (uint32_t)n, save, malloc(n * sizeof(uint32_t))};
        if (!t[k].ids) {
            why = "out of memory";
            break;
        }
        for (unsigned long j = 0; j < n; j++) {
            if (fscanf(f, "%lu", &v) != 1 || v > UINT32_MAX) {
                why = "a turn has fewer token ids than it declares";
                break;
            }
            t[k].ids[j] = (uint32_t)v;
        }
        if (start + n > end_max) end_max = start + n;
        total += n;
    }
    char extra;
    if (!why && fscanf(f, " %c", &extra) == 1) why = "text after the last turn";
    if (!why && ferror(f)) why = "read error";
    fclose(f);
    if (why) {
        fprintf(stderr, "%s: %s\n", path, why);
        free_turns(t, (uint32_t)nt);
        return NULL;
    }
    *n_turns = (uint32_t)nt;
    *n_ctx = (uint32_t)end_max;
    *n_tokens = total;
    return t;
}

// Replays a stream through the GPU forward with the next-layer predictor: per turn a line "turn
// <k> start <start> save <save> tokens <n>", per token "token <stream index> <position> <id>",
// followed by " hidden" when its router inputs went to hidden_path, then its route lines
// (magma_fwd_write_route). With hidden_path, the stream tokens 0, 8, 16 and on append their router
// inputs there, n_layer rows of n_embd f16 values each, layer 0 first. With times_path, one line
// per token there, "<stream index> <position> <ms>", the time of its step (engine_step) alone.
// With head_path, every stream token appends the output head's input there (magma_fwd_head_input),
// n_embd f32 values, in stream order.
static int cmd_replay(const char *path, const char *stream_path, const char *trace_path, const char *hidden_path,
                      const char *times_path, const char *head_path) {
    uint32_t n_turns, n_ctx;
    uint64_t n_tokens;
    replay_turn *turns = read_stream(stream_path, &n_turns, &n_ctx, &n_tokens);
    if (!turns) return 1;
    FILE *trace = fopen(trace_path, "w"), *hidden = hidden_path ? fopen(hidden_path, "wb") : NULL,
         *times = times_path ? fopen(times_path, "w") : NULL, *head = head_path ? fopen(head_path, "wb") : NULL;
    engine e;
    magma_fwd_checkpoint *c = NULL;
    int ok = trace && (!hidden_path || hidden) && (!times_path || times) && (!head_path || head);
    if (!ok)
        fprintf(stderr, "%s: cannot write\n",
                !trace                   ? trace_path
                : hidden_path && !hidden ? hidden_path
                : times_path && !times   ? times_path
                                         : head_path);
    if (ok && engine_open(&e, path, n_ctx) != 0) {
        ok = 0;
    } else if (ok && !(c = magma_fwd_checkpoint_new(e.f))) {
        fprintf(stderr, "out of memory\n");
        engine_close(&e);
        ok = 0;
    }
    if (ok) {
        printf("%u turns, %llu tokens, context %u\n", n_turns, (unsigned long long)n_tokens, n_ctx);
        fflush(stdout);
        const uint32_t n_layer = e.m.hp.n_layer, n_embd = e.m.hp.n_embd;
        uint64_t i = 0;
        char err[512];
        const double t0 = now();
        for (uint32_t k = 0; ok && k < n_turns; k++) {
            const replay_turn *T = &turns[k];
            if (k && magma_fwd_restore(e.f, c, err, sizeof err) != 0) {
                fprintf(stderr, "turn %u: %s\n", k, err);
                ok = 0;
                break;
            }
            fprintf(trace, "turn %u start %u save %lld tokens %u\n", k, T->start, (long long)T->save, T->n);
            for (uint32_t j = 0; ok && j < T->n; j++, i++) {
                const uint32_t pos = T->start + j;
                if ((int64_t)pos == T->save && !(ok = save_said(e.f, c))) break;
                const int dump = hidden && i % REPLAY_HIDDEN_EVERY == 0;
                magma_fwd_set_router_inputs(e.f, dump);
                const double t_step = now();
                if (engine_step(&e, T->ids[j], pos, 1) != 0) {
                    ok = 0;
                    break;
                }
                if (times) fprintf(times, "%llu %u %.4f\n", (unsigned long long)i, pos, 1e3 * (now() - t_step));
                if (head && fwrite(magma_fwd_head_input(e.f), sizeof(float), n_embd, head) != n_embd) {
                    fprintf(stderr, "%s: write failed\n", head_path);
                    ok = 0;
                    break;
                }
                fprintf(trace, "token %llu %u %u%s\n", (unsigned long long)i, pos, T->ids[j], dump ? " hidden" : "");
                for (uint32_t il = 0; il < n_layer; il++) magma_fwd_write_route(e.f, pos, il, trace);
                for (uint32_t il = 0; dump && il < n_layer; il++)
                    if (fwrite(magma_fwd_router_input(e.f, il), sizeof(_Float16), n_embd, hidden) != n_embd) {
                        fprintf(stderr, "%s: write failed\n", hidden_path);
                        ok = 0;
                        break;
                    }
                if ((i + 1) % REPLAY_PROGRESS == 0) {
                    printf("%llu tokens, turn %u, position %u, %.1f ms per token\n", (unsigned long long)i + 1, k,
                           pos, 1e3 * (now() - t0) / (double)(i + 1));
                    fflush(stdout);
                }
            }
            if (ok && (int64_t)T->start + T->n == T->save) ok = save_said(e.f, c);
        }
        if (ok)
            printf("replayed %llu tokens in %.1f s, %.1f ms per token\n", (unsigned long long)i, now() - t0,
                   1e3 * (now() - t0) / (double)i);
        magma_fwd_checkpoint_free(c);
        engine_close(&e);
    }
    if (trace && (ferror(trace) | (fclose(trace) != 0)) && ok) {
        fprintf(stderr, "%s: write failed\n", trace_path);
        ok = 0;
    }
    if (hidden && fclose(hidden) != 0 && ok) {
        fprintf(stderr, "%s: write failed\n", hidden_path);
        ok = 0;
    }
    if (times && (ferror(times) | (fclose(times) != 0)) && ok) {
        fprintf(stderr, "%s: write failed\n", times_path);
        ok = 0;
    }
    if (head && (ferror(head) | (fclose(head) != 0)) && ok) {
        fprintf(stderr, "%s: write failed\n", head_path);
        ok = 0;
    }
    free_turns(turns, n_turns);
    return ok ? 0 : 1;
}

// Reads 16 bytes at the start and at the end of every bound tensor through its Metal buffer and
// compares them with the file; then compares against a planted reference rotated by one probe.
static int probe(magma_gpu *gpu, const magma_model *m, const magma_weights *w, size_t *n_probes, size_t *bad,
                 size_t *planted, char *err, size_t err_len) {
    const uint32_t n = m->n_bound;
    magma_buf *offs = magma_buf_new(gpu, 2 * n * sizeof(uint64_t)), *out = magma_buf_new(gpu, 2 * n * 16);
    uint8_t *want = malloc(2 * (size_t)n * 16 + 1);
    int rc = -1;
    *n_probes = *bad = *planted = 0;
    if (!offs || !out || !want) {
        magma_errf(err, err_len, "out of memory");
        goto done;
    }
    for (int r = 0; r < w->n; r++) {
        uint64_t *o = magma_buf_ptr(offs);
        uint32_t k = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (w->range_of[i] != r || m->bound[i]->size < 16) continue;
            uint64_t at;
            magma_weights_at(w, m, i, &at);
            o[k++] = at;
            o[k++] = at + m->bound[i]->size - 16;
        }
        for (uint32_t j = 0; j < k; j++) memcpy(want + (size_t)j * 16, m->gguf.base + w->ranges[r].start + o[j], 16);
        magma_buf *bufs[3] = { w->bufs[r], offs, out };
        if (magma_gpu_run(gpu, "probe_bytes", bufs, 3, &k, sizeof k, (size_t)k * 16, err, err_len) != 0) goto done;
        const uint8_t *got = magma_buf_ptr(out);
        for (uint32_t j = 0; j < k; j++) {
            *bad += memcmp(got + (size_t)j * 16, want + (size_t)j * 16, 16) != 0;
            *planted += memcmp(got + (size_t)j * 16, want + (size_t)((j + 1) % k) * 16, 16) != 0;
        }
        *n_probes += k;
    }
    rc = 0;
done:
    magma_buf_free(offs);
    magma_buf_free(out);
    free(want);
    return rc;
}

// As probe for the expert cache holding every expert: reads 16 bytes at the start and at the end
// of each expert's slice of each projection through its pool, at the slot the slot table gives, and
// compares them with the file; counts and the planted reference as for probe.
static int probe_experts(magma_gpu *gpu, const magma_model *m, const magma_experts *x, size_t *n_probes, size_t *bad,
                         size_t *planted, char *err, size_t err_len) {
    const magma_cache *c = magma_experts_cache(x);
    const uint32_t ne = m->hp.n_expert;
    magma_buf *offs = magma_buf_new(gpu, 2 * ne * sizeof(uint64_t)), *out = magma_buf_new(gpu, 2 * ne * 16);
    uint8_t *want = malloc(2 * (size_t)ne * 16);
    int rc = -1;
    *n_probes = *bad = *planted = 0;
    if (!offs || !out || !want) {
        magma_errf(err, err_len, "out of memory");
        goto done;
    }
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const uint64_t eb = m->layers[il].expert_bytes[p];
            uint64_t *o = magma_buf_ptr(offs);
            uint32_t k = 0;
            for (uint32_t e = 0; e < ne; e++) {
                const int32_t s = c->slot[il * ne + e];
                if (s < 0) {
                    magma_errf(err, err_len, "blk.%u expert %u has no slot", il, e);
                    goto done;
                }
                const uint8_t *file = m->gguf.base + magma_expert_offset(m, il, p, e);
                memcpy(want + (size_t)k * 16, file, 16);
                o[k++] = (uint64_t)s * eb;
                memcpy(want + (size_t)k * 16, file + eb - 16, 16);
                o[k++] = (uint64_t)s * eb + eb - 16;
            }
            magma_buf *bufs[3] = {magma_experts_pool(x, il, p).buf, offs, out};
            if (magma_gpu_run(gpu, "probe_bytes", bufs, 3, &k, sizeof k, (size_t)k * 16, err, err_len) != 0) goto done;
            const uint8_t *got = magma_buf_ptr(out);
            for (uint32_t j = 0; j < k; j++) {
                *bad += memcmp(got + (size_t)j * 16, want + (size_t)j * 16, 16) != 0;
                *planted += memcmp(got + (size_t)j * 16, want + (size_t)((j + 1) % k) * 16, 16) != 0;
            }
            *n_probes += k;
        }
    }
    rc = 0;
done:
    magma_buf_free(offs);
    magma_buf_free(out);
    free(want);
    return rc;
}

static int cmd_load(const char *path) {
    if (!limit_allows_load()) return 1;
    char err[512];
    double t0 = now();
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    double t1 = now();
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        fprintf(stderr, "gpu: %s\n", err);
        magma_model_close(&m);
        return 1;
    }
    magma_weights w;
    magma_profile prof;
    uint32_t fill_threads;
    int failed = 1;
    if (magma_profile_use(gpu, profile_path, MAGMA_FILL_CHUNK, &prof, &fill_threads, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
    } else if (magma_weights_map(&w, gpu, &m, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
    } else {
        double t2 = now();
        uint64_t total = 0;
        printf("mapped %u tensors into %d Metal buffers without copies:", m.n_bound, w.n);
        for (int r = 0; r < w.n; r++) {
            printf(" %.3f GB", w.ranges[r].len / 1e9);
            total += w.ranges[r].len;
        }
        printf(" (%.3f GB, the routed experts left to the expert cache), largest allowed %.3f GB\n", total / 1e9,
               magma_gpu_max_buffer(gpu) / 1e9);
        size_t n_probes, bad, planted;
        magma_experts *x = NULL;
        if (probe(gpu, &m, &w, &n_probes, &bad, &planted, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
        } else {
            double t3 = now();
            failed = bad != 0 || planted == 0;
            printf("%s GPU read %zu probes of 16 bytes: %zu differ from the file; a planted rotated reference "
                   "differs in %zu\n", failed ? "FAIL" : "ok", n_probes, bad, planted);
            printf("time: parse and bind %.2f s, wrap %.2f s, first GPU pass over all buffers %.2f s\n", t1 - t0,
                   t2 - t1, t3 - t2);
            if (!(x = magma_experts_new(gpu, &m, UINT64_MAX, 0, fill_threads, err, sizeof err))) {
                fprintf(stderr, "%s\n", err);
                failed = 1;
            } else if (probe_experts(gpu, &m, x, &n_probes, &bad, &planted, err, sizeof err) != 0) {
                fprintf(stderr, "%s\n", err);
                failed = 1;
            } else {
                const magma_cache *c = magma_experts_cache(x);
                uint64_t bytes;
                double s;
                magma_experts_fill_stats(x, &bytes, &s);
                const int bad_x = bad != 0 || planted == 0;
                failed |= bad_x;
                printf("expert cache: %u classes of slots, %.3f GB of pools for %.3f GB of experts, read in %.2f s "
                       "(%.2f GB/s)\n", c->n_class, magma_cache_slot_bytes(c) / 1e9, magma_cache_expert_bytes(c) / 1e9, s,
                       bytes / 1e9 / s);
                printf("%s GPU read %zu probes of 16 bytes through the slot table: %zu differ from the file; a "
                       "planted rotated reference differs in %zu\n", bad_x ? "FAIL" : "ok", n_probes, bad, planted);
            }
        }
        magma_experts_free(x);
        magma_weights_unmap(&w);
    }
    magma_gpu_close(gpu);
    magma_model_close(&m);
    return failed;
}

// Measures this Mac's hardware profile with reads from the model file at path, the
// file the engine reads, and writes it to out, checked writable before the measurement;
// prints each measurement and the thermal state.
static int cmd_profile(const char *path, const char *out) {
    if (!thermal_allows_run("at the start")) return 1;
    char err[512];
    if (magma_file_writable(out, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    magma_gpu *gpu = magma_gpu_open(magma_kernel_dir(), err, sizeof err);
    if (!gpu) {
        fprintf(stderr, "gpu: %s\n", err);
        return 1;
    }
    magma_profile p, old;
    char old_err[512];
    // The cache lines of magma recommend outlive a new measure; a profile that does not load loses them.
    const int have_old = magma_profile_load(&old, out, old_err, sizeof old_err) == 0;
    int rc = magma_hwprobe(gpu, path, &p, err, sizeof err) != 0;
    if (!rc && have_old) {
        p.n_cache = old.n_cache;
        memcpy(p.cache, old.cache, sizeof p.cache);
        fprintf(stderr, "%u cache lines carried over from %s\n", p.n_cache, out);
    } else if (!rc && access(out, F_OK) == 0) {
        fprintf(stderr, "the old %s does not load (%s), so no cache line is carried over\n", out, old_err);
    }
    rc = rc || magma_profile_write(&p, out, err, sizeof err) != 0;
    magma_gpu_close(gpu);
    const char *thermal = magma_thermal_name(magma_thermal_state());
    fprintf(stderr, "thermal state at the end: %s\n", thermal ? thermal : "unknown");
    if (rc) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    magma_profile_print(stdout, out, &p, MAGMA_FILL_CHUNK);
    return 0;
}

// A decimal count up to max: 1, or 0 when s is not one.
static int parse_count(const char *s, unsigned long max, uint32_t *out) {
    char *end;
    errno = 0;
    const unsigned long v = strtoul(s, &end, 10);
    if (errno || *end || end == s || s[0] == '-' || v > max) return 0;
    *out = (uint32_t)v;
    return 1;
}

// A budget in GB of 1e9 bytes, above 0 and below a million.
static int parse_gb(const char *s, double *gb) {
    char *end;
    errno = 0;
    *gb = strtod(s, &end);
    return !errno && !*end && end != s && *gb > 0 && *gb < 1e6;
}

// A route trace's steps, one per route line (a token's layer and its experts), in trace order.
typedef struct {
    size_t n;
    uint8_t *layer;
    int32_t *ids;  // [n][n_expert_used]
} route_steps;

static void route_steps_free(route_steps *s) {
    free(s->layer);
    free(s->ids);
    memset(s, 0, sizeof *s);
}

// Reads the route lines of the trace at path for model m into s. 0, or -1 after printing the reason.
static int read_route_steps(const char *path, const magma_model *m, route_steps *s) {
    const uint32_t nl = m->hp.n_layer, ne = m->hp.n_expert, nu = m->hp.n_expert_used;
    memset(s, 0, sizeof *s);
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "%s: %s\n", path, strerror(errno));
        return -1;
    }
    size_t cap = 0, line_no = 0, line_cap = 0;
    char *line = NULL;
    int rc = -1;
    while (getline(&line, &line_cap, f) > 0) {
        line_no++;
        if (strncmp(line, "route ", 6) != 0) continue;
        if (s->n == cap) {
            cap = cap ? 2 * cap : 1 << 16;
            uint8_t *l = realloc(s->layer, cap);
            if (l) s->layer = l;
            int32_t *d = realloc(s->ids, cap * nu * sizeof *s->ids);
            if (d) s->ids = d;
            if (!l || !d) {
                fprintf(stderr, "out of memory\n");
                goto done;
            }
        }
        // route <position> <layer> ids=<a,b,...> weights=<...> next=<...>
        char *p = line + 6, *end;
        strtoul(p, &end, 10);
        const unsigned long il = strtoul(end, &p, 10);
        uint32_t k = 0;
        int ok = p != end && il < nl && strncmp(p, " ids=", 5) == 0;
        for (p += 5; ok && k < nu; k++) {
            const unsigned long e = strtoul(p, &end, 10);
            ok = end != p && e < ne && (*end == (k + 1 < nu ? ',' : ' '));
            s->ids[s->n * nu + k] = (int32_t)e;
            p = end + 1;
        }
        if (!ok) {
            fprintf(stderr, "%s:%zu: not a route line of %u experts below %u in a layer below %u\n", path, line_no,
                    nu, ne, nl);
            goto done;
        }
        s->layer[s->n++] = (uint8_t)il;
    }
    if (ferror(f) || s->n == 0) {
        fprintf(stderr, "%s: %s\n", path, ferror(f) ? "read failed" : "no route lines");
        goto done;
    }
    rc = 0;
done:
    fclose(f);
    free(line);
    if (rc) route_steps_free(s);
    return rc;
}

// What the expert cache's bookkeeping did over a route trace at one budget.
typedef struct {
    uint64_t misses, waits, bytes;  // waits: steps with a miss, each a stop of the GPU on the SSD
    uint64_t resplits, moved;       // --resplit's splits and the experts they moved within a class
    double us_per_step;
} cache_run;

// Replays s through the expert cache's bookkeeping c at budget (made here, freed by the caller),
// starting as the engine does: full when the cache holds every expert, empty otherwise. With
// resplit above 0, every resplit steps the slots are split between classes again by the uses so far
// (magma_cache_resize at the same budget). table holds n_layer * n_expert int32. 0,
// or -1 after printing the reason.
static int simulate_cache(const magma_model *m, uint64_t budget, uint32_t resplit, const route_steps *s,
                          int32_t *table, magma_cache *c, cache_run *r) {
    char err[512];
    const uint32_t nu = m->hp.n_expert_used;
    memset(r, 0, sizeof *r);
    if (magma_cache_init_model(c, m, 0, budget, table, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return -1;
    }
    if (magma_cache_holds_all(c)) magma_cache_fill_all(c);
    magma_cache_miss out[MAGMA_CACHE_MAX_STEP];
    magma_cache_move *moves = NULL;
    if (resplit && !magma_cache_holds_all(c) &&
        !(moves = malloc((size_t)c->n_layer * c->n_expert * sizeof *moves))) {
        fprintf(stderr, "out of memory\n");
        return -1;
    }
    const double t0 = now();
    for (size_t j = 0; j < s->n; j++) {
        if (moves && j > 0 && j % resplit == 0) {
            const uint32_t n = magma_cache_resize(c, budget, c->step_max, moves);
            if (n == MAGMA_CACHE_BAD) {
                fprintf(stderr, "step %zu: the split by uses refused\n", j);
                free(moves);
                return -1;
            }
            r->resplits++;
            r->moved += n;
        }
        const uint32_t n = magma_cache_step(c, s->layer[j], s->ids + j * nu, nu, out);
        if (n == MAGMA_CACHE_BAD) {
            fprintf(stderr, "step %zu: refused (a repeated expert id?)\n", j);
            free(moves);
            return -1;
        }
        r->misses += n;
        r->waits += n > 0;
        r->bytes += (uint64_t)n * magma_cache_class_expert_bytes(&c->cls[c->class_of[s->layer[j]]]);
    }
    r->us_per_step = (now() - t0) * 1e6 / (double)s->n;
    free(moves);
    return 0;
}

// Replays the route trace's steps through the expert cache's bookkeeping at each budget, in GB of
// 1e9 bytes, and prints the misses, the steps that wait on them and the bytes they read.
// No GPU: the slot table is plain memory.
static int cmd_cachesim(const char *path, const char *trace_path, uint32_t resplit, int n_budget, char **budget_args) {
    char err[512];
    double gb[MAGMA_CACHESIM_BUDGETS];  // the parser takes at most as many (magma_cmds)
    for (int i = 0; i < n_budget; i++)
        if (!parse_gb(budget_args[i], &gb[i])) {
            fprintf(stderr, "not a budget in GB: %s\n", budget_args[i]);
            return 2;
        }
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    const uint32_t nu = m.hp.n_expert_used;
    int32_t *table = malloc((size_t)m.hp.n_layer * m.hp.n_expert * sizeof *table);
    route_steps s = {0};
    int rc = 1;
    if (!table) {
        fprintf(stderr, "out of memory\n");
        goto done;
    }
    if (read_route_steps(trace_path, &m, &s) != 0) goto done;
    printf("%zu steps of %u experts from %s\n", s.n, nu, trace_path);
    for (int i = 0; i < n_budget; i++) {
        magma_cache c = {0};
        cache_run r;
        if (simulate_cache(&m, (uint64_t)(gb[i] * 1e9), resplit, &s, table, &c, &r) != 0) {
            magma_cache_free(&c);
            goto done;
        }
        printf("budget %.2f GB (%.3f GB of slots):", gb[i], magma_cache_slot_bytes(&c) / 1e9);
        for (uint32_t k = 0; k < c.n_class; k++)
            printf(" class %u, %u layers of %llu-byte experts, %u slots;", k, c.cls[k].n_layer,
                   (unsigned long long)magma_cache_class_expert_bytes(&c.cls[k]), c.cls[k].n_slot);
        printf(" %llu misses of %zu (%.3f%%), %llu steps wait, %.3f GB read, %.3f us per step",
               (unsigned long long)r.misses, s.n * nu, 100.0 * (double)r.misses / (double)(s.n * nu),
               (unsigned long long)r.waits, r.bytes / 1e9, r.us_per_step);
        if (resplit) printf("; %llu splits by uses, %llu experts moved", (unsigned long long)r.resplits,
                            (unsigned long long)r.moved);
        printf("\n");
        magma_cache_free(&c);
    }
    rc = 0;
done:
    route_steps_free(&s);
    free(table);
    magma_model_close(&m);
    return rc;
}

#define RECOMMEND_STEPS 512           // decode steps timed per cache
#define RECOMMEND_WARM 64             // steps left out of the price: the partial cache fills from empty
// The partial cache's share of the experts: small enough for waits that add several ms to a step, since a
// price resting on less than one, as at three quarters, swings with whatever else the Mac is doing.
#define RECOMMEND_PART 0.5
#define RECOMMEND_GRID 250000000ull   // 0.25 GB between the caches priced
#define RECOMMEND_MAX_CACHES 256

// Feeds ids[0..n) from position 0 after one step that builds the pipelines: per step the wall time
// in ms and the waits of the GPU on the SSD. 0, or -1 after printing the reason.
static int decode_times(engine *e, const uint32_t *ids, uint32_t n, double *ms, uint64_t *waits) {
    if (engine_step(e, ids[0], 0, 0) != 0) return -1;
    magma_fwd_reset(e->f);
    for (uint32_t pos = 0; pos < n; pos++) {
        const uint64_t w0 = magma_experts_load_stats(e->x).waits;
        const double t0 = now();
        if (engine_step(e, ids[pos], pos, 0) != 0) return -1;
        ms[pos] = 1e3 * (now() - t0);
        waits[pos] = magma_experts_load_stats(e->x).waits - w0;
    }
    return 0;
}

// The GPU overhead after a decode: the peak rise of the wired memory (wired_peak) beyond what Metal
// holds, 0 when other processes unwired memory meanwhile. Printed with the run's name; -1 when the
// wired memory was never read.
static int gpu_overhead(const engine *e, const char *run, uint64_t *overhead) {
    const double peak = e->wired_peak;
    if (!(peak > 0)) {
        fprintf(stderr, "the wired memory could not be read during the %s\n", run);
        return -1;
    }
    const double held = (double)magma_gpu_allocated(e->gpu), beyond = peak - held;
    *overhead = beyond > 0 ? (uint64_t)beyond : 0;
    printf("GPU overhead, %s: wired memory rose up to %.3f GB while Metal holds %.3f GB, %.3f GB beyond\n", run,
           peak / 1e9, held / 1e9, beyond / 1e9);
    return 0;
}

#define OVERHEAD_LINE "overhead bytes "  // the last line of `magma overhead`, read back by recommend

// The GPU overhead of the model at path with the budget given: the first
// MAGMA_FWD_UBATCH token ids as a prompt, then RECOMMEND_STEPS decode steps of the next ones, then
// the measure and a last line OVERHEAD_LINE <bytes>. The prompt goes through the batched path
// unless --token-prefill says otherwise: Qwen3.6-35B-A3B's batched prompt left it about 0.08 GB more
// beyond Metal than a decode alone. Its own process gives it a Metal device no earlier run has used,
// which recommend needs (see cmd_recommend).
static int cmd_overhead(const char *path, const char *ids_path) {
    if (!thermal_allows_run("at the start")) return 1;
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    const uint32_t n = MAGMA_FWD_UBATCH + RECOMMEND_STEPS;
    uint64_t overhead = 0;
    int ok = n_ids >= n;
    if (!ok) fprintf(stderr, "%s: %u tokens, the run needs %u\n", ids_path, n_ids, n);
    engine e;
    if (ok && engine_open(&e, path, n) == 0) {
        ok = engine_prompt(&e, ids, MAGMA_FWD_UBATCH, 0) == 0;
        for (uint32_t pos = MAGMA_FWD_UBATCH; ok && pos < n; pos++) ok = engine_step(&e, ids[pos], pos, 0) == 0;
        ok = ok && gpu_overhead(&e, "this run", &overhead) == 0;
        engine_close(&e);
    } else {
        ok = 0;
    }
    free(ids);
    if (ok) printf(OVERHEAD_LINE "%llu\n", (unsigned long long)overhead);
    return ok ? 0 : 1;
}

// Runs `magma --profile <profile> --cache <cache> [--ple <gguf>] [--ahead-fit <file> |
// --no-ahead-fit] overhead <path> <ids>` from this binary and reads its overhead: the child opens the
// model as this run does, the table's file and the read-ahead's matrices included. 0, or -1 after
// printing the reason; the child's other lines pass through.
static int spawn_overhead(const char *path, const char *ids_path, uint64_t cache, uint64_t *overhead) {
    char exe[4096], gb[64];
    uint32_t size = sizeof exe;
    if (_NSGetExecutablePath(exe, &size) != 0) {
        fprintf(stderr, "recommend: the path of this binary is longer than %zu bytes\n", sizeof exe);
        return -1;
    }
    snprintf(gb, sizeof gb, "%.9f", cache / 1e9);
    char *argv[14];
    int n = 0;
    argv[n++] = exe;
    argv[n++] = (char *)magma_opts[MAGMA_OPT_PROFILE].name;
    argv[n++] = (char *)profile_path;
    argv[n++] = (char *)magma_opts[MAGMA_OPT_CACHE].name;
    argv[n++] = gb;
    if (ple_opt) {
        argv[n++] = (char *)magma_opts[MAGMA_OPT_PLE].name;
        argv[n++] = (char *)ple_opt;
    }
    if (ahead_fit_opt) {
        argv[n++] = (char *)magma_opts[MAGMA_OPT_AHEAD_FIT].name;
        argv[n++] = (char *)ahead_fit_opt;
    }
    if (no_ahead_fit_opt) argv[n++] = (char *)magma_opts[MAGMA_OPT_NO_AHEAD_FIT].name;
    argv[n++] = (char *)magma_cmds[MAGMA_CMD_OVERHEAD].name;
    argv[n++] = (char *)path;
    argv[n++] = (char *)ids_path;
    argv[n] = NULL;
    int fd[2];
    if (pipe(fd) != 0) {
        fprintf(stderr, "recommend: pipe: %s\n", strerror(errno));
        return -1;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, fd[0]);
    posix_spawn_file_actions_addclose(&fa, fd[1]);
    fflush(NULL);  // this process's lines first, then the child's
    pid_t pid;
    const int err = posix_spawn(&pid, exe, &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fd[1]);
    if (err != 0) {
        close(fd[0]);
        fprintf(stderr, "recommend: cannot start %s: %s\n", exe, strerror(err));
        return -1;
    }
    FILE *f = fdopen(fd[0], "r");
    char line[512];
    int found = 0;
    while (f && fgets(line, sizeof line, f)) {
        unsigned long long v;
        if (strncmp(line, OVERHEAD_LINE, strlen(OVERHEAD_LINE)) == 0 &&
            sscanf(line + strlen(OVERHEAD_LINE), "%llu", &v) == 1) {
            *overhead = v;
            found = 1;
        } else {
            fputs(line, stdout);
        }
    }
    if (f) fclose(f);
    else close(fd[0]);
    int status;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!found || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "recommend: the streaming run gave no overhead (exit %d)\n",
                WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        return -1;
    }
    return 0;
}

// Prices the expert cache of the model at path on this Mac and saves its recommended and minimum
// caches in the profile. The cost of a wait is measured, not assumed: the token
// ids decode RECOMMEND_STEPS steps with every expert cached and pausing after each router, then
// with RECOMMEND_PART of the experts streaming, and a wait costs the time the second run adds over
// its waits, past the first RECOMMEND_WARM steps. The route trace, replayed through the cache's
// bookkeeping every RECOMMEND_GRID bytes from the smallest cache the store accepts, on the slots a
// partial cache keeps beside its staging slots, gives the waits per token at each
// cache. The GPU overhead saved is the larger of the first run's and of a batched prompt and decode
// streaming at the recommended cache in a process of its own, `magma overhead`:
// Qwen3.6-35B-A3B holds 0.13 GB beyond Metal decoding with every expert cached, 0.23 GB streaming
// after a batched prompt. The profile is checked writable before minutes of runs.
static int cmd_recommend(const char *path, const char *trace_path, const char *ids_path) {
    char err[512];
    if (!thermal_allows_run("at the start")) return 1;
    if (magma_file_writable(profile_path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    uint32_t n_ids;
    uint32_t *ids = read_ids(ids_path, &n_ids);
    if (!ids) return 1;
    static double full_ms[RECOMMEND_STEPS], part_ms[RECOMMEND_STEPS];
    static uint64_t full_w[RECOMMEND_STEPS], part_w[RECOMMEND_STEPS];
    uint64_t experts = 0, overhead = 0;
    int ok = n_ids >= RECOMMEND_STEPS;
    if (!ok) fprintf(stderr, "%s: %u tokens, the runs need %u\n", ids_path, n_ids, RECOMMEND_STEPS);
    uint64_t wired = 0;
    if (ok && magma_wired_bytes(&wired, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        ok = 0;
    }
    for (int run = 0; ok && run < 2; run++) {
        // Run 0: every expert, pausing as the streaming forward does, so the pauses cost both runs.
        budget_opt = (magma_budget_opt){MAGMA_BUDGET_CACHE, run == 0 ? UINT64_MAX : (uint64_t)(RECOMMEND_PART * experts)};
        cache_pauses = run == 0;
        engine e;
        ok = engine_open(&e, path, RECOMMEND_STEPS) == 0;
        if (!ok) break;
        if (run == 0) experts = magma_expert_total(&e.m);
        // The GPU overhead from the first run, not the second: that one shares its Metal device,
        // whose allocation still counts some of the first run's buffers; the streaming measure
        // runs in a process of its own below. The peak, as the budget is a ceiling: the wired
        // memory moves by a few hundredths of a GB from second to second.
        ok = decode_times(&e, ids, RECOMMEND_STEPS, run == 0 ? full_ms : part_ms, run == 0 ? full_w : part_w) == 0;
        if (ok && run == 0) ok = gpu_overhead(&e, "every expert cached", &overhead) == 0;
        engine_close(&e);
        magma_memory_settle(wired);
    }
    free(ids);
    const char *thermal = magma_thermal_name(magma_thermal_state());
    fprintf(stderr, "thermal state after the runs: %s\n", thermal ? thermal : "unknown");
    if (!ok) return 1;
    double added = 0, token_ms = 0, part = 0;
    uint64_t waits = 0;
    for (uint32_t i = RECOMMEND_WARM; i < RECOMMEND_STEPS; i++) {
        token_ms += full_ms[i];
        part += part_ms[i];
        added += part_ms[i] - full_ms[i];
        waits += part_w[i];
    }
    const double n_timed = RECOMMEND_STEPS - RECOMMEND_WARM, wait_ms = waits ? added / (double)waits : 0;
    token_ms /= n_timed;
    printf("every expert cached: %.2f ms per token; a cache of %.2f GB: %.2f ms per token, %.2f waits per token; "
           "a wait costs %.3f ms (steps %u to %u)\n", token_ms, RECOMMEND_PART * experts / 1e9, part / n_timed,
           (double)waits / n_timed, wait_ms, RECOMMEND_WARM, RECOMMEND_STEPS - 1);
    if (!(wait_ms > 0)) {
        fprintf(stderr, "recommend: the run with every expert cached was no faster than the one reading from the SSD, "
                        "%.2f ms over %llu waits: the Mac was at work or its memory full. Close some apps and measure "
                        "again\n", added, (unsigned long long)waits);
        return 1;
    }
    magma_model m;
    if (magma_model_open(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    int32_t *table = malloc((size_t)m.hp.n_layer * m.hp.n_expert * sizeof *table);
    route_steps s = {0};
    uint64_t cache[RECOMMEND_MAX_CACHES], cache_floor;
    double per_token[RECOMMEND_MAX_CACHES];
    int n = 0, rc = 1;
    if (!table) {
        fprintf(stderr, "out of memory\n");
        goto done;
    }
    // The decode's caches: the area a prompt borrows is back before any step reads them.
    if (magma_experts_floor(&m, 0, &cache_floor, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        goto done;
    }
    if (read_route_steps(trace_path, &m, &s) != 0) goto done;
    const double tokens = (double)s.n / m.hp.n_layer;
    printf("%zu steps of %s, %.0f tokens; caches every %.2f GB from the smallest of %.2f GB:\n", s.n, trace_path,
           tokens, RECOMMEND_GRID / 1e9, cache_floor / 1e9);
    for (uint64_t b = RECOMMEND_GRID; n < RECOMMEND_MAX_CACHES; b = b + RECOMMEND_GRID < experts ? b + RECOMMEND_GRID
                                                                                               : experts) {
        magma_cache c = {0};
        cache_run r;
        // Below the smallest cache the store accepts, skip; decode has every slot of
        // the budget, the staging sets being lent only to prompts.
        if (b >= cache_floor) {
            if (simulate_cache(&m, b, 0, &s, table, &c, &r) != 0) {
                magma_cache_free(&c);
                goto done;
            }
            magma_cache_free(&c);
            cache[n] = b;
            per_token[n] = (double)r.waits / tokens;
            const double ms = token_ms + per_token[n] * wait_ms;
            printf("  %5.2f GB: %6.2f waits per token, %.2f ms per token, %.1f tok/s, %.1f%% of every expert's\n",
                   b / 1e9, per_token[n], ms, 1e3 / ms, 100 * token_ms / ms);
            n++;
        }
        if (b == experts) break;
    }
    uint64_t rec, min, streaming;
    magma_profile p;
    if (magma_budget_pick(cache, per_token, n, token_ms, wait_ms, &rec, &min, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        goto done;
    }
    if (spawn_overhead(path, ids_path, rec, &streaming) != 0) goto done;
    if (streaming > overhead) overhead = streaming;
    if (magma_profile_load(&p, profile_path, err, sizeof err) != 0 ||
        magma_profile_set_cache(&p, path, rec, min, overhead, err, sizeof err) != 0 ||
        magma_profile_write(&p, profile_path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        goto done;
    }
    printf("recommended cache %.2f GB (%.0f%% of the speed with every expert), minimum %.2f GB (%.0f%%), GPU "
           "overhead %.2f GB, saved in %s\n", rec / 1e9, 100 * MAGMA_RECOMMEND_SHARE, min / 1e9,
           100 * MAGMA_MINIMUM_SHARE, overhead / 1e9, profile_path);
    rc = 0;
done:
    route_steps_free(&s);
    free(table);
    magma_model_close(&m);
    return rc;
}

// Reads a whole file. NULL with the reason printed; an empty file gives a 1-byte buffer.
static uint8_t *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    size_t cap = 1 << 16, n = 0;
    uint8_t *data = malloc(cap);
    while (data) {
        n += fread(data + n, 1, cap - n, f);
        if (n < cap) break;
        uint8_t *more = realloc(data, 2 * cap);
        if (!more) {
            free(data);
            data = NULL;
            break;
        }
        data = more;
        cap *= 2;
    }
    const int bad = !data || ferror(f);
    fclose(f);
    if (bad) {
        fprintf(stderr, "%s: %s\n", path, data ? "read error" : "out of memory");
        free(data);
        return NULL;
    }
    *len = n;
    return data;
}

// Opens only the vocabulary of the model file: no weights, no GPU.
static magma_tokenizer *open_vocab(const char *path, magma_gguf *g) {
    char err[512];
    if (magma_gguf_open(g, path, NULL, err, sizeof err) != 0) {  // the tokenizer checks its own keys
        fprintf(stderr, "%s\n", err);
        return NULL;
    }
    magma_tokenizer *t = magma_tok_load(g, err, sizeof err);
    if (!t) {
        fprintf(stderr, "vocabulary: %s\n", err);
        magma_gguf_close(g);
    }
    return t;
}

// The token ids of one text file into out_path, space separated.
static int tokenize_file(const magma_tokenizer *t, const char *text_path, const char *out_path) {
    size_t len = 0, n = 0, cap = 0;
    uint32_t *ids = NULL;
    uint8_t *text = read_file(text_path, &len);
    int rc = 1;
    if (!text) return 1;
    const double t0 = now();
    if (magma_tok_encode(t, text, len, 1, &ids, &n, &cap) != 0) {
        fprintf(stderr, "out of memory tokenizing %s\n", text_path);
        goto done;
    }
    const double t1 = now();
    FILE *f = fopen(out_path, "w");
    if (!f) {
        fprintf(stderr, "cannot write %s: %s\n", out_path, strerror(errno));
        goto done;
    }
    for (size_t i = 0; i < n; i++) fprintf(f, i ? " %u" : "%u", ids[i]);
    fputc('\n', f);
    if (fclose(f) != 0) {
        fprintf(stderr, "cannot write %s\n", out_path);
        goto done;
    }
    printf("%zu tokens from %zu bytes in %.1f ms: %s\n", n, len, 1e3 * (t1 - t0), out_path);
    rc = 0;
done:
    free(ids);
    free(text);
    return rc;
}

// The bytes of one file of token ids into out_path.
static int detokenize_file(const magma_tokenizer *t, const char *ids_path, const char *out_path) {
    uint32_t n = 0;
    uint32_t *ids = read_ids(ids_path, &n);
    if (!ids) return 1;
    FILE *f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s: %s\n", out_path, strerror(errno));
        free(ids);
        return 1;
    }
    size_t bytes = 0;
    for (uint32_t i = 0; i < n; i++) {
        size_t len;
        const uint8_t *p = magma_tok_piece(t, ids[i], &len);
        if (!p) {
            fprintf(stderr, "token %u at %u is outside the vocabulary of %u\n", ids[i], i, magma_tok_n_vocab(t));
            fclose(f);
            free(ids);
            return 1;
        }
        fwrite(p, 1, len, f);
        bytes += len;
    }
    free(ids);
    if (fclose(f) != 0) {
        fprintf(stderr, "cannot write %s\n", out_path);
        return 1;
    }
    printf("%u tokens to %zu bytes: %s\n", n, bytes, out_path);
    return 0;
}

// The read-ahead's matrices (aheadfit.h) of the model at path into out, fitted on what it computes
// reading the first AHEAD_TOKENS tokens of text_path: a batched prompt whose router inputs, one token
// in AHEAD_EVERY, go to an unnamed file beside out, layer by layer; then, the engine closed and its
// memory free, the fit. An eighth of the rows, the text's end, is held out and scored.
// With routes_path the routes of every token read go there, a trace recommend sizes the cache by.
#define AHEAD_TOKENS 32768
#define AHEAD_EVERY 4
#define AHEAD_LEAST 4096  // tokens: fewer leave the fit without rows enough to hold any out
#define AHEAD_CALL (MAGMA_FWD_GROUP * MAGMA_FWD_UBATCH)  // tokens a prompt call, a whole group's
_Static_assert(AHEAD_CALL % AHEAD_EVERY == 0, "a call starts on a kept token");

// bytes of memory over a file beside out that no name leads to, gone with the mapping. NULL with the
// reason printed.
static _Float16 *ahead_rows_map(const char *out, size_t bytes) {
    char name[PATH_MAX];
    void *p = MAP_FAILED;
    int fd = -1;
    if (snprintf(name, sizeof name, "%s.rows.XXXXXX", out) < (int)sizeof name && (fd = mkstemp(name)) >= 0) {
        unlink(name);
        // The room taken now: a page written past a full disk would end the process.
        fstore_t room = {.fst_flags = F_ALLOCATEALL, .fst_posmode = F_PEOFPOSMODE, .fst_length = (off_t)bytes};
        if (fcntl(fd, F_PREALLOCATE, &room) == 0 && ftruncate(fd, (off_t)bytes) == 0)
            p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    }
    if (p == MAP_FAILED) fprintf(stderr, "%s.rows, %.2f GB: %s\n", out, bytes / 1e9, strerror(errno));
    if (fd >= 0) close(fd);
    return p == MAP_FAILED ? NULL : p;
}

// The first tokens of a text, at most AHEAD_TOKENS and at least AHEAD_LEAST, by path's vocabulary.
// NULL with the reason printed.
static uint32_t *ahead_ids(const char *path, const char *text_path, uint32_t *n) {
    size_t len = 0, n_text = 0, cap = 0;
    uint32_t *ids = NULL;
    uint8_t *text = read_file(text_path, &len);
    if (!text) return NULL;
    magma_gguf g;
    magma_tokenizer *tok = open_vocab(path, &g);
    int ok = tok != NULL;
    if (ok && magma_tok_encode(tok, text, len, 1, &ids, &n_text, &cap) != 0) {
        fprintf(stderr, "out of memory tokenizing %s\n", text_path);
        ok = 0;
    }
    if (tok) {
        magma_tok_free(tok);
        magma_gguf_close(&g);
    }
    free(text);
    if (ok && n_text < AHEAD_LEAST) {
        fprintf(stderr, "%s: %zu tokens, %d at least\n", text_path, n_text, AHEAD_LEAST);
        ok = 0;
    }
    if (!ok) {
        free(ids);
        return NULL;
    }
    *n = n_text < AHEAD_TOKENS ? (uint32_t)n_text : AHEAD_TOKENS;
    return ids;
}

// The routes of the last prompt call's n tokens, the first at pos, as magma_fwd_write_route's lines
// without the weights and the prediction: token by token, its layers in turn.
static void ahead_write_routes(const engine *e, uint32_t pos, uint32_t n, FILE *out) {
    const uint32_t nl = e->m.hp.n_layer, nu = e->m.hp.n_expert_used;
    for (uint32_t t = 0; t < n; t++)
        for (uint32_t il = 0; il < nl; il++) {
            const int32_t *ids = magma_fwd_prompt_routes(e->f, il) + (size_t)t * nu;
            fprintf(out, "route %u %u ids=", pos + t, il);
            for (uint32_t s = 0; s < nu; s++) fprintf(out, "%s%d", s ? "," : "", ids[s]);
            fprintf(out, " \n");
        }
}

static int cmd_ahead(const char *path, const char *text_path, const char *out, const char *routes_path) {
    char err[512], beside[PATH_MAX];
    if (!out) {
        if (snprintf(beside, sizeof beside, "%s.ahead", path) >= (int)sizeof beside) {
            fprintf(stderr, "%s: path too long\n", path);
            return 1;
        }
        out = beside;
    }
    // Refused before the minutes of GPU, as the fit's own write would be after them.
    if (access(out, F_OK) == 0) {
        fprintf(stderr, "%s exists: remove it to make it again\n", out);
        return 1;
    }
    uint32_t n;
    uint32_t *ids = ahead_ids(path, text_path, &n);
    if (!ids) return 1;
    const uint32_t n_rows = (n + AHEAD_EVERY - 1) / AHEAD_EVERY, n_held = n_rows / 8;
    engine e;
    no_ahead_fit_opt = 1;  // a prompt reads ahead by its own routes, and a file of another model must not stop it
    if (engine_open(&e, path, n) != 0) {
        free(ids);
        return 1;
    }
    const uint32_t n_layer = e.m.hp.n_layer, n_embd = e.m.hp.n_embd;
    const size_t row = n_embd * sizeof(_Float16), bytes = (size_t)n_layer * n_rows * row;
    _Float16 *rows = ahead_rows_map(out, bytes);
    int ok = rows && magma_fwd_keep_prompt_inputs(e.f, AHEAD_EVERY, AHEAD_CALL / AHEAD_EVERY, err, sizeof err) == 0;
    if (rows && !ok) fprintf(stderr, "%s\n", err);
    FILE *routes = NULL;
    if (ok && routes_path && !(routes = fopen(routes_path, "w"))) {
        fprintf(stderr, "%s: %s\n", routes_path, strerror(errno));
        ok = 0;
    }
    const double t0 = now();
    for (uint32_t at = 0; ok && at < n; at += AHEAD_CALL) {
        const uint32_t k = n - at < AHEAD_CALL ? n - at : AHEAD_CALL, r = (k + AHEAD_EVERY - 1) / AHEAD_EVERY;
        if (!(ok = engine_prompt(&e, ids + at, k, at) == 0)) break;
        for (uint32_t il = 0; il < n_layer; il++)
            memcpy(rows + ((size_t)il * n_rows + at / AHEAD_EVERY) * n_embd, magma_fwd_prompt_inputs(e.f, il), r * row);
        if (routes) ahead_write_routes(&e, at, k, routes);
        printf("%u of %u tokens read, %.0f s\n", at + k, n, now() - t0);
        fflush(stdout);
    }
    if (routes && (ferror(routes) | (fclose(routes) != 0)) && ok) {
        fprintf(stderr, "%s: write failed\n", routes_path);
        ok = 0;
    }
    engine_close(&e);
    free(ids);
    magma_model m;
    magma_aheadfit_score s;
    const double t1 = now();
    if (ok) {
        if ((ok = magma_model_open(&m, path, err, sizeof err) == 0)) {
            if ((ok = magma_aheadfit_write(&m, rows, n_rows, n_held, out, &s, err, sizeof err) == 0))
                printf("%s: fitted on %u tokens in %.1f s; on the %u held out the guess names %.2f of the next "
                       "layer's %u experts, %.2f without the file\n",
                       out, n_rows - n_held, now() - t1, n_held, s.fit, m.hp.n_expert_used, s.router);
            magma_model_close(&m);
        }
        if (!ok) fprintf(stderr, "%s\n", err);
    }
    if (rows) munmap(rows, bytes);
    return ok ? 0 : 1;
}

// Token ids of text files, as llama.cpp's /tokenize gives them (special tokens parsed, the BOS
// and EOS the file asks for added), or the bytes of id files back, as its token_to_piece with
// special tokens shown; pairs of input and output, the vocabulary loaded once.
static int cmd_tokens(const char *path, int decode, int n_pairs, char **pairs) {
    magma_gguf g;
    const double t0 = now();
    magma_tokenizer *t = open_vocab(path, &g);
    if (!t) return 1;
    printf("vocabulary of %u tokens, %u special, loaded in %.0f ms\n", magma_tok_n_vocab(t), magma_tok_n_special(t),
           1e3 * (now() - t0));
    int rc = 0;
    for (int i = 0; i < n_pairs && rc == 0; i++)
        rc = decode ? detokenize_file(t, pairs[2 * i], pairs[2 * i + 1]) : tokenize_file(t, pairs[2 * i], pairs[2 * i + 1]);
    magma_tok_free(t);
    magma_gguf_close(&g);
    return rc;
}

// The prompt of one chat completions body into out_path.
static int render_file(const magma_chat_template *t, const char *req_path, const char *out_path) {
    char err[512];
    size_t len = 0;
    uint8_t *text = read_file(req_path, &len);
    if (!text) return 1;
    magma_bytes prompt = {0};
    magma_json_doc *d = magma_json_parse((const char *)text, len, err, sizeof err);
    int rc = 1;
    if (!d || magma_chat_render(t, magma_json_root(d), &prompt, NULL, NULL, err, sizeof err) != 0) {
        fprintf(stderr, "%s: %s\n", req_path, err);
        goto done;
    }
    FILE *f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s: %s\n", out_path, strerror(errno));
        goto done;
    }
    fwrite(prompt.p, 1, prompt.n, f);
    if (fclose(f) != 0) {
        fprintf(stderr, "cannot write %s\n", out_path);
        goto done;
    }
    printf("%zu bytes of prompt: %s\n", prompt.n, out_path);
    rc = 0;
done:
    magma_bytes_free(&prompt);
    magma_json_free(d);
    free(text);
    return rc;
}

// Chat prompts as llama.cpp's /apply-template renders them, for pairs of request and output;
// refused when the file's chat template is not the one the engine renders. A refused request
// writes no output and the next pairs still run, so one call checks refusals too.
static int cmd_render(const char *path, int n_pairs, char **pairs) {
    char err[512];
    magma_gguf g;
    if (magma_gguf_open(&g, path, NULL, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    int rc = 0;
    magma_chat_template t;
    if (magma_chat_check(&g, &t, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        rc = 1;
    } else {
        for (int i = 0; i < n_pairs; i++) rc |= render_file(&t, pairs[2 * i], pairs[2 * i + 1]);
    }
    magma_gguf_close(&g);
    return rc;
}

// The server's reply parse and grammar on the cases of ref_path, into out_path (server.h).
static int cmd_replyparse(const char *path, const char *ref_path, const char *out_path) {
    char err[512];
    magma_gguf g;
    if (magma_gguf_open(&g, path, NULL, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    size_t len = 0;
    uint8_t *ref = read_file(ref_path, &len);
    FILE *out = ref ? fopen(out_path, "wb") : NULL;
    int rc = 1;
    if (ref && !out) fprintf(stderr, "cannot write %s: %s\n", out_path, strerror(errno));
    if (out) {
        rc = magma_serve_replyparse(&g, (const char *)ref, len, out) != 0;
        if (fclose(out) != 0) {
            fprintf(stderr, "cannot write %s\n", out_path);
            rc = 1;
        }
    }
    free(ref);
    magma_gguf_close(&g);
    return rc;
}

static int put_field(magma_bytes *b, const char *key, const char *s, size_t n) {
    return magma_bytes_puts(b, ",\"") || magma_bytes_puts(b, key) || magma_bytes_puts(b, "\":\"") ||
           magma_json_escape(b, s, n) || magma_bytes_puts(b, "\"");
}

// One case of cmd_toolgrammar as a line: {name, grammar, starts, warnings} or {name, error}.
static int toolgrammar_line(const magma_json *c, magma_bytes *b) {
    const magma_json *name = magma_json_get(c, "name");
    if (!name || name->type != MAGMA_J_STRING) {
        fprintf(stderr, "toolgrammar: a case has no name\n");
        return -1;
    }
    char err[8192];
    magma_tools t;
    int oom = magma_bytes_puts(b, "{\"name\":\"") || magma_json_escape(b, name->str.s, name->str.len) ||
              magma_bytes_puts(b, "\"");
    if (magma_tools_read_unguarded(MAGMA_CHAT_QWEN4, magma_json_get(c, "tools"), &t, err, sizeof err) != 0)
        return oom || put_field(b, "error", err, strlen(err)) || magma_bytes_puts(b, "}\n") ? -1 : 0;
    oom = oom || put_field(b, "grammar", t.grammar.p, t.grammar.n) || put_field(b, "warnings", t.warnings.p, t.warnings.n) ||
          magma_bytes_puts(b, ",\"starts\":{");
    int first = 1;
    for (uint32_t i = 0; i < t.n && !oom; i++) {
        for (uint32_t j = 0; j < t.tool[i].n_param && !oom; j++) {
            const char *start = t.tool[i].param[j].start;
            if (!start) continue;
            char key[48];
            snprintf(key, sizeof key, "%s\"tool-%u-arg-%u\":\"", first ? "" : ",", i, j);
            oom = magma_bytes_puts(b, key) || magma_json_escape(b, start, strlen(start)) || magma_bytes_puts(b, "\"");
            first = 0;
        }
    }
    magma_tools_free(&t);
    return oom || magma_bytes_puts(b, "}}\n") ? -1 : 0;
}

// Each case's tool schemas as Qwen4's server converts them, without the server's
// refusals, to compare with llama.cpp's conversion: a JSON array of {name, tools} in, one JSON line per case out.
static int cmd_toolgrammar(const char *cases_path, const char *out_path) {
    size_t len = 0;
    uint8_t *text = read_file(cases_path, &len);
    if (!text) return 1;
    char err[512];
    magma_json_doc *d = magma_json_parse((const char *)text, len, err, sizeof err);
    const magma_json *cases = d ? magma_json_root(d) : NULL;
    if (!d) fprintf(stderr, "%s: %s\n", cases_path, err);
    else if (cases->type != MAGMA_J_ARRAY) fprintf(stderr, "%s: not an array of cases\n", cases_path);
    FILE *out = cases && cases->type == MAGMA_J_ARRAY ? fopen(out_path, "wb") : NULL;
    if (cases && cases->type == MAGMA_J_ARRAY && !out) fprintf(stderr, "cannot write %s: %s\n", out_path, strerror(errno));
    int rc = !out;
    magma_bytes line = {0};
    for (size_t i = 0; out && !rc && i < cases->arr.n; i++) {
        line.n = 0;
        rc = toolgrammar_line(cases->arr.v[i], &line) != 0 || fwrite(line.p, 1, line.n, out) != line.n;
    }
    if (out && (fclose(out) != 0 || rc)) {
        fprintf(stderr, "toolgrammar: %s not written whole\n", out_path);
        rc = 1;
    }
    magma_bytes_free(&line);
    magma_json_free(d);
    free(text);
    return rc;
}

// The server's driver (magma_serve_driver): plain decoding, or the MTP or DFlash driver.
static int serve_prompt(void *ctx, const uint32_t *tokens, uint32_t n, uint32_t pos) {
    return engine_prompt(ctx, tokens, n, pos);
}
static int serve_step(void *ctx, const uint32_t *before, uint32_t token, uint32_t pos, uint32_t left) {
    return engine_advance(ctx, before, token, pos, left);
}
static int serve_room(void *ctx, uint32_t positions) { return engine_room(ctx, positions, 1); }
static const float *serve_logits(void *ctx) { return engine_logits(ctx); }
static void serve_top(void *ctx, uint32_t top) { magma_fwd_set_top(((engine *)ctx)->f, top); }
static int serve_draw(void *ctx, int noise, uint64_t key, float temp) {
    const engine *e = ctx;
    if (!e->df) return 0;
    const magma_df_draw w = {key, temp};
    magma_dflash_draw(e->df, noise ? &w : NULL);
    return noise;
}
static void serve_whole(void *ctx) {
    const engine *e = ctx;
    magma_fwd_head_whole(e->f, e->row);
}
static int serve_settle(void *ctx, uint32_t token) {
    engine *e = ctx;
    if (!e->queue_b) return engine_settle(e) ? -1 : 0;
    // left 1: the step queues nothing after it
    if (engine_step_queued(e, token, magma_fwd_position(e->f) - 1, 1) != 0) return -1;
    return engine_settle(e) ? -1 : 1;
}
static int serve_finish(void *ctx) {
    mtp_stats st;
    const int rc = engine_finish(ctx, &st);
    // Scripts may read these lines: keep the wording.
    if (st.drafts && ((const engine *)ctx)->df)
        fprintf(stderr, "chat: %u DFlash drafts in %.2f s, %u checked, %u accepted (%.1f%%), %u plain forwards; "
                "vocabulary: %u narrow, %u listed, %u wide, %u whole; %u steps copied from the text\n",
                st.drafts, st.t, st.checked, st.accepted, st.checked ? 100.0 * st.accepted / st.checked : 0, st.plain,
                st.vocab[0], st.vocab[1], st.vocab[2], st.vocab[3], st.copies);
    else if (st.drafts)
        fprintf(stderr, "chat: %u MTP drafts in %.2f s, %u checked, %u accepted (%.1f%%), %u under the floor, %u plain "
                "forwards\n", st.drafts, st.t, st.checked, st.accepted, st.checked ? 100.0 * st.accepted / st.checked : 0,
                st.floor, st.plain);
    return rc;
}

// The warm window of magma serve (magma_serve_driver's keep and rest): one line with
// the wall clock when anything changed.
// Before a prompt the weights and the drafter are locked, read back at once if macOS dropped them;
// the expert cache is locked after a request, once Metal has wired its pages, so never on the call
// that wakes it (magma_experts_wake).
static void serve_keep(void *ctx) {
    engine *e = ctx;
    char err[512], at[16], line[256] = "";
    size_t used = 0;
    const int woke = e->x ? magma_experts_wake(e->x, err, sizeof err) : 0;
    if (woke < 0) fprintf(stderr, "warning: keep warm: %s; the experts at 3 bits are read at 2\n", err);
    if (woke) used += (size_t)snprintf(line + used, sizeof line - used, "; awake, the expert cache empty");
    const double t0 = now();
    const int64_t weights = magma_weights_hold(&e->w, 1, err, sizeof err);
    if (weights < 0) fprintf(stderr, "warning: keep warm: %s; the weights stay unlocked\n", err);
    const int64_t drafter = e->df ? magma_dflash_hold(e->df, 1, err, sizeof err) : 0;
    if (drafter < 0) fprintf(stderr, "warning: keep warm: %s; the drafter stays unlocked\n", err);
    const double t1 = now();
    if (weights > 0 || drafter > 0)
        used += (size_t)snprintf(line + used, sizeof line - used, "; the weights' %.2f GB and the drafter's %.2f GB "
                                 "locked in %.2f s", weights > 0 ? weights / 1e9 : 0, drafter > 0 ? drafter / 1e9 : 0,
                                 t1 - t0);
    const int64_t cache = e->x && !woke ? magma_experts_hold(e->x, 1, err, sizeof err) : 0;
    if (cache < 0) fprintf(stderr, "warning: keep warm: %s; the expert cache stays unlocked\n", err);
    if (cache > 0)
        snprintf(line + used, sizeof line - used, "; the expert cache's %.2f GB locked in %.2f s", cache / 1e9,
                 now() - t1);
    if (line[0]) fprintf(stderr, "keep warm: %s%s\n", wall_clock(time(NULL), at, sizeof at), line);
}
static int serve_rest(void *ctx) {
    engine *e = ctx;
    char err[512], at[16];
    const double t0 = now();
    const int64_t given = e->x ? magma_experts_rest(e->x, err, sizeof err) : 0;
    if (given < 0) {
        fprintf(stderr, "keep warm: %s\n", err);
        return -1;
    }
    magma_weights_hold(&e->w, 0, NULL, 0);
    if (e->df) magma_dflash_hold(e->df, 0, NULL, 0);
    fprintf(stderr, "keep warm: %s; rested, the expert cache's %.2f GB given back, the weights and the drafter "
            "unlocked, in %.2f s\n", wall_clock(time(NULL), at, sizeof at), given / 1e9, now() - t0);
    return 0;
}

// The OpenAI-compatible server of server.h on the model, with the options of llama-server it
// takes and the registry's defaults (opts.c), so a client runs against either.
static int cmd_serve(const char *path, const magma_args *a) {
    magma_serve_opt o = {
        .model_path = path,
        .host = magma_args_text(a, MAGMA_OPT_HOST),
        .port = (int)magma_args_num(a, MAGMA_OPT_PORT),
        .docker = magma_args_has(a, MAGMA_OPT_DOCKER),
        .n_ctx = (uint32_t)magma_args_num(a, MAGMA_OPT_CTX),
        .reasoning_budget = (int32_t)magma_args_num(a, MAGMA_OPT_REASONING_BUDGET),
        .reasoning_budget_message = magma_args_text(a, MAGMA_OPT_REASONING_BUDGET_MESSAGE),
        .state_dir = magma_args_text(a, MAGMA_OPT_STATE_DIR),
        .state_convs = (uint32_t)magma_args_num(a, MAGMA_OPT_STATE_CONVS),
        .state_gb = (float)magma_args_num(a, MAGMA_OPT_STATE_GB),
        .state_idle_s = (uint32_t)magma_args_num(a, MAGMA_OPT_STATE_IDLE),
        .keep_warm_s = (uint32_t)magma_args_num(a, MAGMA_OPT_KEEP_WARM)};
    magma_args_sampling(a, &o.sampling, &o.sampling_off);
    const uint32_t mtp_head = (uint32_t)magma_args_num(a, MAGMA_OPT_MTP_HEAD);
    const int mtp = magma_args_has(a, MAGMA_OPT_MTP);
    const float mtp_floor = (float)magma_args_num(a, MAGMA_OPT_MTP_FLOOR);
    const char *dflash = engine_drafter(a, path, "serve: ");
    // The MTP step's states and the MTP layer go in the budget's fixed part (engine_open); magma
    // wizard plans the same (wizard_plan). The DFlash drafter, its 8-row step and the output head's
    // codes too, which the wizard does not plan.
    open_step = dflash ? MAGMA_DF_BLOCK : mtp ? MAGMA_FWD_MTP_STEP : 0;
    open_mtp = mtp;
    open_dflash = dflash;
    open_screen = 1;
    open_grow = 1;
    engine e;
    open_fill = 0;
    const int opened = engine_open(&e, path, o.n_ctx);
    open_grow = 0;
    open_step = 0;
    open_mtp = 0;
    open_dflash = NULL;
    open_screen = 0;
    open_fill = 1;
    if (opened != 0) return 1;
    if (e.df)
        printf("serve: drafting %u tokens a cycle with the DFlash 2 drafter of %s, %.3f GB in the budget's fixed part\n",
               MAGMA_DF_BLOCK - 1, dflash, magma_dflash_bytes(e.df) / 1e9);
    char err[512];
    if (mtp && magma_fwd_set_mtp_head(e.f, mtp_head < e.m.hp.n_vocab ? mtp_head : e.m.hp.n_vocab, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        engine_close(&e);
        return 1;
    }
    e.mtp = mtp;
    e.mtp_floor = mtp_floor;
    if (mtp)
        printf("serve: drafting one token a step with the MTP layer, %.3f GB in the budget's fixed part, its head on %u "
               "rows, floor %.2f\n",
               magma_fwd_mtp_bytes(e.f) / 1e9, magma_fwd_mtp_head(e.f), mtp_floor);
    o.n_logits = e.m.hp.n_vocab;
    if (engine_queue_on(&e, 0) != 0) {
        engine_close(&e);
        return 1;
    }
    if (e.queue) printf("serve: each step's next forward encoded while the GPU runs it (--no-queue: after)\n");
    const magma_serve_driver drv = {.room = serve_room, .prompt = serve_prompt, .step = serve_step, .logits = serve_logits,
                                    .finish = serve_finish, .settle = serve_settle, .keep = serve_keep,
                                    .rest = serve_rest, .top = serve_top, .whole = serve_whole, .draw = serve_draw, .ctx = &e};
    // The server holds the Mac awake a request at a time: between two the Mac may sleep.
    magma_awake_end();
    const int rc = magma_serve(&o, &e.m.gguf, e.f, &drv);
    engine_close(&e);
    return rc ? 1 : 0;
}

// The options before the command, from the registry's parse (opts.h), into the globals the engine
// reads.
static void use_engine_options(const magma_args *a) {
    profile_path = magma_args_has(a, MAGMA_OPT_PROFILE) ? magma_args_text(a, MAGMA_OPT_PROFILE) : magma_profile_default();
    budget_opt = magma_args_budget(a);
    cache_pauses = magma_args_has(a, MAGMA_OPT_PAUSES);
    token_prefill = magma_args_has(a, MAGMA_OPT_TOKEN_PREFILL);
    if (magma_args_has(a, MAGMA_OPT_AHEAD)) ahead_opt = (int)magma_args_num(a, MAGMA_OPT_AHEAD);
    if (magma_args_has(a, MAGMA_OPT_AHEAD_WIDE)) ahead_wide_opt = (int)magma_args_num(a, MAGMA_OPT_AHEAD_WIDE);
    ahead_fit_opt = magma_args_text(a, MAGMA_OPT_AHEAD_FIT);
    no_ahead_fit_opt = magma_args_has(a, MAGMA_OPT_NO_AHEAD_FIT);
    if ((pause_spin_set = magma_args_has(a, MAGMA_OPT_PAUSE_SPIN)))
        pause_spin_s = a->v[MAGMA_OPT_PAUSE_SPIN].word ? -1.0 : 1e-6 * magma_args_num(a, MAGMA_OPT_PAUSE_SPIN);
    if (magma_args_has(a, MAGMA_OPT_PAUSE_SPLIT)) pause_split_opt = (int)magma_args_num(a, MAGMA_OPT_PAUSE_SPLIT);
    kv_opt = magma_args_kv(a);
    fast_opt = magma_args_has(a, MAGMA_OPT_FAST);
    no_follow_opt = magma_args_has(a, MAGMA_OPT_NO_FOLLOW);
    no_queue_opt = magma_args_has(a, MAGMA_OPT_NO_QUEUE);
    whole_head_opt = magma_args_has(a, MAGMA_OPT_WHOLE_HEAD);
    draft_ranges_opt = magma_args_has(a, MAGMA_OPT_DRAFT_RANGES);
    whole_kv_opt = magma_args_has(a, MAGMA_OPT_WHOLE_KV);
    follow_wobble = (uint64_t)(magma_args_num(a, MAGMA_OPT_FOLLOW_WOBBLE) * 1e9);
    check_qsa = magma_args_has(a, MAGMA_OPT_CHECK_QSA);
    dense_attention = magma_args_has(a, MAGMA_OPT_DENSE_ATTENTION);
    // The 8-bit cache keeps halves for the dense positions only (magma_fwd_new): the registry refuses
    // --kv-q8 beside dense attention; without it, kv_q8_pick takes 8 bits from MAGMA_KV_Q8_FROM_CTX up.
    if (dense_attention) kv_opt = MAGMA_KV_F16;
    // The upper bound is the model's count, known at the open (magma_model_open); 0 keeps it.
    magma_model_set_experts((uint32_t)magma_args_num(a, MAGMA_OPT_EXPERTS));
    ple_opt = magma_args_text(a, MAGMA_OPT_PLE);
    magma_model_set_ple(ple_opt);
}

static int dispatch(int argc, char **argv);

// magma run: the command line a settings file stands for (magma_settings_argv), printed, then
// parsed and run as if typed, so the file's values pass the same checks.
static int cmd_run(const char *path, int print_settings, const char *argv0) {
    char err[512];
    int n;
    char **v;
    if (magma_settings_argv(path, argv0, &n, &v, err, sizeof err) != 0) {
        fprintf(stderr, "run: %s\n", err);
        return 2;
    }
    fprintf(stderr, "run: ");
    magma_print_command(stderr, n, v);
    int rc = 2;
    char **w = malloc((size_t)(n + 2) * sizeof *w);
    if (!w) {
        fprintf(stderr, "out of memory\n");
    } else {
        // --print-settings given to run goes to the command the file holds.
        int k = 0;
        w[k++] = v[0];
        if (print_settings) w[k++] = (char *)magma_opts[MAGMA_OPT_PRINT_SETTINGS].name;
        for (int i = 1; i < n; i++) w[k++] = v[i];
        w[k] = NULL;
        rc = dispatch(k, w);
        free(w);
    }
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
    return rc;
}

static int run_command(const magma_args *a, const char *argv0) {
    if (magma_args_has(a, MAGMA_OPT_PRINT_SETTINGS) && a->cmd != MAGMA_CMD_RUN) {
        magma_args_print(stdout, a);
        return 0;
    }
    use_engine_options(a);
    char **const P = a->pos;
    const int n = a->n_pos;
    uint32_t count, first_call = 0, kv_window, step_n = 1;
    // The parser checked the arguments' count (magma_cmds); the cases check their values.
    switch (a->cmd) {
    case MAGMA_CMD_SERVE:
        return cmd_serve(P[0], a);
    case MAGMA_CMD_BENCHMARK:
        return magma_benchmark(a, stdout);
    case MAGMA_CMD_REALIGN:
    case MAGMA_CMD_MIX:
    case MAGMA_CMD_DRAFTER: {
        char err[1024];
        const int rc = a->cmd == MAGMA_CMD_REALIGN ? magma_realign(P[0], P[1], stdout, err, sizeof err)
                       : a->cmd == MAGMA_CMD_MIX   ? magma_mix(P[0], P[1], P[2], P[3], stdout, err, sizeof err)
                                                   : magma_dfconvert(P[0], P[1], stdout, err, sizeof err);
        if (rc == 0) return 0;
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    case MAGMA_CMD_AHEAD:
        return cmd_ahead(P[0], magma_args_has(a, MAGMA_OPT_TEXT) ? magma_args_text(a, MAGMA_OPT_TEXT) : magma_ahead_text(),
                         n == 2 ? P[1] : NULL,
                         magma_args_has(a, MAGMA_OPT_ROUTES) ? magma_args_text(a, MAGMA_OPT_ROUTES) : NULL);
    case MAGMA_CMD_SETUP:
    case MAGMA_CMD_UNINSTALL:
    case MAGMA_CMD_LS:
    case MAGMA_CMD_ADD:
    case MAGMA_CMD_DEFAULT:
    case MAGMA_CMD_RM: {
        char err[512], map[PATH_MAX];
        if (magma_models_path(map, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        const int yes = magma_args_has(a, MAGMA_OPT_YES);
        return a->cmd == MAGMA_CMD_SETUP ? magma_setup(map, profile_path, n ? P[0] : NULL, yes, stdin, stdout)
               : a->cmd == MAGMA_CMD_UNINSTALL ? magma_uninstall(map, yes, stdin, stdout)
               : a->cmd == MAGMA_CMD_LS        ? magma_models_ls(map, stdout)
               : a->cmd == MAGMA_CMD_ADD       ? magma_models_add_cmd(map, a, stdout)
               : a->cmd == MAGMA_CMD_DEFAULT   ? magma_models_default_cmd(map, P[0], stdout)
                                               : magma_models_rm_cmd(map, P[0], stdin, stdout);
    }
    case MAGMA_CMD_RUN:
        return cmd_run(P[0], magma_args_has(a, MAGMA_OPT_PRINT_SETTINGS), argv0);
    case MAGMA_CMD_WIZARD:
        return magma_wizard(n ? P[0] : MAGMA_WIZARD_FILE, argv0, profile_path, stdin, stdout);
    case MAGMA_CMD_HELP:
        if (n == 0 || strcmp(P[0], "advanced") == 0) {
            magma_help(stdout, n ? MAGMA_HELP_ADVANCED : MAGMA_HELP_OVERVIEW);
            return 0;
        }
        if (magma_cmd_find(P[0]) == MAGMA_CMD_COUNT) break;
        magma_help(stdout, magma_cmd_find(P[0]));
        return 0;
    case MAGMA_CMD_PROFILE:
        if (n == 1 && access(magma_profile_default(), F_OK) != 0) {
            char err[512];
            if (magma_home_make(NULL, err, sizeof err) != 0) {
                fprintf(stderr, "%s\n", err);
                return 1;
            }
        }
        return cmd_profile(P[0], n == 2 ? P[1] : magma_profile_default());
    case MAGMA_CMD_KL:
        if (n == 1 && !magma_args_has(a, MAGMA_OPT_REFERENCE))
            return cmd_check(P[0], magma_args_has(a, MAGMA_OPT_EXPERTS) ? MAGMA_OPT_EXPERTS
                                   : magma_args_has(a, MAGMA_OPT_KV_V4) ? MAGMA_OPT_KV_V4 : 0);
        if (n == 1) break;
        if (n == 2 || parse_count(P[2], 1 << 16, &count))
            return cmd_kl(P[0], P[1], n == 3 ? count : 0, magma_args_has(a, MAGMA_OPT_REFERENCE));
        break;
    case MAGMA_CMD_PREFILLCHECK:
        if (parse_count(P[2], 1 << 20, &count) && (n == 3 || parse_count(P[3], 1 << 20, &first_call)))
            return limit_allows_load() ? cmd_prefillcheck(P[0], P[1], count, first_call) : 1;
        break;
    case MAGMA_CMD_GENERATE:
        if (parse_count(P[1], 1 << 16, &count) && count)
            return cmd_generate(P[0], (uint32_t)magma_args_num(a, MAGMA_OPT_GEN_CTX), count,
                                (uint32_t)magma_args_num(a, MAGMA_OPT_DRAFT), magma_args_has(a, MAGMA_OPT_MTP),
                                (uint32_t)magma_args_num(a, MAGMA_OPT_MTP_HEAD), magma_args_num(a, MAGMA_OPT_MTP_FLOOR),
                                magma_args_text(a, MAGMA_OPT_MTP_TRACE), magma_args_text(a, MAGMA_OPT_MTP_SWEEP),
                                engine_drafter(a, P[0], ""), magma_args_text(a, MAGMA_OPT_DFLASH_SWEEP),
                                (uint32_t)magma_args_num(a, MAGMA_OPT_DFLASH_ROWS), magma_args_text(a, MAGMA_OPT_FORCE),
                                P[2]);
        break;
    case MAGMA_CMD_SPEED: {
        uint32_t depths[MAGMA_SPEED_DEPTHS];
        int d = 0;
        // Depths strictly ascending and windows apart, so no step belongs to two of them.
        while (d < n - 2 && parse_count(P[2 + d], 1 << 20, &depths[d]) &&
               (d == 0 || depths[d] >= depths[d - 1] + SPEED_WINDOW + SPEED_PROFILED))
            d++;
        if (d == n - 2)
            return cmd_speed(P[0], P[1], (uint32_t)magma_args_num(a, MAGMA_OPT_SPLIT),
                             magma_args_has(a, MAGMA_OPT_PREFILL)         ? 1
                             : magma_args_has(a, MAGMA_OPT_PREFILL_KINDS) ? 2
                                                                          : 0,
                             depths, d);
        break;
    }
    case MAGMA_CMD_STEPCOST:
        if (parse_count(P[2], 1 << 20, &count)) return cmd_stepcost(P[0], P[1], count);
        break;
    case MAGMA_CMD_STEPCHECK:
        return cmd_stepcheck(P[0], P[1]);
    case MAGMA_CMD_QUEUECHECK:
        return cmd_queuecheck(P[0], P[1]);
    case MAGMA_CMD_RESTORECHECK:
        return cmd_restorecheck(P[0], P[1]);
    case MAGMA_CMD_SEQCHECK:
        return cmd_seqcheck(P[0], P[1]);
    case MAGMA_CMD_SEQSPEED:
        if (parse_count(P[2], 1 << 20, &count) && count && parse_count(P[3], MAGMA_FWD_MAX_SEQS, &step_n) && step_n >= 2)
            return cmd_seqspeed(P[0], P[1], count, step_n);
        break;
    case MAGMA_CMD_KVKL:
        if (parse_count(P[2], 1 << 20, &count) && parse_count(P[3], 1 << 20, &kv_window) &&
            (strcmp(P[5], "write") == 0 || strcmp(P[5], "score") == 0))
            return cmd_kvkl(P[0], P[1], count, kv_window, P[4], strcmp(P[5], "score") == 0);
        break;
    case MAGMA_CMD_MTPCHECK:
        if (parse_count(P[2], 1 << 20, &count) && count) return cmd_mtpcheck(P[0], P[1], count);
        break;
    case MAGMA_CMD_DFLASHCHECK:
        return cmd_dflashcheck(P[0], P[1], P[2]);
    case MAGMA_CMD_KERNELTIME:
        if (parse_count(P[2], 1 << 20, &count) && (n == 3 || (parse_count(P[3], MAGMA_FWD_MAX_STEP, &step_n) && step_n)))
            return cmd_kerneltime(P[0], P[1], count, step_n);
        break;
    case MAGMA_CMD_REPLAY:
        return cmd_replay(P[0], P[1], P[2], n == 4 ? P[3] : NULL, magma_args_text(a, MAGMA_OPT_TIMES),
                          magma_args_text(a, MAGMA_OPT_HEAD));
    case MAGMA_CMD_RECOMMEND:
        return cmd_recommend(P[0], P[1], P[2]);
    case MAGMA_CMD_OVERHEAD:
        return cmd_overhead(P[0], P[1]);
    case MAGMA_CMD_TOKENIZE:
    case MAGMA_CMD_DETOKENIZE:
        return cmd_tokens(P[0], a->cmd == MAGMA_CMD_DETOKENIZE, (n - 1) / 2, P + 1);
    case MAGMA_CMD_RENDER:
        return cmd_render(P[0], (n - 1) / 2, P + 1);
    case MAGMA_CMD_REPLYPARSE:
        return cmd_replyparse(P[0], P[1], P[2]);
    case MAGMA_CMD_TOOLGRAMMAR:
        return cmd_toolgrammar(P[0], P[1]);
    case MAGMA_CMD_INFO:
        return cmd_info();
    case MAGMA_CMD_SELFTEST:
        return magma_selftest();
    case MAGMA_CMD_INSPECT:
        return cmd_inspect(P[0]);
    case MAGMA_CMD_LOAD:
        return cmd_load(P[0]);
    case MAGMA_CMD_KERNELS:
        return limit_allows_load() ? magma_kcheck(P[0]) : 1;
    case MAGMA_CMD_MVTIME:
        return limit_allows_load() ? magma_mvtime(P[0]) : 1;
    case MAGMA_CMD_EXPTIME:
        return magma_exptime(P[0]);
    case MAGMA_CMD_CODETIME:
        return magma_codetime();
    case MAGMA_CMD_ROWS:
        return cmd_rows(P[0], P[1]);
    case MAGMA_CMD_NGRAM:
        return cmd_ngram(P[0], P[1]);
    case MAGMA_CMD_CACHESIM:
        return cmd_cachesim(P[0], P[1], (uint32_t)magma_args_num(a, MAGMA_OPT_RESPLIT), n - 2, P + 2);
    case MAGMA_CMD_REF: {
        // Each part on the CPU, swapped to the GPU or checked on both (the registry keeps one of the two).
        const struct {
            magma_opt swap, check;
        } parts[] = {{MAGMA_OPT_GPU_DELTANET, MAGMA_OPT_CHECK_DELTANET},
                     {MAGMA_OPT_GPU_ATTENTION, MAGMA_OPT_CHECK_ATTENTION},
                     {MAGMA_OPT_GPU_MOE, MAGMA_OPT_CHECK_MOE},
                     {MAGMA_OPT_GPU_LAYERS, MAGMA_OPT_CHECK_LAYERS}};
        magma_refgpu_modes gpu;
        magma_refgpu_mode *const modes[] = {&gpu.deltanet, &gpu.attention, &gpu.moe, &gpu.layer};
        for (size_t p = 0; p < sizeof parts / sizeof parts[0]; p++)
            *modes[p] = magma_args_has(a, parts[p].swap)    ? MAGMA_REFGPU_SWAP
                        : magma_args_has(a, parts[p].check) ? MAGMA_REFGPU_CHECK
                                                            : MAGMA_REFGPU_OFF;
        char *end;
        errno = 0;
        const unsigned long n_gen = strtoul(P[1], &end, 10);
        if (!errno && *end == '\0' && end != P[1] && n_gen <= 4096)
            return cmd_ref(P[0], magma_args_has(a, MAGMA_OPT_TRACE), magma_args_has(a, MAGMA_OPT_LIKE_LLAMA_CPU),
                           magma_args_has(a, MAGMA_OPT_REF_MTP), &gpu, magma_args_text(a, MAGMA_OPT_ROUTE_TRACE),
                           magma_args_text(a, MAGMA_OPT_ACT_DUMP), (uint32_t)n_gen, n - 2, P + 2);
        break;
    }
    case MAGMA_CMD_COUNT:
        break;
    }
    fprintf(stderr, "%s: wrong arguments\n", magma_cmds[a->cmd].name);
    magma_help(stderr, (int)a->cmd);
    return 2;
}

static int dispatch(int argc, char **argv) {
    magma_args a;
    magma_models models = {0};
    char err[1024], map[PATH_MAX];
    int parsed = magma_args_read(argc, argv, &a);
    if (parsed == 0) {
        // Without a folder for the map a name finds no model; a path needs none.
        if (magma_models_path(map, err, sizeof err) == 0 &&
            magma_models_apply(&models, map, &a, err, sizeof err) != 0) {
            fprintf(stderr, "%s\n", err);
            parsed = 2;
        } else {
            parsed = magma_args_check(&a);
        }
    }
    int rc = 2;
    if (parsed == 1) {
        fprintf(stderr, MAGMA_ABOUT "\n");
        magma_help(stderr, MAGMA_HELP_OVERVIEW);
    } else if (parsed == 0) {
        rc = run_command(&a, argv[0]);
    }
    magma_args_free(&a);
    magma_models_free(&models);
    return rc;
}

int main(int argc, char **argv) { return dispatch(argc, argv); }
