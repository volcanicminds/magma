// magma wizard: the questions, the models found, the contexts that fit (wizard.h).
#include "wizard.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <fts.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "budget.h"
#include "experts.h"
#include "fwd.h"
#include "gguf.h"
#include "hwprobe.h"
#include "model.h"
#include "opts.h"
#include "profile.h"
#include "weights.h"

// A smaller file is no model magma runs, whose smallest takes GBs: the walk reads no header of a
// vocabulary or an adapter.
#define MIN_MODEL_BYTES (64ull << 20)
// The deepest folder level searched: LM Studio's publisher/repo/file puts a model at 3, Ollama's
// blobs at 2.
#define MAX_DEPTH 5
// Room for the command line the answers make: the asked options and those carried from the file.
#define MAX_ARGS 256

// The contexts offered, those over the model's own left out.
static const uint32_t ctx_offer[] = {8192, 16384, 32768, 65536, 131072, 262144};
#define N_CTX_OFFER (sizeof ctx_offer / sizeof ctx_offer[0])

// The options the questions set; the file's others are carried as they are.
static const magma_opt asked[] = {MAGMA_OPT_MEMORY,   MAGMA_OPT_KEEP_FREE,   MAGMA_OPT_CACHE,    MAGMA_OPT_KV_Q8,
                                  MAGMA_OPT_KV_F16,   MAGMA_OPT_EXPERTS,     MAGMA_OPT_CTX,      MAGMA_OPT_MTP,
                                  MAGMA_OPT_PORT,     MAGMA_OPT_STATE_DIR,   MAGMA_OPT_STATE_CONVS,
                                  MAGMA_OPT_STATE_GB, MAGMA_OPT_STATE_IDLE,  MAGMA_OPT_PRINT_SETTINGS};

typedef struct {
    FILE *in, *out;
    int echo;  // the input is no terminal: the answers are written after their questions
    char line[4096];
} wio;

// The answer to question, trimmed; def (shown in brackets when not empty) for an empty line; NULL
// at the end of the input.
static const char *ask(wio *io, const char *question, const char *def) {
    for (;;) {
        if (def && *def) fprintf(io->out, "%s [%s]: ", question, def);
        else fprintf(io->out, "%s: ", question);
        fflush(io->out);
        if (!fgets(io->line, sizeof io->line, io->in)) {
            fputc('\n', io->out);
            return NULL;
        }
        size_t n = strlen(io->line);
        if (n == sizeof io->line - 1 && io->line[n - 1] != '\n') {
            int ch;
            while ((ch = fgetc(io->in)) != EOF && ch != '\n') {
            }
            fprintf(io->out, "%sthe answer is too long\n", io->echo ? "\n" : "");
            continue;
        }
        while (n && isspace((unsigned char)io->line[n - 1])) io->line[--n] = '\0';
        const char *s = io->line;
        while (isspace((unsigned char)*s)) s++;
        if (!*s && def) s = def;
        if (io->echo) fprintf(io->out, "%s\n", s);
        return s;
    }
}

// The index of the answer among n words, each listed with its note, given by its number (from 1)
// or its word; -1 at the end of the input.
static int ask_choice(wio *io, const char *question, const char *const *words, const char *const *notes, int n,
                      int def) {
    for (int k = 0; k < n; k++) fprintf(io->out, "  %d) %s: %s\n", k + 1, words[k], notes[k]);
    char d[16];
    snprintf(d, sizeof d, "%d", def + 1);
    for (;;) {
        const char *s = ask(io, question, d);
        if (!s) return -1;
        for (int k = 0; k < n; k++)
            if (strcmp(s, words[k]) == 0) return k;
        char *end;
        const long k = strtol(s, &end, 10);
        if (*s && !*end && k >= 1 && k <= n) return (int)k - 1;
        fprintf(io->out, "answer a number from 1 to %d or a word of the list\n", n);
    }
}

// 1 yes, 0 no, -1 at the end of the input.
static int ask_yes(wio *io, const char *question, int def) {
    for (;;) {
        const char *s = ask(io, question, def ? "yes" : "no");
        if (!s) return -1;
        if (strcmp(s, "yes") == 0 || strcmp(s, "y") == 0) return 1;
        if (strcmp(s, "no") == 0 || strcmp(s, "n") == 0) return 0;
        fprintf(io->out, "answer yes or no\n");
    }
}

// A value of option o into buf, checked as a typed one is; 0, or -1 at the end of the input.
static int ask_opt(wio *io, magma_opt o, const char *question, const char *def, char *buf, size_t len) {
    const magma_opt_def *d = &magma_opts[o];
    for (;;) {
        const char *s = ask(io, question, def);
        if (!s) return -1;
        if (magma_opt_valid(o, s) && strlen(s) < len) {
            memcpy(buf, s, strlen(s) + 1);
            return 0;
        }
        if (d->type == MAGMA_T_TEXT) fprintf(io->out, "%s takes %s: %s\n", d->name, d->value, d->help);
        else fprintf(io->out, "%s takes %s from %g to %g: %s\n", d->name, d->value, d->min, d->max, d->help);
    }
}

// Option o's value in prev, else its default, as text ("" with neither).
static void opt_text(const magma_args *prev, magma_opt o, char *buf, size_t len) {
    const magma_opt_def *d = &magma_opts[o];
    if (prev && magma_args_has(prev, o)) snprintf(buf, len, "%s", prev->v[o].text);
    else if (!(d->flags & MAGMA_OF_DEFAULT)) snprintf(buf, len, "%s", "");
    else if (d->def_text) snprintf(buf, len, "%s", d->def_text);
    else snprintf(buf, len, "%.15g", d->def);
}

typedef struct {
    char **v;
    size_t n, cap;
} paths;

static int paths_push(paths *p, const char *s) {
    if (p->n == p->cap) {
        const size_t cap = p->cap ? 2 * p->cap : 16;
        char **v = realloc(p->v, cap * sizeof *v);
        if (!v) return -1;
        p->v = v;
        p->cap = cap;
    }
    if (!(p->v[p->n] = strdup(s))) return -1;
    p->n++;
    return 0;
}

static void paths_free(paths *p) {
    for (size_t k = 0; k < p->n; k++) free(p->v[k]);
    free(p->v);
    memset(p, 0, sizeof *p);
}

static int by_name(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

// 1 for a GGUF magma runs, its header read through; 0 for another GGUF (an architecture or a
// type it does not take); -1 for no GGUF.
static int is_runnable(const char *path) {
    char magic[4];
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    const ssize_t n = read(fd, magic, sizeof magic);
    close(fd);
    if (n != (ssize_t)sizeof magic || memcmp(magic, "GGUF", sizeof magic) != 0) return -1;
    magma_gguf g;
    char err[256];
    if (magma_gguf_open(&g, path, magma_arch_names, err, sizeof err) != 0) return 0;
    magma_gguf_close(&g);
    return 1;
}

// The models magma runs under the folders of dirs (':' separated), sorted, and the count of other
// GGUF files to *skipped; a folder that cannot be read is skipped. 0, or -1 out of memory.
static int find_models(const char *dirs, paths *out, int *skipped) {
    *skipped = 0;
    char *copy = strdup(dirs);
    if (!copy) return -1;
    int rc = 0;
    char *save;
    for (char *dir = strtok_r(copy, ":", &save); dir && rc == 0; dir = strtok_r(NULL, ":", &save)) {
        char *roots[] = {dir, NULL};
        FTS *t = fts_open(roots, FTS_PHYSICAL | FTS_NOCHDIR, NULL);
        if (!t) continue;
        for (FTSENT *e; rc == 0 && (e = fts_read(t));) {
            if (e->fts_info == FTS_D && e->fts_level > 0 && (e->fts_name[0] == '.' || e->fts_level >= MAX_DEPTH))
                fts_set(t, e, FTS_SKIP);
            else if (e->fts_info == FTS_F && (uint64_t)e->fts_statp->st_size >= MIN_MODEL_BYTES) {
                const int r = is_runnable(e->fts_path);
                if (r > 0) rc = paths_push(out, e->fts_path);
                else *skipped += r == 0;
            }
        }
        fts_close(t);
    }
    free(copy);
    if (out->n) qsort(out->v, out->n, sizeof *out->v, by_name);
    return rc;
}

// What the plans take besides the model and the answers, as engine_open has them.
typedef struct {
    magma_profile prof;
    const magma_profile_cache *c;  // the model's cache line, or NULL
    unsigned free_percent;
    int ahead_fit;
} wplan;

// The budget a context leaves, planned as engine_open (engine_budget) plans it; the open checks
// these plans against what it builds (engine_plan_check). 0, or -1 with the reason the context does
// not fit in err.
static int plan_ctx(const wplan *p, const magma_model *m, const magma_budget_opt *o, uint32_t ctx, int kv, int mtp,
                    magma_budget *b, char *err, size_t err_len) {
    uint64_t weights, fwd, lend, floor;
    const int q8 = kv >= 0 ? kv : magma_fwd_kv_q8_default(&m->hp, ctx);
    if (magma_weights_plan_bytes(m, p->prof.gpu_max_buffer_bytes, &weights, err, err_len) != 0 ||
        magma_fwd_plan_bytes(m, ctx, q8, mtp ? MAGMA_FWD_MTP_STEP : 0, mtp, p->ahead_fit, 1, 0, &fwd, &lend, err,
                             err_len) != 0 ||
        magma_experts_floor(m, lend, &floor, err, err_len) != 0)
        return -1;
    return magma_budget_plan(o, &p->prof, p->c, p->free_percent, weights + fwd + magma_budget_overhead(p->c),
                             magma_expert_total(m), floor, lend, b, err, err_len);
}

// The budget modes, as the options name them (magma_args_budget gives their units).
static const char *const budget_words[] = {"auto", "memory", "keep-free", "cache"};
static const magma_opt budget_opts[] = {MAGMA_OPT_NONE, MAGMA_OPT_MEMORY, MAGMA_OPT_KEEP_FREE, MAGMA_OPT_CACHE};

// Asks the budget's mode into *mode and its value into val; 0, or -1 at the end of the input.
static int ask_budget(wio *io, const wplan *p, const magma_args *prev, int *mode, char *val, size_t len) {
    char auto_note[256];
    snprintf(auto_note, sizeof auto_note,
             "macOS counts %.1f GB of %.1f GB free now; the budget is that less %.1f GB, and the expert cache "
             "then follows the free memory",
             p->prof.ram_bytes / 100.0 * p->free_percent / 1e9, p->prof.ram_bytes / 1e9,
             (MAGMA_AUTO_FREE + MAGMA_AUTO_RUN_EXTRA) / 1e9);
    const char *const notes[] = {auto_note, "the engine holds at most some GiB",
                                 "the engine leaves some GiB of the Mac's memory free", "the expert cache takes some GB"};
    int def = 0;
    for (int k = 1; k < 4; k++)
        if (prev && magma_args_has(prev, budget_opts[k])) def = k;
    fprintf(io->out, "\n");
    if ((*mode = ask_choice(io, magma_opts[MAGMA_OPT_MEMORY].question, budget_words, notes, 4, def)) < 0) return -1;
    if (*mode == 0) return 0;
    const magma_opt o = budget_opts[*mode];
    char q[128], d[64];
    snprintf(q, sizeof q, "%s %s", magma_opts[o].name, magma_opts[o].value);
    opt_text(prev, o, d, sizeof d);
    return ask_opt(io, o, q, d, val, len);
}

// The budget option the answer stands for, through the options' own units.
static magma_budget_opt budget_of(int mode, const char *val) {
    magma_args t;
    memset(&t, 0, sizeof t);
    if (mode > 0) {
        t.v[budget_opts[mode]].set = 1;
        t.v[budget_opts[mode]].num = strtod(val, NULL);
    }
    return magma_args_budget(&t);
}

static void free_argv(int argc, char **argv) {
    for (int i = 0; i < argc; i++) free(argv[i]);
    free(argv);
}

static int push(char **argv, int *argc, const char *s) {
    if (*argc >= MAX_ARGS) return -1;
    argv[(*argc)++] = (char *)s;
    return 0;
}

int magma_wizard(const char *path, const char *argv0, const char *profile_path, FILE *in, FILE *out) {
    wio io = {.in = in, .out = out, .echo = !isatty(fileno(in))};
    char err[512];
    int rc = 1, prev_argc = 0, model_open = 0, parsed = 0, prev_parsed = 0, argc = 0;
    char **prev_argv = NULL, *argv[MAX_ARGS];
    magma_args prev_args, a;
    const magma_args *prev = NULL;
    paths models = {0};
    magma_model m;

    // An existing file: its answers as the defaults, or a reset; it is kept as path.bak either way.
    const int exists = access(path, F_OK) == 0;
    if (exists) {
        int valid = magma_settings_argv(path, argv0, &prev_argc, &prev_argv, err, sizeof err) == 0;
        if (!valid) fprintf(out, "%s: %s\n", path, err);
        else if (!(prev_parsed = magma_args_parse(prev_argc, prev_argv, &prev_args) == 0) && (valid = 0, 1))
            fprintf(out, "%s: its settings do not parse (above)\n", path);
        else if (prev_args.cmd != MAGMA_CMD_SERVE && (valid = 0, 1))
            fprintf(out, "%s: it runs %s; the wizard writes serve's settings\n", path,
                    magma_cmds[prev_args.cmd].name);
        static const char *const words[] = {"edit", "reset", "quit"};
        static const char *const notes[] = {"ask again with its values as the defaults",
                                            "ask again from the defaults", "leave it as it is"};
        fprintf(out, "%s holds settings already.\n", path);
        int k = valid ? ask_choice(&io, "Edit, reset or quit", words, notes, 3, 0)
                      : ask_choice(&io, "Reset or quit", words + 1, notes + 1, 2, 0);
        if (k >= 0 && !valid) k++;
        if (k < 0 || k == 2) {
            rc = 2;
            goto done;
        }
        if (k == 1) {
            char q[PATH_MAX + 64];
            snprintf(q, sizeof q, "Reset to the defaults? The file is kept as %s.bak", path);
            if (ask_yes(&io, q, 0) != 1) {
                rc = 2;
                goto done;
            }
        } else {
            prev = &prev_args;
        }
    }

    wplan p;
    memset(&p, 0, sizeof p);
    if (magma_profile_load(&p.prof, profile_path, err, sizeof err) != 0) {
        fprintf(out, "%s; magma profile writes it\n", err);
        goto done;
    }
    if (magma_memory_free_percent(&p.free_percent, err, sizeof err) != 0) {
        fprintf(out, "%s\n", err);
        goto done;
    }

    // The model.
    const char *dirs = getenv("MAGMA_MODEL_DIRS");
    if (!dirs || !*dirs) dirs = MAGMA_MODEL_DIRS;
    int skipped;
    if (find_models(dirs, &models, &skipped) != 0) {
        fprintf(out, "out of memory\n");
        goto done;
    }
    fprintf(out, "Models magma runs, found in %s (MAGMA_MODEL_DIRS):\n", *dirs ? dirs : "no folder");
    for (size_t k = 0; k < models.n; k++) {
        struct stat st;
        fprintf(out, "  %zu) %s (%.1f GB)\n", k + 1, models.v[k], stat(models.v[k], &st) == 0 ? st.st_size / 1e9 : 0);
    }
    if (!models.n) fprintf(out, "  none: answer a model file's path\n");
    if (skipped) fprintf(out, "  (%d other GGUF files of an architecture or a type magma does not take)\n", skipped);
    char model[PATH_MAX];
    const char *model_def = prev ? prev->pos[0] : models.n ? "1" : NULL;
    for (;;) {
        const char *s = ask(&io, "Model: its number or its path", model_def);
        if (!s) {
            rc = 2;
            goto done;
        }
        char *end;
        const unsigned long k = strtoul(s, &end, 10);
        const char *pick = *s && !*end && k >= 1 && k <= models.n ? models.v[k - 1] : s;
        if (!realpath(pick, model)) {
            fprintf(out, "%s: %s\n", pick, strerror(errno));
            continue;
        }
        if (magma_model_open(&m, model, err, sizeof err) != 0) {
            fprintf(out, "%s\n", err);
            continue;
        }
        model_open = 1;
        break;
    }
    p.c = magma_profile_find_cache(&p.prof, model);
    char beside[PATH_MAX + 8];
    snprintf(beside, sizeof beside, "%s.ahead", model);
    p.ahead_fit = prev && magma_args_has(prev, MAGMA_OPT_NO_AHEAD_FIT)  ? 0
                  : prev && magma_args_has(prev, MAGMA_OPT_AHEAD_FIT) ? 1
                                                                      : access(beside, F_OK) == 0;
    const uint32_t own_experts = m.hp.n_expert_used;
    uint64_t model_ctx = 0, probe;
    char key[96];
    snprintf(key, sizeof key, "%s.context_length", magma_arch_names[m.hp.arch]);
    if (magma_gguf_uint(&m.gguf, key, &model_ctx, err, sizeof err) != 0) model_ctx = 0;
    // The 8-bit KV cache's support is the forward's own check (fwd_layout), not a copy of it.
    const int q8_ok = magma_fwd_plan_bytes(&m, MAGMA_KV_Q8_FROM_CTX, 1, 0, 0, 0, 1, 0, &probe, NULL, err, sizeof err) == 0;
    if (p.c)
        fprintf(out, "This model's measured cache: %.2f GB recommended, %.2f GB at least (magma recommend).\n",
                p.c->recommended / 1e9, p.c->minimum / 1e9);
    else
        fprintf(out, "This model has no measured cache in the profile: magma recommend measures it.\n");

    int mode;
    char budget_val[64] = "";
    if (ask_budget(&io, &p, prev, &mode, budget_val, sizeof budget_val) != 0) {
        rc = 2;
        goto done;
    }

    // MTP, then the KV cache it decides.
    int mtp = 0;
    if (m.has_mtp) {
        fprintf(out, "\nThis model has an MTP layer: it drafts a token a step, checked with the next, for a faster "
                     "decode; it needs the KV cache at f16, which takes more memory at long contexts.\n");
        if ((mtp = ask_yes(&io, magma_opts[MAGMA_OPT_MTP].question, prev && magma_args_has(prev, MAGMA_OPT_MTP))) < 0) {
            rc = 2;
            goto done;
        }
    } else if (prev && magma_args_has(prev, MAGMA_OPT_MTP)) {
        fprintf(out, "This model has no MTP layer: the file's --mtp is dropped.\n");
    }
    int kv = -1;
    if (mtp) {
        fprintf(out, "KV cache at f16, as MTP needs.\n");
    } else if (!q8_ok) {
        fprintf(out, "KV cache at f16: this model's attention has no 8-bit path.\n");
    } else {
        static const char *const words[] = {"auto", "q8", "f16"};
        char auto_note[128];
        snprintf(auto_note, sizeof auto_note, "8 bits from a context of %u up, f16 below", MAGMA_KV_Q8_FROM_CTX);
        const char *const notes[] = {auto_note, "8 bits (q8_0 blocks): about half the KV memory", "f16"};
        const int def = prev ? magma_args_kv(prev) == 1 ? 1 : magma_args_kv(prev) == 0 ? 2 : 0 : 0;
        fprintf(out, "\n");
        const int k = ask_choice(&io, magma_opts[MAGMA_OPT_KV_Q8].question, words, notes, 3, def);
        if (k < 0) {
            rc = 2;
            goto done;
        }
        kv = k == 0 ? -1 : k == 1 ? 1 : 0;
    }

    // Experts a token: the model's own, or fewer with a warning; the plans take the count.
    char experts[16], experts_def[16];
    if (prev && magma_args_has(prev, MAGMA_OPT_EXPERTS)) opt_text(prev, MAGMA_OPT_EXPERTS, experts_def, sizeof experts_def);
    else snprintf(experts_def, sizeof experts_def, "%u", own_experts);
    fprintf(out, "\n");
    uint32_t n_experts;
    for (;;) {
        if (ask_opt(&io, MAGMA_OPT_EXPERTS, magma_opts[MAGMA_OPT_EXPERTS].question, experts_def, experts,
                    sizeof experts) != 0) {
            rc = 2;
            goto done;
        }
        n_experts = (uint32_t)strtoul(experts, NULL, 10);
        if (n_experts <= own_experts) break;
        fprintf(out, "this model takes %u experts a token at most\n", own_experts);
    }
    if (n_experts < own_experts) {
        fprintf(out, "warning: %u experts a token of the model's %u: faster, further from the model's answers; not "
                     "recommended\n", n_experts, own_experts);
        magma_model_close(&m);
        model_open = 0;
        magma_model_set_experts(n_experts);
        const int opened = magma_model_open(&m, model, err, sizeof err) == 0;
        magma_model_set_experts(0);
        if (!opened) {
            fprintf(out, "%s\n", err);
            goto done;
        }
        model_open = 1;
    }

    // The context: the offers that fit, with the expert cache each leaves; nothing fitting asks the
    // memory again.
    const uint64_t ctx_max = model_ctx ? model_ctx : (uint64_t)magma_opts[MAGMA_OPT_CTX].max;
    char ctx[16];
    for (;;) {
        const magma_budget_opt bo = budget_of(mode, budget_val);
        uint32_t fit[N_CTX_OFFER];
        int n_fit = 0;
        char why[640] = "";
        fprintf(out, "\nContexts that fit (this model's own: %llu)%s:\n", (unsigned long long)model_ctx,
                mode == 0 ? ", with the memory free now; the start plans again" : "");
        for (size_t k = 0; k < N_CTX_OFFER && ctx_offer[k] <= ctx_max; k++) {
            magma_budget b;
            if (plan_ctx(&p, &m, &bo, ctx_offer[k], kv, mtp, &b, err, sizeof err) != 0) {
                if (!*why) snprintf(why, sizeof why, "%u and up do not fit: %s", ctx_offer[k], err);
                continue;
            }
            fit[n_fit++] = ctx_offer[k];
            fprintf(out, "  %d) %u: expert cache %.2f GB of %.2f GB%s%s\n", n_fit, ctx_offer[k], b.cache / 1e9,
                    magma_expert_total(&m) / 1e9, b.all ? ", every expert" : "",
                    b.below_minimum ? ", under this model's minimum: slow" : "");
        }
        if (*why) fprintf(out, "  (%s)\n", why);
        if (!n_fit) {
            fprintf(out, "No context fits this memory: choose another.\n");
            if (ask_budget(&io, &p, prev, &mode, budget_val, sizeof budget_val) != 0) {
                rc = 2;
                goto done;
            }
            continue;
        }
        char def[16];
        opt_text(prev, MAGMA_OPT_CTX, def, sizeof def);
        int def_fits = 0;
        for (int k = 0; k < n_fit; k++) def_fits |= fit[k] == strtoul(def, NULL, 10);
        if (!def_fits) snprintf(def, sizeof def, "%u", fit[n_fit - 1]);
        for (;;) {
            const char *s = ask(&io, "Context: a number of the list, or the positions", def);
            if (!s) {
                rc = 2;
                goto done;
            }
            char *end;
            const unsigned long k = strtoul(s, &end, 10);
            if (*s && !*end && k >= 1 && k <= (unsigned long)n_fit) {
                snprintf(ctx, sizeof ctx, "%u", fit[k - 1]);
                break;
            }
            magma_budget b;
            if (!magma_opt_valid(MAGMA_OPT_CTX, s) || k > ctx_max) {
                fprintf(out, "a context from %g to %llu positions\n", magma_opts[MAGMA_OPT_CTX].min,
                        (unsigned long long)ctx_max);
            } else if (plan_ctx(&p, &m, &bo, (uint32_t)k, kv, mtp, &b, err, sizeof err) != 0) {
                fprintf(out, "%lu does not fit: %s\n", k, err);
            } else {
                snprintf(ctx, sizeof ctx, "%lu", k);
                break;
            }
        }
        break;
    }

    // The server.
    char port[16], def[PATH_MAX];
    opt_text(prev, MAGMA_OPT_PORT, def, sizeof def);
    fprintf(out, "\n");
    if (ask_opt(&io, MAGMA_OPT_PORT, magma_opts[MAGMA_OPT_PORT].question, def, port, sizeof port) != 0) {
        rc = 2;
        goto done;
    }
    char state_dir[PATH_MAX] = "", convs[16], gb[32], idle[16];
    opt_text(prev, MAGMA_OPT_STATE_DIR, def, sizeof def);
    fprintf(out, "\nPrompt states on disk let a conversation that comes back, after another or a restart, skip its "
                 "prompt.\n");
    for (;;) {
        const char *s = ask(&io, magma_opts[MAGMA_OPT_STATE_DIR].question, *def ? def : "none");
        if (!s) {
            rc = 2;
            goto done;
        }
        if (strcmp(s, "none") == 0) break;
        if (magma_opt_valid(MAGMA_OPT_STATE_DIR, s) && strlen(s) < sizeof state_dir) {
            memcpy(state_dir, s, strlen(s) + 1);
            break;
        }
        fprintf(out, "a directory, or none\n");
    }
    if (*state_dir) {
        static const magma_opt so[] = {MAGMA_OPT_STATE_CONVS, MAGMA_OPT_STATE_GB, MAGMA_OPT_STATE_IDLE};
        char *const sv[] = {convs, gb, idle};
        const size_t sl[] = {sizeof convs, sizeof gb, sizeof idle};
        for (int k = 0; k < 3; k++) {
            opt_text(prev, so[k], def, sizeof def);
            if (ask_opt(&io, so[k], magma_opts[so[k]].question, def, sv[k], sl[k]) != 0) {
                rc = 2;
                goto done;
            }
        }
    }

    // The command line the answers make, checked by the parser as a typed one; the file's options
    // the wizard does not ask go along unchanged, but the diagnostic ones.
    char *after[MAX_ARGS];
    int n_after = 0, full = 0;
    full |= push(argv, &argc, argv0);
    if (mode > 0) {
        full |= push(argv, &argc, magma_opts[budget_opts[mode]].name);
        full |= push(argv, &argc, budget_val);
    }
    if (kv >= 0) full |= push(argv, &argc, magma_opts[kv ? MAGMA_OPT_KV_Q8 : MAGMA_OPT_KV_F16].name);
    if (n_experts < own_experts) {
        full |= push(argv, &argc, magma_opts[MAGMA_OPT_EXPERTS].name);
        full |= push(argv, &argc, experts);
    }
    full |= push(after, &n_after, magma_opts[MAGMA_OPT_CTX].name);
    full |= push(after, &n_after, ctx);
    full |= push(after, &n_after, magma_opts[MAGMA_OPT_PORT].name);
    full |= push(after, &n_after, port);
    if (mtp) full |= push(after, &n_after, magma_opts[MAGMA_OPT_MTP].name);
    if (*state_dir) {
        static const magma_opt so[] = {MAGMA_OPT_STATE_DIR, MAGMA_OPT_STATE_CONVS, MAGMA_OPT_STATE_GB,
                                       MAGMA_OPT_STATE_IDLE};
        const char *const sv[] = {state_dir, convs, gb, idle};
        for (int k = 0; k < 4; k++) {
            full |= push(after, &n_after, magma_opts[so[k]].name);
            full |= push(after, &n_after, sv[k]);
        }
    }
    for (int o = MAGMA_OPT_NONE + 1; prev && o < MAGMA_OPT_COUNT; o++) {
        int is_asked = 0;
        for (size_t k = 0; k < sizeof asked / sizeof asked[0]; k++) is_asked |= asked[k] == (magma_opt)o;
        const magma_opt_def *d = &magma_opts[o];
        if (is_asked || !magma_args_has(prev, (magma_opt)o) || d->state == MAGMA_OPT_DIAGNOSTIC) continue;
        if (o == MAGMA_OPT_MTP_HEAD || o == MAGMA_OPT_MTP_FLOOR) {
            if (!mtp) continue;  // they need --mtp
        }
        char **v = d->before ? argv : after;
        int *n = d->before ? &argc : &n_after;
        full |= push(v, n, d->name);
        if (d->type != MAGMA_T_FLAG) full |= push(v, n, prev->v[o].text);
    }
    full |= push(argv, &argc, magma_cmds[MAGMA_CMD_SERVE].name);
    full |= push(argv, &argc, model);
    for (int k = 0; k < n_after; k++) full |= push(argv, &argc, after[k]);
    if (full) {
        fprintf(out, "too many options\n");
        goto done;
    }
    if (magma_args_parse(argc, argv, &a) != 0) {
        fprintf(out, "the answers make no valid command (above): a wizard bug\n");
        goto done;
    }
    parsed = 1;

    if (exists) {
        char bak[PATH_MAX + 8];
        snprintf(bak, sizeof bak, "%s.bak", path);
        if (rename(path, bak) != 0) {
            fprintf(out, "%s: %s\n", bak, strerror(errno));
            goto done;
        }
        fprintf(out, "\nThe old settings are kept in %s.\n", bak);
    }
    if (magma_settings_write(path, &a, err, sizeof err) != 0) {
        fprintf(out, "%s\n", err);
        goto done;
    }
    int n_run;
    char **run;
    if (magma_settings_argv(path, argv0, &n_run, &run, err, sizeof err) != 0) {
        fprintf(out, "%s: %s\n", path, err);
        goto done;
    }
    fprintf(out, "\nWrote %s, which stands for:\n  ", path);
    magma_print_command(out, n_run, run);
    free_argv(n_run, run);
    fprintf(out, "Start it with: %s %s %s\n", argv0, magma_cmds[MAGMA_CMD_RUN].name, path);
    rc = 0;

done:
    if (parsed) magma_args_free(&a);
    if (model_open) magma_model_close(&m);
    if (prev_parsed) magma_args_free(&prev_args);
    if (prev_argv) free_argv(prev_argc, prev_argv);
    paths_free(&models);
    return rc;
}
