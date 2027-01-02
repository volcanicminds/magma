#include "setup.h"

#include <CommonCrypto/CommonDigest.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "ask.h"
#include "dfconvert.h"
#include "dflash.h"
#include "fileio.h"
#include "gpu.h"
#include "hwprobe.h"
#include "model.h"
#include "models.h"
#include "paths.h"
#include "profile.h"
#include "realign.h"
#include "server.h"
#include "version.h"
#include "wizard.h"

extern char **environ;

// What setup downloads, each file pinned to a commit of its repository and checked by its SHA-256.
typedef struct {
    const char *name, *file, *url, *sha256, *note;
    uint64_t bytes;
} remote;

static const remote MODELS[] = {
    {"qwen4", "Qwen4-35B-A3B-IQ2_S-EXL3-2-3bit-v2.gguf",
     "https://huggingface.co/volcanicminds/Qwen4-35B-A3B-IQ2_S-EXL3-magma/resolve/"
     "5193fb21c3fc5f6128390b3fe725f5e637adc032/Qwen4-35B-A3B-IQ2_S-EXL3-2-3bit-v2.gguf",
     "f67cbd687f52d85ed7904568581fb335ea08318a720e2c636eb9f3aea900c1ee",
     "Qwen4-35B-A3B at IQ2_S with EXL3 experts, 24.3 GB, Apache-2.0, with a drafter", 24348098560},
    {"qwen4-iq2s", "Qwen4-35B-A3B-IQ2_S.gguf",
     "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/"
     "Qwen4-35B-A3B-IQ2_S.gguf",
     "0eef48f3c7bf8d73966717c33cfac3662f02ff7d7d64419106d4c43a1300f317",
     "Qwen4-35B-A3B at IQ2_S, 24.5 GB, Apache-2.0, with a drafter", 24546591008},
    {"ornith", "Ornith-1.5-35B-A3B-IQ2_S.gguf",
     "https://huggingface.co/bartowski/Ornith-1.5-35B-A3B-GGUF/resolve/64b0493d34a5ca4c1b4ad67bb99b41d74b4f07d6/"
     "Ornith-1.5-35B-A3B-IQ2_S.gguf",
     "49b923ebe5f4d4a4384ccb86dd2b93effacc96ec1a3054a0192cc61dc045ebab",
     "Ornith-1.5-35B-A3B at IQ2_S, 11.5 GB, MIT", 11486963360},
};
enum { N_MODELS = sizeof MODELS / sizeof *MODELS };

// The one published drafter this engine runs, for every model with Qwen4-35B-A3B's shape: a model tuned
// from it takes it too, since a draft is checked by the model and costs only its rejected tokens.
#define DRAFTER_NAME "qwen4-35b-a3b-dflash2-q4_k.gguf"
#define DRAFTER_URL \
    "https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/c5a9152602aa9af9165e518f1df3aa09688217fe/"
static const remote DRAFTER[] = {
    {NULL, "config.json", DRAFTER_URL "config.json", NULL, NULL, 2072},
    {NULL, "model.safetensors", DRAFTER_URL "model.safetensors",
     "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1", NULL, 790326328},
};
enum { N_DRAFTER = sizeof DRAFTER / sizeof *DRAFTER };

// Disk kept free by the steps that spend it only for speed.
#define ROOM_LEFT 20000000000ull
// The text magma recommend's timed runs read: over the tokens they need.
#define SIZING_BYTES 12000

typedef struct {
    magma_ask_io io;
    FILE *out;
    const char *map, *profile;
    char name[MAGMA_MODEL_NAME];
    magma_models m;
    char err[1024];
} setup;

static int fail(setup *s) {
    fflush(s->out);
    fprintf(stderr, "setup: %s\n", s->err);
    return 1;
}

static magma_entry *entry(setup *s) { return magma_models_find(&s->m, s->name); }

static int save(setup *s) { return magma_models_save(&s->m, s->map, s->err, sizeof s->err) ? fail(s) : 0; }

// A path in magma's folder, sub made when it is not there. 0, or 1 printed.
static int home_path(setup *s, char out[PATH_MAX], const char *sub, const char *file, const char *suffix) {
    if (magma_home_make(sub, s->err, sizeof s->err) != 0) return fail(s);
    const int n = snprintf(out, PATH_MAX, "%s/%s/%s%s", magma_home(), sub, file, suffix);
    if (n > 0 && n < PATH_MAX) return 0;
    magma_errf(s->err, sizeof s->err, "%s: the path is too long", file);
    return fail(s);
}

static uint64_t size_of(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (uint64_t)st.st_size : 0;
}

static uint64_t room_in(const char *dir) {
    struct statfs fs;
    return statfs(dir, &fs) == 0 ? (uint64_t)fs.f_bavail * fs.f_bsize : 0;
}

// Whether a file sits beside the model under suffix.
static int beside(const char *gguf, const char *suffix) {
    char path[PATH_MAX];
    return snprintf(path, sizeof path, "%s%s", gguf, suffix) < PATH_MAX && access(path, F_OK) == 0;
}

static const char *base_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

// This program's real path, and in it where /Cellar/ starts, when Homebrew installed it, else NULL; an
// empty path when it is not known.
static char *cellar_in(char real[PATH_MAX]) {
    char exe[PATH_MAX];
    uint32_t size = sizeof exe;
    if (_NSGetExecutablePath(exe, &size) != 0 || !realpath(exe, real)) *real = '\0';
    return strstr(real, "/Cellar/");
}

// X.Y.Z at s, of at most 4 digits each, into v; what follows it, or NULL when it is not one.
static const char *version_at(const char *s, unsigned v[3]) {
    for (int k = 0; k < 3; k++) {
        int digits = 0;
        for (v[k] = 0; isdigit((unsigned char)*s) && digits < 5; digits++) v[k] = 10 * v[k] + (unsigned)(*s++ - '0');
        if (digits < 1 || digits > 4 || (k < 2 && *s++ != '.')) return NULL;
    }
    return s;
}

int magma_release_newer(const char *url, const char *ours, char out[32]) {
    unsigned a[3], b[3];
    const char *tag = strrchr(url, '/');
    if (!tag || tag[1] != 'v') return 0;
    const char *a_end = version_at(tag + 2, a), *b_end = version_at(ours, b);
    if (!a_end || *a_end || !b_end) return 0;
    int newer = *b_end == '-';  // of the same numbers, the release comes after its -dev
    for (int k = 2; k >= 0; k--)
        if (a[k] != b[k]) newer = a[k] > b[k];
    if (newer) snprintf(out, 32, "%u.%u.%u", a[0], a[1], a[2]);
    return newer;
}

// Prints a line when GitHub has a newer release. Its page of the latest one answers with the address of
// that release's own, which is all that is read; no answer in 3 seconds, or none at all, prints nothing.
static void say_newer(setup *s) {
    char url[256] = "", newer[32], real[PATH_MAX];
    fflush(NULL);
    FILE *p = popen("/usr/bin/curl --silent --proto =https --max-time 3 --output /dev/null "
                    "--write-out '%{redirect_url}' https://" MAGMA_REPO "/releases/latest 2>/dev/null </dev/null", "r");
    if (!p) return;
    if (!fgets(url, sizeof url, p)) *url = '\0';
    if (pclose(p) != 0 || !magma_release_newer(url, MAGMA_VERSION, newer)) return;
    fprintf(s->out, "magma %s is out, this is " MAGMA_VERSION ". To update: %s\n\n", newer,
            cellar_in(real) ? "brew update, then brew upgrade volcanicminds/magma/magma"
                            : "git pull in magma's folder, then make -C engine");
}

// Runs a program with this terminal's output, and its input too when asks is set; its exit code, -1 when
// it did not start or was stopped by a signal, with the reason in err.
static int run(setup *s, char *const argv[], int asks) {
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (!asks) posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    fflush(NULL);  // this process's lines first, then the child's
    pid_t pid;
    const int e = posix_spawn(&pid, argv[0], &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    if (e) {
        magma_errf(s->err, sizeof s->err, "cannot start %s: %s", argv[0], strerror(e));
        return -1;
    }
    int status;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status)) {
        magma_errf(s->err, sizeof s->err, "%s ended with code %d", base_name(argv[0]), WEXITSTATUS(status));
        return WEXITSTATUS(status);
    }
    magma_errf(s->err, sizeof s->err, "%s was stopped", base_name(argv[0]));
    return -1;
}

// This binary's own command c with up to four arguments, NULL past the last, on the same profile where
// the command reads one. 0, or 1 printed.
static int run_self(setup *s, magma_cmd c, const char *const args[5], const char *ahead_fit) {
    char exe[PATH_MAX];
    uint32_t size = sizeof exe;
    if (_NSGetExecutablePath(exe, &size) != 0) {
        magma_errf(s->err, sizeof s->err, "this program's path is too long");
        return fail(s);
    }
    char *argv[12];
    int n = 0;
    argv[n++] = exe;
    if (magma_cmd_takes(c, MAGMA_OPT_PROFILE)) {
        argv[n++] = (char *)magma_opts[MAGMA_OPT_PROFILE].name;
        argv[n++] = (char *)s->profile;
    }
    if (ahead_fit && *ahead_fit) {
        argv[n++] = (char *)magma_opts[MAGMA_OPT_AHEAD_FIT].name;
        argv[n++] = (char *)ahead_fit;
    }
    argv[n++] = (char *)magma_cmds[c].name;
    for (int k = 0; k < 5 && args[k]; k++) argv[n++] = (char *)args[k];
    argv[n] = NULL;
    uint64_t wired;
    const int known = magma_wired_bytes(&wired, NULL, 0) == 0,
              code = run(s, argv, c == MAGMA_CMD_BENCHMARK);
    if (known) magma_memory_settle(wired);
    if (code == 0) return 0;
    char why[sizeof s->err];
    snprintf(why, sizeof why, "%s", s->err);
    // Setup goes on without the cache's sizing (size_cache) and without the benchmark, its last step.
    magma_errf(s->err, sizeof s->err, "magma %s failed (%s)%s", magma_cmds[c].name, why,
               c == MAGMA_CMD_RECOMMEND || c == MAGMA_CMD_BENCHMARK ? "" : "; run magma setup again to go on from here");
    return fail(s);
}

// The file's SHA-256 against hex, read past the file cache. 0, or -1 with the reason in err.
static int sha_check(setup *s, const char *path, const char *hex) {
    enum { CHUNK = 8 << 20 };
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    uint8_t *buf = NULL, d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX c;
    CC_SHA256_Init(&c);
    ssize_t n = -1;
    if (fd >= 0 && posix_memalign((void **)&buf, 16384, CHUNK) == 0) {
        fcntl(fd, F_NOCACHE, 1);
        while ((n = read(fd, buf, CHUNK)) > 0) CC_SHA256_Update(&c, buf, (CC_LONG)n);
    }
    if (n < 0) magma_errf(s->err, sizeof s->err, "%s: %s", path, strerror(errno));
    free(buf);
    if (fd >= 0) close(fd);
    if (n < 0) return -1;
    CC_SHA256_Final(d, &c);
    char got[2 * sizeof d + 1];
    for (size_t k = 0; k < sizeof d; k++) snprintf(got + 2 * k, 3, "%02x", d[k]);
    if (strcmp(got, hex) == 0) return 0;
    magma_errf(s->err, sizeof s->err, "%s: SHA-256 %s, not the published %s", path, got, hex);
    return -1;
}

// Downloads r to path, going on from what is there; a file whole but wrong is deleted. 0, or 1 printed.
static int download(setup *s, const remote *r, const char *path) {
    const uint64_t have = size_of(path);
    if (have != r->bytes) {
        char dir[PATH_MAX];
        snprintf(dir, sizeof dir, "%s", path);
        *strrchr(dir, '/') = '\0';
        const uint64_t need = have < r->bytes ? r->bytes - have : r->bytes, room = room_in(dir);
        if (room < need) {
            magma_errf(s->err, sizeof s->err, "%s: %.1f GB free, the download needs %.1f", dir, room / 1e9, need / 1e9);
            return fail(s);
        }
        if (have > r->bytes && unlink(path) != 0) {
            magma_errf(s->err, sizeof s->err, "%s: %s", path, strerror(errno));
            return fail(s);
        }
        fprintf(s->out, "%s %s, %.2f GB\n", have && have < r->bytes ? "Going on with" : "Downloading", r->file,
                need / 1e9);
        char *argv[] = {"/usr/bin/curl", "--fail", "--location", "--proto", "=https", "--retry", "5", "--progress-bar",
                        "--continue-at", "-", "--output", (char *)path, (char *)r->url, NULL};
        if (run(s, argv, 0) != 0) {
            fprintf(s->out, "The part downloaded stays in %s: run magma setup again to go on.\n", path);
            return fail(s);
        }
        if (size_of(path) != r->bytes) {
            magma_errf(s->err, sizeof s->err, "%s: %" PRIu64 " bytes, not the published %" PRIu64, path, size_of(path),
                       r->bytes);
            unlink(path);
            return fail(s);
        }
    }
    if (!r->sha256) return 0;
    fprintf(s->out, "Checking %s\n", r->file);
    fflush(s->out);
    if (sha_check(s, path, r->sha256) == 0) return 0;
    unlink(path);
    return fail(s);
}

static int rename_to(setup *s, const char *from, const char *to) {
    if (rename(from, to) == 0) return 0;
    magma_errf(s->err, sizeof s->err, "%s: %s", to, strerror(errno));
    return fail(s);
}

// A folder for a download into dir, asked for, made when missing. 0; 1 printed; 2 the answers ended.
static int ask_folder(setup *s, char dir[PATH_MAX]) {
    char def[PATH_MAX];
    if (magma_home_make("models", s->err, sizeof s->err) != 0) return fail(s);
    snprintf(def, sizeof def, "%s/models", magma_home());
    for (;;) {
        const char *a = magma_ask(&s->io, "Folder for the model", def), *home = getenv("HOME");
        if (!a) return 2;
        char given[PATH_MAX];
        const int tilde = a[0] == '~' && a[1] == '/' && home;
        const int n = snprintf(given, sizeof given, "%s%s", tilde ? home : "", a + tilde);
        if (n <= 0 || n >= PATH_MAX - 128) fprintf(s->out, "the path is too long\n");
        else if (mkdir(given, 0755) != 0 && errno != EEXIST) fprintf(s->out, "%s: %s\n", given, strerror(errno));
        else if (!realpath(given, dir)) fprintf(s->out, "%s: %s\n", given, strerror(errno));
        else if (access(dir, W_OK) != 0) fprintf(s->out, "%s: %s\n", dir, strerror(errno));
        else return 0;
    }
}

// The entry of gguf in the map, made under a name asked for when there is none; its name to s->name.
static int take(setup *s, const char *gguf, const char *name, unsigned own) {
    for (size_t k = 0; k < s->m.n; k++)
        if (strcmp(s->m.v[k].gguf, gguf) == 0) {
            snprintf(s->name, sizeof s->name, "%s", s->m.v[k].name);
            return 0;
        }
    char def[MAGMA_MODEL_NAME];
    if (name && !magma_models_find(&s->m, name)) snprintf(def, sizeof def, "%s", name);
    else magma_model_name_from(&s->m, gguf, def);
    magma_entry *e;
    do {
        const char *a = magma_ask(&s->io, "Short name", def);
        if (!a) return 2;
        if (!(e = magma_models_add(&s->m, a, s->err, sizeof s->err))) fprintf(s->out, "%s\n", s->err);
    } while (!e && s->m.n < MAGMA_MODELS_MAX);
    if (!e) return fail(s);
    snprintf(s->name, sizeof s->name, "%s", e->name);
    snprintf(e->gguf, sizeof e->gguf, "%s", gguf);
    e->own = own;
    return save(s);
}

// Downloads model r, or goes on with it, and enters it in the map.
static int fetch_model(setup *s, const remote *r) {
    char dir[PATH_MAX], part[PATH_MAX], path[PATH_MAX];
    int rc = ask_folder(s, dir);
    if (rc) return rc;
    if (snprintf(path, sizeof path, "%s/%s", dir, r->file) >= PATH_MAX ||
        snprintf(part, sizeof part, "%s.download", path) >= PATH_MAX) {
        magma_errf(s->err, sizeof s->err, "%s: the path is too long", dir);
        return fail(s);
    }
    if (size_of(path)) {
        // In magma's own folder it is magma's: a run stopped before the map named it.
        char own[PATH_MAX], real[PATH_MAX];
        if (home_path(s, own, "models", r->file, "")) return 1;
        const int mine = realpath(own, real) && strcmp(real, path) == 0;
        fprintf(s->out, "%s is there already.\n", path);
        return take(s, path, r->name, mine ? MAGMA_OWN_GGUF : 0);
    }
    if ((rc = download(s, r, part)) != 0) return rc;
    if ((rc = rename_to(s, part, path)) != 0) return rc;
    return take(s, path, r->name, MAGMA_OWN_GGUF);
}

// The model: the one given, else asked among the map's, those found on the Mac and the downloads.
static int choose(setup *s, const char *given) {
    char path[PATH_MAX];
    if (given && magma_models_find(&s->m, given)) {
        snprintf(s->name, sizeof s->name, "%s", given);
        return 0;
    }
    if (given) {
        for (int k = 0; k < N_MODELS; k++)
            if (strcmp(given, MODELS[k].name) == 0 && access(given, F_OK) != 0) return fetch_model(s, &MODELS[k]);
        if (!realpath(given, path)) {
            magma_errf(s->err, sizeof s->err, "%s: no model of that name (magma ls), none to download and no such file",
                       given);
            return fail(s);
        }
        if (magma_serve_takes(path, s->err, sizeof s->err) != 0) return fail(s);
        return take(s, path, NULL, 0);
    }

    magma_paths found = {0};
    int skipped, rc = 2;
    if (magma_find_models(magma_model_dirs(), &found, &skipped) != 0) {
        magma_errf(s->err, sizeof s->err, "out of memory");
        return fail(s);
    }
    // Those in the map already are listed by name.
    size_t n = 0;
    for (size_t k = 0; k < found.n; k++) {
        int in = 0;
        for (size_t i = 0; i < s->m.n && !in; i++) in = strcmp(s->m.v[i].gguf, found.v[k]) == 0;
        if (in) free(found.v[k]);
        else found.v[n++] = found.v[k];
    }
    found.n = n;
    // The default: the map's own, else a known file already here, the first in MODELS' order, else any, else the
    // first download.
    size_t def = s->m.n + found.n;
    if (found.n) def = s->m.n;
    for (int i = N_MODELS; i-- > 0;)
        for (size_t k = found.n; k-- > 0;)
            if (strcmp(base_name(found.v[k]), MODELS[i].file) == 0) def = s->m.n + k;
    for (size_t k = 0; k < s->m.n; k++)
        if (strcmp(s->m.v[k].name, s->m.def) == 0) def = k;

    fprintf(s->out, "Model to set up:\n");
    size_t line = 0;
    for (size_t k = 0; k < s->m.n; k++)
        fprintf(s->out, "  %zu) %s, set up before: %s\n", ++line, s->m.v[k].name, s->m.v[k].gguf);
    for (size_t k = 0; k < found.n; k++)
        fprintf(s->out, "  %zu) on this Mac: %s (%.1f GB)\n", ++line, found.v[k], size_of(found.v[k]) / 1e9);
    for (int k = 0; k < N_MODELS; k++) fprintf(s->out, "  %zu) download %s\n", ++line, MODELS[k].note);
    if (skipped) fprintf(s->out, "  (%d other GGUF files magma does not take; a path answered here says why)\n", skipped);
    char d[24];
    snprintf(d, sizeof d, "%zu", def + 1);
    for (const char *a; (a = magma_ask(&s->io, "Its number, or the path of another GGUF", d));) {
        char *end;
        const unsigned long k = strtoul(a, &end, 10);
        const int number = *a && !*end;
        if (number && k >= 1 && k <= s->m.n) {
            snprintf(s->name, sizeof s->name, "%s", s->m.v[k - 1].name);
            rc = 0;
            break;
        }
        if (number && k > s->m.n + found.n && k <= line) {
            rc = fetch_model(s, &MODELS[k - 1 - s->m.n - found.n]);
            break;
        }
        const char *pick = number && k >= 1 && k <= line ? found.v[k - 1 - s->m.n] : a;
        if (!realpath(pick, path)) {
            fprintf(s->out, "%s: %s\n", pick, strerror(errno));
        } else if (magma_serve_takes(path, s->err, sizeof s->err) != 0) {
            fprintf(s->out, "%s\n", s->err);
        } else {
            rc = take(s, path, NULL, 0);
            break;
        }
    }
    magma_paths_free(&found);
    return rc;
}

// The model file aligned to 4 KiB: magma's own replaced, the user's copied into magma's folder.
static int align(setup *s) {
    magma_entry *e = entry(s);
    magma_model model;
    if (magma_model_open(&model, e->gguf, s->err, sizeof s->err) != 0) return fail(s);
    const int done = model.gguf.alignment % MAGMA_REALIGN_GRID == 0;
    const int taken = magma_serve_check(&model, s->err, sizeof s->err) == 0;
    magma_model_close(&model);
    if (!taken) return fail(s);
    if (done) {
        fprintf(s->out, "The model file is aligned.\n");
        return 0;
    }
    const uint64_t bytes = size_of(e->gguf);
    const int own = (e->own & MAGMA_OWN_GGUF) != 0;
    char dir[PATH_MAX], path[PATH_MAX];
    if (own) {
        if (snprintf(path, sizeof path, "%s.4k", e->gguf) >= PATH_MAX) {
            magma_errf(s->err, sizeof s->err, "%s: the path is too long", e->gguf);
            return fail(s);
        }
        snprintf(dir, sizeof dir, "%s", path);
        *strrchr(dir, '/') = '\0';
    } else {
        if (home_path(s, path, "models", base_name(e->gguf), "")) return 1;
        snprintf(dir, sizeof dir, "%s/models", magma_home());
    }
    if (!own && size_of(path)) {
        // A copy a stopped run left whole; anything else of that name is not touched.
        if (magma_realign_check(e->gguf, path, NULL, NULL, s->err, sizeof s->err) != 0) {
            fprintf(s->out, "%s is another file (%s): the model stays as it is.\n", path, s->err);
            return 0;
        }
    } else {
        const uint64_t room = room_in(dir), need = bytes + (own ? 0 : ROOM_LEFT);
        fprintf(s->out, "\nA copy of the model aligned to 4 KiB takes less CPU work while decoding: %.1f GB %s; %.1f GB "
                "free.\n", bytes / 1e9, own ? "while it is made" : "more, your file untouched", room / 1e9);
        const int yes = magma_ask_yes(&s->io, "Make it", room >= need);
        if (yes < 0) return 2;
        if (!yes) return 0;
        if (own) unlink(path);  // left by a run stopped before the rename below
        if (magma_realign(e->gguf, path, s->out, s->err, sizeof s->err) != 0) return fail(s);
    }
    if (own) return rename_to(s, path, e->gguf);
    // The files beside the user's model are not beside its copy.
    if (!*e->drafter && beside(e->gguf, ".dflash")) snprintf(e->drafter, sizeof e->drafter, "%s.dflash", e->gguf);
    if (!*e->ahead && beside(e->gguf, ".ahead")) snprintf(e->ahead, sizeof e->ahead, "%s.ahead", e->gguf);
    snprintf(e->gguf, sizeof e->gguf, "%s", path);
    e->own |= MAGMA_OWN_GGUF;
    return save(s);
}

// Whether the profile at s->profile is there and this Mac's; the reason in err when not.
static int profile_ok(setup *s, magma_profile *p) {
    return magma_profile_load(p, s->profile, s->err, sizeof s->err) == 0 &&
           magma_profile_check(p, magma_ram_bytes(), p->gpu_max_buffer_bytes, magma_metal_working_set(), s->err,
                               sizeof s->err) == 0;
}

static int profile(setup *s, int again) {
    static magma_profile p;
    if (profile_ok(s, &p) && !again) {
        fprintf(s->out, "This Mac is measured: %s\n", s->profile);
        return 0;
    }
    // The default profile sits in magma's folder; one named by the user, wherever it is.
    if (magma_home_make(NULL, s->err, sizeof s->err) != 0) return fail(s);
    fprintf(s->out, "\nMeasuring this Mac, about 40 seconds.\n");
    const char *const args[5] = {entry(s)->gguf, s->profile};
    return run_self(s, MAGMA_CMD_PROFILE, args, NULL);
}

// The published drafter, downloaded and converted into path. 0, or 1 printed.
static int fetch_drafter(setup *s, const char *path) {
    char part[N_DRAFTER][PATH_MAX], dir[PATH_MAX];
    if (home_path(s, dir, "drafters", "checkpoint", "")) return 1;
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
        magma_errf(s->err, sizeof s->err, "%s: %s", dir, strerror(errno));
        return fail(s);
    }
    for (int k = 0; k < N_DRAFTER; k++) {
        if (snprintf(part[k], PATH_MAX, "%s/%s", dir, DRAFTER[k].file) >= PATH_MAX) {
            magma_errf(s->err, sizeof s->err, "%s: the path is too long", dir);
            return fail(s);
        }
        if (download(s, &DRAFTER[k], part[k]) != 0) return 1;
    }
    if (magma_dfconvert(dir, path, s->out, s->err, sizeof s->err) != 0) return fail(s);
    for (int k = 0; k < N_DRAFTER; k++) unlink(part[k]);
    rmdir(dir);
    return 0;
}

// The drafter: the one there, the published one for the model's shape, or a file or checkpoint named.
static int drafter(setup *s) {
    magma_entry *e = entry(s);
    if (*e->drafter && access(e->drafter, F_OK) == 0) {
        fprintf(s->out, "Drafter: %s\n", e->drafter);
        return 0;
    }
    if (beside(e->gguf, ".dflash")) {
        fprintf(s->out, "Drafter: %s.dflash\n", e->gguf);
        return 0;
    }
    magma_model model;
    if (magma_model_open(&model, e->gguf, s->err, sizeof s->err) != 0) return fail(s);
    const int runs = model.hp.arch == MAGMA_ARCH_QWEN4EXP;
    const int published = runs && model.hp.n_layer == 40 && model.hp.n_embd == 2048;
    char path[PATH_MAX];
    int rc = 1;
    if (!runs) {
        fprintf(s->out, "No drafter: magma drafts for Qwen4 models only.\n");
        rc = 0;
        goto done;
    }
    static const char *const words[] = {"download", "file", "none"};
    static const char *const notes[] = {"the published DFlash 2 drafter for Qwen4-35B-A3B and models tuned from it, "
                                        "0.8 GB, converted to 0.4 GB",
                                        "a drafter of yours: a converted GGUF, or a folder with config.json and "
                                        "model.safetensors",
                                        "no drafter"};
    fprintf(s->out, "\nA drafter proposes the next tokens and the model checks them: a faster decode.\n");
    int k = magma_ask_choice(&s->io, "Drafter", published ? words : words + 1, published ? notes : notes + 1,
                             published ? 3 : 2, published ? 0 : 1);
    if (k < 0) {
        rc = 2;
        goto done;
    }
    if (!published) k++;
    unsigned own = MAGMA_OWN_DRAFTER;
    int converted = 0;
    if (k == 2) {
        rc = 0;
        goto done;
    }
    if (k == 0) {
        if (home_path(s, path, "drafters", DRAFTER_NAME, "")) goto done;
        if (!size_of(path) && fetch_drafter(s, path) != 0) goto done;
    } else {
        const char *a = magma_ask(&s->io, "Its path", NULL);
        char given[PATH_MAX];
        struct stat st;
        if (!a) {
            rc = 2;
            goto done;
        }
        if (!realpath(a, given) || stat(given, &st) != 0) {
            magma_errf(s->err, sizeof s->err, "%s: %s", a, strerror(errno));
            fail(s);
            goto done;
        }
        if (S_ISDIR(st.st_mode)) {
            if (home_path(s, path, "drafters", s->name, "-dflash2-q4_k.gguf")) goto done;
            if (!size_of(path) && magma_dfconvert(given, path, s->out, s->err, sizeof s->err) != 0) {
                fail(s);
                goto done;
            }
            converted = 1;
        } else {
            memcpy(path, given, sizeof path);
            own = 0;
        }
    }
    if (magma_dflash_fits(path, &model, s->err, sizeof s->err) != 0) {
        fail(s);
        if (converted) unlink(path);  // else the next folder given would find it done
        goto done;
    }
    snprintf(e->drafter, sizeof e->drafter, "%s", path);
    e->own = (e->own & ~MAGMA_OWN_DRAFTER) | own;
    rc = save(s);
done:
    magma_model_close(&model);
    return rc;
}

// Reads magma's text once with the model: the read-ahead's matrices into fresh, which must not exist, and
// the experts every token used into the route trace the sizing reads (size_cache).
static int read_text(setup *s, const char *fresh) {
    magma_entry *e = entry(s);
    char routes[PATH_MAX], part[PATH_MAX];
    if (home_path(s, routes, "tmp", s->name, ".trace") || home_path(s, part, "tmp", s->name, ".trace.new")) return 1;
    unlink(fresh);
    unlink(routes);
    const char *const args[5] = {e->gguf, fresh, magma_opts[MAGMA_OPT_ROUTES].name, part};
    // Renamed once whole: a setup stopped here leaves no cut trace to size by.
    if (run_self(s, MAGMA_CMD_AHEAD, args, NULL) == 0) return rename_to(s, part, routes) ? 1 : 0;
    unlink(part);
    return 1;
}

// The read-ahead's matrices, fitted into magma's folder; again fits them anew and replaces only its own.
static int ahead(setup *s, int again) {
    magma_entry *e = entry(s);
    const int have = *e->ahead && access(e->ahead, F_OK) == 0;
    if ((have || beside(e->gguf, ".ahead")) && !(again && have && (e->own & MAGMA_OWN_AHEAD))) {
        fprintf(s->out, "Read-ahead matrices: %s%s\n", have ? e->ahead : e->gguf, have ? "" : ".ahead");
        return 0;
    }
    fprintf(s->out, "\nThe read-ahead's matrices, fitted on the model reading a text, guess which experts the next "
                    "layers use: fewer waits on the SSD. About 2 minutes.\n");
    const int yes = magma_ask_yes(&s->io, "Fit them", 1);
    if (yes < 0) return 2;
    if (!yes) return 0;
    char path[PATH_MAX], fresh[PATH_MAX];
    if (home_path(s, path, "ahead", s->name, ".ahead") || home_path(s, fresh, "ahead", s->name, ".ahead.new")) return 1;
    if (read_text(s, fresh) != 0 || rename_to(s, fresh, path) != 0) return 1;
    snprintf(e->ahead, sizeof e->ahead, "%s", path);
    e->own |= MAGMA_OWN_AHEAD;
    return save(s);
}

// Writes the timed runs' text, the shipped one's first bytes cut at a line.
static int sizing_text(setup *s, const char *path) {
    size_t len;
    char *text = magma_file_read(magma_ahead_text(), 16 << 20, &len, s->err, sizeof s->err);
    if (!text) return fail(s);
    if (len > SIZING_BYTES) len = SIZING_BYTES;
    while (len && text[len - 1] != '\n') len--;
    const int rc = magma_file_replace(path, text, len, s->err, sizeof s->err);
    free(text);
    return rc ? fail(s) : 0;
}

// The expert cache's size, by magma recommend on the routes of the text the model read (read_text).
static int size_cache(setup *s, int again) {
    static magma_profile p;
    magma_entry *e = entry(s);
    if (!profile_ok(s, &p)) return fail(s);
    static const char *const suffix[] = {".txt", ".ids", ".trace", ".ahead"};
    char f[4][PATH_MAX];
    int rc = 0;
    for (int k = 0; k < 4 && !rc; k++) rc = home_path(s, f[k], "tmp", s->name, suffix[k]);
    if (rc) return rc;
    if (magma_profile_find_cache(&p, e->gguf) && !again) {
        fprintf(s->out, "The expert cache is sized for this model.\n");
        unlink(f[2]);
        return 0;
    }
    fprintf(s->out, "\nThe expert cache's size for this model is measured on this Mac, about 2 minutes: leave the Mac "
                    "to it.\n");
    const int yes = magma_ask_yes(&s->io, "Measure it", 1);
    if (yes < 0) return 2;
    if (!yes) {
        unlink(f[2]);
        return 0;
    }
    const char *const tokenize[5] = {e->gguf, f[0], f[1]}, *const recommend[5] = {e->gguf, f[2], f[1]};
    // The matrices kept from before left no trace: the text is read for it alone.
    if (access(f[2], F_OK) != 0) rc = read_text(s, f[3]);
    if (!rc) rc = sizing_text(s, f[0]) || run_self(s, MAGMA_CMD_TOKENIZE, tokenize, NULL);
    // A Mac at work gives no size, and the model serves without one: the cache follows the free memory.
    if (!rc && run_self(s, MAGMA_CMD_RECOMMEND, recommend, e->ahead) != 0)
        fprintf(s->out, "Going on with the default values; the next magma setup measures this model again.\n");
    for (int k = 0; k < 4; k++) unlink(f[k]);
    return rc;
}

// Whether the server's questions were never answered for the model.
static int unasked(setup *s) {
    const magma_entry *e = entry(s);
    for (int o = 1; o < MAGMA_OPT_COUNT; o++)
        if (e->opt[o]) return 0;
    return 1;
}

// The server's options, asked with those kept for the model as the defaults.
static int server(setup *s) {
    magma_entry *e = entry(s);
    char *argv[] = {"magma", (char *)magma_cmds[MAGMA_CMD_SERVE].name, s->name, NULL};
    magma_args prev;
    magma_models kept = {0};
    static magma_server answers;
    int rc = magma_args_read(3, argv, &prev);
    if (!rc && magma_models_apply(&kept, s->map, &prev, s->err, sizeof s->err) != 0) rc = fail(s);
    // The first time the prompt states are offered on; later a model without them was given "none".
    char states[PATH_MAX];
    if (!rc && unasked(s)) {
        rc = home_path(s, states, "states", "", "");
        if (!rc) states[strlen(states) - 1] = '\0';  // home_path's '/' before the file
        if (!rc) rc = magma_args_put(&prev, MAGMA_OPT_STATE_DIR, states) ? 1 : 0;
    }
    fprintf(s->out, "\n");
    if (!rc) {
        const int has = *e->drafter || beside(e->gguf, ".dflash");
        rc = magma_ask_server(&s->io, e->gguf, s->profile, &prev, has, &answers);
    }
    if (!rc) {
        rc = magma_entry_from_args(e, &answers.a, s->err, sizeof s->err) ? fail(s) : save(s);
        magma_args_free(&answers.a);
    }
    magma_args_free(&prev);
    magma_models_free(&kept);
    return rc;
}

// Whether everything the measures give is there already.
static int measured(setup *s) {
    static magma_profile p;
    const magma_entry *e = entry(s);
    return profile_ok(s, &p) && magma_profile_find_cache(&p, e->gguf) &&
           (*e->ahead ? access(e->ahead, F_OK) == 0 : beside(e->gguf, ".ahead"));
}

// The model's speed, measured once as the server will run it. The model is ready whatever comes of this,
// so nothing here fails setup, and --yes, whose user may not be there, skips it.
static void speed(setup *s) {
    if (s->io.defaults) return;
    fprintf(s->out, "\nmagma benchmark measures how fast this model runs here, in a minute or two; nothing is sent "
                    "unless you say so after its report.\n");
    if (magma_ask_yes(&s->io, "Run it now", 1) != 1) return;
    const char *const args[5] = {s->name};
    if (run_self(s, MAGMA_CMD_BENCHMARK, args, NULL) != 0)
        fprintf(s->out, "%s is ready all the same; magma benchmark %s measures it again.\n", s->name, s->name);
}

int magma_setup(const char *map, const char *profile_path, const char *given, int yes, FILE *in, FILE *out) {
    static setup s;
    memset(&s, 0, sizeof s);
    s.io = magma_ask_open(in, out);
    s.io.defaults = yes;
    s.out = out;
    s.map = map;
    s.profile = profile_path;
    if (magma_home_make(NULL, s.err, sizeof s.err) != 0 || magma_models_load(&s.m, map, s.err, sizeof s.err) != 0)
        return fail(&s);
    say_newer(&s);
    int rc = choose(&s, given), again = 0;
    if (!rc) rc = align(&s);
    if (!rc && measured(&s)) {
        again = magma_ask_yes(&s.io, "The measures of this Mac and model are made. Make them again, about 4 minutes", 0);
        if (again < 0) rc = 2;
    }
    if (!rc) rc = profile(&s, again);
    if (!rc) rc = drafter(&s);
    if (!rc) rc = ahead(&s, again);
    if (!rc) rc = size_cache(&s, again);
    const int first = !rc && unasked(&s);
    if (!rc) rc = server(&s);
    if (!rc && s.m.n > 1 && strcmp(s.m.def, s.name) != 0) {
        const int d = magma_ask_yes(&s.io, "Make it the model magma serve starts with no name", 0);
        if (d > 0) {
            snprintf(s.m.def, sizeof s.m.def, "%s", s.name);
            rc = save(&s);
        }
    }
    if (!rc) fprintf(out, "\n%s is ready: magma serve %s\n", s.name, s.name);
    if (first && !rc) speed(&s);
    if (rc == 2) fprintf(out, "Stopped: what is done stays, and magma setup goes on from there.\n");
    magma_models_free(&s.m);
    return rc;
}

// Deletes the regular files and links of dir, its folders' too to depth levels, then dir.
static int delete_tree(const char *dir, int depth, FILE *out) {
    DIR *d = opendir(dir);
    if (!d) return errno == ENOENT ? 0 : (fprintf(stderr, "%s: %s\n", dir, strerror(errno)), 1);
    int rc = 0;
    for (struct dirent *e; (e = readdir(d));) {
        char path[PATH_MAX];
        struct stat st;
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >= PATH_MAX || lstat(path, &st) != 0) {
            rc = 1;
        } else if (S_ISDIR(st.st_mode)) {
            rc |= depth > 0 ? delete_tree(path, depth - 1, out) : 1;
        } else if (unlink(path) != 0) {
            fprintf(stderr, "%s: %s\n", path, strerror(errno));
            rc = 1;
        }
    }
    closedir(d);
    if (rmdir(dir) != 0) {
        fprintf(stderr, "%s: %s\n", dir, strerror(errno));
        return 1;
    }
    fprintf(out, "deleted %s\n", dir);
    return rc;
}

static int delete_file(const char *path, FILE *out) {
    if (unlink(path) == 0) fprintf(out, "deleted %s\n", path);
    else if (errno != ENOENT) return fprintf(stderr, "%s: %s\n", path, strerror(errno)), 1;
    return 0;
}

static int ends_with(const char *s, const char *end) {
    const size_t n = strlen(s), k = strlen(end);
    return n >= k && strcmp(s + n - k, end) == 0;
}

int magma_uninstall(const char *map, int yes, FILE *in, FILE *out) {
    // The folders magma makes in its own; models apart, since it may hold what the user put there.
    static const char *const made[] = {"ahead", "drafters", "tmp", "states", "benchmarks"};
    char err[1024], path[PATH_MAX];
    const char *home = magma_home();
    magma_ask_io io = magma_ask_open(in, out);
    io.defaults = yes;
    magma_models m;
    int rc = 0;
    if (!*home || access(home, F_OK) != 0) {
        fprintf(out, "No magma folder%s%s: nothing to delete.\n", *home ? " at " : "", home);
        goto program;
    }
    if (magma_models_load(&m, map, err, sizeof err) != 0) {
        // Without the map the models magma downloaded are not known: they stay.
        fprintf(out, "%s; the models stay\n", err);
        memset(&m, 0, sizeof m);
    }
    fprintf(out, "Deletes from %s the map of models, the hardware profile, the drafters, the read-ahead's matrices and "
                 "the prompt states.\n", home);
    const int go = magma_ask_yes(&io, "Go on", 1);
    if (go != 1) {
        magma_models_free(&m);
        return go < 0 ? 2 : 0;
    }
    for (size_t k = 0; k < m.n; k++) {
        const magma_entry *e = &m.v[k];
        if (!(e->own & MAGMA_OWN_GGUF) || !size_of(e->gguf)) continue;
        char q[PATH_MAX + 64];
        snprintf(q, sizeof q, "Delete the model %s too (%.1f GB)", e->gguf, size_of(e->gguf) / 1e9);
        const int gone = magma_ask_yes(&io, q, 0);
        if (gone < 0) {
            magma_models_free(&m);
            return 2;
        }
        if (gone) rc |= delete_file(e->gguf, out);
        else fprintf(out, "kept %s\n", e->gguf);
    }
    for (size_t k = 0; k < m.n; k++) {
        const char *states = m.v[k].opt[MAGMA_OPT_STATE_DIR];
        const size_t h = strlen(home);
        if (states && (strncmp(states, home, h) != 0 || states[h] != '/') && access(states, F_OK) == 0)
            fprintf(out, "kept the prompt states of %s, in a folder of yours: %s\n", m.v[k].name, states);
    }
    magma_models_free(&m);
    for (size_t k = 0; k < sizeof made / sizeof *made; k++) {
        snprintf(path, sizeof path, "%s/%s", home, made[k]);
        rc |= delete_tree(path, 1, out);
    }
    // Downloads and copies left half way.
    snprintf(path, sizeof path, "%s/models", home);
    DIR *d = opendir(path);
    if (d) {
        for (struct dirent *e; (e = readdir(d));) {
            char part[PATH_MAX];
            if ((ends_with(e->d_name, ".download") || ends_with(e->d_name, ".part") || ends_with(e->d_name, ".4k")) &&
                snprintf(part, sizeof part, "%s/%s", path, e->d_name) < PATH_MAX)
                rc |= delete_file(part, out);
        }
        closedir(d);
        rmdir(path);  // fails, as it must, while a model is there
    }
    snprintf(path, sizeof path, "%s/profile.txt", home);
    rc |= delete_file(path, out);
    rc |= delete_file(map, out);  // last: until here a second run knows the models
    if (rmdir(home) == 0) fprintf(out, "deleted %s\n", home);
    else if (errno == ENOTEMPTY) fprintf(out, "%s stays: it holds models or files that are not magma's\n", home);

program:;
    char real[PATH_MAX];
    char *cellar = cellar_in(real);
    if (!*real) return rc;
    if (!cellar) {
        fprintf(out, "The program is %s: delete it, or the folder it was built in\n", real);
        return rc;
    }
    *cellar = '\0';
    if (rc == 0 && snprintf(path, sizeof path, "%s/bin/brew", real) < PATH_MAX && access(path, X_OK) == 0) {
        const int gone = magma_ask_yes(&io, "Remove the program too, with brew uninstall magma", 1);
        if (gone < 0) return 2;
        if (gone) {
            fflush(out);
            execl(path, "brew", "uninstall", "magma", (char *)NULL);  // brew deletes this very file: it takes over
            fprintf(stderr, "%s: %s\n", path, strerror(errno));
            rc = 1;
        }
    }
    fprintf(out, "The program: brew uninstall magma\n");
    return rc;
}
