#include "paths.h"

#include <errno.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gguf.h"  // magma_errf

// Resolved once, at the first question: the environment and the executable's place do not change
// while the process runs.
static pthread_once_t once = PTHREAD_ONCE_INIT;
static char program[PATH_MAX], kernels[PATH_MAX], ahead_text[PATH_MAX], benchmark_text[PATH_MAX], checks[PATH_MAX],
            home[PATH_MAX], profile[PATH_MAX], model_dirs[4 * PATH_MAX];

// a then b in out (a itself allowed); "" when they do not fit, so that a cut path is never used.
static void join(char *out, size_t len, const char *a, const char *b) {
    char t[PATH_MAX];
    const int n = snprintf(t, sizeof t, "%s%s", a, b);
    if (n < 0 || (size_t)n >= sizeof t || (size_t)n >= len) out[0] = '\0';
    else memcpy(out, t, (size_t)n + 1);
}

static int is_dir(const char *path) {
    struct stat st;
    return *path && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static void add_dir(const char *dir) {
    if (!*dir) return;
    const size_t used = strlen(model_dirs), need = strlen(dir) + (used > 0);
    if (used + need >= sizeof model_dirs) return;
    snprintf(model_dirs + used, sizeof model_dirs - used, "%s%s", used ? ":" : "", dir);
}

static void resolve(void) {
    // The folder above the executable's, links followed: engine of a build tree, an install's prefix.
    char up[PATH_MAX] = "";
    uint32_t len = sizeof program;
    if (_NSGetExecutablePath(program, &len) != 0) program[0] = '\0';
    else if (realpath(program, up)) {
        for (int k = 0; k < 2; k++) {
            char *slash = strrchr(up, '/');
            if (slash) *slash = '\0';
        }
    }
    join(kernels, sizeof kernels, up, "/kernels");
    const int in_tree = is_dir(kernels);
    if (!in_tree) join(kernels, sizeof kernels, up, "/share/magma/kernels");
    join(ahead_text, sizeof ahead_text, up, in_tree ? "/text/ahead.txt" : "/share/magma/text/ahead.txt");
    join(benchmark_text, sizeof benchmark_text, up, in_tree ? "/text/benchmark.txt" : "/share/magma/text/benchmark.txt");
    join(checks, sizeof checks, up, in_tree ? "/text/check" : "/share/magma/text/check");

    const char *given = getenv("MAGMA_HOME"), *user = getenv("HOME");
    if (given && !*given) given = NULL;
    if (user && !*user) user = NULL;
    if (given) join(home, sizeof home, given, "");
    else if (user) join(home, sizeof home, user, "/.magma");

    if (in_tree && !given) join(profile, sizeof profile, up, "/profile.txt");
    if (!*profile || access(profile, F_OK) != 0) {
        profile[0] = '\0';
        if (*home) join(profile, sizeof profile, home, "/profile.txt");
    }

    const char *dirs = getenv("MAGMA_MODEL_DIRS");
    if (dirs && *dirs) {
        snprintf(model_dirs, sizeof model_dirs, "%s", dirs);
        return;
    }
    char d[PATH_MAX];
    if (*home) {
        join(d, sizeof d, home, "/models");
        add_dir(d);
    }
    if (in_tree) {
        char *slash = strrchr(up, '/');
        if (slash) *slash = '\0';
        join(d, sizeof d, up, "/models");
        add_dir(d);
    }
    if (user) {
        join(d, sizeof d, user, "/.lmstudio/models");
        add_dir(d);
        join(d, sizeof d, user, "/.ollama/models");
        add_dir(d);
    }
}

const char *magma_program(void) {
    pthread_once(&once, resolve);
    return program;
}

const char *magma_path_base(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

int magma_path_beside(const char *gguf, const char *suffix, char out[PATH_MAX]) {
    char path[PATH_MAX];
    join(path, sizeof path, gguf, suffix);
    if (out) memcpy(out, path, strlen(path) + 1);
    return *path && access(path, F_OK) == 0;
}

const char *magma_kernel_dir(void) {
    pthread_once(&once, resolve);
    return kernels;
}

const char *magma_ahead_text(void) {
    pthread_once(&once, resolve);
    return ahead_text;
}

const char *magma_benchmark_text(void) {
    pthread_once(&once, resolve);
    return benchmark_text;
}

const char *magma_check_dir(void) {
    pthread_once(&once, resolve);
    return checks;
}

const char *magma_home(void) {
    pthread_once(&once, resolve);
    return home;
}

const char *magma_profile_default(void) {
    pthread_once(&once, resolve);
    return profile;
}

const char *magma_model_dirs(void) {
    pthread_once(&once, resolve);
    return model_dirs;
}

int magma_home_make(const char *sub, char *err, size_t err_len) {
    const char *h = magma_home();
    if (!*h) {
        magma_errf(err, err_len, "no folder for magma's files: set HOME or MAGMA_HOME");
        return -1;
    }
    if (mkdir(h, 0700) != 0 && errno != EEXIST) {
        magma_errf(err, err_len, "%s: %s", h, strerror(errno));
        return -1;
    }
    if (!sub) return 0;
    char d[PATH_MAX], tail[PATH_MAX];
    const int n = snprintf(tail, sizeof tail, "/%s", sub);
    if (n > 0 && (size_t)n < sizeof tail) join(d, sizeof d, h, tail);
    else d[0] = '\0';
    if (!*d) {
        magma_errf(err, err_len, "%s/%s: the path is too long", h, sub);
        return -1;
    }
    if (mkdir(d, 0700) != 0 && errno != EEXIST) {
        magma_errf(err, err_len, "%s: %s", d, strerror(errno));
        return -1;
    }
    return 0;
}
