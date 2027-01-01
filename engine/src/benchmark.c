#include "benchmark.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <mach-o/dyld.h>
#include <pwd.h>
#include <spawn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "fileio.h"
#include "gguf.h"
#include "gpu.h"
#include "hwprobe.h"
#include "model.h"
#include "paths.h"
#include "syscheck.h"
#include "version.h"

extern char **environ;

// A prompt of code, the length of the README's 8K figures, and its reply. The text is one of the
// kernels, which every install has: never the read-ahead's own text, which its matrices were fitted on.
#define PROMPT_TOKENS 7936
#define REPLY_TOKENS 256
#define TEXT_FILE "ggml.metal"

static int fail(const char *err) {
    fflush(stdout);
    fprintf(stderr, "benchmark: %s\n", err);
    return 1;
}

int magma_benchmark_parse(const char *out, magma_benchmark_round *r) {
    *r = (magma_benchmark_round){.accepted = -1};
    int found = 0;
    for (const char *line = out; line && *line; line = strchr(line, '\n'), line += line != NULL) {
        double s, ms, a, b;
        uint32_t steps, drafted, kept;
        char c;
        if (sscanf(line, "prompt %u tokens in %lf s, %lf tok/s; %u generated in %lf s, %lf ms per token", &r->n_prompt, &s,
                   &r->read, &r->n_reply, &s, &ms) == 6 && ms > 0) {
            r->decode = 1e3 / ms;
            found |= 1;
        }
        // Into locals first: other lines start as these do. With every expert cached the line is another.
        if (sscanf(line, "expert cache: %lf GB of slots for %lf GB", &a, &b) == 2) {
            r->cached = a, r->experts = b;
            found |= 2;
        } else if (sscanf(line, "expert cache: %lf GB read in %lf s", &a, &b) == 2) {
            r->cached = r->experts = a;
            found |= 2;
        }
        if (sscanf(line, "Metal holds %lf GB after %c", &a, &c) == 2) {
            r->held = a;
            found |= 4;
        }
        if (sscanf(line, "%u steps after the prompt, %u tokens drafted, %u accepted", &steps, &drafted, &kept) == 3 && drafted)
            r->accepted = (double)kept / drafted;
        if (strncmp(line, "memory: ", 8) == 0) {
            const size_t n = strcspn(line, "\n");
            const char *at = strnstr(line, " experts at 3 bits", n);
            while (at && at > line && isdigit((unsigned char)at[-1])) at--;
            if (at) r->n_b3 = (uint32_t)strtoul(at, NULL, 10);
        }
    }
    return found == 7 ? 0 : -1;
}

void magma_benchmark_model(const char *path, const char *const *words, int n, char out[256]) {
    const char *slash = strrchr(path, '/'), *name = slash ? slash + 1 : path;
    int held = 0;
    for (int k = 0; k < n && !held; k++) held = *words[k] && strcasestr(name, words[k]) != NULL;
    size_t at = 0;
    if (held) at = (size_t)snprintf(out, 256, "name withheld, it holds a name of this Mac or of its user");
    // The name is the file's owner's: what Markdown would read as its own is left out.
    for (const char *s = name; !held && *s && at < 255; s++)
        if (isalnum((unsigned char)*s) || strchr("-_.+ ", *s)) out[at++] = *s;
    out[at] = '\0';
}

int magma_benchmark_checks(const char *out, magma_benchmark_facts *f) {
    static const char none[] = "results not checked: ";
    f->n_check = 0;
    *f->not_checked = '\0';
    for (const char *line = out; line && *line; line = strchr(line, '\n'), line += line != NULL) {
        if (f->n_check < MAGMA_CHECK_TEXTS && magma_check_parse(line, &f->check[f->n_check]) == 0) f->n_check++;
        if (strncmp(line, none, sizeof none - 1) != 0) continue;
        // The reason without what follows in brackets, which is for magma kl's user.
        line += sizeof none - 1;
        size_t n = strcspn(line, "(\n");
        while (n && line[n - 1] == ' ') n--;
        snprintf(f->not_checked, sizeof f->not_checked, "%.*s", (int)n, line);
    }
    return f->n_check == MAGMA_CHECK_TEXTS || *f->not_checked ? 0 : -1;
}

void magma_benchmark_check_line(const magma_check_result *r, FILE *out) {
    if (r->ok) fprintf(out, "- %s ok (KL %.6f)\n", r->name, r->kl);
    else if (fabs(r->kl - r->want_kl) >= 5e-7) fprintf(out, "- %s differs (KL %.6f, expected %.6f)\n", r->name, r->kl, r->want_kl);
    else fprintf(out, "- %s differs (same first choice %.1f%%, expected %.1f%%)\n", r->name, 100 * r->same, 100 * r->want_same);
}

// The texts whose results are as expected.
static int checks_ok(const magma_benchmark_facts *f) {
    int n = 0;
    for (int k = 0; k < f->n_check; k++) n += f->check[k].ok;
    return n;
}

static void means(const magma_benchmark_facts *f, double *read, double *decode) {
    *read = *decode = 0;
    for (int k = 0; k < MAGMA_BENCHMARK_ROUNDS; k++) {
        *read += f->round[k].read / MAGMA_BENCHMARK_ROUNDS;
        *decode += f->round[k].decode / MAGMA_BENCHMARK_ROUNDS;
    }
}

void magma_benchmark_title(const magma_benchmark_facts *f, char out[256]) {
    double read, decode;
    means(f, &read, &decode);
    snprintf(out, 256, "Benchmark: %s, %.0f GB, magma " MAGMA_VERSION ": %.0f read, %.0f written, results %s", f->chip,
             f->ram_bytes / 1073741824.0, read, decode,
             !f->n_check ? "not checked" : checks_ok(f) == f->n_check ? "ok" : "differ");
}

// A text's name as a title has it.
static const char *titled(const char *name, char out[16]) {
    snprintf(out, 16, "%s", name);
    *out = (char)toupper((unsigned char)*out);
    return out;
}

// The report's first lines: the speeds, the results' verdict and the table of the texts.
static int put_results(magma_bytes *b, const magma_benchmark_facts *f) {
    char t[512], name[16];
    double read, decode;
    means(f, &read, &decode);
    const int n_ok = checks_ok(f);
    snprintf(t, sizeof t, "**%.0f tok/s read, %.0f tok/s written, results ", read, decode);
    int bad = magma_bytes_puts(b, t);
    if (!f->n_check) snprintf(t, sizeof t, "not checked.**\n\nResults not checked: %s.\n\n", f->not_checked);
    else if (n_ok == f->n_check) snprintf(t, sizeof t, "as expected on %d texts of %d.**\n\n", n_ok, f->n_check);
    else snprintf(t, sizeof t, "different on %d of %d texts.**\n\n", f->n_check - n_ok, f->n_check);
    bad = bad || magma_bytes_puts(b, t);
    if (!f->n_check) return bad;
    for (int k = 0; k < f->n_check && !bad; k++) {
        const magma_check_result *r = &f->check[k];
        if (r->ok) continue;
        snprintf(t, sizeof t, "Results differ on %s: same first choice %.1f%%, expected %.1f%%; KL %.6f, expected %.6f.\n",
                 titled(r->name, name), 100 * r->same, 100 * r->want_same, r->kl, r->want_kl);
        bad = magma_bytes_puts(b, t);
    }
    if (n_ok < f->n_check)
        bad = bad || magma_bytes_puts(b, "This Mac's GPU may compute something wrong: please share this report.\n\n");
    bad = bad || magma_bytes_puts(b, "| Text | Same first choice | Expected | KL | Expected | |\n"
                                   "| --- | --- | --- | --- | --- | --- |\n");
    for (int k = 0; k < f->n_check && !bad; k++) {
        const magma_check_result *r = &f->check[k];
        snprintf(t, sizeof t, "| %s | %.1f%% | %.1f%% | %.6f | %.6f | %s |\n", titled(r->name, name), 100 * r->same,
                 100 * r->want_same, r->kl, r->want_kl, r->ok ? "ok" : "**differs**");
        bad = magma_bytes_puts(b, t);
    }
    return bad || magma_bytes_puts(b, "\n*Against a less compressed copy of the same model. KL: lower is closer.*\n\n");
}

int magma_benchmark_report(magma_bytes *b, const magma_benchmark_facts *f) {
    char t[2048], b3[32] = "", cores[32] = "", limit[48] = "unknown";
    if (f->gpu_cores > 0) snprintf(cores, sizeof cores, ", %d GPU cores", f->gpu_cores);
    if (f->wired_limit_mb == 0) snprintf(limit, sizeof limit, "macOS's default");
    else if (f->wired_limit_mb > 0) snprintf(limit, sizeof limit, "%ld MB", f->wired_limit_mb);
    const char *before = f->thermal[0] ? f->thermal[0] : "unknown", *after = f->thermal[1] ? f->thermal[1] : "unknown";
    const magma_benchmark_round *r = f->round;
    if (r->n_b3) snprintf(b3, sizeof b3, ", %u at 3 bits", r->n_b3);
    snprintf(t, sizeof t,
             "| | |\n| --- | --- |\n"
             "| magma | " MAGMA_VERSION " |\n"
             "| Mac | %s, %s%s, %.0f GB |\n"
             "| macOS | %s |\n"
             "| GPU memory limit | %s |\n"
             "| Model | %s |\n"
             "| Model file | %s, %.1f GB%s |\n"
             "| Drafter | %s |\n"
             "| Options | %s |\n"
             "| Memory held | %.2f GB, %.0f%% of the experts in it%s |\n"
             "| Thermal state | %s before, %s after |\n\n"
             "| Round | Prompt read, %u tokens | Decode, %u tokens | Drafts accepted |\n| --- | --- | --- | --- |\n",
             f->mac, f->chip, cores, f->ram_bytes / 1073741824.0, f->macos, limit, f->model, f->arch, f->model_bytes / 1e9,
             f->ple ? ", its n-gram table in a file of its own" : "", f->drafter ? "yes" : "no",
             *f->options ? f->options : "none", r->held, r->experts > 0 ? 100 * r->cached / r->experts : 100.0, b3, before,
             after, r->n_prompt, r->n_reply);
    int bad = put_results(b, f) || magma_bytes_puts(b, t);
    for (int k = 0; k < MAGMA_BENCHMARK_ROUNDS && !bad; k++) {
        char kept[16] = "none";
        if (r[k].accepted >= 0) snprintf(kept, sizeof kept, "%.0f%%", 100 * r[k].accepted);
        snprintf(t, sizeof t, "| %d | %.0f tok/s | %.1f tok/s | %s |\n", k + 1, r[k].read, r[k].decode, kept);
        bad = magma_bytes_puts(b, t);
    }
    return bad ? -1 : 0;
}

static void sysctl_text(const char *name, char *out, size_t len) {
    size_t n = len;
    if (sysctlbyname(name, out, &n, NULL, 0) != 0) snprintf(out, len, "unknown");
    out[len - 1] = '\0';
}

static int gpu_cores(void) {
    int n = 0;
    const io_service_t s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
    if (!s) return 0;
    CFTypeRef v = IORegistryEntryCreateCFProperty(s, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (v && CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue(v, kCFNumberIntType, &n);
    if (v) CFRelease(v);
    IOObjectRelease(s);
    return n;
}

// The user's login name, the words of the full one and the Mac's own name, those of three letters or
// more, into words, their text in held.
static int own_names(char held[1024], const char *words[16]) {
    char host[256] = "";
    gethostname(host, sizeof host - 1);
    host[strcspn(host, ".")] = '\0';
    const struct passwd *p = getpwuid(getuid());
    snprintf(held, 1024, "%s,%s,%s", host, p ? p->pw_name : "", p ? p->pw_gecos : "");
    int n = 0;
    for (char *at = held, *w; n < 16 && (w = strsep(&at, ", "));)
        if (strlen(w) >= 3) words[n++] = w;
    return n;
}

static int read_facts(const magma_args *a, magma_benchmark_facts *f, char *err, size_t err_len) {
    char held[1024];
    const char *words[16];
    magma_benchmark_model(a->pos[0], words, own_names(held, words), f->model);
    magma_model m;
    if (magma_model_open(&m, a->pos[0], err, err_len) != 0) return -1;
    snprintf(f->arch, sizeof f->arch, "%s", magma_arch_names[m.hp.arch]);
    f->model_bytes = m.gguf.len;
    magma_model_close(&m);
    f->ram_bytes = magma_ram_bytes();
    sysctl_text("hw.model", f->mac, sizeof f->mac);
    sysctl_text("machdep.cpu.brand_string", f->chip, sizeof f->chip);
    sysctl_text("kern.osproductversion", f->macos, sizeof f->macos);
    f->gpu_cores = gpu_cores();
    f->wired_limit_mb = magma_wired_limit_mb();
    char beside[PATH_MAX];
    f->drafter = !magma_args_has(a, MAGMA_OPT_NO_DRAFT) && !magma_args_has(a, MAGMA_OPT_MTP) &&
                 (magma_args_has(a, MAGMA_OPT_DFLASH) ||
                  (snprintf(beside, sizeof beside, "%s.dflash", a->pos[0]) < PATH_MAX && access(beside, F_OK) == 0));
    f->ple = magma_args_has(a, MAGMA_OPT_PLE);
    size_t at = 0;
    for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
        if (!magma_args_has(a, (magma_opt)o) || magma_opts[o].type == MAGMA_T_TEXT) continue;  // a text may be a path
        const int flag = magma_opts[o].type == MAGMA_T_FLAG;
        at += (size_t)snprintf(f->options + at, sizeof f->options - at, "%s`%s%s%s`", at ? " " : "", magma_opts[o].name,
                               flag ? "" : " ", flag ? "" : a->v[o].text);
        if (at >= sizeof f->options) break;
    }
    return 0;
}

// Runs argv[0], looked for in the PATH when it has no folder, what it prints on either stream into b;
// its exit code, or -1 with the reason in err.
static int run(char *const argv[], magma_bytes *b, char *err, size_t err_len) {
    char part[4096];
    int fd[2];
    if (pipe(fd) != 0) {
        magma_errf(err, err_len, "cannot start %s: %s", argv[0], strerror(errno));
        return -1;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, fd[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&fa, fd[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&fa, fd[0]);
    posix_spawn_file_actions_addclose(&fa, fd[1]);
    fflush(NULL);
    pid_t pid;
    const int e = posix_spawnp(&pid, argv[0], &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fd[1]);
    if (e) {
        close(fd[0]);
        magma_errf(err, err_len, "cannot start %s: %s", argv[0], strerror(e));
        return -1;
    }
    int bad = 0, status;
    for (ssize_t n; (n = read(fd[0], part, sizeof part)) > 0 || (n < 0 && errno == EINTR);)
        if (n > 0 && !bad) bad = magma_bytes_put(b, part, (size_t)n);
    close(fd[0]);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (bad) magma_errf(err, err_len, "out of memory");
    return bad ? -1 : WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

// A step of the measure, this binary with argv[1..]: 0, or -1 with its last lines printed and the reason
// in err.
static int step(char *argv[], magma_bytes *b, char *err, size_t err_len) {
    char exe[PATH_MAX];
    uint32_t size = sizeof exe;
    if (_NSGetExecutablePath(exe, &size) != 0) {
        magma_errf(err, err_len, "cannot start magma again: its path is too long");
        return -1;
    }
    argv[0] = exe;
    b->n = 0;
    const int code = run(argv, b, err, err_len);
    if (code < 0) return -1;
    if (magma_bytes_put(b, "", 1) != 0) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    if (code == 0) return 0;
    size_t at = b->n - 1;
    for (int lines = 0; at && lines < 6; at--) lines += b->p[at - 1] == '\n';
    fflush(stdout);
    fprintf(stderr, "%s", (const char *)b->p + at);
    magma_errf(err, err_len, "magma %s ended with code %d", argv[1], code);
    return -1;
}

// The prompt's ids: the first PROMPT_TOKENS of the text's into path.
static int write_prompt(const char *gguf, const char *path, magma_bytes *b, char *err, size_t err_len) {
    char text[PATH_MAX];
    snprintf(text, sizeof text, "%s/" TEXT_FILE, magma_kernel_dir());
    char *argv[] = {NULL, (char *)magma_cmds[MAGMA_CMD_TOKENIZE].name, (char *)gguf, text, (char *)path, NULL};
    if (step(argv, b, err, err_len) != 0) return -1;
    size_t len, at = 0;
    char *ids = magma_file_read(path, 16 << 20, &len, err, err_len);
    if (!ids) return -1;
    int n = 0;
    while (at < len && n < PROMPT_TOKENS) {
        at += strspn(ids + at, " \n");
        const size_t w = strcspn(ids + at, " \n");
        n += w > 0;
        at += w;
    }
    int rc = -1;
    if (n == PROMPT_TOKENS) rc = magma_file_replace(path, ids, at, err, err_len);
    else magma_errf(err, err_len, "%s: %d tokens, fewer than the %d of the prompt", text, n, PROMPT_TOKENS);
    free(ids);
    return rc;
}

static int put_encoded(magma_bytes *b, const char *s, size_t n) {
    char hex[4];
    int bad = 0;
    for (size_t i = 0; i < n && !bad; i++) {
        const unsigned char c = (unsigned char)s[i];
        const int plain = (c < 0x80 && isalnum(c)) || (c && strchr("-_.~", c));
        if (!plain) snprintf(hex, sizeof hex, "%%%02X", c);
        bad = plain ? magma_bytes_put(b, s + i, 1) : magma_bytes_puts(b, hex);
    }
    return bad;
}

int magma_benchmark_url(magma_bytes *b, const char *title, const char *text, size_t len) {
    return magma_bytes_puts(b, "https://" MAGMA_REPO "/issues/new?title=") ||
                   put_encoded(b, title, strlen(title)) || magma_bytes_puts(b, "&body=") || put_encoded(b, text, len)
               ? -1
               : 0;
}

int magma_benchmark_share(magma_ask_io *io, const magma_benchmark_facts *f, const magma_bytes *report, const char *path,
                          magma_benchmark_publish publish, void *ctx) {
    char title[256];
    magma_benchmark_title(f, title);
    fprintf(io->out, "Share it? The report above, and nothing else, becomes a public issue on " MAGMA_REPO
            ",\nunder your GitHub name, titled \"%s\".\n", title);
    const char *s = magma_ask(io, "Type ok to publish it, or Enter to keep it here", "");
    if (!s || (strcasecmp(s, "ok") != 0 && strcasecmp(s, "yes") != 0 && strcasecmp(s, "y") != 0)) {
        fprintf(io->out, "Nothing was sent.\n");
        return 0;
    }
    magma_bytes url = {0};
    const int bad = magma_benchmark_url(&url, title, report->p, report->n) || magma_bytes_put(&url, "", 1);
    if (!bad) publish(ctx, title, (const char *)url.p, path, io->out);
    magma_bytes_free(&url);
    return bad ? -1 : 1;
}

// By GitHub's own command when it is installed and signed in, else in the browser, where the user presses
// the page's button.
static void publish_issue(void *ctx, const char *title, const char *url, const char *path, FILE *out) {
    (void)ctx;
    char err[256];
    magma_bytes b = {0};
    char *const status[] = {"gh", "auth", "status", "--hostname", "github.com", NULL};
    char *const create[] = {"gh", "issue", "create", "--repo", MAGMA_REPO, "--title", (char *)title,
                            "--body-file", (char *)path, NULL};
    if (run(status, &b, err, sizeof err) == 0) {
        b.n = 0;
        const int code = run(create, &b, err, sizeof err);
        if (code >= 0) fprintf(out, "%.*s", (int)b.n, b.n ? (const char *)b.p : "");
        if (code == 0) {
            fprintf(out, "Published, thank you.\n");
            magma_bytes_free(&b);
            return;
        }
        fprintf(out, "GitHub's command did not publish it; trying the browser.\n");
    }
    b.n = 0;
    char *const open_url[] = {"/usr/bin/open", (char *)url, NULL};
    if (run(open_url, &b, err, sizeof err) == 0)
        fprintf(out, "The issue is in your browser, already written: press its button to publish it.\n");
    else
        fprintf(out, "Nothing was sent: the browser did not open. To publish it yourself, paste %s into\n"
                "https://" MAGMA_REPO "/issues/new\n", path);
    magma_bytes_free(&b);
}

// The options of a that the command takes, after argv's first n; their end.
static int put_options(char **argv, int n, const magma_args *a, magma_cmd cmd) {
    for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
        if (!magma_args_has(a, (magma_opt)o) || !magma_cmd_takes(cmd, (magma_opt)o)) continue;
        argv[n++] = (char *)magma_opts[o].name;
        if (magma_opts[o].type != MAGMA_T_FLAG) argv[n++] = (char *)a->v[o].text;
    }
    return n;
}

// The results' check, in the mode the rounds ran in, which a drafter makes the fast one. One that fails leaves the
// rounds' figures good: the report then says it was not done.
static void check_results(const magma_args *a, magma_benchmark_facts *f, magma_bytes *b, FILE *out) {
    char err[1024], *argv[8 + 2 * MAGMA_OPT_COUNT] = {NULL, (char *)magma_cmds[MAGMA_CMD_KL].name, a->pos[0]};
    const int n = put_options(argv, 3, a, MAGMA_CMD_KL);
    if (f->drafter && !magma_args_has(a, MAGMA_OPT_EXACT) && !magma_args_has(a, MAGMA_OPT_FAST))
        argv[n] = (char *)magma_opts[MAGMA_OPT_FAST].name;
    if (step(argv, b, err, sizeof err) != 0 || magma_benchmark_checks((const char *)b->p, f) != 0) {
        f->n_check = 0;
        snprintf(f->not_checked, sizeof f->not_checked, "the check did not run");
    }
    fprintf(out, f->n_check ? "checking the results:\n\n" : "results not checked: %s\n", f->not_checked);
    for (int k = 0; k < f->n_check; k++) magma_benchmark_check_line(&f->check[k], out);
}

int magma_benchmark(const magma_args *a, FILE *out) {
    static magma_benchmark_facts f;
    char err[1024], ids[PATH_MAX], path[PATH_MAX], n_reply[16], stamp[32];
    if (magma_home_make("tmp", err, sizeof err) != 0 || magma_home_make("benchmarks", err, sizeof err) != 0 ||
        read_facts(a, &f, err, sizeof err) != 0)
        return fail(err);
    const time_t t = time(NULL);
    strftime(stamp, sizeof stamp, "%Y-%m-%d-%H%M%S", localtime(&t));
    if (snprintf(ids, sizeof ids, "%s/tmp/benchmark-%d.ids", magma_home(), (int)getpid()) >= PATH_MAX ||
        snprintf(path, sizeof path, "%s/benchmarks/%s.md", magma_home(), stamp) >= PATH_MAX)
        return fail("the path of magma's folder is too long");
    snprintf(n_reply, sizeof n_reply, "%d", REPLY_TOKENS);
    fprintf(out, "Measuring %s: %d rounds, a prompt of %d tokens and a reply of %d each. A minute or two: stop magma's "
            "server first, and leave the Mac to it.\n", f.model, MAGMA_BENCHMARK_ROUNDS, PROMPT_TOKENS, REPLY_TOKENS);
    magma_bytes b = {0}, report = {0};
    int rc = write_prompt(a->pos[0], ids, &b, err, sizeof err);
    char *argv[8 + 2 * MAGMA_OPT_COUNT] = {NULL, (char *)magma_cmds[MAGMA_CMD_GENERATE].name, a->pos[0], n_reply, ids};
    put_options(argv, 5, a, MAGMA_CMD_GENERATE);
    f.thermal[0] = magma_thermal_name(magma_thermal_state());
    for (int k = 0; k < MAGMA_BENCHMARK_ROUNDS && !rc; k++) {
        uint64_t wired;
        const int known = magma_wired_bytes(&wired, NULL, 0) == 0;
        rc = step(argv, &b, err, sizeof err);
        if (known) magma_memory_settle(wired);
        if (rc) break;
        if ((rc = magma_benchmark_parse((const char *)b.p, &f.round[k])) != 0) {
            magma_errf(err, sizeof err, "magma generate's figures were not found in what it printed");
            break;
        }
        fprintf(out, "round %d: prompt read at %.0f tok/s, decode at %.1f", k + 1, f.round[k].read, f.round[k].decode);
        if (f.round[k].accepted >= 0) fprintf(out, ", %.0f%% of the drafts accepted", 100 * f.round[k].accepted);
        fprintf(out, "\n");
        fflush(out);
    }
    unlink(ids);
    f.thermal[1] = magma_thermal_name(magma_thermal_state());
    if (!rc) check_results(a, &f, &b, out);
    if (!rc && (rc = magma_benchmark_report(&report, &f)) != 0) magma_errf(err, sizeof err, "out of memory");
    if (!rc) rc = magma_file_replace(path, report.p, report.n, err, sizeof err);
    if (!rc) fprintf(out, "\n%.*s\nKept in %s\n", (int)report.n, (const char *)report.p, path);
    if (!rc && isatty(STDIN_FILENO) && isatty(fileno(out))) {
        // What was typed during the measure answers nothing: the question was not on the screen yet.
        tcflush(STDIN_FILENO, TCIFLUSH);
        magma_ask_io io = magma_ask_open(stdin, out);
        if (magma_benchmark_share(&io, &f, &report, path, publish_issue, NULL) < 0) {
            magma_errf(err, sizeof err, "out of memory");
            rc = -1;
        }
    } else if (!rc) {
        fprintf(out, "Nothing was sent.\n");
    }
    magma_bytes_free(&b);
    magma_bytes_free(&report);
    return rc ? fail(err) : 0;
}
