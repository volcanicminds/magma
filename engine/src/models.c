#include "models.h"

#include <ctype.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ask.h"
#include "fileio.h"
#include "gguf.h"
#include "model.h"
#include "paths.h"
#include "server.h"

#define MAP_FILE "models.json"
#define MAP_MAX_BYTES (1u << 20)

static const struct {
    unsigned bit;
    const char *key;
} own_keys[] = {{MAGMA_OWN_GGUF, "gguf"}, {MAGMA_OWN_DRAFTER, "drafter"}, {MAGMA_OWN_AHEAD, "ahead"}};
#define N_OWN (sizeof own_keys / sizeof own_keys[0])

int magma_models_path(char out[PATH_MAX], char *err, size_t err_len) {
    const char *home = magma_home();
    const int n = snprintf(out, PATH_MAX, "%s/" MAP_FILE, home);
    if (*home && n > 0 && n < PATH_MAX) return 0;
    magma_errf(err, err_len, "no folder for magma's files: set HOME or MAGMA_HOME");
    return -1;
}

int magma_model_name_ok(const char *s) {
    const size_t n = strlen(s);
    if (n == 0 || n >= MAGMA_MODEL_NAME || !(islower((unsigned char)*s) || isdigit((unsigned char)*s))) return 0;
    if (n > 5 && strcmp(s + n - 5, ".gguf") == 0) return 0;
    for (const char *p = s; *p; p++)
        if (!islower((unsigned char)*p) && !isdigit((unsigned char)*p) && !strchr("._-", *p)) return 0;
    return 1;
}

// Whether the word of n bytes is a parameter count (35B, 1.5b, 800M) or a type (Q4_K_M, IQ2_S, F16,
// BF16): where a GGUF's file name stops naming the model.
static int size_or_type(const char *s, size_t n) {
    size_t k = 0;
    while (k < n && (isdigit((unsigned char)s[k]) || (k && s[k] == '.'))) k++;
    if (k && k + 1 == n && strchr("bBmM", s[k])) return 1;
    k = n > 2 && strncasecmp(s, "bf", 2) == 0 ? 2 : n > 2 && strncasecmp(s, "iq", 2) == 0 ? 2 : 1;
    return n > k && strchr("bBfFiIqQ", s[0]) && (k == 2 || strchr("fFqQ", s[0])) && isdigit((unsigned char)s[k]);
}

void magma_model_name_from(const magma_models *m, const char *gguf, char out[MAGMA_MODEL_NAME]) {
    const char *base = strrchr(gguf, '/');
    base = base ? base + 1 : gguf;
    size_t len = strlen(base);
    if (len > 5 && strcasecmp(base + len - 5, ".gguf") == 0) len -= 5;
    // The words before the first size or type, all of them when the name starts with one.
    size_t keep = 0;
    for (size_t at = 0; at < len;) {
        size_t w = strcspn(base + at, "-");
        if (w > len - at) w = len - at;
        if (size_or_type(base + at, w)) break;
        keep = at + w;
        at += w + 1;
    }
    if (!keep) keep = len;
    // Room for the number a taken name gets.
    if (keep > MAGMA_MODEL_NAME - 5) keep = MAGMA_MODEL_NAME - 5;
    size_t n = 0;
    for (size_t k = 0; k < keep; k++) {
        const unsigned char ch = (unsigned char)base[k];
        const int alnum = ch < 128 && isalnum(ch);
        if (n == 0 && !alnum) continue;
        out[n++] = alnum ? (char)tolower(ch) : ch == '.' || ch == '_' ? (char)ch : '-';
    }
    while (n && !isalnum((unsigned char)out[n - 1])) n--;
    if (!n) n = (size_t)snprintf(out, MAGMA_MODEL_NAME, "model");
    out[n] = '\0';
    for (int k = 2; magma_models_find(m, out); k++) snprintf(out + n, MAGMA_MODEL_NAME - n, "-%d", k);
}

magma_entry *magma_models_find(const magma_models *m, const char *name) {
    for (size_t k = 0; k < m->n; k++)
        if (strcmp(m->v[k].name, name) == 0) return &m->v[k];
    return NULL;
}

magma_entry *magma_models_add(magma_models *m, const char *name, char *err, size_t err_len) {
    if (!magma_model_name_ok(name)) {
        magma_errf(err, err_len, "%.60s: a name takes up to %d lower case letters, digits, '.', '_' and '-', a letter "
                   "or a digit first", name, MAGMA_MODEL_NAME - 1);
        return NULL;
    }
    if (magma_models_find(m, name)) {
        magma_errf(err, err_len, "%s is there already: another name, or magma rm %s first", name, name);
        return NULL;
    }
    if (m->n == MAGMA_MODELS_MAX) {
        magma_errf(err, err_len, "%d models already, the most the map holds", MAGMA_MODELS_MAX);
        return NULL;
    }
    magma_entry *v = realloc(m->v, (m->n + 1) * sizeof *v);
    if (!v) {
        magma_errf(err, err_len, "out of memory");
        return NULL;
    }
    m->v = v;
    magma_entry *e = &v[m->n++];
    memset(e, 0, sizeof *e);
    snprintf(e->name, sizeof e->name, "%s", name);
    if (!*m->def) snprintf(m->def, sizeof m->def, "%s", name);
    return e;
}

static void entry_free(magma_entry *e) {
    for (int o = 0; o < MAGMA_OPT_COUNT; o++) free(e->opt[o]);
}

void magma_models_remove(magma_models *m, magma_entry *e) {
    const int was_default = strcmp(m->def, e->name) == 0;
    entry_free(e);
    m->n--;
    memmove(e, e + 1, (size_t)(m->v + m->n - e) * sizeof *e);
    if (was_default) snprintf(m->def, sizeof m->def, "%s", m->n ? m->v[0].name : "");
}

void magma_models_free(magma_models *m) {
    for (size_t k = 0; k < m->n; k++) entry_free(&m->v[k]);
    free(m->v);
    memset(m, 0, sizeof *m);
}

int magma_entry_set(magma_entry *e, magma_opt o, const char *text) {
    char *copy = text ? strdup(text) : NULL;
    if (text && !copy) return -1;
    free(e->opt[o]);
    e->opt[o] = copy;
    return 0;
}

int magma_entry_takes(magma_opt o) {
    return magma_cmd_takes(MAGMA_CMD_SERVE, o) && o != MAGMA_OPT_PRINT_SETTINGS && o != MAGMA_OPT_DFLASH &&
           o != MAGMA_OPT_AHEAD_FIT;
}

// Refuses an object's key that is none of keys, so that a map written by a later magma or by hand is
// not cut to what this one knows.
static int known_keys(const magma_json *j, const char *const *keys, const char *of, char *err, size_t err_len) {
    for (size_t k = 0; k < j->obj.n; k++) {
        const char *key = j->obj.k[k]->str.s;
        const char *const *p = keys;
        while (*p && strcmp(*p, key) != 0) p++;
        if (!*p) {
            magma_errf(err, err_len, "unknown key %.60s%s%s", key, *of ? " of " : "", of);
            return -1;
        }
    }
    return 0;
}

// An absolute path of the entry, "" for null or none.
static int read_path(const magma_json *e, const char *key, const char *name, char out[PATH_MAX], char *err,
                     size_t err_len) {
    const magma_json *j = magma_json_get(e, key);
    out[0] = '\0';
    if (!j || j->type == MAGMA_J_NULL) return 0;
    if (j->type != MAGMA_J_STRING || j->str.s[0] != '/' || strlen(j->str.s) != j->str.len || j->str.len >= PATH_MAX) {
        magma_errf(err, err_len, "%s of %s is no absolute path", key, name);
        return -1;
    }
    memcpy(out, j->str.s, j->str.len + 1);
    return 0;
}

static int read_entry(magma_models *m, const char *name, const magma_json *j, char *err, size_t err_len) {
    static const char *const keys[] = {"gguf", "drafter", "ahead", "own", "options", NULL};
    magma_entry *e = magma_models_add(m, name, err, err_len);
    if (!e) return -1;
    if (j->type != MAGMA_J_OBJECT) {
        magma_errf(err, err_len, "%s is no object", name);
        return -1;
    }
    if (known_keys(j, keys, name, err, err_len) || read_path(j, "gguf", name, e->gguf, err, err_len) ||
        read_path(j, "drafter", name, e->drafter, err, err_len) || read_path(j, "ahead", name, e->ahead, err, err_len))
        return -1;
    if (!*e->gguf) {
        magma_errf(err, err_len, "%s has no gguf", name);
        return -1;
    }
    const magma_json *own = magma_json_get(j, "own"), *opts = magma_json_get(j, "options");
    if ((own && own->type != MAGMA_J_ARRAY) || (opts && opts->type != MAGMA_J_OBJECT)) {
        magma_errf(err, err_len, "%s: own is an array and options an object", name);
        return -1;
    }
    for (size_t k = 0; own && k < own->arr.n; k++) {
        size_t w = 0;
        while (w < N_OWN && !magma_json_is_string(own->arr.v[k], own_keys[w].key)) w++;
        if (w == N_OWN) {
            magma_errf(err, err_len, "%s: own holds gguf, drafter and ahead only", name);
            return -1;
        }
        e->own |= own_keys[w].bit;
    }
    for (size_t k = 0; opts && k < opts->obj.n; k++) {
        const char *key = opts->obj.k[k]->str.s, *text;
        const magma_opt o = magma_opt_by_key(MAGMA_CMD_SERVE, key);
        char num[64], why[256];
        if (o == MAGMA_OPT_NONE || !magma_entry_takes(o)) {
            magma_errf(err, err_len, "%s: no option %.60s to keep", name, key);
            return -1;
        }
        if (magma_opt_from_json(o, opts->obj.v[k], num, &text, why, sizeof why) != 0) {
            magma_errf(err, err_len, "%s: %s", name, why);
            return -1;
        }
        if (text && magma_opts[o].type != MAGMA_T_FLAG && !magma_opt_valid(o, text)) {
            magma_errf(err, err_len, "%s: option %s cannot be %.60s", name, key, text);
            return -1;
        }
        if (magma_entry_set(e, o, text) != 0) {
            magma_errf(err, err_len, "out of memory");
            return -1;
        }
    }
    return 0;
}

static int read_map(magma_models *m, const magma_json *r, char *err, size_t err_len) {
    static const char *const keys[] = {"magma", "version", "default", "models", NULL};
    const magma_json *ver = magma_json_get(r, "version"), *def = magma_json_get(r, "default"),
                     *models = magma_json_get(r, "models");
    if (!magma_json_is_string(magma_json_get(r, "magma"), "models") || !ver || ver->type != MAGMA_J_INT ||
        ver->i != 1 || !models || models->type != MAGMA_J_OBJECT) {
        magma_errf(err, err_len, "not a magma map of models of version 1");
        return -1;
    }
    if (known_keys(r, keys, "", err, err_len)) return -1;
    for (size_t k = 0; k < models->obj.n; k++)
        if (read_entry(m, models->obj.k[k]->str.s, models->obj.v[k], err, err_len)) return -1;
    m->def[0] = '\0';
    if (!def || def->type == MAGMA_J_NULL) return 0;
    if (def->type != MAGMA_J_STRING || !magma_models_find(m, def->str.s)) {
        magma_errf(err, err_len, "the default is none of the models");
        return -1;
    }
    snprintf(m->def, sizeof m->def, "%s", def->str.s);
    return 0;
}

int magma_models_load(magma_models *m, const char *path, char *err, size_t err_len) {
    memset(m, 0, sizeof *m);
    if (access(path, F_OK) != 0 && errno == ENOENT) return 0;
    size_t len;
    char *text = magma_file_read(path, MAP_MAX_BYTES, &len, err, err_len);
    if (!text) return -1;
    char why[512];
    magma_json_doc *doc = magma_json_parse(text, len, why, sizeof why);
    free(text);
    const int rc = doc ? read_map(m, magma_json_root(doc), why, sizeof why) : -1;
    if (doc) magma_json_free(doc);
    if (rc != 0) {
        magma_models_free(m);
        magma_errf(err, err_len, "%s: %s; mend it, or remove it to start again", path, why);
    }
    return rc;
}

static int put_str(magma_bytes *b, const char *s) {
    return magma_bytes_puts(b, "\"") || magma_json_escape(b, s, strlen(s)) || magma_bytes_puts(b, "\"");
}

// "key": "path", or null for none.
static int put_path(magma_bytes *b, const char *key, const char *path) {
    return magma_bytes_puts(b, ",\n      ") || put_str(b, key) || magma_bytes_puts(b, ": ") ||
           (*path ? put_str(b, path) : magma_bytes_puts(b, "null"));
}

static int put_entry(magma_bytes *b, const magma_entry *e) {
    int bad = put_str(b, e->name) || magma_bytes_puts(b, ": {\n      \"gguf\": ") || put_str(b, e->gguf) ||
              put_path(b, "drafter", e->drafter) || put_path(b, "ahead", e->ahead) ||
              magma_bytes_puts(b, ",\n      \"own\": [");
    int n = 0;
    for (size_t k = 0; k < N_OWN && !bad; k++)
        if (e->own & own_keys[k].bit) bad = magma_bytes_puts(b, n++ ? ", " : "") || put_str(b, own_keys[k].key);
    bad = bad || magma_bytes_puts(b, "],\n      \"options\": {");
    n = 0;
    for (int o = 1; o < MAGMA_OPT_COUNT && !bad; o++)
        if (e->opt[o])
            bad = magma_bytes_puts(b, n++ ? ", " : "") || put_str(b, magma_opts[o].name + 2) ||
                  magma_bytes_puts(b, ": ") || magma_opt_to_json(b, (magma_opt)o, e->opt[o]);
    return bad || magma_bytes_puts(b, "}\n    }");
}

int magma_models_save(const magma_models *m, const char *path, char *err, size_t err_len) {
    magma_bytes b = {0};
    int bad = magma_bytes_puts(&b, "{\n  \"magma\": \"models\",\n  \"version\": 1,\n  \"default\": ") ||
              (*m->def ? put_str(&b, m->def) : magma_bytes_puts(&b, "null")) ||
              magma_bytes_puts(&b, ",\n  \"models\": {");
    for (size_t k = 0; k < m->n && !bad; k++)
        bad = magma_bytes_puts(&b, k ? ",\n    " : "\n    ") || put_entry(&b, &m->v[k]);
    bad = bad || magma_bytes_puts(&b, m->n ? "\n  }\n}\n" : "}\n}\n");
    if (bad) magma_errf(err, err_len, "out of memory");
    const int rc = bad ? -1 : magma_file_replace(path, b.p, b.n, err, err_len);
    magma_bytes_free(&b);
    return rc;
}

// Gives a option o of the entry where the command takes it and the command line leaves room for it.
static int add_opt(magma_args *a, magma_opt o, const char *text) {
    if (!text || !*text || !magma_cmd_takes(a->cmd, o) || magma_args_has(a, o) || magma_args_bars(a, o)) return 0;
    return magma_args_put(a, o, text);
}

int magma_models_apply(magma_models *m, const char *path, magma_args *a, char *err, size_t err_len) {
    static const char given_first[] = "<gguf>", given_or_not[] = "[<gguf>]";
    const char *spec = magma_cmds[a->cmd].args;
    const int optional = strncmp(spec, given_or_not, sizeof given_or_not - 1) == 0;
    // add's argument is a file: a name there would add a model from the map to the map.
    if (a->cmd == MAGMA_CMD_ADD || (!optional && strncmp(spec, given_first, sizeof given_first - 1) != 0)) return 0;
    const char *given = a->n_pos ? a->pos[0] : NULL;
    if (given ? !magma_model_name_ok(given) : !optional) return 0;
    if (magma_models_load(m, path, err, err_len) != 0) return -1;
    if (!given && !*m->def) {
        magma_errf(err, err_len, "%s: no model given and none added: magma add <gguf>", magma_cmds[a->cmd].name);
        return -1;
    }
    const magma_entry *e = magma_models_find(m, given ? given : m->def);
    if (!e) {
        if (access(given, F_OK) == 0) return 0;
        magma_errf(err, err_len, "%s: no model of that name (magma ls) and no such file", given);
        return -1;
    }
    a->pos[0] = (char *)e->gguf;
    if (!a->n_pos) a->n_pos = 1;
    // The options kept, those that need another after it, then the files: an option kept against a
    // drafter (--mtp) wins over the drafter's file.
    int bad = 0;
    for (int needing = 0; needing < 2; needing++)
        for (int o = 1; o < MAGMA_OPT_COUNT && !bad; o++) {
            // Without its table the model does not open; the other options are the server's.
            if (a->cmd != MAGMA_CMD_SERVE && a->cmd != MAGMA_CMD_BENCHMARK && o != MAGMA_OPT_PLE) continue;
            const magma_opt need = magma_opt_needed((magma_opt)o);
            if ((need != MAGMA_OPT_NONE) != needing || (needing && !magma_args_has(a, need))) continue;
            bad = add_opt(a, (magma_opt)o, e->opt[o]);
        }
    bad = bad || add_opt(a, MAGMA_OPT_DFLASH, e->drafter) || add_opt(a, MAGMA_OPT_AHEAD_FIT, e->ahead);
    if (bad) magma_errf(err, err_len, "%s: an option kept for it does not parse", e->name);
    return bad ? -1 : 0;
}

static uint64_t file_bytes(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (uint64_t)st.st_size : 0;
}

// Whether the model has the file: the entry's own, or one beside its GGUF, found by the engine.
static const char *has_file(const char *path, const char *gguf, const char *suffix) {
    if (*path) return access(path, F_OK) == 0 ? "yes" : "missing";
    char beside[PATH_MAX];
    const int n = snprintf(beside, sizeof beside, "%s%s", gguf, suffix);
    return n > 0 && (size_t)n < sizeof beside && access(beside, F_OK) == 0 ? "yes" : "no";
}

int magma_models_ls(const char *path, FILE *out) {
    char err[1024];
    magma_models m;
    if (magma_models_load(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    if (!m.n) fprintf(out, "no models: magma setup prepares one, magma add <gguf> adds one as it is\n");
    else fprintf(out, "  %-24s %9s  %-8s %-10s options\n", "name", "size", "drafter", "read-ahead");
    for (size_t k = 0; k < m.n; k++) {
        const magma_entry *e = &m.v[k];
        const uint64_t bytes = file_bytes(e->gguf);
        char size[32] = "missing";
        if (bytes) snprintf(size, sizeof size, "%.1f GB", bytes / 1e9);
        fprintf(out, "%c %-24s %9s  %-8s %-10s", strcmp(m.def, e->name) == 0 ? '*' : ' ', e->name, size,
                has_file(e->drafter, e->gguf, ".dflash"), has_file(e->ahead, e->gguf, ".ahead"));
        for (int o = 1; o < MAGMA_OPT_COUNT; o++)
            if (e->opt[o])
                fprintf(out, " %s%s%s", magma_opts[o].name, magma_opts[o].type == MAGMA_T_FLAG ? "" : " ",
                        magma_opts[o].type == MAGMA_T_FLAG ? "" : e->opt[o]);
        fprintf(out, "\n  %s\n", e->gguf);
    }
    magma_models_free(&m);
    return 0;
}

// path from the working folder made absolute, links kept: the files beside a link are those the user
// put there.
static int absolute(const char *path, char out[PATH_MAX], char *err, size_t err_len) {
    char cwd[PATH_MAX] = "";
    if (*path != '/' && !getcwd(cwd, sizeof cwd)) {
        magma_errf(err, err_len, "the working folder: %s", strerror(errno));
        return -1;
    }
    const int n = snprintf(out, PATH_MAX, "%s%s%s", cwd, *cwd ? "/" : "", path);
    if (n > 0 && n < PATH_MAX) return 0;
    magma_errf(err, err_len, "%s: the path is too long", path);
    return -1;
}

// An option's file: absolute, and there.
static int file_at(const char *path, char out[PATH_MAX], char *err, size_t err_len) {
    if (absolute(path, out, err, err_len) != 0) return -1;
    if (access(out, R_OK) == 0) return 0;
    magma_errf(err, err_len, "%s: %s", out, strerror(errno));
    return -1;
}

int magma_entry_from_args(magma_entry *e, const magma_args *a, char *err, size_t err_len) {
    char at[PATH_MAX];
    for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
        if (!magma_entry_takes((magma_opt)o)) continue;
        const char *text = !magma_args_has(a, (magma_opt)o)       ? NULL
                           : magma_opts[o].type == MAGMA_T_FLAG ? "true"
                                                                  : a->v[o].text;
        if (text && (magma_opts[o].flags & MAGMA_OF_PATH)) {
            // The server makes the folder of the prompt states.
            if ((o == MAGMA_OPT_STATE_DIR ? absolute : file_at)(text, at, err, err_len) != 0) return -1;
            text = at;
        }
        if (magma_entry_set(e, (magma_opt)o, text) != 0) {
            magma_errf(err, err_len, "out of memory");
            return -1;
        }
    }
    return 0;
}

static int add_from(magma_models *m, const magma_args *a, magma_entry **added, char *err, size_t err_len) {
    char gguf[PATH_MAX], name[MAGMA_MODEL_NAME];
    if (absolute(a->pos[0], gguf, err, err_len) != 0) return -1;
    if (magma_serve_takes(gguf, err, err_len) != 0) return -1;
    if (a->n_pos == 1) magma_model_name_from(m, gguf, name);
    magma_entry *e = magma_models_add(m, a->n_pos == 1 ? name : a->pos[1], err, err_len);
    if (!e) return -1;
    memcpy(e->gguf, gguf, sizeof gguf);
    if (magma_args_has(a, MAGMA_OPT_DFLASH) &&
        file_at(magma_args_text(a, MAGMA_OPT_DFLASH), e->drafter, err, err_len) != 0)
        return -1;
    if (magma_args_has(a, MAGMA_OPT_AHEAD_FIT) &&
        file_at(magma_args_text(a, MAGMA_OPT_AHEAD_FIT), e->ahead, err, err_len) != 0)
        return -1;
    if (magma_entry_from_args(e, a, err, err_len) != 0) return -1;
    *added = e;
    return 0;
}

int magma_models_add_cmd(const char *path, const magma_args *a, FILE *out) {
    char err[1024];
    magma_models m;
    magma_entry *e = NULL;
    int rc = magma_models_load(&m, path, err, sizeof err);
    if (rc == 0) {
        rc = add_from(&m, a, &e, err, sizeof err) || magma_home_make(NULL, err, sizeof err) ||
             magma_models_save(&m, path, err, sizeof err);
        if (rc == 0)
            fprintf(out, "added %s%s: %s\nstart it with: magma serve %s\n", e->name,
                    strcmp(m.def, e->name) == 0 ? ", the default" : "", e->gguf, e->name);
        magma_models_free(&m);
    }
    if (rc) fprintf(stderr, "%s\n", err);
    return rc ? 1 : 0;
}

static char *file_of(magma_entry *e, unsigned bit) {
    return bit == MAGMA_OWN_GGUF ? e->gguf : bit == MAGMA_OWN_DRAFTER ? e->drafter : e->ahead;
}

// Whether e's file goes with it: magma's, there, and named by no other entry. One that is named by
// another passes to it.
static int goes(magma_models *m, magma_entry *e, unsigned bit) {
    const char *file = file_of(e, bit);
    if (!(e->own & bit) || !*file) return 0;
    int others = 0;
    for (size_t k = 0; k < m->n; k++) {
        if (&m->v[k] == e || strcmp(file_of(&m->v[k], bit), file) != 0) continue;
        m->v[k].own |= bit;
        others = 1;
    }
    return !others && access(file, F_OK) == 0;
}

int magma_models_default_cmd(const char *path, const char *name, FILE *out) {
    char err[1024];
    magma_models m;
    int rc = 1;
    if (magma_models_load(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    if (!magma_models_find(&m, name)) {
        fprintf(stderr, "%s: no model of that name (magma ls)\n", name);
    } else {
        snprintf(m.def, sizeof m.def, "%s", name);
        rc = magma_models_save(&m, path, err, sizeof err) != 0;
        if (rc) fprintf(stderr, "%s\n", err);
        else fprintf(out, "the default is %s\n", m.def);
    }
    magma_models_free(&m);
    return rc;
}

int magma_models_rm_cmd(const char *path, const char *name, FILE *in, FILE *out) {
    char err[1024], gone[3][PATH_MAX];
    int n_gone = 0;
    magma_models m;
    if (magma_models_load(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    magma_entry *e = magma_models_find(&m, name);
    if (!e) {
        fprintf(stderr, "%s: no model of that name (magma ls)\n", name);
        magma_models_free(&m);
        return 1;
    }
    char gguf[PATH_MAX];
    memcpy(gguf, e->gguf, sizeof gguf);
    int gguf_goes = 0;
    if (goes(&m, e, MAGMA_OWN_GGUF)) {
        magma_ask_io io = magma_ask_open(in, out);
        char q[PATH_MAX + 64];
        snprintf(q, sizeof q, "Delete the model file too, %s (%.1f GB)?", e->gguf, file_bytes(e->gguf) / 1e9);
        gguf_goes = magma_ask_yes(&io, q, 0) == 1;
    }
    if (gguf_goes) memcpy(gone[n_gone++], e->gguf, PATH_MAX);
    if (goes(&m, e, MAGMA_OWN_DRAFTER)) memcpy(gone[n_gone++], e->drafter, PATH_MAX);
    if (goes(&m, e, MAGMA_OWN_AHEAD)) memcpy(gone[n_gone++], e->ahead, PATH_MAX);
    // The map first: a stop between the two leaves a file no model names, not a model without its files.
    magma_models_remove(&m, e);
    int rc = 0;
    if (magma_models_save(&m, path, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        rc = 1;
    } else {
        fprintf(out, "removed %s\n", name);
        for (int k = 0; k < n_gone; k++) {
            if (unlink(gone[k]) == 0) {
                fprintf(out, "deleted %s\n", gone[k]);
            } else if (errno != ENOENT) {
                fprintf(stderr, "%s: %s\n", gone[k], strerror(errno));
                rc = 1;
            }
        }
        if (!gguf_goes && file_bytes(gguf)) fprintf(out, "kept %s\n", gguf);
        if (*m.def) fprintf(out, "the default is %s\n", m.def);
    }
    magma_models_free(&m);
    return rc;
}
