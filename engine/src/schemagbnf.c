// JSON schemas turned into GBNF as llama.cpp's converter writes them (schemagbnf.h). Each function
// follows the one of common/json-schema-to-grammar.cpp at fac2b15 named in its comment; an
// exception there is a fatal failure here, which ends the conversion with its message.
#include "schemagbnf.h"

#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "unicode.h"

#define LIMIT 128  // upstream's COMMON_RECURSIVE_LIMIT

typedef magma_bytes str;  // text with its length; a body or a message may hold NUL bytes

typedef struct {
    char *name, *body;
    size_t name_len, body_len;
} rule;

typedef struct {
    const char *s;
    size_t n;
} span;

struct magma_gbnf_conv {
    rule *rule;  // in the order added; a rule is never changed, only added or, by a pattern's revert, dropped
    size_t n_rule, cap_rule;
    uint32_t *slot;  // the rules by name: 1 + an index, 0 for none; linear probing, at most half full
    size_t n_slot;
    str errors, warnings;  // joined as check_errors joins them
    span *resolving;       // _refs_being_resolved, innermost last
    size_t n_resolving, cap_resolving;
    char **start;  // the names add returned
    size_t n_start, cap_start;
    int depth;
    magma_schema_budget *budget;
    int fatal;
    char msg[160];
};
typedef magma_gbnf_conv conv;

__attribute__((format(printf, 2, 3))) static void fatal(conv *c, const char *fmt, ...) {
    if (c->fatal) return;
    c->fatal = 1;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->msg, sizeof c->msg, fmt, ap);
    va_end(ap);
}

// Steps of work, from the request's budget: a byte written or compared, a probe of the rules'
// index, a node visited. Upstream's rest-of-properties rules are quadratic in an object's optional
// properties, and its rules copied whole at each pattern.
static int spend(conv *c, size_t steps) {
    if (c->fatal) return -1;
    if (c->budget->steps < steps) {
        fatal(c, "more than %u steps to read one request's schemas", MAGMA_SCHEMA_STEPS);
        return -1;
    }
    c->budget->steps -= steps;
    return 0;
}

static int grow(conv *c, void **p, size_t *cap, size_t want, size_t size) {
    if (want <= *cap) return 0;
    size_t n = *cap ? *cap : 16;
    while (n < want) n *= 2;
    void *q = realloc(*p, n * size);
    if (!q) {
        fatal(c, "out of memory");
        return -1;
    }
    *p = q;
    *cap = n;
    return 0;
}

// ---- text ----

static void put(conv *c, str *s, const void *p, size_t n) {
    if (!spend(c, n) && magma_bytes_put(s, p, n)) fatal(c, "out of memory");
}
static void putz(conv *c, str *s, const char *z) { put(c, s, z, strlen(z)); }
static void putstr(conv *c, str *s, const str *t) { put(c, s, t->p, t->n); }
static void putch(conv *c, str *s, char ch) { put(c, s, &ch, 1); }
static void putint(conv *c, str *s, long long v) {
    char b[24];
    put(c, s, b, (size_t)snprintf(b, sizeof b, "%lld", v));
}
static str text(conv *c, const char *z) {
    str s = {0};
    putz(c, &s, z);
    return s;
}
static void sfree(str *s) { magma_bytes_free(s); }

// name + (name.empty() ? "" : "-") + x, upstream's sub_name
static str sub(conv *c, const str *name, const char *x, size_t n) {
    str s = {0};
    putstr(c, &s, name);
    if (name->n) putch(c, &s, '-');
    put(c, &s, x, n);
    return s;
}

// gbnf_format_rule_name: each run of bytes outside [a-zA-Z0-9-] becomes one '-'
static str rule_name(conv *c, const char *s, size_t n) {
    str out = {0};
    int bad = 0;
    for (size_t i = 0; i < n; i++) {
        const char ch = s[i];
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-') {
            putch(c, &out, ch);
            bad = 0;
        } else if (!bad) {
            putch(c, &out, '-');
            bad = 1;
        }
    }
    return out;
}

// format_literal
static void put_literal(conv *c, str *out, const char *s, size_t n) {
    putch(c, out, '"');
    for (size_t i = 0; i < n; i++) {
        switch (s[i]) {
        case '\r': putz(c, out, "\\r"); break;
        case '\n': putz(c, out, "\\n"); break;
        case '"': putz(c, out, "\\\""); break;
        case '\\': putz(c, out, "\\\\"); break;
        default: putch(c, out, s[i]);
        }
    }
    putch(c, out, '"');
}

// _generate_constant_rule: format_literal(value.dump())
static void put_constant(conv *c, str *out, const magma_json *v) {
    magma_bytes d = {0};
    if (magma_json_dump_compact(v, &d)) fatal(c, "out of memory");
    else if (!spend(c, d.n)) put_literal(c, out, d.p, d.n);
    magma_bytes_free(&d);
}

// json(name).dump() as a literal
static void put_key_literal(conv *c, str *out, const char *s, size_t n) {
    magma_bytes d = {0};
    if (magma_bytes_put(&d, "\"", 1) || magma_json_escape(&d, s, n) || magma_bytes_put(&d, "\"", 1))
        fatal(c, "out of memory");
    else if (!spend(c, d.n)) put_literal(c, out, d.p, d.n);
    magma_bytes_free(&d);
}

static void note(conv *c, str *list, const char *sep, str *msg) {
    if (list->n) putz(c, list, sep);
    putstr(c, list, msg);
    sfree(msg);
}

// ---- rules ----

static size_t find(conv *c, const char *name, size_t n) {
    if (!c->n_slot) return SIZE_MAX;
    const size_t mask = c->n_slot - 1;
    for (size_t h = magma_fnv64(name, n) & mask;; h = (h + 1) & mask) {
        if (spend(c, 1) || !c->slot[h]) return SIZE_MAX;
        const rule *r = &c->rule[c->slot[h] - 1];
        if (r->name_len == n && (!n || !memcmp(r->name, name, n))) return c->slot[h] - 1;
    }
}

static void place(conv *c, size_t i) {
    const size_t mask = c->n_slot - 1;
    size_t h = magma_fnv64(c->rule[i].name, c->rule[i].name_len) & mask;
    while (c->slot[h]) h = (h + 1) & mask;
    c->slot[h] = (uint32_t)(i + 1);
}

static void insert(conv *c, const str *name, const str *body) {
    if (c->fatal) return;
    if (2 * (c->n_rule + 1) > c->n_slot) {
        const size_t m = c->n_slot ? 2 * c->n_slot : 256;
        if (spend(c, m + c->n_rule)) return;
        uint32_t *slot = calloc(m, sizeof *slot);
        if (!slot) return fatal(c, "out of memory");
        free(c->slot);
        c->slot = slot;
        c->n_slot = m;
        // in the order added, so that every probe passes only rules added before its own
        for (size_t i = 0; i < c->n_rule; i++) place(c, i);
    }
    if (grow(c, (void **)&c->rule, &c->cap_rule, c->n_rule + 1, sizeof *c->rule)) return;
    rule *r = &c->rule[c->n_rule];
    r->name = malloc(name->n + 1);
    r->body = malloc(body->n + 1);
    if (!r->name || !r->body) {
        free(r->name);
        free(r->body);
        return fatal(c, "out of memory");
    }
    if (name->n) memcpy(r->name, name->p, name->n);
    if (body->n) memcpy(r->body, body->p, body->n);
    r->name[name->n] = r->body[body->n] = 0;
    r->name_len = name->n;
    r->body_len = body->n;
    place(c, c->n_rule++);
}

// Drops the rule added last. Clearing its slot keeps every probe whole: a probe passes only rules
// added before its own, and those added after this one are gone already.
static void pop(conv *c) {
    rule *r = &c->rule[--c->n_rule];
    const size_t mask = c->n_slot - 1;
    size_t h = magma_fnv64(r->name, r->name_len) & mask;
    while (c->slot[h] != c->n_rule + 1) h = (h + 1) & mask;
    c->slot[h] = 0;
    free(r->name);
    free(r->body);
}

static int same_body(conv *c, size_t i, const str *body) {
    if (spend(c, body->n)) return 0;
    return c->rule[i].body_len == body->n && (!body->n || !memcmp(c->rule[i].body, body->p, body->n));
}

// _add_rule: the name as written, with a number after it when another body holds it
static str add_rule(conv *c, const char *name, size_t n, const str *body) {
    str esc = rule_name(c, name, n);
    size_t i = find(c, esc.p, esc.n);
    if (i == SIZE_MAX || same_body(c, i, body)) {
        if (i == SIZE_MAX) insert(c, &esc, body);
        return esc;
    }
    for (long long k = 0; !c->fatal; k++) {
        str key = {0};
        putstr(c, &key, &esc);
        putint(c, &key, k);
        i = find(c, key.p, key.n);
        if (i == SIZE_MAX || same_body(c, i, body)) {
            if (i == SIZE_MAX) insert(c, &key, body);
            sfree(&esc);
            return key;
        }
        sfree(&key);
    }
    return esc;
}
static str add_rule_s(conv *c, const str *name, const str *body) { return add_rule(c, name->p, name->n, body); }

// ---- primitives ----

typedef struct {
    const char *name, *content, *deps[6];
} builtin;

static const builtin PRIMITIVE[] = {
    {"boolean", "(\"true\" | \"false\")", {0}},
    {"decimal-part", "[0-9]{1,16}", {0}},
    {"integral-part", "[0] | [1-9] [0-9]{0,15}", {0}},
    {"number", "(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?",
     {"integral-part", "decimal-part"}},
    {"integer", "(\"-\"? integral-part)", {"integral-part"}},
    {"value", "object | array | string | number | boolean | null",
     {"object", "array", "string", "number", "boolean", "null"}},
    {"object", "\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"",
     {"string", "value"}},
    {"array", "\"[\" space ( value (\",\" space value)* )? space \"]\"", {"value"}},
    {"uuid",
     "\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" "
     "[0-9a-fA-F]{12} \"\\\"\"",
     {0}},
    {"char", "[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {0}},
    {"string", "\"\\\"\" char* \"\\\"\"", {"char"}},
    {"null", "\"null\"", {0}},
};

static const builtin FORMAT[] = {
    {"date", "[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {0}},
    {"time",
     "([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | "
     "\"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )",
     {0}},
    {"date-time", "date \"T\" time", {"date", "time"}},
    {"date-string", "\"\\\"\" date \"\\\"\"", {"date"}},
    {"time-string", "\"\\\"\" time \"\\\"\"", {"time"}},
    {"date-time-string", "\"\\\"\" date-time \"\\\"\"", {"date-time"}},
};

static const char SPACE_RULE[] = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

#define COUNT(a) (sizeof(a) / sizeof *(a))

static const builtin *builtin_named(const char *s, size_t n) {
    for (size_t i = 0; i < COUNT(PRIMITIVE); i++)
        if (strlen(PRIMITIVE[i].name) == n && !memcmp(PRIMITIVE[i].name, s, n)) return &PRIMITIVE[i];
    for (size_t i = 0; i < COUNT(FORMAT); i++)
        if (strlen(FORMAT[i].name) == n && !memcmp(FORMAT[i].name, s, n)) return &FORMAT[i];
    return NULL;
}

static int is_root(const str *s) { return s->n == 4 && !memcmp(s->p, "root", 4); }

// is_reserved_name
static int reserved(const str *s) { return is_root(s) || builtin_named(s->p ? s->p : "", s->n); }

// _add_primitive
static str add_primitive(conv *c, const char *name, const builtin *b) {
    str body = text(c, b->content);
    str r = add_rule(c, name, strlen(name), &body);
    sfree(&body);
    for (size_t k = 0; k < COUNT(b->deps) && b->deps[k] && !c->fatal; k++) {
        if (find(c, b->deps[k], strlen(b->deps[k])) != SIZE_MAX) continue;
        str t = add_primitive(c, b->deps[k], builtin_named(b->deps[k], strlen(b->deps[k])));
        sfree(&t);
    }
    return r;
}
static str primitive(conv *c, const char *name) { return add_primitive(c, name, builtin_named(name, strlen(name))); }

// _visit_primitive
static str visit_primitive(conv *c, const str *rule_name_, const char *type) {
    return add_primitive(c, is_root(rule_name_) ? "root" : type, builtin_named(type, strlen(type)));
}

// ---- repetitions and integer ranges ----

// build_repetition
static str repetition(conv *c, const str *item, int min, int max, const char *sep) {
    str out = {0};
    if (min > max) max = min;
    const int has_max = max != INT_MAX;
    if (max == 0) return out;
    if (min == 0 && max == 1) {
        putstr(c, &out, item);
        putch(c, &out, '?');
        return out;
    }
    if (!*sep) {
        putstr(c, &out, item);
        if (min == 1 && !has_max) {
            putch(c, &out, '+');
        } else if (min == 0 && !has_max) {
            putch(c, &out, '*');
        } else {
            putch(c, &out, '{');
            putint(c, &out, min);
            putch(c, &out, ',');
            if (has_max) putint(c, &out, max);
            putch(c, &out, '}');
        }
        return out;
    }
    str inner = {0};
    putch(c, &inner, '(');
    putz(c, &inner, sep);
    putch(c, &inner, ' ');
    putstr(c, &inner, item);
    putch(c, &inner, ')');
    str rest = repetition(c, &inner, min == 0 ? 0 : min - 1, has_max ? max - 1 : max, "");
    if (min == 0) putch(c, &out, '(');
    putstr(c, &out, item);
    putch(c, &out, ' ');
    putstr(c, &out, &rest);
    if (min == 0) putz(c, &out, ")?");
    sfree(&inner);
    sfree(&rest);
    return out;
}

static void digit_range(conv *c, str *o, char from, char to) {
    putch(c, o, '[');
    putch(c, o, from);
    if (from != to) {
        putch(c, o, '-');
        putch(c, o, to);
    }
    putch(c, o, ']');
}

static void more_digits(conv *c, str *o, int min, int max) {
    putz(c, o, "[0-9]");
    if (min == max && min == 1) return;
    putch(c, o, '{');
    putint(c, o, min);
    if (max != min) {
        putch(c, o, ',');
        if (max != INT_MAX) putint(c, o, max);
    }
    putch(c, o, '}');
}

// uniform_range of build_min_max_int: from and to are decimal texts of at most 19 digits
static void uniform_range(conv *c, str *o, const char *from, size_t fn, const char *to, size_t tn) {
    if (c->fatal) return;
    size_t i = 0;
    while (i < fn && i < tn && from[i] == to[i]) i++;
    if (i > 0) {
        putch(c, o, '"');
        put(c, o, from, i);
        putch(c, o, '"');
    }
    if (i >= fn || i >= tn) return;
    if (i > 0) putch(c, o, ' ');
    const size_t sub_len = fn - i - 1;
    if (!sub_len) {
        putch(c, o, '[');
        putch(c, o, from[i]);
        putch(c, o, '-');
        putch(c, o, to[i]);
        putch(c, o, ']');
        return;
    }
    char zeros[24], nines[24];
    if (sub_len >= sizeof zeros) return fatal(c, "an integer bound longer than 20 digits");
    memset(zeros, '0', sub_len);
    memset(nines, '9', sub_len);
    const char *from_sub = from + i + 1, *to_sub = to + i + 1;
    const size_t to_sub_len = tn - i - 1;
    int to_reached = 0;
    putch(c, o, '(');
    if (!memcmp(from_sub, zeros, sub_len)) {
        digit_range(c, o, from[i], (char)(to[i] - 1));
        putch(c, o, ' ');
        more_digits(c, o, (int)sub_len, (int)sub_len);
    } else {
        putch(c, o, '[');
        putch(c, o, from[i]);
        putz(c, o, "] (");
        uniform_range(c, o, from_sub, sub_len, nines, sub_len);
        putch(c, o, ')');
        if (from[i] < to[i] - 1) {
            putz(c, o, " | ");
            if (to_sub_len == sub_len && !memcmp(to_sub, nines, sub_len)) {
                digit_range(c, o, (char)(from[i] + 1), to[i]);
                to_reached = 1;
            } else {
                digit_range(c, o, (char)(from[i] + 1), (char)(to[i] - 1));
            }
            putch(c, o, ' ');
            more_digits(c, o, (int)sub_len, (int)sub_len);
        }
    }
    if (!to_reached) {
        putz(c, o, " | ");
        digit_range(c, o, to[i], to[i]);
        putch(c, o, ' ');
        uniform_range(c, o, zeros, sub_len, to_sub, to_sub_len);
    }
    putch(c, o, ')');
}

// Upstream negates with -x, which wraps at INT64_MIN on this compiler; the wrap is kept explicit.
static int64_t neg(int64_t v) { return (int64_t)(0 - (uint64_t)v); }

// build_min_max_int
static void min_max_int(conv *c, str *o, int64_t min, int64_t max, int decimals_left, int top_level) {
    if (c->fatal) return;
    const int has_min = min != INT64_MIN, has_max = max != INT64_MAX;
    char min_s[24], max_s[24], nines[24];
    if (has_min && has_max) {
        if (min < 0 && max < 0) {
            putz(c, o, "\"-\" (");
            min_max_int(c, o, neg(max), neg(min), decimals_left, 1);
            putch(c, o, ')');
            return;
        }
        if (min < 0) {
            putz(c, o, "\"-\" (");
            min_max_int(c, o, 0, neg(min), decimals_left, 1);
            putz(c, o, ") | ");
            min = 0;
        }
        int mn = snprintf(min_s, sizeof min_s, "%lld", (long long)min);
        const int mx = snprintf(max_s, sizeof max_s, "%lld", (long long)max);
        for (int digits = mn; digits < mx; digits++) {
            memset(nines, '9', (size_t)digits);
            uniform_range(c, o, min_s, (size_t)mn, nines, (size_t)digits);
            min_s[0] = '1';
            memset(min_s + 1, '0', (size_t)digits);
            mn = digits + 1;
            putz(c, o, " | ");
        }
        uniform_range(c, o, min_s, (size_t)mn, max_s, (size_t)mx);
        return;
    }
    const int less = decimals_left - 1 > 1 ? decimals_left - 1 : 1;
    if (has_min) {
        if (min < 0) {
            putz(c, o, "\"-\" (");
            min_max_int(c, o, INT64_MIN, neg(min), decimals_left, 0);
            putz(c, o, ") | [0] | [1-9] ");
            more_digits(c, o, 0, decimals_left - 1);
        } else if (min == 0) {
            if (top_level) {
                putz(c, o, "[0] | [1-9] ");
                more_digits(c, o, 0, less);
            } else {
                more_digits(c, o, 1, decimals_left);
            }
        } else if (min <= 9) {
            const char ch = (char)('0' + min), start = top_level ? '1' : '0';
            if (ch > start) {
                digit_range(c, o, start, (char)(ch - 1));
                putch(c, o, ' ');
                more_digits(c, o, 1, less);
                putz(c, o, " | ");
            }
            digit_range(c, o, ch, '9');
            putch(c, o, ' ');
            more_digits(c, o, 0, less);
        } else {
            const int len = snprintf(min_s, sizeof min_s, "%lld", (long long)min);
            const char ch = min_s[0];
            if (ch > '1') {
                digit_range(c, o, top_level ? '1' : '0', (char)(ch - 1));
                putch(c, o, ' ');
                more_digits(c, o, len, less);
                putz(c, o, " | ");
            }
            digit_range(c, o, ch, ch);
            putz(c, o, " (");
            min_max_int(c, o, strtoll(min_s + 1, NULL, 10), INT64_MAX, less, 0);
            putch(c, o, ')');
            if (ch < '9') {
                putz(c, o, " | ");
                digit_range(c, o, (char)(ch + 1), '9');
                putch(c, o, ' ');
                more_digits(c, o, len - 1, less);
            }
        }
        return;
    }
    if (has_max) {
        if (max >= 0) {
            if (top_level) {
                putz(c, o, "\"-\" [1-9] ");
                more_digits(c, o, 0, less);
                putz(c, o, " | ");
            }
            min_max_int(c, o, 0, max, decimals_left, 1);
        } else {
            putz(c, o, "\"-\" (");
            min_max_int(c, o, neg(max), INT64_MAX, decimals_left, 0);
            putch(c, o, ')');
        }
        return;
    }
    fatal(c, "At least one of min_value or max_value must be set");
}

// ---- patterns ----

enum { PAT_OK, PAT_UNSUPPORTED, PAT_INVALID };

typedef struct {
    str s;
    int literal;
} item;

typedef struct {
    item *v;
    size_t n, cap;
} items;

typedef struct {
    conv *c;
    const char *p;  // the pattern between its anchors
    size_t i, n;
    int depth;  // paren_depth
    const str *name;
    str *sub_key, *sub_id;  // sub_rule_ids, in the order added
    size_t n_sub, cap_key, cap_id;
    int status;
    str why;
} pat;

static void pat_fail(pat *t, int status, const char *why, const char *more, size_t more_n) {
    t->status = status;
    putz(t->c, &t->why, why);
    put(t->c, &t->why, more, more_n);
}

static void push(pat *t, items *seq, str s, int literal) {
    if (grow(t->c, (void **)&seq->v, &seq->cap, seq->n + 1, sizeof *seq->v)) {
        sfree(&s);
        return;
    }
    seq->v[seq->n++] = (item){s, literal};
}

static str to_rule(pat *t, const item *it) {
    str s = {0};
    if (it->literal) putch(t->c, &s, '"');
    putstr(t->c, &s, &it->s);
    if (it->literal) putch(t->c, &s, '"');
    return s;
}

// join_seq: consecutive literals merged, the items joined by spaces
static str join_seq(pat *t, const items *seq) {
    conv *c = t->c;
    str out = {0}, lit = {0};
    int any = 0;
    for (size_t k = 0; k <= seq->n; k++) {
        if (k < seq->n && seq->v[k].literal) {
            putstr(c, &lit, &seq->v[k].s);
            continue;
        }
        if (lit.n) {
            if (any) putch(c, &out, ' ');
            putch(c, &out, '"');
            putstr(c, &out, &lit);
            putch(c, &out, '"');
            lit.n = 0;
            any = 1;
        }
        if (k < seq->n) {
            if (any) putch(c, &out, ' ');
            putstr(c, &out, &seq->v[k].s);
            any = 1;
        }
    }
    sfree(&lit);
    return out;
}

// gbnf_escape_length: the length of a GBNF escape at pos, 0 when none
static size_t escape_length(const char *p, size_t n, size_t pos) {
    if (pos + 1 >= n || p[pos] != '\\') return 0;
    size_t n_hex = 0;
    switch (p[pos + 1]) {
    case 'x': n_hex = 2; break;
    case 'u': n_hex = 4; break;
    case 'U': n_hex = 8; break;
    case 't': case 'r': case 'n': case '\\': case '"': case '[': case ']': case '-': return 2;
    default: return 0;
    }
    if (pos + 2 + n_hex > n) return 0;
    for (size_t i = pos + 2; i < pos + 2 + n_hex; i++) {
        const char h = p[i];
        if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return 0;
    }
    return 2 + n_hex;
}

static int non_literal(char ch) { return ch && strchr("|.()[]{}*+?^$", ch); }

// std::stoi: the text to its first NUL, leading blanks and a sign allowed, digits after them
// required, trailing bytes ignored; -1 where it throws (no digits, outside int)
static int stoi_(conv *c, const char *s, size_t n, int *out) {
    const char *nul = memchr(s, 0, n);
    const size_t k = nul ? (size_t)(nul - s) : n;
    char *buf = malloc(k + 1);
    if (!buf) return fatal(c, "out of memory"), -1;
    memcpy(buf, s, k);
    buf[k] = 0;
    char *end;
    errno = 0;
    const long v = strtol(buf, &end, 10);
    const int bad = end == buf || errno == ERANGE || v < INT_MIN || v > INT_MAX;
    free(buf);
    if (bad) return -1;
    *out = (int)v;
    return 0;
}

// Upstream's dotall is false in every grammar it builds (common_grammar_options).
static str get_dot(pat *t) {
    str body = text(t->c, "[^\\x0A\\x0D]");
    str r = add_rule(t->c, "dot", 3, &body);
    sfree(&body);
    return r;
}

// The {m,n} after the last item, at '{'
static void curly(pat *t, items *seq) {
    conv *c = t->c;
    const size_t open = t->i++;
    while (t->i < t->n && t->p[t->i] != '}') t->i++;
    if (t->i >= t->n) return pat_fail(t, PAT_UNSUPPORTED, "unterminated curly brackets", NULL, 0);
    const char *body = t->p + open + 1;
    const size_t bn = t->i - open - 1;
    t->i++;
    const char *comma = memchr(body, ',', bn);
    if (comma && memchr(comma + 1, ',', bn - (size_t)(comma + 1 - body)))
        return pat_fail(t, PAT_UNSUPPORTED, "wrong number of values in curly brackets", NULL, 0);
    int min = 0, max = INT_MAX, bad = 0;
    if (!comma) {
        bad = stoi_(c, body, bn, &min);
        max = min;
    } else {
        const size_t k = (size_t)(comma - body);
        if (k) bad = stoi_(c, body, k, &min);
        if (!bad && bn - k - 1) bad = stoi_(c, comma + 1, bn - k - 1, &max);
    }
    if (c->fatal) return;
    if (bad) return pat_fail(t, PAT_UNSUPPORTED, "invalid number in curly brackets", NULL, 0);
    if (!seq->n) return pat_fail(t, PAT_INVALID, "nothing to repeat", NULL, 0);
    item *last = &seq->v[seq->n - 1];
    str rep = {0};
    if (!last->literal) {
        size_t k = 0;
        while (k < t->n_sub && !(t->sub_key[k].n == last->s.n && !memcmp(t->sub_key[k].p, last->s.p, last->s.n))) k++;
        if (k == t->n_sub) {
            if (grow(c, (void **)&t->sub_key, &t->cap_key, t->n_sub + 1, sizeof *t->sub_key) ||
                grow(c, (void **)&t->sub_id, &t->cap_id, t->n_sub + 1, sizeof *t->sub_id))
                return;
            t->sub_key[k] = (str){0};
            putstr(c, &t->sub_key[k], &last->s);
            t->n_sub++;
            str id_name = {0};
            putstr(c, &id_name, t->name);
            putch(c, &id_name, '-');
            putint(c, &id_name, (long long)t->n_sub);
            t->sub_id[k] = add_rule_s(c, &id_name, &last->s);
            sfree(&id_name);
        }
        putstr(c, &rep, &t->sub_id[k]);
    } else {
        rep = to_rule(t, last);
    }
    str r = repetition(c, &rep, min, max, "");
    sfree(&rep);
    sfree(&last->s);
    *last = (item){r, 0};
}

// A run of literal characters, at a byte that starts none of the other items
static void literal_run(pat *t, items *seq) {
    conv *c = t->c;
    const char first = t->p[t->i];
    str lit = {0};
    while (t->i < t->n && !c->fatal) {
        const char ch = t->p[t->i];
        if (ch == '\\') {
            if (t->i == t->n - 1) {
                sfree(&lit);
                return pat_fail(t, PAT_INVALID, "trailing backslash", NULL, 0);
            }
            const char next = t->p[t->i + 1];
            if (non_literal(next)) {  // ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS, the same set
                putch(c, &lit, next);
                t->i += 2;
            } else {
                const size_t len = escape_length(t->p, t->n, t->i);
                if (!len) {
                    sfree(&lit);
                    return pat_fail(t, PAT_UNSUPPORTED, "unsupported escape: ", t->p + t->i, 2);
                }
                put(c, &lit, t->p + t->i, len);
                t->i += len;
            }
        } else if (ch == '"') {
            putz(c, &lit, "\\\"");
            t->i++;
        } else if (!non_literal(ch) &&
                   (t->i == t->n - 1 || !lit.n || t->p[t->i + 1] == '.' || !non_literal(t->p[t->i + 1]))) {
            putch(c, &lit, ch);
            t->i++;
        } else {
            break;
        }
    }
    if (!lit.n) {
        sfree(&lit);
        return pat_fail(t, PAT_UNSUPPORTED, "unsupported character: ", &first, 1);
    }
    push(t, seq, lit, 1);
}

// transform of _pattern_to_rule: the items up to the ')' that closes the group, or the end
static str transform(pat *t) {
    conv *c = t->c;
    items seq = {0};
    str out = {0};
    int closed = 0;
    while (t->i < t->n && !t->status && !c->fatal) {
        const char ch = t->p[t->i];
        if (ch == '.') {
            push(t, &seq, get_dot(t), 0);
            t->i++;
        } else if (ch == '(') {
            t->i++;
            if (t->i < t->n && t->p[t->i] == '?') {
                if (t->i + 1 < t->n && t->p[t->i + 1] == ':') {
                    t->i += 2;
                } else {
                    pat_fail(t, PAT_UNSUPPORTED, "unsupported group syntax", NULL, 0);
                    break;
                }
            }
            if (++t->depth > LIMIT) {
                pat_fail(t, PAT_UNSUPPORTED, "pattern nesting too deep", NULL, 0);
                break;
            }
            str inner = transform(t);
            str g = {0};
            putch(c, &g, '(');
            putstr(c, &g, &inner);
            putch(c, &g, ')');
            sfree(&inner);
            push(t, &seq, g, 0);
        } else if (ch == ')') {
            t->i++;
            if (!t->depth) {
                pat_fail(t, PAT_INVALID, "unbalanced parentheses", NULL, 0);
                break;
            }
            t->depth--;
            closed = 1;
            break;
        } else if (ch == '^' || ch == '$') {
            pat_fail(t, PAT_UNSUPPORTED, "anchor inside the pattern", NULL, 0);
        } else if (ch == '[') {
            str sq = text(c, "[");
            t->i++;
            while (t->i < t->n && t->p[t->i] != ']' && !c->fatal) {
                if (t->p[t->i] == '\\') {
                    const size_t len = escape_length(t->p, t->n, t->i);
                    if (!len) {
                        pat_fail(t, PAT_UNSUPPORTED, "unsupported escape in character class: ", t->p + t->i,
                                 t->i + 1 < t->n ? 2 : 1);
                        break;
                    }
                    put(c, &sq, t->p + t->i, len);
                    t->i += len;
                } else {
                    putch(c, &sq, t->p[t->i++]);
                }
            }
            if (!t->status && t->i >= t->n) pat_fail(t, PAT_INVALID, "unterminated character class", NULL, 0);
            if (t->status) {
                sfree(&sq);
                break;
            }
            putch(c, &sq, ']');
            t->i++;
            push(t, &seq, sq, 0);
        } else if (ch == '|') {
            push(t, &seq, text(c, "|"), 0);
            t->i++;
        } else if (ch == '*' || ch == '+' || ch == '?') {
            if (!seq.n) {
                pat_fail(t, PAT_INVALID, "nothing to repeat", NULL, 0);
                break;
            }
            item *last = &seq.v[seq.n - 1];
            str r = to_rule(t, last);
            putch(c, &r, ch);
            sfree(&last->s);
            *last = (item){r, 0};
            t->i++;
        } else if (ch == '{') {
            curly(t, &seq);
        } else {
            literal_run(t, &seq);
        }
    }
    (void)closed;
    if (!t->status && !c->fatal) out = join_seq(t, &seq);
    for (size_t k = 0; k < seq.n; k++) sfree(&seq.v[k].s);
    free(seq.v);
    return out;
}

// _pattern_to_rule
static str pattern_rule(conv *c, const char *p, size_t n, const str *name, int *status, str *why) {
    str out = {0};
    if (n < 2 || p[0] != '^' || p[n - 1] != '$') {
        *status = PAT_UNSUPPORTED;
        putz(c, why, "not anchored with '^' and '$'");
        return out;
    }
    pat t = {.c = c, .p = p + 1, .n = n - 2, .name = name};
    str r = transform(&t);
    if (!t.status && t.depth) pat_fail(&t, PAT_INVALID, "unbalanced parentheses", NULL, 0);
    if (!t.status && !c->fatal) {
        str body = text(c, "\"\\\"\" (");
        putstr(c, &body, &r);
        putz(c, &body, ") \"\\\"\"");
        out = add_rule_s(c, name, &body);
        sfree(&body);
    }
    sfree(&r);
    for (size_t k = 0; k < t.n_sub; k++) {
        sfree(&t.sub_key[k]);
        sfree(&t.sub_id[k]);
    }
    free(t.sub_key);
    free(t.sub_id);
    *status = t.status;
    *why = t.why;
    return out;
}

// _visit_pattern: an unsupported pattern drops the rules it added and accepts any string
static str visit_pattern(conv *c, const char *p, size_t n, const str *name) {
    const size_t snapshot = c->n_rule;
    int status = PAT_OK;
    str why = {0};
    str r = pattern_rule(c, p, n, name, &status, &why);
    if (c->fatal || status == PAT_OK) {
        sfree(&why);
        return r;
    }
    sfree(&r);
    while (c->n_rule > snapshot) pop(c);
    str msg = {0};
    if (status == PAT_UNSUPPORTED) {
        putz(c, &msg, "pattern ");
        put(c, &msg, p, n);
        putz(c, &msg, " is not supported (");
        putstr(c, &msg, &why);
        putz(c, &msg, "), accepting any string");
        note(c, &c->warnings, "; ", &msg);
        str s = primitive(c, "string");
        r = add_rule_s(c, name, &s);
        sfree(&s);
    } else {
        putz(c, &msg, "Invalid pattern ");
        put(c, &msg, p, n);
        putz(c, &msg, ": ");
        putstr(c, &msg, &why);
        note(c, &c->errors, "\n", &msg);
    }
    sfree(&why);
    return r;
}

// ---- objects ----

typedef struct {
    const char *name;
    size_t len;
    const magma_schema *schema;
    int required;
} oprop;

typedef struct {
    const char *name;
    size_t len;
    str kv;
} entry;

typedef struct {
    uint32_t cpt, child;
} edge;

typedef struct {
    edge *e;
    size_t n, cap;
    int32_t pattern;
} tnode;

typedef struct {
    tnode *v;
    size_t n, cap;
} trie;

static uint32_t trie_node(conv *c, trie *tr) {
    if (grow(c, (void **)&tr->v, &tr->cap, tr->n + 1, sizeof *tr->v)) return 0;
    tr->v[tr->n] = (tnode){.pattern = -1};
    return (uint32_t)tr->n++;
}

// common_trie::insert over a name's code points, children kept in code point order as its std::map
static void trie_insert(conv *c, trie *tr, int32_t *n_patterns, const char *s, size_t n) {
    uint32_t cur = 0;
    for (size_t off = 0; off < n && !c->fatal;) {
        const uint32_t cpt = magma_utf8_next((const uint8_t *)s, n, &off);  // valid UTF-8: JSON keys
        tnode *nd = &tr->v[cur];
        size_t lo = 0, hi = nd->n;
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            if (nd->e[mid].cpt < cpt) lo = mid + 1;
            else hi = mid;
        }
        if (spend(c, 1 + nd->n - lo)) return;
        if (lo < nd->n && nd->e[lo].cpt == cpt) {
            cur = nd->e[lo].child;
            continue;
        }
        const uint32_t child = trie_node(c, tr);
        if (c->fatal) return;
        nd = &tr->v[cur];
        if (grow(c, (void **)&nd->e, &nd->cap, nd->n + 1, sizeof *nd->e)) return;
        memmove(&nd->e[lo + 1], &nd->e[lo], (nd->n - lo) * sizeof *nd->e);
        nd->e[lo] = (edge){cpt, child};
        nd->n++;
        cur = child;
    }
    if (!c->fatal && tr->v[cur].pattern < 0) tr->v[cur].pattern = (*n_patterns)++;
}

static void trie_out(conv *c, const trie *tr, uint32_t idx, int depth, const str *char_rule, str *out) {
    if (c->fatal) return;
    if (depth >= LIMIT) return fatal(c, "JSON schema property name is longer than %d chars", LIMIT);
    const tnode *nd = &tr->v[idx];
    str rejects = {0};
    for (size_t k = 0; k < nd->n && !c->fatal; k++) {
        uint8_t u[4];
        const size_t un = (size_t)magma_utf8_put(nd->e[k].cpt, u);
        put(c, &rejects, u, un);
        if (k) putz(c, out, " | ");
        putch(c, out, '[');
        put(c, out, u, un);
        putch(c, out, ']');
        if (tr->v[nd->e[k].child].n) {
            putz(c, out, " (");
            trie_out(c, tr, nd->e[k].child, depth + 1, char_rule, out);
            putch(c, out, ')');
        } else {
            putch(c, out, ' ');
            putstr(c, out, char_rule);
            putch(c, out, '+');
        }
    }
    if (nd->n) {
        putz(c, out, " | [^\"");
        putstr(c, out, &rejects);
        putz(c, out, "] ");
        putstr(c, out, char_rule);
        putch(c, out, '*');
    }
    sfree(&rejects);
}

// _not_strings: a JSON string that is none of the names
static str not_strings(conv *c, const oprop *props, size_t n) {
    str char_rule = primitive(c, "char");
    trie tr = {0};
    int32_t n_patterns = 0;
    trie_node(c, &tr);
    for (size_t i = 0; i < n && !c->fatal; i++) trie_insert(c, &tr, &n_patterns, props[i].name, props[i].len);
    str out = text(c, "[\"] ( ");
    if (!c->fatal) trie_out(c, &tr, 0, 0, &char_rule, &out);
    putz(c, &out, " )");
    if (!c->fatal && tr.v[0].pattern < 0) putch(c, &out, '?');
    putz(c, &out, " [\"]");
    for (size_t i = 0; i < tr.n; i++) free(tr.v[i].e);
    free(tr.v);
    sfree(&char_rule);
    return out;
}

static str visit(conv *c, const str *name, const magma_schema *s);

static int same_name(const entry *a, const entry *b) { return a->len == b->len && !memcmp(a->name, b->name, a->len); }

static int is_star(const entry *e) { return e->len == 1 && e->name[0] == '*'; }

// The ref of the optional key j inside get_recursive_refs, comma first when it is not the first one
static void put_key_ref(conv *c, str *out, const entry *k, const str *kv, int first) {
    if (first) putstr(c, out, kv);
    if (first && !is_star(k)) return;
    if (first) putch(c, out, ' ');
    putz(c, out, "( \",\" space ");
    putstr(c, out, kv);
    putz(c, out, " )");
    putch(c, out, is_star(k) ? '*' : '?');
}

// The rules of get_recursive_refs in _build_object_rule: rest[j], after the optional key j, holds the
// keys from j + 1 on. Upstream walks every suffix of the keys again and finds the rules of the first
// walk each time, the same name for the same body in an insert-only map: they are added once here,
// innermost first, as that first walk adds them.
static void rest_rules(conv *c, const str *name, const entry *e, const size_t *last, const size_t *opt, size_t n_opt,
                       str *rest) {
    for (size_t j = n_opt; j-- > 1 && !c->fatal;) {
        str body = {0};
        put_key_ref(c, &body, &e[opt[j]], &e[last[opt[j]]].kv, 0);
        if (j + 1 < n_opt) {
            putch(c, &body, ' ');
            putstr(c, &body, &rest[j]);
        }
        const entry *k = &e[opt[j - 1]];
        str rn = sub(c, name, k->name, k->len);
        putz(c, &rn, "-rest");
        rest[j - 1] = add_rule_s(c, &rn, &body);
        sfree(&rn);
        sfree(&body);
    }
}

// Name order, then entry order: the runs of one name end at the entry upstream's map keeps
static int entry_cmp(const void *a, const void *b) {
    const entry *x = *(const entry *const *)a, *y = *(const entry *const *)b;
    const int d = memcmp(x->name, y->name, x->len < y->len ? x->len : y->len);
    if (d) return d;
    if (x->len != y->len) return x->len < y->len ? -1 : 1;
    return x < y ? -1 : x > y;
}

// _build_object_rule
static str object_rule(conv *c, const oprop *props, size_t n, const str *name, const magma_schema *additional) {
    str rule = {0};
    entry *e = calloc(n + 1, sizeof *e);
    size_t *last = calloc(n + 1, sizeof *last), *req = calloc(n + 1, sizeof *req), *opt = calloc(n + 1, sizeof *opt);
    const entry **by = calloc(n + 1, sizeof *by);
    str *rest = calloc(n + 1, sizeof *rest);
    size_t n_req = 0, n_opt = 0, n_e = 0;
    if (!e || !last || !req || !opt || !by || !rest) {
        fatal(c, "out of memory");
        goto done;
    }
    for (size_t i = 0; i < n && !c->fatal; i++) {
        str pn = sub(c, name, props[i].name, props[i].len);
        str r = visit(c, &pn, props[i].schema);
        str body = {0};
        put_key_literal(c, &body, props[i].name, props[i].len);
        putz(c, &body, " space \":\" space ");
        putstr(c, &body, &r);
        putz(c, &pn, "-kv");
        e[n_e] = (entry){props[i].name, props[i].len, add_rule_s(c, &pn, &body)};
        if (props[i].required) req[n_req++] = n_e;
        else opt[n_opt++] = n_e;
        n_e++;
        sfree(&pn);
        sfree(&r);
        sfree(&body);
    }
    if (additional && !c->fatal) {
        str sn = sub(c, name, "additional", 10);
        str value;
        if (additional->kind != MAGMA_SK_ANY) {
            str vn = {0};
            putstr(c, &vn, &sn);
            putz(c, &vn, "-value");
            value = visit(c, &vn, additional);
            sfree(&vn);
        } else {
            value = primitive(c, "value");
        }
        str key;
        if (!n) {
            key = primitive(c, "string");
        } else {
            str ks = not_strings(c, props, n);
            str kn = {0};
            putstr(c, &kn, &sn);
            putz(c, &kn, "-k");
            key = add_rule_s(c, &kn, &ks);
            sfree(&ks);
            sfree(&kn);
        }
        str body = {0};
        putstr(c, &body, &key);
        putz(c, &body, " \":\" space ");
        putstr(c, &body, &value);
        putz(c, &sn, "-kv");
        e[n_e] = (entry){"*", 1, add_rule_s(c, &sn, &body)};
        opt[n_opt++] = n_e++;
        sfree(&sn);
        sfree(&value);
        sfree(&key);
        sfree(&body);
    }
    if (c->fatal) goto done;
    // prop_kv_rule_names maps a name to its last kv rule, the additional one under "*"
    if (spend(c, n_e)) goto done;
    for (size_t i = 0; i < n_e; i++) by[i] = &e[i];
    qsort(by, n_e, sizeof *by, entry_cmp);
    for (size_t i = 0, j; i < n_e; i = j + 1) {
        for (j = i; j + 1 < n_e && same_name(by[i], by[j + 1]);) j++;
        for (size_t k = i; k <= j; k++) last[by[k] - e] = (size_t)(by[j] - e);
    }
    if (!n_req && !n_opt) {
        rule = text(c, "\"{\" space \"}\"");
        goto done;
    }
    putz(c, &rule, "\"{\" space ");
    for (size_t i = 0; i < n_req; i++) {
        if (i) putz(c, &rule, " \",\" space ");
        putstr(c, &rule, &e[last[req[i]]].kv);
    }
    if (n_opt) {
        putz(c, &rule, " (");
        if (n_req) putz(c, &rule, " \",\" space ( ");
        rest_rules(c, name, e, last, opt, n_opt, rest);
        for (size_t i = 0; i < n_opt && !c->fatal; i++) {
            if (i) putz(c, &rule, " | ");
            put_key_ref(c, &rule, &e[opt[i]], &e[last[opt[i]]].kv, 1);
            if (i + 1 < n_opt) {
                putch(c, &rule, ' ');
                putstr(c, &rule, &rest[i]);
            }
        }
        if (n_req) putz(c, &rule, " )");
        putz(c, &rule, " )?");
    }
    putz(c, &rule, " space \"}\"");
done:
    for (size_t i = 0; e && i < n_e; i++) sfree(&e[i].kv);
    for (size_t i = 0; rest && i < n_opt; i++) sfree(&rest[i]);
    free(rest);
    free(by);
    free(e);
    free(last);
    free(req);
    free(opt);
    return rule;
}

// ---- allOf ----

typedef struct {
    oprop *prop;
    size_t n_prop, cap_prop;
    span *req;  // the names of required components' properties
    size_t n_req, cap_req;
    str *enum_key;  // the enums' literals with their counts
    size_t *enum_count;
    size_t n_enum, cap_key, cap_count;
    const magma_schema **leaf;
    size_t n_leaf, cap_leaf;
} merge;

static void add_component(conv *c, merge *m, const magma_schema *comp, int required, int depth) {
    if (c->fatal || spend(c, 1)) return;
    if (depth >= LIMIT) return fatal(c, "JSON schema is nested more than %d levels deep", LIMIT);
    if (comp->kind == MAGMA_SK_REF) {
        if (comp->target) add_component(c, m, comp->target, required, depth + 1);
    } else if (comp->kind == MAGMA_SK_OBJECT) {
        for (uint32_t i = 0; i < comp->n_prop; i++) {
            const magma_schema_prop *q = &comp->prop[i];
            if (grow(c, (void **)&m->prop, &m->cap_prop, m->n_prop + 1, sizeof *m->prop)) return;
            m->prop[m->n_prop++] = (oprop){q->name, q->len, q->schema, 0};
            if (!required) continue;
            if (grow(c, (void **)&m->req, &m->cap_req, m->n_req + 1, sizeof *m->req)) return;
            m->req[m->n_req++] = (span){q->name, q->len};
        }
    } else if (comp->kind == MAGMA_SK_ENUM) {
        for (size_t i = 0; i < comp->value->arr.n && !c->fatal; i++) {
            str key = {0};
            put_constant(c, &key, comp->value->arr.v[i]);
            size_t k = 0;
            while (k < m->n_enum && !spend(c, 1) &&
                   !(m->enum_key[k].n == key.n && !memcmp(m->enum_key[k].p, key.p, key.n)))
                k++;
            if (c->fatal) {
                sfree(&key);
                return;
            }
            if (k == m->n_enum) {
                if (grow(c, (void **)&m->enum_key, &m->cap_key, m->n_enum + 1, sizeof *m->enum_key) ||
                    grow(c, (void **)&m->enum_count, &m->cap_count, m->n_enum + 1, sizeof *m->enum_count)) {
                    sfree(&key);
                    return;
                }
                m->enum_key[k] = key;
                m->enum_count[k] = 0;
                m->n_enum++;
            } else {
                sfree(&key);
            }
            m->enum_count[k]++;
        }
    } else if (required && comp->kind != MAGMA_SK_ANY) {
        if (grow(c, (void **)&m->leaf, &m->cap_leaf, m->n_leaf + 1, sizeof *m->leaf)) return;
        m->leaf[m->n_leaf++] = comp;
    }
}

// std::string's order
static int str_cmp(const str *a, const str *b) {
    const size_t n = a->n < b->n ? a->n : b->n;
    const int r = n ? memcmp(a->p, b->p, n) : 0;
    return r ? r : (a->n > b->n) - (a->n < b->n);
}
static int str_ptr_cmp(const void *a, const void *b) { return str_cmp(*(const str *const *)a, *(const str *const *)b); }

// _visit_all_of
static str visit_all_of(conv *c, const magma_schema *s, const str *name, const str *rule_name_) {
    merge m = {0};
    str out = {0};
    for (uint32_t i = 0; i < s->n_child && !c->fatal; i++) {
        const magma_schema *child = s->child[i];
        if (child->kind == MAGMA_SK_ANY_OF) {
            for (uint32_t k = 0; k < child->n_child; k++) add_component(c, &m, child->child[k], 0, 0);
        } else {
            add_component(c, &m, child, 1, 0);
        }
    }
    if (c->fatal) goto done;
    if (m.n_enum) {
        const str **sorted = malloc(m.n_enum * sizeof *sorted);
        if (!sorted) {
            fatal(c, "out of memory");
            goto done;
        }
        // a value counted once per allOf entry is in every one of them, as upstream counts it
        size_t n = 0;
        for (size_t k = 0; k < m.n_enum; k++)
            if (m.enum_count[k] == s->n_child) sorted[n++] = &m.enum_key[k];
        if (n) {
            qsort(sorted, n, sizeof *sorted, str_ptr_cmp);
            str body = text(c, "(");
            for (size_t k = 0; k < n; k++) {
                if (k) putz(c, &body, " | ");
                putstr(c, &body, sorted[k]);
            }
            putch(c, &body, ')');
            out = add_rule_s(c, rule_name_, &body);
            sfree(&body);
            free(sorted);
            goto done;
        }
        free(sorted);
    }
    if (!m.n_prop && m.n_leaf) {
        if (m.n_leaf == 1) {
            out = visit(c, name, m.leaf[0]);
            goto done;
        }
        int all_numeric = 1, any_integer = 0;
        int64_t lo = INT64_MIN, hi = INT64_MAX;
        for (size_t k = 0; k < m.n_leaf; k++) {
            const magma_schema *leaf = m.leaf[k];
            if (leaf->kind == MAGMA_SK_INTEGER) {
                any_integer = 1;
                if (leaf->min > lo) lo = leaf->min;
                if (leaf->max < hi) hi = leaf->max;
            } else if (leaf->kind != MAGMA_SK_NUMBER) {
                all_numeric = 0;
            }
        }
        if (all_numeric) {
            if (lo > hi) {
                fatal(c, "allOf has an empty numeric range");
                goto done;
            }
            if (any_integer) {
                const magma_schema merged = {.kind = MAGMA_SK_INTEGER, .min = lo, .max = hi};
                out = visit(c, name, &merged);
            } else {
                out = visit(c, name, m.leaf[0]);
            }
            goto done;
        }
    }
    for (size_t i = 0; i < m.n_prop; i++)
        for (size_t k = 0; k < m.n_req && !m.prop[i].required && !spend(c, 1); k++)
            m.prop[i].required = m.req[k].n == m.prop[i].len && !memcmp(m.req[k].s, m.prop[i].name, m.prop[i].len);
    if (!c->fatal) {
        str body = object_rule(c, m.prop, m.n_prop, name, NULL);
        out = add_rule_s(c, rule_name_, &body);
        sfree(&body);
    }
done:
    for (size_t k = 0; k < m.n_enum; k++) sfree(&m.enum_key[k]);
    free(m.enum_key);
    free(m.enum_count);
    free(m.prop);
    free(m.req);
    free(m.leaf);
    return out;
}

// ---- visit ----

// _resolve_ref
static str resolve_ref(conv *c, const magma_schema *s) {
    const char *hash = memchr(s->ref, '#', s->ref_len);
    const char *frag = hash ? hash + 1 : s->ref;
    const size_t frag_len = s->ref_len - (size_t)(frag - s->ref);
    str esc = rule_name(c, frag, frag_len);
    str ref_name = text(c, "ref");
    putstr(c, &ref_name, &esc);
    sfree(&esc);
    if (find(c, ref_name.p, ref_name.n) != SIZE_MAX || c->fatal) return ref_name;
    for (size_t i = 0; i < c->n_resolving; i++)
        if (c->resolving[i].n == s->ref_len && !memcmp(c->resolving[i].s, s->ref, s->ref_len)) return ref_name;
    if (!s->target) {
        str msg = text(c, "Unresolved $ref ");
        put(c, &msg, s->ref, s->ref_len);
        note(c, &c->errors, "\n", &msg);
        sfree(&ref_name);
        return ref_name;
    }
    if (grow(c, (void **)&c->resolving, &c->cap_resolving, c->n_resolving + 1, sizeof *c->resolving)) return ref_name;
    c->resolving[c->n_resolving++] = (span){s->ref, s->ref_len};
    str r = visit(c, &ref_name, s->target);
    c->n_resolving--;
    sfree(&ref_name);
    return r;
}

static str visit_kind(conv *c, const str *name, const str *rn, const magma_schema *s) {
    str body = {0}, out = {0};
    switch (s->kind) {
    case MAGMA_SK_REF: {
        str r = resolve_ref(c, s);
        out = add_rule_s(c, rn, &r);
        sfree(&r);
        return out;
    }
    case MAGMA_SK_ANY_OF:
        // _generate_union_rule
        for (uint32_t i = 0; i < s->n_child && !c->fatal; i++) {
            str an = {0};
            putstr(c, &an, name);
            putz(c, &an, name->n ? "-" : "alternative-");
            putint(c, &an, i);
            str r = visit(c, &an, s->child[i]);
            if (i) putz(c, &body, " | ");
            putstr(c, &body, &r);
            sfree(&an);
            sfree(&r);
        }
        break;
    case MAGMA_SK_ALL_OF: return visit_all_of(c, s, name, rn);
    case MAGMA_SK_CONST: put_constant(c, &body, s->value); break;
    case MAGMA_SK_ENUM:
        putch(c, &body, '(');
        for (size_t i = 0; i < s->value->arr.n; i++) {
            if (i) putz(c, &body, " | ");
            put_constant(c, &body, s->value->arr.v[i]);
        }
        putch(c, &body, ')');
        break;
    case MAGMA_SK_OBJECT: {
        if (!s->n_prop && s->additional && s->additional->kind == MAGMA_SK_ANY) {
            body = primitive(c, "object");
            break;
        }
        oprop *props = calloc(s->n_prop ? s->n_prop : 1, sizeof *props);
        if (!props) {
            fatal(c, "out of memory");
            return out;
        }
        for (uint32_t i = 0; i < s->n_prop; i++)
            props[i] = (oprop){s->prop[i].name, s->prop[i].len, s->prop[i].schema, s->prop[i].required};
        body = object_rule(c, props, s->n_prop, name, s->additional);
        free(props);
        break;
    }
    case MAGMA_SK_TUPLE:
        putz(c, &body, "\"[\" space ");
        for (uint32_t i = 0; i < s->n_child && !c->fatal; i++) {
            if (i) putz(c, &body, " \",\" space ");
            str tn = sub(c, name, "tuple-", 6);
            putint(c, &tn, i);
            str r = visit(c, &tn, s->child[i]);
            putstr(c, &body, &r);
            sfree(&tn);
            sfree(&r);
        }
        putz(c, &body, " space \"]\"");
        break;
    case MAGMA_SK_ARRAY: {
        if (s->items->kind == MAGMA_SK_ANY && s->min_items == 0 && s->max_items < 0)
            return visit_primitive(c, rn, "array");
        str in = sub(c, name, "item", 4);
        str item_rule = visit(c, &in, s->items);
        str rep = repetition(c, &item_rule, s->min_items, s->max_items < 0 ? INT_MAX : s->max_items, "\",\" space");
        putz(c, &body, "\"[\" space ");
        putstr(c, &body, &rep);
        putz(c, &body, " space \"]\"");
        sfree(&in);
        sfree(&item_rule);
        sfree(&rep);
        break;
    }
    case MAGMA_SK_STRING:
        if (s->pattern && s->pattern_len) return visit_pattern(c, s->pattern, s->pattern_len, rn);
        if (s->format == MAGMA_SF_UUID) return visit_primitive(c, rn, "uuid");
        if (s->format != MAGMA_SF_NONE) {
            body = primitive(c, s->format == MAGMA_SF_DATE   ? "date-string"
                                : s->format == MAGMA_SF_TIME ? "time-string"
                                                             : "date-time-string");
            break;
        }
        if (s->min_len > 0 || s->max_len >= 0) {
            str char_rule = primitive(c, "char");
            str rep = repetition(c, &char_rule, s->min_len, s->max_len < 0 ? INT_MAX : s->max_len, "");
            putz(c, &body, "\"\\\"\" ");
            putstr(c, &body, &rep);
            putz(c, &body, " \"\\\"\"");
            sfree(&char_rule);
            sfree(&rep);
            break;
        }
        return visit_primitive(c, rn, "string");
    case MAGMA_SK_INTEGER:
        if (s->min == INT64_MIN && s->max == INT64_MAX) return visit_primitive(c, rn, "integer");
        putch(c, &body, '(');
        min_max_int(c, &body, s->min, s->max, 16, 1);
        putch(c, &body, ')');
        break;
    case MAGMA_SK_NUMBER: return visit_primitive(c, rn, "number");
    case MAGMA_SK_BOOLEAN: return visit_primitive(c, rn, "boolean");
    case MAGMA_SK_NULL: return visit_primitive(c, rn, "null");
    case MAGMA_SK_ANY: body = primitive(c, "value"); break;
    default: fatal(c, "unknown schema node kind %d", (int)s->kind); return out;
    }
    out = add_rule_s(c, rn, &body);
    sfree(&body);
    return out;
}

// visit
static str visit(conv *c, const str *name, const magma_schema *s) {
    str out = {0};
    if (spend(c, 1)) return out;
    if (++c->depth > LIMIT) {
        fatal(c, "JSON schema is nested more than %d levels deep", LIMIT);
        return out;
    }
    str rn = {0};
    if (reserved(name)) {
        putstr(c, &rn, name);
        putch(c, &rn, '-');
    } else if (!name->n) {
        putz(c, &rn, "root");
    } else {
        putstr(c, &rn, name);
    }
    out = visit_kind(c, name, &rn, s);
    sfree(&rn);
    c->depth--;
    return out;
}

// ---- interface ----

magma_gbnf_conv *magma_gbnf_conv_new(void) {
    conv *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    magma_schema_budget budget = {0, SIZE_MAX};
    c->budget = &budget;
    str name = text(c, "space"), body = text(c, SPACE_RULE);
    insert(c, &name, &body);
    sfree(&name);
    sfree(&body);
    c->budget = NULL;
    if (c->fatal) {
        magma_gbnf_conv_free(c);
        return NULL;
    }
    return c;
}

const char *magma_gbnf_conv_add(magma_gbnf_conv *c, const char *name, const magma_schema *s,
                                magma_schema_budget *budget, char *err, size_t err_len) {
    if (!c->fatal) {
        c->budget = budget;
        str nm = text(c, name);
        str r = visit(c, &nm, s);
        sfree(&nm);
        char *z = c->fatal ? NULL : malloc(r.n + 1);
        if (!c->fatal && (!z || grow(c, (void **)&c->start, &c->cap_start, c->n_start + 1, sizeof *c->start))) {
            free(z);
            z = NULL;
            fatal(c, "out of memory");
        }
        if (z) {
            if (r.n) memcpy(z, r.p, r.n);
            z[r.n] = 0;
            c->start[c->n_start++] = z;
        }
        sfree(&r);
        c->budget = NULL;
        if (z) return z;
    }
    snprintf(err, err_len, "%s", c->msg);
    return NULL;
}

static int rule_ptr_cmp(const void *a, const void *b) {
    const rule *x = *(const rule *const *)a, *y = *(const rule *const *)b;
    const size_t n = x->name_len < y->name_len ? x->name_len : y->name_len;
    const int r = n ? memcmp(x->name, y->name, n) : 0;
    return r ? r : (x->name_len > y->name_len) - (x->name_len < y->name_len);
}

int magma_gbnf_conv_finish(magma_gbnf_conv *c, magma_bytes *out, magma_bytes *warn, char *err, size_t err_len) {
    if (c->fatal) {
        snprintf(err, err_len, "%s", c->msg);
        return -1;
    }
    if (c->errors.n) {
        const char head[] = "JSON schema conversion failed:\n";
        size_t k = snprintf(err, err_len, "%s", head) < 0 ? 0 : strlen(err);
        for (size_t i = 0; i < c->errors.n && k + 1 < err_len; i++) err[k++] = c->errors.p[i];
        if (err_len) err[k < err_len ? k : err_len - 1] = 0;
        return -1;
    }
    if (warn && c->warnings.n && magma_bytes_put(warn, c->warnings.p, c->warnings.n)) goto oom;
    const rule **sorted = malloc((c->n_rule ? c->n_rule : 1) * sizeof *sorted);
    if (!sorted) goto oom;
    for (size_t i = 0; i < c->n_rule; i++) sorted[i] = &c->rule[i];
    qsort(sorted, c->n_rule, sizeof *sorted, rule_ptr_cmp);
    for (size_t i = 0; i < c->n_rule; i++) {
        const rule *r = sorted[i];
        if (magma_bytes_put(out, r->name, r->name_len) || magma_bytes_puts(out, " ::= ") ||
            magma_bytes_put(out, r->body, r->body_len) || magma_bytes_puts(out, "\n")) {
            free(sorted);
            goto oom;
        }
    }
    free(sorted);
    return 0;
oom:
    snprintf(err, err_len, "out of memory");
    return -1;
}

void magma_gbnf_conv_free(magma_gbnf_conv *c) {
    if (!c) return;
    for (size_t i = 0; i < c->n_rule; i++) {
        free(c->rule[i].name);
        free(c->rule[i].body);
    }
    free(c->rule);
    free(c->slot);
    sfree(&c->errors);
    sfree(&c->warnings);
    free(c->resolving);
    for (size_t i = 0; i < c->n_start; i++) free(c->start[i]);
    free(c->start);
    free(c);
}
