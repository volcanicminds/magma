// JSON read as nlohmann::ordered_json reads it and written as llama.cpp's Jinja `tojson` writes
// it (common/jinja/value.cpp, value_to_json_internal and float_repr, of the reference build).
#include "json.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"

typedef struct chunk {
    struct chunk *next;
    size_t used, cap;
    max_align_t data[];
} chunk;

struct magma_json_doc {
    chunk *head;
    magma_json *root;
};

static void *arena_alloc(magma_json_doc *d, size_t n) {
    n = (n + sizeof(max_align_t) - 1) / sizeof(max_align_t) * sizeof(max_align_t);
    chunk *c = d->head;
    if (!c || c->cap - c->used < n) {
        const size_t cap = n > 65536 ? n : 65536;
        c = malloc(sizeof *c + cap);
        if (!c) return NULL;
        c->next = d->head;
        c->used = 0;
        c->cap = cap;
        d->head = c;
    }
    void *p = (char *)c->data + c->used;
    c->used += n;
    return p;
}

void magma_json_free(magma_json_doc *d) {
    if (!d) return;
    for (chunk *c = d->head; c;) {
        chunk *next = c->next;
        free(c);
        c = next;
    }
    free(d);
}

const magma_json *magma_json_root(const magma_json_doc *d) { return d->root; }

typedef struct {
    const unsigned char *s;
    size_t n, i;
    magma_json_doc *d;
    char *err;
    size_t err_len;
    int failed;
} parser;

static magma_json *fail(parser *p, const char *what) {
    if (!p->failed) magma_errf(p->err, p->err_len, "invalid JSON at byte %zu: %s", p->i, what);
    p->failed = 1;
    return NULL;
}

static magma_json *oom(parser *p) {
    if (!p->failed) magma_errf(p->err, p->err_len, "out of memory reading JSON");
    p->failed = 1;
    return NULL;
}

static void skip_ws(parser *p) {
    while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t' || p->s[p->i] == '\n' || p->s[p->i] == '\r'))
        p->i++;
}

static magma_json *node(parser *p, magma_json_type type) {
    magma_json *j = arena_alloc(p->d, sizeof *j);
    if (!j) return oom(p);
    memset(j, 0, sizeof *j);
    j->type = type;
    return j;
}

static int hex4(parser *p, uint32_t *out) {
    if (p->n - p->i < 4) return -1;
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
        const unsigned char c = p->s[p->i + k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    p->i += 4;
    *out = v;
    return 0;
}

// Length of the well-formed UTF-8 sequence at s (RFC 3629, Unicode table 3-7), 0 if none.
static size_t utf8_len(const unsigned char *s, size_t n) {
    const unsigned char c = s[0];
    size_t len;
    unsigned char lo = 0x80, hi = 0xBF;
    if (c < 0x80) return 1;
    if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) {
        len = 3;
        if (c == 0xE0) lo = 0xA0;
        if (c == 0xED) hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
        len = 4;
        if (c == 0xF0) lo = 0x90;
        if (c == 0xF4) hi = 0x8F;
    } else return 0;
    if (n < len || s[1] < lo || s[1] > hi) return 0;
    for (size_t k = 2; k < len; k++)
        if (s[k] < 0x80 || s[k] > 0xBF) return 0;
    return len;
}

static size_t put_utf8(uint32_t cpt, char *out) {
    if (cpt < 0x80) {
        out[0] = (char)cpt;
        return 1;
    }
    if (cpt < 0x800) {
        out[0] = (char)(0xC0 | cpt >> 6);
        out[1] = (char)(0x80 | (cpt & 0x3F));
        return 2;
    }
    if (cpt < 0x10000) {
        out[0] = (char)(0xE0 | cpt >> 12);
        out[1] = (char)(0x80 | (cpt >> 6 & 0x3F));
        out[2] = (char)(0x80 | (cpt & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | cpt >> 18);
    out[1] = (char)(0x80 | (cpt >> 12 & 0x3F));
    out[2] = (char)(0x80 | (cpt >> 6 & 0x3F));
    out[3] = (char)(0x80 | (cpt & 0x3F));
    return 4;
}

// At the opening quote. Escapes never grow the text, so the raw length bounds the decoded one.
static magma_json *parse_string(parser *p) {
    p->i++;
    size_t end = p->i;
    while (end < p->n && p->s[end] != '"') end += p->s[end] == '\\' ? 2 : 1;
    if (end >= p->n) return fail(p, "unterminated string");
    magma_json *j = node(p, MAGMA_J_STRING);
    char *out = j ? arena_alloc(p->d, end - p->i + 1) : NULL;
    if (!out) return oom(p);
    size_t len = 0;
    while (p->s[p->i] != '"') {
        const unsigned char c = p->s[p->i];
        if (c < 0x20) return fail(p, "control character in a string");
        if (c != '\\') {
            // A run up to the next escape, control character or quote, the closing one at the latest.
            const size_t from = p->i;
            while (p->s[p->i] >= 0x20 && p->s[p->i] != '"' && p->s[p->i] != '\\') {
                const size_t k = utf8_len(p->s + p->i, p->n - p->i);
                if (!k) return fail(p, "invalid UTF-8 in a string");
                p->i += k;
            }
            memcpy(out + len, p->s + from, p->i - from);
            len += p->i - from;
            continue;
        }
        const unsigned char e = p->s[++p->i];
        p->i++;
        switch (e) {
        case '"': out[len++] = '"'; break;
        case '\\': out[len++] = '\\'; break;
        case '/': out[len++] = '/'; break;
        case 'b': out[len++] = '\b'; break;
        case 'f': out[len++] = '\f'; break;
        case 'n': out[len++] = '\n'; break;
        case 'r': out[len++] = '\r'; break;
        case 't': out[len++] = '\t'; break;
        case 'u': {
            uint32_t cpt, lo;
            if (hex4(p, &cpt)) return fail(p, "bad \\u escape");
            if (cpt >= 0xDC00 && cpt <= 0xDFFF) return fail(p, "lone low surrogate");
            if (cpt >= 0xD800 && cpt <= 0xDBFF) {
                if (p->n - p->i < 2 || p->s[p->i] != '\\' || p->s[p->i + 1] != 'u') return fail(p, "lone high surrogate");
                p->i += 2;
                if (hex4(p, &lo) || lo < 0xDC00 || lo > 0xDFFF) return fail(p, "lone high surrogate");
                cpt = 0x10000 + ((cpt - 0xD800) << 10) + (lo - 0xDC00);
            }
            len += put_utf8(cpt, out + len);
            break;
        }
        default: return fail(p, "bad escape");
        }
    }
    p->i++;
    out[len] = 0;
    j->str.s = out;
    j->str.len = len;
    return j;
}

static magma_json *parse_number(parser *p) {
    const size_t start = p->i;
    int is_float = 0;
    if (p->s[p->i] == '-') p->i++;
    if (p->i < p->n && p->s[p->i] == '0') p->i++;
    else if (p->i < p->n && p->s[p->i] >= '1' && p->s[p->i] <= '9')
        while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
    else return fail(p, "bad number");
    if (p->i < p->n && p->s[p->i] == '.') {
        is_float = 1;
        p->i++;
        if (p->i >= p->n || p->s[p->i] < '0' || p->s[p->i] > '9') return fail(p, "bad number");
        while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
    }
    if (p->i < p->n && (p->s[p->i] == 'e' || p->s[p->i] == 'E')) {
        is_float = 1;
        p->i++;
        if (p->i < p->n && (p->s[p->i] == '+' || p->s[p->i] == '-')) p->i++;
        if (p->i >= p->n || p->s[p->i] < '0' || p->s[p->i] > '9') return fail(p, "bad number");
        while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
    }
    const size_t len = p->i - start;
    char *text = malloc(len + 1);
    if (!text) return oom(p);
    memcpy(text, p->s + start, len);
    text[len] = 0;
    magma_json *j = node(p, is_float ? MAGMA_J_FLOAT : MAGMA_J_INT);
    errno = 0;
    if (j && is_float) j->f = strtod(text, NULL);
    else if (j) j->i = strtoll(text, NULL, 10);
    const int range = errno == ERANGE;
    free(text);
    if (!j) return NULL;
    // nlohmann keeps a larger integer as unsigned or float, the Jinja runtime then wraps it; refused here
    if (!is_float && range) return fail(p, "integer outside int64");
    if (is_float && !isfinite(j->f)) return fail(p, "number overflow");
    return j;
}

// Children gathered before the container's size is known.
typedef struct {
    magma_json **v;
    size_t n, cap;
} list;

static int list_push(list *l, magma_json *j) {
    if (l->n == l->cap) {
        const size_t cap = l->cap ? 2 * l->cap : 8;
        magma_json **more = realloc(l->v, cap * sizeof *more);
        if (!more) return -1;
        l->v = more;
        l->cap = cap;
    }
    l->v[l->n++] = j;
    return 0;
}

static magma_json **to_arena(parser *p, const list *l) {
    magma_json **v = arena_alloc(p->d, (l->n ? l->n : 1) * sizeof *v);
    if (v && l->n) memcpy(v, l->v, l->n * sizeof *v);
    return v;
}

static magma_json *parse_value(parser *p, int depth);

static magma_json *parse_array(parser *p, int depth) {
    p->i++;
    list items = {0};
    magma_json *j = NULL;
    skip_ws(p);
    if (p->i < p->n && p->s[p->i] == ']') p->i++;
    else
        for (;;) {
            magma_json *v = parse_value(p, depth + 1);
            if (!v) goto done;
            if (list_push(&items, v)) {
                oom(p);
                goto done;
            }
            skip_ws(p);
            if (p->i < p->n && p->s[p->i] == ',') {
                p->i++;
                continue;
            }
            if (p->i < p->n && p->s[p->i] == ']') {
                p->i++;
                break;
            }
            fail(p, "expected ',' or ']'");
            goto done;
        }
    j = node(p, MAGMA_J_ARRAY);
    if (j && !(j->arr.v = to_arena(p, &items))) j = oom(p);
    if (j) j->arr.n = items.n;
done:
    free(items.v);
    return j;
}

// A key given twice keeps its first place and its last value, as nlohmann's parser does.
static magma_json *parse_object(parser *p, int depth) {
    p->i++;
    list keys = {0}, vals = {0};
    magma_json *j = NULL;
    skip_ws(p);
    if (p->i < p->n && p->s[p->i] == '}') p->i++;
    else
        for (;;) {
            skip_ws(p);
            if (p->i >= p->n || p->s[p->i] != '"') {
                fail(p, "expected a key");
                goto done;
            }
            magma_json *k = parse_string(p);
            if (!k) goto done;
            skip_ws(p);
            if (p->i >= p->n || p->s[p->i] != ':') {
                fail(p, "expected ':'");
                goto done;
            }
            p->i++;
            magma_json *v = parse_value(p, depth + 1);
            if (!v) goto done;
            size_t at = 0;
            while (at < keys.n && !(keys.v[at]->str.len == k->str.len && !memcmp(keys.v[at]->str.s, k->str.s, k->str.len)))
                at++;
            if (at < keys.n) vals.v[at] = v;
            else if (list_push(&keys, k) || list_push(&vals, v)) {
                oom(p);
                goto done;
            }
            skip_ws(p);
            if (p->i < p->n && p->s[p->i] == ',') {
                p->i++;
                continue;
            }
            if (p->i < p->n && p->s[p->i] == '}') {
                p->i++;
                break;
            }
            fail(p, "expected ',' or '}'");
            goto done;
        }
    j = node(p, MAGMA_J_OBJECT);
    if (j && (!(j->obj.k = to_arena(p, &keys)) || !(j->obj.v = to_arena(p, &vals)))) j = oom(p);
    if (j) j->obj.n = keys.n;
done:
    free(keys.v);
    free(vals.v);
    return j;
}

static int literal(parser *p, const char *word) {
    const size_t n = strlen(word);
    if (p->n - p->i < n || memcmp(p->s + p->i, word, n) != 0) return 0;
    p->i += n;
    return 1;
}

static magma_json *parse_value(parser *p, int depth) {
    if (depth >= MAGMA_JSON_MAX_DEPTH) return fail(p, "nested too deep");
    skip_ws(p);
    if (p->i >= p->n) return fail(p, "unexpected end");
    const unsigned char c = p->s[p->i];
    magma_json *j;
    switch (c) {
    case '{': return parse_object(p, depth);
    case '[': return parse_array(p, depth);
    case '"': return parse_string(p);
    case 't':
    case 'f':
        if (!literal(p, c == 't' ? "true" : "false")) return fail(p, "bad literal");
        if ((j = node(p, MAGMA_J_BOOL))) j->b = c == 't';
        return j;
    case 'n':
        if (!literal(p, "null")) return fail(p, "bad literal");
        return node(p, MAGMA_J_NULL);
    default:
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(p);
        return fail(p, "unexpected character");
    }
}

magma_json_doc *magma_json_parse(const char *text, size_t len, char *err, size_t err_len) {
    magma_json_doc *d = calloc(1, sizeof *d);
    if (!d) {
        magma_errf(err, err_len, "out of memory reading JSON");
        return NULL;
    }
    parser p = {(const unsigned char *)text, len, 0, d, err, err_len, 0};
    d->root = parse_value(&p, 0);
    if (d->root) {
        skip_ws(&p);
        if (p.i != p.n) d->root = fail(&p, "text after the value");
    }
    if (!d->root) {
        magma_json_free(d);
        return NULL;
    }
    return d;
}

const magma_json *magma_json_get(const magma_json *j, const char *key) {
    if (!j || j->type != MAGMA_J_OBJECT) return NULL;
    const size_t n = strlen(key);
    for (size_t i = 0; i < j->obj.n; i++)
        if (j->obj.k[i]->str.len == n && !memcmp(j->obj.k[i]->str.s, key, n)) return j->obj.v[i];
    return NULL;
}

int magma_json_is_string(const magma_json *j, const char *s) {
    return j && j->type == MAGMA_J_STRING && j->str.len == strlen(s) && !memcmp(j->str.s, s, j->str.len);
}

// The fewest digits that read back as the value, written in fixed notation for 1e-4 <= |val| <
// 10^max_point, else as d.ddde+XX: float_repr of the reference (Python's repr) with max_point 16,
// nlohmann's to_chars with 15 (its digits come from Grisu2, the fewest in all but rare cases).
// out holds at least 32 bytes: a sign, 17 digits, 3 leading zeros or an exponent, a point.
static void float_text(double val, int max_point, char *out) {
    const double mag = fabs(val);
    int exp2 = 0;
    // at a power of 2 the gap below is half the gap above: the nearest digits can miss where the next ones up read back
    const int is_pow2 = frexp(mag, &exp2) == 0.5;
    char digits[32] = "";
    int exp10 = 0;
    for (int prec = mag < DBL_MIN ? 0 : DBL_DIG - 1; !digits[0]; prec++) {
        char buf[48], d[32], cand[48];
        snprintf(buf, sizeof buf, "%.*e", prec, mag);
        const char *e = strchr(buf, 'e');
        size_t n = 0;
        for (const char *q = buf; q < e; q++)
            if (*q >= '0' && *q <= '9') d[n++] = *q;
        d[n] = 0;
        exp10 = atoi(e + 1);
        snprintf(cand, sizeof cand, "%se%d", d, exp10 - prec);
        if (prec == 16 || strtod(cand, NULL) == mag) {
            memcpy(digits, d, n + 1);
        } else if (is_pow2 && d[n - 1] != '9') {
            d[n - 1]++;
            snprintf(cand, sizeof cand, "%se%d", d, exp10 - prec);
            if (strtod(cand, NULL) == mag) memcpy(digits, d, n + 1);
        }
    }
    size_t n = strlen(digits);
    while (n > 1 && digits[n - 1] == '0') digits[--n] = 0;
    const int point = exp10 + 1;  // digits before the decimal point
    size_t k = 0;
    if (signbit(val)) out[k++] = '-';
    if (point > -4 && point <= max_point) {
        if (point <= 0) {
            out[k++] = '0';
            out[k++] = '.';
            for (int z = 0; z < -point; z++) out[k++] = '0';
            memcpy(out + k, digits, n);
            k += n;
        } else if (point >= (int)n) {
            memcpy(out + k, digits, n);
            k += n;
            for (int z = 0; z < point - (int)n; z++) out[k++] = '0';
            out[k++] = '.';
            out[k++] = '0';
        } else {
            memcpy(out + k, digits, (size_t)point);
            k += (size_t)point;
            out[k++] = '.';
            memcpy(out + k, digits + point, n - (size_t)point);
            k += n - (size_t)point;
        }
        out[k] = 0;
    } else {
        out[k++] = digits[0];
        if (n > 1) {
            out[k++] = '.';
            memcpy(out + k, digits + 1, n - 1);
            k += n - 1;
        }
        snprintf(out + k, 8, "e%c%02d", exp10 < 0 ? '-' : '+', abs(exp10));
    }
}

static int dump_string(magma_bytes *o, const char *s, size_t n) {
    if (magma_bytes_put(o, "\"", 1) || magma_json_escape(o, s, n)) return -1;
    return magma_bytes_put(o, "\"", 1);
}

int magma_json_escape(magma_bytes *o, const char *s, size_t n) {
    size_t from = 0;  // the first byte not written yet
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        const char *esc;
        char u[8];
        switch (c) {
        case '"': esc = "\\\""; break;
        case '\\': esc = "\\\\"; break;
        case '\b': esc = "\\b"; break;
        case '\f': esc = "\\f"; break;
        case '\n': esc = "\\n"; break;
        case '\r': esc = "\\r"; break;
        case '\t': esc = "\\t"; break;
        default: snprintf(u, sizeof u, "\\u%04x", c); esc = u;
        }
        if (magma_bytes_put(o, s + from, i - from) || magma_bytes_puts(o, esc)) return -1;
        from = i + 1;
    }
    return magma_bytes_put(o, s + from, n - from);
}

// tojson's text, or with compact set nlohmann's dump().
static int dump(const magma_json *j, magma_bytes *o, int compact) {
    const char *comma = compact ? "," : ", ", *colon = compact ? ":" : ": ";
    char num[64];
    switch (j->type) {
    case MAGMA_J_NULL: return magma_bytes_puts(o, "null");
    case MAGMA_J_BOOL: return magma_bytes_puts(o, j->b ? "true" : "false");
    case MAGMA_J_INT:
        snprintf(num, sizeof num, "%lld", (long long)j->i);
        return magma_bytes_puts(o, num);
    case MAGMA_J_FLOAT:
        // the parser refuses both, so only a value built in code can hold them
        if (isnan(j->f)) return magma_bytes_puts(o, compact ? "null" : "NaN");
        if (isinf(j->f)) return magma_bytes_puts(o, compact ? "null" : j->f < 0 ? "-Infinity" : "Infinity");
        float_text(j->f, compact ? 15 : 16, num);
        return magma_bytes_puts(o, num);
    case MAGMA_J_STRING: return dump_string(o, j->str.s, j->str.len);
    case MAGMA_J_ARRAY:
        if (magma_bytes_puts(o, "[")) return -1;
        for (size_t i = 0; i < j->arr.n; i++)
            if ((i && magma_bytes_puts(o, comma)) || dump(j->arr.v[i], o, compact)) return -1;
        return magma_bytes_puts(o, "]");
    case MAGMA_J_OBJECT:
        if (magma_bytes_puts(o, "{")) return -1;
        for (size_t i = 0; i < j->obj.n; i++)
            if ((i && magma_bytes_puts(o, comma)) || dump(j->obj.k[i], o, compact) || magma_bytes_puts(o, colon) ||
                dump(j->obj.v[i], o, compact))
                return -1;
        return magma_bytes_puts(o, "}");
    }
    return -1;
}

int magma_json_dump(const magma_json *j, magma_bytes *o) { return dump(j, o, 0); }

int magma_json_dump_compact(const magma_json *j, magma_bytes *o) { return dump(j, o, 1); }
