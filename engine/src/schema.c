#include "schema.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// COMMON_RECURSIVE_LIMIT: how deep the build and the walks over the tree may nest.
#define RECURSIVE_LIMIT 128

typedef struct block {
    struct block *next;
    size_t used, cap;
    _Alignas(16) unsigned char data[];
} block;

struct magma_schema_doc {
    block *blocks;
    magma_schema *root;
};

// Zeroed memory owned by d, freed with it; NULL when out of memory.
static void *doc_alloc(magma_schema_doc *d, size_t n) {
    n = (n + 15) & ~(size_t)15;
    if (!d->blocks || d->blocks->cap - d->blocks->used < n) {
        const size_t cap = n > 8192 ? n : 8192;
        block *b = calloc(1, sizeof *b + cap);
        if (!b) return NULL;
        b->cap = cap;
        b->next = d->blocks;
        d->blocks = b;
    }
    void *p = d->blocks->data + d->blocks->used;
    d->blocks->used += n;
    return p;
}

void magma_schema_free(magma_schema_doc *d) {
    if (!d) return;
    for (block *b = d->blocks, *next; b; b = next) {
        next = b->next;
        free(b);
    }
    free(d);
}

const magma_schema *magma_schema_root(const magma_schema_doc *d) { return d->root; }

// ---- the build (common_chat_schema_builder) ----

typedef struct {
    const char *key;
    size_t len;
    magma_schema *node;
} ref_entry;

typedef struct {
    magma_schema *node;
    size_t entry;  // its ref's index in refs
} pending_ref;

typedef struct {
    const magma_json *root;
    magma_schema_doc *doc;
    magma_schema_budget *budget;
    ref_entry *refs;  // the refs met, each built once
    size_t n_refs, cap_refs;
    pending_ref *pending;  // the REF nodes, their targets set once every ref is built
    size_t n_pending, cap_pending;
    int depth;
    char *path;  // where the build is, as upstream's error messages name it
    size_t path_n, path_cap;
    char *err;
    size_t err_len;
} builder;

static int grow(void **p, size_t *cap, size_t want, size_t size) {
    if (want <= *cap) return 0;
    size_t cap2 = *cap ? *cap * 2 : 16;
    while (cap2 < want) cap2 *= 2;
    void *q = realloc(*p, cap2 * size);
    if (!q) return -1;
    *p = q;
    *cap = cap2;
    return 0;
}

static void *oom(builder *b) {
    snprintf(b->err, b->err_len, "out of memory");
    return NULL;
}

// fail(): "JSON schema error at PATH: MSG", then NULL.
__attribute__((format(printf, 2, 3))) static void *fail(builder *b, const char *fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    snprintf(b->err, b->err_len, "JSON schema error at %.*s: %s", (int)b->path_n, b->path, msg);
    return NULL;
}

// Appends s (n bytes) to the path; the length before, or (size_t)-1 when out of memory.
static size_t path_push(builder *b, const char *s, size_t n) {
    const size_t at = b->path_n;
    if (grow((void **)&b->path, &b->path_cap, b->path_n + n + 1, 1) != 0) return (size_t)-1;
    memcpy(b->path + b->path_n, s, n);
    b->path_n += n;
    b->path[b->path_n] = 0;
    return at;
}

static size_t path_push_index(builder *b, const char *prefix, size_t i) {
    char s[64];
    const int n = snprintf(s, sizeof s, "%s%zu", prefix, i);
    return path_push(b, s, (size_t)n);
}

static void path_pop(builder *b, size_t at) {
    b->path_n = at;
    if (b->path) b->path[at] = 0;
}

static const magma_json *get_n(const magma_json *j, const char *k, size_t n) {
    if (!j || j->type != MAGMA_J_OBJECT) return NULL;
    for (size_t i = 0; i < j->obj.n; i++)
        if (j->obj.k[i]->str.len == n && memcmp(j->obj.k[i]->str.s, k, n) == 0) return j->obj.v[i];
    return NULL;
}

static int str_is(const magma_json *j, const char *s) {
    return j && j->type == MAGMA_J_STRING && j->str.len == strlen(s) && memcmp(j->str.s, s, j->str.len) == 0;
}

// Takes nodes and steps from the request's budget; -1 with the build failed at this path when either
// would run out.
static int spend(builder *b, size_t nodes, size_t steps) {
    if (nodes > b->budget->nodes) {
        fail(b, "more than %u schema nodes in one request", MAGMA_SCHEMA_NODES);
        return -1;
    }
    if (steps > b->budget->steps) {
        fail(b, "more than %u steps to read one request's schemas", MAGMA_SCHEMA_STEPS);
        return -1;
    }
    b->budget->nodes -= nodes;
    b->budget->steps -= steps;
    return 0;
}

static magma_schema *node_new(builder *b, magma_schema_kind kind) {
    if (spend(b, 1, 1) != 0) return NULL;
    magma_schema *s = doc_alloc(b->doc, sizeof *s);
    if (!s) return oom(b);
    s->kind = kind;
    return s;
}

// get_count: absent gives def; anything but an integer that is not negative as an int fails.
// As nlohmann's get<int>, a larger integer is cut to its low 32 bits.
static int get_count(builder *b, const magma_json *schema, const char *key, int def, int *out) {
    const magma_json *v = magma_json_get(schema, key);
    if (!v) {
        *out = def;
        return 0;
    }
    if (v->type != MAGMA_J_INT || (int)v->i < 0) {
        fail(b, "%s must be a non-negative integer", key);
        return -1;
    }
    *out = (int)v->i;
    return 0;
}

// get_bound: an integer as it is, a fraction rounded up or down. The cast saturates, as arm64's
// conversion does for upstream's.
static int get_bound(builder *b, const magma_json *v, const char *key, int round_up, int64_t *out) {
    if (v->type == MAGMA_J_INT) {
        *out = v->i;
        return 0;
    }
    if (v->type != MAGMA_J_FLOAT) {
        fail(b, "%s must be a number", key);
        return -1;
    }
    const double d = round_up ? ceil(v->f) : floor(v->f);
    *out = d >= 9223372036854775808.0 ? INT64_MAX : d < -9223372036854775808.0 ? INT64_MIN : (int64_t)d;
    return 0;
}

static int get_format(builder *b, const magma_json *schema, magma_schema_format *out) {
    const magma_json *v = magma_json_get(schema, "format");
    *out = MAGMA_SF_NONE;
    if (!v) return 0;
    if (v->type != MAGMA_J_STRING) {
        fail(b, "format must be a string");
        return -1;
    }
    const char *f = v->str.s;
    const size_t n = v->str.len;
    if (str_is(v, "date")) *out = MAGMA_SF_DATE;
    else if (str_is(v, "time")) *out = MAGMA_SF_TIME;
    else if (str_is(v, "date-time")) *out = MAGMA_SF_DATE_TIME;
    else if (str_is(v, "uuid") || (n == 5 && memcmp(f, "uuid", 4) == 0 && f[4] >= '1' && f[4] <= '5'))
        *out = MAGMA_SF_UUID;
    return 0;
}

static magma_schema *build_node(builder *b, const magma_json *schema, const magma_json *type_override);

// resolve_ref: the tokens after "#/", split at every '/', each a key of an object or an index of
// an array (std::stoull: blanks and a sign before the digits, the rest ignored).
static const magma_json *resolve_ref(builder *b, const char *ref, size_t ref_len) {
    const magma_json *target = b->root;
    size_t i = 2;
    for (;;) {
        size_t j = i;
        while (j < ref_len && ref[j] != '/') j++;
        const char *sel = ref + i;
        const size_t n = j - i;
        if (spend(b, 0, target->type == MAGMA_J_OBJECT ? target->obj.n + 1 : 1) != 0) return NULL;
        const magma_json *next = get_n(target, sel, n);
        if (next) {
            target = next;
        } else if (target->type == MAGMA_J_ARRAY) {
            char *num = malloc(n + 1);
            if (!num) return oom(b);
            memcpy(num, sel, n);
            num[n] = 0;
            char *end;
            errno = 0;
            unsigned long long idx = strtoull(num, &end, 10);
            if (end == num || errno == ERANGE) idx = target->arr.n;
            free(num);
            if (idx >= target->arr.n)
                return fail(b, "cannot resolve $ref %.*s, %.*s is out of range", (int)ref_len, ref, (int)n, sel);
            target = target->arr.v[idx];
        } else {
            return fail(b, "cannot resolve $ref %.*s, %.*s not found", (int)ref_len, ref, (int)n, sel);
        }
        if (j >= ref_len) break;
        i = j + 1;
    }
    return target;
}

static magma_schema *build_ref(builder *b, const magma_json *v) {
    if (v->type != MAGMA_J_STRING) return fail(b, "$ref must be a string");
    const char *ref = v->str.s;
    const size_t n = v->str.len;
    if (n < 2 || ref[0] != '#' || ref[1] != '/')
        return fail(b, "unsupported $ref %.*s, only references into the same document are supported", (int)n, ref);
    if (spend(b, 0, b->n_refs + 1) != 0) return NULL;
    size_t e = 0;
    while (e < b->n_refs && !(b->refs[e].len == n && memcmp(b->refs[e].key, ref, n) == 0)) e++;
    if (e == b->n_refs) {
        if (grow((void **)&b->refs, &b->cap_refs, b->n_refs + 1, sizeof *b->refs) != 0) return oom(b);
        b->refs[b->n_refs++] = (ref_entry){ref, n, NULL};
        const magma_json *target = resolve_ref(b, ref, n);
        if (!target) return NULL;
        // the target is built at the path of its reference, as upstream's errors name it
        char *path = b->path;
        const size_t path_n = b->path_n, path_cap = b->path_cap;
        b->path = NULL;
        b->path_n = b->path_cap = 0;
        magma_schema *node = path_push(b, ref, n) == (size_t)-1 ? oom(b) : build_node(b, target, NULL);
        free(b->path);
        b->path = path;
        b->path_n = path_n;
        b->path_cap = path_cap;
        if (!node) return NULL;
        b->refs[e].node = node;
    }
    magma_schema *s = node_new(b, MAGMA_SK_REF);
    if (!s) return NULL;
    s->ref = ref;
    s->ref_len = n;
    if (grow((void **)&b->pending, &b->cap_pending, b->n_pending + 1, sizeof *b->pending) != 0) return oom(b);
    b->pending[b->n_pending++] = (pending_ref){s, e};
    return s;
}

// build_alternatives: the path already ends with the key.
static magma_schema *build_alternatives(builder *b, const magma_json *alts, magma_schema_kind kind) {
    if (alts->type != MAGMA_J_ARRAY) return fail(b, "must be an array of schemas");
    if (!alts->arr.n) return fail(b, "must not be empty");
    magma_schema *s = node_new(b, kind);
    if (!s) return NULL;
    s->child = doc_alloc(b->doc, alts->arr.n * sizeof *s->child);
    if (!s->child) return oom(b);
    for (size_t i = 0; i < alts->arr.n; i++) {
        const size_t at = path_push_index(b, "/", i);
        if (at == (size_t)-1) return oom(b);
        if (!(s->child[s->n_child++] = build_node(b, alts->arr.v[i], NULL))) return NULL;
        path_pop(b, at);
    }
    return s;
}

static magma_schema *build_keyed_alternatives(builder *b, const magma_json *schema, const char *key,
                                              magma_schema_kind kind) {
    char seg[16];
    const int n = snprintf(seg, sizeof seg, "/%s", key);
    const size_t at = path_push(b, seg, (size_t)n);
    if (at == (size_t)-1) return oom(b);
    magma_schema *s = build_alternatives(b, magma_json_get(schema, key), kind);
    if (s) path_pop(b, at);
    return s;
}

static int is_required(const magma_json *req, const magma_json *name) {
    if (!req || req->type != MAGMA_J_ARRAY) return 0;
    for (size_t i = 0; i < req->arr.n; i++) {
        const magma_json *q = req->arr.v[i];
        if (q->type == MAGMA_J_STRING && q->str.len == name->str.len && memcmp(q->str.s, name->str.s, q->str.len) == 0)
            return 1;
    }
    return 0;
}

static magma_schema *build_object(builder *b, const magma_json *schema) {
    magma_schema *s = node_new(b, MAGMA_SK_OBJECT);
    if (!s) return NULL;
    const magma_json *req = magma_json_get(schema, "required");
    const magma_json *props = magma_json_get(schema, "properties");
    if (props) {
        if (props->type != MAGMA_J_OBJECT) return fail(b, "properties must be an object");
        s->prop = doc_alloc(b->doc, (props->obj.n ? props->obj.n : 1) * sizeof *s->prop);
        if (!s->prop) return oom(b);
        for (size_t i = 0; i < props->obj.n; i++) {
            const magma_json *name = props->obj.k[i];
            const size_t at = path_push(b, "/properties/", 12);
            if (at == (size_t)-1 || path_push(b, name->str.s, name->str.len) == (size_t)-1) return oom(b);
            magma_schema *p = build_node(b, props->obj.v[i], NULL);
            if (!p) return NULL;
            path_pop(b, at);
            s->prop[s->n_prop++] = (magma_schema_prop){name->str.s, name->str.len, p, is_required(req, name)};
        }
    }
    const magma_json *add = magma_json_get(schema, "additionalProperties");
    if (add) {
        if (add->type == MAGMA_J_BOOL) {
            if (add->b && !(s->additional = node_new(b, MAGMA_SK_ANY))) return NULL;
        } else if (add->type == MAGMA_J_OBJECT) {
            const size_t at = path_push(b, "/additionalProperties", 21);
            if (at == (size_t)-1) return oom(b);
            if (!(s->additional = build_node(b, add, NULL))) return NULL;
            path_pop(b, at);
        } else {
            return fail(b, "additionalProperties must be a boolean or a schema");
        }
    } else if (!props && !(s->additional = node_new(b, MAGMA_SK_ANY))) {
        return NULL;
    }
    return s;
}

static magma_schema *build_array(builder *b, const magma_json *schema) {
    const magma_json *items = magma_json_get(schema, "items");
    const char *key = "/items";
    if (!items) {
        items = magma_json_get(schema, "prefixItems");
        key = "/prefixItems";
    }
    magma_schema *s;
    if (items && items->type == MAGMA_J_ARRAY) {
        // a tuple keeps no count of its own
        if (!(s = node_new(b, MAGMA_SK_TUPLE))) return NULL;
        s->child = doc_alloc(b->doc, (items->arr.n ? items->arr.n : 1) * sizeof *s->child);
        if (!s->child) return oom(b);
        for (size_t i = 0; i < items->arr.n; i++) {
            const size_t at = path_push(b, key, strlen(key));
            if (at == (size_t)-1 || path_push_index(b, "/", i) == (size_t)-1) return oom(b);
            if (!(s->child[s->n_child++] = build_node(b, items->arr.v[i], NULL))) return NULL;
            path_pop(b, at);
        }
        return s;
    }
    if (!(s = node_new(b, MAGMA_SK_ARRAY))) return NULL;
    if (items) {
        const size_t at = path_push(b, key, strlen(key));
        if (at == (size_t)-1) return oom(b);
        if (!(s->items = build_node(b, items, NULL))) return NULL;
        path_pop(b, at);
    } else if (!(s->items = node_new(b, MAGMA_SK_ANY))) {
        return NULL;
    }
    if (get_count(b, schema, "minItems", 0, &s->min_items) || get_count(b, schema, "maxItems", -1, &s->max_items))
        return NULL;
    return s;
}

static magma_schema *build_string(builder *b, const magma_json *schema) {
    magma_schema *s = node_new(b, MAGMA_SK_STRING);
    if (!s) return NULL;
    const magma_json *pattern = magma_json_get(schema, "pattern");
    if (pattern) {
        if (pattern->type != MAGMA_J_STRING) return fail(b, "pattern must be a string");
        s->pattern = pattern->str.s;
        s->pattern_len = pattern->str.len;
    }
    if (get_format(b, schema, &s->format) || get_count(b, schema, "minLength", 0, &s->min_len) ||
        get_count(b, schema, "maxLength", -1, &s->max_len))
        return NULL;
    return s;
}

static magma_schema *build_integer(builder *b, const magma_json *schema) {
    magma_schema *s = node_new(b, MAGMA_SK_INTEGER);
    if (!s) return NULL;
    s->min = INT64_MIN;
    s->max = INT64_MAX;
    const magma_json *v;
    // an exclusive bound beyond int64 wraps, as upstream's signed sum does on arm64
    if ((v = magma_json_get(schema, "minimum"))) {
        if (get_bound(b, v, "minimum", 1, &s->min)) return NULL;
    } else if ((v = magma_json_get(schema, "exclusiveMinimum"))) {
        if (get_bound(b, v, "exclusiveMinimum", 0, &s->min)) return NULL;
        s->min = (int64_t)((uint64_t)s->min + 1);
    }
    if ((v = magma_json_get(schema, "maximum"))) {
        if (get_bound(b, v, "maximum", 0, &s->max)) return NULL;
    } else if ((v = magma_json_get(schema, "exclusiveMaximum"))) {
        if (get_bound(b, v, "exclusiveMaximum", 1, &s->max)) return NULL;
        s->max = (int64_t)((uint64_t)s->max - 1);
    }
    return s;
}

// build_node_impl. type_override stands for upstream's copy of the schema with "type" set to one
// element of a type array; the copy differs from the schema in nothing else.
static magma_schema *build_impl(builder *b, const magma_json *schema, const magma_json *type_override) {
    if (schema->type == MAGMA_J_BOOL) {
        // true matches any value, as {} does; false matches none, which the grammar cannot express
        if (schema->b) return node_new(b, MAGMA_SK_ANY);
        return fail(b, "false schema is not supported");
    }
    if (schema->type != MAGMA_J_OBJECT) return fail(b, "schema must be an object");
    const magma_json *v;
    if ((v = magma_json_get(schema, "$ref"))) return build_ref(b, v);
    // llama.cpp 6606b17: alternatives beside "properties" leave the object to the properties
    if (!magma_json_get(schema, "properties")) {
        if (magma_json_get(schema, "oneOf")) return build_keyed_alternatives(b, schema, "oneOf", MAGMA_SK_ANY_OF);
        if (magma_json_get(schema, "anyOf")) return build_keyed_alternatives(b, schema, "anyOf", MAGMA_SK_ANY_OF);
    }
    const magma_json *type = type_override ? type_override : magma_json_get(schema, "type");
    if (type && type->type == MAGMA_J_ARRAY) {
        if (!type->arr.n) return fail(b, "type must not be empty");
        magma_schema *s = node_new(b, MAGMA_SK_ANY_OF);
        if (!s) return NULL;
        s->child = doc_alloc(b->doc, type->arr.n * sizeof *s->child);
        if (!s->child) return oom(b);
        for (size_t i = 0; i < type->arr.n; i++) {
            const size_t at = path_push_index(b, "/type/", i);
            if (at == (size_t)-1) return oom(b);
            if (!(s->child[s->n_child++] = build_node(b, schema, type->arr.v[i]))) return NULL;
            path_pop(b, at);
        }
        return s;
    }
    if ((v = magma_json_get(schema, "const"))) {
        magma_schema *s = node_new(b, MAGMA_SK_CONST);
        if (s) s->value = v;
        return s;
    }
    if ((v = magma_json_get(schema, "enum"))) {
        if (v->type != MAGMA_J_ARRAY || !v->arr.n) return fail(b, "enum must be a non-empty array");
        magma_schema *s = node_new(b, MAGMA_SK_ENUM);
        if (s) s->value = v;
        return s;
    }
    if (type && type->type != MAGMA_J_NULL && type->type != MAGMA_J_STRING)
        return fail(b, "type must be a string or an array of strings");
    const magma_json *add = magma_json_get(schema, "additionalProperties");
    const int has_properties =
        magma_json_get(schema, "properties") || (add && !(add->type == MAGMA_J_BOOL && add->b));
    if (!type || type->type == MAGMA_J_NULL || !type->str.len) {
        if (has_properties) return build_object(b, schema);
        if (magma_json_get(schema, "allOf")) return build_keyed_alternatives(b, schema, "allOf", MAGMA_SK_ALL_OF);
        if (magma_json_get(schema, "items") || magma_json_get(schema, "prefixItems")) return build_array(b, schema);
        if (magma_json_get(schema, "pattern") || magma_json_get(schema, "minLength") ||
            magma_json_get(schema, "maxLength"))
            return build_string(b, schema);
        magma_schema_format format;
        if (get_format(b, schema, &format)) return NULL;
        return format != MAGMA_SF_NONE ? build_string(b, schema) : node_new(b, MAGMA_SK_ANY);
    }
    if (str_is(type, "object")) {
        if (!has_properties && magma_json_get(schema, "allOf"))
            return build_keyed_alternatives(b, schema, "allOf", MAGMA_SK_ALL_OF);
        return build_object(b, schema);
    }
    if (str_is(type, "string")) {
        if (magma_json_get(schema, "allOf")) return build_keyed_alternatives(b, schema, "allOf", MAGMA_SK_ALL_OF);
        return build_string(b, schema);
    }
    if (str_is(type, "array")) return build_array(b, schema);
    if (str_is(type, "integer")) return build_integer(b, schema);
    if (str_is(type, "number")) return node_new(b, MAGMA_SK_NUMBER);  // its bounds are not kept
    if (str_is(type, "boolean")) return node_new(b, MAGMA_SK_BOOLEAN);
    if (str_is(type, "null")) return node_new(b, MAGMA_SK_NULL);
    return fail(b, "unrecognized type %.*s", (int)type->str.len, type->str.s);
}

static magma_schema *build_node(builder *b, const magma_json *schema, const magma_json *type_override) {
    // a node looks its keys up a bounded number of times, each lookup a pass over the object
    if (spend(b, 0, schema->type == MAGMA_J_OBJECT ? schema->obj.n + 1 : 1) != 0) return NULL;
    if (++b->depth > RECURSIVE_LIMIT) {
        snprintf(b->err, b->err_len, "JSON schema is nested more than %d levels deep", RECURSIVE_LIMIT);
        return NULL;
    }
    magma_schema *s = build_impl(b, schema, type_override);
    b->depth--;
    return s;
}

magma_schema_doc *magma_schema_build(const magma_json *schema, magma_schema_budget *budget, char *err,
                                     size_t err_len) {
    builder b = {.root = schema, .budget = budget, .err = err, .err_len = err_len};
    b.doc = calloc(1, sizeof *b.doc);
    if (!b.doc) {
        snprintf(err, err_len, "out of memory");
        return NULL;
    }
    if (path_push(&b, "#", 1) == (size_t)-1) oom(&b);
    else b.doc->root = build_node(&b, schema, NULL);
    for (size_t i = 0; b.doc->root && i < b.n_pending; i++) b.pending[i].node->target = b.refs[b.pending[i].entry].node;
    free(b.refs);
    free(b.pending);
    free(b.path);
    if (!b.doc->root) {
        magma_schema_free(b.doc);
        return NULL;
    }
    return b.doc;
}

// ---- value types (common_chat_schema::value_types) ----

typedef struct {
    const magma_schema **visited;  // the REF targets on the walk's path
    size_t n, cap;
    magma_schema_budget *budget;
    int depth, failed;
} walk;

static unsigned json_type(const magma_json *v) {
    switch (v->type) {
    case MAGMA_J_NULL: return MAGMA_TY_NULL;
    case MAGMA_J_BOOL: return MAGMA_TY_BOOLEAN;
    case MAGMA_J_INT: return MAGMA_TY_INTEGER;
    case MAGMA_J_FLOAT: return MAGMA_TY_NUMBER;
    case MAGMA_J_STRING: return MAGMA_TY_STRING;
    case MAGMA_J_ARRAY: return MAGMA_TY_ARRAY;
    case MAGMA_J_OBJECT: return MAGMA_TY_OBJECT;
    }
    abort();  // a JSON type this switch does not know
}

static unsigned types_of(walk *w, const magma_schema *s) {
    if (w->failed) return 0;
    // the walk is upstream's, exponential in a chain of anyOf nodes over shared references
    if (!w->budget->steps) {
        w->failed = 3;
        return 0;
    }
    w->budget->steps--;
    if (++w->depth > RECURSIVE_LIMIT) {
        w->failed = 1;
        return 0;
    }
    unsigned t = 0;
    switch (s->kind) {
    case MAGMA_SK_ANY: t = MAGMA_TY_ALL; break;
    case MAGMA_SK_NULL: t = MAGMA_TY_NULL; break;
    case MAGMA_SK_BOOLEAN: t = MAGMA_TY_BOOLEAN; break;
    case MAGMA_SK_NUMBER: t = MAGMA_TY_NUMBER | MAGMA_TY_INTEGER; break;
    case MAGMA_SK_INTEGER: t = MAGMA_TY_INTEGER; break;
    case MAGMA_SK_STRING: t = MAGMA_TY_STRING; break;
    case MAGMA_SK_ARRAY:
    case MAGMA_SK_TUPLE: t = MAGMA_TY_ARRAY; break;
    case MAGMA_SK_OBJECT: t = MAGMA_TY_OBJECT; break;
    case MAGMA_SK_CONST: t = json_type(s->value); break;
    case MAGMA_SK_ENUM:
        for (size_t i = 0; i < s->value->arr.n; i++) t |= json_type(s->value->arr.v[i]);
        break;
    case MAGMA_SK_REF: {
        // a reference met again on its own path adds nothing
        size_t i = 0;
        while (i < w->n && w->visited[i] != s->target) i++;
        if (!s->target || i < w->n) break;
        if (grow((void **)&w->visited, &w->cap, w->n + 1, sizeof *w->visited) != 0) {
            w->failed = 2;
            break;
        }
        w->visited[w->n++] = s->target;
        t = types_of(w, s->target);
        w->n--;
        break;
    }
    case MAGMA_SK_ANY_OF:
        for (uint32_t i = 0; i < s->n_child; i++) t |= types_of(w, s->child[i]);
        break;
    case MAGMA_SK_ALL_OF:
        t = MAGMA_TY_ALL;
        for (uint32_t i = 0; i < s->n_child; i++) t &= types_of(w, s->child[i]);
        break;
    default: abort();  // a kind this switch does not know
    }
    w->depth--;
    return t;
}

int magma_schema_types(const magma_schema *s, magma_schema_budget *budget, unsigned *types, char *err,
                       size_t err_len) {
    walk w = {.budget = budget};
    *types = types_of(&w, s);
    free(w.visited);
    if (w.failed == 1) snprintf(err, err_len, "JSON schema is nested more than %d levels deep", RECURSIVE_LIMIT);
    if (w.failed == 2) snprintf(err, err_len, "out of memory");
    if (w.failed == 3) snprintf(err, err_len, "more than %u steps to read one request's schemas", MAGMA_SCHEMA_STEPS);
    return w.failed ? -1 : 0;
}
