#include "reply.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "schemagbnf.h"

#define DELIM "\n</parameter>\n"
#define DELIM_N 14

// ---- tools ----

static int type_bit(const magma_json *j, unsigned *out) {
    static const char *const names[] = {"string", "integer", "number", "boolean", "null"};
    if (j->type == MAGMA_J_STRING) {
        for (unsigned i = 0; i < sizeof names / sizeof names[0]; i++)
            if (magma_json_is_string(j, names[i])) {
                *out |= 1u << i;
                return 0;
            }
    }
    return -1;
}

// Keys that do not narrow a non-string value, so the plain grammar of its type is llama.cpp's.
static int harmless_key(const magma_json *k) {
    static const char *const keys[] = {"type", "description", "title", "default", "examples", "$comment"};
    for (unsigned i = 0; i < sizeof keys / sizeof keys[0]; i++)
        if (magma_json_is_string(k, keys[i])) return 1;
    return 0;
}

static int read_param(const magma_json *name, const magma_json *schema, magma_param *p, char *err, size_t err_len) {
    p->name = name->str.s;
    p->len = name->str.len;
    p->types = 0;
    p->req = -1;
    if (p->len > MAGMA_TOOL_MAX_NAME) {
        magma_errf(err, err_len, "parameter name longer than %d bytes", MAGMA_TOOL_MAX_NAME);
        return -1;
    }
    if (schema->type != MAGMA_J_OBJECT) {
        magma_errf(err, err_len, "parameter '%s': the schema is not an object", p->name);
        return -1;
    }
    static const char *const combinators[] = {"$ref", "anyOf", "oneOf", "allOf", "not", "if", "const", "enum"};
    const magma_json *type = magma_json_get(schema, "type");
    if (!type) {
        magma_errf(err, err_len, "parameter '%s': no type (unsupported by this engine)", p->name);
        return -1;
    }
    if (type->type == MAGMA_J_ARRAY) {
        for (size_t i = 0; i < type->arr.n; i++)
            if (type_bit(type->arr.v[i], &p->types) != 0) goto bad_type;
    } else if (type_bit(type, &p->types) != 0) {
        goto bad_type;
    }
    if (!p->types) goto bad_type;
    for (size_t i = 0; i < schema->obj.n; i++) {
        const magma_json *k = schema->obj.k[i];
        for (unsigned c = 0; c < sizeof combinators / sizeof combinators[0]; c++)
            // enum and const on a string are free text to llama.cpp's grammar too
            if (magma_json_is_string(k, combinators[c]) && !((p->types & MAGMA_TY_STRING) && c >= 6)) {
                magma_errf(err, err_len, "parameter '%s': '%s' is unsupported by this engine", p->name, combinators[c]);
                return -1;
            }
        if (!(p->types & MAGMA_TY_STRING) && !harmless_key(k)) {
            magma_errf(err, err_len, "parameter '%s': '%s' on a non-string value is unsupported by this engine", p->name,
                     k->str.s);
            return -1;
        }
    }
    return 0;
bad_type:
    magma_errf(err, err_len,
             "parameter '%s': only string, integer, number, boolean and null types are supported by this engine",
             p->name);
    return -1;
}

// Qwen4: foreach_parameter, the properties of the schema of the whole "parameters" when that is
// an object, none otherwise.
static int read_tool_schema(const magma_json *fn, magma_tool *t, magma_schema_budget *budget, char *err,
                            size_t err_len) {
    const magma_json *params = magma_json_get(fn, "parameters");
    // common_chat_tool_parameters: absent, null or {} stand for an object without properties
    if (!params || params->type == MAGMA_J_NULL || (params->type == MAGMA_J_OBJECT && !params->obj.n)) return 0;
    char why[384];
    if (!(t->doc = magma_schema_build(params, budget, why, sizeof why))) {
        magma_errf(err, err_len, "tool '%s': %s", t->name, why);
        return -1;
    }
    const magma_schema *root = magma_schema_root(t->doc);
    if (root->kind != MAGMA_SK_OBJECT || !root->n_prop) return 0;
    if (root->n_prop > MAGMA_TOOL_MAX_PARAMS) {
        magma_errf(err, err_len, "tool '%s': more than %d parameters", t->name, MAGMA_TOOL_MAX_PARAMS);
        return -1;
    }
    if (!(t->param = calloc(root->n_prop, sizeof *t->param))) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    for (uint32_t i = 0; i < root->n_prop; i++) {
        const magma_schema_prop *q = &root->prop[i];
        magma_param *p = &t->param[t->n_param++];
        *p = (magma_param){.name = q->name, .len = q->len, .req = q->required ? (int32_t)t->n_required++ : -1,
                           .schema = q->schema};
        if (p->len > MAGMA_TOOL_MAX_NAME) {
            magma_errf(err, err_len, "parameter name longer than %d bytes", MAGMA_TOOL_MAX_NAME);
            return -1;
        }
        if (magma_schema_types(q->schema, budget, &p->types, why, sizeof why) != 0) {
            magma_errf(err, err_len, "tool '%s', parameter '%s': %s", t->name, p->name, why);
            return -1;
        }
    }
    return 0;
}

// The converter's grammar parsed, and each value's rule followed by the delimiter its parameter
// closes with, as qwen3-coder.cpp's xml-arg rule writes it.
static int parse_rules(magma_tools *t, char *err, size_t err_len) {
    char why[384];
    if (!t->grammar.n) return 0;
    if (magma_bytes_put(&t->grammar, "", 1) != 0) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    t->grammar.n--;  // a NUL after the text
    if (!(t->gbnf = magma_grammar_parse(t->grammar.p, why, sizeof why))) {
        magma_errf(err, err_len, "failed to parse grammar: %s", why);
        return -1;
    }
    for (uint32_t i = 0; i < t->n; i++) {
        for (uint32_t j = 0; j < t->tool[i].n_param; j++) {
            magma_param *p = &t->tool[i].param[j];
            if (!p->start) continue;
            const int64_t start = magma_grammar_rule(t->gbnf, p->start, strlen(p->start));
            const int64_t rule = start < 0 ? -1 : magma_grammar_then(t->gbnf, (uint32_t)start, DELIM, DELIM_N);
            if (rule < 0) {
                magma_errf(err, err_len, start < 0 ? "the grammar has no rule '%s'" : "out of memory", p->start);
                return -1;
            }
            p->rule = (uint32_t)rule;
        }
    }
    return 0;
}

// Qwen4: the rules of the values that cannot be strings, one converter for the request as
// upstream's build_grammar, after every tool is read as upstream reads them all first. The
// converter's messages go as they are, as upstream's.
static int convert_schemas(magma_tools *t, magma_schema_budget *budget, char *err, size_t err_len) {
    magma_gbnf_conv *c = magma_gbnf_conv_new();
    if (!c) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    int rc = 0;
    for (uint32_t i = 0; i < t->n && !rc; i++) {
        for (uint32_t j = 0; j < t->tool[i].n_param && !rc; j++) {
            magma_param *p = &t->tool[i].param[j];
            if (p->types & MAGMA_TY_STRING) continue;  // xml-arg-string, upstream converts none
            char name[48];
            snprintf(name, sizeof name, "tool-%u-arg-%u-schema", i, j);
            const char *start = magma_gbnf_conv_add(c, name, p->schema, budget, err, err_len);
            if (start && !(p->start = strdup(start))) magma_errf(err, err_len, "out of memory");
            rc = p->start ? 0 : -1;
        }
    }
    if (!rc) rc = magma_gbnf_conv_finish(c, &t->grammar, &t->warnings, err, err_len);
    magma_gbnf_conv_free(c);
    return rc;
}

static int read_tool(magma_chat_kind kind, const magma_json *fn, magma_tool *t, magma_schema_budget *budget,
                     char *err, size_t err_len) {
    const magma_json *name = magma_json_get(fn, "name");
    if (!name || name->type != MAGMA_J_STRING) {
        magma_errf(err, err_len, "a tool's function has no name");
        return -1;
    }
    if (name->str.len > MAGMA_TOOL_MAX_NAME) {
        magma_errf(err, err_len, "tool name longer than %d bytes", MAGMA_TOOL_MAX_NAME);
        return -1;
    }
    t->name = name->str.s;
    t->len = name->str.len;
    if (kind == MAGMA_CHAT_QWEN4) return read_tool_schema(fn, t, budget, err, err_len);
    const magma_json *params = magma_json_get(fn, "parameters");
    const magma_json *props = params ? magma_json_get(params, "properties") : NULL;
    if (!props || props->type != MAGMA_J_OBJECT || !props->obj.n) return 0;
    if (props->obj.n > MAGMA_TOOL_MAX_PARAMS) {
        magma_errf(err, err_len, "tool '%s': more than %d parameters", t->name, MAGMA_TOOL_MAX_PARAMS);
        return -1;
    }
    t->param = calloc(props->obj.n, sizeof *t->param);
    if (!t->param) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    const magma_json *req = magma_json_get(params, "required");
    for (size_t i = 0; i < props->obj.n; i++) {
        magma_param *p = &t->param[t->n_param++];
        if (read_param(props->obj.k[i], props->obj.v[i], p, err, err_len) != 0) return -1;
        for (size_t r = 0; req && req->type == MAGMA_J_ARRAY && r < req->arr.n; r++) {
            const magma_json *q = req->arr.v[r];
            if (q->type == MAGMA_J_STRING && q->str.len == p->len && memcmp(q->str.s, p->name, p->len) == 0) {
                p->req = (int32_t)t->n_required++;
                break;
            }
        }
    }
    return 0;
}

static int tools_read(magma_chat_kind kind, const magma_json *tools, magma_tools *t, int full, char *err,
                      size_t err_len) {
    *t = (magma_tools){.parallel = 1};
    if (!tools || tools->type == MAGMA_J_NULL) return 0;
    if (tools->type != MAGMA_J_ARRAY) {
        magma_errf(err, err_len, "'tools' is not an array");
        return -1;
    }
    if (!tools->arr.n) return 0;
    t->tool = calloc(tools->arr.n, sizeof *t->tool);
    if (!t->tool) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    magma_schema_budget budget = {MAGMA_SCHEMA_NODES, MAGMA_SCHEMA_STEPS};
    for (size_t i = 0; i < tools->arr.n; i++) {
        const magma_json *e = tools->arr.v[i];
        const magma_json *fn = magma_json_get(e, "function");
        if (!magma_json_is_string(magma_json_get(e, "type"), "function") || !fn) continue;
        if (fn->type != MAGMA_J_OBJECT || read_tool(kind, fn, &t->tool[t->n++], &budget, err, err_len) != 0) {
            if (fn->type != MAGMA_J_OBJECT) magma_errf(err, err_len, "a tool's function is not an object");
            magma_tools_free(t);
            return -1;
        }
    }
    if (kind == MAGMA_CHAT_QWEN4 && (convert_schemas(t, &budget, err, err_len) != 0 ||
                                     (full && parse_rules(t, err, err_len) != 0))) {
        magma_tools_free(t);
        return -1;
    }
    return 0;
}

int magma_tools_read(magma_chat_kind kind, const magma_json *tools, magma_tools *t, char *err, size_t err_len) {
    return tools_read(kind, tools, t, 1, err, err_len);
}

int magma_tools_read_unguarded(magma_chat_kind kind, const magma_json *tools, magma_tools *t, char *err,
                               size_t err_len) {
    return tools_read(kind, tools, t, 0, err, err_len);
}

void magma_tools_free(magma_tools *t) {
    for (uint32_t i = 0; i < t->n; i++) {
        for (uint32_t j = 0; j < t->tool[i].n_param; j++) free(t->tool[i].param[j].start);
        free(t->tool[i].param);
        magma_schema_free(t->tool[i].doc);
    }
    free(t->tool);
    magma_bytes_free(&t->grammar);
    magma_bytes_free(&t->warnings);
    magma_grammar_free(t->gbnf);
    *t = (magma_tools){0};
}

// ---- the grammar ----

enum { PH_LIT, PH_FUNC, PH_ARG, PH_STR, PH_PRIM, PH_GBNF, PH_SPACE };
enum { PR_START, PR_MINUS, PR_ZERO, PR_INT, PR_DOT, PR_FRAC, PR_E, PR_ESIGN, PR_EZERO, PR_EINT };
enum { SP_START, SP_BLANK, SP_NL1, SP_NL2, SP_TABS };

static const char LIT_OPEN[] = "<tool_call>\n";
static const char LIT_CLOSE[] = "</tool_call>";
static const char LIT_FN_END[] = "</function>\n";
static const char LIT_TRUE[] = "true" DELIM;
static const char LIT_FALSE[] = "false" DELIM;
static const char LIT_NULL[] = "null" DELIM;
static const char LIT_NL[] = "\n";

static void enter_lit(magma_tc *g, const char *lit, uint32_t n, uint32_t pos, uint8_t next) {
    g->phase = PH_LIT;
    g->lit = lit;
    g->lit_n = n;
    g->lit_pos = pos;
    g->next = next;
}

static void enter(magma_tc *g, uint8_t phase) {
    g->phase = phase;
    g->n = 0;
    g->sp = SP_START;
    g->sp_n = 0;
}

void magma_tc_start(magma_tc *g, const magma_tools *t, int tags) {
    memset(g, 0, sizeof *g);
    g->t = t;
    g->tags = tags != 0;
    g->tool = g->param = -1;
    enter_lit(g, LIT_OPEN, sizeof LIT_OPEN - 1, 0, PH_FUNC);
}

int magma_tc_done(const magma_tc *g) { return g->phase == PH_SPACE; }

// Whether buf[0..n) is a prefix of a b c: -1 no, 0 a proper prefix, 1 the whole.
static int match3(const char *buf, uint32_t n, const char *a, const char *b, size_t bn, const char *c) {
    const size_t an = strlen(a), cn = strlen(c);
    if (n > an + bn + cn) return -1;
    for (uint32_t i = 0; i < n; i++) {
        const char want = i < an ? a[i] : i < an + bn ? b[i - an] : c[i - an - bn];
        if (buf[i] != want) return -1;
    }
    return n == an + bn + cn;
}

static int popcount64(uint64_t v) { return __builtin_popcountll(v); }

// A parameter opener may come now: the required ones (in permute order or in sequence) until all
// are given, then the optional ones.
static int param_allowed(const magma_tc *g, const magma_tool *t, const magma_param *p) {
    const int all = popcount64(g->seen) == (int)t->n_required;
    if (p->req < 0) return all;
    if (all || (g->seen >> p->req & 1)) return 0;
    const int permute = t->n_required >= 2 && t->n_required <= 6;
    return permute || p->req == popcount64(g->seen);
}

static int step(magma_tc *g, uint8_t c) {
    const magma_tools *ts = g->t;
    switch (g->phase) {
    case PH_LIT:
        if ((uint8_t)g->lit[g->lit_pos] != c) return -1;
        if (++g->lit_pos < g->lit_n) return 0;
        enter(g, g->next);
        return 0;
    case PH_FUNC: {
        if (g->n == sizeof g->buf) return -1;
        g->buf[g->n++] = (char)c;
        int any = 0;
        for (uint32_t i = 0; i < ts->n; i++) {
            const int m = match3(g->buf, g->n, "<function=", ts->tool[i].name, ts->tool[i].len, ">\n");
            if (m == 1) {
                g->tool = (int32_t)i;
                g->seen = 0;
                g->phase = PH_ARG;
                g->n = 0;
                return 0;
            }
            any |= m == 0;
        }
        return any ? 0 : -1;
    }
    case PH_ARG: {
        if (g->n == sizeof g->buf) return -1;
        g->buf[g->n++] = (char)c;
        const magma_tool *t = &ts->tool[g->tool];
        int any = 0;
        for (uint32_t j = 0; j < t->n_param; j++) {
            const magma_param *p = &t->param[j];
            if (!param_allowed(g, t, p)) continue;
            // Qwen4 (llama.cpp d9fdc03): the opener ends at ">"; a string's rule follows at once (its
            // value may begin with the "\n" or be empty before the delimiter), any other value
            // follows a literal "\n"
            const int m = match3(g->buf, g->n, "<parameter=", p->name, p->len, g->tags ? ">" : ">\n");
            if (m == 1) {
                g->param = (int32_t)j;
                if (p->req >= 0) g->seen |= 1ull << p->req;
                const uint8_t next = p->types & MAGMA_TY_STRING ? PH_STR : p->start ? PH_GBNF : PH_PRIM;
                if (next == PH_GBNF && (!ts->gbnf || magma_grammar_start(ts->gbnf, p->rule, &g->gp) != 0)) return -1;
                g->prim = PR_START;
                g->delim = 0;
                g->u = (magma_utf8){0};
                g->digits = 0;
                if (g->tags && next != PH_STR) {
                    enter_lit(g, LIT_NL, sizeof LIT_NL - 1, 0, next);
                } else {
                    g->phase = next;
                }
                return 0;
            }
            any |= m == 0;
        }
        if (popcount64(g->seen) == (int)t->n_required) {
            const int m = match3(g->buf, g->n, LIT_FN_END, "", 0, "");
            if (m == 1) {
                enter_lit(g, LIT_CLOSE, sizeof LIT_CLOSE - 1, 0, PH_SPACE);
                return 0;
            }
            any |= m == 0;
        }
        return any ? 0 : -1;
    }
    case PH_STR: {
        // llama.cpp's grammar matches code points (magma_utf8): one an overlong sequence gives
        // counts as the character it encodes
        uint32_t cp;
        const int r = magma_utf8_byte(&g->u, c, &cp);
        if (r <= 0) return r;
        // the shortest text up to and including the delimiter (KMP: only "\n" overlaps itself)
        if (cp == (uint8_t)DELIM[g->delim]) {
            g->delim++;
        } else {
            g->delim = cp == '\n' ? 1 : 0;
        }
        if (g->delim == DELIM_N) {
            g->phase = PH_ARG;
            g->n = 0;
        }
        return 0;
    }
    case PH_PRIM: {
        const unsigned ty = ts->tool[g->tool].param[g->param].types;
        const int num = (ty & MAGMA_TY_NUMBER) != 0, intg = (ty & (MAGMA_TY_INTEGER | MAGMA_TY_NUMBER)) != 0;
        const int digit = c >= '0' && c <= '9';
        switch (g->prim) {
        case PR_START:
            if (c == 't' && (ty & MAGMA_TY_BOOLEAN)) {
                enter_lit(g, LIT_TRUE, sizeof LIT_TRUE - 1, 1, PH_ARG);
                return 0;
            }
            if (c == 'f' && (ty & MAGMA_TY_BOOLEAN)) {
                enter_lit(g, LIT_FALSE, sizeof LIT_FALSE - 1, 1, PH_ARG);
                return 0;
            }
            if (c == 'n' && (ty & MAGMA_TY_NULL)) {
                enter_lit(g, LIT_NULL, sizeof LIT_NULL - 1, 1, PH_ARG);
                return 0;
            }
            if (!intg) return -1;
            if (c == '-') {
                g->prim = PR_MINUS;
                return 0;
            }
            /* fall through */
        case PR_MINUS:
        case PR_E:
        case PR_ESIGN:
            if (g->prim == PR_E && (c == '-' || c == '+')) {
                g->prim = PR_ESIGN;
                return 0;
            }
            if (!digit) return -1;
            g->digits = 1;
            g->prim = g->prim == PR_E || g->prim == PR_ESIGN ? (c == '0' ? PR_EZERO : PR_EINT)
                                                             : (c == '0' ? PR_ZERO : PR_INT);
            return 0;
        case PR_DOT:
            if (!digit) return -1;
            g->digits = 1;
            g->prim = PR_FRAC;
            return 0;
        case PR_INT:
        case PR_FRAC:
        case PR_EINT:
            if (digit) return g->digits++ < 16 ? 0 : -1;
            /* fall through */
        case PR_ZERO:
        case PR_EZERO:
            if (c == '\n') {
                enter_lit(g, DELIM, DELIM_N, 1, PH_ARG);
                return 0;
            }
            if (num && c == '.' && (g->prim == PR_ZERO || g->prim == PR_INT)) {
                g->prim = PR_DOT;
                return 0;
            }
            if (num && (c == 'e' || c == 'E') && g->prim != PR_EZERO && g->prim != PR_EINT) {
                g->prim = PR_E;
                return 0;
            }
            return -1;
        }
        return -1;
    }
    case PH_GBNF: {
        const int r = magma_grammar_byte(ts->gbnf, &g->gp, c);
        if (r == 1) {
            g->phase = PH_ARG;  // the delimiter's end: what could still continue the value is dropped
            g->n = 0;
        }
        return r < 0 ? -1 : 0;
    }
    case PH_SPACE:
        // "" | " " | "\n"{1,2} [ \t]{0,20}, then another call or the end
        if (c == '<' && ts->parallel && !g->tags) {
            enter_lit(g, LIT_OPEN, sizeof LIT_OPEN - 1, 1, PH_FUNC);
            return 0;
        }
        if (c == '\n' && (g->sp == SP_START || g->sp == SP_NL1)) {
            g->sp = g->sp == SP_START ? SP_NL1 : SP_NL2;
            return 0;
        }
        if (c == ' ' && g->sp == SP_START) {
            g->sp = SP_BLANK;
            return 0;
        }
        if ((c == ' ' || c == '\t') && g->sp >= SP_NL1 && g->sp_n < 20) {
            g->sp = SP_TABS;
            g->sp_n++;
            return 0;
        }
        return -1;
    }
    return -1;
}

// Upstream's token rules (Qwen4): <tool_call> opens a call and </tool_call> closes it only as those
// tokens, and char rules never match them, except a string value's, which allows them by name and
// starts its delimiter afresh (gbnf_ac_grammar's fallback). 1 the token is taken, -1 refused, 0 the
// piece is text.
static int token_rule(magma_tc *g, int tag) {
    const int opaque = tag == MAGMA_TAG_TOOL_CALL || tag == MAGMA_TAG_TOOL_CALL_END;
    const int due = g->phase == PH_LIT && (g->lit == LIT_OPEN || g->lit == LIT_CLOSE) && g->lit_pos == 0;
    if (!opaque && !due) return 0;
    if (due && g->lit == LIT_OPEN && tag == MAGMA_TAG_TOOL_CALL) {
        g->lit_pos = sizeof LIT_OPEN - 2;  // its "\n" is due
        return 1;
    }
    if (due && g->lit == LIT_CLOSE && tag == MAGMA_TAG_TOOL_CALL_END) {
        enter(g, PH_SPACE);
        return 1;
    }
    if (g->phase == PH_SPACE && tag == MAGMA_TAG_TOOL_CALL && g->t->parallel) {
        enter_lit(g, LIT_OPEN, sizeof LIT_OPEN - 1, sizeof LIT_OPEN - 2, PH_FUNC);
        return 1;
    }
    if (g->phase == PH_STR && opaque && !g->u.n) {
        g->delim = 0;
        return 1;
    }
    return -1;
}

// A value's piece is decoded on its own, and may end inside a code point only where the stacks
// admit one it could become (llama_grammar_reject_candidates).
static int feed(magma_tc *g, const uint8_t *s, size_t n, int tag) {
    const uint8_t *nul = memchr(s, 0, n);
    if (nul) n = (size_t)(nul - s);
    if (g->tags) {
        const int r = token_rule(g, tag);
        if (r) return r > 0 ? 0 : -1;
    }
    magma_utf8_piece(&g->u);
    if (g->phase == PH_GBNF) magma_utf8_piece(&g->gp.u);
    for (size_t i = 0; i < n; i++)
        if (step(g, s[i]) != 0) return -1;
    if (!magma_utf8_end_ok(&g->u)) return -1;  // a string's stacks all admit the rest
    return g->phase != PH_GBNF || magma_grammar_end_ok(g->t->gbnf, &g->gp) ? 0 : -1;
}

static int scan(magma_utf8 *u, const uint8_t *s, size_t n) {
    uint32_t cp;
    magma_utf8_piece(u);
    for (size_t i = 0; i < n && s[i]; i++)
        if (magma_utf8_byte(u, s[i], &cp) < 0) return -1;
    return 0;
}

int magma_tc_scan(magma_tc *g, const uint8_t *s, size_t n) { return scan(&g->u, s, n); }

int magma_tc_scan_allows(const magma_tc *g, const uint8_t *s, size_t n) {
    magma_utf8 u = g->u;
    return scan(&u, s, n);
}

int magma_tc_feed(magma_tc *g, const uint8_t *s, size_t n, int tag) {
    if (feed(g, s, n, tag) != 0) return -1;
    magma_grammar *gb = g->t->gbnf;
    if (!gb) return 0;
    if (g->phase == PH_GBNF) return magma_grammar_keep(gb, &g->gp);
    magma_grammar_reset(gb, 0);
    return 0;
}

int magma_tc_allows(const magma_tc *g, const uint8_t *s, size_t n, int tag) {
    magma_grammar *gb = g->t->gbnf;
    const size_t mark = gb ? magma_grammar_mark(gb) : 0;
    magma_tc copy = *g;
    const int ok = feed(&copy, s, n, tag) == 0;
    if (gb) magma_grammar_reset(gb, mark);
    return ok;
}

// ---- the parse ----

enum { R_OK, R_FAIL, R_MORE, R_BAD, R_OOM, R_DEEP };

typedef struct {
    const uint8_t *s;
    size_t n;
    const magma_tools *t;
    int q4;              // Qwen4's format
    const uint8_t *tag;  // Qwen4: the tags' tokens, per byte (MAGMA_TAG_*); NULL when none
    int complete;        // Qwen4: the reply is finished (COMMON_PEG_PARSE_FLAG_COMPLETE)
} pctx;

static const uint8_t TAG_LEN[] = {0, 11, 12, 7, 8};

static int tag_at(const pctx *x, size_t pos) { return x->tag && pos < x->n ? x->tag[pos] : MAGMA_TAG_NONE; }

// The token parser on a tag: past its piece, R_MORE at the end of the text (lenient), else R_FAIL.
static int tok(const pctx *x, size_t *pos, int want) {
    if (*pos >= x->n) return R_MORE;
    if (tag_at(x, *pos) != want) return R_FAIL;
    *pos = *pos + TAG_LEN[want] < x->n ? *pos + TAG_LEN[want] : x->n;
    return R_OK;
}

// One code point at s[i], as common_parse_utf8_codepoint: 0 whole, 1 cut by the end, 2 invalid;
// *len the bytes it takes.
static int cp_at(const uint8_t *s, size_t n, size_t i, size_t *len) {
    const uint8_t c = s[i];
    *len = 1;
    if (c < 0x80) return 0;
    if (!(c & 0x40)) return 2;
    const size_t want = !(c & 0x20) ? 2 : !(c & 0x10) ? 3 : !(c & 0x08) ? 4 : 0;
    if (!want) return 2;
    for (size_t k = 1; k < want; k++) {
        *len = k;
        if (i + k >= n) return 1;
        if ((s[i + k] & 0xC0) != 0x80) return 2;
    }
    *len = want;
    return 0;
}

enum { U_FOUND, U_PARTIAL, U_MORE };

// A delimiter is text in which the bytes 1 to 4 stand for those tags' tokens (MAGMA_TAG_*).
static unsigned delim_tokens(const char *const *delims, size_t nd) {
    unsigned set = 0;
    for (size_t d = 0; d < nd; d++)
        for (const char *c = delims[d]; *c; c++)
            if ((uint8_t)*c <= MAGMA_TAG_THINK_END) set |= 1u << (uint8_t)*c;
    return set;
}

// common_trie::next: the token of a tag in set as one symbol (its tag returned), else one code
// point (0 returned, cp_at's status in *st); *len the bytes it takes.
static int symbol_at(const pctx *x, size_t pos, unsigned set, size_t *len, int *st) {
    const int t = tag_at(x, pos);
    if (t && (set >> t & 1)) {
        *len = pos + TAG_LEN[t] < x->n ? TAG_LEN[t] : x->n - pos;
        *st = 0;
        return t;
    }
    *st = cp_at(x->s, x->n, pos, len);
    return 0;
}

// common_trie::check_at for one delimiter: 1 whole at pos; 0 when the text ends, or stops
// decoding, inside it; -1 not there.
static int delim_at(const pctx *x, size_t pos, const char *d, unsigned set) {
    size_t i = 0;
    while (pos < x->n) {
        size_t len;
        int st;
        const int t = symbol_at(x, pos, set, &len, &st);
        if (st) break;
        const uint8_t want = (uint8_t)d[i];
        if (t ? want != t : want <= MAGMA_TAG_THINK_END || len != 1 || x->s[pos] != want) return -1;
        pos += len;
        if (!d[++i]) return 1;
    }
    return i ? 0 : -1;
}

// llama.cpp's until in lenient mode: scans symbols from pos for the first delimiter, whole
// (U_FOUND) or cut by the end (U_PARTIAL, never on a complete Qwen4 reply, where such a tail is
// text); else U_MORE, the end before a cut character.
static int until(const pctx *x, size_t pos, const char *const *delims, size_t nd, size_t *end) {
    const unsigned set = delim_tokens(delims, nd);
    size_t last = pos;
    while (pos < x->n) {
        size_t len;
        int st;
        symbol_at(x, pos, set, &len, &st);
        if (st == 1) break;
        if (st == 0) {
            int partial = 0;
            for (size_t d = 0; d < nd; d++) {
                const int m = delim_at(x, pos, delims[d], set);
                if (m == 1) {
                    *end = pos;
                    return U_FOUND;
                }
                partial |= m == 0;
            }
            if (partial && !(x->q4 && x->complete)) {
                *end = pos;
                return U_PARTIAL;
            }
        }
        pos += len;
        last = pos;
    }
    *end = last;
    return U_MORE;
}

// Appends s[a..b) with each invalid sequence as U+FFFD (sanitized_text); returns whether any was.
static int put_sanitized(magma_bytes *o, const uint8_t *s, size_t a, size_t b, int *oom) {
    int bad = 0;
    size_t from = a;  // the first byte not written yet
    while (a < b) {
        size_t len;
        const int st = cp_at(s, b, a, &len);
        if (st != 0) {
            bad = 1;
            if (o && (magma_bytes_put(o, s + from, a - from) || magma_bytes_put(o, "\xEF\xBF\xBD", 3))) *oom = 1;
            if (st == 1) len = b - a;  // its bad byte lies at b, where the scan stopped
            from = a + len;
        }
        a += len;
    }
    if (o && magma_bytes_put(o, s + from, a - from)) *oom = 1;
    return bad;
}

// until from pos, its text [pos, end) sanitized into o, which holds nothing else. With a scan s
// of a shorter text from pos with the same delimiters, it resumes at s->to with o's first s->len
// bytes kept: every delimiter missed a whole symbol before s->to, a verdict more text does not
// change, and s->to starts a symbol, so the sanitized text splits there too.
static int until_put(const pctx *x, size_t pos, const char *const *delims, size_t nd, size_t *end, magma_bytes *o,
                     magma_reply_scan *s, int *oom) {
    size_t at = pos;
    o->n = 0;
    if (s && s->on && s->from == pos && s->delims == delims && s->to <= x->n) {
        o->n = s->len;
        at = s->to;
    }
    const int u = until(x, at, delims, nd, end);
    put_sanitized(o, x->s, at, *end, oom);
    if (s) *s = (magma_reply_scan){pos, *end, o->n, delims, !*oom};
    return u;
}

static int lit(const pctx *x, size_t *pos, const char *l, size_t ln) {
    const size_t rest = x->n - *pos;
    if (rest >= ln) {
        if (memcmp(x->s + *pos, l, ln) != 0) return R_FAIL;
        *pos += ln;
        return R_OK;
    }
    if (memcmp(x->s + *pos, l, rest) != 0) return R_FAIL;
    *pos = x->n;
    return R_MORE;
}

static size_t skip_space(const pctx *x, size_t pos) {
    while (pos < x->n && isspace(x->s[pos])) pos++;
    return pos;
}

typedef struct {
    magma_call c;
    uint32_t count;  // arguments written
    int quote;       // a string value's closing quote is due
    int oom;
} callbuf;

static void put(callbuf *b, const void *p, size_t n) {
    if (magma_bytes_put(&b->c.args, p, n)) b->oom = 1;
}

static void put_arg_name(callbuf *b, const uint8_t *s, size_t n) {
    while (n && isspace(s[0])) s++, n--;
    while (n && isspace(s[n - 1])) n--;
    if (b->count++) put(b, ",", 1);
    put(b, "\"", 1);
    if (magma_json_escape(&b->c.args, (const char *)s, n)) b->oom = 1;
    put(b, "\":", 2);
}

static int json_number(const uint8_t *s, size_t n) {
    size_t i = 0;
    if (i < n && s[i] == '-') i++;
    if (i < n && s[i] == '0') {
        i++;
    } else {
        if (i >= n || s[i] < '1' || s[i] > '9') return 0;
        while (i < n && isdigit(s[i])) i++;
    }
    if (i < n && s[i] == '.') {
        if (++i >= n || !isdigit(s[i])) return 0;
        while (i < n && isdigit(s[i])) i++;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        if (++i < n && (s[i] == '+' || s[i] == '-')) i++;
        if (i >= n || !isdigit(s[i])) return 0;
        while (i < n && isdigit(s[i])) i++;
    }
    return i == n;
}

static int is_word(const uint8_t *s, size_t n, const char *w) { return n == strlen(w) && memcmp(s, w, n) == 0; }

static int string_value(const pctx *x, size_t *pos, callbuf *b) {
    size_t e;
    const int u = until(x, *pos, (const char *const[]){DELIM}, 1, &e);
    magma_bytes clean = {0};
    if (put_sanitized(x->q4 ? &clean : NULL, x->s, *pos, e, &b->oom) && !x->q4) {
        return R_BAD;  // PrismML's mapper dumps the raw text, and nlohmann's dump throws on it
    }
    if (!b->quote) put(b, "\"", 1);
    b->quote = 1;
    // upstream's mapper escapes the sanitized text
    const int bad = x->q4 ? magma_json_escape(&b->c.args, clean.p ? clean.p : "", clean.n)
                          : magma_json_escape(&b->c.args, (const char *)x->s + *pos, e - *pos);
    magma_bytes_free(&clean);
    if (bad) b->oom = 1;
    if (u != U_FOUND) {
        *pos = x->n;
        return R_MORE;
    }
    put(b, "\"", 1);  // arg_close
    b->quote = 0;
    *pos = e + DELIM_N;
    return R_OK;
}

// ---- Qwen4's JSON values: upstream's json() and its parts (common/peg-parser.cpp) ----
// Lenient, as the chat parse always is: each returns R_OK with *pos past the value, R_MORE with
// *pos where its node ends when the text ends inside it, R_FAIL leaving *pos, or R_DEEP. Only the
// text's bytes count; a tag's token reads as its piece, as upstream's literals read it.

// RULE_RECURSIVE_LIMIT: a rule entered this many times inside itself throws "input is nested more
// than 64 levels deep" (common_peg_recursion_error), which nothing in the chat parse catches.
#define JSON_NEST 64

typedef struct {
    int value, object, array;  // the rules json-value, json-object and json-array entered, not left
} jnest;

static int jvalue(const pctx *x, size_t *pos, jnest *d);

// The chars parser on an ASCII class, from min to max (-1 unbounded) code points: a code point the
// text cuts short counts as its end.
static int jchars(const pctx *x, size_t *pos, const char *set, int min, int max) {
    size_t p = *pos;
    for (int k = 0; max < 0 || k < max; k++) {
        size_t len;
        const int st = p < x->n ? cp_at(x->s, x->n, p, &len) : 1;
        if (st == 1 && k < min) {
            *pos = p;
            return R_MORE;
        }
        if (st == 2 && k < min) return R_FAIL;
        if (st || len != 1 || !memchr(set, x->s[p], strlen(set))) {
            if (k < min) return p >= x->n ? (*pos = p, R_MORE) : R_FAIL;
            break;
        }
        p++;
    }
    *pos = p;
    return R_OK;
}

// json_number: -? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)? !([0-9.eE+-]); an optional
// part is a repetition, which at the text's end matches nothing.
static int jnumber(const pctx *x, size_t *pos) {
    size_t p = *pos;
    int r;
    if (p < x->n && x->s[p] == '-') p++;
    if (p >= x->n) {
        *pos = p;
        return R_MORE;
    }
    if (x->s[p] == '0') {
        p++;
    } else if ((r = jchars(x, &p, "123456789", 1, 1)) != R_OK) {
        if (r == R_MORE) *pos = p;
        return r;
    } else {
        jchars(x, &p, "0123456789", 0, -1);
    }
    if (p < x->n && x->s[p] == '.') {
        size_t f = p + 1;
        r = jchars(x, &f, "0123456789", 1, -1);
        if (r == R_MORE) {
            *pos = f;
            return r;
        }
        if (r == R_OK) p = f;
    }
    if (p < x->n && (x->s[p] == 'e' || x->s[p] == 'E')) {
        size_t f = p + 1;
        r = f < x->n ? jchars(x, &f, "+-", 1, 1) : R_FAIL;
        if (r == R_MORE) {
            *pos = f;
            return r;
        }
        r = jchars(x, &f, "0123456789", 1, -1);
        if (r == R_MORE) {
            *pos = f;
            return r;
        }
        if (r == R_OK) p = f;
    }
    size_t a = p;
    r = jchars(x, &a, "0123456789.eE+-", 1, 1);
    if (r == R_OK) return R_FAIL;  // the lookahead: a character that could extend the number
    *pos = p;
    return r == R_MORE ? R_MORE : R_OK;
}

// json_string: '"', string_content('"'), '"'. A cut escape or code point ends the node before it.
static int jstring(const pctx *x, size_t *pos) {
    size_t p = *pos;
    int r = lit(x, &p, "\"", 1);
    if (r != R_OK) {
        if (r == R_MORE) *pos = p;
        return r;
    }
    while (p < x->n) {
        const uint8_t c = x->s[p];
        if (c == '"') {
            *pos = p + 1;
            return R_OK;
        }
        if (c == '\\') {
            const size_t save = p++;
            if (p < x->n && strchr("\"\\/bfnrt", x->s[p]) && x->s[p]) {
                p++;
                continue;
            }
            if (p < x->n && x->s[p] != 'u') return R_FAIL;
            for (int k = 0; k < 5 && p < x->n; k++, p++)
                if (k && !isxdigit(x->s[p])) return R_FAIL;
            if (p - save == 6) continue;
            *pos = save;
            return R_MORE;
        }
        size_t len;
        const int st = cp_at(x->s, x->n, p, &len);
        if (st == 1) break;
        if (st == 2) return R_FAIL;
        p += len;
    }
    *pos = p;
    return R_MORE;
}

// "{" ws ("}" | member (ws "," ws member)* ws "}") or "[" ws ("]" | value (ws "," ws value)* ws "]"),
// member being json_string ws ":" ws json().
static int jmember(const pctx *x, size_t *pos, jnest *d) {
    size_t p = *pos;
    int r = jstring(x, &p);
    if (r == R_OK) {
        p = skip_space(x, p);
        r = lit(x, &p, ":", 1);
    }
    if (r == R_OK) {
        p = skip_space(x, p);
        r = jvalue(x, &p, d);
    }
    if (r == R_OK || r == R_MORE) *pos = p;
    return r;
}

static int jlist(const pctx *x, size_t *pos, jnest *d, int obj) {
    size_t p = *pos;
    int r = lit(x, &p, obj ? "{" : "[", 1);
    if (r != R_OK) {
        if (r == R_MORE) *pos = p;
        return r;
    }
    p = skip_space(x, p);
    r = lit(x, &p, obj ? "}" : "]", 1);
    if (r == R_FAIL) r = obj ? jmember(x, &p, d) : jvalue(x, &p, d);
    else goto out;
    while (r == R_OK && p < x->n) {  // a repetition stops at the text's end, matched
        size_t q = skip_space(x, p);
        int rr = lit(x, &q, ",", 1);
        if (rr == R_OK) {
            q = skip_space(x, q);
            rr = obj ? jmember(x, &q, d) : jvalue(x, &q, d);
        }
        if (rr == R_FAIL) break;
        r = rr;
        p = q;
    }
    if (r == R_OK) {
        p = skip_space(x, p);
        r = lit(x, &p, obj ? "}" : "]", 1);
    }
out:
    if (r == R_OK || r == R_MORE) *pos = p;
    return r;
}

static int jrule(int *depth) { return *depth >= JSON_NEST ? R_DEEP : (++*depth, R_OK); }

static int jobject(const pctx *x, size_t *pos, jnest *d) {
    int r = jrule(&d->object);
    if (r != R_OK) return r;
    r = jlist(x, pos, d, 1);
    d->object--;
    return r;
}

static int jarray(const pctx *x, size_t *pos, jnest *d) {
    int r = jrule(&d->array);
    if (r != R_OK) return r;
    r = jlist(x, pos, d, 0);
    d->array--;
    return r;
}

static int jword(const pctx *x, size_t *pos, const char *w) {
    size_t p = *pos;
    const int r = lit(x, &p, w, strlen(w));
    if (r != R_FAIL) *pos = p;
    return r;
}

// json(): the first of object, array, string, number, true or false, null that does not fail.
static int jvalue(const pctx *x, size_t *pos, jnest *d) {
    int r = jrule(&d->value);
    if (r != R_OK) return r;
    r = jobject(x, pos, d);
    if (r == R_FAIL) r = jarray(x, pos, d);
    if (r == R_FAIL) r = jstring(x, pos);
    if (r == R_FAIL) r = jnumber(x, pos);
    if (r == R_FAIL) r = jword(x, pos, "true");
    if (r == R_FAIL) r = jword(x, pos, "false");
    if (r == R_FAIL) r = jword(x, pos, "null");
    d->value--;
    return r;
}

// The mapper's value text through normalize_quotes_to_json: on JSON it only escapes the control
// characters inside strings (its single quotes and Python literals cannot occur outside them).
static void put_json(callbuf *b, const uint8_t *s, size_t n) {
    int in_str = 0;
    size_t run = 0;
    for (size_t i = 0; i < n; i++) {
        if (in_str && s[i] == '\\' && i + 1 < n) {
            i++;
        } else if (in_str && s[i] < 0x20) {
            put(b, s + run, i - run);
            if (magma_json_escape(&b->c.args, (const char *)s + i, 1)) b->oom = 1;
            run = i + 1;
        } else if (s[i] == '"') {
            in_str = !in_str;
        }
    }
    put(b, s + run, n - run);
}

// Qwen4's string value at *pos, just past the opener's ">" (llama.cpp d9fdc03): arg_lead, then the
// raw string. The lead peeks at the delimiter (an empty string written with one "\n"), else takes
// one "\n", else nothing; a text that ends inside the peek waits before the string's node opens.
static int q4_string(const pctx *x, size_t *pos, callbuf *b) {
    size_t q = *pos;
    const int r = lit(x, &q, DELIM, DELIM_N);
    if (r == R_MORE) {
        *pos = x->n;
        return R_MORE;
    }
    q = *pos;
    if (r == R_FAIL && lit(x, &q, "\n", 1) != R_OK) q = *pos;  // a text left here holds a byte
    *pos = q;
    return string_value(x, pos, b);
}

// Qwen4's value of a parameter with a type other than string, the text at *pos, just past the
// opener's ">". Without string: a literal "\n", tool_arg_json_value(json()) then the argument's
// close, whatever the schema's types (the grammar holds those). With string: atomic("\n", the JSON
// alternatives of its types, then the close) before the string, so while that could still match
// nothing of it shows (the atomic drops its nodes).
static int q4_value(const pctx *x, size_t *pos, unsigned types, callbuf *b) {
    jnest d = {0};
    size_t e = *pos, c;
    int r = lit(x, &e, "\n", 1);
    if (r == R_MORE) {
        *pos = x->n;
        return R_MORE;
    }
    const size_t v = e;
    if (!(types & MAGMA_TY_STRING)) {
        if (r != R_OK) return r;
        r = jvalue(x, &e, &d);
        if (r == R_OK || r == R_MORE) put_json(b, x->s + v, e - v);
        if (r == R_OK) r = lit(x, &e, DELIM, DELIM_N);
        if (r == R_OK) *pos = e;
        if (r == R_MORE) *pos = x->n;
        return r;
    }
    if (r == R_OK) {
        r = R_FAIL;
        if (types & MAGMA_TY_OBJECT) r = jobject(x, &e, &d);
        if (r == R_FAIL && (types & MAGMA_TY_ARRAY)) r = jarray(x, &e, &d);
        if (r == R_FAIL && (types & (MAGMA_TY_INTEGER | MAGMA_TY_NUMBER))) r = jnumber(x, &e);
        if (r == R_FAIL && (types & MAGMA_TY_BOOLEAN)) r = jword(x, &e, "true");
        if (r == R_FAIL && (types & MAGMA_TY_BOOLEAN)) r = jword(x, &e, "false");
        if (r == R_FAIL && (types & MAGMA_TY_NULL)) r = jword(x, &e, "null");
        c = e;
        if (r == R_OK) r = lit(x, &c, DELIM, DELIM_N);
        if (r == R_OK) {
            put_json(b, x->s + v, e - v);
            *pos = c;
            return R_OK;
        }
        if (r == R_MORE) {
            *pos = x->n;
            return R_MORE;
        }
        if (r == R_DEEP) return r;
    }
    return q4_string(x, pos, b);  // the atomic failed: the raw string, from just past ">"
}

static int parse_arg(const pctx *x, size_t *pos, const magma_param *p, callbuf *b) {
    size_t q = *pos;
    int r = lit(x, &q, "<parameter=", 11);
    if (r != R_OK) return r;
    const size_t a = q;
    r = lit(x, &q, p->name, p->len);
    if (r == R_FAIL) return r;
    const size_t an = q - a;
    if (x->q4) {
        // upstream's tool_arg_open is atomic: no name before the whole "<parameter=NAME>"
        if (r == R_OK) r = lit(x, &q, ">", 1);
        if (r == R_OK) {
            b->quote = 0;
            put_arg_name(b, x->s + a, an);
        }
    } else {
        b->quote = 0;
        put_arg_name(b, x->s + a, an);
        if (r == R_OK) r = lit(x, &q, ">\n", 2);
    }
    if (r != R_OK) {
        *pos = q;
        return r;
    }
    if (x->q4 && p->types == MAGMA_TY_STRING) {
        r = q4_string(x, &q, b);
    } else if (p->types == MAGMA_TY_STRING) {
        r = string_value(x, &q, b);
    } else if (x->q4) {
        r = q4_value(x, &q, p->types, b);
    } else {
        size_t e;
        const int u = until(x, q, (const char *const[]){DELIM}, 1, &e);
        const uint8_t *v = x->s + q;
        const size_t vn = e - q;
        int raw = 0;
        if (u == U_FOUND) {
            raw = ((p->types & (MAGMA_TY_INTEGER | MAGMA_TY_NUMBER)) && json_number(v, vn)) ||
                  ((p->types & MAGMA_TY_BOOLEAN) && (is_word(v, vn, "true") || is_word(v, vn, "false"))) ||
                  ((p->types & MAGMA_TY_NULL) && is_word(v, vn, "null"));
        }
        if (raw) {
            put(b, v, vn);
            q = e + DELIM_N;
            r = R_OK;
        } else if (p->types & MAGMA_TY_STRING) {
            r = string_value(x, &q, b);
        } else if (u == U_FOUND) {
            r = R_FAIL;
        } else {
            put(b, v, vn);  // a value cut short, as far as read
            q = x->n;
            r = R_MORE;
        }
    }
    *pos = q;
    return r;
}

// Closes the braces left open outside strings, as the mapper's json_brace_depth.
static void close_braces(callbuf *b) {
    int depth = 0, in_str = 0, esc = 0;
    for (size_t i = 0; i < b->c.args.n; i++) {
        const char ch = b->c.args.p[i];
        if (esc) {
            esc = 0;
        } else if (ch == '\\' && in_str) {
            esc = 1;
        } else if (ch == '"') {
            in_str = !in_str;
        } else if (!in_str) {
            depth += ch == '{' ? 1 : ch == '}' ? -1 : 0;
        }
    }
    for (; depth > 0; depth--) put(b, "}", 1);
}

// One alternative of tool_choice. A matched name sets b->c.name, and so does a cut one in Ornith's
// format; Qwen4's tool_open is atomic, so its name waits for the whole "<function=NAME>".
static int parse_tool(const pctx *x, size_t *pos, const magma_tool *t, callbuf *b) {
    size_t q = *pos;
    int r = lit(x, &q, "<function=", 10);
    if (r != R_OK) return r;
    const size_t a = q;
    r = lit(x, &q, t->name, t->len);
    if (r == R_FAIL) return r;
    size_t nn = q - a;
    while (nn && isspace(x->s[a + nn - 1])) nn--;
    if (x->q4 && r == R_OK) r = lit(x, &q, ">", 1);
    if (x->q4 && r != R_OK) return r;
    if (magma_bytes_put(&b->c.name, x->s + a, nn) || magma_bytes_put(&b->c.args, "{", 1)) b->oom = 1;
    if (r == R_MORE || (r = lit(x, &q, x->q4 ? "\n" : ">\n", x->q4 ? 1 : 2)) != R_OK) return r;
    const int permute = t->n_required >= 2 && t->n_required <= 6;
    uint64_t left = t->n_required == 64 ? ~0ull : (1ull << t->n_required) - 1;
    while (left) {
        int found = 0;
        for (uint32_t j = 0; j < t->n_param && !found; j++) {
            const magma_param *p = &t->param[j];
            if (p->req < 0 || !(left >> p->req & 1)) continue;
            if (!permute && p->req != __builtin_ctzll(left)) continue;
            const size_t mark = b->c.args.n;
            const uint32_t count = b->count;
            r = parse_arg(x, &q, p, b);
            if (r == R_FAIL) {
                b->c.args.n = mark;
                b->count = count;
                continue;
            }
            if (r != R_OK) return r;
            left &= ~(1ull << p->req);
            found = 1;
        }
        if (!found) return R_FAIL;
    }
    for (;;) {
        int found = 0;
        for (uint32_t j = 0; j < t->n_param && !found; j++) {
            const magma_param *p = &t->param[j];
            if (p->req >= 0) continue;
            const size_t mark = b->c.args.n;
            const uint32_t count = b->count;
            r = parse_arg(x, &q, p, b);
            if (r == R_FAIL) {
                b->c.args.n = mark;
                b->count = count;
                continue;
            }
            if (r != R_OK) return r;
            found = 1;
        }
        if (!found) break;
    }
    if ((r = lit(x, &q, LIT_FN_END, sizeof LIT_FN_END - 1)) != R_OK) return r;
    if (b->quote) put(b, "\"", 1);
    b->quote = 0;
    close_braces(b);
    b->c.closed = 1;
    *pos = q;
    return R_OK;
}

static int push_call(magma_reply *r, magma_call *c) {
    if (r->n_call == r->cap) {
        const uint32_t cap = r->cap ? 2 * r->cap : 4;
        magma_call *more = realloc(r->call, cap * sizeof *more);
        if (!more) return -1;
        r->call = more;
        r->cap = cap;
    }
    r->call[r->n_call++] = *c;
    *c = (magma_call){0};
    return 0;
}

static void call_free(magma_call *c) {
    magma_bytes_free(&c->name);
    magma_bytes_free(&c->args);
}

static int parse_call(const pctx *x, size_t *pos, magma_reply *out) {
    size_t q = *pos;
    int r = x->q4 ? tok(x, &q, MAGMA_TAG_TOOL_CALL) : lit(x, &q, LIT_OPEN, sizeof LIT_OPEN - 1);
    if (r == R_OK && x->q4) r = lit(x, &q, "\n", 1);
    if (r != R_OK) return r;
    for (uint32_t i = 0; i < x->t->n; i++) {
        callbuf b = {0};
        size_t e = q;
        r = parse_tool(x, &e, &x->t->tool[i], &b);
        if (r == R_OK) r = x->q4 ? tok(x, &e, MAGMA_TAG_TOOL_CALL_END) : lit(x, &e, LIT_CLOSE, sizeof LIT_CLOSE - 1);
        if (b.oom) r = R_OOM;
        // a failed alternative leaves nothing: the next tool is tried, as PEG's ordered choice
        // does (a name may be a prefix of another's); a cut before any name gives no call yet
        if (r == R_FAIL || r == R_BAD || r == R_OOM || r == R_DEEP || !b.c.name.n) {
            call_free(&b.c);
            if (r == R_FAIL) continue;
            return r;
        }
        if (push_call(out, &b.c)) {
            call_free(&b.c);
            return R_OOM;
        }
        *pos = r == R_OK ? skip_space(x, e) : x->n;
        return r;
    }
    return R_FAIL;
}

// The reasoning's close at pos, after its text: Qwen4's ("\n" </think>) | </think> | peek <tool_call>,
// Ornith's "</think>" | peek "<tool_call>", the tags of Qwen4's as tokens. Choice: the first
// alternative that does not fail.
static int think_close(const pctx *x, size_t *pos) {
    size_t q = *pos;
    int r;
    if (x->q4) {
        r = lit(x, &q, "\n", 1);
        if (r == R_OK) r = tok(x, &q, MAGMA_TAG_THINK_END);
        if (r == R_FAIL) {
            q = *pos;
            r = tok(x, &q, MAGMA_TAG_THINK_END);
        }
        if (r == R_FAIL) {
            q = *pos;
            return tok(x, &q, MAGMA_TAG_TOOL_CALL);  // a peek: pos stays
        }
    } else {
        r = lit(x, &q, "</think>", 8);
        if (r == R_FAIL) {
            q = *pos;
            return lit(x, &q, "<tool_call>", 11);
        }
    }
    *pos = q;
    return r;
}

// magma_reply_parse into out, zeroed; with st (out its rep), the scans resumed from st's.
static int parse(magma_chat_kind kind, const char *text, size_t n, const uint8_t *tag, int complete,
                 const magma_tools *tools, magma_reply *out, magma_reply_stream *st) {
    const int q4 = kind == MAGMA_CHAT_QWEN4;
    const pctx x = {(const uint8_t *)text, n, tools, q4, q4 ? tag : NULL, q4 && complete};
    magma_reply_scan *const rs = st ? &st->reasoning : NULL, *const cs = st ? &st->content : NULL;
    int oom = 0, r = R_OK;
    size_t pos = 0, e;
    // reasoning: optional(<think> space reasoning(until(ends)) think_close), the tags of Qwen4's
    // as tokens; a reasoning whose close fails is no reasoning (the optional's eps)
    size_t p = 0;
    const int rr = q4 ? tok(&x, &p, MAGMA_TAG_THINK) : lit(&x, &p, "<think>", 7);
    if (rr == R_MORE) goto done;
    if (rr == R_OK) {
        static const char *const q4_ends[] = {"\n\x04", "\x04", "\x01"}, *const ends[] = {"</think>", "<tool_call>"};
        p = skip_space(&x, p);
        const int u = q4 ? until_put(&x, p, q4_ends, 3, &e, &out->reasoning, rs, &oom)
                         : until_put(&x, p, ends, 2, &e, &out->reasoning, rs, &oom);
        size_t c = e;
        const int cr = u == U_MORE ? R_MORE : think_close(&x, &c);
        if (cr == R_FAIL) out->reasoning.n = 0;
        if (cr == R_MORE) goto done;
        if (cr == R_OK) pos = c;
    }
    pos = skip_space(&x, pos);
    if (tools && tools->n) {
        // content: until(content_end), Qwen4's ("\n\n" <tool_call>) | ("\n" <tool_call>) | <tool_call>
        static const char *const q4_starts[] = {"\n\n\x01", "\n\x01", "\x01"}, *const starts[] = {"<tool_call>"};
        const int u = q4 ? until_put(&x, pos, q4_starts, 3, &e, &out->content, cs, &oom)
                         : until_put(&x, pos, starts, 1, &e, &out->content, cs, &oom);
        if (u == U_MORE) goto done;
        if (st && u == U_FOUND) st->in_calls = 1;  // a delimiter cut by the end may still be text
        pos = skip_space(&x, e);
        do r = parse_call(&x, &pos, out);
        while (r == R_OK && tools->parallel);
    } else {
        until_put(&x, pos, NULL, 0, &e, &out->content, cs, &oom);
    }
done:
    if (oom || r == R_OOM) return -1;
    if (r == R_BAD) return 1;
    if (r == R_DEEP) return 2;
    size_t i = 0;
    while (i < out->reasoning.n && strchr(" \n\r\t", out->reasoning.p[i])) i++;
    // whitespace only: dropped (its bytes stay for st's scan, which keeps their count)
    if (i == out->reasoning.n) out->reasoning.n = 0;
    return 0;
}

int magma_reply_parse(magma_chat_kind kind, const char *text, size_t n, const uint8_t *tag, int complete,
                    const magma_tools *tools, magma_reply *out) {
    return parse(kind, text, n, tag, complete, tools, out, NULL);
}

int magma_reply_stream_parse(magma_reply_stream *st, magma_chat_kind kind, const char *text, size_t n,
                             const uint8_t *tag, const magma_tools *tools) {
    magma_reply *const r = &st->rep;
    // the fields a scan does not reach in this parse are empty, as in a zeroed reply
    r->reasoning.n = 0;
    r->content.n = 0;
    for (uint32_t i = 0; i < r->n_call; i++) call_free(&r->call[i]);
    r->n_call = 0;
    return parse(kind, text, n, tag, 0, tools, r, st);
}

int magma_reply_stream_due(magma_reply_stream *st, const char *text, size_t n) {
    const size_t back = sizeof LIT_FN_END - 2;  // the line may have begun in the bytes already seen
    const size_t from = st->seen > back ? st->seen - back : 0;
    st->seen = n;
    return !st->in_calls || memmem(text + from, n - from, LIT_FN_END, sizeof LIT_FN_END - 1) != NULL;
}

void magma_reply_stream_free(magma_reply_stream *st) {
    magma_reply_free(&st->rep);
    *st = (magma_reply_stream){0};
}

void magma_reply_free(magma_reply *r) {
    magma_bytes_free(&r->reasoning);
    magma_bytes_free(&r->content);
    for (uint32_t i = 0; i < r->n_call; i++) call_free(&r->call[i]);
    free(r->call);
    *r = (magma_reply){0};
}
