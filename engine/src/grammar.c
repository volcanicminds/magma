#include "grammar.h"

#include <stdlib.h>
#include <string.h>
#include "gguf.h"

#define MAX_REPETITION_THRESHOLD 2000
#define GRAMMAR_RECURSIVE_LIMIT 256
#define CHECK_STEPS (1u << 24)

// llama_gretype, the token kinds left out
enum { T_END, T_ALT, T_REF, T_CHAR, T_CHAR_NOT, T_RNG_UPPER, T_CHAR_ALT, T_CHAR_ANY };

typedef struct {
    uint32_t type, value;
} gel;

typedef struct {
    gel *e;
    size_t n, cap;
} grule;

typedef struct {
    uint32_t *v;
    size_t n, cap;
} vec;

typedef struct {
    uint32_t off, len, id;
} name_ent;

struct magma_grammar {
    char *text;  // the names point into it
    name_ent *names;
    size_t names_cap;  // a power of two, 0 when no names
    gel *el;           // the rules one after another, each ending with T_END
    size_t n_el, cap_el;
    uint32_t *off;  // where rule i starts in el
    uint32_t n_rules, cap_rules;
    uint32_t *w;  // the arena: stack words and (offset, length) pairs
    size_t n, cap;
    vec recs, todo, seen;  // a step's stacks, advance_stack's work list and seen set
};

static int vec_push(vec *v, uint32_t a, uint32_t b) {
    if (v->cap - v->n < 2) {
        const size_t cap = v->cap ? v->cap * 2 : 64;
        uint32_t *more = realloc(v->v, cap * sizeof *more);
        if (!more) return -1;
        v->v = more;
        v->cap = cap;
    }
    v->v[v->n++] = a;
    v->v[v->n++] = b;
    return 0;
}

static int rule_push(grule *r, uint32_t type, uint32_t value) {
    if (r->n == r->cap) {
        const size_t cap = r->cap ? r->cap * 2 : 16;
        gel *more = realloc(r->e, cap * sizeof *more);
        if (!more) return -1;
        r->e = more;
        r->cap = cap;
    }
    r->e[r->n++] = (gel){type, value};
    return 0;
}

static int rule_append(grule *r, const gel *e, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (rule_push(r, e[i].type, e[i].value) != 0) return -1;
    return 0;
}

static int is_eos(const gel *pos) { return pos->type == T_END || pos->type == T_ALT; }

// ---- the parser (llama_grammar_parser) ----

typedef struct {
    magma_grammar *g;
    grule *rules;
    uint32_t n_rules, cap_rules;
    uint32_t n_sym;  // symbol_ids.size(): the names and the generated rules
    size_t n_names;
    char *err;
    size_t err_len;
} parser;

static const char *perr(parser *p, const char *msg, const char *at) {
    if (at) {
        magma_errf(p->err, p->err_len, "%s at %.40s", msg, at);
    } else {
        magma_errf(p->err, p->err_len, "%s", msg);
    }
    return NULL;
}

static const char *oom(parser *p) { return perr(p, "out of memory", NULL); }

static uint64_t name_hash(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
    return h;
}

static name_ent *name_find(const magma_grammar *g, const char *s, size_t n) {
    if (!g->names_cap) return NULL;
    for (size_t i = name_hash(s, n) & (g->names_cap - 1);; i = (i + 1) & (g->names_cap - 1)) {
        name_ent *e = &g->names[i];
        if (!e->len) return (name_ent *)e;
        if (e->len == n && memcmp(g->text + e->off, s, n) == 0) return e;
    }
}

// get_symbol_id: a name's id, a new one the first time
static int64_t symbol_id(parser *p, const char *s, size_t n) {
    magma_grammar *g = p->g;
    if (2 * (p->n_names + 1) > g->names_cap) {
        const size_t cap = g->names_cap ? g->names_cap * 2 : 256;
        name_ent *old = g->names, *more = calloc(cap, sizeof *more);
        if (!more) return -1;
        const size_t old_cap = g->names_cap;
        g->names = more;
        g->names_cap = cap;
        for (size_t i = 0; i < old_cap; i++)
            if (old[i].len) *name_find(g, g->text + old[i].off, old[i].len) = old[i];
        free(old);
    }
    name_ent *e = name_find(g, s, n);
    if (!e->len) {
        *e = (name_ent){(uint32_t)(s - g->text), (uint32_t)n, p->n_sym++};
        p->n_names++;
    }
    return e->id;
}

static int add_rule(parser *p, uint32_t id, grule *r) {
    if (id >= p->cap_rules) {
        uint32_t cap = p->cap_rules ? p->cap_rules : 64;
        while (cap <= id) cap *= 2;
        grule *more = realloc(p->rules, cap * sizeof *more);
        if (!more) return -1;
        memset(more + p->cap_rules, 0, (cap - p->cap_rules) * sizeof *more);
        p->rules = more;
        p->cap_rules = cap;
    }
    if (id >= p->n_rules) p->n_rules = id + 1;
    free(p->rules[id].e);
    p->rules[id] = *r;
    *r = (grule){0};
    return 0;
}

static int is_digit_char(char c) { return '0' <= c && c <= '9'; }

static int is_word_char(char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c); }

static const char *parse_space(const char *src, int newline_ok) {
    const char *pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' || (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') pos++;
        } else {
            pos++;
        }
    }
    return pos;
}

// decode_utf8 of a grammar's own text: the lead byte's high nibble gives the length, the bytes
// after are taken as they come (and may run out)
static const char *decode_utf8(const char *src, uint32_t *out) {
    static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    const uint8_t first = (uint8_t)*src;
    const int len = lookup[first >> 4];
    const uint8_t mask = (uint8_t)((1 << (8 - len)) - 1);
    uint32_t value = first & mask;
    const char *end = src + len, *pos = src + 1;
    for (; pos < end && *pos; pos++) value = (value << 6) + ((uint8_t)*pos & 0x3F);
    *out = value;
    return pos;
}

static const char *parse_hex(parser *p, const char *src, int size, uint32_t *out) {
    const char *pos = src, *end = src + size;
    uint32_t value = 0;
    for (; pos < end && *pos; pos++) {
        value <<= 4;
        const char c = *pos;
        if ('a' <= c && c <= 'f') {
            value += (uint32_t)(c - 'a' + 10);
        } else if ('A' <= c && c <= 'F') {
            value += (uint32_t)(c - 'A' + 10);
        } else if ('0' <= c && c <= '9') {
            value += (uint32_t)(c - '0');
        } else {
            break;
        }
    }
    if (pos != end) return perr(p, size == 2 ? "expecting 2 hex chars" : size == 4 ? "expecting 4 hex chars" : "expecting 8 hex chars", src);
    *out = value;
    return pos;
}

static const char *parse_char(parser *p, const char *src, uint32_t *out) {
    if (*src == '\\') {
        switch (src[1]) {
        case 'x': return parse_hex(p, src + 2, 2, out);
        case 'u': return parse_hex(p, src + 2, 4, out);
        case 'U': return parse_hex(p, src + 2, 8, out);
        case 't': *out = '\t'; return src + 2;
        case 'r': *out = '\r'; return src + 2;
        case 'n': *out = '\n'; return src + 2;
        case '\\':
        case '"':
        case '[':
        case ']':
        case '-': *out = (uint8_t)src[1]; return src + 2;
        default: return perr(p, "unknown escape", src);
        }
    }
    if (*src) return decode_utf8(src, out);
    return perr(p, "unexpected end of input", NULL);
}

static const char *parse_int(parser *p, const char *src, uint64_t *out) {
    const char *pos = src;
    uint64_t v = 0;
    int over = 0;
    for (; is_digit_char(*pos); pos++) {
        const unsigned d = (unsigned)(*pos - '0');
        over |= v > (UINT64_MAX - d) / 10;
        v = v * 10 + d;
    }
    if (pos == src) return perr(p, "expecting integer", src);
    if (over) return perr(p, "stoull: out of range", src);  // std::stoull throws
    *out = v;
    return pos;
}

static const char *parse_alternates(parser *p, const char *src, uint32_t rule_id, int is_nested, uint32_t depth);

// handle_repetitions: S{m,n} becomes S m times then n-m nested optional rules, S{m,} S m times
// then a rule repeating itself
static int repeat(parser *p, grule *rule, size_t last_sym_start, uint64_t *n_prev_rules, uint64_t min_times,
                  uint64_t max_times, const char *pos) {
    if (min_times > max_times) return perr(p, "min_times cannot be greater than max_times", NULL), -1;
    const int no_max = max_times == UINT64_MAX;
    if (last_sym_start == rule->n) return perr(p, "expecting preceding item to */+/?/{", pos), -1;
    const size_t prev_n = rule->n - last_sym_start;
    gel *prev = malloc(prev_n * sizeof *prev);
    if (!prev) return oom(p), -1;
    memcpy(prev, rule->e + last_sym_start, prev_n * sizeof *prev);
    uint64_t total_rules = 1;
    if (!no_max && max_times > 0) {
        total_rules = max_times;
    } else if (min_times > 0) {
        total_rules = min_times;
    }
    int rc = -1;
    if (*n_prev_rules * total_rules > MAX_REPETITION_THRESHOLD) {
        perr(p,
             "number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, "
             "please reduce the number of repetitions or rule complexity",
             NULL);
        goto done;
    }
    if (min_times == 0) {
        rule->n = last_sym_start;
    } else {
        for (uint64_t i = 1; i < min_times; i++)
            if (rule_append(rule, prev, prev_n) != 0) goto nomem;
    }
    uint32_t last_rec_rule_id = 0;
    const uint64_t n_opt = no_max ? 1 : max_times - min_times;
    for (uint64_t i = 0; i < n_opt; i++) {
        grule rec = {0};
        const uint32_t rec_rule_id = p->n_sym++;  // generate_symbol_id
        if (rule_append(&rec, prev, prev_n) != 0 ||
            ((i > 0 || no_max) && rule_push(&rec, T_REF, no_max ? rec_rule_id : last_rec_rule_id) != 0) ||
            rule_push(&rec, T_ALT, 0) != 0 || rule_push(&rec, T_END, 0) != 0 || add_rule(p, rec_rule_id, &rec) != 0) {
            free(rec.e);
            goto nomem;
        }
        last_rec_rule_id = rec_rule_id;
    }
    if (n_opt > 0 && rule_push(rule, T_REF, last_rec_rule_id) != 0) goto nomem;
    *n_prev_rules *= total_rules;
    rc = 0;
    goto done;
nomem:
    oom(p);
done:
    free(prev);
    return rc;
}

static const char *parse_sequence(parser *p, const char *src, grule *rule, int is_nested, uint32_t depth) {
    size_t last_sym_start = rule->n;
    const char *pos = src;
    uint64_t n_prev_rules = 1;
    while (*pos) {
        if (*pos == '"') {  // literal string
            pos++;
            last_sym_start = rule->n;
            n_prev_rules = 1;
            while (*pos != '"') {
                if (!*pos) return perr(p, "unexpected end of input", NULL);
                uint32_t c;
                if (!(pos = parse_char(p, pos, &c))) return NULL;
                if (rule_push(rule, T_CHAR, c) != 0) return oom(p);
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') {  // char range(s)
            pos++;
            uint32_t start_type = T_CHAR;
            if (*pos == '^') {
                pos++;
                start_type = T_CHAR_NOT;
            }
            last_sym_start = rule->n;
            n_prev_rules = 1;
            while (*pos != ']') {
                if (!*pos) return perr(p, "unexpected end of input", NULL);
                uint32_t c;
                if (!(pos = parse_char(p, pos, &c))) return NULL;
                if (rule_push(rule, last_sym_start < rule->n ? T_CHAR_ALT : start_type, c) != 0) return oom(p);
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) return perr(p, "unexpected end of input", NULL);
                    uint32_t e;
                    if (!(pos = parse_char(p, pos + 1, &e))) return NULL;
                    if (rule_push(rule, T_RNG_UPPER, e) != 0) return oom(p);
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') {
            // magma_gbnf_conv writes none, and no vocabulary is at hand to name them
            return perr(p, "token rules are not supported by this engine", pos);
        } else if (is_word_char(*pos)) {  // rule reference
            const char *name_end = pos;
            while (is_word_char(*name_end)) name_end++;
            const int64_t id = symbol_id(p, pos, (size_t)(name_end - pos));
            if (id < 0) return oom(p);
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule->n;
            n_prev_rules = 1;
            if (rule_push(rule, T_REF, (uint32_t)id) != 0) return oom(p);
        } else if (*pos == '(') {  // grouping
            if (depth >= GRAMMAR_RECURSIVE_LIMIT)
                return perr(p, "grammar recursion depth limit exceeded (max 256), please reduce nesting depth", NULL);
            pos = parse_space(pos + 1, 1);
            const uint32_t n_rules_before = p->n_sym;
            const uint32_t sub_rule_id = p->n_sym++;
            if (!(pos = parse_alternates(p, pos, sub_rule_id, 1, depth + 1))) return NULL;
            n_prev_rules = p->n_sym - n_rules_before > 1 ? p->n_sym - n_rules_before : 1;
            last_sym_start = rule->n;
            if (rule_push(rule, T_REF, sub_rule_id) != 0) return oom(p);
            if (*pos != ')') return perr(p, "expecting ')'", pos);
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') {  // any char
            last_sym_start = rule->n;
            n_prev_rules = 1;
            if (rule_push(rule, T_CHAR_ANY, 0) != 0) return oom(p);
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*' || *pos == '+' || *pos == '?') {
            const char c = *pos;
            pos = parse_space(pos + 1, is_nested);
            if (repeat(p, rule, last_sym_start, &n_prev_rules, c == '+', c == '?' ? 1 : UINT64_MAX, pos) != 0)
                return NULL;
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);
            if (!is_digit_char(*pos)) return perr(p, "expecting an int", pos);
            uint64_t min_times, max_times = UINT64_MAX;
            if (!(pos = parse_int(p, pos, &min_times))) return NULL;
            pos = parse_space(pos, is_nested);
            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);
                if (is_digit_char(*pos)) {
                    if (!(pos = parse_int(p, pos, &max_times))) return NULL;
                    pos = parse_space(pos, is_nested);
                }
                if (*pos != '}') return perr(p, "expecting '}'", pos);
                pos = parse_space(pos + 1, is_nested);
            } else {
                return perr(p, "expecting ','", pos);
            }
            if (min_times > MAX_REPETITION_THRESHOLD)
                return perr(p, "number of repetitions exceeds sane defaults, please reduce the number of repetitions",
                            NULL);
            if (max_times != UINT64_MAX && max_times > MAX_REPETITION_THRESHOLD) max_times = UINT64_MAX;
            if (max_times < min_times) return perr(p, "incorrect number of repetitions", NULL);
            if (repeat(p, rule, last_sym_start, &n_prev_rules, min_times, max_times, pos) != 0) return NULL;
        } else {
            break;
        }
    }
    return pos;
}

static const char *parse_alternates(parser *p, const char *src, uint32_t rule_id, int is_nested, uint32_t depth) {
    grule rule = {0};
    const char *pos = parse_sequence(p, src, &rule, is_nested, depth);
    while (pos && *pos == '|') {
        if (rule_push(&rule, T_ALT, 0) != 0) {
            pos = oom(p);
            break;
        }
        pos = parse_space(pos + 1, 1);
        pos = parse_sequence(p, pos, &rule, is_nested, depth);
    }
    if (pos && (rule_push(&rule, T_END, 0) != 0 || add_rule(p, rule_id, &rule) != 0)) pos = oom(p);
    free(rule.e);
    return pos;
}

static const char *parse_rule(parser *p, const char *src) {
    const char *name_end = src;
    while (is_word_char(*name_end)) name_end++;
    if (name_end == src) return perr(p, "expecting name", src);
    const char *pos = parse_space(name_end, 0);
    const int64_t id = symbol_id(p, src, (size_t)(name_end - src));
    if (id < 0) return oom(p);
    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) return perr(p, "expecting ::=", pos);
    pos = parse_space(pos + 3, 1);
    if (!(pos = parse_alternates(p, pos, (uint32_t)id, 0, 0))) return NULL;
    if (*pos == '\r') {
        pos += pos[1] == '\n' ? 2 : 1;
    } else if (*pos == '\n') {
        pos++;
    } else if (*pos) {
        return perr(p, "expecting newline or end", pos);
    }
    return parse_space(pos, 1);
}

static int parse_all(parser *p) {
    const char *pos = parse_space(p->g->text, 1);
    while (*pos)
        if (!(pos = parse_rule(p, pos))) return -1;
    // every rule defined
    for (uint32_t i = 0; i < p->n_rules; i++) {
        const grule *r = &p->rules[i];
        if (!r->n) return perr(p, "Undefined rule", NULL), -1;
        for (size_t j = 0; j < r->n; j++) {
            const gel *e = &r->e[j];
            if (e->type != T_REF || (e->value < p->n_rules && p->rules[e->value].n)) continue;
            for (size_t k = 0; k < p->g->names_cap; k++) {
                const name_ent *n = &p->g->names[k];
                if (n->len && n->id == e->value) {
                    magma_errf(p->err, p->err_len, "Undefined rule identifier '%.*s'", (int)n->len, p->g->text + n->off);
                    return -1;
                }
            }
            return perr(p, "Undefined rule", NULL), -1;  // a generated rule always is
        }
    }
    if (!p->n_rules) return perr(p, "the grammar has no rules", NULL), -1;
    return 0;
}

// ---- llama_grammar_left_factor ----

typedef struct {
    size_t rule_idx, start, end;
} alt_info;

static size_t trim_prefix(const grule *rule, size_t start, size_t length) {
    while (length > 0) {
        const uint32_t type = rule->e[start + length].type;
        if (type != T_CHAR_ALT && type != T_RNG_UPPER) break;
        length--;
    }
    return length;
}

static int push_rule(parser *p, grule *r) { return add_rule(p, p->n_rules, r); }

// rule = a b1 | a b2 | ... with at least 4 alternates, or alternates that each name a rule of one
// alternate sharing a start: rule = a rule', rule' = b1 | b2 | ...
static int left_factor(parser *p) {
    const size_t n_rules_original = p->n_rules;
    alt_info *ranges = NULL, *resolved = NULL;
    size_t cap = 0;
    int rc = -1, changed = 1;
    while (changed) {
        changed = 0;
        const size_t n_rules = p->n_rules;
        for (size_t ri = 0; ri < n_rules; ri++) {
            const grule *rule = &p->rules[ri];
            size_t n_alt = 0;
            for (size_t j = 0; j < rule->n; j++) n_alt += rule->e[j].type == T_ALT || rule->e[j].type == T_END;
            if (n_alt < 4) continue;
            if (n_alt > cap) {
                alt_info *a = realloc(ranges, n_alt * sizeof *a), *b = a ? realloc(resolved, n_alt * sizeof *b) : NULL;
                if (a) ranges = a;
                if (!b) goto done;
                resolved = b;
                cap = n_alt;
            }
            size_t alt_start = 0, k = 0;
            for (size_t j = 0; j < rule->n; j++)
                if (rule->e[j].type == T_ALT || rule->e[j].type == T_END) {
                    ranges[k++] = (alt_info){ri, alt_start, j};
                    alt_start = j + 1;
                }
            int all_single_refs = 1;
            for (size_t a = 0; a < n_alt; a++) {
                const size_t astart = ranges[a].start, len = ranges[a].end - astart;
                // resolving references in generated suffixes can expand recursive rules forever
                if (ri < n_rules_original && len == 1 && rule->e[astart].type == T_REF) {
                    const size_t ref_id = rule->e[astart].value;
                    if (ref_id < p->n_rules) {
                        const grule *ref = &p->rules[ref_id];
                        size_t ref_end = 0;
                        for (size_t q = 0; q < ref->n; q++)
                            if (ref->e[q].type == T_ALT || ref->e[q].type == T_END) {
                                ref_end = q;
                                break;
                            }
                        if (ref->e[ref_end].type == T_END) {
                            resolved[a] = (alt_info){ref_id, 0, ref_end};
                            continue;
                        }
                    }
                }
                all_single_refs = 0;
                resolved[a] = ranges[a];
            }
            if (!all_single_refs) memcpy(resolved, ranges, n_alt * sizeof *resolved);
            size_t prefix_len = 0;
            for (int prefix_match = 1; prefix_match;) {
                const alt_info *first = &resolved[0];
                if (first->start + prefix_len >= first->end) break;
                const gel *ref_elem = &p->rules[first->rule_idx].e[first->start + prefix_len];
                for (size_t a = 1; a < n_alt; a++) {
                    const alt_info *alt = &resolved[a];
                    const gel *e = &p->rules[alt->rule_idx].e[alt->start + prefix_len];
                    if (alt->start + prefix_len >= alt->end || e->type != ref_elem->type || e->value != ref_elem->value) {
                        prefix_match = 0;
                        break;
                    }
                }
                if (prefix_match) prefix_len++;
            }
            for (size_t a = 0; a < n_alt; a++)
                prefix_len = trim_prefix(&p->rules[resolved[a].rule_idx], resolved[a].start, prefix_len);
            if (prefix_len == 0) continue;
            const uint32_t suffix_choice_id = p->n_rules;
            grule suffix_choice = {0}, new_rule = {0};
            int bad = 0;
            for (size_t a = 0; a < n_alt && !bad; a++) {
                const alt_info *alt = &resolved[a];
                if (a > 0) bad |= rule_push(&suffix_choice, T_ALT, 0);
                bad |= rule_append(&suffix_choice, p->rules[alt->rule_idx].e + alt->start + prefix_len,
                                   alt->end - alt->start - prefix_len);
            }
            bad |= rule_push(&suffix_choice, T_END, 0);
            bad |= rule_append(&new_rule, p->rules[resolved[0].rule_idx].e + resolved[0].start, prefix_len);
            bad |= rule_push(&new_rule, T_REF, suffix_choice_id);
            bad |= rule_push(&new_rule, T_END, 0);
            if (bad || push_rule(p, &suffix_choice) != 0 || add_rule(p, (uint32_t)ri, &new_rule) != 0) {
                free(suffix_choice.e);
                free(new_rule.e);
                goto done;
            }
            changed = 1;
        }
    }
    rc = 0;
done:
    free(ranges);
    free(resolved);
    if (rc) oom(p);
    return rc;
}

// ---- llama_grammar_detect_left_recursion ----

typedef struct {
    parser *p;
    uint8_t *visited, *in_progress, *may_be_empty;
    uint64_t steps;
} lrcheck;

// 1 left recursion, 0 none, -1 failed with the message in err
static int left_recursion(lrcheck *c, size_t i, uint32_t depth) {
    if (c->in_progress[i]) return 1;
    if (depth > GRAMMAR_RECURSIVE_LIMIT)
        return perr(c->p, "unsupported grammar: grammar rules are chained more than 256 levels deep", NULL), -1;
    if (++c->steps > CHECK_STEPS)
        return perr(c->p, "the grammar's left-recursion check takes more than 2^24 steps", NULL), -1;
    c->in_progress[i] = 1;
    const grule *rule = &c->p->rules[i];
    int at_rule_start = 1;
    for (size_t j = 0; j < rule->n; j++) {
        if (is_eos(&rule->e[j])) {
            if (at_rule_start) {
                c->may_be_empty[i] = 1;
                break;
            }
            at_rule_start = 1;
        } else {
            at_rule_start = 0;
        }
    }
    int recurse = 1;
    for (size_t j = 0; j < rule->n; j++) {
        const gel *e = &rule->e[j];
        if (e->type == T_REF && recurse) {
            const int r = left_recursion(c, e->value, depth + 1);
            if (r) return r;
            if (!c->may_be_empty[e->value]) recurse = 0;
        } else {
            recurse = is_eos(e);
        }
    }
    c->in_progress[i] = 0;
    c->visited[i] = 1;
    return 0;
}

static int check_left_recursion(parser *p) {
    lrcheck c = {p, calloc(p->n_rules, 1), calloc(p->n_rules, 1), calloc(p->n_rules, 1), 0};
    int rc = -1;
    if (!c.visited || !c.in_progress || !c.may_be_empty) {
        oom(p);
        goto done;
    }
    for (size_t i = 0; i < p->n_rules; i++) {
        if (c.visited[i]) continue;
        const int r = left_recursion(&c, i, 0);
        if (r < 0) goto done;
        if (r) {
            magma_errf(p->err, p->err_len, "unsupported grammar, left recursion detected for nonterminal at index %zu", i);
            goto done;
        }
    }
    rc = 0;
done:
    free(c.visited);
    free(c.in_progress);
    free(c.may_be_empty);
    return rc;
}

static int el_push(magma_grammar *g, uint32_t type, uint32_t value) {
    if (g->n_el == g->cap_el) {
        const size_t cap = g->cap_el ? g->cap_el * 2 : 1024;
        gel *more = realloc(g->el, cap * sizeof *more);
        if (!more) return -1;
        g->el = more;
        g->cap_el = cap;
    }
    g->el[g->n_el++] = (gel){type, value};
    return 0;
}

static int off_push(magma_grammar *g, uint32_t off) {
    if (g->n_rules == g->cap_rules) {
        const uint32_t cap = g->cap_rules ? g->cap_rules * 2 : 64;
        uint32_t *more = realloc(g->off, cap * sizeof *more);
        if (!more) return -1;
        g->off = more;
        g->cap_rules = cap;
    }
    g->off[g->n_rules++] = off;
    return 0;
}

magma_grammar *magma_grammar_parse(const char *text, char *err, size_t err_len) {
    magma_grammar *g = calloc(1, sizeof *g);
    parser p = {.g = g, .err = err, .err_len = err_len};
    if (!g || !(g->text = strdup(text))) {
        magma_errf(err, err_len, "out of memory");
        free(g);
        return NULL;
    }
    int rc = parse_all(&p) != 0 || left_factor(&p) != 0 || check_left_recursion(&p) != 0 ? -1 : 0;
    // the rules one after another, each up to its end
    for (uint32_t i = 0; !rc && i < p.n_rules; i++) {
        if (off_push(g, (uint32_t)g->n_el) != 0) rc = -1;
        for (size_t j = 0; !rc; j++) {
            const gel *e = &p.rules[i].e[j];
            if (el_push(g, e->type, e->value) != 0) rc = -1;
            if (e->type == T_END) break;
        }
        if (rc) magma_errf(err, err_len, "out of memory");
    }
    for (uint32_t i = 0; i < p.cap_rules; i++) free(p.rules[i].e);
    free(p.rules);
    if (rc) {
        magma_grammar_free(g);
        return NULL;
    }
    return g;
}

int64_t magma_grammar_rule(const magma_grammar *g, const char *name, size_t len) {
    const name_ent *e = len ? name_find(g, name, len) : NULL;
    return e && e->len ? (int64_t)e->id : -1;
}

int64_t magma_grammar_then(magma_grammar *g, uint32_t rule, const char *tail, size_t n) {
    const size_t at = g->n_el;
    if (off_push(g, (uint32_t)at) != 0) return -1;
    int bad = el_push(g, T_REF, rule);
    for (size_t i = 0; i < n; i++) bad |= el_push(g, T_CHAR, (uint8_t)tail[i]);
    bad |= el_push(g, T_END, 0);
    if (bad) {
        g->n_el = at;
        g->n_rules--;
        return -1;
    }
    return g->n_rules - 1;
}

void magma_grammar_free(magma_grammar *g) {
    if (!g) return;
    free(g->text);
    free(g->names);
    free(g->el);
    free(g->off);
    free(g->w);
    free(g->recs.v);
    free(g->todo.v);
    free(g->seen.v);
    free(g);
}

// ---- the parse stacks ----

// llama_grammar_match_char: whether chr is in the class at el[i], and the element after the class
static int match_char(const gel *el, uint32_t i, uint32_t chr, uint32_t *after) {
    const gel *pos = &el[i];
    const int positive = pos->type == T_CHAR || pos->type == T_CHAR_ANY;
    int found = 0;
    do {
        if (pos[1].type == T_RNG_UPPER) {
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == T_CHAR_ANY) {
            found = 1;
            pos += 1;
        } else {
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == T_CHAR_ALT);
    *after = (uint32_t)(pos - el);
    return found == positive;
}

// llama_grammar_match_partial_char: whether some code point the partial one can complete to is in
// the class at el[i]
static int match_partial_char(const gel *el, uint32_t i, uint32_t partial_value, int n_remain) {
    const gel *pos = &el[i];
    const int positive = pos->type == T_CHAR || pos->type == T_CHAR_ANY;
    // invalid sequence or 7-bit char split across 2 bytes (overlong)
    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) return 0;
    uint32_t low = partial_value << (n_remain * 6);
    const uint32_t high = low | ((1u << (n_remain * 6)) - 1);
    if (low == 0) {
        if (n_remain == 2) {
            low = 1u << 11;
        } else if (n_remain == 3) {
            low = 1u << 16;
        }
    }
    do {
        if (pos[1].type == T_RNG_UPPER) {
            if (pos->value <= high && low <= pos[1].value) return positive;
            pos += 2;
        } else if (pos->type == T_CHAR_ANY) {
            return 1;
        } else {
            if (low <= pos->value && pos->value <= high) return positive;
            pos += 1;
        }
    } while (pos->type == T_CHAR_ALT);
    return !positive;
}

// n words at the arena's top, their offset; -1 when full or out of memory
static int64_t arena_take(magma_grammar *g, size_t n) {
    if (n > MAGMA_GRAMMAR_WORDS - g->n) return -1;
    if (n > g->cap - g->n) {
        size_t cap = g->cap ? g->cap : 4096;
        while (cap - g->n < n) cap *= 2;
        if (cap > MAGMA_GRAMMAR_WORDS) cap = MAGMA_GRAMMAR_WORDS;
        uint32_t *more = realloc(g->w, cap * sizeof *more);
        if (!more) return -1;
        g->w = more;
        g->cap = cap;
    }
    const size_t at = g->n;
    g->n += n;
    return (int64_t)at;
}

// A stack of words [off, off + keep) of the arena, then up to two elements (UINT32_MAX for none).
static int64_t stack_new(magma_grammar *g, uint32_t off, uint32_t keep, uint32_t a, uint32_t b) {
    const int64_t at = arena_take(g, keep + (a != UINT32_MAX) + (b != UINT32_MAX));
    if (at < 0) return -1;
    memcpy(g->w + at, g->w + off, keep * sizeof *g->w);
    uint32_t n = keep;
    if (a != UINT32_MAX) g->w[at + n++] = a;
    if (b != UINT32_MAX) g->w[at + n] = b;
    return at;
}

static int stack_in(const magma_grammar *g, const vec *v, uint32_t off, uint32_t len) {
    for (size_t i = 0; i < v->n; i += 2)
        if (v->v[i + 1] == len && (v->v[i] == off || !memcmp(g->w + v->v[i], g->w + off, len * sizeof *g->w)))
            return 1;
    return 0;
}

// llama_grammar_advance_stack: the stack expanded until every top is a character class (or the
// stack is empty), into g->recs without repeats
static int advance(magma_grammar *g, uint32_t off, uint32_t len) {
    g->todo.n = g->seen.n = 0;
    if (vec_push(&g->todo, off, len) != 0) return -1;
    while (g->todo.n) {
        const uint32_t o = g->todo.v[g->todo.n - 2], l = g->todo.v[g->todo.n - 1];
        g->todo.n -= 2;
        if (stack_in(g, &g->seen, o, l)) continue;
        if (vec_push(&g->seen, o, l) != 0) return -1;
        if (!l) {
            if (!stack_in(g, &g->recs, o, l) && vec_push(&g->recs, o, l) != 0) return -1;
            continue;
        }
        const uint32_t top = g->w[o + l - 1];
        const gel *pos = &g->el[top];
        switch (pos->type) {
        case T_REF:
            for (uint32_t sub = g->off[pos->value];;) {
                const uint32_t next = is_eos(&g->el[top + 1]) ? UINT32_MAX : top + 1;
                const uint32_t first = is_eos(&g->el[sub]) ? UINT32_MAX : sub;
                const int64_t at = stack_new(g, o, l - 1, next, first);
                if (at < 0) return -1;
                if (vec_push(&g->todo, (uint32_t)at, l - 1 + (next != UINT32_MAX) + (first != UINT32_MAX)) != 0) return -1;
                while (!is_eos(&g->el[sub])) sub++;
                if (g->el[sub].type != T_ALT) break;
                sub++;
            }
            break;
        case T_CHAR:
        case T_CHAR_NOT:
        case T_CHAR_ANY:
            if (!stack_in(g, &g->recs, o, l) && vec_push(&g->recs, o, l) != 0) return -1;
            break;
        default: return -1;  // upstream aborts: no stack stops inside a class or at an end
        }
    }
    return 0;
}

// g->recs as p's stacks
static int set_from_recs(magma_grammar *g, magma_grammar_pos *p) {
    const int64_t at = arena_take(g, g->recs.n);
    if (at < 0) return -1;
    memcpy(g->w + at, g->recs.v, g->recs.n * sizeof *g->w);
    p->set = (uint32_t)at;
    p->n = (uint32_t)(g->recs.n / 2);
    return 0;
}

int magma_grammar_start(magma_grammar *g, uint32_t rule, magma_grammar_pos *p) {
    g->recs.n = 0;
    for (uint32_t pos = g->off[rule];;) {
        const int64_t at = stack_new(g, 0, 0, is_eos(&g->el[pos]) ? UINT32_MAX : pos, UINT32_MAX);
        if (at < 0 || advance(g, (uint32_t)at, !is_eos(&g->el[pos])) != 0) return -1;
        while (!is_eos(&g->el[pos])) pos++;
        if (g->el[pos].type != T_ALT) break;
        pos++;
    }
    p->u = (magma_utf8){0};
    return set_from_recs(g, p);
}

// llama_grammar_accept: the stacks after code point chr
static int accept(magma_grammar *g, magma_grammar_pos *p, uint32_t chr) {
    g->recs.n = 0;
    for (uint32_t k = 0; k < p->n; k++) {
        const uint32_t o = g->w[p->set + 2 * k], l = g->w[p->set + 2 * k + 1];
        if (!l) continue;
        uint32_t after;
        if (!match_char(g->el, g->w[o + l - 1], chr, &after)) continue;
        const uint32_t next = is_eos(&g->el[after]) ? UINT32_MAX : after;
        const int64_t at = stack_new(g, o, l - 1, next, UINT32_MAX);
        if (at < 0 || advance(g, (uint32_t)at, l - 1 + (next != UINT32_MAX)) != 0) return -1;
    }
    if (!g->recs.n) return -1;
    int done = 0;
    for (size_t i = 0; i < g->recs.n; i += 2) done |= g->recs.v[i + 1] == 0;
    return set_from_recs(g, p) != 0 ? -1 : done;
}

void magma_utf8_piece(magma_utf8 *u) { u->c = u->n > 0; }

int magma_utf8_byte(magma_utf8 *u, uint8_t b, uint32_t *cp) {
    if (u->n > 0) {
        if (u->c && (b >> 6) != 2) return -1;  // invalid sequence
        u->v = (u->v << 6) + (b & 0x3F);
        if (--u->n) return 0;
        u->c = 0;
        *cp = u->v;
        return 1;
    }
    static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4};
    const int n_remain = lookup[b >> 4] - 1;
    if (n_remain < 0) return -1;
    const uint32_t value = b & ((1u << (7 - n_remain)) - 1);
    if (n_remain) {
        u->v = value;
        u->n = n_remain;
        return 0;
    }
    *cp = value;
    return 1;
}

int magma_utf8_end_ok(const magma_utf8 *u) { return u->n != 1 || u->v >= 2; }

int magma_grammar_byte(magma_grammar *g, magma_grammar_pos *p, uint8_t b) {
    uint32_t cp;
    const int r = magma_utf8_byte(&p->u, b, &cp);
    return r <= 0 ? r : accept(g, p, cp);
}

int magma_grammar_end_ok(const magma_grammar *g, const magma_grammar_pos *p) {
    if (!p->u.n) return 1;
    for (uint32_t k = 0; k < p->n; k++) {
        const uint32_t o = g->w[p->set + 2 * k], l = g->w[p->set + 2 * k + 1];
        if (l && match_partial_char(g->el, g->w[o + l - 1], p->u.v, p->u.n)) return 1;
    }
    return 0;
}

size_t magma_grammar_mark(const magma_grammar *g) { return g->n; }

void magma_grammar_reset(magma_grammar *g, size_t mark) { g->n = mark; }

int magma_grammar_keep(magma_grammar *g, magma_grammar_pos *p) {
    size_t words = 2 * (size_t)p->n;
    for (uint32_t k = 0; k < p->n; k++) words += g->w[p->set + 2 * k + 1];
    uint32_t *tmp = malloc((words ? words : 1) * sizeof *tmp);
    if (!tmp) return -1;
    // the stacks, then their pairs
    size_t at = 0;
    for (uint32_t k = 0; k < p->n; k++) {
        const uint32_t l = g->w[p->set + 2 * k + 1];
        memcpy(tmp + at, g->w + g->w[p->set + 2 * k], l * sizeof *tmp);
        at += l;
    }
    const size_t pairs = at;
    at = 0;
    for (uint32_t k = 0; k < p->n; k++) {
        const uint32_t l = g->w[p->set + 2 * k + 1];
        tmp[pairs + 2 * k] = (uint32_t)at;
        tmp[pairs + 2 * k + 1] = l;
        at += l;
    }
    memcpy(g->w, tmp, words * sizeof *tmp);
    free(tmp);
    g->n = words;
    p->set = (uint32_t)pairs;
    return 0;
}
