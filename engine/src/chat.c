// The chat prompts of Ornith's template and Qwen4's. The request is first
// read as llama.cpp's server reads it (tools/server/server-common.cpp oaicompat_chat_params_parse,
// common/chat.cpp common_chat_msgs_parse_oaicompat, common_chat_tools_parse_oaicompat, the
// workarounds of common_chat_templates_apply_jinja and the variables of
// common_chat_template_direct_apply_impl), then rendered step by step as the template does, with the
// semantics of llama.cpp's Jinja runtime (common/jinja): trim strips the bytes isspace names, split
// cuts at every occurrence, tojson as json.c writes it.
#include "chat.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

// The templates' text: tokenizer.chat_template of Ornith-1.5-35B-A3B (Qwen3.5's), of Qwen4-35B-A3B
// and of Agent-Venus-35BA3B, which is Qwen4's with xhigh in place of high as the default effort.
static const struct {
    const char *name;
    magma_chat_template t;
    size_t len;
    uint64_t fnv;
} TEMPLATES[] = {
    {"Qwen3.5", {MAGMA_CHAT_QWEN35, NULL}, 7764u, 0x8ae3a8bc6e68f114ull},
    {"Qwen4", {MAGMA_CHAT_QWEN4, "high"}, 11670u, 0xd24d67eb409a8198ull},
    {"Agent-Venus", {MAGMA_CHAT_QWEN4, "xhigh"}, 11672u, 0xef50aa8dab90c7aeull},
};

int magma_chat_check(const magma_gguf *g, magma_chat_template *t, char *err, size_t err_len) {
    magma_str text;
    if (magma_gguf_string(g, "tokenizer.chat_template", &text, err, err_len) != 0) return -1;
    const uint64_t h = magma_fnv64(text.ptr, text.len);
    char known[256] = "";
    for (size_t i = 0; i < sizeof TEMPLATES / sizeof TEMPLATES[0]; i++) {
        if (text.len == TEMPLATES[i].len && h == TEMPLATES[i].fnv) {
            *t = TEMPLATES[i].t;
            return 0;
        }
        const size_t used = strlen(known);
        snprintf(known + used, sizeof known - used, "%s%s: %zu bytes, %016llx", used ? "; " : "", TEMPLATES[i].name,
                 TEMPLATES[i].len, (unsigned long long)TEMPLATES[i].fnv);
    }
    magma_errf(err, err_len,
             "the chat template (%llu bytes, FNV-1a %016llx) is none of the templates this engine renders (%s)",
             (unsigned long long)text.len, (unsigned long long)h, known);
    return -1;
}

typedef struct {
    const char *s;
    size_t n;
} str;

enum { R_SYSTEM, R_USER, R_ASSISTANT, R_TOOL, R_OTHER };

typedef struct {
    str name;
    const magma_json *args;  // an object, or NULL when there are none (null; for Qwen4 also a blank string)
    str id;                // empty when not given: llama.cpp drops an empty id
} call;

typedef struct {
    int role;
    size_t content_off, content_len;  // into chat.text, the content as the template's render_content gives it
    str reasoning;                    // reasoning_content, empty when not given
    str tool_call_id;                 // empty when not given, as llama.cpp drops an empty one
    size_t first_call, n_calls;       // into chat.calls
} msg;

typedef struct {
    magma_chat_kind kind;
    msg *m;
    size_t n;
    call *calls;
    size_t n_calls;
    magma_bytes text;
    magma_json_doc **docs;  // the parsed argument strings
    size_t n_docs;
    const magma_json *tools;  // a non-empty array, or NULL
    int add_generation_prompt, enable_thinking, preserve_thinking;
    magma_plain_spans *plain;  // gets the stretches of the output taken from the request; may be NULL
    const char *default_effort;  // the template's (chat.h)
    const char *effort;  // Qwen4: the effort the system line names, "off" when enable_thinking is 0
} chat;

static int fail(char *err, size_t err_len, const char *what) {
    magma_errf(err, err_len, "%s", what);
    return -1;
}

static str js(const magma_json *j) { return (str){j->str.s, j->str.len}; }

static int is_space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

static str trim(str s) {
    while (s.n && is_space((unsigned char)s.s[0])) s.s++, s.n--;
    while (s.n && is_space((unsigned char)s.s[s.n - 1])) s.n--;
    return s;
}

static str lstrip_nl(str s) {
    while (s.n && s.s[0] == '\n') s.s++, s.n--;
    return s;
}

static str rstrip_nl(str s) {
    while (s.n && s.s[s.n - 1] == '\n') s.n--;
    return s;
}

static const char *find(str s, const char *needle) { return memmem(s.s, s.n, needle, strlen(needle)); }

// The part after the last occurrence of needle, all of s when there is none (split(needle)[-1]).
static str after_last(str s, const char *needle) {
    const size_t k = strlen(needle);
    for (const char *p; (p = memmem(s.s, s.n, needle, k));) {
        s.n -= (size_t)(p + k - s.s);
        s.s = p + k;
    }
    return s;
}

static int starts(str s, const char *p) { return s.n >= strlen(p) && !memcmp(s.s, p, strlen(p)); }
static int ends(str s, const char *p) { return s.n >= strlen(p) && !memcmp(s.s + s.n - strlen(p), p, strlen(p)); }

// render_content of a message's content as llama.cpp hands it to the template: a string as it
// is, text parts one after the other, null or missing as nothing.
static int read_content(chat *c, const magma_json *content, char *err, size_t err_len) {
    if (!content || content->type == MAGMA_J_NULL) return 0;
    if (content->type == MAGMA_J_STRING) {
        if (magma_bytes_put(&c->text, content->str.s, content->str.len)) return fail(err, err_len, "out of memory");
        return 0;
    }
    if (content->type != MAGMA_J_ARRAY) return fail(err, err_len, "Invalid 'content' type: expected string or array");
    for (size_t i = 0; i < content->arr.n; i++) {
        const magma_json *part = content->arr.v[i], *type = magma_json_get(part, "type"), *text = magma_json_get(part, "text");
        if (!type) return fail(err, err_len, "Missing content part type");
        // media markers come from images and audio, which this engine does not take
        if (!magma_json_is_string(type, "text")) return fail(err, err_len, "Unsupported content part type");
        if (!text || text->type != MAGMA_J_STRING) return fail(err, err_len, "content part text must be a string");
        if (magma_bytes_put(&c->text, text->str.s, text->str.len)) return fail(err, err_len, "out of memory");
    }
    return 0;
}

static int optional_string(const magma_json *m, const char *key) {
    const magma_json *v = magma_json_get(m, key);
    return !v || v->type == MAGMA_J_STRING;
}

static int read_calls(chat *c, msg *out, const magma_json *calls, char *err, size_t err_len) {
    if (!calls || calls->type == MAGMA_J_NULL) return 0;
    if (calls->type != MAGMA_J_ARRAY) return fail(err, err_len, "'tool_calls' must be an array");
    call *more = realloc(c->calls, (c->n_calls + calls->arr.n + 1) * sizeof *more);
    magma_json_doc **docs = realloc(c->docs, (c->n_docs + calls->arr.n + 1) * sizeof *docs);
    if (more) c->calls = more;
    if (docs) c->docs = docs;
    if (!more || !docs) return fail(err, err_len, "out of memory");
    out->first_call = c->n_calls;
    for (size_t i = 0; i < calls->arr.n; i++) {
        const magma_json *tc = calls->arr.v[i], *fn = magma_json_get(tc, "function");
        if (!magma_json_get(tc, "type")) return fail(err, err_len, "Missing tool call type");
        if (!magma_json_is_string(magma_json_get(tc, "type"), "function")) return fail(err, err_len, "Unsupported tool call type");
        if (!fn) return fail(err, err_len, "Missing tool call function");
        const magma_json *name = magma_json_get(fn, "name"), *args = magma_json_get(fn, "arguments");
        if (!name) return fail(err, err_len, "Missing tool call name");
        if (name->type != MAGMA_J_STRING || !args || !optional_string(tc, "id"))
            return fail(err, err_len, "a tool call needs a string name, arguments and a string id if any");
        // func_args_not_string: arguments given as a string reach the template parsed
        if (args->type == MAGMA_J_STRING) {
            char perr[160];
            magma_json_doc *d = magma_json_parse(args->str.s, args->str.len, perr, sizeof perr);
            if (!d) {
                magma_errf(err, err_len, "Failed to parse tool call arguments as JSON: %s", perr);
                return -1;
            }
            c->docs[c->n_docs++] = d;
            args = magma_json_root(d);
        }
        // the template iterates them with |items: an object gives its pairs, null nothing; Qwen4's
        // also takes a string that trims to nothing as no parameters
        const int blank = c->kind == MAGMA_CHAT_QWEN4 && args->type == MAGMA_J_STRING && !trim(js(args)).n;
        if (args->type != MAGMA_J_OBJECT && args->type != MAGMA_J_NULL && !blank)
            return fail(err, err_len, "tool call arguments must be a JSON object");
        const magma_json *id = magma_json_get(tc, "id");
        c->calls[c->n_calls++] = (call){js(name), args->type == MAGMA_J_OBJECT ? args : NULL, id ? js(id) : (str){"", 0}};
    }
    out->n_calls = c->n_calls - out->first_call;
    return 0;
}

static int read_messages(chat *c, const magma_json *messages, char *err, size_t err_len) {
    if (!messages || messages->type != MAGMA_J_ARRAY) return fail(err, err_len, "Expected 'messages' to be an array");
    c->m = calloc(messages->arr.n + 1, sizeof *c->m);
    if (!c->m) return fail(err, err_len, "out of memory");
    for (size_t i = 0; i < messages->arr.n; i++) {
        const magma_json *m = messages->arr.v[i], *role = magma_json_get(m, "role");
        msg *out = &c->m[c->n++];
        if (!m || m->type != MAGMA_J_OBJECT) return fail(err, err_len, "Expected 'message' to be an object");
        if (!role) return fail(err, err_len, "Missing 'role' in message");
        if (role->type != MAGMA_J_STRING) return fail(err, err_len, "'role' must be a string");
        // map_developer_role_to_system
        out->role = magma_json_is_string(role, "system") || magma_json_is_string(role, "developer") ? R_SYSTEM
                    : magma_json_is_string(role, "user")                                         ? R_USER
                    : magma_json_is_string(role, "assistant")                                    ? R_ASSISTANT
                    : magma_json_is_string(role, "tool")                                         ? R_TOOL
                                                                                               : R_OTHER;
        const magma_json *content = magma_json_get(m, "content"), *calls = magma_json_get(m, "tool_calls");
        out->content_off = c->text.n;
        if (read_content(c, content, err, err_len) || read_calls(c, out, calls, err, err_len)) return -1;
        out->content_len = c->text.n - out->content_off;
        if (!content && !calls) return fail(err, err_len, "Expected 'content' or 'tool_calls'");
        const magma_json *reasoning = magma_json_get(m, "reasoning_content");
        if (reasoning && reasoning->type != MAGMA_J_STRING) return fail(err, err_len, "'reasoning_content' must be a string");
        if (reasoning) out->reasoning = js(reasoning);
        if (!optional_string(m, "name") || !optional_string(m, "tool_call_id"))
            return fail(err, err_len, "'name' and 'tool_call_id' must be strings");
        const magma_json *tool_call_id = magma_json_get(m, "tool_call_id");
        if (tool_call_id) out->tool_call_id = js(tool_call_id);
    }
    return 0;
}

static int read_tools(chat *c, const magma_json *tools, char *err, size_t err_len) {
    if (!tools || tools->type == MAGMA_J_NULL) return 0;
    if (tools->type != MAGMA_J_ARRAY) return fail(err, err_len, "Expected 'tools' to be an array");
    for (size_t i = 0; i < tools->arr.n; i++) {
        const magma_json *t = tools->arr.v[i], *type = magma_json_get(t, "type"), *fn = magma_json_get(t, "function");
        if (!type) return fail(err, err_len, "Missing tool type");
        if (!magma_json_is_string(type, "function")) return fail(err, err_len, "Unsupported tool type");
        if (!fn) return fail(err, err_len, "Missing tool function");
        const magma_json *name = magma_json_get(fn, "name"), *desc = magma_json_get(fn, "description");
        if (!name || name->type != MAGMA_J_STRING || (desc && desc->type != MAGMA_J_STRING))
            return fail(err, err_len, "a tool needs a string name, and a string description if any");
    }
    if (tools->arr.n) c->tools = tools;
    return 0;
}

// A boolean field: def when missing or null, -1 when of another type.
static int read_bool(const magma_json *obj, const char *key, int def) {
    const magma_json *v = magma_json_get(obj, key);
    if (!v || v->type == MAGMA_J_NULL) return def;
    return v->type == MAGMA_J_BOOL ? v->b : -1;
}

// The efforts Qwen4's template takes.
static const char *const EFFORTS[] = {"xhigh", "high", "low", "off"};

// Qwen4's thinking variables as llama-server and the template combine them. The server keeps a
// boolean enable_thinking, true by default; a boolean kwarg sets it, a string one is refused. A
// top-level reasoning_effort string "none" or "off" clears it and drops the reasoning_effort kwarg
// (neither is among the template's levels low, high and xhigh, /props); another non-empty one is
// refused when the template rejects it (minimal, medium, max, /props), else it becomes the kwarg; one
// of another type is ignored (json_value's default). The kwargs reach the template over the
// server's boolean (common_chat_template_direct_apply_impl), so an enable_thinking kwarg of any type
// is what the template checks.
static int read_thinking_qwen4(chat *c, const magma_json *body, const magma_json *kw, char *err, size_t err_len) {
    const magma_json *et = magma_json_get(kw, "enable_thinking"), *re = magma_json_get(kw, "reasoning_effort");
    if (et && et->type == MAGMA_J_STRING)
        return fail(err, err_len, "invalid type for \"enable_thinking\" (expected boolean, got string)");
    int server_thinking = et && et->type == MAGMA_J_BOOL ? et->b : 1;
    const magma_json *top = magma_json_get(body, "reasoning_effort");
    if (top && top->type == MAGMA_J_STRING) {
        static const char *const rejected[] = {"minimal", "medium", "max"};
        if (magma_json_is_string(top, "none") || magma_json_is_string(top, "off")) {
            server_thinking = 0;
            re = NULL;
        } else if (top->str.len) {
            for (size_t i = 0; i < sizeof rejected / sizeof rejected[0]; i++)
                if (magma_json_is_string(top, rejected[i])) {
                    magma_errf(err, err_len,
                             "reasoning_effort \"%s\" is not supported by the chat template, supported levels: low, high, xhigh",
                             rejected[i]);
                    return -1;
                }
            re = top;
        }
    }
    // the template: enable_thinking none, true or false; reasoning_effort none or one of EFFORTS
    const int thinking = !et ? server_thinking : et->type == MAGMA_J_NULL ? -1 : et->type == MAGMA_J_BOOL ? et->b : -2;
    if (thinking == -2) return fail(err, err_len, "Unexpected enable_thinking. Expected true, false or none.");
    const char *effort = NULL;
    for (size_t i = 0; re && re->type != MAGMA_J_NULL && i < sizeof EFFORTS / sizeof EFFORTS[0]; i++)
        if (magma_json_is_string(re, EFFORTS[i])) effort = EFFORTS[i];
    if (re && re->type != MAGMA_J_NULL && !effort)
        return fail(err, err_len, "Unexpected reasoning effort. Supported efforts are xhigh, high, low and off.");
    if (thinking == 0) {
        if (effort && strcmp(effort, "off") != 0) {
            magma_errf(err, err_len, "Conflicting thinking settings: enable_thinking=false with reasoning_effort=%s.", effort);
            return -1;
        }
        effort = "off";
    } else if (thinking == 1 && effort && !strcmp(effort, "off")) {
        return fail(err, err_len, "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
    } else if (!effort) {
        effort = c->default_effort;
    }
    c->effort = effort;
    c->enable_thinking = strcmp(effort, "off") != 0;
    // caps_apply_preserve_reasoning sets preserve_thinking from a boolean preserve_reasoning (llama-
    // server's default kwargs hold true; another type is skipped); a preserve_thinking kwarg is set
    // after it, and the template reads none as true and refuses what is not a boolean
    const magma_json *pr = magma_json_get(kw, "preserve_reasoning"), *pt = magma_json_get(kw, "preserve_thinking");
    c->preserve_thinking = pr && pr->type == MAGMA_J_BOOL ? pr->b : 1;
    if (pt && pt->type != MAGMA_J_NULL && pt->type != MAGMA_J_BOOL)
        return fail(err, err_len, "Unexpected preserve_thinking. Expected true, false or none.");
    if (pt) c->preserve_thinking = pt->type == MAGMA_J_BOOL ? pt->b : 1;
    return 0;
}

static int read_options(chat *c, const magma_json *body, char *err, size_t err_len) {
    c->add_generation_prompt = read_bool(body, "add_generation_prompt", 1);
    if (c->add_generation_prompt < 0) return fail(err, err_len, "'add_generation_prompt' must be a boolean");
    if (read_bool(body, "continue_final_message", 0) != 0)
        return fail(err, err_len, "'continue_final_message' is not supported");
    const magma_json *kw = magma_json_get(body, "chat_template_kwargs");
    if (kw && kw->type != MAGMA_J_NULL && kw->type != MAGMA_J_OBJECT)
        return fail(err, err_len, "'chat_template_kwargs' must be an object");
    // kwargs become template variables: these four would replace the request's own
    static const char *const replaced[] = {"messages", "tools", "add_generation_prompt", "add_vision_id"};
    for (size_t i = 0; i < sizeof replaced / sizeof replaced[0]; i++)
        if (magma_json_get(kw, replaced[i])) {
            magma_errf(err, err_len, "chat_template_kwargs.%s is not supported", replaced[i]);
            return -1;
        }
    if (c->kind == MAGMA_CHAT_QWEN4) return read_thinking_qwen4(c, body, kw, err, err_len);
    c->enable_thinking = !magma_json_is_string(magma_json_get(body, "reasoning_effort"), "none");
    const int thinking = read_bool(kw, "enable_thinking", c->enable_thinking);
    // llama-server's default kwargs hold preserve_reasoning true unless --no-reasoning-preserve
    // (common/arg.cpp), so the reasoning of earlier turns stays in the prompt
    const int preserve_reasoning = read_bool(kw, "preserve_reasoning", 1);
    // caps_apply_preserve_reasoning sets preserve_thinking; a preserve_thinking kwarg is set after it
    const int preserve = read_bool(kw, "preserve_thinking", preserve_reasoning);
    if (thinking < 0 || preserve_reasoning < 0 || preserve < 0)
        return fail(err, err_len, "enable_thinking, preserve_thinking and preserve_reasoning must be booleans");
    c->enable_thinking = thinking;
    c->preserve_thinking = preserve;
    return 0;
}

static str content_of(const chat *c, const msg *m) {
    return c->text.p ? (str){c->text.p + m->content_off, m->content_len} : (str){"", 0};
}

#define PUT(lit)                            \
    do {                                    \
        if (magma_bytes_puts(o, lit)) goto oom; \
    } while (0)
// The bytes of o from off on came from the request: no special token is read in them.
static int mark_plain(const chat *c, const magma_bytes *o, size_t off) {
    magma_plain_spans *p = c->plain;
    if (!p || o->n == off) return 0;
    if (p->n == p->cap) {
        const size_t cap = p->cap ? 2 * p->cap : 64;
        magma_plain_span *v = realloc(p->v, cap * sizeof *v);
        if (!v) return -1;
        p->v = v;
        p->cap = cap;
    }
    p->v[p->n++] = (magma_plain_span){off, o->n - off};
    return 0;
}

static int put_plain(const chat *c, magma_bytes *o, const char *s, size_t n) {
    const size_t off = o->n;
    return magma_bytes_put(o, s, n) || mark_plain(c, o, off) ? -1 : 0;
}

// PUT writes the template's own text, PUTS a string of the request.
#define PUTS(x)                                        \
    do {                                               \
        const str x_ = (x);                            \
        if (put_plain(c, o, x_.s, x_.n)) goto oom;     \
    } while (0)

static const char TOOLS_HEAD[] = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
static const char TOOLS_TAIL[] =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in "
    "natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer "
    "the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

// A tool as common_chat_tools_to_json_oaicompat rebuilds it, through tojson.
static int put_tool(const chat *c, magma_bytes *o, const magma_json *t) {
    const size_t off = o->n;
    const magma_json *fn = magma_json_get(t, "function"), *desc = magma_json_get(fn, "description");
    const magma_json *params = magma_json_get(fn, "parameters");
    return magma_bytes_puts(o, "{\"type\": \"function\", \"function\": {\"name\": ") ||
           magma_json_dump(magma_json_get(fn, "name"), o) || magma_bytes_puts(o, ", \"description\": ") ||
           (desc ? magma_json_dump(desc, o) : magma_bytes_puts(o, "\"\"")) || magma_bytes_puts(o, ", \"parameters\": ") ||
           (params ? magma_json_dump(params, o) : magma_bytes_puts(o, "{}")) || magma_bytes_puts(o, "}}") ||
           mark_plain(c, o, off);
}

// A tool call after its "<function=": the name, each argument as a parameter (a string as it is,
// another value through tojson), the closing tags. Both templates write it so.
static int put_call(const chat *c, magma_bytes *o, const call *tc) {
    if (put_plain(c, o, tc->name.s, tc->name.n) || magma_bytes_puts(o, ">\n")) return -1;
    for (size_t a = 0; tc->args && a < tc->args->obj.n; a++) {
        const magma_json *v = tc->args->obj.v[a];
        const str k = js(tc->args->obj.k[a]);
        if (magma_bytes_puts(o, "<parameter=") || put_plain(c, o, k.s, k.n) || magma_bytes_puts(o, ">\n")) return -1;
        const size_t off = o->n;
        if ((v->type == MAGMA_J_STRING ? magma_bytes_put(o, v->str.s, v->str.len) : magma_json_dump(v, o)) ||
            mark_plain(c, o, off) || magma_bytes_puts(o, "\n</parameter>\n"))
            return -1;
    }
    return magma_bytes_puts(o, "</function>\n</tool_call>");
}

static int render(const chat *c, magma_bytes *o, size_t *gen_at, char *err, size_t err_len) {
    if (!c->n) return fail(err, err_len, "No messages provided.");
    if (c->m[c->n - 1].role == R_ASSISTANT)
        return fail(err, err_len, "a final assistant message is continued by llama.cpp, which this engine does not do");
    const msg *m = c->m;
    if (c->tools) {
        PUT(TOOLS_HEAD);
        for (size_t i = 0; i < c->tools->arr.n; i++) {
            PUT("\n");
            if (put_tool(c, o, c->tools->arr.v[i])) goto oom;
        }
        PUT(TOOLS_TAIL);
        if (m[0].role == R_SYSTEM) {
            const str s = trim(content_of(c, &m[0]));
            if (s.n) {
                PUT("\n\n");
                PUTS(s);
            }
        }
        PUT("<|im_end|>\n");
    } else if (m[0].role == R_SYSTEM) {
        PUT("<|im_start|>system\n");
        PUTS(trim(content_of(c, &m[0])));
        PUT("<|im_end|>\n");
    }
    // the last user message that is not only a tool response
    size_t last_query = 0;
    int found = 0;
    for (size_t i = c->n; i-- > 0 && !found;) {
        const str s = trim(content_of(c, &m[i]));
        if (m[i].role == R_USER && !(starts(s, "<tool_response>") && ends(s, "</tool_response>"))) {
            last_query = i;
            found = 1;
        }
    }
    if (!found) return fail(err, err_len, "No user query found in messages.");
    for (size_t i = 0; i < c->n; i++) {
        str content = trim(content_of(c, &m[i]));
        switch (m[i].role) {
        case R_SYSTEM:
            if (i) return fail(err, err_len, "System message must be at the beginning.");
            break;
        case R_USER:
            PUT("<|im_start|>user\n");
            PUTS(content);
            PUT("<|im_end|>\n");
            break;
        case R_ASSISTANT: {
            str reasoning = m[i].reasoning;
            if (!reasoning.n && find(content, "</think>")) {
                const char *end = find(content, "</think>");
                reasoning = lstrip_nl(after_last(rstrip_nl((str){content.s, (size_t)(end - content.s)}), "<think>"));
                content = lstrip_nl(after_last(content, "</think>"));
            }
            reasoning = trim(reasoning);
            PUT("<|im_start|>assistant\n");
            if (c->preserve_thinking || i > last_query) {
                PUT("<think>\n");
                PUTS(reasoning);
                PUT("\n</think>\n\n");
            }
            PUTS(content);
            for (size_t k = 0; k < m[i].n_calls; k++) {
                const call *tc = &c->calls[m[i].first_call + k];
                PUT(k ? "\n<tool_call>\n<function=" : trim(content).n ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
                if (put_call(c, o, tc)) goto oom;
            }
            PUT("<|im_end|>\n");
            break;
        }
        case R_TOOL:
            if (i && m[i - 1].role != R_TOOL) PUT("<|im_start|>user");
            PUT("\n<tool_response>\n");
            PUTS(content);
            PUT("\n</tool_response>");
            if (i + 1 == c->n || m[i + 1].role != R_TOOL) PUT("<|im_end|>\n");
            break;
        default: return fail(err, err_len, "Unexpected message role.");
        }
    }
    *gen_at = o->n;
    if (c->add_generation_prompt) PUT(c->enable_thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    return 0;
oom:
    return fail(err, err_len, "out of memory rendering the prompt");
}

static const char Q4_TOOLS_HEAD[] =
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
static const char Q4_TOOLS_TAIL[] =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
    "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

// The order Qwen4's template renders the messages in, into order (c->n indices). Each maximal run of
// tool messages is sorted by where its tool_call_id first stands among the ids of the latest
// assistant message's tool calls, when every message of the run has one there; otherwise the run
// keeps its order (the template also keeps a run with media parts, which read_content refuses).
// llama.cpp's Jinja sort is std::sort, which leaves equal positions in no specified order, so a run
// to sort with two answers to one id is refused.
static int qwen4_order(const chat *c, size_t *order, size_t *pos, char *err, size_t err_len) {
    const msg *last = NULL;  // the latest assistant message
    size_t n_out = 0, run = 0;  // the pending tool run is order[run, n_out)
    int unresolved = 0;
    for (size_t i = 0; i <= c->n; i++) {
        if (i < c->n && c->m[i].role == R_TOOL) {
            const str id = c->m[i].tool_call_id;
            size_t p = SIZE_MAX, k = 0;  // k counts the calls with an id, as the template's call_ids
            for (size_t j = 0; last && id.n && p == SIZE_MAX && j < last->n_calls; j++) {
                const str cid = c->calls[last->first_call + j].id;
                if (!cid.n) continue;
                if (cid.n == id.n && !memcmp(cid.s, id.s, id.n)) p = k;
                k++;
            }
            unresolved |= p == SIZE_MAX;
            pos[i] = p;
            order[n_out++] = i;
            continue;
        }
        if (!unresolved)
            for (size_t a = run + 1; a < n_out; a++) {  // insertion sort by position
                const size_t v = order[a];
                size_t b = a;
                for (; b > run && pos[order[b - 1]] > pos[v]; b--) order[b] = order[b - 1];
                order[b] = v;
            }
        for (size_t a = run + 1; !unresolved && a < n_out; a++)
            if (pos[order[a]] == pos[order[a - 1]])
                return fail(err, err_len, "two tool messages in one run answer the same tool_call_id, an order "
                                          "llama.cpp leaves unspecified");
        unresolved = 0;
        if (i == c->n) break;
        if (c->m[i].role == R_ASSISTANT) last = &c->m[i];
        order[n_out++] = i;
        run = n_out;
    }
    return 0;
}

static int render_qwen4(const chat *c, magma_bytes *o, size_t *gen_at, char *err, size_t err_len) {
    if (c->n && c->m[c->n - 1].role == R_ASSISTANT)
        return fail(err, err_len, "a final assistant message is continued by llama.cpp, which this engine does not do");
    size_t *order = malloc((c->n + 1) * sizeof *order), *pos = malloc((c->n + 1) * sizeof *pos);
    if (!order || !pos) {
        free(order);
        free(pos);
        return fail(err, err_len, "out of memory");
    }
    int rc = qwen4_order(c, order, pos, err, err_len);
    if (rc) goto done;
    rc = -1;
    PUT("<|im_start|>system\nReasoning effort is set to ");
    PUT(c->effort);
    PUT(".");
    if (c->tools) {
        PUT(Q4_TOOLS_HEAD);
        for (size_t i = 0; i < c->tools->arr.n; i++) {
            if (put_tool(c, o, c->tools->arr.v[i])) goto oom;
            PUT("\n");
        }
        PUT(Q4_TOOLS_TAIL);
    }
    PUT("<|im_end|>\n");
    // without preserve_thinking, reasoning stays only from the last user message on (the order moves
    // tool messages only, so indices of users and assistants are the template's)
    size_t last_user = 0;
    for (size_t i = 0; !c->preserve_thinking && i < c->n; i++)
        if (c->m[i].role == R_USER) last_user = i;
    for (size_t j = 0; j < c->n; j++) {
        const size_t i = order[j];
        const msg *m = &c->m[i];
        const str content = content_of(c, m);
        switch (m->role) {
        case R_SYSTEM:
        case R_USER:
            PUT(m->role == R_SYSTEM ? "<|im_start|>system\n" : "<|im_start|>user\n");
            PUTS(content);
            PUT("<|im_end|>\n");
            break;
        case R_ASSISTANT:
            PUT("<|im_start|>assistant\n<think>");
            if (c->preserve_thinking || i >= last_user) PUTS(trim(m->reasoning));
            PUT("</think>");
            PUTS(trim(content));
            for (size_t k = 0; k < m->n_calls; k++) {
                PUT("<tool_call>\n<function=");
                if (put_call(c, o, &c->calls[m->first_call + k])) goto oom;
            }
            PUT("<|im_end|>\n");
            break;
        case R_TOOL:
            PUT("<|im_start|>tool\n");
            PUTS(content);
            PUT("\n<|im_end|>\n");
            break;
        default:
            fail(err, err_len, "Unexpected message role. Supported roles are system, developer, user, assistant and tool.");
            goto done;
        }
    }
    *gen_at = o->n;
    if (c->add_generation_prompt) PUT(c->enable_thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
    rc = 0;
    goto done;
oom:
    fail(err, err_len, "out of memory rendering the prompt");
done:
    free(order);
    free(pos);
    return rc;
}

int magma_chat_render(const magma_chat_template *t, const magma_json *body, magma_bytes *out, size_t *gen_at,
                    magma_plain_spans *plain, char *err, size_t err_len) {
    const magma_chat_kind kind = t->kind;
    chat c = {.kind = kind, .default_effort = t->effort, .plain = plain};
    size_t at = 0;
    int rc = -1;
    if (kind != MAGMA_CHAT_QWEN35 && (kind != MAGMA_CHAT_QWEN4 || !t->effort)) {
        fail(err, err_len, "unknown chat template kind");
        goto done;
    }
    if (!body || body->type != MAGMA_J_OBJECT) {
        fail(err, err_len, "the request is not a JSON object");
        goto done;
    }
    if (read_options(&c, body, err, err_len) || read_tools(&c, magma_json_get(body, "tools"), err, err_len) ||
        read_messages(&c, magma_json_get(body, "messages"), err, err_len))
        goto done;
    const size_t start = out->n;
    rc = kind == MAGMA_CHAT_QWEN4 ? render_qwen4(&c, out, &at, err, err_len) : render(&c, out, &at, err, err_len);
    if (rc) out->n = start;
    else if (gen_at) *gen_at = at;
done:
    for (size_t i = 0; i < c.n_docs; i++) magma_json_free(c.docs[i]);
    free(c.docs);
    free(c.calls);
    free(c.m);
    magma_bytes_free(&c.text);
    return rc;
}

int magma_chat_thinks(const magma_chat_template *t, const magma_json *body) {
    char err[256];
    chat c = {.kind = t->kind, .default_effort = t->effort};
    return read_options(&c, body, err, sizeof err) ? -1 : c.enable_thinking;
}
