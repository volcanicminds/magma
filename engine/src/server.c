// See server.h. The behaviour follows the reference build's tools/server/server-context.cpp
// (process_token's stop order, the text of a token, the timings), server-task.cpp (the response
// JSON), server-common.cpp (the request fields, the errors) and common/sampling.cpp (the order of
// sampling and accepting a token).
#include "server.h"

#include <ctype.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "anthropic.h"
#include "bytes.h"
#include "chat.h"
#include "experts.h"
#include "gpu.h"
#include "http.h"
#include "hwprobe.h"
#include "json.h"
#include "kernels.h"
#include "reply.h"
#include "states.h"
#include "tokenizer.h"

#define GEN_PREFIX "<|im_start|>assistant\n"  // the reply parse starts after it (qwen3-coder.cpp)
#define CHECKPOINT_BACK 4  // the checkpoint's distance from the prompt's end: the next turn's prompt
                           // re-tokenizes the end of this one ("<think>\n" then "\n</think>")
#define SEED_RANDOM 0xFFFFFFFFu  // LLAMA_DEFAULT_SEED: a fresh seed per request
#define JSON_TYPE "application/json; charset=utf-8"
#define FINGERPRINT "magma"
#define ID_CHARS 32

static volatile sig_atomic_t stopping;

static void on_signal(int sig) {
    (void)sig;
    stopping = 1;
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

// ---------------------------------------------------------------- JSON writing

// A response under construction; the first failed append marks it out of memory.
typedef struct {
    magma_bytes b;
    int oom;
} jw;

static void w_raw(jw *w, const void *s, size_t n) {
    if (!w->oom && magma_bytes_put(&w->b, s, n)) w->oom = 1;
}

static void w_s(jw *w, const char *s) { w_raw(w, s, strlen(s)); }

static void w_f(jw *w, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void w_f(jw *w, const char *fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof buf)
        w->oom = 1;  // only short fixed texts go through here
    else
        w_raw(w, buf, (size_t)n);
}

static void w_str(jw *w, const void *s, size_t n) {
    w_s(w, "\"");
    if (!w->oom && magma_json_escape(&w->b, s, n)) w->oom = 1;
    w_s(w, "\"");
}

static void w_cstr(jw *w, const char *s) { w_str(w, s, strlen(s)); }

static void w_num(jw *w, double x) {
    const magma_json j = {.type = MAGMA_J_FLOAT, .f = x};
    if (!w->oom && magma_json_dump(&j, &w->b)) w->oom = 1;
}

static void send_json(magma_http_req *r, int status, jw *w) {
    if (w->oom) {
        static const char oom[] = "{\"error\":{\"code\":500,\"message\":\"out of memory\",\"type\":\"server_error\"}}";
        magma_http_reply(r, 500, JSON_TYPE, oom, sizeof oom - 1);
    } else {
        magma_http_reply(r, status, JSON_TYPE, w->b.p, w->b.n);
    }
    magma_bytes_free(&w->b);
}

// llama-server's format_error_response, wrapped in "error" as its HTTP layer does.
static void error_body(jw *w, int status, const char *type, const char *msg) {
    w_f(w, "{\"error\":{\"code\":%d,\"message\":", status);
    w_cstr(w, msg);
    w_f(w, ",\"type\":\"%s\"}}", type);
}

static void send_error(magma_http_req *r, int status, const char *msg) {
    const char *type = status == 400   ? "invalid_request_error"
                       : status == 404 ? "not_found_error"
                       : status == 503 ? "unavailable_error"
                                       : "server_error";
    jw w = {0};
    error_body(&w, status, type, msg);
    send_json(r, status, &w);
    fprintf(stderr, "%s %s: %d, %s\n", r->method, r->path, status, msg);
}

// The API a chat request came in by: its replies and errors take that API's shape.
typedef enum { API_OPENAI, API_ANTHROPIC } api;

// Anthropic's error object, with the error types of its HTTP statuses.
static void anthropic_error_body(jw *w, int status, const char *msg) {
    const char *type = status == 400   ? "invalid_request_error"
                       : status == 404 ? "not_found_error"
                       : status == 413 ? "request_too_large"
                       : status == 503 ? "overloaded_error"
                                       : "api_error";
    w_f(w, "{\"type\":\"error\",\"error\":{\"type\":\"%s\",\"message\":", type);
    w_cstr(w, msg);
    w_s(w, "}}");
}

static void api_error(magma_http_req *r, api fmt, int status, const char *msg) {
    if (fmt == API_OPENAI) {
        send_error(r, status, msg);
        return;
    }
    jw w = {0};
    anthropic_error_body(&w, status, msg);
    send_json(r, status, &w);
    fprintf(stderr, "%s %s: %d, %s\n", r->method, r->path, status, msg);
}

// ---------------------------------------------------------------- the slot

typedef struct {
    const magma_serve_opt *o;
    magma_tokenizer *tok;
    magma_fwd *f;
    const magma_serve_driver *drv;
    uint32_t n_vocab;
    magma_fwd_checkpoint *ck;
    int64_t ck_pos;   // the checkpoint's position, -1 when it holds nothing restorable
    int ck_new;       // the checkpoint is the last request's, not yet on disk
    magma_states *st;               // prompt states on disk (--state-dir), NULL without
    magma_fwd_checkpoint *sys_ck;   // the state after the prompt's leading system messages
    size_t sys_pos;                 // its position while it waits for the disk, else 0
    int64_t im_end;                 // <|im_end|>, which closes a message; -1 when missing
    uint32_t *cache;  // the tokens the forward holds, at positions 0 to n_cache - 1
    size_t n_cache, cap_cache;
    magma_cand *cand;          // magma_sample's scratch
    uint32_t *seen;            // the penalties' counts of the request at hand
    uint8_t *mask;           // the tokens the grammar allows, when resampling
    int64_t preserved[4];    // <tool_call>, </tool_call>, <think>, </think>: their text stays in the reply
    uint32_t think;          // the reasoning budget's start tag
    magma_rb_seq ends[3];      // its end tags, the first forced at the budget
    uint32_t n_ends;
    uint32_t tool_call;      // the grammar's trigger
    magma_str chat_template;   // for /props
    magma_chat_template chat;
    int failed;              // the forward failed: the server stops
    const magma_http_server *srv;  // the listening socket, for the warm's check
    uint64_t uses_steps;           // the expert cache's decode steps when its use profile was last written
    magma_http_req held;           // a request the warm took, for the loop to serve first
    int has_held;
    double last_request, last_chat;  // when the last request and the last chat with a prompt ended (now_s)
    int kept;                        // the driver's keep holds the weights and the expert cache
} server;

static int conv_pending(const server *s);
static void conv_write(server *s, const char *why);

static int64_t single_token(const magma_tokenizer *t, const char *text) {
    uint32_t *ids = NULL;
    size_t n = 0, cap = 0;
    int64_t id = -1;
    if (magma_tok_encode(t, (const uint8_t *)text, strlen(text), 0, &ids, &n, &cap) == 0 && n == 1) id = ids[0];
    free(ids);
    return id;
}

static int token_seq(const magma_tokenizer *t, const char *text, magma_rb_seq *q) {
    uint32_t *ids = NULL;
    size_t n = 0, cap = 0;
    int rc = -1;
    if (magma_tok_encode(t, (const uint8_t *)text, strlen(text), 0, &ids, &n, &cap) == 0 && n >= 1 &&
        n <= MAGMA_RB_MAX_SEQ) {
        memcpy(q->seq, ids, n * sizeof *ids);
        q->n = (uint32_t)n;
        rc = 0;
    }
    free(ids);
    return rc;
}

// The tag token id is (reply.h's MAGMA_TAG_*, in preserved's order), MAGMA_TAG_NONE for any other.
static int token_tag(const server *s, uint32_t id) {
    for (int i = 0; i < 4; i++)
        if (s->preserved[i] == (int64_t)id) return MAGMA_TAG_TOOL_CALL + i;
    return MAGMA_TAG_NONE;
}

// The text a generated token adds to the reply: common_token_to_piece with special only for the
// chat format's preserved tokens, so other control tokens (<|im_end|>) add nothing.
static const uint8_t *reply_piece(const server *s, uint32_t id, size_t *len) {
    if (magma_tok_is_control(s->tok, id) && token_tag(s, id) == MAGMA_TAG_NONE) {
        *len = 0;
        return (const uint8_t *)"";
    }
    return magma_tok_piece(s->tok, id, len);
}

// common_utf8_is_complete: the last character of s is whole.
static int utf8_complete(const uint8_t *s, size_t n) {
    if (!n) return 1;
    for (size_t i = 1; i <= (n < 4 ? n : 4); i++) {
        const uint8_t c = s[n - i];
        if ((c & 0xC0) != 0x80) {
            const size_t expected = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return i >= expected;
        }
    }
    return 0;
}

// validate_utf8 of the server: the length of s without an incomplete character at its end.
static size_t utf8_whole(const uint8_t *s, size_t n) {
    for (size_t i = 1; i <= 4 && i <= n; i++) {
        const uint8_t c = s[n - i];
        if ((c & 0xE0) == 0xC0 && i < 2) return n - i;
        if ((c & 0xF0) == 0xE0 && i < 3) return n - i;
        if ((c & 0xF8) == 0xF0 && i < 4) return n - i;
    }
    return n;
}

static int cache_push(server *s, uint32_t id) {
    if (s->n_cache == s->cap_cache) {
        const size_t cap = s->cap_cache ? 2 * s->cap_cache : 4096;
        uint32_t *more = realloc(s->cache, cap * sizeof *more);
        if (!more) return -1;
        s->cache = more;
        s->cap_cache = cap;
    }
    s->cache[s->n_cache++] = id;
    return 0;
}

// ---------------------------------------------------------------- the reply's text

// What magma_reply_parse reads: the generation prompt after GEN_PREFIX and the generated pieces,
// with, for Qwen4, the tags of the tokens that spell them (reply.h), as common_chat_input.
typedef struct {
    magma_bytes text, tag;
} reply_text;

static int is_qwen4(const server *s) { return s->chat.kind == MAGMA_CHAT_QWEN4; }

static int reply_put(const server *s, reply_text *r, const uint8_t *piece, size_t n, int tag) {
    if (magma_bytes_put(&r->text, piece, n)) return -1;
    if (!is_qwen4(s) || !n) return 0;
    const size_t at = r->tag.n;
    for (size_t i = 0; i < n; i++)
        if (magma_bytes_put(&r->tag, "", 1)) return -1;
    r->tag.p[at] = (char)tag;
    return 0;
}

// The generation prompt gen, gp its tokens: the tags come from common_chat_input_tokenize, which
// keeps them only when the pieces give gen back (a space a tokenizer adds before a leading special
// token excluded); else the text alone, as it does. 0, or -1 out of memory.
static int reply_begin(const server *s, const char *gen, size_t gen_n, const uint32_t *gp, size_t n_gp,
                       reply_text *r) {
    const size_t pre = strlen(GEN_PREFIX);
    reply_text all = {0};
    int rc = 0;
    for (size_t i = 0; !rc && i < n_gp; i++) {
        size_t n;
        const uint8_t *p = magma_tok_piece(s->tok, gp[i], &n);
        if (i == 0 && n && isspace(p[0]) && !isspace((unsigned char)gen[0])) continue;
        rc = reply_put(s, &all, p, n, token_tag(s, gp[i]));
    }
    const int spelled = !rc && all.text.n == gen_n && !memcmp(all.text.p, gen, gen_n);
    if (!rc && is_qwen4(s) && spelled) {
        rc = magma_bytes_put(&r->tag, all.tag.p + pre, gen_n - pre);
    } else if (!rc && is_qwen4(s)) {
        for (size_t i = pre; !rc && i < gen_n; i++) rc = magma_bytes_put(&r->tag, "", 1);
    }
    if (!rc) rc = magma_bytes_put(&r->text, gen + pre, gen_n - pre);
    magma_bytes_free(&all.text);
    magma_bytes_free(&all.tag);
    return rc ? -1 : 0;
}

// The parse of what r holds, finished or growing (magma_reply_parse).
static int reply_parse(const server *s, const reply_text *r, int complete, const magma_tools *tools, magma_reply *rep) {
    return magma_reply_parse(s->chat.kind, r->text.p, r->text.n, is_qwen4(s) ? (const uint8_t *)r->tag.p : NULL,
                           complete, tools, rep);
}

// The parse of what r holds while it grows, into st->rep (magma_reply_stream_parse).
static int reply_parse_more(const server *s, const reply_text *r, const magma_tools *tools, magma_reply_stream *st) {
    return magma_reply_stream_parse(st, s->chat.kind, r->text.p, r->text.n,
                                    is_qwen4(s) ? (const uint8_t *)r->tag.p : NULL, tools);
}

// ---------------------------------------------------------------- the tool-call grammar

// Ornith's grammar is lazy, as PrismML's build makes it: it applies from the trigger token on, and
// only while the reasoning budget is not counting. Qwen4's is not (upstream's qwen3-coder.cpp sets
// grammar_lazy false): it applies to every token, waiting for the trigger in a scan that takes any
// token but an empty piece or one UTF-8 cannot read on from the previous one (magma_tc_scan), and
// allows the end of generation (gbnf_including_grammar, optional).

// Whether the grammar takes token id: llama_grammar_apply on one candidate, where an
// end-of-generation token needs a finished grammar and an empty piece is refused.
static int grammar_allows(const server *s, const magma_tc *g, int triggered, uint32_t id) {
    if (magma_tok_is_eog(s->tok, id)) return !triggered || magma_tc_done(g);
    size_t n;
    const uint8_t *p = magma_tok_piece(s->tok, id, &n);
    if (!n || !p[0]) return 0;
    if (!triggered) return !is_qwen4(s) || magma_tc_scan_allows(g, p, n) == 0;
    return magma_tc_allows(g, p, n, token_tag(s, id));
}

// llama_grammar_accept_impl: waiting, only the trigger token starts the grammar (fed as its
// text); started, it takes the token. 0, or -1 when the token leaves it.
static int grammar_accept(const server *s, const magma_tools *t, magma_tc *g, int *triggered, uint32_t id) {
    if (!*triggered) {
        if (id != s->tool_call) {
            if (!is_qwen4(s) || magma_tok_is_eog(s->tok, id)) return 0;
            size_t n;
            const uint8_t *p = magma_tok_piece(s->tok, id, &n);
            return magma_tc_scan(g, p, n);
        }
        magma_tc_start(g, t, is_qwen4(s));
        *triggered = 1;
    }
    if (magma_tok_is_eog(s->tok, id)) return magma_tc_done(g) ? 0 : -1;
    size_t n;
    const uint8_t *p = magma_tok_piece(s->tok, id, &n);
    return magma_tc_feed(g, p, n, token_tag(s, id));
}

static int allow_mask(void *ctx, uint32_t id) { return ((const uint8_t *)ctx)[id]; }

static int allow_one(void *ctx, uint32_t id) { return id == *(const uint32_t *)ctx; }

// ---------------------------------------------------------------- the request

typedef struct {
    magma_sampling smp;
    magma_penalties pen;  // smp's, its counts the server's
    int64_t n_predict;  // -1: until the context ends
    int32_t budget;
    uint32_t seed;
    int stream, include_usage, cache_prompt, parallel;
    const char *rb_msg;  // the reasoning budget message, the body's or the server's; NULL for none
    size_t rb_msg_n;
} req;

static const magma_json *field(const magma_json *body, const char *key) {
    const magma_json *v = magma_json_get(body, key);
    return v && v->type != MAGMA_J_NULL ? v : NULL;
}

static int is_num(const magma_json *v) { return v->type == MAGMA_J_INT || v->type == MAGMA_J_FLOAT; }

static double num(const magma_json *v) { return v->type == MAGMA_J_INT ? (double)v->i : v->f; }

static int refuse(char *err, size_t err_len, const char *key) {
    magma_errf(err, err_len, "'%s' is not supported by this engine", key);
    return -1;
}

static int read_float(const magma_json *body, const char *key, float *out, char *err, size_t err_len) {
    const magma_json *v = field(body, key);
    if (!v) return 0;
    if (!is_num(v)) {
        magma_errf(err, err_len, "'%s' must be a number", key);
        return -1;
    }
    *out = (float)num(v);
    return 0;
}

static int read_flag(const magma_json *body, const char *key, int *out, char *err, size_t err_len) {
    const magma_json *v = field(body, key);
    if (!v) return 0;
    if (v->type != MAGMA_J_BOOL) {
        magma_errf(err, err_len, "'%s' must be a boolean", key);
        return -1;
    }
    *out = v->b;
    return 0;
}

int magma_serve_sampling(const magma_serve_opt *o, const magma_chat_template *t, const magma_json *body,
                         magma_sampling *s, char *err, size_t err_len) {
    // thinking options the template refuses are magma_chat_render's to report
    *s = t->kind == MAGMA_CHAT_QWEN4 && magma_chat_thinks(t, body) == 0 ? o->sampling_off : o->sampling;
    if (read_float(body, "temperature", &s->temp, err, err_len) || read_float(body, "top_p", &s->top_p, err, err_len) ||
        read_float(body, "min_p", &s->min_p, err, err_len))
        return -1;
    const magma_json *v = field(body, "top_k");
    if (v) {
        if (v->type != MAGMA_J_INT || v->i < INT32_MIN || v->i > INT32_MAX)
            return magma_errf(err, err_len, "'top_k' must be an integer"), -1;
        s->top_k = (int32_t)v->i;
    }
    return 0;
}

// The request's generation fields, the server's defaults where absent. What llama-server would
// do and this engine does not is refused, so no result silently differs.
static int read_req(const server *s, const magma_json *body, req *q, char *err, size_t err_len) {
    const magma_serve_opt *o = s->o;
    *q = (req){o->sampling, {1.0f, 0.0f, 0.0f, 64, NULL, NULL, NULL}, -1, o->reasoning_budget, SEED_RANDOM, 0, 0, 1, 1, o->reasoning_budget_message,
               o->reasoning_budget_message ? strlen(o->reasoning_budget_message) : 0};
    static const struct {
        const char *key;
        double neutral;
    } neutral[] = {{"typical_p", 1}, {"top_n_sigma", -1}, {"mirostat", 0},         {"dry_multiplier", 0}, {"xtc_probability", 0},
                   {"n_probs", 0},   {"n_indent", 0},     {"t_max_predict_ms", 0}, {"n", 1}};
    for (size_t i = 0; i < sizeof neutral / sizeof *neutral; i++) {
        const magma_json *v = field(body, neutral[i].key);
        if (v && (!is_num(v) || num(v) != neutral[i].neutral)) return refuse(err, err_len, neutral[i].key);
    }
    static const char *const absent[] = {"grammar", "json_schema", "samplers", "top_logprobs", "lora"};
    for (size_t i = 0; i < sizeof absent / sizeof *absent; i++)
        if (field(body, absent[i])) return refuse(err, err_len, absent[i]);
    static const char *const off[] = {"logprobs", "echo", "reasoning_control"};
    for (size_t i = 0; i < sizeof off / sizeof *off; i++) {
        const magma_json *v = field(body, off[i]);
        if (v && !(v->type == MAGMA_J_BOOL && !v->b)) return refuse(err, err_len, off[i]);
    }
    const magma_json *v;
    if ((v = field(body, "logit_bias")) &&
        !((v->type == MAGMA_J_ARRAY && !v->arr.n) || (v->type == MAGMA_J_OBJECT && !v->obj.n)))
        return refuse(err, err_len, "logit_bias");
    if ((v = field(body, "stop")) && !((v->type == MAGMA_J_ARRAY && !v->arr.n) || (v->type == MAGMA_J_STRING && !v->str.len)))
        return refuse(err, err_len, "stop");
    // the body's message replaces the server's, an empty one with none (server-common.cpp's json_value)
    if ((v = field(body, "reasoning_budget_message"))) {
        if (v->type != MAGMA_J_STRING)
            return magma_errf(err, err_len, "'reasoning_budget_message' must be a string"), -1;
        q->rb_msg = v->str.s;
        q->rb_msg_n = v->str.len;
    }
    if ((v = field(body, "tool_choice")) && !magma_json_is_string(v, "auto"))
        return magma_errf(err, err_len, "tool_choice other than \"auto\" is not supported by this engine"), -1;
    if ((v = field(body, "response_format")) && !magma_json_is_string(magma_json_get(v, "type"), "text"))
        return magma_errf(err, err_len, "response_format other than text is not supported by this engine"), -1;
    if ((v = field(body, "reasoning_format")) && !magma_json_is_string(v, "auto") && !magma_json_is_string(v, "deepseek"))
        return refuse(err, err_len, "reasoning_format");
    if ((v = field(body, "add_generation_prompt")) && !(v->type == MAGMA_J_BOOL && v->b))
        return magma_errf(err, err_len, "add_generation_prompt false is not supported by this engine"), -1;
    if (magma_serve_sampling(o, &s->chat, body, &q->smp, err, err_len)) return -1;
    // llama-server's penalties; repetition_penalty, the name other servers give repeat_penalty, is
    // read as it (over the last repeat_last_n tokens too), and gives way to it when both are sent
    if (read_float(body, "repetition_penalty", &q->pen.repeat, err, err_len) ||
        read_float(body, "repeat_penalty", &q->pen.repeat, err, err_len) ||
        read_float(body, "frequency_penalty", &q->pen.freq, err, err_len) ||
        read_float(body, "presence_penalty", &q->pen.present, err, err_len))
        return -1;
    if (!isfinite(q->pen.repeat) || q->pen.repeat <= 0.0f || !isfinite(1.0f / q->pen.repeat))
        return magma_errf(err, err_len, "'%s' must be finite and above 0",
                          field(body, "repeat_penalty") ? "repeat_penalty" : "repetition_penalty"), -1;
    if (!isfinite(q->pen.freq) || !isfinite(q->pen.present))
        return magma_errf(err, err_len, "'frequency_penalty' and 'presence_penalty' must be finite"), -1;
    if ((v = field(body, "repeat_last_n"))) {
        if (v->type != MAGMA_J_INT || v->i < 0 || v->i > INT32_MAX)
            return magma_errf(err, err_len, "'repeat_last_n' must be an integer from 0"), -1;
        q->pen.last_n = (uint32_t)v->i;
    }
    // llama-server's n_predict with its aliases; 0 (evaluate the prompt only) is not served
    static const char *const predict[] = {"n_predict", "max_completion_tokens", "max_tokens"};
    for (size_t i = 0; i < sizeof predict / sizeof *predict; i++)
        if ((v = field(body, predict[i]))) {
            if (v->type != MAGMA_J_INT || v->i < -1 || v->i == 0 || v->i > INT32_MAX)
                return magma_errf(err, err_len, "'%s' must be -1 or a positive integer", predict[i]), -1;
            q->n_predict = v->i;
            break;
        }
    if ((v = field(body, "reasoning_budget_tokens")) || (v = field(body, "thinking_budget_tokens"))) {
        if (v->type != MAGMA_J_INT || v->i < -1 || v->i > INT32_MAX)
            return magma_errf(err, err_len, "the reasoning budget must be an integer of -1 or more"), -1;
        if (v->i != -1) q->budget = (int32_t)v->i;  // -1: the server's --reasoning-budget
    }
    if ((v = field(body, "seed"))) {
        if (v->type != MAGMA_J_INT || v->i < -1 || v->i > UINT32_MAX)
            return magma_errf(err, err_len, "'seed' must be an integer from -1 to 4294967295"), -1;
        q->seed = v->i == -1 ? SEED_RANDOM : (uint32_t)v->i;
    }
    if (read_flag(body, "stream", &q->stream, err, err_len) ||
        read_flag(body, "cache_prompt", &q->cache_prompt, err, err_len) ||
        read_flag(body, "parallel_tool_calls", &q->parallel, err, err_len))
        return -1;
    if ((v = field(body, "stream_options"))) {
        if (v->type != MAGMA_J_OBJECT) return magma_errf(err, err_len, "'stream_options' must be an object"), -1;
        if (read_flag(v, "include_usage", &q->include_usage, err, err_len)) return -1;
    }
    return 0;
}

// ---------------------------------------------------------------- the response

typedef enum { STOP_NONE, STOP_LIMIT, STOP_EOS } stop_type;

// The content block an Anthropic stream has open.
typedef enum { BLOCK_NONE, BLOCK_THINKING, BLOCK_TEXT } block_type;

typedef struct {
    api fmt;
    char id[sizeof "chatcmpl-" + ID_CHARS];
    long long created;
    const char *model;
    size_t n_prompt, n_cached, n_gen;
    double t_start, t_prompt_last, t_gen_last;
    stop_type stop;
    // streaming: what was sent of the reply so far (role_sent: OpenAI's role chunk, Anthropic's
    // message_start)
    int role_sent;
    size_t sent_reasoning, sent_content;
    uint32_t sent_calls;
    char (*call_id)[ID_CHARS + 1];
    uint32_t n_call_id;
    block_type open;    // Anthropic: the block open, and the index the next block takes
    uint32_t n_block;
} answer;

static void random_id(char *out, size_t n) {
    static const char chars[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (size_t i = 0; i < n; i++) out[i] = chars[arc4random_uniform(sizeof chars - 1)];
    out[n] = 0;
}

// The id of call i, the same in every chunk and in the final message (set_tool_call_ids).
static const char *call_id(answer *a, uint32_t i) {
    if (i >= a->n_call_id) {
        char(*more)[ID_CHARS + 1] = realloc(a->call_id, (size_t)(i + 1) * sizeof *more);
        if (!more) return NULL;
        a->call_id = more;
        for (; a->n_call_id <= i; a->n_call_id++) random_id(a->call_id[a->n_call_id], ID_CHARS);
    }
    return a->call_id[i];
}

static const char *finish_name(const answer *a, const magma_reply *rep) {
    if (a->stop == STOP_EOS) return rep->n_call ? "tool_calls" : "stop";
    return "length";
}

static void w_usage(jw *w, const answer *a) {
    w_f(w, "{\"completion_tokens\":%zu,\"prompt_tokens\":%zu,\"total_tokens\":%zu,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%zu}}", a->n_gen, a->n_prompt, a->n_gen + a->n_prompt,
        a->n_cached);
}

// server_slot_stats::to_json: the prompt's time runs from the start to the first token's
// sampling, the generation's from there to the last token's; the first token costs no step.
static void w_timings(jw *w, const answer *a) {
    const size_t n_proc = a->n_prompt - a->n_cached, steps = a->n_gen ? a->n_gen - 1 : 0;
    const double prompt_ms = a->t_prompt_last > 0 ? (a->t_prompt_last - a->t_start) * 1e3 : 0;
    double gen_ms = 0;
    if (a->t_gen_last > 0) gen_ms = a->t_gen_last - a->t_prompt_last < 1e-6 ? 1e-3 : (a->t_gen_last - a->t_prompt_last) * 1e3;
    w_f(w, "{\"cache_n\":%zu,\"prompt_n\":%zu,\"prompt_ms\":", a->n_cached, n_proc);
    w_num(w, prompt_ms);
    w_s(w, ",\"prompt_per_token_ms\":");
    w_num(w, n_proc ? prompt_ms / n_proc : 0);
    w_s(w, ",\"prompt_per_second\":");
    w_num(w, prompt_ms > 0 ? 1e3 / prompt_ms * n_proc : 0);
    w_f(w, ",\"predicted_n\":%zu,\"predicted_ms\":", a->n_gen);
    w_num(w, gen_ms);
    w_s(w, ",\"predicted_per_token_ms\":");
    w_num(w, steps ? gen_ms / steps : 0);
    w_s(w, ",\"predicted_per_second\":");
    w_num(w, gen_ms > 0 ? 1e3 / gen_ms * steps : 0);
    w_s(w, "}");
}

static void w_call(jw *w, answer *a, const magma_reply *rep, uint32_t i, int with_index) {
    const char *id = call_id(a, i);
    if (!id) {
        w->oom = 1;
        return;
    }
    if (with_index) w_f(w, "{\"index\":%u,\"id\":\"%s\",", i, id);
    else w_s(w, "{");
    w_s(w, "\"type\":\"function\",\"function\":{\"name\":");
    w_str(w, rep->call[i].name.p, rep->call[i].name.n);
    w_s(w, ",\"arguments\":");
    w_str(w, rep->call[i].args.p, rep->call[i].args.n);
    w_s(w, "}");
    if (!with_index) w_f(w, ",\"id\":\"%s\"", id);
    w_s(w, "}");
}

static void w_tail(jw *w, const answer *a, const char *object) {
    w_f(w, ",\"created\":%lld,\"id\":\"%s\",\"model\":", a->created, a->id);
    w_cstr(w, a->model);
    w_f(w, ",\"system_fingerprint\":\"%s\",\"object\":\"%s\"", FINGERPRINT, object);
}

// to_json_oaicompat_chat with common_chat_msg::to_json_oaicompat's message.
static void w_final(jw *w, answer *a, const magma_reply *rep) {
    w_f(w, "{\"choices\":[{\"finish_reason\":\"%s\",\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
        finish_name(a, rep));
    w_str(w, rep->content.p ? rep->content.p : "", rep->content.n);
    if (rep->reasoning.n) {
        w_s(w, ",\"reasoning_content\":");
        w_str(w, rep->reasoning.p, rep->reasoning.n);
    }
    if (rep->n_call) {
        w_s(w, ",\"tool_calls\":[");
        for (uint32_t i = 0; i < rep->n_call; i++) {
            if (i) w_s(w, ",");
            w_call(w, a, rep, i, 0);
        }
        w_s(w, "]");
    }
    w_s(w, "}}]");
    w_f(w, ",\"created\":%lld,\"model\":", a->created);
    w_cstr(w, a->model);
    w_f(w, ",\"system_fingerprint\":\"%s\",\"object\":\"chat.completion\",\"usage\":", FINGERPRINT);
    w_usage(w, a);
    w_f(w, ",\"id\":\"%s\",\"timings\":", a->id);
    w_timings(w, a);
    w_s(w, "}");
}

// One chat.completion.chunk event; delta is written by the caller between the two halves.
static void chunk_begin(jw *w, const char *finish) {
    w->b.n = 0;
    w->oom = 0;
    w_s(w, "{\"choices\":[{\"finish_reason\":");
    if (finish) w_f(w, "\"%s\"", finish);
    else w_s(w, "null");
    w_s(w, ",\"index\":0,\"delta\":");
}

static int chunk_send(magma_http_req *r, jw *w, const answer *a, int timings) {
    w_s(w, "}]");
    w_tail(w, a, "chat.completion.chunk");
    if (timings) {
        w_s(w, ",\"timings\":");
        w_timings(w, a);
    }
    w_s(w, "}");
    if (w->oom) return -1;
    return magma_http_sse_send(r, w->b.p, w->b.n);
}

// The reply's growth since the last call as llama-server's diffs: the role first, then reasoning
// and content text appended, then each tool call whole once its </function> is read (llama-server
// streams a call's arguments as they grow; whole calls are a simplification). 0, or -1 when the
// client is gone or out of memory.
static int send_diffs(magma_http_req *r, jw *w, answer *a, const magma_reply *rep, int final) {
    if (!a->role_sent) {
        chunk_begin(w, NULL);
        w_s(w, "{\"role\":\"assistant\",\"content\":null}");
        if (chunk_send(r, w, a, 0)) return -1;
        a->role_sent = 1;
    }
    if (rep->reasoning.n > a->sent_reasoning) {
        chunk_begin(w, NULL);
        w_s(w, "{\"reasoning_content\":");
        w_str(w, rep->reasoning.p + a->sent_reasoning, rep->reasoning.n - a->sent_reasoning);
        w_s(w, "}");
        if (chunk_send(r, w, a, 0)) return -1;
        a->sent_reasoning = rep->reasoning.n;
    }
    if (rep->content.n > a->sent_content) {
        chunk_begin(w, NULL);
        w_s(w, "{\"content\":");
        w_str(w, rep->content.p + a->sent_content, rep->content.n - a->sent_content);
        w_s(w, "}");
        if (chunk_send(r, w, a, 0)) return -1;
        a->sent_content = rep->content.n;
    }
    for (; a->sent_calls < rep->n_call && (final || rep->call[a->sent_calls].closed); a->sent_calls++) {
        chunk_begin(w, NULL);
        w_s(w, "{\"tool_calls\":[");
        w_call(w, a, rep, a->sent_calls, 1);
        w_s(w, "]}");
        if (chunk_send(r, w, a, 0)) return -1;
    }
    return 0;
}

// to_json_oaicompat_chat_stream's end: the finish chunk, the usage chunk when asked, the
// timings on the last, then [DONE].
static int send_end(magma_http_req *r, jw *w, answer *a, const magma_reply *rep, int include_usage) {
    chunk_begin(w, finish_name(a, rep));
    w_s(w, "{}");
    if (chunk_send(r, w, a, !include_usage)) return -1;
    if (include_usage) {
        w->b.n = 0;
        w_s(w, "{\"choices\":[]");
        w_tail(w, a, "chat.completion.chunk");
        w_s(w, ",\"usage\":");
        w_usage(w, a);
        w_s(w, ",\"timings\":");
        w_timings(w, a);
        w_s(w, "}");
        if (w->oom || magma_http_sse_send(r, w->b.p, w->b.n)) return -1;
    }
    static const char done[] = "[DONE]";
    return magma_http_sse_send(r, done, sizeof done - 1);
}

// ---------------------------------------------------------------- the response, Anthropic's shape

// server_task_result_cmpl_final::to_json_anthropic and the stream's events (llama.cpp b3f8560,
// tools/server/server-task.cpp), with two departures for clients written against Anthropic's own
// API: the stream closes each content block before the next opens, as that API does (llama-server
// keeps them open until the end), and the usage carries both cache fields everywhere.

static const char *stop_reason(const answer *a, const magma_reply *rep) {
    if (a->stop == STOP_EOS) return rep->n_call ? "tool_use" : "end_turn";
    return "max_tokens";
}

// The prompt's tokens read from the cache are cache_read_input_tokens, the rest input_tokens.
static void w_a_usage(jw *w, const answer *a, size_t n_out) {
    w_f(w, "{\"input_tokens\":%zu,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":%zu,"
        "\"output_tokens\":%zu}", a->n_prompt - a->n_cached, a->n_cached, n_out);
}

// A call's arguments as tool_use input: llama-server parses them, an object when they do not parse.
static int args_json(const magma_reply *rep, uint32_t i) {
    char perr[8];
    magma_json_doc *d = magma_json_parse(rep->call[i].args.p ? rep->call[i].args.p : "", rep->call[i].args.n, perr,
                                         sizeof perr);
    magma_json_free(d);
    return d != NULL;
}

static void w_a_tool_use(jw *w, answer *a, const magma_reply *rep, uint32_t i, int with_input) {
    const char *id = call_id(a, i);
    if (!id) {
        w->oom = 1;
        return;
    }
    w_f(w, "{\"type\":\"tool_use\",\"id\":\"%s\",\"name\":", id);
    w_str(w, rep->call[i].name.p, rep->call[i].name.n);
    w_s(w, ",\"input\":");
    if (with_input && args_json(rep, i)) w_raw(w, rep->call[i].args.p, rep->call[i].args.n);
    else w_s(w, "{}");
    w_s(w, "}");
}

static void w_a_final(jw *w, answer *a, const magma_reply *rep) {
    w_f(w, "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[", a->id);
    int n = 0;
    if (rep->reasoning.n) {
        w_s(w, "{\"type\":\"thinking\",\"thinking\":");
        w_str(w, rep->reasoning.p, rep->reasoning.n);
        w_s(w, ",\"signature\":\"\"}");  // a local model signs nothing
        n++;
    }
    if (rep->content.n) {
        w_s(w, n++ ? ",{\"type\":\"text\",\"text\":" : "{\"type\":\"text\",\"text\":");
        w_str(w, rep->content.p, rep->content.n);
        w_s(w, "}");
    }
    for (uint32_t i = 0; i < rep->n_call; i++) {
        if (n++) w_s(w, ",");
        w_a_tool_use(w, a, rep, i, 1);
    }
    w_s(w, "],\"model\":");
    w_cstr(w, a->model);
    w_f(w, ",\"stop_reason\":\"%s\",\"stop_sequence\":null,\"usage\":", stop_reason(a, rep));
    w_a_usage(w, a, a->n_gen);
    w_s(w, ",\"timings\":");
    w_timings(w, a);
    w_s(w, "}");
}

// One event of the stream: w holds its data.
static int a_send(magma_http_req *r, jw *w, const char *event) {
    if (w->oom) return -1;
    return magma_http_sse_event(r, event, w->b.p, w->b.n);
}

static void a_begin(jw *w) {
    w->b.n = 0;
    w->oom = 0;
}

static int a_block_start(magma_http_req *r, jw *w, answer *a, block_type type) {
    a_begin(w);
    w_f(w, "{\"type\":\"content_block_start\",\"index\":%u,\"content_block\":", a->n_block);
    w_s(w, type == BLOCK_THINKING ? "{\"type\":\"thinking\",\"thinking\":\"\"}}" : "{\"type\":\"text\",\"text\":\"\"}}");
    a->open = type;
    return a_send(r, w, "content_block_start");
}

// A delta of the open block: kind is its type, field the member that holds text.
static int a_delta(magma_http_req *r, jw *w, const answer *a, const char *kind, const char *field, const char *s,
                   size_t n) {
    a_begin(w);
    w_f(w, "{\"type\":\"content_block_delta\",\"index\":%u,\"delta\":{\"type\":\"%s\",\"%s\":", a->n_block, kind, field);
    w_str(w, s, n);
    w_s(w, "}}");
    return a_send(r, w, "content_block_delta");
}

// Closes the open block; a thinking block first gets its (empty) signature, as the API requires.
static int a_block_stop(magma_http_req *r, jw *w, answer *a) {
    if (a->open == BLOCK_NONE) return 0;
    if (a->open == BLOCK_THINKING && a_delta(r, w, a, "signature_delta", "signature", "", 0)) return -1;
    a_begin(w);
    w_f(w, "{\"type\":\"content_block_stop\",\"index\":%u}", a->n_block);
    a->open = BLOCK_NONE;
    a->n_block++;
    return a_send(r, w, "content_block_stop");
}

// send_diffs in Anthropic's events: message_start first, then the reasoning in a thinking block,
// the content in a text block, each tool call whole as a tool_use block once its </function> is read.
static int a_send_diffs(magma_http_req *r, jw *w, answer *a, const magma_reply *rep, int final) {
    if (!a->role_sent) {
        a_begin(w);
        w_f(w, "{\"type\":\"message_start\",\"message\":{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\","
            "\"content\":[],\"model\":", a->id);
        w_cstr(w, a->model);
        w_s(w, ",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":");
        w_a_usage(w, a, 0);
        w_s(w, "}}");
        if (a_send(r, w, "message_start")) return -1;
        a->role_sent = 1;
    }
    if (rep->reasoning.n > a->sent_reasoning) {
        if (a->open != BLOCK_THINKING && (a_block_stop(r, w, a) || a_block_start(r, w, a, BLOCK_THINKING))) return -1;
        if (a_delta(r, w, a, "thinking_delta", "thinking", rep->reasoning.p + a->sent_reasoning,
                    rep->reasoning.n - a->sent_reasoning))
            return -1;
        a->sent_reasoning = rep->reasoning.n;
    }
    if (rep->content.n > a->sent_content) {
        if (a->open != BLOCK_TEXT && (a_block_stop(r, w, a) || a_block_start(r, w, a, BLOCK_TEXT))) return -1;
        if (a_delta(r, w, a, "text_delta", "text", rep->content.p + a->sent_content, rep->content.n - a->sent_content))
            return -1;
        a->sent_content = rep->content.n;
    }
    for (; a->sent_calls < rep->n_call && (final || rep->call[a->sent_calls].closed); a->sent_calls++) {
        const uint32_t i = a->sent_calls;
        if (a_block_stop(r, w, a)) return -1;
        a_begin(w);
        w_f(w, "{\"type\":\"content_block_start\",\"index\":%u,\"content_block\":", a->n_block);
        w_a_tool_use(w, a, rep, i, 0);
        w_s(w, "}");
        if (a_send(r, w, "content_block_start")) return -1;
        const int ok = args_json(rep, i);
        if (a_delta(r, w, a, "input_json_delta", "partial_json", ok ? rep->call[i].args.p : "{}",
                    ok ? rep->call[i].args.n : 2))
            return -1;
        a_begin(w);
        w_f(w, "{\"type\":\"content_block_stop\",\"index\":%u}", a->n_block++);
        if (a_send(r, w, "content_block_stop")) return -1;
    }
    return 0;
}

// The stream's end: the open block closed, message_delta with the stop reason, the usage and the
// timings, then message_stop.
static int a_send_end(magma_http_req *r, jw *w, answer *a, const magma_reply *rep) {
    if (a_block_stop(r, w, a)) return -1;
    a_begin(w);
    w_f(w, "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\",\"stop_sequence\":null},\"usage\":",
        stop_reason(a, rep));
    w_a_usage(w, a, a->n_gen);
    w_s(w, ",\"timings\":");
    w_timings(w, a);
    w_s(w, "}");
    if (a_send(r, w, "message_delta")) return -1;
    a_begin(w);
    w_s(w, "{\"type\":\"message_stop\"}");
    return a_send(r, w, "message_stop");
}

// ---------------------------------------------------------------- chat completions

typedef enum { FROM_START, FROM_CACHE, FROM_CHECKPOINT, FROM_DISK } prompt_start;

// Reads the state on disk of the first k tokens of ids into the slot. 0, or -1 with the slot to
// reset.
static int disk_begin(server *s, int entry, const uint32_t *ids, size_t k) {
    char err[512];
    const double t = now_s();
    s->ck_pos = -1;  // void after a read (fwd.h)
    if (magma_states_load(s->st, entry, s->f, err, sizeof err) != 0) {
        fprintf(stderr, "states: %s; the prompt goes from the start\n", err);
        return -1;
    }
    s->n_cache = 0;
    for (size_t i = 0; i < k; i++)
        if (cache_push(s, ids[i])) {
            fprintf(stderr, "states: out of memory; the prompt goes from the start\n");
            return -1;
        }
    fprintf(stderr, "states: %zu positions read from disk in %.2f s\n", k, now_s() - t);
    return 0;
}

// Where the prompt's computation starts: after the longest of the tokens the forward holds when
// the prompt begins with them all, the checkpoint when the prompt agrees with the slot up to it,
// and the states on disk the prompt begins with (the first of them on a tie); else at 0.
// The prompt's tokens the slot holds at its start; none without cache_prompt.
static size_t cache_common(const server *s, const uint32_t *ids, size_t n, int cache_prompt) {
    size_t common = 0;
    if (cache_prompt)
        while (common < s->n_cache && common < n && s->cache[common] == ids[common]) common++;
    return common;
}

static size_t prompt_begin(server *s, const uint32_t *ids, size_t n, int cache_prompt, prompt_start *how) {
    char err[512];
    const size_t common = cache_common(s, ids, n, cache_prompt);
    const size_t in_slot = s->n_cache && common == s->n_cache && common < n && magma_fwd_position(s->f) == s->n_cache
                               ? common : 0,
                 at_ck = s->ck_pos > 0 && (size_t)s->ck_pos <= common && (size_t)s->ck_pos < n ? (size_t)s->ck_pos : 0;
    int entry = -1;
    const size_t on_disk = s->st && cache_prompt ? magma_states_match(s->st, ids, n, &entry) : 0;
    if (in_slot && in_slot >= at_ck && in_slot >= on_disk) {
        *how = FROM_CACHE;
        return common;
    }
    if (at_ck && at_ck >= on_disk) {
        s->ck_pos = -1;  // restored once (fwd.h)
        if (magma_fwd_restore(s->f, s->ck, err, sizeof err) == 0) {
            s->n_cache = at_ck;
            *how = FROM_CHECKPOINT;
            return at_ck;
        }
        fprintf(stderr, "checkpoint not restored, the prompt goes from the start: %s\n", err);
    } else if (on_disk && disk_begin(s, entry, ids, on_disk) == 0) {
        *how = FROM_DISK;
        return on_disk;
    }
    magma_fwd_reset(s->f);
    s->ck_pos = -1;
    s->n_cache = 0;
    *how = FROM_START;
    return 0;
}

// Prints a change of the thermal state since *last, which a request keeps from its start, so a
// slow stretch of a reply has its cause in the log. A running request is not stopped: the next
// one is refused until the Mac is cool.
static void thermal_follow(int *last, size_t n_gen) {
    const int now = magma_thermal_state();
    if (now == *last) return;
    const char *is = magma_thermal_name(now), *was = magma_thermal_name(*last);
    fprintf(stderr, "chat: thermal state %s after %zu generated tokens, it was %s\n", is ? is : "unknown", n_gen,
            was ? was : "unknown");
    *last = now;
}

// What the disk gave the process up to a moment: all its bytes (the expert reads, the mappings'
// pages, the drafter's codebooks), those of the expert reads and their seconds, and the page
// faults that waited on the disk (a mapping's page or one swapped out). Two marks around the wait
// for a reply's first token tell which of them held it.
typedef struct {
    double disk, expert_bytes, expert_s;
    long disk_faults;
} io_mark;

static io_mark io_now(const server *s) {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    const magma_experts *x = magma_fwd_experts(s->f);
    const magma_experts_stats e = x ? magma_experts_load_stats(x) : (magma_experts_stats){0};
    return (io_mark){magma_disk_read_bytes(), (double)e.bytes, e.seconds, r.ru_majflt};
}

// The end of the prompt's leading system messages, the head that conversations with the same
// tools and instructions share: the position after the last one's <|im_end|>, 0 when the prompt
// does not start with one.
static size_t system_head(const server *s, const magma_bytes *prompt, const uint32_t *ids, size_t n) {
    static const char open[] = "<|im_start|>system\n", close[] = "<|im_end|>\n";
    const char *p = prompt->p, *const end = prompt->p + prompt->n;
    size_t blocks = 0;
    while ((size_t)(end - p) >= sizeof open - 1 && memcmp(p, open, sizeof open - 1) == 0) {
        const char *c = memmem(p, (size_t)(end - p), close, sizeof close - 1);
        if (!c) break;
        p = c + sizeof close - 1;
        blocks++;
    }
    for (size_t i = 0; blocks && s->im_end >= 0 && i < n; i++)
        if (ids[i] == (uint32_t)s->im_end && --blocks == 0) return i + 1;
    return 0;
}

// The forward's stop check during a request's prompt (magma_fwd_set_stop): the client hung up.
static int client_gone(void *r) { return magma_http_gone(r); }

// The driver's keep and rest with --keep-warm; a failure stops the server.
static void keep_warm(server *s) {
    if (!s->o->keep_warm_s || s->failed) return;
    s->drv->keep(s->drv->ctx);
    s->kept = 1;
}
static void keep_rest(server *s) {
    if (!s->kept) return;
    s->kept = 0;
    if (s->drv->rest(s->drv->ctx) != 0) s->failed = 1;
}

// llama.cpp's reasoning_budget_forced (server-schema.cpp): the budget message's tokens, then the
// first end tag. Fewer tokens than the body's bytes, so under MAGMA_HTTP_MAX_BODY and UINT32_MAX.
// 0, or -1 when out of memory.
static int forced_tokens(const server *s, const req *q, uint32_t **ids, size_t *n, size_t *cap) {
    if (q->rb_msg_n && magma_tok_encode(s->tok, (const uint8_t *)q->rb_msg, q->rb_msg_n, 0, ids, n, cap)) return -1;
    const magma_rb_seq *e = &s->ends[0];
    if (*n + e->n > *cap) {
        uint32_t *more = realloc(*ids, (*n + e->n) * sizeof *more);
        if (!more) return -1;
        *ids = more;
        *cap = *n + e->n;
    }
    memcpy(*ids + *n, e->seq, e->n * sizeof *e->seq);
    *n += e->n;
    return 0;
}

// A chat request: an OpenAI chat completions body, answered in the shape of the API it came in by
// (an Anthropic request arrives converted).
static void chat(server *s, magma_http_req *r, const char *body_text, size_t body_n, api fmt) {
    static const char *const how_name[] = {"from the start", "after the cached tokens", "from the checkpoint",
                                           "from a state on disk"};
    char err[512];
    magma_json_doc *d = magma_json_parse(body_text, body_n, err, sizeof err);
    magma_bytes prompt = {0};
    magma_plain_spans plain = {0};  // what the prompt takes from the request
    reply_text text = {0};
    uint32_t *ids = NULL, *gp = NULL, *forced = NULL;
    size_t n_ids = 0, cap_ids = 0, n_gp = 0, cap_gp = 0, gen_at = 0, n_forced = 0, cap_forced = 0;
    magma_tools tools = {0};
    magma_reply rep = {0};
    magma_reply_stream grown = {0};  // the streamed parses
    answer a = {.model = s->o->model_path, .created = (long long)time(NULL)};
    jw w = {0};
    req q;
    int streaming = 0;
    // the wait for the first token: its marks and when the prompt's start was found and computed
    io_mark io_start = {0}, io_first = {0};
    double t_begun = 0, t_computed = 0;
    int begun = 0;            // the prompt's turn came: a request refused before it leaves a rested model at rest
    size_t pos = 0;           // where the next token goes
    int64_t last = -1;        // the pick not yet fed, for a forward queued ahead (magma_serve_driver's settle)
    const char *fail = NULL;  // a server error after the request was accepted
    a.fmt = fmt;
    const char *prefix = fmt == API_ANTHROPIC ? "msg_" : "chatcmpl-";
    memcpy(a.id, prefix, strlen(prefix));
    random_id(a.id + strlen(prefix), ID_CHARS);
    if (!d) {
        api_error(r, fmt, 400, err);
        goto done;
    }
    const magma_json *body = magma_json_root(d);
    if (read_req(s, body, &q, err, sizeof err) || magma_chat_render(&s->chat, body, &prompt, &gen_at, &plain, err, sizeof err) ||
        magma_tools_read(s->chat.kind, magma_json_get(body, "tools"), &tools, err, sizeof err)) {
        api_error(r, fmt, 400, err);
        goto done;
    }
    if (tools.warnings.n)  // as upstream's check_errors prints them
        fprintf(stderr, "WARNING: JSON schema conversion was incomplete: %.*s\n", (int)tools.warnings.n, tools.warnings.p);
    tools.parallel = q.parallel;
    const char *gen = prompt.p + gen_at;
    const size_t gen_n = prompt.n - gen_at, pre = strlen(GEN_PREFIX);
    if (gen_n < pre || memcmp(gen, GEN_PREFIX, pre) != 0) {
        api_error(r, fmt, 500, "the generation prompt does not start the assistant's turn");
        goto done;
    }
    if (magma_tok_encode_plain(s->tok, (const uint8_t *)prompt.p, prompt.n, &plain, 1, &ids, &n_ids, &cap_ids) ||
        magma_tok_encode(s->tok, (const uint8_t *)gen, gen_n, 0, &gp, &n_gp, &cap_gp) ||
        forced_tokens(s, &q, &forced, &n_forced, &cap_forced) || reply_begin(s, gen, gen_n, gp, n_gp, &text)) {
        api_error(r, fmt, 500, "out of memory");
        goto done;
    }
    if (n_ids >= s->o->n_ctx && fmt == API_ANTHROPIC) {
        // Anthropic's own wording for a prompt over the context, the text its clients look for
        magma_errf(err, sizeof err, "prompt is too long: %zu tokens > %u maximum", n_ids, s->o->n_ctx);
        api_error(r, fmt, 400, err);
        goto done;
    }
    if (n_ids >= s->o->n_ctx) {
        magma_errf(err, sizeof err, "request (%zu tokens) exceeds the available context size (%u tokens), try "
                 "increasing it", n_ids, s->o->n_ctx);
        // format_error_response with the two fields llama-server adds for this error
        w_s(&w, "{\"error\":{\"code\":400,\"message\":");
        w_cstr(&w, err);
        w_f(&w, ",\"type\":\"exceed_context_size_error\",\"n_prompt_tokens\":%zu,\"n_ctx\":%u}}", n_ids, s->o->n_ctx);
        send_json(r, 400, &w);
        fprintf(stderr, "chat: %s\n", err);
        goto done;
    }

    // A request starts as a heavy command does, only on a cool Mac; a client retries a 503.
    int thermal = magma_thermal_state();
    if (!magma_thermal_cool(thermal)) {
        const char *name = magma_thermal_name(thermal);
        magma_errf(err, sizeof err, "the Mac's thermal state is %s: let it cool and send the request again",
                   name ? name : "unknown");
        api_error(r, fmt, 503, err);
        goto done;
    }
    if (magma_awake_begin("magma: a request is running", err, sizeof err) != 0)
        fprintf(stderr, "chat: warning, %s; an idle sleep can stop the request\n", err);
    // A request read from the queue after its client gave up costs no prompt.
    if (magma_http_gone(r)) goto gone;

    // the prompt; a conversation's checkpoint this prompt does not go on from is written first,
    // while the slot still holds its tokens
    if (conv_pending(s) && cache_common(s, ids, n_ids, q.cache_prompt) < (size_t)s->ck_pos)
        conv_write(s, "before a switch");
    io_start = io_now(s);
    a.t_start = now_s();
    // A rested model's dropped weights are read back here, inside the wait for the first token.
    begun = 1;
    keep_warm(s);
    a.n_prompt = n_ids;
    int roomed = !s->drv->room || s->drv->room(s->drv->ctx, (uint32_t)n_ids) == 0;
    prompt_start how;
    const size_t start = prompt_begin(s, ids, n_ids, q.cache_prompt, &how);
    if (roomed && s->drv->room) roomed = s->drv->room(s->drv->ctx, (uint32_t)n_ids) == 0;
    t_begun = now_s();
    a.n_cached = start;
    if (!roomed) {
        s->failed = 1;
        fail = "the forward failed";
        goto failed;
    }
    // start < n_ids (prompt_begin), so the run after the checkpoint is never empty.
    const size_t save_at = n_ids > CHECKPOINT_BACK && n_ids - CHECKPOINT_BACK > start ? n_ids - CHECKPOINT_BACK : start;
    // With states on disk, the leading system messages' state too when no file holds it: the
    // prompt's first run stops there.
    size_t sys_at = start;
    if (s->st && q.cache_prompt) {
        const size_t k = system_head(s, &prompt, ids, n_ids);
        if (k > start && k < save_at && !magma_states_has(s->st, ids, (uint32_t)k)) sys_at = k;
    }
    s->sys_pos = 0;
    s->ck_new = 0;
    // The sampler's first cut (magma_sample): the best token at temperature 0, else top-k's. Penalties
    // look among more, and past them when they push too many down; every logit when they raise some.
    uint32_t top = q.smp.temp <= 0 ? 1 : q.smp.top_k > 0 ? (uint32_t)q.smp.top_k : 0;
    if (magma_pen_on(&q.pen)) {
        top = magma_pen_top(&q.pen, top);
        memset(s->seen, 0, s->n_vocab * sizeof *s->seen);
        q.pen.count = s->seen;
        q.pen.whole = s->drv->whole;
        q.pen.whole_ctx = s->drv->ctx;
        q.smp.pen = &q.pen;
    }
    s->drv->top(s->drv->ctx, top);
    const size_t cut[3] = {sys_at, save_at, n_ids};
    for (int run = 0; run < 3; run++) {
        const size_t from = run ? cut[run - 1] : start, to = cut[run];
        // A save folds a kept step's tokens on the GPU first: a failure is the forward's.
        magma_fwd_checkpoint *ck = run == 1 && sys_at > start ? s->sys_ck : run == 2 ? s->ck : NULL;
        if (ck && magma_fwd_save(s->f, ck, err, sizeof err) != 0) {
            fprintf(stderr, "chat: save: %s\n", err);
            s->failed = 1;
            fail = "the forward failed";
            goto failed;
        }
        if (run == 1 && ck) s->sys_pos = sys_at;
        if (run == 2) {
            s->ck_pos = (int64_t)save_at;
            s->ck_new = 1;
        }
        if (from == to) continue;
        // A client that hangs up stops the prompt between micro-batches; the slot keeps what was
        // computed, as after a shorter prompt.
        magma_fwd_set_stop(s->f, client_gone, r);
        const int rc_prompt = s->drv->prompt(s->drv->ctx, ids + from, (uint32_t)(to - from), (uint32_t)from);
        magma_fwd_set_stop(s->f, NULL, NULL);
        if (rc_prompt < 0) {
            s->failed = 1;
            fail = "the forward failed";
            goto failed;
        }
        const size_t held = rc_prompt ? magma_fwd_position(s->f) : to;
        for (size_t i = from; i < held; i++)
            if (cache_push(s, ids[i])) {
                fail = "out of memory";
                goto failed;
            }
        if (rc_prompt) {
            fprintf(stderr, "chat: the client hung up during the prompt, %zu of its %zu tokens computed\n", held, n_ids);
            goto gone;
        }
    }
    t_computed = now_s();

    // the samplers: the reasoning budget fed the generation prompt, the grammar waiting
    magma_rbudget rb;
    magma_rb_init(&rb, q.budget, s->think, s->ends, s->n_ends, forced, (uint32_t)n_forced);
    for (size_t i = 0; i < n_gp; i++) {
        size_t n;
        const uint8_t *p = reply_piece(s, gp[i], &n);
        magma_rb_accept(&rb, gp[i], utf8_complete(p, n));
    }
    magma_tc tc = {0};
    int triggered = 0;
    magma_mt rng;
    magma_mt_seed(&rng, q.seed == SEED_RANDOM ? arc4random() : q.seed);
    // A request that names its seed gets llama.cpp's draw; the others may share theirs with a drafter.
    const uint64_t noise = (uint64_t)arc4random() << 32 | arc4random();
    const int shared = s->drv->draw(s->drv->ctx, q.seed == SEED_RANDOM && q.smp.temp > 0, noise, q.smp.temp);
    if (q.stream) {
        if (magma_http_sse_begin(r)) goto gone;
        streaming = 1;
    }
    for (size_t i = 0; q.smp.pen && i < n_ids; i++) magma_pen_add(&q.pen, ids, i + 1);
    pos = n_ids;
    for (;;) {
        const float *logits = s->drv->logits(s->drv->ctx);
        // common_sampler_sample: the budget's forced token, else the chain, then the grammar's
        // check of its pick and a resample under the grammar when it refuses
        const int grammar_on = tools.n && (is_qwen4(s) || rb.state == MAGMA_RB_IDLE || rb.state == MAGMA_RB_DONE);
        const int64_t forced = magma_rb_forced(&rb);
        uint32_t id;
        if (forced >= 0) {
            uint32_t only = (uint32_t)forced;
            id = magma_sample(&q.smp, &rng, logits, s->n_vocab, allow_one, &only, s->cand);
        } else {
            id = shared ? magma_sample_noise(&q.smp, noise, pos, logits, s->n_vocab, NULL, NULL, s->cand)
                        : magma_sample(&q.smp, &rng, logits, s->n_vocab, NULL, NULL, s->cand);
            if (grammar_on && (triggered || is_qwen4(s)) && !grammar_allows(s, &tc, triggered, id)) {
                size_t n_ok = 0;
                for (uint32_t t = 0; t < s->n_vocab; t++) {
                    s->mask[t] = (uint8_t)grammar_allows(s, &tc, triggered, t);
                    n_ok += s->mask[t];
                }
                if (!n_ok) {
                    fail = "the tool-call grammar allows no token";
                    goto failed;
                }
                s->drv->whole(s->drv->ctx);  // the allowed tokens may all lie past the best few
                id = magma_sample(&q.smp, &rng, logits, s->n_vocab, allow_mask, s->mask, s->cand);
            }
        }
        last = id;
        // common_sampler_accept: the grammar takes the token when it applied before the budget
        // moved; the budget ending on an end tag replays the tag into a lazy grammar, which starts
        // it when the tag is <tool_call> (Qwen4's grammar, never off, takes the token as it is)
        size_t plen;
        const uint8_t *piece = reply_piece(s, id, &plen);
        magma_rb_accept(&rb, id, utf8_complete(piece, plen));
        if (tools.n && !grammar_on && rb.state == MAGMA_RB_DONE && rb.end_match >= 0) {
            const magma_rb_seq *e = &s->ends[rb.end_match];
            for (uint32_t k = 0; k < e->n; k++)
                if (grammar_accept(s, &tools, &tc, &triggered, e->seq[k])) {
                    fail = "the reply left the tool-call grammar";
                    goto failed;
                }
        }
        if (grammar_on && grammar_accept(s, &tools, &tc, &triggered, id)) {
            fail = "the reply left the tool-call grammar";
            goto failed;
        }
        a.n_gen++;
        const double t_now = now_s();
        if (a.n_gen == 1) {
            a.t_prompt_last = t_now;
            io_first = io_now(s);
        }
        a.t_gen_last = t_now;
        if (reply_put(s, &text, piece, plen, token_tag(s, id))) {
            fail = "out of memory";
            goto failed;
        }
        // process_token's order: the context, then max_tokens, then an end-of-generation token
        int more = 1;
        if (pos + 1 >= s->o->n_ctx) a.stop = STOP_LIMIT, more = 0;
        if (more && q.n_predict >= 0 && a.n_gen >= (size_t)q.n_predict) a.stop = STOP_LIMIT, more = 0;
        if (magma_tok_is_eog(s->tok, id)) a.stop = STOP_EOS, more = 0;
        if (streaming && more && utf8_whole((const uint8_t *)text.text.p, text.text.n) == text.text.n) {
            const int prc = reply_parse_more(s, &text, &tools, &grown);
            if (prc < 0 || prc == 2) {
                fail = prc < 0 ? "out of memory" : MAGMA_REPLY_DEEP;
                goto failed;
            }
            if (prc == 0 && (fmt == API_ANTHROPIC ? a_send_diffs(r, &w, &a, &grown.rep, 0)
                                                  : send_diffs(r, &w, &a, &grown.rep, 0)))
                goto gone;
        }
        if (!more) break;
        if (stopping) {
            a.stop = STOP_LIMIT;
            break;
        }
        // A plain reply sends nothing before its end, and a stream's first write after a hang-up
        // still succeeds: a look at the socket each step stops either within a step.
        if (magma_http_gone(r)) goto gone;
        // The picks still to come: up to max_tokens, and the context's positions after pos.
        const size_t room = s->o->n_ctx - 1 - pos,
                     left = q.n_predict >= 0 && (size_t)q.n_predict - a.n_gen < room ? (size_t)q.n_predict - a.n_gen : room;
        // The context's tokens before id are the held ones: every fed token is pushed after its feed.
        if (s->n_cache != pos) {
            s->failed = 1;
            fail = "the held tokens do not end at the position";
            goto failed;
        }
        if (s->drv->step(s->drv->ctx, s->cache, id, (uint32_t)pos,
                         left < UINT32_MAX ? (uint32_t)left : UINT32_MAX) != 0) {
            s->failed = 1;
            fail = "the forward failed";
            goto failed;
        }
        if (cache_push(s, id)) {
            fail = "out of memory";
            goto failed;
        }
        if (q.smp.pen) magma_pen_add(&q.pen, s->cache, s->n_cache);
        pos++;
        last = -1;
        thermal_follow(&thermal, a.n_gen);
    }

    // the reply
    magma_reply_free(&rep);
    const int prc = reply_parse(s, &text, 1, &tools, &rep);
    if (prc) {
        fail = prc < 0 ? "out of memory" : prc == 2 ? MAGMA_REPLY_DEEP : "invalid UTF-8 in a tool call's arguments";
        goto failed;
    }
    if (streaming) {
        const int lost = fmt == API_ANTHROPIC ? a_send_diffs(r, &w, &a, &rep, 1) || a_send_end(r, &w, &a, &rep)
                                              : send_diffs(r, &w, &a, &rep, 1) || send_end(r, &w, &a, &rep, q.include_usage);
        if (lost) goto gone;
    } else {
        if (fmt == API_ANTHROPIC) w_a_final(&w, &a, &rep);
        else w_final(&w, &a, &rep);
        send_json(r, 200, &w);
    }
    {
        thermal_follow(&thermal, a.n_gen);
        const char *state = magma_thermal_name(thermal);
        const double prompt_s = a.t_prompt_last - a.t_start, gen_s = a.t_gen_last - a.t_prompt_last;
        fprintf(stderr, "chat: prompt %zu tokens, %zu computed %s in %.1f s (%.1f tok/s); %zu generated (%.1f tok/s), "
                "%u tool calls, finish %s; thermal state %s; temperature %.2f, top-p %.2f\n", n_ids, n_ids - start, how_name[how], prompt_s,
                prompt_s > 0 ? (n_ids - start) / prompt_s : 0.0, a.n_gen, gen_s > 0 ? (a.n_gen - 1) / gen_s : 0.0,
                rep.n_call, finish_name(&a, &rep), state ? state : "unknown", q.smp.temp, q.smp.top_p);
        fprintf(stderr, "chat: before the first token, %.2f s finding the start, %.2f s computing, %.2f s to the "
                "sample; disk %.1f MB, %.1f MB of them expert reads in %.2f s, %ld faults on the disk\n",
                t_begun - a.t_start, t_computed - t_begun, a.t_prompt_last - t_computed,
                (io_first.disk - io_start.disk) / 1e6, (io_first.expert_bytes - io_start.expert_bytes) / 1e6,
                io_first.expert_s - io_start.expert_s, io_first.disk_faults - io_start.disk_faults);
    }
    goto done;

failed:
    // the forward's state no longer matches the cache list: the next request starts afresh
    if (!s->failed) {
        s->drv->finish(s->drv->ctx);  // a driver's own state follows the forward's reset
        magma_fwd_reset(s->f);
        s->n_cache = 0;
        s->ck_pos = -1;
    }
    if (streaming) {
        magma_bytes_free(&w.b);
        w = (jw){0};
        if (fmt == API_ANTHROPIC) {
            anthropic_error_body(&w, 500, fail);
            if (!w.oom) magma_http_sse_event(r, "error", w.b.p, w.b.n);
        } else {
            error_body(&w, 500, "server_error", fail);
            if (!w.oom) magma_http_sse_send(r, w.b.p, w.b.n);
        }
        fprintf(stderr, "chat: 500, %s\n", fail);
    } else {
        api_error(r, fmt, 500, fail);
    }
    goto done;

gone:
    fprintf(stderr, "chat: the client is gone, %zu tokens generated\n", a.n_gen);

done:
    magma_awake_end();
    if (begun) s->last_chat = now_s();
    // A forward queued ahead takes the last pick after the reply is out, the held tokens then ending
    // with it (a later prompt rendering the turn's end tag there reuses it); a failure, or a forward
    // that took no pick, leaves the forward to the reset below through finish.
    if (!s->failed && last >= 0 && s->n_cache == pos && s->drv->settle) {
        const int took = s->drv->settle(s->drv->ctx, (uint32_t)last);
        if (took < 0 || (took == 1 && cache_push(s, (uint32_t)last))) {
            s->drv->finish(s->drv->ctx);
            magma_fwd_reset(s->f);
            s->n_cache = 0;
            s->ck_pos = -1;
        }
    }
    // the next request may start after the cached tokens or save a checkpoint (magma_serve_driver)
    if (!s->failed && s->drv->finish(s->drv->ctx) != 0) {
        magma_fwd_reset(s->f);
        s->n_cache = 0;
        s->ck_pos = -1;
    }
    magma_bytes_free(&w.b);
    magma_reply_free(&rep);
    magma_reply_stream_free(&grown);
    magma_tools_free(&tools);
    free(a.call_id);
    free(ids);
    free(gp);
    free(forced);
    magma_bytes_free(&text.text);
    magma_bytes_free(&text.tag);
    magma_bytes_free(&prompt);
    free(plain.v);
    magma_json_free(d);
}

// ---------------------------------------------------------------- the states on disk

static void state_write(server *s, const magma_fwd_checkpoint *c, int system, const char *why) {
    char err[512];
    magma_fwd_state_pos p;
    // A checkpoint a reset has voided since its request, or with tokens the slot no longer lists,
    // is not written.
    if (magma_fwd_state_of(s->f, c, &p, err, sizeof err) != 0 || p.n_pos > s->n_cache) return;
    const char *what = system ? "system messages'" : "conversation's";
    const double t = now_s();
    uint64_t size, wrote;
    if (magma_states_save(s->st, s->f, c, s->cache, system, &size, &wrote, err, sizeof err) != 0) {
        fprintf(stderr, "states: the %s state not written %s: %s\n", what, why, err);
        return;
    }
    fprintf(stderr, "states: the %s state of %u positions written %s, %.3f of its %.2f GB in %.2f s\n", what,
            p.n_pos, why, wrote / 1e9, size / 1e9, now_s() - t);
}

// The conversation's checkpoint not yet on disk, if any.
static int conv_pending(const server *s) { return s->st && !s->failed && s->ck_new && s->ck_pos > 0; }

// Writes the conversation's checkpoint when it would otherwise be lost: before
// another conversation takes the slot, at a clean stop, and after --state-idle seconds with no
// request, the guard against a crash. While the conversation goes on in the slot, its next
// request's checkpoint replaces this one unwritten.
static void conv_write(server *s, const char *why) {
    if (conv_pending(s)) state_write(s, s->ck, 0, why);
    s->ck_new = 0;
}

// Writes the expert cache's counts as the use profile when a decode step came
// since the last write, beside the conversation's state: after a pause and at the stop.
static void uses_write(server *s, const char *why) {
    magma_experts *x = s->st && !s->failed ? magma_fwd_experts(s->f) : NULL;
    if (!x) return;
    const magma_cache *c = magma_experts_cache(x);
    const uint64_t steps = magma_experts_load_stats(x).steps;
    if (magma_cache_holds_all(c) || steps == s->uses_steps) return;
    char err[512];
    if (magma_states_uses_write(s->o->state_dir, magma_fwd_model_key(s->f), c->n_layer, c->n_expert, c->uses, err,
                                sizeof err) != 0) {
        fprintf(stderr, "%s; the use profile not written %s\n", err, why);
        return;
    }
    s->uses_steps = steps;
    fprintf(stderr, "states: the use profile written %s\n", why);
}

// Once a reply is out (magma_http_done), so the reply's time does not include it: the system
// messages' state, the first time a prompt brings them, and with --state-idle 0 the conversation's
// and the use profile.
static void states_flush(server *s) {
    if (s->failed) return;
    if (s->sys_pos) state_write(s, s->sys_ck, 1, "after the reply");
    s->sys_pos = 0;
    if (s->o->state_idle_s == 0) {
        conv_write(s, "after the reply");
        uses_write(s, "after the reply");
    }
}

// ---------------------------------------------------------------- the other endpoints

static void tokenize(server *s, magma_http_req *r) {
    char err[512];
    magma_json_doc *d = magma_json_parse(r->body, r->body_n, err, sizeof err);
    uint32_t *ids = NULL;
    size_t n = 0, cap = 0;
    int add_special = 0, parse_special = 1, with_pieces = 0;
    jw w = {0};
    if (!d) {
        send_error(r, 400, err);
        goto done;
    }
    const magma_json *body = magma_json_root(d), *content = magma_json_get(body, "content");
    if (read_flag(body, "add_special", &add_special, err, sizeof err) ||
        read_flag(body, "parse_special", &parse_special, err, sizeof err) ||
        read_flag(body, "with_pieces", &with_pieces, err, sizeof err)) {
        send_error(r, 400, err);
        goto done;
    }
    if (!parse_special || with_pieces) {
        send_error(r, 400, "parse_special false and with_pieces are not supported by this engine");
        goto done;
    }
    if (content && content->type != MAGMA_J_STRING) {
        send_error(r, 400, "'content' other than a string is not supported by this engine");
        goto done;
    }
    if (content && magma_tok_encode(s->tok, (const uint8_t *)content->str.s, content->str.len, add_special, &ids, &n, &cap)) {
        send_error(r, 500, "out of memory");
        goto done;
    }
    w_s(&w, "{\"tokens\":[");
    for (size_t i = 0; i < n; i++) w_f(&w, i ? ",%u" : "%u", ids[i]);
    w_s(&w, "]}");
    send_json(r, 200, &w);
done:
    free(ids);
    magma_json_free(d);
}

static void detokenize(server *s, magma_http_req *r) {
    char err[512];
    magma_json_doc *d = magma_json_parse(r->body, r->body_n, err, sizeof err);
    magma_bytes text = {0};
    jw w = {0};
    if (!d) {
        send_error(r, 400, err);
        goto done;
    }
    const magma_json *tokens = field(magma_json_root(d), "tokens");
    if (tokens && tokens->type != MAGMA_J_ARRAY) {
        send_error(r, 400, "'tokens' must be an array of token ids");
        goto done;
    }
    for (size_t i = 0; tokens && i < tokens->arr.n; i++) {
        const magma_json *t = tokens->arr.v[i];
        size_t len;
        const uint8_t *p = t->type == MAGMA_J_INT && t->i >= 0 && t->i < s->n_vocab ? magma_tok_piece(s->tok, (uint32_t)t->i, &len) : NULL;
        if (!p) {
            send_error(r, 400, "'tokens' must be an array of token ids");
            goto done;
        }
        if (magma_bytes_put(&text, p, len)) {
            send_error(r, 500, "out of memory");
            goto done;
        }
    }
    w_s(&w, "{\"content\":");
    w_str(&w, text.p ? text.p : "", text.n);
    w_s(&w, "}");
    send_json(r, 200, &w);
done:
    magma_bytes_free(&text);
    magma_json_free(d);
}

// The value of a "temperature" key just written, then the other samplers.
static void w_sampling(jw *w, const magma_sampling *s) {
    w_num(w, s->temp);
    w_f(w, ",\"top_k\":%d,\"top_p\":", s->top_k);
    w_num(w, s->top_p);
    w_s(w, ",\"min_p\":");
    w_num(w, s->min_p);
}

static void props(const server *s, magma_http_req *r) {
    const magma_serve_opt *o = s->o;
    jw w = {0};
    w_s(&w, "{\"default_generation_settings\":{\"params\":{\"n_predict\":-1,\"seed\":4294967295,\"temperature\":");
    w_sampling(&w, &o->sampling);
    w_f(&w, ",\"reasoning_budget_tokens\":%d}", o->reasoning_budget);
    if (is_qwen4(s)) {  // ours: what a reply without thinking takes in place of params' values
        w_s(&w, ",\"params_without_thinking\":{\"temperature\":");
        w_sampling(&w, &o->sampling_off);
        w_s(&w, "}");
    }
    w_f(&w, ",\"n_ctx\":%u},\"total_slots\":1,\"model_alias\":", o->n_ctx);
    w_cstr(&w, o->model_path);
    w_s(&w, ",\"model_path\":");
    w_cstr(&w, o->model_path);
    w_s(&w, ",\"modalities\":{\"vision\":false,\"video\":false,\"audio\":false},\"chat_template\":");
    w_str(&w, s->chat_template.ptr, s->chat_template.len);
    w_f(&w, ",\"build_info\":\"%s\",\"is_sleeping\":false}", FINGERPRINT);
    send_json(r, 200, &w);
}

// The served model as OpenAI's list (llama-server's fields, the id its replies' "model" carries) and
// as Anthropic's (type, display_name, created_at, has_more, first_id, last_id), so either kind of
// client reads it.
static void models(const server *s, magma_http_req *r) {
    const char *path = s->o->model_path, *slash = strrchr(path, '/'), *name = slash ? slash + 1 : path;
    size_t name_n = strlen(name);
    if (name_n > 5 && !strcmp(name + name_n - 5, ".gguf")) name_n -= 5;
    const time_t now = time(NULL);
    struct tm utc;
    char at[32];
    if (!gmtime_r(&now, &utc) || !strftime(at, sizeof at, "%Y-%m-%dT%H:%M:%SZ", &utc)) {
        send_error(r, 500, "the clock cannot be read");
        return;
    }
    jw w = {0};
    w_s(&w, "{\"object\":\"list\",\"data\":[{\"id\":");
    w_cstr(&w, path);
    w_f(&w, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"%s\",\"type\":\"model\",\"display_name\":",
        (long long)now, FINGERPRINT);
    w_str(&w, name, name_n);
    w_f(&w, ",\"created_at\":\"%s\"}],\"has_more\":false,\"first_id\":", at);
    w_cstr(&w, path);
    w_s(&w, ",\"last_id\":");
    w_cstr(&w, path);
    w_s(&w, "}");
    send_json(r, 200, &w);
}

// /v1/messages/count_tokens: the prompt's tokens as a chat request would have them, the generation
// prompt included (handle_count_tokens), after the same checks of the request's fields.
static void count_tokens(server *s, magma_http_req *r, const char *body_text, size_t body_n) {
    char err[512];
    magma_json_doc *d = magma_json_parse(body_text, body_n, err, sizeof err);
    magma_bytes prompt = {0};
    magma_plain_spans plain = {0};  // what the prompt takes from the request
    uint32_t *ids = NULL;
    size_t n_ids = 0, cap_ids = 0, gen_at = 0;
    req q;
    jw w = {0};
    if (!d || read_req(s, magma_json_root(d), &q, err, sizeof err) ||
        magma_chat_render(&s->chat, magma_json_root(d), &prompt, &gen_at, &plain, err, sizeof err)) {
        api_error(r, API_ANTHROPIC, 400, err);
    } else if (magma_tok_encode_plain(s->tok, (const uint8_t *)prompt.p, prompt.n, &plain, 1, &ids, &n_ids, &cap_ids)) {
        api_error(r, API_ANTHROPIC, 500, "out of memory");
    } else {
        w_f(&w, "{\"input_tokens\":%zu}", n_ids);
        send_json(r, 200, &w);
    }
    free(ids);
    magma_bytes_free(&prompt);
    free(plain.v);
    magma_json_free(d);
}

// Anthropic's Messages API: the request converted to the chat path's body, then a
// chat request answered in Anthropic's shape, or its tokens counted.
static void messages(server *s, magma_http_req *r, int count) {
    char err[512];
    magma_json_doc *d = magma_json_parse(r->body, r->body_n, err, sizeof err);
    magma_bytes body = {0};
    const int rc = d ? magma_anthropic_request(magma_json_root(d), &body, err, sizeof err) : -1;
    magma_json_free(d);  // the converted body holds what the request said
    if (rc) api_error(r, API_ANTHROPIC, rc == -2 ? 500 : 400, rc == -2 ? "out of memory" : err);
    else if (count) count_tokens(s, r, body.p, body.n);
    else chat(s, r, body.p, body.n, API_ANTHROPIC);
    magma_bytes_free(&body);
}

static void route(server *s, magma_http_req *r) {
    const int get = !strcmp(r->method, "GET"), post = !strcmp(r->method, "POST");
    if (get && (!strcmp(r->path, "/health") || !strcmp(r->path, "/v1/health"))) {
        static const char ok[] = "{\"status\":\"ok\"}";
        magma_http_reply(r, 200, JSON_TYPE, ok, sizeof ok - 1);
    } else if (get && (!strcmp(r->path, "/v1/models") || !strcmp(r->path, "/models"))) {
        models(s, r);
    } else if (get && !strcmp(r->path, "/props")) {
        props(s, r);
    } else if (post && !strcmp(r->path, "/tokenize")) {
        tokenize(s, r);
    } else if (post && !strcmp(r->path, "/detokenize")) {
        detokenize(s, r);
    } else if (post && (!strcmp(r->path, "/v1/chat/completions") || !strcmp(r->path, "/chat/completions"))) {
        chat(s, r, r->body, r->body_n, API_OPENAI);
    } else if (post && !strcmp(r->path, "/v1/messages")) {
        messages(s, r, 0);
    } else if (post && !strcmp(r->path, "/v1/messages/count_tokens")) {
        messages(s, r, 1);
    } else {
        send_error(r, 404, "File Not Found");
    }
}

// ---------------------------------------------------------------- the use profile's warm

// The warm's check before each read: a waiting connection is taken; a GET (/health, /props) is
// answered and the warm goes on, any other request is held for the loop and ends the warm, so it
// waits at most one layer's reads.
static int warm_stop(void *ctx) {
    server *s = ctx;
    if (stopping) return 1;
    if (magma_http_wait(s->srv, 0) <= 0) return stopping;
    char err[512];
    magma_http_req r;
    const int got = magma_http_next(s->srv, &r, err, sizeof err);
    if (got < 0) fprintf(stderr, "connection: %s\n", err);
    if (got <= 0) return stopping;
    if (strcmp(r.method, "GET") == 0) {
        route(s, &r);
        magma_http_done(&r);
        return 0;
    }
    s->held = r;
    s->has_held = 1;
    return 1;
}

// After the listen, with a cache that streams: the free slots filled from the use profile of
// --state-dir, or with whole layers without one (magma_experts_fill), one line either way.
static void uses_warm(server *s) {
    magma_experts *x = magma_fwd_experts(s->f);
    if (!x || magma_cache_holds_all(magma_experts_cache(x))) return;
    const magma_cache *c = magma_experts_cache(x);
    char err[512];
    uint32_t *uses = NULL;
    int got = 0;
    if (s->st) {
        uses = malloc((size_t)c->n_layer * c->n_expert * sizeof *uses);
        got = uses ? magma_states_uses_read(s->o->state_dir, magma_fwd_model_key(s->f), c->n_layer, c->n_expert, uses,
                                            err, sizeof err)
                   : -1;
        if (!uses) snprintf(err, sizeof err, "states: out of memory for the use profile");
        if (got <= 0) fprintf(stderr, "%s; the expert cache takes whole layers\n", got == 0 ? "states: no use profile" : err);
    }
    const double t = now_s();
    uint64_t bytes;
    const int64_t n = got > 0 ? magma_experts_warm(x, uses, warm_stop, s, &bytes, err, sizeof err)
                              : magma_experts_fill(x, warm_stop, s, &bytes, err, sizeof err);
    free(uses);
    if (n < 0) {
        fprintf(stderr, "%s\n", err);
        return;
    }
    fprintf(stderr, "expert cache: %lld experts %s, %.2f GB in %.2f s%s\n", (long long)n,
            got > 0 ? "of the use profile read" : "read as whole layers", bytes / 1e9, now_s() - t,
            s->has_held ? ", ended by a request" : stopping ? ", ended by the stop" : "");
}

// ---------------------------------------------------------------- start and loop

// The chat format of g: its kind, the vocabulary, of at most n_logits tokens, the preserved tags and
// the reasoning budget's tags. 0, or -1 with the reason in err; s->tok to free either way.
static int chat_tokens(server *s, const magma_gguf *g, uint32_t n_logits, char *err, size_t err_len) {
    char why[512];
    if (magma_chat_check(g, &s->chat, err, err_len) != 0) return -1;
    if (!(s->tok = magma_tok_load(g, why, sizeof why))) {
        magma_errf(err, err_len, "vocabulary: %s", why);
        return -1;
    }
    s->n_vocab = magma_tok_n_vocab(s->tok);
    static const char *const preserved[4] = {"<tool_call>", "</tool_call>", "<think>", "</think>"};
    for (int i = 0; i < 4; i++) s->preserved[i] = single_token(s->tok, preserved[i]);
    // qwen3-coder.cpp's thinking_end_tags, without the newline variant when the template closes a
    // reasoning left out as "<think></think>" (compact_think: Qwen4's)
    static const char *const ends[3] = {"\n</think>", "</think>", "<tool_call>"};
    const char *const *e = is_qwen4(s) ? ends + 1 : ends;
    s->n_ends = is_qwen4(s) ? 2 : 3;
    const int64_t think = single_token(s->tok, "<think>"), tool_call = single_token(s->tok, "<tool_call>");
    int ok = think >= 0 && tool_call >= 0;
    for (uint32_t i = 0; ok && i < s->n_ends; i++) ok = token_seq(s->tok, e[i], &s->ends[i]) == 0;
    if (!ok) {
        magma_errf(err, err_len, "the vocabulary lacks the reasoning or tool-call tags as llama.cpp tokenizes them");
        return -1;
    }
    s->think = (uint32_t)think;
    s->tool_call = (uint32_t)tool_call;
    if (s->n_vocab > n_logits) {
        magma_errf(err, err_len, "the vocabulary's %u tokens exceed the model's %u logits", s->n_vocab, n_logits);
        return -1;
    }
    return 0;
}

int magma_serve_check(const magma_model *m, char *err, size_t err_len) {
    for (uint32_t i = 0; i < m->hp.n_layer; i++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const magma_tensor *t = m->layers[i].exps[p];
            if (magma_k_matvec_id_has(t->type) || magma_exl3_bits(t->type)) continue;
            magma_errf(err, err_len, "%.*s is %s: magma runs routed experts of 4 bits or fewer", (int)t->name.len,
                       t->name.ptr, magma_type_name(t->type));
            return -1;
        }
    server s = {0};
    const int rc = chat_tokens(&s, &m->gguf, m->hp.n_vocab, err, err_len);
    magma_tok_free(s.tok);
    return rc;
}

int magma_serve_takes(const char *path, char *err, size_t err_len) {
    magma_model m;
    if (magma_model_open(&m, path, err, err_len) != 0) return -1;
    const int rc = magma_serve_check(&m, err, err_len);
    magma_model_close(&m);
    return rc;
}

int magma_serve(const magma_serve_opt *o, const magma_gguf *g, magma_fwd *f, const magma_serve_driver *drv) {
    char err[512];
    server s = {.o = o, .f = f, .drv = drv, .ck_pos = -1, .im_end = -1};
    int rc = -1;
    magma_http_server srv = {.fd = -1};
    if (magma_gguf_string(g, "tokenizer.chat_template", &s.chat_template, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        return -1;
    }
    if (chat_tokens(&s, g, o->n_logits, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        goto out;
    }
    s.ck = magma_fwd_checkpoint_new(f);
    s.cand = malloc((size_t)s.n_vocab * 2 * sizeof *s.cand);  // magma_sample's two halves
    s.mask = malloc(s.n_vocab);
    s.seen = malloc((size_t)s.n_vocab * sizeof *s.seen);
    if (!s.ck || !s.cand || !s.mask || !s.seen) {
        fprintf(stderr, "out of memory\n");
        goto out;
    }
    if (o->state_dir) {
        const magma_states_opt so = {.dir = o->state_dir, .max_convs = o->state_convs,
                                     .max_bytes = (uint64_t)(o->state_gb * 1e9)};
        if (!(s.st = magma_states_open(&so, f, err, sizeof err))) {
            fprintf(stderr, "%s\n", err);
            goto out;
        }
        s.im_end = magma_tok_find(s.tok, "<|im_end|>", 10);
        if (!(s.sys_ck = magma_fwd_checkpoint_new(f))) {
            fprintf(stderr, "out of memory\n");
            goto out;
        }
        if (s.im_end < 0) fprintf(stderr, "states: the vocabulary lacks <|im_end|>: no system messages' states\n");
    }
    const uint32_t *eog;
    const uint32_t n_eog = magma_tok_eog(s.tok, &eog);
    for (uint32_t i = 0; i < n_eog; i++) {
        size_t n;
        const uint8_t *p = magma_tok_piece(s.tok, eog[i], &n);
        fprintf(stderr, "EOG token: %u '%.*s'\n", eog[i], (int)n, (const char *)p);
    }
    if (magma_http_listen(&srv, o->host, o->port, MAGMA_HTTP_TIMEOUT_S, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        goto out;
    }
    srv.docker = o->docker;
    struct sigaction sa = {.sa_handler = on_signal};  // no SA_RESTART: the wait for a connection ends
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    fprintf(stderr, "listening on http://%s:%d, context %u, reasoning budget %d, temperature %.2f, top-p %.2f, "
            "top-k %d, min-p %.2f\n", o->host, o->port, o->n_ctx, o->reasoning_budget, o->sampling.temp,
            o->sampling.top_p, o->sampling.top_k, o->sampling.min_p);
    if (o->reasoning_budget_message)
        fprintf(stderr, "reasoning budget message: \"%s\"\n", o->reasoning_budget_message);
    s.srv = &srv;
    uses_warm(&s);
    keep_warm(&s);
    s.last_request = s.last_chat = now_s();
    while (!stopping && !s.failed) {
        // The idle jobs: the conversation's state written --state-idle seconds after the last
        // request, the model rested --keep-warm seconds after the last chat request.
        const int write_due = conv_pending(&s) && o->state_idle_s, rest_due = s.kept && o->keep_warm_s;
        const double due_write = write_due ? s.last_request + o->state_idle_s : INFINITY,
                     due_rest = rest_due ? s.last_chat + o->keep_warm_s : INFINITY,
                     due = due_write < due_rest ? due_write : due_rest;
        if (!s.has_held && due < INFINITY) {
            const double left = due - now_s();
            const int ready = magma_http_wait(&srv, left > 0 ? (int)ceil(left * 1000) : 0);
            if (ready == 0) {
                const double t = now_s();
                if (t >= due_write) {
                    conv_write(&s, "after a pause");
                    uses_write(&s, "after a pause");
                }
                if (t >= due_rest) keep_rest(&s);
            }
            if (ready <= 0) continue;
        }
        magma_http_req r;
        const int got = s.has_held ? (r = s.held, s.has_held = 0, 1) : magma_http_next(&srv, &r, err, sizeof err);
        if (got < 0) fprintf(stderr, "connection: %s\n", err);
        if (got <= 0) continue;
        const double chat_before = s.last_chat;
        route(&s, &r);
        magma_http_done(&r);
        if (s.st) states_flush(&s);
        s.last_request = now_s();
        // A resize of the expert cache during the request dropped its lock: held again now the
        // reply is out.
        if (s.last_chat != chat_before) keep_warm(&s);
    }
    conv_write(&s, "at the stop");
    uses_write(&s, "at the stop");
    fprintf(stderr, s.failed ? "stopped: the forward failed\n" : "stopped\n");
    rc = s.failed ? -1 : 0;
out:
    if (s.has_held) magma_http_done(&s.held);
    magma_http_close(&srv);
    free(s.mask);
    free(s.seen);
    free(s.cand);
    free(s.cache);
    magma_fwd_checkpoint_free(s.ck);
    magma_fwd_checkpoint_free(s.sys_ck);
    magma_states_close(s.st);
    magma_tok_free(s.tok);
    return rc;
}

// ---------------------------------------------------------------- the check against upstream

// A parse as a JSON object: {"reasoning", "content", "calls": [[name, arguments], ...]}.
static void w_msg(jw *w, const magma_reply *rep) {
    w_s(w, "{\"reasoning\":");
    w_str(w, rep->reasoning.p ? rep->reasoning.p : "", rep->reasoning.n);
    w_s(w, ",\"content\":");
    w_str(w, rep->content.p ? rep->content.p : "", rep->content.n);
    w_s(w, ",\"calls\":[");
    for (uint32_t i = 0; i < rep->n_call; i++) {
        const magma_call *c = &rep->call[i];
        w_s(w, i ? ",[" : "[");
        w_str(w, c->name.p ? c->name.p : "", c->name.n);
        w_s(w, ",");
        w_str(w, c->args.p ? c->args.p : "", c->args.n);
        w_s(w, "]");
    }
    w_s(w, "]}");
}

// One case of magma_serve_replyparse's ref into w. 0, or -1 with the reason printed.
static int replay_case(const server *s, const magma_json *c, jw *w) {
    char err[512];
    const magma_json *name = magma_json_get(c, "name"), *tools_j = magma_json_get(c, "tools");
    const magma_json *par = magma_json_get(c, "parallel"), *th = magma_json_get(c, "thinking"), *ids = magma_json_get(c, "ids");
    if (!name || name->type != MAGMA_J_STRING || !par || par->type != MAGMA_J_BOOL || !th || th->type != MAGMA_J_BOOL ||
        !ids || ids->type != MAGMA_J_ARRAY) {
        fprintf(stderr, "replyparse: a line lacks name, parallel, thinking or ids\n");
        return -1;
    }
    for (size_t k = 0; k < ids->arr.n; k++)
        if (ids->arr.v[k]->type != MAGMA_J_INT || ids->arr.v[k]->i < 0 || ids->arr.v[k]->i >= s->n_vocab) {
            fprintf(stderr, "replyparse: %s: a token id outside the vocabulary\n", name->str.s);
            return -1;
        }
    // the request the case stands for: one user message, the tools, thinking on or off
    jw req = {0};
    w_s(&req, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]");
    if (tools_j && tools_j->type != MAGMA_J_NULL) {
        w_s(&req, ",\"tools\":");
        if (!req.oom && magma_json_dump(tools_j, &req.b)) req.oom = 1;
    }
    w_f(&req, ",\"chat_template_kwargs\":{\"enable_thinking\":%s}}", th->b ? "true" : "false");
    magma_json_doc *d = req.oom ? NULL : magma_json_parse(req.b.p, req.b.n, err, sizeof err);
    magma_bytes prompt = {0};
    magma_tools tools = {0};
    reply_text text = {0};
    magma_reply rep = {0};
    magma_reply_stream grown = {0};
    jw msg = {0}, last = {0};
    uint32_t *gp = NULL;
    size_t gen_at = 0, n_gp = 0, cap_gp = 0;
    int rc = -1;
    if (!d || magma_chat_render(&s->chat, magma_json_root(d), &prompt, &gen_at, NULL, err, sizeof err) ||
        magma_tools_read(s->chat.kind, magma_json_get(magma_json_root(d), "tools"), &tools, err, sizeof err)) {
        fprintf(stderr, "replyparse: %s: %s\n", name->str.s, req.oom ? "out of memory" : err);
        goto done;
    }
    tools.parallel = par->b;
    const char *gen = prompt.p + gen_at;
    const size_t gen_n = prompt.n - gen_at;
    if (gen_n < strlen(GEN_PREFIX) || memcmp(gen, GEN_PREFIX, strlen(GEN_PREFIX)) != 0) {
        fprintf(stderr, "replyparse: %s: the generation prompt does not start the assistant's turn\n", name->str.s);
        goto done;
    }
    if (magma_tok_encode(s->tok, (const uint8_t *)gen, gen_n, 0, &gp, &n_gp, &cap_gp) ||
        reply_begin(s, gen, gen_n, gp, n_gp, &text))
        goto oom;
    w_s(w, "{\"name\":");
    w_str(w, name->str.s, name->str.len);
    w_s(w, ",\"gen_prompt\":");
    w_str(w, gen, gen_n);
    // the streamed parses: after each token that leaves whole UTF-8, as the server's
    w_s(w, ",\"partials\":[");
    int first = 1;
    for (size_t k = 0; k < ids->arr.n; k++) {
        const uint32_t id = (uint32_t)ids->arr.v[k]->i;
        size_t n;
        const uint8_t *p = reply_piece(s, id, &n);
        if (reply_put(s, &text, p, n, token_tag(s, id))) goto oom;
        if (utf8_whole((const uint8_t *)text.text.p, text.text.n) != text.text.n) continue;
        const int mrc = reply_parse_more(s, &text, &tools, &grown);
        if (mrc < 0) goto oom;
        msg.b.n = 0;
        if (mrc == 2) w_s(&msg, "{\"error\":\"" MAGMA_REPLY_DEEP "\"}");
        else w_msg(&msg, &grown.rep);
        if (msg.oom) goto oom;
        if (last.b.n == msg.b.n && !memcmp(last.b.p, msg.b.p, msg.b.n)) continue;
        w_f(w, "%s[%zu,", first ? "" : ",", k + 1);
        w_raw(w, msg.b.p, msg.b.n);
        w_s(w, "]");
        first = 0;
        const jw t = last;
        last = msg;
        msg = t;
    }
    magma_reply_free(&rep);
    const int prc = reply_parse(s, &text, 1, &tools, &rep);
    if (prc < 0) goto oom;
    w_s(w, "],\"final\":");
    if (prc) {
        w_s(w, prc == 2 ? "{\"error\":\"" MAGMA_REPLY_DEEP "\"}" : "{\"error\":\"invalid UTF-8 in a tool call's arguments\"}");
    } else {
        w_msg(w, &rep);
    }
    // the grammar's verdict on the same tokens, as the server samples: the first one it refuses,
    // and whether it allows the end of generation after the last; the generation prompt's tokens
    // leave Qwen4's waiting grammar as it was, none being its trigger
    // with the reference's masks, the whole vocabulary's mask before each token:
    // the count allowed, an FNV-1a hash of their ids, then the ids allowed when 2000 or
    // fewer, else the ids refused when 2000 or fewer
    if (tools.n) {
        magma_tc tc = {0};
        int triggered = 0;
        int64_t refused = -1;
        uint8_t *ok = magma_json_get(c, "masks") ? malloc(s->n_vocab) : NULL;
        if (magma_json_get(c, "masks") && !ok) goto oom;
        double t_masks = 0;
        jw m = {0};
        for (size_t k = 0; refused < 0 && k <= ids->arr.n; k++) {
            if (ok) {
                const double t0 = now_s();
                uint32_t n_ok = 0;
                for (uint32_t id = 0; id < s->n_vocab; id++) n_ok += ok[id] = (uint8_t)!!grammar_allows(s, &tc, triggered, id);
                t_masks += now_s() - t0;
                uint64_t h = 1469598103934665603ull;
                for (uint32_t id = 0; id < s->n_vocab; id++)
                    if (ok[id])
                        for (int b = 0; b < 4; b++) h = (h ^ ((id >> (8 * b)) & 0xFF)) * 1099511628211ull;
                w_f(&m, "%s[%u,\"%016llx\"", k ? "," : "", n_ok, (unsigned long long)h);
                const int list_ok = n_ok <= 2000;
                if (list_ok || s->n_vocab - n_ok <= 2000) {
                    w_s(&m, list_ok ? ",\"allowed\",[" : ",\"refused\",[");
                    for (uint32_t id = 0, i = 0; id < s->n_vocab; id++)
                        if (ok[id] == list_ok) w_f(&m, "%s%u", i++ ? "," : "", id);
                    w_s(&m, "]");
                }
                w_s(&m, "]");
            }
            if (k == ids->arr.n) break;
            const uint32_t id = (uint32_t)ids->arr.v[k]->i;
            if (!grammar_allows(s, &tc, triggered, id) || grammar_accept(s, &tools, &tc, &triggered, id))
                refused = (int64_t)k;
        }
        const uint32_t *eog;
        const int can_end = refused < 0 && magma_tok_eog(s->tok, &eog) && grammar_allows(s, &tc, triggered, eog[0]);
        w_f(w, ",\"grammar\":{\"refused_at\":%lld,\"can_end\":%s}", (long long)refused, can_end ? "true" : "false");
        if (ok) {
            fprintf(stderr, "replyparse: %s: the grammar's masks took %.1f ms\n", name->str.s, t_masks * 1e3);
            free(ok);
            w_s(w, ",\"masks\":[");
            w_raw(w, m.b.p, m.b.n);
            w_s(w, "]");
            if (m.oom) w->oom = 1;
        }
        magma_bytes_free(&m.b);
    }
    w_s(w, "}\n");
    rc = w->oom ? -1 : 0;
    if (rc) fprintf(stderr, "replyparse: out of memory\n");
    goto done;
oom:
    fprintf(stderr, "replyparse: out of memory\n");
done:
    magma_bytes_free(&msg.b);
    magma_bytes_free(&last.b);
    magma_reply_free(&rep);
    magma_reply_stream_free(&grown);
    magma_bytes_free(&text.text);
    magma_bytes_free(&text.tag);
    free(gp);
    magma_tools_free(&tools);
    magma_bytes_free(&prompt);
    magma_json_free(d);
    magma_bytes_free(&req.b);
    return rc;
}

int magma_serve_replyparse(const magma_gguf *g, const char *ref, size_t ref_n, FILE *out) {
    server s = {0};
    char err[512];
    int rc = -1;
    if (chat_tokens(&s, g, UINT32_MAX, err, sizeof err) != 0) {
        fprintf(stderr, "%s\n", err);
        goto out;
    }
    if (!is_qwen4(&s)) {
        fprintf(stderr, "replyparse checks against upstream llama.cpp, whose reply format is Qwen4's\n");
        goto out;
    }
    size_t lines = 0;
    for (size_t at = 0; at < ref_n;) {
        const char *nl = memchr(ref + at, '\n', ref_n - at);
        const size_t end = nl ? (size_t)(nl - ref) : ref_n;
        if (end > at) {
            char err[512];
            magma_json_doc *d = magma_json_parse(ref + at, end - at, err, sizeof err);
            jw w = {0};
            const int bad = !d || replay_case(&s, magma_json_root(d), &w);
            if (!d) fprintf(stderr, "replyparse: line %zu: %s\n", lines + 1, err);
            if (!bad) fwrite(w.b.p, 1, w.b.n, out);
            magma_bytes_free(&w.b);
            magma_json_free(d);
            if (bad) goto out;
            lines++;
        }
        at = end + 1;
    }
    fprintf(stderr, "replyparse: %zu cases\n", lines);
    rc = 0;
out:
    magma_tok_free(s.tok);
    return rc;
}
