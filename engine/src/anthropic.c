// Anthropic's Messages request as the OpenAI chat body, step for step as llama-server's
// server_chat_convert_anthropic_to_oai (llama.cpp b3f8560, tools/server/server-chat.cpp). Its
// json_value reads a member as the default when absent, null or of another type; a member copied
// as it is keeps null, which the chat path then reads as absent. Where llama-server would hand the
// chat path an image or a tool_reference part, which that path refuses, the refusal comes here with
// a plainer message.
#include "anthropic.h"

#include <stdio.h>
#include <string.h>

#include "gguf.h"  // magma_errf

typedef struct {
    magma_bytes *o;
    int oom;
} out;

static void put(out *w, const char *s) {
    if (!w->oom && magma_bytes_puts(w->o, s)) w->oom = 1;
}

static void put_str(out *w, const char *s, size_t n) {
    put(w, "\"");
    if (!w->oom && magma_json_escape(w->o, s, n)) w->oom = 1;
    put(w, "\"");
}

static void put_json(out *w, const magma_json *j) {
    if (!w->oom && magma_json_dump(j, w->o)) w->oom = 1;
}

// A key of an object being written, after a comma unless it is the first.
static void key_n(out *w, int *n, const char *k, size_t len) {
    if ((*n)++) put(w, ",");
    put_str(w, k, len);
    put(w, ":");
}

static void key(out *w, int *n, const char *k) { key_n(w, n, k, strlen(k)); }

// json_value(obj, key, std::string()): the member's text, else empty.
static const char *text_of(const magma_json *obj, const char *k, size_t *n) {
    const magma_json *v = magma_json_get(obj, k);
    if (v && v->type == MAGMA_J_STRING) {
        *n = v->str.len;
        return v->str.s;
    }
    *n = 0;
    return "";
}

// json_value(obj, key, json()): the member unless null.
static const magma_json *value_of(const magma_json *obj, const char *k) {
    const magma_json *v = magma_json_get(obj, k);
    return v && v->type != MAGMA_J_NULL ? v : NULL;
}

static int is_type(const magma_json *block, const char *type) {
    return magma_json_is_string(magma_json_get(block, "type"), type);
}

static int refuse(char *err, size_t err_len, const char *what) {
    magma_errf(err, err_len, "%s content is not supported by this engine", what);
    return -1;
}

// normalize_anthropic_billing_header: Claude Code's system prompt starts with a header whose cch
// stamp changes with every request; its five characters become "fffff", so the cached prompt goes
// on past it.
static void billing_header(char *s, size_t n) {
    static const char head[] = "x-anthropic-billing-header:";
    const size_t at = sizeof head - 1, len = 5;
    if (n < at || memcmp(s, head, at) != 0) return;
    const char *cch = memmem(s + at, n - at, "cch=", 4);
    if (!cch) return;
    const size_t from = (size_t)(cch - s) + 4;
    if (from + len < n && s[from + len] == ';') memset(s + from, 'f', len);
}

// The system member as one system message: a string, or the text blocks of an array one after the
// other, each with its billing header normalized.
static void system_message(out *w, size_t *n_msg, const magma_json *system, magma_bytes *scratch) {
    scratch->n = 0;
    if (system->type == MAGMA_J_STRING) {
        if (magma_bytes_put(scratch, system->str.s, system->str.len)) w->oom = 1;
        else billing_header(scratch->p, scratch->n);
    } else if (system->type == MAGMA_J_ARRAY) {
        for (size_t i = 0; i < system->arr.n && !w->oom; i++) {
            if (!is_type(system->arr.v[i], "text")) continue;
            size_t n;
            const char *t = text_of(system->arr.v[i], "text", &n);
            const size_t at = scratch->n;
            if (magma_bytes_put(scratch, t, n)) w->oom = 1;
            else billing_header(scratch->p + at, n);
        }
    }
    if ((*n_msg)++) put(w, ",");
    put(w, "{\"role\":\"system\",\"content\":");
    put_str(w, scratch->p ? scratch->p : "", scratch->n);
    put(w, "}");
}

// The parts llama-server would keep as media: an image block with a base64 or url source.
static int image_part(const magma_json *block) {
    size_t n;
    const char *type = text_of(value_of(block, "source"), "type", &n);
    return (n == 6 && !memcmp(type, "base64", 6)) || (n == 3 && !memcmp(type, "url", 3));
}

// One message of the list. A string content, or a content neither string nor array, passes as it
// is; an array's text, thinking and tool_use blocks make one message, then each tool_result block
// a tool message; an assistant message without content is dropped.
static int message(out *w, size_t *n_msg, const magma_json *m, magma_bytes *scratch, char *err, size_t err_len) {
    size_t role_n;
    const char *role = text_of(m, "role", &role_n);
    const magma_json *content = magma_json_get(m, "content");
    if (!content && role_n == 9 && !memcmp(role, "assistant", 9)) return 0;
    if (!content || content->type != MAGMA_J_ARRAY) {
        if ((*n_msg)++) put(w, ",");
        put_json(w, m);
        return 0;
    }
    size_t n_text = 0, n_calls = 0, reasoning_n = 0;
    const magma_json *first_text = NULL;
    for (size_t i = 0; i < content->arr.n; i++) {
        const magma_json *b = content->arr.v[i];
        size_t n;
        if (is_type(b, "text")) {
            if (!n_text++) first_text = b;
        } else if (is_type(b, "thinking")) {
            text_of(b, "thinking", &n);
            reasoning_n += n;
        } else if (is_type(b, "image")) {
            if (image_part(b)) return refuse(err, err_len, "image");
        } else if (is_type(b, "tool_use")) {
            n_calls++;
        } else if (is_type(b, "tool_result")) {
            const magma_json *rc = value_of(b, "content");
            for (size_t j = 0; rc && rc->type == MAGMA_J_ARRAY && j < rc->arr.n; j++) {
                if (is_type(rc->arr.v[j], "image") && image_part(rc->arr.v[j])) return refuse(err, err_len, "image");
                if (is_type(rc->arr.v[j], "tool_reference")) return refuse(err, err_len, "tool_reference");
            }
        }
    }
    if (n_text || n_calls || reasoning_n) {
        if ((*n_msg)++) put(w, ",");
        put(w, "{\"role\":");
        put_str(w, role, role_n);
        put(w, ",\"content\":");
        size_t n;
        const char *t;
        if (n_text == 1) {
            t = text_of(first_text, "text", &n);
            put_str(w, t, n);
        } else if (n_text) {
            put(w, "[");
            for (size_t i = 0, k = 0; i < content->arr.n; i++) {
                if (!is_type(content->arr.v[i], "text")) continue;
                if (k++) put(w, ",");
                put(w, "{\"type\":\"text\",\"text\":");
                t = text_of(content->arr.v[i], "text", &n);
                put_str(w, t, n);
                put(w, "}");
            }
            put(w, "]");
        } else {
            put(w, "\"\"");
        }
        if (n_calls) {
            put(w, ",\"tool_calls\":[");
            for (size_t i = 0, k = 0; i < content->arr.n; i++) {
                const magma_json *b = content->arr.v[i];
                if (!is_type(b, "tool_use")) continue;
                if (k++) put(w, ",");
                put(w, "{\"id\":");
                t = text_of(b, "id", &n);
                put_str(w, t, n);
                put(w, ",\"type\":\"function\",\"function\":{\"name\":");
                t = text_of(b, "name", &n);
                put_str(w, t, n);
                put(w, ",\"arguments\":");
                // input.dump(): the chat path parses the arguments again, so the spacing is free
                const magma_json *input = value_of(b, "input");
                scratch->n = 0;
                if (input ? magma_json_dump(input, scratch) : magma_bytes_puts(scratch, "{}")) w->oom = 1;
                else put_str(w, scratch->p, scratch->n);
                put(w, "}}");
            }
            put(w, "]");
        }
        if (reasoning_n) {
            put(w, ",\"reasoning_content\":\"");
            for (size_t i = 0; i < content->arr.n; i++) {
                if (!is_type(content->arr.v[i], "thinking")) continue;
                t = text_of(content->arr.v[i], "thinking", &n);
                if (!w->oom && magma_json_escape(w->o, t, n)) w->oom = 1;
            }
            put(w, "\"");
        }
        put(w, "}");
    }
    for (size_t i = 0; i < content->arr.n; i++) {
        const magma_json *b = content->arr.v[i];
        if (!is_type(b, "tool_result")) continue;
        if ((*n_msg)++) put(w, ",");
        size_t n;
        const char *t = text_of(b, "tool_use_id", &n);
        put(w, "{\"role\":\"tool\",\"tool_call_id\":");
        put_str(w, t, n);
        put(w, ",\"content\":");
        const magma_json *rc = value_of(b, "content");
        if (rc && rc->type == MAGMA_J_STRING) {
            put_str(w, rc->str.s, rc->str.len);
        } else {
            // an array's text parts one after the other; anything else is no text
            put(w, "\"");
            for (size_t j = 0; rc && rc->type == MAGMA_J_ARRAY && j < rc->arr.n; j++) {
                if (!is_type(rc->arr.v[j], "text")) continue;
                t = text_of(rc->arr.v[j], "text", &n);
                if (!w->oom && magma_json_escape(w->o, t, n)) w->oom = 1;
            }
            put(w, "\"");
        }
        put(w, "}");
    }
    return 0;
}

// The tools as functions: name and description as strings, input_schema as the parameters. A
// deferred tool, which llama-server's prompt marks with defer_loading and this engine's chat path
// does not, is refused.
static int tools(out *w, const magma_json *list, char *err, size_t err_len) {
    put(w, "[");
    for (size_t i = 0; i < list->arr.n; i++) {
        const magma_json *t = list->arr.v[i], *schema = magma_json_get(t, "input_schema");
        const magma_json *defer = magma_json_get(t, "defer_loading");
        if (defer && defer->type != MAGMA_J_BOOL) {
            magma_errf(err, err_len, "Expected 'defer_loading' to be a boolean");
            return -1;
        }
        if (defer && defer->b) {
            magma_errf(err, err_len, "deferred tools (defer_loading) are not supported by this engine");
            return -1;
        }
        size_t n;
        const char *s;
        if (i) put(w, ",");
        put(w, "{\"type\":\"function\",\"function\":{\"name\":");
        s = text_of(t, "name", &n);
        put_str(w, s, n);
        put(w, ",\"description\":");
        s = text_of(t, "description", &n);
        put_str(w, s, n);
        put(w, ",\"parameters\":");
        if (schema) put_json(w, schema);
        else put(w, "{}");
        put(w, "}}");
    }
    put(w, "]");
    return 0;
}

int magma_anthropic_request(const magma_json *body, magma_bytes *o, char *err, size_t err_len) {
    const magma_json *messages = magma_json_get(body, "messages");
    if (!messages) {
        magma_errf(err, err_len, "'messages' is required");
        return -1;
    }
    // extra_params' members are merged in last, over the converted ones
    const magma_json *extra = value_of(body, "extra_params");
    if (extra && extra->type != MAGMA_J_OBJECT) extra = NULL;
#define FREE_KEY(k) (!magma_json_get(extra, k))
    out w = {o, 0};
    magma_bytes scratch = {0};
    int n_key = 0, rc = 0;
    put(&w, "{");
    if (FREE_KEY("messages")) {
        key(&w, &n_key, "messages");
        put(&w, "[");
        size_t n_msg = 0;
        const magma_json *system = value_of(body, "system");
        if (system) system_message(&w, &n_msg, system, &scratch);
        for (size_t i = 0; messages->type == MAGMA_J_ARRAY && i < messages->arr.n && !rc; i++)
            rc = message(&w, &n_msg, messages->arr.v[i], &scratch, err, err_len);
        put(&w, "]");
    }
    const magma_json *v;
    if (!rc && (v = magma_json_get(body, "tools")) && v->type == MAGMA_J_ARRAY && FREE_KEY("tools")) {
        key(&w, &n_key, "tools");
        rc = tools(&w, v, err, err_len);
    }
    if (!rc && (v = magma_json_get(body, "tool_choice")) && v->type == MAGMA_J_OBJECT && FREE_KEY("tool_choice")) {
        if (is_type(v, "auto")) {
            key(&w, &n_key, "tool_choice");
            put(&w, "\"auto\"");
        } else if (is_type(v, "tool")) {
            key(&w, &n_key, "tool_choice");
            put(&w, "{\"type\":\"function\",\"function\":{\"name\":");
            const magma_json *name = magma_json_get(v, "name");
            if (name) put_json(&w, name);
            else put(&w, "null");
            put(&w, "}}");
        } else if (is_type(v, "any")) {
            key(&w, &n_key, "tool_choice");
            put(&w, "\"required\"");
        }
    }
    if (!rc && (v = magma_json_get(body, "stop_sequences")) && FREE_KEY("stop")) {
        key(&w, &n_key, "stop");
        put_json(&w, v);
    }
    if (!rc && FREE_KEY("max_tokens")) {
        key(&w, &n_key, "max_tokens");
        if ((v = magma_json_get(body, "max_tokens"))) put_json(&w, v);
        else put(&w, "4096");  // required by Anthropic, llama-server's default when absent
    }
    static const char *const same[] = {"temperature", "top_p", "top_k", "stream", "chat_template_kwargs", "id_slot"};
    for (size_t i = 0; !rc && i < sizeof same / sizeof *same; i++)
        if ((v = magma_json_get(body, same[i])) && FREE_KEY(same[i])) {
            key(&w, &n_key, same[i]);
            put_json(&w, v);
        }
    const magma_json *thinking = value_of(body, "thinking");
    if (!rc && is_type(thinking, "enabled") && FREE_KEY("thinking_budget_tokens")) {
        // json_value(thinking, "budget_tokens", 10000) read as an int
        const magma_json *b = value_of(thinking, "budget_tokens");
        const long long budget = !b                         ? 10000
                                 : b->type == MAGMA_J_INT   ? (long long)b->i
                                 : b->type == MAGMA_J_FLOAT ? (long long)b->f
                                                            : 10000;
        char num[24];
        snprintf(num, sizeof num, "%lld", budget);
        key(&w, &n_key, "thinking_budget_tokens");
        put(&w, num);
    }
    size_t effort_n;
    const char *effort = text_of(value_of(body, "output_config"), "effort", &effort_n);
    if (!rc && effort_n && FREE_KEY("reasoning_effort")) {
        key(&w, &n_key, "reasoning_effort");
        put_str(&w, effort, effort_n);
    }
    // metadata.user_id becomes llama-server's __metadata_user_id, which this engine has no use for
    for (size_t i = 0; !rc && extra && i < extra->obj.n; i++) {
        key_n(&w, &n_key, extra->obj.k[i]->str.s, extra->obj.k[i]->str.len);
        put_json(&w, extra->obj.v[i]);
    }
#undef FREE_KEY
    put(&w, "}");
    magma_bytes_free(&scratch);
    if (rc) return -1;
    return w.oom ? -2 : 0;
}
