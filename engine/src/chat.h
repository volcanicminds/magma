// The chat prompts of two templates, written natively instead of through a Jinja engine: the text
// llama.cpp's /apply-template gives for the same request. Ornith's, Qwen3.5's,
// against PrismML's llama.cpp; Qwen4's, against upstream llama.cpp at fac2b15.
#pragma once

#include "bytes.h"
#include "gguf.h"
#include "json.h"
#include "tokenizer.h"

typedef enum { MAGMA_CHAT_QWEN35, MAGMA_CHAT_QWEN4 } magma_chat_kind;
typedef struct {
    magma_chat_kind kind;
    const char *effort;  // Qwen4: the effort of a request that names none, static text; NULL for Qwen3.5
} magma_chat_template;

// 0, with *t set, when the GGUF's tokenizer.chat_template is one of the templates this renderer
// follows, byte for byte.
int magma_chat_check(const magma_gguf *g, magma_chat_template *t, char *err, size_t err_len);

// Appends the prompt of a chat completions body: its messages and tools, add_generation_prompt
// (default true), the thinking options as llama-server hands them to the template (enable_thinking
// default true; chat_template_kwargs, top-level reasoning_effort; Qwen4 also takes the efforts
// xhigh, high, low and off) and the reasoning of earlier turns (kept by default, as llama-server
// does; chat_template_kwargs preserve_reasoning, then preserve_thinking). Refuses, with the reason in
// err, what llama.cpp refuses and what this engine does not serve: media parts, a final assistant
// message (llama.cpp continues it), and what llama.cpp leaves unspecified. *gen_at, unless NULL, gets
// the offset in out where the generation prompt starts (out's end without one): what follows is
// llama.cpp's generation_prompt.
int magma_chat_render(const magma_chat_template *t, const magma_json *body, magma_bytes *out, size_t *gen_at,
                    magma_plain_spans *plain, char *err, size_t err_len);

// Whether the reply to a chat completions body thinks, by the options magma_chat_render reads: 1, 0,
// or -1 for options it refuses.
int magma_chat_thinks(const magma_chat_template *t, const magma_json *body);
