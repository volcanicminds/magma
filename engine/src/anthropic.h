// Anthropic's Messages API on the OpenAI chat path: a /v1/messages request becomes
// the chat completions body the server already serves, as llama-server's
// server_chat_convert_anthropic_to_oai does it (llama.cpp b3f8560, tools/server/server-chat.cpp).
#pragma once

#include "bytes.h"
#include "json.h"

// Writes the OpenAI body of an Anthropic request into out. 0; -1 with err set when the body is not
// a Messages request (a 400); -2 out of memory.
int magma_anthropic_request(const magma_json *body, magma_bytes *out, char *err, size_t err_len);
