// Replies as llama-server reads them (common/parsers/qwen3-coder.cpp, common/chat-peg-parser.cpp
// and common/peg-parser.cpp): the tools of a request, the grammar that holds tool calls to them
// while generating, and the parse of the generated text into reasoning, content and tool calls in
// Qwen3-Coder's XML form:
//   <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>
// Ornith's follows PrismML's build, where the tags are text. Qwen4's
// follows upstream llama.cpp at fac2b15, where the tags match only as their tokens: a tag
// spelled out in ordinary tokens is text.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "bytes.h"
#include "chat.h"
#include "grammar.h"
#include "json.h"
#include "schema.h"

// The tags a reply's tag array marks (Qwen4): per byte of the text, the tag whose token's piece
// starts there, MAGMA_TAG_NONE elsewhere. The order is the server's preserved tokens'.
enum { MAGMA_TAG_NONE, MAGMA_TAG_TOOL_CALL, MAGMA_TAG_TOOL_CALL_END, MAGMA_TAG_THINK, MAGMA_TAG_THINK_END };

typedef struct {
    const char *name;
    size_t len;
    unsigned types;               // MAGMA_TY_*, the JSON types its schema allows
    int32_t req;                  // its place among the required parameters, -1 when optional
    const magma_schema *schema;   // Qwen4: its node in the tool's schema document; NULL for Ornith
    char *start;  // Qwen4, a value that cannot be a string: the rule of magma_tools' grammar it starts at, owned
    uint32_t rule;  // with start, in magma_tools' gbnf: start followed by "\n</parameter>\n"
} magma_param;

#define MAGMA_TOOL_MAX_PARAMS 64
#define MAGMA_TOOL_MAX_NAME 256
typedef struct {
    const char *name;
    size_t len;
    magma_param *param;
    uint32_t n_param, n_required;
    magma_schema_doc *doc;  // Qwen4: the schema of its parameters, owned
} magma_tool;

typedef struct {
    magma_tool *tool;
    uint32_t n;
    int parallel;  // more than one call per reply (the request's parallel_tool_calls, on by default)
    // Qwen4: the GBNF rules of the values that cannot be strings, as upstream's converter writes
    // them for the request (schemagbnf.h), and the warnings it prints, joined by "; "
    magma_bytes grammar, warnings;
    // Qwen4, when a value cannot be a string: grammar parsed (grammar.h), owned; its arena holds
    // the parse stacks of one magma_tc fed at a time
    magma_grammar *gbnf;
} magma_tools;

// Reads a request's tools (NULL or null: none), pointing into its JSON; entries that are not of
// type "function" are skipped, as llama.cpp does. Refuses, with the reason in err, what this
// engine does not build a grammar for. Ornith's (PrismML's build): a parameter must declare its
// type, never object or array, and one that cannot be a string must be an integer, a number, a
// boolean or null with no further constraint. Qwen4's reads the parameters as upstream's
// foreach_parameter does, through the schema of the whole "parameters" (schema.h), refusing what
// upstream's schema reader refuses; once every tool is read, the values that cannot be strings go
// through one converter (schemagbnf.h) under the names qwen3-coder.cpp gives them,
// tool-I-arg-J-schema, refusing what it refuses, and that grammar is parsed as llama_grammar_init_impl
// parses the request's (grammar.h), refusing what it refuses as "failed to parse grammar: ...".
// 0 or -1.
int magma_tools_read(magma_chat_kind kind, const magma_json *tools, magma_tools *t, char *err, size_t err_len);
// magma_tools_read without the parse of the grammar, for `magma toolgrammar`, which compares the
// converter's text alone; gbnf stays NULL.
int magma_tools_read_unguarded(magma_chat_kind kind, const magma_json *tools, magma_tools *t, char *err,
                               size_t err_len);
void magma_tools_free(magma_tools *t);

// The grammar, a value copied freely: started by the token <tool_call> (fed as its text), it then
// allows only well-formed calls of the request's tools, the required parameters in any order (in
// their declared order when one or more than six, as llama.cpp's permute) before the optional
// ones, each value of its type, and after each call only llama.cpp's `space` and, when parallel,
// another call. With tags (Qwen4), a call's </tool_call> and the next call's <tool_call> must be
// those tokens, as upstream's token rules; anywhere else their pieces are text. Qwen4's values that
// cannot be strings follow their rules of magma_tools' gbnf through its parse stacks, which live in
// that grammar's arena: a copy is a trial for magma_tc_allows, and one magma_tc at a time is fed.
typedef struct {
    const magma_tools *t;
    uint8_t phase, next, prim;
    uint8_t tags;  // Qwen4: the tags are tokens
    int32_t tool, param;
    uint64_t seen;  // required parameters given, by their place
    char buf[MAGMA_TOOL_MAX_NAME + 16];
    uint32_t n;
    const char *lit;
    uint32_t lit_n, lit_pos;
    uint32_t delim;   // bytes of "\n</parameter>\n" matched at the end of a string value
    uint32_t digits;  // of the current run of a number
    uint32_t sp, sp_n;
    magma_grammar_pos gp;  // a value of a rule of gbnf
    magma_utf8 u;          // a string's code point left partial, and before the trigger the scan's
} magma_tc;

// The state just before the trigger's text; tags as above.
void magma_tc_start(magma_tc *g, const magma_tools *t, int tags);
// Feeds one token's piece, tag the tag that token is (MAGMA_TAG_*, MAGMA_TAG_NONE for any other and
// for text), read up to its first NUL as llama_grammar_decode_utf8 reads it: 0, or -1 when it leaves the grammar (g is then unspecified) or runs out of memory. It
// drops from the arena what g no longer needs, which invalidates the copies of g.
int magma_tc_feed(magma_tc *g, const uint8_t *s, size_t n, int tag);
// Whether g takes the piece as magma_tc_feed would, leaving g and the arena as they are
// (llama_grammar_apply's verdict on one candidate).
int magma_tc_allows(const magma_tc *g, const uint8_t *s, size_t n, int tag);
// Whether the grammar may end here (llama.cpp allows end-of-generation tokens only then).
int magma_tc_done(const magma_tc *g);
// Qwen4's grammar before its trigger, which is not lazy: a scan a token at a time (the negation of
// the trigger's token set), so it refuses only a piece llama_grammar_decode_utf8 cannot read on from
// the previous one (magma_utf8), and a piece may end inside any code point. On a zeroed g;
// magma_tc_scan takes the piece. 0, or -1 when the grammar refuses it.
int magma_tc_scan(magma_tc *g, const uint8_t *s, size_t n);
int magma_tc_scan_allows(const magma_tc *g, const uint8_t *s, size_t n);

typedef struct {
    magma_bytes name, args;  // args: the JSON text llama.cpp builds, compact, in the model's order
    int closed;            // the call's </function> was read
} magma_call;

typedef struct {
    magma_bytes reasoning, content;
    magma_call *call;
    uint32_t n_call, cap;
} magma_reply;

// Parses text, the generation prompt after "<|im_start|>assistant\n" followed by the generated
// text, in the format of kind's chat template, as llama-server's lenient parse does: what the end
// of the text cuts short is kept as far as read (a reasoning without its end takes all the rest),
// except a tail that could still become a delimiter or a whole UTF-8 character. Ornith's parse is
// the same for a finished and for a growing reply. Qwen4's reads the tags in tag (n bytes, as
// above; NULL when the text has none) and, when complete (the finished reply), takes a tail that
// could have become a delimiter as text; it leaves out one newline before </think>, and content
// before calls stops ahead of one or two newlines. Invalid UTF-8 reads as U+FFFD in reasoning and
// content, and in Qwen4's call values. The calls are parsed only when tools has any; a call that
// does not match drops itself and the rest of the text. Qwen4's values of a type other than string
// are read as upstream's JSON parser reads them, any JSON value whatever the schema says (its
// grammar holds the types), and with string among the types the JSON alternatives of the others
// are tried first, showing nothing while they could still match.
// 0; 1 when an Ornith call's value holds invalid UTF-8 (PrismML's llama-server fails the
// request); 2 when a Qwen4 value nests a JSON value, object or array more than 64 levels deep in
// itself (upstream's parse throws MAGMA_REPLY_DEEP and the request fails); -1 when out of memory.
// r must be zeroed or freed before.
#define MAGMA_REPLY_DEEP "input is nested more than 64 levels deep"
int magma_reply_parse(magma_chat_kind kind, const char *text, size_t n, const uint8_t *tag, int complete,
                    const magma_tools *tools, magma_reply *r);
void magma_reply_free(magma_reply *r);

// One scan of a growing reply's reasoning or content: from from, with delims, it found no
// delimiter in [from, to), a run of whole symbols, whose text is the field's first len bytes.
typedef struct {
    size_t from, to, len;
    const char *const *delims;
    int on;  // a scan was made
} magma_reply_scan;

// A growing reply parsed again after each token, as a streamed one is: the scans of its reasoning
// and its content resume where the last call's stopped, since until's verdict on a whole symbol
// does not change as the text grows, so a reply of T tokens reads about T tokens' bytes in all
// instead of T^2/2. The calls are parsed again from their start: magma_reply_stream_due says when
// that can close one more.
// Zeroed to start, magma_reply_stream_free after.
typedef struct {
    magma_reply rep;
    magma_reply_scan reasoning, content;
    int in_calls;  // the content has ended at a call: only calls grow from here
    size_t seen;   // the bytes magma_reply_stream_due has looked at
} magma_reply_stream;

// magma_reply_parse with complete 0 into st->rep, valid until the next call; text must extend
// the last call's text (the same reply, grown), kind and tools the same.
int magma_reply_stream_parse(magma_reply_stream *st, magma_chat_kind kind, const char *text, size_t n,
                             const uint8_t *tag, const magma_tools *tools);
// Whether a parse of text, grown since the last call, can show a reader of closed calls more than the
// last parse did: always before the calls, then only once another </function> line is read.
int magma_reply_stream_due(magma_reply_stream *st, const char *text, size_t n);
void magma_reply_stream_free(magma_reply_stream *st);
