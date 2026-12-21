// JSON schemas turned into GBNF as llama.cpp's converter writes them (common_chat_schema_converter
// in common/json-schema-to-grammar.cpp at fac2b15): the same rules under the same
// names, byte for byte, from the trees of schema.h. One converter takes every schema of a request,
// as upstream's build_grammar does, so the schemas share their rules: a primitive is written once,
// and a name two schemas give different bodies takes a number on the later one.
#pragma once
#include <stddef.h>
#include "bytes.h"
#include "schema.h"

typedef struct magma_gbnf_conv magma_gbnf_conv;

// NULL when out of memory.
magma_gbnf_conv *magma_gbnf_conv_new(void);
// Adds the rules of s under name (add_schema, name not empty) and returns the rule its values start
// at, kept by c until freed; "" where upstream returns it, a schema with errors that finish reports.
// NULL with the message in err where upstream throws (a schema nested deeper than 128 levels, a
// property name longer than 128 characters beside additionalProperties, an allOf of numbers with an
// empty range, an integer whose maximum is INT64_MIN), when the budget runs out, or when out of memory; c then takes no more schemas.
const char *magma_gbnf_conv_add(magma_gbnf_conv *c, const char *name, const magma_schema *s,
                                magma_schema_budget *budget, char *err, size_t err_len);
// The grammar (check_errors, then format_grammar): 0 with one `name ::= body` line per rule, in
// byte order of the names, appended to out, and the warnings joined by "; " (upstream prints them)
// into warn when not NULL; -1 with the message in err after a failed add, when a schema had errors
// ("JSON schema conversion failed:" and one per line), or when out of memory.
int magma_gbnf_conv_finish(magma_gbnf_conv *c, magma_bytes *out, magma_bytes *warn, char *err, size_t err_len);
void magma_gbnf_conv_free(magma_gbnf_conv *c);
