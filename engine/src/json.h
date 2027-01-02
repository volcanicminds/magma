// JSON as llama.cpp's server reads it (nlohmann::ordered_json): strict RFC 8259,
// object keys in the order given, integers apart from floats; and written as the `tojson` filter
// of its Jinja runtime writes it.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "bytes.h"

typedef enum { MAGMA_J_NULL, MAGMA_J_BOOL, MAGMA_J_INT, MAGMA_J_FLOAT, MAGMA_J_STRING, MAGMA_J_ARRAY, MAGMA_J_OBJECT } magma_json_type;

typedef struct magma_json magma_json;
struct magma_json {
    magma_json_type type;
    union {
        int b;
        int64_t i;
        double f;
        struct {
            const char *s;  // NUL terminated, may hold NULs before len
            size_t len;
        } str;
        struct {
            magma_json **v;
            size_t n;
        } arr;
        struct {
            magma_json **k;  // MAGMA_J_STRING keys, unique
            magma_json **v;
            size_t n;
        } obj;
    };
};

// Owns every value of one parsed text.
typedef struct magma_json_doc magma_json_doc;

// NULL with the reason in err when the text is not valid JSON (invalid UTF-8 included), nests
// deeper than MAGMA_JSON_MAX_DEPTH, or holds an integer outside int64.
#define MAGMA_JSON_MAX_DEPTH 128
magma_json_doc *magma_json_parse(const char *text, size_t len, char *err, size_t err_len);
const magma_json *magma_json_root(const magma_json_doc *d);
void magma_json_free(magma_json_doc *d);

// The value of key in an object; NULL when j is not an object or has no such key.
const magma_json *magma_json_get(const magma_json *j, const char *key);
int magma_json_is_string(const magma_json *j, const char *s);

// Appends j as `tojson` writes it: separators ", " and ": ", keys in order, non-ASCII bytes as
// they are, floats as Python's repr; -1 when out of memory.
int magma_json_dump(const magma_json *j, magma_bytes *out);
// Appends j as nlohmann's dump() writes it (common_json::dump, upstream's grammar literals):
// separators "," and ":", keys in order, strings as magma_json_escape, floats as its to_chars;
// -1 when out of memory.
int magma_json_dump_compact(const magma_json *j, magma_bytes *out);
// Appends the inside of s as a JSON string, as nlohmann's dump writes it with ensure_ascii off:
// '"', '\' and the control characters escaped (\u00xx in lower case where no short form exists),
// every other byte as it is; -1 when out of memory.
int magma_json_escape(magma_bytes *out, const char *s, size_t n);
// The same with its quotes: the whole string.
int magma_json_quote(magma_bytes *out, const char *s, size_t n);
