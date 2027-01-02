// Writing a JSON text piece by piece: the first failed append marks it out of memory and the rest do
// nothing, so that a writer checks once at its end.
#pragma once

#include <string.h>

#include "bytes.h"
#include "json.h"

typedef struct {
    magma_bytes b;
    int oom;
} jw;

static inline void w_raw(jw *w, const void *s, size_t n) {
    if (!w->oom && magma_bytes_put(&w->b, s, n)) w->oom = 1;
}

static inline void w_s(jw *w, const char *s) { w_raw(w, s, strlen(s)); }

// A string with its quotes, and the inside of one.
static inline void w_str(jw *w, const char *s, size_t n) {
    if (!w->oom && magma_json_quote(&w->b, s, n)) w->oom = 1;
}
static inline void w_esc(jw *w, const char *s, size_t n) {
    if (!w->oom && magma_json_escape(&w->b, s, n)) w->oom = 1;
}

static inline void w_cstr(jw *w, const char *s) { w_str(w, s, strlen(s)); }

static inline void w_json(jw *w, const magma_json *j) {
    if (!w->oom && magma_json_dump(j, &w->b)) w->oom = 1;
}
