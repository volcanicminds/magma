// JSON schemas as llama.cpp reads them for a tool's parameters (common/json-schema.cpp at
// fac2b15): a tree of the subset upstream supports, with every schema outside it
// refused by the message upstream throws, and the JSON types each node's values may take.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "json.h"

// The JSON types a value may take (upstream's type_set). A number may be written as an integer.
enum {
    MAGMA_TY_STRING = 1,
    MAGMA_TY_INTEGER = 2,
    MAGMA_TY_NUMBER = 4,
    MAGMA_TY_BOOLEAN = 8,
    MAGMA_TY_NULL = 16,
    MAGMA_TY_ARRAY = 32,
    MAGMA_TY_OBJECT = 64,
    MAGMA_TY_ALL = 127,
};

typedef enum {
    MAGMA_SK_ANY,
    MAGMA_SK_REF,
    MAGMA_SK_ANY_OF,
    MAGMA_SK_ALL_OF,
    MAGMA_SK_CONST,
    MAGMA_SK_ENUM,
    MAGMA_SK_NULL,
    MAGMA_SK_BOOLEAN,
    MAGMA_SK_NUMBER,
    MAGMA_SK_INTEGER,
    MAGMA_SK_STRING,
    MAGMA_SK_ARRAY,
    MAGMA_SK_TUPLE,
    MAGMA_SK_OBJECT,
} magma_schema_kind;

typedef enum { MAGMA_SF_NONE, MAGMA_SF_UUID, MAGMA_SF_DATE, MAGMA_SF_TIME, MAGMA_SF_DATE_TIME } magma_schema_format;

typedef struct magma_schema magma_schema;

typedef struct {
    const char *name;  // into the schema's JSON
    size_t len;
    magma_schema *schema;
    int required;
} magma_schema_prop;

// One node; the fields of its kind are set, the rest zero. Strings and values point into the
// JSON the document was built from, which must outlive it.
struct magma_schema {
    magma_schema_kind kind;
    magma_schema **child;  // ANY_OF and ALL_OF: the alternatives; TUPLE: the items
    uint32_t n_child;
    const magma_json *value;  // CONST: the value; ENUM: the array of values
    const char *ref;          // REF: the reference, "#/..."
    size_t ref_len;
    const magma_schema *target;  // REF: the node it names
    int64_t min, max;            // INTEGER: inclusive bounds, INT64_MIN and INT64_MAX when unbounded
    const char *pattern;         // STRING: NULL or empty when absent
    size_t pattern_len;
    magma_schema_format format;
    int min_len, max_len;    // STRING: max_len -1 when unbounded
    magma_schema *items;     // ARRAY: an ANY node when "items" is absent
    int min_items, max_items;  // ARRAY: max_items -1 when unbounded
    magma_schema_prop *prop;   // OBJECT: in the schema's order
    uint32_t n_prop;
    magma_schema *additional;  // OBJECT: NULL when no other key is allowed
};

typedef struct magma_schema_doc magma_schema_doc;

// The work one request's schemas may take, nodes built and steps (keys passed over, nodes walked).
// Upstream sets no bound: a type array builds the schema it sits in once per type, and the value
// types walk every path through shared references, so a schema of a few kilobytes takes work
// exponential in its depth. A request past either bound is refused.
#define MAGMA_SCHEMA_NODES (1u << 18)
#define MAGMA_SCHEMA_STEPS (1u << 24)
typedef struct {
    size_t nodes, steps;  // left, from MAGMA_SCHEMA_NODES and MAGMA_SCHEMA_STEPS
} magma_schema_budget;

// The tree of schema (common_chat_schema_from_json); NULL with upstream's message in err ("JSON
// schema error at PATH: ...") when the schema falls outside the subset, when it would take more of
// the budget than is left, or when out of memory.
magma_schema_doc *magma_schema_build(const magma_json *schema, magma_schema_budget *budget, char *err,
                                     size_t err_len);
const magma_schema *magma_schema_root(const magma_schema_doc *d);
void magma_schema_free(magma_schema_doc *d);

// The JSON types s's values may take into *types (common_chat_schema::value_types): 0, or -1 with
// the reason in err when the walk nests deeper than upstream's limit or runs out of budget steps.
int magma_schema_types(const magma_schema *s, magma_schema_budget *budget, unsigned *types, char *err,
                       size_t err_len);
