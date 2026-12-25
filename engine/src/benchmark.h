// magma benchmark: how fast a model runs on this Mac with the options its server starts with, in a
// report the user can share.
#pragma once
#include <stdint.h>
#include <stdio.h>

#include "bytes.h"
#include "opts.h"

#define MAGMA_BENCHMARK_ROUNDS 2

// What one round's magma generate printed.
typedef struct {
    uint32_t n_prompt, n_reply;
    double read, decode;           // tokens a second
    double cached, experts, held;  // GB: the expert cache, every expert, Metal's memory after the open
} magma_benchmark_round;

// All the report says.
typedef struct {
    char model[256];  // the file's name, or why it is withheld (magma_benchmark_model)
    char arch[32];
    uint64_t model_bytes, ram_bytes;
    char mac[64], chip[64], macos[32];
    int gpu_cores;       // 0 unknown
    long wired_limit_mb;  // 0 macOS's default, -1 unknown
    int drafter, ple;    // a drafter, an n-gram table of its own
    char options[512];
    const char *thermal[2];  // before and after, NULL unknown
    magma_benchmark_round round[MAGMA_BENCHMARK_ROUNDS];
} magma_benchmark_facts;

// Reads a round from magma generate's output; 0, or -1 when a line it needs is not there.
int magma_benchmark_parse(const char *out, magma_benchmark_round *r);

// The name of the file at path for the report, its folders left out; when it holds one of the n words
// (this Mac's and its user's names), in any case, a line that says so instead.
void magma_benchmark_model(const char *path, const char *const *words, int n, char out[256]);

// The report as Markdown. Nothing of the user's enters it but the model's name, by the function above,
// and the options' numbers: no path, user or machine name. 0, or -1 when out of memory.
int magma_benchmark_report(magma_bytes *b, const magma_benchmark_facts *f);

// a is the command line with its model from the map (magma_models_apply). Measures, prints the report
// and keeps it in magma's folder; sends nothing. 0; 1 on a failure, with the reason.
int magma_benchmark(const magma_args *a, FILE *out);
