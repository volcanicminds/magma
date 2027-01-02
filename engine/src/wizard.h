// magma wizard: asks for a server's settings and writes them as a settings file
// (opts.h) that magma run starts. It offers the models in the model folders that magma runs, and
// the contexts that fit the memory, planned without a GPU as the open plans them
// (magma_fwd_plan_bytes, magma_weights_plan_bytes, magma_budget_plan). magma setup (setup.h) finds the
// models and asks the server's questions with the same functions.
#ifndef MAGMA_WIZARD_H
#define MAGMA_WIZARD_H

#include <limits.h>
#include <stdio.h>

#include "ask.h"
#include "opts.h"

// The settings file magma wizard writes when given none.
#define MAGMA_WIZARD_FILE "magma-settings.json"

// Asks on in and out (one answer a line; an empty line takes the default shown in brackets), with
// the hardware profile at profile_path, and writes path: an existing file is offered for editing,
// its answers as the defaults, or for a reset to the registry's defaults; either keeps the old file
// as path.bak. Prints the command the file stands for. 0; 1 on a failure, with the reason; 2 when
// the answers end or the user leaves, nothing written.
int magma_wizard(const char *path, const char *argv0, const char *profile_path, FILE *in, FILE *out);

typedef struct {
    char **v;
    size_t n, cap;
} magma_paths;
void magma_paths_free(magma_paths *p);

// The models magma runs under the folders of dirs (':' separated), sorted, and the count of other
// GGUF files to *skipped; a folder that cannot be read is skipped. 0, or -1 out of memory.
int magma_find_models(const char *dirs, magma_paths *out, int *skipped);

// The answers to a server's questions, and the arguments they make, which point to them and to prev's
// texts.
typedef struct {
    char model[PATH_MAX], budget[64], experts[16], ctx[16], port[16], state_dir[PATH_MAX], convs[16], gb[32], idle[16];
    magma_args a;
} magma_server;

// Asks the memory, the KV cache, the experts a token, the context, the port, Docker's way in and
// the prompt states of `magma serve <model>`, prev's values (NULL for none) as the defaults, its other
// options carried but the diagnostic ones; with drafter set the model has a drafter's file, so its MTP
// layer is not offered. 0, with s->a to free; 1 on a failure, printed; 2 when the answers end.
int magma_ask_server(magma_ask_io *io, const char *model, const char *profile_path, const magma_args *prev, int drafter,
                     magma_server *s);

// prev's options the questions do not ask into a, the answers' arguments: not the diagnostic ones, nor one
// an answer excludes, which is named on out.
void magma_server_carry(magma_args *a, const magma_args *prev, FILE *out);

#endif
