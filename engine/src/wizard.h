// magma wizard: asks for a server's settings and writes them as a settings file
// (opts.h) that magma run starts. It offers the models in the model folders that magma runs, and
// the contexts that fit the memory, planned without a GPU as the open plans them
// (magma_fwd_plan_bytes, magma_weights_plan_bytes, magma_budget_plan).
#ifndef MAGMA_WIZARD_H
#define MAGMA_WIZARD_H

#include <stdio.h>

// The settings file magma wizard writes when given none.
#define MAGMA_WIZARD_FILE "magma-settings.json"
// The folders searched for models, separated by ':', when the environment's MAGMA_MODEL_DIRS is
// unset; the build sets it (Makefile).
#ifndef MAGMA_MODEL_DIRS
#define MAGMA_MODEL_DIRS ""
#endif

// Asks on in and out (one answer a line; an empty line takes the default shown in brackets), with
// the hardware profile at profile_path, and writes path: an existing file is offered for editing,
// its answers as the defaults, or for a reset to the registry's defaults; either keeps the old file
// as path.bak. Prints the command the file stands for. 0; 1 on a failure, with the reason; 2 when
// the answers end or the user leaves, nothing written.
int magma_wizard(const char *path, const char *argv0, const char *profile_path, FILE *in, FILE *out);

#endif
