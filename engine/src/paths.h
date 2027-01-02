// Where magma's files are: the kernels from the executable's own place, so that a build or an install
// runs from any folder, and the user's files (hardware profile, models, what is made for them) from
// one folder, ~/.magma or the environment's MAGMA_HOME.
#pragma once
#include <limits.h>
#include <stddef.h>

// This program's path as it was started, links not followed; "" when it is longer than PATH_MAX. Never NULL.
const char *magma_program(void);

// path without its folders.
const char *magma_path_base(const char *path);
// Whether a file sits beside the model, named as it with suffix added (".dflash", ".ahead"). That name is
// put in out when out is not NULL, whether or not the file is there; "" when it is too long.
int magma_path_beside(const char *gguf, const char *suffix, char out[PATH_MAX]);

// The kernels' folder: "../kernels" from the executable's folder in a build tree (engine/build/magma),
// "../share/magma/kernels" in an install (bin/magma, links followed). With neither there the
// install's path, which the open then names as missing. Never NULL.
const char *magma_kernel_dir(void);

// The text magma ahead reads when given none, beside the kernels: "../text/ahead.txt" in a build tree,
// "../share/magma/text/ahead.txt" in an install. Never NULL.
const char *magma_ahead_text(void);

// The text whose start magma benchmark reads as its prompt, beside the kernels: "../text/benchmark.txt" in a build
// tree, "../share/magma/text/benchmark.txt" in an install. Never NULL.
const char *magma_benchmark_text(void);

// The folder of the short check's references (check.h), beside the kernels: "../text/check" in a build tree,
// "../share/magma/text/check" in an install. Never NULL.
const char *magma_check_dir(void);

// The user's folder, made by magma_home_make only. Never NULL; "" when neither MAGMA_HOME nor HOME is
// set, which magma_home_make refuses.
const char *magma_home(void);
// Makes the user's folder, readable by its owner alone, and sub in it when not NULL. 0, or -1 with
// the reason in err.
int magma_home_make(const char *sub, char *err, size_t err_len);

// The hardware profile read and written when --profile names none: the user's folder's profile.txt;
// a build tree's own engine/profile.txt instead when it exists and MAGMA_HOME is unset.
const char *magma_profile_default(void);

// The folders searched for models, separated by ':': the environment's MAGMA_MODEL_DIRS, else the
// user's folder's models, a build tree's models folder, LM Studio's and Ollama's.
const char *magma_model_dirs(void);
