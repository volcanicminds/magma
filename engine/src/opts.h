// The engine's options in one registry: the command line's parser, the help, the
// settings file of `magma run` and `magma wizard` all read them from here, so an option is added or
// removed in one place. engine/check_opts.sh fails when code outside opts.c compares an argument
// with an option's name.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "budget.h"
#include "bytes.h"
#include "json.h"
#include "sampler.h"

typedef enum {
    // The commands that open the engine.
    MAGMA_CMD_KL,
    MAGMA_CMD_GENERATE,
    MAGMA_CMD_SPEED,
    MAGMA_CMD_REPLAY,
    MAGMA_CMD_SERVE,
    MAGMA_CMD_PREFILLCHECK,
    MAGMA_CMD_OVERHEAD,
    MAGMA_CMD_STEPCOST,
    MAGMA_CMD_STEPCHECK,
    MAGMA_CMD_QUEUECHECK,
    MAGMA_CMD_RESTORECHECK,
    MAGMA_CMD_SEQCHECK,
    MAGMA_CMD_SEQSPEED,
    MAGMA_CMD_KERNELTIME,
    MAGMA_CMD_MTPCHECK,
    MAGMA_CMD_DFLASHCHECK,
    MAGMA_CMD_KVKL,
    // The others.
    MAGMA_CMD_SETUP,
    MAGMA_CMD_UNINSTALL,
    MAGMA_CMD_BENCHMARK,
    MAGMA_CMD_LS,
    MAGMA_CMD_ADD,
    MAGMA_CMD_RM,
    MAGMA_CMD_DEFAULT,
    MAGMA_CMD_REALIGN,
    MAGMA_CMD_MIX,
    MAGMA_CMD_DRAFTER,
    MAGMA_CMD_AHEAD,
    MAGMA_CMD_RUN,
    MAGMA_CMD_WIZARD,
    MAGMA_CMD_HELP,
    MAGMA_CMD_LOAD,
    MAGMA_CMD_REF,
    MAGMA_CMD_RECOMMEND,
    MAGMA_CMD_PROFILE,
    MAGMA_CMD_KERNELS,
    MAGMA_CMD_MVTIME,
    MAGMA_CMD_EXPTIME,
    MAGMA_CMD_CODETIME,
    MAGMA_CMD_INFO,
    MAGMA_CMD_SELFTEST,
    MAGMA_CMD_INSPECT,
    MAGMA_CMD_ROWS,
    MAGMA_CMD_NGRAM,
    MAGMA_CMD_CACHESIM,
    MAGMA_CMD_TOKENIZE,
    MAGMA_CMD_DETOKENIZE,
    MAGMA_CMD_RENDER,
    MAGMA_CMD_REPLYPARSE,
    MAGMA_CMD_TOOLGRAMMAR,
    MAGMA_CMD_COUNT
} magma_cmd;

// 0 stays free so that the registry's zero-filled lists end there.
typedef enum {
    MAGMA_OPT_NONE,
    // Before the command.
    MAGMA_OPT_PRINT_SETTINGS,
    MAGMA_OPT_PROFILE,
    MAGMA_OPT_MEMORY,
    MAGMA_OPT_KEEP_FREE,
    MAGMA_OPT_CACHE,
    MAGMA_OPT_NO_FOLLOW,
    MAGMA_OPT_FOLLOW_WOBBLE,
    MAGMA_OPT_KV_Q8,
    MAGMA_OPT_KV_F16,
    MAGMA_OPT_KV_V4,
    MAGMA_OPT_FAST,
    MAGMA_OPT_EXACT,
    MAGMA_OPT_EXPERTS,
    MAGMA_OPT_PLE,
    MAGMA_OPT_AHEAD,
    MAGMA_OPT_AHEAD_WIDE,
    MAGMA_OPT_AHEAD_FIT,
    MAGMA_OPT_NO_AHEAD_FIT,
    MAGMA_OPT_PAUSE_SPIN,
    MAGMA_OPT_PAUSE_SPLIT,
    MAGMA_OPT_PAUSES,
    MAGMA_OPT_TOKEN_PREFILL,
    MAGMA_OPT_CHECK_QSA,
    MAGMA_OPT_DENSE_ATTENTION,
    // setup's and uninstall's.
    MAGMA_OPT_YES,
    // ahead's.
    MAGMA_OPT_TEXT,
    MAGMA_OPT_ROUTES,
    // serve's.
    MAGMA_OPT_CTX,
    MAGMA_OPT_MTP,
    MAGMA_OPT_MTP_HEAD,
    MAGMA_OPT_MTP_FLOOR,
    MAGMA_OPT_HOST,
    MAGMA_OPT_PORT,
    MAGMA_OPT_DOCKER,
    MAGMA_OPT_STATE_DIR,
    MAGMA_OPT_STATE_CONVS,
    MAGMA_OPT_STATE_GB,
    MAGMA_OPT_STATE_IDLE,
    MAGMA_OPT_KEEP_WARM,
    MAGMA_OPT_REASONING_BUDGET,
    MAGMA_OPT_REASONING_BUDGET_MESSAGE,
    MAGMA_OPT_TEMP,
    MAGMA_OPT_TOP_P,
    MAGMA_OPT_TOP_K,
    MAGMA_OPT_MIN_P,
    // generate's (with MTP, MTP_HEAD and MTP_FLOOR above).
    MAGMA_OPT_GEN_CTX,
    MAGMA_OPT_DRAFT,
    MAGMA_OPT_MTP_TRACE,
    MAGMA_OPT_MTP_SWEEP,
    MAGMA_OPT_DFLASH,
    MAGMA_OPT_NO_DRAFT,
    MAGMA_OPT_NO_QUEUE,
    MAGMA_OPT_WHOLE_HEAD,
    MAGMA_OPT_WHOLE_KV,
    MAGMA_OPT_DFLASH_SWEEP,
    MAGMA_OPT_DFLASH_ROWS,
    MAGMA_OPT_DRAFT_RANGES,
    MAGMA_OPT_FORCE,
    // kl's, speed's and replay's.
    MAGMA_OPT_REFERENCE,
    MAGMA_OPT_SPLIT,
    MAGMA_OPT_PREFILL,
    MAGMA_OPT_PREFILL_KINDS,
    MAGMA_OPT_TIMES,
    MAGMA_OPT_HEAD,
    // cachesim's.
    MAGMA_OPT_RESPLIT,
    // ref's.
    MAGMA_OPT_TRACE,
    MAGMA_OPT_LIKE_LLAMA_CPU,
    MAGMA_OPT_REF_MTP,
    MAGMA_OPT_GPU_DELTANET,
    MAGMA_OPT_CHECK_DELTANET,
    MAGMA_OPT_GPU_ATTENTION,
    MAGMA_OPT_CHECK_ATTENTION,
    MAGMA_OPT_GPU_MOE,
    MAGMA_OPT_CHECK_MOE,
    MAGMA_OPT_GPU_LAYERS,
    MAGMA_OPT_CHECK_LAYERS,
    MAGMA_OPT_ROUTE_TRACE,
    MAGMA_OPT_ACT_DUMP,
    MAGMA_OPT_COUNT
} magma_opt;

typedef enum {
    MAGMA_T_FLAG,  // no value
    MAGMA_T_UINT,  // a whole number from min to max
    MAGMA_T_INT,   // the same, signed
    MAGMA_T_REAL,  // a finite number from min to max, each bound in or out (MAGMA_OF_ flags)
    MAGMA_T_TEXT,  // any text but the empty one
} magma_opt_type;

typedef enum {
    MAGMA_OPT_CURRENT,     // asked by the wizard when it has a question
    MAGMA_OPT_DEPRECATED,  // still taken, with a warning that names what replaces it
    MAGMA_OPT_DIAGNOSTIC,  // checks and measures: taken, never asked, left out of written settings
} magma_opt_state;

#define MAGMA_OF_DEFAULT 1u   // def (or def_text) is the value when the option is not given
#define MAGMA_OF_MIN_OPEN 2u  // the value must be above min, not equal to it
#define MAGMA_OF_MAX_OPEN 4u  // below max, not equal to it
#define MAGMA_OF_ALONE 8u     // takes no option before the command
#define MAGMA_OF_PATH 16u     // a file or a folder: the map of models keeps it absolute

typedef struct {
    const char *name;   // "--memory"; the settings file's key is the name without its dashes
    const char *alias;  // a second spelling on the command line ("-c"), or NULL
    magma_opt_type type;
    int before;         // given before the command; else among the command's own arguments
    uint64_t cmds;      // the commands that take it: bits 1 << magma_cmd
    double min, max;    // numbers' range
    unsigned flags;     // MAGMA_OF_
    double def;         // with MAGMA_OF_DEFAULT, the default of a number (a flag's is off)
    const char *def_text;  // with MAGMA_OF_DEFAULT, the default of a text or a word
    const char *word;   // a word taken in place of a number ("all"), or NULL
    magma_opt_state state;
    const char *value;  // the value's name in the help ("<GiB>"), NULL for a flag
    const char *help;   // what it does; a deprecated option's names what replaces it
    const char *question;  // the wizard's question, NULL when the wizard does not ask it
} magma_opt_def;

extern const magma_opt_def magma_opts[MAGMA_OPT_COUNT];

// The options that cannot go together: each group's members are pairwise exclusive.
typedef struct {
    magma_opt opt[4];  // zero-terminated
    const char *why;
} magma_opt_conflict;
extern const magma_opt_conflict magma_opt_conflicts[];
extern const size_t magma_opt_n_conflicts;

// An option that needs another one given.
typedef struct {
    magma_opt opt, needs;
} magma_opt_need;
extern const magma_opt_need magma_opt_needs[];
extern const size_t magma_opt_n_needs;

// The most depths magma speed times, and budgets magma cachesim replays.
#define MAGMA_SPEED_DEPTHS 8
#define MAGMA_CACHESIM_BUDGETS 16
// A command's arguments with no upper count (magma render takes any number of requests in one call).
#define MAGMA_ARGS_ANY INT32_MAX

typedef struct {
    const char *name;
    const char *args;  // the arguments that are no option, as the help shows them
    const char *help;
    // Their count, which the parser checks, --print-settings included: min to max, and with pairs
    // set the first, then pairs.
    int32_t min, max;
    int pairs;
} magma_cmd_def;
extern const magma_cmd_def magma_cmds[MAGMA_CMD_COUNT];

typedef struct {
    int set;
    double num;        // a flag's 1, a number's value, a word's 0
    const char *text;  // the argument as given (numbers and texts), or the word
    int word;          // the value is the option's word
} magma_optval;

typedef struct {
    magma_cmd cmd;
    int n_pos;
    char **pos;  // the command's arguments that are no option, in their order
    magma_optval v[MAGMA_OPT_COUNT];
} magma_args;

// Reads argv[1..argc-1]: the options before the command, the command, then its arguments, its
// options among them in any order. 0; 1 when there is no command or an unknown one (the caller
// prints the overview); 2 with the reason on stderr for an unknown option, a value out of its
// range, an option given twice, one the command does not take, two that conflict, one without
// the option it needs. A deprecated option gets a warning on stderr. a->pos is allocated.
// Those before the command are taken after it too, where the command has them.
int magma_args_parse(int argc, char **argv, magma_args *a);
void magma_args_free(magma_args *a);
// Its two halves, for a caller that adds options between them (magma_models_apply): the command line
// read, each value checked alone; then the arguments' count, the conflicts and the needs. Same returns.
int magma_args_read(int argc, char **argv, magma_args *a);
int magma_args_check(const magma_args *a);
// Sets option o as the command line would (a flag's text is not read); text must outlive a. 0, or -1
// when it is no value of o.
int magma_args_put(magma_args *a, magma_opt o, const char *text);
// Whether an option already in a excludes o.
int magma_args_bars(const magma_args *a, magma_opt o);
// An option's value: as given, else its default. A number's or a flag's (0 when off or unset);
// a text's, NULL when unset with no default.
double magma_args_num(const magma_args *a, magma_opt o);
const char *magma_args_text(const magma_args *a, magma_opt o);
int magma_args_has(const magma_args *a, magma_opt o);
// Whether the command takes option o (before it or among its arguments).
int magma_cmd_takes(magma_cmd c, magma_opt o);
// The option o needs given with it, MAGMA_OPT_NONE for none.
magma_opt magma_opt_needed(magma_opt o);
// Whether s is a value the parser takes for option o (a wizard's answer, checked as a typed one).
int magma_opt_valid(magma_opt o, const char *s);
// The budget the options give (--memory and --keep-free in GiB, the unit of the Mac's memory, so
// "at most 8" and "keep 8 free" agree on 16 GiB; --cache in GB of 1e9 as magma
// cachesim's budgets), auto with none.
magma_budget_opt magma_args_budget(const magma_args *a);
// The server's sampling for a request that names none: on when its reply thinks, off when Qwen4's
// does not (the second set of Qwen4's card). An option given holds in both.
void magma_args_sampling(const magma_args *a, magma_sampling *on, magma_sampling *off);
// The KV cache the options ask for, a magma_fwd_new format: 1 at 8 bits, 2 at 8 bits with the
// values at q4_0's 16 levels (--kv-v4), 0 at f16, -1 none (magma_fwd_kv_q8_default).
int magma_args_kv(const magma_args *a);

// The help: one command's arguments and options, or with one of the two below the everyday commands
// or all the others, by section, a line each.
#define MAGMA_HELP_OVERVIEW (-1)
#define MAGMA_HELP_ADVANCED (-2)
void magma_help(FILE *out, int cmd);
// The command of a name ("list" is ls), MAGMA_CMD_COUNT for none.
magma_cmd magma_cmd_find(const char *name);
// Every option the command takes with its value in effect, one "name value" line each (flags on
// or off, unset values "unset"), after the command and its arguments: what --print-settings shows.
void magma_args_print(FILE *out, const magma_args *a);

// The settings file (JSON): {"magma": "settings", "version": 1, "command": ..., "args": [...],
// "options": {name without dashes: value}}, true or false for a flag, null for a value unset.
// Writes a's command, arguments and every option it takes but the diagnostic ones, those not
// given at their defaults; 0, or -1 with the reason in err.
int magma_settings_write(const char *path, const magma_args *a, char *err, size_t err_len);
// The command line a settings file stands for, argv[0] being argv0: options before the command,
// the command, its arguments, its options. Values are checked by magma_args_parse, as typed ones.
// 0, or -1 with the reason in err (not a settings file, an unknown key, a command run or wizard,
// a value of the wrong JSON type). *argv and its strings are allocated.
int magma_settings_argv(const char *path, const char *argv0, int *argc, char ***argv, char *err, size_t err_len);
// The option of command c a JSON key names (its name without the dashes), or MAGMA_OPT_NONE.
magma_opt magma_opt_by_key(magma_cmd c, const char *key);
// An option's value as JSON, from its text; and back: *text is the value ("true" for a flag on), NULL
// for null or false, held by j or by num. 0, or -1 (out of memory; a wrong JSON type, the reason in err).
int magma_opt_to_json(magma_bytes *b, magma_opt o, const char *text);
int magma_opt_from_json(magma_opt o, const magma_json *j, char num[64], const char **text, char *err, size_t err_len);
// Prints argv as one shell command line, quoting what the shell would split or expand.
void magma_print_command(FILE *out, int argc, char **argv);
