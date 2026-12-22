#include "ask.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

magma_ask_io magma_ask_open(FILE *in, FILE *out) {
    return (magma_ask_io){.in = in, .out = out, .echo = !isatty(fileno(in))};
}

const char *magma_ask(magma_ask_io *io, const char *question, const char *def) {
    for (;;) {
        if (def && *def) fprintf(io->out, "%s [%s]: ", question, def);
        else fprintf(io->out, "%s: ", question);
        fflush(io->out);
        if (io->defaults) {
            // The same question again: its default was refused, and would be for ever.
            const int refused = strcmp(io->line, question) == 0;
            snprintf(io->line, sizeof io->line, "%s", question);
            fprintf(io->out, "%s\n", def && !refused ? def : "");
            return refused ? NULL : def;
        }
        if (!fgets(io->line, sizeof io->line, io->in)) {
            fputc('\n', io->out);
            return NULL;
        }
        size_t n = strlen(io->line);
        if (n == sizeof io->line - 1 && io->line[n - 1] != '\n') {
            int ch;
            while ((ch = fgetc(io->in)) != EOF && ch != '\n') {
            }
            fprintf(io->out, "%sthe answer is too long\n", io->echo ? "\n" : "");
            continue;
        }
        while (n && isspace((unsigned char)io->line[n - 1])) io->line[--n] = '\0';
        const char *s = io->line;
        while (isspace((unsigned char)*s)) s++;
        if (!*s && def) s = def;
        if (io->echo) fprintf(io->out, "%s\n", s);
        return s;
    }
}

int magma_ask_choice(magma_ask_io *io, const char *question, const char *const *words, const char *const *notes, int n,
                     int def) {
    for (int k = 0; k < n; k++) fprintf(io->out, "  %d) %s: %s\n", k + 1, words[k], notes[k]);
    char d[16];
    snprintf(d, sizeof d, "%d", def + 1);
    for (;;) {
        const char *s = magma_ask(io, question, d);
        if (!s) return -1;
        for (int k = 0; k < n; k++)
            if (strcmp(s, words[k]) == 0) return k;
        char *end;
        const long k = strtol(s, &end, 10);
        if (*s && !*end && k >= 1 && k <= n) return (int)k - 1;
        fprintf(io->out, "answer a number from 1 to %d or a word of the list\n", n);
    }
}

int magma_ask_yes(magma_ask_io *io, const char *question, int def) {
    for (;;) {
        const char *s = magma_ask(io, question, def ? "yes" : "no");
        if (!s) return -1;
        if (strcmp(s, "yes") == 0 || strcmp(s, "y") == 0) return 1;
        if (strcmp(s, "no") == 0 || strcmp(s, "n") == 0) return 0;
        fprintf(io->out, "answer yes or no\n");
    }
}

int magma_ask_opt(magma_ask_io *io, magma_opt o, const char *question, const char *def, char *buf, size_t len) {
    const magma_opt_def *d = &magma_opts[o];
    for (;;) {
        const char *s = magma_ask(io, question, def);
        if (!s) return -1;
        if (magma_opt_valid(o, s) && strlen(s) < len) {
            memcpy(buf, s, strlen(s) + 1);
            return 0;
        }
        if (d->type == MAGMA_T_TEXT) fprintf(io->out, "%s takes %s: %s\n", d->name, d->value, d->help);
        else fprintf(io->out, "%s takes %s from %g to %g: %s\n", d->name, d->value, d->min, d->max, d->help);
    }
}
