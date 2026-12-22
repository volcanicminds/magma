// Questions on a terminal, or answered by a file, one answer a line: an empty line takes the default
// shown in brackets, and the end of the input stops the questions.
#pragma once
#include <stddef.h>
#include <stdio.h>

#include "opts.h"

typedef struct {
    FILE *in, *out;
    int echo;      // the input is no terminal: the answers are written after their questions
    int defaults;  // every question takes its default and in is not read; one with none, or asked twice in a
                   // row as its default was refused, ends the questions
    char line[4096];  // the answer, or with defaults the last question
} magma_ask_io;

magma_ask_io magma_ask_open(FILE *in, FILE *out);

// The answer to question, trimmed; def (shown in brackets when not empty) for an empty line; NULL
// at the end of the input. Held by io until the next question.
const char *magma_ask(magma_ask_io *io, const char *question, const char *def);
// The index of the answer among n words, each listed with its note, given by its number (from 1)
// or its word; -1 at the end of the input.
int magma_ask_choice(magma_ask_io *io, const char *question, const char *const *words, const char *const *notes, int n,
                     int def);
// 1 yes, 0 no, -1 at the end of the input.
int magma_ask_yes(magma_ask_io *io, const char *question, int def);
// A value of option o into buf, checked as a typed one is; 0, or -1 at the end of the input.
int magma_ask_opt(magma_ask_io *io, magma_opt o, const char *question, const char *def, char *buf, size_t len);
