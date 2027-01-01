#!/usr/bin/env python3
"""Writes the reference of magma's short check (src/check.h) from the records of a less compressed model.

Usage: check_ref.py plan <ids folder>
       check_ref.py write <ids folder> <records folder> <out>

The ids folder holds code.ids, italian.ids, english.ids and tools.ids, each made from its text in
text/check by magma tokenize. plan prints, for every text, the arguments of the run that writes its
records with the less compressed model: magma kvkl <gguf> <ids> <depth> <window> <records> write.
write keeps the likeliest tokens of every record, with their log probabilities, in one file.
"""
import array
import heapq
import os
import struct
import sys

TOP = 20
SCORED = 160
STEPS_WARM = 32  # the tokens "writing" decodes before its first scored one
# Name, ids file, whether the positions before the scored ones are read as a prompt.
TEXTS = [("code", "code", True), ("italian", "italian", True), ("english", "english", True),
         ("tools", "tools", True), ("writing", "code", False)]


def read_ids(folder, name):
    with open(os.path.join(folder, name + ".ids")) as f:
        return [int(w) for w in f.read().split()]


def layout(ids, prompt):
    """First scored position and the tokens the check runs: kvkl needs one token more."""
    first = len(ids) - 1 - SCORED if prompt else STEPS_WARM
    return first, first + SCORED


def likeliest(record, n_vocab):
    scale, low = struct.unpack("<2f", record[:8])
    q = array.array("H", record[8:8 + 2 * n_vocab])
    best = heapq.nlargest(TOP, range(n_vocab), key=q.__getitem__)
    return b"".join(struct.pack("<If", i, min(0.0, scale * q[i] + low)) for i in best)


def main(argv):
    if len(argv) == 3 and argv[1] == "plan":
        for name, source, prompt in TEXTS:
            first, _ = layout(read_ids(argv[2], source), prompt)
            print(name, os.path.join(argv[2], source + ".ids"), first, SCORED)
        return 0
    if len(argv) != 5 or argv[1] != "write":
        print(__doc__, file=sys.stderr)
        return 2
    out, n_vocab = b"", 0
    for name, source, prompt in TEXTS:
        ids = read_ids(argv[2], source)
        first, n = layout(ids, prompt)
        path = os.path.join(argv[3], name + ".rec")
        size = os.path.getsize(path) // SCORED
        if os.path.getsize(path) != size * SCORED:
            raise SystemExit(f"{path}: not {SCORED} records")
        n_vocab = size // 2 - 4  # an even vocabulary, as every model's here is
        out += struct.pack("<16s3I", name.encode(), first if prompt else 0, first, n)
        out += struct.pack(f"<{n}I", *ids[:n])
        with open(path, "rb") as f:
            for _ in range(SCORED):
                out += likeliest(f.read(size), n_vocab)
    with open(argv[4], "wb") as f:
        f.write(b"MAGMACHK" + struct.pack("<3I", n_vocab, TOP, len(TEXTS)) + out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
