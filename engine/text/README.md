# The engine's texts

## The read-ahead's text

`ahead.txt` is the text `magma ahead` has a model read when no other is given, to fit the read-ahead's matrices, and the same read gives `magma setup` the experts it sizes the cache by. It holds 28 conversations, about 29,000 tokens of code, prose and reasoning in several languages, in the chat form of Qwen's models. The questions were written for it; the answers are Qwen4-35B-A3B's own (Apache-2.0), unchanged, so they may be wrong: only the kind of text matters here.

## The benchmark's text

`benchmark.txt` is what `magma benchmark` has a model read and continue: the first 782 lines of `kernels/ggml.metal` as they were when the command came, in version 0.1.6, and up to 0.2.6: kernels taken from llama.cpp (MIT, see `THIRD_PARTY_NOTICES.md`). It is not built and never changes, so that the reports of different versions compare; `magma selftest` checks it.

## The short check's texts

`check/` is what `magma benchmark` and `magma kl <gguf>` read to see whether a model's results are right on a Mac. `code.txt`, `italian.txt`, `english.txt` and `tools.txt`, a short conversation in which a model uses tools, were written for it. `qwen4-35b-a3b.bin` holds their tokens and, for the last 160 of each and for 160 more of the code read a few at a time, the 20 likeliest next tokens of a less compressed Qwen4-35B-A3B with their log probabilities. `tools/check_ref.py` writes it: its first lines say how. A new file of the model needs no new reference, only its own expected values in `src/check.c`.
