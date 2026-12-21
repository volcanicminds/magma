# magma

magma is an inference engine for Apple silicon Macs, written in C, Objective-C and Metal with no dependencies beyond the system's frameworks. It runs mixture-of-experts language models that are larger than the Mac's memory: the dense weights stay on the GPU, and the routed experts are read from the SSD into a cache sized to the memory macOS leaves free, which grows and shrinks while the engine runs. It was built and measured on a MacBook Pro with an M1 Pro and 16 GB, running Qwen4-35B-A3B at IQ2_S, a 24.5 GB file, with a DFlash 2 drafter for a faster decode.

The engine serves an OpenAI-compatible API and an Anthropic-compatible one on the Mac's loopback address, so chat clients, the OpenAI SDKs and Claude Code can use it as a local model.

## Requirements

- A Mac with Apple silicon, M1 or later. Only an M1 Pro with 16 GB has been tested.
- macOS 15 or later. Only macOS 27.2 has been tested.
- The Xcode Command Line Tools (`xcode-select --install`); the full Xcode is not needed.
- About 25 GB of SSD space for the model and 1.2 GB for the drafter's download and conversion.
- Python 3 with numpy, only to convert the drafter.

## Build

```sh
git clone https://github.com/volcanicminds/magma.git magma
cd magma
make -C engine
```

The binary is `engine/build/magma`. It compiles the Metal kernels in `engine/kernels/` each time it starts and reads its hardware profile from `engine/profile.txt`, both at the absolute paths of the folder it was built in. If you move the folder, build again with `make -C engine clean && make -C engine`.

## Download the model

magma runs bartowski's GGUF of Qwen4-35B-A3B at IQ2_S (Apache-2.0, 24,546,591,008 bytes). It also runs bartowski's Ornith-1.5-35B-A3B at IQ2_S (MIT, 11.5 GB). Any folder works; the settings wizard looks in `~/.lmstudio/models` and `~/.ollama/models`, or in the folders listed in the `MAGMA_MODEL_DIRS` environment variable, separated by colons.

```sh
mkdir -p ~/.lmstudio/models/bartowski/Qwen4-35B-A3B-GGUF
curl -L -o ~/.lmstudio/models/bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-IQ2_S.gguf \
  https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-IQ2_S.gguf
```

## Realign the model file

This step is optional. bartowski's file aligns its tensors to 32 bytes, so the engine reads each expert slice that falls off the 4 KiB page grid through a buffer and copies it on the CPU. A copy written with `general.alignment` 4096 keeps every metadata value and every tensor's bytes and puts each expert slice on the 4 KiB page grid, where a read goes straight into the expert cache. On the M1 Pro this lowered the CPU time of a decode step at 8K by 1.4 to 2.8 ms; the step's own time stayed within its spread between runs. The copy needs another 25 GB free while it is written; on the M1 Pro it took 21 seconds and the check 13.

```sh
make -C engine build/realign_gguf
M=~/.lmstudio/models/bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-IQ2_S.gguf
engine/build/realign_gguf copy "$M" "$M.4k"
engine/build/realign_gguf check "$M" "$M.4k" && mv "$M.4k" "$M"
```

`check` compares the two files tensor by tensor and prints how many expert slices sit on the grid.

## Add the drafter

The drafter is optional and makes the decode faster. A DFlash 2 drafter proposes 7 tokens at each cycle and the model checks them in one step, so every accepted token saves a step. magma uses the drafter published as `incoai/Qwen4-35B-A3B-DFlash2` (Apache-2.0), converted to a GGUF file with the script in `engine/tools/`. The checkpoint is two files, `config.json` and `model.safetensors` (790 MB at BF16), and the converted file at q4_k takes 406 MB.

```sh
mkdir -p ~/models/Qwen4-35B-A3B-DFlash2
cd ~/models/Qwen4-35B-A3B-DFlash2
curl -L -O https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/main/config.json
curl -L -O https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/main/model.safetensors
cd -
python3 -m pip install numpy
python3 -I engine/tools/dflash_convert.py ~/models/Qwen4-35B-A3B-DFlash2 \
  ~/models/Qwen4-35B-A3B-DFlash2/dflash2-q4_k.gguf q4_k
ln -s ~/models/Qwen4-35B-A3B-DFlash2/dflash2-q4_k.gguf \
  ~/.lmstudio/models/bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-IQ2_S.gguf.dflash
```

The engine takes the drafter by itself when a file, or a link, named as the model with `.dflash` added sits beside it. `--dflash <file>` names another one, and `--no-draft` turns drafting off.

## First run

Check that the engine works on your Mac, then measure the Mac's hardware profile. The selftest needs no model; the profile takes about 40 seconds and is written to `engine/profile.txt`.

```sh
engine/build/magma selftest
engine/build/magma profile ~/.lmstudio/models/bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-IQ2_S.gguf
```

The profile records the GPU's wired memory limit that macOS allows. If you change it with `sudo sysctl iogpu.wired_limit_mb=<MiB>`, which resets at every reboot, the engine asks you to set it back or to measure the profile again.

Then start the server:

```sh
engine/build/magma serve ~/.lmstudio/models/bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-IQ2_S.gguf
```

It prints its memory plan, finds the drafter, reads the expert cache from the SSD and answers on `http://127.0.0.1:8080` with a context of 32,768 tokens. On the M1 Pro, with the default automatic budget and an idle Mac, it held 10.4 GB.

To choose the settings by answering questions instead, run the wizard. It lists the models it finds, asks for the memory budget, the context, the port and where to keep prompt states, writes `magma-settings.json` and prints the command it stands for.

```sh
engine/build/magma wizard
engine/build/magma run magma-settings.json
```

`engine/build/magma help` lists every command, and `engine/build/magma help serve` every option of the server.

## The server's API

The server listens only on a loopback address and checks no API key; clients that require one can send any value.

In a chat request, a control tag written inside a message, a tool result or a tool definition (`<|im_start|>`, `<tool_call>` and the like) is read as plain text: only the chat template opens turns and calls. `/tokenize` still reads tags as its `parse_special` field says.

| Method and path | What it answers |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat completions, as one JSON reply or as server-sent events with `"stream": true` |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages, the API Claude Code speaks |
| `GET /v1/models` | the model being served |
| `GET /health` | `{"status":"ok"}` once the model is loaded |
| `POST /tokenize`, `POST /detokenize` | text to token ids and back |

Qwen4 thinks before it answers. In OpenAI replies the thinking arrives in `reasoning_content` beside `content`, and in Anthropic replies as a `thinking` block. A request turns it off with `"chat_template_kwargs": {"enable_thinking": false}`; the server caps it at 8,192 tokens a reply (`--reasoning-budget`).

A chat completion as one JSON reply:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hello in Italian, one word."}],
       "max_tokens": 200}'
```

The same request streamed, with thinking turned off:

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Count from 1 to 5."}],
       "max_tokens": 60, "stream": true,
       "chat_template_kwargs": {"enable_thinking": false}}'
```

An Anthropic message:

```sh
curl -s http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' -H 'x-api-key: local' -H 'anthropic-version: 2023-06-01' \
  -d '{"model": "magma", "max_tokens": 200,
       "messages": [{"role": "user", "content": "Say hello in Italian, one word."}]}'
```

Clients built on the OpenAI API take `http://127.0.0.1:8080/v1` as their base URL. Open WebUI in Docker Desktop reaches the Mac as `host.docker.internal`: start the server with `--docker` and give Open WebUI `http://host.docker.internal:8080/v1`.

## Server options

| Option | Effect |
| --- | --- |
| `--host <127.x.x.x>`, `--port <port>` | the loopback address and port, by default 127.0.0.1 and 8080 |
| `-c`, `--ctx <positions>` | the context every conversation shares, by default 32,768 |
| `--memory <GiB>` | the most the engine holds; without a budget option it takes what macOS counts as free at the start less a margin, and the expert cache then follows the free memory |
| `--keep-free <GiB>`, `--cache <GB>` | the memory to leave to the Mac, or the expert cache's own size |
| `--state-dir <dir>` | keeps conversations' prompt states on disk, so a conversation that comes back after another, or after a restart, skips its prompt; the states hold the conversations' tokens, so keep the folder private |
| `--keep-warm <s>` | how long the weights and the expert cache stay locked in memory with no chat request, by default 900 seconds |
| `--temp`, `--top-p`, `--top-k`, `--min-p` | sampling when a request gives none: 1, 0.95, 20 and 0 by default |
| `--dflash <gguf>`, `--no-draft` | another drafter file, or none |
| `--mtp` | drafts one token a step with the model's own MTP layer; it needs the KV cache at f16 |

## Claude Code

Claude Code needs a context of at least 65,536 tokens, since its tools and system prompt alone take about 19,500. Start the server from a terminal of its own, since a sandboxed shell can hide the Metal device from it:

```sh
engine/build/magma serve ~/.lmstudio/models/bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-IQ2_S.gguf \
  -c 65536 --state-dir engine/states
```

Then point Claude Code at it:

```sh
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536 ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local \
  ANTHROPIC_MODEL=magma ANTHROPIC_DEFAULT_HAIKU_MODEL=magma claude
```

With `--state-dir`, a conversation Claude Code resumes skips the prompt it already read.

## Performance

Measured on 21 December 2026 on the MacBook Pro M1 Pro with 16 GB, macOS 27.2, on AC power, idle, at a nominal thermal state, against Splash ([github.com/paperniuk/splash](https://github.com/paperniuk/splash)) at commit 4e1b206, both with Qwen4-35B-A3B at IQ2_S, a DFlash 2 drafter and memory budgets of 10.4 to 10.5 GB. Each run read a code prompt of 7,936 tokens (8K) or 130,816 tokens (128K) and decoded 256 tokens greedily. The figures are the two runs of each cell; Splash's memory comes from one more run at each depth.

| | magma, 8K | Splash, 8K | magma, 128K | Splash, 128K |
| --- | --- | --- | --- | --- |
| Prompt read, tokens a second | 507.8 to 509.8 | 479.0 to 479.5 | 489.8 to 490.2 | 449.9 |
| Decode of Splash's text, ms a token | 14.8 to 14.9 | 16.44 to 16.45 | 16.3 to 16.7 | 23.47 to 23.58 |
| Rise in wired memory, GB | 10.26 to 10.27 | 10.83 | 10.33 to 10.41 | 11.28 |

With a drafter, a token's time depends on how many of the drafted tokens the model accepts, so it changes with the text. Both engines decode greedily but write slightly different texts, so magma was also made to decode Splash's text to compare the two on the same tokens. On its own text magma took 18.4 to 18.5 ms a token at 8K and 15.5 to 15.6 ms at 128K.

These figures hold for one Mac, one model, code prompts and greedy decoding. The Mac's GPU wired limit was raised to 13,312 MiB with `sysctl`. magma ran the realigned model file, and beside it the read-ahead's fitted matrices, `Qwen4-35B-A3B-IQ2_S.gguf.ahead`, which guess the next layer's experts before its router runs. The tools that fit those matrices are not in this repository; without the file the engine guesses with the next layer's router. Other prompt kinds, other Macs and macOS's default wired limit have not been measured.

## License

magma is released under the MIT License (`LICENSE`), copyright Volcanic Minds, written by Davide Morra. Code that follows llama.cpp and ggml (MIT) and Splash (Apache-2.0) is credited in `THIRD_PARTY_NOTICES.md` and in the files it is in. The models and the drafter are not part of this repository and keep their own licences: Apache-2.0 for Qwen4-35B-A3B and its DFlash 2 drafter, MIT for Ornith-1.5-35B-A3B.
