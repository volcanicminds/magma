# magma

An inference engine for Apple silicon Macs, written in C, Objective-C and Metal with no dependencies beyond the system's frameworks. It runs mixture-of-experts language models larger than the Mac's memory: the dense weights stay on the GPU and the routed experts are read from the SSD into a cache that follows the memory macOS leaves free. It serves an OpenAI-compatible and an Anthropic-compatible API, so chat clients, the OpenAI SDKs and Claude Code can use it as a local model.

You need a Mac with Apple silicon (tested: M1 Pro, 16 GB), macOS 15 or later (tested: 27.2), the Xcode Command Line Tools (`xcode-select --install`) and about 25 GB of free SSD space.

## Performance

Against [Splash](https://github.com/paperniuk/splash) at commit 4e1b206, on 21 December 2026: M1 Pro 16 GB, Qwen4-35B-A3B at IQ2_S with a DFlash 2 drafter, memory budgets of 10.4 to 10.5 GB, code prompts of 7,936 (8K) and 130,816 (128K) tokens, 256 tokens decoded greedily.

| | magma, 8K | Splash, 8K | magma, 128K | Splash, 128K |
| --- | --- | --- | --- | --- |
| Prompt read, tokens a second | 509 | 479 | 490 | 450 |
| Decode of Splash's text, ms a token | 14.9 | 16.4 | 16.5 | 23.5 |
| Decode of Splash's text, tokens a second | 67 | 61 | 61 | 43 |
| Rise in wired memory, GB | 10.27 | 10.83 | 10.37 | 11.28 |

Each figure is the middle of the range over repeated runs, which differ by less than 3%.

Both engines write slightly different texts, so magma was made to decode Splash's; on its own text it took 18.5 ms a token (54 tokens a second) at 8K and 15.5 ms (64) at 128K. These runs used a GPU wired limit raised to 13,312 MiB, the realigned model and fitted read-ahead matrices (`.gguf.ahead`) whose fitting tools are not in this repository. Other prompts, Macs and macOS's default limit have not been measured.

## Quick start

Run the commands in order. Those marked optional can be skipped.

```sh
# Build (required)
git clone https://github.com/volcanicminds/magma.git
cd magma
make -C engine

# Download the model, 24.5 GB (required)
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-IQ2_S.gguf \
  https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-IQ2_S.gguf

# Realign the model file: less CPU work while decoding, needs 25 GB more while it runs (optional)
make -C engine build/realign_gguf
M=models/Qwen4-35B-A3B-IQ2_S.gguf
engine/build/realign_gguf copy "$M" "$M.4k"
engine/build/realign_gguf check "$M" "$M.4k" && mv "$M.4k" "$M"

# Add the drafter: faster decode, needs Python 3 and 1.2 GB (optional)
D=models/Qwen4-35B-A3B-DFlash2
U=https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/main
mkdir -p $D
curl -L -o $D/config.json $U/config.json
curl -L -o $D/model.safetensors $U/model.safetensors
python3 -m pip install numpy
python3 -I engine/tools/dflash_convert.py $D $D/dflash2-q4_k.gguf q4_k
ln -s Qwen4-35B-A3B-DFlash2/dflash2-q4_k.gguf models/Qwen4-35B-A3B-IQ2_S.gguf.dflash

# Check the engine on this Mac (optional)
engine/build/magma selftest

# Measure this Mac, about 40 seconds (required, once)
engine/build/magma profile models/Qwen4-35B-A3B-IQ2_S.gguf

# Size the expert cache for this model, about 3 minutes; removes a warning of serve (optional)
M=models/Qwen4-35B-A3B-IQ2_S.gguf
head -c 12000 engine/src/main.c > models/sample.txt
engine/build/magma tokenize $M models/sample.txt models/sample.ids
{ printf 'magma-stream 1\nturn 0 -1 %d\n' $(wc -w < models/sample.ids); cat models/sample.ids; } > models/sample.stream
engine/build/magma replay $M models/sample.stream models/sample.trace
engine/build/magma recommend $M models/sample.trace models/sample.ids

# Start the server on http://127.0.0.1:8080, change --port if you like (required)
engine/build/magma serve models/Qwen4-35B-A3B-IQ2_S.gguf --port 8080
```

Then, from another terminal:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hello in Italian, one word."}], "max_tokens": 200}'
```

## Good to know

- **Models.** magma runs Qwen4-35B-A3B at IQ2_S (above) and Ornith-1.5-35B-A3B at IQ2_S (11.5 GB), both as bartowski's GGUF. `models/` is ignored by git, but deleting the clone or running `git clean -fdx` deletes the downloads.
- **Settings.** `engine/build/magma wizard` asks for model, memory, context and port, then `engine/build/magma run magma-settings.json` starts the server with them. The wizard looks in `~/.magma/models`, `models/`, `~/.lmstudio/models` and `~/.ollama/models`, or in `MAGMA_MODEL_DIRS`.
- **Moving the folder.** The binary finds its kernels from its own place, so the clone can be moved. To install it elsewhere, copy `engine/build/magma` to `<folder>/bin` and `engine/kernels` to `<folder>/share/magma/kernels`; the hardware profile is then `~/.magma/profile.txt` (`MAGMA_HOME` names another folder).
- **Wired memory limit.** If you change `iogpu.wired_limit_mb`, which resets at reboot, set it back or run `profile` again.

## API

The server listens only on a loopback address and checks no API key. Control tags written inside messages, tool results or tool definitions are read as plain text.

| Method and path | What it does |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat completions, with `"stream": true` for server-sent events |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages |
| `GET /v1/models`, `GET /health` | the model being served, readiness |
| `POST /tokenize`, `POST /detokenize` | text to token ids and back |

Qwen4 thinks before it answers; `"chat_template_kwargs": {"enable_thinking": false}` turns that off. OpenAI clients take `http://127.0.0.1:8080/v1` as base URL. For Open WebUI in Docker Desktop, start the server with `--docker` and use `http://host.docker.internal:8080/v1`.

## Main server options

`engine/build/magma help serve` lists them all.

| Option | Effect |
| --- | --- |
| `--port <port>` | the port, by default 8080 |
| `-c <positions>` | the context, by default 32,768 |
| `--memory <GiB>` | the most the engine holds; by default it follows the free memory |
| `--state-dir <dir>` | keeps prompt states on disk, so a resumed conversation skips its prompt; keep the folder private |
| `--no-draft` | turns the drafter off |

## Claude Code

Claude Code needs a context of at least 65,536 tokens. Start the server in a terminal of its own, then Claude Code in another:

```sh
engine/build/magma serve models/Qwen4-35B-A3B-IQ2_S.gguf --port 8080 -c 65536 --state-dir engine/states
```

```sh
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536 ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local \
  ANTHROPIC_MODEL=magma ANTHROPIC_DEFAULT_HAIKU_MODEL=magma claude
```

## License

MIT (`LICENSE`), copyright Volcanic Minds, written by Davide Morra. Code that follows llama.cpp and ggml (MIT) and Splash (Apache-2.0) is credited in `THIRD_PARTY_NOTICES.md` and in the files it is in. The models and the drafter keep their own licences: Apache-2.0 for Qwen4-35B-A3B and its drafter, MIT for Ornith.
