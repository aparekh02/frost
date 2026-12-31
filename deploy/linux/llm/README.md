# Local LLM on the Mac mini (Ollama + qwen3.5:2b), sandboxed, behind an API key

Runs the model OpenUltron falls back to (`qwen3.5:2b`) on the Mac mini:

- with memory **reserved** for it and a hard cap,
- inside a locked-down sandbox,
- reachable from your other devices over Tailscale with an **API key**,
- and handed over to quantum (CUDA-Q / fb-cuda) runs and back with one command, `frost-mode`.

OpenUltron on your laptop then uses the mini instead of a local Ollama.

```
laptop (OpenUltron) ──tailnet (WireGuard)──▶ tailscale serve :11434
                                              └▶ frost-llm-gateway 127.0.0.1:11435   API key check
                                                  └▶ frost-llm (Ollama) 127.0.0.1:11434   sandbox, no network
                                                      frostllm.slice: 4 GiB reserved, 6 GiB max, P-cores
```

## Contents

1. [Quick reference](#quick-reference)
2. [Set it up](#set-it-up-on-the-mini-once)
3. [Use it from another computer](#use-it-from-another-computer)
4. [Quantum mode and AI mode (`frost-mode`)](#quantum-mode-and-ai-mode-frost-mode)
5. [Memory reserved for the model](#memory-reserved-for-the-model)
6. [Command reference](#command-reference)
7. [Configuration reference](#configuration-reference)
8. [API reference (the gateway)](#api-reference-the-gateway)
9. [The sandbox](#the-sandbox)
10. [About the CUDA framework](#about-the-cuda-framework)
11. [How it works inside](#how-it-works-inside)
12. [Files](#files)
13. [Updating and uninstalling](#updating-and-uninstalling)
14. [If something is off](#if-something-is-off)
15. [What has been tested](#what-has-been-tested)
16. [For developers](#for-developers)

Each command also has a manual page on the mini: `man frost-mode`, `man frost-llm`,
`man frost-llm.conf`. Sources are in [`man/`](man/).

## Quick reference

On the Mac mini:

| Task | Command |
|---|---|
| Install everything (once) | `deploy/linux/llm/setup.sh` |
| Check it's all working (READY / NOT READY) | `deploy/linux/llm/check.sh` (add `--cycle` to also test `frost-mode`) |
| Update the tools later (keeps model, keys, mode) | `deploy/linux/llm/setup.sh --update` |
| Which mode, free memory, how many qubits fit | `frost-mode` |
| Free the model's memory for quantum runs | `frost-mode quantum` |
| Bring the model back as it was | `frost-mode ai` |
| One quantum run, then back to AI mode | `frost-mode run <command>` |
| Model status, memory, keys | `frost-llm status` |
| Ask the model from the mini | `frost-llm ask "question"` |
| Key for a new device / remove it | `sudo frost-llm key add phone` / `sudo frost-llm key revoke phone` |
| Change memory, context, cores | edit `/etc/frost-llm/frost-llm.conf`, then `sudo frost-llm apply` |
| Logs | `frost-llm logs` |

On your laptop, in OpenUltron's `.env`:

    OLLAMA_HOST=http://frost-mini:11434/k/<your key>
    OMNIROUTE_LOCAL_FALLBACK=qwen3.5:2b

## Set it up (on the mini, once)

Do the remote-access setup first (`deploy/linux/remote/setup.sh`), so Tailscale is running.
Then:

    deploy/linux/llm/setup.sh

It asks for your password once (pkexec), then:

1. Downloads Ollama from its GitHub release and checks it against the release's SHA-256 list.
   It doesn't use Ollama's install script, which would add its own unsandboxed service.
2. Installs the sandboxed services, the memory reservation, the gateway, `frost-llm`,
   `frost-mode`, the menu entries, the manual pages and bash completion.
3. Downloads the model (≈3 GB). The network is opened for the download only.
4. Creates a key named `openultron` and saves it to `~/.config/frost-llm/openultron.key`,
   readable only by you.
5. Asks the model "Say hi in five words" through the gateway, to prove the whole path works.
6. Publishes the gateway to your tailnet with `tailscale serve`, and prints what to put on
   the laptop.

Expect 5–15 minutes, mostly downloading.

## Use it from another computer

The computer must be on your tailnet (Tailscale app, same account).

**Quickest (OpenUltron):** from a clone of this repo on the laptop, run
`sh deploy/linux/llm/macbook-setup.sh ~/OpenUltron` (the path to your OpenUltron checkout).
It copies the key over Tailscale to `~/.frost-llm.key`, sets `OLLAMA_HOST`,
`ULTRON_CODE_MODEL` and `OMNIROUTE_LOCAL_FALLBACK` in OpenUltron's `.env` (with a backup),
and checks the gateway answers. Restart Ultron afterwards. Run it again after a key rotation.

To do it by hand instead, copy the key once:

    scp user@frost-mini:.config/frost-llm/openultron.key ~/.frost-llm.key

**OpenUltron.** OpenUltron finds Ollama through `OLLAMA_HOST`, and it can't send an API-key
header. The key therefore goes in the URL. In OpenUltron's `.env`:

    OLLAMA_HOST=http://frost-mini:11434/k/<your key>
    OMNIROUTE_LOCAL_FALLBACK=qwen3.5:2b

If some part of OpenUltron drops the `/k/<key>` part of that URL (you'd see `401` replies), run
the forwarder on the laptop instead. It's the same `gateway.py`, needs only Python 3, and adds
the key for you:

    python3 gateway.py client --remote http://frost-mini:11434 --key-file ~/.frost-llm.key

Then leave `OLLAMA_HOST` unset (OpenUltron's default is `http://localhost:11434`). Stop any
local Ollama first, since both use port 11434, or pass `--listen 127.0.0.1:11500` and set
`OLLAMA_HOST=http://127.0.0.1:11500`.

**Anything else.** Use the Ollama API, or the OpenAI-compatible API at
`http://frost-mini:11434/v1`, with `Authorization: Bearer <key>` (or `X-API-Key: <key>`):

    curl http://frost-mini:11434/v1/chat/completions -H "Authorization: Bearer $(cat ~/.frost-llm.key)" \
      -H 'Content-Type: application/json' \
      -d '{"model":"qwen3.5:2b","messages":[{"role":"user","content":"Say hi in five words"}]}'

One key per device is best: `sudo frost-llm key add phone`, and later
`sudo frost-llm key revoke phone`. A revoked key stops working at once.

**While the mini is in quantum mode** the gateway answers `503` with `"state": "paused"`
(see [the API reference](#api-reference-the-gateway)). OpenUltron treats that as "local model
unavailable" and uses its other routes.

## Quantum mode and AI mode (`frost-mode`)

One command, anywhere on the mini, hands the memory back and forth between the model and
CUDA-Q / fb-cuda quantum runs. No `sudo` and no password for the installing user.

    frost-mode                        # which mode, memory free, how many qubits fit right now
    frost-mode quantum                # pause the model: its memory is free for quantum runs
    frost-mode ai                     # bring the model back exactly as it was
    frost-mode run ./my-30-qubit-sim  # quantum mode for one command, then AI mode again
    frost-mode history                # when it switched, and who switched it

The KDE app menu has the same switches: **Frost: Quantum mode**, **Frost: AI mode** and
**Frost: Mode status**. Each shows a notification when it's done.

A typical 30-qubit run (build first, so the compile doesn't happen in quantum mode):

    cargo build -p fb-cuda --release --example quantum_ghz
    frost-mode run cargo run -p fb-cuda --release --example quantum_ghz -- 30

Example `frost-mode` output in each mode:

    mode:   AI: the model holds its memory (3.4 GiB in use, service active)
    model:  qwen3.5:2b: frost-mode quantum frees its memory
    free:   7.9 GiB available: up to 29 qubits right now (30 needs about 9 GiB)

    mode:   QUANTUM since 2026-12-15T10:02:41-0800: the AI model is paused, its memory is free
    saved:  qwen3.5:2b (ctx 16384, threads 4): frost-mode ai brings it back
    free:   11.6 GiB available: up to 30 qubits right now (30 needs about 9 GiB)

What `quantum` does:

- **Records** what's loaded and how (model, context size, threads) in
  `/var/lib/frost-mode/state`, before anything stops.
- **Stops the model.** Its memory (about 3.5 GiB, and the 4 GiB guarantee) goes back to the
  system. It prints how much was freed.
- **Stays paused** until you say `ai`, **across reboots too**. Nothing else can start the
  model in the meantime: not a restart, not the gateway, not boot.
- **Keeps the gateway up**, so your laptop gets a clear "paused" answer, not a dead
  connection.

What `ai` does:

- **Checks memory first.** At least the 4 GiB reservation must be free. If a quantum job
  still holds it, `ai` refuses and says so, and the model doesn't start out of memory.
  Override with `frost-mode ai --force` (asks for sudo).
- **Restores the saved settings** and **loads the model before returning**. The first
  request after `ai` is as fast as before the pause. Expect several seconds for qwen3.5:2b.

`frost-mode run CMD` runs CMD as you, not as root. It always switches back when CMD ends,
also on failure, Ctrl-C, SIGTERM or SIGHUP, and exits with CMD's exit status. If you were
already in quantum mode, it leaves you there.

**About saving context.** Your conversations live in the client. OpenUltron sends the whole
history with every request, so a pause loses nothing. What the pause can't keep is the model's
in-memory cache of that history (Ollama can't save it). The first reply after `ai` re-reads
the conversation once: about a second for a short chat, but tens of seconds on the CPU for
one near the 16k-token limit. A reply in progress when you switch is cut off, so switch
between replies.

**The qubit estimate** assumes 8 bytes per amplitude (complex64) plus about 12% working room,
and stops at 30, the engine's limit.

## Memory reserved for the model

The model runs in its own cgroup (`frostllm.slice`), with these settings from
`/etc/frost-llm/frost-llm.conf`:

| Setting | Default | Effect |
|---|---|---|
| `FROST_LLM_MEM_MIN` | 4G | **Reserved.** The kernel never reclaims this memory from the model, however much pressure the rest of the system is under. The model's ~3.1 GB of weights and its context cache stay resident. |
| `FROST_LLM_MEM_MAX` | 6G | **Hard cap.** The model can never take more. If it tried, only the model is restarted; the rest of the system is unaffected. |
| swap | off | The model is never pushed into swap (zram), which would make replies crawl. |
| `FROST_LLM_CTX` | 16384 | Context window. Every request is held to this size (OpenUltron's default), so memory use is fixed, the model never reloads, and no client can request a context that wouldn't fit. |
| `FROST_LLM_CPUS` | auto | The performance cores (detected from `cpu_capacity`), one thread each, at high CPU weight. Other programs can still use those cores, but the model gets priority on them. |
| keep-alive | forever | The model is loaded at boot and stays loaded. Clients can't unload it. |

The reservation comes out of what other programs can use. A 30-qubit simulation (8 GiB plus
headroom) won't fit next to it on 16 GB: use `frost-mode quantum` first, or stay at ≤ 29
qubits.

Change the numbers in `/etc/frost-llm/frost-llm.conf`, then run `sudo frost-llm apply`.
`frost-llm status` shows memory used, reserved and maximum.

## Coding model

OpenUltron's coding agent (`ULTRON_CODE_MODEL`) uses `qwen2.5-coder:7b`. It is an
**on-demand** model: it loads on the first request for it (≈6 s) and unloads after 30 minutes
idle, while `qwen3.5:2b` (the chat brain and fallback) stays resident. The gateway forces
that idle timeout on every request for it, so a client's `keep_alive` can't pin it. Set up on
2026-12-17 with:

    sudo frost-llm set FROST_LLM_MEM_MAX=11G
    sudo frost-llm add --on-demand qwen2.5-coder:7b     # without --on-demand: always loaded

On the laptop, in OpenUltron's `.env`: `ULTRON_CODE_MODEL=qwen2.5-coder:7b`.

Measured on the M4 (CPU, 4 performance cores, both models loaded, through the gateway):

| | qwen2.5-coder:7b (Q4_K_M) | qwen3.5:2b (Q8_0) |
|---|---|---|
| Generation | 13.5–16 tok/s | 34 tok/s |
| Memory | 5.1 GiB while loaded (0 when idle) | 2.85 GiB |
| Load on first request | ≈6 s (19 s for a 200-token reply cold) | at boot |
| Structured output (`format` schema) | valid JSON, 2.3 s | — |
| 3,022-token streamed reply | 225 s, no gap over 0.1 s | — |
| `/v1` tool call (`reasoning_effort: none`) | — | correct, 1.5 s (streamed and not) |

Idle, only the 2B is in memory (~3.2 GiB). While coding both use ~8.4 GiB of the 11 GiB
cap. Context caches are 8-bit (`FROST_LLM_KV_CACHE=q8_0`): 476 MiB instead of 896 MiB for
the coder at 16384 tokens. `sudo frost-llm drop qwen2.5-coder:7b` removes it from both
lists (the download stays). The models run on the CPU: this Linux has no Metal,
and Ollama ships no Vulkan backend for arm64.

## Command reference

### `frost-mode` (`man frost-mode`)

| Command | What it does |
|---|---|
| `frost-mode` / `frost-mode status` | Mode, since when, the model, its memory use, memory available, qubits that fit. |
| `frost-mode quantum` | Record what's loaded, stop the model, keep it down until `ai`. Running it again does nothing. |
| `frost-mode ai [--force]` | Check memory, restart the model with the recorded settings, load it, then return. |
| `frost-mode run CMD [ARGS…]` | `quantum`, run CMD as you, then `ai` (always). Exit status is CMD's. |
| `frost-mode history [N]` | The last N switches (default 20). |
| `frost-mode help` | Summary. |
| `--notify` | Also show a desktop notification (used by the menu entries). |

Exit status: 0 on success or when already in the requested mode, 1 when a switch fails or is
refused. The reason goes to standard error.

### `frost-llm` (`man frost-llm`)

| Command | What it does |
|---|---|
| `frost-llm status` | Mode, services, memory used/reserved/max, cores, loaded model, key names, tailnet URL. |
| `frost-llm ask "question"` | Ask the model directly on the mini (no key), with time to first token and tokens/s. |
| `frost-llm logs` | Follow the logs of the three services. Requests are logged by key name, never the key. |
| `sudo frost-llm apply` | Re-read `frost-llm.conf`, regenerate the drop-ins, restart. |
| `sudo frost-llm pull [model]` | Download a model with the network opened for the download only; bake the context and threads into it. |
| `sudo frost-llm add [--on-demand] MODEL` / `drop MODEL` | Download a second model and keep it loaded next to the main one (`FROST_LLM_EXTRA_MODELS`), or with `--on-demand` load it only when asked for (`FROST_LLM_ONDEMAND_MODELS`) / remove it from both lists and unload it. |
| `sudo frost-llm set KEY=VALUE…` | Change settings in `frost-llm.conf` and apply. |
| `sudo frost-llm key add NAME` | New key, printed once. `FROST_LLM_KEY_OUT=file` writes it to a file instead. |
| `sudo frost-llm key list` / `key revoke NAME` | List key names / delete a key. |
| `sudo frost-llm gpu on` / `off` | Vulkan backend (experimental) / CPU only. |
| `sudo frost-llm pause` / `resume [--force]` | What `frost-mode quantum` / `ai` run. `stop` / `start` are aliases. |
| `sudo frost-llm uninstall [--purge]` | Remove everything; `--purge` also deletes models, keys and settings. |

### `gateway.py` (`python3 gateway.py COMMAND --help`)

| Command | Where | What it does |
|---|---|---|
| `serve` | the mini (`frost-llm-gateway.service`) | The API-key gateway. |
| `client --remote URL --key-file FILE [--listen 127.0.0.1:11434]` | your laptop | Localhost forwarder that adds the key. Refuses requests from web pages. |
| `warm --model NAME [--ctx N] [--threads N]` | the mini (`frost-llm-warm.service`, `resume`) | Load a model and keep it loaded. |
| `newkey NAME` | the mini (`key add`) | Print `NAME sha256` for the keys file; the key itself on stderr. |
| `hash` | anywhere | SHA-256 of a key read from stdin. |

## Configuration reference

`/etc/frost-llm/frost-llm.conf`, one `KEY=value` per line (`man frost-llm.conf`). Run
`sudo frost-llm apply` after changing it. While paused, changes take effect at `frost-mode ai`.

| Key | Default | Meaning |
|---|---|---|
| `FROST_LLM_MODEL` | `qwen3.5:2b` | The model loaded at boot and restored after a pause. Download it first with `sudo frost-llm pull NAME`. Match OpenUltron's `OMNIROUTE_LOCAL_FALLBACK`. |
| `FROST_LLM_EXTRA_MODELS` | empty | More models kept loaded next to `FROST_LLM_MODEL`, space-separated (the coding model: `qwen2.5-coder:7b`). `sudo frost-llm add NAME` downloads and adds one. All of them count against `MEM_MAX`. |
| `FROST_LLM_ONDEMAND_MODELS` | empty | Models loaded only when requested and unloaded after `FROST_LLM_ONDEMAND_KEEP_ALIVE` idle (the gateway forces it). `sudo frost-llm add --on-demand NAME`. |
| `FROST_LLM_ONDEMAND_KEEP_ALIVE` | `30m` | Idle time before an on-demand model unloads. |
| `FROST_LLM_KV_CACHE` | `q8_0` | Context-cache precision: `q8_0` (half of `f16`), `f16`, `q4_0`. |
| `FROST_LLM_MEM_MIN` | `4G` | Reserved memory (cgroup `memory.min`). Also the minimum free memory `frost-mode ai` requires. |
| `FROST_LLM_MEM_MAX` | `6G` | Hard cap (cgroup `memory.max`). Must be ≥ `MEM_MIN`. |
| `FROST_LLM_CTX` | `16384` | Context window in tokens, forced on every request. Raise `MEM_MAX` with it. |
| `FROST_LLM_CACHE_RAM_MB` | `256` | llama.cpp's in-RAM prompt cache per model. Its own default (8 GiB) got the model OOM-killed mid-reply. |
| `FROST_LLM_CTX_CHECKPOINTS` | `8` | Context checkpoints per slot for hybrid models (qwen3.5); llama.cpp's default is 32. |
| `FROST_LLM_CPUS` | `auto` | `auto` = performance cores; a list like `6-9`; empty = any core. |
| `FROST_LLM_THREADS` | `auto` | `auto` = one per selected core, or a number. |
| `FROST_LLM_GPU` | `cpu` | `cpu` or `vulkan` (experimental; see [CUDA](#about-the-cuda-framework)). |
| `FROST_LLM_TAILNET_PORT` | `11434` | Port where `tailscale serve` publishes the gateway. If you change it, publish again: `tailscale serve --bg --http=PORT http://127.0.0.1:11435`. |

## API reference (the gateway)

Base URL from another device: `http://frost-mini:11434` (tailnet only).

**Authentication.** Every request except `GET /healthz` needs a key, in any one of these
forms:

| Form | Example |
|---|---|
| Bearer header | `Authorization: Bearer fk_…` |
| API-key header | `X-API-Key: fk_…` |
| Path prefix (for clients that only take a base URL) | `http://frost-mini:11434/k/fk_…/api/chat` |

The gateway removes the key before passing the request to Ollama. Logs show the key's name,
never the key.

**Allowed endpoints.** Inference and read-only endpoints only. Model management (pull, push,
create, copy, delete) is refused, because models are managed on the mini with `frost-llm`.

| Method | Path |
|---|---|
| GET | `/`, `/api/version`, `/api/tags`, `/api/ps`, `/v1/models`, `/v1/models/{name}` |
| HEAD | `/` |
| POST | `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/show` |
| POST | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses` |
| GET (no key) | `/healthz` → `{"ok": true}` |

**Request shaping.** On the native `/api/chat`, `/api/generate`, `/api/embed` and
`/api/embeddings`, the gateway sets `options.num_ctx` and `options.num_thread` to the
configured values, and `keep_alive` to `-1`. Other options (temperature and so on) pass
unchanged. Every client therefore hits the same resident model: none can make it reload with
another context size, unload it, or ask for a context that wouldn't fit the reservation.
`/v1` requests get the same shape from the defaults `pull` bakes into the model.

**Streaming.** NDJSON and SSE token streams pass through unbuffered.

**Errors.** Every error body is JSON with an `"error"` field.

| Status | When | Extra |
|---|---|---|
| 401 | Missing or wrong key | `WWW-Authenticate: Bearer realm="frost-llm"` |
| 403 | Endpoint not allowed (e.g. `/api/pull`) | |
| 413 | Request body over 64 MiB | |
| 429 | 10 bad keys within 60 s from one client; lasts 5 minutes | `Retry-After: 300` |
| 502 | Ollama failed in another way | |
| 503 | **Paused**: the mini is in quantum mode | `{"state": "paused", "since": "…", "model": "…"}`, `Retry-After: 300` |
| 503 | **Starting**: Ollama is coming up | `{"state": "starting"}`, `Retry-After: 10` |
| 503 | 32 requests already in progress for 30 s | `{"error": "gateway busy"}` |

The paused and starting replies go only to requests with a valid key. Without a key, the
answer is 401 and says nothing about the model's state.

## The sandbox

The services run under systemd's isolation, the same kernel features containers are built from:

- **Model server (Ollama).**
  - **Identity:** a throwaway user that owns only `/var/lib/frost-llm` (the models). The rest
    of the system is read-only, and `/home`, devices, kernel settings and other processes are
    invisible.
  - **Privileges:** no capabilities, no privilege escalation, a system-call filter.
  - **Network:** **no network except localhost.** It can't phone home, and nothing outside the
    machine can reach it. `sudo frost-llm pull` lifts the network lock only for the length of
    a download (via a drop-in in `/run`, so even a crash or reboot comes back locked).
- **Gateway.**
  - **Isolation:** the same sandbox, plus no writable-executable memory.
  - **Limits:** a 256 MB memory limit, and localhost only.
  - **Keys:** it holds only **SHA-256 hashes** of the keys and compares them in constant time.
- **Mode switches** (`frost-mode-quantum.service`, `frost-mode-ai.service`).
  - **Why root:** only to ask systemd to stop or start the model.
  - **Limits:** no capabilities, a read-only system except `/var/lib/frost-mode`, localhost
    network only, a system-call filter.
  - **Password-free use:** a polkit rule lets the installing user **start** these two units
    and nothing else. Other users go through sudo.
- **Exposure.** Nothing listens on the LAN or the internet. `tailscale serve` publishes the
  gateway to your tailnet only, and the traffic is encrypted by WireGuard.

`systemd-analyze security` scores, where 0 is fully locked down and 10 is no sandbox:

| Unit | Score |
|---|---|
| model server | 1.2 |
| gateway | 0.9 |
| the two switches | 1.9 |

## About the CUDA framework

Ollama can't use fb-cuda. Ollama's GPU backends run NVIDIA's own CUDA libraries with
precompiled NVIDIA GPU kernels (PTX/SASS). fb-cuda is a compatibility layer: it translates
CUDA-C *source* to GPU shaders and implements a subset of the API. Loading NVIDIA's
precompiled kernels is outside what it does (see `crates/fb-cuda/README.md`, Option A vs B),
so pointing Ollama at `libfb_cuda.so` would only fail.

What this setup uses instead:

- **CPU (default).** llama.cpp's NEON kernels on the M4's performance cores. A 2B model is
  bandwidth-bound and runs well this way, with no dependence on the experimental GPU driver.
- **GPU (opt-in): `sudo frost-llm gpu on`.** Ollama's **Vulkan** backend, on the same Asahi
  GPU driver fb-cuda runs on. It only lets the service open the GPU's render node.
  - **Caveats:** it works only if the Ollama release ships the Vulkan backend for arm64,
    which `frost-llm` checks (and says if it's missing). A GPU fault on this driver can hang
    the GPU until a reboot.
  - **Turning it off:** `sudo frost-llm gpu off`.

The model and fb-cuda share the machine's memory, not code. `frost-mode` is the bridge
between them: it gives the model's memory to fb-cuda / CUDA-Q runs and takes it back.

fb-cuda's own `nn` module (fused GEMM, attention, norms) is a separate path for code you write
against fb-cuda. It doesn't run Ollama/GGUF models.

## How it works inside

**Services.**

| Unit | Role |
|---|---|
| `frostllm.slice` | The cgroup holding the model: memory reservation and cap. |
| `frost-llm.service` | Ollama on 127.0.0.1:11434, sandboxed, in the slice. |
| `frost-llm-warm.service` | Loads the model with the configured shape at boot and after restarts. |
| `frost-llm-gateway.service` | The API-key gateway on 127.0.0.1:11435. |
| `frost-mode-quantum.service`, `frost-mode-ai.service` | One-shot switches that run `frost-llm pause` / `resume`. |

`frost-llm apply` turns `frost-llm.conf` into drop-ins: `frostllm.slice.d/10-resources.conf`
and `frost-llm.service.d/10-resources.conf` (memory, cores, context), plus `20-gpu.conf` for
Vulkan.

**Pausing.** `frost-llm.service` and `frost-llm-warm.service` carry
`ConditionPathExists=!/var/lib/frost-mode/llm.paused`.

- **Pause:** writes the state file, creates the flag, and stops the model. While the flag
  exists, systemd skips any start of the model, whether at boot, from a restart, or pulled
  in by the gateway.
- **Resume:** checks memory, removes the flag, starts the model, and runs `gateway.py warm`
  with the saved model, context size and thread count. It returns once the model is loaded.

**Who can switch.**

- **Password-free (the installing user):** `frost-mode` runs
  `systemctl start frost-mode-quantum.service` (or `-ai`). The polkit rule
  `/etc/polkit-1/rules.d/50-frost-mode.rules` allows exactly that verb on exactly those units
  for the users in `/etc/frost-llm/mode-users`.
- **Output:** the switch unit writes its output to `/var/lib/frost-mode/last`, which
  `frost-mode` prints.
- **Everyone else:** `frost-mode` uses `sudo` in a terminal, or `pkexec` from the menu.
  `--force` always uses sudo.

**State file** (`/var/lib/frost-mode/state`, world-readable so the gateway can explain a
pause):

    MODE=quantum                     # or ai
    SINCE=2026-12-15T10:02:41-0800
    BY=user                          # sudo user, or "frost-mode" for password-free switches
    MODELS=qwen3.5:2b                # what resume loads
    CTX=16384
    THREADS=4
    NOTE=paused; freed 3.40 GiB

`/var/lib/frost-mode/history` gets one line per switch.

## Files

| Path | What |
|---|---|
| `/opt/frost-llm/` | Ollama binary and CPU libraries, `gateway.py`, `frost-llm`, `frost-mode` |
| `/usr/local/bin/frost-llm`, `/usr/local/bin/frost-mode` | the commands (links; also in `/usr/sbin` if sudo's path needs it) |
| `/etc/frost-llm/frost-llm.conf` | your settings |
| `/etc/frost-llm/api-keys` | key names and SHA-256 hashes (root only) |
| `/etc/frost-llm/runtime.env` | generated by `apply` |
| `/etc/frost-llm/mode-users` | users who may switch modes without a password |
| `/etc/systemd/system/frost-llm*.service`, `frostllm.slice` (+ `.d/` drop-ins) | services |
| `/etc/systemd/system/frost-mode-{quantum,ai}.service` | the two switches (fixed actions, sandboxed) |
| `/etc/polkit-1/rules.d/50-frost-mode.rules` | lets those users start the two switches, nothing else |
| `/var/lib/private/frost-llm/models` | downloaded models |
| `/var/lib/frost-mode/` | mode state (what to restore), pause flag, history, last switch output |
| `/usr/share/applications/frost-mode-*.desktop` | the three menu entries |
| `/usr/share/man/man1/frost-{mode,llm}.1`, `man5/frost-llm.conf.5` | manual pages |
| `/usr/share/bash-completion/completions/frost-mode` | tab completion |
| `~/.config/frost-llm/openultron.key` | your copy of the first key (only you can read it) |

In this repository:

| Path | What |
|---|---|
| `setup.sh` | user-facing installer (`--update` for tools only) |
| `check.sh` | post-install checks with a READY / NOT READY verdict |
| `root.sh` | the root half, run by `setup.sh` through pkexec |
| `frost-llm`, `frost-mode` | the commands (POSIX sh) |
| `gateway.py`, `test_gateway.py` | the gateway and its tests |
| `systemd/` | units and the default `frost-llm.conf` |
| `desktop/` | menu entries, polkit rule template, bash completion |
| `man/` | manual pages: Markdown sources, generated pages, `build.sh` |

## Updating and uninstalling

- **Tools only** (commands, services, menu entries, manual pages):
  `deploy/linux/llm/setup.sh --update`. It downloads nothing, creates no key, and keeps your
  settings, models, keys and the current mode.
- **Ollama:** re-run `deploy/linux/llm/setup.sh`. It installs the latest release, or the one
  named in `FROST_LLM_OLLAMA_VERSION=vX.Y.Z`, and keeps models and keys.
- **A second model kept loaded** (e.g. a coding model): `sudo frost-llm set FROST_LLM_MEM_MAX=11G`,
  then `sudo frost-llm add qwen2.5-coder:7b`. See [Coding model](#coding-model).
- **Replace the model:** `sudo frost-llm pull qwen3.5:4b`, then set `FROST_LLM_MODEL` (and
  probably the memory sizes) in `frost-llm.conf`, and run `sudo frost-llm apply`. Set the
  same name in OpenUltron's `OMNIROUTE_LOCAL_FALLBACK`.
- **Uninstall:** `sudo frost-llm uninstall` keeps models, keys and settings, and
  `--purge` deletes them too. Then, on the desktop account,
  `tailscale serve --http=11434 off`.

## If something is off

- **Setup's smoke test failed.** Run `journalctl -u frost-llm -u frost-llm-gateway -n 80`.
  If Ollama rejects the model name, the release is too old for qwen3.5. Re-run with a newer
  `FROST_LLM_OLLAMA_VERSION`.
- **`401` from the laptop.** Check the key (`sudo frost-llm key list` shows the names), and
  check that the URL is `.../k/<key>` with nothing after the key.
- **`429`.** Too many bad keys from that device. Wait five minutes.
- **`503 "state": "paused"` from the laptop.** The mini is in quantum mode. Run
  `frost-mode ai` on it, or `frost-mode` to see since when and who switched it.
- **`503 "state": "starting"`.** The model is loading (after boot or `frost-mode ai`). Retry
  in a few seconds.
- **`frost-mode ai` says memory is short.** A quantum run (or something else) still holds
  it. `frost-mode` shows what's free. Finish that job, or `frost-mode ai --force`.
- **`frost-mode` asks for a password.** You aren't in `/etc/frost-llm/mode-users`, or the
  polkit rule is missing. Run `setup.sh --update` as the desktop user.
- **The model is down and `frost-llm status` doesn't say paused.** Check
  `journalctl -u frost-llm -n 50`. `frost-mode ai` restarts it.
- **Slow first reply after boot.** The model loads in the background at boot
  (`frost-llm-warm.service`). `frost-llm status` shows when it's resident.
- **Out of memory in the model's logs** (or a client sees `{"error": "model server stopped
  mid-response"}` at the end of a stream). Raise `FROST_LLM_MEM_MAX`, lower `FROST_LLM_CTX`
  or `FROST_LLM_CACHE_RAM_MB`, then `sudo frost-llm apply`. The gateway ends a stream whose
  model server died with that error record instead of cutting the connection.

## What has been tested

This was written in a cloud container that can't download Ollama or its models, so the first
real run is on the mini.

**Tested here:**

- **Gateway:** 22 automated tests against a fake Ollama:
  - authentication, the throttle, and the endpoint policy;
  - request shaping, body limits, chunked uploads and streaming latency;
  - the laptop forwarder;
  - the paused and starting replies;
  - keys never reach the log, and a model server dying mid-stream ends the stream with an
    error record (NDJSON and SSE);
  - only resident models are pinned; others get the on-demand idle timeout (native and `/v1`).
- **`frost-llm` and `frost-mode`:** run against a stub systemd and a fake Ollama:
  - `apply` output, keys, and GPU drop-ins;
  - pause/resume, the reboot-proof flag, and refusal when memory is short;
  - `--force`, and `run` with failures and Ctrl-C.
- **Units:** `systemd-analyze verify` and `security` on every unit, plus the polkit rule's
  decisions.

**Check on the mini after setup:** `deploy/linux/llm/check.sh --cycle` runs all of the
following and ends with READY or NOT READY. It never prints a key, so its output is safe to
share. By hand:

1. `frost-llm status`: the model is loaded and its memory sits between the reservation and
   the cap.
2. `frost-llm ask "hello"`: an answer and a sensible tokens/s.
3. `frost-mode quantum`, then `frost-mode`: the model is stopped and the memory is free.
4. Reboot: still in quantum mode.
5. `frost-mode ai`: back, loaded, answering.
6. From the laptop: a `503` while paused, then normal answers.

The 4G/6G sizes come from the published model size (3.1 GB). Adjust them to what
`frost-llm status` shows.

## For developers

    python3 deploy/linux/llm/test_gateway.py      # gateway tests (standard library only)
    sh deploy/linux/llm/man/build.sh              # regenerate the manual pages (needs pandoc)

Edit the `.md` sources in `man/`, not the generated pages. The scripts are POSIX `sh`: check
them with `sh -n`.

## Virtual RAM (`frost-vram`)

Compressed RAM first, then a swap file on the SSD, so a model whose working set is a little
bigger than physical memory runs (slower) instead of being OOM-killed, and the rest of the
system keeps room while the model holds its reservation. `root.sh` turns it on.

```bash
frost-vram status               # tiers, sizes, use, boot setting
sudo frost-vram on | off        # enable now and at boot (frost-vram.service) / disable
sudo frost-vram resize 16G      # SSD swap-file size (written to frost-llm.conf)
sudo frost-vram purge           # disable and delete the swap file
```

| Setting (frost-llm.conf) | Default | Meaning |
|---|---|---|
| `FROST_VRAM_ZRAM` | `50%` | zram size (share of RAM or a size), priority 100: used first |
| `FROST_VRAM_SWAP` | `8G` | swap file `/var/lib/frost-vram/swapfile`, priority 10: used after zram |
| `FROST_VRAM_SWAPPINESS` | `100` | `vm.swappiness` (high suits zram) |
| `FROST_LLM_SWAP_MAX` | `0` | swap the model itself may use; `0` keeps it in real RAM |

Model weights are memory-mapped, so they page from disk without swap either way. Swap holds
the context cache and other programs. In a VM the swap file sits on the VM's disk image, so
it's RAM backed by the host's SSD.

## Ubuntu (e.g. an Ubuntu VM)

`root.sh` also runs on Ubuntu/Debian: it installs its few packages with `apt`, creates the
polkit/desktop directories a server image lacks, and loads the `zram` module (installing
`linux-modules-extra` if needed). For Frost's capsules, `deploy/linux/install.sh` adds an
AppArmor profile that allows `frostd` (only) to create the unprivileged user namespaces Ubuntu
23.10+ restricts. Unattended presets come from the environment:

```bash
sudo env FROST_LLM_MODEL=qwen2.5-coder-14b-abliterated \
         FROST_LLM_MODEL_FROM=huihui_ai/qwen2.5-coder-abliterate:14b \
         FROST_LLM_MEM_MIN=8G FROST_LLM_MEM_MAX=10G FROST_LLM_CTX=8192 FROST_LLM_SWAP_MAX=4G \
         FROST_VRAM_ZRAM=25% FROST_VRAM_SWAP=6G \
         sh deploy/linux/llm/root.sh "$USER"
```

`FROST_LLM_MODEL_FROM` downloads a model published under another name and keeps it under
`FROST_LLM_MODEL`'s name (same blobs, no extra disk). Without Tailscale, the gateway stays on
loopback; reach it from the host through SSH (`ssh -L 11436:127.0.0.1:11435 <vm>`).
