# Local LLM on the Mac mini (Ollama + qwen3.5:2b), sandboxed, behind an API key

Runs the model OpenUltron falls back to (`qwen3.5:2b`) on the Mac mini:

- with memory **reserved** for it and a hard cap,
- inside a locked-down sandbox,
- reachable from your other devices over Tailscale with an **API key**.

OpenUltron on your laptop then uses the mini instead of a local Ollama.

```
laptop (OpenUltron) ──tailnet (WireGuard)──▶ tailscale serve :11434
                                              └▶ frost-llm-gateway 127.0.0.1:11435   API key check
                                                  └▶ frost-llm (Ollama) 127.0.0.1:11434   sandbox, no network
                                                      frostllm.slice: 4 GiB reserved, 6 GiB max, P-cores
```

## Set it up (on the mini, once)

Do the remote-access setup first (`deploy/linux/remote/setup.sh`), so Tailscale is running.
Then:

    deploy/linux/llm/setup.sh

It asks for your password once (pkexec). It downloads Ollama (checked against the release's
SHA-256 list) and the model (≈3 GB), starts the services, creates a key named `openultron`,
asks the model "Say hi in five words" through the gateway, and prints what to put on the
laptop. Expect 5–15 minutes, mostly downloading.

## Use it from another computer

The computer must be on your tailnet (Tailscale app, same account). Copy the key once:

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

One key per device is best: `sudo frost-llm key add phone`, and later `sudo frost-llm key revoke phone`.

## What "memory reserved for the model" means here

The model runs in its own cgroup (`frostllm.slice`), with these settings (`/etc/frost-llm/frost-llm.conf`):

| Setting | Default | Effect |
|---|---|---|
| `FROST_LLM_MEM_MIN` | 4G | **Reserved.** The kernel never reclaims this memory from the model, however much pressure the rest of the system is under. The model's ~3.1 GB of weights and its context cache stay resident. |
| `FROST_LLM_MEM_MAX` | 6G | **Hard cap.** The model can never take more. If it tried, only the model is restarted; the rest of the system is unaffected. |
| swap | off | The model is never pushed into swap (zram), which would make replies crawl. |
| `FROST_LLM_CTX` | 16384 | Context window. Every request is held to this size (OpenUltron's default), so memory use is fixed, the model never reloads, and no client can request a context that wouldn't fit. |
| `FROST_LLM_CPUS` | auto | The performance cores (detected from `cpu_capacity`), one thread each, at high CPU weight. Other programs can still use those cores, but the model gets priority on them. |
| keep-alive | forever | The model is loaded at boot and stays loaded. Clients can't unload it. |

The reservation comes out of what other programs can use. A 30-qubit simulation (8 GiB plus
headroom) won't fit next to it on 16 GB: switch to quantum mode first (next section), or stay
at ≤ 29 qubits.

Change the numbers in `/etc/frost-llm/frost-llm.conf`, then run `sudo frost-llm apply`.
`frost-llm status` shows memory used, reserved and maximum.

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
    It passes inference and read-only endpoints (chat, generate, embeddings, model list, `/v1`)
    and refuses model management (pull, push, create, delete). Five minutes of HTTP 429 follow
    ten bad keys from one client.
- **Exposure.** Nothing listens on the LAN or the internet. `tailscale serve` publishes the
  gateway to your tailnet only, and the traffic is encrypted by WireGuard.

`systemd-analyze security frost-llm.service` scores the model server 1.2 and the gateway 0.9,
on a scale where 0 is fully locked down and 10 is no sandbox.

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

fb-cuda's own `nn` module (fused GEMM, attention, norms) is a separate path for code you write
against fb-cuda. It doesn't run Ollama/GGUF models.

## Quantum mode and AI mode (`frost-mode`)

One command, anywhere on the mini, hands the memory back and forth between the model and
CUDA-Q / fb-cuda quantum runs. No `sudo`, no password: you're the installing user.

    frost-mode                        # which mode, memory free, how many qubits fit right now
    frost-mode quantum                # pause the model: its memory is free for quantum runs
    frost-mode ai                     # bring the model back exactly as it was
    frost-mode run ./my-30-qubit-sim  # quantum mode for one command, then AI mode again
    frost-mode history                # when it switched, and who switched it

The KDE app menu has the same switches: **Frost: Quantum mode**, **Frost: AI mode** and
**Frost: Mode status**. Each shows a notification when it's done.

What `quantum` does:

- Records what's loaded and how: model, context size, threads. It writes this to
  `/var/lib/frost-mode/state` before anything stops.
- Stops the model, so its memory (about 3.5 GiB, and the 4 GiB guarantee) goes back to the
  system. Prints how much was freed.
- Leaves a flag that keeps the model down until you say `ai`, **across reboots too**.
  Nothing else can start it in the meantime: not a restart, not the gateway, not boot.
- Keeps the gateway up. Your laptop gets `503` with `"state": "paused"` and a `Retry-After`
  header, not a dead connection. OpenUltron treats that as "local model unavailable" and uses
  its other routes.

What `ai` does:

- Checks that enough memory is actually free (at least the 4 GiB reservation). If a quantum
  job still holds it, `ai` refuses and says so, and the model doesn't start out of memory.
  Override with `frost-mode ai --force`.
- Starts the model with the saved settings and **loads it before returning**. The first
  request after `ai` is as fast as before the pause. Expect several seconds for qwen3.5:2b.

`frost-mode run CMD` always switches back when CMD ends, also on failure or Ctrl-C, and
returns CMD's exit code. If you were already in quantum mode, it leaves you there.

About "saving context": your conversations live in the client. OpenUltron sends the whole
history with every request, so a pause loses nothing. What the pause can't keep is the model's
in-memory cache of that history (Ollama can't save it). The first reply after `ai` re-reads
the conversation once: about a second for a short chat, but tens of seconds on the CPU for
one near the 16k-token limit. A reply in progress when you switch is cut off, so switch
between replies.

## Managing it

    frost-llm status                  # running?, memory used/reserved/max, loaded model, keys
    frost-llm ask "explain WireGuard" # ask directly on the mini (prints tokens/s)
    sudo frost-llm key add laptop     # new key (printed once); key list / key revoke NAME
    sudo frost-llm pull qwen3.5:4b    # another model (then set FROST_LLM_MODEL and apply)
    sudo frost-llm apply              # after editing /etc/frost-llm/frost-llm.conf
    frost-mode quantum | ai           # free / take back the model's memory (see above)
    frost-llm logs                    # follow logs (requests are logged by key name, never the key)
    sudo frost-llm uninstall [--purge]

Updating these tools (not Ollama, not the model): `setup.sh --update`. It keeps keys, models
and the current mode. Updating Ollama: re-run `setup.sh`. It installs the latest release, or the release named in
`FROST_LLM_OLLAMA_VERSION=vX.Y.Z`, and keeps models and keys.

## Files

| Path | What |
|---|---|
| `/opt/frost-llm/` | Ollama binary and CPU libraries, `gateway.py`, `frost-llm`, `frost-mode` |
| `/var/lib/frost-mode/` | mode state (what to restore), pause flag, history, last switch output |
| `/etc/polkit-1/rules.d/50-frost-mode.rules` | lets you (only) run the two switches without a password |
| `/usr/share/applications/frost-mode-*.desktop` | the three menu entries |
| `/etc/frost-llm/frost-llm.conf` | your settings |
| `/etc/frost-llm/api-keys` | key names and SHA-256 hashes (root only) |
| `/etc/frost-llm/runtime.env` | generated by `apply` |
| `/etc/systemd/system/frost-llm*.service`, `frostllm.slice` (+ `.d/` drop-ins) | services |
| `/etc/systemd/system/frost-mode-{quantum,ai}.service` | the two switches (fixed actions, sandboxed) |
| `/var/lib/private/frost-llm/models` | downloaded models |
| `~/.config/frost-llm/openultron.key` | your copy of the first key (only you can read it) |

## If something is off

- **Setup's smoke test failed.** Run `journalctl -u frost-llm -u frost-llm-gateway -n 80`.
  If Ollama rejects the model name, the release is too old for qwen3.5. Re-run with a newer
  `FROST_LLM_OLLAMA_VERSION`.
- **`401` from the laptop.** Check the key (`sudo frost-llm key list` shows the names), and
  check that the URL is `.../k/<key>` with nothing after the key.
- **`429`.** Too many bad keys from that device. Wait five minutes.
- **Slow first reply after boot.** The model loads in the background at boot
  (`frost-llm-warm.service`). `frost-llm status` shows when it's resident.
- **`503 "state": "paused"` from the laptop.** The mini is in quantum mode. Run
  `frost-mode ai` on it, or `frost-mode` to see since when and who switched it.
- **`frost-mode ai` says memory is short.** A quantum run (or something else) still holds
  it. `frost-mode` shows what's free. Finish that job, or `frost-mode ai --force`.
- **Out of memory in the model's logs.** Raise `FROST_LLM_MEM_MAX`, or lower `FROST_LLM_CTX`,
  then `sudo frost-llm apply`.

Developers: `python3 -m unittest deploy/linux/llm/test_gateway.py` runs the gateway tests
(standard library only). They cover authentication, the endpoint policy, request shaping,
streaming, the client forwarder, and the paused/starting replies.
