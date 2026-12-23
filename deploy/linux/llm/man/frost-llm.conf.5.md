---
title: FROST-LLM.CONF
section: 5
header: Frost manual
footer: frost deploy/linux/llm
date: December 2026
---

# NAME

frost-llm.conf - settings for the local AI model: model, reserved memory, context, cores, GPU

# SYNOPSIS

*/etc/frost-llm/frost-llm.conf*

# DESCRIPTION

One **KEY=value** per line. Lines starting with **#** are comments. After changing anything,
run **sudo frost-llm apply**. It checks the values, regenerates the systemd drop-ins and
restarts the model. If the model is paused, the new settings take effect at **frost-mode ai**.

# SETTINGS

**FROST_LLM_MODEL**=*name* (default **qwen3.5:2b**)
:   The model loaded at boot and restored after a pause. It must be downloaded first, with
    **sudo frost-llm pull** *name*. OpenUltron asks for the model in its
    **OMNIROUTE_LOCAL_FALLBACK**, which should match.

**FROST_LLM_EXTRA_MODELS**="*name* ..." (default empty)
:   More models kept loaded next to **FROST_LLM_MODEL**, for example the coding model
    OpenUltron's coding agent asks for (**ULTRON_CODE_MODEL**). Ollama is allowed one loaded
    model per entry. **sudo frost-llm add** *name* downloads one and adds it here. Every
    model counts against **FROST_LLM_MEM_MAX**: qwen2.5-coder:7b takes about 5.5 GiB at
    context 16384, qwen3.5:2b about 3 GiB.

**FROST_LLM_ONDEMAND_MODELS**="*name* ..." (default empty)
:   Models loaded only when a request asks for one, and unloaded after
    **FROST_LLM_ONDEMAND_KEEP_ALIVE** idle. The gateway forces that keep_alive on every
    request for them (native and **/v1**), so no client can pin one in memory. Each still
    needs room under **FROST_LLM_MEM_MAX** while loaded.

**FROST_LLM_ONDEMAND_KEEP_ALIVE**=*duration* (default **30m**)
:   Idle time before an on-demand model unloads, such as **30m**, **1h** or **600s**.

**FROST_LLM_KV_CACHE**=**q8_0** | **f16** | **q4_0** (default **q8_0**)
:   Precision of the context (KV) cache. **q8_0** halves it next to **f16** with negligible
    quality loss; **q4_0** halves it again at some cost.

**FROST_LLM_MEM_MIN**=*size* (default **4G**)
:   Memory reserved for the model: cgroup v2 **memory.min**, on both *frostllm.slice* and
    *frost-llm.service*. The kernel does not reclaim this memory from the model, whatever
    else runs. It is also the minimum **frost-mode ai** requires to be free. *size* is a
    number with **K**, **M**, **G** or **T**.

**FROST_LLM_MEM_MAX**=*size* (default **6G**)
:   Hard cap: **memory.max**. The model can never use more. If it tries, only the model is
    killed and restarted. Swap is always off for the model. Must be at least
    **FROST_LLM_MEM_MIN**.

**FROST_LLM_CTX**=*tokens* (default **16384**)
:   The context window. The gateway forces it on every native request, and **pull** bakes
    it into the model for **/v1** requests, so the model never reloads with another size.
    16384 matches OpenUltron's default (**ULTRON_NUM_CTX**). A larger value needs more
    memory; raise **FROST_LLM_MEM_MAX** with it.

**FROST_LLM_CACHE_RAM_MB**=*MiB* (default **256**)
:   llama.cpp's in-memory prompt cache, per model (**LLAMA_ARG_CACHE_RAM**). llama.cpp's own
    default is 8192 MiB, more than the cap: it grew qwen3.5:2b from 3.8 GB until it was
    killed at a 6 GiB cap in the middle of a reply. **0** disables the cache.

**FROST_LLM_CTX_CHECKPOINTS**=*n* (default **8**)
:   Context checkpoints per slot for hybrid models such as qwen3.5
    (**LLAMA_ARG_CTX_CHECKPOINTS**, llama.cpp default 32). Fewer use less memory; more let
    a long conversation resume with less re-processing.

**FROST_LLM_CPUS**=**auto** | *list* | (empty) (default **auto**)
:   The cores the model runs on. **auto** picks the performance cores (the highest
    *cpu_capacity* in sysfs). A *list* such as **6-9** or **6,7,8,9** picks those cores.
    Empty means any core. The model gets a high CPU weight, but other programs can still
    use those cores.

**FROST_LLM_THREADS**=**auto** | *n* (default **auto**)
:   Threads for generation. **auto** is one per selected core.

**FROST_LLM_GPU**=**cpu** | **vulkan** (default **cpu**)
:   **cpu** runs llama.cpp's NEON kernels on the CPU. **vulkan** lets the service open the
    GPU render node and enables Ollama's Vulkan backend. This is experimental: it works only
    if the installed Ollama release ships the Vulkan backend for arm64 (**apply** warns if
    not), and a GPU fault on the Asahi driver can hang the GPU until a reboot. Also set by
    **frost-llm gpu on**|**off**.

**FROST_LLM_TAILNET_PORT**=*port* (default **11434**)
:   The port on your tailnet name where *setup.sh* publishes the gateway with
    **tailscale serve**. If you change it, publish again:
    **tailscale serve --bg --http=**_port_ **http://127.0.0.1:11435**.

# SIZING

qwen3.5:2b is about 3.1 GB of weights, including its vision projector, plus the context
cache. At 16384 tokens it fits in the 4G reservation with the 6G cap as headroom.

The reservation comes out of what other programs can use. On a 16 GB machine, a 30-qubit
simulation (8 GiB of state vector plus working room, about 9 GiB) doesn't fit next to it:
use **frost-mode quantum** first, or stay at 29 qubits or fewer.

# EXAMPLE

    FROST_LLM_MODEL=qwen3.5:2b
    FROST_LLM_MEM_MIN=4G
    FROST_LLM_MEM_MAX=6G
    FROST_LLM_CTX=16384
    FROST_LLM_CPUS=auto
    FROST_LLM_THREADS=auto
    FROST_LLM_GPU=cpu
    FROST_LLM_TAILNET_PORT=11434

# FILES

*/etc/frost-llm/frost-llm.conf*
:   This file. Installed once by *setup.sh*; later setups keep your edits.

*/etc/frost-llm/runtime.env*
:   The resolved model, context size and thread count, written by **apply**.

# SEE ALSO

**frost-llm**(1), **frost-mode**(1), **systemd.resource-control**(5).
