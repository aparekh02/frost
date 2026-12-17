---
title: FROST-LLM
section: 1
header: Frost manual
footer: frost deploy/linux/llm
date: December 2026
---

# NAME

frost-llm - manage the sandboxed local AI model (Ollama) and its API keys

# SYNOPSIS

**frost-llm** [**status**]

**frost-llm ask** *question*

**frost-llm logs**

**sudo frost-llm apply**

**sudo frost-llm pull** [*model*]

**sudo frost-llm key add** *name* | **key list** | **key revoke** *name*

**sudo frost-llm gpu on** | **off**

**sudo frost-llm pause** | **resume** [**--force**]

**sudo frost-llm uninstall** [**--purge**]

# DESCRIPTION

**frost-llm** manages the local AI model on the Mac mini. It runs as three systemd services:

*frost-llm.service*
:   Ollama, on 127.0.0.1:11434 only. It runs in the *frostllm.slice* cgroup, with memory
    reserved (**MemoryMin**) and capped (**MemoryMax**), pinned to the performance cores, and
    sandboxed: a throwaway user, read-only system, no devices, no network except localhost.

*frost-llm-warm.service*
:   Loads the model at boot and after restarts, with the configured context size and thread
    count, and keeps it loaded.

*frost-llm-gateway.service*
:   The API-key gateway on 127.0.0.1:11435. **tailscale serve** publishes it to your
    tailnet, by default as http://frost-mini:11434. It is the only way in from other devices.

Settings live in */etc/frost-llm/frost-llm.conf*; see **frost-llm.conf**(5).
To hand the model's memory to quantum runs and back, use **frost-mode**(1), which calls
**pause** and **resume** for you, without a password.

# COMMANDS

**status** (or no command)
:   The mode (AI or paused), whether the services are active, memory used, reserved and
    maximum, the cores used, the loaded model, the key names, and the tailnet URL.

**ask** *question*
:   Asks the model directly on this machine, without a key, and streams the answer. Prints
    the time to the first token and the generation speed on standard error. Refused while
    paused.

**logs**
:   Follows the journal of all three services. Requests are logged with the key's name,
    never the key.

**apply**
:   Reads *frost-llm.conf*, checks the values, and writes the systemd drop-ins: the
    memory reservation and cap for the slice and the service, the cores, the context size,
    and GPU access when **FROST_LLM_GPU=vulkan**. Then restarts the services. While paused,
    the new settings take effect at the next **resume**.

**pull** [*model*]
:   Downloads *model* (default: **FROST_LLM_MODEL**). The model server has no network, so
    this lifts the network lock for the download only, through a drop-in in */run* that a
    crash or reboot also removes. It then bakes the context size and thread count into the
    model's defaults, so OpenAI-style */v1* requests load it with the same shape. Refused
    while paused.

**add** [**--on-demand**] *model*
:   Downloads *model* like **pull** (unless it is already there), adds it to
    **FROST_LLM_EXTRA_MODELS** so it stays loaded next to **FROST_LLM_MODEL**, applies and
    loads it. With **--on-demand** it goes to **FROST_LLM_ONDEMAND_MODELS** instead: loaded on
    its first request, unloaded after **FROST_LLM_ONDEMAND_KEEP_ALIVE** idle. Raise **FROST_LLM_MEM_MAX** to
    hold every model first (for example **set FROST_LLM_MEM_MAX=11G**).

**drop** *model*
:   Removes *model* from both model lists, unloads it, and applies. The download is kept.

**set** *KEY*=*value*...
:   Changes **FROST_LLM_** settings in *frost-llm.conf*, then applies.

**key add** *name*
:   Creates an API key for a device and prints it once. Only its SHA-256 hash is stored.
    Names may use letters, digits and **_ . @ -**. With **FROST_LLM_KEY_OUT**=*file* set, the
    key is written to *file* (mode 0600) instead of printed.

**key list**
:   Lists the key names.

**key revoke** *name*
:   Deletes the key. Devices using it get **401** at once.

**gpu on** | **off**
:   Sets **FROST_LLM_GPU** to **vulkan** or **cpu** and applies. The Vulkan backend is
    experimental on this machine; see **frost-llm.conf**(5).

**pause** (alias **stop**)
:   Records the loaded model, context size and thread count in */var/lib/frost-mode/state*,
    creates */var/lib/frost-mode/llm.paused*, and stops the model. The flag keeps the model
    down across reboots and restarts. The gateway keeps running and answers **503** with
    **"state": "paused"**.

**resume** [**--force**] (alias **start**)
:   Checks that at least **FROST_LLM_MEM_MIN** is available (skipped with **--force**),
    removes the flag, starts the services, and loads the recorded model before returning.

**uninstall** [**--purge**]
:   Stops and removes the services, commands, menu entries and the polkit rule. Keeps the
    models, settings and keys unless **--purge** is given. Afterwards, on the desktop
    account, run **tailscale serve --http=11434 off**.

**help**
:   A short summary of the commands.

# ENVIRONMENT

**FROST_LLM_KEY_OUT**
:   With **key add**: write the new key to this file instead of printing it.

# EXIT STATUS

**0** on success, **1** on any error (the reason is printed on standard error).

# FILES

*/etc/frost-llm/frost-llm.conf*
:   Your settings.

*/etc/frost-llm/runtime.env*
:   Model, context size and thread count, generated by **apply**. Read by the warm-up and
    gateway services.

*/etc/frost-llm/api-keys*
:   Key names and SHA-256 hashes, one **name hash** per line. Root only. The gateway gets
    it through systemd's **LoadCredential**.

*/etc/systemd/system/frostllm.slice.d/10-resources.conf*, */etc/systemd/system/frost-llm.service.d/10-resources.conf*, *20-gpu.conf*
:   Drop-ins generated by **apply**. Don't edit them; edit *frost-llm.conf*.

*/opt/frost-llm/*
:   The Ollama binary and libraries, *gateway.py*, *frost-llm* and *frost-mode*.

*/var/lib/private/frost-llm/models*
:   Downloaded models.

*/var/lib/frost-mode/*
:   Pause state; see **frost-mode**(1).

# EXAMPLES

A key for a new device, and removing it later:

    sudo frost-llm key add phone
    sudo frost-llm key revoke phone

A bigger context window (uses more memory):

    sudoedit /etc/frost-llm/frost-llm.conf     # FROST_LLM_CTX=32768, FROST_LLM_MEM_MAX=8G
    sudo frost-llm apply

Check speed on the mini:

    frost-llm ask "Explain WireGuard in two sentences"

# SEE ALSO

**frost-mode**(1), **frost-llm.conf**(5), **systemd.resource-control**(5),
**systemd.exec**(5), **tailscale**(1).
The full guide, including the API reference and how to set up OpenUltron, is
*deploy/linux/llm/README.md* in the frost repository.
