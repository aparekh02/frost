---
title: FROST-MODE
section: 1
header: Frost manual
footer: frost deploy/linux/llm
date: December 2026
---

# NAME

frost-mode - give the Mac mini's memory to the local AI model or to quantum runs

# SYNOPSIS

**frost-mode** [**status**] [**--notify**]

**frost-mode quantum** [**--notify**]

**frost-mode ai** [**--force**] [**--notify**]

**frost-mode run** *command* [*argument*...]

**frost-mode history** [*N*]

**frost-mode help**

# DESCRIPTION

The Mac mini has 16 GB of memory. The local AI model (the **frost-llm** service, Ollama
with qwen3.5:2b) keeps about 3.5 GiB of it loaded and has 4 GiB reserved, which a 30-qubit
simulation needs. **frost-mode** hands that memory back and forth.

There are two modes:

AI mode
:   The model is loaded, holds its reserved memory, and answers API requests from your
    other devices. This is the normal state.

Quantum mode
:   The model is stopped and its memory is free. API clients get a "paused" reply. The
    model stays down, also across reboots, until you switch back with **frost-mode ai**.

Switching needs no password for the user who installed the LLM. Other users are sent
through **sudo**(8), or **pkexec**(1) when there is no terminal.

# COMMANDS

**status** (or no command)
:   Prints the current mode, since when, the saved or loaded model, the memory the model
    uses, the memory available, and how many qubits fit right now.

**quantum**
:   Records what is loaded (model, context size, thread count) in the state file, then
    stops the model. Its memory goes back to the system. Prints how much was freed and how
    much is available. Running it again while paused does nothing.

**ai**
:   Brings the model back with the recorded settings, and returns only once the model is
    loaded, so the first request is fast. It first checks that at least the reserved memory
    (**FROST_LLM_MEM_MIN**, 4 GiB by default) is available. If it is not, for example
    because a quantum job is still running, it refuses and changes nothing.

**run** *command* [*argument*...]
:   Switches to quantum mode, runs *command* as you (not as root), and switches back to AI
    mode when it ends. It switches back also when *command* fails, or on Ctrl-C, SIGTERM or
    SIGHUP. Exits with *command*'s exit status (130 after Ctrl-C). If the machine was
    already in quantum mode, *command* runs and the mode is left alone.

**history** [*N*]
:   Shows the last *N* switches (default 20): time, mode, who switched, and a note such as
    the memory freed.

**help**
:   A short summary of the commands.

# OPTIONS

**--force**
:   With **ai**: start the model even if less than the reserved memory is available. The
    model may then fail to load, or push other programs into swap. Needs **sudo**.

**--notify**
:   Also shows the result as a desktop notification (**notify-send**(1)). The menu entries
    use it.

# MENU ENTRIES

The KDE application menu has **Frost: Quantum mode**, **Frost: AI mode** and **Frost: Mode
status**. They run **frost-mode quantum**, **ai** and **status** with **--notify**.

# EXIT STATUS

**0**
:   Done, or already in the requested mode.

**1**
:   The switch failed or was refused. The reason is printed on standard error.

For **run**, the exit status of *command*.

# FILES

*/var/lib/frost-mode/state*
:   What quantum mode recorded and AI mode restores. **KEY=value** lines: **MODE**
    (**quantum** or **ai**), **SINCE**, **BY**, **MODELS**, **CTX**, **THREADS**, **NOTE**.
    Readable by everyone, so the gateway can explain a paused model.

*/var/lib/frost-mode/llm.paused*
:   Present while in quantum mode. The model's systemd units have
    **ConditionPathExists=!** on it, so nothing starts the model while it exists.

*/var/lib/frost-mode/history*
:   One line per switch.

*/var/lib/frost-mode/last*
:   Output of the last password-free switch.

*/etc/frost-llm/mode-users*
:   Users allowed to switch without a password.

*/etc/polkit-1/rules.d/50-frost-mode.rules*
:   Allows those users to **start** *frost-mode-quantum.service* and
    *frost-mode-ai.service*, and nothing else.

# EXAMPLES

Run the 30-qubit GHZ example from the frost repository, then give the memory back to the
model. Build first, so the compile doesn't happen in quantum mode:

    cargo build -p fb-cuda --release --example quantum_ghz
    frost-mode run cargo run -p fb-cuda --release --example quantum_ghz -- 30

Free the memory for a working session, and take it back afterwards:

    frost-mode quantum
    ...
    frost-mode ai

See which mode the machine is in and how many qubits fit:

    frost-mode

# NOTES

Conversations are kept by the client. OpenUltron sends the whole history with every
request, so nothing is lost while paused. The model's in-memory cache of a conversation is
not kept, so the first reply after **ai** processes the history once more: about a second
for a short chat, tens of seconds for one near the 16k-token context limit. A reply in
progress when the model is paused is cut off.

The qubit estimate assumes 8 bytes per amplitude (complex64) plus about 12% working room,
and stops at 30, the engine's limit.

# SEE ALSO

**frost-llm**(1), **frost-llm.conf**(5), **systemctl**(1), **pkexec**(1).
The full guide is *deploy/linux/llm/README.md* in the frost repository.
