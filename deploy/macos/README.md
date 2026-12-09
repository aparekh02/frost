# Mac mini as a macOS compute node — CUDA + quantum + Rust, natively

This is the setup that matches the goal: **macOS at the bottom owning the GPU, with a
low-level OS-native container running CUDA, quantum, and Rust.** It is the path to use on an
Apple Silicon Mac mini — not the Linux toolkit in `../compute-node/` (that one can't run
`fb-cuda`, because `fb-cuda` is Metal, and Metal is macOS-only — see that directory's
README).

## How the pieces map to what you asked for

| You said | What it is here |
|---|---|
| "macOS extremely down low doing all the work" | macOS is the bare-metal OS. It owns the Apple GPU via **Metal**, which is the only way `fb-cuda` runs. |
| "quantum computing, CUDA, rust native" | `fb-cuda`: a CUDA-compatible classical runtime **and** a CUDA-Q-style quantum statevector simulator, both on Metal. Everything is Rust. |
| "a low-level container DIRECTLY into the OS" | A **Seatbelt capsule** — a process container built on the macOS kernel's own `sandbox` facility (`sandbox_init`/`sandbox-exec`), *not* Docker or a VM. `frostd` launches, sandboxes, schedules, and resource-caps it. |

So the stack is: **macOS → `frostd` (low-level broker service) → Seatbelt capsule → `fb-cuda` (CUDA + quantum on Metal)**.

## Install (on the Mac mini)

```sh
git clone --branch kde https://github.com/aparekh02/frost.git
cd frost
# Rust must be installed first (as your user, not root): https://rustup.rs
sudo deploy/macos/install.sh
```

This builds the release binaries, installs `frostd` + the `cuda-quantum` capsule to
`/usr/local/bin`, and registers `frostd` as a launchd service (`com.frostbridge.frostd`,
socket `/var/run/frostd.sock`).

## Run the unified compute capsule

```sh
# CUDA (vadd) + quantum (GHZ) in one Seatbelt-sandboxed capsule, on the Apple GPU:
frostd run --json capsules/cuda-quantum.toml
```

Verified output on an M4 (sandboxed, `gpu_direct`):
```
[cuda-quantum] RESULT {"cuda":{"kernel":"vadd","n":1048576,"ok":true,...},
  "quantum":{"circuit":"ghz","qubits":4,"zero":1010,"ones":990,"other":0,"ok":true},
  "device":"Apple M4","unified_memory":true}
```
`other":0` means the GHZ state collapsed only to |0000⟩/|1111⟩ — a correct entangled state.

## The trusted compute capsule (`gpu_direct`)

A normal frost-bridge capsule has **no** direct GPU access — it goes through the broker
(that's the security boundary; see GPU trust-domain work). A capsule that runs `fb-cuda`'s
own `MTLDevice` in-process needs direct Metal access, so it opts in:

```toml
[sandbox]
gpu_direct = true   # grant IOKit GPU + Metal shader-compiler service + framework/cache reads
```

Still deny-by-default for everything else (filesystem, network, fork). Use it only for
trusted compute capsules on a single-purpose box — which is exactly what this Mac mini is.
Each such capsule gets its own GPU address space, consistent with the broker-per-domain
isolation model.

## Writing your own capsule

A capsule is just a Rust binary that uses `fb-cuda` and prints `RESULT {...}`. Use
`crates/workloads/src/bin/cuda-quantum.rs` as the template: `CudaRuntime::new()` for the
classical CUDA path (`load_cuda_source` + `launch_sync`), `QuantumState::new(&rt, n)` for the
quantum path. Add a manifest in `capsules/` pointing `exec` at your built binary with
`[sandbox] gpu_direct = true`, then `frostd run capsules/your.toml`.

## launchd notes (read if GPU capsules can't get a device)

`frostd` runs as a root **LaunchDaemon**. On some macOS versions Metal is restricted from a
root daemon context (no GUI session). If `frostd ctl --socket /var/run/frostd.sock ps` works
but GPU capsules fail to create a device, switch to a **LaunchAgent** running in a logged-in
session:

1. Enable auto-login for a dedicated user (System Settings → Users & Groups).
2. Move the plist to `~/Library/LaunchAgents/com.frostbridge.frostd.plist` and
   `launchctl load -w` it from that user's session.

The GUI session has reliable Metal access, which is the common pattern for headless GPU boxes
on Apple Silicon.
