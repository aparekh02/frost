# asahi_m4 compute-fault recovery

This patch is for the Gravity Linux M4 GPU driver (`drivers/gpu/drm/asahi`, branch
`gravity-m4` of github.com/GravityLinux/linux, kernel `7.1.13-509.gravity.fc44.aarch64+16k`).

## The bug

`g16_runtime.rs` `service_flights` has no case for firmware event kinds 0 (Fault) and
4 (Timeout `{counter, unk_8, event_slot}`). On the first faulting compute Work it
returns EIO, and the pump in `g16_drm.rs` then sets `device.failed` and `render_failed`
permanently. Every GPU client is dead until a reboot. The M4 path also never reads the
MMU fault registers and has no firmware halt/resume.

`tools/vk-probe` triggers it with the simplest possible Vulkan compute dispatch.

## What the patch does

- Handles Fault/Timeout events: dumps FAULT_INFO/FAULT_ADDR (0xd8c0/0xd8c8,
  0x17030) and the firmware status blocks, then marks the Works involved as faulted
  (when no event slot is named, compute Works are blamed and render keeps running).
- Faulted Works complete with an EIO fence. If firmware never finishes one, after 1 s
  it is abandoned: its queue is quarantined (ENODEV) and its Work/scratch memory is
  leaked rather than reused.
- The watchdog skips Works that are already faulted.

The patch does not touch the cold-ASC requirement in probe, so the module cannot be
swapped live: boot sets ASC control bit 0x10, unbind only puts RTKit to sleep, and
probe then returns EBUSY. Installing it takes one reboot.

## Build (reproducible)

- Toolbox: Fedora 44 with gcc, clang, bindgen-cli, plus Koji `rust`, `rust-std-static`,
  `rust-src` and `cargo` 1.98.1-1.fc44. The rustc must match the kernel's
  `CONFIG_RUSTC_VERSION_TEXT` exactly; force `RUSTC=/usr/bin/rustc`, because rustup in
  ~/.cargo/bin shadows it.
- Use `/boot/config-$(uname -r)` with `DEBUG_INFO_BTF` and `DEBUG_INFO_BTF_MODULES`
  disabled (the 7.3 system headers break resolve_btfids; BTF does not change the
  module ABI).
- Run
  `make O=out RUSTC=/usr/bin/rustc EXTRAVERSION=-509.gravity.fc44.aarch64+16k LOCALVERSION= modules_prepare`,
  then the same command with `M=drivers/gpu/drm/asahi modules`, then `strip --strip-debug`.
- The result has the same 212 imported symbols as the stock module, all of which
  resolve on the running kernel.

## Install

`./install.sh` puts the module in `updates/`, runs depmod, and rebuilds the initramfs
(it keeps `initramfs-*.img.stock-asahi`). Reboot afterwards. It prints the undo command.
