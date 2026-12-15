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
- The watchdog skips Works that are already faulted, and the pump wakes at the
  1 s abandon deadline. A pump wait timeout is no longer fatal by itself (it killed
  the device 10 s after the first handled fault); retire()'s watchdog decides.
- Logs the firmware status blocks at init as a baseline for the fault-time dump.

## First hardware result (2026-12-10)

The vk-probe baseline faulted with `info=0x804c03a011`, i.e. unit 0xd0 = gCDM_CS (the
compute data master fetching its command stream), reason Unmapped, at VA ~0x2ffff80000
(addr_reg 0xbfffe000 << 6). Mesa's kernel VA range is [0x10e0000000, 0x1100000000) and
the USC heap starts at 0x10000000000; neither contains that address. Next step: run
`tools/asahi-trace` (an LD_PRELOAD that logs VM_BIND and the compute `cdm` range)
together with the fault on a healthy GPU, and compare the two addresses.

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

## Root cause found (2026-12-10, second hardware session)

The fault is in the compute *launch packet*, not in the kernel or the firmware.

- `ASAHI_MESA_DEBUG=trace` decodes Mesa's compute stream as `Launch` (36 B), `Barrier`,
  `Stream Terminate`, which is well formed by Mesa's own decoder. The stream lives at
  `0x2ffff60400` in a 128 KiB buffer `[0x2ffff60000, 0x2ffff80000)`, and the fault VA
  `0x2ffff80000` is the first unbound byte after that buffer (unit gCDM_CS = the CDM
  stream fetcher). So the M4 CDM walked the whole buffer instead of stopping at the
  terminate.
- `tools/asahi-trace/cdm-raw` submits a hand-built stream with no launch
  (`600fffff 40000000`, i.e. Barrier + Stream Terminate) through the raw UAPI. On the M4
  it **completed in 0.714 ms with no fault**, and GL kept rendering afterwards. The
  kernel compute path, the entry trampoline, the firmware and the CDM terminate all work.
- So the M4 CDM parses this Mesa build's (Honeykrisp's) launch packet with a different
  length/layout and loses sync.

A second Honeykrisp/M4 mismatch: render submits are rejected with EINVAL because
`render::Parameters::valid()` requires the VDM stream (`encoder`) to lie within 4 GiB
of `CONTEXT_BASE` (0x10_0000_0000; 32-bit `ta_offset`). Honeykrisp puts it at
`0x2fffb84400`. Mesa's GL driver puts it at `0x1004000000`, and all of its submits run
(415 in a 7 s es2gears run, zero errors).
