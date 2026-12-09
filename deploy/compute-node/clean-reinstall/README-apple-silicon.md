# Clean reinstall on an Apple Silicon Mac mini (M1/M2/M4)

**You cannot do this with the Ubuntu Server ISO in this folder.** That ISO and
`make-bootable-usb.sh` are x86_64-only. Apple Silicon is fundamentally different:

1. **Linux on Apple Silicon = the Asahi family only.** There is no generic "install any
   Linux ISO" path. Use the Asahi installer (Fedora Asahi Remix) or **Ubuntu Asahi**.
2. **You cannot fully remove macOS.** The Mac's boot chain (iBoot → the OS loader) requires
   a small macOS stub to remain. Asahi installs *alongside* it and shrinks macOS; it does
   not replace the firmware. "Wiping Linux and reinstalling Linux" here means reinstalling
   the Asahi Linux partition, not erasing the whole device.
3. **The installer runs from macOS.** If this Mac mini currently has *only* Linux, you must
   first restore macOS (DFU restore with another Mac + Apple Configurator, or Internet
   Recovery), then run the Asahi installer from macOS Terminal.

## Recommended for this project

On Apple Silicon, **prefer the in-place strip-down** (`../in-place/strip-to-headless.sh`)
over a clean reinstall — it is simpler and loses nothing. Only do a clean Asahi reinstall
if the current install is broken.

### Reinstalling Asahi (summary)

```sh
# From macOS on the Mac mini:
curl https://alx.sh | sh        # Asahi/Ubuntu-Asahi guided installer
# Choose "Ubuntu" if you want apt + the provisioning scripts here to apply directly.
```

After Linux is up, run the same stack as everyone else:

```sh
sudo /opt/frost-bridge/deploy/compute-node/provision.sh
```

## GPU note

The Apple GPU is reached on Linux through **Mesa's OpenCL (rusticl)**, enabled by
`../stack/40-opencl.sh` with `RUSTICL_ENABLE=asahi`. This is experimental and often needs a
**newer Mesa than the distro ships** — Ubuntu Asahi's own PPA/kernel usually has it. There
is **no CUDA and no Metal** on this box: CUDA needs NVIDIA hardware; Metal is macOS-only.
So on Apple Silicon the launcher's usable backends are **`opencl` (Apple GPU)** and
**`cpu`**.
