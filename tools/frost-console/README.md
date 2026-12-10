# Frost Console

A local web UI for frost on the Mac mini M4: device info, the GPU self-test, the fb-cuda
CUDA lab (examples and test suites), capsule control through `frostd serve`, and the GPU
driver's kernel log.

    python3 tools/frost-console/console.py --open     # or "Frost Console" in the app menu

It uses only the Python standard library. It listens on 127.0.0.1:7878 only. Every API call
needs the random token in the printed URL, and requests with a foreign Host header are
refused, because the API can launch code on the GPU. Only one GPU job (self-test or lab
run) runs at a time.

- Capsules: START/STOP runs `systemctl --user start|stop frostd`. It never enables the
  service at login.
- Lab jobs come from `target/release` (examples, fb-cuda test binaries) and
  `tools/vk-probe`. Build them first with `deploy/linux/build.sh --release`.
- `frost-console.desktop` is the app-menu launcher. Copy it to `~/.local/share/applications/`.
  It contains an absolute path, so edit it if the repo lives somewhere else.
