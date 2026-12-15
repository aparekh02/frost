#!/usr/bin/env bash
# Build Frost Bridge (release) and install frostd + workloads as a systemd user service.
# Run as your normal user (not root). Needs a C toolchain for the Rust build; on hosts
# without one (immutable/atomic desktops) it builds inside a toolbox — see build.sh.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
"$here/build.sh" --release
bin="$HOME/.local/bin"
mkdir -p "$bin" "$HOME/.config/systemd/user"
for b in frostd probe cuda-quantum crypto-hash gpu-latency infer-mlp rt-jitter gravity mem-hog evil; do
  [ -x "$repo/target/release/$b" ] && install -m 0755 "$repo/target/release/$b" "$bin/$b"
done
install -m 0644 "$here/frostd.service" "$HOME/.config/systemd/user/frostd.service"
systemctl --user daemon-reload
systemctl --user enable --now frostd.service
echo "frostd installed. Try: frostd info; frostd gpu-selftest; frostd ctl ps"
