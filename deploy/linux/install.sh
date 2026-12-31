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
# Ubuntu 23.10+ blocks unprivileged user namespaces unless an AppArmor profile allows them;
# capsules need them, so give frostd (only) that permission. Asks for sudo once.
if [ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null)" = 1 ]; then
  echo "Ubuntu restricts user namespaces: installing an AppArmor profile for frostd (sudo)"
  sed "s|@FROSTD@|$bin/frostd|" "$here/apparmor/frostd.in" | sudo tee /etc/apparmor.d/frostd >/dev/null
  sudo apparmor_parser -r /etc/apparmor.d/frostd
fi
install -m 0644 "$here/frostd.service" "$HOME/.config/systemd/user/frostd.service"
systemctl --user daemon-reload
systemctl --user enable frostd.service
systemctl --user restart frostd.service
echo "frostd installed. Try: frostd info; frostd gpu-selftest; frostd ctl ps"
