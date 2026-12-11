#!/bin/sh
# Make this Mac mini reachable from anywhere over a private Tailscale VPN:
#   shell + compute control:  Tailscale SSH         ssh <user>@frost-mini
#   full desktop:             KDE KRdp (RDP)        frost-mini:3389, tailnet only
#   frost GPU console:        frost-console.service http://127.0.0.1:7878 via an SSH tunnel
#
#     deploy/linux/remote/setup.sh            # asks for your password once (pkexec)
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
host="${FROST_REMOTE_HOSTNAME:-frost-mini}"

echo "== root setup (Tailscale, firewall, keep-awake)"
pkexec sh "$here/root.sh" "$(id -un)"

echo "== desktop session services"
mkdir -p ~/.local/bin ~/.config/systemd/user/app-org.kde.krdpserver.service.d
install -m 755 "$here/frost-krdp-tailnet" ~/.local/bin/frost-krdp-tailnet
cat > ~/.config/systemd/user/app-org.kde.krdpserver.service.d/frost-tailnet.conf <<'EOF'
[Unit]
After=tailscaled.service
StartLimitIntervalSec=0

[Service]
ExecStart=
ExecStart=%h/.local/bin/frost-krdp-tailnet
Restart=always
RestartSec=10
EOF
systemctl --user daemon-reload

echo "== Tailscale login"
if tailscale status >/dev/null 2>&1; then
    echo "already logged in"
    tailscale set --ssh --hostname="$host"
else
    log="${XDG_RUNTIME_DIR:-/tmp}/frost-tailscale-up.log"
    nohup tailscale up --ssh --hostname="$host" >"$log" 2>&1 &
    for _ in $(seq 30); do grep -q 'https://login.tailscale.com' "$log" 2>/dev/null && break; sleep 1; done
    echo "Open this URL and sign in (same account you will use on the MacBook):"
    grep -o 'https://login.tailscale.com[^ ]*' "$log" | head -n1
    echo "waiting for sign-in..."
    until tailscale status >/dev/null 2>&1; do sleep 2; done
fi
# Frost Console: localhost-only server, published to the tailnet by `tailscale serve`
# (reachable only by your own devices; no SSH tunnel needed). It must accept the tailnet names.
fqdn=$(tailscale status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')
allow="--allow-host $host --allow-host $fqdn --allow-host $(tailscale ip -4)"
sed -e "s|@REPO@|$repo|g" -e "s|@ALLOW@|$allow|" "$here/frost-console.service" > ~/.config/systemd/user/frost-console.service
systemctl --user daemon-reload
systemctl --user enable frost-console.service
systemctl --user restart frost-console.service
tailscale serve --bg --http=8080 http://127.0.0.1:7878
systemctl --user enable app-org.kde.krdpserver.service
systemctl --user restart app-org.kde.krdpserver.service
echo
echo "READY: $host  $(tailscale ip -4)"
echo "  ssh $(id -un)@$host"
echo "  RDP: $host:3389  (user $(id -un), your Linux password)"
echo "  console: http://$host:8080/?t=$(cat ~/.config/frost-console/token 2>/dev/null)"
