#!/bin/sh
# Root half of the local-LLM setup (run by setup.sh through pkexec).
#   1. Ollama from its GitHub release, checked against the release's sha256sum.txt, into
#      /opt/frost-llm (not Ollama's install script: it would add its own, unsandboxed service)
#   2. the sandboxed services, the memory reservation and the gateway
#   3. the model (network opened only while it downloads) and a first API key
#
#   root.sh USER                 everything
#   root.sh --tools-only USER    just the commands, services and menu entries (an update:
#                                no download, no new key; keeps the model and its state)
set -eu
tools_only=""
if [ "${1:-}" = --tools-only ]; then tools_only=1; shift; fi
user="${1:?usage: root.sh [--tools-only] <desktop-user>}"
echo "$user" | grep -Eq '^[a-z_][a-z0-9_.-]{0,31}$' || { echo "bad user name: $user" >&2; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)"
OPT=/opt/frost-llm
ETC=/etc/frost-llm
UNITS=/etc/systemd/system
home=$(getent passwd "$user" | cut -d: -f6)

case "$(uname -m)" in
aarch64 | arm64) arch=arm64 ;;
x86_64) arch=amd64 ;;
*) echo "unsupported CPU: $(uname -m)" >&2; exit 1 ;;
esac

install_ollama() {
echo "== packages"
if ! command -v zstd >/dev/null || ! command -v curl >/dev/null || ! command -v python3 >/dev/null; then
    if command -v dnf >/dev/null; then
        dnf install -y zstd curl python3
    elif command -v apt-get >/dev/null; then # Ubuntu / Debian (e.g. an Ubuntu VM)
        DEBIAN_FRONTEND=noninteractive apt-get install -y zstd curl python3
    else
        echo "install zstd, curl and python3, then run this again" >&2
        exit 1
    fi
fi

echo "== Ollama"
ver="${FROST_LLM_OLLAMA_VERSION:-}"
if [ -z "$ver" ]; then
    ver=$(curl -fsSLI -o /dev/null -w '%{url_effective}' https://github.com/ollama/ollama/releases/latest | sed 's|.*/tag/||')
fi
case "$ver" in v[0-9]*) ;; *) echo "could not determine the Ollama release (got '$ver'); set FROST_LLM_OLLAMA_VERSION=vX.Y.Z" >&2; exit 1 ;; esac
if [ "$(cat "$OPT/VERSION" 2>/dev/null)" = "$ver" ] && [ -x "$OPT/bin/ollama" ]; then
    echo "Ollama $ver already installed"
else
    tmp=$(mktemp -d /var/tmp/frost-llm.XXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    asset="ollama-linux-$arch.tar.zst"
    base="https://github.com/ollama/ollama/releases/download/$ver"
    echo "downloading $asset ($ver)..."
    curl -fL --retry 3 -o "$tmp/$asset" "$base/$asset"
    curl -fsSL --retry 3 -o "$tmp/sha256sum.txt" "$base/sha256sum.txt"
    want=$(awk -v f="$asset" '{n=$2; sub(/^\*/, "", n); sub(/^\.\//, "", n)} n==f {print $1}' "$tmp/sha256sum.txt")
    got=$(sha256sum "$tmp/$asset" | cut -d' ' -f1)
    if [ -z "$want" ] || [ "$want" != "$got" ]; then
        echo "checksum mismatch for $asset (want '$want', got '$got'); not installing" >&2
        exit 1
    fi
    echo "checksum ok"
    mkdir -p "$tmp/stage"
    # The CUDA/JetPack libraries are for NVIDIA GPUs (none here): skip ~1 GB of them.
    tar --zstd -xf "$tmp/$asset" -C "$tmp/stage" --wildcards \
        --exclude='*/cuda_*' --exclude='*cuda_v*' --exclude='*jetpack*' --exclude='*rocm*'
    [ -x "$tmp/stage/bin/ollama" ] || { echo "unexpected archive layout (no bin/ollama)" >&2; exit 1; }
    mkdir -p "$OPT"
    rm -rf "$OPT/bin.new" "$OPT/lib.new"
    mv "$tmp/stage/bin" "$OPT/bin.new"
    if [ -d "$tmp/stage/lib" ]; then mv "$tmp/stage/lib" "$OPT/lib.new"; else mkdir "$OPT/lib.new"; fi
    rm -rf "$OPT/bin" "$OPT/lib"
    mv "$OPT/bin.new" "$OPT/bin"
    mv "$OPT/lib.new" "$OPT/lib"
    echo "$ver" >"$OPT/VERSION"
    rm -rf "$tmp"
    trap - EXIT
    echo "installed Ollama $ver ($(du -sh "$OPT" | cut -f1)); backends: $(ls "$OPT/lib/ollama" 2>/dev/null | tr '\n' ' ')"
fi
}
if [ -z "$tools_only" ]; then install_ollama; fi
[ -x "$OPT/bin/ollama" ] || { echo "Ollama is not installed yet: run setup.sh without --update first" >&2; exit 1; }
chown -R root:root "$OPT"
chmod -R go-w "$OPT"
# SELinux: the archive was unpacked in /var/tmp and moved here, and `mv` keeps the tmp_t
# label, which systemd may not execute (status 203/EXEC). Give everything /opt's labels.
command -v restorecon >/dev/null && restorecon -RF "$OPT"

echo "== services"
install -m 755 "$here/gateway.py" "$OPT/gateway.py"
install -m 755 "$here/frost-llm" "$OPT/frost-llm"
install -m 755 "$here/frost-mode" "$OPT/frost-mode"
install -m 755 "$here/frost-vram" "$OPT/frost-vram"
for c in frost-llm frost-mode frost-vram; do
    ln -sf "$OPT/$c" "/usr/local/bin/$c"
    # sudo's secure_path may not include /usr/local/bin; make `sudo frost-llm` work either way.
    if ! grep -rhs '^[^#]*secure_path' /etc/sudoers /etc/sudoers.d | grep -q /usr/local/bin; then
        ln -sf "$OPT/$c" "/usr/sbin/$c"
    fi
done
for u in frostllm.slice frost-llm.service frost-llm-gateway.service frost-llm-warm.service \
    frost-mode-quantum.service frost-mode-ai.service frost-vram.service; do
    install -m 644 "$here/systemd/$u" "$UNITS/$u"
done
install -d -m 755 "$ETC"

echo "== frost-mode (switch memory between the model and quantum runs)"
install -d -m 755 /var/lib/frost-mode
[ -f /var/lib/frost-mode/history ] || install -m 644 /dev/null /var/lib/frost-mode/history
# Password-free switching for $user only: polkit allows starting the two switch units.
# (a server image such as an Ubuntu cloud VM may have no polkit/desktop dirs yet)
install -d -m 755 /etc/polkit-1/rules.d /usr/share/applications
sed "s/@USER@/$user/" "$here/desktop/50-frost-mode.rules.in" >/etc/polkit-1/rules.d/50-frost-mode.rules
chmod 644 /etc/polkit-1/rules.d/50-frost-mode.rules
echo "$user" >"$ETC/mode-users"
chmod 644 "$ETC/mode-users"
for d in frost-mode-quantum frost-mode-ai frost-mode-status; do
    install -m 644 "$here/desktop/$d.desktop" "/usr/share/applications/$d.desktop"
done
for m in "$here"/man/*.[0-9]; do # `man frost-mode`, `man frost-llm`, `man frost-llm.conf`
    sec=${m##*.}
    install -d -m 755 "/usr/share/man/man$sec"
    install -m 644 "$m" "/usr/share/man/man$sec/"
done
command -v mandb >/dev/null && mandb -q 2>/dev/null || true
install -d -m 755 /usr/share/bash-completion/completions
install -m 644 "$here/desktop/frost-mode.bash" /usr/share/bash-completion/completions/frost-mode
command -v update-desktop-database >/dev/null && update-desktop-database -q /usr/share/applications || true
[ -f "$ETC/frost-llm.conf" ] || install -m 644 "$here/systemd/frost-llm.conf" "$ETC/frost-llm.conf"
# Settings added since an older install: append them with their defaults.
for kv in FROST_LLM_MODEL_FROM='""' FROST_LLM_SWAP_MAX=0 FROST_VRAM_ZRAM=50% FROST_VRAM_ZRAM_ALGO=zstd \
    FROST_VRAM_SWAP=8G FROST_VRAM_SWAPPINESS=100; do
    grep -q "^${kv%%=*}=" "$ETC/frost-llm.conf" || echo "$kv" >>"$ETC/frost-llm.conf"
done
# Model and memory presets from the environment (used by unattended installs, e.g. a VM).
for k in FROST_LLM_MODEL FROST_LLM_MODEL_FROM FROST_LLM_MEM_MIN FROST_LLM_MEM_MAX FROST_LLM_CTX \
    FROST_LLM_SWAP_MAX FROST_VRAM_ZRAM FROST_VRAM_SWAP FROST_VRAM_SWAPPINESS; do
    eval "v=\${$k:-}"
    [ -n "$v" ] && sed -i "s|^$k=.*|$k=$v|" "$ETC/frost-llm.conf"
done
[ -f "$ETC/api-keys" ] || install -m 600 /dev/null "$ETC/api-keys"
chmod 600 "$ETC/api-keys"
# Virtual RAM first (zram + SSD swap file), so the model's reservation is made with it in place.
if [ "$(sed -n 's/^FROST_VRAM_SWAP=//p;s/^FROST_VRAM_ZRAM=//p' "$ETC/frost-llm.conf" | tr -d '"%0\n')" != "" ]; then
    if ! modprobe zram 2>/dev/null && command -v apt-get >/dev/null; then
        DEBIAN_FRONTEND=noninteractive apt-get install -y "linux-modules-extra-$(uname -r)" || true
    fi
    sh "$OPT/frost-vram" on || echo "warning: virtual RAM not enabled (see above); the model still runs" >&2
fi
sh "$OPT/frost-llm" apply
if [ -n "$tools_only" ]; then
    echo "tools updated (model, keys and pause state kept): frost-mode, frost-llm, menu entries"
    exit 0
fi

echo "== model"
sh "$OPT/frost-llm" pull

echo "== API key"
keyfile="$home/.config/frost-llm/openultron.key"
if grep -q '^openultron ' "$ETC/api-keys"; then
    echo "key 'openultron' exists (new one: sudo frost-llm key revoke openultron && sudo frost-llm key add openultron)"
else
    install -d -m 700 -o "$user" -g "$(id -gn "$user")" "$home/.config/frost-llm"
    FROST_LLM_KEY_OUT="$keyfile" sh "$OPT/frost-llm" key add openultron
    chown "$user":"$(id -gn "$user")" "$keyfile"
    chmod 600 "$keyfile"
    echo "created key 'openultron' (saved for you in $keyfile, readable only by $user)"
fi

echo "== smoke test through the gateway"
if [ -r "$keyfile" ]; then
    for _ in $(seq 30); do # the gateway was just restarted for the new key
        curl -fsS --max-time 2 http://127.0.0.1:11435/healthz >/dev/null 2>&1 && break
        sleep 1
    done
    model=$(sed -n 's/^FROST_LLM_MODEL=//p' "$ETC/runtime.env")
    t0=$(date +%s.%N)
    out=$(curl -fsS --max-time 300 -H "Authorization: Bearer $(cat "$keyfile")" http://127.0.0.1:11435/api/generate \
        -d "{\"model\":\"$model\",\"prompt\":\"Say hi in five words\",\"stream\":false,\"think\":false}" |
        python3 -c 'import json,sys; print(json.load(sys.stdin).get("response","").strip())') || out=""
    t1=$(date +%s.%N)
    if [ -n "$out" ]; then
        echo "model says: $out  ($(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s, including the first load)"
    else
        echo "smoke test FAILED. What the services say:" >&2
        systemctl --no-pager status frost-llm-gateway.service frost-llm.service 2>&1 | head -n 30 >&2
        journalctl -b --no-pager -o cat -n 40 -u frost-llm-gateway -u frost-llm -u frost-llm-warm >&2
        exit 1
    fi
fi
echo "root setup done"
