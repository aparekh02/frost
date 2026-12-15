#!/bin/sh
# Root half of the local-LLM setup (run by setup.sh through pkexec).
#   1. Ollama from its GitHub release, checked against the release's sha256sum.txt, into
#      /opt/frost-llm (not Ollama's install script: it would add its own, unsandboxed service)
#   2. the sandboxed services, the memory reservation and the gateway
#   3. the model (network opened only while it downloads) and a first API key
set -eu
user="${1:?usage: root.sh <desktop-user>}"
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

echo "== packages"
command -v zstd >/dev/null && command -v curl >/dev/null && command -v python3 >/dev/null ||
    dnf install -y zstd curl python3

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
chown -R root:root "$OPT"
chmod -R go-w "$OPT"

echo "== services"
install -m 755 "$here/gateway.py" "$OPT/gateway.py"
install -m 755 "$here/frost-llm" "$OPT/frost-llm"
ln -sf "$OPT/frost-llm" /usr/local/bin/frost-llm
# sudo's secure_path may not include /usr/local/bin; make `sudo frost-llm` work either way.
if ! grep -rhs '^[^#]*secure_path' /etc/sudoers /etc/sudoers.d | grep -q /usr/local/bin; then
    ln -sf "$OPT/frost-llm" /usr/sbin/frost-llm
fi
for u in frostllm.slice frost-llm.service frost-llm-gateway.service frost-llm-warm.service; do
    install -m 644 "$here/systemd/$u" "$UNITS/$u"
done
install -d -m 755 "$ETC"
[ -f "$ETC/frost-llm.conf" ] || install -m 644 "$here/systemd/frost-llm.conf" "$ETC/frost-llm.conf"
[ -f "$ETC/api-keys" ] || install -m 600 /dev/null "$ETC/api-keys"
chmod 600 "$ETC/api-keys"
sh "$OPT/frost-llm" apply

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
    model=$(sed -n 's/^FROST_LLM_MODEL=//p' "$ETC/runtime.env")
    t0=$(date +%s.%N)
    out=$(curl -fsS --max-time 300 -H "Authorization: Bearer $(cat "$keyfile")" http://127.0.0.1:11435/api/generate \
        -d "{\"model\":\"$model\",\"prompt\":\"Say hi in five words\",\"stream\":false,\"think\":false}" |
        python3 -c 'import json,sys; print(json.load(sys.stdin).get("response","").strip())') || out=""
    t1=$(date +%s.%N)
    if [ -n "$out" ]; then
        echo "model says: $out  ($(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s, including the first load)"
    else
        echo "smoke test FAILED; see: journalctl -u frost-llm -u frost-llm-gateway -n 80" >&2
        exit 1
    fi
fi
echo "root setup done"
