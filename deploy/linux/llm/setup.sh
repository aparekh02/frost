#!/bin/sh
# Run the local LLM on this Mac mini, sandboxed, with memory reserved for it, reachable from
# your other devices over Tailscale with an API key.
#
#     deploy/linux/llm/setup.sh            # asks for your password once (pkexec)
#     deploy/linux/llm/setup.sh --update   # later: refresh the commands, services and menu
#                                          # entries only (keeps model, keys, pause state)
#
# Needs the remote-access setup first (deploy/linux/remote/setup.sh) for Tailscale.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
host="${FROST_REMOTE_HOSTNAME:-frost-mini}"

if [ "${1:-}" = --update ]; then
    pkexec sh "$here/root.sh" --tools-only "$(id -un)"
    echo "updated. Switch memory between the model and quantum runs with: frost-mode quantum | frost-mode ai"
    exit 0
fi

echo "== root setup (Ollama, sandboxed services, memory reservation, model, API key)"
pkexec sh "$here/root.sh" "$(id -un)"

port=$(sed -n 's/^FROST_LLM_TAILNET_PORT=//p' /etc/frost-llm/frost-llm.conf | tail -n1)
port=${port:-11434}
model=$(sed -n 's/^FROST_LLM_MODEL=//p' /etc/frost-llm/runtime.env)
keyfile="$HOME/.config/frost-llm/openultron.key"

echo "== publish the gateway to your tailnet"
if tailscale status >/dev/null 2>&1; then
    # Tailnet only: devices signed in to your Tailscale account. Nothing opens to the LAN or
    # the internet. Traffic is inside the WireGuard tunnel; the API key gates every request.
    tailscale serve --bg --http="$port" http://127.0.0.1:11435
    fqdn=$(tailscale status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')
else
    echo "Tailscale is not up: run deploy/linux/remote/setup.sh, then: tailscale serve --bg --http=$port http://127.0.0.1:11435"
    fqdn=$host
fi

key=$(cat "$keyfile" 2>/dev/null || echo '<your key>')
cat <<MSG

READY: $model on $host, behind an API key.

Your key is in $keyfile on this machine (only its hash is stored by the service).
Copy it to the other computer, for example:
    scp $(id -un)@$host:.config/frost-llm/openultron.key ~/.frost-llm.key

OpenUltron on the other computer (it must be on your tailnet), in its .env:
    OLLAMA_HOST=http://$host:$port/k/$key
    OMNIROUTE_LOCAL_FALLBACK=$model

Any OpenAI-compatible client:
    base URL  http://$host:$port/v1      API key  $key

Check from the other computer:
    curl http://$host:$port/api/generate -H "Authorization: Bearer \$(cat ~/.frost-llm.key)" \\
         -d '{"model":"$model","prompt":"Say hi in five words","stream":false}'

On this machine:  frost-llm status | frost-llm ask "hello" | sudo frost-llm key add <device>
Free its memory for quantum runs:  frost-mode quantum   (back: frost-mode ai; or frost-mode run <cmd>)
(full name: $fqdn)
MSG
