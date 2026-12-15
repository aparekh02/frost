#!/bin/sh
# Check that the local LLM is installed, sandboxed, reserved, reachable and answering.
# Read-only unless --cycle is given. Run on the Mac mini as your desktop user:
#
#     deploy/linux/llm/check.sh            # everything except switching modes
#     deploy/linux/llm/check.sh --cycle    # also frost-mode quantum -> ai, and the paused reply
#
# Prints PASS / WARN / FAIL per check and a verdict at the end; paste the output when asking
# for help (it never prints a key).
set -u
cycle=""
[ "${1:-}" = --cycle ] && cycle=1
GW=http://127.0.0.1:11435
API=http://127.0.0.1:11434
KEYFILE="$HOME/.config/frost-llm/openultron.key"
fails=0 warns=0

pass() { printf 'PASS  %s\n' "$*"; }
warn() { printf 'WARN  %s\n' "$*"; warns=$((warns + 1)); }
fail() { printf 'FAIL  %s\n' "$*"; fails=$((fails + 1)); }
gib() { case "$1" in '' | *[!0-9]*) echo "$1" ;; *) awk -v b="$1" 'BEGIN{printf "%.2f GiB", b/1073741824}' ;; esac; }
prop() { systemctl show -p "$2" --value "$1" 2>/dev/null; }
code() { # code URL [curl args...] -> HTTP status
    u=$1
    shift
    curl -s -o /dev/null -w '%{http_code}' --max-time 20 "$@" "$u" 2>/dev/null
}

echo "== frost-llm check on $(hostname) at $(date '+%Y-%m-%d %H:%M:%S')"
echo "   $(uname -sr), $(awk '/^MemTotal:/{printf "%.1f GiB RAM", $2/1048576}' /proc/meminfo), Ollama $(cat /opt/frost-llm/VERSION 2>/dev/null || echo '?')"

echo "== installed"
for f in /opt/frost-llm/bin/ollama /opt/frost-llm/gateway.py /opt/frost-llm/frost-llm /opt/frost-llm/frost-mode; do
    [ -e "$f" ] && pass "$f" || fail "$f missing (run deploy/linux/llm/setup.sh)"
done
for c in frost-llm frost-mode; do
    command -v $c >/dev/null && pass "command $c" || fail "command $c not on PATH"
done
[ -f /etc/polkit-1/rules.d/50-frost-mode.rules ] && grep -qx "$(id -un)" /etc/frost-llm/mode-users 2>/dev/null &&
    pass "password-free frost-mode for $(id -un)" || warn "frost-mode will ask for a password (run setup.sh --update as $(id -un))"
man -w frost-mode >/dev/null 2>&1 && pass "manual pages" || warn "manual pages not found (man frost-mode)"

echo "== services"
if [ -e /var/lib/frost-mode/llm.paused ]; then
    fail "the model is PAUSED (quantum mode since $(sed -n 's/^SINCE=//p' /var/lib/frost-mode/state)): run frost-mode ai"
fi
for u in frost-llm frost-llm-gateway; do
    s=$(systemctl is-active $u 2>/dev/null)
    [ "$s" = active ] && pass "$u.service active" || fail "$u.service is ${s:-unknown} (journalctl -u $u -n 50)"
    [ "$(systemctl is-enabled $u 2>/dev/null)" = enabled ] && pass "$u.service starts at boot" || warn "$u.service not enabled at boot"
done
w=$(prop frost-llm-warm.service Result)
[ "$w" = success ] && pass "warm-up finished" || warn "warm-up result: ${w:-unknown} (journalctl -u frost-llm-warm -n 30)"

echo "== memory reserved for the model"
min=$(prop frost-llm.service MemoryMin)
max=$(prop frost-llm.service MemoryMax)
cur=$(prop frost-llm.service MemoryCurrent)
swp=$(prop frost-llm.service MemorySwapMax)
slice=$(prop frost-llm.service Slice)
[ "$slice" = frostllm.slice ] && pass "runs in frostllm.slice" || fail "runs in '${slice}', not frostllm.slice"
case "$min" in '' | 0 | *[!0-9]*) fail "no memory reservation (MemoryMin=$min): sudo frost-llm apply" ;; *) pass "reserved $(gib "$min")" ;; esac
case "$max" in '' | infinity | *[!0-9]*) fail "no memory cap (MemoryMax=$max): sudo frost-llm apply" ;; *) pass "capped at $(gib "$max")" ;; esac
[ "$swp" = 0 ] && pass "swap off for the model" || warn "MemorySwapMax=$swp"
smin=$(prop frostllm.slice MemoryMin)
[ "$smin" = "$min" ] && pass "slice reserves the same" || warn "slice MemoryMin=$(gib "$smin") vs service $(gib "$min")"
case "$cur" in
'' | *[!0-9]*) warn "memory in use unknown ($cur)" ;;
*)
    echo "      in use: $(gib "$cur")"
    if [ "$cur" -gt "${max:-0}" ] 2>/dev/null; then fail "using more than the cap"; fi
    if [ "$cur" -lt 1073741824 ]; then warn "under 1 GiB in use: the model may not be loaded"; fi
    ;;
esac
cpus=$(prop frost-llm.service AllowedCPUs)
echo "      cores: ${cpus:-any}"

echo "== sandbox"
for p in DynamicUser=yes ProtectSystem=strict PrivateTmp=yes NoNewPrivileges=yes; do
    k=${p%%=*} v=${p#*=}
    [ "$(prop frost-llm.service "$k")" = "$v" ] && pass "$p" || fail "$k is '$(prop frost-llm.service "$k")'"
done
deny=$(prop frost-llm.service IPAddressDeny)
case "$deny" in *0.0.0.0/0* | *any* | *::/0*) pass "model server has no network beyond localhost" ;; *) fail "IPAddressDeny='$deny': the network lock is off (a stuck pull? sudo systemctl daemon-reload)" ;; esac
[ -e /run/systemd/system/frost-llm.service.d/50-pull.conf ] && fail "leftover pull drop-in in /run (network unlocked): sudo frost-llm pull, or reboot"
listen=$(ss -ltnH 2>/dev/null | awk '{print $4}' | grep -E ':(11434|11435)$' | sort -u | tr '\n' ' ')
case "$listen" in
*0.0.0.0:* | *'[::]:'* | *'*:'*) fail "listening beyond localhost: $listen" ;;
'') warn "could not list listening sockets" ;;
*) pass "listening on localhost only: $listen" ;;
esac

echo "== model"
model=$(sed -n 's/^FROST_LLM_MODEL=//p' /etc/frost-llm/runtime.env 2>/dev/null)
ps=$(curl -fsS --max-time 5 "$API/api/ps" 2>/dev/null)
if [ -n "$ps" ]; then
    echo "$ps" | python3 -I -c '
import json, sys
want = sys.argv[1]
ms = json.load(sys.stdin).get("models", [])
for m in ms:
    print("      loaded: %s, %.2f GiB, context %s, %s" % (m["name"], m.get("size", 0) / 2**30, m.get("context_length", "?"),
          "%d%% on GPU" % (100 * m.get("size_vram", 0) / max(m.get("size", 1), 1)) if m.get("size_vram") else "CPU"))
sys.exit(0 if any(m["name"] == want or m["name"].startswith(want + ":") for m in ms) else 1)' "$model" &&
        pass "$model is loaded" || fail "$model is not loaded (journalctl -u frost-llm-warm -n 30)"
else
    fail "Ollama is not answering on $API"
fi

echo "== gateway (what your laptop talks to)"
[ "$(code $GW/healthz)" = 200 ] && pass "/healthz" || fail "gateway not answering on $GW"
[ "$(code $GW/api/tags)" = 401 ] && pass "no key -> 401" || fail "request without a key was not refused"
[ "$(code $GW/api/tags -H 'Authorization: Bearer fk_wrongwrongwrongwrongwrong')" = 401 ] && pass "wrong key -> 401" || fail "wrong key was not refused"
if [ -r "$KEYFILE" ]; then
    k=$(cat "$KEYFILE")
    keyed() { # keyed LABEL STATUS
        case "$2" in
        200) pass "openultron key accepted ($1)" ;;
        503) fail "openultron key accepted ($1), but the model server is down (503)" ;;
        *) fail "openultron key refused ($1): HTTP $2" ;;
        esac
    }
    keyed header "$(code $GW/api/tags -H "Authorization: Bearer $k")"
    keyed "OLLAMA_HOST /k/<key> form" "$(code "$GW/k/$k/api/tags")"
    [ "$(code $GW/api/pull -X POST -d '{"model":"x"}' -H "Authorization: Bearer $k")" = 403 ] && pass "model management refused (pull -> 403)" || fail "/api/pull was not refused"
    echo "      asking $model through the gateway..."
    t0=$(date +%s.%N)
    out=$(curl -fsS --max-time 300 -H "Authorization: Bearer $k" "$GW/api/generate" \
        -d "{\"model\":\"$model\",\"prompt\":\"Say hi in five words\",\"stream\":false,\"think\":false}" 2>/dev/null)
    t1=$(date +%s.%N)
    if [ -n "$out" ]; then
        echo "$out" | python3 -I -c '
import json, sys
d = json.load(sys.stdin); n = d.get("eval_count", 0); s = d.get("eval_duration", 1) / 1e9
print("      model says: %s" % d.get("response", "").strip().replace("\n", " ")[:120])
print("      %d tokens at %.1f tok/s, load %.2f s" % (n, n / max(s, 1e-9), d.get("load_duration", 0) / 1e9))'
        echo "      round trip $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}') s"
        pass "answers through the gateway"
        ld=$(echo "$out" | python3 -I -c 'import json,sys; print(int(json.load(sys.stdin).get("load_duration",0)/1e9))')
        [ "${ld:-0}" -lt 3 ] && pass "no reload (model stays resident)" || warn "the request reloaded the model (${ld} s)"
    else
        fail "no answer through the gateway (journalctl -u frost-llm -u frost-llm-gateway -n 50)"
    fi
else
    warn "no key file at $KEYFILE: skipped the keyed checks"
fi

echo "== tailnet"
if command -v tailscale >/dev/null && tailscale status >/dev/null 2>&1; then
    port=$(sed -n 's/^FROST_LLM_TAILNET_PORT=//p' /etc/frost-llm/frost-llm.conf 2>/dev/null | tail -n1)
    port=${port:-11434}
    name=$(tailscale status --json 2>/dev/null | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))' 2>/dev/null)
    if tailscale serve status 2>/dev/null | grep -q "127.0.0.1:11435"; then
        pass "published on the tailnet: http://${name:-frost-mini}:$port"
        [ "$(code "http://${name:-frost-mini}:$port/healthz")" = 200 ] && pass "reachable by tailnet name" ||
            warn "could not reach http://${name:-frost-mini}:$port from the mini itself (check from the laptop)"
    else
        fail "not published: tailscale serve --bg --http=$port http://127.0.0.1:11435"
    fi
    tailscale serve status 2>/dev/null | grep -qi funnel && fail "Tailscale Funnel is on: the gateway may be public (tailscale funnel reset)"
else
    fail "Tailscale is not running (deploy/linux/remote/setup.sh)"
fi

if [ -n "$cycle" ]; then
    echo "== mode switch cycle"
    before=$(prop frost-llm.service MemoryCurrent)
    if frost-mode quantum >/dev/null 2>&1; then
        pass "frost-mode quantum"
        [ "$(systemctl is-active frost-llm 2>/dev/null)" != active ] && pass "model stopped" || fail "model still running"
        [ -e /var/lib/frost-mode/llm.paused ] && pass "pause flag set (survives reboot)" || fail "no pause flag"
        systemctl start frost-llm.service 2>/dev/null
        [ "$(systemctl is-active frost-llm 2>/dev/null)" != active ] && pass "nothing else can start it while paused" || fail "it started while paused"
        if [ -r "$KEYFILE" ]; then
            body=$(curl -s --max-time 10 -H "Authorization: Bearer $(cat "$KEYFILE")" "$GW/api/tags")
            echo "$body" | grep -q '"paused"' && pass "laptop gets 503 \"paused\"" || fail "paused reply wrong: $body"
        fi
        echo "      freed about $(gib "$before"); available now $(awk '/^MemAvailable:/{printf "%.1f GiB", $2/1048576}' /proc/meminfo)"
        t0=$(date +%s)
        if frost-mode ai >/dev/null 2>&1; then
            pass "frost-mode ai (back in $(($(date +%s) - t0)) s)"
            curl -fsS --max-time 5 "$API/api/ps" | grep -q "\"$model\"" && pass "$model loaded again" || fail "$model not loaded after ai"
        else
            fail "frost-mode ai failed: run it by hand to see why"
        fi
    else
        fail "frost-mode quantum failed: run it by hand to see why"
    fi
fi

echo "=="
if [ "$fails" -eq 0 ]; then
    echo "READY ($warns warning(s)). On the laptop: OLLAMA_HOST=http://<mini>:<port>/k/<key>, OMNIROUTE_LOCAL_FALLBACK=$model"
else
    echo "NOT READY: $fails failure(s), $warns warning(s)"
fi
[ "$fails" -eq 0 ]
