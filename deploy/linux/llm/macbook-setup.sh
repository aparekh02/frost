#!/bin/sh
# Point OpenUltron on your MacBook (or any laptop on the tailnet) at the models on the Mac mini.
#
#   sh macbook-setup.sh [path/to/OpenUltron]     # default: ~/OpenUltron
#
# What it does:
#   1. copies the API key from the mini (scp over Tailscale) to ~/.frost-llm.key (mode 600)
#   2. sets, in OpenUltron's .env (backup: .env.bak-<time>):
#        OLLAMA_HOST=http://<mini>:11434/k/<key>
#        ULTRON_CODE_MODEL=qwen2.5-coder:7b       (coding agent; loads on demand on the mini)
#        OMNIROUTE_LOCAL_FALLBACK=qwen3.5:2b     (chat brain / fallback; always loaded)
#   3. checks the gateway answers with that key and lists the models
# The key is never printed.
#
# Settings (environment): FROST_HOST (default frost-mini), FROST_USER (default user),
# FROST_PORT (default 11434), ULTRON_CODE_MODEL, ULTRON_LOCAL_MODEL.
set -eu

HOST=${FROST_HOST:-frost-mini}
SSH_USER=${FROST_USER:-user}
PORT=${FROST_PORT:-11434}
CODE_MODEL=${ULTRON_CODE_MODEL:-qwen2.5-coder:7b}
LOCAL_MODEL=${ULTRON_LOCAL_MODEL:-qwen3.5:2b}
DIR=${1:-$HOME/OpenUltron}
ENV_FILE=$DIR/.env
KEY_FILE=$HOME/.frost-llm.key

die() { echo "macbook-setup: $*" >&2; exit 1; }

[ -d "$DIR" ] || die "no OpenUltron checkout at $DIR (pass its path: sh macbook-setup.sh /path/to/OpenUltron)"
command -v scp >/dev/null || die "scp not found"
command -v curl >/dev/null || die "curl not found"

echo "1/3 copying the API key from $SSH_USER@$HOST ..."
umask 077
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
scp -q "$SSH_USER@$HOST:.config/frost-llm/openultron.key" "$tmp" ||
    die "could not copy the key. Is Tailscale up on this Mac and can you ssh $SSH_USER@$HOST?"
key=$(tr -d ' \r\n' <"$tmp")
case "$key" in fk_*) ;; *) die "the copied file does not look like a frost-llm key" ;; esac
mv -f "$tmp" "$KEY_FILE"
chmod 600 "$KEY_FILE"
echo "    saved to $KEY_FILE"

echo "2/3 updating $ENV_FILE ..."
[ -f "$ENV_FILE" ] && cp -p "$ENV_FILE" "$ENV_FILE.bak-$(date +%Y%m%d-%H%M%S)"
touch "$ENV_FILE"
# set KEY VALUE: replace the KEY= line, or append it. awk instead of sed -i, so it behaves
# the same on macOS and Linux; the value comes in through the environment, unescaped.
set_env() {
    out=$(mktemp)
    K="$1" V="$2" awk 'BEGIN { k = ENVIRON["K"]; v = ENVIRON["V"]; done = 0 }
        index($0, k "=") == 1 { if (!done) print k "=" v; done = 1; next }
        { print }
        END { if (!done) print k "=" v }' "$ENV_FILE" >"$out"
    cat "$out" >"$ENV_FILE"   # keep the file's own permissions
    rm -f "$out"
}
set_env OLLAMA_HOST "http://$HOST:$PORT/k/$key"
set_env ULTRON_CODE_MODEL "$CODE_MODEL"
set_env OMNIROUTE_LOCAL_FALLBACK "$LOCAL_MODEL"
echo "    OLLAMA_HOST=http://$HOST:$PORT/k/<key>"
echo "    ULTRON_CODE_MODEL=$CODE_MODEL"
echo "    OMNIROUTE_LOCAL_FALLBACK=$LOCAL_MODEL"

echo "3/3 checking the gateway ..."
code=$(curl -s -o /tmp/frost-llm-tags.$$ -w '%{http_code}' --max-time 15 "http://$HOST:$PORT/k/$key/api/tags" || echo 000)
case "$code" in
200)
    models=$(tr ',' '\n' </tmp/frost-llm-tags.$$ | sed -n 's/.*"name":"\([^"]*\)".*/\1/p' | sort -u | tr '\n' ' ')
    echo "    ok: models on $HOST: $models"
    for m in "$CODE_MODEL" "$LOCAL_MODEL"; do
        echo " $models " | grep -q " $m " || echo "    warning: $m is not installed on $HOST" >&2
    done
    ;;
401) echo "    the gateway refused the key (401). Run this script again after checking the key on the mini." >&2 ;;
503) echo "    the mini answered 503: the model is paused (frost-mode quantum) or starting. Run 'frost-mode ai' there." >&2 ;;
000) echo "    no answer from http://$HOST:$PORT. Is Tailscale up, and 'tailscale serve' publishing the gateway on the mini?" >&2 ;;
*) echo "    unexpected HTTP $code from the gateway" >&2 ;;
esac
rm -f /tmp/frost-llm-tags.$$

echo
echo "done. Restart Ultron so it reads the new .env."
echo "The coding model loads on its first request (~6 s) and unloads after 30 min idle."
