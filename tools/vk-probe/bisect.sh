#!/usr/bin/env bash
# Bisect the asahi_m4 compute hang on the REAL GPU. Run on the host, right after a reboot.
#
# VKP_FORCE=1 skips the wedged-GPU check (only for --cpu dry runs).
#
# Each config runs in its own process with a timeout. A passing config leaves the GPU
# healthy, so we keep going; the first failure (wrong result, timeout, or any new
# asahi_m4 kernel error) stops the run, because the GPU is then wedged until reboot.
#
#   tools/vk-probe/bisect.sh              # default plan: baseline, then one feature at a time, then --frost
#   tools/vk-probe/bisect.sh "--push --dmabuf" "--frost"   # custom configs, in order
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
bin="$here/target/release/vk-probe"
log="$here/results.log"
[ -x "$bin" ] || { echo "build first: (cd $here && toolbox run -c frost-build ~/.cargo/bin/cargo build --release --offline)"; exit 1; }

if [ $# -gt 0 ]; then
  plan=("$@")
else
  # Least to most suspect. "" = plain baseline.
  plan=("" "--transfer" "--barriers" "--dynrender" "--robust" "--bounds" "--pushconst" "--numwg"
        "--cached" "--size 4194304" "--dedicated" "--push" "--dmabuf" "--frost")
fi

asahi_errs() { journalctl -k -b --no-pager 2>/dev/null | grep -E 'asahi_m4.*(fail|ETIMEDOUT|EIO)' | grep -vc 'module verification failed'; }

{ echo; echo "=== $(date -Is) boot $(cat /proc/sys/kernel/random/boot_id) kernel $(uname -r)"; } >>"$log"
base="$(asahi_errs)"
if [ "$base" -ne 0 ] && [ -z "${VKP_FORCE:-}" ]; then
  echo "asahi_m4 already logged errors this boot — GPU is likely wedged. Reboot first." | tee -a "$log"
  exit 3
fi

for cfg in "${plan[@]}"; do
  label="${cfg:-baseline}"
  echo "--- $label"
  # shellcheck disable=SC2086
  out="$(timeout -k 5 30 "$bin" $cfg 2>&1)"; rc=$?
  sleep 1
  errs=$(( $(asahi_errs) - base ))
  result="$(grep -E '^(PASS|FAIL|TIMEOUT)' <<<"$out" | tail -1)"
  [ -n "$result" ] || result="(no result; exit $rc)"
  printf '%-16s rc=%-3s kernel_errs=%s  %s\n' "$label" "$rc" "$errs" "$result" | tee -a "$log"
  if [ "$rc" -ne 0 ] || [ "$errs" -ne 0 ]; then
    echo "$out" | sed 's/^/    /' >>"$log"
    journalctl -k -b --no-pager | grep -E 'asahi_m4' | grep -vE 'boot firmware|ttbs|pagetables|l2 |handoff|firmware 0x|RTKit|crash buffer' | tail -25 | sed 's/^/    k: /' >>"$log"
    echo "STOPPED at '$label' — GPU is probably wedged now; reboot before the next run." | tee -a "$log"
    exit 1
  fi
done
echo "all configs passed" | tee -a "$log"
