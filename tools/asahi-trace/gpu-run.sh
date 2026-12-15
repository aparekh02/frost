#!/usr/bin/env bash
# One-shot M4 GPU experiment, run right after a reboot with the patched asahi_m4.
#
#   0 preflight   patched module loaded, firmware initialized, no GPU errors yet, M4 visible
#   1 render      OpenGL es2gears on the GPU (render firmware health, before the fault)
#   2 compute     vk-probe baseline under asahi-trace (Mesa VA layout + compute cdm range)
#   3 kernel      fault registers, firmware status (init vs fault), driver recovery lines
#   4 render      es2gears again: does the firmware keep running after a compute fault?
#   5 device      can a new process still open and use the GPU?
#   6 analysis    which Mesa buffer (if any) contains the fault VA
#
# Everything lands in tools/asahi-trace/runs/<time>/ and summary.txt.
#
#   gpu-run.sh             real run (refuses unless preflight passes)
#   gpu-run.sh --dry-run   llvmpipe for every GPU step, and analyses this boot's existing
#                          kernel log; checks the plumbing without touching the GPU
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
probe="$repo/tools/vk-probe/target/release/vk-probe"
shim="$here/asahi_trace.so"
built="$repo/deploy/linux/asahi-m4/asahi_m4.ko"
frames=300
dry=0; [ "${1:-}" = "--dry-run" ] && dry=1
run="$here/runs/$(date +%Y%m%d-%H%M%S)$([ $dry = 1 ] && echo -dry)"
mkdir -p "$run"
sum="$run/summary.txt"
say() { echo "$*" | tee -a "$sum"; }
die() { say "ABORT: $*"; exit 1; }
# Early-boot kernel lines carry a stale RTC time, so never filter by wall clock:
# the boot log is the whole -b log, the run log is everything after a journal cursor.
klog_boot() { journalctl -k -b --no-pager -o short-precise 2>/dev/null | grep -E 'asahi'; }
cursor="$(journalctl -k -b -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')"
klog_run() {
  if [ $dry = 1 ] || [ -z "$cursor" ]; then klog_boot
  else journalctl -k -b --no-pager -o short-precise --after-cursor="$cursor" 2>/dev/null | grep -E 'asahi'; fi
}

say "=== gpu-run $(date -Is) dry=$dry kernel=$(uname -r) boot=$(cat /proc/sys/kernel/random/boot_id)"

# ---- 0 preflight
[ -x "$probe" ] || die "vk-probe not built ($probe)"
if [ ! -f "$shim" ]; then
  toolbox run -c frost-kbuild gcc -shared -fPIC -O2 -Wall -o "$shim" "$here/asahi_trace.c" -ldl || die "cannot build asahi_trace.so"
fi
command -v es2gears_wayland >/dev/null || die "es2gears_wayland missing"
# Rust modules carry no srcversion. Identity = loaded + out-of-tree taint + the init
# status lines only the patched build prints + the installed file is this build.
taint="$(cat /sys/module/asahi_m4/taint 2>/dev/null || echo not-loaded)"
inst="$(modinfo -n asahi_m4)"
same=$(cmp -s "$inst" "$built" && echo yes || echo no)
say "module: taint=$taint installed=$inst installed_is_this_build=$same"
klog_boot > "$run/kernel-boot.log"
init_ok=$(grep -c 'firmware accepted initialization graph' "$run/kernel-boot.log")
init_dump=$(grep -c 'G16: init status_' "$run/kernel-boot.log")
errs=$(grep -E 'asahi_m4.*(fail|ETIMEDOUT|EIO)' "$run/kernel-boot.log" | grep -vc 'module verification failed')
say "firmware: init_accepted=$init_ok init_status_lines=$init_dump errors_this_boot=$errs"
vulkaninfo --summary 2>/dev/null | grep -E 'deviceName' > "$run/devices.txt"
say "vulkan devices: $(tr -s ' \t\n' ' ' < "$run/devices.txt")"
if [ $dry = 0 ]; then
  [ "$taint" = "OE" ] || die "asahi_m4 not loaded as the out-of-tree build (taint=$taint)"
  [ "$same" = yes ] || die "installed asahi_m4 differs from deploy/linux/asahi-m4/asahi_m4.ko"
  [ "$init_ok" -ge 1 ] && [ "$init_dump" -ge 1 ] || die "patched firmware init lines missing"
  [ "$errs" -eq 0 ] || die "GPU already logged errors this boot — reboot first"
  grep -q 'Apple M4' "$run/devices.txt" || die "Apple M4 Vulkan device not visible"
  gpu_args=(); vk_dev=()
else
  gpu_args=(--cpu); vk_dev=(env MESA_VK_DEVICE_SELECT=10005:0)
fi

render() {  # $1 = label. OpenGL (Gallium) render: its command streams sit inside the
  # driver's 32-bit context window, unlike this Mesa's Vulkan driver (see README).
  local t0 rc dt ok bad
  t0=$(date +%s.%N)
  "${vk_dev[@]}" env LD_PRELOAD="$shim" timeout -k 3 6 es2gears_wayland > "$run/gl-$1.log" 2>&1; rc=$?
  dt=$(echo "$(date +%s.%N) - $t0" | bc)
  ok=$(grep -c 'SUBMIT ret=0' "$run/gl-$1.log"); bad=$(grep -c 'SUBMIT ret=-1' "$run/gl-$1.log")
  say "render-$1: GL submits ok=$ok failed=$bad time=${dt}s"
  [ $dry = 1 ] && return 0
  [ "$ok" -gt 20 ] && [ "$bad" -eq 0 ]
}

# ---- 1 render before
render before || { [ $dry = 0 ] && die "render failed BEFORE any compute — firmware not healthy, compute test skipped"; }

# ---- 2 compute under trace
LD_PRELOAD="$shim" timeout -k 5 40 "$probe" "${gpu_args[@]}" > "$run/probe.log" 2>&1; prc=$?
say "compute probe: exit=$prc result=$(grep -E '^(PASS|FAIL|TIMEOUT)' "$run/probe.log" | tail -1)"
sleep 3   # let the driver handle the fault and pass the 1 s abandon deadline

# ---- 3 kernel
klog_run > "$run/kernel-run.log"
grep -E 'MMU fault|fault valid|marked faulted|abandoning|pipeline failed|async Work|event service failed|failed Event' "$run/kernel-run.log" | sed 's/^.*kernel: //' | tee -a "$sum"

# ---- 4 render after
render after; arc=$?

# ---- 5 device
LD_PRELOAD="$shim" timeout -k 5 20 "$probe" "${gpu_args[@]}" --pushconst > "$run/probe2.log" 2>&1
say "second process: exit=$? $(grep -E '^(PASS|FAIL|TIMEOUT)' "$run/probe2.log" | tail -1) $(grep -m1 -E 'VM_BIND failed|Input/output' "$run/probe2.log")"
klog_run > "$run/kernel-run.log"
failed=$(grep -cE 'pipeline failed|async Work .* timeout' "$run/kernel-run.log")
say "device_failed_lines=$failed render_after_exit=$arc"

# ---- 6 analysis
python3 -I - "$run" <<'PY' | tee -a "$sum"
import re, sys, pathlib
run = pathlib.Path(sys.argv[1])
k = (run / "kernel-run.log").read_text(errors="replace")
t = (run / "probe.log").read_text(errors="replace")
m = re.findall(r"addr_reg=(0x[0-9a-f]+)", k)
binds = [(int(a, 16), int(b, 16), l) for l, a, b in
         ((l, *re.search(r"addr=\[(0x[0-9a-f]+), (0x[0-9a-f]+)\)", l).groups()) for l in t.splitlines() if "VM_BIND ret=0" in l)]
cdm = re.findall(r"cdm=\[(0x[0-9a-f]+), (0x[0-9a-f]+)\)", t)
kern = re.findall(r"kernel=\[(0x[0-9a-f]+), (0x[0-9a-f]+)\)", t)
print(f"analysis: {len(binds)} successful binds, compute cdm ranges={cdm}, kernel range={kern}")
for reg in dict.fromkeys(m):
    raw = int(reg, 16)
    for shift in (0, 6, 8, 12, 14):
        va = raw << shift
        hits = [l.split("] ")[1] for a, b, l in binds if a <= va < b]
        hits += [f"cdm {c}" for c in cdm if int(c[0], 16) <= va < int(c[1], 16)]
        hits += [f"kernel {r}" for r in kern if int(r[0], 16) <= va < int(r[1], 16)]
        print(f"  fault addr_reg={reg} <<{shift:<2} = {va:#x}: {hits or 'no Mesa buffer'}")
def dump(prefix):
    return {(n, o): v for n, o, v in re.findall(prefix + r"(status_[ab]) \+(0x[0-9a-f]+): ([0-9a-f ]+)", k + (run / "kernel-boot.log").read_text(errors="replace"))}
a = dump(r"G16: init ")
b = {(n, o): v for n, o, v in re.findall(r"G16: (status_[ab]) \+(0x[0-9a-f]+): ([0-9a-f ]+)", k)}
changed = [(key, a.get(key), v) for key, v in b.items() if a.get(key) != v]
print(f"status blocks: init={len(a)} rows, fault={len(b)} rows, changed={len(changed)}")
for key, x, y in changed:
    print(f"  {key[0]} +{key[1]}: init[{x}] -> fault[{y}]")
PY
say "report: $run"
