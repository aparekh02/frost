//! Linux implementation of the scheduling/memory controls (see the module docs in `sched.rs`).

use super::{Qos, BACKGROUND_NICE, UTILITY_NICE};
use anyhow::{anyhow, bail, Context, Result};
use std::sync::OnceLock;

pub fn gettid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

// ------------------------------------------------------------------------------------------
// CPU topology

/// `(cpu, capacity)` for every online CPU. On a big.LITTLE / P+E part the big cores report
/// the maximum capacity (1024); the little cores report less. If the kernel exposes no
/// capacities every CPU is treated as a performance core.
pub fn cpu_capacities() -> &'static [(usize, u32)] {
    static CAPS: OnceLock<Vec<(usize, u32)>> = OnceLock::new();
    CAPS.get_or_init(|| {
        let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_CONF) }.max(1) as usize;
        (0..n)
            .filter(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists())
            .map(|c| {
                let cap = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpu_capacity"))
                    .ok()
                    .and_then(|s| s.trim().parse().ok())
                    .unwrap_or(1024);
                (c, cap)
            })
            .collect()
    })
}

/// The P-core set (max capacity).
pub fn performance_cpus() -> Vec<usize> {
    let caps = cpu_capacities();
    let max = caps.iter().map(|c| c.1).max().unwrap_or(1024);
    caps.iter().filter(|c| c.1 == max).map(|c| c.0).collect()
}

/// The E-core set (below max capacity). Empty on a homogeneous machine.
pub fn efficiency_cpus() -> Vec<usize> {
    let caps = cpu_capacities();
    let max = caps.iter().map(|c| c.1).max().unwrap_or(1024);
    caps.iter().filter(|c| c.1 < max).map(|c| c.0).collect()
}

/// (performance cores, efficiency cores).
pub fn core_topology() -> (u32, u32) {
    (performance_cpus().len() as u32, efficiency_cpus().len() as u32)
}

/// Build a `cpu_set_t` from a CPU list.
pub fn cpu_set(cpus: &[usize]) -> libc::cpu_set_t {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for &c in cpus {
        unsafe { libc::CPU_SET(c, &mut set) };
    }
    set
}

/// Pin thread `tid` (0 = calling thread) to `cpus`.
pub fn set_affinity(tid: i32, cpus: &[usize]) -> Result<()> {
    if cpus.is_empty() {
        return Ok(());
    }
    let set = cpu_set(cpus);
    if unsafe { libc::sched_setaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &set) } != 0 {
        bail!("sched_setaffinity: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

/// CPUs the calling thread may run on.
pub fn affinity() -> Vec<usize> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) } != 0 {
        return vec![];
    }
    (0..libc::CPU_SETSIZE as usize).filter(|&c| unsafe { libc::CPU_ISSET(c, &set) }).collect()
}

/// Nice value of the calling thread.
pub fn current_nice() -> i32 {
    unsafe {
        *libc::__errno_location() = 0;
        libc::getpriority(libc::PRIO_PROCESS, gettid() as libc::id_t)
    }
}

fn set_nice(tid: i32, nice: i32) -> Result<()> {
    if unsafe { libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, nice) } != 0 {
        bail!("setpriority({nice}): {}", std::io::Error::last_os_error());
    }
    Ok(())
}

/// Linux mapping of a QoS class for the *calling thread*:
/// * USER_INTERACTIVE / USER_INITIATED / DEFAULT – no change (an unprivileged thread can't
///   lower its nice value; the capsule's class already chose its core set at spawn).
/// * UTILITY – nice +5.
/// * BACKGROUND – nice +10 and hard affinity to the E-cores.
pub fn set_thread_qos(q: Qos) -> Result<()> {
    match q {
        Qos::UserInteractive | Qos::UserInitiated | Qos::Default => Ok(()),
        Qos::Utility => set_nice(gettid(), UTILITY_NICE.max(current_nice())),
        Qos::Background => {
            set_nice(gettid(), BACKGROUND_NICE.max(current_nice()))?;
            set_affinity(0, &efficiency_cpus())
        }
    }
}

/// Logical CPU the calling thread is currently running on.
pub fn current_cpu() -> usize {
    unsafe { libc::sched_getcpu().max(0) as usize }
}

/// Importance within the band: mapped to a nice adjustment (only increases succeed unprivileged).
pub fn set_precedence(importance: i32) -> Result<()> {
    if importance < 0 {
        set_nice(gettid(), (-importance).min(19))?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------
// Real-time

#[repr(C)]
#[derive(Default)]
struct SchedAttr {
    size: u32,
    sched_policy: u32,
    sched_flags: u64,
    sched_nice: i32,
    sched_priority: u32,
    sched_runtime: u64,
    sched_deadline: u64,
    sched_period: u64,
}
const SCHED_DEADLINE: u32 = 6;
const SCHED_FLAG_RESET_ON_FORK: u64 = 0x01;

/// The SCHED_FIFO priority used for RT threads (rtkit's default ceiling is 20).
pub const RT_PRIORITY: u32 = 20;

/// `SCHED_DEADLINE` with `runtime = computation`, `deadline = constraint`, `period`.
/// Needs CAP_SYS_NICE (e.g. frostd running as a root service).
fn try_deadline(tid: i32, period_ns: u64, computation_ns: u64, constraint_ns: u64) -> Result<()> {
    let runtime = computation_ns.max(1024);
    let deadline = constraint_ns.max(runtime);
    let period = if period_ns == 0 { deadline } else { period_ns.max(deadline) };
    let a = SchedAttr {
        size: std::mem::size_of::<SchedAttr>() as u32,
        sched_policy: SCHED_DEADLINE,
        sched_flags: SCHED_FLAG_RESET_ON_FORK,
        sched_runtime: runtime,
        sched_deadline: deadline,
        sched_period: period,
        ..Default::default()
    };
    if unsafe { libc::syscall(libc::SYS_sched_setattr, tid, &a as *const SchedAttr, 0u32) } != 0 {
        bail!("sched_setattr(SCHED_DEADLINE): {}", std::io::Error::last_os_error());
    }
    Ok(())
}

fn try_fifo(tid: i32, prio: u32) -> Result<()> {
    let p = libc::sched_param { sched_priority: prio as i32 };
    if unsafe { libc::sched_setscheduler(tid, libc::SCHED_FIFO | libc::SCHED_RESET_ON_FORK, &p) } != 0 {
        bail!("sched_setscheduler(SCHED_FIFO): {}", std::io::Error::last_os_error());
    }
    Ok(())
}

/// Make thread `tid` of process `pid` real-time, using the strongest mechanism available:
/// SCHED_DEADLINE (privileged) → SCHED_FIFO directly (RLIMIT_RTPRIO / CAP_SYS_NICE) →
/// SCHED_RR granted by rtkit. Returns a short description of the policy that took.
///
/// This is what the broker calls on behalf of a sandboxed capsule thread; it is also the
/// last step of [`set_realtime`] for an unsandboxed process.
pub fn grant_realtime(pid: i32, tid: i32, period_ns: u64, computation_ns: u64, constraint_ns: u64) -> Result<String> {
    let mut errs = Vec::new();
    match try_deadline(tid, period_ns, computation_ns, constraint_ns) {
        Ok(()) => return Ok("SCHED_DEADLINE".into()),
        Err(e) => errs.push(e.to_string()),
    }
    let prio = crate::rtkit::max_realtime_priority().unwrap_or(RT_PRIORITY).min(RT_PRIORITY).max(1);
    match try_fifo(tid, prio) {
        Ok(()) => return Ok(format!("SCHED_FIFO({prio})")),
        Err(e) => errs.push(e.to_string()),
    }
    match crate::rtkit::make_thread_realtime(pid, tid, prio) {
        Ok(()) => return Ok(format!("SCHED_RR({prio}) via rtkit")),
        Err(e) => errs.push(format!("rtkit: {e:#}")),
    }
    bail!("no real-time policy available: {}", errs.join("; "))
}

/// The CPU-time limit (µs) an RT thread may run without blocking before the kernel sends
/// SIGXCPU — rtkit refuses to grant RT to a process that hasn't set one.
pub fn rttime_limit_us() -> u64 {
    crate::rtkit::rttime_usec_max().unwrap_or(200_000)
}

/// Soft RLIMIT_RTTIME for a hard limit: ¾ of it. At the soft limit the kernel sends
/// SIGXCPU (which [`set_realtime`] turns into a demotion to SCHED_OTHER). Only at the hard
/// limit does it send SIGKILL, and a demoted thread no longer accrues RT time. With
/// soft == hard, a busy-polling RT thread was killed without warning after 200 ms.
pub fn rttime_soft_us(hard: u64) -> u64 {
    hard / 4 * 3
}

fn ensure_rttime_limit() {
    let lim = rttime_limit_us();
    let mut cur = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    unsafe { libc::getrlimit(libc::RLIMIT_RTTIME, &mut cur) };
    if cur.rlim_max == libc::RLIM_INFINITY || cur.rlim_max > lim {
        let rl = libc::rlimit { rlim_cur: rttime_soft_us(lim), rlim_max: lim };
        unsafe { libc::setrlimit(libc::RLIMIT_RTTIME, &rl) };
    }
}

// ---- RT watchdog: demote instead of die ---------------------------------------------------

const MAX_RT_TIDS: usize = 64;
static RT_TIDS: [std::sync::atomic::AtomicI32; MAX_RT_TIDS] = [const { std::sync::atomic::AtomicI32::new(0) }; MAX_RT_TIDS];
static RT_DEMOTIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many times a real-time thread of this process overran RLIMIT_RTTIME's soft limit
/// and was demoted to SCHED_OTHER (it keeps running at normal priority).
pub fn rt_demotions() -> u64 {
    RT_DEMOTIONS.load(std::sync::atomic::Ordering::Relaxed)
}

fn register_rt_tid(tid: i32) {
    use std::sync::atomic::Ordering;
    if RT_TIDS.iter().any(|t| t.load(Ordering::Relaxed) == tid) {
        return;
    }
    for t in RT_TIDS.iter() {
        if t.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            return;
        }
    }
}

fn is_rt(tid: i32) -> bool {
    let p = unsafe { libc::sched_getscheduler(tid) } & !libc::SCHED_RESET_ON_FORK;
    p == libc::SCHED_FIFO || p == libc::SCHED_RR || p == 6
}

fn demote(tid: i32) -> bool {
    if !is_rt(tid) {
        return false;
    }
    // rtkit grants SCHED_RR | SCHED_RESET_ON_FORK, and an unprivileged thread may not
    // clear RESET_ON_FORK: keep the flag, or the demotion fails with EPERM.
    let param = libc::sched_param { sched_priority: 0 };
    unsafe {
        libc::sched_setscheduler(tid, libc::SCHED_OTHER | libc::SCHED_RESET_ON_FORK, &param) == 0
            || libc::sched_setscheduler(tid, libc::SCHED_OTHER, &param) == 0
    }
}

/// SIGXCPU handler (async-signal-safe: only syscalls and atomics). The kernel raises the
/// RTTIME SIGXCPU in the context of the overrunning thread, so that thread is demoted
/// first; if the handler runs elsewhere (or the signal came from another thread), every
/// registered RT thread that is still RT is demoted.
extern "C" fn on_sigxcpu(_sig: libc::c_int) {
    use std::sync::atomic::Ordering;
    let me = unsafe { libc::syscall(libc::SYS_gettid) } as i32;
    let mut any = demote(me);
    // SIGXCPU is a standard signal: two spinners overrunning together raise one pending
    // signal. So also demote every registered RT thread that is running right now; one
    // that blocks as it should is almost never runnable at this instant, a spinner always is.
    for t in RT_TIDS.iter() {
        let tid = t.load(Ordering::Relaxed);
        if tid != 0 && tid != me && thread_state(tid) == b'R' && demote(tid) {
            any = true;
        }
    }
    // The kernel answers a soft-limit overrun by raising the *process-wide* soft limit
    // by one second (posix-cpu-timers: `soft += USEC_PER_SEC`), which puts it past the
    // hard limit, so a second spinning thread would get no SIGXCPU of its own and be
    // killed. Put the soft limit back.
    let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    if unsafe { libc::getrlimit(libc::RLIMIT_RTTIME, &mut rl) } == 0 && rl.rlim_max != libc::RLIM_INFINITY {
        rl.rlim_cur = rttime_soft_us(rl.rlim_max);
        unsafe { libc::setrlimit(libc::RLIMIT_RTTIME, &rl) };
    }
    if any {
        RT_DEMOTIONS.fetch_add(1, Ordering::Relaxed);
        let msg = b"fb-core: real-time thread hit the RLIMIT_RTTIME soft limit (ran without blocking); demoted to SCHED_OTHER\n";
        unsafe { libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len()) };
    }
}

/// Scheduler state letter of a thread of this process from `/proc/self/task/<tid>/stat`
/// (async-signal-safe: stack buffers, open/read/close only). 0 if unreadable.
fn thread_state(tid: i32) -> u8 {
    let mut path = [0u8; 48];
    let prefix = b"/proc/self/task/";
    path[..prefix.len()].copy_from_slice(prefix);
    let mut digits = [0u8; 12];
    let (mut n, mut v) = (0, tid as u32);
    loop {
        digits[n] = b'0' + (v % 10) as u8;
        n += 1;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let mut i = prefix.len();
    for d in digits[..n].iter().rev() {
        path[i] = *d;
        i += 1;
    }
    path[i..i + 5].copy_from_slice(b"/stat");
    let fd = unsafe { libc::open(path.as_ptr() as *const libc::c_char, libc::O_RDONLY | libc::O_CLOEXEC) };
    if fd < 0 {
        return 0;
    }
    let mut buf = [0u8; 256];
    let r = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
    unsafe { libc::close(fd) };
    if r <= 0 {
        return 0;
    }
    let b = &buf[..r as usize];
    match b.iter().rposition(|&c| c == b')') {
        Some(p) if p + 2 < b.len() => b[p + 2],
        _ => 0,
    }
}

/// Install the SIGXCPU demotion handler once, unless the application has its own.
fn install_rt_watchdog() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        let mut old: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(libc::SIGXCPU, std::ptr::null(), &mut old) == 0 && old.sa_sigaction == libc::SIG_DFL {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_sigxcpu as extern "C" fn(libc::c_int) as usize;
            sa.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(libc::SIGXCPU, &sa, std::ptr::null_mut());
        }
    });
}

/// Ask the broker (outside the sandbox) to make `tid` real-time. `None` if not in a capsule.
fn broker_request(tid: i32, period_ns: u64, computation_ns: u64, constraint_ns: u64) -> Option<Result<()>> {
    use crate::proto::{SchedReq, SchedResp, ENV_SCHED_FD};
    use std::io::BufReader;
    use std::os::fd::FromRawFd;
    use std::os::unix::net::UnixStream;
    use std::sync::Mutex;
    static CHAN: OnceLock<Option<Mutex<(BufReader<UnixStream>, UnixStream)>>> = OnceLock::new();
    let chan = CHAN.get_or_init(|| {
        let fd: i32 = std::env::var(ENV_SCHED_FD).ok()?.parse().ok()?;
        let s = unsafe { UnixStream::from_raw_fd(fd) };
        let w = s.try_clone().ok()?;
        Some(Mutex::new((BufReader::new(s), w)))
    });
    let chan = chan.as_ref()?;
    let mut g = chan.lock().unwrap();
    let (r, w) = &mut *g;
    let req = SchedReq::Realtime { tid, period_ns, computation_ns, constraint_ns };
    Some((|| {
        crate::proto::send(w, &req)?;
        match crate::proto::recv::<_, SchedResp>(r)? {
            Some(SchedResp::Ok { .. }) => Ok(()),
            Some(SchedResp::Error { msg }) => Err(anyhow!("broker refused real-time: {msg}")),
            None => Err(anyhow!("broker closed the sched channel")),
        }
    })())
}

/// Put the calling thread into the real-time band.
///
/// * `period_ns`      – nominal interval between wakeups (0 = aperiodic)
/// * `computation_ns` – CPU time needed in each period
/// * `constraint_ns`  – max wall time from start to finish of the computation
///
/// SCHED_DEADLINE honours all three exactly. Under SCHED_FIFO the budget is enforced
/// coarsely by RLIMIT_RTTIME instead, so be honest either way.
///
/// A thread that then runs longer than the soft RLIMIT_RTTIME without blocking (a
/// busy-poll loop, for instance) is demoted to SCHED_OTHER by a SIGXCPU handler installed
/// here, instead of the whole process being killed at the hard limit. See [`rt_demotions`].
pub fn set_realtime(period_ns: u64, computation_ns: u64, constraint_ns: u64) -> Result<()> {
    let tid = gettid();
    install_rt_watchdog();
    register_rt_tid(tid);
    if try_deadline(0, period_ns, computation_ns, constraint_ns).is_ok() {
        return Ok(());
    }
    if let Some(r) = broker_request(tid, period_ns, computation_ns, constraint_ns) {
        return r;
    }
    ensure_rttime_limit();
    grant_realtime(std::process::id() as i32, tid, period_ns, computation_ns, constraint_ns).map(|_| ())
}

/// Scheduling policy of a thread (for reports/tests): "SCHED_OTHER", "SCHED_FIFO", ...
pub fn policy_name(tid: i32) -> &'static str {
    match unsafe { libc::sched_getscheduler(tid) } & !libc::SCHED_RESET_ON_FORK {
        libc::SCHED_OTHER => "SCHED_OTHER",
        libc::SCHED_FIFO => "SCHED_FIFO",
        libc::SCHED_RR => "SCHED_RR",
        libc::SCHED_BATCH => "SCHED_BATCH",
        libc::SCHED_IDLE => "SCHED_IDLE",
        6 => "SCHED_DEADLINE",
        _ => "unknown",
    }
}

// ------------------------------------------------------------------------------------------
// Memory

/// Wire a region of memory.
pub fn mlock(ptr: *const u8, len: usize) -> Result<()> {
    if unsafe { libc::mlock(ptr as *const _, len) } != 0 {
        bail!("mlock: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

pub fn set_rlimit(resource: libc::__rlimit_resource_t, soft: u64, hard: u64) -> Result<()> {
    let rl = libc::rlimit { rlim_cur: soft as libc::rlim_t, rlim_max: hard as libc::rlim_t };
    if unsafe { libc::setrlimit(resource, &rl) } != 0 {
        bail!("setrlimit({resource}): {}", std::io::Error::last_os_error());
    }
    Ok(())
}

/// Private resident memory of `pid` in bytes: `resident − shared` from `/proc/<pid>/statm`
/// (= RssAnon). Shared mappings — the GPU arena, the binary, libraries — are excluded, as
/// they are from macOS phys_footprint. One small read, cheap enough for a 2 ms watchdog.
pub fn phys_footprint(pid: i32) -> Result<u64> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/statm")).with_context(|| format!("statm {pid}"))?;
    let mut it = s.split_ascii_whitespace().skip(1);
    let resident: u64 = it.next().and_then(|v| v.parse().ok()).ok_or_else(|| anyhow!("statm parse"))?;
    let shared: u64 = it.next().and_then(|v| v.parse().ok()).ok_or_else(|| anyhow!("statm parse"))?;
    // A zombie (exited, not reaped) reports 0 resident.
    Ok(resident.saturating_sub(shared) * crate::page_size() as u64)
}

/// CPU time (user+system) in ns for a process, from `/proc/<pid>/stat`.
pub fn cpu_time_ns(pid: i32) -> Result<u64> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).with_context(|| format!("stat {pid}"))?;
    // Fields after the parenthesised comm: state is field 3; utime/stime are 14/15.
    let rest = &s[s.rfind(')').ok_or_else(|| anyhow!("stat parse"))? + 2..];
    let f: Vec<&str> = rest.split_ascii_whitespace().collect();
    let ut: u64 = f.get(11).and_then(|v| v.parse().ok()).unwrap_or(0);
    let st: u64 = f.get(12).and_then(|v| v.parse().ok()).unwrap_or(0);
    let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as u64;
    Ok((ut + st) * 1_000_000_000 / hz)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topology_and_footprint() {
        let (p, _e) = core_topology();
        assert!(p >= 1);
        let f = phys_footprint(std::process::id() as i32).unwrap();
        assert!(f > 0);
        // black_box: in release builds an unused vec! is optimized away entirely.
        let v = std::hint::black_box(vec![1u8; 64 << 20]);
        let f2 = phys_footprint(std::process::id() as i32).unwrap();
        assert!(f2 >= f + (60 << 20), "{f} -> {f2}");
        drop(v);
        assert!(cpu_time_ns(std::process::id() as i32).unwrap() > 0);
    }

    #[test]
    fn realtime_thread_via_best_available_policy() {
        if !crate::rtkit::available() && unsafe { libc::geteuid() } != 0 {
            eprintln!("skipping: neither rtkit nor root available");
            return;
        }
        let r = std::thread::spawn(|| {
            set_realtime(1_000_000, 200_000, 900_000).map(|_| policy_name(gettid()))
        })
        .join()
        .unwrap();
        let p = r.expect("set_realtime");
        assert!(matches!(p, "SCHED_FIFO" | "SCHED_RR" | "SCHED_DEADLINE"), "{p}");
    }
}
