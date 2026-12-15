//! Linux capsules: an unprivileged, in-place process container.
//!
//! Spawn sequence (all in the forked child, before `execve`, single-threaded):
//!
//! 1. own process group; every fd closed-on-exec except stdio + the granted fds
//! 2. rlimits (CPU, MEMLOCK, RTTIME), core-class affinity + nice
//! 3. `unshare(CLONE_NEWUSER | CLONE_NEWIPC [| CLONE_NEWNET])` — an identity-mapped user
//!    namespace (uid/gid unchanged, no host privilege) so the capsule can get a private,
//!    empty network namespace and IPC namespace without root
//! 4. `PR_SET_NO_NEW_PRIVS`
//! 5. **Landlock**: a deny-by-default ruleset over every filesystem right the kernel knows
//!    (incl. connecting to pathname UNIX sockets, ABI 9), TCP bind/connect, and scoping of
//!    abstract UNIX sockets + signals. Grants: its binary + ELF interpreter (exec), the shared
//!    libraries, its root (rw), `/dev/null` & friends, its own `/proc/<pid>`, and what the
//!    manifest lists. `gpu_direct` adds `/dev/dri` (with device ioctls) and the Vulkan/Mesa
//!    driver files.
//! 6. **seccomp**: creating processes is denied (`clone` without `CLONE_THREAD` → EPERM,
//!    `clone3` → ENOSYS so libc falls back to `clone` for threads), as are ptrace,
//!    namespace/mount/keyring/bpf/io_uring/module syscalls.
//! 7. `execve` the capsule binary *in place* — the capsule keeps the pid frostd forked, so
//!    the control-plane pid check holds exactly as with `sandbox-exec`.
//!
//! Everything is computed in the parent ([`Policy`]); the child only issues syscalls.

use crate::{qos_for, SpawnSpec};
use anyhow::{bail, Context, Result};
use fb_core::manifest::{CoreClass, Manifest};
use std::ffi::CString;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

// ---- Landlock ABI (include/uapi/linux/landlock.h) ------------------------------------------
const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;
const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1;
const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;
const LANDLOCK_RULE_NET_PORT: u32 = 2;

pub const FS_EXECUTE: u64 = 1 << 0;
pub const FS_WRITE_FILE: u64 = 1 << 1;
pub const FS_READ_FILE: u64 = 1 << 2;
pub const FS_READ_DIR: u64 = 1 << 3;
pub const FS_REMOVE_DIR: u64 = 1 << 4;
pub const FS_REMOVE_FILE: u64 = 1 << 5;
pub const FS_MAKE_CHAR: u64 = 1 << 6;
pub const FS_MAKE_DIR: u64 = 1 << 7;
pub const FS_MAKE_REG: u64 = 1 << 8;
pub const FS_MAKE_SOCK: u64 = 1 << 9;
pub const FS_MAKE_FIFO: u64 = 1 << 10;
pub const FS_MAKE_BLOCK: u64 = 1 << 11;
pub const FS_MAKE_SYM: u64 = 1 << 12;
pub const FS_REFER: u64 = 1 << 13; // ABI 2
pub const FS_TRUNCATE: u64 = 1 << 14; // ABI 3
pub const FS_IOCTL_DEV: u64 = 1 << 15; // ABI 5
pub const FS_RESOLVE_UNIX: u64 = 1 << 16; // ABI 9: connect() to a pathname UNIX socket
const NET_BIND_TCP: u64 = 1 << 0; // ABI 4
const NET_CONNECT_TCP: u64 = 1 << 1;
const SCOPE_ABSTRACT_UNIX_SOCKET: u64 = 1 << 0; // ABI 6
const SCOPE_SIGNAL: u64 = 1 << 1;

/// Rights that may be granted on a non-directory.
const FILE_RIGHTS: u64 = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV | FS_RESOLVE_UNIX;
const RO: u64 = FS_READ_FILE | FS_READ_DIR;
const RX: u64 = FS_READ_FILE | FS_EXECUTE;
const DEV_RW: u64 = FS_READ_FILE | FS_WRITE_FILE | FS_TRUNCATE;

#[repr(C)]
struct RulesetAttr {
    handled_access_fs: u64,
    handled_access_net: u64,
    scoped: u64,
}

#[repr(C)]
struct NetPortAttr {
    allowed_access: u64,
    port: u64,
}

#[repr(C, packed)]
struct PathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

/// Landlock ABI version of the running kernel (0 = unavailable).
pub fn landlock_abi() -> i32 {
    let r = unsafe {
        libc::syscall(SYS_LANDLOCK_CREATE_RULESET, std::ptr::null::<RulesetAttr>(), 0usize, LANDLOCK_CREATE_RULESET_VERSION)
    };
    if r < 0 {
        0
    } else {
        r as i32
    }
}

fn handled_fs(abi: i32) -> u64 {
    let mut v = (1u64 << 13) - 1; // ABI 1: bits 0..12
    if abi >= 2 {
        v |= FS_REFER;
    }
    if abi >= 3 {
        v |= FS_TRUNCATE;
    }
    if abi >= 5 {
        v |= FS_IOCTL_DEV;
    }
    if abi >= 9 {
        v |= FS_RESOLVE_UNIX;
    }
    v
}

// ---- seccomp ----------------------------------------------------------------------------------
#[cfg(target_arch = "aarch64")]
const AUDIT_ARCH: u32 = 0xC000_00B7;
#[cfg(target_arch = "x86_64")]
const AUDIT_ARCH: u32 = 0xC000_003E;

const BPF_LD_W_ABS: u16 = 0x20;
const BPF_JEQ_K: u16 = 0x15;
const BPF_JSET_K: u16 = 0x45;
const BPF_RET_K: u16 = 0x06;
const RET_ALLOW: u32 = 0x7fff_0000;
const RET_KILL_PROCESS: u32 = 0x8000_0000;
const fn ret_errno(e: i32) -> u32 {
    0x0005_0000 | (e as u32 & 0xffff)
}

fn stmt(code: u16, k: u32) -> libc::sock_filter {
    libc::sock_filter { code, jt: 0, jf: 0, k }
}
fn jump(code: u16, k: u32, jt: u8, jf: u8) -> libc::sock_filter {
    libc::sock_filter { code, jt, jf, k }
}

/// Syscalls a capsule may never make (EPERM). Numbers ≥ 424 are identical on every arch.
fn denied_syscalls() -> Vec<(i64, &'static str)> {
    let mut v: Vec<(i64, &'static str)> = vec![
        (libc::SYS_unshare, "unshare"),
        (libc::SYS_setns, "setns"),
        (libc::SYS_mount, "mount"),
        (libc::SYS_umount2, "umount2"),
        (libc::SYS_pivot_root, "pivot_root"),
        (libc::SYS_chroot, "chroot"),
        (libc::SYS_ptrace, "ptrace"),
        (libc::SYS_process_vm_readv, "process_vm_readv"),
        (libc::SYS_process_vm_writev, "process_vm_writev"),
        (libc::SYS_bpf, "bpf"),
        (libc::SYS_perf_event_open, "perf_event_open"),
        (libc::SYS_userfaultfd, "userfaultfd"),
        (libc::SYS_keyctl, "keyctl"),
        (libc::SYS_add_key, "add_key"),
        (libc::SYS_request_key, "request_key"),
        (libc::SYS_kexec_load, "kexec_load"),
        (libc::SYS_init_module, "init_module"),
        (libc::SYS_finit_module, "finit_module"),
        (libc::SYS_delete_module, "delete_module"),
        (libc::SYS_swapon, "swapon"),
        (libc::SYS_swapoff, "swapoff"),
        (libc::SYS_reboot, "reboot"),
        (libc::SYS_acct, "acct"),
        (libc::SYS_name_to_handle_at, "name_to_handle_at"),
        (libc::SYS_open_by_handle_at, "open_by_handle_at"),
        (425, "io_uring_setup"),
        (426, "io_uring_enter"),
        (427, "io_uring_register"),
        (428, "open_tree"),
        (429, "move_mount"),
        (430, "fsopen"),
        (431, "fsconfig"),
        (432, "fsmount"),
        (433, "fspick"),
        (438, "pidfd_getfd"),
        (442, "mount_setattr"),
    ];
    #[cfg(target_arch = "x86_64")]
    {
        v.push((libc::SYS_fork, "fork"));
        v.push((libc::SYS_vfork, "vfork"));
    }
    v.sort();
    v.dedup();
    v
}

/// The capsule's seccomp program: process creation denied, escape-prone syscalls denied.
fn seccomp_program() -> Vec<libc::sock_filter> {
    const OFF_NR: u32 = 0;
    const OFF_ARCH: u32 = 4;
    const OFF_ARG0: u32 = 16; // low 32 bits of args[0] (little endian)
    const CLONE3: u32 = 435;
    let mut p = vec![
        stmt(BPF_LD_W_ABS, OFF_ARCH),
        jump(BPF_JEQ_K, AUDIT_ARCH, 1, 0),
        stmt(BPF_RET_K, RET_KILL_PROCESS),
        stmt(BPF_LD_W_ABS, OFF_NR),
        // clone3: ENOSYS so glibc falls back to clone(2), whose flags we *can* inspect.
        jump(BPF_JEQ_K, CLONE3, 0, 1),
        stmt(BPF_RET_K, ret_errno(libc::ENOSYS)),
        // clone: threads (CLONE_THREAD) only.
        jump(BPF_JEQ_K, libc::SYS_clone as u32, 0, 4),
        stmt(BPF_LD_W_ABS, OFF_ARG0),
        jump(BPF_JSET_K, libc::CLONE_THREAD as u32, 0, 1),
        stmt(BPF_RET_K, RET_ALLOW),
        stmt(BPF_RET_K, ret_errno(libc::EPERM)),
    ];
    for (nr, _) in denied_syscalls() {
        p.push(jump(BPF_JEQ_K, nr as u32, 0, 1));
        p.push(stmt(BPF_RET_K, ret_errno(libc::EPERM)));
    }
    p.push(stmt(BPF_RET_K, RET_ALLOW));
    p
}

// ---- policy -----------------------------------------------------------------------------------

/// One Landlock grant.
#[derive(Debug, Clone)]
pub struct Grant {
    pub path: PathBuf,
    pub access: u64,
    pub why: &'static str,
}

/// Everything the child needs, prepared in the parent.
pub struct Policy {
    pub abi: i32,
    pub grants: Vec<Grant>,
    pub handled_fs: u64,
    pub handled_net: u64,
    pub scoped: u64,
    pub unshare_flags: libc::c_int,
    pub network: bool,
    /// Landlock TCP port rules: (port, NET_BIND_TCP | NET_CONNECT_TCP).
    pub net_ports: Vec<(u64, u64)>,
    pub cpus: Vec<usize>,
    pub nice: Option<i32>,
}

fn real(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// The ELF interpreter (`PT_INTERP`) of `exe`, or the interpreter of a `#!` script.
pub fn interpreter(exe: &Path) -> Option<PathBuf> {
    let b = std::fs::read(exe).ok()?;
    if b.starts_with(b"#!") {
        let line = b[2..].split(|&c| c == b'\n').next()?;
        let s = String::from_utf8_lossy(line);
        return s.split_whitespace().next().map(PathBuf::from);
    }
    if b.len() < 64 || &b[..4] != b"\x7fELF" || b[4] != 2 {
        return None;
    }
    let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as usize;
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
    let (phoff, phentsize, phnum) = (u64_at(0x20), u16_at(0x36), u16_at(0x38));
    for i in 0..phnum {
        let ph = phoff + i * phentsize;
        if ph + 40 > b.len() {
            break;
        }
        if u32::from_le_bytes(b[ph..ph + 4].try_into().unwrap()) == 3 {
            let (off, sz) = (u64_at(ph + 8), u64_at(ph + 32));
            let s = b.get(off..off + sz)?;
            let s = s.split(|&c| c == 0).next()?;
            return Some(PathBuf::from(String::from_utf8_lossy(s).to_string()));
        }
    }
    None
}

impl Policy {
    pub fn for_capsule(m: &Manifest, exec: &Path, root: &Path) -> Policy {
        let abi = landlock_abi();
        let handled = handled_fs(abi);
        let mut grants: Vec<Grant> = Vec::new();
        let mut add = |p: &Path, access: u64, why: &'static str| {
            let p = real(p);
            if let Ok(md) = std::fs::metadata(&p) {
                let access = if md.is_dir() { access & handled } else { access & handled & FILE_RIGHTS };
                if access != 0 {
                    grants.push(Grant { path: p, access, why });
                }
            }
        };
        // --- process: may exec only its own binary (and its ELF interpreter); fork is denied.
        add(exec, RX, "capsule binary (exec)");
        let mut interp = interpreter(exec);
        while let Some(i) = interp.take() {
            add(&i, RX, "ELF/script interpreter (exec)");
            interp = interpreter(&i).filter(|n| real(n) != real(&i));
        }
        // --- the dynamic loader's view of the system (the bsd.sb analogue)
        for lib in ["/usr/lib64", "/usr/lib", "/lib64", "/lib"] {
            add(Path::new(lib), RO, "shared libraries");
        }
        for f in ["/etc/ld.so.cache", "/etc/ld.so.preload", "/etc/localtime"] {
            add(Path::new(f), FS_READ_FILE, "loader / libc");
        }
        add(Path::new("/dev/null"), DEV_RW, "/dev/null");
        for d in ["/dev/zero", "/dev/urandom", "/dev/random"] {
            add(Path::new(d), FS_READ_FILE, "entropy / zero");
        }
        // --- the capsule's private root (read-write)
        add(root, handled, "capsule root (rw)");
        for r in &m.sandbox.read {
            add(Path::new(r), RO, "manifest sandbox.read");
        }
        for w in &m.sandbox.write {
            add(Path::new(w), handled, "manifest sandbox.write");
        }
        if m.sandbox.network {
            for f in ["/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/services", "/etc/gai.conf", "/etc/host.conf"] {
                add(Path::new(f), FS_READ_FILE, "network: resolver config");
            }
        }
        if m.sandbox.gpu_direct {
            // Direct Vulkan/GPU access in-process (fb-cuda's own device): the DRM render
            // node with device ioctls, the ICD manifests, Mesa config, and the sysfs nodes
            // libdrm walks to identify the device. Still deny-by-default for everything else.
            add(Path::new("/dev/dri"), FS_READ_FILE | FS_WRITE_FILE | FS_READ_DIR | FS_IOCTL_DEV, "gpu_direct: DRM render node");
            for d in ["/usr/share/vulkan", "/etc/vulkan", "/usr/share/drirc.d", "/usr/share/libdrm", "/sys/dev/char", "/sys/devices", "/sys/class/drm", "/sys/bus"] {
                add(Path::new(d), RO, "gpu_direct: driver discovery");
            }
            add(Path::new("/etc/drirc"), FS_READ_FILE, "gpu_direct: Mesa config");
        }
        // TCP: no network at all, or (with network) an optional per-port allowlist.
        let mut net_ports: Vec<(u64, u64)> = Vec::new();
        let net_handled = if abi < 4 {
            0
        } else if !m.sandbox.network {
            NET_BIND_TCP | NET_CONNECT_TCP
        } else {
            let mut h = 0;
            let mut add_port = |port: u16, right: u64| match net_ports.iter_mut().find(|(p, _)| *p == port as u64) {
                Some((_, r)) => *r |= right,
                None => net_ports.push((port as u64, right)),
            };
            if let Some(ports) = &m.sandbox.tcp_connect {
                h |= NET_CONNECT_TCP;
                ports.iter().for_each(|&p| add_port(p, NET_CONNECT_TCP));
            }
            if let Some(ports) = &m.sandbox.tcp_bind {
                h |= NET_BIND_TCP;
                ports.iter().for_each(|&p| add_port(p, NET_BIND_TCP));
            }
            h
        };
        let scoped = if abi >= 6 { SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL } else { 0 };
        let mut unshare_flags = libc::CLONE_NEWUSER | libc::CLONE_NEWIPC;
        if !m.sandbox.network {
            unshare_flags |= libc::CLONE_NEWNET;
        }
        let (cpus, nice) = match m.cpu.class {
            CoreClass::Performance => (fb_core::sched::performance_cpus(), None),
            CoreClass::Efficiency => {
                let e = fb_core::sched::efficiency_cpus();
                (e, Some(fb_core::sched::BACKGROUND_NICE))
            }
            CoreClass::Default => (vec![], None),
        };
        Policy {
            abi,
            grants,
            handled_fs: handled,
            handled_net: net_handled,
            scoped,
            unshare_flags,
            network: m.sandbox.network,
            net_ports,
            cpus,
            nice,
        }
    }
}

fn rights(a: u64) -> String {
    let names = [
        (FS_EXECUTE, "exec"),
        (FS_WRITE_FILE, "write"),
        (FS_READ_FILE, "read"),
        (FS_READ_DIR, "readdir"),
        (FS_REMOVE_DIR, "rmdir"),
        (FS_REMOVE_FILE, "unlink"),
        (FS_MAKE_CHAR, "mkchar"),
        (FS_MAKE_DIR, "mkdir"),
        (FS_MAKE_REG, "create"),
        (FS_MAKE_SOCK, "mksock"),
        (FS_MAKE_FIFO, "mkfifo"),
        (FS_MAKE_BLOCK, "mkblock"),
        (FS_MAKE_SYM, "symlink"),
        (FS_REFER, "refer"),
        (FS_TRUNCATE, "truncate"),
        (FS_IOCTL_DEV, "ioctl-dev"),
        (FS_RESOLVE_UNIX, "unix-connect"),
    ];
    names.iter().filter(|(b, _)| a & b != 0).map(|(_, n)| *n).collect::<Vec<_>>().join(",")
}

/// A human-readable description of the capsule's Linux sandbox policy (the analogue of the
/// generated Seatbelt profile that `frostd profile` prints on macOS).
pub fn profile(m: &Manifest, exec: &Path, root: &Path) -> String {
    let p = Policy::for_capsule(m, exec, root);
    let mut s = String::new();
    s.push_str(&format!("# frost capsule sandbox (Linux) for '{}'\n", m.name));
    s.push_str("(deny default)\n");
    s.push_str(&format!("landlock abi {} — handled fs rights: {}\n", p.abi, rights(p.handled_fs)));
    if p.abi == 0 {
        s.push_str("WARNING: Landlock unavailable on this kernel — filesystem is NOT restricted\n");
    }
    for g in &p.grants {
        s.push_str(&format!("(allow {:<40} {:<60} ; {})\n", rights(g.access), format!("\"{}\"", g.path.display()), g.why));
    }
    s.push_str(&format!(
        "namespaces: user(identity-mapped) ipc{}\n",
        if p.network { " — network: host (sandbox.network = true)" } else { " net(private, no interfaces)" }
    ));
    if p.handled_net != 0 && !p.network {
        s.push_str("landlock net: tcp bind/connect denied\n");
    } else if p.handled_net != 0 {
        let list = |right: u64| -> String {
            let v: Vec<String> = p.net_ports.iter().filter(|(_, r)| r & right != 0).map(|(port, _)| port.to_string()).collect();
            if v.is_empty() { "none".into() } else { v.join(",") }
        };
        if p.handled_net & NET_CONNECT_TCP != 0 {
            s.push_str(&format!("landlock net: tcp connect only to ports {}\n", list(NET_CONNECT_TCP)));
        }
        if p.handled_net & NET_BIND_TCP != 0 {
            s.push_str(&format!("landlock net: tcp bind only to ports {}\n", list(NET_BIND_TCP)));
        }
    }
    if p.scoped != 0 {
        s.push_str("landlock scope: abstract unix sockets, signals (confined to the capsule)\n");
    }
    if p.abi < 9 {
        s.push_str("note: kernel lacks Landlock ABI 9 — pathname UNIX socket connect is not restricted\n");
    }
    s.push_str("seccomp: clone(!CLONE_THREAD)=EPERM clone3=ENOSYS; denied: ");
    s.push_str(&denied_syscalls().iter().map(|d| d.1).collect::<Vec<_>>().join(" "));
    s.push('\n');
    if !p.cpus.is_empty() {
        s.push_str(&format!("cpu: affinity {:?}{}\n", p.cpus, p.nice.map(|n| format!(", nice {n}")).unwrap_or_default()));
    }
    s.push_str(&format!("rlimits: RTTIME {} us{}\n", fb_core::sched::rttime_limit_us(), m.cpu.max_cpu_seconds.map(|c| format!(", CPU {c} s")).unwrap_or_default()));
    s
}

// ---- spawn ------------------------------------------------------------------------------------

/// Prepared, allocation-free inputs for the child side.
struct ChildPlan {
    sandbox: bool,
    grants: Vec<(CString, u64)>,
    ports: Vec<(u64, u64)>,
    attr: RulesetAttr,
    unshare_flags: libc::c_int,
    uid_map: Vec<u8>,
    gid_map: Vec<u8>,
    filter: Vec<libc::sock_filter>,
    inherit: Vec<i32>,
    cpu_secs: Option<u64>,
    memlock: u64,
    rttime_us: u64,
    cpus: Option<libc::cpu_set_t>,
    nice: Option<i32>,
    landlock: bool,
}
unsafe impl Send for ChildPlan {}
unsafe impl Sync for ChildPlan {}

fn os_err() -> std::io::Error {
    std::io::Error::last_os_error()
}

unsafe fn write_file(path: &std::ffi::CStr, data: &[u8]) -> std::io::Result<()> {
    let fd = libc::open(path.as_ptr(), libc::O_WRONLY | libc::O_CLOEXEC);
    if fd < 0 {
        return Err(os_err());
    }
    let r = libc::write(fd, data.as_ptr() as *const _, data.len());
    libc::close(fd);
    if r != data.len() as isize {
        return Err(os_err());
    }
    Ok(())
}

/// Runs in the forked child. Only syscalls; no allocation.
unsafe fn enter_capsule(p: &ChildPlan) -> std::io::Result<()> {
    if libc::setpgid(0, 0) != 0 {
        return Err(os_err());
    }
    // Only stdio and the explicitly granted fds survive exec (CLOEXEC_DEFAULT analogue).
    libc::syscall(libc::SYS_close_range, 3u32, u32::MAX, 4u32 /* CLOSE_RANGE_CLOEXEC */);
    for &fd in &p.inherit {
        let fl = libc::fcntl(fd, libc::F_GETFD);
        if fl < 0 || libc::fcntl(fd, libc::F_SETFD, fl & !libc::FD_CLOEXEC) < 0 {
            return Err(os_err());
        }
    }
    if let Some(s) = p.cpu_secs {
        let rl = libc::rlimit { rlim_cur: s, rlim_max: s + 1 };
        libc::setrlimit(libc::RLIMIT_CPU, &rl);
    }
    let rl = libc::rlimit { rlim_cur: p.memlock, rlim_max: p.memlock };
    libc::setrlimit(libc::RLIMIT_MEMLOCK, &rl);
    // Soft < hard: SIGXCPU first (fb-core demotes the overrunning thread), SIGKILL only
    // at the hard limit. rtkit checks only the hard limit.
    let rl = libc::rlimit { rlim_cur: fb_core::sched::rttime_soft_us(p.rttime_us), rlim_max: p.rttime_us };
    libc::setrlimit(libc::RLIMIT_RTTIME, &rl);
    if let Some(set) = &p.cpus {
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), set);
    }
    if let Some(n) = p.nice {
        libc::setpriority(libc::PRIO_PROCESS, 0, n);
    }
    if !p.sandbox {
        return Ok(());
    }
    // --- namespaces (unprivileged user namespace, identity-mapped)
    if libc::unshare(p.unshare_flags) != 0 {
        return Err(os_err());
    }
    write_file(c"/proc/self/setgroups", b"deny")?;
    write_file(c"/proc/self/uid_map", &p.uid_map)?;
    write_file(c"/proc/self/gid_map", &p.gid_map)?;
    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
        return Err(os_err());
    }
    // --- Landlock
    if p.landlock {
        let rs = libc::syscall(SYS_LANDLOCK_CREATE_RULESET, &p.attr as *const RulesetAttr, std::mem::size_of::<RulesetAttr>(), 0u32);
        if rs < 0 {
            return Err(os_err());
        }
        let rs = rs as i32;
        let add = |path: &CString, access: u64| -> std::io::Result<()> {
            let fd = libc::open(path.as_ptr(), libc::O_PATH | libc::O_CLOEXEC);
            if fd < 0 {
                return Ok(()); // vanished since the policy was built: nothing to grant
            }
            let attr = PathBeneathAttr { allowed_access: access, parent_fd: fd };
            let r = libc::syscall(SYS_LANDLOCK_ADD_RULE, rs, LANDLOCK_RULE_PATH_BENEATH, &attr as *const PathBeneathAttr, 0u32);
            libc::close(fd);
            if r != 0 {
                return Err(os_err());
            }
            Ok(())
        };
        for (path, access) in &p.grants {
            add(path, *access)?;
        }
        for &(port, access) in &p.ports {
            let attr = NetPortAttr { allowed_access: access, port };
            if libc::syscall(SYS_LANDLOCK_ADD_RULE, rs, LANDLOCK_RULE_NET_PORT, &attr as *const NetPortAttr, 0u32) != 0 {
                return Err(os_err());
            }
        }
        // Its own /proc/<pid> (read-only): /proc/self resolves to this very process, which
        // keeps its pid across the in-place exec.
        add(&CString::from_vec_unchecked(b"/proc/self".to_vec()), (FS_READ_FILE | FS_READ_DIR) & p.attr.handled_access_fs)?;
        if libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, rs, 0u32) != 0 {
            return Err(os_err());
        }
        libc::close(rs);
    }
    // --- seccomp
    let prog = libc::sock_fprog { len: p.filter.len() as u16, filter: p.filter.as_ptr() as *mut _ };
    if libc::prctl(libc::PR_SET_SECCOMP, libc::SECCOMP_MODE_FILTER, &prog as *const libc::sock_fprog) != 0 {
        return Err(os_err());
    }
    Ok(())
}

/// Env vars passed through to capsules so they see the same GPU/driver selection as frostd.
fn passthrough_env() -> Vec<(String, String)> {
    std::env::vars()
        .filter(|(k, _)| k.starts_with("FROST_VK_") || k.starts_with("VK_") || k.starts_with("MESA_") || k.starts_with("LP_"))
        .collect()
}

/// Launch a capsule. Returns the child; its pid is also its process-group id.
pub fn spawn(spec: SpawnSpec<'_>) -> Result<Child> {
    let m = spec.manifest;
    if !spec.exec.is_absolute() {
        bail!("exec must be absolute: {}", spec.exec.display());
    }
    std::fs::create_dir_all(&spec.root).with_context(|| format!("mkdir {}", spec.root.display()))?;
    let pol = Policy::for_capsule(m, &spec.exec, &spec.root);
    if m.sandbox.enabled && m.sandbox.network && (m.sandbox.tcp_connect.is_some() || m.sandbox.tcp_bind.is_some()) && pol.abi < 4 {
        bail!("capsule {}: sandbox.tcp_connect/tcp_bind need Landlock ABI 4 (kernel has {}); refusing to run with an unenforced port allowlist", m.name, pol.abi);
    }
    if m.sandbox.enabled && pol.abi == 0 {
        bail!("capsule {}: Landlock is unavailable on this kernel; refusing to run it unsandboxed (set sandbox.enabled = false to override)", m.name);
    }
    let cs = |s: &[u8]| CString::new(s).map_err(|_| anyhow::anyhow!("NUL in path"));
    let (uid, gid) = unsafe { (libc::getuid(), libc::getgid()) };
    let plan = ChildPlan {
        sandbox: m.sandbox.enabled,
        grants: pol.grants.iter().map(|g| Ok((cs(g.path.as_os_str().as_encoded_bytes())?, g.access))).collect::<Result<_>>()?,
        ports: pol.net_ports.clone(),
        attr: RulesetAttr { handled_access_fs: pol.handled_fs, handled_access_net: pol.handled_net, scoped: pol.scoped },
        unshare_flags: pol.unshare_flags,
        uid_map: format!("{uid} {uid} 1\n").into_bytes(),
        gid_map: format!("{gid} {gid} 1\n").into_bytes(),
        filter: seccomp_program(),
        inherit: spec.inherit.clone(),
        cpu_secs: m.cpu.max_cpu_seconds,
        memlock: if m.memory.wire_arena { m.gpu.arena_mb * 2 * 1024 * 1024 } else { 0 },
        rttime_us: fb_core::sched::rttime_limit_us(),
        cpus: (!pol.cpus.is_empty()).then(|| fb_core::sched::cpu_set(&pol.cpus)),
        nice: pol.nice,
        landlock: pol.abi > 0,
    };
    let mut cmd = Command::new(&spec.exec);
    cmd.args(&m.args)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", &spec.root)
        .env("TMPDIR", &spec.root)
        .envs(passthrough_env())
        .envs(m.env.iter())
        .envs(spec.env.iter().cloned())
        .current_dir(&spec.root)
        .stdin(Stdio::null())
        .stdout(spec.stdout)
        .stderr(spec.stderr);
    let plan = std::sync::Arc::new(plan);
    let p2 = plan.clone();
    unsafe {
        cmd.pre_exec(move || enter_capsule(&p2));
    }
    let _ = qos_for(m.cpu.class); // the class is applied as affinity + nice above
    cmd.spawn().with_context(|| format!("spawn capsule {}", m.name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fb_core::manifest::Manifest;

    #[test]
    fn profile_is_deny_default_and_scoped() {
        let m = Manifest::parse("name='t'\nexec='/bin/echo'").unwrap();
        let p = profile(&m, Path::new("/bin/echo"), Path::new("/tmp"));
        assert!(p.contains("(deny default)"), "{p}");
        assert!(p.contains("\"/tmp\""), "{p}");
        assert!(p.contains("net(private"), "{p}");
        assert!(!p.contains("/dev/dri"), "{p}");
        let pol = Policy::for_capsule(&m, Path::new("/bin/echo"), Path::new("/tmp"));
        assert!(pol.abi >= 1, "this kernel should have Landlock");
        assert!(interpreter(Path::new("/bin/echo")).is_some());
    }

    #[test]
    fn sandboxed_shell_runs_and_cannot_escape() {
        let root = std::env::temp_dir().join(format!("fbcap-{}", std::process::id()));
        let escape = format!("/tmp/fb-escape-{}.txt", std::process::id());
        // bash builtins only: creating processes is denied.
        let script = format!(
            "echo hi > ok.txt; read x < /etc/hosts && echo READ_ETC; echo bad > {escape}; \
             exec 3<>/dev/tcp/1.1.1.1/443 && echo NET; echo done; ( echo SUBSHELL )"
        );
        let m = Manifest::parse(&format!("name='t'\nexec='/bin/bash'\nargs=['-c', {script:?}]")).unwrap();
        let out = spawn(SpawnSpec {
            manifest: &m,
            exec: "/bin/bash".into(),
            root: root.clone(),
            inherit: vec![],
            env: vec![],
            stdout: Stdio::piped(),
            stderr: Stdio::piped(),
        })
        .unwrap()
        .wait_with_output()
        .unwrap();
        let so = String::from_utf8_lossy(&out.stdout);
        let se = String::from_utf8_lossy(&out.stderr);
        assert!(so.contains("done"), "stdout={so} stderr={se}");
        assert_eq!(std::fs::read_to_string(root.join("ok.txt")).unwrap(), "hi\n");
        assert!(!Path::new(&escape).exists(), "sandbox escape!");
        assert!(se.contains("Permission denied"), "stderr={se}");
        assert!(!so.contains("READ_ETC"), "sandbox allowed reading /etc/hosts");
        assert!(!so.contains("SUBSHELL") && se.contains("fork"), "sandbox allowed fork: {se}");
        assert!(!so.contains("NET"), "sandbox allowed network");
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn tcp_port_allowlist_is_enforced() {
        // Two listeners outside the sandbox; the capsule (host network) may connect to A only
        // and may not listen anywhere.
        let a = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let b = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (pa, pb) = (a.local_addr().unwrap().port(), b.local_addr().unwrap().port());
        let root = std::env::temp_dir().join(format!("fbcap-ports-{}", std::process::id()));
        let script = format!("exec 3<>/dev/tcp/127.0.0.1/{pa} && echo OK_A; exec 4<>/dev/tcp/127.0.0.1/{pb} && echo OK_B; echo done");
        let m = Manifest::parse(&format!(
            "name='t'\nexec='/bin/bash'\nargs=['-c', {script:?}]\n[sandbox]\nnetwork = true\ntcp_connect = [{pa}]\ntcp_bind = []"
        ))
        .unwrap();
        let prof = profile(&m, Path::new("/bin/bash"), &root);
        assert!(prof.contains(&format!("tcp connect only to ports {pa}")), "{prof}");
        assert!(prof.contains("tcp bind only to ports none"), "{prof}");
        let out = spawn(SpawnSpec {
            manifest: &m,
            exec: "/bin/bash".into(),
            root: root.clone(),
            inherit: vec![],
            env: vec![],
            stdout: Stdio::piped(),
            stderr: Stdio::piped(),
        })
        .unwrap()
        .wait_with_output()
        .unwrap();
        let so = String::from_utf8_lossy(&out.stdout);
        let se = String::from_utf8_lossy(&out.stderr);
        assert!(so.contains("done"), "stdout={so} stderr={se}");
        assert!(so.contains("OK_A"), "allowed port was blocked: stdout={so} stderr={se}");
        assert!(!so.contains("OK_B"), "port allowlist not enforced: stdout={so}");
        std::fs::remove_dir_all(root).ok();
    }
}
