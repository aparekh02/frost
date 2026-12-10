//! fb-capsule: process-level isolation for workloads — a "capsule" is a native process
//! container assembled from the primitives the host kernel offers. No VM, no image: the
//! capsule runs the host's own binary, directly on the OS, with the GPU brokered by frostd.
//!
//! **macOS** has no namespaces or cgroups, so:
//!
//! | concern        | mechanism                                                         |
//! |----------------|-------------------------------------------------------------------|
//! | filesystem/net | Seatbelt (SBPL) profile, deny-by-default, applied by sandbox-exec |
//! | GPU            | none granted — GPU work is brokered by frostd via shared arena    |
//! | CPU placement  | QoS class of the main thread (P-cores vs E-cores)                 |
//! | CPU time       | RLIMIT_CPU (SIGXCPU → kill)                                       |
//! | memory         | phys_footprint watchdog in the daemon (SIGKILL), RLIMIT_MEMLOCK   |
//! | lifecycle      | own process group; daemon kills the group on teardown             |
//! | IPC            | only the fds the daemon hands down (ctl socket + arena)           |
//!
//! **Linux** (see [`linux`]) builds the same capsule from Linux-native mechanisms:
//!
//! | concern        | mechanism                                                         |
//! |----------------|-------------------------------------------------------------------|
//! | filesystem     | Landlock, deny-by-default path rules (incl. pathname UNIX sockets)|
//! | network        | private network namespace (in an unprivileged user namespace) + Landlock TCP deny |
//! | IPC / signals  | private IPC namespace; Landlock scoping of abstract sockets + signals |
//! | process        | seccomp: no fork/clone of processes, no ptrace/mount/unshare/bpf… |
//! | GPU            | none granted — brokered by frostd (dma-buf arena); `gpu_direct` opens /dev/dri |
//! | CPU placement  | hard affinity to the P-core / E-core set (+ nice for background)  |
//! | CPU time / RT  | RLIMIT_CPU; RLIMIT_RTTIME; RT granted by the broker via rtkit     |
//! | memory         | private-RSS watchdog in the daemon (SIGKILL), RLIMIT_MEMLOCK      |
//! | lifecycle      | own process group; daemon kills the group on teardown             |
//! | IPC with frostd| only the fds the daemon hands down (ctl, sched, arena ctl + data) |

use fb_core::manifest::{CoreClass, Manifest};
use fb_core::sched::Qos;
use std::os::fd::RawFd;
use std::path::PathBuf;
use std::process::Stdio;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub use macos::*;

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "linux")]
pub use linux::{profile, spawn};

pub fn qos_for(class: CoreClass) -> Qos {
    match class {
        CoreClass::Performance => Qos::UserInteractive,
        CoreClass::Efficiency => Qos::Background,
        CoreClass::Default => Qos::Default,
    }
}

pub struct SpawnSpec<'a> {
    pub manifest: &'a Manifest,
    /// Absolute path of the executable.
    pub exec: PathBuf,
    /// Capsule root directory (cwd + only writable location).
    pub root: PathBuf,
    /// fds to hand down (they keep their numbers in the child).
    pub inherit: Vec<RawFd>,
    pub env: Vec<(String, String)>,
    pub stdout: Stdio,
    pub stderr: Stdio,
}

/// Kill a capsule's whole process group.
pub fn kill_group(pgid: i32, sig: i32) {
    unsafe {
        libc::killpg(pgid, sig);
    }
}

/// Outcome of the footprint watchdog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Ok { footprint: u64 },
    OverLimit { footprint: u64, limit: u64 },
    Gone,
}

pub fn check_memory(pid: i32, limit_bytes: u64) -> Verdict {
    match fb_core::sched::phys_footprint(pid) {
        Ok(f) if f > limit_bytes => Verdict::OverLimit { footprint: f, limit: limit_bytes },
        Ok(f) => Verdict::Ok { footprint: f },
        Err(_) => Verdict::Gone,
    }
}

