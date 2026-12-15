//! Control plane: newline-delimited JSON over a socketpair inherited by the capsule.
//! Only setup and rare operations go here — the hot path is the shared-memory rings.

use crate::manifest::Realtime;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

/// Env vars the daemon sets for a capsule.
pub const ENV_CTL_FD: &str = "FROST_CTL_FD";
pub const ENV_ARENA_FD: &str = "FROST_ARENA_FD";
pub const ENV_CAPSULE: &str = "FROST_CAPSULE";
pub const ENV_ROOT: &str = "FROST_ROOT";
pub const ENV_BELL_FD: &str = "FROST_BELL_FD";
/// Linux: the arena's GPU data region (a dma-buf exported by the broker's Vulkan device),
/// mapped right after the control part (`FROST_ARENA_FD`: header + rings, a memfd page).
pub const ENV_ARENA_DATA_FD: &str = "FROST_ARENA_DATA_FD";
/// Linux: socketpair over which a sandboxed capsule asks its broker for real-time
/// scheduling (the broker reaches rtkit; the capsule can't reach D-Bus).
pub const ENV_SCHED_FD: &str = "FROST_SCHED_FD";
/// Linux: raw sockets opened by the broker for `sandbox.raw_sockets`, as
/// `name=fd,name=fd` (e.g. `ip4-tcp=7,packet=8`). See [`raw_socket_fd`].
pub const ENV_RAW_FDS: &str = "FROST_RAW_FDS";

/// Raw socket kinds a manifest may request in `sandbox.raw_sockets`:
/// (name, domain, type, protocol). `ip4-raw` is IPPROTO_RAW (send-only, IP_HDRINCL
/// implied); `packet` is AF_PACKET/ETH_P_ALL (capture every frame, all interfaces).
#[cfg(target_os = "linux")]
pub const RAW_SOCKET_KINDS: &[(&str, i32, i32, i32)] = &[
    ("ip4-tcp", libc::AF_INET, libc::SOCK_RAW, libc::IPPROTO_TCP),
    ("ip4-udp", libc::AF_INET, libc::SOCK_RAW, libc::IPPROTO_UDP),
    ("ip4-icmp", libc::AF_INET, libc::SOCK_RAW, libc::IPPROTO_ICMP),
    ("ip4-raw", libc::AF_INET, libc::SOCK_RAW, libc::IPPROTO_RAW),
    ("ip6-tcp", libc::AF_INET6, libc::SOCK_RAW, libc::IPPROTO_TCP),
    ("ip6-udp", libc::AF_INET6, libc::SOCK_RAW, libc::IPPROTO_UDP),
    ("ip6-icmp", libc::AF_INET6, libc::SOCK_RAW, libc::IPPROTO_ICMPV6),
    ("packet", libc::AF_PACKET, libc::SOCK_RAW, (libc::ETH_P_ALL as u16).to_be() as i32),
];

/// Inside a capsule: the fd of a raw socket the broker opened for `name`, if granted.
pub fn raw_socket_fd(name: &str) -> Option<i32> {
    let v = std::env::var(ENV_RAW_FDS).ok()?;
    v.split(',').find_map(|kv| kv.split_once('=').filter(|(k, _)| *k == name).and_then(|(_, fd)| fd.parse().ok()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum ToDaemon {
    Hello { pid: i32 },
    RegisterKernel { name: String, source: String, entry: String },
    Stats,
    Bye,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum ToCapsule {
    Welcome {
        capsule: String,
        gpu_name: String,
        kernels: BTreeMap<String, u32>,
        realtime: Option<Realtime>,
        data_off: u64,
        data_len: u64,
    },
    KernelRegistered { name: String, id: u32 },
    /// `throttled` is in milliseconds.
    Stats { jobs: u64, gpu_ns: u64, throttled: u64, footprint: u64 },
    Error { msg: String },
}

/// Requests on the scheduling channel (`FROST_SCHED_FD`, Linux).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum SchedReq {
    /// Make thread `tid` (a thread of the requesting capsule) real-time.
    Realtime { tid: i32, period_ns: u64, computation_ns: u64, constraint_ns: u64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum SchedResp {
    Ok { policy: String },
    Error { msg: String },
}

pub fn send<W: Write, T: Serialize>(w: &mut W, msg: &T) -> std::io::Result<()> {
    let mut s = serde_json::to_vec(msg)?;
    s.push(b'\n');
    w.write_all(&s)?;
    w.flush()
}

pub fn recv<R: BufRead, T: for<'de> Deserialize<'de>>(r: &mut R) -> std::io::Result<Option<T>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    serde_json::from_str(&line).map(Some).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}
