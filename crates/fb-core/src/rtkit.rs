//! A minimal, dependency-free client for **rtkit** (`org.freedesktop.RealtimeKit1`) over the
//! D-Bus system bus — just enough wire protocol for three calls:
//!
//! * `MakeThreadRealtimeWithPID(t pid, t tid, u priority)`
//! * `Get(MaxRealtimePriority)` / `Get(RTTimeUSecMax)` properties
//!
//! rtkit is how an unprivileged desktop process (PipeWire, PulseAudio, browsers) gets
//! a real-time policy (`SCHED_RR`) on Linux. frostd uses it to grant the real-time band a capsule's manifest
//! asks for, the way macOS grants the Mach time-constraint policy without privilege.
//! rtkit requires the target process to have `RLIMIT_RTTIME` set (fb-capsule sets it at spawn).

use anyhow::{anyhow, bail, Context, Result};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::OnceLock;
use std::time::Duration;

const RTKIT_DEST: &str = "org.freedesktop.RealtimeKit1";
const RTKIT_PATH: &str = "/org/freedesktop/RealtimeKit1";

fn bus_path() -> String {
    std::env::var("DBUS_SYSTEM_BUS_ADDRESS")
        .ok()
        .and_then(|a| a.split(';').find_map(|p| p.strip_prefix("unix:path=").map(|s| s.split(',').next().unwrap_or(s).to_string())))
        .unwrap_or_else(|| "/run/dbus/system_bus_socket".to_string())
}

/// D-Bus message marshalling buffer (little endian). Alignment is relative to the message
/// start, which is where the buffer starts.
struct Buf(Vec<u8>);
impl Buf {
    fn align(&mut self, a: usize) {
        while !self.0.len().is_multiple_of(a) {
            self.0.push(0);
        }
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.align(4);
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.align(8);
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.0.extend_from_slice(s.as_bytes());
        self.0.push(0);
    }
    fn sig(&mut self, s: &str) {
        self.u8(s.len() as u8);
        self.0.extend_from_slice(s.as_bytes());
        self.0.push(0);
    }
}

/// Typed body values we need to send.
pub enum Val<'a> {
    U32(u32),
    U64(u64),
    Str(&'a str),
}

struct Reply {
    is_error: bool,
    error_name: String,
    signature: String,
    body: Vec<u8>,
}

pub struct Bus {
    r: BufReader<UnixStream>,
    w: UnixStream,
    serial: u32,
}

impl Bus {
    pub fn system() -> Result<Bus> {
        let path = bus_path();
        let s = UnixStream::connect(&path).with_context(|| format!("connect D-Bus system bus {path}"))?;
        s.set_read_timeout(Some(Duration::from_secs(3)))?;
        let mut w = s.try_clone()?;
        let mut r = BufReader::new(s);
        let uid = unsafe { libc::geteuid() }.to_string();
        let hex: String = uid.bytes().map(|b| format!("{b:02x}")).collect();
        w.write_all(format!("\0AUTH EXTERNAL {hex}\r\n").as_bytes())?;
        let mut line = String::new();
        r.read_line(&mut line)?;
        if !line.starts_with("OK ") {
            bail!("D-Bus auth rejected: {}", line.trim());
        }
        w.write_all(b"BEGIN\r\n")?;
        let mut bus = Bus { r, w, serial: 0 };
        bus.call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "Hello", "", &[])?;
        Ok(bus)
    }

    fn call(&mut self, dest: &str, path: &str, iface: &str, member: &str, sig: &str, args: &[Val]) -> Result<Reply> {
        self.serial += 1;
        let serial = self.serial;
        // body first (its alignment is relative to an 8-aligned body start)
        let mut body = Buf(Vec::new());
        for a in args {
            match a {
                Val::U32(v) => body.u32(*v),
                Val::U64(v) => body.u64(*v),
                Val::Str(s) => body.str(s),
            }
        }
        let mut m = Buf(Vec::new());
        m.u8(b'l');
        m.u8(1); // METHOD_CALL
        m.u8(0);
        m.u8(1);
        m.u32(body.0.len() as u32);
        m.u32(serial);
        m.u32(0); // header field array length, patched below
        let fields_start = m.0.len();
        let field = |m: &mut Buf, code: u8, ty: &str, v: &str| {
            m.align(8);
            m.u8(code);
            m.sig(ty);
            if ty == "g" {
                m.sig(v)
            } else {
                m.str(v)
            }
        };
        field(&mut m, 1, "o", path);
        field(&mut m, 2, "s", iface);
        field(&mut m, 3, "s", member);
        field(&mut m, 6, "s", dest);
        if !sig.is_empty() {
            field(&mut m, 8, "g", sig);
        }
        let flen = (m.0.len() - fields_start) as u32;
        m.0[12..16].copy_from_slice(&flen.to_le_bytes());
        m.align(8);
        m.0.extend_from_slice(&body.0);
        self.w.write_all(&m.0)?;
        loop {
            let (ty, reply_serial, rep) = self.read_msg()?;
            if (ty == 2 || ty == 3) && reply_serial == Some(serial) {
                return Ok(rep);
            }
        }
    }

    fn read_msg(&mut self) -> Result<(u8, Option<u32>, Reply)> {
        let mut fixed = [0u8; 16];
        self.r.read_exact(&mut fixed)?;
        if fixed[0] != b'l' {
            bail!("big-endian D-Bus peer not supported");
        }
        let ty = fixed[1];
        let body_len = u32::from_le_bytes(fixed[4..8].try_into().unwrap()) as usize;
        let flen = u32::from_le_bytes(fixed[12..16].try_into().unwrap()) as usize;
        let hdr_total = (16 + flen).div_ceil(8) * 8;
        let mut rest = vec![0u8; hdr_total - 16 + body_len];
        self.r.read_exact(&mut rest)?;
        let mut msg = fixed.to_vec();
        msg.extend_from_slice(&rest);
        // parse header fields
        let mut p = 16usize;
        let end = 16 + flen;
        let (mut reply_serial, mut error_name, mut signature) = (None, String::new(), String::new());
        let rd_u32 = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        while p < end {
            p = p.div_ceil(8) * 8;
            if p >= end {
                break;
            }
            let code = msg[p];
            let slen = msg[p + 1] as usize;
            let ty_sig = String::from_utf8_lossy(&msg[p + 2..p + 2 + slen]).to_string();
            p += 2 + slen + 1;
            match ty_sig.as_str() {
                "u" => {
                    p = p.div_ceil(4) * 4;
                    let v = rd_u32(&msg, p);
                    p += 4;
                    if code == 5 {
                        reply_serial = Some(v);
                    }
                }
                "s" | "o" => {
                    p = p.div_ceil(4) * 4;
                    let l = rd_u32(&msg, p) as usize;
                    let s = String::from_utf8_lossy(&msg[p + 4..p + 4 + l]).to_string();
                    p += 4 + l + 1;
                    if code == 4 {
                        error_name = s;
                    }
                }
                "g" => {
                    let l = msg[p] as usize;
                    let s = String::from_utf8_lossy(&msg[p + 1..p + 1 + l]).to_string();
                    p += 1 + l + 1;
                    if code == 8 {
                        signature = s;
                    }
                }
                other => bail!("unexpected D-Bus header field type {other}"),
            }
        }
        let body = msg[hdr_total..hdr_total + body_len].to_vec();
        Ok((ty, reply_serial, Reply { is_error: ty == 3, error_name, signature, body }))
    }
}

fn err_text(r: &Reply) -> String {
    // Error bodies usually carry one string.
    let msg = if r.signature.starts_with('s') && r.body.len() >= 4 {
        let l = u32::from_le_bytes(r.body[0..4].try_into().unwrap()) as usize;
        String::from_utf8_lossy(&r.body[4..(4 + l).min(r.body.len())]).to_string()
    } else {
        String::new()
    };
    format!("{} {}", r.error_name, msg)
}

/// Read an rtkit property as an i64 (handles `i` and `x` variants).
fn get_prop(name: &str) -> Result<i64> {
    let mut bus = Bus::system()?;
    let r = bus.call(RTKIT_DEST, RTKIT_PATH, "org.freedesktop.DBus.Properties", "Get", "ss", &[Val::Str(RTKIT_DEST), Val::Str(name)])?;
    if r.is_error {
        bail!("rtkit Get({name}): {}", err_text(&r));
    }
    // body: variant = sig(len, chars, nul) + aligned value
    let b = &r.body;
    let sl = *b.first().ok_or_else(|| anyhow!("empty variant"))? as usize;
    let ty = b[1..1 + sl].to_vec();
    let mut p = 1 + sl + 1;
    match ty.as_slice() {
        b"i" => {
            p = p.div_ceil(4) * 4;
            Ok(i32::from_le_bytes(b[p..p + 4].try_into()?) as i64)
        }
        b"x" => {
            p = p.div_ceil(8) * 8;
            Ok(i64::from_le_bytes(b[p..p + 8].try_into()?))
        }
        other => bail!("rtkit {name}: unexpected variant type {}", String::from_utf8_lossy(other)),
    }
}

/// rtkit's ceiling for SCHED_FIFO priorities (cached).
pub fn max_realtime_priority() -> Option<u32> {
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| get_prop("MaxRealtimePriority").ok().map(|v| v.max(1) as u32))
}

/// rtkit's maximum RLIMIT_RTTIME in µs (cached).
pub fn rttime_usec_max() -> Option<u64> {
    static V: OnceLock<Option<u64>> = OnceLock::new();
    *V.get_or_init(|| get_prop("RTTimeUSecMax").ok().map(|v| v.max(1) as u64))
}

/// Ask rtkit to put thread `tid` of process `pid` into the RT band (SCHED_RR) at `priority`.
pub fn make_thread_realtime(pid: i32, tid: i32, priority: u32) -> Result<()> {
    let mut bus = Bus::system()?;
    let r = bus.call(
        RTKIT_DEST,
        RTKIT_PATH,
        RTKIT_DEST,
        "MakeThreadRealtimeWithPID",
        "ttu",
        &[Val::U64(pid as u64), Val::U64(tid as u64), Val::U32(priority)],
    )?;
    if r.is_error {
        bail!("{}", err_text(&r));
    }
    Ok(())
}

/// True if rtkit answers on the system bus.
pub fn available() -> bool {
    max_realtime_priority().is_some()
}
