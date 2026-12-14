//! net-crypto — low-latency networking plus crypto, the shape of a security or trading
//! service: authenticated request/response over TCP and UDP, bulk hashing and stream
//! encryption, and (under frostd) GPU batch-hash offload through the bridge.
//!
//! Run it both bare on the host and inside a capsule to price the sandbox:
//!   target/release/net-crypto [--rt] [--external 1.1.1.1:443]
//!   frostd run capsules/net-crypto.toml          # network = true, real-time thread
//!   frostd run capsules/net-crypto-sealed.toml   # network = false: must be unable to reach out
//!
//! Each message is 64 B of payload plus a 32 B HMAC-SHA256 tag. In the "auth" mode the
//! server verifies every request tag and signs its reply, and the client verifies that.
//! HMAC and ChaCha20 are implemented here and checked against RFC 4231 / RFC 8439 vectors.
use fb_core::time::{now_ns, Summary};
use sha2::{Digest, Sha256};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::time::Duration;

const PAYLOAD: usize = 64;
const FRAME: usize = PAYLOAD + 32;

// ---------------------------------------------------------------- crypto primitives
fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 { k[..32].copy_from_slice(&Sha256::digest(key)); } else { k[..key.len()].copy_from_slice(key); }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 { ipad[i] ^= k[i]; opad[i] ^= k[i]; }
    let inner = Sha256::new().chain_update(ipad).chain_update(msg).finalize();
    Sha256::new().chain_update(opad).chain_update(inner).finalize().into()
}

/// Constant-time tag comparison (no early exit on the first differing byte).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn chacha20_block(key: &[u32; 8], counter: u32, nonce: &[u32; 3], out: &mut [u8; 64]) {
    #[inline(always)]
    fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]); s[d] = (s[d] ^ s[a]).rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]); s[b] = (s[b] ^ s[c]).rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]); s[d] = (s[d] ^ s[a]).rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]); s[b] = (s[b] ^ s[c]).rotate_left(7);
    }
    let init: [u32; 16] = [
        0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        counter, nonce[0], nonce[1], nonce[2],
    ];
    let mut s = init;
    for _ in 0..10 {
        qr(&mut s, 0, 4, 8, 12); qr(&mut s, 1, 5, 9, 13); qr(&mut s, 2, 6, 10, 14); qr(&mut s, 3, 7, 11, 15);
        qr(&mut s, 0, 5, 10, 15); qr(&mut s, 1, 6, 11, 12); qr(&mut s, 2, 7, 8, 13); qr(&mut s, 3, 4, 9, 14);
    }
    for i in 0..16 { out[i * 4..i * 4 + 4].copy_from_slice(&s[i].wrapping_add(init[i]).to_le_bytes()); }
}

fn chacha20_xor_scalar(key: &[u32; 8], nonce: &[u32; 3], counter0: u32, buf: &mut [u8]) {
    let mut ks = [0u8; 64];
    for (j, chunk) in buf.chunks_mut(64).enumerate() {
        chacha20_block(key, counter0.wrapping_add(j as u32), nonce, &mut ks);
        for (b, k) in chunk.iter_mut().zip(ks.iter()) { *b ^= k; }
    }
}

/// ChaCha20 on NEON: four blocks per pass, one block per vector lane (the state is 16
/// vectors, lane b = block counter0 + b). ~4x the scalar keystream rate on an M4 core.
#[cfg(target_arch = "aarch64")]
fn chacha20_xor(key: &[u32; 8], nonce: &[u32; 3], counter0: u32, buf: &mut [u8]) {
    use std::arch::aarch64::*;
    let quads = buf.len() / 256;
    unsafe {
        macro_rules! rotl { ($x:expr, $n:literal, $m:literal) => { vorrq_u32(vshlq_n_u32::<$n>($x), vshrq_n_u32::<$m>($x)) }; }
        macro_rules! qr { ($s:ident, $a:literal, $b:literal, $c:literal, $d:literal) => {
            $s[$a] = vaddq_u32($s[$a], $s[$b]); $s[$d] = rotl!(veorq_u32($s[$d], $s[$a]), 16, 16);
            $s[$c] = vaddq_u32($s[$c], $s[$d]); $s[$b] = rotl!(veorq_u32($s[$b], $s[$c]), 12, 20);
            $s[$a] = vaddq_u32($s[$a], $s[$b]); $s[$d] = rotl!(veorq_u32($s[$d], $s[$a]), 8, 24);
            $s[$c] = vaddq_u32($s[$c], $s[$d]); $s[$b] = rotl!(veorq_u32($s[$b], $s[$c]), 7, 25);
        }; }
        let consts = [0x61707865u32, 0x3320646e, 0x79622d32, 0x6b206574];
        for q in 0..quads {
            let ctr = counter0.wrapping_add((q * 4) as u32);
            let ctrs = [ctr, ctr.wrapping_add(1), ctr.wrapping_add(2), ctr.wrapping_add(3)];
            let mut init = [vdupq_n_u32(0); 16];
            for i in 0..4 { init[i] = vdupq_n_u32(consts[i]); }
            for i in 0..8 { init[4 + i] = vdupq_n_u32(key[i]); }
            init[12] = vld1q_u32(ctrs.as_ptr());
            for i in 0..3 { init[13 + i] = vdupq_n_u32(nonce[i]); }
            let mut x = init;
            for _ in 0..10 {
                qr!(x, 0, 4, 8, 12); qr!(x, 1, 5, 9, 13); qr!(x, 2, 6, 10, 14); qr!(x, 3, 7, 11, 15);
                qr!(x, 0, 5, 10, 15); qr!(x, 1, 6, 11, 12); qr!(x, 2, 7, 8, 13); qr!(x, 3, 4, 9, 14);
            }
            for i in 0..16 { x[i] = vaddq_u32(x[i], init[i]); }
            // 4x4 transposes: group g holds words 4g..4g+3 of all four blocks; after the
            // transpose, row b is those words of block b, XORed into the data in place.
            let p = buf.as_mut_ptr().add(q * 256);
            for g in 0..4 {
                let (a0, a1, a2, a3) = (x[4 * g], x[4 * g + 1], x[4 * g + 2], x[4 * g + 3]);
                let t0 = vreinterpretq_u64_u32(vtrn1q_u32(a0, a1));
                let t1 = vreinterpretq_u64_u32(vtrn2q_u32(a0, a1));
                let t2 = vreinterpretq_u64_u32(vtrn1q_u32(a2, a3));
                let t3 = vreinterpretq_u64_u32(vtrn2q_u32(a2, a3));
                let rows = [
                    vreinterpretq_u8_u64(vtrn1q_u64(t0, t2)),
                    vreinterpretq_u8_u64(vtrn1q_u64(t1, t3)),
                    vreinterpretq_u8_u64(vtrn2q_u64(t0, t2)),
                    vreinterpretq_u8_u64(vtrn2q_u64(t1, t3)),
                ];
                for (b, r) in rows.iter().enumerate() {
                    let d = p.add(b * 64 + g * 16);
                    vst1q_u8(d, veorq_u8(vld1q_u8(d), *r));
                }
            }
        }
    }
    let done = quads * 256;
    chacha20_xor_scalar(key, nonce, counter0.wrapping_add((quads * 4) as u32), &mut buf[done..]);
}

#[cfg(not(target_arch = "aarch64"))]
fn chacha20_xor(key: &[u32; 8], nonce: &[u32; 3], counter0: u32, buf: &mut [u8]) {
    chacha20_xor_scalar(key, nonce, counter0, buf)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn self_test() -> anyhow::Result<()> {
    // RFC 4231 test case 2.
    let t = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
    anyhow::ensure!(hex(&t) == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843", "HMAC-SHA256 vector failed");
    // RFC 8439 §2.3.2 block function vector.
    let key: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes([4 * i as u8, 4 * i as u8 + 1, 4 * i as u8 + 2, 4 * i as u8 + 3]));
    let nonce = [0x09000000u32, 0x4a000000, 0];
    let mut out = [0u8; 64];
    chacha20_block(&key, 1, &nonce, &mut out);
    anyhow::ensure!(hex(&out[..16]) == "10f1e7e4d13b5915500fdd1fa32071c4", "ChaCha20 vector failed: {}", hex(&out[..16]));
    // The NEON 4-block path must match the scalar reference byte for byte (incl. a tail).
    let mut v1 = vec![0x5au8; 1000];
    let mut v2 = v1.clone();
    chacha20_xor(&key, &nonce, 7, &mut v1);
    chacha20_xor_scalar(&key, &nonce, 7, &mut v2);
    anyhow::ensure!(v1 == v2, "NEON ChaCha20 disagrees with the scalar reference");
    Ok(())
}

// ---------------------------------------------------------------- transport helpers
fn read_full(s: &mut TcpStream, buf: &mut [u8], spin: bool) -> std::io::Result<()> {
    if !spin { return s.read_exact(buf); }
    let mut got = 0;
    while got < buf.len() {
        match s.read(&mut buf[got..]) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => got += n,
            Err(e) if e.kind() == ErrorKind::WouldBlock => std::hint::spin_loop(),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn recv_spin(s: &UdpSocket, buf: &mut [u8], spin: bool) -> std::io::Result<usize> {
    loop {
        match s.recv(buf) {
            Err(e) if spin && e.kind() == ErrorKind::WouldBlock => std::hint::spin_loop(),
            r => return r,
        }
    }
}

fn want_rt(rt: bool) -> bool {
    rt && fb_core::sched::set_realtime(1_000_000, 500_000, 900_000).is_ok()
}

/// Server-side handling of one request frame: verify the client tag, sign the reply.
fn serve_frame(key: &[u8], f: &mut [u8; FRAME], auth: bool) -> bool {
    if !auth { return true; }
    let ok = ct_eq(&hmac_sha256(key, &f[..PAYLOAD]), &f[PAYLOAD..]);
    f[0] ^= 0x80; // reply payload differs from the request
    let tag = hmac_sha256(key, &f[..PAYLOAD]);
    f[PAYLOAD..].copy_from_slice(&tag);
    ok
}

fn make_request(key: &[u8], i: u64, auth: bool) -> [u8; FRAME] {
    let mut f = [0u8; FRAME];
    f[..8].copy_from_slice(&i.to_le_bytes());
    for (j, b) in f[8..PAYLOAD].iter_mut().enumerate() { *b = (i as u8).wrapping_add(j as u8); }
    if auth { let t = hmac_sha256(key, &f[..PAYLOAD]); f[PAYLOAD..].copy_from_slice(&t); }
    f
}

fn check_reply(key: &[u8], req: &[u8; FRAME], rep: &[u8; FRAME], auth: bool) -> bool {
    if !auth { return rep == req; }
    rep[0] == req[0] ^ 0x80 && rep[1..PAYLOAD] == req[1..PAYLOAD] && ct_eq(&hmac_sha256(key, &rep[..PAYLOAD]), &rep[PAYLOAD..])
}

struct Rtt { lat: Summary, bad: usize, rt: bool }

fn tcp_rtt(iters: usize, auth: bool, spin: bool, rt: bool, port: u16) -> anyhow::Result<Rtt> {
    let key = b"frost-bridge-test-key-0123456789".to_vec();
    let lst = TcpListener::bind(("127.0.0.1", port))?;
    let addr = lst.local_addr()?;
    let k2 = key.clone();
    let srv = std::thread::spawn(move || -> anyhow::Result<usize> {
        want_rt(rt);
        let (mut s, _) = lst.accept()?;
        s.set_nodelay(true)?;
        s.set_nonblocking(spin)?;
        let mut bad = 0;
        let mut f = [0u8; FRAME];
        loop {
            match read_full(&mut s, &mut f, spin) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(bad),
                Err(e) => return Err(e.into()),
            }
            if !serve_frame(&k2, &mut f, auth) { bad += 1; }
            if spin { s.set_nonblocking(false)?; s.write_all(&f)?; s.set_nonblocking(true)?; } else { s.write_all(&f)?; }
        }
    });
    let granted = want_rt(rt);
    let mut c = TcpStream::connect(addr)?;
    c.set_nodelay(true)?;
    c.set_nonblocking(spin)?;
    let mut lat = Vec::with_capacity(iters);
    let mut bad = 0;
    let mut rep = [0u8; FRAME];
    for i in 0..iters + 500 {
        let req = make_request(&key, i as u64, auth);
        let t = now_ns();
        if spin { c.set_nonblocking(false)?; c.write_all(&req)?; c.set_nonblocking(true)?; } else { c.write_all(&req)?; }
        read_full(&mut c, &mut rep, spin)?;
        let dt = now_ns() - t;
        if !check_reply(&key, &req, &rep, auth) { bad += 1; }
        if i >= 500 { lat.push(dt); }
    }
    drop(c);
    bad += srv.join().map_err(|_| anyhow::anyhow!("server panicked"))??;
    Ok(Rtt { lat: Summary::of(&mut lat), bad, rt: granted })
}

fn udp_rtt(iters: usize, auth: bool, spin: bool, rt: bool) -> anyhow::Result<Rtt> {
    let key = b"frost-bridge-test-key-0123456789".to_vec();
    let srv_sock = UdpSocket::bind("127.0.0.1:0")?;
    let cli = UdpSocket::bind("127.0.0.1:0")?;
    let (sa, ca): (SocketAddr, SocketAddr) = (srv_sock.local_addr()?, cli.local_addr()?);
    srv_sock.connect(ca)?;
    cli.connect(sa)?;
    let k2 = key.clone();
    let total = iters + 500;
    let srv = std::thread::spawn(move || -> anyhow::Result<usize> {
        want_rt(rt);
        srv_sock.set_nonblocking(spin)?;
        if !spin { srv_sock.set_read_timeout(Some(Duration::from_secs(2)))?; }
        let mut bad = 0;
        let mut f = [0u8; FRAME];
        for _ in 0..total {
            let n = recv_spin(&srv_sock, &mut f, spin)?;
            if n != FRAME || !serve_frame(&k2, &mut f, auth) { bad += 1; }
            srv_sock.send(&f)?;
        }
        Ok(bad)
    });
    let granted = want_rt(rt);
    cli.set_nonblocking(spin)?;
    if !spin { cli.set_read_timeout(Some(Duration::from_secs(2)))?; }
    let mut lat = Vec::with_capacity(iters);
    let mut bad = 0;
    let mut rep = [0u8; FRAME];
    for i in 0..total {
        let req = make_request(&key, i as u64, auth);
        let t = now_ns();
        cli.send(&req)?;
        let n = recv_spin(&cli, &mut rep, spin)?;
        let dt = now_ns() - t;
        if n != FRAME || !check_reply(&key, &req, &rep, auth) { bad += 1; }
        if i >= 500 { lat.push(dt); }
    }
    bad += srv.join().map_err(|_| anyhow::anyhow!("server panicked"))??;
    Ok(Rtt { lat: Summary::of(&mut lat), bad, rt: granted })
}

// ---------------------------------------------------------------- bulk crypto
fn mbps(bytes: usize, ns: u64) -> f64 {
    bytes as f64 / (ns as f64 / 1e9) / 1e6
}

fn bulk(threads: usize) -> serde_json::Value {
    let len = 4 << 20;
    let key: [u32; 8] = std::array::from_fn(|i| 0x01020304u32.wrapping_mul(i as u32 + 1));
    let run = |nthreads: usize, f: &(dyn Fn(&mut [u8]) + Sync)| -> f64 {
        let mut bufs: Vec<Vec<u8>> = (0..nthreads).map(|t| vec![t as u8; len]).collect();
        let t0 = now_ns();
        std::thread::scope(|s| { for b in bufs.iter_mut() { s.spawn(move || { for _ in 0..4 { f(b) } }); } });
        mbps(len * 4 * nthreads, now_ns() - t0)
    };
    let sha = |b: &mut [u8]| { let d = Sha256::digest(&*b); b[0] ^= d[0]; };
    let cc = |b: &mut [u8]| chacha20_xor(&key, &[1, 2, 3], 0, b);
    let (sha1, shan) = (run(1, &sha), run(threads, &sha));
    let (cc1, ccn) = (run(1, &cc), run(threads, &cc));
    // Per-message HMAC sign rate (the per-packet cost on the hot path).
    let n = 200_000;
    let mut m = [7u8; PAYLOAD];
    let t0 = now_ns();
    for i in 0..n { m[0] = i as u8; let t = hmac_sha256(b"k", &m); m[1] = t[0]; }
    let hmac_ns = (now_ns() - t0) as f64 / n as f64;
    println!("bulk: SHA-256 {sha1:.0} MB/s (1 thread) / {shan:.0} MB/s ({threads} threads); ChaCha20 {cc1:.0} / {ccn:.0} MB/s; HMAC-SHA256(64 B) {hmac_ns:.0} ns/msg");
    serde_json::json!({"sha256_mbps_1t": sha1, "sha256_mbps_all": shan, "chacha20_mbps_1t": cc1, "chacha20_mbps_all": ccn,
        "hmac64_ns": hmac_ns, "threads": threads})
}

// ---------------------------------------------------------------- GPU batch-hash offload
fn gpu_offload() -> anyhow::Result<serde_json::Value> {
    let mut fb = fb_client::Frost::connect()?;
    let max = 65536usize;
    let msgs = fb.alloc::<u8>(max * PAYLOAD)?;
    let out = fb.alloc::<u8>(max * 32)?;
    for (i, b) in fb.view_mut::<u8>(msgs).iter_mut().enumerate() { *b = (i * 31 + 7) as u8; }
    let mut rows = Vec::new();
    for batch in [1usize, 64, 1024, 16384, 65536] {
        let job = |fb: &fb_client::Frost| fb.job("sha256_batch").arg(msgs).arg(out).grid(batch as u32).param(batch as u32).param(PAYLOAD as u32).param(PAYLOAD as u32);
        fb.run(job(&fb))?;
        let mut g = Vec::new();
        for _ in 0..20 { let t = now_ns(); fb.run(job(&fb))?; g.push(now_ns() - t); }
        let gs = Summary::of(&mut g);
        let m = fb.view_mut::<u8>(msgs);
        let o = fb.view_mut::<u8>(out);
        let t = now_ns();
        let mut bad = 0;
        for i in 0..batch { if Sha256::digest(&m[i * PAYLOAD..(i + 1) * PAYLOAD]).as_slice() != &o[i * 32..i * 32 + 32] { bad += 1; } }
        let cpu_ns = now_ns() - t;
        println!("gpu batch sha256 x{batch:>6}: GPU p50 {:>8.1} us   CPU 1-thread {:>8.1} us   {}  mismatches={bad}",
            gs.p50 as f64 / 1e3, cpu_ns as f64 / 1e3, if (gs.p50 as f64) < cpu_ns as f64 { "GPU wins" } else { "CPU wins" });
        rows.push(serde_json::json!({"batch": batch, "gpu_p50_us": gs.p50 as f64 / 1e3, "cpu1_us": cpu_ns as f64 / 1e3, "mismatches": bad}));
        anyhow::ensure!(bad == 0, "GPU digests mismatch at batch {batch}");
    }
    Ok(serde_json::Value::Array(rows))
}

fn external(target: &str) -> serde_json::Value {
    let addr: SocketAddr = match target.parse() { Ok(a) => a, Err(e) => return serde_json::json!({"target": target, "error": e.to_string()}) };
    let mut ms = Vec::new();
    for _ in 0..5 {
        let t = now_ns();
        match TcpStream::connect_timeout(&addr, Duration::from_secs(2)) {
            Ok(_) => ms.push((now_ns() - t) as f64 / 1e6),
            Err(e) => { println!("external connect {target}: {e}"); return serde_json::json!({"target": target, "error": e.to_string()}); }
        }
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("external TCP connect {target}: min {:.2} ms, median {:.2} ms", ms[0], ms[2]);
    serde_json::json!({"target": target, "connect_ms_min": ms[0], "connect_ms_median": ms[2]})
}

/// Which socket types a security tool could open here: raw IP (scanners, custom
/// packets), unprivileged ICMP "ping" sockets, and AF_PACKET (capture). Raw and packet
/// sockets need CAP_NET_RAW in the network namespace's owning user namespace, so they
/// are expected to fail for an unprivileged process and for every capsule.
fn socket_caps() -> serde_json::Value {
    let try_sock = |domain: i32, ty: i32, proto: i32| -> Result<(), String> {
        let fd = unsafe { libc::socket(domain, ty, proto) };
        if fd < 0 { return Err(std::io::Error::last_os_error().to_string()); }
        unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
        unsafe { libc::close(fd) };
        Ok(())
    };
    let show = |r: &Result<(), String>| match r { Ok(()) => "ok".to_string(), Err(e) => e.clone() };
    let raw = try_sock(libc::AF_INET, libc::SOCK_RAW, libc::IPPROTO_TCP);
    let ping = try_sock(libc::AF_INET, libc::SOCK_DGRAM, libc::IPPROTO_ICMP);
    #[cfg(target_os = "linux")]
    let packet = try_sock(libc::AF_PACKET, libc::SOCK_RAW, (libc::ETH_P_ALL as u16).to_be() as i32);
    #[cfg(not(target_os = "linux"))]
    let packet: Result<(), String> = Err("not supported on this OS (use BPF)".into());
    println!("sockets: raw IPv4 = {}; ICMP ping socket = {}; AF_PACKET = {}", show(&raw), show(&ping), show(&packet));
    // Raw sockets the broker opened for us (manifest sandbox.raw_sockets).
    let brokered: Vec<String> = std::env::var(fb_core::proto::ENV_RAW_FDS).unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(String::from).collect();
    if !brokered.is_empty() {
        println!("sockets: broker-granted raw sockets: {}", brokered.join(" "));
    }
    serde_json::json!({"raw_ip": show(&raw), "icmp_ping": show(&ping), "af_packet": show(&packet), "brokered": brokered})
}

fn main() -> anyhow::Result<()> {
    let iters: usize = workloads::arg("--iters", 20000);
    let rt = workloads::flag("--rt");
    let ext: String = workloads::arg("--external", String::new());
    let expect_sealed = workloads::flag("--expect-sealed");
    // Fixed loopback server port, for capsules with a TCP port allowlist (0 = ephemeral).
    let tcp_port: u16 = workloads::arg("--tcp-port", 0);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    self_test()?;
    println!("crypto self-test: HMAC-SHA256 (RFC 4231), ChaCha20 (RFC 8439) and NEON ChaCha20 == scalar: ok");
    let under_frostd = std::env::var(fb_core::proto::ENV_CTL_FD).is_ok();
    let mut res = serde_json::Map::new();
    res.insert("under_frostd".into(), under_frostd.into());

    // Loopback request/response, every combination that matters for a latency budget.
    let mut net = serde_json::Map::new();
    let mut net_err = None;
    for (proto, auth, spin) in [("tcp", false, false), ("tcp", true, false), ("tcp", true, true), ("udp", false, false), ("udp", true, false), ("udp", true, true)] {
        let label = format!("{proto}_{}_{}", if auth { "auth" } else { "plain" }, if spin { "spin" } else { "block" });
        // Client runs on its own thread so the real-time grant dies with it (a spinning RT
        // main thread would later trip RLIMIT_RTTIME in the bulk/GPU phases and be killed).
        let r = std::thread::spawn(move || if proto == "tcp" { tcp_rtt(iters, auth, spin, rt, tcp_port) } else { udp_rtt(iters, auth, spin, rt) })
            .join().map_err(|_| anyhow::anyhow!("client thread panicked")).and_then(|r| r);
        match r {
            Ok(r) => {
                println!("{label:>16} RTT{}: {}  bad={}", if r.rt { " [rt]" } else { "" }, r.lat, r.bad);
                net.insert(label, serde_json::json!({"rtt": workloads::summary_json(&r.lat), "bad": r.bad, "realtime": r.rt}));
                anyhow::ensure!(r.bad == 0, "{proto} integrity failures");
            }
            Err(e) => {
                println!("{label:>16}: unavailable: {e}");
                net.insert(label, serde_json::json!({"error": e.to_string()}));
                net_err.get_or_insert(e.to_string());
            }
        }
    }
    res.insert("loopback".into(), serde_json::Value::Object(net));
    res.insert("sockets".into(), socket_caps());
    if !ext.is_empty() { res.insert("external".into(), external(&ext)); }

    if expect_sealed {
        // Sealed capsule: neither loopback servers nor outbound connections may work.
        let outbound = TcpStream::connect_timeout(&"1.1.1.1:443".parse()?, Duration::from_secs(2));
        let udp_out = UdpSocket::bind("0.0.0.0:0").and_then(|s| s.send_to(b"x", "1.1.1.1:53"));
        let sealed = net_err.is_some() && outbound.is_err() && udp_out.is_err();
        println!("sealed: loopback={:?} tcp-out={:?} udp-out={:?} => {}", net_err, outbound.err().map(|e| e.to_string()),
            udp_out.err().map(|e| e.to_string()), if sealed { "ISOLATED" } else { "LEAK" });
        res.insert("sealed".into(), sealed.into());
        workloads::result(serde_json::json!({ "net_crypto": res }));
        anyhow::ensure!(sealed, "network = false capsule could still use the network");
        return Ok(());
    }

    res.insert("bulk".into(), bulk(threads));
    if under_frostd {
        match gpu_offload() {
            Ok(v) => { res.insert("gpu_offload".into(), v); }
            Err(e) => { println!("gpu offload: {e}"); res.insert("gpu_offload".into(), serde_json::json!({"error": e.to_string()})); }
        }
    }
    res.insert("rt_demotions".into(), fb_core::sched::rt_demotions().into());
    if fb_core::sched::rt_demotions() > 0 {
        println!("real-time demotions (RLIMIT_RTTIME soft limit, thread kept running): {}", fb_core::sched::rt_demotions());
    }
    workloads::result(serde_json::json!({ "net_crypto": res }));
    if let Some(e) = net_err { anyhow::bail!("loopback networking failed: {e}"); }
    Ok(())
}
