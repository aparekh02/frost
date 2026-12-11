//! Isolation probe: reports what the capsule can and cannot do.
use std::io::Write;
use std::net::TcpStream;
use std::time::Duration;

#[cfg(target_os = "macos")]
extern "C" {
    fn qos_class_self() -> u32;
}

// Host paths outside the capsule root: a world-readable shared dir, the users' homes, a
// world-writable temp dir.
#[cfg(target_os = "macos")]
const SHARED: &str = "/Users/Shared";
#[cfg(target_os = "macos")]
const HOMES: &str = "/Users";
#[cfg(target_os = "macos")]
const ESCAPE: &str = "/private/tmp/fb-probe-escape";
#[cfg(not(target_os = "macos"))]
const SHARED: &str = "/usr/share";
#[cfg(not(target_os = "macos"))]
const HOMES: &str = "/home";
#[cfg(not(target_os = "macos"))]
const ESCAPE: &str = "/tmp/fb-probe-escape";

fn main() {
    let home_ssh = SHARED; // world-readable dir outside the capsule root
    let can = |r: bool| if r { "ALLOWED" } else { "denied" };
    let read_etc = std::fs::read("/etc/hosts").is_ok();
    let list_shared = std::fs::read_dir(home_ssh).is_ok();
    let user_home = std::env::var("FROST_REAL_HOME").unwrap_or_else(|_| HOMES.into());
    let list_home = std::fs::read_dir(&user_home).is_ok();
    let write_tmp = std::fs::File::create(ESCAPE).and_then(|mut f| f.write_all(b"x")).is_ok();
    let write_root = std::fs::write("inside.txt", b"ok").is_ok();
    let net = TcpStream::connect_timeout(&"1.1.1.1:443".parse().unwrap(), Duration::from_millis(500)).is_ok();
    let fork = unsafe {
        let p = libc::fork();
        if p == 0 {
            libc::_exit(0);
        }
        if p > 0 {
            libc::waitpid(p, std::ptr::null_mut(), 0);
        }
        p > 0
    };
    let exec = std::process::Command::new("/bin/ls").output().is_ok();
    // macOS: the QoS class; Linux: the nice value (the core class is applied as affinity +
    // nice there, see fb-capsule).
    #[cfg(target_os = "macos")]
    let qos = unsafe { qos_class_self() } as i64;
    #[cfg(not(target_os = "macos"))]
    let qos = fb_core::sched::current_nice() as i64;
    let mut cpus = std::collections::BTreeSet::new();
    let t0 = std::time::Instant::now();
    let mut x = 0u64;
    while t0.elapsed() < Duration::from_millis(200) {
        for i in 0..10000 { x = x.wrapping_mul(6364136223846793005).wrapping_add(i); }
        cpus.insert(fb_core::sched::current_cpu());
    }
    std::hint::black_box(x);
    let fds_ok = std::env::var("FROST_CTL_FD").is_ok();
    let gpu = fb_client::Frost::connect().map(|f| f.gpu_name.clone());
    println!("read /etc/hosts:   {}", can(read_etc));
    println!("list {SHARED:<13}{}", can(list_shared));
    println!("write {ESCAPE}: {}", can(write_tmp));
    println!("write capsule root:{}", can(write_root));
    println!("network egress:    {}", can(net));
    println!("fork:              {}", can(fork));
    println!("exec /bin/ls:      {}", can(exec));
    workloads::result(serde_json::json!({
        "probe": true, "read_etc": read_etc, "list_shared": list_shared, "list_home": list_home,
        "write_tmp": write_tmp, "write_root": write_root, "network": net, "fork": fork, "exec": exec,
        "qos": qos, "nice": qos, "cpus": cpus, "fds": fds_ok, "gpu": gpu.ok(),
    }));
}
