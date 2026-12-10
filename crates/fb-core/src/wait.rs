//! Cross-process futex-style waiting on a 32-bit word in shared memory.
//!
//! * **macOS**: `os_sync_wait_on_address` (macOS 14.4+) with the SHARED flag.
//! * **Linux**: a *shared* (non-`FUTEX_PRIVATE`) futex, keyed by the backing page, so it
//!   works across processes that map the same memfd/tmpfs page (the arena control page and
//!   the daemon bell page). Doorbells are never placed in GPU (dma-buf) memory, whose
//!   PFN-mapped pages can't key a futex.
//!
//! Used so a capsule can park while its GPU job runs instead of burning a core.

use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(target_os = "macos")]
mod imp {
    use std::sync::atomic::AtomicU32;
    const OS_SYNC_WAIT_ON_ADDRESS_SHARED: u32 = 1;
    const OS_SYNC_WAKE_BY_ADDRESS_SHARED: u32 = 1;
    const OS_CLOCK_MACH_ABSOLUTE_TIME: u32 = 32;

    extern "C" {
        fn os_sync_wait_on_address_with_timeout(
            addr: *mut libc::c_void,
            value: u64,
            size: usize,
            flags: u32,
            clockid: u32,
            timeout_ns: u64,
        ) -> libc::c_int;
        fn os_sync_wake_by_address_all(addr: *mut libc::c_void, size: usize, flags: u32) -> libc::c_int;
    }

    pub fn wait_raw(a: &AtomicU32, expected: u32, timeout_ns: u64) {
        unsafe {
            os_sync_wait_on_address_with_timeout(
                a.as_ptr() as *mut _,
                expected as u64,
                4,
                OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                OS_CLOCK_MACH_ABSOLUTE_TIME,
                timeout_ns.max(1),
            );
        }
    }

    pub fn wake_all(a: &AtomicU32) {
        unsafe {
            os_sync_wake_by_address_all(a.as_ptr() as *mut _, 4, OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        }
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::sync::atomic::AtomicU32;
    const FUTEX_WAIT: libc::c_int = 0;
    const FUTEX_WAKE: libc::c_int = 1;

    pub fn wait_raw(a: &AtomicU32, expected: u32, timeout_ns: u64) {
        let t = timeout_ns.max(1);
        let ts = libc::timespec { tv_sec: (t / 1_000_000_000) as libc::time_t, tv_nsec: (t % 1_000_000_000) as libc::c_long };
        let r = unsafe {
            libc::syscall(libc::SYS_futex, a.as_ptr(), FUTEX_WAIT, expected, &ts as *const libc::timespec, 0usize, 0u32)
        };
        if r < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EFAULT) {
            // Not futex-able memory (shouldn't happen: bells live in memfd pages). Don't spin.
            std::thread::sleep(std::time::Duration::from_nanos(t.min(50_000)));
        }
    }

    pub fn wake_all(a: &AtomicU32) {
        unsafe {
            libc::syscall(libc::SYS_futex, a.as_ptr(), FUTEX_WAKE, i32::MAX, 0usize, 0usize, 0u32);
        }
    }
}

/// Block while `*a == expected`, for at most `timeout_ns`. Spurious wakeups possible.
pub fn wait(a: &AtomicU32, expected: u32, timeout_ns: u64) {
    if a.load(Ordering::Acquire) != expected {
        return;
    }
    imp::wait_raw(a, expected, timeout_ns);
}

pub use imp::wake_all;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    #[test]
    fn wake_unblocks_waiter() {
        let a = Arc::new(AtomicU32::new(0));
        let b = a.clone();
        let t = std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            while b.load(Ordering::Acquire) == 0 {
                wait(&b, 0, 5_000_000_000);
            }
            t0.elapsed()
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        a.store(1, Ordering::Release);
        wake_all(&a);
        let el = t.join().unwrap();
        assert!(el < std::time::Duration::from_secs(1), "{el:?}");
    }
}
