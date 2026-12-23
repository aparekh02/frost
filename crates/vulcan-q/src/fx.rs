//! A fast non-cryptographic hasher for the internal tables.
//!
//! Rust's default `HashMap` hashes with SipHash-1-3, which is chosen to resist
//! hash-flooding from untrusted input. None of this crate's tables take untrusted keys —
//! they are keyed on node identities and amplitude ids that the engine itself produced —
//! and they are hit hundreds of millions of times in a single circuit (655,300,853 unique
//! table hits were measured on one 601,076-gate oracle replay). SipHash's per-lookup cost
//! is a large share of the engine's total work there.
//!
//! This is the `rustc`-derived "FxHash": one multiply and one rotate per word. It has no
//! collision-resistance claims, which is exactly the right trade for a private table.

use std::hash::{BuildHasherDefault, Hasher};

/// `0x517cc1b727220a95` is the 64-bit constant `rustc` uses: the fractional bits of the
/// golden ratio, which spreads low-entropy inputs (small sequential ids, as here) well.
const SEED: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.hash = (self.hash.rotate_left(5) ^ w).wrapping_mul(SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // Consume whole words where possible; the tails are rare in our key types.
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_ne_bytes(c.try_into().expect("chunk is 8 bytes")));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_ne_bytes(buf));
        }
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(n as u64)
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.add(n as u64)
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.add(n)
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64)
    }
    #[inline]
    fn write_i128(&mut self, n: i128) {
        self.add(n as u64);
        self.add((n >> 64) as u64);
    }
    #[inline]
    fn write_i32(&mut self, n: i32) {
        self.add(n as u64)
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;
pub type FxHashSet<K> = std::collections::HashSet<K, FxBuildHasher>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::Hash;

    fn h<T: Hash>(v: &T) -> u64 {
        let mut s = FxHasher::default();
        v.hash(&mut s);
        s.finish()
    }

    #[test]
    fn equal_keys_hash_equally_and_different_ones_mostly_do_not() {
        assert_eq!(h(&(1u32, 2u32, 3u32)), h(&(1u32, 2u32, 3u32)));
        // Sequential ids, the realistic key shape here, must not collide in bulk.
        let mut seen = FxHashSet::default();
        for i in 0..100_000u32 {
            seen.insert(h(&(i, i.wrapping_mul(7), 0u32)));
        }
        assert!(seen.len() > 99_000, "too many collisions: {} of 100000", seen.len());
    }

    #[test]
    fn the_map_type_behaves_like_a_hashmap() {
        let mut m: FxHashMap<u32, u32> = FxHashMap::default();
        for i in 0..1000 {
            m.insert(i, i * 2);
        }
        assert_eq!(m.len(), 1000);
        for i in 0..1000 {
            assert_eq!(m.get(&i), Some(&(i * 2)));
        }
        assert_eq!(m.get(&1000), None);
    }
}
