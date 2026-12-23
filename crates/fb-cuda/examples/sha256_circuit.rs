//! A verified reversible (quantum) SHA-256 circuit emitter.
//!
//!     cargo run -p fb-cuda --release --example sha256_circuit
//!     cargo run -p fb-cuda --release --example sha256_circuit -- --dump /tmp/oracle.gates
//!
//! The emitter produces a gate list over a flat array of qubit indices using ONLY
//! `X`, `CX` (CNOT) and `CCX` (Toffoli). Everything is classically simulable bit-by-bit
//! (`X` flips, `CX` is `b ^= a`, `CCX` is `c ^= a & b`), which is what the verification
//! at the bottom of this file does: it replays the emitted stream and compares the
//! resulting register contents against known SHA-256 / double-SHA-256 digests.
//!
//! # Construction
//!
//! * 32-bit modular addition is the Cuccaro-Draper-Kutin-Moulton (CDKM) ripple-carry
//!   adder built from MAJ/UMA blocks: one clean ancilla carry bit, the addend `a` is
//!   restored, and it costs exactly `2n = 64` Toffoli and `4n = 128` CNOT per add.
//!   No lookup tables, no classical shortcuts.
//! * `Ch` and `Maj` are computed into a scratch word with 32 Toffoli each and
//!   uncomputed with the exact reverse sequence.
//! * `Sigma0/Sigma1/sigma0/sigma1` are pure CNOT fan-in into a scratch word.
//! * The round constants `K[t]` are added with the same CDKM adder, with the constant
//!   loaded into the scratch word by X gates and unloaded afterwards (the adder
//!   restores it), so a constant add also costs 64 Toffoli. See the note on gate
//!   counts at the end of `main`.
//!
//! # Register layout (per `Circuit::qubits`)
//!
//! Qubits are allocated contiguously, 32 to a word, bit 0 = LSB.
//!
//! * chaining state words: 8 per live state register (H0 constants, one per block output)
//! * message schedule window: 16 words (512 qubits) per compressed block, expanded in place
//! * ancillas: one 32-qubit scratch word + one carry bit = 33 qubits, shared by the
//!   whole circuit and required to be |0> at every checkpoint.
//!
//! # Dump format (`--dump <path>`)
//!
//! Plain text, one op per line, qubit indices are decimal into the flat register:
//!
//! ```text
//! # qubits <n>
//! # ancillas <i> <j> ...        (qubits that must be |0> at the end)
//! # digest <w0> .. <w7>         (base index of each big-endian digest word; bit 0 = LSB)
//! X a
//! CX a b                        b ^= a
//! CCX a b c                     c ^= a & b
//! ```

use std::fmt::Write as _;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Gate stream
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    X(u32),
    CX(u32, u32),
    CCX(u32, u32, u32),
}

/// A checkpoint asserts that every ancilla qubit is back to |0> after `at` ops.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub at: usize,
    pub label: String,
}

pub struct Circuit {
    pub ops: Vec<Op>,
    pub qubits: usize,
    /// Qubits that must hold |0> at every checkpoint and at the end of the circuit.
    pub ancillas: Vec<u32>,
    pub checkpoints: Vec<Checkpoint>,
    /// Where the final digest lives, as 8 word base indices (big-endian word order).
    pub digest: [u32; 8],
    /// Human-readable register accounting.
    pub layout: Vec<(String, usize)>,
}

impl Circuit {
    pub fn counts(&self) -> (usize, usize, usize) {
        let mut x = 0;
        let mut cx = 0;
        let mut ccx = 0;
        for op in &self.ops {
            match op {
                Op::X(_) => x += 1,
                Op::CX(..) => cx += 1,
                Op::CCX(..) => ccx += 1,
            }
        }
        (x, cx, ccx)
    }

    pub fn dump(&self) -> String {
        let mut s = String::with_capacity(self.ops.len() * 16);
        let _ = writeln!(s, "# qubits {}", self.qubits);
        let _ = write!(s, "# ancillas");
        for a in &self.ancillas {
            let _ = write!(s, " {a}");
        }
        s.push('\n');
        let _ = write!(s, "# digest");
        for d in &self.digest {
            let _ = write!(s, " {d}");
        }
        s.push('\n');
        for op in &self.ops {
            match *op {
                Op::X(a) => {
                    let _ = writeln!(s, "X {a}");
                }
                Op::CX(a, b) => {
                    let _ = writeln!(s, "CX {a} {b}");
                }
                Op::CCX(a, b, c) => {
                    let _ = writeln!(s, "CCX {a} {b} {c}");
                }
            }
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Classical bit-level simulator
// ---------------------------------------------------------------------------

/// Replays the gate stream on a `Vec<bool>` register that starts all-|0>.
/// Returns the final register plus any checkpoint violations.
pub fn simulate(circ: &Circuit) -> (Vec<bool>, Vec<String>) {
    let mut reg = vec![false; circ.qubits];
    let mut bad = Vec::new();
    let mut next_cp = 0usize;
    for (i, op) in circ.ops.iter().enumerate() {
        // Checkpoints are recorded as "after `at` ops have run".
        while next_cp < circ.checkpoints.len() && circ.checkpoints[next_cp].at == i {
            check_ancillas(circ, &reg, next_cp, &mut bad);
            next_cp += 1;
        }
        match *op {
            Op::X(a) => reg[a as usize] = !reg[a as usize],
            Op::CX(a, b) => reg[b as usize] ^= reg[a as usize],
            Op::CCX(a, b, c) => {
                let v = reg[a as usize] & reg[b as usize];
                reg[c as usize] ^= v;
            }
        }
    }
    while next_cp < circ.checkpoints.len() {
        check_ancillas(circ, &reg, next_cp, &mut bad);
        next_cp += 1;
    }
    (reg, bad)
}

fn check_ancillas(circ: &Circuit, reg: &[bool], cp: usize, bad: &mut Vec<String>) {
    let dirty: Vec<u32> = circ.ancillas.iter().copied().filter(|&q| reg[q as usize]).collect();
    if !dirty.is_empty() {
        bad.push(format!("{}: ancillas not |0>: {:?}", circ.checkpoints[cp].label, dirty));
    }
}

fn read_word(reg: &[bool], base: u32) -> u32 {
    let mut v = 0u32;
    for i in 0..32 {
        if reg[(base + i) as usize] {
            v |= 1 << i;
        }
    }
    v
}

fn digest_hex(reg: &[bool], words: &[u32; 8]) -> String {
    let mut s = String::new();
    for w in words {
        let _ = write!(s, "{:08x}", read_word(reg, *w));
    }
    s
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

/// A 32-bit word of qubits: bit `i` (LSB = 0) lives at index `base + i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word(u32);

impl Word {
    #[inline]
    fn bit(self, i: u32) -> u32 {
        self.0 + i
    }
}

pub enum WordSrc {
    Const(u32),
    Reg(Word),
}

pub struct Builder {
    ops: Vec<Op>,
    next: u32,
    checkpoints: Vec<Checkpoint>,
    /// Scratch word, must be |0> outside of a single sub-step.
    tmp: Word,
    /// Adder carry ancilla, must be |0> outside of a single add.
    carry: u32,
    layout: Vec<(String, usize)>,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

impl Builder {
    pub fn new() -> Self {
        let mut b = Builder {
            ops: Vec::new(),
            next: 0,
            checkpoints: Vec::new(),
            tmp: Word(0),
            carry: 0,
            layout: Vec::new(),
        };
        b.tmp = b.alloc_word();
        b.carry = b.alloc_bit();
        b.layout.push(("ancilla scratch word + adder carry".into(), 33));
        b
    }

    fn alloc_word(&mut self) -> Word {
        let w = Word(self.next);
        self.next += 32;
        w
    }

    fn alloc_bit(&mut self) -> u32 {
        let b = self.next;
        self.next += 1;
        b
    }

    // --- primitive gates -------------------------------------------------

    #[inline]
    fn x(&mut self, a: u32) {
        self.ops.push(Op::X(a));
    }

    #[inline]
    fn cx(&mut self, a: u32, b: u32) {
        debug_assert_ne!(a, b);
        self.ops.push(Op::CX(a, b));
    }

    #[inline]
    fn ccx(&mut self, a: u32, b: u32, c: u32) {
        debug_assert!(a != b && b != c && a != c);
        self.ops.push(Op::CCX(a, b, c));
    }

    fn checkpoint(&mut self, label: impl Into<String>) {
        self.checkpoints.push(Checkpoint { at: self.ops.len(), label: label.into() });
    }

    // --- word helpers ----------------------------------------------------

    /// `dst ^= src`
    fn xor_word(&mut self, src: Word, dst: Word) {
        for i in 0..32 {
            self.cx(src.bit(i), dst.bit(i));
        }
    }

    /// `dst ^= ROTR(src, r)`
    fn xor_rotr(&mut self, src: Word, r: u32, dst: Word) {
        for i in 0..32 {
            self.cx(src.bit((i + r) % 32), dst.bit(i));
        }
    }

    /// `dst ^= SHR(src, s)`
    fn xor_shr(&mut self, src: Word, s: u32, dst: Word) {
        for i in 0..(32 - s) {
            self.cx(src.bit(i + s), dst.bit(i));
        }
    }

    /// Flip the bits of `w` that are set in `k` (load/unload a classical constant).
    fn xor_const(&mut self, w: Word, k: u32) {
        for i in 0..32 {
            if (k >> i) & 1 == 1 {
                self.x(w.bit(i));
            }
        }
    }

    // --- CDKM ripple-carry adder ----------------------------------------
    //
    // MAJ(x,y,z): x=carry_in, y=b_i, z=a_i
    //   -> x = c^a, y = b^a, z = maj(a,b,c) = carry_out
    // UMA(x,y,z): inverse of the majority plus the sum bit
    //   -> x = c (restored), y = a^b^c (sum), z = a (restored)

    fn maj(&mut self, x: u32, y: u32, z: u32) {
        self.cx(z, y);
        self.cx(z, x);
        self.ccx(x, y, z);
    }

    fn uma(&mut self, x: u32, y: u32, z: u32) {
        self.ccx(x, y, z);
        self.cx(z, x);
        self.cx(x, y);
    }

    /// `b += a mod 2^32`. `a` is restored; uses one clean ancilla carry bit.
    /// Exactly 64 CCX and 128 CX.
    fn add(&mut self, a: Word, b: Word) {
        assert_ne!(a, b, "CDKM adder operands must be distinct registers");
        let c = self.carry;
        self.maj(c, b.bit(0), a.bit(0));
        for i in 1..32 {
            self.maj(a.bit(i - 1), b.bit(i), a.bit(i));
        }
        // The carry out of bit 31 is discarded: this is addition mod 2^32.
        for i in (1..32).rev() {
            self.uma(a.bit(i - 1), b.bit(i), a.bit(i));
        }
        self.uma(c, b.bit(0), a.bit(0));
    }

    /// `b += k mod 2^32` for a classical constant `k`, via the scratch word.
    fn add_const(&mut self, b: Word, k: u32) {
        let t = self.tmp;
        self.xor_const(t, k);
        self.add(t, b);
        self.xor_const(t, k); // the adder restored `t == k`, so this clears it
    }

    // --- Ch / Maj --------------------------------------------------------

    /// `tmp ^= Ch(e,f,g)` with `Ch = g ^ (e & (f ^ g))`.
    /// Self-inverse as a whole sequence when replayed in reverse; `f` is restored.
    /// 32 CCX, 96 CX.
    fn ch_into_tmp(&mut self, e: Word, f: Word, g: Word, undo: bool) {
        let t = self.tmp;
        if !undo {
            for i in 0..32 {
                self.cx(g.bit(i), f.bit(i));
            }
            for i in 0..32 {
                self.ccx(e.bit(i), f.bit(i), t.bit(i));
            }
            for i in 0..32 {
                self.cx(g.bit(i), f.bit(i));
            }
            for i in 0..32 {
                self.cx(g.bit(i), t.bit(i));
            }
        } else {
            for i in (0..32).rev() {
                self.cx(g.bit(i), t.bit(i));
            }
            for i in (0..32).rev() {
                self.cx(g.bit(i), f.bit(i));
            }
            for i in (0..32).rev() {
                self.ccx(e.bit(i), f.bit(i), t.bit(i));
            }
            for i in (0..32).rev() {
                self.cx(g.bit(i), f.bit(i));
            }
        }
    }

    /// `tmp ^= Maj(a,b,c)` with `Maj = c ^ ((a ^ c) & (b ^ c))`.
    /// `a` and `b` are restored. 32 CCX, 160 CX.
    fn maj_into_tmp(&mut self, a: Word, b: Word, c: Word, undo: bool) {
        let t = self.tmp;
        if !undo {
            for i in 0..32 {
                self.cx(c.bit(i), a.bit(i));
            }
            for i in 0..32 {
                self.cx(c.bit(i), b.bit(i));
            }
            for i in 0..32 {
                self.ccx(a.bit(i), b.bit(i), t.bit(i));
            }
            for i in 0..32 {
                self.cx(c.bit(i), b.bit(i));
            }
            for i in 0..32 {
                self.cx(c.bit(i), a.bit(i));
            }
            for i in 0..32 {
                self.cx(c.bit(i), t.bit(i));
            }
        } else {
            for i in (0..32).rev() {
                self.cx(c.bit(i), t.bit(i));
            }
            for i in (0..32).rev() {
                self.cx(c.bit(i), a.bit(i));
            }
            for i in (0..32).rev() {
                self.cx(c.bit(i), b.bit(i));
            }
            for i in (0..32).rev() {
                self.ccx(a.bit(i), b.bit(i), t.bit(i));
            }
            for i in (0..32).rev() {
                self.cx(c.bit(i), b.bit(i));
            }
            for i in (0..32).rev() {
                self.cx(c.bit(i), a.bit(i));
            }
        }
    }

    // --- sigma functions (pure CNOT) -------------------------------------

    fn big_sigma1(&mut self, e: Word) {
        let t = self.tmp;
        self.xor_rotr(e, 6, t);
        self.xor_rotr(e, 11, t);
        self.xor_rotr(e, 25, t);
    }

    fn big_sigma0(&mut self, a: Word) {
        let t = self.tmp;
        self.xor_rotr(a, 2, t);
        self.xor_rotr(a, 13, t);
        self.xor_rotr(a, 22, t);
    }

    fn small_sigma0(&mut self, w: Word) {
        let t = self.tmp;
        self.xor_rotr(w, 7, t);
        self.xor_rotr(w, 18, t);
        self.xor_shr(w, 3, t);
    }

    fn small_sigma1(&mut self, w: Word) {
        let t = self.tmp;
        self.xor_rotr(w, 17, t);
        self.xor_rotr(w, 19, t);
        self.xor_shr(w, 10, t);
    }

    // --- message schedule -------------------------------------------------

    /// In-place expansion of the 16-word rolling window:
    /// `W[t] = sigma1(W[t-2]) + W[t-7] + sigma0(W[t-15]) + W[t-16]`,
    /// written over the slot that holds `W[t-16]`.
    fn schedule_step(&mut self, w: &[Word; 16], t: usize) {
        let dst = w[t % 16];
        let s15 = w[(t - 15) % 16];
        let s7 = w[(t - 7) % 16];
        let s2 = w[(t - 2) % 16];

        self.small_sigma0(s15);
        self.add(self.tmp, dst);
        self.small_sigma0(s15); // uncompute (all CNOT, self-inverse)

        self.add(s7, dst);

        self.small_sigma1(s2);
        self.add(self.tmp, dst);
        self.small_sigma1(s2);
    }

    // --- round ------------------------------------------------------------

    /// One SHA-256 round on the working-variable register pointers `p = [a..h]`.
    /// Returns the rotated pointer array.
    fn round(&mut self, p: [Word; 8], wt: Word, kt: u32) -> [Word; 8] {
        let [a, b, c, d, e, f, g, h] = p;

        // h += Sigma1(e)
        self.big_sigma1(e);
        self.add(self.tmp, h);
        self.big_sigma1(e);

        // h += Ch(e,f,g)
        self.ch_into_tmp(e, f, g, false);
        self.add(self.tmp, h);
        self.ch_into_tmp(e, f, g, true);

        // h += K[t]
        self.add_const(h, kt);

        // h += W[t]   -> h now holds T1
        self.add(wt, h);

        // d += T1     -> d becomes the new e
        self.add(h, d);

        // h += Sigma0(a)
        self.big_sigma0(a);
        self.add(self.tmp, h);
        self.big_sigma0(a);

        // h += Maj(a,b,c)  -> h now holds T1 + T2, the new a
        self.maj_into_tmp(a, b, c, false);
        self.add(self.tmp, h);
        self.maj_into_tmp(a, b, c, true);

        // Relabel: new (a,b,c,d,e,f,g,h) = (h, a, b, c, d, e, f, g).
        [h, a, b, c, d, e, f, g]
    }

    // --- compression ------------------------------------------------------

    /// One SHA-256 compression. Allocates a fresh 8-word output state register,
    /// copies `s_in` into it, runs 64 rounds against the schedule window `w`
    /// (expanded in place), then adds `s_in` back in. `s_in` is left untouched;
    /// `w` is left holding `W[48..64]`.
    fn compress(&mut self, s_in: [Word; 8], w: &[Word; 16], tag: &str) -> [Word; 8] {
        let mut s_out = [Word(0); 8];
        for j in 0..8 {
            s_out[j] = self.alloc_word();
        }
        self.layout.push((format!("{tag}: chaining state out (8 words)"), 256));

        for j in 0..8 {
            self.xor_word(s_in[j], s_out[j]);
        }

        let mut p = s_out;
        for t in 0..64 {
            if t >= 16 {
                self.schedule_step(w, t);
                self.checkpoint(format!("{tag} schedule t={t}"));
            }
            p = self.round(p, w[t % 16], K[t]);
            self.checkpoint(format!("{tag} round t={t}"));
        }
        // 64 rotations by one == identity on 8 pointers.
        assert_eq!(p, s_out, "working-variable pointers did not return to canonical order");

        for j in 0..8 {
            self.add(s_in[j], s_out[j]);
        }
        self.checkpoint(format!("{tag} final chaining add"));
        s_out
    }

    // --- block loading ----------------------------------------------------

    fn load_block(&mut self, src: [WordSrc; 16], tag: &str) -> [Word; 16] {
        let mut w = [Word(0); 16];
        for j in 0..16 {
            w[j] = self.alloc_word();
        }
        self.layout.push((format!("{tag}: message schedule window (16 words)"), 512));
        for (j, s) in src.into_iter().enumerate() {
            match s {
                WordSrc::Const(k) => self.xor_const(w[j], k),
                WordSrc::Reg(r) => self.xor_word(r, w[j]),
            }
        }
        w
    }

    fn const_state(&mut self, v: [u32; 8], tag: &str) -> [Word; 8] {
        let mut s = [Word(0); 8];
        for j in 0..8 {
            s[j] = self.alloc_word();
            self.xor_const(s[j], v[j]);
        }
        self.layout.push((format!("{tag}: constant chaining state (8 words)"), 256));
        s
    }
}

// ---------------------------------------------------------------------------
// SHA-256 padding (classical) and the two top-level circuits
// ---------------------------------------------------------------------------

fn pad(msg: &[u8]) -> Vec<[u32; 16]> {
    let mut m = msg.to_vec();
    let bits = (msg.len() as u64) * 8;
    m.push(0x80);
    while m.len() % 64 != 56 {
        m.push(0);
    }
    m.extend_from_slice(&bits.to_be_bytes());
    m.chunks(64)
        .map(|c| {
            let mut w = [0u32; 16];
            for (j, wj) in w.iter_mut().enumerate() {
                *wj = u32::from_be_bytes([c[4 * j], c[4 * j + 1], c[4 * j + 2], c[4 * j + 3]]);
            }
            w
        })
        .collect()
}

/// Emit a circuit computing SHA-256 of a classically known message.
pub fn build_sha256(msg: &[u8]) -> Circuit {
    let mut b = Builder::new();
    let h0 = b.const_state(H0, "IV");
    let mut state = h0;
    for (i, blk) in pad(msg).into_iter().enumerate() {
        let src = std::array::from_fn(|j| WordSrc::Const(blk[j]));
        let w = b.load_block(src, &format!("block{i}"));
        state = b.compress(state, &w, &format!("block{i}"));
    }
    finish(b, state)
}

/// Emit a circuit computing the Bitcoin mining oracle: double-SHA-256 of an
/// 80-byte block header. Three compressions: two for the 128-byte padded header,
/// one for the padded 32-byte inner digest.
pub fn build_double_sha_header(header: &[u8; 80]) -> Circuit {
    let mut b = Builder::new();
    let h0 = b.const_state(H0, "IV");

    // --- pass 1: 80-byte header -> 2 padded blocks ---
    let mut state = h0;
    for (i, blk) in pad(header).into_iter().enumerate() {
        let src = std::array::from_fn(|j| WordSrc::Const(blk[j]));
        let w = b.load_block(src, &format!("sha1 block{i}"));
        state = b.compress(state, &w, &format!("sha1 blk{i}"));
    }

    // --- pass 2: the 32-byte digest, padded, is exactly one block ---
    // The IV register still holds H0 (the adder restores its addend), so reuse it.
    let src: [WordSrc; 16] = std::array::from_fn(|j| match j {
        0..=7 => WordSrc::Reg(state[j]),
        8 => WordSrc::Const(0x8000_0000),
        15 => WordSrc::Const(256),
        _ => WordSrc::Const(0),
    });
    let w = b.load_block(src, "sha2 block0");
    let out = b.compress(h0, &w, "sha2 blk0");

    finish(b, out)
}

fn finish(b: Builder, digest: [Word; 8]) -> Circuit {
    let mut ancillas: Vec<u32> = (0..32).map(|i| b.tmp.bit(i)).collect();
    ancillas.push(b.carry);
    Circuit {
        qubits: b.next as usize,
        ops: b.ops,
        ancillas,
        checkpoints: b.checkpoints,
        digest: std::array::from_fn(|j| digest[j].0),
        layout: b.layout,
    }
}

// ---------------------------------------------------------------------------
// Self-test of the adder itself (exhaustive on small widths)
// ---------------------------------------------------------------------------

/// Build a standalone n-bit CDKM adder over qubits [0,n)=a, [n,2n)=b, 2n=carry,
/// and check `b += a mod 2^n` for every input pair.
fn adder_selftest(n: u32) -> Result<(), String> {
    // Reuse the Builder machinery at width 32 would be wasteful; emit directly.
    let a = |i: u32| i;
    let bq = |i: u32| n + i;
    let c = 2 * n;
    let mut ops: Vec<Op> = Vec::new();
    let maj = |ops: &mut Vec<Op>, x: u32, y: u32, z: u32| {
        ops.push(Op::CX(z, y));
        ops.push(Op::CX(z, x));
        ops.push(Op::CCX(x, y, z));
    };
    maj(&mut ops, c, bq(0), a(0));
    for i in 1..n {
        maj(&mut ops, a(i - 1), bq(i), a(i));
    }
    let uma = |ops: &mut Vec<Op>, x: u32, y: u32, z: u32| {
        ops.push(Op::CCX(x, y, z));
        ops.push(Op::CX(z, x));
        ops.push(Op::CX(x, y));
    };
    for i in (1..n).rev() {
        uma(&mut ops, a(i - 1), bq(i), a(i));
    }
    uma(&mut ops, c, bq(0), a(0));

    let ccx_count = ops.iter().filter(|o| matches!(o, Op::CCX(..))).count();
    if ccx_count != 2 * n as usize {
        return Err(format!("{n}-bit adder has {ccx_count} Toffoli, expected {}", 2 * n));
    }

    let m = 1u64 << n;
    for av in 0..m {
        for bv in 0..m {
            let mut reg = vec![false; (2 * n + 1) as usize];
            for i in 0..n {
                reg[a(i) as usize] = (av >> i) & 1 == 1;
                reg[bq(i) as usize] = (bv >> i) & 1 == 1;
            }
            for op in &ops {
                match *op {
                    Op::X(q) => reg[q as usize] = !reg[q as usize],
                    Op::CX(p, q) => reg[q as usize] ^= reg[p as usize],
                    Op::CCX(p, q, r) => {
                        let v = reg[p as usize] & reg[q as usize];
                        reg[r as usize] ^= v;
                    }
                }
            }
            let mut got_a = 0u64;
            let mut got_b = 0u64;
            for i in 0..n {
                if reg[a(i) as usize] {
                    got_a |= 1 << i;
                }
                if reg[bq(i) as usize] {
                    got_b |= 1 << i;
                }
            }
            if got_a != av {
                return Err(format!("adder clobbered a: {av}+{bv} left a={got_a}"));
            }
            if got_b != (av + bv) % m {
                return Err(format!("adder wrong: {av}+{bv} = {got_b}, want {}", (av + bv) % m));
            }
            if reg[c as usize] {
                return Err(format!("adder left carry ancilla dirty on {av}+{bv}"));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

const GENESIS_HEADER_HEX: &str = concat!(
    "01000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "3ba3edfd7a7b12b27ac72c3e67768f617fc81bc3888a51323a9fb8aa4b1e5e4a",
    "29ab5f49",
    "ffff001d",
    "1dac2b7c",
);

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dump_path: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--dump" {
            dump_path = args.get(i + 1).cloned();
            i += 2;
        } else {
            eprintln!("unknown argument: {}", args[i]);
            std::process::exit(2);
        }
    }

    let mut failures = 0usize;

    println!("== CDKM adder self-test ==");
    for n in [2u32, 3, 4, 5, 6] {
        match adder_selftest(n) {
            Ok(()) => println!("  n={n}: exhaustive over all {} input pairs: PASS ({} Toffoli)", 1u64 << (2 * n), 2 * n),
            Err(e) => {
                println!("  n={n}: FAIL: {e}");
                failures += 1;
            }
        }
    }

    println!("\n== SHA-256 circuit verification ==");
    let cases: [(&str, &[u8], &str); 3] = [
        ("\"abc\"", b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        ("\"\" (empty)", b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (
            "199-byte pangram message (4 blocks)",
            b"The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. 0123456789 abcdefghijklmnopqrstuvwxyz.",
            // independent reference: sha256sum of the same 199 bytes
            "22e93105810c093500628d1a2353dff628490aad7d560a97b733c077b0643dec",
        ),
    ];
    for (name, msg, want) in cases {
        let circ = build_sha256(msg);
        let (reg, bad) = simulate(&circ);
        let got = digest_hex(&reg, &circ.digest);
        let ok = got == want;
        let clean = bad.is_empty();
        println!("  SHA-256({name})");
        println!("    got  {got}");
        println!("    want {want}");
        println!(
            "    digest: {}   ancillas clean at all {} checkpoints: {}",
            if ok { "PASS" } else { "FAIL" },
            circ.checkpoints.len(),
            if clean { "PASS" } else { "FAIL" }
        );
        if !clean {
            for b in bad.iter().take(5) {
                println!("      {b}");
            }
        }
        if !ok || !clean {
            failures += 1;
        }
    }

    println!("\n== Bitcoin genesis block header, double-SHA-256 (3 compressions) ==");
    let header_bytes = unhex(GENESIS_HEADER_HEX);
    assert_eq!(header_bytes.len(), 80, "header must be 80 bytes");
    let header: [u8; 80] = header_bytes.try_into().unwrap();

    let t_emit = Instant::now();
    let circ = build_double_sha_header(&header);
    let emit_ms = t_emit.elapsed();

    let t_sim = Instant::now();
    let (reg, bad) = simulate(&circ);
    let sim_ms = t_sim.elapsed();

    let got = digest_hex(&reg, &circ.digest);
    let want = "6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000";
    let ok = got == want;
    println!("  header {GENESIS_HEADER_HEX}");
    println!("    got  {got}");
    println!("    want {want}");
    println!("    digest: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        failures += 1;
    }

    // Byte-reversed (conventional display) form, for sanity.
    let mut rev: Vec<u8> = unhex(&got);
    rev.reverse();
    let mut revhex = String::new();
    for b in &rev {
        let _ = write!(revhex, "{b:02x}");
    }
    println!("    display order (byte-reversed): {revhex}");

    println!("\n  ancilla cleanliness");
    println!("    ancilla qubits: {} (scratch word 0..31, adder carry 32)", circ.ancillas.len());
    println!("    checkpoints enforced: {}", circ.checkpoints.len());
    if bad.is_empty() {
        let end_dirty: Vec<u32> =
            circ.ancillas.iter().copied().filter(|&q| reg[q as usize]).collect();
        assert!(end_dirty.is_empty(), "end-of-circuit ancillas dirty: {end_dirty:?}");
        println!("    every ancilla is |0> at every checkpoint and at end of circuit: PASS");
    } else {
        println!("    FAIL: {} violation(s)", bad.len());
        for b in bad.iter().take(10) {
            println!("      {b}");
        }
        failures += 1;
    }
    // The IV register must still hold H0 (the CDKM adder restores its addend).
    let iv_base = circ.ancillas.len() as u32; // IV is allocated right after the ancillas
    let iv_ok = (0..8).all(|j| read_word(&reg, iv_base + 32 * j) == H0[j as usize]);
    println!("    IV register still holds H0 (addend restored): {}", if iv_ok { "PASS" } else { "FAIL" });
    if !iv_ok {
        failures += 1;
    }

    let (nx, ncx, nccx) = circ.counts();
    println!("\n== Gate counts, ONE double-SHA-256 oracle call (3 compressions) ==");
    println!("    X   : {nx:>9}");
    println!("    CX  : {ncx:>9}");
    println!("    CCX : {nccx:>9}   <- Toffoli count");
    println!("    total {:>9}", nx + ncx + nccx);

    // Analytic breakdown, cross-checked against the measured total above.
    const ADD: usize = 64; // Toffoli per 32-bit CDKM add
    let per_comp_round_adds = 64 * 7 * ADD; // Sigma1, Ch, K, W, d+=T1, Sigma0, Maj
    let per_comp_chmaj = 64 * (2 * 32 + 2 * 32); // Ch and Maj, compute + uncompute
    let per_comp_sched = 48 * 3 * ADD; // sigma0, W[t-7], sigma1
    let per_comp_final = 8 * ADD; // H += working vars
    let per_comp = per_comp_round_adds + per_comp_chmaj + per_comp_sched + per_comp_final;
    let k_adds = 3 * 64 * ADD; // the 192 round-constant additions
    println!("\n  Toffoli breakdown (3 x compression, {per_comp} each):");
    println!("    round additions (7 adds x 64 rounds) : {:>7}", 3 * per_comp_round_adds);
    println!("      ...of which round constants K[t]   : {k_adds:>7}");
    println!("    Ch / Maj compute + uncompute         : {:>7}", 3 * per_comp_chmaj);
    println!("    message schedule (48 steps x 3 adds) : {:>7}", 3 * per_comp_sched);
    println!("    final chaining addition (8 adds)     : {:>7}", 3 * per_comp_final);
    println!("    ----------------------------------------------");
    println!("    analytic total                       : {:>7}", 3 * per_comp);
    assert_eq!(3 * per_comp, nccx, "analytic Toffoli breakdown disagrees with measurement");
    println!("    (matches measured CCX count)");
    println!("    without round-constant adds          : {:>7}", nccx - k_adds);

    println!("\n== Qubits ==");
    println!("    total: {}", circ.qubits);
    let mut by_kind: Vec<(String, usize)> = Vec::new();
    for (name, n) in &circ.layout {
        by_kind.push((name.clone(), *n));
    }
    let state: usize = by_kind.iter().filter(|(n, _)| n.contains("chaining")).map(|(_, c)| c).sum();
    let sched: usize = by_kind.iter().filter(|(n, _)| n.contains("schedule")).map(|(_, c)| c).sum();
    let anc: usize = by_kind.iter().filter(|(n, _)| n.contains("ancilla")).map(|(_, c)| c).sum();
    println!("    chaining state registers : {state:>5}  ({} words)", state / 32);
    println!("    message schedule windows : {sched:>5}  ({} windows of 16 words)", sched / 512);
    println!("    ancillas                 : {anc:>5}  (32-qubit scratch word + 1 carry)");
    for (name, n) in &circ.layout {
        println!("      - {name}: {n}");
    }

    println!("\n== Timing (one oracle call) ==");
    println!("    emit    : {:?}", emit_ms);
    println!("    replay  : {:?}", sim_ms);
    println!("    total   : {:?}", emit_ms + sim_ms);

    if let Some(p) = dump_path {
        let t = Instant::now();
        let s = circ.dump();
        std::fs::write(&p, s.as_bytes()).expect("write dump");
        println!("\n  dumped {} ops to {p} in {:?}", circ.ops.len(), t.elapsed());
    }

    println!();
    if failures == 0 {
        println!("ALL CHECKS PASSED");
    } else {
        println!("{failures} CHECK(S) FAILED");
        std::process::exit(1);
    }
}
