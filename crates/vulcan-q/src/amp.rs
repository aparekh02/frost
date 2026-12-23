//! Exact amplitudes in the cyclotomic ring `Z[ζ₈][1/√2]`, and a table that interns them.
//!
//! # Why not floating point
//!
//! A decision diagram is only compact because **identical sub-diagrams are merged into one
//! node** (hash-consing). The merge is decided by an equality test on the node's two edges,
//! and each edge carries an amplitude. With `f64` amplitudes, two sub-diagrams that are
//! mathematically identical routinely differ in the last few bits — a `1/√2` reached by a
//! different association order is not the same `f64`. They then hash to different buckets,
//! fail to merge, and the diagram grows exponentially for no mathematical reason. The
//! failure is silent: the answer stays (approximately) right and the memory blows up.
//!
//! So amplitudes here are **exact algebraic integers**, with no rounding anywhere.
//!
//! # The ring
//!
//! Every amplitude produced by the Clifford+T gate set — and so every amplitude in a
//! Grover circuit, including the Hadamard layer, the phase oracle and the diffusion or
//! `Γ` operator — lies in
//!
//! ```text
//!     Z[ζ₈][1/√2]  =  { (a + b·ω + c·ω² + d·ω³) / (√2)^k  :  a,b,c,d ∈ Z,  k ∈ N }
//! ```
//!
//! where `ω = e^{iπ/4}` is a primitive 8th root of unity. The basis `{1, ω, ω², ω³}` is a
//! `Z`-basis, so the four coefficients are **unique** once `k` is minimal. That uniqueness
//! is exactly what hash-consing needs.
//!
//! Useful identities, all exact:
//!
//! ```text
//!     ω⁴ = −1          ω² = i          √2 = ω − ω³          1/√2 = (ω − ω³)/2
//! ```
//!
//! # Canonical form
//!
//! [`Amp::normalized`] drives `k` down to its minimum, so `Amp` has `Eq`/`Hash` that agree
//! with mathematical equality. Two reductions apply:
//!
//! * if all four coefficients are even, halve them and drop `k` by 2 (dividing by 2);
//! * if `a ≡ c` and `b ≡ d` (mod 2) the element is divisible by `√2`, so apply
//!   `u ↦ u·(ω − ω³)/2` and drop `k` by 1.
//!
//! # Overflow
//!
//! Coefficients are `i128` and every operation is checked. Amplitudes are *interned*
//! ([`AmpTable`]), so their width costs nothing per diagram node — a node stays 20 bytes
//! whatever `Amp` weighs, and a circuit has far fewer distinct amplitudes than nodes.
//!
//! For the circuits this crate targets the coefficients do not grow at all. A permutation
//! oracle under a Hadamard layer has every amplitude at exactly `±1/√2^m`, forever.
//!
//! **Deep amplitude amplification is the exception, and it is a real limit.** A Grover
//! diffusion divides by `N`, so the exact denominator gains `log₂N` bits per iteration and
//! the numerator grows with it. On `N = 2ⁿ` the exact representation runs out at roughly
//! `t ≈ 127/n` iterations — about 12 for `n = 10`. Past that the checked operations return
//! `None` and the panicking wrappers say so, rather than wrapping silently and producing
//! confidently wrong numbers. Simulating a full-depth Grover run is not what this backend
//! is for; verifying the oracle inside one is.

use crate::fx::FxHashMap as HashMap;

/// An exact amplitude `(a + b·ω + c·ω² + d·ω³) / (√2)^k`, with `ω = e^{iπ/4}`.
///
/// Always held in the canonical form produced by [`Amp::normalized`], so `==` and `Hash`
/// coincide with mathematical equality.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Amp {
    pub a: i128,
    pub b: i128,
    pub c: i128,
    pub d: i128,
    /// Denominator exponent: the value is divided by `(√2)^k`. Signed, so that an
    /// integer power of two is a small numerator with a negative exponent rather than a
    /// large numerator — `2^64` is `{a: 1, k: -128}`, not an `i64` overflow.
    pub k: i32,
}

impl Amp {
    pub const ZERO: Amp = Amp { a: 0, b: 0, c: 0, d: 0, k: 0 };
    pub const ONE: Amp = Amp { a: 1, b: 0, c: 0, d: 0, k: 0 };
    pub const NEG_ONE: Amp = Amp { a: -1, b: 0, c: 0, d: 0, k: 0 };
    /// `i = ω²`.
    pub const I: Amp = Amp { a: 0, b: 0, c: 1, d: 0, k: 0 };
    /// `ω = e^{iπ/4} = (1+i)/√2`, the T-gate phase.
    pub const OMEGA: Amp = Amp { a: 0, b: 1, c: 0, d: 0, k: 0 };

    /// A rational integer. Normalised, so `int(2)` is `{a: 1, k: -2}` and compares equal to
    /// any other route to the value 2.
    pub fn int(n: i128) -> Amp {
        Amp { a: n, b: 0, c: 0, d: 0, k: 0 }.normalized()
    }

    pub const fn is_zero(self) -> bool {
        self.a == 0 && self.b == 0 && self.c == 0 && self.d == 0
    }

    /// Reduce the numerator as far as it will go, giving the unique canonical
    /// representative.
    ///
    /// The invariant is that the numerator is **not divisible by `√2`**. Since `k` is
    /// signed, reduction is unconditional: it is never blocked by `k` reaching zero, and
    /// an integer power of two ends up as a unit numerator with a negative exponent.
    pub fn normalized(mut self) -> Amp {
        if self.is_zero() {
            return Amp::ZERO;
        }
        loop {
            // Divide by 2 (drops k by 2) when every coefficient is even.
            if self.a % 2 == 0 && self.b % 2 == 0 && self.c % 2 == 0 && self.d % 2 == 0 {
                self.a /= 2;
                self.b /= 2;
                self.c /= 2;
                self.d /= 2;
                self.k -= 2;
                continue;
            }
            // Divide by √2 (drops k by 1). u/√2 = u·(ω − ω³)/2, which is integral exactly
            // when a ≡ c and b ≡ d (mod 2).
            if (self.a + self.c) % 2 == 0 && (self.b + self.d) % 2 == 0 {
                let (a, b, c, d) = (self.a, self.b, self.c, self.d);
                self.a = (b - d) / 2;
                self.b = (a + c) / 2;
                self.c = (b + d) / 2;
                self.d = (c - a) / 2;
                self.k -= 1;
                continue;
            }
            break;
        }
        self
    }

    /// Multiply by `ω` (an exact 45° rotation): `ω⁴ = −1` folds the top coefficient down.
    /// This is a `T` gate's action on an amplitude, and it never leaves the ring.
    pub const fn mul_omega(self) -> Amp {
        Amp { a: -self.d, b: self.a, c: self.b, d: self.c, k: self.k }
    }

    /// Multiply the numerator by `√2 = ω − ω³`, leaving `k` alone.
    fn num_mul_sqrt2(self) -> Option<Amp> {
        let Amp { a, b, c, d, k } = self;
        Some(Amp {
            a: b.checked_sub(d)?,
            b: a.checked_add(c)?,
            c: b.checked_add(d)?,
            d: c.checked_sub(a)?,
            k,
        })
    }

    /// Raise `k` by `s`, scaling the numerator by `√2^s` so the value is unchanged.
    fn raise_k(mut self, s: i32) -> Option<Amp> {
        for _ in 0..s {
            self = self.num_mul_sqrt2()?;
        }
        self.k += s;
        Some(self)
    }

    pub fn checked_neg(self) -> Option<Amp> {
        Some(Amp {
            a: self.a.checked_neg()?,
            b: self.b.checked_neg()?,
            c: self.c.checked_neg()?,
            d: self.d.checked_neg()?,
            k: self.k,
        })
    }

    pub fn checked_add(self, o: Amp) -> Option<Amp> {
        // Bring both to the same denominator exponent, then add coefficientwise.
        let k = self.k.max(o.k);
        let x = self.raise_k(k - self.k)?;
        let y = o.raise_k(k - o.k)?;
        Some(
            Amp {
                a: x.a.checked_add(y.a)?,
                b: x.b.checked_add(y.b)?,
                c: x.c.checked_add(y.c)?,
                d: x.d.checked_add(y.d)?,
                k,
            }
            .normalized(),
        )
    }

    pub fn checked_sub(self, o: Amp) -> Option<Amp> {
        self.checked_add(o.checked_neg()?)
    }

    /// Multiply in `Z[x]/(x⁴ + 1)`.
    pub fn checked_mul(self, o: Amp) -> Option<Amp> {
        let (a, b, c, d) = (self.a, self.b, self.c, self.d);
        let (p, q, r, s) = (o.a, o.b, o.c, o.d);
        // ω⁴ = −1, so the wrapped terms ω⁴..ω⁶ come back negated.
        let e0 = a.checked_mul(p)?.checked_sub(b.checked_mul(s)?)?.checked_sub(c.checked_mul(r)?)?.checked_sub(d.checked_mul(q)?)?;
        let e1 = a.checked_mul(q)?.checked_add(b.checked_mul(p)?)?.checked_sub(c.checked_mul(s)?)?.checked_sub(d.checked_mul(r)?)?;
        let e2 = a.checked_mul(r)?.checked_add(b.checked_mul(q)?)?.checked_add(c.checked_mul(p)?)?.checked_sub(d.checked_mul(s)?)?;
        let e3 = a.checked_mul(s)?.checked_add(b.checked_mul(r)?)?.checked_add(c.checked_mul(q)?)?.checked_add(d.checked_mul(p)?)?;
        Some(Amp { a: e0, b: e1, c: e2, d: e3, k: self.k + o.k }.normalized())
    }

    /// The Galois conjugate `σ₃: ω ↦ ω³`.
    const fn sigma3(self) -> Amp {
        Amp { a: self.a, b: self.d, c: -self.c, d: self.b, k: self.k }
    }
    /// The Galois conjugate `σ₅: ω ↦ ω⁵ = −ω`.
    const fn sigma5(self) -> Amp {
        Amp { a: self.a, b: -self.b, c: self.c, d: -self.d, k: self.k }
    }

    /// Exact division, or `None` when the quotient leaves the ring.
    ///
    /// `Z[ζ₈]` is a ring and not a field, so `x / y` need not exist. The quotient is found
    /// through the **field norm**: for the Galois group `{σ₁, σ₃, σ₅, σ₇}` of `Q(ζ₈)`, the
    /// product `N(y) = σ₁(y)·σ₃(y)·σ₅(y)·σ₇(y)` is a rational integer and
    /// `y · [σ₃(y)σ₅(y)σ₇(y)] = N(y)`. So
    ///
    /// ```text
    ///     x / y  =  x · σ₃(y)·σ₅(y)·σ₇(y) / N(y)
    /// ```
    ///
    /// which is exact exactly when `N(y)` divides every coefficient of the numerator.
    /// `σ₇` is ordinary complex conjugation, so the common case `y = ±1, ±i, ±ω, √2^j`
    /// resolves immediately.
    ///
    /// Using the full norm rather than just `y·conj(y)` matters: `y·conj(y)` is `|y|²`,
    /// which in this ring is real but **not always rational** — for `y = 1 + ω` it is
    /// `2 + √2`. Dividing by that would fail for values a Clifford+T circuit really
    /// produces.
    pub fn checked_div(self, o: Amp) -> Option<Amp> {
        if o.is_zero() {
            return None;
        }
        if self.is_zero() {
            return Some(Amp::ZERO);
        }
        // Work on the numerators; the √2 exponents are handled at the end.
        let x = Amp { k: 0, ..self };
        let y = Amp { k: 0, ..o };
        let adj = y.sigma3().checked_mul(y.sigma5())?.checked_mul(y.conj())?;
        let norm = y.checked_mul(adj)?;
        debug_assert!(
            norm.b == 0 && norm.c == 0 && norm.d == 0,
            "the field norm must be a rational integer, got {norm:?}"
        );
        let n = norm.a;
        if n == 0 {
            return None;
        }
        let p = x.checked_mul(adj)?;
        if p.a % n != 0 || p.b % n != 0 || p.c % n != 0 || p.d % n != 0 {
            return None;
        }
        // Both `p` and `norm` come back normalised, so each carries its own exponent and
        // neither is a bare integer. Dividing the values gives
        //   (p.num / √2^p.k) / (norm.a / √2^norm.k) = (p.num / norm.a) · √2^(norm.k − p.k)
        // and the quotient then picks up √2^(o.k − self.k) from the inputs' own exponents.
        //
        // `norm.a` is always odd: normalisation halves a pure integer until it is, so
        // testing divisibility by it is exact and not merely sufficient.
        let mut q = Amp { a: p.a / n, b: p.b / n, c: p.c / n, d: p.d / n, k: 0 };
        q.k = p.k.checked_sub(norm.k)?.checked_add(self.k.checked_sub(o.k)?)?;
        Some(q.normalized())
    }

    /// Divide by `√2` — the only division a Hadamard needs.
    pub fn div_sqrt2(self) -> Amp {
        if self.is_zero() {
            return Amp::ZERO;
        }
        Amp { k: self.k + 1, ..self }.normalized()
    }

    /// Divide by `2^n`.
    pub fn div_pow2(self, n: i32) -> Amp {
        if self.is_zero() {
            return Amp::ZERO;
        }
        Amp { k: self.k + 2 * n, ..self }.normalized()
    }

    /// Multiply by `2^n`. Free: it only lowers the exponent, so repeated doubling (summing
    /// over skipped diagram levels) never grows the numerator.
    pub fn mul_pow2(self, n: i32) -> Amp {
        self.div_pow2(-n)
    }

    /// Complex conjugate: `conj(ω) = ω⁷ = −ω³`, so the basis coefficients permute and flip.
    pub fn conj(self) -> Amp {
        Amp { a: self.a, b: -self.d, c: -self.c, d: -self.b, k: self.k }.normalized()
    }

    pub fn neg(self) -> Amp {
        self.checked_neg().expect("vulcan-q: amplitude coefficient overflow in neg")
    }
    pub fn add(self, o: Amp) -> Amp {
        self.checked_add(o).expect("vulcan-q: amplitude coefficient overflow in add")
    }
    pub fn sub(self, o: Amp) -> Amp {
        self.checked_sub(o).expect("vulcan-q: amplitude coefficient overflow in sub")
    }
    pub fn mul(self, o: Amp) -> Amp {
        self.checked_mul(o).expect("vulcan-q: amplitude coefficient overflow in mul")
    }

    /// The value as a complex `f64` pair `(re, im)`. Used only for reporting — never for
    /// equality, which stays exact.
    pub fn to_c64(self) -> (f64, f64) {
        const H: f64 = std::f64::consts::FRAC_1_SQRT_2; // √2/2
        let re = self.a as f64 + (self.b - self.d) as f64 * H;
        let im = self.c as f64 + (self.b + self.d) as f64 * H;
        let scale = 2f64.powf(-(self.k as f64) / 2.0);
        (re * scale, im * scale)
    }

    /// `|z|²` as an `f64`. Exact in the ring but returned as a float for convenience.
    pub fn norm_sqr(self) -> f64 {
        let (re, im) = self.to_c64();
        re * re + im * im
    }
}

/// Index into an [`AmpTable`]. Edges store this rather than a 40-byte [`Amp`].
pub type AmpId = u32;

/// The interned amplitude `0`.
pub const AMP_ZERO: AmpId = 0;
/// The interned amplitude `1`.
pub const AMP_ONE: AmpId = 1;

/// Interns amplitudes so that a diagram edge costs 4 bytes instead of 40.
///
/// Interning also makes amplitude equality a `u32` comparison, which is what the node
/// unique table hashes on. Because [`Amp`] is canonical, equal values always intern to the
/// same id.
#[derive(Debug)]
pub struct AmpTable {
    vals: Vec<Amp>,
    index: HashMap<Amp, AmpId>,
    /// Memoised products, keyed by the id pair. Multiplication dominates traversal.
    mul_cache: HashMap<(AmpId, AmpId), AmpId>,
}

impl Default for AmpTable {
    fn default() -> Self {
        Self::new()
    }
}

impl AmpTable {
    pub fn new() -> AmpTable {
        let mut t = AmpTable {
            vals: Vec::with_capacity(1024),
            index: HashMap::with_capacity_and_hasher(1024, Default::default()),
            mul_cache: HashMap::default(),
        };
        let z = t.intern(Amp::ZERO);
        let o = t.intern(Amp::ONE);
        debug_assert_eq!(z, AMP_ZERO);
        debug_assert_eq!(o, AMP_ONE);
        t
    }

    pub fn intern(&mut self, v: Amp) -> AmpId {
        let v = v.normalized();
        if let Some(&id) = self.index.get(&v) {
            return id;
        }
        let id = self.vals.len() as AmpId;
        self.vals.push(v);
        self.index.insert(v, id);
        id
    }

    #[inline]
    pub fn get(&self, id: AmpId) -> Amp {
        self.vals[id as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.vals.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vals.is_empty()
    }

    pub fn mul(&mut self, x: AmpId, y: AmpId) -> AmpId {
        if x == AMP_ZERO || y == AMP_ZERO {
            return AMP_ZERO;
        }
        if x == AMP_ONE {
            return y;
        }
        if y == AMP_ONE {
            return x;
        }
        let key = if x <= y { (x, y) } else { (y, x) };
        if let Some(&r) = self.mul_cache.get(&key) {
            return r;
        }
        let r = self.intern(self.get(x).mul(self.get(y)));
        self.mul_cache.insert(key, r);
        r
    }

    pub fn add(&mut self, x: AmpId, y: AmpId) -> AmpId {
        if x == AMP_ZERO {
            return y;
        }
        if y == AMP_ZERO {
            return x;
        }
        self.intern(self.get(x).add(self.get(y)))
    }

    pub fn sub(&mut self, x: AmpId, y: AmpId) -> AmpId {
        if y == AMP_ZERO {
            return x;
        }
        self.intern(self.get(x).sub(self.get(y)))
    }

    /// Multiply an interned amplitude by `2^n`, which only shifts the exponent.
    pub fn mul_pow2(&mut self, x: AmpId, n: i32) -> AmpId {
        if x == AMP_ZERO {
            return AMP_ZERO;
        }
        self.intern(self.get(x).mul_pow2(n))
    }

    pub fn div_sqrt2(&mut self, x: AmpId) -> AmpId {
        if x == AMP_ZERO {
            return AMP_ZERO;
        }
        self.intern(self.get(x).div_sqrt2())
    }

    /// Approximate bytes held by the table.
    pub fn bytes(&self) -> usize {
        self.vals.len() * std::mem::size_of::<Amp>()
            + self.index.len() * (std::mem::size_of::<Amp>() + 8)
            + self.mul_cache.len() * 16
    }

    /// Drop the multiplication memo (it is pure cache).
    pub fn clear_cache(&mut self) {
        self.mul_cache.clear();
        self.mul_cache.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(x: (f64, f64), re: f64, im: f64) -> bool {
        (x.0 - re).abs() < 1e-12 && (x.1 - im).abs() < 1e-12
    }

    #[test]
    fn ring_constants_have_the_right_values() {
        assert!(close(Amp::ONE.to_c64(), 1.0, 0.0));
        assert!(close(Amp::NEG_ONE.to_c64(), -1.0, 0.0));
        assert!(close(Amp::I.to_c64(), 0.0, 1.0));
        let h = std::f64::consts::FRAC_1_SQRT_2;
        assert!(close(Amp::OMEGA.to_c64(), h, h));
        // ω² = i, ω⁴ = −1, ω⁸ = 1.
        assert_eq!(Amp::OMEGA.mul(Amp::OMEGA), Amp::I);
        let w4 = Amp::OMEGA.mul(Amp::OMEGA).mul(Amp::OMEGA).mul(Amp::OMEGA);
        assert_eq!(w4, Amp::NEG_ONE);
        assert_eq!(w4.mul(w4), Amp::ONE);
    }

    #[test]
    fn multiplying_by_omega_is_a_45_degree_rotation() {
        // Eight T gates on one amplitude must return it exactly, with no drift.
        let start = Amp::int(3).add(Amp::I);
        let mut v = start;
        for _ in 0..8 {
            v = v.mul_omega();
        }
        assert_eq!(v, start);
        // And it agrees with ring multiplication by ω.
        assert_eq!(start.mul_omega(), start.mul(Amp::OMEGA));
    }

    #[test]
    fn sqrt2_identities_are_exact() {
        // √2 = ω − ω³, and (1/√2)² = 1/2 exactly.
        let s2 = Amp::OMEGA.sub(Amp::OMEGA.mul(Amp::I)); // ω − ω³  (ω³ = ω·i)
        assert!(close(s2.to_c64(), 2f64.sqrt(), 0.0));
        assert_eq!(s2.mul(s2), Amp::int(2));

        let inv = Amp::ONE.div_sqrt2();
        assert!(close(inv.to_c64(), std::f64::consts::FRAC_1_SQRT_2, 0.0));
        assert_eq!(inv.mul(inv), Amp::ONE.div_pow2(1));
        assert!(close(inv.mul(inv).to_c64(), 0.5, 0.0));

        // The crucial one for hash-consing: 1/√2 reached two different ways is the SAME
        // value, bit for bit. With f64 these two routes differ in the last bits.
        let route_a = Amp::ONE.div_sqrt2();
        let route_b = s2.div_pow2(1);
        assert_eq!(route_a, route_b);
    }

    #[test]
    fn normalization_is_canonical() {
        // The same number written many ways must normalise to one representative.
        let one_a = Amp::ONE;
        let one_b = Amp { a: 2, b: 0, c: 0, d: 0, k: 2 }.normalized();
        let one_c = Amp { a: 4, b: 0, c: 0, d: 0, k: 4 }.normalized();
        let one_d = Amp { a: 0, b: 2, c: 0, d: -2, k: 3 }.normalized(); // 2√2/√8 = 1
        assert_eq!(one_a, one_b);
        assert_eq!(one_a, one_c);
        assert_eq!(one_a, one_d);

        // (1+i)/√2 = ω.
        let w = Amp { a: 1, b: 0, c: 1, d: 0, k: 1 }.normalized();
        assert_eq!(w, Amp::OMEGA);
        assert_eq!(w.k, 0);
    }

    #[test]
    fn arithmetic_matches_floating_point() {
        let vals = [Amp::ONE, Amp::I, Amp::OMEGA, Amp::NEG_ONE, Amp::ONE.div_sqrt2(), Amp::int(3)];
        for &x in &vals {
            for &y in &vals {
                let (xr, xi) = x.to_c64();
                let (yr, yi) = y.to_c64();
                let s = x.add(y).to_c64();
                assert!(close(s, xr + yr, xi + yi), "add {x:?} {y:?}");
                let d = x.sub(y).to_c64();
                assert!(close(d, xr - yr, xi - yi), "sub {x:?} {y:?}");
                let m = x.mul(y).to_c64();
                assert!(close(m, xr * yr - xi * yi, xr * yi + xi * yr), "mul {x:?} {y:?}");
            }
        }
    }

    #[test]
    fn conjugate_and_norm() {
        for &x in &[Amp::OMEGA, Amp::I, Amp::ONE.div_sqrt2(), Amp::int(-2)] {
            let (re, im) = x.to_c64();
            let (cr, ci) = x.conj().to_c64();
            assert!(close((cr, ci), re, -im), "conj {x:?}");
            // z·conj(z) = |z|², real and non-negative.
            let n = x.mul(x.conj());
            assert!(close(n.to_c64(), re * re + im * im, 0.0));
        }
    }

    #[test]
    fn a_hadamard_layer_stays_exact() {
        // Eight Hadamards' worth of 1/√2 factors must come back to exactly 1/16.
        let mut v = Amp::ONE;
        for _ in 0..8 {
            v = v.div_sqrt2();
        }
        assert_eq!(v, Amp::ONE.div_pow2(4));
        assert!(close(v.to_c64(), 1.0 / 16.0, 0.0));
        // And scaling back up recovers exactly 1 — no drift at all.
        let mut w = v;
        for _ in 0..8 {
            w = w.mul(Amp { a: 0, b: 1, c: 0, d: -1, k: 0 }); // ×√2
        }
        assert_eq!(w, Amp::ONE);
    }

    #[test]
    fn exact_division_works_where_it_should_and_declines_where_it_cannot() {
        // Units and powers of √2 always divide.
        for &y in &[Amp::ONE, Amp::NEG_ONE, Amp::I, Amp::OMEGA, Amp::ONE.div_sqrt2()] {
            for &x in &[Amp::ONE, Amp::I, Amp::OMEGA, Amp::int(5), Amp::ONE.div_pow2(3)] {
                let q = x.checked_div(y).unwrap_or_else(|| panic!("{x:?} / {y:?} should divide"));
                assert_eq!(q.mul(y), x, "{x:?} / {y:?} did not round-trip");
            }
        }

        // 1 + ω is the case that defeats the naive x·conj(y)/|y|² route, because
        // |1+ω|² = 2 + √2 is real but irrational. The field norm is 2 and it works.
        let y = Amp::ONE.add(Amp::OMEGA);
        assert!(close(y.mul(y.conj()).to_c64(), 2.0 + 2f64.sqrt(), 0.0));
        let q = y.checked_div(y).expect("y/y = 1");
        assert_eq!(q, Amp::ONE);
        let two_y = y.mul(Amp::int(2));
        assert_eq!(two_y.checked_div(y), Some(Amp::int(2)));
        let prod = y.mul(Amp::OMEGA);
        assert_eq!(prod.checked_div(y), Some(Amp::OMEGA));

        // Division that genuinely leaves the ring is declined, not rounded.
        assert_eq!(Amp::ONE.checked_div(Amp::int(3)), None);
        assert_eq!(Amp::ONE.checked_div(Amp::ZERO), None);
        assert_eq!(Amp::ZERO.checked_div(Amp::OMEGA), Some(Amp::ZERO));
    }

    #[test]
    fn the_table_interns_and_memoises() {
        let mut t = AmpTable::new();
        assert_eq!(t.intern(Amp::ZERO), AMP_ZERO);
        assert_eq!(t.intern(Amp::ONE), AMP_ONE);
        // Equal values reached differently must intern to the same id.
        let a = t.intern(Amp::ONE.div_sqrt2());
        let b = t.intern(Amp { a: 0, b: 1, c: 0, d: -1, k: 2 }.normalized());
        assert_eq!(a, b);
        let n0 = t.len();
        assert_eq!(t.mul(a, b), t.mul(b, a));
        assert_eq!(t.mul(a, AMP_ONE), a);
        assert_eq!(t.mul(a, AMP_ZERO), AMP_ZERO);
        // a·a = 1/2
        let sq = t.mul(a, a);
        assert_eq!(t.get(sq), Amp::ONE.div_pow2(1));
        assert!(t.len() >= n0);
    }

    #[test]
    fn overflow_is_reported_not_wrapped() {
        let big = Amp { a: i128::MAX, b: 0, c: 0, d: 0, k: 0 };
        assert!(big.checked_add(big).is_none());
        assert!(big.checked_mul(big).is_none());
        assert!(Amp { a: i128::MIN, b: 0, c: 0, d: 0, k: 0 }.checked_neg().is_none());
    }
}
