//! NVFP4 round trip, 16 values a group, as Kolibri 1.1's reference
//! (transformers kolibri1_1 L45-58 @3df5bbbfa2).
//!
//! Port of `zig/src/core/nvfp4_round.zig` (194 lines). Upstream's `hazards`
//! takes `std.Random`; the port's walk fills with a splitmix stand-in, as the
//! workspace's other random walks do.

/// Values a group holds.
///
/// Upstream: `nvfp4_round.zig:4  pub const group`.
pub const GROUP: usize = 16;

/// The smallest scale (T2 L52): e4m3's smallest subnormal, so an all-zero
/// group stays zero.
///
/// Upstream: `nvfp4_round.zig:6  pub const min_scale`.
pub const MIN_SCALE: f32 = 1.0 / 512.0;

/// `x` to the nearest integer, ties to the even one (Zig's `@round` breaks
/// ties away from zero).
fn rne(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 || (d == 0.5 && f.rem_euclid(2.0) == 1.0) {
        f + 1.0
    } else {
        f
    }
}

/// A group's scale (T2 L52): `amax / 6` in fp32, clamped to `[2^-9, 448]`,
/// rounded to e4m3 (nearest, ties to even).
///
/// Upstream: `nvfp4_round.zig:16  pub fn scaleOf`.
pub fn scale_of(amax: f32) -> f32 {
    let s: f64 = f64::from((amax / 6.0).clamp(MIN_SCALE, 448.0));
    // e4m3: 3 mantissa bits from 2^-6 up, a fixed 2^-9 quantum below; the
    // clamp keeps it finite.
    let q: f64 = if s < 1.0 / 64.0 {
        1.0 / 512.0
    } else {
        // frexp(s).exponent - 4, from the exact binary exponent.
        let e = i32::from(((s.to_bits() >> 52) & 0x7ff) as u16) - 1023;
        2f64.powi(e - 3)
    };
    (rne(s / q) * q) as f32
}

/// One group in place (T2 L51-58): `x / scale` in fp32, the nearest e2m1
/// (ties even, `|q| <= 6`), times the scale.
///
/// Upstream: `nvfp4_round.zig:24  pub fn roundGroup`.
pub fn round_group(v: &mut [f32; GROUP]) {
    let mut amax: f32 = 0.0;
    for &x in v.iter() {
        // A NaN makes the whole group NaN (its amax is NaN); an infinity
        // saturates at 6 * 448.
        if x.is_nan() {
            *v = [f32::NAN; GROUP];
            return;
        }
        amax = amax.max(x.abs());
    }
    let s = scale_of(amax);
    for x in v.iter_mut() {
        // fp32 division (T2 L53), then e2m1's spacing: 0.5 below 2, 1 below
        // 4, 2 up to 6.
        let q = f64::from(*x / s);
        let m = q.abs().min(6.0);
        let step: f64 = if m < 2.0 {
            0.5
        } else if m < 4.0 {
            1.0
        } else {
            2.0
        };
        *x = ((rne(m / step) * step).copysign(q) as f32) * s;
    }
}

/// A row of whole groups in place.
///
/// Upstream: `nvfp4_round.zig:43  pub fn roundRow`.
///
/// # Panics
/// When the row is not whole groups (upstream asserts in debug; the port
/// keeps the check in every profile).
pub fn round_row(x: &mut [f32]) {
    assert!(
        x.len() % GROUP == 0,
        "row of {} is not whole groups",
        x.len()
    );
    for g in x.chunks_exact_mut(GROUP) {
        round_group(g.try_into().expect("a whole group"));
    }
}

/// bf16 values in place (whole groups): widened, rounded as [`round_group`],
/// back to bf16 (exact; NaN: `0x7fc0`).
///
/// Upstream: `nvfp4_round.zig:50  pub fn roundBf16`.
///
/// # Panics
/// When the slice is not whole groups.
pub fn round_bf16(x: &mut [u16]) {
    assert!(
        x.len() % GROUP == 0,
        "row of {} is not whole groups",
        x.len()
    );
    for g in x.chunks_exact_mut(GROUP) {
        let mut v = [0f32; GROUP];
        for (f, &b) in v.iter_mut().zip(g.iter()) {
            *f = f32::from_bits(u32::from(b) << 16);
        }
        round_group(&mut v);
        for (&f, b) in v.iter().zip(g.iter_mut()) {
            *b = if f.is_nan() {
                0x7fc0
            } else {
                (f.to_bits() >> 16) as u16
            };
        }
    }
}

/// Two backends' outputs agree: equal bits (signed zero too), or both NaN
/// (any payload: the poisoned group).
///
/// Upstream: `nvfp4_round.zig:62  pub fn same`.
pub fn same(a: u16, b: u16) -> bool {
    fn nan(x: u16) -> bool {
        x & 0x7f80 == 0x7f80 && x & 0x7f != 0
    }
    a == b || (nan(a) && nan(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A splitmix64 stand-in for `std.Random`.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn signed(&mut self) -> f64 {
            self.unit() * 2.0 - 1.0
        }

        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next() % (hi - lo + 1) as u64) as i32
        }

        fn index(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Upstream's `hazards` with the splitmix stand-in: a group a hazard in
    /// turn (witness, ties, clamps, -0, subnormals, inf, NaN).
    fn hazards(rng: &mut Rng, out: &mut [u16]) {
        assert!(out.len() % GROUP == 0);
        for x in out.iter_mut() {
            // Spreads 2^-14 .. 2^12, both signs.
            let v = (rng.signed() * 2f64.powi(rng.range(-14, 12))) as f32;
            let bits = v.to_bits();
            *x = ((bits.wrapping_add(0x7fff)).wrapping_add((bits >> 16) & 1) >> 16) as u16;
        }
        for g in 0..out.len() / GROUP {
            let v = &mut out[g * GROUP..][..GROUP];
            match g % 10 {
                // The division witness: 0x3d16 / scale 0.029296875 is 1.25 in
                // fp32, 1.2500001 by a reciprocal.
                0 => {
                    v.fill(0);
                    v[0] = 0x3e2f;
                    v[1] = 0x3d16;
                }
                // amax 6 (scale 1): every e2m1 midpoint 0.25 .. 5, both signs,
                // and grid points.
                1 => {
                    let mids = [
                        0x40c0u16, 0x3e80, 0x3f40, 0x3fa0, 0x3fe0, 0x4020, 0x4060, 0x40a0, 0xbe80,
                        0xc020, 0xc0a0, 0, 0x8000, 0x3f00, 0x4000, 0x4080,
                    ];
                    v.copy_from_slice(&mids);
                }
                // All -0: scale 2^-9, every value -0.
                2 => v.fill(0x8000),
                // Positive subnormals: the scale's lower clamp.
                3 => {
                    for (i, x) in v.iter_mut().enumerate() {
                        *x = (1 + i * 7) as u16;
                    }
                }
                // +inf: scale 448, the value 6 * 448.
                4 => v[3] = 0x7f80,
                // A NaN: the whole group NaN.
                5 => v[9] = 0x7fc1,
                // The largest bf16: the scale clamped at 448.
                6 => v[0] = 0x7f7f,
                // -inf.
                7 => v[5] = 0xff80,
                _ => {}
            }
        }
    }

    /// Mirrors nvfp4_round.zig:142: the division witness, signed zero and
    /// NaN groups; `same()` reads NaN as a class.
    #[test]
    fn bf16_rows_round_the_division_witness_signed_zero_and_nan_groups() {
        let mut x = [0u16; 10 * GROUP];
        hazards(&mut Rng(7), &mut x);
        round_bf16(&mut x);
        // 0.029296875: the tie 1.25 went to 1, not up to 1.5.
        assert_eq!(x[1], 0x3cf0);
        assert_eq!(x[2 * GROUP], 0x8000);
        for &b in &x[5 * GROUP..][..GROUP] {
            assert!(same(b, 0x7fc0), "{b:#06x}");
        }
        assert!(!same(0x8000, 0) && same(0x7fc1, 0xffc0));
    }

    /// The rule from its definition, apart from the code above: e4m3 and
    /// e2m1 as value lists, nearest with ties to even.
    struct Model {
        /// Planted: e2m1 ties away from zero (T2 rounds ties to even).
        away: bool,
    }

    fn nearest(grid: &[f64], a: f64, away: bool) -> f64 {
        let mut best = 0;
        for (i, &g) in grid.iter().enumerate() {
            let d = (a - g).abs();
            let bd = (a - grid[best]).abs();
            if d < bd || (d == bd && if away { g > grid[best] } else { i % 2 == 0 }) {
                best = i;
            }
        }
        grid[best]
    }

    fn e4m3_grid() -> [f64; 127] {
        let mut out = [0.0; 127];
        for (b, o) in out.iter_mut().enumerate() {
            let e = (b / 8) as i32;
            let m = (b % 8) as f64;
            *o = if e == 0 {
                m / 512.0
            } else {
                (1.0 + m / 8.0) * 2f64.powi(e - 7)
            };
        }
        out
    }

    impl Model {
        fn group(&self, v: &mut [f32; GROUP]) {
            let mut amax: f64 = 0.0;
            for &x in v.iter() {
                amax = amax.max(f64::from(x).abs());
            }
            // T2 divides in fp32: one rounding.
            let raw: f32 = (amax as f32) / 6.0;
            let grid = e4m3_grid();
            let s: f32 = nearest(&grid, f64::from(raw).clamp(1.0 / 512.0, 448.0), false) as f32;
            let e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            for x in v.iter_mut() {
                let q: f32 = *x / s;
                let mag = nearest(&e2m1, f64::from(q).abs().min(6.0), self.away);
                *x = (mag.copysign(f64::from(q)) as f32) * s;
            }
        }
    }

    /// Mirrors nvfp4_round.zig:153: equal to the rule's model on random,
    /// tied and edge groups; ties away from zero is a different rule.
    #[test]
    fn the_round_trip_equals_the_rules_model_on_random_tied_and_edge_groups() {
        let mut rng = Rng(1126);
        for groups in 0..4000 {
            let mut a = [0f32; GROUP];
            let spread = 2f32.powi(rng.range(-14, 12));
            for x in a.iter_mut() {
                *x = (rng.signed() * f64::from(spread)) as f32;
            }
            if groups % 7 == 0 {
                a[rng.index(GROUP)] = 0.0;
            }
            if groups % 5 == 0 {
                // Exact e2m1 midpoints under a scale of 1: amax 6, then 0.25,
                // 0.75, 1.25, 2.5, 3.5, 5.
                let mids = [
                    6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -2.5, -5.0,
                ];
                for (i, m) in mids.iter().enumerate() {
                    a[i] = *m;
                }
            }
            let mut b = a;
            round_group(&mut a);
            Model { away: false }.group(&mut b);
            for (&x, &y) in a.iter().zip(&b) {
                assert_eq!(x.to_bits(), y.to_bits(), "{x} vs {y}");
            }
        }

        let mut zero = [0f32; GROUP];
        round_group(&mut zero);
        assert!(zero.iter().all(|&x| x == 0.0));

        let mut loud = [1f32; GROUP];
        loud[3] = f32::INFINITY;
        round_group(&mut loud);
        assert_eq!(loud[3], 6.0 * 448.0);

        let mut nan = [1f32; GROUP];
        nan[9] = f32::NAN;
        round_group(&mut nan);
        assert!(nan.iter().all(|x| x.is_nan()));

        // Planted: ties away from zero rounds 0.25 to 0.5 and 2.5 to 3 under a
        // scale of 1; the rule gives 0 and 2.
        let mut tie = [0f32; GROUP];
        tie[0] = 6.0;
        tie[1] = 0.25;
        tie[2] = 2.5;
        let mut away = tie;
        round_group(&mut tie);
        Model { away: true }.group(&mut away);
        assert!(tie[1] == 0.0 && tie[2] == 2.0 && away[1] == 0.5 && away[2] == 3.0);
    }
}
