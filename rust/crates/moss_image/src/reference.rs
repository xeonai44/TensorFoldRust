//! A run's rows against exact ones, gated by the reference implementation's
//! own distance from them.
//!
//! Port of `zig/src/families/moss_image/reference.zig` (169 lines).

use crate::host;

/// One comparison's measures (reference.zig:5 Match).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Match {
    pub max_abs: f64,
    pub cosine: f64,
    pub worst_row: f64,
    pub worst_at: usize,
}

/// A value compared as f64 (u16 widened through bf16).
pub trait Sample: Copy {
    fn to_f64(self) -> f64;
}

impl Sample for u16 {
    fn to_f64(self) -> f64 {
        f64::from(host::widen(self))
    }
}

impl Sample for f32 {
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Sample for f64 {
    fn to_f64(self) -> f64 {
        self
    }
}

/// Largest absolute difference, cosine and the largest relative L2 error of
/// one row of `width` (reference.zig:8 match).
pub fn matching<T: Sample, U: Sample>(ours: &[T], theirs: &[U], width: usize) -> Match {
    measure(ours, theirs, width, false)
}

/// `theirs` rounded to bf16 against itself: the closest a bf16 result can be
/// (reference.zig:13 rounding).
pub fn rounding(theirs: &[f32], width: usize) -> Match {
    measure(theirs, theirs, width, true)
}

fn measure<T: Sample, U: Sample>(
    ours: &[T],
    theirs: &[U],
    width: usize,
    rounded: bool,
) -> Match {
    let mut dot: f64 = 0.0;
    let mut aa: f64 = 0.0;
    let mut bb: f64 = 0.0;
    let mut m = Match::default();
    let mut row = 0usize;
    while row < ours.len() {
        let mut rd: f64 = 0.0;
        let mut rb: f64 = 0.0;
        for j in 0..width {
            let h = ours[row + j];
            let a: f64 = if rounded {
                f64::from(host::round(h.to_f64() as f32))
            } else {
                h.to_f64()
            };
            let b = theirs[row + j].to_f64();
            let d = a - b;
            dot += a * b;
            aa += a * a;
            bb += b * b;
            rd += d * d;
            rb += b * b;
            m.max_abs = m.max_abs.max(d.abs());
        }
        let rel = (rd / rb.max(1e-30)).sqrt();
        if rel > m.worst_row {
            m.worst_row = rel;
            m.worst_at = row / width;
        }
        row += width;
    }
    m.cosine = dot / (aa * bb).sqrt();
    m
}

/// How far a result may be from exact: this many times the reference's
/// distance (reference.zig:47).
pub const FACTOR: f64 = 2.0;

/// A gate's verdict (reference.zig:49 Verdict).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Verdict {
    pub pass: bool,
    pub cosine_err: f64,
    pub cosine_limit: f64,
    pub row: f64,
    pub row_at: usize,
    pub row_limit: f64,
}

/// Ours against float32: its cosine error and worst row each within
/// [`FACTOR`] of the bf16 reference's or rounding's (reference.zig:52 gate).
pub fn gate(ours: Match, reference: Match, rounded: Match) -> Verdict {
    within(
        ours,
        Match {
            max_abs: 0.0,
            cosine: reference.cosine.min(rounded.cosine),
            worst_row: reference.worst_row.max(rounded.worst_row),
            worst_at: 0,
        },
    )
}

/// The farther of two reference runs from exact, in each measure
/// (reference.zig:57 wider).
pub fn wider(a: Match, b: Match) -> Match {
    let row = if b.worst_row > a.worst_row { b } else { a };
    Match {
        max_abs: a.max_abs.max(b.max_abs),
        cosine: a.cosine.min(b.cosine),
        worst_row: row.worst_row,
        worst_at: row.worst_at,
    }
}

/// Ours against exact rows: its cosine error and worst row each within
/// [`FACTOR`] of the reference's (reference.zig:63 within).
pub fn within(ours: Match, reference: Match) -> Verdict {
    let cosine_limit = FACTOR * (1.0 - reference.cosine);
    let row_limit = FACTOR * reference.worst_row;
    let cosine_err = 1.0 - ours.cosine;
    Verdict {
        pass: cosine_err <= cosine_limit && ours.worst_row <= row_limit,
        cosine_err,
        cosine_limit,
        row: ours.worst_row,
        row_at: ours.worst_at,
        row_limit,
    }
}

/// A check passes only when every gate passes and the repeat gave the same
/// bytes (reference.zig:78 accept).
pub fn accept(verdicts: &[Verdict], repeat: bool) -> bool {
    verdicts.iter().all(|v| v.pass) && repeat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::Rng;

    const COLS: usize = 64;
    const N: usize = 8;

    fn synthetic(out: &mut [f32], seed: u64) {
        let mut rng = Rng::new(seed);
        for x in out {
            *x = rng.norm() * 3.0;
        }
    }

    fn bf16_of(out: &mut [u16], from: &[f32]) {
        for (o, x) in out.iter_mut().zip(from) {
            *o = host::bf16(*x);
        }
    }

    /// Upstream's first walk (reference.zig:95): a result as close as the
    /// bf16 reference passes.
    #[test]
    fn a_result_as_close_as_the_reference_passes() {
        let mut exact = [0f32; COLS * N];
        synthetic(&mut exact, 1);
        let mut reference = [0f32; COLS * N];
        for (i, (r, x)) in reference.iter_mut().zip(exact).enumerate() {
            let sign: f32 = if i % 3 == 0 { 1.0 } else { -1.0 };
            *r = host::round(x * (1.0 + 0.004 * sign));
        }
        let mut ours = [0u16; COLS * N];
        bf16_of(&mut ours, &exact);
        let v = gate(
            matching(&ours, &exact, COLS),
            matching(&reference, &exact, COLS),
            rounding(&exact, COLS),
        );
        assert!(v.pass);
        assert!(accept(&[v], true));
    }

    /// Upstream's second walk (reference.zig:107): a planted mismatch fails
    /// even when its repeat is identical.
    #[test]
    fn a_planted_mismatch_fails_even_when_repeated() {
        let mut exact = [0f32; COLS * N];
        synthetic(&mut exact, 2);
        let mut reference = [0f32; COLS * N];
        for (i, (r, x)) in reference.iter_mut().zip(exact).enumerate() {
            let sign: f32 = if i % 3 == 0 { 1.0 } else { -1.0 };
            *r = host::round(x * (1.0 + 0.004 * sign));
        }
        let mut ours = [0u16; COLS * N];
        bf16_of(&mut ours, &exact);
        // one row off by 5%, the rest exact
        for (o, x) in ours[5 * COLS..][..COLS]
            .iter_mut()
            .zip(&exact[5 * COLS..][..COLS])
        {
            *o = host::bf16(x * 1.05);
        }
        let again = ours;
        let repeat = ours == again;
        let m = matching(&ours, &exact, COLS);
        let v = gate(
            m,
            matching(&reference, &exact, COLS),
            rounding(&exact, COLS),
        );
        assert!(repeat);
        assert!(!v.pass);
        assert_eq!(m.worst_at, 5);
        assert!(!accept(&[v], repeat));
    }

    /// Upstream's third walk (reference.zig:126): a different repeat fails
    /// even when every gate passes.
    #[test]
    fn a_different_repeat_fails() {
        let v = Verdict {
            pass: true,
            cosine_err: 0.0,
            cosine_limit: 1.0,
            row: 0.0,
            row_at: 0,
            row_limit: 1.0,
        };
        assert!(!accept(&[v, v], false));
    }

    /// Upstream's fourth walk (reference.zig:131): against float64, a row
    /// further off than the reference allows fails.
    #[test]
    fn a_row_further_off_than_the_reference_fails() {
        let mut f = [0f32; COLS * N];
        synthetic(&mut f, 3);
        let exact: [f64; COLS * N] = std::array::from_fn(|i| f64::from(f[i]));
        let mut theirs = [0f32; COLS * N];
        let mut ours = [0f32; COLS * N];
        for i in 0..COLS * N {
            let s: f64 = if i % 2 == 0 { 1.0 } else { -1.0 };
            theirs[i] = (exact[i] * (1.0 + 1e-5 * s)) as f32;
            ours[i] = (exact[i] * (1.0 - 1e-5 * s)) as f32;
        }
        assert!(
            within(
                matching(&ours, &exact, COLS),
                matching(&theirs, &exact, COLS)
            )
            .pass
        );
        for (o, x) in ours[3 * COLS..][..COLS]
            .iter_mut()
            .zip(&exact[3 * COLS..][..COLS])
        {
            *o = (*x * (1.0 + 1e-4)) as f32;
        }
        let v = within(
            matching(&ours, &exact, COLS),
            matching(&theirs, &exact, COLS),
        );
        assert!(!v.pass);
        assert_eq!(v.row_at, 3);
    }

    /// Upstream's fifth walk (reference.zig:150): the gate is two reference
    /// runs' spread, and a result outside it still fails.
    #[test]
    fn the_gate_is_the_reference_spread() {
        let mut exact = [0f32; COLS * N];
        synthetic(&mut exact, 4);
        // one run near rounding, the other with row 2 off by 0.5%
        let mut near = [0f32; COLS * N];
        for (r, x) in near.iter_mut().zip(exact) {
            *r = host::round(x);
        }
        let mut far = near;
        for (r, x) in far[2 * COLS..][..COLS]
            .iter_mut()
            .zip(&exact[2 * COLS..][..COLS])
        {
            *r = host::round(x * 1.005);
        }
        let spread = wider(
            matching(&near, &exact, COLS),
            matching(&far, &exact, COLS),
        );
        assert_eq!(spread.worst_at, 2);
        let mut ours = [0u16; COLS * N];
        bf16_of(&mut ours, &exact);
        for (o, x) in ours[2 * COLS..][..COLS]
            .iter_mut()
            .zip(&exact[2 * COLS..][..COLS])
        {
            *o = host::bf16(x * 1.005);
        }
        let rounded = rounding(&exact, COLS);
        // outside the nearer run's gate, inside the spread's
        assert!(
            !gate(
                matching(&ours, &exact, COLS),
                matching(&near, &exact, COLS),
                rounded
            )
            .pass
        );
        assert!(gate(matching(&ours, &exact, COLS), spread, rounded).pass);
        for (o, x) in ours[2 * COLS..][..COLS]
            .iter_mut()
            .zip(&exact[2 * COLS..][..COLS])
        {
            *o = host::bf16(x * 1.05);
        }
        assert!(!gate(matching(&ours, &exact, COLS), spread, rounded).pass);
    }
}
