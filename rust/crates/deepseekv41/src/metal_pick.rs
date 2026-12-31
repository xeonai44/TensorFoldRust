//! The greedy and sampled picks over a logits row; kept apart from the
//! device target so the host rule stays pure.
//!
//! Port of `zig/src/families/deepseek_v41/metal/pick.zig` (66 lines, inline
//! walk `:45` mirrored). Labelled adaptation: upstream's `Target` scratch
//! (`pick_vals`, `pick_ids`, allocator) becomes [`PickScratch`], and the
//! vectorized 16-wide scan is written as equivalent scalar loops with the
//! same first-maximum/ties-to-lower-id and NaN fallback semantics.

use tensorfold_lanes::sampling::{self, Sampling, SamplingError};

/// The keyed pick's scratch: one float64 copy of a row and the vocabulary's
/// ids. Upstream `Target` holds `pick_vals` (`picks.rows * vocab`) and
/// `pick_ids` (`vocab`, filled `0..vocab`) beside its allocator.
#[derive(Clone, Debug, PartialEq)]
pub struct PickScratch {
    pub vals: Vec<f64>,
    pub ids: Vec<u64>,
}

impl PickScratch {
    /// The target's pick buffers for `vocab` ids (`target.zig:106-110`).
    #[must_use]
    pub fn new(vocab: usize) -> Self {
        PickScratch {
            vals: vec![0.0; crate::metal_picks::ROWS * vocab],
            ids: (0..vocab as u64).collect(),
        }
    }
}

/// The pick's refusals (upstream's inferred error set plus safe bounds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RowTooLong,
    PickOverflow,
    Sampling(SamplingError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::RowTooLong => f.write_str("RowTooLong"),
            Error::PickOverflow => f.write_str("PickOverflow"),
            Error::Sampling(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<SamplingError> for Error {
    fn from(e: SamplingError) -> Self {
        Error::Sampling(e)
    }
}

/// The keyed choice of a logits row over the whole vocabulary (greedy: the
/// first maximum, ties to the lower id).
///
/// Upstream: `metal/pick.zig:9  pub fn choose`.
///
/// # Errors
/// [`Error::RowTooLong`] when the row exceeds the scratch's vocabulary,
/// [`Error::PickOverflow`] past `u32`, or the sampler's own refusal.
pub fn choose(
    scratch: &mut PickScratch,
    row: &[f32],
    draw: u64,
    smp: Option<Sampling>,
) -> Result<u32, Error> {
    let Some(s) = smp else {
        return Ok(argmax(row));
    };
    if s.temperature <= 0.0 {
        return Ok(argmax(row));
    }
    if row.len() > scratch.ids.len() || row.len() > scratch.vals.len() {
        return Err(Error::RowTooLong);
    }
    for (v, &x) in scratch.vals[..row.len()].iter_mut().zip(row) {
        *v = f64::from(x);
    }
    let id = sampling::choose(
        &scratch.vals[..row.len()],
        &scratch.ids[..row.len()],
        draw,
        s,
    )?;
    u32::try_from(id).map_err(|_| Error::PickOverflow)
}

/// The first maximum, ties to the lower id, with a row holding a NaN taking
/// the scalar scan.
///
/// Upstream: `metal/pick.zig:23  pub fn argmax`.
#[must_use]
pub fn argmax(row: &[f32]) -> u32 {
    let nan = row.iter().any(|x| x.is_nan());
    if nan {
        return scan(row);
    }
    let mut m = f32::NEG_INFINITY;
    for &x in row {
        if x > m {
            m = x;
        }
    }
    for (j, &x) in row.iter().enumerate() {
        if x == m {
            return j as u32;
        }
    }
    0
}

/// The scalar scan: `x > row[best]`, first on ties.
///
/// Upstream: `metal/pick.zig:43  pub fn scan`.
#[must_use]
pub fn scan(row: &[f32]) -> u32 {
    let mut best: usize = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic finite floats (labelled adaptation for Zig's
    /// `std.Random.DefaultPrng` normal draws; the walk only compares the two
    /// scans on the same rows).
    struct Rng(u64);

    impl Rng {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 32) as u32
        }

        fn float(&mut self) -> f32 {
            let u = self.next_u32() as f64 / f64::from(u32::MAX);
            (u * 2.0 - 1.0) as f32
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next_u32() as usize) % n
        }
    }

    /// Mirrors `metal/pick.zig:45` "argmax: the first maximum, NaN rows as
    /// the scalar scan".
    #[test]
    fn argmax_first_maximum_nan_rows_as_scalar_scan() {
        let mut rng = Rng(7);
        let mut row = vec![0f32; 129280];
        for k in 0..200usize {
            for x in &mut row {
                *x = rng.float();
            }
            if k % 5 == 1 {
                let at = rng.below(row.len());
                row[at] = 9.0;
            }
            if k % 5 == 2 {
                let at = rng.below(row.len());
                row[at] = f32::NAN;
            }
            if k % 5 == 3 {
                row.fill(f32::NEG_INFINITY);
            }
            if k % 5 == 4 {
                let at = rng.below(7);
                row[at] = f32::NAN;
            }
            assert_eq!(scan(&row), argmax(&row), "case {k}");
        }
    }
}
