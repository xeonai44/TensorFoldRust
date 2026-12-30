//! A window's keyed picks: each row's pick is a function of its logits, draw
//! and sampling alone.
//!
//! Port of `zig/src/families/deepseek_v41/metal/picks.zig` (74 lines, inline
//! walk `:46` mirrored). Labelled adaptation: rows run sequentially over the
//! same per-row scratch slots instead of spawning one host thread per row
//! (each row is independent, so the picks are identical); slices are checked
//! before indexing and return [`Error::BadShape`].

use tensorfold_lanes::sampling::{self, Sampling, SamplingError};

/// Rows of a window picked at once (later rows wait for a thread of their own).
///
/// Upstream: `metal/picks.zig:8  pub const rows`.
pub const ROWS: usize = 8;

/// The keyed pick's refusals (upstream's inferred error set plus safe bounds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadShape,
    PickOverflow,
    Sampling(SamplingError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadShape => f.write_str("BadShape"),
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

/// Each row's keyed pick (row `r` drawn at `draws[r]`): rows past the first
/// on threads, each with its own row of `vals` (host adaptation: sequential
/// batches of [`ROWS`] over `vals[r * V ..][..V]`).
///
/// Upstream: `metal/picks.zig:11  pub fn keyed`.
///
/// # Errors
/// [`Error::BadShape`] when the buffers cannot hold the rows, or the
/// sampler's own refusal.
pub fn keyed(
    logits: &[f32],
    draws: &[u64],
    s: Sampling,
    vals: &mut [f64],
    ids: &[u64],
    out: &mut [u32],
) -> Result<(), Error> {
    let v = ids.len();
    let rows = draws.len();
    if logits.len() < rows.saturating_mul(v)
        || vals.len() < ROWS.saturating_mul(v)
        || out.len() < rows
    {
        return Err(Error::BadShape);
    }
    let mut at: usize = 0;
    while at < rows {
        let n = ROWS.min(rows - at);
        for r in 0..n {
            let row = &logits[(at + r) * v..][..v];
            let slot = &mut vals[r * v..][..v];
            for (dst, &x) in slot.iter_mut().zip(row) {
                *dst = f64::from(x);
            }
            let id = sampling::choose(slot, ids, draws[at + r], s)?;
            out[at + r] = u32::try_from(id).map_err(|_| Error::PickOverflow)?;
        }
        at += ROWS;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
            ((u * 2.0 - 1.0) * 3.0) as f32
        }
    }

    /// Mirrors `metal/picks.zig:46` "keyed picks of a window's rows on
    /// threads equal each row picked alone" (host loop sequential; the
    /// deterministic generator substitutes for `std.Random.DefaultPrng`).
    #[test]
    fn keyed_picks_of_window_rows_equal_each_row_picked_alone() {
        let v = 3001usize;
        let n = 11usize;
        let mut rng = Rng(4103);
        let mut logits = vec![0f32; n * v];
        for x in &mut logits {
            *x = rng.float();
        }
        let ids: Vec<u64> = (0..v as u64).collect();
        let mut vals = vec![0f64; ROWS * v];
        let draws: Vec<u64> = (0..n as u64).map(|i| 900 + i).collect();
        // the default top-k and top-p, the whole vocabulary (one pass), a nucleus without top-k (the sort)
        let cases = [
            Sampling {
                seed: 7,
                temperature: 0.9,
                ..Sampling::default()
            },
            Sampling {
                seed: 8,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            },
            Sampling {
                seed: 9,
                temperature: 0.7,
                top_k: 0,
                top_p: 0.8,
                min_p: 0.0,
            },
        ];
        for s in cases {
            let mut got = vec![0u32; n];
            keyed(&logits, &draws, s, &mut vals, &ids, &mut got).expect("keyed picks");
            for r in 0..n {
                let mut one = vec![0f64; v];
                for (dst, &x) in one.iter_mut().zip(&logits[r * v..][..v]) {
                    *dst = f64::from(x);
                }
                let want = sampling::choose(&one, &ids, draws[r], s).expect("alone");
                assert_eq!(u32::try_from(want).expect("u32"), got[r], "row {r}");
            }
        }
    }
}
