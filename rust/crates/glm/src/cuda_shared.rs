//! Host admission of GLM-5.3-Flash's shared windows: several streams' verify
//! windows or whole prompts in one forward, chains per segment.
//!
//! Port of the host validation of `zig/src/families/glm/cuda_shared.zig:14`
//! `begin` (upstream `:15`–`:24`): each segment is contiguous from row 0, non-
//! empty and at most the pass's row cap, prompt buffers hold at most
//! `prompt_heads` segments, and the segments cover exactly `rows`.
//!
//! The state/device half — `State.ready` (`:21`), the `pending`/`prompt` writes
//! (`:25`–`:28`), `heads` (`:32` copies and head matmul) and `mixer` (`:40`
//! projections/chains/attention) — is CUDA runtime and remains unported.

use crate::cuda_pages::WINDOW_ROWS;
use crate::cuda_prompt_cuts::PREFILL_ROWS;
use crate::cuda_prompts::MAX_TOGETHER;

/// Prompts one prompt pass takes together (`cuda_state.zig:22  prompt_heads`).
pub const PROMPT_HEADS: usize = MAX_TOGETHER;

/// One stream's rows of a shared window: rows `row0..row0 + rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    pub row0: usize,
    pub rows: usize,
}

/// The shared-window refusal (`cuda_shared.zig:17`, `:20`, `:24` `error.BadWindow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadWindow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadWindow => "BadWindow",
        })
    }
}

impl std::error::Error for Error {}

/// Whether `segs` are a valid shared-window layout covering `rows` rows: a
/// decode window caps each segment at [`WINDOW_ROWS`], a prefill at
/// [`PREFILL_ROWS`] and at [`PROMPT_HEADS`] segments.
///
/// Upstream: `cuda_shared.zig:15  pub fn begin` (host checks at `:16`–`:24`).
///
/// Labelled adaptation: the running offset is checked with `checked_add`
/// (mapping overflow to `BadWindow`) where upstream adds unchecked; the
/// state's `ready` call and bookkeeping writes are excluded.
pub fn validate(segs: &[Seg], rows: usize, prefill: bool) -> Result<(), Error> {
    let most = if prefill { PREFILL_ROWS } else { WINDOW_ROWS };
    if prefill && segs.len() > PROMPT_HEADS {
        return Err(Error::BadWindow);
    }
    let mut at: usize = 0;
    for g in segs {
        if g.row0 != at || g.rows == 0 || g.rows > most {
            return Err(Error::BadWindow);
        }
        at = at.checked_add(g.rows).ok_or(Error::BadWindow)?;
    }
    if at != rows {
        return Err(Error::BadWindow);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: upstream `cuda_shared.zig` has no inline test for `begin`;
    /// pins its host admission rules (empty, contiguous decode window, whole
    /// prompts, row caps and segment-count cap).
    #[test]
    fn validate_admits_contiguous_decode_and_prompt_segments() {
        assert_eq!(Ok(()), validate(&[], 0, false));
        assert_eq!(Ok(()), validate(&[Seg { row0: 0, rows: 32 }], 32, false));
        assert_eq!(
            Ok(()),
            validate(
                &[
                    Seg { row0: 0, rows: 3 },
                    Seg { row0: 3, rows: 5 },
                    Seg { row0: 8, rows: 24 },
                ],
                32,
                false,
            )
        );

        // whole prompts: up to prompt_heads segments, each up to prefill_rows
        let mut prompts = [Seg { row0: 0, rows: 0 }; PROMPT_HEADS];
        for (i, g) in prompts.iter_mut().enumerate() {
            *g = Seg {
                row0: i * PREFILL_ROWS,
                rows: PREFILL_ROWS,
            };
        }
        assert_eq!(
            Ok(()),
            validate(&prompts, PROMPT_HEADS * PREFILL_ROWS, true)
        );
        assert_eq!(Ok(()), validate(&[Seg { row0: 0, rows: 7 }], 7, true));
    }

    /// Port-added: every host refusal in the upstream order.
    #[test]
    fn validate_refuses_bad_window_segments() {
        // a zero-row segment
        assert_eq!(
            Err(Error::BadWindow),
            validate(&[Seg { row0: 0, rows: 0 }], 0, false)
        );
        // a gap or out-of-order start
        assert_eq!(
            Err(Error::BadWindow),
            validate(
                &[Seg { row0: 0, rows: 2 }, Seg { row0: 3, rows: 2 }],
                5,
                false,
            )
        );
        assert_eq!(
            Err(Error::BadWindow),
            validate(
                &[Seg { row0: 4, rows: 2 }, Seg { row0: 0, rows: 2 }],
                4,
                false,
            )
        );
        // segment past the pass's row cap (32 decode, 2048 prefill)
        assert_eq!(
            Err(Error::BadWindow),
            validate(
                &[Seg {
                    row0: 0,
                    rows: WINDOW_ROWS + 1
                }],
                33,
                false
            )
        );
        assert_eq!(
            Err(Error::BadWindow),
            validate(
                &[Seg {
                    row0: 0,
                    rows: PREFILL_ROWS + 1
                }],
                2049,
                true
            )
        );
        // segments do not cover the claimed rows
        assert_eq!(
            Err(Error::BadWindow),
            validate(&[Seg { row0: 0, rows: 4 }], 5, false)
        );
        assert_eq!(
            Err(Error::BadWindow),
            validate(&[Seg { row0: 0, rows: 4 }], 3, false)
        );
        // more than prompt_heads prompt segments
        let mut too_many = Vec::from([Seg { row0: 0, rows: 1 }]);
        for i in 1..=PROMPT_HEADS {
            too_many.push(Seg { row0: i, rows: 1 });
        }
        assert_eq!(
            Err(Error::BadWindow),
            validate(&too_many, PROMPT_HEADS + 1, true)
        );
        // the same segment count is fine for a decode window
        assert_eq!(Ok(()), validate(&too_many, PROMPT_HEADS + 1, false));
        // a trailing segment past the total
        assert_eq!(
            Err(Error::BadWindow),
            validate(
                &[Seg { row0: 0, rows: 2 }, Seg { row0: 2, rows: 3 }],
                4,
                false,
            )
        );
    }
}
