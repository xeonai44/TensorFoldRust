//! MiniMax-M3 Metal's prompt pass: the host opening admission, image-row
//! planning and tap-generation check.
//!
//! Host subset of `zig/src/families/minimax_m3/prompt_pass.zig`: `within`
//! (`:66`), `opening`'s validation/budget/restore-room arithmetic (`:118-151`)
//! and `encodeImages`' validation/span selection (`:157-171`). The Metal
//! `Pass` buffer, `whole`/`step`/`cancel`/`forget`, forward run, drafter sink,
//! image tower encode and snapshot restore stay device-bound gaps.

use crate::config::Config;
use crate::prefill_steps::{Held, holds};
use crate::state;

/// A tap scratch's host fields: a chunk's rows written at forward `gen`.
///
/// Upstream: `state.zig:202  pub const Tap` (`start`, `rows`; a null `buf`
/// is `None` here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tap {
    pub start: u64,
    pub rows: usize,
}

/// Whether a chunk's rows `tap`, written at forward `gen`, hold
/// `[start, start + count)` at forward `now`.
///
/// Upstream: `prompt_pass.zig:66  pub fn within`.
#[must_use]
pub fn within(tap: Option<Tap>, generation: u64, now: u64, start: u64, count: u32) -> bool {
    let Some(t) = tap else {
        return false;
    };
    holds(
        Held {
            start: t.start,
            rows: t.rows,
            generation,
        },
        now,
        start,
        count,
    )
}

/// The prompt-pass refusals belonging to the host opening/planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidMiniMaxPrompt,
    MiniMaxCachesFull,
    InvalidMiniMaxImage,
    NoMiniMaxVision,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidMiniMaxPrompt => "InvalidMiniMaxPrompt",
            Error::MiniMaxCachesFull => "MiniMaxCachesFull",
            Error::InvalidMiniMaxImage => "InvalidMiniMaxImage",
            Error::NoMiniMaxVision => "NoMiniMaxVision",
        })
    }
}

impl std::error::Error for Error {}

/// What opening a pass reserves for one stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opening {
    /// `ids.len + max_new + 1` cache slots.
    pub capacity: usize,
    /// `cacheBytes(config, capacity)`.
    pub need: u64,
}

/// The host half of `prompt_pass.zig:118-140` (`opening`): reject an empty
/// prompt, one that overruns the stream capacity, or an already-open stream;
/// reserve `cacheBytes` for `prompt_len + max_new + 1` slots against `held`
/// and `budget`.
///
/// # Errors
/// [`Error::InvalidMiniMaxPrompt`] or [`Error::MiniMaxCachesFull`].
pub fn open_plan(
    c: &Config,
    prompt_len: usize,
    max_new: usize,
    stream_capacity: usize,
    already_cached: bool,
    held: u64,
    budget: u64,
) -> Result<Opening, Error> {
    let over = prompt_len
        .checked_add(max_new)
        .is_none_or(|end| end > stream_capacity);
    if prompt_len == 0 || over || already_cached {
        return Err(Error::InvalidMiniMaxPrompt);
    }
    let capacity = prompt_len + max_new + 1;
    let need = state::cache_bytes(c, capacity) as u64;
    let Some(total) = held.checked_add(need) else {
        return Err(Error::MiniMaxCachesFull);
    };
    if total > budget {
        return Err(Error::MiniMaxCachesFull);
    }
    Ok(Opening { capacity, need })
}

/// A stream image's host placement fields (upstream `lanes` `stream.Image`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub at: usize,
    pub tokens: usize,
    pub gh: usize,
    pub gw: usize,
}

/// One image's tower rows in the pass's buffer.
///
/// Upstream: `forward.zig:116  pub const Span` (host `at`/`n` fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub at: usize,
    pub tokens: usize,
}

/// The host half of `encodeImages` (`prompt_pass.zig:157-171`): validate
/// every image's extent and `tokens * 4 == gh * gw`, take the rows past
/// `from`, and require a vision tower only when some rows remain.
///
/// # Errors
/// [`Error::InvalidMiniMaxImage`] or [`Error::NoMiniMaxVision`].
pub fn image_plan(
    prompt_len: usize,
    from: usize,
    images: &[Image],
    has_vision: bool,
) -> Result<Option<Vec<ImageSpan>>, Error> {
    let mut total = 0usize;
    for im in images {
        if im.at.saturating_add(im.tokens) > prompt_len
            || im.tokens.saturating_mul(4) != im.gh.saturating_mul(im.gw)
        {
            return Err(Error::InvalidMiniMaxImage);
        }
        if im.at.saturating_add(im.tokens) > from {
            total = total.saturating_add(im.tokens);
        }
    }
    if total == 0 {
        return Ok(None);
    }
    if !has_vision {
        return Err(Error::NoMiniMaxVision);
    }
    let spans = images
        .iter()
        .filter(|im| im.at.saturating_add(im.tokens) > from)
        .map(|im| ImageSpan {
            at: im.at,
            tokens: im.tokens,
        })
        .collect();
    Ok(Some(spans))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config::default()
    }

    /// Port-added: opening validation and cache-budget arithmetic mirror
    /// `prompt_pass.zig:118-140`.
    #[test]
    fn opening_admits_and_refuses_by_prompt_and_budget() {
        let c = cfg();
        assert_eq!(
            open_plan(&c, 0, 4, 1024, false, 0, u64::MAX),
            Err(Error::InvalidMiniMaxPrompt)
        );
        assert_eq!(
            open_plan(&c, 1020, 5, 1024, false, 0, u64::MAX),
            Err(Error::InvalidMiniMaxPrompt)
        );
        assert_eq!(
            open_plan(&c, 4, 4, 1024, true, 0, u64::MAX),
            Err(Error::InvalidMiniMaxPrompt)
        );
        let ok = open_plan(&c, 1020, 4, 1024, false, 0, u64::MAX).unwrap();
        assert_eq!(ok.capacity, 1025);
        assert_eq!(ok.need, state::cache_bytes(&c, 1025) as u64);
        let tight = open_plan(&c, 4, 1, 8, false, 100, u64::MAX).unwrap();
        assert_eq!(tight.capacity, 6);
        assert_eq!(tight.need, state::cache_bytes(&c, 6) as u64);
        let budget = 100 + tight.need;
        assert_eq!(open_plan(&c, 4, 1, 8, false, 100, budget).unwrap(), tight);
        assert_eq!(
            open_plan(&c, 4, 1, 8, false, 101, budget),
            Err(Error::MiniMaxCachesFull)
        );
        // the budget comparison saturates instead of wrapping
        assert_eq!(
            open_plan(&c, 4, 1, 8, false, u64::MAX - 1, u64::MAX),
            Err(Error::MiniMaxCachesFull)
        );
    }

    /// Port-added: image rows validate the extent and 4:1 token ratio, skip
    /// images entirely at or before `from`, and require vision only when
    /// rows remain (`prompt_pass.zig:157-171`).
    #[test]
    fn image_plan_validates_and_skips_restored_rows() {
        let imgs = [
            Image {
                at: 4,
                tokens: 4,
                gh: 4,
                gw: 4,
            },
            Image {
                at: 10,
                tokens: 8,
                gh: 8,
                gw: 4,
            },
        ];
        assert_eq!(
            image_plan(20, 0, &imgs, true).unwrap(),
            Some(vec![
                ImageSpan { at: 4, tokens: 4 },
                ImageSpan { at: 10, tokens: 8 },
            ])
        );
        assert_eq!(
            image_plan(20, 8, &imgs, true).unwrap(),
            Some(vec![ImageSpan { at: 10, tokens: 8 }])
        );
        assert_eq!(image_plan(20, 18, &imgs, false).unwrap(), None);
        assert_eq!(image_plan(20, 0, &[], false).unwrap(), None);
        assert_eq!(image_plan(20, 0, &imgs, false), Err(Error::NoMiniMaxVision));
        assert_eq!(
            image_plan(17, 0, &imgs, true),
            Err(Error::InvalidMiniMaxImage)
        );
        let bad_ratio = [Image {
            at: 0,
            tokens: 4,
            gh: 2,
            gw: 3,
        }];
        assert_eq!(
            image_plan(20, 0, &bad_ratio, true),
            Err(Error::InvalidMiniMaxImage)
        );
        // validation runs over every image even when an earlier one is skipped
        let bad_late = [
            Image {
                at: 0,
                tokens: 4,
                gh: 4,
                gw: 4,
            },
            Image {
                at: 18,
                tokens: 4,
                gh: 4,
                gw: 4,
            },
        ];
        assert_eq!(
            image_plan(20, 4, &bad_late, true),
            Err(Error::InvalidMiniMaxImage)
        );
    }

    /// Port-added: tap holds are generation-checked and only a present tap
    /// can hold rows (`prompt_pass.zig:66-69`).
    #[test]
    fn within_checks_generation_and_contiguity() {
        let tap = Some(Tap { start: 10, rows: 8 });
        assert!(within(tap, 3, 3, 12, 4));
        assert!(within(tap, 3, 3, 10, 8));
        assert!(!within(tap, 3, 4, 10, 1));
        assert!(!within(tap, 3, 3, 9, 1));
        assert!(!within(tap, 3, 3, 16, 3));
        assert!(!within(tap, 3, 3, 10, 0));
        assert!(!within(None, 3, 3, 10, 1));
    }
}
