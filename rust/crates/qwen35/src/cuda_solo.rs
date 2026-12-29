//! `TF_QWEN35_CHUNK_SOLO`: whole grid chunks a solo prompt pass takes, on
//! `lanes.solo_chunk`'s rule.
//!
//! Port of `zig/src/families/qwen3_5/cuda_solo.zig` (99 lines), all four inline
//! walks (`:47`, `:57`, `:65`, `:84`) mirrored. The free `anytype` `e`
//! parameters of `passRows`/`tapRows` and the caches/fills map shape of
//! `othersDecode` are adapted to owned values and `std::collections` maps.

use std::collections::HashMap;
use std::hash::Hash;

use tensorfold_lanes::solo_chunk::{self, Limits};

use crate::cuda_mtp_memory::{GRID_ROWS, TAP_WINDOW_ROWS};
use crate::cuda_shapes::ROUND_MAX_ROWS;

/// Upstream: `cuda_solo.zig:6  pub const name`.
pub const NAME: &str = "TF_QWEN35_CHUNK_SOLO";
/// The grid chunk (a pass beside a decode), and the widest solo pass: the
/// scratch rows and tap rings grow with it.
///
/// Upstream: `cuda_solo.zig:7  pub const limits`.
pub const LIMITS: Limits = Limits {
    busy: GRID_ROWS,
    most: ROUND_MAX_ROWS,
    grid: GRID_ROWS,
};

/// The prompt forward's rows at most, read once at load; a pipeline stage
/// (`staged`) keeps the grid chunk.
///
/// Upstream: `cuda_solo.zig:11  pub fn rows`.
///
/// # Errors
/// [`crate::Error::BadChunkSolo`] for a refused value, or
/// [`crate::Error::QwenSoloStage`] when a stage asks for a solo value.
pub fn rows(staged: bool) -> Result<usize, crate::Error> {
    let n = solo_chunk::rows(NAME, LIMITS).map_err(|_| crate::Error::BadChunkSolo)?;
    stage(n, staged)
}

/// `raw` as the variable's text (`None`: unset), read as `rows` reads it.
///
/// Upstream: `cuda_solo.zig:16  pub fn rowsOf`.
///
/// # Errors
/// [`crate::Error::BadChunkSolo`] for a refused value, or
/// [`crate::Error::QwenSoloStage`] when a stage asks for a solo value.
pub fn rows_of(raw: Option<&str>, staged: bool) -> Result<usize, crate::Error> {
    let n = solo_chunk::read(NAME, raw, LIMITS).map_err(|_| crate::Error::BadChunkSolo)?;
    stage(n, staged)
}

fn stage(n: usize, staged: bool) -> Result<usize, crate::Error> {
    if staged && n != LIMITS.busy {
        return Err(crate::Error::QwenSoloStage);
    }
    Ok(n)
}

/// `Engine.scratch_rows`: the context's, 32 to `solo`; unset that is main's
/// `max(32, min(4096, context))`.
///
/// Upstream: `cuda_solo.zig:26  pub fn scratchRows`.
#[must_use]
pub fn scratch_rows(solo: usize, context: usize) -> usize {
    solo.min(context).max(32)
}

/// The widest prompt pass: the grid chunk, or a solo pass's rows where the
/// context admits more.
///
/// Upstream: `cuda_solo.zig:31  pub fn passRows` (reads `e.scratch_rows`).
#[must_use]
pub fn pass_rows(scratch_rows: usize) -> usize {
    GRID_ROWS.max(scratch_rows)
}

/// Rows a stream's tap ring holds (`Engine.tapRows`): the drafter's window
/// behind the widest prompt pass.
///
/// Upstream: `cuda_solo.zig:36  pub fn tapRows` (reads `e.scratch_rows`).
#[must_use]
pub fn tap_rows(scratch_rows: usize) -> usize {
    TAP_WINDOW_ROWS + pass_rows(scratch_rows)
}

/// Whether a stream besides `own` holds a cache with its prompt pass done: it
/// decodes, so `own` takes the grid chunk.
///
/// Upstream: `cuda_solo.zig:41  pub fn othersDecode` (over the engine's
/// `caches` key iterator and `fills` membership).
#[must_use]
pub fn others_decode<K: Eq + Hash, V, W>(
    caches: &HashMap<K, V>,
    fills: &HashMap<K, W>,
    own: &K,
) -> bool {
    caches
        .keys()
        .any(|stream| stream != own && !fills.contains_key(stream))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_solo.zig:47  test "TF_QWEN35_CHUNK_SOLO: unset and blank
    /// are the 4096-row grid, 8192 taken, every other text refused by name"`.
    #[test]
    fn unset_and_blank_are_the_grid_8192_taken_and_every_other_text_refused_by_name() {
        for v in [None, Some(""), Some(" "), Some("\t \n"), Some("4096")] {
            assert_eq!(Ok(4096), rows_of(v, false), "{v:?}");
        }
        assert_eq!(Ok(8192), rows_of(Some("8192"), false));
        let bad = [
            "0", "off", "false", "no", "on", "yes", "2", " 0", "1", "2048", "4097", "6144",
            "12288", "16384", "-1", "8k", "0x2000", "8192x",
        ];
        for v in bad {
            assert_eq!(
                Err(crate::Error::BadChunkSolo),
                rows_of(Some(v), false),
                "{v:?}"
            );
        }
        let why = "TF_QWEN35_CHUNK_SOLO: a solo prompt pass's rows, 4096 (off) or 8192";
        assert_eq!(
            Some(why),
            crate::cuda_native_explain::explain(None, "BadChunkSolo")
        );
    }

    /// Mirrors `cuda_solo.zig:57  test "TF_QWEN35_CHUNK_SOLO: a pipeline stage
    /// refuses a solo value and keeps the grid unset"`.
    #[test]
    fn a_pipeline_stage_refuses_a_solo_value_and_keeps_the_grid_unset() {
        assert_eq!(Ok(4096), rows_of(None, true));
        assert_eq!(Ok(4096), rows_of(Some("4096"), true));
        assert_eq!(
            Err(crate::Error::QwenSoloStage),
            rows_of(Some("8192"), true)
        );
        assert!(crate::cuda_native_explain::explain(None, "QwenSoloStage").is_some());
    }

    /// Mirrors `cuda_solo.zig:65  test "TF_QWEN35_CHUNK_SOLO: decoding streams
    /// beside it count, filling ones and its own do not"`.
    #[test]
    fn decoding_streams_beside_it_count_filling_ones_and_its_own_do_not() {
        #[derive(Debug)]
        struct S {
            id: u8,
        }
        #[derive(Default)]
        struct X {
            caches: HashMap<*const S, u8>,
            fills: HashMap<*const S, u8>,
        }
        let sa = S { id: 0 };
        let sb = S { id: 1 };
        assert_eq!((sa.id, sb.id), (0, 1));
        let a: *const S = &sa;
        let b: *const S = &sb;
        let mut x = X::default();
        x.caches.insert(a, 0);
        x.fills.insert(a, 0);
        assert!(!others_decode(&x.caches, &x.fills, &a)); // alone
        x.caches.insert(b, 0);
        x.fills.insert(b, 0);
        assert!(!others_decode(&x.caches, &x.fills, &a)); // the other still fills its prompt
        x.fills.remove(&b);
        assert!(others_decode(&x.caches, &x.fills, &a)); // the other decodes
        assert!(!others_decode(&x.caches, &x.fills, &b)); // its own lane never counts
    }

    /// Mirrors `cuda_solo.zig:84  test "TF_QWEN35_CHUNK_SOLO unset: scratch,
    /// pass and tap rows equal main's at every context, 8192 only when set"`.
    #[test]
    fn unset_scratch_pass_and_tap_rows_equal_mains_at_every_context_8192_only_when_set() {
        const MAIN_ROWS: usize = 4096; // main: scratch max(32, min(4096, context)), tap ring 2048 + 4096
        let unset = rows_of(None, false).unwrap();
        for context in [
            1usize, 32, 100, 4095, 4096, 4097, 8191, 8192, 8193, 65536, 262_144,
        ] {
            let scratch = scratch_rows(unset, context);
            assert_eq!(MAIN_ROWS.min(context).max(32), scratch);
            assert_eq!(MAIN_ROWS, pass_rows(scratch));
            assert_eq!(2048 + MAIN_ROWS, tap_rows(scratch));
        }
        let on = rows_of(Some("8192"), false).unwrap();
        assert_eq!(8192, scratch_rows(on, 8192));
        assert_eq!(6000, scratch_rows(on, 6000)); // a context under the solo rows keeps its own
        assert_eq!(4096, pass_rows(scratch_rows(on, 1000)));
        assert_eq!(2048 + 8192, tap_rows(scratch_rows(on, 1 << 20)));
    }
}
