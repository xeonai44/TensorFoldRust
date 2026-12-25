//! Qwen CUDA prompt cuts and interrupted-prefill lifetime: the pure cut
//! planning shared by whole and stepped host calls.
//!
//! Port of `zig/src/families/qwen3_5/cuda_prefill.zig` (524 lines) — the
//! cut arithmetic, MTP tap boundaries, kept marks and solo-pass merging.
//! The engine-facing `Opening`/`chunk`/`run`/`step` half waits for the
//! Qwen CUDA engine tranche; `lanes::step_cap` is already ported.
#![allow(dead_code)] // the pure cut helpers await the engine-facing chunk/opening half

use tensorfold_lanes::step_cap;

/// The cold pass's chunk: cuts, kept states and passes resume sit on it
/// (upstream `cuda_round.zig:8 grid_rows`).
pub const GRID_ROWS: usize = 4096;
/// The rows a capped step's cuts keep: the prompt tile's rows, a multiple
/// of the delta rule's 64-row chunks.
pub const CAP_GRID: usize = 128;
/// `cuda_cache.zig:14 tap_window`.
pub const TAP_WINDOW: usize = 2048;
/// `cuda_mtp_types.zig:16 default_initial_prompt_rows`.
pub const DEFAULT_INITIAL_PROMPT_ROWS: usize = 256;
/// The fewest rows a cold chunk needs to join a solo pass.
pub const SOLO_MIN_ROWS: usize = 2048;

/// Upstream `cuda_prefill.zig:16  fn nextCut`.
fn next_cut(len: usize, chunks: &[u32], at: usize, max_rows: u32) -> usize {
    let bound = if max_rows > 0 {
        GRID_ROWS.min(max_rows as usize)
    } else {
        GRID_ROWS
    };
    let mut end = len.min(at + bound);
    for &boundary in chunks {
        if boundary as usize > at {
            end = end.min(boundary as usize);
            break;
        }
    }
    end
}

/// Whether a cold pass over `len` rows (from 0) cuts a chunk at `pos`.
///
/// Upstream: `cuda_prefill.zig:27  fn coldCut`.
fn cold_cut(len: usize, chunks: &[u32], pos: usize) -> bool {
    let mut at = 0usize;
    while at < pos && at < len {
        at = next_cut(len, chunks, at, 0);
    }
    at == pos
}

/// MTP absorbs this many ordinary prompt rows; the final prompt row is
/// absorbed separately.
///
/// Upstream: `cuda_prefill.zig:48  pub fn mtpPromptTapFrom`.
pub fn mtp_prompt_tap_from(prompt_len: usize, held_rows: usize) -> Option<usize> {
    let needed = held_rows + 1;
    (prompt_len > needed).then(|| prompt_len - needed)
}

fn initial_mtp_prompt_rows(direct_mtp_norm: bool, configured_rows: usize) -> usize {
    if direct_mtp_norm {
        configured_rows
    } else {
        TAP_WINDOW
    }
}

fn step_end_at_mtp_suffix(at: usize, end: usize, from: Option<usize>) -> usize {
    let Some(boundary) = from else {
        return end;
    };
    if at < boundary && boundary < end {
        boundary
    } else {
        end
    }
}

fn target_forward_end(
    at: usize,
    end: usize,
    from: Option<usize>,
    stepped: bool,
    direct_mtp_norm: bool,
) -> usize {
    if stepped && !direct_mtp_norm {
        step_end_at_mtp_suffix(at, end, from)
    } else {
        end
    }
}

/// Upstream `cuda_prefill.zig:64  pub fn onlySkippedMtpPrefix`.
pub fn only_skipped_mtp_prefix(start: u64, count: u32, from: Option<usize>) -> bool {
    let Some(boundary) = from else {
        return false;
    };
    let limit = boundary as u64;
    start < limit && u64::from(count) <= limit - start
}

/// A prompt pass under way: where its next cut starts, an image prompt's
/// encoded images (not ported: `vision_prompt.Media`), TF_QWEN_KV_SHARE's
/// marks.
///
/// Upstream: `cuda_prefill.zig:330  pub const Fill`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    pub at: usize,
    pub stepped: bool,
    /// The cold pass's cut that ends the chunk in flight; a capped step
    /// cuts inside it (`lanes::step_cap`).
    pub cold: usize,
    pub mtp_tap_from: Option<usize>,
    pub mtp_prompt_taps: bool,
    pub direct_mtp_norm: bool,
    pub kept: Option<Kept>,
}

/// The prompt-cache marks a pass shares with the lane host.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Kept {
    pub marks: Vec<u32>,
}

impl Fill {
    /// Upstream `cuda_prefill.zig:340  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.kept = None;
    }
}

/// Shared page-edge marks join each fresh request chunk's compute grid,
/// so resumed passes cut identically.
///
/// Upstream: `cuda_prefill.zig:113  fn keptCut`.
fn kept_cut(len: usize, chunks: &[u32], f: &Fill, at: usize) -> usize {
    let mut end = next_cut(len, chunks, at, 0);
    if f.kept.is_some() {
        let mut anchor: usize = 0;
        for &boundary in chunks {
            if boundary as usize > at {
                break;
            }
            anchor = boundary as usize;
        }
        let since = at - anchor;
        end = end.min(anchor + since + GRID_ROWS - since % GRID_ROWS);
    }
    let marks: &[u32] = match &f.kept {
        Some(k) => &k.marks,
        None => &[],
    };
    for &mark in marks {
        if mark as usize > at {
            end = end.min(mark as usize);
            break;
        }
    }
    end
}

/// The end of `f`'s next step under `max_rows` (0: the cold cut), its cold
/// cut renewed once the last one landed.
///
/// Upstream: `cuda_prefill.zig:138  fn capped`.
fn capped(len: usize, chunks: &[u32], f: &mut Fill, max_rows: u32) -> usize {
    if f.cold <= f.at {
        f.cold = kept_cut(len, chunks, f, f.at);
    }
    step_cap::end(f.at, f.cold, max_rows, CAP_GRID)
}

/// A solo pass's end (TF_QWEN35_CHUNK_SOLO): cold chunks of
/// `solo_min_rows` or more, up to `rows`, a kept mark ends it.
///
/// Upstream: `cuda_prefill.zig:244  fn soloEnd`.
fn solo_end(len: usize, chunks: &[u32], f: &mut Fill, rows: usize, marks: &[u32]) -> usize {
    let mut end = capped(len, chunks, f, 0);
    if end - f.at < SOLO_MIN_ROWS {
        return end; // a short chunk runs alone, as in a cold pass
    }
    while end < len && !marks.contains(&(end as u32)) {
        let next = kept_cut(len, chunks, f, end);
        if next - end < SOLO_MIN_ROWS || next - f.at > rows {
            break;
        }
        end = next;
    }
    f.cold = end; // the merged cuts' last: the pass lands on it
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream cuda_prefill.zig:31.
    #[test]
    fn a_pass_resumes_only_where_a_cold_pass_cuts_every_grid_rows_from_0_or_from_the_request_s_chunk_starts()
    {
        let m = GRID_ROWS;
        let len = 10 * m;
        let start = m + m / 2;
        assert!(cold_cut(len, &[], m * 3));
        assert!(!cold_cut(len, &[], m * 3 + 1));
        assert!(cold_cut(len, &[start as u32], start));
        assert!(cold_cut(len, &[start as u32], start + m));
        assert!(!cold_cut(len, &[start as u32], 2 * m));
        assert_eq!(start, next_cut(len, &[start as u32], m, 0));
    }

    /// Upstream cuda_prefill.zig:71.
    #[test]
    fn mtp_prompt_tap_boundary_includes_2048_ordinary_rows_and_the_separately_absorbed_final_row() {
        assert_eq!(None, mtp_prompt_tap_from(2048, 2048));
        assert_eq!(None, mtp_prompt_tap_from(2049, 2048));
        let from4k = mtp_prompt_tap_from(4096, 2048).unwrap();
        assert_eq!(2047, from4k);
        assert_eq!(2048, (4096 - 1) - from4k);
        assert_eq!(1, 4096 - (4096 - 1));
        let from8k = mtp_prompt_tap_from(8192, 2048).unwrap();
        assert_eq!(6143, from8k);
        assert_eq!(2048, (8192 - 1) - from8k);
        assert_eq!(1, 8192 - (8192 - 1));
        assert_eq!(Some(4095), mtp_prompt_tap_from(6144, 2048));
        assert_eq!(Some(4096), mtp_prompt_tap_from(6145, 2048));
    }

    /// Upstream cuda_prefill.zig:86.
    #[test]
    fn qualified_256_row_mtp_history_applies_only_to_direct_normalized_input() {
        let rows = DEFAULT_INITIAL_PROMPT_ROWS;
        assert_eq!(rows, initial_mtp_prompt_rows(true, rows));
        let needed = mtp_prompt_tap_from(8192, rows).unwrap();
        assert_eq!(8192 - rows - 1, needed);
        assert_eq!(TAP_WINDOW, initial_mtp_prompt_rows(false, rows));
        assert_eq!(Some(7935), mtp_prompt_tap_from(8192, rows));
    }

    /// Upstream cuda_prefill.zig:95.
    #[test]
    fn stepped_mtp_prefill_cuts_at_the_suffix_and_identifies_discarded_prefix_rows() {
        assert_eq!(6143, step_end_at_mtp_suffix(4096, 8192, Some(6143)));
        assert_eq!(6143, step_end_at_mtp_suffix(4096, 6143, Some(6143)));
        assert_eq!(8192, step_end_at_mtp_suffix(6143, 8192, Some(6143)));
        assert_eq!(8192, step_end_at_mtp_suffix(4096, 8192, None));
        assert!(only_skipped_mtp_prefix(4096, 2047, Some(6143)));
        assert!(!only_skipped_mtp_prefix(4096, 2048, Some(6143)));
        assert!(!only_skipped_mtp_prefix(6143, 1024, Some(6143)));
    }

    /// Upstream cuda_prefill.zig:105.
    #[test]
    fn direct_normalized_mtp_keeps_the_target_s_original_stepped_chunk_boundary() {
        assert_eq!(6143, target_forward_end(4096, 8192, Some(6143), true, false));
        assert_eq!(8192, target_forward_end(4096, 8192, Some(6143), true, true));
        assert_eq!(8192, target_forward_end(4096, 8192, None, true, true));
        assert_eq!(8192, target_forward_end(4096, 8192, Some(6143), false, false));
    }

    /// Upstream cuda_prefill.zig:132.
    #[test]
    fn qwen_stepped_prefill_a_shared_resume_continues_the_latest_request_chunk_s_compute_grid() {
        let f = Fill {
            at: 3500,
            kept: Some(Kept { marks: Vec::new() }),
            ..Fill::default()
        };
        assert_eq!(
            3000 + GRID_ROWS,
            kept_cut(3 * GRID_ROWS, &[3000], &f, 3500)
        );
    }

    /// Upstream cuda_prefill.zig:256.
    #[test]
    fn a_solo_pass_merges_cold_chunks_of_2048_rows_or_more_up_to_its_rows_marks_and_short_chunks_keep_their_cuts()
    {
        let m = GRID_ROWS;
        let mut f = Fill::default();
        assert_eq!(2 * m, solo_end(10 * m, &[], &mut f, 2 * m, &[]));
        assert_eq!(2 * m, f.cold);
        f.at = 2 * m;
        assert_eq!(
            3 * m,
            solo_end(10 * m, &[], &mut f, 2 * m, &[(3 * m) as u32])
        );
        f = Fill::default();
        assert_eq!(m, solo_end(m + 12, &[], &mut f, 2 * m, &[]));
        f = Fill::default();
        assert_eq!(m + 2048, solo_end(m + 2048, &[], &mut f, 2 * m, &[]));
        f = Fill::default();
        assert_eq!(
            m,
            solo_end(10 * m, &[(m + 1000) as u32], &mut f, 2 * m, &[])
        );
        f = Fill {
            at: m,
            ..Fill::default()
        };
        assert_eq!(
            m + 1000,
            solo_end(10 * m, &[(m + 1000) as u32], &mut f, 2 * m, &[])
        );
        f = Fill {
            at: 512,
            cold: m,
            ..Fill::default()
        };
        assert_eq!(2 * m, solo_end(10 * m, &[], &mut f, 2 * m, &[]));
        f = Fill::default();
        assert_eq!(2 * m, solo_end(10 * m, &[], &mut f, 3 * m - 1, &[]));
    }
}
