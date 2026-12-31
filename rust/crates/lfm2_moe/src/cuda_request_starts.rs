//! LFM2.5-24B-A2B message-start chunk/tap planning, without a GPU.
//!
//! Host-only request-start validation/planning for the CUDA lane backend's
//! enabled `request_starts` cuts. The lane chunk bound and tap plan come from
//! the already-ported `liquid::lanes` (`cut`, `tapRows`) over this model's
//! constants; CUDA device buffers and the backend stay device-bound.

use tensorfold_lanes::Stream;
use tensorfold_liquid::lanes::{Cut, cut as lanes_cut, tap_rows};

/// Rows a prompt chunk takes.
/// Upstream: `cuda_model.zig:12  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 1024;

/// Marks a prompt chunk taps (their conv states kept as the pass goes by; no
/// rings to lose); one more ends it.
/// Upstream: `cuda_model.zig:26  pub const max_taps`.
pub const MAX_TAPS: usize = 4;

/// LFM2-MoE keeps message-start states (`request_starts = true`).
/// Upstream: `cuda_backend.zig:14  pub const request_starts = true`.
pub const REQUEST_STARTS: bool = true;

/// Chunk bounds and tap points for LFM2-MoE's CUDA model constants.
/// Upstream: `cuda_request_starts_test.zig:9  fn cut`.
#[must_use]
pub fn cut(at: usize, len: usize, marks: &[u32], chunks: &[u32]) -> Cut {
    lanes_cut(at, len, marks, chunks, PROMPT_ROWS, MAX_TAPS)
}

/// The named cut points the backend honors for this request.
/// Upstream: `lanes.zig:70  pub fn cutPoints`.
#[must_use]
pub fn cut_points<'a>(stream: &Stream<'a>) -> &'a [u32] {
    stream.chunks
}

/// A pass's chunk ends and the points it keeps a state at (taps and cut-point ends).
/// Upstream: `cuda_request_starts_test.zig:12  const Walk`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Walk {
    pub ends: Vec<usize>,
    pub kept: Vec<usize>,
}

/// Plan one prompt pass from `from`: each chunk end and every point it keeps a
/// state at (the taps, plus a chunk end that is a mark or a named request start).
/// Upstream: `cuda_request_starts_test.zig:14  fn walk`.
#[must_use]
pub fn walk(from: usize, len: usize, marks: &[u32], chunks: &[u32]) -> Walk {
    let mut ends = Vec::new();
    let mut kept = Vec::new();
    let mut at = from;
    while at < len {
        let c = cut(at, len, marks, chunks);
        ends.push(c.end);
        kept.extend_from_slice(c.taps());
        for points in [marks, chunks] {
            if points.contains(&(c.end as u32)) {
                kept.push(c.end);
                break;
            }
        }
        at = c.end;
    }
    Walk { ends, kept }
}

/// The named starts that the plan does not keep a state at, in input order.
///
/// Port-added host validation over [`walk`]: upstream's walks assert the same
/// containment directly.
#[must_use]
pub fn unkept_starts(starts: &[u32], plan: &Walk) -> Vec<u32> {
    starts
        .iter()
        .copied()
        .filter(|start| !plan.kept.contains(&(*start as usize)))
        .collect()
}

/// Tap rows forward snapshots for a chunk at `at`: only a registered hook can
/// use them; a cache-off pass asks for none.
/// Upstream: `liquid/cuda_lanes.zig:60  pub fn tapRows`.
pub fn tap_rows_at<'a>(
    at: usize,
    c: &Cut,
    hook: bool,
    rows: &'a mut [usize; tensorfold_liquid::lanes::TAP_CAP],
) -> &'a [usize] {
    tap_rows(at, c, hook, rows)
}
