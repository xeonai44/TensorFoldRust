//! XPU 27B prompt tail: layer 63's last 64-row tile feeds the head; an
//! unread chunk writes keys and values only.
//!
//! Port of `zig/src/xpu/prompt_tail.zig` (47 lines), including both upstream
//! tests.

use tensorfold_core::prompt_tail;

/// The runner's layers; qwen27.zig's shape is the same 64.
///
/// Upstream: `prompt_tail.zig:6  pub const layers`.
pub const LAYERS: usize = 64;
/// The last layer's tile: attention query tiles are 8 rows, and 64 is a
/// whole number of them.
///
/// Upstream: `prompt_tail.zig:8  pub const tail_rows`.
pub const TAIL_ROWS: usize = 64;

/// Upstream: `prompt_tail.zig:10  pub const Want`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    None,
    Last,
    Rows,
}

/// What a prompt chunk runs on its last layer.
///
/// Upstream: `prompt_tail.zig:13  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// The whole layer on every row.
    All,
    /// add_rmsnorm, mixer_in and attn_prep only: the keys and values carry to
    /// later chunks and decode.
    KvOnly,
    /// The layer's operations from this row on; the rows before it wrote no
    /// state the rest reads.
    Tail(usize),
}

/// The plan: the last 64-row tile, keys only, or the whole layer when a hook
/// or tap reads it.
///
/// Upstream: `prompt_tail.zig:23  pub fn tailPlan`.
pub fn tail_plan(total: usize, want: Want, layer: usize, hooks: bool) -> Plan {
    if total == 0 || hooks || layer + 1 != LAYERS || want == Want::Rows {
        return Plan::All;
    }
    if prompt_tail::unread(prompt_tail::Reads {
        logits: want != Want::None,
        readers: hooks,
    }) {
        return Plan::KvOnly;
    }
    Plan::Tail(((total - 1) / TAIL_ROWS) * TAIL_ROWS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors prompt_tail.zig:29: xpu prompt tail: an unread chunk is kv only,
    /// a read chunk takes its last 64-row tile.
    #[test]
    fn xpu_prompt_tail_an_unread_chunk_is_kv_only_a_read_chunk_takes_its_last_64_row_tile() {
        let last = LAYERS - 1;
        assert_eq!(tail_plan(1024, Want::None, last, false), Plan::KvOnly);
        assert_eq!(
            tail_plan(1024, Want::Last, last, false),
            Plan::Tail(960)
        );
        assert_eq!(tail_plan(1, Want::Last, last, false), Plan::Tail(0));
        assert_eq!(tail_plan(64, Want::Last, last, false), Plan::Tail(0));
        assert_eq!(tail_plan(65, Want::Last, last, false), Plan::Tail(64));
        assert_eq!(
            tail_plan(1023, Want::Last, last, false),
            Plan::Tail(960)
        );
        assert_eq!(
            tail_plan(1025, Want::Last, last, false),
            Plan::Tail(1024)
        );
        assert_eq!(
            tail_plan(1151, Want::Last, last, false),
            Plan::Tail(1088)
        );
    }

    /// Mirrors prompt_tail.zig:41: xpu prompt tail: a hook, a tap, a non-last
    /// layer or a rows pass runs the whole layer.
    #[test]
    fn xpu_prompt_tail_a_hook_a_tap_a_non_last_layer_or_a_rows_pass_runs_the_whole_layer() {
        let last = LAYERS - 1;
        assert_eq!(tail_plan(1024, Want::Last, last, true), Plan::All);
        assert_eq!(tail_plan(1024, Want::None, last, true), Plan::All);
        assert_eq!(tail_plan(1024, Want::Last, last - 1, false), Plan::All);
        assert_eq!(tail_plan(1024, Want::Rows, last, false), Plan::All);
    }
}
