//! CPU validation and immutable row positions for a shared Flash Next
//! forward.
//!
//! Port of `zig/src/families/flashnext/batch_meta.zig` (77 lines, std
//! only). The batch's windows validate once into a plan whose positions and
//! keys never change; the round tracks the one unsettled forward; and the
//! lane count, the sharing rule and its refusal are pure arithmetic.

/// A shared forward's row ceiling (upstream batch_meta.zig:3 max_rows).
pub const MAX_ROWS: usize = 16;

/// One stream's window into the batch: its session slot, the first
/// position and the rows it brings (upstream batch_meta.zig:4 Window).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub slot: u32,
    pub pos: u32,
    pub rows: u32,
}

/// The batch's refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchMetaError {
    WindowOutOfStep,
    KeepOutOfStep,
    DraftOutOfStep,
    TreeDraftsUnsupported,
    EmptyBatch,
    TooManyRows,
    EmptyWindow,
    ContextFull,
    DuplicateSlot,
    BadSlotBudget,
    OverMemoryLimit,
}

impl std::fmt::Display for BatchMetaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            BatchMetaError::WindowOutOfStep => "WindowOutOfStep",
            BatchMetaError::KeepOutOfStep => "KeepOutOfStep",
            BatchMetaError::DraftOutOfStep => "DraftOutOfStep",
            BatchMetaError::TreeDraftsUnsupported => "TreeDraftsUnsupported",
            BatchMetaError::EmptyBatch => "EmptyBatch",
            BatchMetaError::TooManyRows => "TooManyRows",
            BatchMetaError::EmptyWindow => "EmptyWindow",
            BatchMetaError::ContextFull => "ContextFull",
            BatchMetaError::DuplicateSlot => "DuplicateSlot",
            BatchMetaError::BadSlotBudget => "BadSlotBudget",
            BatchMetaError::OverMemoryLimit => "OverMemoryLimit",
        })
    }
}

impl std::error::Error for BatchMetaError {}

/// The last forward remains a draft source after keep; only its unsettled
/// state may be committed once (upstream batch_meta.zig:7 Round).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Round {
    pub start: u64,
    pub rows: usize,
    pub pending: bool,
}

impl Round {
    /// Open a round over `rows` at `start`; one unsettled round at a time.
    pub fn begin(&mut self, start: u64, rows: usize) -> Result<(), BatchMetaError> {
        if self.pending || rows == 0 || rows > MAX_ROWS {
            return Err(BatchMetaError::WindowOutOfStep);
        }
        *self = Round {
            start,
            rows,
            pending: true,
        };
        Ok(())
    }

    /// Settle the round, keeping `n` of its rows.
    pub fn keep(&mut self, n: usize) -> Result<(), BatchMetaError> {
        if !self.pending || n == 0 || n > self.rows {
            return Err(BatchMetaError::KeepOutOfStep);
        }
        self.pending = false;
        Ok(())
    }

    /// A draft path must follow the round in order: the same start, a
    /// nonempty path within the round's rows, one draft a row (upstream
    /// batch_meta.zig:20 draft).
    pub fn draft(self, start: u64, path: &[u32], follows: usize) -> Result<(), BatchMetaError> {
        if start != self.start || path.is_empty() || path.len() > self.rows || path.len() != follows
        {
            return Err(BatchMetaError::DraftOutOfStep);
        }
        for (i, row) in path.iter().enumerate() {
            if *row != i as u32 {
                return Err(BatchMetaError::TreeDraftsUnsupported);
            }
        }
        Ok(())
    }
}

/// The batch's immutable row positions and keys (upstream
/// batch_meta.zig:27 Plan).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub total: usize,
    pub starts: [usize; MAX_ROWS],
    pub positions: [u32; MAX_ROWS],
    pub keys: [u32; MAX_ROWS],
}

impl Plan {
    /// Validate the windows against the capacity and lay their rows out:
    /// no empty window, no duplicates, no overflow past the context
    /// (upstream batch_meta.zig:33 init).
    pub fn init(windows: &[Window], capacity: u32) -> Result<Plan, BatchMetaError> {
        if windows.is_empty() {
            return Err(BatchMetaError::EmptyBatch);
        }
        if windows.len() > MAX_ROWS {
            return Err(BatchMetaError::TooManyRows);
        }
        let mut p = Plan::default();
        for (i, w) in windows.iter().enumerate() {
            if w.rows == 0 {
                return Err(BatchMetaError::EmptyWindow);
            }
            if w.rows as usize > MAX_ROWS - p.total {
                return Err(BatchMetaError::TooManyRows);
            }
            if w.pos > capacity || w.rows > capacity - w.pos {
                return Err(BatchMetaError::ContextFull);
            }
            for old in &windows[..i] {
                if old.slot == w.slot {
                    return Err(BatchMetaError::DuplicateSlot);
                }
            }
            p.starts[i] = p.total;
            for r in 0..w.rows as usize {
                p.positions[p.total + r] = w.pos + r as u32;
                p.keys[p.total + r] = p.positions[p.total + r] + 1;
            }
            p.total += w.rows as usize;
        }
        Ok(p)
    }
}

/// The lanes a round can open: the wanted count clamped to the rows the
/// room pays for, one floor (upstream batch_meta.zig:53 fit). A fixed
/// request that cannot be met refuses.
pub fn fit(want: u32, fixed: bool, room: u64, per_slot: u64) -> Result<u32, BatchMetaError> {
    if per_slot == 0 {
        return Err(BatchMetaError::BadSlotBudget);
    }
    let extra = (MAX_ROWS as u64 - 1).min(room / per_slot);
    let n = (want.max(1).min(MAX_ROWS as u32) as u64).min(1 + extra) as u32;
    if fixed && n < want {
        return Err(BatchMetaError::OverMemoryLimit);
    }
    Ok(n)
}

/// An explicit --parallel above one shares sessions; auto (the default,
/// as on CUDA), one, learning and pairs do not (upstream
/// batch_meta.zig:62 shared).
pub fn shared(fixed: bool, streams: u32, paired: bool, learning: bool) -> bool {
    fixed && streams > 1 && !paired && !learning
}

/// Why an explicit --parallel above one cannot open; None when it can
/// (auto keeps the single-reply host) (upstream batch_meta.zig:67
/// refusal).
pub fn refusal(fixed: bool, streams: u32, paired: bool, learning: bool) -> Option<&'static str> {
    if !fixed || streams <= 1 {
        return None;
    }
    if paired {
        return Some("Flash Next shared sessions are single-Mac only; use --parallel 1 with --speed-up");
    }
    if learning {
        return Some("Flash Next shared sessions spill evicted states (--spill-gib) but do not write states behind (--learn, --learn-conversations) yet; use --parallel 1 with those");
    }
    None
}

/// The shared forward's metadata admission uses the engine that owns its
/// buffers (upstream batch_meta.zig:75 forBackend, whose backend only
/// supplies its window capacity — the port takes that value).
pub fn for_backend(capacity: u32, windows: &[Window]) -> Result<Plan, BatchMetaError> {
    Plan::init(windows, capacity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_round_settles_once_and_refuses_tree_drafts() {
        // upstream carries no test in the file; the walks pin the contract
        let mut r = Round::default();
        assert_eq!(r.keep(1), Err(BatchMetaError::KeepOutOfStep));
        r.begin(7, 4).unwrap();
        assert!(r.pending);
        assert_eq!(r.begin(8, 2), Err(BatchMetaError::WindowOutOfStep));
        // a draft path: the same start, in order, one a row
        assert_eq!(r.draft(8, &[0, 1], 2), Err(BatchMetaError::DraftOutOfStep));
        assert_eq!(r.draft(7, &[0, 2], 2), Err(BatchMetaError::TreeDraftsUnsupported));
        assert!(r.draft(7, &[0, 1], 2).is_ok());
        assert_eq!(r.keep(5), Err(BatchMetaError::KeepOutOfStep));
        r.keep(2).unwrap();
        assert!(!r.pending);
        assert_eq!(r.keep(1), Err(BatchMetaError::KeepOutOfStep));
        // the empty and over-long rounds refuse
        assert_eq!(Round::default().begin(0, 0), Err(BatchMetaError::WindowOutOfStep));
        assert_eq!(
            Round::default().begin(0, MAX_ROWS + 1),
            Err(BatchMetaError::WindowOutOfStep)
        );
    }

    #[test]
    fn the_plan_lays_the_windows_rows_out_and_refuses_the_bad_ones() {
        let w = |slot, pos, rows| Window { slot, pos, rows };
        assert_eq!(Plan::init(&[], 64), Err(BatchMetaError::EmptyBatch));
        assert_eq!(
            Plan::init(&[w(0, 0, 0)], 64),
            Err(BatchMetaError::EmptyWindow)
        );
        assert_eq!(
            Plan::init(&[w(0, 0, 2), w(0, 2, 2)], 64),
            Err(BatchMetaError::DuplicateSlot)
        );
        assert_eq!(
            Plan::init(&[w(0, 60, 8)], 64),
            Err(BatchMetaError::ContextFull)
        );
        // nine windows of two rows pass the window ceiling (18 rows)
        let nine: Vec<Window> = (0..9).map(|i| w(i, 0, 2)).collect();
        assert_eq!(Plan::init(&nine, 64), Err(BatchMetaError::TooManyRows));
        let p = Plan::init(&[w(5, 10, 2), w(9, 0, 1)], 64).unwrap();
        assert_eq!(p.total, 3);
        assert_eq!(&p.starts[..2], &[0, 2]);
        assert_eq!(&p.positions[..3], &[10, 11, 0]);
        assert_eq!(&p.keys[..3], &[11, 12, 1]);
    }

    #[test]
    fn the_fit_sharing_and_refusal_table() {
        // fit: the room's rows, one floor, the fixed request's refusal
        assert_eq!(fit(4, false, 0, 10), Ok(1));
        assert_eq!(fit(4, false, 30, 10), Ok(4));
        assert_eq!(fit(20, false, 1000, 10), Ok(MAX_ROWS as u32));
        assert_eq!(fit(8, true, 30, 10), Err(BatchMetaError::OverMemoryLimit));
        assert_eq!(fit(0, false, 30, 10), Ok(1)); // want 0 reads as one
        assert_eq!(fit(1, false, 0, 0), Err(BatchMetaError::BadSlotBudget));
        // shared: only an explicit parallel above one, unpaired, unlearned
        assert!(shared(true, 2, false, false));
        assert!(!shared(false, 2, false, false));
        assert!(!shared(true, 1, false, false));
        assert!(!shared(true, 2, true, false));
        assert!(!shared(true, 2, false, true));
        // refusal: the pair and the learner each name their flag
        assert_eq!(refusal(true, 2, true, false), Some("Flash Next shared sessions are single-Mac only; use --parallel 1 with --speed-up"));
        assert!(refusal(true, 2, false, true).unwrap().contains("--parallel 1 with those"));
        assert_eq!(refusal(true, 2, false, false), None);
        assert_eq!(refusal(false, 2, true, true), None);
        assert_eq!(refusal(true, 1, true, true), None);
    }
}
