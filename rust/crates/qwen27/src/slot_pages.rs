//! A paged slot's KV pages over its stream's life: promised as it opens, grown
//! as rows come, given back as it goes.
//!
//! Port of `zig/src/families/qwen27/slot_pages.zig` (53 lines). Upstream's
//! `anytype` runner is the `Runner` trait here.

use tensorfold_core::metal_kv_pages::{Error as PagesError, Pages};

/// What the runner-facing helpers read of a runner
/// (slot_pages.zig:28-52).
pub trait Runner {
    /// The KV pages, when the runner has a paged KV cache.
    fn pages(&mut self) -> Option<&mut Pages>;
    /// The row capacity of one slot.
    fn capacity(&self) -> u32;
    /// The committed rows of `slot`.
    fn offset(&self, slot: u32) -> u64;
    /// The keep's blit still reading `slot` has landed.
    fn settle_slot(&mut self, slot: u32);
    /// `slot`'s DeltaNet state is cleared.
    fn clear_state(&mut self, slot: u32) -> Result<(), Box<dyn std::error::Error>>;
}

/// The stream opening lane `slot` is promised the pages of `rows` rows past
/// those it holds (slot_pages.zig:3).
///
/// # Errors
/// The promise's or the table's refusal.
pub fn promise(p: &mut Pages, slot: usize, rows: u64) -> Result<(), PagesError> {
    p.pool.unpromise(&mut p.leases[slot]);
    let need = p.layout.pages(rows);
    let held = p.leases[slot].ids.len();
    if need > held {
        p.admit(slot, need - held)?;
    }
    Ok(())
}

/// Lane `slot` holds the pages of `rows` rows; a pass past its promise
/// promises the rest first (slot_pages.zig:10).
///
/// # Errors
/// The promise's, the take's or the table's refusal.
pub fn grow(p: &mut Pages, slot: usize, rows: u64) -> Result<(), PagesError> {
    let need = p.layout.pages(rows);
    let held = p.leases[slot].ids.len() + p.leases[slot].promised;
    let short = need.saturating_sub(held);
    if short > 0 {
        // fails before cover: no page taken, no table entry written
        p.admit(slot, short)?;
    }
    p.cover(slot, rows)
}

/// Lane `slot`'s stream left: every page and its promise go back, or with
/// `kept`, the pages of those rows stay (slot_pages.zig:17).
pub fn leave(p: &mut Pages, slot: usize, kept: Option<u64>) {
    let Some(rows) = kept else {
        p.finish(slot);
        return;
    };
    p.trim(slot, rows);
    p.pool.unpromise(&mut p.leases[slot]);
}

/// Lane `slot` starts over at row 0: its pages go back to its promise
/// (slot_pages.zig:23).
pub fn start_over(p: &mut Pages, slot: usize) {
    p.trim(slot, 0);
}

/// Slot `slot` holds the pages of its first `rows` rows before a pass or a
/// copy writes them (slot_pages.zig:28 cover).
///
/// # Errors
/// [`grow`]'s refusal.
pub fn cover(r: &mut impl Runner, slot: u32, rows: u32) -> Result<(), PagesError> {
    let capacity = r.capacity();
    if let Some(p) = r.pages() {
        grow(p, slot as usize, u64::from(rows.min(capacity)))?;
    }
    Ok(())
}

/// A stream opens in slot `slot`, the pages of `rows` rows promised
/// (slot_pages.zig:33 promiseRows).
///
/// # Errors
/// [`promise`]'s refusal.
pub fn promise_rows(r: &mut impl Runner, slot: u32, rows: u32) -> Result<(), PagesError> {
    let capacity = r.capacity();
    if let Some(p) = r.pages() {
        promise(p, slot as usize, u64::from(rows.min(capacity)))?;
    }
    Ok(())
}

/// Slot `slot`'s stream left; with `standing`, the pages of its committed
/// rows stay for a resume (slot_pages.zig:38 release).
pub fn release(r: &mut impl Runner, slot: u32, standing: bool) {
    if r.pages().is_none() {
        return;
    }
    let kept = if standing {
        Some(r.offset(slot))
    } else {
        // a keep's blit still reading the slot lands before its pages go back
        r.settle_slot(slot);
        None
    };
    if let Some(p) = r.pages() {
        leave(p, slot as usize, kept);
    }
}

/// Slot `slot` starts over at row 0, its DeltaNet state cleared and its pages
/// given back (slot_pages.zig:46 reset).
///
/// # Errors
/// The state's clearing.
pub fn reset(r: &mut impl Runner, slot: u32) -> Result<(), Box<dyn std::error::Error>> {
    r.clear_state(slot)?;
    if let Some(p) = r.pages() {
        start_over(p, slot as usize);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::kv_pool::Layout;

    struct TestRunner {
        pages: Option<Pages>,
        capacity: u32,
        offsets: Vec<u64>,
        settled: Vec<u32>,
        cleared: Vec<u32>,
    }

    impl Runner for TestRunner {
        fn pages(&mut self) -> Option<&mut Pages> {
            self.pages.as_mut()
        }
        fn capacity(&self) -> u32 {
            self.capacity
        }
        fn offset(&self, slot: u32) -> u64 {
            self.offsets[slot as usize]
        }
        fn settle_slot(&mut self, slot: u32) {
            self.settled.push(slot);
        }
        fn clear_state(&mut self, slot: u32) -> Result<(), Box<dyn std::error::Error>> {
            self.cleared.push(slot);
            Ok(())
        }
    }

    fn layout() -> Layout {
        Layout {
            token_bytes: 64,
            page_tokens: 256,
            ..Layout::default()
        }
    }

    fn runner(lanes: usize) -> TestRunner {
        TestRunner {
            pages: Some(Pages::init(layout(), lanes, 8, 4 * 256).unwrap()),
            capacity: 1024,
            offsets: vec![0; lanes],
            settled: Vec::new(),
            cleared: Vec::new(),
        }
    }

    /// A slot promises, grows and gives back with the tables kept in step
    /// (slot_pages.zig:3-23).
    #[test]
    fn a_slot_promises_grows_and_leaves() {
        let mut r = runner(2);
        promise_rows(&mut r, 0, 1024).unwrap();
        cover(&mut r, 0, 300).unwrap();
        {
            let p = r.pages.as_ref().unwrap();
            assert_eq!(p.ids(0).len(), 2);
        }
        // a standing release keeps the committed rows' pages
        r.offsets[0] = 300;
        release(&mut r, 0, true);
        {
            let p = r.pages.as_ref().unwrap();
            assert_eq!(p.ids(0).len(), 2);
            assert_eq!(p.leases[0].promised, 0);
        }
        // a plain release settles the slot first and gives everything back
        release(&mut r, 0, false);
        assert_eq!(r.settled, [0]);
        {
            let p = r.pages.as_ref().unwrap();
            assert!(p.ids(0).is_empty());
        }
        reset(&mut r, 1).unwrap();
        assert_eq!(r.cleared, [1]);
    }
}
