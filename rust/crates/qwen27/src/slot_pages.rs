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

    const PAGE: usize = tensorfold_core::metal_kv_pages::PAGE_TOKENS;
    const PASS: usize = 512; // one widest pass past a prompt, as qwen27_slots.promiseRows adds

    /// `lanes` lanes of `capacity` rows each at most over `pages` pages.
    fn pool(lanes: usize, capacity: u32, pages: usize) -> Pages {
        Pages::init(layout(), lanes, pages, u64::from(capacity)).unwrap()
    }

    /// Nothing held, nothing promised, every page free.
    fn empty(p: &Pages) {
        let c = p.pool.census();
        assert!(p.idle());
        assert_eq!(c.total, c.free);
        assert_eq!(c.promised, 0);
    }

    /// Mirrors `slot_pages_test.zig:24` test "two streams promised their prompts
    /// open on a pool short of two windows, each grows as its rows come".
    #[test]
    fn two_streams_promised_their_prompts_open_on_a_pool_short_of_two_windows_each_grows_as_its_rows_come() {
        let window: u32 = 64 * PAGE as u32;
        let mut p = pool(2, window, 96); // one and a half windows
        promise(&mut p, 0, (20 * PAGE + PASS) as u64).unwrap();
        promise(&mut p, 1, (30 * PAGE + PASS) as u64).unwrap();
        grow(&mut p, 0, (20 * PAGE) as u64).unwrap();
        grow(&mut p, 1, (30 * PAGE) as u64).unwrap();
        grow(&mut p, 0, (40 * PAGE) as u64).unwrap(); // a reply past its promise takes its pages as it writes them
        assert_eq!(p.ids(0).len(), 40);
        for lane in 0..2 {
            assert_eq!(p.ids(lane), p.tables.entries(lane, p.ids(lane).len()));
        }
        for lane in 0..2 {
            leave(&mut p, lane, None);
        }
        empty(&p);
    }

    /// Mirrors `slot_pages_test.zig:39` test "two streams grow in turn to their
    /// whole windows, and leaving gives every page back".
    #[test]
    fn two_streams_grow_in_turn_to_their_whole_windows_and_leaving_gives_every_page_back() {
        let capacity: u32 = 262144 + 16; // --context 262144 and a 16-row window
        let pages = 2 * (capacity as usize).div_ceil(PAGE);
        let mut p = pool(2, capacity, pages);
        promise(&mut p, 0, (1000 + PASS) as u64).unwrap();
        promise(&mut p, 1, (30_000 + PASS) as u64).unwrap();
        let mut rows = [1000u64, 30_000];
        for (lane, row) in rows.iter_mut().enumerate() {
            grow(&mut p, lane, *row).unwrap();
        }
        while rows[0] < u64::from(capacity) || rows[1] < u64::from(capacity) {
            for (lane, row) in rows.iter_mut().enumerate() {
                *row = (*row + PAGE as u64).min(u64::from(capacity));
                grow(&mut p, lane, *row).unwrap();
                assert_eq!(p.ids(lane), p.tables.entries(lane, p.ids(lane).len()));
            }
        }
        assert_eq!(p.pool.census().free, 0); // both windows whole: the pool's every page
        for lane in 0..2 {
            leave(&mut p, lane, None);
        }
        empty(&p);
    }

    /// Mirrors `slot_pages_test.zig:57` test "a promise or a growth the pool
    /// cannot meet fails with LaneMemory before a page is taken or an entry
    /// written".
    #[test]
    fn a_promise_or_a_growth_the_pool_cannot_meet_fails_with_lane_memory_before_a_page_is_taken_or_an_entry_written() {
        let window: u32 = 32 * PAGE as u32;
        let mut p = pool(2, window, 40);
        promise(&mut p, 0, (30 * PAGE) as u64).unwrap();
        grow(&mut p, 0, (30 * PAGE) as u64).unwrap();
        assert!(matches!(
            promise(&mut p, 1, (20 * PAGE) as u64),
            Err(PagesError::LaneMemory)
        )); // 10 pages left
        assert_eq!(p.leases[1].promised, 0);
        promise(&mut p, 1, (4 * PAGE) as u64).unwrap();
        grow(&mut p, 1, (4 * PAGE) as u64).unwrap();
        let before = p.pool.census();
        let next = p.tables.entries(1, 5)[4];
        assert!(matches!(
            grow(&mut p, 1, (16 * PAGE) as u64),
            Err(PagesError::LaneMemory)
        ));
        assert_eq!(p.ids(1).len(), 4);
        assert_eq!(p.tables.entries(1, 5)[4], next); // its next entry as it was
        assert_eq!(p.pool.census().free, before.free);
        assert_eq!(p.pool.census().promised, before.promised);
        for lane in 0..2 {
            leave(&mut p, lane, None);
        }
        empty(&p);
    }

    /// Mirrors `slot_pages_test.zig:78` test "a stream that leaves mid-prompt,
    /// cancelled or failed, gives every page and its promise back".
    #[test]
    fn a_stream_that_leaves_mid_prompt_cancelled_or_failed_gives_every_page_and_its_promise_back() {
        let mut p = pool(2, 16 * PAGE as u32, 32);
        promise(&mut p, 1, (3 * PAGE) as u64).unwrap();
        grow(&mut p, 1, (3 * PAGE) as u64).unwrap();
        promise(&mut p, 0, (12 * PAGE + PASS) as u64).unwrap();
        grow(&mut p, 0, (5 * PAGE) as u64).unwrap(); // five of its twelve prompt pages written
        leave(&mut p, 0, None);
        assert_eq!(p.ids(0).len(), 0);
        assert_eq!(p.leases[0].promised, 0);
        assert_eq!(p.ids(1).len(), 3); // the other stream keeps its own
        leave(&mut p, 1, None);
        empty(&p);
    }

    /// Mirrors `slot_pages_test.zig:93` test "a reset mid-prompt gives the
    /// slot's pages back before the new prompt takes its own; a kept holder's
    /// page stays".
    #[test]
    fn a_reset_mid_prompt_gives_the_slots_pages_back_before_the_new_prompt_takes_its_own_and_a_kept_holders_page_stays() {
        let mut p = pool(2, 4 * PAGE as u32, 8);
        promise(&mut p, 0, (3 * PAGE) as u64).unwrap();
        grow(&mut p, 0, (3 * PAGE) as u64).unwrap();
        let old: [u32; 3] = p.ids(0).try_into().unwrap();
        p.pool.retain(old[1]); // a kept state's hold on one of them
        start_over(&mut p, 0);
        assert_eq!(p.ids(0).len(), 0);
        assert_eq!(p.pool.holders(old[0]), 0);
        assert_eq!(p.pool.holders(old[1]), 1);
        assert_eq!(p.pool.holders(old[2]), 0);
        promise(&mut p, 0, (2 * PAGE) as u64).unwrap(); // the new prompt
        grow(&mut p, 0, (2 * PAGE) as u64).unwrap();
        for &id in p.ids(0) {
            assert!(id != old[1]);
        }
        assert_eq!(p.ids(0).len(), 2);
        leave(&mut p, 0, None);
        p.pool.release(old[1]);
        empty(&p);
    }

    /// Mirrors `slot_pages_test.zig:115` test "a stream moving to slot 0 leaves
    /// its old slot empty and unpromised; slot 0 holds its rows".
    #[test]
    fn a_stream_moving_to_slot_0_leaves_its_old_slot_empty_and_unpromised_and_slot_0_holds_its_rows() {
        let mut p = pool(2, 16 * PAGE as u32, 24);
        promise(&mut p, 0, (6 * PAGE) as u64).unwrap();
        grow(&mut p, 0, (6 * PAGE) as u64).unwrap();
        promise(&mut p, 1, (8 * PAGE + PASS) as u64).unwrap();
        grow(&mut p, 1, (8 * PAGE) as u64).unwrap();
        leave(&mut p, 0, None); // slot 0's reply ended
        grow(&mut p, 0, (8 * PAGE) as u64).unwrap(); // qwen27_slots.promote: the copy covers slot 0 first
        leave(&mut p, 1, None);
        promise(&mut p, 0, (8 * PAGE + PASS) as u64).unwrap();
        assert_eq!(p.ids(1).len(), 0);
        assert_eq!(p.leases[1].promised, 0);
        assert_eq!(p.ids(0).len(), 8);
        assert_eq!(p.leases[0].promised, 2);
        leave(&mut p, 0, None);
        empty(&p);
    }

    /// Mirrors `slot_pages_test.zig:134` test "a reply that finds no page
    /// mid-run fails its growth; its round's streams leave and no page or
    /// promise stays".
    #[test]
    fn a_reply_that_finds_no_page_mid_run_fails_its_growth_and_its_rounds_streams_leave_with_nothing_left() {
        let mut p = pool(2, 32 * PAGE as u32, 36);
        promise(&mut p, 0, (20 * PAGE + PASS) as u64).unwrap();
        grow(&mut p, 0, (20 * PAGE) as u64).unwrap();
        promise(&mut p, 1, (12 * PAGE + PASS) as u64).unwrap();
        grow(&mut p, 1, (12 * PAGE) as u64).unwrap();
        grow(&mut p, 0, (22 * PAGE) as u64).unwrap();
        assert!(matches!(
            grow(&mut p, 1, (16 * PAGE) as u64),
            Err(PagesError::LaneMemory)
        )); // Runner.cover in the round fails the verify
        for lane in 0..2 {
            leave(&mut p, lane, None); // lane_host_end.failRound ends both; each unbind releases its slot
        }
        empty(&p);
    }

    /// Mirrors `slot_pages_test.zig:147` test "a standing slot 0 keeps the pages
    /// of its committed rows, nothing past them and no promise".
    #[test]
    fn a_standing_slot_0_keeps_the_pages_of_its_committed_rows_nothing_past_them_and_no_promise() {
        let mut p = pool(2, 16 * PAGE as u32, 16);
        promise(&mut p, 0, (6 * PAGE + PASS) as u64).unwrap();
        grow(&mut p, 0, (8 * PAGE) as u64).unwrap();
        leave(&mut p, 0, Some((6 * PAGE + 9) as u64)); // its rows stay for the next prompt's resume
        assert_eq!(p.ids(0).len(), 7);
        assert_eq!(p.leases[0].promised, 0);
        assert_eq!(p.pool.census().promised, 0);
        promise(&mut p, 0, (7 * PAGE + PASS) as u64).unwrap(); // the resume's promise counts the pages it holds
        assert_eq!(p.leases[0].promised, 2);
        leave(&mut p, 0, None);
        empty(&p);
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
