//! A prompt pass's marks: those a call runs past, the cache's keeps there
//! (the last call's after the first token), and their crossing between the
//! two Macs.
//!
//! Port of `zig/src/families/flashnext/marks.zig` — this tranche the slot
//! table and the layer index (upstream marks.zig:8-32); the Driver and the
//! pair crossing ride the engine tranche (they take the Engine and the
//! two-Mac fabric, Phase 3).

#![cfg(target_os = "macos")]

use crate::replay::{Buf, Run, CS_ROW, PLE_TAIL, SO_ROW, WIDE};

/// Marks a prompt call can take its DeltaNet states at without ending
/// there.
pub const MARKS: usize = 4;

/// Why a mark slot's construction refused (upstream's error set is the
/// allocator's; the port's buffer() carries it).
pub type Error = crate::replay::Error;

/// Each DeltaNet layer's conv windows and states at up to MARKS rows of
/// one prompt call ([linear layer]`[mark]`), and each mark's n-gram tail
/// (upstream marks.zig:13  Slots).
pub struct Slots {
    pub cs: Buf,
    pub so: Buf,
    /// [mark][PLE_TAIL rows]: where speed-up mode's pair chunks leave each
    /// mark's n-gram tail on both Macs
    pub tails: Buf,
}

impl Slots {
    pub fn init(r: &mut Run, linear: usize) -> Result<Slots, Error> {
        Ok(Slots {
            cs: r.buffer(linear * MARKS * CS_ROW)?,
            so: r.buffer(linear * MARKS * SO_ROW)?,
            tails: r.buffer(MARKS * PLE_TAIL * WIDE * 2)?,
        })
    }

    pub fn tail_at(&self, mark: usize) -> Buf {
        Buf {
            b: self.tails.b.clone(),
            off: self.tails.off + mark * PLE_TAIL * WIDE * 2,
        }
    }

    pub fn cs_at(&self, li: usize, mark: usize) -> Buf {
        Buf {
            b: self.cs.b.clone(),
            off: self.cs.off + (li * MARKS + mark) * CS_ROW,
        }
    }

    pub fn so_at(&self, li: usize, mark: usize) -> Buf {
        Buf {
            b: self.so.b.clone(),
            off: self.so.off + (li * MARKS + mark) * SO_ROW,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slots' offsets: [linear layer][mark] at the row strides, the
    /// tails [mark][PLE_TAIL rows] (upstream marks.zig:22-30).
    #[test]
    fn the_mark_slots_pin() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the slots test skips");
            return;
        };
        let mut r = Run::init(gpu);
        let linear = 36usize; // 48 layers, 12 attention
        let k = Slots::init(&mut r, linear).unwrap();
        // the tails: one mark a row band
        assert_eq!(0, k.tail_at(0).off);
        assert_eq!(PLE_TAIL * WIDE * 2, k.tail_at(1).off);
        assert_eq!(3 * PLE_TAIL * WIDE * 2, k.tail_at(3).off);
        // the conv states: [li][mark] over CS_ROW
        assert_eq!(0, k.cs_at(0, 0).off);
        assert_eq!(CS_ROW, k.cs_at(0, 1).off);
        assert_eq!(MARKS * CS_ROW, k.cs_at(1, 0).off);
        assert_eq!((2 * MARKS + 3) * CS_ROW, k.cs_at(2, 3).off);
        // the states: the same over SO_ROW
        assert_eq!((35 * MARKS + 2) * SO_ROW, k.so_at(35, 2).off);
        // the buffers hold the whole table
        assert_eq!(linear * MARKS * CS_ROW, k.cs.b.len());
        assert_eq!(linear * MARKS * SO_ROW, k.so.b.len());
        assert_eq!(MARKS * PLE_TAIL * WIDE * 2, k.tails.b.len());
    }

    /// The mark count is 4 (upstream marks.zig:11).
    #[test]
    fn marks_pin() {
        assert_eq!(4, MARKS);
    }
}

/// A layer's index among the DeltaNet layers (upstream marks.zig:33
/// linearIndex).
pub fn linear_index(linear: &[bool], i: usize) -> usize {
    linear[..i].iter().filter(|&&l| l).count()
}

#[cfg(test)]
mod linear_tests {
    use super::*;

    /// The linear layers' index at a layer (upstream marks.zig:33).
    #[test]
    fn linear_index_pin() {
        // the 48-layer shape: 3 linear then an attention, repeating
        let kinds: Vec<bool> = (0..48).map(|i| i % 4 != 3).collect();
        assert_eq!(0, linear_index(&kinds, 0));
        assert_eq!(3, linear_index(&kinds, 3)); // layers 0-2 linear
        assert_eq!(3, linear_index(&kinds, 4)); // layer 3 attention
        assert_eq!(6, linear_index(&kinds, 8)); // 0,1,2,4,5,6 linear before layer 8
        assert_eq!(36, linear_index(&kinds, 48));
    }
}

/// The segment and its prompt buffers' row that a mark `at` rows into a
/// call of `n` rows falls in (its last row before the mark; upstream
/// marks.zig:36  markSeg — the port's segments are the caller's Vec).
pub fn mark_seg(starts: &[usize], _rows: &[usize], at: usize) -> (usize, usize) {
    let mut k = 0;
    while k + 1 < starts.len() && at > starts[k + 1] {
        k += 1;
    }
    (k, at - starts[k])
}

/// The n-gram history at row `row` of a call from `at`: `hist0` (the two
/// tokens before the call) moved on by the call's tokens (upstream
/// marks.zig:118  histAt).
pub fn hist_at(hist0: [i64; 2], prompt: &[u32], at: usize, row: usize) -> [i64; 2] {
    let mut hist = hist0;
    for tok in &prompt[at + row - row.min(2)..at + row] {
        hist = [hist[1], *tok as i64];
    }
    hist
}

/// A kept state's mark (the engine's `passed`; the prompt cache reads it
/// through the callback, upstream marks.zig:126  keep).
#[derive(Clone)]
pub struct Passed {
    pub at: usize,
    pub slot: usize,
    /// the tail rows the segment's cin holds at the mark
    pub tail: Buf,
    pub hist: [i64; 2],
}

/// The marks a reply drives (upstream marks.zig:43  Driver, the
/// single-Mac half; the pair crossing is Phase 3).
pub struct Driver {
    pub marks: Vec<u32>,
    /// the next mark
    pub next: usize,
    /// the last call's passed marks (kept after the first token)
    pub late: Vec<Passed>,
    pub crossing_done: bool,
}

impl Driver {
    pub fn new(marks: &[u32]) -> Driver {
        Driver { marks: marks.to_vec(), next: 0, late: Vec::new(), crossing_done: true }
    }

    /// Rows from `at` to the next mark (to `len`, the prompt's end, when
    /// none).
    pub fn to_next(&self, at: usize, len: usize) -> usize {
        (if self.next < self.marks.len() { self.marks[self.next] as usize } else { len }) - at
    }

    /// The marks inside a call of `rows` rows from `at`, as rows of the
    /// call (up to MARKS); `cut` ends the call at the next one (upstream
    /// marks.zig:56  inside).
    pub fn inside(&self, at: usize, rows: usize, out: &mut [u32; MARKS]) -> (usize, Option<usize>) {
        let mut n = 0usize;
        while self.next + n < self.marks.len() && self.marks[self.next + n] < (at + rows) as u32 {
            if n == MARKS {
                return (n, Some(self.marks[self.next + n] as usize - at));
            }
            out[n] = self.marks[self.next + n] - at as u32;
            n += 1;
        }
        (n, None)
    }

    /// A mark the call ran past: kept now, or after the first token when
    /// the call ends the prompt (its sources stay put till then; upstream
    /// marks.zig:69  passed → keep).
    pub fn passed(
        &mut self,
        passed_slot: &mut Option<Passed>,
        marked: Option<&dyn Fn(usize)>,
        p: Passed,
        last_call: bool,
    ) {
        if !last_call {
            keep(passed_slot, marked, p);
            return;
        }
        self.late.push(p);
    }

    /// After a call that ends at `at` with `n` marks inside it: the next
    /// mark, and a mark the call ends on kept now (upstream marks.zig:79
    /// after).
    pub fn after(
        &mut self,
        _passed_slot: &mut Option<Passed>,
        marked: Option<&dyn Fn(usize)>,
        at: usize,
        n: usize,
    ) {
        self.next += n;
        if self.next < self.marks.len() && at == self.marks[self.next] as usize {
            if let Some(f) = marked {
                f(at);
            }
            self.next += 1;
        }
    }

    /// After the first token: the last call's marks kept (upstream
    /// marks.zig:86  flush; the crossing is Phase 3).
    pub fn flush(&mut self, passed_slot: &mut Option<Passed>, marked: Option<&dyn Fn(usize)>) {
        for p in self.late.drain(..) {
            keep(passed_slot, marked, p);
        }
    }
}

/// The prompt cache keeps the state at a mark a call ran past (upstream
/// marks.zig:126  keep).
fn keep(passed_slot: &mut Option<Passed>, marked: Option<&dyn Fn(usize)>, p: Passed) {
    let at = p.at;
    *passed_slot = Some(p);
    if let Some(f) = marked {
        f(at);
    }
    *passed_slot = None;
}

#[cfg(test)]
mod driver_tests {
    use super::*;

    /// A call's marks: those inside it, the cut past MARKS, and the history
    /// at a mark (upstream marks.zig's test).
    #[test]
    fn the_driver_pins() {
        let mut d = Driver::new(&[10, 20, 30, 40, 50, 60]);
        let mut rows = [0u32; MARKS];
        let (n, cut) = d.inside(5, 30, &mut rows);
        assert_eq!(3, n);
        assert_eq!(None, cut);
        assert_eq!(&[5, 15, 25], &rows[..3]);
        let (n, cut) = d.inside(5, 100, &mut rows);
        assert_eq!(4, n);
        assert_eq!(Some(45), cut);
        assert_eq!(5, d.to_next(5, 999));
        let prompt = [1u32, 2, 3, 4, 5, 6];
        assert_eq!([3i64, 4], hist_at([8, 9], &prompt, 2, 2));
        assert_eq!([9i64, 3], hist_at([8, 9], &prompt, 2, 1));
        // a passed mark lands in the engine's slot and comes back out
        let mut slot: Option<Passed> = None;
        let seen: std::cell::RefCell<Vec<usize>> = std::cell::RefCell::new(Vec::new());
        let marked = |at: usize| seen.borrow_mut().push(at);
        let tail = Buf { b: tensorfold_metal::Gpu::open().unwrap().buffer_with_len(16), off: 0 };
        d.passed(&mut slot, Some(&marked), Passed { at: 17, slot: 1, tail: tail.clone(), hist: [8, 9] }, false);
        assert!(slot.is_none());
        assert_eq!(&[17], &seen.borrow()[..]);
        // the call ends the prompt: the mark waits for the flush
        d.passed(&mut slot, Some(&marked), Passed { at: 19, slot: 0, tail: tail.clone(), hist: [8, 9] }, true);
        assert!(slot.is_none());
        assert_eq!(1, d.late.len());
        d.flush(&mut slot, Some(&marked));
        assert_eq!(&[17, 19], &seen.borrow()[..]);
        // after: the next mark moves, a mark the call ends on keeps now
        d.next = 0;
        d.after(&mut slot, Some(&marked), 10, 0);
        assert_eq!(1, d.next);
    }
}
