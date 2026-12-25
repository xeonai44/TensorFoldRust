//! Muse Spark's kept prompt states: rank 0's state pins and slot choice, and the
//! plan-link cache words.
//!
//! Port of the host pins/words half of `zig/src/families/muse_spark/kept.zig`
//! (`Kind`, `WORDS`, `words`, `State`, `Pins`, `chunkRows`). The CUDA `Copies`
//! device-buffer map needs a driver and a live model and is not part of this
//! slice. Pins keep states in a vector and address them by their stable id.

/// A cache word on the plan link: `[Op.cache, kind, id, slot, slot2, at]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i64)]
pub enum Kind {
    Save = 0,
    Restore = 1,
    Copy = 2,
    Drop = 3,
}

impl Kind {
    /// Upstream: `std.enums.fromInt(Kind, v)`.
    #[must_use]
    pub fn from_i64(v: i64) -> Option<Kind> {
        match v {
            0 => Some(Kind::Save),
            1 => Some(Kind::Restore),
            2 => Some(Kind::Copy),
            3 => Some(Kind::Drop),
            _ => None,
        }
    }
}

pub const WORDS: usize = 6;

/// The words of a cache step (`Op.cache` is the first word's value, passed in
/// so this file needs no engine).
///
/// Upstream: `kept.zig:177  pub fn words`.
#[must_use]
pub fn words(op: i64, kind: Kind, id: u64, slot: u32, slot2: u32, at: usize) -> [i64; WORDS] {
    [
        op,
        kind as i64,
        id as i64,
        i64::from(slot),
        i64::from(slot2),
        at as i64,
    ]
}

/// One kept state on rank 0: the slot whose full-layer rows it pins, its
/// position, its window copy's id.
///
/// Upstream: `kept.zig:184  pub const State`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub id: u64,
    pub slot: u32,
    pub at: u32,
    /// false once a pass rewrote rows under `at` (the cache drops it at its next lookup or eviction)
    pub live: bool,
    /// its window copy is gone already (on every rank)
    pub freed: bool,
    pub used: u64,
}

/// Rank 0's kept states and the slot choice that keeps them alive.
///
/// Upstream: `kept.zig:194  pub const Pins`.
#[derive(Clone, Debug, Default)]
pub struct Pins {
    pub states: Vec<State>,
    next: u64,
    tick: u64,
}

impl Pins {
    #[must_use]
    pub fn new() -> Pins {
        Pins {
            states: Vec::new(),
            next: 1,
            tick: 0,
        }
    }

    /// Add a live state on `slot` at `at`; returns its stable id.
    ///
    /// Upstream: `kept.zig:203  pub fn add`.
    pub fn add(&mut self, slot: u32, at: u32) -> u64 {
        self.tick += 1;
        let id = self.next;
        self.states.push(State {
            id,
            slot,
            at,
            live: true,
            freed: false,
            used: self.tick,
        });
        self.next += 1;
        id
    }

    /// Upstream: `kept.zig:213  pub fn remove`.
    pub fn remove(&mut self, id: u64) {
        if let Some(i) = self.state_index(id) {
            self.states.swap_remove(i);
        }
    }

    /// Upstream: `kept.zig:218  pub fn touch`.
    pub fn touch(&mut self, id: u64) {
        self.tick += 1;
        let tick = self.tick;
        if let Some(st) = self.state_mut(id) {
            st.used = tick;
        }
    }

    fn state_index(&self, id: u64) -> Option<usize> {
        self.states.iter().position(|s| s.id == id)
    }

    fn state(&self, id: u64) -> Option<&State> {
        self.states.iter().find(|s| s.id == id)
    }

    fn state_mut(&mut self, id: u64) -> Option<&mut State> {
        self.states.iter_mut().find(|s| s.id == id)
    }

    /// The lowest slot of `free` (slot bits) that no live state pins.
    ///
    /// Upstream: `kept.zig:224  pub fn unpinned`.
    #[must_use]
    pub fn unpinned(&self, free: u32) -> Option<u32> {
        let mut bits = free;
        while bits != 0 {
            let slot = bits.trailing_zeros();
            let pinned = self
                .states
                .iter()
                .any(|st| st.live && st.slot == slot);
            if !pinned {
                return Some(slot);
            }
            bits &= bits - 1;
        }
        None
    }

    /// Whether a live state of `slot` sits past `at` (a pass resumed at `at`
    /// there would end it).
    ///
    /// Upstream: `kept.zig:238  pub fn later`.
    #[must_use]
    pub fn later(&self, slot: u32, at: u32) -> bool {
        self.states
            .iter()
            .any(|st| st.live && st.slot == slot && st.at > at)
    }

    /// A stream's slot from `free`: the lowest no live state pins, else the one
    /// whose newest state is oldest.
    ///
    /// Upstream: `kept.zig:245  pub fn pick`.
    #[must_use]
    pub fn pick(&self, free: u32) -> Option<u32> {
        if free == 0 {
            return None;
        }
        let mut best: Option<u32> = None;
        let mut best_used = u64::MAX;
        let mut bits = free;
        while bits != 0 {
            let slot = bits.trailing_zeros();
            let mut newest: u64 = 0;
            for st in &self.states {
                if st.live && st.slot == slot {
                    newest = newest.max(st.used);
                }
            }
            if newest == 0 {
                return Some(slot);
            }
            if newest < best_used {
                best_used = newest;
                best = Some(slot);
            }
            bits &= bits - 1;
        }
        best
    }

    /// A resume's slot: `st`'s own when free and safe, else a free unpinned one
    /// (prefix copied), else LRU (or None).
    ///
    /// Upstream: `kept.zig:266  pub fn resumeSlot`.
    #[must_use]
    pub fn resume_slot(&self, free: u32, id: u64) -> Option<u32> {
        let st = self.state(id)?;
        let own = free & (1u32.checked_shl(st.slot).unwrap_or(0)) != 0;
        if own && !self.later(st.slot, st.at) {
            return Some(st.slot);
        }
        if let Some(u) = self.unpinned(free) {
            return Some(u);
        }
        if own {
            return Some(st.slot);
        }
        self.pick(free)
    }

    /// A pass on `slot` from `from` ends its live states past it; the first
    /// `out_cap` ended ids are returned for immediate freeing.
    ///
    /// Upstream: `kept.zig:277  pub fn overwrite`.
    pub fn overwrite(&mut self, slot: u32, from: u32, out_cap: usize) -> Vec<u64> {
        let mut out = Vec::new();
        for st in &mut self.states {
            if st.live && st.slot == slot && st.at > from {
                st.live = false;
                if out.len() < out_cap {
                    out.push(st.id);
                }
            }
        }
        out
    }

    /// Upstream: `kept.zig:290  pub fn liveCount`.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.states.iter().filter(|s| s.live).count()
    }
}

/// The rows of a pass's next chunk from `at` of `len`: at most `cap`, ending at
/// the next mark past `at` if sooner.
///
/// Upstream: `kept.zig:294  pub fn chunkRows`.
#[must_use]
pub fn chunk_rows(at: usize, len: usize, cap: usize, marks: &[u32]) -> usize {
    let mut n = cap.min(len - at);
    for &mk in marks {
        let mk = mk as usize;
        if mk > at && mk < at + n {
            n = mk - at;
            break;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `kept.zig:244  test "chunks end at marks, the prompt's end or the cap"`.
    #[test]
    fn chunks_end_at_marks_the_prompts_end_or_the_cap() {
        assert_eq!(chunk_rows(0, 5000, 1024, &[]), 1024);
        assert_eq!(chunk_rows(0, 5000, 1024, &[300, 4000]), 300);
        assert_eq!(chunk_rows(300, 5000, 1024, &[300, 4000]), 1024);
        assert_eq!(chunk_rows(1024, 5000, 1024, &[300, 4000]), 1024);
        assert_eq!(chunk_rows(3048, 5000, 1024, &[300, 4000]), 952);
        assert_eq!(chunk_rows(4000, 5000, 1024, &[300, 4000]), 1000);
        assert_eq!(chunk_rows(2047, 4096, 128, &[2048]), 1);
        assert_eq!(chunk_rows(2048, 4096, 128, &[2048]), 128);
        assert_eq!(chunk_rows(4091, 4096, 128, &[5000]), 5);
    }

    /// Upstream: `kept.zig:257  test "slot choice keeps live states: free unpinned slots first, then the least recently used"`.
    #[test]
    fn slot_choice_keeps_live_states_free_unpinned_slots_first_then_the_least_recently_used() {
        let mut p = Pins::new();
        assert_eq!(p.pick(0b1111), Some(0));
        assert_eq!(p.pick(0), None);
        let a = p.add(0, 4096); // conversation A on slot 0
        let b = p.add(1, 9000); // B on slot 1
        assert_eq!(p.pick(0b1111), Some(2)); // a new conversation takes an unpinned slot
        assert_eq!(p.pick(0b0011), Some(0)); // only pinned slots: A was used longest ago
        p.touch(a);
        assert_eq!(p.pick(0b0011), Some(1)); // now B is
        assert_eq!(p.unpinned(0b1111), Some(2));
        assert_eq!(p.unpinned(0b0011), None);
        assert!(p.later(0, 2048) && !p.later(0, 4096) && !p.later(2, 0));
        assert_eq!(p.overwrite(1, 9000, 4).len(), 0); // a pass resumed at B's own mark keeps B
        assert!(p.states.iter().find(|s| s.id == b).unwrap().live);
        let ended = p.overwrite(1, 0, 4); // a fresh pass on slot 1 ends B
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0], b);
        assert!(!p.states.iter().find(|s| s.id == b).unwrap().live);
        assert!(p.states.iter().find(|s| s.id == a).unwrap().live);
        assert_eq!(p.live_count(), 1);
        assert_eq!(p.pick(0b0011), Some(1)); // a slot whose states all ended is unpinned again
        p.remove(b);
        assert_eq!(p.states.len(), 1);
    }

    /// Upstream: `kept.zig:285  test "a resume at an earlier mark ends the later states of its slot only"`.
    #[test]
    fn a_resume_at_an_earlier_mark_ends_the_later_states_of_its_slot_only() {
        let mut p = Pins::new();
        let h = p.add(0, 2048); // the history's mark
        let r = p.add(0, 6000); // the reply's warm end
        let o = p.add(1, 6000); // another slot's
        let ended = p.overwrite(0, 2048, 1); // an edited last message resumes at the history
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0], r);
        let live = |p: &Pins, id: u64| p.states.iter().find(|s| s.id == id).unwrap().live;
        assert!(live(&p, h) && !live(&p, r) && live(&p, o));
        p.add(1, 7000);
        assert_eq!(p.overwrite(1, 0, 1).len(), 1); // two end, one fits `out`: the other keeps its copy
        assert_eq!(p.live_count(), 1); // the history's mark only
        assert!(live(&p, h) && !live(&p, o));
    }

    /// Upstream: `kept.zig:303  test "a resume takes its own slot unless that ends later states or the slot is busy"`.
    #[test]
    fn a_resume_takes_its_own_slot_unless_that_ends_later_states_or_the_slot_is_busy() {
        let mut p = Pins::new();
        let sys = p.add(0, 1500); // a shared system block's state
        assert_eq!(p.resume_slot(0b1111, sys), Some(0)); // nothing later on slot 0: resume in place
        let conv = p.add(0, 8000); // the conversation that kept it went on
        assert_eq!(p.resume_slot(0b1111, sys), Some(1)); // another conversation copies the prefix to slot 1
        assert_eq!(p.resume_slot(0b1111, conv), Some(0)); // the conversation itself resumes in place
        assert_eq!(p.resume_slot(0b1110, conv), Some(1)); // its slot busy: an unpinned free one
        p.add(2, 100);
        p.add(3, 100);
        assert_eq!(p.resume_slot(0b1101, sys), Some(0)); // no unpinned slot: its own, ending the later state
        p.touch(sys);
        assert_eq!(p.resume_slot(0b1100, conv), Some(2)); // busy and no unpinned: the least recently used
        assert_eq!(p.resume_slot(0, conv), None);
    }

    /// Upstream: `kept.zig:321  test "cache words round-trip the plan link"`.
    #[test]
    fn cache_words_round_trip_the_plan_link() {
        let w = words(5, Kind::Copy, 7, 2, 3, 70000);
        assert_eq!(w[0], 5);
        assert_eq!(Kind::from_i64(w[1]), Some(Kind::Copy));
        assert_eq!(w[5], 70000);
    }
}
