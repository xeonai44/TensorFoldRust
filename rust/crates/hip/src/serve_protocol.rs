//! Tensor parallelism's step protocol: rank 0 decides and sends each step,
//! the ranks behind the link apply it.
//!
//! Port of `zig/src/hip_serve/protocol.zig` (309 lines): `Op`, `step`,
//! `pagesFit`, `pageFits`, `slotFits`, `NO_SNAPSHOT`, `Sender` (rank 0's
//! message assembly over any [`Link`]) and `FollowerFamily`/`Follower`
//! (follower dispatch framing over a family). The family-specific prefill,
//! verify, keep, pages, snap and copy implementations live in the family
//! workers and are a device/runtime gap here. Port adaptations: Rust's
//! infallible `Vec`/`HashMap` replace allocator OOM returns, and out-of-range
//! row/page counts return `ProtocolError::Family(...)` instead of trapping in
//! `@intCast`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::collective::Link;

/// A message's first word: rank 0 decides every match, eviction, page and
/// slot, and a rank only applies it (`protocol.zig:7  pub const Op`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    Stop = 0,
    Prefill = 1,
    Fill = 2,
    Verify = 3,
    Keep = 4,
    Release = 5,
    Pages = 6,
    Snap = 7,
    Copy = 8,
}

impl Op {
    #[must_use]
    pub fn from_word(word: u32) -> Option<Op> {
        match word {
            0 => Some(Op::Stop),
            1 => Some(Op::Prefill),
            2 => Some(Op::Fill),
            3 => Some(Op::Verify),
            4 => Some(Op::Keep),
            5 => Some(Op::Release),
            6 => Some(Op::Pages),
            7 => Some(Op::Snap),
            8 => Some(Op::Copy),
            _ => None,
        }
    }

    /// Fixed words this step reads (`protocol.zig:16  const need`).
    #[must_use]
    pub fn words(self) -> usize {
        match self {
            Op::Stop | Op::Prefill | Op::Verify | Op::Keep => 1,
            Op::Release => 2,
            Op::Fill | Op::Snap | Op::Copy => 3,
            Op::Pages => 4,
        }
    }
}

/// Why a protocol step or sender/follower operation refused
/// (`protocol.zig:11-...` error names).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    LinkFailed,
    GroupStopped,
    UnknownStream,
    NoPromptPass,
    PositionMismatch,
    Family(String),
}

impl std::fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProtocolError::LinkFailed => f.write_str("LinkFailed"),
            ProtocolError::GroupStopped => f.write_str("GroupStopped"),
            ProtocolError::UnknownStream => f.write_str("UnknownStream"),
            ProtocolError::NoPromptPass => f.write_str("NoPromptPass"),
            ProtocolError::PositionMismatch => f.write_str("PositionMismatch"),
            ProtocolError::Family(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for ProtocolError {}

/// A message's step once it holds the words that step reads
/// (`protocol.zig:10  pub fn step`).
///
/// # Errors
/// [`ProtocolError::LinkFailed`] for an empty/short/unknown message or a
/// pages count past the remaining words.
pub fn step(m: &[u32]) -> Result<Op, ProtocolError> {
    let Some(&first) = m.first() else {
        return Err(ProtocolError::LinkFailed);
    };
    let op = Op::from_word(first).ok_or(ProtocolError::LinkFailed)?;
    if m.len() < op.words() {
        return Err(ProtocolError::LinkFailed);
    }
    if op == Op::Pages && m[3] as usize > m.len() - 4 {
        return Err(ProtocolError::LinkFailed);
    }
    Ok(op)
}

/// Rank 0's table from page `first` on: no gap past this rank's `held`
/// pages, inside its `room`, ids in its pool (`protocol.zig:24  pub fn pagesFit`).
#[must_use]
pub fn pages_fit(first: usize, ids: &[u32], held: usize, room: usize, pool: usize) -> bool {
    if first > held || ids.len() > room || first > room - ids.len() {
        return false;
    }
    ids.iter().all(|&id| (id as usize) < pool)
}

/// A page rank 0 names, against this rank's pool of `pool` pages
/// (`protocol.zig:31  pub fn pageFits`).
#[must_use]
pub fn page_fits(page: u32, pool: usize) -> bool {
    (page as usize) < pool
}

/// A snapshot slot rank 0 names: one this rank holds, or the next one
/// (`protocol.zig:36  pub fn slotFits`).
#[must_use]
pub fn slot_fits(slot: u32, slots: usize) -> bool {
    u64::from(slot) <= slots as u64
}

/// The prefill message's snapshot slot when the pass starts from nothing
/// (`protocol.zig:41  pub const no_snapshot`).
pub const NO_SNAPSHOT: u32 = u32::MAX;

/// Rank 0's side: the other ranks behind the link (none on a lone rank, where
/// every send is a no-op) (`protocol.zig:44  pub const Sender`).
#[derive(Default)]
pub struct Sender<'a> {
    pub link: Option<&'a dyn Link>,
    /// The family's flag that a rank could not take a round: no step is sent
    /// after it (upstream `*const bool`; atomic for shared mutation here).
    pub stopped: Option<&'a AtomicBool>,
    pub msg: Vec<u32>,
}

impl<'a> Sender<'a> {
    pub fn new(link: Option<&'a dyn Link>) -> Sender<'a> {
        Sender {
            link,
            stopped: None,
            msg: Vec::new(),
        }
    }

    pub fn deinit(&mut self) {
        self.msg.clear();
    }

    #[must_use]
    pub fn on(&self) -> bool {
        self.link.is_some()
    }

    /// A message begun: `op` and its first words; `add` extends it, `finish`
    /// sends it (`protocol.zig:60  pub fn begin`).
    ///
    /// # Errors
    /// [`ProtocolError::GroupStopped`] when the family stopped the group.
    pub fn begin(&mut self, op: Op, words: &[u32]) -> Result<(), ProtocolError> {
        if self.link.is_none() {
            return Ok(());
        }
        if self.stopped.is_some_and(|b| b.load(Ordering::Acquire)) {
            return Err(ProtocolError::GroupStopped);
        }
        self.msg.clear();
        self.msg.push(op as u32);
        self.msg.extend_from_slice(words);
        Ok(())
    }

    /// # Errors
    /// Never on the host (kept for upstream's fallible signature).
    pub fn add(&mut self, words: &[u32]) -> Result<(), ProtocolError> {
        if self.link.is_none() {
            return Ok(());
        }
        self.msg.extend_from_slice(words);
        Ok(())
    }

    /// # Errors
    /// [`ProtocolError::GroupStopped`] or [`ProtocolError::LinkFailed`].
    pub fn finish(&mut self) -> Result<(), ProtocolError> {
        if self.stopped.is_some_and(|b| b.load(Ordering::Acquire)) {
            return Err(ProtocolError::GroupStopped);
        }
        if let Some(l) = self.link {
            l.send(&self.msg).map_err(|_| ProtocolError::LinkFailed)?;
        }
        Ok(())
    }

    /// `op` with `parts` joined after it, as one message
    /// (`protocol.zig:79  pub fn send`).
    ///
    /// # Errors
    /// [`ProtocolError::GroupStopped`] or [`ProtocolError::LinkFailed`].
    pub fn send(&mut self, op: Op, parts: &[&[u32]]) -> Result<(), ProtocolError> {
        if self.link.is_none() {
            return Ok(());
        }
        self.begin(op, &[])?;
        for p in parts {
            self.add(p)?;
        }
        self.finish()
    }

    /// # Errors
    /// [`ProtocolError::GroupStopped`] or [`ProtocolError::LinkFailed`].
    pub fn stop(&mut self) -> Result<(), ProtocolError> {
        self.send(Op::Stop, &[])
    }

    /// The prompt pass of lane `id` runs to row `to`
    /// (`protocol.zig:91  pub fn fill`).
    ///
    /// # Errors
    /// Sender refusal.
    pub fn fill(&mut self, id: u32, to: usize) -> Result<(), ProtocolError> {
        if self.link.is_none() {
            return Ok(());
        }
        if self.stopped.is_some_and(|b| b.load(Ordering::Acquire)) {
            return Err(ProtocolError::GroupStopped);
        }
        let to = u32::try_from(to).map_err(|_| ProtocolError::Family("RowCount".into()))?;
        self.send(Op::Fill, &[&[id, to]])
    }

    /// # Errors
    /// Sender refusal.
    pub fn release(&mut self, id: u32) -> Result<(), ProtocolError> {
        self.send(Op::Release, &[&[id]])
    }

    /// Lane `id`'s pages from page `first` on are `ids`
    /// (`protocol.zig:100  pub fn pages`).
    ///
    /// # Errors
    /// Sender refusal.
    pub fn pages(&mut self, id: u32, first: usize, ids: &[u32]) -> Result<(), ProtocolError> {
        if self.link.is_none() {
            return Ok(());
        }
        if self.stopped.is_some_and(|b| b.load(Ordering::Acquire)) {
            return Err(ProtocolError::GroupStopped);
        }
        let first = u32::try_from(first).map_err(|_| ProtocolError::Family("PageCount".into()))?;
        let len = u32::try_from(ids.len()).map_err(|_| ProtocolError::Family("PageCount".into()))?;
        let head = [id, first, len];
        self.send(Op::Pages, &[&head, ids])
    }

    /// Slot `slot` takes lane `id`'s state (`protocol.zig:105  pub fn snap`).
    ///
    /// # Errors
    /// Sender refusal.
    pub fn snap(&mut self, id: u32, slot: u32) -> Result<(), ProtocolError> {
        self.send(Op::Snap, &[&[id, slot]])
    }

    /// Page `to` becomes a copy of page `from` (`protocol.zig:110  pub fn copy`).
    ///
    /// # Errors
    /// Sender refusal.
    pub fn copy(&mut self, from: u32, to: u32) -> Result<(), ProtocolError> {
        self.send(Op::Copy, &[&[from, to]])
    }
}

/// One prompt pass in progress on a follower: the prompt rank 0 sent and the
/// row it has reached (`protocol.zig:121  const Fill`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fill {
    pub prompt: Vec<u32>,
    pub at: usize,
}

/// The follower's lane and prompt-pass tables for a family's lane type.
#[derive(Debug)]
pub struct FollowState<L> {
    pub lanes: HashMap<u32, L>,
    pub fills: HashMap<u32, Fill>,
}

impl<L> Default for FollowState<L> {
    fn default() -> Self {
        FollowState {
            lanes: HashMap::new(),
            fills: HashMap::new(),
        }
    }
}

impl<L> FollowState<L> {
    /// # Errors
    /// [`ProtocolError::UnknownStream`] when no lane holds `id`.
    pub fn lane(&self, id: u32) -> Result<&L, ProtocolError> {
        self.lanes.get(&id).ok_or(ProtocolError::UnknownStream)
    }

    /// # Errors
    /// [`ProtocolError::UnknownStream`] when no lane holds `id`.
    pub fn lane_mut(&mut self, id: u32) -> Result<&mut L, ProtocolError> {
        self.lanes.get_mut(&id).ok_or(ProtocolError::UnknownStream)
    }

    pub fn drop_fill(&mut self, id: u32) {
        self.fills.remove(&id);
    }

    /// Lane `id` is `l` from now, running `prompt` from row `at`; any
    /// previous fill is dropped (its lane is the caller's to close first).
    pub fn put_lane(&mut self, id: u32, l: L, prompt: &[u32], at: usize) {
        self.drop_fill(id);
        self.lanes.insert(id, l);
        self.fills.insert(
            id,
            Fill {
                prompt: prompt.to_vec(),
                at,
            },
        );
    }
}

/// A family applied by a [`Follower`]: rank 0's step words are read whole by
/// the family's prefill/verify/keep, and its lanes are owned by the follower
/// state (`protocol.zig:116  pub fn Follower`).
pub trait FollowerFamily: Sized {
    type Lane;

    fn close(&mut self, lane: Self::Lane);

    /// # Errors
    /// The family's fill refusal.
    fn fill(
        &mut self,
        lane: &mut Self::Lane,
        prompt: &[u32],
        from: usize,
        to: usize,
    ) -> Result<(), ProtocolError>;

    /// # Errors
    /// The family's prefill refusal.
    fn prefill(
        &mut self,
        state: &mut FollowState<Self::Lane>,
        m: &[u32],
    ) -> Result<(), ProtocolError>;

    /// # Errors
    /// The family's verify refusal.
    fn verify(
        &mut self,
        state: &mut FollowState<Self::Lane>,
        m: &[u32],
    ) -> Result<(), ProtocolError>;

    /// # Errors
    /// The family's keep refusal.
    fn keep(
        &mut self,
        state: &mut FollowState<Self::Lane>,
        m: &[u32],
    ) -> Result<(), ProtocolError>;

    /// # Errors
    /// The family's pages refusal.
    fn pages(
        &mut self,
        lane: &mut Self::Lane,
        first: usize,
        ids: &[u32],
    ) -> Result<(), ProtocolError>;

    /// # Errors
    /// The family's snap refusal.
    fn snap(&mut self, lane: &mut Self::Lane, slot: u32) -> Result<(), ProtocolError>;

    /// # Errors
    /// The family's copy refusal.
    fn copy(&mut self, from: u32, to: u32) -> Result<(), ProtocolError>;
}

/// A rank above 0: runs rank 0's steps in order, so the collectives pair up.
pub struct Follower<F: FollowerFamily> {
    pub f: F,
    pub state: FollowState<F::Lane>,
}

impl<F: FollowerFamily> Follower<F> {
    pub fn new(f: F) -> Follower<F> {
        Follower {
            f,
            state: FollowState::default(),
        }
    }

    /// Closes every held lane and clears prompt passes.
    pub fn deinit(&mut self) {
        let lanes: Vec<F::Lane> = self.state.lanes.drain().map(|(_, l)| l).collect();
        for l in lanes {
            self.f.close(l);
        }
        self.state.fills.clear();
    }

    /// # Errors
    /// [`ProtocolError::UnknownStream`] when no lane holds `id`.
    pub fn lane(&self, id: u32) -> Result<&F::Lane, ProtocolError> {
        self.state.lane(id)
    }

    /// Lane `id` is `l` from now, running `prompt` from row `at` as rank 0
    /// says; a previous lane with that id is closed first.
    ///
    /// # Errors
    /// Never on the host; returns the caller's `l` on error in upstream.
    pub fn begin(
        &mut self,
        id: u32,
        l: F::Lane,
        prompt: &[u32],
        at: usize,
    ) -> Result<(), ProtocolError> {
        self.close(id);
        self.state.put_lane(id, l, prompt, at);
        Ok(())
    }

    /// Lane `id`'s current lane and prompt pass, if any, are gone (before a
    /// new lane takes the id) (`protocol.zig:150  pub fn close`).
    pub fn close(&mut self, id: u32) {
        self.state.drop_fill(id);
        if let Some(l) = self.state.lanes.remove(&id) {
            self.f.close(l);
        }
    }

    /// The next chunk of a prompt pass, to row `to`
    /// (`protocol.zig:168  fn fill`).
    ///
    /// # Errors
    /// [`ProtocolError::UnknownStream`], `NoPromptPass`, `PositionMismatch`
    /// or the family's fill refusal.
    pub fn fill(&mut self, id: u32, to: usize) -> Result<(), ProtocolError> {
        let Self { f, state } = self;
        let lane = state.lanes.get_mut(&id).ok_or(ProtocolError::UnknownStream)?;
        let done = {
            let fill = state.fills.get_mut(&id).ok_or(ProtocolError::NoPromptPass)?;
            if to > fill.prompt.len() || to <= fill.at {
                return Err(ProtocolError::PositionMismatch);
            }
            f.fill(lane, &fill.prompt, fill.at, to)?;
            fill.at = to;
            to == fill.prompt.len()
        };
        if done {
            state.fills.remove(&id);
        }
        Ok(())
    }

    /// Runs rank 0's steps until it says stop (`protocol.zig:178  pub fn follow`).
    ///
    /// # Errors
    /// Link, step-validation, lane/position or family refusals.
    pub fn follow(&mut self, link: &dyn Link) -> Result<(), ProtocolError> {
        let mut msg: Vec<u32> = Vec::new();
        loop {
            msg.clear();
            link.recv(&mut msg).map_err(|_| ProtocolError::LinkFailed)?;
            match step(&msg)? {
                Op::Stop => return Ok(()),
                // prefill, verify and keep are the family's own words: it
                // reads the message whole
                Op::Prefill => self.f.prefill(&mut self.state, &msg)?,
                // fill: id, end of the prompt pass's next chunk
                Op::Fill => self.fill(msg[1], msg[2] as usize)?,
                Op::Verify => self.f.verify(&mut self.state, &msg)?,
                Op::Keep => self.f.keep(&mut self.state, &msg)?,
                Op::Release => self.close(msg[1]),
                // pages: id, first page index, count, then the stream's table
                // from that index on
                Op::Pages => {
                    let first = msg[2] as usize;
                    let count = msg[3] as usize;
                    let ids = &msg[4..4 + count];
                    let Self { f, state } = self;
                    let lane = state.lane_mut(msg[1])?;
                    f.pages(lane, first, ids)?;
                }
                // snap: id, slot that takes the stream's state
                Op::Snap => {
                    let Self { f, state } = self;
                    let lane = state.lane_mut(msg[1])?;
                    f.snap(lane, msg[2])?;
                }
                // copy: from, to; page `to` becomes a copy of page `from`
                Op::Copy => self.f.copy(msg[1], msg[2])?,
            }
        }
    }
}

impl<F: FollowerFamily> Drop for Follower<F> {
    fn drop(&mut self) {
        self.deinit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collective::{How, LinkError, Step, Verdict};
    use std::cell::RefCell;

    /// A link that keeps what rank 0 sent, for the tests
    /// (`protocol.zig:206  const Recorder`).
    #[derive(Default)]
    struct Recorder {
        sent: RefCell<Vec<Vec<u32>>>,
    }

    impl Link for Recorder {
        fn send(&self, words: &[u32]) -> Result<(), LinkError> {
            self.sent.borrow_mut().push(words.to_vec());
            Ok(())
        }
        fn recv(&self, _out: &mut Vec<u32>) -> Result<(), LinkError> {
            Err(LinkError::LinkFailed)
        }
        fn agree(&self, _mine: Step, _how: How) -> Result<Verdict, LinkError> {
            Err(LinkError::LinkFailed)
        }
    }

    /// Mirrors `protocol.zig:230` test "a sender joins the op and its parts,
    /// and sends nothing on a lone rank".
    #[test]
    fn sender_joins_op_and_parts_and_lone_sends_nothing() {
        let lone = Sender::default();
        let mut lone = lone;
        lone.pages(3, 1, &[7, 8]).unwrap();
        assert_eq!(0, lone.msg.len());
        let r = Recorder::default();
        let mut s = Sender::new(Some(&r));
        s.pages(3, 1, &[7, 8]).unwrap();
        s.begin(Op::Verify, &[9, 2]).unwrap();
        s.add(&[10, 11]).unwrap();
        s.finish().unwrap();
        s.stop().unwrap();
        let sent = r.sent.borrow();
        assert_eq!(&[Op::Pages as u32, 3, 1, 2, 7, 8], sent[0].as_slice());
        assert_eq!(&[Op::Verify as u32, 9, 2, 10, 11], sent[1].as_slice());
        assert_eq!(&[Op::Stop as u32], sent[2].as_slice());
    }

    /// Mirrors `protocol.zig:253` test "a sender sends nothing once its family
    /// stopped the group".
    #[test]
    fn sender_stops_sending_once_group_stopped() {
        let r = Recorder::default();
        let stopped = AtomicBool::new(false);
        let mut s = Sender {
            link: Some(&r),
            stopped: Some(&stopped),
            msg: Vec::new(),
        };
        s.fill(1, 8).unwrap();
        stopped.store(true, Ordering::Release);
        assert_eq!(Err(ProtocolError::GroupStopped), s.fill(1, 16));
        assert_eq!(Err(ProtocolError::GroupStopped), s.stop());
        assert_eq!(1, r.sent.borrow().len());
    }

    /// Mirrors `protocol.zig:270` test "security: a step from the link is
    /// refused unless its message holds the words it reads".
    #[test]
    fn step_refuses_messages_without_words_they_read() {
        assert_eq!(Err(ProtocolError::LinkFailed), step(&[]));
        assert_eq!(Err(ProtocolError::LinkFailed), step(&[9]));
        assert_eq!(Err(ProtocolError::LinkFailed), step(&[0xffff_ffff]));
        assert_eq!(Ok(Op::Stop), step(&[0]));
        for op in [Op::Fill, Op::Snap, Op::Copy] {
            assert_eq!(
                Err(ProtocolError::LinkFailed),
                step(&[op as u32, 1])
            );
            assert_eq!(Ok(op), step(&[op as u32, 1, 2]));
        }
        assert_eq!(
            Err(ProtocolError::LinkFailed),
            step(&[Op::Release as u32])
        );
        assert_eq!(Ok(Op::Release), step(&[Op::Release as u32, 1]));
        // pages: id, first, count, then that many ids
        let pages = Op::Pages as u32;
        assert_eq!(Err(ProtocolError::LinkFailed), step(&[pages, 1, 0]));
        assert_eq!(Ok(Op::Pages), step(&[pages, 1, 0, 0]));
        assert_eq!(Ok(Op::Pages), step(&[pages, 1, 0, 2, 7, 8]));
        assert_eq!(
            Err(ProtocolError::LinkFailed),
            step(&[pages, 1, 0, 3, 7, 8])
        );
        assert_eq!(
            Err(ProtocolError::LinkFailed),
            step(&[pages, 1, 0, 0xffff_ffff, 7])
        );
    }

    /// Mirrors `protocol.zig:291` test "security: rank 0's page and slot
    /// indices are refused past this rank's own pool, table and slots".
    #[test]
    fn page_and_slot_indices_refuse_past_local_limits() {
        assert!(pages_fit(4, &[98, 99], 4, 6, 100));
        assert!(pages_fit(0, &[], 0, 0, 100));
        assert!(pages_fit(3, &[0], 4, 6, 100));
        assert!(!pages_fit(5, &[0], 4, 6, 100)); // a gap after the held pages
        assert!(!pages_fit(4, &[1, 2, 3], 4, 6, 100)); // past the stream's room
        assert!(!pages_fit(0xffff_ffff, &[1], 4, 6, 100));
        assert!(!pages_fit(0, &[1, 100], 4, 6, 100)); // a page past the pool
        assert!(!pages_fit(0, &[0xffff_ffff], 4, 6, 100));
        assert!(page_fits(99, 100));
        assert!(!page_fits(100, 100));
        assert!(!page_fits(0xffff_ffff, 100));
        assert!(slot_fits(3, 3));
        assert!(slot_fits(0, 0));
        assert!(!slot_fits(4, 3));
        assert!(!slot_fits(0xffff_ffff, 3));
    }

    /// A family recording every dispatched step for a follower framing test.
    #[derive(Default)]
    struct FakeFamily {
        closed: Vec<u32>,
        filled: Vec<(u32, usize, usize)>,
        pages: Vec<(u32, usize, Vec<u32>)>,
        snaps: Vec<(u32, u32)>,
        copies: Vec<(u32, u32)>,
    }

    impl FollowerFamily for FakeFamily {
        type Lane = u32;
        fn close(&mut self, lane: Self::Lane) {
            self.closed.push(lane);
        }
        fn fill(
            &mut self,
            lane: &mut u32,
            _prompt: &[u32],
            from: usize,
            to: usize,
        ) -> Result<(), ProtocolError> {
            self.filled.push((*lane, from, to));
            Ok(())
        }
        fn prefill(
            &mut self,
            state: &mut FollowState<u32>,
            m: &[u32],
        ) -> Result<(), ProtocolError> {
            // prefill: id, resumed, slot, page count, pages..., prompt len, prompt...
            if m.len() < 6 {
                return Err(ProtocolError::Family("ShortMessage".into()));
            }
            let id = m[1];
            let at = m[2] as usize;
            if let Some(old) = state.lanes.remove(&id) {
                self.close(old);
            }
            state.put_lane(id, id, &m[6..], at);
            Ok(())
        }
        fn verify(
            &mut self,
            _state: &mut FollowState<u32>,
            _m: &[u32],
        ) -> Result<(), ProtocolError> {
            Ok(())
        }
        fn keep(
            &mut self,
            _state: &mut FollowState<u32>,
            _m: &[u32],
        ) -> Result<(), ProtocolError> {
            Ok(())
        }
        fn pages(
            &mut self,
            lane: &mut u32,
            first: usize,
            ids: &[u32],
        ) -> Result<(), ProtocolError> {
            if !pages_fit(first, ids, 4, 6, 100) {
                return Err(ProtocolError::Family("ShortMessage".into()));
            }
            self.pages.push((*lane, first, ids.to_vec()));
            Ok(())
        }
        fn snap(&mut self, lane: &mut u32, slot: u32) -> Result<(), ProtocolError> {
            if !slot_fits(slot, 3) {
                return Err(ProtocolError::Family("ShortMessage".into()));
            }
            self.snaps.push((*lane, slot));
            Ok(())
        }
        fn copy(&mut self, from: u32, to: u32) -> Result<(), ProtocolError> {
            self.copies.push((from, to));
            Ok(())
        }
    }

    struct ListLink {
        msgs: RefCell<std::collections::VecDeque<Vec<u32>>>,
    }

    impl Link for ListLink {
        fn send(&self, _words: &[u32]) -> Result<(), LinkError> {
            Ok(())
        }
        fn recv(&self, out: &mut Vec<u32>) -> Result<(), LinkError> {
            let next = self.msgs.borrow_mut().pop_front().ok_or(LinkError::LinkFailed)?;
            *out = next;
            Ok(())
        }
        fn agree(&self, _mine: Step, _how: How) -> Result<Verdict, LinkError> {
            Err(LinkError::LinkFailed)
        }
    }

    /// Port-added: the follower framing dispatches prefill/fill/pages/snap/
    /// copy/release in order and stops on stop, closing lanes on drop.
    #[test]
    fn follower_dispatches_steps_and_closes_lanes() {
        let prefill = [
            Op::Prefill as u32,
            7,
            1,
            NO_SNAPSHOT,
            0,
            3,
            100,
            200,
            300,
        ];
        let link = ListLink {
            msgs: RefCell::new(
                vec![
                    prefill.to_vec(),
                    vec![Op::Fill as u32, 7, 3],
                    vec![Op::Pages as u32, 7, 1, 2, 7, 8],
                    vec![Op::Snap as u32, 7, 3],
                    vec![Op::Copy as u32, 5, 6],
                    vec![Op::Release as u32, 7],
                    vec![Op::Stop as u32],
                ]
                .into(),
            ),
        };
        let mut follower = Follower::new(FakeFamily::default());
        follower.follow(&link).unwrap();
        assert_eq!(vec![7u32], follower.f.closed);
        assert_eq!(vec![(7, 1, 3)], follower.f.filled);
        assert_eq!(vec![(7, 1, vec![7, 8])], follower.f.pages);
        assert_eq!(vec![(7, 3)], follower.f.snaps);
        assert_eq!(vec![(5, 6)], follower.f.copies);
        assert!(follower.state.lanes.is_empty());
        assert!(follower.state.fills.is_empty());
        // two lanes dropped at teardown both close
        follower.begin(3, 3, &[1], 0).unwrap();
        follower.begin(4, 4, &[2], 0).unwrap();
        follower.deinit();
        assert_eq!(3, follower.f.closed.len());
        assert!(follower.f.closed.contains(&3) && follower.f.closed.contains(&4));
        assert!(follower.state.lanes.is_empty());
    }
}
