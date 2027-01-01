//! Host-safe planning for the Qwen4 engine owner: ordered construction and
//! teardown stages, slot leasing/ownership/keep state, shared-forward
//! validation, and the final-row feature ring.
//!
//! Port of the host-planning half of `zig/src/families/qwen4/engine.zig`
//! (309 lines): `Stage`/`atLeast` (`:20`, `:134`-`:136`), `drop`
//! (`:138`-`:153`), `healthy`/`fail` (`:155`-`:160`), `lease`/`own`/`slotOf`
//! (`:167`-`:185`), `forwardRows` validation and row packing (`:191`-`:209`,
//! `:239`-`:246`), `featureRows` (`:255`-`:257`), `keepFeatures`' byte size
//! (`:259`-`:266`), `keepRows` ring pieces (`:267`-`:282`), `featureRow`
//! (`:284`-`:287`), `keep` (`:288`-`:297`) and `release` (`:299`-`:304`).
//!
//! Device/runtime work stays out: `open`'s file reads, checkpoint admission,
//! placement, backend allocation/drain, GPU begin/submit/discard, graph
//! forward, draw callbacks and device copies, and `close`'s drain. The
//! host planner mirrors which decisions happen before any device call and
//! which resources a teardown stage releases in upstream order.
//!
//! Labelled adaptations: upstream's device `State` fields are the host
//! `Phase`/position/count fields needed by lease, begin, keep and release;
//! the slot table owns the engine's sticky `failed` flag so `healthy` gates
//! match `Engine.healthy`/`fail`; `HeadRows::range` is reused for the head
//! window; batch count rules from `batch_state.zig:11` are checked inline
//! (empty batch, 1-16 tokens a stream, duplicate stream, 128 rows at most).

use std::num::NonZeroUsize;

use crate::arena::{ArenaError, HeadRows, Range};
use crate::state::Phase;

/// The shared forward's row ceiling (`batch_state.zig` max rows).
pub const MAX_BATCH_ROWS: usize = 128;

/// One stream window's token ceiling (`batch_state.zig`).
pub const MAX_WINDOW_TOKENS: usize = 16;

/// The engine's named host refusals, spelled as upstream's error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Qwen4EngineFailed,
    Qwen4ForeignStream,
    Qwen4NoStreamSlot,
    Qwen4StatePhase,
    Qwen4StateCapacity,
    TokenOutOfRange,
    Qwen4EmptyBatch,
    Qwen4BatchWindow,
    Qwen4DuplicateStream,
    Qwen4BatchRows,
    Qwen4HeadRows,
    Qwen4HeadTraceRequiresAll,
    Qwen4FeatureRows,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Qwen4EngineFailed => "Qwen4EngineFailed",
            Error::Qwen4ForeignStream => "Qwen4ForeignStream",
            Error::Qwen4NoStreamSlot => "Qwen4NoStreamSlot",
            Error::Qwen4StatePhase => "Qwen4StatePhase",
            Error::Qwen4StateCapacity => "Qwen4StateCapacity",
            Error::TokenOutOfRange => "TokenOutOfRange",
            Error::Qwen4EmptyBatch => "Qwen4EmptyBatch",
            Error::Qwen4BatchWindow => "Qwen4BatchWindow",
            Error::Qwen4DuplicateStream => "Qwen4DuplicateStream",
            Error::Qwen4BatchRows => "Qwen4BatchRows",
            Error::Qwen4HeadRows => "Qwen4HeadRows",
            Error::Qwen4HeadTraceRequiresAll => "Qwen4HeadTraceRequiresAll",
            Error::Qwen4FeatureRows => "Qwen4FeatureRows",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<ArenaError> for Error {
    fn from(e: ArenaError) -> Self {
        match e {
            ArenaError::Qwen4HeadRows => Error::Qwen4HeadRows,
            _ => Error::Overflow,
        }
    }
}

/// The construction stages of `Engine.open` (`engine.zig:20 Stage`), in the
/// order they complete. `at_least` compares that order (`:129`-`:131`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    #[default]
    Empty,
    Text,
    Config,
    Reader,
    Weights,
    Model,
    Gpu,
    Scratch,
    Slots,
}

impl Stage {
    /// Whether this stage has been reached (`engine.zig:134 atLeast`).
    #[must_use]
    pub fn at_least(self, stage: Stage) -> bool {
        self >= stage
    }
}

/// One resource released by `Engine.drop` (`engine.zig:138`-`:153`), in
/// upstream teardown order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resource {
    /// The slot table: each created slot's rows, last-logits buffer and state, then the table.
    Slots,
    Scratch,
    Gpu,
    Model,
    Weights,
    Reader,
    Config,
    /// The config text buffer.
    Text,
}

/// The resources `drop` releases from `stage` on, in teardown order.
/// `Slots` is released only at exactly `Stage::Slots` (it is the last stage).
#[must_use]
pub fn teardown(stage: Stage) -> Vec<Resource> {
    let mut out = Vec::new();
    if stage == Stage::Slots {
        out.push(Resource::Slots);
    }
    if stage.at_least(Stage::Scratch) {
        out.push(Resource::Scratch);
    }
    if stage.at_least(Stage::Gpu) {
        out.push(Resource::Gpu);
    }
    if stage.at_least(Stage::Model) {
        out.push(Resource::Model);
    }
    if stage.at_least(Stage::Weights) {
        out.push(Resource::Weights);
    }
    if stage.at_least(Stage::Reader) {
        out.push(Resource::Reader);
    }
    if stage.at_least(Stage::Config) {
        out.push(Resource::Config);
    }
    if stage.at_least(Stage::Text) {
        out.push(Resource::Text);
    }
    out
}

/// The final-row ring length (`engine.zig:255 featureRows`): a window of
/// history for a draft plus a forwarded window, and a drafter's longest
/// absorb pass over kept rows plus one window. Labelled: saturating arithmetic
/// instead of Zig's trapping multiply/add.
#[must_use]
pub fn feature_rows(window: usize, absorb_rows: usize) -> usize {
    window
        .saturating_mul(2)
        .max(absorb_rows.saturating_add(window))
}

/// One slot's ring allocation bytes (`engine.zig:261`): `featureRows *
/// wide * 2`, checked.
pub fn feature_ring_bytes(rows: usize, wide: usize) -> Result<usize, Error> {
    wide.checked_mul(2)
        .and_then(|row_bytes| rows.checked_mul(row_bytes))
        .ok_or(Error::Overflow)
}

/// How `keepRows` splits one forward's `n` rows for a slot at `base` across
/// the ring (`engine.zig:267`-`:282`): at most two contiguous pieces, the
/// first from the ring position `base % ring`, the second (when `second_rows`
/// is nonzero) from ring row 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingCopy {
    pub first_row: usize,
    pub first_rows: usize,
    pub second_rows: usize,
}

/// The ring copy plan for `n` rows at stream position `base`.
#[must_use]
pub fn ring_copy(base: usize, n: usize, ring: NonZeroUsize) -> RingCopy {
    let ring = ring.get();
    let first_row = base % ring;
    let first_rows = n.min(ring - first_row);
    RingCopy {
        first_row,
        first_rows,
        second_rows: n - first_rows,
    }
}

/// One stream's host-visible state frame (`state.zig`'s phase and counters).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotState {
    pub phase: Phase,
    pub pos: usize,
    pub base_pos: usize,
    pub rows: usize,
}

impl Default for SlotState {
    fn default() -> Self {
        SlotState {
            phase: Phase::Empty,
            pos: 0,
            base_pos: 0,
            rows: 0,
        }
    }
}

/// One engine stream slot's planning state (`engine.zig:17 Slot`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotPlan {
    pub leased: bool,
    pub has_logits: bool,
    pub rows_end: usize,
    pub state: SlotState,
}

/// The engine's slots and sticky failure (`engine.zig:19`, `:40 failed`,
/// `:19`-`:28` options needed by planning).
#[derive(Clone, Debug)]
pub struct Slots {
    slots: Vec<SlotPlan>,
    window: usize,
    capacity: usize,
    absorb_rows: usize,
    features: bool,
    failed: bool,
}

impl Slots {
    /// `streams` fresh slots with the engine's window and context capacity.
    #[must_use]
    pub fn new(streams: usize, window: usize, capacity: usize) -> Self {
        Slots {
            slots: vec![SlotPlan::default(); streams],
            window,
            capacity,
            absorb_rows: 0,
            features: false,
            failed: false,
        }
    }

    /// `Engine.healthy` (`engine.zig:155`): cleared failure flag only.
    #[must_use]
    pub fn healthy(&self) -> bool {
        !self.failed
    }

    /// `Engine.fail` (`engine.zig:158`): sticky until the engine is dropped.
    pub fn fail(&mut self) {
        self.failed = true;
    }

    /// The slot by index, for assertions.
    #[must_use]
    pub fn slot(&self, index: usize) -> Option<&SlotPlan> {
        self.slots.get(index)
    }

    /// The slot count (`e.slots.len`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether there are no slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn own(&self, index: usize) -> Result<usize, Error> {
        match self.slots.get(index) {
            Some(slot) if slot.leased => Ok(index),
            _ => Err(Error::Qwen4ForeignStream),
        }
    }

    /// Lease a free slot (`engine.zig:167 lease`): unhealthy refuses first;
    /// a free slot is marked leased, loses its logits and feature end, and
    /// resets to position 0 in the ready phase.
    pub fn lease(&mut self) -> Result<usize, Error> {
        if !self.healthy() {
            return Err(Error::Qwen4EngineFailed);
        }
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if !slot.leased {
                slot.leased = true;
                slot.has_logits = false;
                slot.rows_end = 0;
                slot.state = SlotState {
                    phase: Phase::Ready,
                    pos: 0,
                    base_pos: 0,
                    rows: 0,
                };
                return Ok(index);
            }
        }
        Err(Error::Qwen4NoStreamSlot)
    }

    /// Begin a round of `rows` on a leased slot (`state.zig:120 begin`):
    /// only a ready slot inside the window and context capacity.
    pub fn begin(&mut self, index: usize, rows: usize) -> Result<(), Error> {
        self.own(index)?;
        let slot = &mut self.slots[index];
        if slot.state.phase != Phase::Ready {
            return Err(Error::Qwen4StatePhase);
        }
        if rows == 0 || rows > self.window || rows > self.capacity.saturating_sub(slot.state.pos) {
            return Err(Error::Qwen4StateCapacity);
        }
        slot.state.base_pos = slot.state.pos;
        slot.state.rows = rows;
        slot.state.phase = Phase::Working;
        Ok(())
    }

    /// Commit the round's tokens (`state.zig:135 advanced`): the working
    /// round's exact row count, capacity and vocabulary are checked before
    /// the position advances and the phase becomes verified.
    pub fn advanced(&mut self, index: usize, tokens: &[u32], vocab: usize) -> Result<(), Error> {
        self.own(index)?;
        let slot = &mut self.slots[index];
        if slot.state.phase != Phase::Working
            || tokens.len() != slot.state.rows
            || tokens.len() > self.capacity.saturating_sub(slot.state.base_pos)
        {
            return Err(Error::Qwen4StatePhase);
        }
        if tokens.iter().any(|&token| token as usize >= vocab) {
            return Err(Error::TokenOutOfRange);
        }
        slot.state.pos = slot.state.base_pos + tokens.len();
        slot.state.phase = Phase::Verified;
        Ok(())
    }

    /// Keep `count` verified rows (`engine.zig:288 keep`): an unhealthy engine
    /// or a slot whose state cannot keep (not verified, or more rows than the
    /// round) fails the engine. A partial keep drops the slot's logits; a
    /// full keep retains them.
    pub fn keep(&mut self, index: usize, count: usize) -> Result<bool, Error> {
        if !self.healthy() {
            return Err(Error::Qwen4EngineFailed);
        }
        self.own(index)?;
        let slot = &mut self.slots[index];
        if slot.state.phase != Phase::Verified || count > slot.state.rows {
            self.failed = true;
            return Err(Error::Qwen4StatePhase);
        }
        let all = count == slot.state.rows;
        slot.state.pos = slot.state.base_pos + count;
        slot.state.rows = 0;
        slot.state.phase = Phase::Ready;
        if !all {
            slot.has_logits = false;
        }
        Ok(all)
    }

    /// Release a leased slot (`engine.zig:299 release`): a slot that still
    /// holds verified rows keeps zero of them first; the slot is then free
    /// and its logits are dropped.
    pub fn release(&mut self, index: usize) -> Result<(), Error> {
        self.own(index)?;
        if self.slots[index].state.rows != 0 {
            self.keep(index, 0)?;
        }
        let slot = &mut self.slots[index];
        slot.leased = false;
        slot.has_logits = false;
        Ok(())
    }

    /// Mark the slot's logits valid after a completed forward (`engine.zig:244`).
    pub fn mark_logits(&mut self, index: usize) -> Result<(), Error> {
        let index = self.own(index)?;
        self.slots[index].has_logits = true;
        Ok(())
    }

    /// `engine.zig:255 featureRows` for this engine's window and drafter
    /// absorb setting.
    #[must_use]
    pub fn feature_rows(&self) -> usize {
        feature_rows(self.window, self.absorb_rows)
    }

    /// `engine.zig:259 keepFeatures`: allocate the ring on every slot (the
    /// device allocation is the caller's) and set the absorb setting.
    pub fn keep_features(&mut self, absorb_rows: usize) -> Result<NonZeroUsize, Error> {
        self.absorb_rows = absorb_rows;
        self.features = true;
        let rows = self.feature_rows();
        NonZeroUsize::new(rows).ok_or(Error::Qwen4FeatureRows)
    }

    /// Record one forward's rows in a slot's ring (`engine.zig:267 keepRows`):
    /// returns the two-piece copy plan and sets `rows_end`.
    pub fn keep_rows(&mut self, index: usize, base: usize, n: usize) -> Result<RingCopy, Error> {
        let index = self.own(index)?;
        let ring = NonZeroUsize::new(self.feature_rows()).ok_or(Error::Qwen4FeatureRows)?;
        let plan = ring_copy(base, n, ring);
        self.slots[index].rows_end = base + n;
        Ok(plan)
    }

    /// The ring row of `pos` (`engine.zig:284 featureRow`): features must be
    /// kept and `pos` must lie in the last `featureRows()` forwarded rows.
    pub fn feature_row(&self, index: usize, pos: usize) -> Result<usize, Error> {
        let index = self.own(index)?;
        let slot = &self.slots[index];
        let ring = self.feature_rows();
        if !self.features || pos >= slot.rows_end || slot.rows_end - pos > ring {
            return Err(Error::Qwen4FeatureRows);
        }
        if ring == 0 {
            return Err(Error::Qwen4FeatureRows);
        }
        Ok(pos % ring)
    }
}

/// One stream's forward window (`batch_state.zig:5 Segment` host view).
pub struct ForwardItem<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
}

/// The validated shared round (`engine.zig:191 forwardRows`): its row count,
/// selected head rows, packed token stream, and where each stream's last row
/// lands in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardPlan {
    pub rows: usize,
    pub head: Range,
    pub tokens: Vec<u32>,
    pub last_rows: Vec<usize>,
}

impl ForwardPlan {
    /// Whether a row's logits are copied out under the selected head window
    /// (`engine.zig:234`, `:244`).
    #[must_use]
    pub fn row_has_logits(&self, row: usize) -> bool {
        row >= self.head.start && row - self.head.start < self.head.count
    }
}

/// Validate a shared round before any device work (`engine.zig:191`-`:209`,
/// `:203`): healthy engine, batch count rules, the engine row budget, the
/// selected head window, the trace needs-all-rows gate, slot ownership, each
/// slot's can-begin rule and the vocabulary bound. Returns the packed tokens
/// and last-row offsets.
pub fn check_forward(
    items: &[ForwardItem<'_>],
    slots: &Slots,
    plan_rows: usize,
    head: HeadRows,
    trace: bool,
    vocab: usize,
) -> Result<ForwardPlan, Error> {
    if !slots.healthy() {
        return Err(Error::Qwen4EngineFailed);
    }
    if items.is_empty() {
        return Err(Error::Qwen4EmptyBatch);
    }
    let mut count = 0usize;
    for (i, item) in items.iter().enumerate() {
        if item.tokens.is_empty() || item.tokens.len() > MAX_WINDOW_TOKENS {
            return Err(Error::Qwen4BatchWindow);
        }
        if items[..i].iter().any(|prior| prior.slot == item.slot) {
            return Err(Error::Qwen4DuplicateStream);
        }
        count += item.tokens.len();
        if count > MAX_BATCH_ROWS {
            return Err(Error::Qwen4BatchRows);
        }
    }
    if count > plan_rows {
        return Err(Error::Qwen4BatchRows);
    }
    let range = head.range(count)?;
    if trace && (range.start != 0 || range.count != count) {
        return Err(Error::Qwen4HeadTraceRequiresAll);
    }
    let mut tokens = Vec::with_capacity(count);
    let mut last_rows = Vec::with_capacity(items.len());
    for item in items {
        let index = slots.own(item.slot)?;
        let slot = &slots.slots[index];
        if slot.state.phase != Phase::Ready {
            return Err(Error::Qwen4StatePhase);
        }
        if slot.state.pos > slots.capacity
            || item.tokens.len() > slots.window
            || item.tokens.len() > slots.capacity - slot.state.pos
        {
            return Err(Error::Qwen4StateCapacity);
        }
        if item.tokens.iter().any(|&token| token as usize >= vocab) {
            return Err(Error::TokenOutOfRange);
        }
        last_rows.push(tokens.len() + item.tokens.len() - 1);
        tokens.extend_from_slice(item.tokens);
    }
    Ok(ForwardPlan {
        rows: count,
        head: range,
        tokens,
        last_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(rows: usize) -> NonZeroUsize {
        NonZeroUsize::new(rows).expect("nonzero ring")
    }

    #[test]
    fn stages_order_and_teardown_release_only_reached_resources() {
        // port-added: pins engine.zig:20 Stage, :134 atLeast and :138-153 drop's order.
        assert!(Stage::Slots.at_least(Stage::Text));
        assert!(Stage::Scratch.at_least(Stage::Gpu));
        assert!(!Stage::Gpu.at_least(Stage::Scratch));
        assert!(Stage::Empty.at_least(Stage::Empty));
        assert!(teardown(Stage::Empty).is_empty());
        assert_eq!(teardown(Stage::Text), vec![Resource::Text]);
        assert_eq!(
            teardown(Stage::Config),
            vec![Resource::Config, Resource::Text]
        );
        assert_eq!(
            teardown(Stage::Reader),
            vec![Resource::Reader, Resource::Config, Resource::Text]
        );
        assert_eq!(
            teardown(Stage::Model),
            vec![
                Resource::Model,
                Resource::Weights,
                Resource::Reader,
                Resource::Config,
                Resource::Text
            ]
        );
        assert_eq!(
            teardown(Stage::Gpu),
            vec![
                Resource::Gpu,
                Resource::Model,
                Resource::Weights,
                Resource::Reader,
                Resource::Config,
                Resource::Text
            ]
        );
        assert_eq!(
            teardown(Stage::Scratch),
            vec![
                Resource::Scratch,
                Resource::Gpu,
                Resource::Model,
                Resource::Weights,
                Resource::Reader,
                Resource::Config,
                Resource::Text
            ]
        );
        assert_eq!(
            teardown(Stage::Slots),
            vec![
                Resource::Slots,
                Resource::Scratch,
                Resource::Gpu,
                Resource::Model,
                Resource::Weights,
                Resource::Reader,
                Resource::Config,
                Resource::Text
            ]
        );
    }

    #[test]
    fn feature_ring_wraps_in_at_most_two_pieces() {
        // adapted: engine.zig:255 featureRows, :261 ring bytes, :267 keepRows,
        // :242 featureRow; lanes_adapter_test.zig:122 cancelled fill keep.
        assert_eq!(feature_rows(16, 0), 32);
        assert_eq!(feature_rows(16, 16), 32);
        assert_eq!(feature_rows(16, 40), 56);
        assert_eq!(feature_rows(4, 8), 12);
        assert_eq!(feature_rows(usize::MAX, 1), usize::MAX);
        assert_eq!(feature_ring_bytes(32, 64), Ok(32 * 128));
        assert_eq!(feature_ring_bytes(usize::MAX, 2), Err(Error::Overflow));
        assert_eq!(feature_ring_bytes(1, usize::MAX), Err(Error::Overflow));
        // no wrap: base 6, 2 rows into an 8-row ring -> rows 6, 7
        assert_eq!(
            ring_copy(6, 2, nz(8)),
            RingCopy {
                first_row: 6,
                first_rows: 2,
                second_rows: 0
            }
        );
        // wrap: base 7, 3 rows -> row 7 then rows 0, 1
        assert_eq!(
            ring_copy(7, 3, nz(8)),
            RingCopy {
                first_row: 7,
                first_rows: 1,
                second_rows: 2
            }
        );
        // exact end: base 8 lands on row 0 without wrap
        assert_eq!(
            ring_copy(8, 4, nz(8)),
            RingCopy {
                first_row: 0,
                first_rows: 4,
                second_rows: 0
            }
        );
        // full ring in one pass
        assert_eq!(
            ring_copy(5, 8, nz(8)),
            RingCopy {
                first_row: 5,
                first_rows: 3,
                second_rows: 5
            }
        );
    }

    #[test]
    fn slot_lifecycle_leases_keeps_and_releases_with_sticky_failure() {
        // adapted: engine_test.zig:185 whole-path owner (two leases, third
        // Qwen4NoStreamSlot, partial keep loses logits, full keep keeps them,
        // release frees the same slot reset to 0); engine.zig:167-185,288-304.
        let mut slots = Slots::new(2, 4, 32);
        assert_eq!(slots.lease(), Ok(0));
        assert_eq!(slots.lease(), Ok(1));
        assert_eq!(slots.lease(), Err(Error::Qwen4NoStreamSlot));
        assert_eq!(slots.own(0), Ok(0));
        assert_eq!(slots.own(2), Err(Error::Qwen4ForeignStream));
        // slot 0: begin two rows, keep one -> partial keep drops logits and advances by one
        assert_eq!(slots.begin(0, 2), Ok(()));
        assert_eq!(slots.advanced(0, &[3, 5], 100), Ok(()));
        assert_eq!(slots.keep(0, 1), Ok(false));
        let s0 = slots.slot(0).expect("slot 0");
        assert_eq!(s0.state.pos, 1);
        assert_eq!(s0.state.rows, 0);
        assert_eq!(s0.state.phase, Phase::Ready);
        assert!(!s0.has_logits);
        // slot 1: begin one row, keep all -> logits retained
        assert_eq!(slots.begin(1, 1), Ok(()));
        assert_eq!(slots.advanced(1, &[7], 100), Ok(()));
        slots.mark_logits(1).expect("leased slot");
        assert_eq!(slots.keep(1, 1), Ok(true));
        let s1 = slots.slot(1).expect("slot 1");
        assert_eq!(s1.state.pos, 1);
        assert!(s1.has_logits);
        // release frees slot 0 and resets it to 0; next lease returns it first
        assert_eq!(slots.release(0), Ok(()));
        assert!(!slots.slot(0).expect("slot 0").leased);
        assert_eq!(slots.lease(), Ok(0));
        let s0 = slots.slot(0).expect("slot 0");
        assert_eq!(s0.state.pos, 0);
        assert_eq!(s0.state.phase, Phase::Ready);
        assert!(!s0.has_logits);
        // releasing a slot still holding verified rows keeps zero first, then frees it
        assert_eq!(slots.begin(1, 2), Ok(()));
        assert_eq!(slots.advanced(1, &[1, 2], 100), Ok(()));
        assert_eq!(slots.release(1), Ok(()));
        assert_eq!(slots.slot(1).expect("slot 1").state.pos, 1);
        assert!(!slots.slot(1).expect("slot 1").leased);
        // a keep outside the verified phase fails the engine and keeps the flag
        assert_eq!(slots.keep(0, 0), Err(Error::Qwen4StatePhase));
        assert!(!slots.healthy());
        assert_eq!(slots.lease(), Err(Error::Qwen4EngineFailed));
        // begin checks: phase, zero rows, window and capacity
        let mut fresh = Slots::new(1, 4, 8);
        assert_eq!(fresh.lease(), Ok(0));
        assert_eq!(fresh.begin(0, 0), Err(Error::Qwen4StateCapacity));
        assert_eq!(fresh.begin(0, 5), Err(Error::Qwen4StateCapacity));
        assert_eq!(fresh.begin(0, 4), Ok(()));
        assert_eq!(fresh.begin(0, 1), Err(Error::Qwen4StatePhase));
        assert_eq!(
            fresh.advanced(0, &[1, 2, 3], 100),
            Err(Error::Qwen4StatePhase)
        );
        assert_eq!(
            fresh.advanced(0, &[1, 2, 3, 4], 3),
            Err(Error::TokenOutOfRange)
        );
        assert_eq!(fresh.advanced(0, &[1, 2, 3, 4], 100), Ok(()));
        assert_eq!(fresh.advanced(0, &[1], 100), Err(Error::Qwen4StatePhase));
        assert!(fresh.begin(0, 4).is_err());
    }

    #[test]
    fn feature_rows_require_kept_features_and_recent_positions() {
        // adapted: engine.zig:267 keepRows, :284 featureRow;
        // lanes_adapter.zig:39-61 feature taps; mtp_drafter.zig:52 absorb rows.
        let mut slots = Slots::new(1, 4, 32);
        assert_eq!(slots.lease(), Ok(0));
        // no features kept yet: not even the newest row is readable
        assert_eq!(slots.feature_row(0, 0), Err(Error::Qwen4FeatureRows));
        assert_eq!(slots.keep_features(0), Ok(nz(8)));
        // features on but nothing forwarded: rows_end 0
        assert_eq!(slots.feature_row(0, 0), Err(Error::Qwen4FeatureRows));
        // forward 6 rows from base 0: base 0..6, ring 8 -> rows 0..5
        let plan = slots.keep_rows(0, 0, 6).expect("kept rows");
        assert_eq!(
            plan,
            RingCopy {
                first_row: 0,
                first_rows: 6,
                second_rows: 0
            }
        );
        assert_eq!(slots.feature_row(0, 0), Ok(0));
        assert_eq!(slots.feature_row(0, 5), Ok(5));
        assert_eq!(slots.feature_row(0, 6), Err(Error::Qwen4FeatureRows));
        // forward 4 rows from base 6: rows 6, 7 then wrap to 0, 1
        let plan = slots.keep_rows(0, 6, 4).expect("kept rows");
        assert_eq!(
            plan,
            RingCopy {
                first_row: 6,
                first_rows: 2,
                second_rows: 2
            }
        );
        assert_eq!(slots.feature_row(0, 6), Ok(6));
        assert_eq!(slots.feature_row(0, 9), Ok(1));
        // positions older than the ring's last 8 rows are gone
        assert_eq!(slots.feature_row(0, 2), Ok(2));
        assert_eq!(slots.feature_row(0, 1), Err(Error::Qwen4FeatureRows));
        // a longer absorb ring: 40 absorb rows at window 16 -> 56 rows
        let mut long = Slots::new(2, 16, 32);
        assert_eq!(long.lease(), Ok(0));
        assert_eq!(long.keep_features(40), Ok(nz(56)));
        assert_eq!(long.feature_rows(), 56);
        assert_eq!(feature_ring_bytes(long.feature_rows(), 64), Ok(56 * 128));
    }

    #[test]
    fn forward_validation_packs_rows_and_selects_logits_before_device_work() {
        // adapted: engine_test.zig:185 (invalid token refused before any gpu
        // begin, engine stays healthy; two windows pack three rows; head rows
        // select copied logits), engine.zig:191-209,239-246.
        let mut slots = Slots::new(2, 4, 32);
        assert_eq!(slots.lease(), Ok(0));
        assert_eq!(slots.lease(), Ok(1));
        let left = [3u32, 5];
        let right = [7u32];
        let items = [
            ForwardItem {
                slot: 0,
                tokens: &left,
            },
            ForwardItem {
                slot: 1,
                tokens: &right,
            },
        ];
        let plan =
            check_forward(&items, &slots, 32, HeadRows::All, false, 100).expect("valid forward");
        assert_eq!(plan.rows, 3);
        assert_eq!(plan.head, Range { start: 0, count: 3 });
        assert_eq!(plan.tokens, vec![3, 5, 7]);
        assert_eq!(plan.last_rows, vec![1, 2]);
        assert!(plan.row_has_logits(1) && plan.row_has_logits(2));
        // a bad token refuses before any begin; state phases are untouched
        let bad = [999u32];
        let bad_items = [ForwardItem {
            slot: 0,
            tokens: &bad,
        }];
        assert_eq!(
            check_forward(&bad_items, &slots, 32, HeadRows::All, false, 100),
            Err(Error::TokenOutOfRange)
        );
        assert_eq!(slots.slot(0).expect("slot 0").state.phase, Phase::Ready);
        // head windows: Last keeps only the final row, Window a bounded span
        let last =
            check_forward(&items, &slots, 32, HeadRows::Last, false, 100).expect("last head");
        assert_eq!(last.head, Range { start: 2, count: 1 });
        assert!(!last.row_has_logits(1));
        assert!(last.row_has_logits(2));
        let window = HeadRows::Window(Range { start: 1, count: 2 });
        let mid = check_forward(&items, &slots, 32, window, false, 100).expect("window head");
        assert_eq!(mid.head, Range { start: 1, count: 2 });
        assert!(mid.row_has_logits(1));
        assert!(mid.row_has_logits(2));
        assert_eq!(
            check_forward(&items, &slots, 32, HeadRows::Last, true, 100),
            Err(Error::Qwen4HeadTraceRequiresAll)
        );
        assert!(check_forward(&items, &slots, 32, HeadRows::All, true, 100).is_ok());
        // out-of-range head window, empty batch, window size, duplicate stream,
        // row budgets, foreign and released slots, phase and capacity
        let empty: [ForwardItem<'_>; 0] = [];
        assert_eq!(
            check_forward(&empty, &slots, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4EmptyBatch)
        );
        let too_many = [1u32; 17];
        let wide = [ForwardItem {
            slot: 0,
            tokens: &too_many,
        }];
        assert_eq!(
            check_forward(&wide, &slots, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4BatchWindow)
        );
        let empty_tokens: [u32; 0] = [];
        let zero = [ForwardItem {
            slot: 0,
            tokens: &empty_tokens,
        }];
        assert_eq!(
            check_forward(&zero, &slots, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4BatchWindow)
        );
        let dup = [
            ForwardItem {
                slot: 0,
                tokens: &right,
            },
            ForwardItem {
                slot: 0,
                tokens: &right,
            },
        ];
        assert_eq!(
            check_forward(&dup, &slots, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4DuplicateStream)
        );
        assert_eq!(
            check_forward(&items, &slots, 2, HeadRows::All, false, 100),
            Err(Error::Qwen4BatchRows)
        );
        assert_eq!(
            check_forward(
                &items,
                &slots,
                32,
                HeadRows::Window(Range { start: 2, count: 2 }),
                false,
                100
            ),
            Err(Error::Qwen4HeadRows)
        );
        let foreign = [ForwardItem {
            slot: 2,
            tokens: &right,
        }];
        assert_eq!(
            check_forward(&foreign, &slots, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4ForeignStream)
        );
        assert_eq!(slots.release(1), Ok(()));
        assert_eq!(
            check_forward(&items, &slots, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4ForeignStream)
        );
        // a working slot cannot begin again; a full slot refuses more rows
        assert_eq!(slots.begin(0, 2), Ok(()));
        assert_eq!(
            check_forward(&items[..1], &slots, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4StatePhase)
        );
        let mut full = Slots::new(1, 4, 2);
        assert_eq!(full.lease(), Ok(0));
        assert_eq!(full.begin(0, 2), Ok(()));
        assert_eq!(full.advanced(0, &[1, 2], 100), Ok(()));
        assert_eq!(full.keep(0, 2), Ok(true));
        let one = [1u32];
        let more = [ForwardItem {
            slot: 0,
            tokens: &one,
        }];
        assert_eq!(
            check_forward(&more, &full, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4StateCapacity)
        );
        // a failed engine refuses even a well-formed round
        slots.fail();
        assert_eq!(
            check_forward(&items[..1], &slots, 32, HeadRows::All, false, 100),
            Err(Error::Qwen4EngineFailed)
        );
    }
}
