//! Prompt states pack only the kept prefix and complete QSA blocks; all
//! copies stay on the owning inference queue.
//!
//! Port of `zig/src/families/qwen4/snapshot.zig` (148 lines): the snapshot
//! owner over [`State`], with the same packing order, identity/capacity/
//! phase checks, saved logits and backend copies. The unused Zig
//! `retained_next` pointer is omitted (labelled adaptation); the backend is
//! the shared `Rc<RefCell<B>>` handle.

use std::cell::RefCell;
use std::rc::Rc;

use crate::arena::{Kind, Tensor};
use crate::config::Config;
use crate::state::{Backend, Error, Phase, State};

/// One kept prompt state's packed bytes and tokens (upstream
/// `snapshot.zig:8 Snapshot`).
pub struct Snapshot<'a, B: Backend> {
    pub backend: Rc<RefCell<B>>,
    pub c: &'a Config,
    pub key: [u8; 32],
    pub buffer: B::Buffer,
    pub tokens: Vec<u32>,
    pub at: usize,
    pub bytes: usize,
    pub payload_bytes: usize,
    pub charged: u64,
    pub ready: bool,
    pub last_valid: bool,
    released: bool,
}

impl<'a, B: Backend> Snapshot<'a, B> {
    /// The snapshot's device bytes: the kept state prefix plus its logits.
    ///
    /// Upstream: `snapshot.zig:24  pub fn deviceBytes`.
    ///
    /// # Errors
    /// The layout's saved-byte refusal or a size overflow.
    pub fn device_bytes(state: &State<'_, B>) -> Result<usize, Error<B::Error>> {
        let prefix = state
            .layout
            .saved_bytes(state.c, state.pos)
            .map_err(|_| Error::Qwen4StateCapacity)?;
        let logits = state.c.vocab.checked_mul(2).ok_or(Error::Overflow)?;
        prefix
            .checked_sub(state.layout.history_bytes)
            .and_then(|v| v.checked_add(logits))
            .ok_or(Error::Overflow)
    }

    /// The bytes a snapshot charges against its budget: device bytes, its
    /// owner and its copied tokens.
    ///
    /// Upstream: `snapshot.zig:28  pub fn charge`.
    ///
    /// # Errors
    /// [`device_bytes`](Self::device_bytes)' refusal or a size overflow.
    pub fn charge(state: &State<'_, B>) -> Result<u64, Error<B::Error>> {
        let device = Self::device_bytes(state)?;
        B::allocation_bytes(device)
            .checked_add(std::mem::size_of::<Self>() as u64)
            .and_then(|v| v.checked_add((state.pos as u64).checked_mul(4)?))
            .ok_or(Error::Overflow)
    }

    /// Open a snapshot of `state`'s ready prefix (queues no work).
    ///
    /// Upstream: `snapshot.zig:31  pub fn open`.
    ///
    /// # Errors
    /// Phase, budget, layout or the backend's allocation refusal.
    pub fn open(
        state: &State<'a, B>,
        key: [u8; 32],
        budget: u64,
    ) -> Result<Snapshot<'a, B>, Error<B::Error>> {
        if state.phase != Phase::Ready {
            return Err(Error::Qwen4SnapshotPhase);
        }
        let charged = Self::charge(state)?;
        if charged > budget {
            return Err(Error::Qwen4SnapshotBudget);
        }
        let tokens = state.history().to_vec();
        let n = Self::device_bytes(state)?;
        let payload_bytes = n - state.c.vocab * 2;
        let buffer = state
            .backend
            .borrow_mut()
            .allocate(n)
            .map_err(Error::Backend)?;
        Ok(Snapshot {
            backend: state.backend.clone(),
            c: state.c,
            key,
            buffer,
            tokens,
            at: state.pos,
            bytes: n,
            payload_bytes,
            charged,
            ready: false,
            last_valid: false,
            released: false,
        })
    }

    /// Drain and release the snapshot.
    ///
    /// Upstream: `snapshot.zig:45  pub fn close`.
    ///
    /// # Errors
    /// The backend's drain refusal (ownership retained).
    pub fn close(&mut self) -> Result<(), Error<B::Error>> {
        self.backend.borrow_mut().drain().map_err(Error::Backend)?;
        self.deinit_drained();
        Ok(())
    }

    /// Release after a successful drain.
    ///
    /// Upstream: `snapshot.zig:50  pub fn deinitDrained`.
    pub fn deinit_drained(&mut self) {
        if !self.released {
            self.released = true;
            self.backend.borrow_mut().release(self.buffer.clone());
            self.tokens.clear();
        }
    }

    fn valid(&self, state: &State<'_, B>, key: [u8; 32]) -> Result<(), Error<B::Error>> {
        if !Rc::ptr_eq(&self.backend, &state.backend)
            || !std::ptr::eq(self.c, state.c)
            || self.key != key
        {
            return Err(Error::Qwen4SnapshotIdentity);
        }
        if self.at > state.layout.capacity {
            return Err(Error::Qwen4SnapshotCapacity);
        }
        Ok(())
    }

    fn piece(
        &mut self,
        state: &State<'_, B>,
        offset: usize,
        n: usize,
        cursor: &mut usize,
        save: bool,
    ) -> Result<(), Error<B::Error>> {
        if n == 0 {
            return Ok(());
        }
        if *cursor > self.bytes || n > self.bytes - *cursor {
            return Err(Error::Qwen4SnapshotLayout);
        }
        let cursor_at = *cursor;
        let mut backend = self.backend.borrow_mut();
        let result = if save {
            backend.copy(&self.buffer, cursor_at, &state.buffer, offset, n)
        } else {
            backend.copy(&state.buffer, offset, &self.buffer, cursor_at, n)
        };
        result.map_err(Error::Backend)?;
        *cursor += n;
        Ok(())
    }

    fn move_pieces(&mut self, state: &State<'_, B>, save: bool) -> Result<(), Error<B::Error>> {
        let mut cursor: usize = 0;
        self.piece(
            state,
            state.layout.kv_bytes,
            state.layout.state_bytes,
            &mut cursor,
            save,
        )?;
        for layer in &state.layout.layers[..state.layout.count] {
            if layer.key.bytes == 0 {
                continue;
            }
            let kv = self
                .at
                .checked_mul(state.c.kv_heads)
                .and_then(|v| v.checked_mul(state.c.head_dim))
                .and_then(|v| v.checked_mul(2))
                .ok_or(Error::Overflow)?;
            self.piece(state, layer.key.offset, kv, &mut cursor, save)?;
            self.piece(state, layer.value.offset, kv, &mut cursor, save)?;
            let raw = self
                .at
                .checked_mul(state.c.index_dim)
                .and_then(|v| v.checked_mul(2))
                .ok_or(Error::Overflow)?;
            self.piece(state, layer.index.offset, raw, &mut cursor, save)?;
            let pooled = (self.at / state.c.index_ratio)
                .checked_mul(state.c.index_dim)
                .and_then(|v| v.checked_mul(2))
                .ok_or(Error::Overflow)?;
            self.piece(state, layer.pooled.offset, pooled, &mut cursor, save)?;
        }
        if cursor != self.payload_bytes {
            return Err(Error::Qwen4SnapshotLayout);
        }
        Ok(())
    }

    /// Pack a ready state's kept prefix.
    ///
    /// Upstream: `snapshot.zig:82  pub fn capture`.
    ///
    /// # Errors
    /// The identity/capacity/phase refusal or a backend copy refusal.
    pub fn capture(
        &mut self,
        state: &mut State<'_, B>,
        key: [u8; 32],
    ) -> Result<(), Error<B::Error>> {
        self.valid(state, key)?;
        if state.phase != Phase::Ready || state.pos != self.at || self.tokens != state.history() {
            return Err(Error::Qwen4SnapshotPhase);
        }
        self.ready = false;
        self.last_valid = false;
        self.move_pieces(state, true)?;
        self.ready = true;
        Ok(())
    }

    /// Pack the state and its final logits row.
    ///
    /// Upstream: `snapshot.zig:94  pub fn captureWithLogits`.
    ///
    /// # Errors
    /// [`Error::Qwen4SnapshotLogits`] for another shape/kind, or
    /// [`capture`](Self::capture)'s refusals.
    pub fn capture_with_logits(
        &mut self,
        state: &mut State<'_, B>,
        key: [u8; 32],
        last: &Tensor<B::Buffer>,
    ) -> Result<(), Error<B::Error>> {
        if last.kind != Kind::Bf16 || last.rows != 1 || last.width != self.c.vocab {
            return Err(Error::Qwen4SnapshotLogits);
        }
        self.capture(state, key)?;
        self.ready = false;
        let n = self.c.vocab.checked_mul(2).ok_or(Error::Overflow)?;
        self.backend
            .borrow_mut()
            .copy(
                &self.buffer,
                self.payload_bytes,
                &last.buffer,
                last.offset,
                n,
            )
            .map_err(Error::Backend)?;
        self.last_valid = true;
        self.ready = true;
        Ok(())
    }

    /// Whether `state` may restore this snapshot.
    ///
    /// Upstream: `snapshot.zig:104  pub fn admitRestore`.
    ///
    /// # Errors
    /// The identity, capacity or phase refusal.
    pub fn admit_restore(
        &self,
        state: &State<'_, B>,
        key: [u8; 32],
    ) -> Result<(), Error<B::Error>> {
        self.valid(state, key)?;
        if !self.ready || (state.phase != Phase::Ready && state.phase != Phase::Empty) {
            return Err(Error::Qwen4SnapshotPhase);
        }
        Ok(())
    }

    /// Restore the packed prefix into `state`.
    ///
    /// Upstream: `snapshot.zig:110  pub fn restore`.
    ///
    /// # Errors
    /// The admission, phase or backend copy refusal.
    pub fn restore(
        &mut self,
        state: &mut State<'_, B>,
        key: [u8; 32],
    ) -> Result<(), Error<B::Error>> {
        self.admit_restore(state, key)?;
        state.poison();
        self.move_pieces(state, false)?;
        state.tokens[..self.at].copy_from_slice(&self.tokens);
        state.pos = self.at;
        state.base_pos = self.at;
        state.rows = 0;
        state.base_valid = false;
        state.phase = Phase::Ready;
        Ok(())
    }

    /// Restore the state and its saved final logits row.
    ///
    /// Upstream: `snapshot.zig:123  pub fn restoreWithLogits`.
    ///
    /// # Errors
    /// The admission/logits refusal or [`restore`](Self::restore)'s.
    pub fn restore_with_logits(
        &mut self,
        state: &mut State<'_, B>,
        key: [u8; 32],
        last: &mut Tensor<B::Buffer>,
    ) -> Result<(), Error<B::Error>> {
        self.admit_restore(state, key)?;
        if !self.last_valid
            || last.kind != Kind::Bf16
            || last.rows != 1
            || last.width != self.c.vocab
        {
            return Err(Error::Qwen4SnapshotLogits);
        }
        self.restore(state, key)?;
        let n = self.c.vocab.checked_mul(2).ok_or(Error::Overflow)?;
        self.backend
            .borrow_mut()
            .copy(
                &last.buffer,
                last.offset,
                &self.buffer,
                self.payload_bytes,
                n,
            )
            .map_err(Error::Backend)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::Problem;
    use crate::state::test_support::{Recorder, open_recorder, read_view};
    use crate::state::tests::complete;

    fn tiny() -> Config {
        crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .expect("the fixture admits")
    }

    fn prefix(s: &State<'_, Recorder>) -> Vec<u8> {
        let v = s
            .current(crate::state_layout::Range {
                offset: 0,
                bytes: s.layout.state_bytes,
            })
            .unwrap();
        read_view(&s.backend, &v)
    }

    fn buffer_set(b: &Rc<RefCell<Recorder>>, buffer: usize, offset: usize, n: usize, value: u8) {
        b.borrow_mut().buffers[buffer].as_mut().unwrap()[offset..offset + n].fill(value);
    }

    fn buffer_bytes(b: &Rc<RefCell<Recorder>>, buffer: usize, offset: usize, n: usize) -> Vec<u8> {
        b.borrow().buffers[buffer].as_ref().unwrap()[offset..offset + n].to_vec()
    }

    /// Mirrors `snapshot_test.zig:12  test "Qwen4 prompt state: exact frame and KV prefix, complete pooled blocks, different destination capacity"`.
    #[test]
    fn prompt_state_exact_frame_kv_prefix_complete_blocks_different_capacity() {
        let c = tiny();
        let b = open_recorder();
        let mut s = State::open(b.clone(), &c, 32, 4, u64::MAX).unwrap();
        let mut dest = State::open(b.clone(), &c, 64, 4, u64::MAX).unwrap();
        s.reset().unwrap();
        s.begin(3).unwrap();
        complete(&mut s, &[1, 2, 3]).unwrap();
        s.keep(3).unwrap();
        let l = s.layout.layers[1];
        let d = dest.layout.layers[1];
        for (i, range) in [l.key, l.value, l.index, l.pooled].into_iter().enumerate() {
            buffer_set(&b, s.buffer, range.offset, range.bytes, 41 + i as u8);
        }
        let charge = Snapshot::charge(&s).unwrap();
        let mut snap = Snapshot::open(&s, [1u8; 32], charge).unwrap();
        snap.capture(&mut s, [1u8; 32]).unwrap();
        snap.restore(&mut dest, [1u8; 32]).unwrap();
        assert_eq!(prefix(&s), prefix(&dest));
        assert_eq!(s.history(), dest.history());
        let lengths = [
            3 * c.kv_heads * c.head_dim * 2,
            3 * c.kv_heads * c.head_dim * 2,
            3 * c.index_dim * 2,
            3 / c.index_ratio * c.index_dim * 2,
        ];
        for (i, (range, n)) in [d.key, d.value, d.index, d.pooled]
            .into_iter()
            .zip(lengths)
            .enumerate()
        {
            let bytes = buffer_bytes(&b, dest.buffer, range.offset, n);
            assert!(bytes.iter().all(|&byte| byte == 41 + i as u8));
            let rest = buffer_bytes(&b, dest.buffer, range.offset + n, 1);
            assert_eq!(rest, vec![0xcc]);
        }
        assert_eq!(snap.charged, charge);
        dest.begin(1).unwrap();
        complete(&mut dest, &[4]).unwrap();
        dest.keep(1).unwrap();
        assert_eq!(dest.pos, 4);
        snap.close().unwrap();
        dest.close().unwrap();
        s.close().unwrap();
    }

    /// Mirrors `snapshot_test.zig:50  test "Qwen4 prompt state: budget, identity and unpublished snapshots refuse without allocation or mutation"`.
    #[test]
    fn prompt_state_budget_identity_unpublished_refuse_without_allocation_or_mutation() {
        let c = tiny();
        let b = open_recorder();
        let mut s = State::open(b.clone(), &c, 32, 4, u64::MAX).unwrap();
        s.reset().unwrap();
        let allocations = b.borrow().allocs;
        assert_eq!(
            Snapshot::open(&s, [1u8; 32], 0).err(),
            Some(Error::Qwen4SnapshotBudget)
        );
        assert_eq!(b.borrow().allocs, allocations);
        let mut snap = Snapshot::open(&s, [1u8; 32], u64::MAX).unwrap();
        assert_eq!(
            snap.restore(&mut s, [1u8; 32]).err(),
            Some(Error::Qwen4SnapshotPhase)
        );
        snap.capture(&mut s, [1u8; 32]).unwrap();
        let copies = b.borrow().copies;
        assert_eq!(
            snap.restore(&mut s, [2u8; 32]).err(),
            Some(Error::Qwen4SnapshotIdentity)
        );
        assert_eq!(b.borrow().copies, copies);
        b.borrow_mut().fail_copy = true;
        assert_eq!(
            snap.capture(&mut s, [1u8; 32]).err(),
            Some(Error::Backend(
                crate::state::test_support::TestError::PlantedCopy
            ))
        );
        b.borrow_mut().fail_copy = false;
        assert_eq!(
            snap.restore(&mut s, [1u8; 32]).err(),
            Some(Error::Qwen4SnapshotPhase)
        );
        snap.capture(&mut s, [1u8; 32]).unwrap();
        b.borrow_mut().fail_drain = true;
        assert_eq!(
            snap.close().err(),
            Some(Error::Backend(
                crate::state::test_support::TestError::PlantedDrain
            ))
        );
        assert_eq!(b.borrow().live, 2);
        b.borrow_mut().fail_drain = false;
        snap.close().unwrap();
        assert_eq!(b.borrow().live, 1);
        s.close().unwrap();
    }

    /// Mirrors `snapshot_test.zig:83  test "Qwen4 prompt state: a full prompt includes its own last logits, with no target replay or stale result"`.
    #[test]
    fn prompt_state_full_prompt_includes_last_logits_no_replay_or_stale_result() {
        let c = tiny();
        let b = open_recorder();
        let mut s = State::open(b.clone(), &c, 32, 4, u64::MAX).unwrap();
        s.reset().unwrap();
        s.begin(2).unwrap();
        complete(&mut s, &[3, 5]).unwrap();
        s.keep(2).unwrap();
        let buffer = b.borrow_mut().allocate(c.vocab * 2).unwrap();
        let last = Tensor {
            buffer,
            offset: 0,
            rows: 1,
            width: c.vocab,
            kind: Kind::Bf16,
            allocation_bytes: c.vocab * 2,
        };
        buffer_set(&b, buffer, 0, c.vocab * 2, 0x3f);
        let charge = Snapshot::charge(&s).unwrap();
        let mut snap = Snapshot::open(&s, [4u8; 32], charge).unwrap();
        snap.capture(&mut s, [4u8; 32]).unwrap();
        let before = b.borrow().copies;
        let mut last = last;
        assert_eq!(
            snap.restore_with_logits(&mut s, [4u8; 32], &mut last).err(),
            Some(Error::Qwen4SnapshotLogits)
        );
        assert_eq!(b.borrow().copies, before);
        snap.capture_with_logits(&mut s, [4u8; 32], &last).unwrap();
        buffer_set(&b, buffer, 0, c.vocab * 2, 0);
        s.reset().unwrap();
        snap.restore_with_logits(&mut s, [4u8; 32], &mut last)
            .unwrap();
        assert_eq!(s.pos, 2);
        assert_eq!(s.history(), &[3, 5]);
        assert!(
            buffer_bytes(&b, buffer, 0, c.vocab * 2)
                .iter()
                .all(|&byte| byte == 0x3f)
        );
        snap.close().unwrap();
        s.close().unwrap();
    }
}
