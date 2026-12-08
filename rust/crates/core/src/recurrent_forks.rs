//! Recurrent state blocks forked from the prompt; each update sees one
//! lane's bytes and rolls back on error.
//!
//! Port of `zig/src/core/recurrent_forks.zig` (210 lines). The lanes'
//! buffers are 64-byte aligned; the statuses, steps and in-flight bits
//! ride atomics so an update's callback can hold a shared `&Forks` and
//! cancel or reenter its own lane, exactly as upstream's context
//! closures do (the in-flight bit is the reentrancy guard, and one
//! lane's bytes are only ever `&mut` through its own in-flight update).

/// Copy one state into N disjoint blocks: zeroed tails, no per-token
/// prompt copy (upstream recurrent_forks.zig:5 copyInto).
pub fn copy_into(prompt: &[u8], destination: &mut [u8], lanes: usize, stride: usize) -> Result<(), ForkError> {
    if lanes == 0
        || lanes > 16
        || prompt.is_empty()
        || stride < prompt.len()
        || destination.len() != lanes.saturating_mul(stride)
    {
        return Err(ForkError::InvalidForkShape);
    }
    // the overlap test upstream takes from the raw addresses; the
    // borrow checker keeps the port's slices apart already, the check
    // stays for parity
    let (aa, bb) = (prompt.as_ptr() as usize, destination.as_ptr() as usize);
    let overlaps = if aa <= bb {
        bb - aa < prompt.len()
    } else {
        aa - bb < destination.len()
    };
    if overlaps {
        return Err(ForkError::AliasedForkStorage);
    }
    destination.fill(0);
    for i in 0..lanes {
        destination[i * stride..i * stride + prompt.len()].copy_from_slice(prompt);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LaneStatus {
    Active = 0,
    Finished = 1,
    Canceled = 2,
}

impl LaneStatus {
    fn from_u8(v: u8) -> LaneStatus {
        match v {
            1 => LaneStatus::Finished,
            2 => LaneStatus::Canceled,
            _ => LaneStatus::Active,
        }
    }
}

/// The walks' failures (upstream's error set: InvalidForkShape,
/// AliasedForkStorage, InvalidLane, InvalidStateType, LaneFinished,
/// LaneCanceled, LaneInFlight, StepCountExhausted; the apply callback's
/// own error rides `Caller`). The default parameter keeps the
/// non-`advance` walks' signatures plain (`ForkError` = `ForkError<Infallible>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForkError<E = std::convert::Infallible> {
    InvalidForkShape,
    AliasedForkStorage,
    InvalidLane,
    InvalidStateType,
    LaneFinished,
    LaneCanceled,
    LaneInFlight,
    StepCountExhausted,
    Caller(E),
}

/// 64-byte aligned storage (upstream's align(64) allocations).
struct Aligned {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

impl Aligned {
    fn zeroed(len: usize) -> Aligned {
        use std::alloc::{alloc_zeroed, handle_alloc_error, Layout};
        let layout = Layout::from_size_align(len.max(1), 64).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            handle_alloc_error(layout);
        }
        Aligned {
            ptr: std::ptr::NonNull::new(raw).unwrap(),
            len,
        }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// The bytes as mutable; the caller upholds the per-lane in-flight
    /// discipline (one `&mut` per lane at a time).
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        use std::alloc::{dealloc, Layout};
        unsafe {
            dealloc(
                self.ptr.as_ptr(),
                Layout::from_size_align(self.len.max(1), 64).unwrap(),
            )
        }
    }
}

/// N lanes forked from the prompt's bytes, each a 64-byte-strided block
/// with its own status and step count (upstream recurrent_forks.zig:15
/// Forks).
pub struct Forks {
    bytes: Aligned,
    snapshots: Aligned,
    statuses: [std::sync::atomic::AtomicU8; 16],
    in_flight: std::sync::atomic::AtomicU16,
    lanes: usize,
    state_bytes: usize,
    stride: usize,
    steps: [std::sync::atomic::AtomicU64; 16],
}

impl Forks {
    /// Lanes of `prompt.len` bytes rounded up to the 64-byte stride
    /// (upstream recurrent_forks.zig:26 init).
    pub fn init(prompt: &[u8], lanes: usize) -> Result<Forks, ForkError> {
        if lanes == 0 || lanes > 16 || prompt.is_empty() {
            return Err(ForkError::InvalidForkShape);
        }
        let stride = prompt.len().div_ceil(64) * 64;
        let total = lanes.checked_mul(stride).ok_or(ForkError::InvalidForkShape)?;
        let mut f = Forks {
            bytes: Aligned::zeroed(total),
            snapshots: Aligned::zeroed(total),
            statuses: std::array::from_fn(|_| std::sync::atomic::AtomicU8::new(0)),
            in_flight: std::sync::atomic::AtomicU16::new(0),
            lanes,
            state_bytes: prompt.len(),
            stride,
            steps: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
        };
        copy_into(prompt, f.bytes.as_mut_slice(), lanes, stride)?;
        Ok(f)
    }

    /// One lane's state bytes (upstream recurrent_forks.zig:36 lane).
    pub fn lane(&self, index: usize) -> Result<&[u8], ForkError> {
        if index >= self.lanes {
            return Err(ForkError::InvalidLane);
        }
        Ok(&self.bytes.as_slice()[index * self.stride..][..self.state_bytes])
    }

    pub fn lane_mut(&mut self, index: usize) -> Result<&mut [u8], ForkError> {
        if index >= self.lanes {
            return Err(ForkError::InvalidLane);
        }
        Ok(&mut self.bytes.as_mut_slice()[index * self.stride..][..self.state_bytes])
    }

    /// The lane's bytes as a `T` (upstream recurrent_forks.zig:40
    /// state — the same size/align gate around the pointer cast).
    ///
    /// SAFETY: the lane's slice is 64-byte aligned storage of exactly
    /// `state_bytes` bytes, and the caller's `T` matches both; the
    /// per-lane in-flight discipline keeps the aliasing away, as
    /// upstream's single-threaded walk does. The upstream contract
    /// returns a mutable `*T` from the `*Forks`; clippy's mut_from_ref
    /// is the same shape seen from safe Rust.
    #[allow(clippy::mut_from_ref)]
    pub fn state<T>(&self, index: usize) -> Result<&mut T, ForkError> {
        if std::mem::size_of::<T>() != self.state_bytes || std::mem::align_of::<T>() > 64 {
            return Err(ForkError::InvalidStateType);
        }
        self.lane(index)?;
        let at = self.bytes.as_slice()[index * self.stride..].as_ptr();
        Ok(unsafe { &mut *(at as *mut T) })
    }

    pub fn status(&self, index: usize) -> Result<LaneStatus, ForkError> {
        if index >= self.lanes {
            return Err(ForkError::InvalidLane);
        }
        Ok(LaneStatus::from_u8(
            self.statuses[index].load(std::sync::atomic::Ordering::Acquire),
        ))
    }

    pub fn finish(&self, index: usize) -> Result<(), ForkError> {
        if self.status(index)? == LaneStatus::Canceled {
            return Err(ForkError::LaneCanceled);
        }
        self.statuses[index].store(1, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    pub fn cancel(&self, index: usize) -> Result<(), ForkError> {
        if self.status(index)? == LaneStatus::Finished {
            return Err(ForkError::LaneFinished);
        }
        self.statuses[index].store(2, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    pub fn cancel_all(&self) {
        for s in self.statuses[..self.lanes].iter() {
            if LaneStatus::from_u8(s.load(std::sync::atomic::Ordering::Acquire))
                == LaneStatus::Active
            {
                s.store(2, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// A synchronous family update: the lane's bytes go through `apply`
    /// with `token`; a failed, errored or canceled run restores the
    /// bytes under the old step count (upstream recurrent_forks.zig:61
    /// advance — the callback may hold the shared `&Forks` itself, so
    /// cancel-during-callback and reentry roll back the same way).
    pub fn advance<E>(
        &self,
        index: usize,
        token: u32,
        apply: impl FnOnce(&mut [u8], u32) -> Result<(), E>,
    ) -> Result<(), ForkError<E>> {
        if index >= self.lanes {
            return Err(ForkError::InvalidLane);
        }
        match self.status(index) {
            Ok(LaneStatus::Finished) => return Err(ForkError::LaneFinished),
            Ok(LaneStatus::Canceled) => return Err(ForkError::LaneCanceled),
            Ok(LaneStatus::Active) => {}
            Err(ForkError::InvalidLane) => return Err(ForkError::InvalidLane),
            Err(_) => unreachable!("status carries no other error"),
        }
        let bit = 1u16 << index;
        if self.in_flight.load(std::sync::atomic::Ordering::Acquire) & bit != 0 {
            return Err(ForkError::LaneInFlight);
        }
        let old_steps = self.steps[index].load(std::sync::atomic::Ordering::Acquire);
        if old_steps == u64::MAX {
            return Err(ForkError::StepCountExhausted);
        }
        // the snapshot: the lane's bytes aside before the callback
        // (upstream's @memcpy into the lane's snapshot slice; the raw
        // copies ride the &self advance, sound under the per-lane
        // in-flight exclusion)
        let start = index * self.stride;
        let end = start + self.state_bytes;
        let bytes_at = self.bytes.ptr.as_ptr();
        let snapshots_at = self.snapshots.ptr.as_ptr();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes_at.add(start),
                snapshots_at,
                self.state_bytes,
            );
        }
        // the in-flight bit clears however the update leaves (upstream's
        // `defer f.in_flight &= ~bit`)
        struct Guard<'a>(&'a std::sync::atomic::AtomicU16, u16);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.fetch_and(!self.1, std::sync::atomic::Ordering::AcqRel);
            }
        }
        self.in_flight.fetch_or(bit, std::sync::atomic::Ordering::AcqRel);
        let _guard = Guard(&self.in_flight, bit);
        // the callback's bytes: mutable through the raw allocation,
        // sound under the per-lane in-flight exclusion
        let data: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(
                self.bytes.as_slice()[start..end].as_ptr() as *mut u8,
                self.state_bytes,
            )
        };
        let run = apply(data, token);
        // the lane's status after the callback: a finished or canceled
        // run rolls back too (upstream's second switch)
        let after = self.status(index).unwrap_or(LaneStatus::Active);
        let failed = run.is_err() || after != LaneStatus::Active;
        if failed {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    snapshots_at,
                    bytes_at.add(start),
                    self.state_bytes,
                );
            }
            self.steps[index].store(old_steps, std::sync::atomic::Ordering::Release);
        }
        run.map_err(ForkError::Caller)?;
        match after {
            LaneStatus::Finished => Err(ForkError::LaneFinished),
            LaneStatus::Canceled => Err(ForkError::LaneCanceled),
            LaneStatus::Active => {
                self.steps[index].store(old_steps + 1, std::sync::atomic::Ordering::Release);
                Ok(())
            }
        }
    }

    /// The step counts the tests read (upstream's public `steps` field).
    pub fn steps(&self) -> Vec<u64> {
        self.steps
            .iter()
            .map(|s| s.load(std::sync::atomic::Ordering::Acquire))
            .collect()
    }

    pub fn in_flight(&self) -> u16 {
        self.in_flight.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// The raw block bytes (the tests' byte-equality walks).
    pub fn raw(&self) -> &[u8] {
        self.bytes.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct State {
        conv: [f32; 3],
        ssm: [f32; 4],
    }

    fn step(s: &mut State, token: u32) {
        let x = token as f32;
        let h = s.conv[0] * 0.25 + s.conv[1] * -0.5 + s.conv[2] * 0.125 + x;
        s.conv = [s.conv[1], s.conv[2], x];
        for (i, v) in s.ssm.iter_mut().enumerate() {
            *v = (0.75f32).mul_add(*v, h * (i + 1) as f32);
        }
    }

    fn as_bytes<T>(v: &T) -> &[u8] {
        unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
    }

    fn update(bytes: &mut [u8], token: u32) -> Result<(), std::convert::Infallible> {
        let s = unsafe { &mut *(bytes.as_mut_ptr() as *mut State) };
        step(s, token);
        Ok(())
    }

    #[test]
    fn each_fork_is_byte_equal_to_one_sequence_recurrence_for_its_own_tokens() {
        let mut prompt = State {
            conv: [0.0; 3],
            ssm: [0.0; 4],
        };
        for token in [1u32, 2, 3, 4, 5] {
            step(&mut prompt, token);
        }
        let saved = prompt;
        for n in 1..17usize {
            let f = Forks::init(as_bytes(&prompt), n).unwrap();
            let mut ordinary = [prompt; 16];
            for round in 0..23usize {
                for lane in 0..n {
                    let token = (7 + round * 19 + lane * 31) as u32;
                    step(&mut ordinary[lane], token);
                    f.advance(lane, token, update).unwrap();
                    for (i, want) in ordinary.iter().enumerate().take(n) {
                        assert_eq!(f.lane(i).unwrap(), as_bytes(want));
                    }
                }
            }
            assert_eq!(as_bytes(&saved), as_bytes(&prompt));
            for i in 0..n {
                assert_eq!(f.steps()[i], 23);
            }
            assert!(matches!(f.lane(n), Err(ForkError::InvalidLane)));
        }
    }

    #[test]
    fn caller_owned_blocks_reject_aliasing_and_bad_shapes() {
        let prompt = [1u8, 2, 3, 4, 5];
        let mut out = [0u8; 24];
        copy_into(&prompt, &mut out, 3, 8).unwrap();
        for i in 0..3 {
            assert_eq!(&out[i * 8..][..5], &prompt);
            assert_eq!(&out[i * 8 + 5..][..3], &[0, 0, 0]);
        }
        // the aliasing refusal: overlapping ranges are only expressible
        // through raw pointers (safe borrows cannot alias; upstream's
        // test slices them from one allocation the same way)
        let base = out.as_mut_ptr();
        let aliased_prompt = unsafe { std::slice::from_raw_parts(base, 5) };
        let aliased_dest = unsafe { std::slice::from_raw_parts_mut(base, 24) };
        assert!(matches!(
            copy_into(aliased_prompt, aliased_dest, 3, 8),
            Err(ForkError::AliasedForkStorage)
        ));
        assert!(matches!(
            copy_into(&prompt, &mut out, 3, 4),
            Err(ForkError::InvalidForkShape)
        ));
    }

    fn dirty_failure(bytes: &mut [u8], _: u32) -> Result<(), &'static str> {
        bytes.fill(0xee);
        Err("UpdateFailed")
    }

    #[test]
    fn failed_updates_restore_bytes_and_allow_the_next_valid_token_without_changing_other_lanes() {
        let prompt = State {
            conv: [1.0, 2.0, 3.0],
            ssm: [4.0, 5.0, 6.0, 7.0],
        };
        let f = Forks::init(as_bytes(&prompt), 16).unwrap();
        let original = f.raw().to_vec();
        // the caller's error rides back out, the bytes restore
        assert!(matches!(
            f.advance(7, 99, dirty_failure),
            Err(ForkError::Caller("UpdateFailed"))
        ));
        assert_eq!(f.raw(), &original[..]);
        assert_eq!(f.steps()[7], 0);
        assert_eq!(f.in_flight(), 0);
        let mut expected = prompt;
        step(&mut expected, 23);
        f.advance(7, 23, update).unwrap();
        assert_eq!(f.lane(7).unwrap(), as_bytes(&expected));
        assert_eq!(f.steps()[7], 1);
        let stride = f.stride();
        assert_eq!(&f.raw()[..stride * 7], &original[..stride * 7]);
        assert_eq!(&f.raw()[stride * 8..], &original[stride * 8..]);
    }

    #[test]
    fn finished_and_canceled_lanes_stay_unchanged_while_other_lanes_advance() {
        let prompt = State {
            conv: [0.0; 3],
            ssm: [0.0; 4],
        };
        let f = Forks::init(as_bytes(&prompt), 3).unwrap();
        f.advance(0, 11, update).unwrap();
        let stopped = unsafe { *(f.lane(0).unwrap().as_ptr() as *const State) };
        f.finish(0).unwrap();
        f.finish(0).unwrap(); // finishing twice is fine
        assert!(matches!(
            f.advance(0, 12, update),
            Err(ForkError::LaneFinished)
        ));
        f.cancel(1).unwrap();
        assert!(matches!(
            f.advance(1, 13, update),
            Err(ForkError::LaneCanceled)
        ));
        for t in [14u32, 15, 16] {
            f.advance(2, t, update).unwrap();
        }
        assert_eq!(f.lane(0).unwrap(), as_bytes(&stopped));
        assert_eq!(f.lane(1).unwrap(), as_bytes(&prompt));
        assert_eq!(&f.steps()[..3], &[1, 0, 3]);
        f.cancel_all();
        assert_eq!(f.status(0).unwrap(), LaneStatus::Finished);
        assert!(matches!(
            f.advance(2, 17, update),
            Err(ForkError::LaneCanceled)
        ));
        assert!(matches!(f.finish(3), Err(ForkError::InvalidLane)));
        assert!(matches!(f.cancel(3), Err(ForkError::InvalidLane)));
    }

    #[test]
    fn cancel_during_a_dirty_callback_and_reentry_both_roll_back_without_counting_a_token() {
        let prompt = [1u8, 2, 3, 4];
        // Rc: the Forks holds interior mutability that is not Sync, and the
        // walk is one thread's (the Arc was never shared across threads)
        let f = std::rc::Rc::new(Forks::init(&prompt, 2).unwrap());
        // the callback cancels its own lane mid-run, after dirtying it
        let g = std::rc::Rc::clone(&f);
        let dirty_cancel = move |bytes: &mut [u8], _: u32| -> Result<(), std::convert::Infallible> {
            bytes.fill(0xdd);
            let _ = g.cancel(0);
            Ok(())
        };
        assert!(matches!(
            f.advance(0, 1, dirty_cancel),
            Err(ForkError::LaneCanceled)
        ));
        assert_eq!(f.lane(0).unwrap(), &prompt);
        assert_eq!(f.steps()[0], 0);
        // reentry: the callback advances its own lane again, which the
        // in-flight bit refuses
        let g = std::rc::Rc::clone(&f);
        let reenter = move |bytes: &mut [u8], token: u32| -> Result<(), &'static str> {
            bytes.fill(0xdd);
            let inner = g.advance(1, token, |b, _| -> Result<(), std::convert::Infallible> {
                b.fill(0xcc);
                Ok(())
            });
            assert!(matches!(inner, Err(ForkError::LaneInFlight)));
            Err("reentered")
        };
        assert!(matches!(
            f.advance(1, 2, reenter),
            Err(ForkError::Caller("reentered"))
        ));
        assert_eq!(f.lane(1).unwrap(), &prompt);
        assert_eq!(f.in_flight(), 0);
        // the step count's ceiling
        f.steps[1].store(u64::MAX, std::sync::atomic::Ordering::Release);
        assert!(matches!(
            f.advance(1, 3, dirty_failure),
            Err(ForkError::StepCountExhausted)
        ));
        assert_eq!(f.lane(1).unwrap(), &prompt);
    }
}
