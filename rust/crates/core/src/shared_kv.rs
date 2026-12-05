//! One prompt prefix, then round-major lane blocks; addresses never
//! move, and holes are hidden by byte masks.
//!
//! Port of `zig/src/core/shared_kv.zig` (270 lines). The five buffers
//! ride `Vec`s filled once at init and never grown (the address
//! stability the callers rely on is the allocation's), the shape's
//! overflow checks become `checked_*`, and the aliasing refusals ride
//! the same raw-address overlap test (safe borrows cannot alias; the
//! callers that pass engine-side buffers can).

pub const MAX_LANES: usize = 16;

/// The cache's geometry (upstream shared_kv.zig:6 Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub lanes: usize,
    pub prompt_capacity: usize,
    pub round_capacity: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl Shape {
    pub fn validate(&self) -> Result<(), KvError> {
        if self.lanes == 0
            || self.lanes > MAX_LANES
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.round_capacity == 0
        {
            return Err(KvError::InvalidKvShape);
        }
        let lanes_rounds = self
            .lanes
            .checked_mul(self.round_capacity)
            .ok_or(KvError::InvalidKvShape)?;
        let n = self
            .prompt_capacity
            .checked_add(lanes_rounds)
            .ok_or(KvError::InvalidKvShape)?;
        if n > u32::MAX as usize {
            return Err(KvError::InvalidKvShape);
        }
        let rows = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or(KvError::InvalidKvShape)?;
        n.checked_mul(rows).ok_or(KvError::InvalidKvShape)?;
        Ok(())
    }

    pub fn capacity(&self) -> usize {
        self.prompt_capacity + self.lanes * self.round_capacity
    }

    pub fn row_elements(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn active_mask(&self) -> u16 {
        ((1u32 << self.lanes) - 1) as u16
    }
}

/// One reserved round: its generation, the slots' base, the lanes it
/// waits on and each lane's position (upstream shared_kv.zig:30 Round).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Round {
    pub generation: u64,
    pub base: usize,
    pub active: u16,
    pub positions: [u32; MAX_LANES],
}

/// A key set's extent: how many slots it names, and for a round's
/// current view its base and generation (upstream shared_kv.zig:35
/// View).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct View {
    pub keys: usize,
    pub current_base: Option<usize>,
    pub generation: Option<u64>,
}

/// The walks' failures (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvError {
    InvalidKvShape,
    PromptAlreadySealed,
    PromptCapacity,
    InvalidKvStorage,
    AliasedKvInput,
    InvalidLane,
    RoundInFlight,
    RoundCapacity,
    InvalidActiveLanes,
    GenerationExhausted,
    StaleRound,
    LaneAlreadyWritten,
    RoundNotReady,
    InvalidVisibility,
}

/// The shared cache: one prompt prefix, then one block per round of
/// `lanes` slots, K already rotated (upstream shared_kv.zig:38 Cache).
pub struct Cache {
    pub shape: Shape,
    /// bf16 [capacity, kv_heads, head_dim], already rotated keys
    k: Vec<u16>,
    v: Vec<u16>,
    tokens: Vec<u32>,
    positions: Vec<u32>,
    valid: Vec<u8>,
    prompt_len: usize,
    rounds: usize,
    counts: [u32; MAX_LANES],
    generation: u64,
    pending: Option<Round>,
    filled: u16,
}

impl Cache {
    /// Zeroed buffers of the shape's size, allocated once (upstream
    /// shared_kv.zig:46 init).
    pub fn init(shape: Shape) -> Result<Cache, KvError> {
        shape.validate()?;
        let count = shape.capacity();
        let elements = count * shape.row_elements();
        let mut c = Cache {
            shape,
            k: vec![0u16; elements],
            v: vec![0u16; elements],
            tokens: vec![0u32; count],
            positions: vec![0u32; count],
            valid: vec![0u8; count],
            prompt_len: 0,
            rounds: 0,
            counts: [0; MAX_LANES],
            generation: 0,
            pending: None,
            filled: 0,
        };
        // the address-stability contract upstream's callers rely on:
        // a one-shot allocation, never reallocated
        debug_assert_eq!(c.k.capacity(), elements);
        let _ = &mut c;
        Ok(c)
    }

    /// Prefill chunks append to one prefix. K already carries the
    /// model's RoPE; V is unchanged (upstream shared_kv.zig:70
    /// appendPrompt).
    pub fn append_prompt(
        &mut self,
        tokens: &[u32],
        k: &[u16],
        v: &[u16],
    ) -> Result<(), KvError> {
        if self.pending.is_some() || self.rounds != 0 {
            return Err(KvError::PromptAlreadySealed);
        }
        if tokens.len() > self.shape.prompt_capacity - self.prompt_len {
            return Err(KvError::PromptCapacity);
        }
        let elems = tokens.len() * self.shape.row_elements();
        if k.len() != elems || v.len() != elems {
            return Err(KvError::InvalidKvStorage);
        }
        self.disjoint(bytes_of(tokens))?;
        self.disjoint(bytes_of(k))?;
        self.disjoint(bytes_of(v))?;
        let start = self.prompt_len * self.shape.row_elements();
        self.k[start..start + elems].copy_from_slice(k);
        self.v[start..start + elems].copy_from_slice(v);
        self.tokens[self.prompt_len..self.prompt_len + tokens.len()].copy_from_slice(tokens);
        for i in self.prompt_len..self.prompt_len + tokens.len() {
            self.positions[i] = i as u32;
            self.valid[i] = 1;
        }
        self.prompt_len += tokens.len();
        Ok(())
    }

    /// The lane's next write position (upstream shared_kv.zig:90
    /// position).
    pub fn position(&self, lane: usize) -> Result<u32, KvError> {
        if lane >= self.shape.lanes {
            return Err(KvError::InvalidLane);
        }
        Ok((self.prompt_len + self.counts[lane] as usize) as u32)
    }

    /// The committed key count (upstream shared_kv.zig:94 committed).
    pub fn committed(&self) -> View {
        View {
            keys: self.prompt_len + self.rounds * self.shape.lanes,
            current_base: None,
            generation: None,
        }
    }

    /// Reserve exactly N slots; inactive lanes leave holes masked out
    /// of every query (upstream shared_kv.zig:98 begin).
    pub fn begin(&mut self, active: u16) -> Result<Round, KvError> {
        if self.pending.is_some() {
            return Err(KvError::RoundInFlight);
        }
        if self.rounds == self.shape.round_capacity {
            return Err(KvError::RoundCapacity);
        }
        if active == 0 || active & !self.shape.active_mask() != 0 {
            return Err(KvError::InvalidActiveLanes);
        }
        if self.generation == u64::MAX {
            return Err(KvError::GenerationExhausted);
        }
        let mut r = Round {
            generation: self.generation + 1,
            base: self.committed().keys,
            active,
            positions: [0; MAX_LANES],
        };
        for (i, p) in r.positions.iter_mut().enumerate().take(self.shape.lanes) {
            *p = self.position(i)?;
        }
        self.valid[r.base..r.base + self.shape.lanes].fill(0);
        self.generation = r.generation;
        self.pending = Some(r);
        self.filled = 0;
        Ok(r)
    }

    /// The round must be the pending one (upstream shared_kv.zig:115
    /// check — std.meta.eql is field equality).
    fn check(&self, r: Round) -> Result<(), KvError> {
        match self.pending {
            Some(p) if p == r => Ok(()),
            _ => Err(KvError::StaleRound),
        }
    }

    /// The slot a lane's row lands in (upstream shared_kv.zig:119
    /// slot).
    pub fn slot(&self, r: Round, lane: usize) -> Result<usize, KvError> {
        self.check(r)?;
        if lane >= self.shape.lanes || r.active & (1u16 << lane) == 0 {
            return Err(KvError::InvalidLane);
        }
        Ok(r.base + lane)
    }

    /// One lane's row into its slot (upstream shared_kv.zig:125 put).
    pub fn put(
        &mut self,
        r: Round,
        lane: usize,
        token: u32,
        k: &[u16],
        v: &[u16],
    ) -> Result<(), KvError> {
        let index = self.slot(r, lane)?;
        let bit = 1u16 << lane;
        if self.filled & bit != 0 {
            return Err(KvError::LaneAlreadyWritten);
        }
        if k.len() != self.shape.row_elements() || v.len() != k.len() {
            return Err(KvError::InvalidKvStorage);
        }
        self.disjoint(bytes_of(k))?;
        self.disjoint(bytes_of(v))?;
        let start = index * k.len();
        self.k[start..start + k.len()].copy_from_slice(k);
        self.v[start..start + v.len()].copy_from_slice(v);
        self.tokens[index] = token;
        self.positions[index] = r.positions[lane];
        self.valid[index] = 1;
        self.filled |= bit;
        Ok(())
    }

    /// The round's keys once every active lane wrote (upstream
    /// shared_kv.zig:139 current).
    pub fn current(&self, r: Round) -> Result<View, KvError> {
        self.check(r)?;
        if self.filled != r.active {
            return Err(KvError::RoundNotReady);
        }
        Ok(View {
            keys: r.base + self.shape.lanes,
            current_base: Some(r.base),
            generation: Some(r.generation),
        })
    }

    /// The round's slots count (upstream shared_kv.zig:146 commit).
    pub fn commit(&mut self, r: Round) -> Result<(), KvError> {
        self.current(r)?;
        for i in 0..self.shape.lanes {
            if r.active & (1u16 << i) != 0 {
                self.counts[i] += 1;
            }
        }
        self.rounds += 1;
        self.pending = None;
        self.filled = 0;
        Ok(())
    }

    /// The round's slots go back to holes (upstream shared_kv.zig:155
    /// abort).
    pub fn abort(&mut self, r: Round) -> Result<(), KvError> {
        self.check(r)?;
        self.valid[r.base..r.base + self.shape.lanes].fill(0);
        self.pending = None;
        self.filled = 0;
        Ok(())
    }

    /// The caller's bytes may not overlap the cache's own storage
    /// (upstream shared_kv.zig:162 disjoint — the raw-address overlap
    /// test over the five buffers).
    fn disjoint(&self, data: &[u8]) -> Result<(), KvError> {
        let own: [&[u8]; 5] = [
            bytes_of(&self.k),
            bytes_of(&self.v),
            bytes_of(&self.tokens),
            bytes_of(&self.positions),
            &self.valid,
        ];
        let bb = data.as_ptr() as usize;
        for o in own {
            let aa = o.as_ptr() as usize;
            let overlaps = if aa <= bb {
                bb - aa < o.len()
            } else {
                aa - bb < data.len()
            };
            if !data.is_empty() && overlaps {
                return Err(KvError::AliasedKvInput);
            }
        }
        Ok(())
    }

    /// Byte masks [query_row, view.keys], filled from ready slots; the
    /// caller can hide any key per row (upstream shared_kv.zig:175
    /// visibility — a current view must match the pending round's
    /// generation, base and fill, a committed view cannot name keys
    /// past the committed count).
    pub fn visibility(&self, view: View, rows: usize, out: &mut [u8]) -> Result<(), KvError> {
        self.disjoint(out)?;
        if rows == 0 || rows > MAX_LANES || out.len() != rows * view.keys {
            return Err(KvError::InvalidVisibility);
        }
        if let Some(base) = view.current_base {
            let p = self.pending.ok_or(KvError::StaleRound)?;
            if view.generation != Some(p.generation)
                || p.base != base
                || view.keys != base + self.shape.lanes
                || self.filled != p.active
            {
                return Err(KvError::StaleRound);
            }
        } else if view.keys > self.committed().keys {
            return Err(KvError::StaleRound);
        }
        for r in 0..rows {
            out[r * view.keys..r * view.keys + view.keys]
                .copy_from_slice(&self.valid[..view.keys]);
        }
        Ok(())
    }

    /// The read handles the tests walk (upstream's public fields).
    pub fn k(&self) -> &[u16] {
        &self.k
    }
    pub fn v(&self) -> &[u16] {
        &self.v
    }
    pub fn valid(&self) -> &[u8] {
        &self.valid
    }
    pub fn filled(&self) -> u16 {
        self.filled
    }
}

/// A slice's bytes (upstream std.mem.sliceAsBytes).
fn bytes_of<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_prompt_independent_positions_earlier_and_current_lane_visibility_no_prompt_copies() {
        let mut c = Cache::init(Shape {
            lanes: 3,
            prompt_capacity: 4,
            round_capacity: 4,
            kv_heads: 1,
            head_dim: 2,
        })
        .unwrap();
        c.append_prompt(&[10, 11], &[1, 2, 3, 4], &[5, 6, 7, 8]).unwrap();
        c.append_prompt(&[12], &[9, 10], &[11, 12]).unwrap();
        let kp = c.k().as_ptr();
        let vp = c.v().as_ptr();
        let prompt_k = c.k()[0..6].to_vec();
        let prompt_v = c.v()[0..6].to_vec();
        let first = c.begin(0b111).unwrap();
        assert_eq!(first.base, 3);
        assert_eq!(first.positions[2], 3);
        c.put(first, 0, 20, &[13, 14], &[15, 16]).unwrap();
        assert!(matches!(c.current(first), Err(KvError::RoundNotReady)));
        c.put(first, 1, 21, &[17, 18], &[19, 20]).unwrap();
        c.put(first, 2, 22, &[21, 22], &[23, 24]).unwrap();
        let mut mask = [0u8; 18];
        c.visibility(c.current(first).unwrap(), 3, &mut mask).unwrap();
        assert!(mask.iter().all(|&x| x == 1));
        c.commit(first).unwrap();
        let second = c.begin(0b101).unwrap();
        c.put(second, 0, 30, &[25, 26], &[27, 28]).unwrap();
        c.put(second, 2, 32, &[29, 30], &[31, 32]).unwrap();
        c.commit(second).unwrap();
        let third = c.begin(0b111).unwrap();
        assert_eq!(&third.positions[..3], &[5, 4, 5]);
        for i in 0..3 {
            c.put(third, i, 40 + i as u32, &[33, 34], &[35, 36]).unwrap();
        }
        let mut later = [0u8; 36];
        c.visibility(c.current(third).unwrap(), 3, &mut later).unwrap();
        for r in 0..3 {
            assert_eq!(later[r * 12 + 7], 0);
            assert_eq!(later[r * 12 + 11], 1);
        }
        c.commit(third).unwrap();
        assert_eq!(&c.k()[0..6], &prompt_k);
        assert_eq!(&c.v()[0..6], &prompt_v);
        assert_eq!(kp, c.k().as_ptr());
        assert_eq!(vp, c.v().as_ptr());
        assert!(matches!(
            c.put(first, 0, 99, &[0, 0], &[0, 0]),
            Err(KvError::StaleRound)
        ));
        assert!(matches!(
            c.append_prompt(&[99], &[0, 0], &[0, 0]),
            Err(KvError::PromptAlreadySealed)
        ));
    }

    #[test]
    fn an_incomplete_or_aborted_round_cannot_publish_a_reused_base_has_a_new_generation() {
        let mut c = Cache::init(Shape {
            lanes: 2,
            prompt_capacity: 0,
            round_capacity: 1,
            kv_heads: 1,
            head_dim: 1,
        })
        .unwrap();
        assert!(matches!(c.begin(4), Err(KvError::InvalidActiveLanes)));
        let old = c.begin(3).unwrap();
        c.put(old, 0, 1, &[1], &[2]).unwrap();
        assert!(matches!(c.commit(old), Err(KvError::RoundNotReady)));
        assert!(matches!(
            c.put(old, 0, 1, &[1], &[2]),
            Err(KvError::LaneAlreadyWritten)
        ));
        c.abort(old).unwrap();
        let next = c.begin(1).unwrap();
        assert_eq!(old.base, next.base);
        assert!(matches!(c.current(old), Err(KvError::StaleRound)));
        c.put(next, 0, 3, &[3], &[4]).unwrap();
        c.commit(next).unwrap();
        assert!(matches!(c.begin(1), Err(KvError::RoundCapacity)));
    }

    #[test]
    fn visibility_leases_reject_an_aborted_round_even_when_its_base_is_reused() {
        let mut c = Cache::init(Shape {
            lanes: 1,
            prompt_capacity: 1,
            round_capacity: 2,
            kv_heads: 1,
            head_dim: 1,
        })
        .unwrap();
        c.append_prompt(&[1], &[2], &[3]).unwrap();
        let prior = c.begin(1).unwrap();
        c.put(prior, 0, 2, &[4], &[5]).unwrap();
        let stale = c.current(prior).unwrap();
        c.abort(prior).unwrap();
        let next = c.begin(1).unwrap();
        c.put(next, 0, 3, &[6], &[7]).unwrap();
        let mut mask = [0u8; 2];
        assert!(matches!(
            c.visibility(stale, 1, &mut mask),
            Err(KvError::StaleRound)
        ));
        c.visibility(c.current(next).unwrap(), 1, &mut mask).unwrap();
        assert_eq!(&mask, &[1, 1]);
        // the cache's own valid bytes as the output: the aliasing
        // refusal, through raw pointers (safe borrows cannot overlap;
        // upstream's test hands the cache's own slice back)
        let base = c.valid().as_ptr();
        let aliased = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 2) };
        assert!(matches!(
            c.visibility(c.current(next).unwrap(), 1, aliased),
            Err(KvError::AliasedKvInput)
        ));
        c.commit(next).unwrap();
        let third = c.begin(1).unwrap();
        let aliased_k = unsafe {
            std::slice::from_raw_parts(c.k().as_ptr(), 1)
        };
        assert!(matches!(
            c.put(third, 0, 4, aliased_k, &[8]),
            Err(KvError::AliasedKvInput)
        ));
        assert_eq!(c.filled(), 0);
    }
}
