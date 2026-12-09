//! Persistent expert addressing with CLOCK eviction over use counts and
//! explicit read/consumer ownership.
//!
//! Port of `zig/src/core/fsr/cache.zig` (203 lines).

/// The absent entry.
pub const ABSENT: i32 = -1;

/// A reserved read: its expert, slot and the slot's generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ticket {
    pub key: usize,
    pub slot: usize,
    pub generation: u64,
}

/// One slab slot (upstream cache.zig:5 Slot).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub key: Option<usize>,
    pub generation: u64,
    pub reading: bool,
    pub ready: bool,
    /// demand hits less the hand's passes (saturating at three)
    pub uses: u8,
    pub leased: bool,
    /// the expert a forecast's reservation pushed out: its bytes stay until
    /// the read starts
    pub displaced: Option<usize>,
}

/// The cache's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheError {
    InvalidPoolCapacity,
    InvalidExpert,
    DemandStillLeased,
    ActiveUnionExceedsPool,
    UnprotectedDemand,
    NoEvictableSlot,
    StaleRead,
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CacheError::InvalidPoolCapacity => "InvalidPoolCapacity",
            CacheError::InvalidExpert => "InvalidExpert",
            CacheError::DemandStillLeased => "DemandStillLeased",
            CacheError::ActiveUnionExceedsPool => "ActiveUnionExceedsPool",
            CacheError::UnprotectedDemand => "UnprotectedDemand",
            CacheError::NoEvictableSlot => "NoEvictableSlot",
            CacheError::StaleRead => "StaleRead",
        })
    }
}

impl std::error::Error for CacheError {}

/// The persistent expert map: owned by a standalone cache, or borrowed from
/// a GPU buffer's owner (which outlives the cache and its consumers).
pub enum Map<'m> {
    Owned(Vec<i32>),
    Borrowed(&'m mut [i32]),
}

impl Map<'_> {
    fn as_slice(&self) -> &[i32] {
        match self {
            Map::Owned(v) => v,
            Map::Borrowed(b) => b,
        }
    }

    fn as_slice_mut(&mut self) -> &mut [i32] {
        match self {
            Map::Owned(v) => v,
            Map::Borrowed(b) => b,
        }
    }
}

/// The expert cache (upstream cache.zig:15 Cache).
pub struct Cache<'m> {
    pub map: Map<'m>,
    pub inflight: Vec<i32>,
    pub slots: Vec<Slot>,
    pub demand: Vec<bool>,
    pub current: Vec<usize>,
    pub current_count: usize,
    pub hand: usize,
    pub hits: u64,
    /// occupied slabs displaced to make room
    pub evictions: u64,
}

impl Cache<'static> {
    /// A cache that owns its map of `keys` experts (upstream cache.zig:28
    /// init).
    pub fn new(keys: usize, capacity: usize) -> Result<Cache<'static>, CacheError> {
        if keys == 0 || capacity == 0 || capacity > i32::MAX as usize {
            return Err(CacheError::InvalidPoolCapacity);
        }
        let map = vec![ABSENT; keys];
        Cache::init_map(Map::Owned(map), capacity)
    }
}

impl<'m> Cache<'m> {
    /// A cache over a borrowed persistent GPU map (upstream cache.zig:38
    /// initMap); the map's owner outlives the cache and every submitted
    /// consumer.
    pub fn init_map(map: Map<'m>, capacity: usize) -> Result<Cache<'m>, CacheError> {
        let len = map.as_slice().len();
        if len == 0 || capacity == 0 || capacity > i32::MAX as usize {
            return Err(CacheError::InvalidPoolCapacity);
        }
        let mut map = map;
        map.as_slice_mut().fill(ABSENT);
        Ok(Cache {
            map,
            inflight: vec![ABSENT; len],
            slots: vec![Slot::default(); capacity],
            demand: vec![false; len],
            current: vec![0; capacity],
            current_count: 0,
            hand: 0,
            hits: 0,
            evictions: 0,
        })
    }

    /// Check no read or lease outlives the cache (upstream cache.zig:54
    /// deinit; the port drops its buffers).
    pub fn deinit(self) {
        for s in &self.slots {
            assert!(!s.reading && !s.leased, "no read or lease outlives the cache");
        }
    }

    /// A resident expert's slot, counting the hit (upstream cache.zig:63
    /// resident).
    pub fn resident(&mut self, key: usize) -> Result<Option<usize>, CacheError> {
        let Some(at) = self.peek(key)? else {
            return Ok(None);
        };
        self.slots[at].uses = self.slots[at].uses.saturating_add(1).min(3);
        self.hits += 1;
        Ok(Some(at))
    }

    /// A resident expert's slot, without counting it as a demand hit
    /// (upstream cache.zig:71 peek).
    pub fn peek(&self, key: usize) -> Result<Option<usize>, CacheError> {
        if key >= self.map.as_slice().len() {
            return Err(CacheError::InvalidExpert);
        }
        let at = self.map.as_slice()[key];
        if at < 0 {
            return Ok(None);
        }
        let s = &self.slots[at as usize];
        assert!(
            s.key == Some(key) && s.ready && !s.reading,
            "a ready slot holds its expert"
        );
        Ok(Some(at as usize))
    }

    /// Protect every hit of the union before choosing any victim
    /// (upstream cache.zig:81 protect).
    pub fn protect(&mut self, keys: &[usize]) -> Result<(), CacheError> {
        if self.current_count != 0 {
            return Err(CacheError::DemandStillLeased);
        }
        for key in keys {
            if *key >= self.map.as_slice().len() {
                return Err(CacheError::InvalidExpert);
            }
        }
        for key in keys {
            if !self.demand[*key] {
                if self.current_count == self.current.len() {
                    self.release();
                    return Err(CacheError::ActiveUnionExceedsPool);
                }
                self.demand[*key] = true;
                self.current[self.current_count] = *key;
                self.current_count += 1;
            }
        }
        for i in 0..self.current_count {
            let k = self.current[i];
            if let Some(at) = self.slot_for(k) {
                self.slots[at].leased = true;
                self.slots[at].uses = self.slots[at].uses.saturating_add(1).min(3);
                self.hits += 1;
            }
        }
        Ok(())
    }

    fn slot_for(&mut self, key: usize) -> Option<usize> {
        let at = self.map.as_slice()[key];
        if at >= 0 {
            return Some(at as usize);
        }
        self.pending(key).map(|t| t.slot)
    }

    /// Drop every protected hit (the caller drained consumers first)
    /// (upstream cache.zig:108 release).
    pub fn release(&mut self) {
        for i in 0..self.current_count {
            let k = self.current[i];
            self.demand[k] = false;
            if let Some(at) = self.slot_for(k) {
                self.slots[at].leased = false;
            }
        }
        self.current_count = 0;
    }

    /// The read in flight for an expert, if any (upstream cache.zig:116
    /// pending).
    pub fn pending(&self, key: usize) -> Option<Ticket> {
        if key >= self.inflight.len() || self.inflight[key] < 0 {
            return None;
        }
        let i = self.inflight[key] as usize;
        let s = self.slots[i];
        assert!(s.reading && s.key == Some(key), "an in-flight read holds its expert");
        Some(Ticket {
            key,
            slot: i,
            generation: s.generation,
        })
    }

    /// Whether any slot is free for a forecast (no read, lease or use)
    /// (upstream cache.zig:124 forecastRoom).
    pub fn forecast_room(&self) -> bool {
        self.slots
            .iter()
            .any(|s| !s.reading && !s.leased && s.uses == 0)
    }

    /// Reserve a slot for a read; an in-flight forecast owns its slot, so a
    /// demand joins that read instead of launching a second writer
    /// (upstream cache.zig:130 reserve).
    pub fn reserve(&mut self, key: usize, forecast: bool) -> Result<Option<Ticket>, CacheError> {
        if key >= self.map.as_slice().len() {
            return Err(CacheError::InvalidExpert);
        }
        if !forecast && !self.demand[key] {
            return Err(CacheError::UnprotectedDemand);
        }
        if self.peek(key)?.is_some() || self.pending(key).is_some() {
            return Ok(None);
        }
        let mut visits: usize = 0;
        // a u2's whole count is four
        let sweeps: usize = if forecast { 1 } else { 4 };
        while visits < self.slots.len() * sweeps {
            visits += 1;
            let i = self.hand;
            self.hand = (i + 1) % self.slots.len();
            let s = self.slots[i];
            if s.reading || s.leased {
                continue;
            }
            if s.uses > 0 {
                if !forecast {
                    self.slots[i].uses -= 1;
                }
                continue;
            }
            let old = s.key;
            if old.is_some() {
                self.evictions += 1;
            }
            if let Some(k) = old {
                self.map.as_slice_mut()[k] = ABSENT;
            }
            let generation = s.generation.wrapping_add(1);
            self.slots[i] = Slot {
                key: Some(key),
                generation,
                reading: true,
                leased: self.demand[key],
                displaced: if forecast { old } else { None },
                ..Slot::default()
            };
            self.inflight[key] = i as i32;
            return Ok(Some(Ticket {
                key,
                slot: i,
                generation,
            }));
        }
        Err(CacheError::NoEvictableSlot)
    }

    fn ticket(&mut self, t: Ticket) -> Result<usize, CacheError> {
        if t.slot >= self.slots.len() {
            return Err(CacheError::StaleRead);
        }
        let s = &self.slots[t.slot];
        if s.key != Some(t.key) || s.generation != t.generation || !s.reading {
            return Err(CacheError::StaleRead);
        }
        Ok(t.slot)
    }

    /// A read's data is in its slot: publish it to the map (upstream
    /// cache.zig:163 publish).
    pub fn publish(&mut self, t: Ticket) -> Result<(), CacheError> {
        let at = self.ticket(t)?;
        self.inflight[t.key] = ABSENT;
        let s = &mut self.slots[at];
        s.reading = false;
        s.ready = true;
        s.displaced = None;
        self.map.as_slice_mut()[t.key] = at as i32;
        Ok(())
    }

    /// A forecast whose read never started: the expert it displaced stays, unless it moved
    /// (upstream cache.zig:173 giveBack).
    pub fn give_back(&mut self, t: Ticket) -> Result<(), CacheError> {
        let at = self.ticket(t)?;
        let Some(old) = self.slots[at].displaced else {
            return self.abort(t);
        };
        if self.map.as_slice()[old] != ABSENT || self.inflight[old] != ABSENT {
            return self.abort(t);
        }
        self.inflight[t.key] = ABSENT;
        let s = &mut self.slots[at];
        s.key = Some(old);
        s.reading = false;
        s.ready = true;
        s.displaced = None;
        self.map.as_slice_mut()[old] = at as i32;
        Ok(())
    }

    /// The ready slabs held, the capacity, the hits and the evictions
    /// (upstream cache.zig:186 occupancy).
    pub fn occupancy(&self) -> (usize, usize, u64, u64) {
        let n = self
            .slots
            .iter()
            .filter(|s| s.ready && s.key.is_some())
            .count();
        (n, self.slots.len(), self.hits, self.evictions)
    }

    /// A read that failed: its slot is free again (upstream cache.zig:194
    /// abort).
    pub fn abort(&mut self, t: Ticket) -> Result<(), CacheError> {
        let at = self.ticket(t)?;
        self.inflight[t.key] = ABSENT;
        self.slots[at] = Slot::default();
        self.map.as_slice_mut()[t.key] = ABSENT;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reservation_publishes_its_expert_and_the_demand_union_is_leased() {
        // upstream cache.zig carries no test in the file; the walk pins
        // the contract
        let mut c = Cache::new(4, 2).unwrap();
        // a demand reserve needs a protected key first
        assert_eq!(c.reserve(0, false), Err(CacheError::UnprotectedDemand));
        // an unknown expert is refused
        assert_eq!(c.protect(&[9]), Err(CacheError::InvalidExpert));
        c.protect(&[0, 1]).unwrap();
        // a protected union is leased, so another protect refuses
        assert_eq!(c.protect(&[2]), Err(CacheError::DemandStillLeased));
        // the first reserve lands in slot 0 and publishes
        let t0 = c.reserve(0, false).unwrap().unwrap();
        assert_eq!(t0.slot, 0);
        c.publish(t0).unwrap();
        assert_eq!(c.resident(0).unwrap(), Some(0));
        assert_eq!(c.peek(0).unwrap(), Some(0));
        // a second reserve for the same resident expert is a no-op
        assert_eq!(c.reserve(0, false).unwrap(), None);
        let t1 = c.reserve(1, false).unwrap().unwrap();
        c.publish(t1).unwrap();
        c.release();
        // a stale ticket refuses
        assert_eq!(c.publish(t0), Err(CacheError::StaleRead));
        // the occupancy counts the ready slabs
        let (held, capacity, _, _) = c.occupancy();
        assert_eq!((held, capacity), (2, 2));
        // a forecast reserves without a demand, then gives back on abort
        let f = c.reserve(2, true).unwrap().unwrap();
        c.abort(f).unwrap();
        assert_eq!(c.pending(2), None);
        c.deinit();
    }

    #[test]
    fn a_forecast_displacing_an_expert_gives_it_back_when_the_read_never_starts() {
        let mut c = Cache::new(2, 1).unwrap();
        c.protect(&[0]).unwrap();
        let t = c.reserve(0, false).unwrap().unwrap();
        c.publish(t).unwrap();
        c.release();
        // the forecast takes the only slot, displacing 0
        let f = c.reserve(1, true).unwrap().unwrap();
        assert_eq!(c.peek(0).unwrap(), None); // unaddressed while displaced
        c.give_back(f).unwrap();
        // 0 is back where it was
        assert_eq!(c.peek(0).unwrap(), Some(0));
        assert_eq!(c.pending(1), None);
        c.deinit();
    }
}
