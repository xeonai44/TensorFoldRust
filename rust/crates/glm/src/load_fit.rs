//! A host-only reduction of priced GLM candidates; it performs no allocation
//! or device operation.
//!
//! Port of `zig/src/families/glm/load_fit.zig` (171 lines).

use tensorfold_core::memory_policy::MARGIN;

/// Why a fit reading, request or candidate was refused (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoMemoryReading,
    BadMemoryReading,
    StaleMemoryReading,
    BadFitRequest,
    BadFitCandidate,
    OverMemoryLimit,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoMemoryReading => "NoMemoryReading",
            Error::BadMemoryReading => "BadMemoryReading",
            Error::StaleMemoryReading => "StaleMemoryReading",
            Error::BadFitRequest => "BadFitRequest",
            Error::BadFitCandidate => "BadFitCandidate",
            Error::OverMemoryLimit => "OverMemoryLimit",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// All readings come from one preflight snapshot. Available is free bytes,
/// not Metal's unused recommendation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub ram: Option<u64>,
    pub working_set: Option<u64>,
    pub footprint: Option<u64>,
    pub available: Option<u64>,
    pub load_limit: u64,
    pub read_floor: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    pub cap: u64,
    pub baseline: u64,
    pub additional: u64,
}

impl Room {
    /// Keep the family's existing parsed load limit; neither free memory nor
    /// this helper may raise it.
    ///
    /// Upstream: `load_fit.zig:21  pub fn from`.
    ///
    /// # Errors
    /// [`Error::NoMemoryReading`] for a missing or zero reading;
    /// [`Error::BadMemoryReading`] for free or held bytes past RAM.
    pub fn from(s: Snapshot) -> Result<Room, Error> {
        let ram = s.ram.ok_or(Error::NoMemoryReading)?;
        let working = s.working_set.ok_or(Error::NoMemoryReading)?;
        let held = s.footprint.ok_or(Error::NoMemoryReading)?;
        let free = s.available.ok_or(Error::NoMemoryReading)?;
        if ram == 0 || working == 0 || held == 0 || s.load_limit == 0 {
            return Err(Error::NoMemoryReading);
        }
        if free > ram || held > ram {
            return Err(Error::BadMemoryReading);
        }
        let cap = s.load_limit.min(ram.min(working));
        Ok(Room {
            cap,
            baseline: held,
            additional: cap
                .saturating_sub(held)
                .saturating_sub(MARGIN)
                .min(free.saturating_sub(s.read_floor)),
        })
    }
}

/// Incremental bytes above Room.baseline, excluding its reserve; disjoint
/// phases are never summed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Phases {
    pub loading: u64,
    pub ready: u64,
    pub first_request: u64,
}

impl Phases {
    #[must_use]
    pub fn peak(self) -> u64 {
        self.loading.max(self.ready.max(self.first_request))
    }
}

/// Sum only allocations alive together in one phase; overflow is a refusal
/// rather than a wrapped fit.
///
/// Upstream: `load_fit.zig:57  pub fn phaseBytes`.
///
/// # Errors
/// [`Error::Overflow`] when the sum passes `u64::MAX`.
pub fn phase_bytes(parts: &[u64]) -> Result<u64, Error> {
    let mut sum: u64 = 0;
    for &n in parts {
        sum = sum.checked_add(n).ok_or(Error::Overflow)?;
    }
    Ok(sum)
}

/// One producer-validated geometry/mode; window is the actual advertised
/// capacity after pool reservations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Candidate {
    pub configured_window: u32,
    pub window: u32,
    pub capacity: u32,
    pub streams: u32,
    pub phases: Phases,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Request {
    pub max_window: u32,
    pub exact_window: Option<u32>,
    pub streams: u32,
    pub fixed: bool,
}

/// Fold a bounded producer census without assuming its phase costs are linear
/// or monotone in context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub request: Request,
    pub room: Room,
    pub best: Option<Candidate>,
}

impl Choice {
    /// Upstream: `load_fit.zig:70  pub fn init`.
    ///
    /// # Errors
    /// [`Error::BadFitRequest`] for a zero bound or an exact window out of
    /// range, or [`Room::from`]'s reading refusals.
    pub fn init(request: Request, snapshot: Snapshot) -> Result<Choice, Error> {
        if request.max_window == 0 || request.streams == 0 {
            return Err(Error::BadFitRequest);
        }
        if let Some(n) = request.exact_window
            && (n == 0 || n > request.max_window)
        {
            return Err(Error::BadFitRequest);
        }
        Ok(Choice {
            request,
            room: Room::from(snapshot)?,
            best: None,
        })
    }

    /// Context first, then streams. Callers must use a separate choice for a
    /// different numerical/draft mode.
    ///
    /// Upstream: `load_fit.zig:80  pub fn consider`.
    ///
    /// # Errors
    /// [`Error::BadFitCandidate`] for an inconsistent candidate.
    pub fn consider(&mut self, item: Candidate) -> Result<(), Error> {
        if item.window == 0
            || item.window > item.configured_window
            || item.capacity < item.configured_window
            || item.streams == 0
            || item.phases.peak() == 0
        {
            return Err(Error::BadFitCandidate);
        }
        if item.configured_window > self.request.max_window || item.streams > self.request.streams {
            return Ok(());
        }
        if let Some(n) = self.request.exact_window
            && item.configured_window != n
        {
            return Ok(());
        }
        if self.request.fixed && item.streams != self.request.streams {
            return Ok(());
        }
        if item.phases.peak() > self.room.additional {
            return Ok(());
        }
        if let Some(old) = self.best
            && (item.window < old.window
                || (item.window == old.window && item.streams <= old.streams))
        {
            return Ok(());
        }
        self.best = Some(item);
        Ok(())
    }

    /// Upstream: `load_fit.zig:92  pub fn finish`.
    ///
    /// # Errors
    /// [`Error::OverMemoryLimit`] when no candidate was admitted.
    pub fn finish(&self) -> Result<Candidate, Error> {
        self.best.ok_or(Error::OverMemoryLimit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn sample() -> Snapshot {
        Snapshot {
            ram: Some(100 * GIB),
            working_set: Some(90 * GIB),
            footprint: Some(10 * GIB),
            available: Some(80 * GIB),
            load_limit: 70 * GIB,
            read_floor: 8 * GIB,
        }
    }

    fn cell(window: u32, streams: u32, bytes: u64) -> Candidate {
        Candidate {
            configured_window: window,
            window,
            capacity: window + 64,
            streams,
            phases: Phases {
                loading: bytes,
                ready: bytes,
                first_request: bytes,
            },
        }
    }

    /// Mirrors load_fit.zig:112.
    #[test]
    fn fit_keeps_the_family_cap_and_both_independent_headroom_bounds() {
        let mut s = sample();
        let r = Room::from(s).unwrap();
        assert_eq!(58 * GIB, r.additional);
        s.available = Some(20 * GIB);
        assert_eq!(12 * GIB, Room::from(s).unwrap().additional);
        s.working_set = Some(25 * GIB);
        assert_eq!(13 * GIB, Room::from(s).unwrap().cap - s.footprint.unwrap() - MARGIN);
    }

    /// Mirrors load_fit.zig:123.
    #[test]
    fn fit_unknown_and_inconsistent_readings_never_become_unlimited_room() {
        let mut s = sample();
        s.available = None;
        assert_eq!(Room::from(s), Err(Error::NoMemoryReading));
        s = sample();
        s.available = Some(101 * GIB);
        assert_eq!(Room::from(s), Err(Error::BadMemoryReading));
        s = sample();
        s.available = Some(0);
        assert_eq!(0, Room::from(s).unwrap().additional);
    }

    /// Mirrors load_fit.zig:135.
    #[test]
    fn fit_exact_edge_accepts_and_a_one_byte_loading_or_first_use_excess_refuses() {
        let mut c = Choice::init(
            Request {
                max_window: 4096,
                streams: 1,
                fixed: true,
                ..Request::default()
            },
            sample(),
        )
        .unwrap();
        let exact = cell(4096, 1, c.room.additional);
        c.consider(exact).unwrap();
        assert_eq!(4096, c.finish().unwrap().window);
        c.best = None;
        let mut larger = exact;
        larger.phases.first_request += 1;
        c.consider(larger).unwrap();
        assert_eq!(c.finish(), Err(Error::OverMemoryLimit));
        larger = exact;
        larger.phases.loading += 1;
        c.consider(larger).unwrap();
        assert_eq!(c.finish(), Err(Error::OverMemoryLimit));
    }

    /// Mirrors load_fit.zig:152.
    #[test]
    fn fit_maximizes_actual_window_then_streams_without_ordered_or_monotone_prices() {
        let mut c = Choice::init(
            Request {
                max_window: 8192,
                streams: 8,
                fixed: false,
                ..Request::default()
            },
            sample(),
        )
        .unwrap();
        c.consider(cell(4096, 8, 30 * GIB)).unwrap();
        c.consider(cell(8192, 1, 40 * GIB)).unwrap();
        c.consider(cell(8192, 4, 45 * GIB)).unwrap();
        c.consider(cell(8192, 8, 59 * GIB)).unwrap();
        c.consider(cell(2048, 8, 57 * GIB)).unwrap();
        let chosen = c.finish().unwrap();
        assert_eq!(8192, chosen.window);
        assert_eq!(4, chosen.streams);
    }

    /// Mirrors load_fit.zig:166.
    #[test]
    fn fit_explicit_context_and_fixed_stream_count_cannot_be_silently_reduced() {
        let mut c = Choice::init(
            Request {
                max_window: 8192,
                exact_window: Some(8192),
                streams: 4,
                fixed: true,
            },
            sample(),
        )
        .unwrap();
        c.consider(cell(4096, 4, 10 * GIB)).unwrap();
        c.consider(cell(8192, 1, 10 * GIB)).unwrap();
        assert_eq!(c.finish(), Err(Error::OverMemoryLimit));
    }

    /// Mirrors load_fit.zig:177.
    #[test]
    fn fit_keeps_configured_and_advertised_pooled_capacities_separate() {
        let mut c = Choice::init(
            Request {
                max_window: 131072,
                exact_window: Some(131072),
                streams: 1,
                fixed: true,
            },
            sample(),
        )
        .unwrap();
        let mut pooled = cell(131072, 1, GIB);
        pooled.window = 131051;
        c.consider(pooled).unwrap();
        let chosen = c.finish().unwrap();
        assert_eq!(131072, chosen.configured_window);
        assert_eq!(131051, chosen.window);
    }

    /// Mirrors load_fit.zig:189.
    #[test]
    fn fit_sums_simultaneous_parts_with_checked_arithmetic_and_takes_the_maximum_of_phases() {
        assert_eq!(phase_bytes(&[3, 4]), Ok(7));
        assert_eq!(phase_bytes(&[u64::MAX, 1]), Err(Error::Overflow));
        let p = Phases {
            loading: 9,
            ready: 4,
            first_request: 7,
        };
        assert_eq!(9, p.peak());
    }
}
