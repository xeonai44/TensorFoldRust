//! Metal capacity fitting prefers room for a lexical working set and
//! preserves explicit settings.
//!
//! Port of `zig/src/families/qwen4/mapped_admission.zig` (151 lines): the
//! physical memory picture, the request, the reserve/room arithmetic, and
//! the selection walks that fit a plan into the room (shrinking the streams,
//! the prompt cache, or the capacity, in that order, and preserving every
//! plan the GPU-only path can already serve).

use crate::metal_draw::draw_bytes;
use crate::metal_tfq6::scratch_bytes;
use crate::native_admission::{self as admission, AdmissionError, Backend, Plan};

/// The machine's memory picture (upstream mapped_admission.zig:7
/// Physical).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Physical {
    pub ram: u64,
    pub allocated: u64,
    pub margin: u64,
}

impl Physical {
    /// The fields with upstream's defaults (margin 2 GiB).
    pub fn new(ram: u64) -> Physical {
        Physical {
            ram,
            allocated: 0,
            margin: 2 << 30,
        }
    }
}

/// A mapped-tables request (upstream mapped_admission.zig:8 Request).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Request {
    pub physical: Physical,
    pub room: u64,
    pub cache: u64,
    pub parallel_fixed: bool,
    pub context_fixed: bool,
    pub cache_fixed: bool,
}

/// The settings a selection settles on (upstream mapped_admission.zig:23
/// Values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Values {
    pub streams: usize,
    pub capacity: usize,
    pub cache: u64,
}

/// The lexical working set a mapped table deserves: two thirds of its
/// bytes, at least 8 GiB, never more than it has (upstream
/// mapped_admission.zig:55 reserve).
pub fn reserve(mapped: u64) -> u64 {
    // Reserve 2/3 for hashed lookups; the floor matches retention's 8 GiB
    // ceiling, capped at actual bytes.
    mapped.min((8u64 << 30).max(mapped - mapped / 3))
}

/// The room a request really has: its own, capped by RAM minus what is
/// allocated, the margin, and the reservation (upstream
/// mapped_admission.zig:60 room).
pub fn room(r: Request, mapped: u64) -> u64 {
    if mapped == 0 || r.physical.ram == 0 {
        return r.room;
    }
    r.room.min(
        r.physical
            .ram
            .saturating_sub(r.physical.allocated)
            .saturating_sub(r.physical.margin)
            .saturating_sub(reserve(mapped)),
    )
}

/// The weights a plan holds, with the TFP6 scratch when the pack is one
/// (upstream mapped_admission.zig:16 Weights).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weights {
    pub fixed: u64,
    pub tfp6: bool,
}

impl Weights {
    pub fn at_rows(&self, rows: usize) -> u64 {
        self.fixed
            + if self.tfp6 {
                scratch_bytes(rows) as u64
            } else {
                0
            }
    }
}

/// One admitted selection: the options, the plan, the cache and room, and
/// what the mapping reduced (upstream mapped_admission.zig:24 Selection).
#[derive(Clone, Debug)]
pub struct Selection {
    pub options: admission::Options<'static>,
    pub plan: Plan,
    pub cache: u64,
    pub reserve: u64,
    pub mapped: u64,
    pub room: u64,
    pub original_room: u64,
    pub before: Option<Values>,
    pub reduced: bool,
    pub reserve_unmet: bool,
}

impl Selection {
    pub fn values(&self) -> Values {
        Values {
            streams: self.options.streams,
            capacity: self.options.capacity,
            cache: self.cache,
        }
    }

    /// The one-line description of what the mapping did (upstream
    /// mapped_admission.zig:38 describe).
    pub fn describe(&self) -> String {
        let before = self.before.unwrap_or_else(|| self.values());
        let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
        if self.reserve_unmet {
            return format!(
                "Qwen4 mapped tables cannot stay in RAM at this size: need {:.2} GiB for {:.2} GiB mapped; keeping parallel {}, context {}, prompt cache {:.2} GiB; prefill may read from disk; lower --parallel, --context or --prompt-cache-gib, or use a smaller pack",
                gib(self.reserve),
                gib(self.mapped),
                self.options.streams,
                self.options.capacity,
                gib(self.cache),
            );
        }
        format!(
            "Qwen4 mapped tables: reserve {:.2} GiB of {:.2} GiB; Metal budget {:.2}->{:.2} GiB, parallel {}->{}, context {}->{}, prompt cache {:.2}->{:.2} GiB",
            gib(self.reserve),
            gib(self.mapped),
            gib(self.original_room),
            gib(self.room),
            before.streams,
            self.options.streams,
            before.capacity,
            self.options.capacity,
            gib(before.cache),
            gib(self.cache),
        )
    }
}

/// One plan attempt at a stream/context/cache setting (upstream
/// mapped_admission.zig:65 attempt).
#[allow(clippy::too_many_arguments)] // upstream's own signature
fn attempt(
    c: &crate::config::Config,
    backend: Backend,
    weights: Weights,
    base: &admission::Options<'static>,
    streams: usize,
    capacity: usize,
    cache: u64,
    limit: u64,
    p: &mut crate::fields::Problem,
) -> Result<Option<Selection>, AdmissionError> {
    let mut o = base.clone();
    o.streams = streams;
    o.capacity = capacity;
    o.mapped = None;
    let rows = admission::max_batch_rows(&o)?;
    let draw = draw_bytes(c.vocab, rows, streams)
        .map_err(|_| AdmissionError::Qwen4PathDoesNotFit)? as u64;
    if cache > limit || draw > limit - cache {
        return Ok(None);
    }
    o.budget = limit - cache - draw;
    let plan = match Plan::make(c, backend, weights.at_rows(rows), &o, p) {
        Ok(plan) => plan,
        Err(AdmissionError::Qwen4PathDoesNotFit) => return Ok(None),
        Err(e) => return Err(e),
    };
    Ok(Some(Selection {
        options: o,
        plan,
        cache,
        reserve: 0,
        mapped: 0,
        room: limit,
        original_room: limit,
        before: None,
        reduced: false,
        reserve_unmet: false,
    }))
}

/// The GPU-only walk: the streams from the requested count down to one
/// (upstream mapped_admission.zig:80 legacy).
pub fn legacy(
    c: &crate::config::Config,
    weights: Weights,
    o: &admission::Options<'static>,
    r: Request,
    p: &mut crate::fields::Problem,
) -> Result<Selection, AdmissionError> {
    let mut streams = o.streams;
    loop {
        if streams == 0 {
            break;
        }
        if let Some(s) = attempt(c, Backend::Metal, weights, o, streams, o.capacity, r.cache, r.room, p)? {
            return Ok(s);
        }
        if r.parallel_fixed {
            break;
        }
        streams -= 1;
    }
    Err(AdmissionError::Qwen4PathDoesNotFit)
}

/// The largest capacity that fits at these streams, by bisection
/// (upstream mapped_admission.zig:89 fitCapacity).
fn fit_capacity(
    c: &crate::config::Config,
    weights: Weights,
    o: &admission::Options<'static>,
    streams: usize,
    cache: u64,
    limit: u64,
    p: &mut crate::fields::Problem,
) -> Result<Option<Selection>, AdmissionError> {
    let least = o.window.min(o.capacity);
    let Some(mut best) = attempt(c, Backend::Metal, weights, o, streams, least, cache, limit, p)? else {
        return Ok(None);
    };
    let mut low = least;
    let mut high = o.capacity;
    while low < high {
        let mid = low + (high - low) / 2 + 1;
        if let Some(s) = attempt(c, Backend::Metal, weights, o, streams, mid, cache, limit, p)? {
            best = s;
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    Ok(Some(best))
}

/// Fit a plan into the mapped room, preserving every plan the GPU-only path
/// can already serve (upstream mapped_admission.zig:106 select).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn select(
    c: &crate::config::Config,
    backend: Backend,
    weights: Weights,
    o: &admission::Options<'static>,
    r: Request,
    mapped: u64,
    p: &mut crate::fields::Problem,
) -> Result<Selection, AdmissionError> {
    if backend != Backend::Metal {
        let rows = admission::max_batch_rows(o)?;
        return Ok(Selection {
            options: o.clone(),
            plan: Plan::make(c, backend, weights.at_rows(rows), o, p)?,
            cache: r.cache,
            reserve: 0,
            mapped: 0,
            room: r.room,
            original_room: r.room,
            before: None,
            reduced: false,
            reserve_unmet: false,
        });
    }
    let limit = room(r, mapped);
    if limit == r.room {
        return legacy(c, weights, o, r, p);
    }
    let before: Option<Selection> = match legacy(c, weights, o, r, p) {
        Ok(s) => Some(s),
        Err(AdmissionError::Qwen4PathDoesNotFit) => None,
        Err(e) => return Err(e),
    };
    let mut chosen: Option<Selection> = None;
    let mut streams = o.streams;
    loop {
        if streams == 0 {
            break;
        }
        chosen = attempt(c, Backend::Metal, weights, o, streams, o.capacity, r.cache, limit, p)?;
        if chosen.is_some() || r.parallel_fixed {
            break;
        }
        streams -= 1;
    }
    let least_streams = if r.parallel_fixed { o.streams } else { 1 };
    if chosen.is_none() && !r.cache_fixed {
        if let Some(zero) = attempt(c, Backend::Metal, weights, o, least_streams, o.capacity, 0, limit, p)? {
            let mut s = zero;
            let draw = draw_bytes(c.vocab, s.plan.rows, least_streams)
                .map_err(|_| AdmissionError::Qwen4PathDoesNotFit)? as u64;
            s.cache = r.cache.min(limit - s.plan.device - draw);
            s.options.budget -= s.cache;
            chosen = Some(s);
        }
    }
    if chosen.is_none() && !r.context_fixed {
        chosen = fit_capacity(
            c,
            weights,
            o,
            least_streams,
            if r.cache_fixed { r.cache } else { 0 },
            limit,
            p,
        )?;
    }
    let Some(mut s) = chosen else {
        // The mapped allowance is advisory: preserve every plan the
        // GPU-only path can already serve.
        let mut s = before.ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        s.reserve = reserve(mapped);
        s.mapped = mapped;
        s.reserve_unmet = true;
        return Ok(s);
    };
    s.reserve = reserve(mapped);
    s.mapped = mapped;
    s.original_room = r.room;
    let prior = before.as_ref().map(|b| b.values());
    s.before = Some(prior.unwrap_or(Values {
        streams: o.streams,
        capacity: o.capacity,
        cache: r.cache,
    }));
    s.reduced = prior.is_none_or(|b| b != s.values());
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reservation_is_two_thirds_with_an_eight_gib_floor_capped_at_the_mapped_bytes() {
        // upstream carries no test in the head; the walk pins the formula
        assert_eq!(reserve(0), 0);
        assert_eq!(reserve(3 << 30), 3 << 30); // under the floor: all of it
        assert_eq!(reserve(12 << 30), 8 << 30); // the floor
        assert_eq!(reserve(30 << 30), 20 << 30); // two thirds
    }

    #[test]
    fn the_room_takes_the_tightest_of_the_request_ram_margin_and_reservation() {
        let r = Request {
            physical: Physical::new(64 << 30),
            room: 32 << 30,
            ..Request::default()
        };
        // no mapped tables: the request's own room
        assert_eq!(room(r, 0), 32 << 30);
        // 12 GiB mapped reserves the 8 GiB floor: 64 - 2 - 8 = 54
        assert_eq!(room(r, 12 << 30), 32 << 30);
        // 48 GiB mapped reserves 32: 64 - 2 - 32 = 30
        assert_eq!(room(r, 48 << 30), 30 << 30);
        // an allocated figure subtracts too, saturating at zero
        let busy = Request {
            physical: Physical {
                allocated: 60 << 30,
                ..r.physical
            },
            ..r
        };
        assert_eq!(room(busy, 12 << 30), 0);
        // a zero RAM ignores the picture
        let no_ram = Request {
            physical: Physical::default(),
            ..r
        };
        assert_eq!(room(no_ram, 12 << 30), 32 << 30);
    }
}