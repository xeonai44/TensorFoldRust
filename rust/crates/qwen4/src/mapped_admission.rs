//! Metal capacity fitting prefers room for a lexical working set and
//! preserves explicit settings.
//!
//! Port of `zig/src/families/qwen4/mapped_admission.zig` (151 lines) — the
//! head: the physical memory picture, the request, and the reserve/room
//! arithmetic. The selection walks (`attempt`/`legacy`/`fitCapacity`/...)
//! ride the device chain with `draw.drawBytes` and the TFQ6 scratch.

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
