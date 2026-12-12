//! XPU stream admission: how many streams a card's free memory holds, with no
//! device needed (host-tested).
//!
//! Port of `zig/src/native/xpu_admit.zig` (36 lines).

/// A card's memory facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    pub free: u64,
    pub size: u64,
    pub allocated: u64,
}

/// Streams of `slot_bytes` that fit beside `margin` and `reserve`, at most
/// `want` and `max`; 0 when the first does not.
///
/// Upstream: `xpu_admit.zig:7  pub fn streamsThatFit`.
pub fn streams_that_fit(
    m: Memory,
    margin: u64,
    reserve: u64,
    slot_bytes: u64,
    want: u32,
    max: u32,
) -> u32 {
    let free = m.free.min(m.size.saturating_sub(m.allocated));
    if free < margin + reserve {
        return 0;
    }
    let more = ((free - margin - reserve) / slot_bytes).min(u64::from(max - 1)) as u32;
    want.min(1 + more)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// Mirrors xpu_admit.zig:16: a stream that does not fit is refused.
    #[test]
    fn a_stream_that_does_not_fit_is_refused() {
        let m = Memory {
            free: 3 * GIB,
            size: 32 * GIB,
            allocated: 20 * GIB,
        };
        assert_eq!(streams_that_fit(m, 2 * GIB, 2 * GIB, GIB, 8, 8), 0);
    }

    /// Mirrors xpu_admit.zig:21: streams follow the free memory, not the card's
    /// size.
    #[test]
    fn streams_follow_the_free_memory() {
        let m = Memory {
            free: 10 * GIB,
            size: 32 * GIB,
            allocated: 18 * GIB,
        };
        assert_eq!(
            streams_that_fit(m, 2 * GIB, 2 * GIB, GIB + GIB / 2, 8, 8),
            5
        );
        assert_eq!(streams_that_fit(m, 2 * GIB, 2 * GIB, 3 * GIB, 8, 8), 3);
    }

    /// Mirrors xpu_admit.zig:27: the size less what the engine allocated caps
    /// an over-reported free.
    #[test]
    fn the_size_less_allocated_caps_an_over_reported_free() {
        let m = Memory {
            free: 30 * GIB,
            size: 32 * GIB,
            allocated: 24 * GIB,
        };
        assert_eq!(streams_that_fit(m, 2 * GIB, 2 * GIB, 2 * GIB, 8, 8), 3);
    }

    /// Mirrors xpu_admit.zig:32: at most the wanted streams and the engine's
    /// maximum.
    #[test]
    fn at_most_the_wanted_streams_and_the_maximum() {
        let m = Memory {
            free: 30 * GIB,
            size: 32 * GIB,
            allocated: 0,
        };
        assert_eq!(streams_that_fit(m, 2 * GIB, 0, GIB, 2, 8), 2);
        assert_eq!(streams_that_fit(m, 2 * GIB, 0, GIB, 16, 8), 8);
    }
}
