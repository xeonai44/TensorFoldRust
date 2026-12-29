//! Host-only token-ring arithmetic and logits helpers for Spark2.5's Metal
//! backend.
//!
//! Port of the host-portable subset of
//! `zig/src/families/spark25/metal_backend.zig` (410 lines): `Options`
//! (`:14`), the token `ring` (`:17`), `take`/`slotOf` (`:137`-`:147`), `gib`
//! (`:396`), `logit` (`:400`) and `argmax` (`:404`-`:409`). The `Metal`
//! backend, caches, flights, sampling draws and prompt-cache callbacks stay
//! device/lanes-bound.

/// Token slots a stream's handles point at (`metal_backend.zig:17  const ring`).
pub const RING: usize = 4096;

/// Backend limits (`metal_backend.zig:14  pub const Options`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub capacity: usize,
    pub streams: u32,
    pub budget: u64,
}

impl Options {
    /// Options with upstream's default four streams (`metal_backend.zig:14`).
    #[must_use]
    pub fn new(capacity: usize, budget: u64) -> Options {
        Options {
            capacity,
            streams: 4,
            budget,
        }
    }
}

/// The token-ring allocator (`metal_backend.zig:137  fn take` and `:144
/// fn slotOf`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenRing {
    pub next: u64,
}

impl TokenRing {
    /// Allocate `n` consecutive token slots, skipping to the next ring lap
    /// rather than wrapping (`metal_backend.zig:137`).
    #[must_use]
    pub fn take(&mut self, n: usize) -> u64 {
        let ring = RING as u64;
        if self.next % ring + n as u64 > ring {
            self.next += ring - self.next % ring;
        }
        let handle = self.next;
        self.next += n as u64;
        handle
    }

    /// The byte offset of a handle's u32 slot in the token buffer
    /// (`metal_backend.zig:144`).
    #[must_use]
    pub fn slot_offset(handle: u64) -> usize {
        (handle % RING as u64) as usize * 4
    }
}

/// Bytes as GiB (`metal_backend.zig:396  fn gib`).
#[must_use]
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

/// A BF16 logits word as f32 (`metal_backend.zig:400  fn logit`).
#[must_use]
pub fn logit(word: u16) -> f32 {
    f32::from_bits(u32::from(word) << 16)
}

/// The first largest logits entry, comparing BF16 words as f32
/// (`metal_backend.zig:404  fn argmax`).
#[must_use]
pub fn argmax(logits: &[u16]) -> usize {
    let mut best = 0usize;
    for (i, &w) in logits.iter().enumerate() {
        if logit(w) > logit(logits[best]) {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `metal_backend.zig` has no inline test; this walks the
    /// ring wrap rule, slot offsets, GiB formatting and logits helpers.
    #[test]
    fn token_ring_take_slot_logit_argmax_and_gib() {
        let mut ring = TokenRing::default();
        assert_eq!(ring.take(1), 0);
        assert_eq!(ring.take(3), 1);
        assert_eq!(ring.next, 4);
        assert_eq!(TokenRing::slot_offset(0), 0);
        assert_eq!(TokenRing::slot_offset(4), 16);
        assert_eq!(TokenRing::slot_offset(RING as u64), 0);

        let mut ring = TokenRing {
            next: RING as u64 - 2,
        };
        assert_eq!(ring.take(2), RING as u64 - 2);
        assert_eq!(ring.next, RING as u64);
        assert_eq!(ring.take(1), RING as u64);
        assert_eq!(TokenRing::slot_offset(RING as u64), 0);

        // A take that would straddle the lap skips the remainder.
        let mut ring = TokenRing {
            next: RING as u64 - 2,
        };
        assert_eq!(ring.take(3), RING as u64);
        assert_eq!(ring.next, RING as u64 + 3);
        assert_eq!(ring.take(4), RING as u64 + 3);

        let mut ring = TokenRing { next: 0 };
        assert_eq!(ring.take(RING), 0);
        assert_eq!(ring.next, RING as u64);
        assert_eq!(ring.take(RING), RING as u64);

        let opts = Options::new(4096, 8 << 30);
        assert_eq!(opts.capacity, 4096);
        assert_eq!(opts.streams, 4);
        assert_eq!(opts.budget, 8 << 30);
        assert_eq!(gib(1 << 30), 1.0);
        assert_eq!(gib(0), 0.0);
        assert_eq!(gib(3 << 29), 1.5);

        assert_eq!(logit(0x3f80), 1.0);
        assert_eq!(logit(0xc000), -2.0);
        let words = [0x3f80u16, 0x4000, 0x4000, 0xbf80];
        assert_eq!(argmax(&words), 1);
        assert_eq!(argmax(&[0u16, 0x8000, 0]), 0);
        assert_eq!(argmax(&[0x3f80]), 0);
    }
}
