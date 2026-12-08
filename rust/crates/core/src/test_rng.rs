//! The port's deterministic pseudo-random source for contract fixtures.
//!
//! Upstream's fixtures draw from `std.Random.DefaultPrng`; the port's
//! machine has no Zig toolchain to read `std.Random`'s exact algorithms
//! from, so the stream is SplitMix64 (documented, deterministic, and
//! statistically adequate for the fixtures, whose tests assert bounds and
//! properties rather than stored values).

/// A SplitMix64 generator.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform f32 in [0, 1) (24 bits).
    pub fn float32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }

    /// A uniform f64 in [0, 1) (53 bits).
    pub fn float(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / (1u64 << 53) as f64
    }

    /// A uniform integer below `n`.
    pub fn less_than(&mut self, n: u32) -> u32 {
        (self.next_u64() % n as u64) as u32
    }
}
