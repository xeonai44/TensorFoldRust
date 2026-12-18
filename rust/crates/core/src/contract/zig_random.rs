//! Zig's `std.Random.DefaultPrng` and the `Random` methods the DPAS corpus
//! draws with, reproduced bit for bit.
//!
//! Not a port: a Rust restatement of the algorithm (xoshiro256++ seeded
//! through SplitMix64) so the ported `xe2_dpas_cases` can reproduce the
//! recorded vectors. The bounded-integer methods are Lemire's multiply-shift
//! with rejection, and `int` takes the high bits of the 64-bit draw; the
//! vector corpus is what finally pins them.

/// SplitMix64, Zig's seeder.
#[derive(Clone, Copy)]
struct SplitMix64 {
    s: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> SplitMix64 {
        SplitMix64 { s: seed }
    }

    fn next(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Zig's `DefaultPrng`: xoshiro256++.
#[derive(Clone, Copy)]
pub struct Random {
    s: [u64; 4],
}

impl Random {
    /// A generator seeded as `DefaultPrng.init(seed)` is.
    pub fn new(seed: u64) -> Random {
        let mut seeder = SplitMix64::new(seed);
        Random {
            s: [seeder.next(), seeder.next(), seeder.next(), seeder.next()],
        }
    }

    /// One 64-bit draw (xoshiro256++): Zig's `next`, not the `Iterator` trait.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// `int(u64)`: the whole draw.
    pub fn u64(&mut self) -> u64 {
        self.next()
    }

    /// `int(u8)`: the draw truncated to one byte.
    pub fn u8(&mut self) -> u8 {
        self.next() as u8
    }

    /// `int(u32)`: the draw truncated to 32 bits.
    pub fn u32(&mut self) -> u32 {
        self.next() as u32
    }

    /// `int(usize)`: the draw truncated.
    pub fn usize(&mut self) -> usize {
        self.next() as usize
    }

    /// `boolean()`: `int(u1)`, one byte of the draw.
    pub fn boolean(&mut self) -> bool {
        (self.next() & 0xff) as u8 & 1 != 0
    }

    /// `float(f64)`: a 52-bit mantissa and an exponentially distributed
    /// exponent, as Zig builds it.
    pub fn float(&mut self) -> f64 {
        let rand = self.next();
        let mut rand_lz: u64 = u64::from(rand.leading_zeros());
        if rand_lz >= 12 {
            rand_lz = 12;
            loop {
                let addl = u64::from(self.next().leading_zeros());
                rand_lz += addl;
                if addl != 64 {
                    break;
                }
                if rand_lz >= 1022 {
                    rand_lz = 1022;
                    break;
                }
            }
        }
        let mantissa = rand & 0xf_ffff_ffff_ffff;
        let exponent = (1022 - rand_lz) << 52;
        f64::from_bits(exponent | mantissa)
    }

    /// `uintLessThan(u32, n)` (n non-zero): Lemire's multiply-shift with
    /// rejection.
    pub fn uint_less_than_u32(&mut self, less_than: u32) -> u32 {
        assert!(less_than > 0);
        let mut m = u64::from(self.u32()) * u64::from(less_than);
        let mut l = m as u32;
        if l < less_than {
            let mut t = less_than.wrapping_neg();
            if t >= less_than {
                t -= less_than;
                if t >= less_than {
                    t %= less_than;
                }
            }
            while l < t {
                m = u64::from(self.u32()) * u64::from(less_than);
                l = m as u32;
            }
        }
        (m >> 32) as u32
    }

    /// `uintLessThan(u8, n)` (n non-zero): Lemire's multiply-shift over one byte.
    pub fn uint_less_than_u8(&mut self, less_than: u8) -> u8 {
        assert!(less_than > 0);
        let wide = u16::from(less_than);
        let mut m = u16::from(self.u8()) * wide;
        let mut l = m as u8;
        if l < less_than {
            let mut t = less_than.wrapping_neg();
            if t >= less_than {
                t -= less_than;
                if t >= less_than {
                    t %= less_than;
                }
            }
            while l < t {
                m = u16::from(self.u8()) * wide;
                l = m as u8;
            }
        }
        (m >> 8) as u8
    }

    /// `intRangeAtMost(i8, at_least, at_most)`: the wrapped byte range.
    pub fn int_range_i8(&mut self, at_least: i8, at_most: i8) -> i8 {
        assert!(at_least <= at_most);
        let lo = at_least as u8;
        let hi = at_most as u8;
        let span = hi.wrapping_sub(lo);
        let v = if span == u8::MAX {
            self.u8()
        } else {
            self.uint_less_than_u8(span + 1)
        };
        lo.wrapping_add(v) as i8
    }

    /// `uintLessThan(usize, n)` for a 64-bit usize.
    pub fn uint_less_than_usize(&mut self, less_than: usize) -> usize {
        assert!(less_than > 0);
        let n = less_than as u64;
        let mut m = u128::from(self.next()) * u128::from(n);
        let mut l = m as u64;
        if l < n {
            let mut t = n.wrapping_neg();
            if t >= n {
                t -= n;
                if t >= n {
                    t %= n;
                }
            }
            while l < t {
                m = u128::from(self.next()) * u128::from(n);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    /// `intRangeAtMost(i32, at_least, at_most)`: a bounded draw over the range,
    /// through the 32-bit path as Zig's `i32` does.
    pub fn int_range_i32(&mut self, at_least: i32, at_most: i32) -> i32 {
        assert!(at_least <= at_most);
        let lo = at_least as u32;
        let hi = at_most as u32;
        let span = hi.wrapping_sub(lo);
        let v = if span == u32::MAX {
            self.u32()
        } else {
            self.uint_less_than_u32(span + 1)
        };
        lo.wrapping_add(v) as i32
    }

    /// `shuffle(T, buf)`: Fisher-Yates from the end.
    pub fn shuffle<T>(&mut self, buf: &mut [T]) {
        let max = buf.len();
        if max < 2 {
            return;
        }
        for i in 0..max - 1 {
            let j = i + self.uint_less_than_usize(max - i);
            buf.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Zig's own `Xoshiro256` test: the first draws from seed 0.
    #[test]
    fn the_generator_matches_the_published_xoshiro256pp_sequence() {
        let mut r = Random::new(0);
        let want: [u64; 6] = [
            0x53175d61490b23df,
            0x61da6f3dc380d507,
            0x5c0fdf91ec9a7bfc,
            0x02eebf8c3bbe5e1a,
            0x7eca04ebaf4a5eea,
            0x0543c37757f08d9a,
        ];
        for w in want {
            assert_eq!(r.next(), w);
        }
    }
}
