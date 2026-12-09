//! XXH64 from the public xxHash specification: EXLR8's per-half and
//! per-block checksums (seed 0).
//!
//! Port of `zig/src/core/xxhash64.zig` (106 lines).

const P1: u64 = 0x9E3779B185EBCA87;
const P2: u64 = 0xC2B2AE3D27D4EB4F;
const P3: u64 = 0x165667B19E3779F9;
const P4: u64 = 0x85EBCA77C2B2AE63;
const P5: u64 = 0x27D4EB2F165667C5;

fn round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(P2))
        .rotate_left(31)
        .wrapping_mul(P1)
}

fn merge(acc: u64, v: u64) -> u64 {
    (acc ^ round(0, v)).wrapping_mul(P1).wrapping_add(P4)
}

fn stripe(v: &mut [u64; 4], s: &[u8]) {
    for (i, slot) in v.iter_mut().enumerate() {
        let lane = u64::from_le_bytes(s[i * 8..][..8].try_into().expect("8 bytes"));
        *slot = round(*slot, lane);
    }
}

/// A streaming hash: update with any split of the input gives the one-shot
/// value (upstream xxhash64.zig:16 Hasher).
#[derive(Clone, Debug)]
pub struct Hasher {
    v: [u64; 4],
    seed: u64,
    buf: [u8; 32],
    held: usize,
    total: u64,
}

impl Hasher {
    pub fn init(seed: u64) -> Hasher {
        Hasher {
            v: [
                seed.wrapping_add(P1).wrapping_add(P2),
                seed.wrapping_add(P2),
                seed,
                seed.wrapping_sub(P1),
            ],
            seed,
            buf: [0; 32],
            held: 0,
            total: 0,
        }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        let mut input = bytes;
        self.total = self.total.wrapping_add(input.len() as u64);
        if self.held > 0 {
            let take = (32 - self.held).min(input.len());
            self.buf[self.held..][..take].copy_from_slice(&input[..take]);
            self.held += take;
            input = &input[take..];
            if self.held < 32 {
                return;
            }
            stripe(&mut self.v, &self.buf);
            self.held = 0;
        }
        while input.len() >= 32 {
            stripe(&mut self.v, &input[..32]);
            input = &input[32..];
        }
        self.buf[..input.len()].copy_from_slice(input);
        self.held = input.len();
    }

    pub fn final_(&self) -> u64 {
        let mut acc: u64 = if self.total >= 32 {
            self.v[0].rotate_left(1)
                .wrapping_add(self.v[1].rotate_left(7))
                .wrapping_add(self.v[2].rotate_left(12))
                .wrapping_add(self.v[3].rotate_left(18))
        } else {
            self.seed.wrapping_add(P5)
        };
        if self.total >= 32 {
            for v in self.v {
                acc = merge(acc, v);
            }
        }
        acc = acc.wrapping_add(self.total);
        let mut tail: &[u8] = &self.buf[..self.held];
        while tail.len() >= 8 {
            acc ^= round(0, u64::from_le_bytes(tail[..8].try_into().expect("8 bytes")));
            acc = acc.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
            tail = &tail[8..];
        }
        if tail.len() >= 4 {
            acc ^= (u32::from_le_bytes(tail[..4].try_into().expect("4 bytes")) as u64).wrapping_mul(P1);
            acc = acc.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
            tail = &tail[4..];
        }
        for b in tail {
            acc ^= (*b as u64).wrapping_mul(P5);
            acc = acc.rotate_left(11).wrapping_mul(P1);
        }
        acc ^= acc >> 33;
        acc = acc.wrapping_mul(P2);
        acc ^= acc >> 29;
        acc = acc.wrapping_mul(P3);
        acc ^ (acc >> 32)
    }
}

/// The one-shot hash.
pub fn hash(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = Hasher::init(seed);
    h.update(bytes);
    h.final_()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_empty_input_is_the_specs_value_and_every_split_agrees() {
        // upstream xxhash64.zig:96's test (its Zig-std oracle becomes the
        // streaming-vs-one-shot property here, the empty vector being the
        // spec's fixed value)
        assert_eq!(hash(0, b""), 0xEF46DB3751D8E999);
        let data: [u8; 300] = std::array::from_fn(|i| (i.wrapping_mul(31).wrapping_add(7)) as u8);
        for n in 0..data.len() {
            for seed in [0u64, 1, 0x9E3779B97F4A7C15] {
                let want = hash(seed, &data[..n]);
                let mut h = Hasher::init(seed);
                let mut at: usize = 0;
                let mut step: usize = 1;
                while at < n {
                    let take = step.min(n - at);
                    h.update(&data[at..][..take]);
                    at += take;
                    step = step % 37 + 3;
                }
                assert_eq!(h.final_(), want, "n {n} seed {seed}");
            }
        }
    }

    #[test]
    fn the_streaming_value_equals_a_second_independent_implementation() {
        // the port's cross-check: the same algorithm written as the spec's
        // one-shot over the concatenation (the length-encoded tail)
        fn spec(seed: u64, input: &[u8]) -> u64 {
            let mut v: [u64; 4] = [
                seed.wrapping_add(P1).wrapping_add(P2),
                seed.wrapping_add(P2),
                seed,
                seed.wrapping_sub(P1),
            ];
            let mut at = 0;
            while at + 32 <= input.len() {
                for (i, slot) in v.iter_mut().enumerate() {
                    *slot = round(*slot, u64::from_le_bytes(input[at + i * 8..][..8].try_into().unwrap()));
                }
                at += 32;
            }
            let mut acc = if input.len() >= 32 {
                v[0].rotate_left(1)
                    .wrapping_add(v[1].rotate_left(7))
                    .wrapping_add(v[2].rotate_left(12))
                    .wrapping_add(v[3].rotate_left(18))
            } else {
                seed.wrapping_add(P5)
            };
            if input.len() >= 32 {
                for x in v {
                    acc = merge(acc, x);
                }
            }
            acc = acc.wrapping_add(input.len() as u64);
            let mut tail = &input[at..];
            while tail.len() >= 8 {
                acc ^= round(0, u64::from_le_bytes(tail[..8].try_into().unwrap()));
                acc = acc.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
                tail = &tail[8..];
            }
            if tail.len() >= 4 {
                acc ^= (u32::from_le_bytes(tail[..4].try_into().unwrap()) as u64).wrapping_mul(P1);
                acc = acc.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
                tail = &tail[4..];
            }
            for b in tail {
                acc ^= (*b as u64).wrapping_mul(P5);
                acc = acc.rotate_left(11).wrapping_mul(P1);
            }
            acc ^= acc >> 33;
            acc = acc.wrapping_mul(P2);
            acc ^= acc >> 29;
            acc = acc.wrapping_mul(P3);
            acc ^ (acc >> 32)
        }
        let data: Vec<u8> = (0..500).map(|i| (i * 7 + 3) as u8).collect();
        for n in [0usize, 1, 7, 8, 15, 31, 32, 33, 100, 500] {
            assert_eq!(hash(42, &data[..n]), spec(42, &data[..n]), "n {n}");
        }
    }
}
