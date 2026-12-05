//! Zig's Wyhash (the `std.hash.Wyhash` upstream compiles with), byte-exact —
//! the cluster exchanges model identities hashed by the two Macs, so the
//! port must produce the same digests as the Zig engine.
//!
//! Ported from `zig/lib/std/hash/wyhash.zig` (Wyhash v4.2 final, the variant
//! in Zig's standard library): same secret, same rounds, same the-last-16-
//! bytes rule. Zig's own test vectors (the wyhash reference vectors) and its
//! iterative-vs-one-shot equivalence pin the port.

/// The Wyhash state. Upstream: `std.hash.Wyhash` — `init`, `update`, `final`
/// and the one-shot `hash`, all byte-exact.
#[derive(Clone)]
pub struct Wyhash {
    a: u64,
    b: u64,
    state: [u64; 3],
    total_len: usize,
    buf: [u8; 48],
    buf_len: usize,
}

const SECRET: [u64; 4] = [
    0xa076_1d64_78bd_642f,
    0xe703_7ed1_a0b4_28db,
    0x8ebc_6af0_9c88_c6e3,
    0x5899_65cc_7537_4cc3,
];

/// Upstream: `read(bytes, data)` — a little-endian integer load.
fn read(data: &[u8], bytes: usize) -> u64 {
    debug_assert!(bytes <= 8);
    let mut v: u64 = 0;
    for (i, b) in data[..bytes].iter().enumerate() {
        v |= (*b as u64) << (8 * i);
    }
    v
}

/// Upstream: `mum(a, b)` — the 64x64 to two 64s multiply.
fn mum(a: &mut u64, b: &mut u64) {
    let x = (*a as u128) * (*b as u128);
    *a = x as u64;
    *b = (x >> 64) as u64;
}

/// Upstream: `mix(a, b)`.
fn mix(mut a: u64, mut b: u64) -> u64 {
    mum(&mut a, &mut b);
    a ^ b
}

impl Wyhash {
    /// Upstream: `init(seed)`.
    pub fn init(seed: u64) -> Wyhash {
        let s0 = seed ^ mix(seed ^ SECRET[0], SECRET[1]);
        Wyhash {
            a: 0,
            b: 0,
            state: [s0, s0, s0],
            total_len: 0,
            buf: [0; 48],
            buf_len: 0,
        }
    }

    /// Upstream: `update` — subtly different from other hash functions': a
    /// last full 48-byte block must be run through `final1` when the stream
    /// ends exactly at a 48-byte boundary, so the buffer keeps the last
    /// sixteen bytes of the whole stream reachable.
    pub fn update(&mut self, input: &[u8]) {
        self.total_len += input.len();

        if input.len() <= 48 - self.buf_len {
            self.buf[self.buf_len..self.buf_len + input.len()].copy_from_slice(input);
            self.buf_len += input.len();
            return;
        }

        let mut i: usize = 0;

        if self.buf_len > 0 {
            i = 48 - self.buf_len;
            self.buf[self.buf_len..48].copy_from_slice(&input[..i]);
            let block = self.buf;
            self.round(&block);
            self.buf_len = 0;
        }

        while i + 48 < input.len() {
            let block: &[u8; 48] = input[i..i + 48].try_into().unwrap();
            self.round(block);
            i += 48;
        }

        let remaining = &input[i..];
        if remaining.len() < 16 && i >= 48 {
            let rem = 16 - remaining.len();
            self.buf[48 - rem..48].copy_from_slice(&input[i - rem..i]);
        }
        self.buf[..remaining.len()].copy_from_slice(remaining);
        self.buf_len = remaining.len();
    }

    /// Upstream: `final` — idempotent (a shallow copy carries the state).
    pub fn final_(&self) -> u64 {
        let input = &self.buf[..self.buf_len];
        let mut end = Wyhash {
            a: self.a,
            b: self.b,
            state: self.state,
            total_len: self.total_len,
            buf: [0; 48],
            buf_len: 0,
        };

        if self.total_len <= 16 {
            end.small_key(input);
        } else {
            let mut offset: usize = 0;
            let mut scratch = [0u8; 16];
            let input: &[u8] = if self.buf_len < 16 {
                let rem = 16 - self.buf_len;
                scratch[..rem].copy_from_slice(&self.buf[48 - rem..48]);
                scratch[rem..16].copy_from_slice(&self.buf[..self.buf_len]);
                &scratch
            } else {
                input
            };
            if self.buf_len < 16 {
                offset = 16 - self.buf_len;
            }
            end.final0();
            end.final1(input, offset);
        }

        end.final2()
    }

    /// Upstream: `smallKey` (≤16 bytes).
    fn small_key(&mut self, input: &[u8]) {
        debug_assert!(input.len() <= 16);
        if input.len() >= 4 {
            let end = input.len() - 4;
            let quarter = (input.len() >> 3) << 2;
            self.a = (read(&input[..4], 4) << 32) | read(&input[quarter..], 4);
            self.b = (read(&input[end..], 4) << 32) | read(&input[end - quarter..], 4);
        } else if !input.is_empty() {
            self.a = ((input[0] as u64) << 16) | ((input[input.len() >> 1] as u64) << 8) | input[input.len() - 1] as u64;
            self.b = 0;
        } else {
            self.a = 0;
            self.b = 0;
        }
    }

    /// Upstream: `round` — one 48-byte block through the three states.
    fn round(&mut self, input: &[u8; 48]) {
        for i in 0..3 {
            let a = read(&input[8 * (2 * i)..], 8);
            let b = read(&input[8 * (2 * i + 1)..], 8);
            self.state[i] = mix(a ^ SECRET[i + 1], b ^ self.state[i]);
        }
    }

    /// Upstream: `final0`.
    fn final0(&mut self) {
        self.state[0] ^= self.state[1] ^ self.state[2];
    }

    /// Upstream: `final1(input_lb, start_pos)` — the last sixteen bytes stay
    /// for the `a`/`b` reads; `input_lb` is at least sixteen long.
    fn final1(&mut self, input_lb: &[u8], start_pos: usize) {
        debug_assert!(input_lb.len() >= 16);
        debug_assert!(input_lb.len() - start_pos <= 48);
        let input = &input_lb[start_pos..];

        let mut i: usize = 0;
        while i + 16 < input.len() {
            self.state[0] = mix(
                read(&input[i..], 8) ^ SECRET[1],
                read(&input[i + 8..], 8) ^ self.state[0],
            );
            i += 16;
        }

        self.a = read(&input_lb[input_lb.len() - 16..], 8);
        self.b = read(&input_lb[input_lb.len() - 8..], 8);
    }

    /// Upstream: `final2`.
    fn final2(&mut self) -> u64 {
        self.a ^= SECRET[1];
        self.b ^= self.state[0];
        mum(&mut self.a, &mut self.b);
        mix(self.a ^ SECRET[0] ^ self.total_len as u64, self.b ^ SECRET[1])
    }

    /// Upstream: `hash(seed, input)` — the one-shot.
    pub fn hash(seed: u64, input: &[u8]) -> u64 {
        let mut self_ = Wyhash::init(seed);

        if input.len() <= 16 {
            self_.small_key(input);
        } else {
            let mut i: usize = 0;
            if input.len() >= 48 {
                while i + 48 < input.len() {
                    let block: &[u8; 48] = input[i..i + 48].try_into().unwrap();
                    self_.round(block);
                    i += 48;
                }
                self_.final0();
            }
            self_.final1(input, i);
        }

        self_.total_len = input.len();
        self_.final2()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `wyhash.zig` "test vectors" — the wyhash reference vectors.
    #[test]
    fn test_vectors() {
        let vectors: &[(u64, u64, &str)] = &[
            (0, 0x0409_638e_e2bd_e459, ""),
            (1, 0xa841_2d09_1b5f_e0a9, "a"),
            (2, 0x32dd_92e4_b291_5153, "abc"),
            (3, 0x8619_1240_89a3_a16b, "message digest"),
            (4, 0x7a43_afb6_1d7f_5f40, "abcdefghijklmnopqrstuvwxyz"),
            (
                5,
                0xff42_329b_90e5_0d58,
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
            ),
            (
                6,
                0xc39c_ab13_b115_aad3,
                "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
            ),
        ];
        for &(seed, expected, input) in vectors {
            assert_eq!(expected, Wyhash::hash(seed, input.as_bytes()), "seed {seed}");
        }
    }

    /// Upstream: `wyhash.zig` "iterative maintains last sixteen".
    #[test]
    fn iterative_maintains_last_sixteen() {
        let mut input: Vec<u8> = vec![b'Z'; 48];
        input.extend_from_slice(b"01234567890abcdefg");
        let seed = 0;

        for i in 0..17 {
            let payload = &input[..input.len() - i];
            let non_iterative_hash = Wyhash::hash(seed, payload);

            let mut wh = Wyhash::init(seed);
            wh.update(payload);
            let iterative_hash = wh.final_();

            assert_eq!(non_iterative_hash, iterative_hash, "i {i}");
        }
    }

    /// The port's own pin of the multi-update path (`modelHash` streams the
    /// config bytes then the index file): every split of a stream must agree
    /// with the one-shot over the concatenation, across the 4/16/48-boundary
    /// lengths.
    #[test]
    fn every_split_agrees_with_the_one_shot() {
        let lens = [0usize, 1, 3, 4, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 112];
        let alphabet: Vec<u8> = (0..112u8)
            .map(|b| b.wrapping_mul(37).wrapping_add(11))
            .collect();
        for a in lens {
            for b in lens {
                let stream: Vec<u8> = [&alphabet[..a], &alphabet[..b]].concat();
                let seed = 0x0047_4c4d;
                let want = Wyhash::hash(seed, &stream);
                let mut h = Wyhash::init(seed);
                h.update(&alphabet[..a]);
                h.update(&alphabet[..b]);
                assert_eq!(want, h.final_(), "split {a}+{b}");
                // and a final() over more bytes must not disturb the state
                let mut h2 = Wyhash::init(seed);
                h2.update(&alphabet[..a]);
                let first = h2.final_();
                assert_eq!(first, Wyhash::hash(seed, &alphabet[..a]), "one-part {a}");
            }
        }
    }
}
