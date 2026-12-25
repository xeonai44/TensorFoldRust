//! A 16-bit FLAC stream of a speech take: STREAMINFO, 4096-sample frames,
//! fixed-predictor subframes, Rice residuals.
//!
//! Port of `zig/src/server/flac.zig` (191 lines). Zig's `std.crypto.hash.Md5`
//! becomes the small RFC 1321 implementation below; no new dependency.

use crate::audio_out::quantize16;

/// Upstream: `block_size` (flac.zig:6).
pub const BLOCK_SIZE: usize = 4096;

/// Big-endian bit packing into a growing byte list.
///
/// Upstream: `Bits` (flac.zig:9).
pub struct Bits {
    pub out: Vec<u8>,
    byte: u8,
    used: u8,
}

impl Bits {
    pub fn new() -> Bits {
        Bits {
            out: Vec::new(),
            byte: 0,
            used: 0,
        }
    }

    /// Upstream: `put` (flac.zig:16).
    pub fn put(&mut self, value: u64, count: u8) {
        let mut left = count;
        while left > 0 {
            let take = left.min(8 - self.used);
            left -= take;
            let part = ((value >> left) & ((1u64 << take) - 1)) as u8;
            self.byte = if take == 8 {
                part
            } else {
                (self.byte << take) | part
            };
            self.used += take;
            if self.used == 8 {
                self.out.push(self.byte);
                self.byte = 0;
                self.used = 0;
            }
        }
    }

    /// Upstream: `zeros` (flac.zig:32).
    pub fn zeros(&mut self, count: u64) {
        let mut left = count;
        while left > 0 {
            let n = left.min(56) as u8;
            self.put(0, n);
            left -= u64::from(n);
        }
    }

    /// Pads the last byte with zero bits.
    ///
    /// Upstream: `flush` (flac.zig:42).
    pub fn flush(&mut self) {
        if self.used > 0 {
            self.put(0, 8 - self.used);
        }
    }
}

impl Default for Bits {
    fn default() -> Bits {
        Bits::new()
    }
}

/// Upstream: `crc8` (flac.zig:50).
pub fn crc8(bytes: &[u8]) -> u8 {
    let mut c: u8 = 0;
    for &b in bytes {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 {
                (c << 1) ^ 0x07
            } else {
                c << 1
            };
        }
    }
    c
}

/// Upstream: `crc16` (flac.zig:60).
pub fn crc16(bytes: &[u8]) -> u16 {
    let mut c: u16 = 0;
    for &b in bytes {
        c ^= u16::from(b) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 {
                (c << 1) ^ 0x8005
            } else {
                c << 1
            };
        }
    }
    c
}

/// The frame header's rate code: a listed rate, else 16 bits of Hz or tens
/// of Hz, else STREAMINFO's (0).
fn rate_code(rate: u32) -> u8 {
    match rate {
        88200 => 1,
        176400 => 2,
        192000 => 3,
        8000 => 4,
        16000 => 5,
        22050 => 6,
        24000 => 7,
        32000 => 8,
        44100 => 9,
        48000 => 10,
        96000 => 11,
        _ => {
            if rate <= 0xFFFF {
                13
            } else if rate % 10 == 0 && rate / 10 <= 0xFFFF {
                14
            } else {
                0
            }
        }
    }
}

/// A frame number in FLAC's UTF-8-like coding, in the fewest bytes (1 to 7
/// for up to 36 bits).
///
/// Upstream: `putNumber` (flac.zig:89).
pub fn put_number(w: &mut Bits, n: u64) {
    if n < 0x80 {
        w.put(n, 8);
        return;
    }
    let mut extra: u8 = 1;
    while (n >> (5 * u64::from(extra) + 6)) != 0 {
        extra += 1;
    }
    let lead = ((0xFF00u16 >> (extra + 1)) & 0xFF) as u8;
    w.put(
        u64::from(lead | (n >> (6 * u64::from(extra))) as u8),
        8,
    );
    let mut i = extra;
    while i > 0 {
        i -= 1;
        w.put(0x80 | ((n >> (6 * u64::from(i))) & 0x3F), 8);
    }
}

/// Upstream: `predict` (flac.zig:102).
pub fn predict(s: &[i16], order: usize, i: usize) -> i64 {
    let at = |j: usize| i64::from(s[j]);
    match order {
        0 => 0,
        1 => at(i - 1),
        2 => 2 * at(i - 1) - at(i - 2),
        3 => 3 * at(i - 1) - 3 * at(i - 2) + at(i - 3),
        4 => {
            4 * at(i - 1) - 6 * at(i - 2) + 4 * at(i - 3) - at(i - 4)
        }
        _ => unreachable!(),
    }
}

fn fold(r: i64) -> u64 {
    if r >= 0 {
        (2 * r) as u64
    } else {
        (-2 * r - 1) as u64
    }
}

/// One channel's subframe: constant, the cheapest fixed order (0-4) and Rice
/// parameter, or verbatim.
fn subframe(w: &mut Bits, s: &[i16]) {
    if s.iter().all(|&x| x == s[0]) {
        w.put(0, 8);
        w.put(u64::from(s[0] as u16), 16);
        return;
    }
    struct Best {
        bits: u64,
        order: usize,
        k: u8,
        fixed: bool,
    }
    let mut best = Best {
        bits: 8 + 16 * s.len() as u64,
        order: 0,
        k: 0,
        fixed: false,
    };
    for order in 0..=4usize.min(s.len() - 1) {
        for k in 0..15u8 {
            let mut bits: u64 = 8 + 16 * order as u64 + 2 + 4 + 4;
            for i in order..s.len() {
                let residual = fold(i64::from(s[i]) - predict(s, order, i));
                bits += (residual >> k) + 1 + u64::from(k);
                if bits >= best.bits {
                    break;
                }
            }
            if bits < best.bits {
                best = Best {
                    bits,
                    order,
                    k,
                    fixed: true,
                };
            }
        }
    }
    if !best.fixed {
        w.put(0b10, 8);
        for &x in s {
            w.put(u64::from(x as u16), 16);
        }
        return;
    }
    w.put(((8 + best.order) as u64) << 1, 8);
    for &x in &s[..best.order] {
        w.put(u64::from(x as u16), 16);
    }
    w.put(0, 6);
    w.put(u64::from(best.k), 4);
    for i in best.order..s.len() {
        let u = fold(i64::from(s[i]) - predict(s, best.order, i));
        w.zeros(u >> best.k);
        w.put(1, 1);
        w.put(u, best.k);
    }
}

/// RFC 1321 MD5, the digest upstream's `std.crypto.hash.Md5` computes.
struct Md5 {
    state: [u32; 4],
    len: u64,
    buf: [u8; 64],
    used: usize,
}

impl Md5 {
    fn new() -> Md5 {
        Md5 {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            len: 0,
            buf: [0; 64],
            used: 0,
        }
    }

    fn update(&mut self, data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        let mut at = 0;
        if self.used > 0 {
            let take = (64 - self.used).min(data.len());
            self.buf[self.used..self.used + take].copy_from_slice(&data[..take]);
            self.used += take;
            at += take;
            if self.used == 64 {
                let block = self.buf;
                self.block(&block);
                self.used = 0;
            }
        }
        while at + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[at..at + 64]);
            self.block(&block);
            at += 64;
        }
        if at < data.len() {
            let rest = data.len() - at;
            self.buf[..rest].copy_from_slice(&data[at..]);
            self.used = rest;
        }
    }

    fn block(&mut self, block: &[u8; 64]) {
        const S: [u32; 64] = [
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
            9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6,
            10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        ];
        let mut m = [0u32; 16];
        for (i, word) in m.iter_mut().enumerate() {
            *word = u32::from_le_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) =
            (self.state[0], self.state[1], self.state[2], self.state[3]);
        for (i, &shift) in S.iter().enumerate() {
            let (f, g) = if i < 16 {
                ((b & c) | (!b & d), i)
            } else if i < 32 {
                ((d & b) | (!d & c), (5 * i + 1) % 16)
            } else if i < 48 {
                (b ^ c ^ d, (3 * i + 5) % 16)
            } else {
                (c ^ (b | !d), (7 * i) % 16)
            };
            let k = (((i + 1) as f64).sin().abs() * 4294967296.0) as u32;
            let f = f.wrapping_add(a).wrapping_add(k).wrapping_add(m[g]);
            let tmp = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(shift));
            a = tmp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }

    fn finish(mut self) -> [u8; 16] {
        let bit_len = self.len.wrapping_mul(8);
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let pad_len = if self.used < 56 {
            56 - self.used
        } else {
            120 - self.used
        };
        let total = pad_len;
        // update() would change len; feed through a raw helper
        let before = self.len;
        self.update(&pad[..pad_len]);
        self.update(&bit_len.to_le_bytes());
        self.len = before;
        let _ = total;
        let mut out = [0u8; 16];
        for (i, word) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

fn md5(data: &[u8]) -> [u8; 16] {
    let mut h = Md5::new();
    h.update(data);
    h.finish()
}

/// The take quantized as the WAV reply quantizes it, each sample on every
/// channel, as a FLAC stream.
///
/// Upstream: `encode` (flac.zig:143).
pub fn encode(take: &[f32], rate: u32, channels: u8) -> Vec<u8> {
    let s: Vec<i16> = take.iter().map(|&x| quantize16(x)).collect();
    let mut md5_input = Vec::with_capacity(s.len() * channels as usize * 2);
    for &q in &s {
        let le = q.to_le_bytes();
        for _ in 0..channels {
            md5_input.extend_from_slice(&le);
        }
    }
    let digest = md5(&md5_input);
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"fLaC\x80\x00\x00\x22");
    let mut w = Bits::new();
    let most: u16 = s.len().clamp(16, BLOCK_SIZE) as u16;
    w.put(u64::from(most), 16);
    w.put(u64::from(most), 16);
    w.put(0, 48);
    w.put(u64::from(rate), 20);
    w.put(u64::from(channels - 1), 3);
    w.put(15, 5);
    w.put(s.len() as u64, 36);
    // The header bits above are whole bytes (16+16+48+20+3+5+36 = 144
    // bits); STREAMINFO's MD5 follows them.
    out.extend_from_slice(&w.out);
    w.out.clear();
    out.extend_from_slice(&digest);
    let mut at = 0usize;
    let mut number: u64 = 0;
    while at < s.len() {
        let n = BLOCK_SIZE.min(s.len() - at);
        let start = out.len();
        let code = rate_code(rate);
        w.put(0x3FFE << 2, 16);
        w.put(if n == BLOCK_SIZE { 12 } else { 7 }, 4);
        w.put(u64::from(code), 4);
        w.put(u64::from(channels - 1), 4);
        w.put(4 << 1, 4);
        put_number(&mut w, number);
        if n != BLOCK_SIZE {
            w.put((n - 1) as u64, 16);
        }
        if code == 13 {
            w.put(u64::from(rate), 16);
        } else if code == 14 {
            w.put(u64::from(rate / 10), 16);
        }
        // The header is byte-aligned after all the fields above.
        out.extend_from_slice(&w.out);
        w.out.clear();
        out.push(crc8(&out[start..]));
        for _ in 0..channels {
            subframe(&mut w, &s[at..at + n]);
        }
        w.flush();
        out.extend_from_slice(&w.out);
        w.out.clear();
        let crc = crc16(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
        at += n;
        number += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl Reader<'_> {
        fn bits(&mut self, count: u8) -> Result<u64, &'static str> {
            let mut v: u64 = 0;
            for _ in 0..count {
                if self.at >= 8 * self.bytes.len() {
                    return Err("short");
                }
                v = (v << 1)
                    | u64::from((self.bytes[self.at / 8] >> (7 - self.at % 8)) & 1);
                self.at += 1;
            }
            Ok(v)
        }

        fn unary(&mut self) -> Result<u64, &'static str> {
            let mut q = 0u64;
            while self.bits(1)? == 0 {
                q += 1;
            }
            Ok(q)
        }

        fn signed(&mut self) -> Result<i16, &'static str> {
            Ok(self.bits(16)? as u16 as i16)
        }

        fn byte(&self) -> usize {
            assert_eq!(self.at % 8, 0);
            self.at / 8
        }
    }

    struct Decoded {
        rate: u32,
        channels: u8,
        samples: Vec<i16>,
    }

    fn decode(bytes: &[u8]) -> Result<Decoded, &'static str> {
        if bytes.len() < 42 || &bytes[0..8] != b"fLaC\x80\x00\x00\x22" {
            return Err("magic");
        }
        let mut r = Reader {
            bytes,
            at: 8 * 8,
        };
        let smallest = r.bits(16)?;
        let largest = r.bits(16)?;
        let _ = r.bits(48)?;
        let rate = r.bits(20)? as u32;
        let channels = (r.bits(3)? + 1) as u8;
        if r.bits(5)? != 15 {
            return Err("bits");
        }
        let total = r.bits(36)? as usize;
        let digest = &bytes[r.byte()..][..16];
        r.at += 16 * 8;
        let mut out = vec![0i16; total * channels as usize];
        let mut block = vec![0i16; BLOCK_SIZE];
        let mut done = 0usize;
        let mut number = 0u64;
        while r.byte() < bytes.len() {
            let start = r.byte();
            if r.bits(16)? != 0xFFF8 {
                return Err("sync");
            }
            let size_code = r.bits(4)?;
            let rate_code = r.bits(4)?;
            if r.bits(4)? != u64::from(channels - 1) || r.bits(4)? != 8 {
                return Err("frame");
            }
            let lead_byte = bytes[r.byte()];
            let length: usize = if lead_byte < 0x80 {
                1
            } else {
                (!lead_byte).leading_zeros() as usize
            };
            let mut got: u64 = r.bits(8)?
                & if length == 1 {
                    0x7F
                } else {
                    0xFFu64 >> (length + 1)
                };
            for _ in 1..length {
                let next = r.bits(8)?;
                if next & 0xC0 != 0x80 {
                    return Err("number");
                }
                got = (got << 6) | (next & 0x3F);
            }
            let shortest: usize = if got < 0x80 {
                1
            } else if got < 0x800 {
                2
            } else if got < 0x10000 {
                3
            } else if got < 0x200000 {
                4
            } else {
                5
            };
            if got != number || length != shortest {
                return Err("number2");
            }
            let n: usize = match size_code {
                12 => BLOCK_SIZE,
                7 => (r.bits(16)? + 1) as usize,
                _ => return Err("size"),
            };
            if rate_code == 13 || rate_code == 14 {
                let _ = r.bits(16)?;
            }
            if r.bits(8)? != u64::from(crc8(&bytes[start..r.byte() - 1])) {
                return Err("crc8");
            }
            for c in 0..channels as usize {
                let head = r.bits(8)?;
                let kind = head >> 1;
                let s = &mut block[..n];
                if kind == 0 {
                    s.fill(r.signed()?);
                } else if kind == 1 {
                    for x in s.iter_mut() {
                        *x = r.signed()?;
                    }
                } else if (8..=12).contains(&kind) {
                    let order = (kind - 8) as usize;
                    for x in s[..order].iter_mut() {
                        *x = r.signed()?;
                    }
                    if r.bits(6)? != 0 {
                        return Err("residual");
                    }
                    let k = r.bits(4)? as u8;
                    for i in order..n {
                        let u = (r.unary()? << k) | r.bits(k)?;
                        let residual: i64 = if u & 1 == 0 {
                            (u >> 1) as i64
                        } else {
                            -((u >> 1) as i64) - 1
                        };
                        s[i] = (predict(s, order, i) + residual) as i16;
                    }
                } else {
                    return Err("subframe");
                }
                for (i, &x) in s.iter().enumerate() {
                    out[(done + i) * channels as usize + c] = x;
                }
            }
            r.at = r.at.div_ceil(8) * 8;
            if r.bits(16)? != u64::from(crc16(&bytes[start..r.byte() - 2])) {
                return Err("crc16");
            }
            if n != BLOCK_SIZE && done + n != total {
                return Err("frame2");
            }
            if (n < smallest as usize && done + n != total) || n > largest as usize {
                return Err("range");
            }
            done += n;
            number += 1;
        }
        if done != total {
            return Err("total");
        }
        let mut md5_input = Vec::with_capacity(out.len() * 2);
        for &q in &out {
            md5_input.extend_from_slice(&q.to_le_bytes());
        }
        if md5(&md5_input) != digest {
            return Err("md5");
        }
        Ok(Decoded {
            rate,
            channels,
            samples: out,
        })
    }

    fn expect_round_trip(take: &[f32], rate: u32, channels: u8) {
        let bytes = encode(take, rate, channels);
        let got = decode(&bytes).expect("decodes");
        assert_eq!(rate, got.rate);
        assert_eq!(channels, got.channels);
        assert_eq!(take.len() * channels as usize, got.samples.len());
        for (i, &x) in take.iter().enumerate() {
            for c in 0..channels as usize {
                assert_eq!(quantize16(x), got.samples[i * channels as usize + c]);
            }
        }
    }

    /// Upstream: `flac_test.zig:118  test "flac: silence, a tone, full-scale
    /// square waves and noise decode to the WAV reply's samples"`.
    #[test]
    fn silence_a_tone_square_waves_and_noise_decode_to_the_wav_replies_samples() {
        let len = 3 * BLOCK_SIZE + 917;
        let mut rng = 7u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 33) as f32) / (u32::MAX as f32)
        };
        let take: Vec<f32> = (0..len)
            .map(|i| match i / 3000 {
                0 => if i < 700 {
                    0.0
                } else {
                    (0.7 * (0.05 * i as f64).sin()) as f32
                },
                1 => if i % 2 == 0 { 1.0 } else { -1.0 },
                2 => next() * 2.0 - 1.0,
                _ => (0.3 * (0.001 * i as f64).sin()) as f32,
            })
            .collect();
        for channels in [1u8, 2] {
            for rate in [44100u32, 22050, 11025, 192000] {
                expect_round_trip(&take, rate, channels);
            }
        }
        expect_round_trip(&take[..1], 24000, 1);
        expect_round_trip(&take[..15], 24000, 2);
        expect_round_trip(&take[..BLOCK_SIZE], 48000, 1);
        expect_round_trip(&take[..0], 44100, 1);
        // MD5 sanity (RFC 1321 test vector).
        assert_eq!(md5(b"abc"), [0x90, 0x01, 0x50, 0x98, 0x3c, 0xd2, 0x4f, 0xb0, 0xd6, 0x96, 0x3f, 0x7d, 0x28, 0xe1, 0x7f, 0x72]);
    }

    /// Upstream: `flac_test.zig:151  test "flac: frame numbers take the
    /// fewest bytes, as UTF-8 would"`.
    #[test]
    fn frame_numbers_take_the_fewest_bytes_as_utf8_would() {
        let cases: [(u64, &[u8]); 8] = [
            (0x7F, b"\x7F"),
            (0x80, b"\xC2\x80"),
            (0x7FF, b"\xDF\xBF"),
            (0x800, b"\xE0\xA0\x80"),
            (0xFFFF, b"\xEF\xBF\xBF"),
            (0x10000, b"\xF0\x90\x80\x80"),
            (0x3FFFFFF, b"\xFB\xBF\xBF\xBF\xBF"),
            ((1 << 36) - 1, b"\xFE\xBF\xBF\xBF\xBF\xBF\xBF"),
        ];
        for (n, want) in cases {
            let mut w = Bits::new();
            put_number(&mut w, n);
            assert_eq!(w.out, want);
        }
    }

    /// Upstream: `flac_test.zig:170  test "flac: a 30-second take at 44.1 kHz
    /// needs frame numbers past 0x7FF and still decodes"`.
    #[test]
    fn a_take_needing_frame_numbers_past_0x7ff_still_decodes() {
        let take: Vec<f32> = (0..0x801 * BLOCK_SIZE)
            .map(|i| (0.25 * (0.01 * i as f64).sin()) as f32)
            .collect();
        expect_round_trip(&take, 44100, 1);
    }
}
