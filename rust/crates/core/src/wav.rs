//! WAV in and out for the codec; reference clips resample through
//! `core/audio.zig`.
//!
//! Port of `zig/src/core/wav.zig` (143 lines) with its four inline walks
//! (`:104`, `:116`, `:127`, `:135`). The general RIFF reader accepts PCM
//! 8/16/24/32-bit and IEEE float32 at any channel count (averaged to mono);
//! `encode16`/`header`/`pcm16` write the 16-bit mono form.
//!
//! Labelled adaptations: Zig's slice allocator is gone (owned `Vec`/`Audio`),
//! `header` accepts any `&mut [u8]` whose first 44 bytes are written, and
//! `wav.zig`'s inferred error set is one `Error` enum (`NotWav`, `BadWav`,
//! `UnsupportedWav`).

/// Mono samples and their rate.
///
/// Upstream: `wav.zig:4  pub const Audio`.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub rate: u32,
    /// Mono.
    pub samples: Vec<f32>,
}

impl Audio {
    /// Upstream: `wav.zig:8  pub fn deinit` (Rust drops the owned samples).
    pub fn deinit(self) {}
}

/// Why a WAV could not be parsed.
///
/// Upstream: `wav.zig:14  pub fn parse`'s inferred error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotWav,
    BadWav,
    UnsupportedWav,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotWav => "NotWav",
            Error::BadWav => "BadWav",
            Error::UnsupportedWav => "UnsupportedWav",
        })
    }
}

impl std::error::Error for Error {}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn i16_at(b: &[u8], at: usize) -> i16 {
    i16::from_le_bytes([b[at], b[at + 1]])
}

fn i24_at(b: &[u8], at: usize) -> i32 {
    let raw = u32::from(b[at]) | (u32::from(b[at + 1]) << 8) | (u32::from(b[at + 2]) << 16);
    // sign-extend the 24-bit two's-complement value
    ((raw << 8) as i32) >> 8
}

fn i32_at(b: &[u8], at: usize) -> i32 {
    i32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// RIFF WAVE: PCM 8 / 16 / 24 / 32-bit or IEEE float32, any channel count
/// (averaged to mono).
///
/// Upstream: `wav.zig:14  pub fn parse`.
///
/// # Errors
/// [`Error::NotWav`] for a non-RIFF/WAVE header, [`Error::BadWav`] for a
/// short/missing `fmt `/`data`, zero channels or rate, or malformed lengths,
/// and [`Error::UnsupportedWav`] for any other encoding.
pub fn parse(bytes: &[u8]) -> Result<Audio, Error> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::NotWav);
    }
    let mut at: usize = 12;
    let mut fmt_tag: u16 = 0;
    let mut channels: u16 = 0;
    let mut rate: u32 = 0;
    let mut bits: u16 = 0;
    let mut data: Option<&[u8]> = None;
    while at <= bytes.len().saturating_sub(8) {
        let id = &bytes[at..][..4];
        let len = u32_at(bytes, at + 4) as usize;
        let body_start = at + 8;
        // Bounded by the available bytes; saturating so a huge declared
        // length can never overflow the RIFF advance.
        let body_end = body_start.saturating_add(len).min(bytes.len());
        let body = &bytes[body_start..body_end];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err(Error::BadWav);
            }
            fmt_tag = u16_at(body, 0);
            channels = u16_at(body, 2);
            rate = u32_at(body, 4);
            bits = u16_at(body, 14);
            // extensible
            if fmt_tag == 0xFFFE && body.len() >= 26 {
                fmt_tag = u16_at(body, 24);
            }
        } else if id == b"data" {
            data = Some(body);
        }
        at = body_start.saturating_add(len).saturating_add(len & 1);
    }
    let d = data.ok_or(Error::BadWav)?;
    if channels == 0 || rate == 0 {
        return Err(Error::BadWav);
    }
    let bps: usize = usize::from(bits / 8);
    if !((fmt_tag == 1 && matches!(bits, 8 | 16 | 24 | 32)) || (fmt_tag == 3 && bits == 32)) {
        return Err(Error::UnsupportedWav);
    }
    let channels = usize::from(channels);
    let frames = d.len() / (bps * channels);
    let mut out = Vec::with_capacity(frames);
    for i in 0..frames {
        let mut sum: f32 = 0.0;
        for c in 0..channels {
            let p = &d[(i * channels + c) * bps..];
            let v: f32 = if fmt_tag == 3 {
                f32::from_bits(u32_at(p, 0))
            } else {
                match bits {
                    8 => (f32::from(p[0]) - 128.0) / 128.0,
                    16 => f32::from(i16_at(p, 0)) / 32768.0,
                    24 => i24_at(p, 0) as f32 / 8388608.0,
                    _ => i32_at(p, 0) as f32 / 2147483648.0,
                }
            };
            sum += v;
        }
        out.push(sum / channels as f32);
    }
    Ok(Audio { rate, samples: out })
}

/// 16-bit PCM mono: `round(clamp(x, -1, 1) * 32767)` (the oracle's
/// `write_wav`).
///
/// Upstream: `wav.zig:66  pub fn encode16`.
pub fn encode16(samples: &[f32], rate: u32) -> Vec<u8> {
    let mut out = vec![0u8; 44 + samples.len() * 2];
    header(&mut out[..44], rate, samples.len());
    pcm16(samples, &mut out[44..]);
    out
}

/// A 16-bit mono header for `n` samples (streaming writers patch the sizes at
/// the end; `n = 0x7FFFFFF0` for unknown).
///
/// Upstream: `wav.zig:78  pub fn header`.
pub fn header(h: &mut [u8], rate: u32, n: usize) {
    let h = &mut h[..44];
    const MAX_DATA: usize = 0xFFFF_FFF0;
    let data_len = n.saturating_mul(2).min(MAX_DATA) as u32;
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(data_len.wrapping_add(36)).to_le_bytes());
    h[8..16].copy_from_slice(b"WAVEfmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes());
    h[22..24].copy_from_slice(&1u16.to_le_bytes());
    h[24..28].copy_from_slice(&rate.to_le_bytes());
    h[28..32].copy_from_slice(&rate.wrapping_mul(2).to_le_bytes());
    h[32..34].copy_from_slice(&2u16.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_len.to_le_bytes());
}

/// Upstream: `wav.zig:94  pub fn pcm16`.
///
/// # Panics
/// If `out` is shorter than `2 * samples.len()`.
pub fn pcm16(samples: &[f32], out: &mut [u8]) {
    for (i, &s) in samples.iter().enumerate() {
        let v: i16 = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out[2 * i..][..2].copy_from_slice(&v.to_le_bytes());
    }
}

/// `torchaudio.functional.resample(x, from, to)` for a float32 waveform,
/// shared with the speech route (`core/audio.zig`).
///
/// Upstream: `wav.zig:102  pub const resample`.
pub use crate::audio::resample;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `wav.zig:104  test "a written 16-bit WAV parses back to its
    /// samples, clamped and rounded"`.
    #[test]
    fn a_written_16_bit_wav_parses_back_clamped_and_rounded() {
        let x = [0.0f32, 0.5, -0.5, 1.5, -2.0, 1.0 / 32767.0];
        let bytes = encode16(&x, 22050);
        let a = parse(&bytes).expect("parsed");
        assert_eq!(22050, a.rate);
        let want = [0i16, 16384, -16384, 32767, -32767, 1];
        assert_eq!(want.len(), a.samples.len());
        for (&s, &w) in a.samples.iter().zip(want.iter()) {
            assert_eq!(f32::from(w) / 32768.0, s);
        }
    }

    /// Upstream: `wav.zig:116  test "resampling keeps torchaudio's output
    /// length and a constant signal's level"`.
    #[test]
    fn resampling_keeps_torchaudios_length_and_constant_level() {
        let x = vec![0.25f32; 2400];
        let y = resample(&x, 24000, 44100);
        assert_eq!(4410, y.len());
        for &v in &y[200..y.len() - 200] {
            assert!((v - 0.25).abs() < 2e-3, "{v}");
        }
    }

    /// Upstream: `wav.zig:127  test "voice WAV: a huge trailing chunk cannot
    /// overflow the RIFF advance"`.
    #[test]
    fn huge_trailing_chunk_cannot_overflow_the_riff_advance() {
        let mut bytes = [0u8; 44];
        header(&mut bytes, 44100, 0);
        bytes[36..40].copy_from_slice(b"JUNK");
        bytes[40..44].copy_from_slice(&0xFFFF_FFF8u32.to_le_bytes());
        assert_eq!(Err(Error::BadWav), parse(&bytes));
    }

    /// Upstream: `wav.zig:135  test "voice WAV: a truncated maximal data
    /// chunk is bounded by the available bytes"`.
    #[test]
    fn truncated_maximal_data_chunk_is_bounded_by_available_bytes() {
        let mut bytes = [0u8; 46];
        header(&mut bytes[..44], 44100, 1);
        bytes[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let audio = parse(&bytes).expect("parsed");
        assert_eq!(1, audio.samples.len());
        assert_eq!(0.0, audio.samples[0]);
    }

    /// Port-added: every accepted encoding, stereo averaging, WAVE_FORMAT_
    /// EXTENSIBLE overrides, and malformed/unsupported refusals.
    #[test]
    fn parses_all_encodings_channels_and_refusals() {
        fn riff(fmt_tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
            let mut b = vec![0u8; 44];
            header(&mut b[..44], rate, data.len() / 2);
            b[20..22].copy_from_slice(&fmt_tag.to_le_bytes());
            b[22..24].copy_from_slice(&channels.to_le_bytes());
            b[34..36].copy_from_slice(&bits.to_le_bytes());
            b[40..44].copy_from_slice(&(data.len() as u32).to_le_bytes());
            b.extend_from_slice(data);
            b
        }
        // 8-bit unsigned: (v - 128) / 128
        let a = parse(&riff(1, 1, 8000, 8, &[0, 128, 255])).expect("pcm8");
        assert_eq!(vec![-1.0, 0.0, 127.0 / 128.0], a.samples);
        // 16-bit stereo averaged
        let mut data = Vec::new();
        data.extend_from_slice(&(-32768i16).to_le_bytes());
        data.extend_from_slice(&32767i16.to_le_bytes());
        let a = parse(&riff(1, 2, 8000, 16, &data)).expect("stereo");
        assert_eq!(1, a.samples.len());
        assert_eq!(
            (-32768.0f32 / 32768.0 + 32767.0 / 32768.0) / 2.0,
            a.samples[0]
        );
        // 24-bit signed extremes
        let a = parse(&riff(1, 1, 8000, 24, &[0x00, 0x00, 0x80, 0xFF, 0xFF, 0x7F])).expect("pcm24");
        assert_eq!(vec![-1.0, 8388607.0 / 8388608.0], a.samples);
        // 32-bit PCM and float32
        let a = parse(&riff(1, 1, 8000, 32, &i32::MIN.to_le_bytes())).expect("pcm32");
        assert_eq!(vec![-1.0], a.samples);
        let a = parse(&riff(3, 1, 8000, 32, &0.75f32.to_le_bytes())).expect("float32");
        assert_eq!(vec![0.75], a.samples);
        // extensible fmt chunk (40 bytes) whose subformat is PCM16
        let mut ext = Vec::new();
        ext.extend_from_slice(b"RIFF");
        ext.extend_from_slice(&(4u32 + 8 + 40 + 8 + 2).to_le_bytes());
        ext.extend_from_slice(b"WAVE");
        ext.extend_from_slice(b"fmt ");
        ext.extend_from_slice(&40u32.to_le_bytes());
        let mut fmt = [0u8; 40];
        fmt[0..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
        fmt[2..4].copy_from_slice(&1u16.to_le_bytes());
        fmt[4..8].copy_from_slice(&8000u32.to_le_bytes());
        fmt[14..16].copy_from_slice(&16u16.to_le_bytes());
        fmt[24..26].copy_from_slice(&1u16.to_le_bytes());
        ext.extend_from_slice(&fmt);
        ext.extend_from_slice(b"data");
        ext.extend_from_slice(&2u32.to_le_bytes());
        ext.extend_from_slice(&16384i16.to_le_bytes());
        let a = parse(&ext).expect("extensible");
        assert_eq!(vec![0.5], a.samples);
        // refusals
        assert_eq!(Err(Error::NotWav), parse(b"not a wav file"));
        assert_eq!(Err(Error::NotWav), parse(&[0u8; 12][..12]));
        assert_eq!(Err(Error::BadWav), parse(&riff(1, 1, 8000, 16, &[])[..40]));
        assert_eq!(Err(Error::BadWav), parse(&riff(1, 0, 8000, 16, &[0, 0])));
        assert_eq!(Err(Error::BadWav), parse(&riff(1, 1, 0, 16, &[0, 0])));
        assert_eq!(
            Err(Error::UnsupportedWav),
            parse(&riff(1, 1, 8000, 12, &[0, 0]))
        );
        assert_eq!(
            Err(Error::UnsupportedWav),
            parse(&riff(2, 1, 8000, 16, &[0, 0]))
        );
    }

    /// Port-added: header sizes cap at 0xFFFFFFF0 and wrap the RIFF size,
    /// pcm16 clamps and rounds, and unknown sample counts follow upstream's
    /// 0x7FFFFFF0 convention.
    #[test]
    fn header_sizes_pcm16_and_unknown_length() {
        let mut h = [0u8; 44];
        header(&mut h, 22050, 10);
        assert_eq!(b"RIFF", &h[0..4]);
        assert_eq!(20u32 + 36, u32_at(&h, 4));
        assert_eq!(22050, u32_at(&h, 24));
        assert_eq!(44100, u32_at(&h, 28));
        assert_eq!(20, u32_at(&h, 40));
        header(&mut h, 44100, 0x7FFF_FFF0);
        assert_eq!(0xFFFF_FFE0, u32_at(&h, 40));
        assert_eq!(0xFFFF_FFE0u32.wrapping_add(36), u32_at(&h, 4));
        assert_eq!(4, u32_at(&h, 4)); // n * 2 wraps only the RIFF size (+36)
        header(&mut h, 44100, 0x8000_0000);
        assert_eq!(0xFFFF_FFF0, u32_at(&h, 40)); // the cap
        let mut out = [0u8; 8];
        pcm16(&[1.5, -2.0, 0.5, -0.5], &mut out);
        let vals: Vec<i16> = out
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(vec![32767, -32767, 16384, -16384], vals);
    }
}
