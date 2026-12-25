//! A WAV file's samples as the encoder reads them: mono 16 kHz, each sample a
//! float in [-1, 1).
//!
//! Port of `zig/src/families/nemo_audio/wav.zig` (146 lines). The Zig
//! allocator becomes an owning `Vec`; every refusal keeps its upstream name.

/// Upstream: `wav.zig:4  pub const rate`.
pub const RATE: u32 = 16_000;

/// The WAV reader's refusals (upstream's error set).
///
/// Upstream: the error set of `wav.zig:7  pub fn decode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotWav,
    BadWav,
    WavNotMono,
    WavNot16k,
    UnsupportedWav,
    WavNotFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotWav => "NotWav",
            Error::BadWav => "BadWav",
            Error::WavNotMono => "WavNotMono",
            Error::WavNot16k => "WavNot16k",
            Error::UnsupportedWav => "UnsupportedWav",
            Error::WavNotFinite => "WavNotFinite",
        })
    }
}

impl std::error::Error for Error {}

fn le16(b: &[u8]) -> u16 {
    u16::from_le_bytes(b[0..2].try_into().expect("two bytes"))
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[0..4].try_into().expect("four bytes"))
}

/// RIFF WAVE, one channel at 16 kHz: PCM 16, 24 or 32-bit (scaled by
/// 2^-(bits-1)) or IEEE float32. The returned vector is owned by the caller.
///
/// Upstream: `wav.zig:7  pub fn decode`.
///
/// # Errors
/// [`Error::NotWav`] for a non-RIFF header, [`Error::BadWav`] for a malformed
/// chunk, the format refusals ([`Error::WavNotMono`], [`Error::WavNot16k`],
/// [`Error::UnsupportedWav`]) and [`Error::WavNotFinite`] for a non-finite
/// float sample.
pub fn decode(bytes: &[u8]) -> Result<Vec<f32>, Error> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::NotWav);
    }
    let mut at: usize = 12;
    let mut format: Option<Format> = None;
    let mut data: Option<&[u8]> = None;
    while at + 8 <= bytes.len() {
        let len = le32(&bytes[at + 4..]) as usize;
        if len > bytes.len() - at - 8 {
            return Err(Error::BadWav);
        }
        let body = &bytes[at + 8..][..len];
        if &bytes[at..][..4] == b"fmt " {
            format = Some(Format::parse(body)?);
        }
        if &bytes[at..][..4] == b"data" {
            data = Some(body);
        }
        at += 8 + len + (len & 1);
    }
    let f = format.ok_or(Error::BadWav)?;
    let d = data.ok_or(Error::BadWav)?;
    if f.channels != 1 {
        return Err(Error::WavNotMono);
    }
    if f.rate != RATE {
        return Err(Error::WavNot16k);
    }
    let width = usize::from(f.bits / 8);
    let mut out = Vec::with_capacity(d.len() / width);
    for chunk in d.chunks_exact(width) {
        let sample = f.sample(chunk);
        if !sample.is_finite() {
            return Err(Error::WavNotFinite);
        }
        out.push(sample);
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct Format {
    float: bool,
    channels: u16,
    rate: u32,
    bits: u16,
}

impl Format {
    /// Upstream: `wav.zig:40  fn parse`.
    fn parse(body: &[u8]) -> Result<Format, Error> {
        if body.len() < 16 {
            return Err(Error::BadWav);
        }
        let mut tag = le16(body);
        // WAVE_FORMAT_EXTENSIBLE: the subformat GUID's first two bytes are the
        // format tag (`wav.zig:43`)
        if tag == 0xFFFE && body.len() >= 26 {
            tag = le16(&body[24..]);
        }
        let f = Format {
            float: tag == 3,
            channels: le16(&body[2..]),
            rate: le32(&body[4..]),
            bits: le16(&body[14..]),
        };
        let pcm = tag == 1 && (f.bits == 16 || f.bits == 24 || f.bits == 32);
        if !pcm && !(f.float && f.bits == 32) {
            return Err(Error::UnsupportedWav);
        }
        Ok(f)
    }

    /// Upstream: `wav.zig:51  fn sample`.
    fn sample(self, p: &[u8]) -> f32 {
        if self.float {
            return f32::from_bits(le32(p));
        }
        match self.bits {
            16 => f32::from(i16::from_le_bytes(p[0..2].try_into().expect("two"))) / 32_768.0,
            24 => {
                let raw = u32::from(p[0]) | (u32::from(p[1]) << 8) | (u32::from(p[2]) << 16);
                let v = ((raw << 8) as i32) >> 8;
                v as f32 / 8_388_608.0
            }
            _ => i32::from_le_bytes(p[0..4].try_into().expect("four")) as f32 / 2_147_483_648.0,
        }
    }
}

#[cfg(test)]
fn fixture(buf: &mut [u8], tag: u16, channels: u16, hz: u32, bits: u16, payload: &[u8]) -> Vec<u8> {
    fixture_fmt(buf, tag, None, channels, hz, bits, payload)
}

/// A WAV file; `sub`: WAVE_FORMAT_EXTENSIBLE (tag 0xFFFE) with this subformat
/// tag in a 40-byte fmt chunk (`wav.zig:65  fn fixtureFmt`).
#[cfg(test)]
fn fixture_fmt(
    buf: &mut [u8],
    tag: u16,
    sub: Option<u16>,
    channels: u16,
    hz: u32,
    bits: u16,
    payload: &[u8],
) -> Vec<u8> {
    let fmt_len: u32 = if sub.is_none() { 16 } else { 40 };
    buf[0..4].copy_from_slice(b"RIFF");
    buf[4..8].copy_from_slice(&(20 + fmt_len + payload.len() as u32).to_le_bytes());
    buf[8..16].copy_from_slice(b"WAVEfmt ");
    buf[16..20].copy_from_slice(&fmt_len.to_le_bytes());
    buf[20..22].copy_from_slice(&tag.to_le_bytes());
    buf[22..24].copy_from_slice(&channels.to_le_bytes());
    buf[24..28].copy_from_slice(&hz.to_le_bytes());
    buf[28..32].copy_from_slice(&(hz * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
    buf[32..34].copy_from_slice(&(channels * bits / 8).to_le_bytes());
    buf[34..36].copy_from_slice(&bits.to_le_bytes());
    if let Some(t) = sub {
        buf[36..38].copy_from_slice(&22u16.to_le_bytes()); // cbSize
        buf[38..40].copy_from_slice(&bits.to_le_bytes()); // valid bits
        buf[40..44].copy_from_slice(&4u32.to_le_bytes()); // channel mask: front centre
        buf[44..60].copy_from_slice(&[
            0, 0, 0, 0, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
        ]);
        buf[44..46].copy_from_slice(&t.to_le_bytes());
    }
    let at = 20 + fmt_len as usize;
    buf[at..at + 4].copy_from_slice(b"data");
    buf[at + 4..at + 8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    buf[at + 8..at + 8 + payload.len()].copy_from_slice(payload);
    buf[..at + 8 + payload.len()].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `wav.zig:92` "nemo audio wav: PCM16 and float32 samples, scaled
    /// as stored".
    #[test]
    fn nemo_audio_wav_pcm16_and_float32_samples_scaled_as_stored() {
        let mut buf = [0u8; 64];
        let pcm = [0x00, 0x80, 0xff, 0x7f, 0x00, 0x40];
        let s = decode(&fixture(&mut buf, 1, 1, RATE, 16, &pcm)).expect("PCM16 decodes");
        assert_eq!(&[-1.0, 32767.0 / 32768.0, 0.5], &s[..]);
        let floats = [0.25f32, -0.125];
        let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
        let g = decode(&fixture(&mut buf, 3, 1, RATE, 32, &bytes)).expect("f32 decodes");
        assert_eq!(&floats[..], &g[..]);
    }

    /// Mirrors `wav.zig:105` "nemo audio wav: other rates, stereo, 8-bit and
    /// truncated chunks are refused".
    #[test]
    fn nemo_audio_wav_other_rates_stereo_8_bit_and_truncated_chunks_are_refused() {
        let mut buf = [0u8; 64];
        let pcm = [0, 0, 0, 0];
        assert_eq!(
            decode(&fixture(&mut buf, 1, 1, 44100, 16, &pcm)),
            Err(Error::WavNot16k)
        );
        assert_eq!(
            decode(&fixture(&mut buf, 1, 2, RATE, 16, &pcm)),
            Err(Error::WavNotMono)
        );
        assert_eq!(
            decode(&fixture(&mut buf, 1, 1, RATE, 8, &pcm)),
            Err(Error::UnsupportedWav)
        );
        let whole = fixture(&mut buf, 1, 1, RATE, 16, &pcm);
        assert_eq!(decode(&whole[..whole.len() - 2]), Err(Error::BadWav));
        assert_eq!(decode(b"RIFX"), Err(Error::NotWav));
    }

    /// Mirrors `wav.zig:117` "nemo audio wav: PCM24, PCM32 and
    /// WAVE_FORMAT_EXTENSIBLE, scaled as stored".
    #[test]
    fn nemo_audio_wav_pcm24_pcm32_and_wave_format_extensible_scaled_as_stored() {
        let mut buf = [0u8; 96];
        let p24 = [0x00, 0x00, 0x80, 0xff, 0xff, 0x7f, 0x00, 0x00, 0x40];
        let a = decode(&fixture(&mut buf, 1, 1, RATE, 24, &p24)).expect("PCM24 decodes");
        assert_eq!(&[-1.0, 8388607.0 / 8388608.0, 0.5], &a[..]);
        let p32 = [
            0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0xc0,
        ];
        let b = decode(&fixture(&mut buf, 1, 1, RATE, 32, &p32)).expect("PCM32 decodes");
        assert_eq!(&[-1.0, 0.5, -0.5], &b[..]);
        let p16 = [0x00, 0x40, 0x00, 0xc0];
        let c = decode(&fixture_fmt(&mut buf, 0xFFFE, Some(1), 1, RATE, 16, &p16))
            .expect("extensible PCM16 decodes");
        assert_eq!(&[0.5, -0.5], &c[..]);
        let floats = [0.25f32, -0.125];
        let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
        let d = decode(&fixture_fmt(&mut buf, 0xFFFE, Some(3), 1, RATE, 32, &bytes))
            .expect("extensible f32 decodes");
        assert_eq!(&floats[..], &d[..]);
        assert_eq!(
            decode(&fixture_fmt(&mut buf, 0xFFFE, Some(1), 2, RATE, 16, &p16)),
            Err(Error::WavNotMono)
        );
    }

    /// Mirrors `wav.zig:139` "nemo audio wav: a float sample that is NaN or
    /// infinite is refused".
    #[test]
    fn nemo_audio_wav_a_float_sample_that_is_nan_or_infinite_is_refused() {
        let mut buf = [0u8; 64];
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let floats = [0.25f32, bad, -0.125];
            let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
            assert_eq!(
                decode(&fixture(&mut buf, 3, 1, RATE, 32, &bytes)),
                Err(Error::WavNotFinite)
            );
        }
    }
}
