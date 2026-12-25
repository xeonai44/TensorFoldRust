//! A whole speech take as the reply asks: 16 or 24-bit or float WAV, raw PCM
//! or FLAC, at its rate and channel count.
//!
//! Port of `zig/src/server/audio_out.zig` (120 lines). The Zig allocator
//! becomes an owning `Vec`; resampling is `tensorfold_core::audio::resample`.

use crate::flac;

/// Upstream: `Format` (audio_out.zig:7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Wav,
    Wav24,
    Wav32f,
    Pcm,
    Flac,
}

impl Format {
    /// Upstream: `contentType` (audio_out.zig:15).
    pub fn content_type(self) -> &'static str {
        match self {
            Format::Wav | Format::Wav24 | Format::Wav32f => "audio/wav",
            Format::Pcm => "audio/pcm",
            Format::Flac => "audio/flac",
        }
    }
}

/// The rates a reply may ask for: each resamples from 24 or 44.1 kHz with a
/// kernel of a few hundred taps a phase.
///
/// Upstream: `rates` (audio_out.zig:26).
pub const RATES: [u32; 12] = [
    8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000,
];

/// Upstream: `Error` (audio_out.zig:29).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NonFinite,
    TooLarge,
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NonFinite => "NonFinite",
            Error::TooLarge => "TooLarge",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

/// The speech route's quantization, (clip(x, -1, 1) * 32767) truncated
/// toward zero.
///
/// Upstream: `quantize16` (audio_out.zig:32).
pub fn quantize16(x: f32) -> i16 {
    (x.clamp(-1.0, 1.0) * 32767.0) as i16
}

/// The same at 24 bits: clip(x, -1, 1) * 8388607, truncated toward zero.
///
/// Upstream: `quantize24` (audio_out.zig:37). Zig's `i24` becomes `i32`.
pub fn quantize24(x: f32) -> i32 {
    (x.clamp(-1.0, 1.0) * 8388607.0) as i32
}

/// A 44-byte RIFF/WAVE header: integer PCM (tag 1) or IEEE float (tag 3),
/// samples interleaved by channel.
///
/// Upstream: `wavHeader` (audio_out.zig:42).
pub fn wav_header(rate: u32, channels: u16, bits: u16, float: bool, data_bytes: u32) -> [u8; 44] {
    let block = channels * (bits / 8);
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(36 + data_bytes).to_le_bytes());
    h[8..16].copy_from_slice(b"WAVEfmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&(if float { 3u16 } else { 1u16 }).to_le_bytes());
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&rate.to_le_bytes());
    h[28..32].copy_from_slice(&rate.wrapping_mul(u32::from(block)).to_le_bytes());
    h[32..34].copy_from_slice(&block.to_le_bytes());
    h[34..36].copy_from_slice(&bits.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    h
}

/// The take resampled from `from` to `to`, each sample repeated on every
/// channel, in `format`.
///
/// Upstream: `encode` (audio_out.zig:61).
pub fn encode(
    take: &[f32],
    from: u32,
    to: u32,
    channels: u8,
    format: Format,
) -> Result<Vec<u8>, Error> {
    assert!(channels == 1 || channels == 2);
    if take.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    let owned;
    let pcm: &[f32] = if from == to {
        take
    } else {
        owned = tensorfold_core::audio::resample(take, from, to);
        &owned
    };
    if pcm.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    if format == Format::Flac {
        return Ok(flac::encode(pcm, to, channels));
    }
    let width: usize = match format {
        Format::Wav | Format::Pcm => 2,
        Format::Wav24 => 3,
        Format::Wav32f | Format::Flac => 4,
    };
    let bytes = pcm
        .len()
        .checked_mul(width * usize::from(channels))
        .ok_or(Error::TooLarge)?;
    if bytes > (u32::MAX as usize) - 36 {
        return Err(Error::TooLarge);
    }
    let head: usize = if format == Format::Pcm { 0 } else { 44 };
    let mut out = vec![0u8; head + bytes];
    if head > 0 {
        let header = wav_header(
            to,
            u16::from(channels),
            (8 * width) as u16,
            format == Format::Wav32f,
            bytes as u32,
        );
        out[..44].copy_from_slice(&header);
    }
    let mut at = head;
    for &x in pcm {
        for _ in 0..channels {
            match format {
                Format::Wav | Format::Pcm => {
                    out[at..at + 2].copy_from_slice(&quantize16(x).to_le_bytes());
                }
                Format::Wav24 => {
                    let q = quantize24(x);
                    let le = q.to_le_bytes();
                    out[at..at + 3].copy_from_slice(&le[..3]);
                }
                Format::Wav32f | Format::Flac => {
                    out[at..at + 4].copy_from_slice(&x.to_le_bytes());
                }
            }
            at += width;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `audio_out.zig:86  test "audio out: float WAV carries the
    /// take's bits, 24-bit WAV its quantization, stereo each sample twice"`.
    #[test]
    fn float_wav_carries_the_takes_bits_24_bit_wav_its_quantization_stereo_each_sample_twice() {
        let take = [
            0.0f32,
            -0.0,
            0.12345679,
            -0.9876543,
            1.25,
            -1.5,
            1.0 / 32768.0,
            f32::MIN_POSITIVE,
        ];
        let wav = encode(&take, 44100, 44100, 2, Format::Wav32f).expect("encodes");
        assert_eq!(
            &wav[..44],
            &wav_header(44100, 2, 32, true, (take.len() * 8) as u32)
        );
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 3);
        assert_eq!(
            u32::from_le_bytes([wav[28], wav[29], wav[30], wav[31]]),
            44100 * 8
        );
        let deep = encode(&take, 44100, 44100, 1, Format::Wav24).expect("encodes");
        assert_eq!(deep.len(), 44 + take.len() * 3);
        assert_eq!(u16::from_le_bytes([deep[34], deep[35]]), 24);
        for (i, &x) in take.iter().enumerate() {
            for c in 0..2 {
                let at = 44 + 8 * i + 4 * c;
                assert_eq!(
                    u32::from_le_bytes([wav[at], wav[at + 1], wav[at + 2], wav[at + 3]]),
                    x.to_bits()
                );
            }
            let at = 44 + 3 * i;
            let got = i32::from_le_bytes([deep[at], deep[at + 1], deep[at + 2], 0]);
            let signed = if got & 0x800000 != 0 { got | !0xFFFFFF } else { got };
            assert_eq!(signed, quantize24(x));
        }
        assert_eq!(quantize24(1.25), 8388607);
        assert_eq!(quantize24(-1.5), -8388607);
        let mut bad = take;
        bad[3] = f32::NAN;
        assert_eq!(
            encode(&bad, 44100, 44100, 1, Format::Wav24),
            Err(Error::NonFinite)
        );
    }

    /// Upstream: `audio_out.zig:110  test "audio out: raw PCM is the 16-bit
    /// quantization, resampled to the asked rate, header-free"`.
    #[test]
    fn raw_pcm_is_the_16_bit_quantization_resampled_to_the_asked_rate_header_free() {
        let take: Vec<f32> = (0..4410)
            .map(|i| (0.6 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 44100.0).sin()) as f32)
            .collect();
        let pcm = encode(&take, 44100, 22050, 2, Format::Pcm).expect("encodes");
        let half = tensorfold_core::audio::resample(&take, 44100, 22050);
        assert_eq!(pcm.len(), 2205 * 4);
        for (i, &x) in half.iter().enumerate() {
            for c in 0..2 {
                let at = 4 * i + 2 * c;
                assert_eq!(
                    i16::from_le_bytes([pcm[at], pcm[at + 1]]),
                    quantize16(x)
                );
            }
        }
    }

    /// Port-added: the format's content types and the 44-byte header.
    #[test]
    fn content_types_and_rates_match_upstream() {
        assert_eq!(Format::Wav.content_type(), "audio/wav");
        assert_eq!(Format::Pcm.content_type(), "audio/pcm");
        assert_eq!(Format::Flac.content_type(), "audio/flac");
        assert_eq!(RATES.len(), 12);
        let h = wav_header(44100, 1, 16, false, 4096);
        assert_eq!(&h[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([h[4], h[5], h[6], h[7]]), 36 + 4096);
        assert_eq!(&h[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes([h[24], h[25], h[26], h[27]]), 44100);
        assert_eq!(u32::from_le_bytes([h[28], h[29], h[30], h[31]]), 88200);
        assert_eq!(u16::from_le_bytes([h[32], h[33]]), 2);
        assert_eq!(u16::from_le_bytes([h[34], h[35]]), 16);
        assert_eq!(&h[36..40], b"data");
    }
}
