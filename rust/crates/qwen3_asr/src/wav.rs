//! A RIFF WAV clip's samples as the package reads them (soundfile, float32):
//! 16 kHz mono, PCM16 or float32 data.
//!
//! Port of `zig/src/families/qwen3_asr/wav.zig` (69 lines).

fn le16(b: &[u8]) -> u16 {
    u16::from_le_bytes(b[0..2].try_into().expect("two bytes"))
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[0..4].try_into().expect("four bytes"))
}

/// The WAV reader's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotWav,
    BadWav,
    WavNotMono,
    WavNot16kHz,
    WavEncoding,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotWav => "NotWav",
            Error::BadWav => "BadWav",
            Error::WavNotMono => "WavNotMono",
            Error::WavNot16kHz => "WavNot16kHz",
            Error::WavEncoding => "WavEncoding",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy)]
struct Format {
    tag: u16,
    channels: u16,
    rate: u32,
    bits: u16,
}

/// The samples of `bytes`, each PCM16 value v as v / 32768; refuses other
/// rates, channel counts and encodings.
///
/// Upstream: `wav.zig:13  pub fn decode`.
///
/// # Errors
/// [`Error::NotWav`] for a non-RIFF header, [`Error::BadWav`] for a malformed
/// chunk, and the format refusals.
pub fn decode(bytes: &[u8]) -> Result<Vec<f32>, Error> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::NotWav);
    }
    let mut at: usize = 12;
    let mut format: Option<Format> = None;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..][..4];
        let len = le32(&bytes[at + 4..]) as usize;
        let body_at = at + 8;
        if len > bytes.len() - body_at {
            return Err(Error::BadWav);
        }
        let body = &bytes[body_at..][..len];
        if id == b"fmt " {
            if len < 16 {
                return Err(Error::BadWav);
            }
            format = Some(Format {
                tag: le16(body),
                channels: le16(&body[2..]),
                rate: le32(&body[4..]),
                bits: le16(&body[14..]),
            });
        } else if id == b"data" {
            let f = format.ok_or(Error::BadWav)?;
            if f.channels != 1 {
                return Err(Error::WavNotMono);
            }
            if f.rate != 16000 {
                return Err(Error::WavNot16kHz);
            }
            // WAVE_FORMAT_EXTENSIBLE is refused with the other encodings
            if f.tag == 1 && f.bits == 16 {
                let mut out = Vec::with_capacity(len / 2);
                for i in 0..len / 2 {
                    let v = le16(&body[2 * i..]) as i16;
                    out.push(f32::from(v) / 32768.0);
                }
                return Ok(out);
            }
            if f.tag == 3 && f.bits == 32 {
                let mut out = Vec::with_capacity(len / 4);
                for i in 0..len / 4 {
                    out.push(f32::from_bits(le32(&body[4 * i..])));
                }
                return Ok(out);
            }
            return Err(Error::WavEncoding);
        }
        at = body_at + len + (len & 1);
    }
    Err(Error::BadWav)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors wav.zig:48: PCM16 mono 16 kHz decodes, other rates are refused.
    #[test]
    fn pcm16_mono_16khz_decodes_and_other_rates_are_refused() {
        let mut buf = [0u8; 48];
        buf[0..4].copy_from_slice(b"RIFF");
        buf[4..8].copy_from_slice(&40u32.to_le_bytes());
        buf[8..16].copy_from_slice(b"WAVEfmt ");
        buf[16..20].copy_from_slice(&16u32.to_le_bytes());
        buf[20..22].copy_from_slice(&1u16.to_le_bytes());
        buf[22..24].copy_from_slice(&1u16.to_le_bytes());
        buf[24..28].copy_from_slice(&16000u32.to_le_bytes());
        buf[28..32].copy_from_slice(&32000u32.to_le_bytes());
        buf[32..34].copy_from_slice(&2u16.to_le_bytes());
        buf[34..36].copy_from_slice(&16u16.to_le_bytes());
        buf[36..40].copy_from_slice(b"data");
        buf[40..44].copy_from_slice(&4u32.to_le_bytes());
        buf[44..46].copy_from_slice(&(-16384i16).to_le_bytes());
        buf[46..48].copy_from_slice(&32767i16.to_le_bytes());
        let x = decode(&buf).expect("a WAV");
        assert_eq!(x, [-0.5, 32767.0 / 32768.0]);
        buf[24..28].copy_from_slice(&44100u32.to_le_bytes());
        assert_eq!(decode(&buf), Err(Error::WavNot16kHz));
    }

    /// Upstream has no walk for the refusals; this one pins them.
    #[test]
    fn the_refusals_are_named() {
        assert_eq!(decode(b"not a wav at all"), Err(Error::NotWav));
        assert_eq!(decode(b"RIFF\0\0\0\0WAVE"), Err(Error::BadWav));
        // a data chunk before any fmt chunk
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF\0\0\0\0WAVEdata");
        buf.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(decode(&buf), Err(Error::BadWav));
        // stereo and a bad encoding
        let mut buf = [0u8; 48];
        buf[0..4].copy_from_slice(b"RIFF");
        buf[8..16].copy_from_slice(b"WAVEfmt ");
        buf[16..20].copy_from_slice(&16u32.to_le_bytes());
        buf[20..22].copy_from_slice(&1u16.to_le_bytes());
        buf[22..24].copy_from_slice(&2u16.to_le_bytes());
        buf[24..28].copy_from_slice(&16000u32.to_le_bytes());
        buf[34..36].copy_from_slice(&16u16.to_le_bytes());
        buf[36..40].copy_from_slice(b"data");
        assert_eq!(decode(&buf), Err(Error::WavNotMono));
        buf[22..24].copy_from_slice(&1u16.to_le_bytes());
        buf[20..22].copy_from_slice(&7u16.to_le_bytes());
        assert_eq!(decode(&buf), Err(Error::WavEncoding));
    }
}
