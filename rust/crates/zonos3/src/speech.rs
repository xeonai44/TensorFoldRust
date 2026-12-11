//! From generated rows to served audio: the undelayed code frames to decode,
//! then the output gain and soft limiter.
//!
//! Port of `zig/src/families/zonos3/speech.zig` (117 lines).

use crate::config::{CODEBOOK_SIZE, CODEBOOKS, EOA_ID, FRAME_WIDTH};

/// The decoder's headroom: the default output gain is -3 dB.
///
/// Upstream: speech.zig:9  pub const headroom_db
pub const HEADROOM_DB: f32 = 3.0;
/// The limiter's knee, -1 dBFS: samples at or below it pass unchanged.
///
/// Upstream: speech.zig:11  pub const knee
///
/// Upstream's literal is `0.8912509381337456`; `0.891_250_9` is the same f32.
pub const KNEE: f32 = 0.891_250_9;

/// Why a frame row holds no code.
///
/// Upstream: speech.zig:31  error.FrameHoldsNoCode
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHoldsNoCode;

impl std::fmt::Display for FrameHoldsNoCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FrameHoldsNoCode")
    }
}

impl std::error::Error for FrameHoldsNoCode {}

/// The frames to decode: `prefill` then `generated` rows undelayed, up to the
/// first end of audio or last whole frame.
///
/// Upstream: speech.zig:14  pub fn frames
///
/// # Errors
/// [`FrameHoldsNoCode`] when a row's code is outside `0..CODEBOOK_SIZE`.
pub fn frames(
    prefill: &[[i32; FRAME_WIDTH]],
    generated: &[[i32; FRAME_WIDTH]],
    eos_frame: Option<usize>,
) -> Result<Vec<[i32; CODEBOOKS]>, FrameHoldsNoCode> {
    let n = prefill.len() + generated.len();
    let mut target = n.saturating_sub(CODEBOOKS - 1);
    if let Some(f) = eos_frame {
        target = target.min(f + prefill.len());
    }
    for (i, row) in prefill.iter().chain(generated).enumerate() {
        let mut last = None;
        for (cb, &code) in row[..CODEBOOKS].iter().enumerate() {
            if code == EOA_ID as i32 {
                last = Some(cb);
            }
        }
        if let Some(cb) = last {
            target = target.min(i.saturating_sub(cb));
        }
    }
    let mut out = vec![[0i32; CODEBOOKS]; target];
    for (f, frame) in out.iter_mut().enumerate() {
        for (cb, code) in frame.iter_mut().enumerate() {
            let i = f + cb;
            let row = if i < prefill.len() {
                &prefill[i]
            } else {
                &generated[i - prefill.len()]
            };
            if row[cb] < 0 || row[cb] >= CODEBOOK_SIZE as i32 {
                return Err(FrameHoldsNoCode);
            }
            *code = row[cb];
        }
    }
    Ok(out)
}

/// The decoder's samples to the served ones in place: the headroom gain, then
/// the soft limiter above the knee.
///
/// Upstream: speech.zig:38  pub fn output
pub fn output(pcm: &mut [f32], headroom: f32) {
    let gain = 10f64.powf(-f64::from(headroom) / 20.0) as f32;
    let width = 1.0 - KNEE;
    for s in pcm {
        let x = *s * gain;
        let mag = x.abs();
        *s = if mag > KNEE {
            (KNEE + width * ((mag - KNEE) / width).tanh()).copysign(x)
        } else {
            x
        };
    }
}

/// Float samples as 16-bit: NaN is 0, clipped to [-1, 1], times 32767,
/// rounded half to even.
///
/// Upstream: speech.zig:49  pub fn pcm16
pub fn pcm16(x: f32) -> i16 {
    if x.is_nan() {
        return 0;
    }
    let v = x.clamp(-1.0, 1.0) * 32767.0;
    let r = v.round();
    let even = if (v - v.trunc()).abs() == 0.5 {
        2.0 * (v / 2.0).round()
    } else {
        r
    };
    even as i16
}

/// A mono 16-bit WAV file's bytes.
///
/// Upstream: speech.zig:58  pub fn wav
pub fn wav(pcm: &[f32], rate: u32) -> Vec<u8> {
    let data = pcm.len() * 2;
    let data32 = u32::try_from(data).expect("WAV data chunk fits in u32");
    let mut out = Vec::with_capacity(44 + data);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data32.to_le_bytes());
    for x in pcm {
        out.extend_from_slice(&pcm16(*x).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AUDIO_PAD_ID, TEXT_VOCAB};

    /// Upstream's first walk (speech.zig:77): the delay comes off, and the
    /// first end-of-audio code bounds the audio.
    #[test]
    fn the_delay_comes_off_and_end_of_audio_bounds() {
        let mut rows = [[0i32; FRAME_WIDTH]; 14];
        for (i, row) in rows.iter_mut().enumerate() {
            for (cb, code) in row[..CODEBOOKS].iter_mut().enumerate() {
                *code = if i >= cb {
                    (10 * (i - cb) + cb) as i32
                } else {
                    AUDIO_PAD_ID as i32
                };
            }
            row[CODEBOOKS] = TEXT_VOCAB as i32;
        }
        let all = frames(&rows[..2], &rows[2..], None).expect("rows hold codes");
        assert_eq!(all.len(), 5);
        for (f, frame) in all.iter().enumerate() {
            for (cb, &code) in frame.iter().enumerate() {
                assert_eq!(code, (10 * f + cb) as i32);
            }
        }
        rows[6][1] = EOA_ID as i32; // frame 5 of codebook 1: the audio ends before frame 5
        rows[6][0] = EOA_ID as i32;
        let cut = frames(&rows[..2], &rows[2..], Some(4)).expect("rows hold codes");
        assert_eq!(cut.len(), 5);
        let early = frames(&rows[..2], &rows[2..], Some(1)).expect("rows hold codes");
        assert_eq!(early.len(), 3);
    }

    /// Upstream's second walk (speech.zig:98): the gain applies, quiet samples
    /// pass and loud ones bend below full scale.
    #[test]
    fn the_gain_applies_and_loud_samples_bend() {
        let mut pcm = [0.5, -0.5, 3.0, -3.0];
        output(&mut pcm, 0.0);
        assert_eq!(pcm[0], 0.5);
        assert_eq!(pcm[1], -0.5);
        assert!(pcm[2] > KNEE && pcm[2] <= 1.0);
        assert_eq!(-pcm[2], pcm[3]);
        let mut half = [1.0];
        // 6.0205999 dB is a half gain (20 log10 2); `6.020_6` is the same f32.
        output(&mut half, 6.020_6);
        assert!((half[0] - 0.5).abs() <= 1e-6);
    }

    /// Upstream's third walk (speech.zig:111): half rounds to even and the
    /// extremes clip.
    #[test]
    fn pcm16_rounds_half_to_even_and_clips() {
        assert_eq!(pcm16(2.0), 32767);
        assert_eq!(pcm16(-1.0), -32767);
        assert_eq!(pcm16(f32::NAN), 0);
        assert_eq!(pcm16(2.5 / 32767.0), 2);
    }

    /// Upstream has no walk for `wav` (speech.zig:58); this one pins the mono
    /// 16-bit header fields and the little-endian sample bytes.
    #[test]
    fn the_wav_header_describes_mono_16_bit() {
        let pcm = [0.0f32, 0.5, -0.5];
        let out = wav(&pcm, 16_000);
        assert_eq!(out.len(), 44 + 2 * pcm.len());
        assert_eq!(&out[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(out[4..8].try_into().expect("length")),
            36 + 6
        );
        assert_eq!(&out[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(out[16..20].try_into().expect("fmt")), 16);
        assert_eq!(
            u16::from_le_bytes(out[20..22].try_into().expect("format")),
            1
        );
        assert_eq!(
            u16::from_le_bytes(out[22..24].try_into().expect("channels")),
            1
        );
        assert_eq!(
            u32::from_le_bytes(out[24..28].try_into().expect("rate")),
            16_000
        );
        assert_eq!(
            u32::from_le_bytes(out[28..32].try_into().expect("byte rate")),
            32_000
        );
        assert_eq!(
            u16::from_le_bytes(out[32..34].try_into().expect("block align")),
            2
        );
        assert_eq!(
            u16::from_le_bytes(out[34..36].try_into().expect("bits")),
            16
        );
        assert_eq!(&out[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes(out[40..44].try_into().expect("bytes")),
            6
        );
        for (i, x) in pcm.iter().enumerate() {
            assert_eq!(
                i16::from_le_bytes(out[44 + 2 * i..46 + 2 * i].try_into().expect("sample")),
                pcm16(*x)
            );
        }
    }
}
