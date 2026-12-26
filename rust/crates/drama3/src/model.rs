//! Drama 3's logical frame contract: reference-audio bounds, frame sizing
//! and typed prompt-row validation.
//!
//! Port of the host-testable slice of `zig/src/families/drama3/model.zig`
//! (63 lines).

use crate::config as cfg;

pub type Frame = [i32; cfg::FRAME_WIDTH];
pub const MAX_REFERENCE_SAMPLES: usize = 30 * 44100;

/// The model contract's refusals (model.zig:8, 15, 30).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadReference,
    BadFrameCount,
    BadPromptSize,
    BadPromptToken,
    BadCode,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadReference => "BadReference",
            Error::BadFrameCount => "BadFrameCount",
            Error::BadPromptSize => "BadPromptSize",
            Error::BadPromptToken => "BadPromptToken",
            Error::BadCode => "BadCode",
        })
    }
}

impl std::error::Error for Error {}

/// A reference clip's rate and finite samples stay in bounds (model.zig:8
/// `reference`).
///
/// # Errors
/// [`Error::BadReference`] for a zero or pathological rate, an empty or
/// over-30-second clip, a resample width past 640, or a non-finite sample.
pub fn reference(samples: &[f32], rate: u32) -> Result<(), Error> {
    if rate == 0
        || rate > 192_000
        || samples.is_empty()
        || samples.len() > rate as usize * 30
    {
        return Err(Error::BadReference);
    }
    if rate / gcd(rate, 44_100) > 640 {
        return Err(Error::BadReference);
    }
    if samples.iter().any(|s| !s.is_finite()) {
        return Err(Error::BadReference);
    }
    Ok(())
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// The owned frames shortened to `made` (model.zig:15 `finishFrames`).
///
/// # Errors
/// [`Error::BadFrameCount`] when `made` exceeds `host`'s length.
pub fn finish_frames(host: Vec<Frame>, made: usize) -> Result<Vec<Frame>, Error> {
    if made > host.len() {
        return Err(Error::BadFrameCount);
    }
    let mut out = host;
    out.truncate(made);
    Ok(out)
}

/// Typed reference rows are bounded and agree with their semantic code
/// (model.zig:30 `validate`).
///
/// # Errors
/// [`Error::BadPromptSize`], [`Error::BadPromptToken`] or [`Error::BadCode`].
pub fn validate(
    rows: &[Frame],
    ids: cfg::Ids,
    max_ctx: usize,
    max_frames: usize,
) -> Result<(), Error> {
    if rows.len() < 2
        || rows.len() > max_ctx
        || max_frames == 0
        || max_frames > max_ctx.saturating_sub(rows.len()).saturating_sub(1)
    {
        return Err(Error::BadPromptSize);
    }
    for row in rows {
        if row[0] < 0 || row[0] >= cfg::VOCAB as i32 {
            return Err(Error::BadPromptToken);
        }
        let semantic = row[0] >= ids.sem_begin && row[0] <= ids.sem_end;
        for (i, &code) in row[1..].iter().enumerate() {
            let limit: i32 = if i == 0 { 4096 } else { 1024 };
            if code < 0 || code >= limit || (!semantic && code != 0) {
                return Err(Error::BadCode);
            }
        }
        if semantic && row[0] - ids.sem_begin != row[1] {
            return Err(Error::BadCode);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `model.zig:19`: early EOS returns an owned short allocation
    /// and references stay bounded.
    #[test]
    fn early_eos_returns_an_owned_short_allocation_and_references_stay_bounded() {
        let frames: Vec<Frame> = vec![[0; cfg::FRAME_WIDTH]; 8];
        let out = finish_frames(frames, 1).unwrap();
        assert_eq!(1, out.len());
        reference(&[0.0, 0.5], 44_100).unwrap();
        assert_eq!(
            Err(Error::BadReference),
            reference(&[f32::NAN], 44_100)
        );
        assert_eq!(Err(Error::BadReference), reference(&[0.0], 0));
    }

    /// Mirrors `model.zig:44`: typed reference rows are bounded and agree
    /// with their semantic code.
    #[test]
    fn typed_reference_rows_are_bounded_and_agree_with_their_semantic_code() {
        let ids = cfg::Ids {
            eos: 1,
            pad: 2,
            sem_begin: 100,
            sem_end: 4195,
            audio_pad: 3,
        };
        let mut rows: [Frame; 2] = [[0; cfg::FRAME_WIDTH]; 2];
        rows[1][0] = 104;
        rows[1][1] = 4;
        validate(&rows, ids, 16, 8).unwrap();
        rows[1][10] = 1024;
        assert_eq!(Err(Error::BadCode), validate(&rows, ids, 16, 8));
        rows[1][10] = 0;
        rows[1][1] = 3;
        assert_eq!(Err(Error::BadCode), validate(&rows, ids, 16, 8));
        assert_eq!(Err(Error::BadPromptSize), validate(&rows, ids, 2, 1));
    }

    /// Mirrors `model.zig:58`: voice reference reduced resample width accepts
    /// standard rates and refuses pathological rates.
    #[test]
    fn voice_reference_reduced_resample_width_accepts_standard_rates_and_refuses_pathological_rates()
    {
        for rate in [
            8000u32, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000, 176400,
            192000,
        ] {
            reference(&[0.0], rate).unwrap();
        }
        for rate in [44101u32, 44113, 191999] {
            assert_eq!(
                Err(Error::BadReference),
                reference(&[0.0], rate),
                "{rate}"
            );
        }
    }
}
