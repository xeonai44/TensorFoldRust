//! One request's frames: the prompt, then a frame a step until the
//! end-of-audio countdown or the frame budget.
//!
//! Port of `zig/src/families/zonos3/generation.zig` (100 lines).

use crate::config::{
    AUDIO_PAD_ID, AUDIO_VOCAB, CODEBOOKS, EOA_ID, FRAME_WIDTH, TEXT_VOCAB,
};
use crate::sampler::{self, Sampling};
use tensorfold_lanes::sampling::SamplingError;

/// The backbone, or a stand-in under test: `run(rows, replaced, probe)` and
/// `lastLogits(out)` (generation.zig:22).
///
/// The payload types stay associated because the CUDA engine's `Replace`,
/// `Probe` and error set are not ported yet.
pub trait Engine {
    /// The conditioning rows a prompt replaces (the CUDA engine's `Replace`).
    type Replaced;
    /// A one-pass probe (the CUDA engine's `Probe`).
    type Probe;
    /// The engine's refusal.
    type Error: std::error::Error;

    /// Run the backbone over `rows`, applying `replaced`.
    ///
    /// Upstream: `cuda/engine.zig:228  pub fn run`.
    fn run(
        &mut self,
        rows: &[[i32; FRAME_WIDTH]],
        replaced: &[Self::Replaced],
        probe: Option<Self::Probe>,
    ) -> Result<(), Self::Error>;

    /// The last row's logits, `[codebook][audio vocab]`.
    ///
    /// Upstream: `cuda/engine.zig:335  pub fn lastLogits`.
    fn last_logits(
        &mut self,
        out: &mut [[f32; AUDIO_VOCAB]; CODEBOOKS],
    ) -> Result<(), Self::Error>;
}

/// Sees every generated row (generation.zig:27).
pub trait Watch {
    fn row(&mut self, rows: &[[i32; FRAME_WIDTH]], eos_frame: Option<usize>, finished: bool);
}

/// One request's generated frames.
///
/// Upstream: `generation.zig:9  pub const Result`.
#[derive(Debug, PartialEq, Eq)]
pub struct Generated {
    /// Generated rows `[n][11]` (codes, then the text placeholder), the
    /// finishing row included.
    pub rows: Vec<[i32; FRAME_WIDTH]>,
    /// The first end-of-audio frame among the generated rows, aligned across
    /// the delayed codebooks.
    pub eos_frame: Option<usize>,
}

/// The host loop's refusals: the prompt's, the sampler's, or the engine's.
#[derive(Debug)]
pub enum Error<E> {
    NoRows,
    Sampler(SamplingError),
    Engine(E),
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoRows => f.write_str("NoRows"),
            Error::Sampler(e) => e.fmt(f),
            Error::Engine(e) => e.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for Error<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::NoRows => None,
            Error::Sampler(e) => Some(e),
            Error::Engine(e) => Some(e),
        }
    }
}

/// Codebooks whose delayed stream has not started are padding, unless the
/// prompt already ends in audio.
///
/// Upstream: `generation.zig:17  fn coldStart`.
fn cold_start(row: &mut [i32; CODEBOOKS], generated: usize, has_audio_prefix: bool) {
    if has_audio_prefix || generated >= CODEBOOKS - 1 {
        return;
    }
    for code in &mut row[generated + 1..] {
        *code = AUDIO_PAD_ID as i32;
    }
}

/// [`generate_watched`] without a watcher.
///
/// Upstream: `generation.zig:23  pub fn generate`.
///
/// # Errors
/// [`Error::NoRows`] for an empty prompt or budget, then the sampler's or the
/// engine's refusal.
pub fn generate<E: Engine>(
    engine: &mut E,
    prompt: &[[i32; FRAME_WIDTH]],
    replaced: &[E::Replaced],
    sampling: Sampling,
    max_frames: usize,
) -> Result<Generated, Error<E::Error>> {
    generate_watched(engine, prompt, replaced, sampling, max_frames, None)
}

/// As [`generate`]; `watch`, when given, sees every generated row.
///
/// Upstream: `generation.zig:28  pub fn generateWatched`.
///
/// # Errors
/// [`Error::NoRows`] for an empty prompt or budget, then the sampler's or the
/// engine's refusal.
pub fn generate_watched<E: Engine>(
    engine: &mut E,
    prompt: &[[i32; FRAME_WIDTH]],
    replaced: &[E::Replaced],
    sampling: Sampling,
    max_frames: usize,
    mut watch: Option<&mut dyn Watch>,
) -> Result<Generated, Error<E::Error>> {
    if prompt.is_empty() || max_frames == 0 {
        return Err(Error::NoRows);
    }
    let mut logits = [[0f32; AUDIO_VOCAB]; CODEBOOKS];
    let mut rows: Vec<[i32; FRAME_WIDTH]> = Vec::new();
    let mut codes: Vec<[i32; CODEBOOKS]> = Vec::new();
    let mut has_audio_prefix = false;
    for &code in &prompt[prompt.len() - 1][..CODEBOOKS] {
        has_audio_prefix = has_audio_prefix || code != AUDIO_PAD_ID as i32;
    }
    engine.run(prompt, replaced, None).map_err(Error::Engine)?;
    let mut eos_frame: Option<usize> = None;
    let mut countdown: usize = 0;
    loop {
        engine
            .last_logits(&mut logits)
            .map_err(Error::Engine)?;
        let generated = rows.len();
        let mut row = sampler::sample(
            &mut logits,
            &codes,
            generated as u64,
            EOA_ID as i32,
            sampling,
        )
        .map_err(Error::Sampler)?;
        cold_start(&mut row, generated, has_audio_prefix);
        codes.push(row);
        let mut full = [0i32; FRAME_WIDTH];
        full[..CODEBOOKS].copy_from_slice(&row);
        full[CODEBOOKS] = TEXT_VOCAB as i32;
        rows.push(full);
        let mut finished = rows.len() >= max_frames;
        if eos_frame.is_none() {
            let mut last = None;
            for (cb, &code) in row.iter().enumerate() {
                if code == EOA_ID as i32 {
                    last = Some(cb);
                }
            }
            if let Some(cb) = last {
                eos_frame = Some(generated.saturating_sub(cb));
                countdown = CODEBOOKS + 1;
            }
        }
        if countdown > 0 {
            countdown -= 1;
            if countdown == 0 {
                finished = true;
            }
        }
        if let Some(w) = watch.as_deref_mut() {
            w.row(&rows, eos_frame, finished);
        }
        if finished {
            break;
        }
        engine
            .run(&rows[generated..], &[], None)
            .map_err(Error::Engine)?;
    }
    Ok(Generated { rows, eos_frame })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    /// Mirrors generation.zig:73: an end-of-audio code in codebook 0 ends the
    /// request eleven rows later.
    #[test]
    fn an_end_of_audio_code_in_codebook_0_ends_eleven_rows_later() {
        struct Fake {
            calls: usize,
        }
        impl Engine for Fake {
            type Replaced = u8;
            type Probe = ();
            type Error = Infallible;
            fn run(
                &mut self,
                rows: &[[i32; FRAME_WIDTH]],
                _replaced: &[u8],
                _probe: Option<()>,
            ) -> Result<(), Infallible> {
                self.calls += rows.len();
                Ok(())
            }
            fn last_logits(
                &mut self,
                out: &mut [[f32; AUDIO_VOCAB]; CODEBOOKS],
            ) -> Result<(), Infallible> {
                for row in out.iter_mut() {
                    row.fill(0.0);
                }
                // row 2 on: codebook 0 says end of audio; the others say code 7
                for (cb, row) in out.iter_mut().enumerate() {
                    let best = if cb == 0 && self.calls >= 3 {
                        EOA_ID
                    } else {
                        7
                    };
                    row[best] = 5.0;
                }
                Ok(())
            }
        }
        let mut fake = Fake { calls: 0 };
        let mut prompt = [[AUDIO_PAD_ID as i32; FRAME_WIDTH]; 1];
        prompt[0][CODEBOOKS] = 2;
        let r = generate(
            &mut fake,
            &prompt,
            &[],
            Sampling {
                temperature: 0.0,
                repetition_penalty: 1.0,
                ..Sampling::default()
            },
            100,
        )
        .expect("the fake engine succeeds");
        assert_eq!(r.eos_frame, Some(2));
        assert_eq!(r.rows.len(), 2 + CODEBOOKS + 1);
        // the cold start pads the codebooks whose delayed stream has not begun
        assert_eq!(r.rows[0][0], 7);
        assert_eq!(r.rows[0][1], AUDIO_PAD_ID as i32);
        assert_eq!(r.rows[1][1], 7);
    }
}
