//! ZONOS3's frame sampler on the host: specials masked, the repetition
//! penalty, then the keyed sampler a codebook.
//!
//! Port of `zig/src/families/zonos3/sampler.zig` (116 lines).

use crate::config::{AUDIO_PAD_ID, AUDIO_VOCAB, CODEBOOK_SIZE, CODEBOOKS};
use tensorfold_lanes::sampling as keyed_sampler;
use tensorfold_lanes::sampling::SamplingError;

/// The frame sampler's settings.
///
/// Upstream: `sampler.zig:9  pub const Sampling`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_window: u32,
    pub repetition_penalty: f32,
    pub repetition_codebooks: i32,
    pub seed: u64,
}

impl Default for Sampling {
    /// The released defaults (sampler.zig:10-17).
    fn default() -> Self {
        Sampling {
            temperature: 0.75,
            top_k: 80,
            top_p: 0.69,
            min_p: 0.0,
            repetition_window: 96,
            repetition_penalty: 2.4,
            repetition_codebooks: 6,
            seed: 0,
        }
    }
}

impl Sampling {
    /// The settings as every sampler applies them: a penalty of at least 1,
    /// a negative count every codebook.
    ///
    /// Upstream: `sampler.zig:20  pub fn clamped`.
    pub fn clamped(self) -> Sampling {
        let mut c = self;
        c.repetition_penalty = self.repetition_penalty.max(1.0);
        c.repetition_codebooks = if self.repetition_codebooks < 0 {
            CODEBOOKS as i32
        } else {
            self.repetition_codebooks.min(CODEBOOKS as i32)
        };
        c
    }

    /// The keyed sampler's rule: top_k < 1 or past the codebook keeps every
    /// candidate, temperature 0 is greedy.
    ///
    /// Upstream: `sampler.zig:28  pub fn keyed`.
    pub fn keyed(self) -> keyed_sampler::Sampling {
        let k = if self.top_k >= 1 && (self.top_k as usize) < CODEBOOK_SIZE {
            self.top_k
        } else {
            0
        };
        keyed_sampler::Sampling {
            seed: self.seed,
            temperature: f64::from(self.temperature),
            top_k: k,
            top_p: f64::from(self.top_p),
            min_p: f64::from(self.min_p.max(0.0)),
        }
    }
}

/// The keyed sampler's position of a frame's codebook: every draw of a reply
/// has its own.
///
/// Upstream: `sampler.zig:35  pub fn position`.
pub fn position(frame: u64, codebook: u64) -> u64 {
    frame * CODEBOOKS as u64 + codebook
}

/// Frame `frame`'s codes from its logits (overwritten); `recent`: generated
/// rows, oldest first; `stop`: the end id.
///
/// Upstream: `sampler.zig:40  pub fn sample`.
///
/// # Errors
/// The keyed sampler's refusal (no allowed token).
pub fn sample(
    logits: &mut [[f32; AUDIO_VOCAB]; CODEBOOKS],
    recent: &[[i32; CODEBOOKS]],
    frame: u64,
    stop: i32,
    sampling: Sampling,
) -> Result<[i32; CODEBOOKS], SamplingError> {
    let s = sampling.clamped();
    let rule = s.keyed();
    let window: usize = if s.repetition_window > 0
        && s.repetition_penalty > 1.0
        && s.repetition_codebooks > 0
    {
        (s.repetition_window as usize).min(recent.len())
    } else {
        0
    };
    let mut out = [0i32; CODEBOOKS];
    let mut values = [0f64; AUDIO_VOCAB];
    let mut ids = [0u64; AUDIO_VOCAB];
    for (cb, row) in logits.iter_mut().enumerate() {
        for (id, v) in row.iter_mut().enumerate().skip(CODEBOOK_SIZE) {
            if id == AUDIO_PAD_ID || id as i32 != stop {
                *v = f32::NEG_INFINITY;
            }
        }
        if (cb as i32) < s.repetition_codebooks {
            let mut seen = [false; CODEBOOK_SIZE];
            for recent_row in &recent[recent.len() - window..] {
                let code = recent_row[cb];
                if code < 0 || code as usize >= CODEBOOK_SIZE || seen[code as usize] {
                    continue;
                }
                seen[code as usize] = true;
                let v = &mut row[code as usize];
                *v = if *v > 0.0 {
                    *v / s.repetition_penalty
                } else {
                    *v * s.repetition_penalty
                };
            }
        }
        // the masked ids are no candidates: the keyed sampler draws among the
        // rest, in float64
        let mut n: usize = 0;
        for (id, &v) in row.iter().enumerate() {
            if v == f32::NEG_INFINITY {
                continue;
            }
            values[n] = f64::from(v);
            ids[n] = id as u64;
            n += 1;
        }
        out[cb] = keyed_sampler::choose(&values[..n], &ids[..n], position(frame, cb as u64), rule)?
            as i32;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EOA_ID;

    /// Mirrors sampler.zig:74: specials other than the stop id are never drawn,
    /// and a zero temperature takes the best code.
    #[test]
    fn specials_other_than_the_stop_id_are_never_drawn() {
        let mut logits = [[0f32; AUDIO_VOCAB]; CODEBOOKS];
        for (cb, row) in logits.iter_mut().enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = ((i * 7 + cb) % 97) as f32 * 0.01;
            }
            row[AUDIO_PAD_ID] = 50.0;
            row[100 + cb] = 9.0;
        }
        let got = sample(
            &mut logits,
            &[],
            0,
            EOA_ID as i32,
            Sampling {
                temperature: 0.0,
                ..Sampling::default()
            },
        )
        .expect("a candidate survives");
        for (cb, code) in got.iter().enumerate() {
            assert_eq!(*code, (100 + cb) as i32);
        }
    }

    /// Mirrors sampler.zig:87: a repeated code is penalised in the first
    /// codebooks only.
    #[test]
    fn a_repeated_code_is_penalised_in_the_first_codebooks_only() {
        let mut logits = [[0f32; AUDIO_VOCAB]; CODEBOOKS];
        for row in &mut logits {
            row[5] = 2.0;
            row[6] = 1.5;
        }
        let recent = [[5i32; CODEBOOKS]];
        let got = sample(
            &mut logits,
            &recent,
            1,
            EOA_ID as i32,
            Sampling {
                temperature: 0.0,
                ..Sampling::default()
            },
        )
        .expect("a candidate survives");
        for (cb, code) in got.iter().enumerate() {
            assert_eq!(*code, if cb < 6 { 6 } else { 5 });
        }
    }

    /// Mirrors sampler.zig:101: a seeded draw depends on the seed, the frame
    /// and the codebook alone.
    #[test]
    fn a_seeded_draw_depends_on_seed_frame_and_codebook() {
        let mut got = [[0i32; CODEBOOKS]; 3];
        for (g, seed) in got.iter_mut().zip([42u64, 42, 43]) {
            let mut logits = [[0f32; AUDIO_VOCAB]; CODEBOOKS];
            for (cb, row) in logits.iter_mut().enumerate() {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = ((i * 13 + cb * 5) % 101) as f32 * 0.05;
                }
            }
            *g = sample(
                &mut logits,
                &[],
                7,
                EOA_ID as i32,
                Sampling {
                    seed,
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    ..Sampling::default()
                },
            )
            .expect("a candidate survives");
        }
        assert_eq!(got[0], got[1]);
        assert_ne!(got[0], got[2]);
        for code in got[0] {
            assert!(code < CODEBOOK_SIZE as i32 || code == EOA_ID as i32);
        }
        assert_ne!(position(3, 1), position(3, 2));
        assert_eq!(position(3, 9) + 1, position(4, 0));
    }
}
