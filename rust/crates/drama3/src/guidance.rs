//! Semantic CFG's host lifecycle, shared by the Metal and CUDA guides; each
//! backend owns its frame step.
//!
//! Port of `zig/src/families/drama3/guidance.zig` (191 lines). The upstream
//! `Guide.create`/`destroy` engine fork/destroy calls stay backend-owned; the
//! row prefill protocol and state lifecycle are host logic here.

use crate::reference_cache::Frame;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuidanceError {
    BadDramaGuidance,
    BadPromptChunk,
}

impl std::fmt::Display for GuidanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            GuidanceError::BadDramaGuidance => "BadDramaGuidance",
            GuidanceError::BadPromptChunk => "BadPromptChunk",
        })
    }
}

impl std::error::Error for GuidanceError {}

pub type Result<T> = std::result::Result<T, GuidanceError>;

/// Upstream: `guidance.zig:5  pub fn validGamma`.
#[must_use]
pub fn valid_gamma(gamma: f32) -> bool {
    gamma.is_finite() && (1.0..=5.0).contains(&gamma)
}

/// Host lifecycle is separate from GPU storage; no old reference may activate
/// a later plain request.
///
/// Upstream: `guidance.zig:9  pub const State`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub active: bool,
    pub gamma: f32,
}

impl Default for State {
    fn default() -> Self {
        State {
            active: false,
            gamma: 1.0,
        }
    }
}

impl State {
    /// Upstream: `guidance.zig:13  pub fn begin`.
    ///
    /// # Errors
    /// [`GuidanceError::BadDramaGuidance`] for a gamma outside [1, 5].
    pub fn begin(&mut self, rows: usize, gamma: f32) -> Result<()> {
        self.clear();
        if !valid_gamma(gamma) {
            return Err(GuidanceError::BadDramaGuidance);
        }
        if rows == 0 {
            return Ok(());
        }
        *self = State {
            active: true,
            gamma,
        };
        Ok(())
    }

    /// Upstream: `guidance.zig:21  pub fn clear`.
    pub fn clear(&mut self) {
        *self = State::default();
    }

    /// The gamma a guided frame mixes with; none at gamma 1, so its logits
    /// stay exactly the conditional ones.
    ///
    /// Upstream: `guidance.zig:26  pub fn mixing`.
    #[must_use]
    pub fn mixing(&self) -> Option<f32> {
        if self.active && self.gamma != 1.0 {
            Some(self.gamma)
        } else {
            None
        }
    }
}

/// A backbone the guide's rows prefill on: the engine's startPrompt /
/// backboneChunk / finishPrompt surface plus the row cursor.
pub trait Backbone {
    fn rows_done(&self) -> usize;
    fn set_rows_done(&mut self, rows: usize);
    fn start_prompt(&mut self, rows: &[Frame]) -> Result<()>;
    fn backbone_chunk(
        &mut self,
        rows: usize,
        c0: usize,
        t: usize,
        extra: Option<&()>,
    ) -> Result<()>;
    fn finish_prompt(&mut self, rows: &[Frame]) -> Result<()>;
}

/// An unconditional backbone state over the conditional engine's weights,
/// prefilled one row per scheduler round.
///
/// Upstream: `guidance.zig:32  pub fn Guide`.
pub struct Guide<'a, E: Backbone> {
    pub e: &'a mut E,
    pub batched: bool,
    pub state: State,
}

impl<E: Backbone> Guide<'_, E> {
    /// Upstream: `guidance.zig:46  pub fn begin`.
    ///
    /// # Errors
    /// The state refusal or the backbone's start refusal.
    pub fn begin(&mut self, rows: &[Frame], gamma: f32) -> Result<()> {
        self.state.begin(rows.len(), gamma)?;
        if self.state.active {
            if let Err(err) = self.e.start_prompt(rows) {
                self.state.clear();
                return Err(err);
            }
        }
        Ok(())
    }

    /// One prompt row per scheduler round keeps cancellation and other lanes
    /// responsive.
    ///
    /// Upstream: `guidance.zig:56  pub fn promptStep`.
    ///
    /// # Errors
    /// The backbone's chunk or finish refusal.
    pub fn prompt_step(&mut self, rows: &[Frame]) -> Result<bool> {
        if self.whole(rows) {
            return Ok(false);
        }
        let done = self.e.rows_done();
        self.e.backbone_chunk(rows.len(), done, 1, None)?;
        self.e.set_rows_done(done + 1);
        if self.e.rows_done() == rows.len() {
            self.e.finish_prompt(rows)?;
        }
        Ok(true)
    }

    /// Every row of this request's unconditional prompt has run (none for a
    /// plain request).
    ///
    /// Upstream: `guidance.zig:67  pub fn whole`.
    #[must_use]
    pub fn whole(&self, rows: &[Frame]) -> bool {
        !self.state.active || self.e.rows_done() == rows.len()
    }

    /// Upstream: `guidance.zig:72  pub fn clear`.
    pub fn clear(&mut self) {
        self.state.clear();
    }
}

/// A guide's surface for [`prompt_round`].
pub trait Guided {
    fn begin(&mut self, rows: &[Frame], gamma: f32) -> Result<()>;
    fn prompt_step(&mut self, rows: &[Frame]) -> Result<bool>;
    fn whole(&self, rows: &[Frame]) -> bool;
}

impl<E: Backbone> Guided for Guide<'_, E> {
    fn begin(&mut self, rows: &[Frame], gamma: f32) -> Result<()> {
        Guide::begin(self, rows, gamma)
    }

    fn prompt_step(&mut self, rows: &[Frame]) -> Result<bool> {
        Guide::prompt_step(self, rows)
    }

    fn whole(&self, rows: &[Frame]) -> bool {
        Guide::whole(self, rows)
    }
}

/// The conditional prompt's progress for [`prompt_round`].
pub trait Conditional {
    fn whole(&self) -> bool;
    fn chunk(&mut self) -> Result<()>;
}

/// One prompt round: the guide runs a row before each conditional chunk; true
/// once both prompts are whole.
///
/// Upstream: `guidance.zig:78  pub fn promptRound`.
///
/// # Errors
/// The guide's or conditional's refusal.
pub fn prompt_round<G: Guided, C: Conditional>(
    mut guide: Option<&mut G>,
    rows: &[Frame],
    gamma: f32,
    first: bool,
    conditional: &mut C,
) -> Result<bool> {
    if let Some(g) = guide.as_deref_mut() {
        if first {
            g.begin(rows, gamma)?;
        } else if g.prompt_step(rows)? {
            return Ok(false);
        }
    }
    if !conditional.whole() {
        conditional.chunk()?;
    }
    let guide_done = match guide.as_deref() {
        Some(g) => g.whole(rows),
        None => true,
    };
    Ok(conditional.whole() && guide_done)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors guidance.zig:83: CFG rejects nonfinite and out-of-range gamma
    /// before state activation.
    #[test]
    fn cfg_rejects_nonfinite_and_out_of_range_gamma_before_state_activation() {
        for g in [0.0f32, 0.99, 5.01, f32::NAN, f32::INFINITY] {
            assert!(!valid_gamma(g));
        }
    }

    /// Mirrors guidance.zig:88: CFG transitions clear old voice on plain request
    /// cancellation and invalid begin.
    #[test]
    fn cfg_transitions_clear_old_voice_on_plain_request_cancellation_and_invalid_begin() {
        let mut state = State::default();
        state.begin(12, 1.5).unwrap();
        assert!(state.active);
        state.begin(0, 1.5).unwrap();
        assert!(!state.active && state.gamma == 1.0);
        state.begin(8, 2.0).unwrap();
        state.clear();
        assert!(!state.active);
        state.begin(9, 3.0).unwrap();
        assert_eq!(
            Err(GuidanceError::BadDramaGuidance),
            state.begin(9, f32::NAN)
        );
        assert!(!state.active && state.gamma == 1.0);
        state.begin(7, 1.0).unwrap();
        assert!(state.active && state.gamma == 1.0);
    }

    /// Mirrors guidance.zig:104: CFG mixes only an active guide above gamma 1,
    /// so gamma 1 keeps the conditional logits exactly.
    #[test]
    fn cfg_mixes_only_an_active_guide_above_gamma_1() {
        let mut state = State::default();
        assert_eq!(None, state.mixing());
        state.begin(4, 1.0).unwrap();
        assert!(state.active);
        assert_eq!(None, state.mixing());
        state.begin(4, 2.5).unwrap();
        assert_eq!(Some(2.5), state.mixing());
        state.clear();
        assert_eq!(None, state.mixing());
    }

    /// A backbone that checks each guide row arrives in order, one a chunk.
    struct FakeBackbone {
        rows_done: usize,
        starts: usize,
        finished: usize,
    }

    impl Backbone for FakeBackbone {
        fn rows_done(&self) -> usize {
            self.rows_done
        }
        fn set_rows_done(&mut self, rows: usize) {
            self.rows_done = rows;
        }
        fn start_prompt(&mut self, _: &[Frame]) -> Result<()> {
            self.starts += 1;
            self.rows_done = 0;
            Ok(())
        }
        fn backbone_chunk(
            &mut self,
            n: usize,
            c0: usize,
            t: usize,
            _: Option<&()>,
        ) -> Result<()> {
            if c0 != self.rows_done || t != 1 || c0 >= n {
                return Err(GuidanceError::BadPromptChunk);
            }
            Ok(())
        }
        fn finish_prompt(&mut self, rows: &[Frame]) -> Result<()> {
            self.finished += 1;
            self.rows_done = rows.len();
            Ok(())
        }
    }

    /// Mirrors guidance.134: CFG guide: a cancelled or changed reference clears
    /// the guide, which prefills its own rows again.
    #[test]
    fn cfg_guide_a_cancelled_or_changed_reference_clears_the_guide() {
        let mut e = FakeBackbone {
            rows_done: 0,
            starts: 0,
            finished: 0,
        };
        let mut g = Guide {
            e: &mut e,
            batched: false,
            state: State::default(),
        };
        let voice_a = [[0i32; 11]; 3];
        let voice_b = [[0i32; 11]; 2];
        g.begin(&voice_a, 2.0).unwrap();
        assert!(g.prompt_step(&voice_a).unwrap());
        g.clear(); // cancelled mid-prompt
        assert_eq!(None, g.state.mixing());
        assert!(!g.prompt_step(&voice_a).unwrap());
        g.begin(&voice_b, 1.5).unwrap(); // the next request names another reference
        while g.prompt_step(&voice_b).unwrap() {}
        assert_eq!(2, g.e.starts);
        assert_eq!(1, g.e.finished);
        assert_eq!(Some(1.5), g.state.mixing());
        g.begin(&[], 1.5).unwrap(); // a plain request leaves no guidance behind
        assert_eq!(None, g.state.mixing());
        assert!(!g.prompt_step(&voice_b).unwrap());
    }

    struct TestConditional {
        at: usize,
        total: usize,
        chunk_rows: usize,
        chunks: usize,
    }

    impl Conditional for TestConditional {
        fn whole(&self) -> bool {
            self.at == self.total
        }
        fn chunk(&mut self) -> Result<()> {
            if self.at >= self.total {
                return Err(GuidanceError::BadPromptChunk);
            }
            self.at = (self.at + self.chunk_rows).min(self.total);
            self.chunks += 1;
            Ok(())
        }
    }

    /// Mirrors guidance.154: CFG prompt rounds: the guide's every row runs
    /// before the first frame, even when the conditional takes one chunk.
    #[test]
    fn cfg_prompt_rounds_the_guides_every_row_runs_before_the_first_frame() {
        let voice = [[0i32; 11]; 5];
        // (total, from, rows a chunk)
        for (total, from, chunk_rows) in [
            (40usize, 0usize, 1024usize),
            (40, 28, 1024),
            (40, 28, 4),
            (3, 0, 1),
        ] {
            for guide_rows in [1usize, voice.len()] {
                let mut e = FakeBackbone {
                    rows_done: 0,
                    starts: 0,
                    finished: 0,
                };
                let mut g = Guide {
                    e: &mut e,
                    batched: false,
                    state: State::default(),
                };
                let mut c = TestConditional {
                    at: from,
                    total,
                    chunk_rows,
                    chunks: 0,
                };
                let rows = &voice[..guide_rows];
                let mut round = 0usize;
                while !prompt_round(Some(&mut g), rows, 2.0, round == 0, &mut c).unwrap() {
                    round += 1;
                }
                assert_eq!(1, g.e.starts);
                assert_eq!(1, g.e.finished);
                assert!(g.whole(rows) && c.whole());
                assert_eq!((total - from).div_ceil(chunk_rows), c.chunks);
                assert_eq!(Some(2.0), g.state.mixing());
            }
            let mut c = TestConditional {
                at: from,
                total,
                chunk_rows,
                chunks: 0,
            };
            let mut round = 0usize; // no guide: one conditional chunk a round, as before
            while !prompt_round::<Guide<'_, FakeBackbone>, _>(
                None,
                &voice,
                2.0,
                round == 0,
                &mut c,
            )
            .unwrap()
            {
                round += 1;
            }
            assert_eq!(c.chunks, round + 1);
        }
    }
}
