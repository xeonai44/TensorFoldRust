//! One stream through lanes over any `Target` for gates; passes `NoDraft`
//! (drafts off) and `Oracle` (corrupted serial).
//!
//! Port of `zig/src/families/deepseek_v41/draft/drive.zig` (92 lines) and its
//! `drive_test.zig` (33 lines) on the CPU twin.

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::{Config, Engine, Error, Spec, Stream};

use crate::draft_costs;
use crate::draft_dspark::{Markov, Shape};
use crate::draft_iface::{Ask, Pass, Proposal, Taps, Target, named_error};
use crate::draft_lanes::{Lanes, Options};

/// `drive.zig:9  pub const Result`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Generated {
    pub tokens: Vec<u32>,
    pub drafted: u64,
    pub accepted: u64,
    /// Oracle only: asks whose anchor was not the serial decode's token there
    /// (the stream had already diverged). `generate` leaves it 0.
    pub off_anchor: u64,
}

/// `drive.zig:17  pub const NoDraft`: drafts off.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoDraft;

impl NoDraft {
    #[must_use]
    pub fn new() -> NoDraft {
        NoDraft
    }
}

impl Pass for NoDraft {
    fn ingest(
        &mut self,
        _slot: u32,
        _start: u64,
        _taps: Taps<'_>,
        _rows: &[u32],
    ) -> Result<(), Error> {
        Ok(())
    }

    fn propose(&mut self, _asks: &[Ask], _out: &mut [Proposal<'_>]) -> Result<(), Error> {
        Err(named_error("NoDrafter"))
    }

    fn reset(&mut self, _slot: u32) {}

    fn markov(&self) -> Option<Markov<'_>> {
        None
    }
}

/// Drafts `serial[j]` (position `prompt_len + j`); round r corrupts draft
/// `(r/4)%block` if `r%4 == 1`, draft 0 if `r%4 == 3`.
///
/// `drive.zig:33  pub const Oracle`.
#[derive(Clone, Debug)]
pub struct Oracle {
    pub serial: Vec<u32>,
    pub prompt_len: u64,
    pub vocab: u32,
    pub round: u64,
    pub off_anchor: u64,
}

impl Oracle {
    #[must_use]
    pub fn new(serial: Vec<u32>, prompt_len: u64, vocab: u32) -> Oracle {
        Oracle {
            serial,
            prompt_len,
            vocab,
            round: 0,
            off_anchor: 0,
        }
    }

    fn at(&self, pos: u64) -> u32 {
        if pos < self.prompt_len {
            return self.vocab - 1;
        }
        let j = pos - self.prompt_len;
        if (j as usize) < self.serial.len() {
            self.serial[j as usize]
        } else {
            self.vocab - 1
        }
    }
}

impl Pass for Oracle {
    fn ingest(
        &mut self,
        _slot: u32,
        _start: u64,
        _taps: Taps<'_>,
        _rows: &[u32],
    ) -> Result<(), Error> {
        Ok(())
    }

    fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
        for (a, o) in asks.iter().zip(out.iter_mut()) {
            if a.anchor != self.at(a.start) {
                self.off_anchor += 1;
            }
            let b = o.drafts.len();
            for i in 0..b {
                o.drafts[i] = self.at(a.start + 1 + i as u64);
                o.conf[i] = 0.9f32;
            }
            let wrong: Option<usize> = match self.round % 4 {
                1 => Some(((self.round / 4) % b as u64) as usize),
                3 => Some(0),
                _ => None,
            };
            if let Some(i) = wrong {
                o.drafts[i] = (o.drafts[i] + 1) % self.vocab;
            }
            self.round += 1;
        }
        Ok(())
    }

    fn reset(&mut self, _slot: u32) {}

    fn markov(&self) -> Option<Markov<'_>> {
        None
    }
}

/// `max_new` tokens after `prompt` through lanes (one slot, greedy), the
/// target's first choice included.
///
/// Upstream: `drive.zig:73  pub fn generate`.
///
/// # Errors
/// The lanes core's or the target's refusal.
pub fn generate<'a>(
    target: &'a mut dyn Target,
    pass: &'a mut dyn Pass,
    shape: Shape,
    prompt: &[u32],
    max_new: u32,
    drafts: bool,
) -> Result<Generated, Error> {
    let costs = draft_costs::defaults(64);
    let spec = crate::draft_spec::Settings::from_env().map_err(|_| Error::InvalidEnvironment)?;
    let opts = Options {
        shape,
        slots: 1,
        spec,
        ..Options::default()
    };
    let mut lanes = Lanes::init(target, pass, costs, opts)?;
    let facts = lanes.model(64)?;
    let cfg = Config::new(&facts.as_model(), 16, 15)?;
    let mut clock = FixedClock::default();
    let trim = lanes.attach();
    let mut spec_stream = Spec::new("gate", prompt, max_new);
    spec_stream.drafts = drafts;
    let mut stream = Box::new(Stream::init(spec_stream));
    let (drafted, accepted) = {
        let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
        engine.trim = trim;
        let ptr = &mut *stream as *mut Stream<'_>;
        // Safety: the stream is boxed, unmoved and alive until the engine
        // releases it (the lanes crate's invariants, lib.rs).
        unsafe { engine.add_stream(ptr)? };
        while engine.active_count() > 0 {
            engine.step()?;
        }
        (engine.drafted, engine.accepted)
    };
    let tokens = stream.emitted().to_vec();
    drop(stream);
    lanes.report_spec();
    Ok(Generated {
        tokens,
        drafted,
        accepted,
        off_anchor: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft_twin::{Dims, Twin};

    /// Mirrors `drive_test.zig:8` test "oracle drafts and no drafts both give
    /// the serial decode".
    #[test]
    fn oracle_drafts_and_no_drafts_both_give_the_serial_decode() {
        let dims = Dims::default();
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3];
        let max_new = 90u32;
        let want = {
            let mut t = Twin::new(dims, 1);
            t.serial(0, &prompt, max_new as usize, None, None)
                .expect("twin serial decode")
        };
        let shape = Shape {
            block: dims.block,
            window: dims.window,
            hidden: dims.dim,
            candidates: 8,
            ..Shape::default()
        };
        for drafts in [false, true] {
            let mut t = Twin::new(dims, 2);
            let mut nd = NoDraft::new();
            let mut o = Oracle {
                serial: want.clone(),
                prompt_len: prompt.len() as u64,
                vocab: dims.vocab,
                round: 0,
                off_anchor: 0,
            };
            let pass: &mut dyn Pass = if drafts { &mut o } else { &mut nd };
            let r = generate(&mut t, pass, shape, &prompt, max_new, drafts)
                .expect("drive generate");
            assert_eq!(want, r.tokens);
            if drafts {
                assert_eq!(0, o.off_anchor);
                assert!(r.accepted > 0 && r.accepted < r.drafted);
                assert!(o.round >= 8);
            } else {
                assert_eq!(0, r.drafted);
            }
        }
    }

    /// Port-added: `NoDraft::propose` refuses with the upstream error name, and
    /// `Oracle::at` pads out-of-serial positions with the last vocab token.
    #[test]
    fn no_draft_refuses_and_oracle_pads_with_the_last_token() {
        use crate::draft_dspark::Params;
        let mut nd = NoDraft::new();
        let asks = [Ask {
            slot: 0,
            anchor: 1,
            start: 0,
            params: Params::default(),
        }];
        let mut drafts = [0u32; 2];
        let mut conf = [0.0f32; 2];
        let mut out = [Proposal {
            drafts: &mut drafts,
            conf: &mut conf,
            cand: None,
            base: None,
        }];
        assert!(nd
            .propose(&asks, &mut out)
            .unwrap_err()
            .to_string()
            .contains("NoDrafter"));
        let o = Oracle::new(vec![5, 6], 2, 10);
        assert_eq!(9, o.at(0));
        assert_eq!(9, o.at(1));
        assert_eq!(5, o.at(2));
        assert_eq!(6, o.at(3));
        assert_eq!(9, o.at(4));
    }
}
