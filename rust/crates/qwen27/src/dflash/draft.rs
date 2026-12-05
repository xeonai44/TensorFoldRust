//! A serialized host owns this draft helper while the target model and
//! stable runner remain borrowed.
//!
//! Port of `zig/src/native/qwen27_draft.zig` (93 lines) — the host's draft
//! half: the tap takeover, the reset/prompt/advance walks, and the batch
//! over one verified round. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::sync::OwnedPass;

use crate::decode_round::Runner;
use crate::dflash::generation::{GenResult, Generation};
use crate::dflash::operators::Mode;
use crate::dflash::runtime_model::Model as DraftModel;

/// Why a draft half refused (upstream qwen27_draft.zig's error set over the
/// walks').
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    TargetBinding,
    BadDraftBatch,
    BadWalk,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::TargetBinding => "the drafter does not bind this runner",
            Error::BadDraftBatch => "the verified round's batch is malformed",
            Error::BadWalk => "the draft walk refused",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}



/// One drafted batch (upstream api.serial_host.Batch's stats shape).
#[derive(Debug, Default, Clone)]
pub struct Batch {
    pub tokens: Vec<u32>,
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub min_rows: u32,
}

/// The draft half (upstream qwen27_draft.zig:8  Draft).
pub struct Draft {
    runner: *mut Runner,
    model: *mut DraftModel,
    generation: Option<Generation>,
    previous_capture: bool,
    previous_taps: [usize; 5],
    first_batch: bool,
}

impl Draft {
    /// The drafter's load and attach (upstream qwen27_draft.zig:12  open —
    /// the port's load returns the model; the caller drops it or passes it
    /// to `attach`; the runner and target ride the raw-pointer bridge).
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's pointer signatures
    pub fn open(
        runner: *mut Runner,
        dir: &str,
        mode: Mode,
    ) -> Result<(Box<DraftModel>, Box<Draft>), Error> {
        let r = unsafe { &mut *runner };
        if r.slots() != 1 {
            return Err(Error::TargetBinding);
        }
        let model: Box<DraftModel> =
            DraftModel::load(r.model_ptr(), dir, mode).map_err(|_| Error::BadWalk)?;
        let draft = Self::attach(runner, &model, true)?;
        // attach cloned the model for the generation's raw pointer; this
        // open's return carries the caller's box
        Ok((model, draft))
    }

    /// The tap takeover (upstream qwen27_draft.zig:24  attach): the
    /// runner's capture and tap ids saved, the generation built, and both
    /// restored when it refuses.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn attach(
        runner: *mut Runner,
        model: &DraftModel,
        _owns_model: bool,
    ) -> Result<Box<Draft>, Error> {
        let r = unsafe { &mut *runner };
        if r.slots() != 1 || !std::ptr::eq(model.backend.target, r.model_ptr()) {
            return Err(Error::TargetBinding);
        }
        let previous_capture = r.capture_taps_state();
        let previous_taps = r.taps_ids();
        r.capture_taps(true);
        r.taps_set_ids(model.graph.config.taps.map(|t| t as usize));
        // the generation takes the model's raw pointer (the runner's
        // bridge; the caller's model box stays the owner)
        let model: *mut DraftModel = Box::into_raw(Box::new(unsafe {
            std::ptr::read(model as *const DraftModel)
        }));
        let generation = Generation::init(runner, model);
        if generation.is_err() {
            r.capture_taps(previous_capture);
            r.taps_set_ids(previous_taps);
            return Err(Error::BadWalk);
        }
        Ok(Box::new(Draft {
            runner,
            model,
            generation: generation.ok(),
            previous_capture,
            previous_taps,
            first_batch: true,
        }))
    }

    /// The round's reset (upstream qwen27_draft.zig:45  reset).
    pub fn reset(&mut self) -> Result<(), Error> {
        let r = unsafe { &mut *self.runner };
        r.reset(0).map_err(|_| Error::BadWalk)?;
        unsafe { (*self.model).reset() }.map_err(|_| Error::BadWalk)?;
        self.first_batch = true;
        Ok(())
    }

    /// One prompt chunk (upstream qwen27_draft.zig:52  promptChunk).
    pub fn prompt_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), Error> {
        let g = self.generation.as_mut().ok_or(Error::BadWalk)?;
        g.prompt_chunk(ids, last).map_err(|_| Error::BadWalk)?;
        if last {
            self.first_batch = true;
        }
        Ok(())
    }

    /// Prompt rows with decoded rows' arithmetic (upstream qwen27_draft.zig
    /// :58  decodeChunk).
    pub fn decode_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), Error> {
        let g = self.generation.as_mut().ok_or(Error::BadWalk)?;
        g.decode_chunk(ids, last).map_err(|_| Error::BadWalk)?;
        if last {
            self.first_batch = true;
        }
        Ok(())
    }

    /// One decoded token (upstream qwen27_draft.zig:64  advance).
    pub fn advance(&mut self, token: u32) -> Result<(), Error> {
        let g = self.generation.as_mut().ok_or(Error::BadWalk)?;
        g.advance(token).map_err(|_| Error::BadWalk)?;
        self.first_batch = true;
        Ok(())
    }

    /// The drafter's proposal tree (the lanes backend's draft walk).
    pub fn propose(&mut self, pending: u32, nodes: u32) -> Result<crate::dflash::selector::Tree, Error> {
        let g = self.generation.as_mut().ok_or(Error::BadWalk)?;
        g.propose(pending, nodes).map_err(|_| Error::BadWalk)
    }

    /// The generation's read (the lanes backend's walks).
    pub fn generation(&self) -> Option<&Generation> {
        self.generation.as_ref()
    }

    /// The generation's write (the lanes backend's walks).
    pub fn generation_mut(&mut self) -> Option<&mut Generation> {
        self.generation.as_mut()
    }

    /// The kept rows' taps into the drafter's ring (the lanes backend's
    /// absorb; the taps the keep gathered in path order).
    pub fn absorb_gathered(&mut self, rows: u32) -> Result<(), Error> {
        let g = self.generation.as_mut().ok_or(Error::BadWalk)?;
        let taps = g.taps_buffer();
        g.absorb_ring(taps, rows).map_err(|_| Error::BadWalk)
    }

    /// One verified round as the serial host's batch (upstream
    /// qwen27_draft.zig:69  batch).
    pub fn batch(&mut self, budget: u32, eos: &[u32]) -> Result<Batch, Error> {
        if budget == 0 {
            return Ok(Batch::default());
        }
        let g = self.generation.as_mut().ok_or(Error::BadWalk)?;
        let result: GenResult = g
            .run_round(budget, 15, eos, !self.first_batch)
            .map_err(|_| Error::BadWalk)?;
        if result.tokens.is_empty()
            || result.tokens.len() > 16usize.min(budget as usize)
            || result.verified < result.rounds
        {
            return Err(Error::BadDraftBatch);
        }
        self.first_batch = false;
        Ok(Batch {
            rounds: result.rounds,
            drafted: result.verified - result.rounds,
            accepted: result.matched,
            min_rows: result.min_rows,
            tokens: result.tokens,
        })
    }
}

// Safety: the draft's raw pointers are the runner's and the model's; the
// serialized host's worker thread owns them (the driver's contract).
unsafe impl Send for Draft {}

impl Drop for Draft {
    fn drop(&mut self) {
        // the generation's walk ends; the runner's taps and capture restore
        unsafe { (*self.runner).capture_taps(self.previous_capture) };
        unsafe { (*self.runner).taps_set_ids(self.previous_taps) };
        unsafe { drop(Box::from_raw(self.model)) };
    }
}

/// The encoder-pool witness (the draft walks' encoders ride the runner's
/// pool; the pass opens per walk like the other families').
#[allow(dead_code)]
fn _encoder_witness() -> Option<OwnedPass> {
    None
}
