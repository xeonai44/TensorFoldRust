//! Gemma 4 dense behind the lane engine's backend: the host-reported facts,
//! capabilities, prompt admission and image-span planning.
//!
//! Port of the host side of `zig/src/families/gemma4/backend.zig` (510
//! lines). The Metal buffers, forwards, prompt passes, draws and residency
//! callbacks stay device-bound gaps.

use tensorfold_lanes::config::{Cost, Model};

use crate::config;
use crate::state;

/// Backend options (backend.zig:15 `Options`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub capacity: usize,
    pub streams: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            capacity: 0,
            streams: 8,
        }
    }
}

/// Total rows a shared round is timed at beyond one window (the forward's
/// cost grows past 16 rows: tensor-op compute) (backend.zig:481
/// `shared_widths`).
pub const SHARED_WIDTHS: [usize; 5] = [32, 48, 64, 96, 128];

/// A row's allowed-token bits (structured output): one bit a logit
/// (backend.zig:486 `mask_words`).
pub const MASK_WORDS: usize = config::VOCAB.div_ceil(32);

/// The vtable flags the Metal backend sets (backend.zig:138 `backend`). The
/// port models them as a record; the trait methods read these constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub prefill_step: bool,
    pub reports_fill: bool,
    pub cancel_prefill: bool,
    pub prepare_features: bool,
    pub features: bool,
    pub chunk_invariant: bool,
}

/// Every kernel keeps a row's bits at any window width and beside any other
/// stream's rows; the backend steps prompt passes, reports fill, keeps a
/// cancelled one's chunks and serves taps; it never caps its chunks
/// (backend.zig:488,180).
pub const CAPABILITIES: Capabilities = Capabilities {
    prefill_step: true,
    reports_fill: true,
    cancel_prefill: true,
    prepare_features: true,
    features: true,
    chunk_invariant: false,
};

/// The backend's host-owned state (the non-Metal fields of backend.zig:17
/// `Metal`): options, timed window costs and the shared-width costs.
#[derive(Clone, Debug)]
pub struct Host {
    pub options: Options,
    /// A window's forward ms by rows, timed by measure(); none until then
    /// (backend.zig:33).
    pub costs: [Cost; state::MAX_ROWS],
    pub timed: usize,
    /// Wider forwards' ms by total rows, timed at load (backend.zig:36).
    pub shared: [Cost; SHARED_WIDTHS.len()],
    pub shared_timed: usize,
    pub generation: u64,
    pub prompt_generation: u64,
    /// GEMMA_DRAFT_TRACE: each verify's rows and wall time on stderr
    /// (backend.zig:39).
    pub trace: bool,
    /// Whether the drafter keeps a context with a kept state (DFlash does);
    /// the MTP assistant reads the target's alone (backend.zig:41).
    pub resume_needs_draft: bool,
}

impl Host {
    /// A host backend at `options` before any measurement.
    #[must_use]
    pub fn new(options: Options) -> Host {
        let mut costs = [Cost { width: 0, ms: 0.0 }; state::MAX_ROWS];
        for (c, row) in costs.iter_mut().zip(1..) {
            c.width = row as u32;
        }
        let mut shared = [Cost { width: 0, ms: 0.0 }; SHARED_WIDTHS.len()];
        for (c, &rows) in shared.iter_mut().zip(SHARED_WIDTHS.iter()) {
            c.width = rows as u32;
        }
        Host {
            options,
            costs,
            timed: 0,
            shared,
            shared_timed: 0,
            generation: 0,
            prompt_generation: 0,
            trace: false,
            resume_needs_draft: true,
        }
    }

    /// The lanes facts this backend reports (backend.zig:94 `facts`).
    #[must_use]
    pub fn facts(&self) -> Model<'_> {
        Model {
            exact_width: state::MAX_ROWS as u32,
            hidden_rows: true,
            batch_rows: state::PROMPT_ROWS as u32,
            max_streams: self.options.streams,
            streams_exact: true,
            window_costs: &self.costs[..self.timed],
            shared_costs: &self.shared[..self.shared_timed],
            ..Model::default()
        }
    }

    /// One tapped row's bytes: every tap's hidden row, bf16 (backend.zig:165
    /// `tapBytes`).
    #[must_use]
    pub fn tap_bytes(&self, taps: u32, hidden: usize) -> usize {
        taps as usize * hidden * 2
    }
}

/// Why a prompt or image was refused (backend.zig:252,318).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidGemmaPrompt,
    InvalidGemmaImage,
    NoGemmaVision,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidGemmaPrompt => "InvalidGemmaPrompt",
            Error::InvalidGemmaImage => "InvalidGemmaImage",
            Error::NoGemmaVision => "NoGemmaVision",
        })
    }
}

impl std::error::Error for Error {}

/// The cache capacity a prompt pass allocates: at most the backend's
/// capacity, rounded up to whole 64-row blocks with `max_rows` slack
/// (backend.zig:252-253 `opening`).
///
/// # Errors
/// [`Error::InvalidGemmaPrompt`] for an empty prompt or one past capacity.
pub fn prompt_capacity(
    capacity: usize,
    ids_len: usize,
    max_new: u32,
    max_rows: usize,
) -> Result<usize, Error> {
    if ids_len == 0 || ids_len + max_new as usize > capacity {
        return Err(Error::InvalidGemmaPrompt);
    }
    Ok(capacity.min((ids_len + max_new as usize + max_rows).div_ceil(64) * 64))
}

/// The saved state's resume decision (backend.zig:260-269): a state inside an
/// image is not resumed; a drafting stream resumes only a state kept with its
/// drafter's context when it has taps and this backend needs one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resume {
    pub restore: bool,
    pub reuse_failed: bool,
    pub cached: usize,
}

/// One image's prompt span as the opening rule reads it: `at`, `tokens`,
/// and grid sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub at: usize,
    pub tokens: u32,
    pub gh: u32,
    pub gw: u32,
}

/// Decide whether a saved state at `snap_at` resumes (backend.zig:260).
#[must_use]
pub fn resume(
    snap_at: u32,
    ids_len: usize,
    images: &[ImageSpan],
    snap_has_draft: bool,
    prompt_has_taps: bool,
    stream_drafts: bool,
    resume_needs_draft: bool,
) -> Resume {
    let at = snap_at as usize;
    // an image's rows see each other: a state inside one is not resumed
    let mut inside = false;
    for im in images {
        inside = inside || (im.at < at && at < im.at + im.tokens as usize);
    }
    let drafter_less =
        stream_drafts && prompt_has_taps && !snap_has_draft && resume_needs_draft;
    if at < ids_len && !inside && !drafter_less {
        Resume {
            restore: true,
            reuse_failed: false,
            cached: at,
        }
    } else {
        Resume {
            restore: false,
            reuse_failed: true,
            cached: 0,
        }
    }
}

/// The image rows an `encodeImages` pass allocates and the spans it writes
/// (backend.zig:315): each image checked against the prompt and its grid, a
/// span for every image at or after `from`; a missing tower refuses when any
/// row is needed.
///
/// # Errors
/// [`Error::InvalidGemmaImage`] for an image past the prompt or with tokens
/// != gh * gw / 9, [`Error::NoGemmaVision`] when rows are needed and no tower
/// is loaded.
pub fn image_spans(
    images: &[ImageSpan],
    prompt_len: usize,
    from: usize,
    has_vision: bool,
) -> Result<Vec<(usize, u32)>, Error> {
    let mut total = 0usize;
    for im in images {
        if im.at + im.tokens as usize > prompt_len
            || (im.tokens as u64) * 9 != u64::from(im.gh) * u64::from(im.gw)
        {
            return Err(Error::InvalidGemmaImage);
        }
        if im.at >= from {
            total += im.tokens as usize; // one before `from` is in the restored state
        }
    }
    if total == 0 {
        return Ok(Vec::new());
    }
    if !has_vision {
        return Err(Error::NoGemmaVision);
    }
    let mut spans = Vec::new();
    let mut row = 0usize;
    for im in images {
        if im.at < from {
            continue;
        }
        spans.push((row, im.tokens));
        let _ = &mut row;
        row += im.tokens as usize;
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::backend::Backend;
    use tensorfold_lanes::config::Model as LaneModel;
    use tensorfold_lanes::drafted::Drafted;
    use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
    use tensorfold_lanes::fake::Fake;
    use tensorfold_lanes::Stream;

    struct Head;

    impl Drafter for Head {
        fn taps(&self) -> &[u32] {
            &[3, 7]
        }
        fn facts(&self) -> Facts<'_> {
            Facts {
                depth: 2,
                step_ms: 0.5,
                ..Facts::default()
            }
        }
        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }
        fn absorb(&mut self, _items: &[Absorb<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }
        fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }
        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            _out: &mut [&mut [u32]],
        ) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }
        fn release(&mut self, _s: *mut Stream<'_>) {}
    }

    /// Mirrors backend.zig:488: the backend steps its prompt passes, reports
    /// their fill and keeps a cancelled one's chunks (host capability record;
    /// the Metal vtable itself stays a device gap).
    #[test]
    fn gemma_metal_steps_the_backend_steps_its_prompt_passes_reports_their_fill_and_keeps_a_cancelled_ones_chunks()
    {
        let v = CAPABILITIES;
        assert!(v.prefill_step && v.reports_fill && v.cancel_prefill && v.features);
        assert!(!v.chunk_invariant); // the host never caps its chunks
        const { assert!(MASK_WORDS == 8192) };
        let h = Host::new(Options {
            capacity: 512,
            streams: 16,
        });
        let m = h.facts();
        assert_eq!(16, m.exact_width);
        assert_eq!(128, m.batch_rows);
        assert_eq!(16, m.max_streams);
        assert!(m.hidden_rows && m.streams_exact);
        assert!(m.window_costs.is_empty() && m.shared_costs.is_empty());
        assert_eq!(SHARED_WIDTHS, [32, 48, 64, 96, 128]);
        assert_eq!(3 * 2560 * 2, h.tap_bytes(3, 2560));
    }

    /// Adapts backend.zig:496 (zero grant: the assistant and DFlash retain
    /// tapped context): the host facts flow into the drafted wrapper's
    /// allocate-shared-drafts opt-in without changing the target's widths.
    #[test]
    fn gemma_zero_grant_adapts_the_drafted_wrapper_opts_in_shared_drafts_around_the_host_facts() {
        let h = Host::new(Options {
            capacity: 512,
            streams: 16,
        });
        let target = h.facts();
        assert!(!target.allocate_shared_drafts);
        let fake = Fake::new();
        let wrapped = Drafted::init(Box::new(fake), Box::new(Head)).unwrap();
        let facts = wrapped.facts(target);
        assert!(facts.allocate_shared_drafts);
        assert!(facts.mtp && facts.speculate && !facts.speculate_early);
        assert_eq!(1, target.drafts);
        assert_eq!(2, facts.drafts);
        assert_eq!(16, facts.exact_width);
        assert_eq!(128, facts.batch_rows);
        assert!(facts.window_costs.is_empty());
    }

    /// Adapts backend.zig:504 (shared head costs): the assistant's and
    /// DFlash's facts reach the wrapper's shared-draft cap for the host
    /// facts; the full Metal head-cost replay needs the unported host grant
    /// check.
    #[test]
    fn gemma_shared_head_costs_adapts_the_drafted_wrapper_carries_the_host_facts_into_shared_rules()
    {
        let h = Host::new(Options {
            capacity: 512,
            streams: 16,
        });
        let fake = Fake::new();
        let wrapped = Drafted::init(Box::new(fake), Box::new(Head)).unwrap();
        let facts = wrapped.facts(h.facts());
        assert!(facts.allocate_shared_drafts);
        assert_eq!(2, facts.drafts);
        // assistant/dflash facts: depth-capped and shared-able, no chances
        let head = Head;
        let f = head.facts();
        assert!(f.shared_heads && !f.chances && f.confidence_floor.is_none());
        assert!(!f.limit_shared_drafts);
    }

    /// Port-added: the prompt capacity, resume decision and image-span plan
    /// follow backend.zig's opening and encodeImages rules.
    #[test]
    fn port_added_prompt_capacity_resume_and_image_spans_follow_the_opening_rules() {
        assert_eq!(prompt_capacity(512, 1, 1, 16), Ok(64));
        assert_eq!(prompt_capacity(64, 40, 8, 16), Ok(64));
        assert_eq!(prompt_capacity(512, 400, 10, 16), Ok(448));
        assert_eq!(prompt_capacity(4096, 10, 4, 16), Ok(64));
        assert_eq!(prompt_capacity(1024, 64, 16, 16), Ok(128));
        assert_eq!(prompt_capacity(512, 0, 1, 16), Err(Error::InvalidGemmaPrompt));
        assert_eq!(prompt_capacity(100, 90, 11, 16), Err(Error::InvalidGemmaPrompt));

        let im = ImageSpan {
            at: 10,
            tokens: 9,
            gh: 9,
            gw: 9,
        };
        let r = resume(20, 100, &[im], false, true, false, true);
        assert!(r.restore && !r.reuse_failed && r.cached == 20);
        // inside an image: not resumed
        let r = resume(15, 100, &[im], false, true, false, true);
        assert!(!r.restore && r.reuse_failed && r.cached == 0);
        // drafting stream without a drafter context: not resumed when taps are active
        let r = resume(20, 100, &[im], false, true, true, true);
        assert!(r.reuse_failed);
        let r = resume(20, 100, &[im], true, true, true, true);
        assert!(r.restore);
        let r = resume(20, 100, &[im], false, true, true, false);
        assert!(r.restore);
        // at or past the prompt: not resumed
        assert!(resume(100, 100, &[im], true, false, false, true).reuse_failed);

        assert_eq!(image_spans(&[im], 100, 0, true), Ok(vec![(0, 9)]));
        assert_eq!(image_spans(&[im], 100, 11, false), Ok(vec![]));
        assert_eq!(image_spans(&[im], 10, 0, true), Err(Error::InvalidGemmaImage));
        let bad = ImageSpan {
            tokens: 8,
            ..im
        };
        assert_eq!(image_spans(&[bad], 100, 0, true), Err(Error::InvalidGemmaImage));
        assert_eq!(image_spans(&[im], 100, 0, false), Err(Error::NoGemmaVision));
        let _: Option<&dyn Backend> = None;
        let _: LaneModel<'_> = Model::default();
    }
}
