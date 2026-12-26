//! Unlimited-OCR-2 on the lane host: a pure-host slice of the prefill gate
//! and page token bounds. The Metal `Model`, tower and decoder launches are
//! not ported (see the crate docs).
//!
//! Port of host-testable pieces of `zig/src/families/uocr/serve.zig` (307 lines).

use crate::config as cfg;
use crate::generate::Guard;
use crate::preprocess;
use crate::prompt::{self, Prompt, Step};

/// Prompt rows a prefill pass takes at once; larger prompts run in chunks of these.
/// Upstream: `serve.zig:20  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 2048;

/// The most image tokens one page takes: the global view and the widest tile grid gundam mode picks.
/// Upstream: `serve.zig:23  pub fn maxPageTokens`.
#[must_use]
pub fn max_page_tokens() -> u32 {
    let g = cfg::side(cfg::BASE_SIZE);
    let t = cfg::side(cfg::TILE_SIZE);
    let mut most = 0usize;
    for across in 1..=preprocess::MAX_TILES {
        for down in 1..=preprocess::MAX_TILES / across {
            if across * down < preprocess::MIN_TILES {
                continue;
            }
            most = most.max((t * across + 1) * (t * down));
        }
    }
    (g * (g + 1) + 1 + most) as u32
}

/// A page in base mode alone: the 1024 view's tokens.
/// Upstream: `serve.zig:35  pub fn basePageTokens`.
#[must_use]
pub fn base_page_tokens() -> u32 {
    let g = cfg::side(cfg::BASE_SIZE);
    (g * (g + 1) + 1) as u32
}

/// Serve refusals from `serve.zig:149-220`'s `prefillFn`, `queueFn`, `verifyFn`,
/// `keepFn`, `draftFn`, `advance`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UocrBusy,
    UocrPromptTooLong,
    UocrImageRows,
    UocrUnknownStream,
    UocrBadToken,
    UocrBadWindows,
    UocrHasNoDrafts,
    UocrHasNoDraftHead,
    UocrNothingDecoded,
    UocrImageShape,
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UocrBusy => "UocrBusy",
            Error::UocrPromptTooLong => "UocrPromptTooLong",
            Error::UocrImageRows => "UocrImageRows",
            Error::UocrUnknownStream => "UocrUnknownStream",
            Error::UocrBadToken => "UocrBadToken",
            Error::UocrBadWindows => "UocrBadWindows",
            Error::UocrHasNoDrafts => "UocrHasNoDrafts",
            Error::UocrHasNoDraftHead => "UocrHasNoDraftHead",
            Error::UocrNothingDecoded => "UocrNothingDecoded",
            Error::UocrImageShape => "UocrImageShape",
            Error::Cancelled => "Cancelled",
        })
    }
}
impl std::error::Error for Error {}

/// The host-side sizes and cache state of the Metal decoder (`decoder.zig:64-96`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostDecoder {
    pub cap: usize,
    pub rows: usize,
    pub len: usize,
    pub words: usize,
    pub masks: Vec<u32>,
}

impl HostDecoder {
    #[must_use]
    pub fn new(cap: usize, rows: usize) -> HostDecoder {
        HostDecoder {
            cap,
            rows,
            len: 0,
            words: 0,
            masks: Vec::new(),
        }
    }

    /// The shape and cancellation gate of `decoder.zig:166  pub fn prefill`,
    /// without the Metal forward: a cancelled call leaves `len` untouched and
    /// commits nothing.
    ///
    /// # Errors
    /// [`Error::UocrPromptTooLong`], [`Error::UocrImageRows`] or [`Error::Cancelled`].
    pub fn prefill(
        &mut self,
        p: &Prompt,
        image_rows: &[u16],
        mut is_cancelled: impl FnMut() -> bool,
    ) -> Result<(), Error> {
        let n = p.len();
        if n == 0 || n > self.cap {
            return Err(Error::UocrPromptTooLong);
        }
        let images = p
            .ids
            .iter()
            .filter(|&&id| id == cfg::IMAGE_TOKEN)
            .count();
        if image_rows.len() != images * cfg::HIDDEN {
            return Err(Error::UocrImageRows);
        }
        if is_cancelled() {
            return Err(Error::Cancelled);
        }
        // upload(p): the prompt's candidate rows become the decoder's masks
        let need = (p.masks.len() * 4).max(16);
        if self.masks.len() * 4 < need {
            self.masks = vec![0u32; need / 4];
        }
        if !p.masks.is_empty() {
            self.masks[..p.masks.len()].copy_from_slice(&p.masks);
        }
        self.words = p.words;
        self.len = 0;
        let mut s0 = 0usize;
        while s0 < n {
            if is_cancelled() {
                return Err(Error::Cancelled);
            }
            let r = self.rows.min(n - s0);
            // forward(s0, r, true, ...) is a device launch: not ported
            s0 += r;
            self.len = s0;
        }
        Ok(())
    }

    /// `decoder.zig:204  pub fn step`'s host gates; the forward is a device launch.
    ///
    /// # Errors
    /// [`Error::UocrContextFull`] as [`Error::UocrPromptTooLong`], [`Error::UocrBadToken`].
    pub fn step(&mut self, id: u32, _coord: prompt::Coord) -> Result<(), Error> {
        if self.len >= self.cap {
            return Err(Error::UocrPromptTooLong);
        }
        if id as usize >= cfg::VOCAB {
            return Err(Error::UocrBadToken);
        }
        self.len += 1;
        Ok(())
    }
}

/// A host stream: the fields the prefill gate reads (id is only a label).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostStream {
    pub id: String,
    pub prompt: Vec<u32>,
    pub max_new: u32,
    pub images: Vec<HostImage>,
    pub cached: usize,
}

/// One image of a request's prompt: grid, token count, pixel count validated
/// against the layout gate (`serve.zig:118`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostImage {
    pub pixels_len: usize,
    pub gh: u32,
    pub gw: u32,
    pub at: u32,
    pub tokens: u32,
}

/// A host model: the stream claim, decoder sizes and prompt state of
/// `serve.zig:40  pub const Model`, without device handles.
#[derive(Clone, Debug)]
pub struct HostModel {
    pub decoder: HostDecoder,
    pub stream: Option<String>,
    pub prompt: Option<Prompt>,
    pub step: Option<Step>,
    pub guard: Option<Guard>,
}

impl HostModel {
    #[must_use]
    pub fn new(cap: usize, rows: usize) -> HostModel {
        HostModel {
            decoder: HostDecoder::new(cap, rows),
            stream: None,
            prompt: None,
            step: None,
            guard: None,
        }
    }

    /// The claim and cancellation ordering of `serve.zig:149  fn prefillFn`:
    /// busy, prompt-length, cancel before image encoding, cancel after image
    /// encoding, then the prompt positions and the decoder's prefill gate.
    /// The image tower's GPU encode is skipped; its shape check is kept.
    ///
    /// # Errors
    /// [`Error::UocrBusy`], [`Error::UocrPromptTooLong`], [`Error::Cancelled`],
    /// [`Error::UocrImageShape`], [`Error::UocrImageRows`].
    pub fn prefill(
        &mut self,
        stream: &HostStream,
        mut is_cancelled: impl FnMut() -> bool,
    ) -> Result<(), Error> {
        if self.stream.is_some() {
            return Err(Error::UocrBusy);
        }
        let ids = &stream.prompt;
        if ids.is_empty()
            || ids.len() + stream.max_new.max(1) as usize - 1 > self.decoder.cap
        {
            return Err(Error::UocrPromptTooLong);
        }
        if is_cancelled() {
            return Err(Error::Cancelled);
        }
        // encodeImages: per-image cancel checks and shape gate (`serve.zig:99-131`).
        let g = cfg::side(cfg::BASE_SIZE);
        let t = cfg::side(cfg::TILE_SIZE);
        let global_px = 3 * cfg::BASE_SIZE * cfg::BASE_SIZE;
        let tile_px = 3 * cfg::TILE_SIZE * cfg::TILE_SIZE;
        for img in &stream.images {
            if is_cancelled() {
                return Err(Error::Cancelled);
            }
            let tiles = if img.gw as usize * img.gh as usize > 1 {
                img.gw as usize * img.gh as usize
            } else {
                0
            };
            if img.pixels_len != global_px + tiles * tile_px {
                return Err(Error::UocrImageShape);
            }
        }
        // encodeImages lays out one row block per image token the stream's
        // images carry (`serve.zig:99-131`); the encoder itself is omitted.
        let total: usize = stream.images.iter().map(|i| i.tokens as usize).sum();
        let rows = vec![0u16; total * cfg::HIDDEN];
        let _ = (g, t);
        if is_cancelled() {
            return Err(Error::Cancelled);
        }
        let p = match prompt::positions(ids.clone()) {
            Ok(p) => p,
            Err(prompt::Error::UocrNoImage) => {
                // `positions` would refuse; the gate reaches prefill only with
                // an image token in the prompt. Keep explicit refusal.
                return Err(Error::UocrImageRows);
            }
        };
        self.decoder.prefill(&p, &rows, &mut is_cancelled)?;
        self.guard = Some(Guard::init(&p));
        self.step = Some(Step::init(&p));
        self.prompt = Some(p);
        self.stream = Some(stream.id.clone());
        Ok(())
    }

    /// `serve.zig:184  fn advance`: refusals in order, then the guard and step update.
    ///
    /// # Errors
    /// [`Error::UocrUnknownStream`], [`Error::UocrBadToken`], [`Error::UocrPromptTooLong`].
    pub fn advance(&mut self, stream_id: &str, id: u32) -> Result<u32, Error> {
        if self.stream.as_deref() != Some(stream_id) {
            return Err(Error::UocrUnknownStream);
        }
        if id as usize >= cfg::VOCAB {
            return Err(Error::UocrBadToken);
        }
        let step = self.step.as_mut().ok_or(Error::UocrUnknownStream)?;
        let coord = step.next(id);
        if let Some(g) = self.guard.as_mut() {
            g.take(id);
        }
        self.decoder.step(id, coord)?;
        let g = self.guard.as_ref().ok_or(Error::UocrUnknownStream)?;
        Ok(g.pick(&vec![0u16; cfg::VOCAB]))
    }

    /// `serve.zig:141  fn releaseFn`.
    pub fn release(&mut self, stream_id: &str) {
        if self.stream.as_deref() != Some(stream_id) {
            return;
        }
        self.prompt = None;
        self.step = None;
        self.guard = None;
        self.stream = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Probe {
        at: usize,
        cancel_after: usize,
    }

    impl Probe {
        fn cancelled(&mut self) -> bool {
            self.at += 1;
            self.at > self.cancel_after
        }
    }

    fn fake_stream(ids: &[u32]) -> HostStream {
        HostStream {
            id: "cancel-test".to_string(),
            prompt: ids.to_vec(),
            max_new: 4,
            images: Vec::new(),
            cached: 0,
        }
    }

    fn fake_model() -> HostModel {
        HostModel::new(cfg::MAX_CONTEXT, 0)
    }

    /// Mirrors `serve.zig:225`.
    #[test]
    fn a_pages_token_bounds() {
        assert_eq!(273, base_page_tokens());
        assert!(max_page_tokens() > base_page_tokens());
    }

    /// Mirrors `serve.zig:255` (`port-added`: host stream/model seams replace
    /// `lanes.Stream` and the Metal decoder).
    #[test]
    fn a_request_cancelled_before_image_encoding_stops_before_the_tower() {
        let mut probe = Probe {
            at: 0,
            cancel_after: 0,
        };
        let mut s = fake_stream(&[cfg::IMAGE_TOKEN, 10, 11]);
        let mut m = fake_model();
        let global_px = 3 * cfg::BASE_SIZE * cfg::BASE_SIZE;
        s.images.push(HostImage {
            pixels_len: global_px,
            gh: 1,
            gw: 1,
            at: 0,
            tokens: 2,
        });
        assert_eq!(
            m.prefill(&s, || probe.cancelled()),
            Err(Error::Cancelled)
        );
        assert_eq!(1, probe.at); // the first check alone: no encode ran
        assert!(m.stream.is_none() && m.prompt.is_none());
    }

    /// Mirrors `serve.zig:270`.
    #[test]
    fn a_request_cancelled_between_encoding_and_the_prefill_keeps_the_model_unclaimed() {
        let mut probe = Probe {
            at: 0,
            cancel_after: 1,
        };
        let s = fake_stream(&[cfg::IMAGE_TOKEN, 10, 11]);
        let mut m = fake_model();
        assert_eq!(
            m.prefill(&s, || probe.cancelled()),
            Err(Error::Cancelled)
        );
        assert_eq!(2, probe.at); // checks before and after the (empty) encode
        assert!(m.stream.is_none() && m.prompt.is_none());
    }

    /// Mirrors `serve.zig:282`.
    #[test]
    fn a_request_cancelled_before_the_first_prefill_chunk_writes_no_cache() {
        let mut probe = Probe {
            at: 0,
            cancel_after: 0,
        };
        let p = prompt::positions(vec![cfg::IMAGE_TOKEN, 10, 11]).unwrap();
        let rows = vec![0u16; cfg::HIDDEN];
        let mut d = HostDecoder::new(8, 2);
        assert_eq!(
            d.prefill(&p, &rows, || probe.cancelled()),
            Err(Error::Cancelled)
        );
        assert_eq!(0, d.len); // nothing committed
    }

    /// Mirrors `serve.zig:296`.
    #[test]
    fn a_request_that_is_never_cancelled_reaches_the_decoders_shape_gate() {
        let mut probe = Probe {
            at: 0,
            cancel_after: 100,
        };
        let s = fake_stream(&[cfg::IMAGE_TOKEN, 10, 11]);
        let mut m = fake_model();
        assert_eq!(
            m.prefill(&s, || probe.cancelled()),
            Err(Error::UocrImageRows)
        ); // past both checks, into prefill unchanged
        assert!(m.stream.is_none() && m.prompt.is_none());
    }
}
