//! Host cone metadata of the DeepSeek V4.1 Metal prompt path: the kept/tail
//! rows and the encoder/decoder layout gate.
//!
//! Port of the host subset of
//! `zig/src/families/deepseek_v41/metal/prompt.zig`: `Opts` (`:35`),
//! `keptOf` (`:65`), `tailRows` (`:70`), `check` (`:75`), `segRows` (`:205`)
//! and the inline walk at `:545`. The prompt buffers, command buffers,
//! kernels, image rows and Engram row I/O stay device/runtime-bound and
//! unported.
//!
//! Labelled adaptations: `Config` is the crate's [`crate::config::Config`]
//! (the prompt row rules only read the backbone layers, window, Engram and
//! DSpark fields, converted to [`crate::ced::CedConfig`]); `windowSlots` uses
//! [`crate::metal_ctx::MAX_ROWS`] (`pipelines.max_rows` 16); overflow-safe
//! `saturating_*` arithmetic replaces Zig's unchecked u32 operations.

use crate::ced::{self, CedConfig};
use crate::config::Config;
use crate::metal_ctx::MAX_ROWS;

/// The prompt path's knobs (`prompt.zig:35  pub const Opts`); reduced to the
/// host row/metadata fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opts {
    /// rows a chunk carries (encoder and decoder passes alike)
    pub chunk: u32,
    /// the cone's kept rows: the last layer's outputs the head and drafting
    /// read (at least the ring's spare rows + 1)
    pub kept: u32,
    /// logits rows and DSpark tap rows at the prompt's end
    pub head_rows: u32,
    pub taps_rows: u32,
    /// index rows scored at once (the scores' memory)
    pub ix_rows: u32,
    /// every decoder layer on every row (the reference the cone must equal)
    pub full: bool,
    /// routed experts on the decode row kernels instead of the grouped
    /// kernels (the reference for them)
    pub expert_loop: bool,
    /// a cold chunk of `seg_min` rows or more runs its first Engram span on
    /// its first `seg` percent of rows first (0: one run)
    pub seg: u32,
    pub seg_min: u32,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            chunk: 4096,
            kept: 128,
            head_rows: 1,
            taps_rows: 128,
            ix_rows: 64,
            full: false,
            expert_loop: false,
            seg: 30,
            seg_min: 512,
        }
    }
}

/// The cone's refusals: the CED decoder-start errors plus the Metal prompt
/// layout rules.
///
/// Upstream: `prompt.zig:75`'s `KvSourceInDecoder`/`TapInEncoder`/
/// `CandidatesAcrossPasses` and `ced.zig:17`'s `NoDecoder`/`EngramInDecoder`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoDecoder,
    EngramInDecoder,
    KvSourceInDecoder,
    TapInEncoder,
    CandidatesAcrossPasses,
}

impl Error {
    /// The upstream error's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::NoDecoder => "NoDecoder",
            Error::EngramInDecoder => "EngramInDecoder",
            Error::KvSourceInDecoder => "KvSourceInDecoder",
            Error::TapInEncoder => "TapInEncoder",
            Error::CandidatesAcrossPasses => "CandidatesAcrossPasses",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<ced::Error> for Error {
    fn from(e: ced::Error) -> Error {
        match e {
            ced::Error::NoDecoder => Error::NoDecoder,
            ced::Error::EngramInDecoder => Error::EngramInDecoder,
            ced::Error::StashGap => Error::NoDecoder,
        }
    }
}

/// The CED rules' view of a full config.
fn ced_config(c: &Config) -> CedConfig {
    CedConfig {
        layers: c.layers,
        window: c.window,
        compress_ratios: c.compress_ratios.items().to_vec(),
        kv_sources: c.kv_sources.items().to_vec(),
        engram_layers: c.engram_layers.items().to_vec(),
    }
}

/// Window slots a layer keeps: the attention window plus one launch's rows
/// (`kv.zig:8  pub fn windowSlots`).
#[must_use]
pub fn window_slots(c: &Config) -> u32 {
    c.window.saturating_add(MAX_ROWS as u32)
}

/// The kept rows the cone runs with: enough that every decoder layer's keys
/// cover its whole window ring.
///
/// Upstream: `prompt.zig:65  pub fn keptOf`.
#[must_use]
pub fn kept_of(c: &Config, o: &Opts) -> u32 {
    let ring = window_slots(c).saturating_sub(c.window).saturating_add(1);
    o.kept.max(ring)
}

/// The tail rows a slot keeps: the decoder's first layer's input cone.
///
/// Upstream: `prompt.zig:70  pub fn tailRows`.
///
/// # Errors
/// The CED decoder-start refusals.
pub fn tail_rows(c: &Config, o: &Opts) -> Result<u32, Error> {
    Ok(ced::suffix_rows(&ced_config(c), kept_of(c, o))?)
}

/// The layers the CED cone needs: no KV source or Engram after the decoder's
/// first layer, taps only in the decoder.
///
/// Upstream: `prompt.zig:75  pub fn check`.
///
/// # Errors
/// [`Error::NoDecoder`]/[`Error::EngramInDecoder`] from `ced.decoderStart`,
/// [`Error::KvSourceInDecoder`] for a KV source after `d`,
/// [`Error::TapInEncoder`] for a DSpark target before `d`, or
/// [`Error::CandidatesAcrossPasses`] when candidate layers span the passes.
pub fn check(c: &Config) -> Result<u32, Error> {
    let d = ced::decoder_start(&ced_config(c))?;
    for l in d + 1..c.layers {
        if c.is_kv_source(l) {
            return Err(Error::KvSourceInDecoder);
        }
    }
    for &t in c.dspark_targets.items() {
        if t < d {
            return Err(Error::TapInEncoder);
        }
    }
    if c.candidate_source >= 0 && c.candidate_source < i64::from(d) {
        for l in d..c.layers {
            if c.uses_candidates(l) {
                return Err(Error::CandidatesAcrossPasses);
            }
        }
    }
    Ok(d)
}

/// A cold chunk's first run of rows: `seg` percent of them (0: the chunk runs
/// whole).
///
/// Upstream: `prompt.zig:205  fn segRows`.
#[must_use]
pub fn seg_rows(o: &Opts, rows: u32) -> u32 {
    if o.seg == 0 || rows < o.seg_min {
        return 0;
    }
    #[allow(clippy::cast_possible_truncation)]
    let m = (u64::from(rows) * u64::from(o.seg) / 100) as u32;
    if m == 0 || m >= rows { 0 } else { m }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `prompt.zig:545  test "the cone's rows by layer under the
    /// release config: kept 128, the ring's spare rows"`.
    #[test]
    fn the_cones_rows_by_layer_under_the_release_config() {
        let c = Config::default();
        let o = Opts::default();
        assert_eq!(128, kept_of(&c, &o));
        assert_eq!(17, kept_of(&c, &Opts { kept: 1, ..o }));
        assert_eq!(128 + 20 * 127, tail_rows(&c, &o).unwrap());
        assert_eq!(20, check(&c).unwrap());
    }

    /// Port-added: kept/tail rows at the ring minimum, the CED refusals and
    /// the encoder/decoder layout refusals.
    #[test]
    fn kept_tail_refusals_and_cone_layout_gate() {
        let c = Config::default();
        let kept_one = Opts {
            kept: 1,
            ..Opts::default()
        };
        assert_eq!(17, kept_of(&c, &kept_one));
        assert_eq!(17 + 20 * 127, tail_rows(&c, &kept_one).unwrap());
        assert_eq!(144, window_slots(&c));

        // no decoder: no backbone layer at ratio 1
        let mut no_decoder = c.clone();
        no_decoder.compress_ratios = crate::config::Ids::of(&[0; 40]);
        assert_eq!(Err(Error::NoDecoder), check(&no_decoder));
        assert_eq!(
            Err(Error::NoDecoder),
            tail_rows(&no_decoder, &Opts::default())
        );

        // engram after the decoder start
        let mut engram = c.clone();
        engram.engram_layers = crate::config::Ids::of(&[1, 20]);
        assert_eq!(Err(Error::EngramInDecoder), check(&engram));

        // KV source after the decoder start (21 is not a release source)
        let mut late_kv = c.clone();
        late_kv.kv_sources = crate::config::Ids::of(&[2, 8, 14, 20, 21]);
        assert_eq!(Err(Error::KvSourceInDecoder), check(&late_kv));
        // layer 20 itself is the decoder start, allowed
        let mut equal_kv = c.clone();
        equal_kv.kv_sources = crate::config::Ids::of(&[2, 8, 14, 20]);
        assert_eq!(Ok(20), check(&equal_kv));

        // DSpark tap before the decoder start
        let mut tap = c.clone();
        tap.dspark_targets = crate::config::Ids::of(&[19, 38, 39]);
        assert_eq!(Err(Error::TapInEncoder), check(&tap));
        // taps at and after it are admitted
        let mut tap_ok = c.clone();
        tap_ok.dspark_targets = crate::config::Ids::of(&[20, 38, 39]);
        assert_eq!(Ok(20), check(&tap_ok));

        // candidate source before the decoder start with a candidate consumer
        let mut cand = c.clone();
        cand.candidate_source = 19;
        cand.candidate_blocks = 1;
        cand.index_sources = crate::config::Ids::of(&[20]);
        assert_eq!(Err(Error::CandidatesAcrossPasses), check(&cand));
        // candidate source at or after d is not refused by this rule
        let mut cand_ok = c.clone();
        cand_ok.candidate_source = 20;
        cand_ok.candidate_blocks = 1;
        cand_ok.index_sources = crate::config::Ids::of(&[20]);
        assert_eq!(Ok(20), check(&cand_ok));
        assert_eq!("KvSourceInDecoder", Error::KvSourceInDecoder.name());
        assert_eq!("KvSourceInDecoder", Error::KvSourceInDecoder.to_string());
    }

    /// Port-added: the cold-chunk Engram split rule and default knobs.
    #[test]
    fn cold_chunk_seg_rows_and_defaults() {
        let o = Opts::default();
        assert_eq!(4096, o.chunk);
        assert_eq!(128, o.kept);
        assert_eq!(1, o.head_rows);
        assert_eq!(128, o.taps_rows);
        assert_eq!(64, o.ix_rows);
        assert!(!o.full && !o.expert_loop);
        assert_eq!(30, o.seg);
        assert_eq!(512, o.seg_min);
        assert_eq!(0, seg_rows(&o, 511));
        assert_eq!(153, seg_rows(&o, 512));
        assert_eq!(0, seg_rows(&Opts { seg: 0, ..o }, 1000));
        assert_eq!(0, seg_rows(&Opts { seg: 100, ..o }, 512));
        assert_eq!(0, seg_rows(&Opts { seg: 100, ..o }, 300));
        assert_eq!(300, seg_rows(&Opts { seg: 50, ..o }, 600));
        assert_eq!(5, seg_rows(&Opts { seg: 1, ..o }, 512));
        assert_eq!(6, seg_rows(&Opts { seg: 1, ..o }, 600));
    }
}
