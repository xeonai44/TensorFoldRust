//! Host cone geometry of the DeepSeek V4.1 Metal prompt path:
//! `keptOf`, `tailRows` and `check` from
//! `zig/src/families/deepseek_v41/metal/prompt.zig` (`:64`-`:84`), plus its
//! inline walk (`:545`) "the cone's rows by layer under the release config:
//! kept 128, the ring's spare rows".
//!
//! Device-side `Prompt`, buffers, pipelines, scratch, the image rows and the
//! encoder/decoder loops stay with the Metal device port. Labelled
//! adaptations: upstream's `Opts` is a small host struct with the same
//! defaults; `Config` is the ported [`crate::config::Config`] and is converted
//! to the port's [`crate::ced::CedConfig`] for the cone rules; `kv.windowSlots`
//! is the two-term sum `window + pipelines.max_rows`.

use crate::ced::{self, CedConfig};
use crate::config::Config;
use crate::metal_admission_host::MAX_ROWS;

/// The prompt's options (`prompt.zig:37  pub const Opts`, host fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opts {
    /// rows a chunk carries (`prompt.zig:39`).
    pub chunk: u32,
    /// the cone's kept rows (`prompt.zig:41`).
    pub kept: u32,
    /// logits rows and DSpark tap rows at the prompt's end (`prompt.zig:43`).
    pub head_rows: u32,
    /// tap rows (`prompt.zig:44`).
    pub taps_rows: u32,
    /// index rows scored at once (`prompt.zig:46`).
    pub ix_rows: u32,
    /// every decoder layer on every row (`prompt.zig:48`).
    pub full: bool,
    /// routed experts on the decode row kernels (`prompt.zig:50`).
    pub expert_loop: bool,
    /// first Engram span share (`prompt.zig:52`).
    pub seg: u32,
    /// rows a cold chunk needs for two Engram runs (`prompt.zig:53`).
    pub seg_min: u32,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            chunk: 4096,
            kept: 128,
            head_rows: 1,
            taps_rows: crate::metal_admission_host::ATTN_WINDOW,
            ix_rows: 64,
            full: false,
            expert_loop: false,
            seg: 30,
            seg_min: 512,
        }
    }
}

/// Why the prompt cone is refused (`prompt.zig:76` names plus `ced.zig`'s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoDecoder,
    EngramInDecoder,
    KvSourceInDecoder,
    TapInEncoder,
    CandidatesAcrossPasses,
}

impl Error {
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
    c.window + MAX_ROWS as u32
}

/// The kept rows the cone runs with: enough that every decoder layer's keys
/// cover its whole window ring (`prompt.zig:64  pub fn keptOf`).
#[must_use]
pub fn kept_of(c: &Config, o: Opts) -> u32 {
    o.kept.max(window_slots(c) - c.window + 1)
}

/// The tail rows a slot keeps: the decoder's first layer's input cone
/// (`prompt.zig:69  pub fn tailRows`).
///
/// # Errors
/// The CED decoder-start refusals.
pub fn tail_rows(c: &Config, o: Opts) -> Result<u32, Error> {
    Ok(ced::suffix_rows(&ced_config(c), kept_of(c, o))?)
}

/// The layers CED's cone needs: no KV source or Engram after the decoder's
/// first layer, taps only in the decoder (`prompt.zig:74  pub fn check`).
///
/// # Errors
/// The CED decoder-start refusals, [`Error::KvSourceInDecoder`],
/// [`Error::TapInEncoder`] or [`Error::CandidatesAcrossPasses`].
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `metal/prompt.zig:545` "the cone's rows by layer under the
    /// release config: kept 128, the ring's spare rows".
    #[test]
    fn the_cones_rows_by_layer_under_the_release_config_kept_128_the_rings_spare_rows() {
        let c = Config::default();
        let o = Opts::default();
        assert_eq!(128, kept_of(&c, o));
        assert_eq!(
            17,
            kept_of(
                &c,
                Opts {
                    kept: 1,
                    ..Opts::default()
                }
            )
        );
        assert_eq!(128 + 20 * 127, tail_rows(&c, o).unwrap());
        assert_eq!(20, check(&c).unwrap());
    }

    /// Port-added: a KV source after the decoder, a tap in the encoder and a
    /// candidate source before the decoder are refused by name.
    #[test]
    fn port_added_cone_refusals_by_name() {
        let mut c = Config::default();
        // default kv sources are {2, 8, 14, 20}; layer 14 is in the encoder
        let ced = ced_config(&c);
        assert_eq!(20, ced::decoder_start(&ced).unwrap());
        c.kv_sources.push(24).unwrap();
        assert_eq!(Err(Error::KvSourceInDecoder), check(&c));
        let c = Config {
            dspark_targets: crate::config::Ids::of(&[5, 6, 7]),
            ..Config::default()
        };
        assert_eq!(Err(Error::TapInEncoder), check(&c));
        let c = Config {
            candidate_source: 2,
            ..Config::default()
        };
        assert_eq!(Err(Error::CandidatesAcrossPasses), check(&c));
        let c = Config {
            compress_ratios: crate::config::Ids::of(&[]),
            ..Config::default()
        };
        assert_eq!(Err(Error::NoDecoder), check(&c));
    }
}
