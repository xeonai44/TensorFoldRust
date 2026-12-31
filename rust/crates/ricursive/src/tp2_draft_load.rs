//! Ripple's DFlash2 drafter config: its config.json parse, shared widths and
//! rank cuts.
//!
//! Port of the host half of `zig/src/families/ricursive/tp2_draft_load.zig`
//! (`full_window` `:9`, `Config` `:15`, `qWidth` `:38`, `kvWidth` `:41`,
//! `dynamic` `:44`, `ringRows` `:48`, `ringBytes` `:54`, `share` `:57`,
//! `chunks` `:67`, `parse` `:71`; inline walk `:289`). CUDA weight loading and
//! kernel launches need a driver and are not part of this slice.
//!
//! Labelled adaptations: `parse` maps JSON syntax errors to
//! `BadDraftConfig` (upstream's parser error names leak); integer casts to
//! `u32` are checked (`BadDraftConfig` on overflow); `parse` borrows `&str`
//! instead of an arena allocator.

use serde_json::{Map, Value};

use crate::tp2_draft::{MOST_TOPK, SLICES_MOST, slices};

/// The full (NoPE) layer's reach: the publisher's drafts train on 16K rows,
/// so it reads at most this far back.
///
/// Upstream: `tp2_draft_load.zig:9  pub const full_window`.
pub const FULL_WINDOW: usize = 16_384;

/// Refusal from drafter config parsing or rank sharing.
///
/// Upstream: `tp2_draft_load.zig  error{BadDraftConfig, UnsupportedDraftConfig}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    UnsupportedDraftConfig,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadDraftConfig => "BadDraftConfig",
            Error::UnsupportedDraftConfig => "UnsupportedDraftConfig",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// One rank's drafter geometry, parsed from the drafter's config.json.
///
/// Upstream: `tp2_draft_load.zig:15  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub block: usize,
    pub kernel: usize,
    pub group: usize,
    pub rank: usize,
    pub topk: usize,
    pub mask: u32,
    pub eps: f32,
    pub theta: f32,
    pub taps: [u32; 8],
    pub n_taps: usize,
    /// Each layer's keys behind a row.
    pub window: [usize; 8],
    pub rope: [bool; 8],
}

impl Config {
    /// Upstream: `tp2_draft_load.zig:38  pub fn qWidth`.
    #[must_use]
    pub fn q_width(&self) -> usize {
        self.heads * 128
    }

    /// Upstream: `tp2_draft_load.zig:41  pub fn kvWidth`.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * 128
    }

    /// Upstream: `tp2_draft_load.zig:44  pub fn dynamic`.
    #[must_use]
    pub fn dynamic(&self) -> usize {
        2 * self.kernel * (self.hidden / self.group)
    }

    /// A context ring's rows (every layer the same): the widest window and a
    /// block more.
    ///
    /// Upstream: `tp2_draft_load.zig:48  pub fn ringRows`.
    #[must_use]
    pub fn ring_rows(&self) -> usize {
        let mut w = 0usize;
        for &x in &self.window[..self.layers] {
            w = w.max(x);
        }
        w + self.block
    }

    /// Upstream: `tp2_draft_load.zig:54  pub fn ringBytes`.
    #[must_use]
    pub fn ring_bytes(&self) -> usize {
        self.layers * 2 * self.ring_rows() * self.kv_width() * 2
    }

    /// The rank's widths: its query and key heads and FFN columns (the rest
    /// stays whole).
    ///
    /// Upstream: `tp2_draft_load.zig:57  pub fn share`.
    ///
    /// # Errors
    /// [`Error::UnsupportedDraftConfig`] when the widths do not divide by
    /// `world`.
    pub fn share(&self, world: usize) -> Result<Config, Error> {
        if world == 0
            || self.heads % world != 0
            || self.kv_heads % world != 0
            || self.intermediate % world != 0
            || (self.n_taps * self.hidden) % world != 0
        {
            return Err(Error::UnsupportedDraftConfig);
        }
        let mut r = *self;
        r.heads /= world;
        r.kv_heads /= world;
        r.intermediate /= world;
        Ok(r)
    }

    /// Upstream: `tp2_draft_load.zig:67  pub fn chunks`.
    #[must_use]
    pub fn chunks(&self) -> usize {
        self.ring_rows().div_ceil(256)
    }

    /// Upstream: `tp2_draft_load.zig:71  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::BadDraftConfig`] or [`Error::UnsupportedDraftConfig`].
    pub fn parse(
        bytes: &str,
        hidden: usize,
        vocab: usize,
        target_layers: usize,
    ) -> Result<Config, Error> {
        let doc: Value = serde_json::from_str(bytes).map_err(|_| Error::BadDraftConfig)?;
        let o = doc.as_object().ok_or(Error::BadDraftConfig)?;
        let d = o
            .get("dflash_config")
            .and_then(Value::as_object)
            .ok_or(Error::BadDraftConfig)?;
        let mask = u32::try_from(int(d, "mask_token_id")?).map_err(|_| Error::BadDraftConfig)?;
        let mut c = Config {
            hidden: int(o, "hidden_size")?,
            intermediate: int(o, "intermediate_size")?,
            layers: int(o, "num_hidden_layers")?,
            vocab: int(o, "vocab_size")?,
            heads: int(o, "num_attention_heads")?,
            kv_heads: int(o, "num_key_value_heads")?,
            block: int(d, "block_size")?,
            kernel: int(d, "conv_kernel_size")?,
            group: int(d, "conv_group_size")?,
            rank: int(d, "selector_rank")?,
            topk: int(d, "selector_top_k")?,
            mask,
            eps: num(o, "rms_norm_eps")? as f32,
            theta: num(o, "rope_theta")? as f32,
            taps: [0; 8],
            n_taps: 0,
            window: [0; 8],
            rope: [true; 8],
        };
        if int(o, "head_dim")? != 128
            || c.hidden != hidden
            || c.vocab != vocab
            || c.layers > 8
            || c.block < 2
            || c.block > 16
            || c.topk > MOST_TOPK
            || slices(c.vocab) > SLICES_MOST
        {
            return Err(Error::UnsupportedDraftConfig);
        }
        if c.hidden % c.group != 0
            || c.heads % c.kv_heads != 0
            || c.hidden % 256 != 0
            || c.mask as usize >= c.vocab
        {
            return Err(Error::UnsupportedDraftConfig);
        }
        let taps = d
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or(Error::BadDraftConfig)?;
        if taps.is_empty() || taps.len() > 8 {
            return Err(Error::BadDraftConfig);
        }
        for (t, slot) in taps.iter().zip(c.taps.iter_mut()) {
            let v = t
                .as_i64()
                .filter(|&x| x >= 0)
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x < target_layers)
                .ok_or(Error::BadDraftConfig)?;
            *slot = u32::try_from(v).map_err(|_| Error::BadDraftConfig)?;
        }
        c.n_taps = taps.len();
        let types = o
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or(Error::BadDraftConfig)?;
        if types.len() != c.layers {
            return Err(Error::BadDraftConfig);
        }
        let sliding = int(o, "sliding_window")?;
        for (t, slot) in types.iter().zip(c.window.iter_mut()) {
            let name = t.as_str().ok_or(Error::BadDraftConfig)?;
            *slot = if name == "sliding_attention" {
                sliding
            } else if name == "full_attention" {
                FULL_WINDOW
            } else {
                return Err(Error::UnsupportedDraftConfig);
            };
        }
        if let Some(Value::Array(nr)) = o.get("no_rope_layers") {
            for x in nr {
                let id = x
                    .as_i64()
                    .filter(|&v| v >= 0)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&v| v < c.layers)
                    .ok_or(Error::BadDraftConfig)?;
                c.rope[id] = false;
            }
        }
        Ok(c)
    }
}

fn int(o: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    let v = o.get(key).and_then(Value::as_i64);
    match v {
        Some(x) if x > 0 => usize::try_from(x).map_err(|_| Error::BadDraftConfig),
        _ => Err(Error::BadDraftConfig),
    }
}

fn num(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    match o.get(key) {
        Some(Value::Number(n)) => n.as_f64().ok_or(Error::BadDraftConfig),
        _ => Err(Error::BadDraftConfig),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `tp2_draft_load.zig:289` — Ripple's drafter config: four sliding
    /// layers and a NoPE full layer, block 16, four-tap convolutions.
    #[test]
    fn ripples_drafter_config_four_sliding_layers_and_a_nope_full_layer() {
        let text = r#"{"dflash_config":{"block_size":16,"conv_group_size":16,"conv_kernel_size":4,"mask_token_id":100278,"selector_rank":256,
 "selector_top_k":32,"target_layer_ids":[1,20,39,58,77]},"head_dim":128,"hidden_size":5120,"intermediate_size":40960,
 "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
 "no_rope_layers":[4],"num_attention_heads":80,"num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":1e-06,
 "rope_theta":10000.0,"sliding_window":4096,"vocab_size":100352}"#;
        let c = Config::parse(text, 5120, 100352, 80).unwrap();
        assert_eq!(c.dynamic(), 2560);
        assert_eq!(c.ring_rows(), 16_384 + 16);
        assert_eq!(c.chunks(), 65);
        assert!(c.rope[3] && !c.rope[4]);
        assert_eq!(c.window[0], 4096);
        assert_eq!(c.window[4], FULL_WINDOW);
        assert_eq!(c.taps[4], 77);
        assert_eq!(c.q_width(), 80 * 128);
        assert_eq!(c.kv_width(), 8 * 128);
        assert_eq!(c.ring_bytes(), 5 * 2 * (16_384 + 16) * (8 * 128) * 2);
        assert_eq!(
            Config::parse(text, 4096, 100352, 80),
            Err(Error::UnsupportedDraftConfig)
        );
        assert_eq!(slices(100352), 49);
    }

    /// Port-added walk over `Config.share` and parse refusals (upstream has no
    /// inline test for the rank cut): TP=2 halves heads, key heads and FFN
    /// columns while leaving layers, taps and windows whole; a world that
    /// does not divide a width refuses; malformed inputs name their error.
    #[test]
    fn port_added_share_and_parse_refusals() {
        let text = r#"{"dflash_config":{"block_size":16,"conv_group_size":16,"conv_kernel_size":4,"mask_token_id":100278,"selector_rank":256,
 "selector_top_k":32,"target_layer_ids":[1,20,39,58,77]},"head_dim":128,"hidden_size":5120,"intermediate_size":40960,
 "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
 "no_rope_layers":[4],"num_attention_heads":80,"num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":1e-06,
 "rope_theta":10000.0,"sliding_window":4096,"vocab_size":100352}"#;
        let c = Config::parse(text, 5120, 100352, 80).unwrap();
        let r = c.share(2).unwrap();
        assert_eq!((r.heads, r.kv_heads, r.intermediate), (40, 4, 20480));
        assert_eq!(r.layers, 5);
        assert_eq!(&r.taps, &c.taps);
        assert_eq!(&r.window, &c.window);
        assert_eq!(c.share(3), Err(Error::UnsupportedDraftConfig));
        assert_eq!(
            Config::parse("{}", 5120, 100352, 80),
            Err(Error::BadDraftConfig)
        );
        assert_eq!(
            Config::parse("not json", 5120, 100352, 80),
            Err(Error::BadDraftConfig)
        );
    }
}
