//! DFlash2 is a separate five-layer GQA contract; the target's GDN and
//! draft conventions are not interchangeable.
//!
//! Port of `zig/src/families/qwen27/dflash/config.zig` (164 lines) — the
//! drafter's config, the stock pin, and the nested schema's parse.

use serde_json::{Map, Value};

/// Why a draft config refused (upstream dflash/config.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    UnsupportedDraftTaps,
    NotStockDFlash2,
    DraftForAnotherTarget,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadDraftConfig => "bad draft config",
            Error::UnsupportedDraftTaps => "the draft taps are unsupported",
            Error::NotStockDFlash2 => "the drafter is not the stock DFlash2",
            Error::DraftForAnotherTarget => "the drafter drafts for another target",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

pub const REPOSITORY: &str = "z-lab/Qwen3.8-27B-DFlash2";
/// The taps upstream's stock model pins (the five decoder blocks after the
/// block slots).
pub const TAP_IDS: [u32; 5] = [5, 19, 33, 47, 61];

/// DFlash2 or the z-lab v1 layout (`config.zig:13  Variant`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Variant {
    #[default]
    Dflash2,
    V1,
}

/// The drafter's shape (upstream dflash/config.zig:6  Config).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub variant: Variant,
    pub causal: bool,
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub vocab: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub target_layers: u32,
    pub block: u32,
    pub mask: u32,
    pub window: u32,
    pub group: u32,
    pub conv: u32,
    pub rank: u32,
    pub topk: u32,
    pub eps: f32,
    pub theta: f64,
    pub taps: [u32; 5],
    pub tap_count: u32,
    /// v1: the layers whose layer_types entry is full_attention.
    pub full: [bool; 8],
    /// v1: positions a stream's drafter context keeps (0: window).
    pub history: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            variant: Variant::Dflash2,
            causal: false,
            hidden: 5120,
            intermediate: 17408,
            layers: 5,
            vocab: 248320,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            target_layers: 64,
            block: 8,
            mask: 248070,
            window: 2048,
            group: 16,
            conv: 2,
            rank: 256,
            topk: 16,
            eps: 1e-6,
            theta: 10_000_000.0,
            taps: TAP_IDS,
            tap_count: 5,
            full: [false; 8],
            history: 0,
        }
    }
}

impl Config {
    pub fn q_width(&self) -> u32 {
        self.heads * self.head_dim
    }

    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }

    pub fn tap_width(&self) -> u32 {
        self.hidden * self.tap_count
    }

    /// The drafters name in the serving and startup lines.
    pub fn kind(&self) -> &'static str {
        if self.variant == Variant::V1 { "DFlash" } else { "DFlash2" }
    }

    /// A draft reads one target's taps and vocabulary: its width, vocabulary and tapped depth.
    pub fn bind(&self, hidden: usize, vocab: usize, layers: usize) -> Result<(), Error> {
        if hidden != self.hidden as usize
            || vocab != self.vocab as usize
            || layers != self.target_layers as usize
        {
            return Err(Error::DraftForAnotherTarget);
        }
        Ok(())
    }

    pub fn span(&self) -> u32 {
        if self.variant == Variant::V1 && self.history > self.window {
            self.history
        } else {
            self.window
        }
    }

    pub fn layer_window(&self, i: usize) -> u32 {
        if self.full[i] { self.span() } else { self.window }
    }

    pub fn ring_width(&self) -> u32 {
        if self.variant == Variant::V1 { self.hidden } else { self.tap_width() }
    }

    pub fn dynamic_width(&self) -> u32 {
        4 * (self.hidden / self.group)
    }

    pub fn depth(&self) -> u32 {
        self.block - 1
    }

    pub fn tensor_count(&self) -> usize {
        15 * self.layers as usize + 6
    }

    pub fn linear_count(&self) -> usize {
        9 * self.layers as usize + 2
    }

    pub fn check(&self) -> Result<(), Error> {
        for n in [
            self.hidden,
            self.intermediate,
            self.layers,
            self.vocab,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.target_layers,
            self.group,
            self.rank,
            self.topk,
        ] {
            if n == 0 {
                return Err(Error::BadDraftConfig);
            }
        }
        if self.hidden % 64 != 0
            || self.intermediate % 64 != 0
            || self.hidden % self.group != 0
            || self.heads % self.kv_heads != 0
            || self.head_dim % 2 != 0
            || self.block != 8
            || self.conv != 2
            || self.layers > 8
            || self.mask >= self.vocab
            || self.topk > self.vocab
            || self.window < self.block
        {
            return Err(Error::BadDraftConfig);
        }
        if !self.eps.is_finite() || self.eps <= 0.0 || !self.theta.is_finite() || self.theta <= 0.0
        {
            return Err(Error::BadDraftConfig);
        }
        if self.target_layers == 64 && self.taps != TAP_IDS {
            return Err(Error::UnsupportedDraftTaps);
        }
        for (i, tap) in self.taps.iter().enumerate() {
            if self.taps[..i].contains(tap) {
                return Err(Error::UnsupportedDraftTaps);
            }
        }
        for &i in &self.taps {
            if i >= self.target_layers {
                return Err(Error::BadDraftConfig);
            }
        }
        let q = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or(Error::BadDraftConfig)?;
        self.kv_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::BadDraftConfig)?;
        self.hidden.checked_mul(5).ok_or(Error::BadDraftConfig)?;
        (self.hidden / self.group)
            .checked_mul(4)
            .ok_or(Error::BadDraftConfig)?;
        if q % 64 != 0 {
            return Err(Error::BadDraftConfig);
        }
        Ok(())
    }

    pub fn require_stock(&self) -> Result<(), Error> {
        self.check()?;
        if self.hidden != 5120
            || self.intermediate != 17408
            || self.layers != 5
            || self.vocab != 248320
            || self.heads != 32
            || self.kv_heads != 8
            || self.head_dim != 128
            || self.target_layers != 64
            || self.mask != 248070
            || self.window != 2048
            || self.group != 16
            || self.rank != 256
            || self.topk != 16
            || self.eps != 1e-6
            || self.theta != 10_000_000.0
        {
            return Err(Error::NotStockDFlash2);
        }
        Ok(())
    }
}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadDraftConfig)
}

fn integer(o: &Map<String, Value>, name: &str) -> Result<u32, Error> {
    let v = o.get(name).ok_or(Error::BadDraftConfig)?;
    let Some(i) = v.as_i64() else {
        return Err(Error::BadDraftConfig);
    };
    if i < 0 || i > u32::MAX as i64 {
        return Err(Error::BadDraftConfig);
    }
    Ok(i as u32)
}

fn number(o: &Map<String, Value>, name: &str) -> Result<f64, Error> {
    let v = o.get(name).ok_or(Error::BadDraftConfig)?;
    let value = if let Some(i) = v.as_i64() {
        i as f64
    } else if let Some(n) = v.as_f64() {
        n
    } else {
        return Err(Error::BadDraftConfig);
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::BadDraftConfig)
    }
}

fn text(o: &Map<String, Value>, name: &str, wanted: &str) -> Result<(), Error> {
    let v = o.get(name).ok_or(Error::BadDraftConfig)?;
    if v.as_str() != Some(wanted) {
        return Err(Error::BadDraftConfig);
    }
    Ok(())
}

/// The drafter's config from config.json's nested dflash_config (upstream
/// dflash/config.zig:96  parse; the non-causal sliding schema pinned).
pub fn parse(raw: &[u8]) -> Result<Config, Error> {
    let p: Value = serde_json::from_slice(raw).map_err(|_| Error::BadDraftConfig)?;
    let o = object(&p)?;
    let d = object(o.get("dflash_config").ok_or(Error::BadDraftConfig)?)?;
    let architectures = o.get("architectures").ok_or(Error::BadDraftConfig)?;
    let Some(archs) = architectures.as_array() else {
        return Err(Error::BadDraftConfig);
    };
    if archs.len() != 1 || archs[0].as_str() != Some("DFlash2DraftModel") {
        return Err(Error::BadDraftConfig);
    }
    text(o, "model_type", "qwen3")?;
    text(o, "dtype", "bfloat16")?;
    text(o, "hidden_act", "silu")?;
    for key in ["is_causal", "attention_bias", "tie_word_embeddings"] {
        let v = o.get(key).ok_or(Error::BadDraftConfig)?;
        if v != &Value::Bool(false) {
            return Err(Error::BadDraftConfig);
        }
    }
    let sliding = o.get("use_sliding_window").ok_or(Error::BadDraftConfig)?;
    if sliding != &Value::Bool(true) || number(o, "attention_dropout")? != 0.0 {
        return Err(Error::BadDraftConfig);
    }
    let rope = object(o.get("rope_parameters").ok_or(Error::BadDraftConfig)?)?;
    text(rope, "rope_type", "default")?;
    let mut c = Config {
        hidden: integer(o, "hidden_size")?,
        intermediate: integer(o, "intermediate_size")?,
        layers: integer(o, "num_hidden_layers")?,
        vocab: integer(o, "vocab_size")?,
        heads: integer(o, "num_attention_heads")?,
        kv_heads: integer(o, "num_key_value_heads")?,
        head_dim: integer(o, "head_dim")?,
        target_layers: integer(o, "num_target_layers")?,
        block: integer(d, "block_size")?,
        mask: integer(d, "mask_token_id")?,
        window: integer(o, "sliding_window")?,
        group: integer(d, "conv_group_size")?,
        conv: integer(d, "conv_kernel_size")?,
        rank: integer(d, "selector_rank")?,
        topk: integer(d, "selector_top_k")?,
        eps: number(o, "rms_norm_eps")? as f32,
        theta: number(rope, "rope_theta")?,
        taps: TAP_IDS,
        ..Config::default()
    };
    c.tap_count = 5;
    let taps = d.get("target_layer_ids").ok_or(Error::BadDraftConfig)?;
    let Some(tap_list) = taps.as_array() else {
        return Err(Error::BadDraftConfig);
    };
    if tap_list.len() != 5 {
        return Err(Error::BadDraftConfig);
    }
    for (i, v) in tap_list.iter().enumerate() {
        let Some(tap) = v.as_u64() else {
            return Err(Error::BadDraftConfig);
        };
        if tap > u32::MAX as u64 {
            return Err(Error::BadDraftConfig);
        }
        c.taps[i] = tap as u32;
    }
    let types = o.get("layer_types").ok_or(Error::BadDraftConfig)?;
    let Some(type_list) = types.as_array() else {
        return Err(Error::BadDraftConfig);
    };
    if type_list.len() != c.layers as usize {
        return Err(Error::BadDraftConfig);
    }
    for v in type_list {
        if v.as_str() != Some("sliding_attention") {
            return Err(Error::BadDraftConfig);
        }
    }
    c.require_stock()?;
    Ok(c)
}

/// The fixture (upstream dflash/config.zig's `fixture`).
pub const FIXTURE: &str = r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
"hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":5,"vocab_size":248320,
"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"num_target_layers":64,
"is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"attention_dropout":0.0,
"use_sliding_window":true,"sliding_window":2048,"rms_norm_eps":0.000001,
"rope_parameters":{"rope_type":"default","rope_theta":10000000},
"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
"dflash_config":{"block_size":8,"mask_token_id":248070,"conv_group_size":16,"conv_kernel_size":2,
"selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,19,33,47,61]}}"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Stock contracts count 81 native tensors, 47 eligible linears and
    /// seven mask predictions (upstream's first test).
    #[test]
    fn the_stock_counts_pin() {
        let c = Config::default();
        c.require_stock().unwrap();
        assert_eq!(81, c.tensor_count());
        assert_eq!(47, c.linear_count());
        assert_eq!(7, c.depth());
    }

    /// The tap convention is fixed after decoder blocks and cannot be
    /// shifted (upstream's second test).
    #[test]
    fn the_taps_cannot_shift() {
        let mut c = Config::default();
        c.taps[0] = 4;
        assert_eq!(Err(Error::UnsupportedDraftTaps), c.check());
    }

    /// Block slots and finite dimensions are admitted before operators
    /// (upstream's third test).
    #[test]
    fn the_block_and_finite_checks_refuse() {
        let c = Config { block: 16, ..Default::default() };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
        let c = Config { hidden: 0, ..Default::default() };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
        let c = Config { eps: f32::NAN, ..Default::default() };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
    }

    /// The actual nested cached schema resolves the stock noncausal draft
    /// and tap order (upstream's fourth test).
    #[test]
    fn the_fixture_parses_stock() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(Config::default(), c);
    }

    /// A causal reading or changed native storage cannot silently become
    /// the default (upstream's fifth test).
    #[test]
    fn the_causal_reading_refuses() {
        let mut p: Value = serde_json::from_str(FIXTURE).unwrap();
        p.as_object_mut()
            .unwrap()
            .insert("is_causal".to_string(), Value::Bool(true));
        let text = p.to_string();
        assert_eq!(Err(Error::BadDraftConfig), parse(text.as_bytes()));
    }
}
