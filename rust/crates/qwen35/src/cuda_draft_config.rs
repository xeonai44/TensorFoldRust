//! DFlash2 configuration and validated kernel widths.
//!
//! Port of `zig/src/families/qwen3_5/cuda_draft_config.zig` (lines 1-162):
//! the config struct and its widths, the all-sliding token check, the
//! unscaled-rope check, the declared directory marker and the on-disk
//! reader. DSpine's CUDA binding delegates to `tensorfold_core::dspine`.

use serde_json::{Map, Value};
use tensorfold_core::dspine;

use crate::cuda_sm110::Geometry;

/// The selector's top-k ceiling (`lp_top`).
pub const LP_TOP: usize = 20;
/// The CUDA cache's widest ring window (`cuda_cache.zig  tap_window`).
pub const TAP_WINDOW: usize = 2048;

/// The draft config's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    UnsupportedDraftConfig,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftConfig => "BadDraftConfig",
            Error::UnsupportedDraftConfig => "UnsupportedDraftConfig",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

/// The drafter kind.
///
/// Upstream: `cuda_draft_config.zig:29  Config.Kind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Dflash2,
    Dspine,
}

/// A parsed DFlash2 (or DSpine) draft config.
///
/// Upstream: `cuda_draft_config.zig:5  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block: usize,
    pub mask: u32,
    pub window: usize,
    pub group: usize,
    pub rank: usize,
    pub topk: usize,
    pub eps: f32,
    pub theta: f32,
    pub taps: [u32; 8],
    pub n_taps: usize,
    pub kind: Kind,
    pub code: usize,
    pub bridge_eps: f32,
}

impl Config {
    /// Upstream: `cuda_draft_config.zig:34  pub fn qWidth`.
    #[must_use]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Upstream: `cuda_draft_config.zig:37  pub fn kvWidth`.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Upstream: `cuda_draft_config.zig:40  pub fn dynamic`.
    #[must_use]
    pub fn dynamic(&self) -> usize {
        4 * (self.hidden / self.group)
    }

    /// Upstream: `cuda_draft_config.zig:43  pub fn ringRows`.
    #[must_use]
    pub fn ring_rows(&self) -> usize {
        self.window + 16
    }

    /// Upstream: `cuda_draft_config.zig:47  pub fn ringBytes`.
    #[must_use]
    pub fn ring_bytes(&self) -> usize {
        self.layers * 2 * self.ring_rows() * self.kv_width() * 2
    }

    /// Upstream: `cuda_draft_config.zig:50  pub fn chunks`.
    #[must_use]
    pub fn chunks(&self) -> usize {
        self.ring_rows().div_ceil(256)
    }

    /// Read `dir`'s `config.json`. Upstream: `Config.read` (`:54`).
    ///
    /// # Errors
    /// [`Error::Io`] when the file cannot be read, or the parse's refusal.
    pub fn read(dir: &std::path::Path, target: &Geometry) -> Result<Config, Error> {
        let bytes = std::fs::read(dir.join("config.json")).map_err(|_| Error::Io)?;
        Config::parse(&bytes, target)
    }

    /// Parse `config.json` bytes. Upstream: `cuda_draft_config.zig:62  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::BadDraftConfig`] or [`Error::UnsupportedDraftConfig`].
    pub fn parse(bytes: &[u8], target: &Geometry) -> Result<Config, Error> {
        let doc: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadDraftConfig)?;
        let o = doc.as_object().ok_or(Error::BadDraftConfig)?;
        let d = o
            .get("dflash_config")
            .and_then(Value::as_object)
            .ok_or(Error::BadDraftConfig)?;
        if dspine::declared(&doc) {
            return parse_dspine(&doc, target);
        }
        let mut c = Config {
            hidden: int(o, "hidden_size")?,
            intermediate: int(o, "intermediate_size")?,
            layers: int(o, "num_hidden_layers")?,
            vocab: int(o, "vocab_size")?,
            heads: int(o, "num_attention_heads")?,
            kv_heads: int(o, "num_key_value_heads")?,
            head_dim: int(o, "head_dim")?,
            block: int(d, "block_size")?,
            mask: u32::try_from(whole(d, "mask_token_id")?).map_err(|_| Error::BadDraftConfig)?,
            window: int(o, "sliding_window")?,
            group: int(d, "conv_group_size")?,
            rank: int(d, "selector_rank")?,
            topk: int(d, "selector_top_k")?,
            eps: num(o, "rms_norm_eps")? as f32,
            theta: num(plain_rope(o)?, "rope_theta")? as f32,
            taps: [0; 8],
            n_taps: 0,
            kind: Kind::Dflash2,
            code: 0,
            bridge_eps: 0.0,
        };
        sliding_layers(o, c.layers)?;
        let taps = d
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or(Error::BadDraftConfig)?;
        if taps.is_empty() || taps.len() > c.taps.len() {
            return Err(Error::BadDraftConfig);
        }
        for (i, t) in taps.iter().enumerate() {
            let Some(v) = t.as_i64() else {
                return Err(Error::BadDraftConfig);
            };
            if v < 0 || v as u64 >= target.layers as u64 {
                return Err(Error::BadDraftConfig);
            }
            c.taps[i] = v as u32;
            // one layer twice would tap one residual into two ring slots
            if c.taps[..i].contains(&c.taps[i]) {
                return Err(Error::BadDraftConfig);
            }
        }
        c.n_taps = taps.len();
        // what the kernels fix: the head width, two-tap convolutions, a block
        // of 8, the selector's top-k within a row
        if c.head_dim != 128
            || int(d, "conv_kernel_size")? != 2
            || c.block != 8
            || c.topk > LP_TOP
            || c.mask as usize >= c.vocab
        {
            return Err(Error::UnsupportedDraftConfig);
        }
        if c.hidden != target.hidden
            || c.vocab != target.vocab
            || c.hidden % 256 != 0
            || c.hidden % c.group != 0
            || c.heads % c.kv_heads != 0
            || c.layers > 8
        {
            return Err(Error::UnsupportedDraftConfig);
        }
        if c.heads.checked_mul(c.head_dim).is_none()
            || c.kv_heads.checked_mul(c.head_dim).is_none()
        {
            return Err(Error::UnsupportedDraftConfig);
        }
        if c.window < 16 || c.window > TAP_WINDOW {
            return Err(Error::UnsupportedDraftConfig);
        }
        c.block = 16;
        Ok(c)
    }
}

fn parse_dspine(root: &Value, target: &Geometry) -> Result<Config, Error> {
    let s = dspine::parse(root).map_err(|e| match e {
        dspine::Error::BadDraftConfig => Error::BadDraftConfig,
        _ => Error::UnsupportedDraftConfig,
    })?;
    if s.head_dim != 128
        || s.layers > 8
        || s.code > 4096
        || s.rank > 1024
        || s.hidden != target.hidden
        || s.vocab != target.vocab
        || s.target_layers != target.layers
        || s.hidden % 256 != 0
    {
        return Err(Error::UnsupportedDraftConfig);
    }
    for tap in s.tap_ids() {
        if *tap as usize >= target.layers {
            return Err(Error::BadDraftConfig);
        }
    }
    Ok(Config {
        hidden: s.hidden,
        intermediate: s.intermediate,
        layers: s.layers,
        vocab: s.vocab,
        heads: s.heads,
        kv_heads: s.kv_heads,
        head_dim: s.head_dim,
        block: s.block,
        mask: s.mask,
        window: s.window,
        group: 16,
        rank: s.rank,
        topk: s.topk,
        eps: s.eps,
        theta: s.theta as f32,
        taps: s.taps,
        n_taps: s.n_taps,
        kind: Kind::Dspine,
        code: s.code,
        bridge_eps: s.bridge_eps,
    })
}

/// CUDA's drafter runs every layer over a sliding ring; no declaration may
/// silently select full attention.
///
/// Upstream: `cuda_draft_config.zig:106  pub fn slidingLayers`.
///
/// # Errors
/// [`Error::BadDraftConfig`] for a missing or malformed declaration,
/// [`Error::UnsupportedDraftConfig`] for a non-sliding layer.
pub fn sliding_layers(o: &Map<String, Value>, layers: usize) -> Result<(), Error> {
    let enabled = o
        .get("use_sliding_window")
        .ok_or(Error::BadDraftConfig)?;
    let Value::Bool(enabled) = enabled else {
        return Err(Error::BadDraftConfig);
    };
    if !enabled {
        return Err(Error::UnsupportedDraftConfig);
    }
    let types = o
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or(Error::BadDraftConfig)?;
    if types.len() != layers {
        return Err(Error::BadDraftConfig);
    }
    for kind in types {
        let Some(s) = kind.as_str() else {
            return Err(Error::BadDraftConfig);
        };
        if s != "sliding_attention" {
            return Err(Error::UnsupportedDraftConfig);
        }
    }
    Ok(())
}

/// The draft's `rope_parameters`, refused unless unscaled: its kernels rope
/// with theta alone.
///
/// Upstream: `cuda_draft_config.zig:123  pub fn plainRope`.
///
/// # Errors
/// [`Error::BadDraftConfig`] for a missing object,
/// [`Error::UnsupportedDraftConfig`] for a scaled rope.
pub fn plain_rope(o: &Map<String, Value>) -> Result<&Map<String, Value>, Error> {
    let rope = o
        .get("rope_parameters")
        .and_then(Value::as_object)
        .ok_or(Error::BadDraftConfig)?;
    for key in ["rope_type", "type"] {
        if let Some(v) = rope.get(key) {
            if v.as_str() != Some("default") {
                return Err(Error::UnsupportedDraftConfig);
            }
        }
    }
    if o.get("rope_scaling").is_some_and(|v| !v.is_null()) {
        return Err(Error::UnsupportedDraftConfig);
    }
    Ok(rope)
}

/// Whether `dir`'s config.json declares a DFlash2 draft (a top-level
/// `dflash_config`); no readable object: not one.
///
/// Upstream: `cuda_draft_config.zig:136  pub fn declared`.
#[must_use]
pub fn declared(dir: &std::path::Path) -> bool {
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    let Ok(doc) = serde_json::from_slice::<Value>(&bytes) else {
        return false;
    };
    doc.as_object()
        .is_some_and(|o| o.get("dflash_config").is_some())
}

fn int(o: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    let v = whole(o, key)?;
    if v == 0 {
        return Err(Error::BadDraftConfig);
    }
    Ok(v)
}

fn whole(o: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    let n = v.as_i64().ok_or(Error::BadDraftConfig)?;
    if n < 0 {
        return Err(Error::BadDraftConfig);
    }
    Ok(n as usize)
}

fn num(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    match o.get(key).ok_or(Error::BadDraftConfig)? {
        Value::Number(n) => n.as_f64().ok_or(Error::BadDraftConfig),
        _ => Err(Error::BadDraftConfig),
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;

    const FIXTURE: &str = r#"{"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":248070,
"selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,19,33,47,61]},
"head_dim":128,"hidden_size":5120,"intermediate_size":17408,"num_attention_heads":32,
"num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":0.000001,
"rope_parameters":{"rope_type":"default","rope_theta":10000000},"sliding_window":2048,"vocab_size":248320,
"use_sliding_window":true,
"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]}"#;

    fn target(hidden: usize, layers: usize) -> Geometry {
        let mut g = Geometry::default();
        g.hidden = hidden;
        g.intermediate = 17408;
        g.layers = layers;
        g.vocab = 248320;
        g.k_heads = 16;
        g.v_heads = 48;
        g.q_heads = 24;
        g.kv_heads = 4;
        g.eps = 1e-6;
        g.tied = false;
        g.context = 262144;
        g
    }

    fn changed(key: &str, value: Option<&str>) -> String {
        let mut doc: Value = serde_json::from_str(FIXTURE).unwrap();
        let o = doc.as_object_mut().unwrap();
        match value {
            Some(raw) => {
                o.insert(key.to_owned(), serde_json::from_str(raw).unwrap());
            }
            None => {
                o.remove(key);
            }
        }
        serde_json::to_string(&doc).unwrap()
    }

    /// Mirrors `cuda_draft_config_test.zig:36  test "Qwen DFlash2 config: dense and MoE all-sliding schemas preserve every parsed option"`.
    #[test]
    fn qwen_dflash2_config_dense_and_moe_all_sliding_schemas_preserve_every_option() {
        let expected = Config {
            hidden: 5120,
            intermediate: 17408,
            layers: 5,
            vocab: 248320,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            block: 16,
            mask: 248070,
            window: 2048,
            group: 16,
            rank: 256,
            topk: 16,
            eps: 1e-6,
            theta: 10000000.0,
            taps: [5, 19, 33, 47, 61, 0, 0, 0],
            n_taps: 5,
            kind: Kind::Dflash2,
            code: 0,
            bridge_eps: 0.0,
        };
        assert_eq!(
            Ok(expected),
            Config::parse(FIXTURE.as_bytes(), &target(5120, 64))
        );
        let mut moe = FIXTURE.to_owned();
        for (from, to) in [
            ("5120", "2048"),
            ("17408", "6144"),
            ("248070", "248077"),
            ("\"num_hidden_layers\":5", "\"num_hidden_layers\":6"),
            ("[5,19,33,47,61]", "[1,6,11,16,22,27,32,37]"),
            ("\"layer_types\":[", "\"layer_types\":[\"sliding_attention\","),
        ] {
            moe = moe.replace(from, to);
        }
        let mut moe_expected = expected;
        moe_expected.hidden = 2048;
        moe_expected.intermediate = 6144;
        moe_expected.layers = 6;
        moe_expected.mask = 248077;
        moe_expected.taps = [1, 6, 11, 16, 22, 27, 32, 37];
        moe_expected.n_taps = 8;
        assert_eq!(
            Ok(moe_expected),
            Config::parse(moe.as_bytes(), &target(2048, 40))
        );
    }

    /// Mirrors `cuda_draft_config_test.zig:56  test "Qwen DFlash2 config: a tap layer named twice is refused, as the ring would hold one residual in two taps"`.
    #[test]
    fn qwen_dflash2_config_a_tap_layer_named_twice_is_refused() {
        for taps in ["[5,19,33,19,61]", "[5,5]"] {
            let bytes = FIXTURE.replace("[5,19,33,47,61]", taps);
            assert_eq!(
                Err(Error::BadDraftConfig),
                Config::parse(bytes.as_bytes(), &target(5120, 64))
            );
        }
        let one = FIXTURE.replace("[5,19,33,47,61]", "[61]");
        let c = Config::parse(one.as_bytes(), &target(5120, 64)).unwrap();
        assert_eq!(&[61], &c.taps[..c.n_taps]);
    }

    /// Mirrors `cuda_draft_config_test.zig:68  test "Qwen DFlash2 config: missing or malformed attention declarations are refused"`.
    #[test]
    fn qwen_dflash2_config_missing_or_malformed_attention_declarations_refused() {
        for raw in [None, Some("null"), Some("0"), Some("1"), Some("\"true\""), Some("[]"), Some("{}")] {
            let bytes = changed("use_sliding_window", raw);
            assert_eq!(
                Err(Error::BadDraftConfig),
                Config::parse(bytes.as_bytes(), &target(5120, 64)),
                "{raw:?}"
            );
        }
        for raw in [
            None,
            Some("null"),
            Some("true"),
            Some("1"),
            Some("\"sliding_attention\""),
            Some("{}"),
            Some("[]"),
            Some("[\"sliding_attention\"]"),
            Some("[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\"]"),
            Some("[\"sliding_attention\",\"sliding_attention\",null,\"sliding_attention\",\"sliding_attention\"]"),
        ] {
            let bytes = changed("layer_types", raw);
            assert_eq!(
                Err(Error::BadDraftConfig),
                Config::parse(bytes.as_bytes(), &target(5120, 64)),
                "{raw:?}"
            );
        }
    }

    /// Mirrors `cuda_draft_config_test.zig:84  test "Qwen DFlash2 config: disabled sliding and unsupported layers at every position cannot be reinterpreted"`.
    #[test]
    fn qwen_dflash2_config_disabled_sliding_and_unsupported_layers_refused() {
        let disabled = changed("use_sliding_window", Some("false"));
        assert_eq!(
            Err(Error::UnsupportedDraftConfig),
            Config::parse(disabled.as_bytes(), &target(5120, 64))
        );
        for kind in [
            "full_attention",
            "linear_attention",
            "unknown",
            "",
            "Sliding_attention",
        ] {
            for i in 0..5 {
                let mut types = ["sliding_attention"; 5];
                types[i] = kind;
                let raw = serde_json::to_string(&types).unwrap();
                let bytes = changed("layer_types", Some(&raw));
                assert_eq!(
                    Err(Error::UnsupportedDraftConfig),
                    Config::parse(bytes.as_bytes(), &target(5120, 64)),
                    "{kind} at {i}"
                );
            }
        }
    }

    /// Mirrors `cuda_draft_config_test.zig:101  test "Qwen DFlash2 config: the on-disk reader refuses a mixed layer without any weights or device"`.
    #[test]
    fn qwen_dflash2_config_on_disk_reader_refuses_mixed_layer() {
        let dir = std::env::temp_dir().join(format!("fz-draftcfg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), FIXTURE).unwrap();
        assert_eq!(
            Config::parse(FIXTURE.as_bytes(), &target(5120, 64)),
            Config::read(&dir, &target(5120, 64))
        );
        let mixed = FIXTURE.replace(
            "\"layer_types\":[\"sliding_attention\"",
            "\"layer_types\":[\"full_attention\"",
        );
        std::fs::write(dir.join("config.json"), mixed).unwrap();
        assert_eq!(
            Err(Error::UnsupportedDraftConfig),
            Config::read(&dir, &target(5120, 64))
        );
        // declared: top-level dflash_config object present (mirrors cuda_draft_config.zig:164)
        assert!(declared(&dir));
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5_moe","text_config":{}}"#,
        )
        .unwrap();
        assert!(!declared(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
