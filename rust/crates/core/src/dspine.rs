//! DSpine (Tencent's code-bridge block drafter) for any backend: its config
//! contract and the exact-sender table walk.
//!
//! Port of `zig/src/core/dspine.zig` (173 lines).

use serde_json::{Map, Value};

/// The serial second pass's candidates a row (head_topk), as every backend's
/// table fixes them.
///
/// Upstream: `dspine.zig:5  pub const head_topk`.
pub const HEAD_TOPK: usize = 16;

/// The widest sliding window admitted.
///
/// Upstream: `dspine.zig:7  pub const most_window`.
pub const MOST_WINDOW: usize = 8192;

/// The config's refusals (upstream's error set plus `narrowed`'s window
/// bound).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    UnsupportedDraftConfig,
    DSpineWindowOutOfRange,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftConfig => "BadDraftConfig",
            Error::UnsupportedDraftConfig => "UnsupportedDraftConfig",
            Error::DSpineWindowOutOfRange => "DSpineWindowOutOfRange",
        })
    }
}

impl std::error::Error for Error {}

/// A DSpine checkpoint's contract, read from its config.json alone.
///
/// Upstream: `dspine.zig:10  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block: usize,
    pub mask: u32,
    /// sliding_window: a block row sees context rows at most window - 1
    /// behind it.
    pub window: usize,
    /// the bridge's code width
    pub code: usize,
    /// its message width
    pub rank: usize,
    pub topk: usize,
    pub eps: f32,
    pub bridge_eps: f32,
    pub theta: f64,
    pub target_layers: usize,
    pub taps: [u32; 8],
    pub n_taps: usize,
}

impl Shape {
    /// Upstream: `dspine.zig:31  pub fn tapIds`.
    pub fn tap_ids(&self) -> &[u32] {
        &self.taps[..self.n_taps]
    }
}

/// Whether a parsed config.json declares DSpine: a dflash_config with a
/// selected-prefix code bridge.
///
/// Upstream: `dspine.zig:37  pub fn declared`.
pub fn declared(root: &Value) -> bool {
    let Some(o) = root.as_object() else {
        return false;
    };
    let Some(d) = o.get("dflash_config").and_then(Value::as_object) else {
        return false;
    };
    d.contains_key("selected_prefix_code_bridge")
}

fn object<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Map<String, Value>, Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    v.as_object().ok_or(Error::BadDraftConfig)
}

fn text(o: &Map<String, Value>, key: &str, want: &str) -> Result<(), Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    let Some(s) = v.as_str() else {
        return Err(Error::BadDraftConfig);
    };
    if s != want {
        return Err(Error::UnsupportedDraftConfig);
    }
    Ok(())
}

fn flag(o: &Map<String, Value>, key: &str, want: bool) -> Result<(), Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    let Value::Bool(b) = v else {
        return Err(Error::BadDraftConfig);
    };
    if *b != want {
        return Err(Error::UnsupportedDraftConfig);
    }
    Ok(())
}

fn int(o: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    let Value::Number(n) = v else {
        return Err(Error::BadDraftConfig);
    };
    let Some(i) = n.as_i64() else {
        return Err(Error::BadDraftConfig);
    };
    if i <= 0 {
        return Err(Error::BadDraftConfig);
    }
    usize::try_from(i).map_err(|_| Error::BadDraftConfig)
}

fn num(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    let Value::Number(n) = v else {
        return Err(Error::BadDraftConfig);
    };
    let value = if let Some(i) = n.as_i64() {
        i as f64
    } else if let Some(f) = n.as_f64() {
        f
    } else {
        return Err(Error::BadDraftConfig);
    };
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(Error::BadDraftConfig)
    }
}

/// The block-causal bridge with the exact-sender serial table, all-sliding
/// plain-rope layers; anything else refused.
///
/// Upstream: `dspine.zig:76  pub fn parse`.
pub fn parse(root: &Value) -> Result<Shape, Error> {
    let o = root.as_object().ok_or(Error::BadDraftConfig)?;
    let arch = o.get("architectures").ok_or(Error::BadDraftConfig)?;
    let Value::Array(items) = arch else {
        return Err(Error::BadDraftConfig);
    };
    if items.len() != 1 {
        return Err(Error::BadDraftConfig);
    }
    let Some(name) = items[0].as_str() else {
        return Err(Error::BadDraftConfig);
    };
    // Tencent's revs spell the same drafter either way
    if name != "DFlashDraftModel" && name != "DSpineDraftModel" {
        return Err(Error::UnsupportedDraftConfig);
    }
    let d = object(o, "dflash_config")?;
    let bridge = object(d, "selected_prefix_code_bridge")?;
    let second = object(o, "code_bridge_second_pass")?;
    let refine = object(d, "selected_prefix_last_write_refine")?;
    text(second, "mode", "serial_table")?;
    text(refine, "kind", "exact_sender")?;
    text(d, "selected_prefix_decode_mode", "serial")?;
    text(d, "selected_prefix_feature_write_mode", "independent")?;
    flag(d, "draft_block_causal", true)?;
    flag(d, "selected_prefix_feature_writes", true)?;
    flag(d, "selected_prefix_terminal", false)?;
    flag(o, "is_causal", true)?;
    flag(o, "use_sliding_window", true)?;
    let rope = object(o, "rope_parameters")?;
    if let Some(v) = rope.get("rope_type") {
        if v.as_str() != Some("default") {
            return Err(Error::UnsupportedDraftConfig);
        }
    }
    if o.get("rope_scaling").is_some_and(|v| !v.is_null()) {
        return Err(Error::UnsupportedDraftConfig);
    }
    let mut s = Shape {
        hidden: int(o, "hidden_size")?,
        intermediate: int(o, "intermediate_size")?,
        layers: int(o, "num_hidden_layers")?,
        vocab: int(o, "vocab_size")?,
        heads: int(o, "num_attention_heads")?,
        kv_heads: int(o, "num_key_value_heads")?,
        head_dim: int(o, "head_dim")?,
        block: int(o, "block_size")?,
        mask: u32::try_from(int(d, "mask_token_id")?).map_err(|_| Error::BadDraftConfig)?,
        window: int(o, "sliding_window")?,
        code: int(bridge, "code_size")?,
        rank: int(bridge, "rank")?,
        topk: int(second, "head_topk")?,
        eps: num(o, "rms_norm_eps")? as f32,
        bridge_eps: num(bridge, "eps")? as f32,
        theta: num(rope, "rope_theta")?,
        target_layers: int(o, "num_target_layers")?,
        taps: [0; 8],
        n_taps: 0,
    };
    let types = o.get("layer_types").ok_or(Error::BadDraftConfig)?;
    let Value::Array(items) = types else {
        return Err(Error::BadDraftConfig);
    };
    if items.len() != s.layers {
        return Err(Error::BadDraftConfig);
    }
    for t in items {
        let Some(name) = t.as_str() else {
            return Err(Error::BadDraftConfig);
        };
        if name != "sliding_attention" {
            return Err(Error::UnsupportedDraftConfig);
        }
    }
    let writes = d
        .get("selected_prefix_feature_layers")
        .ok_or(Error::BadDraftConfig)?;
    let Value::Array(items) = writes else {
        return Err(Error::UnsupportedDraftConfig);
    };
    if items.len() != s.layers {
        return Err(Error::UnsupportedDraftConfig);
    }
    for (i, v) in items.iter().enumerate() {
        if v.as_i64() != Some((i + 1) as i64) {
            return Err(Error::UnsupportedDraftConfig);
        }
    }
    let taps = d.get("target_layer_ids").ok_or(Error::BadDraftConfig)?;
    let Value::Array(items) = taps else {
        return Err(Error::BadDraftConfig);
    };
    if items.is_empty() || items.len() > s.taps.len() {
        return Err(Error::BadDraftConfig);
    }
    for (i, v) in items.iter().enumerate() {
        let Some(tap) = v.as_i64() else {
            return Err(Error::BadDraftConfig);
        };
        if tap < 0 || tap as u64 >= s.target_layers as u64 {
            return Err(Error::BadDraftConfig);
        }
        s.taps[i] = u32::try_from(tap).map_err(|_| Error::BadDraftConfig)?;
    }
    s.n_taps = items.len();
    if int(refine, "head_topk")? != s.topk || s.topk != HEAD_TOPK {
        return Err(Error::UnsupportedDraftConfig);
    }
    if s.block != 16
        || s.mask as usize >= s.vocab
        || s.heads % s.kv_heads != 0
        || s.head_dim % 2 != 0
    {
        return Err(Error::UnsupportedDraftConfig);
    }
    if s.code % 64 != 0 || s.rank % 64 != 0 || s.hidden % 64 != 0 {
        return Err(Error::UnsupportedDraftConfig);
    }
    if !(s.block..=MOST_WINDOW).contains(&s.window) {
        return Err(Error::UnsupportedDraftConfig);
    }
    Ok(s)
}

/// A served window (TF_DSPINE_WINDOW): a block up to the checkpoint's
/// sliding_window, never wider; 0 keeps it.
///
/// Upstream: `dspine.zig:142  pub fn narrowed`.
pub fn narrowed(s: Shape, window: usize) -> Result<Shape, Error> {
    if window == 0 {
        return Ok(s);
    }
    if !(s.block..=s.window).contains(&window) {
        return Err(Error::DSpineWindowOutOfRange);
    }
    let mut out = s;
    out.window = window;
    Ok(out)
}

/// Row r's sender for `pred`: 0 on row 0 (all hold the pending token), else
/// its index in the row before's candidates.
///
/// Upstream: `dspine.zig:151  pub fn sender`.
pub fn sender(r: usize, previous: &[u32], pred: u32) -> Option<usize> {
    if r == 0 {
        return Some(0);
    }
    previous.iter().position(|&id| id == pred)
}

/// The greedy chain through `table` [row][sender][candidate] over
/// `candidates` [row][k]: ties to the earlier one.
///
/// Upstream: `dspine.zig:158  pub fn chain`.
pub fn chain(candidates: &[u32], table: &[f32], k: usize, out: &mut [u32]) {
    let mut s: usize = 0;
    for (r, o) in out.iter_mut().enumerate() {
        let row = &table[(r * k + s) * k..][..k];
        let mut best: usize = 0;
        for (j, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = j;
            }
        }
        *o = candidates[r * k + best];
        s = best;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // tencent/Qwen3.8-27B-DSpine-b16's config.json (rev ea909c0f5f) without
    // its training-only keys.
    const FIXTURE: &str = r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,"attention_dropout":0.0,"block_size":16,
"code_bridge_second_pass":{"first_exact":4,"head_topk":16,"mode":"serial_table"},"dflash_config":{
"draft_block_causal":true,"mask_token_id":248070,"selected_prefix_code_bridge":{"code_size":1024,"eps":1e-06,
"kappa":10.0,"rank":512},"selected_prefix_decode_mode":"serial","selected_prefix_feature_layers":[1,2,3,4,5],
"selected_prefix_feature_write_mode":"independent","selected_prefix_feature_writes":true,
"selected_prefix_last_write_refine":{"head_topk":16,"kind":"exact_sender","version":1,"weight":1.0},
"selected_prefix_terminal":false,"target_layer_ids":[1,16,31,46,61]},"dtype":"bfloat16","head_dim":128,
"hidden_act":"silu","hidden_size":5120,"intermediate_size":17408,"is_causal":true,"layer_types":[
"sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
"model_type":"qwen3","num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,
"num_target_layers":64,"rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":10000000,"rope_type":"default"},
"rope_scaling":null,"sliding_window":8192,"tie_word_embeddings":false,"use_sliding_window":true,
"vocab_size":248320}"#;

    fn parsed(text: &str) -> Result<Shape, Error> {
        let doc: Value = serde_json::from_str(text).map_err(|_| Error::BadDraftConfig)?;
        parse(&doc)
    }

    /// Upstream: `dspine_test.zig:30  test "DSpine config: Tencent's 27B
    /// drafter, its taps, bridge widths and 8,192 window"`.
    #[test]
    fn dspine_config_tencents_27b_drafter_its_taps_bridge_widths_and_8192_window() {
        let s = parsed(FIXTURE).unwrap();
        assert_eq!(&[1, 16, 31, 46, 61], s.tap_ids());
        assert_eq!(1024, s.code);
        assert_eq!(512, s.rank);
        assert_eq!(16, s.topk);
        assert_eq!(16, s.block);
        assert_eq!(8192, s.window);
        assert_eq!(248070, s.mask);
        assert_eq!(1e-6f32, s.bridge_eps);
        let doc: Value = serde_json::from_str(FIXTURE).unwrap();
        assert!(declared(&doc));
    }

    /// Upstream: `dspine_test.zig:45  test "DSpine config: the
    /// DSpineDraftModel spelling parses to the same shape as
    /// DFlashDraftModel's"`.
    #[test]
    fn dspine_config_the_dspinedraftmodel_spelling_parses_to_the_same_shape_as_dflashdraftmodels() {
        let spined = FIXTURE.replace("\"DFlashDraftModel\"", "\"DSpineDraftModel\"");
        assert_eq!(parsed(FIXTURE).unwrap(), parsed(&spined).unwrap());
    }

    /// Upstream: `dspine_test.zig:51  test "DSpine config: another second
    /// pass, decode mode, write mode or a non-causal block is refused"`.
    #[test]
    fn dspine_config_another_second_pass_decode_mode_write_mode_or_a_non_causal_block_is_refused() {
        let edits = [
            ("\"mode\":\"serial_table\"", "\"mode\":\"parallel\""),
            ("\"kind\":\"exact_sender\"", "\"kind\":\"mean_sender\""),
            (
                "\"selected_prefix_decode_mode\":\"serial\"",
                "\"selected_prefix_decode_mode\":\"parallel\"",
            ),
            (
                "\"selected_prefix_feature_write_mode\":\"independent\"",
                "\"selected_prefix_feature_write_mode\":\"shared\"",
            ),
            ("\"draft_block_causal\":true", "\"draft_block_causal\":false"),
            (
                "\"selected_prefix_terminal\":false",
                "\"selected_prefix_terminal\":true",
            ),
            ("\"head_topk\":16,\"mode\"", "\"head_topk\":8,\"mode\""),
            ("\"block_size\":16", "\"block_size\":8"),
            ("\"sliding_window\":8192", "\"sliding_window\":16384"),
            ("[1,2,3,4,5]", "[1,2,3,4]"),
            ("\"DFlashDraftModel\"", "\"DFlash2DraftModel\""),
            (
                "\"rope_scaling\":null",
                "\"rope_scaling\":{\"type\":\"yarn\"}",
            ),
        ];
        for (from, to) in edits {
            let bad = FIXTURE.replace(from, to);
            assert_eq!(
                Err(Error::UnsupportedDraftConfig),
                parsed(&bad),
                "{from} -> {to}"
            );
        }
        let missing = FIXTURE.replace("\"selected_prefix_feature_writes\":true,", "");
        assert_eq!(Err(Error::BadDraftConfig), parsed(&missing));
    }

    /// Upstream: `dspine_test.zig:76  test "DSpine config: a DFlash2 config
    /// is not declared DSpine"`.
    #[test]
    fn dspine_config_a_dflash2_config_is_not_declared_dspine() {
        let doc: Value = serde_json::from_str("{\"dflash_config\":{\"block_size\":8}}").unwrap();
        assert!(!declared(&doc));
    }

    /// Upstream: `dspine_test.zig:82  test "DSpine table: the walk follows
    /// the sender's row; the sender is the chosen candidate's index"`.
    #[test]
    fn dspine_table_the_walk_follows_the_senders_row_the_sender_is_the_chosen_candidates_index() {
        let cand = [10u32, 11, 20, 21];
        // [row][sender][candidate]: row 1 after 10 prefers 21, after 11
        // prefers 20
        let table = [1.0f32, 0.0, 1.0, 0.0, 0.0, 2.0, 3.0, 0.0];
        let mut out = [0u32; 2];
        chain(&cand, &table, 2, &mut out);
        assert_eq!(&[10, 21], &out);
        assert_eq!(Some(1), sender(1, &cand[..2], 11));
        assert_eq!(Some(0), sender(0, &cand[..2], 99));
        assert_eq!(None, sender(1, &cand[..2], 99));
    }

    /// Upstream: `dspine_test.zig:94  test "DSpine narrowed: a served window
    /// between the block and the checkpoint's own replaces it; 0 keeps it"`.
    #[test]
    fn dspine_narrowed_a_served_window_between_the_block_and_the_checkpoints_own_replaces_it_0_keeps_it()
    {
        let doc: Value = serde_json::from_str(FIXTURE).unwrap();
        let s = parse(&doc).unwrap();
        assert_eq!(Ok(s), narrowed(s, 0));
        let mut narrow = s;
        narrow.window = 2048;
        assert_eq!(Ok(narrow), narrowed(s, 2048));
        assert_eq!(16, narrowed(s, 16).unwrap().window);
        assert_eq!(
            Err(Error::DSpineWindowOutOfRange),
            narrowed(s, 15)
        );
        assert_eq!(
            Err(Error::DSpineWindowOutOfRange),
            narrowed(s, 8193)
        );
        // never wider than trained
        assert_eq!(
            Err(Error::DSpineWindowOutOfRange),
            narrowed(narrow, 4096)
        );
    }
}
