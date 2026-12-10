//! Nemotron-H dimensions from config.json, one Config for every backend,
//! checked against the shapes our kernels serve.
//!
//! Port of `zig/src/families/nemotron/config.zig` (344 lines) — the shape,
//! the quantization admission with its reasons, and the Lightning pins.

/// Why a check refused the checkpoint, kept for the caller's log line
/// (upstream config.zig:10  Why).
#[derive(Default)]
pub struct Why {
    buf: String,
}

impl Why {
    pub fn set(&mut self, text: impl std::fmt::Display) {
        // upstream cuts at 320 bytes; the port keeps the whole words
        self.buf = text.to_string();
    }

    pub fn text(&self) -> &str {
        &self.buf
    }
}

/// A block's mixer (upstream config.zig:4  Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Mamba,
    Moe,
    Attention,
}

pub const MAX_LAYERS: usize = 64;
/// The most experts a latent MoE layer takes (upstream config.zig:11).
pub const LATENT_MAX_EXPERTS: usize = 1024;

/// One MoE layer's own experts and width (upstream config.zig:42 Moe).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moe {
    pub experts: usize,
    pub width: usize,
}

/// The MTP head's acceptance at depth 1, 2, ... given the ones before it,
/// until a stream has its own (upstream config.zig:7  draft_prior).
pub const DRAFT_PRIOR: [f64; 8] = [0.8, 0.72, 0.68, 0.62, 0.58, 0.55, 0.5, 0.5];

/// Why a config refused (upstream config.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotNemotronH,
    UnsupportedBlock,
    UnsupportedQuantization,
    MixedQuantization,
    UnsupportedShapes,
    BoltNeedsRowKernels,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadConfig => "config.json's fields are malformed",
            Error::NotNemotronH => "the model_type is not nemotron_h",
            Error::UnsupportedBlock => "a block's type is unsupported",
            Error::UnsupportedQuantization => "the checkpoint's quantization is unsupported",
            Error::MixedQuantization => "the checkpoint's quantization is mixed",
            Error::UnsupportedShapes => "the shapes differ from the kernels built for Lightning",
            Error::BoltNeedsRowKernels => "the Puzzle runs on the row kernels only",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The text model's shape (upstream config.zig:15  Config).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub kinds: Vec<Kind>,
    pub mamba_heads: usize,
    pub mamba_head_dim: usize,
    pub groups: usize,
    pub state: usize,
    pub conv_kernel: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub routed_scaling: f32,
    pub norm_topk: bool,
    pub eps: f32,
    /// the Mamba dt clamp, (0, inf) when the config sets none
    pub dt_min: f32,
    pub dt_max: f32,
    pub group_size: usize,
    pub bits: usize,
    pub eos: [u32; 4],
    pub eos_count: usize,
    /// The Puzzle's per-layer MoE shapes (upstream's moe array; the aggregate
    /// `experts`/`expert_width` above stay their widest).
    pub moe: [Moe; MAX_LAYERS],
    /// The Nemotron-H Puzzle (Bolt) checkpoint and its latent width.
    pub bolt: bool,
    pub latent: usize,
}

impl Config {
    /// The test walk's zeros: every field until a test or a read fills it.
    #[cfg(test)]
    pub fn new_for_tests() -> Config {
        Config {
            hidden: 0,
            vocab: 0,
            layers: 0,
            kinds: Vec::new(),
            mamba_heads: 0,
            mamba_head_dim: 0,
            groups: 0,
            state: 0,
            conv_kernel: 0,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            experts: 0,
            top_k: 0,
            expert_width: 0,
            shared_width: 0,
            routed_scaling: 0.0,
            norm_topk: false,
            eps: 0.0,
            dt_min: 0.0,
            dt_max: 0.0,
            group_size: 0,
            bits: 0,
            eos: [0; 4],
            eos_count: 0,
            moe: [Moe::default(); MAX_LAYERS],
            bolt: false,
            latent: 0,
        }
    }

    /// `dir`/config.json (upstream config.zig:62  read).
    pub fn read(dir: &std::path::Path) -> Result<Config, Error> {
        let text = std::fs::read(dir.join("config.json")).map_err(|_| Error::BadConfig)?;
        let mut why = Why::default();
        parse(&text, &mut why).inspect_err(|_| {
            if !why.text().is_empty() {
                eprintln!("{}: {}", dir.join("config.json").display(), why.text());
            }
        })
    }

    pub fn inner(&self) -> usize {
        self.mamba_heads * self.mamba_head_dim
    }

    pub fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }

    pub fn proj_dim(&self) -> usize {
        self.inner() + self.conv_dim() + self.mamba_heads
    }

    pub fn qkv_dim(&self) -> usize {
        (self.heads + 2 * self.kv_heads) * self.head_dim
    }

    /// A token's expert pairs: its routed experts, then the shared expert's
    /// two halves (upstream config.zig:38  slots).
    pub fn slots(&self) -> usize {
        self.top_k + 2
    }

    pub fn count(&self, kind: Kind) -> usize {
        self.kinds[..self.layers].iter().filter(|&&k| k == kind).count()
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos[..self.eos_count].contains(&token)
    }
}

pub(crate) fn int(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Result<usize, Error> {
    obj.get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or(Error::BadConfig)
}

fn number(v: &serde_json::Value) -> Result<f64, Error> {
    match v {
        serde_json::Value::Number(n) => n.as_f64().ok_or(Error::BadConfig),
        _ => Err(Error::BadConfig),
    }
}

#[allow(dead_code)] // upstream's float helper (the eps read; the port's parse inlines it)
fn float(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Result<f32, Error> {
    obj.get(key)
        .ok_or(Error::BadConfig)
        .and_then(number)
        .map(|v| v as f32)
}

pub(crate) fn kind_of(name: &str) -> Result<Kind, Error> {
    match name {
        "mamba" | "M" => Ok(Kind::Mamba),
        "moe" | "E" => Ok(Kind::Moe),
        "attention" | "*" => Ok(Kind::Attention),
        _ => Err(Error::UnsupportedBlock),
    }
}

/// The quantization block as MLX reads it: "quantization", else the
/// "quantization_config" that mirrors it (upstream config.zig:111).
fn quant_block(o: &serde_json::Map<String, serde_json::Value>) -> Option<serde_json::Map<String, serde_json::Value>> {
    for key in ["quantization", "quantization_config"] {
        if let Some(v) = o.get(key) {
            if let Some(m) = v.as_object() {
                if !m.is_empty() {
                    return Some(m.clone());
                }
            }
        }
    }
    None
}

/// A quantization block's own fields; every other key names a module
/// (upstream config.zig:119  blockField).
fn block_field(key: &str) -> bool {
    ["bits", "group_size", "mode", "quant_method"].contains(&key)
}

/// MLX's affine mode, the one an entry has when it names none (upstream
/// config.zig:126  affine).
fn affine(o: &serde_json::Map<String, serde_json::Value>) -> bool {
    let Some(m) = o.get("mode") else { return true };
    match m {
        serde_json::Value::Null => true,
        serde_json::Value::String(s) => s.is_empty() || s.eq_ignore_ascii_case("affine"),
        _ => false,
    }
}

/// A positive integer field, `default` when absent or null, 0 when
/// unreadable (upstream config.zig:137  width).
fn width(o: &serde_json::Map<String, serde_json::Value>, key: &str, default: usize) -> usize {
    let Some(v) = o.get(key) else { return default };
    match v {
        serde_json::Value::Null => default,
        serde_json::Value::Number(n) => n.as_u64().filter(|i| *i > 0).unwrap_or(0) as usize,
        _ => 0,
    }
}

/// The checkpoint's bits and group size; a per-module entry at any other
/// width is refused, as the kernels read one (upstream config.zig:147
/// quantization).
fn quantization(
    c: &mut Config,
    o: &serde_json::Map<String, serde_json::Value>,
    why: &mut Why,
) -> Result<(), Error> {
    let Some(q) = quant_block(o) else {
        why.set("config.json declares no quantization; the native Nemotron kernels read MLX affine checkpoints");
        return Err(Error::UnsupportedQuantization);
    };
    if let Some(m) = q.get("quant_method") {
        let ok = m.is_null()
            || m.as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("mlx") || s.eq_ignore_ascii_case("affine"));
        if !ok {
            why.set(format!(
                "config.json's quant_method is {m}; the native Nemotron kernels read MLX affine checkpoints"
            ));
            return Err(Error::UnsupportedQuantization);
        }
    }
    if !affine(&q) {
        why.set(format!(
            "config.json quantizes in mode {}; the native Nemotron kernels read MLX affine checkpoints",
            serde_json::to_string(q.get("mode").unwrap_or(&serde_json::Value::Null)).unwrap_or_default()
        ));
        return Err(Error::UnsupportedQuantization);
    }
    c.bits = width(&q, "bits", 0);
    c.group_size = width(&q, "group_size", 64);
    if c.bits == 0 || c.group_size == 0 {
        why.set("config.json's quantization has no readable bits or group_size");
        return Err(Error::UnsupportedQuantization);
    }
    for (path, v) in &q {
        if !block_field(path) {
            module(&*c, path, v, why)?;
        }
    }
    Ok(())
}

/// A per-module entry as nn.quantize reads it: true, or a dict at the
/// checkpoint's width, passes; anything else is refused (upstream
/// config.zig:171  module). An output projection Sliding Weights wrote in
/// bf16 rides as learned (upstream config.zig:202  learned).
fn module(c: &Config, path: &str, v: &serde_json::Value, why: &mut Why) -> Result<(), Error> {
    match v {
        serde_json::Value::Bool(on) => {
            if *on || learned(path) {
                return Ok(());
            }
        }
        serde_json::Value::Object(m) => {
            // upstream's `.object => |m| if (m.count() > 0)`: an empty dict
            // falls to the unquantized refusal
            if !m.is_empty() {
                // a dict's missing bits or group_size take to_quantized's
                // affine defaults, not the top level's
                let bits = width(m, "bits", 4);
                let group = width(m, "group_size", 64);
                if affine(m) && bits == c.bits && group == c.group_size {
                    return Ok(());
                }
                if !affine(m) || bits == 0 || group == 0 {
                    why.set(format!(
                        "config.json quantizes {path} as {}; the native Nemotron kernels read every matrix at {}-bit in groups of {}",
                        serde_json::to_string(v).unwrap_or_default(),
                        c.bits,
                        c.group_size
                    ));
                } else {
                    why.set(format!(
                        "config.json quantizes {path} at {bits}-bit in groups of {group}; the native Nemotron kernels read every matrix at the checkpoint's {}-bit in groups of {}",
                        c.bits, c.group_size
                    ));
                }
                return Err(Error::MixedQuantization);
            }
        }
        serde_json::Value::Null => {}
        _ => return Ok(()),
    }
    why.set(format!(
        "config.json leaves {path} unquantized; the native Nemotron kernels read every matrix at {}-bit in groups of {}",
        c.bits, c.group_size
    ));
    Err(Error::MixedQuantization)
}

/// An output projection Sliding Weights wrote in bf16: the loader reads it
/// as codes plus a residual (upstream config.zig:202  learned).
fn learned(path: &str) -> bool {
    if !path.starts_with("backbone.layers.") {
        return false;
    }
    for leaf in [
        ".mixer.shared_experts.down_proj",
        ".mixer.out_proj",
        ".mixer.o_proj",
    ] {
        if path.ends_with(leaf) {
            return true;
        }
    }
    false
}

/// config.json's text; a refusal's reason goes to `why` (upstream
/// config.zig:212  parse).
pub fn parse(text: &[u8], why: &mut Why) -> Result<Config, Error> {
    let root: serde_json::Value =
        serde_json::from_slice(text).map_err(|_| Error::BadConfig)?;
    let o = root.as_object().ok_or(Error::BadConfig)?;
    let model_type = o.get("model_type").ok_or(Error::BadConfig)?;
    if model_type.as_str() != Some("nemotron_h") {
        return Err(Error::NotNemotronH);
    }
    let mut c = Config {
        hidden: int(o, "hidden_size")?,
        vocab: int(o, "vocab_size")?,
        layers: 0,
        kinds: vec![Kind::Mamba; MAX_LAYERS],
        mamba_heads: int(o, "mamba_num_heads")?,
        mamba_head_dim: int(o, "mamba_head_dim")?,
        groups: int(o, "n_groups")?,
        state: int(o, "ssm_state_size")?,
        conv_kernel: int(o, "conv_kernel")?,
        heads: int(o, "num_attention_heads")?,
        kv_heads: int(o, "num_key_value_heads")?,
        head_dim: 0,
        experts: int(o, "n_routed_experts")?,
        top_k: int(o, "num_experts_per_tok")?,
        expert_width: int(o, "moe_intermediate_size")?,
        shared_width: int(o, "moe_shared_expert_intermediate_size")?,
        routed_scaling: match o.get("routed_scaling_factor") {
            Some(v) => number(v)? as f32,
            None => 1.0,
        },
        norm_topk: true,
        eps: match o.get("layer_norm_epsilon") {
            Some(v) => number(v)? as f32,
            None => 1e-5,
        },
        dt_min: 0.0,
        dt_max: f32::INFINITY,
        group_size: 64,
        bits: 4,
        eos: [0; 4],
        eos_count: 0,
        moe: [Moe::default(); MAX_LAYERS],
        bolt: false,
        latent: 0,
    };
    c.head_dim = match o.get("head_dim") {
        Some(v) => v.as_u64().ok_or(Error::BadConfig)? as usize,
        None => c.hidden / c.heads,
    };
    if let Some(v) = o.get("norm_topk_prob") {
        c.norm_topk = v.as_bool().ok_or(Error::BadConfig)?;
    }
    // hybrid_override_pattern (one character a block) wins over
    // layers_block_type, as the Python loader reads them
    if let Some(v) = o.get("hybrid_override_pattern") {
        if let Some(pattern) = v.as_str() {
            if !pattern.is_empty() {
                if pattern.len() > MAX_LAYERS {
                    return Err(Error::BadConfig);
                }
                for (i, ch) in pattern.chars().enumerate() {
                    c.kinds[i] = kind_of(&ch.to_string())?;
                }
                c.layers = pattern.len();
            }
        }
    }
    if c.layers == 0 {
        let blocks = o
            .get("layers_block_type")
            .and_then(|v| v.as_array())
            .ok_or(Error::BadConfig)?;
        if blocks.len() > MAX_LAYERS {
            return Err(Error::BadConfig);
        }
        for (i, b) in blocks.iter().enumerate() {
            c.kinds[i] = kind_of(b.as_str().ok_or(Error::BadConfig)?)?;
        }
        c.layers = blocks.len();
    }
    if let Some(e) = o.get("eos_token_id") {
        match e {
            serde_json::Value::Number(n) => {
                c.eos[0] = n.as_u64().ok_or(Error::BadConfig)? as u32;
                c.eos_count = 1;
            }
            serde_json::Value::Array(a) => {
                for x in a.iter().take(4) {
                    c.eos[c.eos_count] = x.as_u64().ok_or(Error::BadConfig)? as u32;
                    c.eos_count += 1;
                }
            }
            _ => {}
        }
    }
    if let Some(v) = o.get("time_step_limit") {
        if let Some(a) = v.as_array() {
            if a.len() == 2 {
                c.dt_min = number(&a[0])? as f32;
                c.dt_max = number(&a[1])? as f32;
            }
        }
    }
    quantization(&mut c, o, why)?;
    c.kinds.truncate(MAX_LAYERS);
    Ok(c)
}

/// The shapes our kernels serve (Nemotron 3.5 Lightning 30B-A3B, 4-bit
/// groups of 64): Metal's generated sources, CUDA's captured cubins
/// (upstream config.zig:296  checkShapes).
pub fn check_shapes(c: &Config) -> Result<(), Error> {
    let ok = c.hidden == 2688
        && c.vocab == 131072
        && c.mamba_heads == 64
        && c.mamba_head_dim == 64
        && c.groups == 8
        && c.state == 128
        && c.conv_kernel == 4
        && c.heads == 32
        && c.kv_heads == 2
        && c.head_dim == 128
        && c.experts == 128
        && c.top_k == 6
        && c.expert_width == 1856
        && c.shared_width == 3712
        && c.group_size == 64
        && c.bits == 4;
    if !ok {
        eprintln!("this Nemotron-H's shapes differ from the kernels built for Nemotron 3.5 Lightning 30B-A3B");
        return Err(Error::UnsupportedShapes);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIGHTNING: &str = r#"{"model_type": "nemotron_h", "hidden_size": 2688, "vocab_size": 131072, "mamba_num_heads": 64,
     "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32,
     "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
     "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "routed_scaling_factor": 2.5,
     "layer_norm_epsilon": 1e-05, "eos_token_id": [2, 11], "layers_block_type": ["mamba", "moe", "attention"],
     "quantization": {"group_size": 64, "bits": 4}}"#;

    /// The Lightning config with its quantization block's text replaced by
    /// `block` (upstream config.zig's withQuantization — the caller's
    /// blocks carry the `"quantization": ` key themselves).
    fn with_quantization(block: &str) -> Vec<u8> {
        LIGHTNING
            .replace(
                r#""quantization": {"group_size": 64, "bits": 4}"#,
                block,
            )
            .into_bytes()
    }

    /// The Lightning config with its quantization *value* replaced (the
    /// port's no-prefix helper, for the refusals' blocks).
    fn with_quantization_value(block: &str) -> Vec<u8> {
        LIGHTNING.replace(
            r#""quantization": {"group_size": 64, "bits": 4}"#,
            &format!(r#""quantization": {block}"#),
        ).into_bytes()
    }

    /// parse() must refuse the Lightning config with quantization `block`,
    /// its reason naming each of `words` (upstream's expectRefused).
    fn expect_refused(block: &str, err: Error, words: &[&str]) {
        let text = with_quantization_value(block);
        let mut why = Why::default();
        let result = parse(&text, &mut why);
        assert!(
            result.as_ref().err() == Some(&err),
            "block {block}: expected {err:?}, got {result:?} (why: {})",
            why.text()
        );
        for word in words {
            assert!(
                why.text().contains(word),
                "refusal \"{}\" does not name \"{word}\"",
                why.text()
            );
        }
    }

    /// Per-module quantization entries read as MLX reads them, any other
    /// width refused (upstream config.zig's first test).
    #[test]
    fn per_module_quantization_entries_read_as_mlx_reads_them() {
        // the block's own JSON parses (the fc1 entry's name rides the
        // checkpoint's module paths)
        let probe = with_quantization_value(
            r#"{"group_size": 64, "bits": 4, "backbone.layers.1.mixer.switch_mlp.fc1": {"group_size": 64, "bits": 8}}"#,
        );
        let v: serde_json::Value =
            serde_json::from_slice(&probe).expect("the probe's JSON parses");
        assert_eq!(Some("nemotron_h"), v["model_type"].as_str());
        assert_eq!(64, v["quantization"]["group_size"].as_u64().unwrap());
        let fc1 = "backbone.layers.1.mixer.switch_mlp.fc1";
        for block in [
            r#"{"group_size": 64, "bits": 4, "mode": "affine", "lm_head": true}"#.to_string(),
            format!(r#"{{"bits": 4, "{fc1}": {{"group_size": 64, "bits": 4}}, "lm_head": {{"mode": "affine"}}}}"#),
            r#"{"group_size": 64, "bits": 4, "quant_method": "mlx", "oq_note": "metadata"}"#.to_string(),
        ] {
            let text = with_quantization(&format!(r#""quantization": {block}"#));
            let mut why = Why::default();
            let c = parse(&text, &mut why).expect("the block admits");
            check_shapes(&c).expect("the Lightning shape");
        }
        expect_refused(
            &format!(r#"{{"group_size": 64, "bits": 4, "{fc1}": {{"group_size": 64, "bits": 8}}}}"#),
            Error::MixedQuantization,
            &[fc1, "8-bit in groups of 64"],
        );
        expect_refused(
            r#"{"group_size": 64, "bits": 4, "backbone.embeddings": {"bits": 6}}"#,
            Error::MixedQuantization,
            &["backbone.embeddings", "6-bit"],
        );
        expect_refused(
            r#"{"group_size": 64, "bits": 4, "lm_head": {"group_size": 32}}"#,
            Error::MixedQuantization,
            &["lm_head", "4-bit in groups of 32"],
        );
        expect_refused(
            r#"{"group_size": 64, "bits": 4, "lm_head": false}"#,
            Error::MixedQuantization,
            &["lm_head", "unquantized"],
        );
        expect_refused(
            r#"{"group_size": 64, "bits": 4, "lm_head": {}}"#,
            Error::MixedQuantization,
            &["lm_head", "unquantized"],
        );
        expect_refused(
            r#"{"group_size": 64, "bits": 4, "lm_head": {"mode": "mxfp8"}}"#,
            Error::MixedQuantization,
            &["lm_head", "mxfp8"],
        );
        expect_refused(
            r#"{"group_size": 32, "bits": 4, "mode": "mxfp4"}"#,
            Error::UnsupportedQuantization,
            &["mxfp4"],
        );
        expect_refused(
            r#"{"quant_method": "fp8", "weight_block_size": [128, 128]}"#,
            Error::UnsupportedQuantization,
            &["fp8"],
        );
        expect_refused(
            r#"{"group_size": 64}"#,
            Error::UnsupportedQuantization,
            &["bits"],
        );
        // upstream's `""` block makes the JSON `"quantization": ""` — a
        // string, not a block: the no-quantization refusal
        let text = LIGHTNING
            .replace(
                r#""quantization": {"group_size": 64, "bits": 4}"#,
                r#""quantization": """#,
            )
            .into_bytes();
        let mut why = Why::default();
        assert_eq!(
            Err(Error::UnsupportedQuantization),
            parse(&text, &mut why)
        );
        assert!(why.text().contains("no quantization"));
    }

    /// Parse the Lightning config (upstream config.zig's second test).
    #[test]
    fn parse_the_lightning_config() {
        let mut why = Why::default();
        let c = parse(LIGHTNING.as_bytes(), &mut why).expect("the Lightning config parses");
        assert_eq!(3, c.layers);
        assert_eq!(Kind::Attention, c.kinds[2]);
        assert_eq!(10304, c.proj_dim());
        assert_eq!(6144, c.conv_dim());
        assert_eq!(4608, c.qkv_dim());
        assert_eq!(8, c.slots());
        assert!(c.is_eos(11) && !c.is_eos(3));
        assert_eq!(f32::INFINITY, c.dt_max);
        check_shapes(&c).expect("the Lightning shape");
    }
}
