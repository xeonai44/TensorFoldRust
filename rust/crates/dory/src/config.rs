//! Nemotron-Labs Dory's dimensions from config.json: a looped nGPT stack, its
//! loop count, and the layouts refused.
//!
//! Port of `zig/src/families/dory/config.zig` (555 lines). The fixed 320-byte
//! refusal buffer is an owned `String`; the pinned texts are copied byte for
//! byte from the upstream source.

use serde_json::{Map, Value};
use tensorfold_core::tokenizer::eos;

pub const MAX_SUBLAYERS: usize = 128;
pub const MAX_LOOPS: usize = 4; // llama.cpp's limit, and the card's largest benchmarked count
pub const MAX_EOS: usize = 4;
pub const MAX_WIDTH: usize = 8192; // the rows kernels' widest row: 4 sixteen-byte loads a thread, 256 threads

/// A sublayer: attention over a sliding window, attention over every key
/// before, or a SwiGLU MLP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    Sliding,
    Full,
    #[default]
    Mlp,
}

/// How the projections are stored: NVFP4 W4A16 at group 16, compressed-tensors
/// MXFP8 at group 32, or plain bf16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    Nvfp4,
    Mxfp8,
    Bf16,
}

/// Why a check refused the checkpoint, kept for the caller's log line (tests
/// read it instead).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    pub fn set(&mut self, text: impl Into<String>) {
        self.text = text.into();
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

/// Upstream's config refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotDory,
    UnsupportedLayer,
    UnsupportedKvMode,
    UnsupportedQuantization,
    UnsupportedRope,
    BadLoops,
    BadEos,
    TooManyEos,
    UnsupportedShapes,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotDory => "NotDory",
            Error::UnsupportedLayer => "UnsupportedLayer",
            Error::UnsupportedKvMode => "UnsupportedKvMode",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::UnsupportedRope => "UnsupportedRope",
            Error::BadLoops => "BadLoops",
            Error::BadEos => "BadEos",
            Error::TooManyEos => "TooManyEos",
            Error::UnsupportedShapes => "UnsupportedShapes",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub sublayers: usize,
    pub input: usize,
    pub recurrent: usize,
    pub output: usize,
    pub loops: usize,
    pub kinds: [Kind; MAX_SUBLAYERS],
    pub window: usize,
    pub theta_sliding: f64,
    pub theta_full: f64,
    pub std: f64,
    pub alpha_init: f64,
    pub gate_init: f64,
    pub positions: usize,
    pub quant: Quant,
    pub eos: [u32; MAX_EOS],
    pub eos_count: usize,
}

impl Config {
    #[must_use]
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos[..self.eos_count].contains(&token)
    }

    #[must_use]
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    #[must_use]
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Which block sublayer `i` is in: 0 input, 1 recurrent, 2 output.
    #[must_use]
    pub fn block(&self, i: usize) -> u8 {
        if i < self.input {
            0
        } else if i < self.input + self.recurrent {
            1
        } else {
            2
        }
    }

    /// Sublayers of `kind` in [from, to).
    ///
    /// Upstream: `config.zig:74  pub fn count`.
    #[must_use]
    pub fn count(&self, kind: Kind, from: usize, to: usize) -> usize {
        self.kinds[from..to].iter().filter(|&&k| k == kind).count()
    }

    /// The same model run with `loops` passes over the recurrent block (a load
    /// option, 1 to 4).
    ///
    /// Upstream: `config.zig:81  pub fn withLoops`.
    ///
    /// # Errors
    /// [`Error::BadLoops`] for zero or more than four.
    pub fn with_loops(&self, loops: usize) -> Result<Config, Error> {
        if loops == 0 || loops > MAX_LOOPS {
            return Err(Error::BadLoops);
        }
        let mut c = self.clone();
        c.loops = loops;
        Ok(c)
    }

    /// The nGPT factors in fp32: float64 quotients rounded once, as torch casts
    /// a Python float for an fp32 multiply.
    ///
    /// Upstream: `config.zig:90  pub fn factors`.
    #[must_use]
    pub fn factors(&self) -> Factors {
        let d = self.head_dim as f64;
        let h = self.hidden as f64;
        Factors {
            alpha: (self.alpha_init / self.std) as f32,
            sqk: (d.sqrt() / self.std) as f32,
            gate: (self.gate_init.sqrt() / self.std) as f32,
            suv: (h.sqrt()) as f32,
            logit: 1.0 / (self.std as f32),
            attn: (1.0 / d.sqrt()) as f32,
        }
    }

    /// End tokens from generation_config.json's text, after config.json's own:
    /// replies end on either.
    ///
    /// Upstream: `config.zig:105  pub fn addEos`.
    ///
    /// # Errors
    /// [`Error::BadEos`] or [`Error::TooManyEos`].
    pub fn add_eos(&mut self, generation: &str) -> Result<(), Error> {
        let parsed: Value = serde_json::from_str(generation).map_err(|_| Error::BadEos)?;
        if !parsed.is_object() {
            return Err(Error::BadEos);
        }
        let ids = eos::merge(&self.eos[..self.eos_count], &parsed, self.vocab)
            .map_err(|_| Error::BadEos)?;
        set_eos(self, ids)
    }
}

/// The fp32 factors the scale vectors are multiplied by (Config.factors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Factors {
    pub alpha: f32,
    pub sqk: f32,
    pub gate: f32,
    pub suv: f32,
    pub logit: f32,
    pub attn: f32,
}

fn int(obj: &Map<String, Value>, key: &str, why: &mut Why) -> Result<usize, Error> {
    let v = obj.get(key).ok_or_else(|| {
        why.set(format!("config.json has no {key}"));
        Error::BadConfig
    })?;
    match v.as_i64() {
        Some(i) if i > 0 => Ok(i as usize),
        _ => {
            why.set(format!(
                "config.json's {key} is not a positive integer"
            ));
            Err(Error::BadConfig)
        }
    }
}

fn number(obj: &Map<String, Value>, key: &str, why: &mut Why) -> Result<f64, Error> {
    let v = obj.get(key).ok_or_else(|| {
        why.set(format!("config.json has no {key}"));
        Error::BadConfig
    })?;
    let f: f64 = match v {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    };
    if !f.is_finite() || f <= 0.0 {
        why.set(format!(
            "config.json's {key} is not a positive number"
        ));
        return Err(Error::BadConfig);
    }
    Ok(f)
}

fn flag(obj: &Map<String, Value>, key: &str) -> bool {
    match obj.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => false,
    }
}

fn set_eos(c: &mut Config, ids: Vec<u32>) -> Result<(), Error> {
    if ids.len() > MAX_EOS {
        return Err(Error::TooManyEos);
    }
    c.eos[..ids.len()].copy_from_slice(&ids);
    c.eos_count = ids.len();
    Ok(())
}

/// rope_parameters[kind]: a default (unscaled) rotation of every dimension;
/// its theta.
fn rope(o: &Map<String, Value>, kind: &str, why: &mut Why) -> Result<f64, Error> {
    let all = o.get("rope_parameters").ok_or_else(|| {
        why.set("config.json has no rope_parameters");
        Error::BadConfig
    })?;
    let all = all.as_object().ok_or(Error::BadConfig)?;
    let p = all.get(kind).ok_or_else(|| {
        why.set(format!("rope_parameters has no {kind}"));
        Error::BadConfig
    })?;
    let p = p.as_object().ok_or(Error::BadConfig)?;
    if let Some(t) = p.get("rope_type") {
        if t.as_str() != Some("default") {
            why.set(format!(
                "{kind}'s rope_type is not default; Dory on CUDA rotates without scaling"
            ));
            return Err(Error::UnsupportedRope);
        }
    }
    if let Some(f) = p.get("partial_rotary_factor") {
        let v: f64 = match f {
            Value::Number(n) => n.as_f64().unwrap_or(0.0),
            _ => 0.0,
        };
        if v != 1.0 {
            why.set(format!(
                "{kind} rotates part of a head; Dory rotates all of it"
            ));
            return Err(Error::UnsupportedRope);
        }
    }
    number(p, "rope_theta", why)
}

/// The quantization config.json declares: none (bf16), ModelOpt's
/// W4A16_NVFP4, or compressed-tensors' mxfp8.
fn quant_of(o: &Map<String, Value>, why: &mut Why) -> Result<Quant, Error> {
    let Some(q) = o.get("quantization_config") else {
        return Ok(Quant::Bf16);
    };
    let q = q.as_object().ok_or(Error::BadConfig)?;
    let method = q.get("quant_method").and_then(Value::as_str);
    let algo = q.get("quant_algo").and_then(Value::as_str);
    let modelopt = method == Some("modelopt");
    let w4a16 = algo == Some("W4A16_NVFP4");
    if modelopt && w4a16 {
        return nvfp4_groups(q, why);
    }
    let mxfp8 = method == Some("compressed-tensors");
    if mxfp8 {
        return mxfp8_groups(q, why);
    }
    why.set(
        "Dory on CUDA reads ModelOpt's W4A16_NVFP4, compressed-tensors' mxfp8-quantized or plain bf16; this one is quantized otherwise",
    );
    Err(Error::UnsupportedQuantization)
}

/// ModelOpt's groups: 16 weights a scale.
fn nvfp4_groups(q: &Map<String, Value>, why: &mut Why) -> Result<Quant, Error> {
    if let Some(groups) = q.get("config_groups").and_then(Value::as_object) {
        for (key, g) in groups {
            let w = g.as_object().and_then(|g| g.get("weights"));
            let gs = w
                .and_then(Value::as_object)
                .and_then(|w| w.get("group_size"));
            let ok = gs.and_then(Value::as_i64) == Some(16);
            if !ok {
                why.set(format!(
                    "NVFP4 group {key} is not 16 weights a scale"
                ));
                return Err(Error::UnsupportedQuantization);
            }
        }
    }
    Ok(Quant::Nvfp4)
}

/// compressed-tensors' groups: mxfp8-quantized at 8 bits, float, 32 weights a
/// scale.
fn mxfp8_groups(q: &Map<String, Value>, why: &mut Why) -> Result<Quant, Error> {
    let groups = q.get("config_groups").ok_or_else(|| {
        why.set("mxfp8's config.json has no config_groups");
        Error::BadConfig
    })?;
    let groups = groups.as_object().ok_or(Error::BadConfig)?;
    for (key, g) in groups {
        let Some(g) = g.as_object() else { continue };
        let w = g.get("weights").and_then(Value::as_object);
        let ok = w.is_some_and(|w| {
            int_field(w, "num_bits", 8)
                && int_field(w, "group_size", 32)
                && string_field(w, "type", "float")
                && string_field(g, "format", "mxfp8-quantized")
        });
        if !ok {
            why.set(format!(
                "mxfp8 group {key} is not mxfp8-quantized at 8-bit float, group 32"
            ));
            return Err(Error::UnsupportedQuantization);
        }
    }
    Ok(Quant::Mxfp8)
}

/// The object's `key` as the integer `want`.
fn int_field(o: &Map<String, Value>, key: &str, want: i64) -> bool {
    o.get(key).and_then(Value::as_i64) == Some(want)
}

/// The object's `key` as the string `want`.
fn string_field(o: &Map<String, Value>, key: &str, want: &str) -> bool {
    o.get(key).and_then(Value::as_str) == Some(want)
}

/// config.json's text; a refusal's reason goes to `why`.
///
/// Upstream: `config.zig:296  pub fn parse`.
///
/// # Errors
/// The upstream config refusals.
pub fn parse(text: &str, why: &mut Why) -> Result<Config, Error> {
    let parsed: Value = serde_json::from_str(text).map_err(|_| Error::BadConfig)?;
    let o = parsed.as_object().ok_or(Error::BadConfig)?;
    let mt = o.get("model_type").ok_or(Error::BadConfig)?;
    if mt.as_str() != Some("dory") {
        why.set(format!("model_type {mt} is not dory"));
        return Err(Error::NotDory);
    }
    if flag(o, "tie_word_embeddings") || flag(o, "mlp_bias") || flag(o, "attention_bias") {
        why.set("Dory has an untied head and no biases; this config ties or adds them");
        return Err(Error::UnsupportedLayer);
    }
    if let Some(a) = o.get("hidden_act") {
        if a.as_str() != Some("silu") {
            why.set("hidden_act is not silu");
            return Err(Error::UnsupportedLayer);
        }
    }
    // per_loop (vLLM's default): a cache per recurrent attention sublayer and loop; last_loop depends on chunking
    if let Some(m) = o.get("recurrent_kv_cache_mode") {
        if m.as_str() != Some("per_loop") {
            why.set(format!(
                "recurrent_kv_cache_mode {m}: only per_loop gives the same tokens however a prompt is cut"
            ));
            return Err(Error::UnsupportedKvMode);
        }
    }
    let hidden = int(o, "hidden_size", why)?;
    let intermediate = int(o, "intermediate_size", why)?;
    let vocab = int(o, "vocab_size", why)?;
    let heads = int(o, "num_attention_heads", why)?;
    let kv_heads = int(o, "num_key_value_heads", why)?;
    let head_dim = int(o, "head_dim", why)?;
    let sublayers = int(o, "num_hidden_layers", why)?;
    let input = int(o, "n_input_layers", why)?;
    let recurrent = int(o, "n_recurrent_layers", why)?;
    let output = int(o, "n_output_layers", why)?;
    let loops = int(o, "n_recurrent_loops", why)?;
    let window = int(o, "sliding_window", why)?;
    let theta_sliding = rope(o, "sliding_attention", why)?;
    let theta_full = rope(o, "full_attention", why)?;
    let std = number(o, "initializer_range", why)?;
    let alpha_init = number(o, "ngpt_alpha_init", why)?;
    let positions = int(o, "max_position_embeddings", why)?;
    let quant = quant_of(o, why)?;
    let gate_init = match o.get("attention_output_gate_logit_scale_init") {
        None => (hidden as f64).sqrt(),
        Some(Value::Null) => (hidden as f64).sqrt(),
        Some(_) => number(o, "attention_output_gate_logit_scale_init", why)?,
    };
    let mut c = Config {
        hidden,
        intermediate,
        vocab,
        heads,
        kv_heads,
        head_dim,
        sublayers,
        input,
        recurrent,
        output,
        loops,
        kinds: [Kind::Mlp; MAX_SUBLAYERS],
        window,
        theta_sliding,
        theta_full,
        std,
        alpha_init,
        gate_init,
        positions,
        quant,
        eos: [0; MAX_EOS],
        eos_count: 0,
    };
    if c.sublayers > MAX_SUBLAYERS || c.input + c.recurrent + c.output != c.sublayers {
        why.set(format!(
            "{} sublayers against {}, {} recurrent and {} output (at most {})",
            c.sublayers, c.input, c.recurrent, c.output, MAX_SUBLAYERS
        ));
        return Err(Error::BadConfig);
    }
    if c.loops > MAX_LOOPS {
        why.set(format!(
            "{} recurrent loops; Dory runs 1 to {}",
            c.loops, MAX_LOOPS
        ));
        return Err(Error::BadLoops);
    }
    let types = o.get("layer_types").ok_or_else(|| {
        why.set("config.json has no layer_types");
        Error::BadConfig
    })?;
    let types = types.as_array().ok_or(Error::BadConfig)?;
    if types.len() != c.sublayers {
        why.set(format!(
            "layer_types does not name each of the {} sublayers",
            c.sublayers
        ));
        return Err(Error::BadConfig);
    }
    for (i, t) in types.iter().enumerate() {
        let Some(t) = t.as_str() else {
            return Err(Error::BadConfig);
        };
        c.kinds[i] = match t {
            "sliding_attention" => Kind::Sliding,
            "full_attention" => Kind::Full,
            "mlp" => Kind::Mlp,
            _ => {
                why.set(format!(
                    "sublayer {i} is {t}; Dory has sliding_attention, full_attention and mlp sublayers"
                ));
                return Err(Error::UnsupportedLayer);
            }
        };
    }
    let ids = eos::resolve(&parsed, &Value::Null, c.vocab).map_err(|_| Error::BadEos)?;
    set_eos(&mut c, ids)?;
    Ok(c)
}

/// What the shared kernels take: head dim 256 in whole GQA groups, rows to 8192
/// wide in 64s, a window of 2 or more.
///
/// Upstream: `config.zig:415  pub fn checkShapes`.
///
/// # Errors
/// [`Error::UnsupportedShapes`] for a shape outside the kernels.
pub fn check_shapes(c: &Config, why: &mut Why) -> Result<(), Error> {
    if c.head_dim != 256
        || c.kv_heads == 0
        || c.heads % c.kv_heads != 0
        || c.heads / c.kv_heads > 16
    {
        why.set(format!(
            "head dim {}, {} query heads over {} key heads: this engine takes head dim 256 and up to 16 query heads a key head",
            c.head_dim, c.heads, c.kv_heads
        ));
        return Err(Error::UnsupportedShapes);
    }
    for w in [c.hidden, c.intermediate, c.q_dim()] {
        if w % 64 != 0 || w > MAX_WIDTH {
            why.set(format!(
                "hidden {}, intermediate {}, attention {}: the rows kernels take multiples of 64 up to {}",
                c.hidden,
                c.intermediate,
                c.q_dim(),
                MAX_WIDTH
            ));
            return Err(Error::UnsupportedShapes);
        }
    }
    if c.window < 2 {
        why.set(format!(
            "sliding window {}: the window kernels take 2 or more keys",
            c.window
        ));
        return Err(Error::UnsupportedShapes);
    }
    if c.count(Kind::Mlp, 0, c.sublayers) == c.sublayers {
        why.set("no attention sublayer");
        return Err(Error::UnsupportedShapes);
    }
    Ok(())
}

/// The NVFP4 checkpoint's config.json at the pinned revision (41f02335), its
/// layer_types written as the pattern.
pub const PINNED: &str = r#"{"architectures": ["DoryForCausalLM"], "model_type": "dory", "vocab_size": 131072, "hidden_size": 2560,
 "num_hidden_layers": 72, "intermediate_size": 7168, "num_attention_heads": 16, "num_key_value_heads": 4,
 "max_position_embeddings": 262144, "tie_word_embeddings": false, "ngpt_alpha_init": 0.05,
 "attention_output_gate_logit_scale_init": null, "mlp_bias": false, "attention_bias": false,
 "n_input_layers": 16, "n_recurrent_layers": 40, "n_output_layers": 16, "n_recurrent_loops": 2,
 "quantization_config": {"config_groups": {"group_0": {"weights": {"dynamic": false, "num_bits": 4,
  "type": "float", "group_size": 16}, "targets": ["Linear"]}}, "ignore": ["backbone.embeddings", "lm_head"],
  "quant_algo": "W4A16_NVFP4", "producer": {"name": "modelopt", "version": "0.0.0"}, "quant_method": "modelopt"},
 "head_dim": 256, "hidden_act": "silu", "initializer_range": 0.0177, "dtype": "bfloat16", "sliding_window": 1024,
 "layer_types": [S, M, S, M, S, M, F, M, S, M, S, M, S, M, F, M, S, M, S, M, S, M, F, M, S, M, S, M, S, M, F, M,
  S, M, S, M, S, M, F, M, S, M, S, M, S, M, F, M, S, M, S, M, S, M, F, M, S, M, S, M, S, M, F, M,
  S, M, S, M, S, M, F, M],
 "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 1.0},
  "full_attention": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 1.0}}}
"#;

/// The pinned generation_config.json: replies end on </s> or <|im_end|>.
pub const PINNED_GENERATION: &str = r#"{"_from_model_config": true, "bos_token_id": 1, "do_sample": true, "eos_token_id": [2, 11], "pad_token_id": 11,
 "top_p": 0.95, "temperature": 1.0, "transformers_version": "4.57.6"}
"#;

/// `PINNED` with its pattern letters spelled out, as config.json has them.
#[must_use]
pub fn pinned_text() -> String {
    let s = PINNED.replace("S,", "\"sliding_attention\",");
    let f = s.replace("F,", "\"full_attention\",");
    let m = f.replace("M,", "\"mlp\",");
    m.replace("M]", "\"mlp\"]")
}

#[cfg(test)]
fn refused(text: &str, err: Error, word: &str) {
    let mut why = Why::default();
    assert_eq!(parse(text, &mut why).unwrap_err(), err);
    assert!(
        why.text().contains(word),
        "refusal {:?} does not name {word:?}",
        why.text()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn replaced(from: &str, to: &str) -> String {
        let t = pinned_text();
        assert!(t.contains(from), "missing {from:?}");
        t.replace(from, to)
    }

    /// Mirrors config.zig:428.
    #[test]
    fn parse_the_pinned_config_blocks_sublayer_kinds_rope_ngpt_factors_and_end_tokens() {
        let text = pinned_text();
        let mut why = Why::default();
        let mut c = parse(&text, &mut why).unwrap();
        check_shapes(&c, &mut why).unwrap();
        assert_eq!(72, c.sublayers);
        assert_eq!(2, c.loops);
        assert_eq!(Quant::Nvfp4, c.quant);
        assert_eq!(Kind::Sliding, c.kinds[0]);
        assert_eq!(Kind::Mlp, c.kinds[1]);
        for i in [6usize, 14, 22, 30, 38, 46, 54, 62, 70] {
            assert_eq!(Kind::Full, c.kinds[i]);
        }
        assert_eq!(2, c.count(Kind::Full, 0, 16));
        assert_eq!(5, c.count(Kind::Full, 16, 56));
        assert_eq!(15, c.count(Kind::Sliding, 16, 56));
        assert_eq!(36, c.count(Kind::Mlp, 0, 72));
        assert_eq!(1e4, c.theta_sliding);
        assert_eq!(1e7, c.theta_full);
        assert_eq!((2560.0f64).sqrt(), c.gate_init);
        let f = c.factors();
        assert_eq!((0.05 / 0.0177) as f32, f.alpha);
        assert!((f.sqk - 903.9548).abs() / 903.9548 <= 1e-6);
        assert!((f.gate - 401.9).abs() / 401.9 <= 1e-4);
        assert!((f.suv - 50.596443).abs() / 50.596443 <= 1e-7);
        assert_eq!(1.0f32 / 16.0, f.attn);
        assert_eq!(0, c.eos_count); // config.json declares none
        c.add_eos(PINNED_GENERATION).unwrap();
        assert_eq!(&[2, 11], &c.eos[..c.eos_count]);
        assert!(c.is_eos(11) && !c.is_eos(1));
        assert_eq!(4, c.with_loops(4).unwrap().loops);
        assert_eq!(c.with_loops(0).unwrap_err(), Error::BadLoops);
        assert_eq!(c.with_loops(5).unwrap_err(), Error::BadLoops);
    }

    /// Mirrors config.zig:462.
    #[test]
    fn refusals_not_dory_last_loop_kv_other_quantization_scaled_rope_ties_other_sublayers_counts() {
        let not = replaced("\"model_type\": \"dory\"", "\"model_type\": \"llama\"");
        refused(&not, Error::NotDory, "dory");
        let last = replaced(
            "\"n_recurrent_loops\": 2,",
            "\"n_recurrent_loops\": 2, \"recurrent_kv_cache_mode\": \"last_loop\",",
        );
        refused(&last, Error::UnsupportedKvMode, "per_loop");
        let mx = replaced(
            "\"quant_algo\": \"W4A16_NVFP4\"",
            "\"quant_algo\": \"MXFP8\"",
        );
        refused(&mx, Error::UnsupportedQuantization, "W4A16_NVFP4");
        let group = replaced("\"group_size\": 16", "\"group_size\": 32");
        refused(&group, Error::UnsupportedQuantization, "16");
        let yarn = replaced(
            "{\"rope_type\": \"default\", \"rope_theta\": 10000000",
            "{\"rope_type\": \"yarn\", \"rope_theta\": 10000000",
        );
        refused(&yarn, Error::UnsupportedRope, "full_attention");
        let partial = replaced(
            "\"rope_theta\": 10000, \"partial_rotary_factor\": 1.0",
            "\"rope_theta\": 10000, \"partial_rotary_factor\": 0.5",
        );
        refused(&partial, Error::UnsupportedRope, "part");
        let tied = replaced(
            "\"tie_word_embeddings\": false",
            "\"tie_word_embeddings\": true",
        );
        refused(&tied, Error::UnsupportedLayer, "untied");
        let moe = replaced("\"mlp\"]", "\"moe\"]");
        refused(&moe, Error::UnsupportedLayer, "moe");
        let counts = replaced("\"n_output_layers\": 16", "\"n_output_layers\": 15");
        refused(&counts, Error::BadConfig, "15 output");
        let loops = replaced("\"n_recurrent_loops\": 2", "\"n_recurrent_loops\": 5");
        refused(&loops, Error::BadLoops, "5 recurrent loops");
    }

    /// Mirrors config.zig:495.
    #[test]
    fn bf16_checkpoints_parse_without_a_quantization_config_shapes_outside_the_kernels_are_refused() {
        let t = pinned_text();
        let at = t.find("\"quantization_config\"").unwrap();
        let end = t.find("\"head_dim\"").unwrap();
        let plain = format!("{}{}", &t[..at], &t[end..]);
        let mut why = Why::default();
        let c = parse(&plain, &mut why).unwrap();
        assert_eq!(Quant::Bf16, c.quant);
        let mut narrow = c.clone();
        narrow.head_dim = 128;
        assert_eq!(check_shapes(&narrow, &mut why), Err(Error::UnsupportedShapes));
        let mut wide = c.clone();
        wide.intermediate = 9216;
        assert_eq!(check_shapes(&wide, &mut why), Err(Error::UnsupportedShapes));
        let mut odd = c;
        odd.kv_heads = 3;
        assert_eq!(check_shapes(&odd, &mut why), Err(Error::UnsupportedShapes));
    }

    /// The published MXFP8 quantization_config (targets shortened to "Linear"),
    /// spliced in place of NVFP4's.
    const MXFP8_CONFIG: &str = r#"{"config_groups": {"dory_matmul_weights": {"format": "mxfp8-quantized",
  "input_activations": null,
  "output_activations": null,
  "targets": ["Linear"],
  "weights": {"actorder": null, "block_structure": null, "dynamic": false, "group_size": 32, "num_bits": 8,
   "observer": "mse", "scale_dtype": "torch.uint8", "strategy": "group", "symmetric": true, "type": "float",
   "zp_dtype": null}}},
 "format": "mxfp8-quantized", "global_compression_ratio": null,
 "ignore": ["backbone.embeddings", "lm_head"],
 "kv_cache_scheme": null,
 "quant_method": "compressed-tensors",
 "quantization_status": "compressed"}
"#;

    fn mxfp8_text() -> String {
        let t = pinned_text();
        let at = t.find("\"quantization_config\"").unwrap();
        let end = t.find("\"head_dim\"").unwrap();
        format!("{}\"quantization_config\": {MXFP8_CONFIG}, {}", &t[..at], &t[end..])
    }

    /// Mirrors config.zig:540.
    #[test]
    fn the_mxfp8_quantization_config_parses_to_mxfp8_group_16_4_bit_and_other_compressed_tensors_refuse()
    {
        let mut why = Why::default();
        let mx = mxfp8_text();
        let c = parse(&mx, &mut why).unwrap();
        assert_eq!(Quant::Mxfp8, c.quant);
        let gs16 = mx.replace("\"group_size\": 32", "\"group_size\": 16");
        refused(&gs16, Error::UnsupportedQuantization, "mxfp8");
        let bits4 = mx.replace("\"num_bits\": 8", "\"num_bits\": 4");
        refused(&bits4, Error::UnsupportedQuantization, "mxfp8");
        let int4 = mx.replace("mxfp8-quantized", "int4-quantized");
        refused(&int4, Error::UnsupportedQuantization, "mxfp8");
    }
}
