//! Nemotron-H dimensions from config.json, one Config for every backend,
//! checked against the shapes our kernels serve.
//!
//! Port of `zig/src/families/nemotron/config.zig` (573 lines), its
//! `config_test.zig` (212 lines) and `config_bolt_test.zig` (the Bolt cases
//! live in `config_bolt.rs`'s tests as before).

pub use crate::config_types::{Why, Width};

/// How the checkpoint stores its matrices: MLX affine 4-bit, or NVIDIA
/// ModelOpt (FP8, NVFP4 or bf16, read per tensor).
///
/// Upstream: `config.zig:22  pub const Format`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    #[default]
    Mlx,
    Modelopt,
}

/// `--precision`: a ModelOpt checkpoint's own math, or bf16 rows throughout.
///
/// Upstream: `config.zig:25  pub const Precision`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    Checkpoint,
    Full,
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
/// The most experts a latent layer picks (upstream config.zig:10).
pub const LATENT_MAX_PICKS: usize = 32;

/// One MoE layer's own experts and width (upstream config.zig:42 Moe).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moe {
    pub experts: usize,
    pub width: usize,
}

/// The MTP head's acceptance at depth 1, 2, ... given the ones before it,
/// until a stream has its own (upstream config.zig:7  draft_prior).
pub const DRAFT_PRIOR: [f64; 8] = [0.8, 0.72, 0.68, 0.62, 0.58, 0.55, 0.5, 0.5];

/// A quantized matrix by its module name, at its width.
///
/// Upstream: `config.zig:30  pub const Named` (the port owns the name rather
/// than borrowing a caller's buffer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Named {
    pub name: String,
    pub width: Width,
}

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

/// A layer kind's quantized matrices after `backbone.layers.N.mixer.`, in
/// `Config.widths`' order (upstream config.zig:33  members).
#[must_use]
pub fn members(kind: Kind) -> &'static [&'static str] {
    match kind {
        Kind::Mamba => &["in_proj", "out_proj"],
        Kind::Attention => &["q_proj", "k_proj", "v_proj", "o_proj"],
        Kind::Moe => &[
            "switch_mlp.fc1",
            "switch_mlp.fc2",
            "shared_experts.up_proj",
            "shared_experts.down_proj",
        ],
    }
}

/// The text model's shape (upstream config.zig:44  Config).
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
    /// the widest MoE layer's routed experts (upstream config.zig:58)
    pub experts: usize,
    pub top_k: usize,
    /// the widest MoE layer's routed expert width
    pub expert_width: usize,
    /// Puzzle blocks and GGML tables use Bolt's own latent expert path
    pub bolt: bool,
    /// each MoE layer's own experts and width (block_configs); zero: the uniform ones
    pub moe: [Moe; MAX_LAYERS],
    /// the shared expert's own neurons, learned ones (pocket) left out
    pub shared_width: usize,
    /// tensorfold_learned_neurons: learned neurons after the shared expert's own
    pub pocket: usize,
    pub routed_scaling: f32,
    pub norm_topk: bool,
    pub eps: f32,
    /// the Mamba dt clamp, (0, inf) when the config sets none
    pub dt_min: f32,
    pub dt_max: f32,
    pub group_size: usize,
    pub bits: usize,
    pub format: Format,
    pub eos: [u32; 4],
    pub eos_count: usize,
    /// moe_latent_size: routed experts read and write this width between two bf16 projections
    pub latent: usize,
    /// nemotron_h_omni: the text model's tensors sit under "language_model."
    pub omni: bool,
    /// nemo_speechlm: bf16 throughout, NeMo's names under "llm."
    pub salm: bool,
    /// latent MoE: expert widths cut in this many shares, summed on every TP world
    pub shares: usize,
    /// a split checkpoint (tensorfold_tp): the one share its expert tensors hold
    pub held: Option<usize>,
    /// this process's tensor-parallel rank of `world`: set at load, never by config.json
    pub rank: usize,
    pub world: usize,
    /// --precision checkpoint: e4m3 rows into the FP8 layers, NVFP4 rows into the experts
    pub ck: bool,
    /// TF_NEMOTRON_WIDE_ROUNDS where cuda_wide.allowed
    pub wide_rounds: bool,
    /// each layer's matrices (members(kind) order) at their widths
    pub widths: [[Width; 4]; MAX_LAYERS],
    pub embed_width: Width,
    /// the token table is stored bf16 (config.json's `false` for it), read by HIP only
    pub embed_bf16: bool,
    pub head_width: Width,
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
            bolt: false,
            moe: [Moe::default(); MAX_LAYERS],
            shared_width: 0,
            pocket: 0,
            routed_scaling: 0.0,
            norm_topk: false,
            eps: 0.0,
            dt_min: 0.0,
            dt_max: 0.0,
            group_size: 0,
            bits: 0,
            format: Format::Mlx,
            eos: [0; 4],
            eos_count: 0,
            latent: 0,
            omni: false,
            salm: false,
            shares: 1,
            held: None,
            rank: 0,
            world: 1,
            ck: false,
            wide_rounds: false,
            widths: [[Width::default(); 4]; MAX_LAYERS],
            embed_width: Width::default(),
            embed_bf16: false,
            head_width: Width::default(),
        }
    }

    /// MoE layer `i`'s routed experts and width (upstream config.zig:89  layerMoe).
    #[must_use]
    pub fn layer_moe(&self, i: usize) -> Moe {
        let m = self.moe[i];
        if m.experts == 0 {
            Moe {
                experts: self.experts,
                width: self.expert_width,
            }
        } else {
            m
        }
    }

    /// The width routed experts read and write: the latent one, else hidden.
    ///
    /// Upstream: `config.zig:95  expertDims`.
    #[must_use]
    pub fn expert_dims(&self) -> usize {
        if self.latent > 0 { self.latent } else { self.hidden }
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
    /// two halves (a latent MoE runs it apart).
    pub fn slots(&self) -> usize {
        if self.latent > 0 { self.top_k } else { self.top_k + 2 }
    }

    /// Where the text model's tensor names start.
    #[must_use]
    pub fn prefix(&self) -> &'static str {
        if self.omni { "language_model." } else { "" }
    }

    /// The stem of layer i's names after prefix(): HF's "backbone.layers.",
    /// NeMo's "model.layers." (salm).
    #[must_use]
    pub fn layer_stem(&self) -> &'static str {
        if self.salm { "model.layers." } else { "backbone.layers." }
    }

    /// The token table's name after prefix().
    #[must_use]
    pub fn embed_name(&self) -> &'static str {
        if self.salm {
            "model.embed_tokens.weight"
        } else {
            "backbone.embeddings.weight"
        }
    }

    /// The final norm's name after prefix().
    #[must_use]
    pub fn norm_name(&self) -> &'static str {
        if self.salm {
            "model.norm.weight"
        } else {
            "backbone.norm_f.weight"
        }
    }

    /// A Mamba layer's fp32 parameter prefix after prefix().
    #[must_use]
    pub fn ssm_params(&self) -> &'static str {
        if self.salm { "_fp32_params." } else { "" }
    }

    /// The expert width shares this rank holds before the ranks meet.
    #[must_use]
    pub fn own_shares(&self) -> usize {
        self.shares / self.world
    }

    pub fn count(&self, kind: Kind) -> usize {
        self.kinds[..self.layers]
            .iter()
            .filter(|&&k| k == kind)
            .count()
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos[..self.eos_count].contains(&token)
    }

    /// Layer i's matrix `leaf` (one of members(kind)) at its width.
    ///
    /// Upstream: `config.zig:155  widthOf`.
    #[must_use]
    pub fn width_of(&self, i: usize, leaf: &str) -> Width {
        for (j, m) in members(self.kinds[i]).iter().copied().enumerate() {
            if m == leaf {
                return self.widths[i][j];
            }
        }
        panic!("layer {i} has no matrix {leaf}");
    }

    /// The first matrix at another width than 4-bit in groups of 64, else null.
    ///
    /// Upstream: `config.zig:162  other`.
    #[must_use]
    pub fn other(&self) -> Option<Named> {
        if !self.embed_width.four() {
            return Some(Named {
                name: "backbone.embeddings".to_string(),
                width: self.embed_width,
            });
        }
        for i in 0..self.layers {
            for (j, m) in members(self.kinds[i]).iter().copied().enumerate() {
                if !self.widths[i][j].four() {
                    return Some(Named {
                        name: format!("backbone.layers.{i}.mixer.{m}"),
                        width: self.widths[i][j],
                    });
                }
            }
        }
        if !self.head_width.four() {
            return Some(Named {
                name: "lm_head".to_string(),
                width: self.head_width,
            });
        }
        None
    }

    /// Refuse a checkpoint with any width but 4/64 for `engine`, which reads
    /// only those (upstream config.zig:177  fourOnly).
    ///
    /// # Errors
    /// [`Error::UnsupportedQuantization`] on the first non-4/64 matrix.
    pub fn four_only(&self, engine: &str) -> Result<(), Error> {
        let Some(m) = self.other() else { return Ok(()) };
        eprintln!(
            "{} is {}-bit in groups of {}: {engine} reads Nemotron MLX checkpoints at 4-bit in groups of 64 only; mixed and 6- or 8-bit (oQ) checkpoints serve on Macs",
            m.name, m.width.bits, m.width.group
        );
        Err(Error::UnsupportedQuantization)
    }

    /// 0 when every matrix is 4/64, else a nonzero tag of every width: timed
    /// costs keep each mix of widths apart (upstream config.zig:187
    /// widthsTag). Port-adapted: FNV-1a in place of Wyhash.
    #[must_use]
    pub fn widths_tag(&self) -> u64 {
        if self.other().is_none() {
            return 0;
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |byte: u8| {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        let mut width = |w: Width| {
            eat(w.bits);
            eat(w.group as u8);
            eat((w.group >> 8) as u8);
        };
        width(self.embed_width);
        for layer in self.widths.iter().take(self.layers) {
            for w in layer {
                width(*w);
            }
        }
        width(self.head_width);
        h | 1
    }

    /// `dir`/config.json.
    ///
    /// # Errors
    /// [`Error`] when the file is unreadable or the config refused.
    pub fn read(dir: &std::path::Path) -> Result<Config, Error> {
        Config::read_with(dir, Allow::default())
    }

    /// `dir`/config.json, also reading what `allow` names.
    ///
    /// # Errors
    /// [`Error`] when the file is unreadable or the config refused.
    pub fn read_with(dir: &std::path::Path, allow: Allow) -> Result<Config, Error> {
        let text = std::fs::read(dir.join("config.json")).map_err(|_| Error::BadConfig)?;
        let mut why = Why::default();
        parse_with(&text, &mut why, allow).inspect_err(|_| {
            if !why.text().is_empty() {
                eprintln!("{}: {}", dir.join("config.json").display(), why.text());
            }
        })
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
        serde_json::Value::Object(o) => inf(o).ok_or(Error::BadConfig),
        _ => Err(Error::BadConfig),
    }
}

/// An infinite limit, as `{"__float__": "Infinity"}` (upstream config.zig:221 inf).
fn inf(o: &serde_json::Map<String, serde_json::Value>) -> Option<f64> {
    let s = o.get("__float__")?.as_str()?;
    match s {
        "Infinity" => Some(f64::INFINITY),
        "-Infinity" => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

#[allow(dead_code)] // upstream's float helper (the port's parse inlines it)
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
/// "quantization_config" that mirrors it (upstream config.zig:241).
fn quant_block(
    o: &serde_json::Map<String, serde_json::Value>,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    for key in ["quantization", "quantization_config"] {
        if let Some(v) = o.get(key) {
            if let Some(m) = v.as_object() {
                if !m.is_empty() {
                    return Some(m);
                }
            }
        }
    }
    None
}

/// ModelOpt's quant_method: "modelopt", or "modelopt_mixed".
fn modelopt(m: &str) -> bool {
    m.eq_ignore_ascii_case("modelopt") || m.eq_ignore_ascii_case("modelopt_mixed")
}

/// A quantization block's own fields; every other key names a module.
fn block_field(key: &str) -> bool {
    ["bits", "group_size", "mode", "quant_method"].contains(&key)
}

/// MLX's affine mode, the one an entry has when it names none.
fn affine(o: &serde_json::Map<String, serde_json::Value>) -> bool {
    let Some(m) = o.get("mode") else { return true };
    match m {
        serde_json::Value::Null => true,
        serde_json::Value::String(s) => s.is_empty() || s.eq_ignore_ascii_case("affine"),
        _ => false,
    }
}

/// A positive integer field, `default` when absent or null, 0 when unreadable.
fn width(o: &serde_json::Map<String, serde_json::Value>, key: &str, default: usize) -> usize {
    let Some(v) = o.get(key) else { return default };
    match v {
        serde_json::Value::Null => default,
        serde_json::Value::Number(n) => n.as_u64().filter(|i| *i > 0).unwrap_or(0) as usize,
        _ => 0,
    }
}

/// What the native Nemotron kernels read, for the refusals that name a width.
const KERNEL_WIDTHS: &str =
    "the native Nemotron kernels read MLX affine matrices at 2- to 8-bit (not 7) in groups of 32, 64 or 128";

/// The width when the core's affine kernels unpack it, else null.
fn readable(bits: usize, group: usize) -> Option<Width> {
    let w = Width {
        bits: u8::try_from(bits).ok()?,
        group: u16::try_from(group).ok()?,
    };
    w.readable().then_some(w)
}

/// What a backend's loader reads beyond MLX affine matrices (`bf16_embed`:
/// unquantized token table, upstream config.zig:344 Allow).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Allow {
    pub bf16_embed: bool,
}

/// Whether `path` names the token embedding (with or without
/// "language_model.", upstream config.zig:348 isEmbed).
fn is_embed(path: &str) -> bool {
    let bare = path.strip_prefix("language_model.").unwrap_or(path);
    bare == "backbone.embeddings"
}

fn unquantized(path: &str, why: &mut Why) -> Error {
    why.set(format!(
        "config.json leaves {path} unquantized; the native Nemotron kernels read it only as an MLX affine matrix"
    ));
    Error::UnsupportedQuantization
}

/// The width slot of the matrix `path` names (with or without
/// "language_model."), or null for any other module (upstream config.zig:362
/// target).
fn target<'a>(c: &'a mut Config, path: &str) -> Option<&'a mut Width> {
    let p = path.strip_prefix("language_model.").unwrap_or(path);
    if p == "backbone.embeddings" {
        return Some(&mut c.embed_width);
    }
    if p == "lm_head" {
        return Some(&mut c.head_width);
    }
    let rest = p.strip_prefix("backbone.layers.")?;
    let dot = rest.find('.')?;
    let i: usize = rest[..dot].parse().ok()?;
    if i >= c.layers || !rest[dot..].starts_with(".mixer.") {
        return None;
    }
    let leaf = &rest[dot + ".mixer.".len()..];
    let kind = c.kinds[i];
    for (j, m) in members(kind).iter().copied().enumerate() {
        if m == leaf {
            return Some(&mut c.widths[i][j]);
        }
    }
    None
}

/// An output projection Sliding Weights wrote in bf16: the loader reads it
/// as codes plus a residual (upstream config.zig:376 learned).
fn learned(path: &str) -> bool {
    if !path.starts_with("backbone.layers.") {
        return false;
    }
    [
        ".mixer.shared_experts.down_proj",
        ".mixer.out_proj",
        ".mixer.o_proj",
    ]
    .iter()
    .any(|leaf| path.ends_with(leaf))
}

/// The checkpoint's width and each per-module entry's (oQ quants); a width
/// no kernel reads is refused by its module (upstream config.zig:283
/// quantization).
fn quantization(c: &mut Config, o: &serde_json::Map<String, serde_json::Value>, why: &mut Why, allow: Allow) -> Result<(), Error> {
    let Some(q) = quant_block(o) else {
        why.set("config.json declares no quantization; the native Nemotron kernels read MLX affine checkpoints");
        return Err(Error::UnsupportedQuantization);
    };
    if let Some(serde_json::Value::String(m)) = q.get("quant_method") {
        if modelopt(m) {
            // the CUDA loader reads each projection's format from its tensors
            c.format = Format::Modelopt;
            return Ok(());
        }
    }
    if let Some(m) = q.get("quant_method") {
        let ok = m.is_null()
            || m.as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("mlx") || s.eq_ignore_ascii_case("affine"));
        if !ok {
            why.set(format!(
                "config.json's quant_method is {}; the native Nemotron kernels read MLX affine checkpoints",
                serde_json::to_string(m).unwrap_or_default()
            ));
            return Err(Error::UnsupportedQuantization);
        }
    }
    if !affine(q) {
        why.set(format!(
            "config.json quantizes in mode {}; the native Nemotron kernels read MLX affine checkpoints",
            serde_json::to_string(q.get("mode").unwrap_or(&serde_json::Value::Null)).unwrap_or_default()
        ));
        return Err(Error::UnsupportedQuantization);
    }
    c.bits = width(q, "bits", 0);
    c.group_size = width(q, "group_size", 64);
    if c.bits == 0 || c.group_size == 0 {
        why.set("config.json's quantization has no readable bits or group_size");
        return Err(Error::UnsupportedQuantization);
    }
    let Some(global) = readable(c.bits, c.group_size) else {
        why.set(format!(
            "config.json quantizes the checkpoint at {}-bit in groups of {}; {KERNEL_WIDTHS}",
            c.bits, c.group_size
        ));
        return Err(Error::UnsupportedQuantization);
    };
    c.embed_width = global;
    c.head_width = global;
    c.widths = [[global; 4]; MAX_LAYERS];
    let entries: Vec<(String, serde_json::Value)> = q
        .iter()
        .filter(|(path, _)| !block_field(path))
        .map(|(path, v)| (path.clone(), v.clone()))
        .collect();
    for (path, v) in entries {
        module(c, global, &path, &v, why, allow)?;
    }
    Ok(())
}

/// A per-module entry as nn.quantize reads it: true, a dict at a readable
/// width, or false for a lesson's matrix (upstream config.zig:313 module).
fn module(c: &mut Config, global: Width, path: &str, v: &serde_json::Value, why: &mut Why, allow: Allow) -> Result<(), Error> {
    if allow.bf16_embed && v == &serde_json::Value::Bool(false) && is_embed(path) {
        c.embed_bf16 = true;
        return Ok(());
    }
    let Some(slot) = target(c, path) else { return Ok(()) };
    *slot = match v {
        serde_json::Value::Bool(true) => global,
        serde_json::Value::Bool(false) => {
            if learned(path) {
                Width::default()
            } else {
                return Err(unquantized(path, why));
            }
        }
        serde_json::Value::Object(m) => {
            if m.is_empty() {
                return Err(unquantized(path, why));
            }
            // a dict's missing bits or group_size take to_quantized's affine defaults, not the top level's
            let bits = width(m, "bits", 4);
            let group = width(m, "group_size", 64);
            let w = if affine(m) { readable(bits, group) } else { None };
            if let Some(w) = w {
                w
            } else {
                if !affine(m) || bits == 0 || group == 0 {
                    why.set(format!(
                        "config.json quantizes {path} as {}; {KERNEL_WIDTHS}",
                        serde_json::to_string(v).unwrap_or_default()
                    ));
                } else {
                    why.set(format!(
                        "config.json quantizes {path} at {bits}-bit in groups of {group}; {KERNEL_WIDTHS}"
                    ));
                }
                return Err(Error::UnsupportedQuantization);
            }
        }
        serde_json::Value::Null => return Err(unquantized(path, why)),
        _ => return Ok(()),
    };
    Ok(())
}

/// config.json's text; a refusal's reason goes to `why`.
pub fn parse(text: &[u8], why: &mut Why) -> Result<Config, Error> {
    parse_with(text, why, Allow::default())
}

fn is_type(o: &serde_json::Map<String, serde_json::Value>, t: &str) -> bool {
    o.get("model_type").and_then(|v| v.as_str()) == Some(t)
}

fn llm_config(
    o: &serde_json::Map<String, serde_json::Value>,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    o.get("llm_config")?.as_object()
}

/// An eos id, or a list of them, added once each (upstream config.zig:508 eos).
fn eos(c: &mut Config, e: &serde_json::Value) {
    let items: Vec<&serde_json::Value> = match e {
        serde_json::Value::Array(a) => a.iter().collect(),
        other => vec![other],
    };
    for x in items {
        if let Some(n) = x.as_u64() {
            let token = n as u32;
            if !c.is_eos(token) && c.eos_count < c.eos.len() {
                c.eos[c.eos_count] = token;
                c.eos_count += 1;
            }
        }
    }
}

/// `parse`, also reading what `allow` names (upstream config.zig:388 parseWith).
pub fn parse_with(text: &[u8], why: &mut Why, allow: Allow) -> Result<Config, Error> {
    let root_val: serde_json::Value =
        serde_json::from_slice(text).map_err(|_| Error::BadConfig)?;
    let root = root_val.as_object().ok_or(Error::BadConfig)?;
    // nemotron_h_omni (Bolt, quantization at the top) and nemo_speechlm
    // (Transcribe) wrap theirs in llm_config
    let wrapped = is_type(root, "nemotron_h_omni");
    let salm = is_type(root, "nemo_speechlm");
    let o = if wrapped || salm {
        llm_config(root).ok_or(Error::BadConfig)?
    } else {
        root
    };
    if !is_type(o, "nemotron_h") && !is_type(o, "nemotron_h_puzzle") {
        return Err(Error::NotNemotronH);
    }
    let block_present = o.get("block_configs").is_some();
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
        // a puzzle config (Bolt) names these per block
        experts: if block_present { 0 } else { int(o, "n_routed_experts")? },
        top_k: if block_present { 0 } else { int(o, "num_experts_per_tok")? },
        expert_width: if block_present { 0 } else { int(o, "moe_intermediate_size")? },
        bolt: false,
        moe: [Moe::default(); MAX_LAYERS],
        shared_width: int(o, "moe_shared_expert_intermediate_size")?,
        pocket: 0,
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
        format: Format::Mlx,
        eos: [0; 4],
        eos_count: 0,
        latent: 0,
        omni: wrapped,
        salm: false,
        shares: 1,
        held: None,
        rank: 0,
        world: 1,
        ck: false,
        wide_rounds: false,
        widths: [[Width::default(); 4]; MAX_LAYERS],
        embed_width: Width::default(),
        embed_bf16: false,
        head_width: Width::default(),
    };
    if c.heads == 0 || c.kv_heads == 0 {
        why.set(format!(
            "config.json declares {} attention and {} key/value heads; both must be positive",
            c.heads, c.kv_heads
        ));
        return Err(Error::BadConfig);
    }
    c.head_dim = match o.get("head_dim") {
        Some(v) => v.as_u64().ok_or(Error::BadConfig)? as usize,
        None => c.hidden / c.heads,
    };
    if let Some(v) = o.get("tensorfold_learned_neurons") {
        let n = v.as_i64().filter(|n| *n >= 0).ok_or(Error::BadConfig)? as usize;
        if n >= c.shared_width || n % 64 != 0 {
            return Err(Error::BadConfig);
        }
        c.pocket = n;
        c.shared_width -= c.pocket;
    }
    if let Some(v) = o.get("norm_topk_prob") {
        c.norm_topk = v.as_bool().ok_or(Error::BadConfig)?;
    }
    if let Some(v) = o.get("moe_latent_size") {
        if let Some(n) = v.as_i64() {
            if n < 0 {
                return Err(Error::BadConfig);
            }
            c.latent = n as usize;
        }
    }
    if let Some(v) = o.get("block_configs") {
        if let Some(a) = v.as_array() {
            if !a.is_empty() {
                crate::config_bolt::puzzle(&mut c, a, why)?;
            }
        }
    }
    // hybrid_override_pattern (one character a block) wins over
    // layers_block_type, as the Python loader reads them
    if c.layers == 0 {
        if let Some(pattern) = o.get("hybrid_override_pattern").and_then(|v| v.as_str()) {
            if !pattern.is_empty() {
                if pattern.len() > MAX_LAYERS {
                    return Err(Error::BadConfig);
                }
                for (i, ch) in pattern.bytes().enumerate() {
                    c.kinds[i] = kind_of(&(ch as char).to_string())?;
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
    // generation_config's [2, 11] is the omni wrapper's eos plus the language model's
    if wrapped || salm {
        if let Some(e) = root.get("eos_token_id") {
            eos(&mut c, e);
        }
    }
    if let Some(e) = o.get("eos_token_id") {
        eos(&mut c, e);
    }
    if let Some(a) = o.get("time_step_limit").and_then(|v| v.as_array()) {
        if a.len() == 2 {
            c.dt_min = number(&a[0])? as f32;
            c.dt_max = number(&a[1])? as f32;
        }
    }
    if let Some(n) = o.get("moe_latent_size").and_then(|v| v.as_i64()) {
        if n > 0 {
            c.latent = n as usize;
            router(&c, o, why)?;
            if !c.bolt {
                c.shares = 2;
            }
            split(&mut c, root, why)?;
        }
    }
    c.salm = salm;
    // the published bf16 weights, read per tensor as the ModelOpt loader reads a bf16 projection
    if salm {
        c.format = Format::Modelopt;
    } else {
        quantization(&mut c, root, why, allow)?;
    }
    Ok(c)
}

/// The latent router's reach: 1 to 1,024 experts, 1 to 32 picks, 64-wide
/// input groups, no expert groups, relu^2 (upstream config.zig:451 router).
fn router(c: &Config, o: &serde_json::Map<String, serde_json::Value>, why: &mut Why) -> Result<(), Error> {
    if c.experts < 1
        || c.experts > LATENT_MAX_EXPERTS
        || c.top_k < 1
        || c.top_k > c.experts.min(LATENT_MAX_PICKS)
        || c.hidden % 64 != 0
    {
        why.set(format!(
            "a latent MoE of {} experts picking {} over {} inputs: the router takes 1 to {} experts, 1 to {} picks among them and inputs in 64-wide groups",
            c.experts, c.top_k, c.hidden, LATENT_MAX_EXPERTS, LATENT_MAX_PICKS
        ));
        return Err(Error::BadConfig);
    }
    for k in ["n_group", "topk_group"] {
        if let Some(v) = o.get(k) {
            if v.as_i64() != Some(1) {
                why.set(format!(
                    "config.json's {k} is {}: grouped expert selection is not built (the router picks among every expert)",
                    serde_json::to_string(v).unwrap_or_default()
                ));
                return Err(Error::BadConfig);
            }
        }
    }
    if let Some(v) = o.get("mlp_hidden_act") {
        if v.as_str() != Some("relu2") {
            why.set(format!(
                "config.json's mlp_hidden_act is {}: the latent experts compute relu2",
                serde_json::to_string(v).unwrap_or_default()
            ));
            return Err(Error::BadConfig);
        }
    }
    Ok(())
}

/// A latent MoE's share widths, and the one share a split checkpoint holds
/// (tensorfold_tp, our own split's record, upstream config.zig:468 split).
fn split(c: &mut Config, top: &serde_json::Map<String, serde_json::Value>, why: &mut Why) -> Result<(), Error> {
    if c.expert_width % (64 * c.shares) != 0
        || c.shared_width % (64 * c.shares) != 0
        || c.latent % 64 != 0
    {
        why.set(format!(
            "expert widths {} and {} do not cut into {} shares of whole 64-wide groups",
            c.expert_width, c.shared_width, c.shares
        ));
        return Err(Error::BadConfig);
    }
    let Some(v) = top.get("tensorfold_tp") else { return Ok(()) };
    let t = v.as_object().ok_or(Error::BadConfig)?;
    let scheme = t.get("scheme").ok_or(Error::BadConfig)?;
    let ok = scheme.as_str() == Some("moe_width")
        && width(t, "world", 0) == c.shares
        && width(t, "routed_width", 0) == c.expert_width / c.shares
        && width(t, "shared_width", 0) == c.shared_width / c.shares;
    let r = t.get("rank").ok_or(Error::BadConfig)?;
    let rank = r.as_i64();
    if !ok || !matches!(rank, Some(x) if x >= 0 && (x as usize) < c.shares) {
        why.set(format!(
            "tensorfold_tp {} is not a {}-share cut of these expert widths",
            serde_json::to_string(v).unwrap_or_default(),
            c.shares
        ));
        return Err(Error::BadConfig);
    }
    c.held = rank.map(|x| x as usize);
    Ok(())
}

/// fourOnly on config.json's text: its quantization refusals logged, other
/// errors left to `engine`'s own checks (upstream config.zig:492 fourOnlyText).
///
/// # Errors
/// [`Error::UnsupportedQuantization`] for a width the engine does not read.
pub fn four_only_text(text: &[u8], engine: &str) -> Result<(), Error> {
    let mut why = Why::default();
    let c = match parse(text, &mut why) {
        Ok(c) => c,
        Err(Error::UnsupportedQuantization) => {
            if !why.text().is_empty() {
                eprintln!("{}", why.text());
            }
            return Err(Error::UnsupportedQuantization);
        }
        Err(_) => return Ok(()),
    };
    if c.format == Format::Mlx {
        c.four_only(engine)?;
    }
    Ok(())
}

/// The shapes our kernels serve (Nemotron 3.5 Lightning 30B-A3B at any width
/// parse admits) (upstream config.zig:513 checkShapes).
///
/// # Errors
/// [`Error::UnsupportedQuantization`] for ModelOpt, [`Error::UnsupportedShapes`]
/// when a shape differs.
pub fn check_shapes(c: &Config) -> Result<(), Error> {
    if c.format == Format::Modelopt {
        eprintln!(
            "this is a ModelOpt (FP8 and NVFP4) checkpoint: the CUDA engine serves it; Metal reads MLX checkpoints"
        );
        return Err(Error::UnsupportedQuantization);
    }
    if c.bolt {
        return crate::config_bolt::shapes(c);
    }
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
        && c.shared_width == 3712;
    if !ok {
        eprintln!(
            "this Nemotron-H's shapes differ from the kernels built for Nemotron 3.5 Lightning 30B-A3B"
        );
        return Err(Error::UnsupportedShapes);
    }
    Ok(())
}

/// The Bolt device gate (upstream config.zig:538 checkDevice).
pub use crate::config_bolt::device as check_device;

#[cfg(test)]
mod tests {
    use super::*;

    const LIGHTNING: &str = r#"{"model_type": "nemotron_h", "hidden_size": 2688, "vocab_size": 131072, "mamba_num_heads": 64,
     "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32,
     "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
     "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "routed_scaling_factor": 2.5,
     "layer_norm_epsilon": 1e-05, "eos_token_id": [2, 11], "layers_block_type": ["mamba", "moe", "attention"],
     "quantization": {"group_size": 64, "bits": 4}}"#;

    const SUPER_TEXT: &str = r#"{"model_type": "nemotron_h_omni", "quantization_config": {"quant_method": "modelopt_mixed"},
     "tensorfold_tp": {"rank": 1, "world": 2, "routed_width": 1344, "shared_width": 2688, "scheme": "moe_width"},
     "llm_config": {"model_type": "nemotron_h", "hidden_size": 4096, "vocab_size": 131072, "mamba_num_heads": 128,
     "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32,
     "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 512, "num_experts_per_tok": 22,
     "moe_intermediate_size": 2688, "moe_shared_expert_intermediate_size": 5376, "moe_latent_size": 1024,
     "routed_scaling_factor": 5.0, "layer_norm_epsilon": 1e-05, "eos_token_id": 11,
     "time_step_limit": [0.0, {"__float__": "Infinity"}], "layers_block_type": ["mamba", "moe", "attention"]}}"#;

    const BOLT: &str = r#"{"model_type": "nemotron_h_omni", "eos_token_id": 11, "llm_config": {"model_type": "nemotron_h_puzzle",
     "hidden_size": 4096, "vocab_size": 131072, "mamba_num_heads": 128, "mamba_head_dim": 64, "n_groups": 8,
     "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
     "num_experts": 512, "moe_latent_size": 1024, "moe_shared_expert_intermediate_size": 5376,
     "routed_scaling_factor": 5.0, "eos_token_id": 2, "time_step_limit": [0.0, {"__float__": "Infinity"}],
     "block_configs": [{"block_type": "mamba"},
      {"block_type": "moe", "moe_intermediate_size": 2048, "n_routed_experts": 240, "num_experts_per_tok": 9},
      {"block_type": "attention"},
      {"block_type": "moe", "moe_intermediate_size": 2560, "n_routed_experts": 496, "num_experts_per_tok": 9}]},
     "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}"#;

    /// The Lightning config with its quantization block's text replaced by
    /// `block` (upstream config_test.zig:16 withQuantization).
    fn with_quantization(block: &str) -> Vec<u8> {
        LIGHTNING
            .replace(
                r#""quantization": {"group_size": 64, "bits": 4}"#,
                block,
            )
            .into_bytes()
    }

    fn parsed(block: &str) -> Result<Config, Error> {
        let text = with_quantization(block);
        let mut why = Why::default();
        parse(&text, &mut why)
    }

    fn expect_refused(block: &str, err: Error, words: &[&str]) {
        let text = with_quantization(block);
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

    /// Mirrors `config_test.zig:38` test "per-module entries give each matrix its own width as MLX reads them; the rest keep the checkpoint's".
    #[test]
    fn per_module_entries_give_each_matrix_its_own_width() {
        let fc1 = "backbone.layers.1.mixer.switch_mlp.fc1";
        for block in [
            r#""quantization": {"group_size": 64, "bits": 4, "mode": "affine", "lm_head": true}"#.to_string(),
            format!(r#""quantization": {{"bits": 4, "{fc1}": {{"group_size": 64, "bits": 4}}, "lm_head": {{"mode": "affine"}}}}"#),
            r#""quantization_config": {"group_size": 64, "bits": 4, "quant_method": "mlx", "oq_note": "metadata"}"#.to_string(),
        ] {
            let c = parsed(&block).expect("the block admits");
            check_shapes(&c).expect("the Lightning shape");
            assert_eq!(0, c.widths_tag());
        }
        // oQ4's mix: experts at the checkpoint's 4/64, an 8-bit embedding and head, 5- and 6-bit mixer matrices
        let c = parsed(
            r#""quantization": {"group_size": 64, "bits": 4, "backbone.embeddings": {"group_size": 64, "bits": 8}, "lm_head": {"bits": 8}, "backbone.layers.0.mixer.in_proj": {"group_size": 64, "bits": 5}, "language_model.backbone.layers.2.mixer.k_proj": {"group_size": 32, "bits": 6}, "backbone.layers.1.mixer.gate": {"bits": 8}}"#,
        )
        .unwrap();
        check_shapes(&c).expect("the Lightning shape");
        assert_eq!(Width { bits: 8, group: 64 }, c.embed_width);
        assert_eq!(Width { bits: 8, group: 64 }, c.head_width);
        assert_eq!(Width { bits: 5, group: 64 }, c.width_of(0, "in_proj"));
        assert_eq!(Width { bits: 4, group: 64 }, c.width_of(0, "out_proj"));
        assert_eq!(Width { bits: 6, group: 32 }, c.width_of(2, "k_proj"));
        assert_eq!(Width { bits: 4, group: 64 }, c.width_of(1, "switch_mlp.fc1"));
        assert_eq!("backbone.embeddings", c.other().unwrap().name);
        assert_ne!(0, c.widths_tag());
        // oQ8's: one width for every matrix and no entries, which the shape check no longer ties to 4 bits
        let eight = parsed(r#""quantization": {"group_size": 64, "bits": 8}"#).unwrap();
        check_shapes(&eight).expect("the Lightning shape");
        assert_eq!(Width { bits: 8, group: 64 }, eight.width_of(1, "switch_mlp.fc2"));
        assert_ne!(0, eight.widths_tag());
        assert_ne!(eight.widths_tag(), c.widths_tag());
        let one = parsed(
            r#""quantization": {"group_size": 64, "bits": 4, "backbone.layers.0.mixer.in_proj": {"bits": 6}}"#,
        )
        .unwrap();
        assert_eq!("backbone.layers.0.mixer.in_proj", one.other().unwrap().name);
    }

    /// Mirrors `config_test.zig:71` test "a width no kernel reads, an unquantized matrix and another mode are refused by the module's name".
    #[test]
    fn unreadable_widths_and_unquantized_matrices_refused_by_name() {
        let fc1 = "backbone.layers.1.mixer.switch_mlp.fc1";
        expect_refused(
            &format!(r#""quantization": {{"group_size": 64, "bits": 4, "{fc1}": {{"group_size": 64, "bits": 7}}}}"#),
            Error::UnsupportedQuantization,
            &[fc1, "7-bit in groups of 64"],
        );
        expect_refused(
            r#""quantization": {"group_size": 64, "bits": 4, "backbone.embeddings": {"bits": 6, "group_size": 16}}"#,
            Error::UnsupportedQuantization,
            &["backbone.embeddings", "6-bit in groups of 16"],
        );
        expect_refused(
            r#""quantization": {"group_size": 64, "bits": 4, "lm_head": false}"#,
            Error::UnsupportedQuantization,
            &["lm_head", "unquantized"],
        );
        expect_refused(
            r#""quantization": {"group_size": 64, "bits": 4, "lm_head": {}}"#,
            Error::UnsupportedQuantization,
            &["lm_head", "unquantized"],
        );
        expect_refused(
            r#""quantization": {"group_size": 64, "bits": 4, "lm_head": {"mode": "mxfp8"}}"#,
            Error::UnsupportedQuantization,
            &["lm_head", "mxfp8"],
        );
        expect_refused(
            r#""quantization": {"group_size": 16, "bits": 4}"#,
            Error::UnsupportedQuantization,
            &["4-bit in groups of 16"],
        );
        expect_refused(
            r#""quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}"#,
            Error::UnsupportedQuantization,
            &["mxfp4"],
        );
        expect_refused(
            r#""quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}"#,
            Error::UnsupportedQuantization,
            &["fp8"],
        );
        expect_refused(
            r#""quantization": {"group_size": 64}"#,
            Error::UnsupportedQuantization,
            &["bits"],
        );
        expect_refused(
            r#""tie_word_embeddings": false"#,
            Error::UnsupportedQuantization,
            &["no quantization"],
        );
    }

    /// Mirrors `config_test.zig:85` test "a lesson's bf16 output projection (false) takes the 4-bit codes the loader makes; the rest the checkpoint's".
    #[test]
    fn lesson_bf16_output_projection_takes_four_bit_codes() {
        let c = parsed(
            r#""quantization": {"group_size": 64, "bits": 6, "backbone.layers.0.mixer.out_proj": false}"#,
        )
        .unwrap();
        assert_eq!(Width { bits: 4, group: 64 }, c.width_of(0, "out_proj"));
        assert_eq!(Width { bits: 6, group: 64 }, c.width_of(0, "in_proj"));
    }

    /// Mirrors `config_test.zig:91` test "a ModelOpt checkpoint parses for the CUDA loader, which reads its formats from the tensors".
    #[test]
    fn modelopt_checkpoint_parses_for_cuda_loader() {
        let text = with_quantization(
            r#""quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}"#,
        );
        let mut why = Why::default();
        let c = parse(&text, &mut why).unwrap();
        assert_eq!(Format::Modelopt, c.format);
        assert_eq!(8, c.slots());
    }

    /// Mirrors `config_test.zig:100` test "parse the Lightning config".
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

    /// Mirrors `config_test.zig:125` test "nemotron_h_omni: the text config under llm_config, latent shares, a split checkpoint's share".
    #[test]
    fn omni_wrapper_latent_shares_and_split_share() {
        let mut why = Why::default();
        let c = parse(SUPER_TEXT.as_bytes(), &mut why).unwrap();
        assert!(c.omni && c.format == Format::Modelopt && c.latent == 1024 && c.shares == 2 && c.held == Some(1));
        assert_eq!(22, c.slots());
        assert_eq!("language_model.", c.prefix());
        assert_eq!(f32::INFINITY, c.dt_max);
        assert_eq!(18560, c.proj_dim());
        let bad = SUPER_TEXT.replace(r#""routed_width": 1344"#, r#""routed_width": 1024"#);
        let mut why = Why::default();
        assert_eq!(Err(Error::BadConfig), parse(bad.as_bytes(), &mut why));
        assert!(why.text().contains("tensorfold_tp"));
    }

    /// Mirrors `config_test.zig:139` test "the latent router's bounds: 33 picks, 1,025 experts, zero picks and expert groups are refused by name".
    #[test]
    fn latent_router_bounds() {
        let cases: [(&str, &str); 5] = [
            (r#""num_experts_per_tok": 22"#, r#""num_experts_per_tok": 33"#),
            (r#""num_experts_per_tok": 22"#, r#""num_experts_per_tok": 0"#),
            (r#""n_routed_experts": 512"#, r#""n_routed_experts": 1025"#),
            (r#""moe_latent_size": 1024"#, r#""moe_latent_size": 1024, "n_group": 2"#),
            (r#""moe_latent_size": 1024"#, r#""moe_latent_size": 1024, "mlp_hidden_act": "silu""#),
        ];
        for (from, to) in cases {
            let mut why = Why::default();
            let text = SUPER_TEXT.replacen(from, to, 1);
            assert!(!text.is_empty());
            assert_eq!(Err(Error::BadConfig), parse(text.as_bytes(), &mut why), "{to}");
            assert!(!why.text().is_empty());
        }
        let mut why = Why::default();
        let ok = SUPER_TEXT.replacen(
            r#""moe_latent_size": 1024"#,
            r#""moe_latent_size": 1024, "n_group": 1, "topk_group": 1"#,
            1,
        );
        parse(ok.as_bytes(), &mut why).expect("one group is the ungrouped router");
    }

    /// Mirrors `config_test.zig:161` test "CUDA and the Intel GPU engine refuse any width but 4/64 by name; other configs go on to their own checks".
    #[test]
    fn four_only_text_checks_mlx_widths_only() {
        let oq = with_quantization(r#""quantization": {"group_size": 64, "bits": 4, "lm_head": {"bits": 8}}"#);
        assert_eq!(Err(Error::UnsupportedQuantization), four_only_text(&oq, "CUDA"));
        let eight = with_quantization(r#""quantization": {"group_size": 64, "bits": 8}"#);
        assert_eq!(
            Err(Error::UnsupportedQuantization),
            four_only_text(&eight, "the Intel GPU engine")
        );
        four_only_text(LIGHTNING.as_bytes(), "CUDA").unwrap();
        let modelopt = with_quantization(r#""quantization_config": {"quant_method": "modelopt"}"#);
        four_only_text(&modelopt, "CUDA").unwrap();
        four_only_text(br#"{"model_type": "llama"}"#, "CUDA").unwrap();
    }

    /// Mirrors `config_test.zig:179` test "a bf16 token table (false) is read only where a backend allows it, by its own name".
    #[test]
    fn bf16_token_table_needs_allow() {
        let block = r#""quantization": {"group_size": 64, "bits": 6, "backbone.embeddings": false}"#;
        let text = with_quantization(block);
        let mut why = Why::default();
        assert_eq!(Err(Error::UnsupportedQuantization), parse(&text, &mut why));
        assert!(why.text().contains("backbone.embeddings") && why.text().contains("unquantized"));
        let mut why = Why::default();
        let c = parse_with(&text, &mut why, Allow { bf16_embed: true }).unwrap();
        assert!(c.embed_bf16);
        assert_eq!(Width { bits: 6, group: 64 }, c.width_of(0, "in_proj"));
        // only the token table: a head or a projection stored bf16 is refused with the same allowance
        let head = with_quantization(r#""quantization": {"group_size": 64, "bits": 4, "lm_head": false}"#);
        let mut why = Why::default();
        assert_eq!(
            Err(Error::UnsupportedQuantization),
            parse_with(&head, &mut why, Allow { bf16_embed: true })
        );
        assert!(why.text().contains("lm_head"));
    }

    /// Mirrors `config_test.zig:195` test "a head count of 0 is refused by name before hidden / heads, with head_dim declared or not".
    #[test]
    fn zero_head_count_refused_by_name() {
        for (from, to) in [
            (r#""num_attention_heads": 32"#, r#""num_attention_heads": 0"#),
            (r#""num_key_value_heads": 2"#, r#""num_key_value_heads": 0"#),
        ] {
            for declared in [true, false] {
                let zero = LIGHTNING.replacen(from, to, 1);
                let mut zero = zero;
                if !declared {
                    zero = zero.replacen(r#""head_dim": 128, "#, "", 1);
                }
                assert_eq!(declared, zero.contains(r#""head_dim""#));
                let mut why = Why::default();
                assert_eq!(Err(Error::BadConfig), parse(zero.as_bytes(), &mut why));
                assert!(why.text().contains("attention and"));
            }
        }
    }

    /// Mirrors `config_bolt_test.zig:19` test "a Bolt config: omni wrapper, puzzle blocks with their own experts and widths, LatentMoE".
    #[test]
    fn bolt_config_omni_puzzle_blocks_and_latent_moe() {
        let mut why = Why::default();
        let c = parse(BOLT.as_bytes(), &mut why).unwrap();
        assert_eq!(4, c.layers);
        assert_eq!(Kind::Attention, c.kinds[2]);
        assert_eq!(9, c.top_k);
        assert_eq!(9, c.slots());
        assert_eq!(1024, c.expert_dims());
        assert_eq!(Moe { experts: 240, width: 2048 }, c.layer_moe(1));
        assert_eq!(Moe { experts: 496, width: 2560 }, c.layer_moe(3));
        assert_eq!(496, c.experts);
        assert_eq!(2560, c.expert_width);
        assert_eq!(18560, c.proj_dim());
        assert!(c.is_eos(2) && c.is_eos(11));
        assert_eq!(f32::INFINITY, c.dt_max);
        assert_eq!(Format::Modelopt, c.format);
        assert!(c.omni && c.bolt && c.shares == 1);
    }

    /// Mirrors `config_bolt_test.zig:41` test "a negative moe_latent_size is refused before it is cast to a width".
    #[test]
    fn negative_moe_latent_size_refused() {
        let text = BOLT.replacen(r#""moe_latent_size": 1024"#, r#""moe_latent_size": -1024"#, 1);
        assert_ne!(text, BOLT);
        let mut why = Why::default();
        assert_eq!(Err(Error::BadConfig), parse(text.as_bytes(), &mut why));
    }

    /// Mirrors `config_bolt_test.zig:52` test "a top-k above any one layer's expert count is refused, though the largest layer holds enough".
    #[test]
    fn top_k_above_a_layer_refused() {
        let small = r#""moe_intermediate_size": 2048, "n_routed_experts": 240, "num_experts_per_tok": 9"#;
        let text = BOLT.replacen(
            small,
            r#""moe_intermediate_size": 2048, "n_routed_experts": 8, "num_experts_per_tok": 9"#,
            1,
        );
        assert_ne!(text, BOLT);
        let mut why = Why::default();
        assert_eq!(Err(Error::BadConfig), parse(text.as_bytes(), &mut why));
        assert!(why.text().contains("layer 1 picks 9 of its 8 experts"));
    }

    /// Mirrors `config_bolt_test.zig:81` test "Bolt is refused on a tensor-unit chip before loading; Lightning is not".
    #[test]
    fn bolt_refused_on_tensor_unit_chip() {
        let mut why = Why::default();
        let c = parse(BOLT.as_bytes(), &mut why).unwrap();
        assert_eq!(Err(Error::BoltNeedsRowKernels), crate::config_bolt::device(&c, true));
        assert_eq!(Ok(()), crate::config_bolt::device(&c, false));
        let mut why = Why::default();
        let l = parse(LIGHTNING.as_bytes(), &mut why).unwrap();
        assert_eq!(Ok(()), crate::config_bolt::device(&l, true));
    }

    /// Mirrors `config_bolt_test.zig:90` test "the Bolt checkpoint's own config.json, when it is on this machine".
    #[test]
    fn bolt_checkpoint_config_when_present() {
        let dir = std::path::Path::new("/storage/models/nemotron-bolt-74b-24gb");
        if !dir.join("config.json").exists() {
            return;
        }
        let c = Config::read(dir).unwrap();
        assert_eq!(88, c.layers);
        assert_eq!(40, c.count(Kind::Moe));
        assert_eq!(8, c.count(Kind::Attention));
        assert_eq!(496, c.experts);
        assert_eq!(Moe { experts: 240, width: 2048 }, c.layer_moe(1));
    }

    /// Mirrors `config_bolt_test.zig:64` test "an expert count off the router gemv's 4-row tile is refused before load; Bolt's own counts are not".
    #[test]
    fn bolt_expert_tile_counts() {
        let mut why = Why::default();
        let own = parse(BOLT.as_bytes(), &mut why).unwrap();
        assert_eq!(None, crate::config_bolt::off_tile(&own));
        for e in ["241", "242", "243", "244"] {
            let odd = format!(r#""n_routed_experts": {e}"#);
            let text = BOLT.replacen(r#""n_routed_experts": 240"#, &odd, 1);
            assert_ne!(text, BOLT);
            let mut why = Why::default();
            let c = parse(text.as_bytes(), &mut why).unwrap();
            let want = if c.moe[1].experts % 4 == 0 { None } else { Some(1) };
            assert_eq!(want, crate::config_bolt::off_tile(&c));
        }
    }
}
