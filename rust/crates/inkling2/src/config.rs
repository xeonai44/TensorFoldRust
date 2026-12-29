//! Inkling 2 Small and Mini shapes from `config.json`, refusing every layout
//! the engine does not run.
//!
//! Port of `zig/src/families/inkling2/config.zig` (490 lines).

/// The most backbone layers the plan tables hold.
pub const MAX_LAYERS: usize = 128;
/// The most scheduled layer visits the visit-plan table holds.
pub const MAX_VISITS: usize = MAX_LAYERS * 8;
/// The attention kernels' fixed widths.
pub const HEAD_DIM: u32 = 128;
pub const D_REL: u32 = 16;
/// The most finished attention-residual blocks a residual mix reads.
pub const MAX_BLOCKS: usize = 8;
/// Every sixth layer attends over the whole context.
pub const GLOBAL_EVERY: u32 = 6;
/// The short convolutions' taps.
pub const CONV_TAPS: u32 = 4;
/// The reference config's default for `image_token_id`.
pub const DEFAULT_IMAGE_TOKEN: u32 = 200054;

/// Layer `i` attends over the whole context; the others over a sliding
/// window (config.zig:27 isGlobal).
pub fn is_global(i: u32) -> bool {
    (i + 1) % GLOBAL_EVERY == 0
}

/// Why `parse` refused the config, one sentence for the caller's log line
/// (config.zig:32 Why).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    /// Keep `text` as the sentence.
    pub fn set(&mut self, text: impl Into<String>) {
        self.text = text.into();
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

/// The config's refusals (upstream's error set plus the JSON parse).
#[derive(Debug)]
pub enum Error {
    BadConfig,
    Unsupported,
    Layout,
    NotInkling2,
    Quant,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::Unsupported => "Unsupported",
            Error::Layout => "Layout",
            Error::NotInkling2 => "NotInkling2",
            Error::Quant => "Quant",
            Error::Json(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

/// One attention geometry (config.zig:48 Heads).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Heads {
    pub q: u32,
    pub kv: u32,
    pub dim: u32,
}

/// The fixed loop schedule (config.zig:51 Loop).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loop {
    /// Inclusive physical layer id.
    pub core_start: u32,
    /// Exclusive physical layer id.
    pub core_end: u32,
    pub passes: u32,
    pub gate_rank: u32,
}

/// The text backbone's shape (config.zig:58 Text).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Text {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    /// Rows of the unembedding that hold real tokens.
    pub unpadded_vocab: u32,
    pub local: Heads,
    pub global: Heads,
    /// The local layers' span and their relative-bias extent.
    pub window: u32,
    pub d_rel: u32,
    /// The global layers' relative-bias extent.
    pub rel_extent: u32,
    pub log_floor: u32,
    pub log_alpha: f32,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub block: u32,
    pub experts: u32,
    pub topk: u32,
    pub expert_inter: u32,
    pub route_scale: f32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub logit_cap: f32,
    pub max_context: u32,
    pub loop_: Option<Loop>,
}

impl Text {
    /// The number of scheduled layer visits; a drafter target equal to this
    /// is the final norm (config.zig:85 visitCount).
    pub fn visit_count(&self) -> u32 {
        match self.loop_ {
            None => self.layers,
            Some(l) => self.layers + (l.passes - 1) * (l.core_end - l.core_start),
        }
    }

    pub fn heads(&self, i: u32) -> Heads {
        if is_global(i) {
            self.global
        } else {
            self.local
        }
    }

    /// Layer `i`'s relative-bias extent in backward tokens
    /// (config.zig:95 extent).
    pub fn extent(&self, i: u32) -> u32 {
        if is_global(i) {
            self.rel_extent
        } else {
            self.window
        }
    }
}

/// The draft head's shape (config.zig:101 Mtp).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mtp {
    pub layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub inter: u32,
    pub rope_theta: f32,
    pub window: u32,
    /// `local[i]`: draft layer i slides.
    pub local: [bool; 8],
    pub block: u32,
    pub rank: u32,
    pub taps: [u32; 16],
    pub taps_n: u32,
}

/// The vision tower's shape (config.zig:116 Vision).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vision {
    pub hidden: u32,
    pub layers: u32,
    pub heads: u32,
    pub patch: u32,
    pub merge: u32,
    pub grid: u32,
    pub mlp_ratio: u32,
    pub proj_hidden: u32,
    pub text_hidden: u32,
    /// `layer_norm_eps`.
    pub eps: f32,
}

/// The checkpoint quantization `config.json` declares
/// (config.zig:130 Quant).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quant {
    #[default]
    ModeloptNvfp4,
    Exl3KortexaV1,
    Exl3MiniV1,
}

/// The admitted checkpoint (config.zig:132 Config).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub text: Text,
    pub vision: Vision,
    pub mtp: Option<Mtp>,
    pub eos: u32,
    pub image_token: u32,
    pub quant: Quant,
}

fn get<'a>(
    o: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
    why: &mut Why,
) -> Result<&'a serde_json::Value, Error> {
    o.get(key).ok_or_else(|| {
        why.set(format!("config.json has no {key}"));
        Error::BadConfig
    })
}

fn object<'a>(
    o: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
    why: &mut Why,
) -> Result<&'a serde_json::Map<String, serde_json::Value>, Error> {
    match get(o, key, why)? {
        serde_json::Value::Object(inner) => Ok(inner),
        _ => {
            why.set(format!("config.json's {key} is not an object"));
            Err(Error::BadConfig)
        }
    }
}

fn int(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    why: &mut Why,
) -> Result<u32, Error> {
    match get(o, key, why)?.as_u64() {
        Some(v) if v > 0 && v <= u64::from(u32::MAX) => Ok(v as u32),
        _ => {
            why.set(format!(
                "config.json's {key} is not a positive whole number"
            ));
            Err(Error::BadConfig)
        }
    }
}

fn index(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    why: &mut Why,
) -> Result<u32, Error> {
    match get(o, key, why)?.as_u64() {
        Some(v) if v <= u64::from(u32::MAX) => Ok(v as u32),
        _ => {
            why.set(format!(
                "config.json's {key} is not a non-negative whole number"
            ));
            Err(Error::BadConfig)
        }
    }
}

fn float(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    why: &mut Why,
) -> Result<f32, Error> {
    let x = get(o, key, why)?.as_f64().unwrap_or(f64::NAN);
    if !x.is_finite() || x <= 0.0 {
        why.set(format!("config.json's {key} is not a positive number"));
        return Err(Error::BadConfig);
    }
    Ok(x as f32)
}

/// A key the engine runs one way only: absent keeps the default, any other
/// value is refused by name (config.zig:190 fixed).
fn fixed(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    want: bool,
    why: &mut Why,
) -> Result<(), Error> {
    let Some(v) = o.get(key) else {
        return Ok(());
    };
    if v.as_bool() == Some(want) {
        return Ok(());
    }
    why.set(format!(
        "{key} must be {}: the engine runs no other layout",
        if want { "true" } else { "false" }
    ));
    Err(Error::Unsupported)
}

fn text<'a>(o: &'a serde_json::Map<String, serde_json::Value>, key: &str) -> Option<&'a str> {
    o.get(key).and_then(|v| v.as_str())
}

fn heads(
    o: &serde_json::Map<String, serde_json::Value>,
    prefix: &str,
    why: &mut Why,
) -> Result<Heads, Error> {
    let q = int(o, &format!("{prefix}num_attention_heads"), why)?;
    let kv = int(o, &format!("{prefix}num_key_value_heads"), why)?;
    let dim = int(o, &format!("{prefix}head_dim"), why)?;
    if q % kv != 0 {
        why.set(format!(
            "{q} query heads do not split over {kv} key/value heads"
        ));
        return Err(Error::Layout);
    }
    if dim != HEAD_DIM {
        why.set(format!(
            "{prefix}head_dim {dim} is not {HEAD_DIM}, the attention kernels' width"
        ));
        return Err(Error::Unsupported);
    }
    Ok(Heads { q, kv, dim })
}

/// `local_layer_ids` must list exactly the layers the every-sixth rule leaves
/// sliding (config.zig:219 layerTypes).
fn layer_types(
    o: &serde_json::Map<String, serde_json::Value>,
    layers: u32,
    why: &mut Why,
) -> Result<(), Error> {
    let v = get(o, "local_layer_ids", why)?;
    let mut want: u32 = 0;
    for i in 0..layers {
        want += u32::from(!is_global(i));
    }
    let mut seen = [false; MAX_LAYERS];
    let items = match v.as_array() {
        Some(items) if items.len() == want as usize => items,
        _ => {
            why.set(format!(
                "local_layer_ids must list the {want} sliding layers (every {GLOBAL_EVERY}th layer is global)"
            ));
            return Err(Error::Layout);
        }
    };
    for e in items {
        let ok = e
            .as_u64()
            .is_some_and(|n| n < u64::from(layers) && !is_global(n as u32));
        let at = e.as_u64().unwrap_or(u64::from(layers)) as usize;
        if !ok || at >= MAX_LAYERS || seen[at] {
            why.set(format!(
                "local_layer_ids names a global, repeated or missing layer: the engine runs the every-{GLOBAL_EVERY}th-global layout"
            ));
            return Err(Error::Layout);
        }
        seen[at] = true;
    }
    Ok(())
}

fn parse_loop(
    o: &serde_json::Map<String, serde_json::Value>,
    layers: u32,
    block: u32,
    why: &mut Why,
) -> Result<Loop, Error> {
    let l = Loop {
        core_start: index(o, "core_start", why)?,
        core_end: int(o, "core_end", why)?,
        passes: int(o, "num_passes", why)?,
        gate_rank: int(o, "gate_rank", why)?,
    };
    fixed(o, "is_varloop", false, why)?;
    if l.core_start == 0 || l.core_start >= l.core_end || l.core_end > layers {
        why.set(format!(
            "loop_config core range {}..{} must start after layer 0, be nonempty and fit inside the {layers} physical layers",
            l.core_start, l.core_end
        ));
        return Err(Error::Layout);
    }
    if l.core_start % block != 0
        || l.core_end % block != 0
        || l.core_start != block
        || l.core_end + block != layers
    {
        why.set(format!(
            "loop_config core_start and core_end must be multiples of the {block}-layer attention-residual block, leaving its first and last blocks outside the loop"
        ));
        return Err(Error::Layout);
    }
    let visits = u64::from(layers) + u64::from(l.passes - 1) * u64::from(l.core_end - l.core_start);
    if visits > MAX_VISITS as u64 {
        why.set(format!(
            "loop_config makes {visits} layer visits: the plan tables hold {MAX_VISITS}"
        ));
        return Err(Error::Layout);
    }
    Ok(l)
}

fn parse_text(
    o: &serde_json::Map<String, serde_json::Value>,
    why: &mut Why,
) -> Result<Text, Error> {
    let hidden = int(o, "hidden_size", why)?;
    let layers = int(o, "num_hidden_layers", why)?;
    let vocab = int(o, "vocab_size", why)?;
    let unpadded_vocab = int(o, "unpadded_vocab_size", why)?;
    let global = heads(o, "", why)?;
    let local = heads(o, "swa_", why)?;
    let window = int(o, "sliding_window_size", why)?;
    let d_rel = int(o, "d_rel", why)?;
    let rel_extent = int(o, "rel_extent", why)?;
    let log_floor = int(o, "log_scaling_n_floor", why)?;
    let log_alpha = float(o, "log_scaling_alpha", why)?;
    let eps = float(o, "rms_norm_eps", why)?;
    let qk_clip = float(o, "qk_l2_clip_threshold", why)?;
    let rel_clip = float(o, "rel_l2_clip_threshold", why)?;
    let block = int(o, "n_layers_per_attn_res_block", why)?;
    let experts = int(o, "n_routed_experts", why)?;
    let topk = int(o, "num_experts_per_tok", why)?;
    let expert_inter = int(o, "intermediate_size", why)?;
    let route_scale = float(o, "route_scale", why)?;
    let gate_cap = float(o, "mlp_gate_softcap", why)?;
    let up_cap = float(o, "mlp_up_softcap", why)?;
    let logit_cap = float(o, "final_logit_softcapping", why)?;
    let max_context = int(o, "model_max_length", why)?;
    if layers as usize > MAX_LAYERS {
        why.set(format!(
            "{layers} layers: the plan tables hold {MAX_LAYERS}"
        ));
        return Err(Error::Layout);
    }
    if block > layers {
        why.set(format!(
            "n_layers_per_attn_res_block {block} is past num_hidden_layers {layers}"
        ));
        return Err(Error::Layout);
    }
    if layers.div_ceil(block) as usize > MAX_BLOCKS {
        why.set(format!(
            "n_layers_per_attn_res_block {block} splits {layers} layers into more than the residual mixes' {MAX_BLOCKS} blocks"
        ));
        return Err(Error::Layout);
    }
    if d_rel != D_REL {
        why.set(format!(
            "d_rel {d_rel} is not {D_REL}, the attention kernels' width"
        ));
        return Err(Error::Unsupported);
    }
    if int(o, "sconv_kernel_size", why)? != CONV_TAPS {
        why.set(format!(
            "sconv_kernel_size must be {CONV_TAPS}: the checkpoint's published short convolutions"
        ));
        return Err(Error::Unsupported);
    }
    if unpadded_vocab > vocab {
        why.set(format!(
            "unpadded_vocab_size {unpadded_vocab} is past vocab_size {vocab}"
        ));
        return Err(Error::Layout);
    }
    if topk > experts {
        why.set(format!(
            "num_experts_per_tok {topk} is past n_routed_experts {experts}"
        ));
        return Err(Error::Layout);
    }
    if hidden % 32 != 0 {
        why.set(format!(
            "hidden_size {hidden} is not a multiple of 32, the quantized experts' group size"
        ));
        return Err(Error::Layout);
    }
    if expert_inter % 32 != 0 {
        why.set(format!(
            "intermediate_size {expert_inter} is not a multiple of 32, the quantized experts' group size"
        ));
        return Err(Error::Layout);
    }
    if let Some(n) = o.get("n_shared_experts") {
        if n.as_u64() != Some(0) {
            why.set("n_shared_experts must be 0: Inkling 2 has routed experts only");
            return Err(Error::Unsupported);
        }
    }
    fixed(o, "q_bias", false, why)?;
    fixed(o, "o_bias", false, why)?;
    fixed(o, "pre_norm_pre_affine", false, why)?;
    fixed(o, "final_norm_pre_affine", false, why)?;
    fixed(o, "use_value_norm_no_gamma", true, why)?;
    fixed(o, "use_gate_bias", true, why)?;
    fixed(o, "tie_word_embeddings", false, why)?;
    if let Some(s) = text(o, "scoring_func") {
        if s != "sigmoid" {
            why.set("scoring_func must be \"sigmoid\"");
            return Err(Error::Unsupported);
        }
    }
    layer_types(o, layers, why)?;
    let loop_ = if o.contains_key("loop_config") {
        let inner = object(o, "loop_config", why)?;
        Some(parse_loop(inner, layers, block, why)?)
    } else {
        None
    };
    Ok(Text {
        hidden,
        layers,
        vocab,
        unpadded_vocab,
        local,
        global,
        window,
        d_rel,
        rel_extent,
        log_floor,
        log_alpha,
        eps,
        qk_clip,
        rel_clip,
        block,
        experts,
        topk,
        expert_inter,
        route_scale,
        gate_cap,
        up_cap,
        logit_cap,
        max_context,
        loop_,
    })
}

fn parse_vision(
    o: &serde_json::Map<String, serde_json::Value>,
    text_hidden: u32,
    why: &mut Why,
) -> Result<Vision, Error> {
    let hidden = int(o, "hidden_size", why)?;
    let layers = int(o, "num_hidden_layers", why)?;
    let heads = int(o, "num_attention_heads", why)?;
    let patch = int(o, "native_patch_size", why)?;
    let merge = int(o, "adapter_merge_size", why)?;
    let grid = int(o, "posemb_grid_size", why)?;
    let proj_hidden = int(o, "projection_hidden_dim", why)?;
    let text_hidden_out = if o.contains_key("text_hidden_size") {
        int(o, "text_hidden_size", why)?
    } else {
        text_hidden
    };
    let ratio = float(o, "mlp_ratio", why)?;
    if ratio != ratio.floor()
        || ratio > 1024.0
        || hidden % heads != 0
        || text_hidden_out != text_hidden
    {
        why.set("vision_config: a whole mlp_ratio of at most 1024, heads that divide the width and text_hidden_size equal to hidden_size");
        return Err(Error::Layout);
    }
    let eps = if o.contains_key("layer_norm_eps") {
        float(o, "layer_norm_eps", why)?
    } else {
        1e-5
    };
    fixed(o, "projector_bias", false, why)?;
    Ok(Vision {
        hidden,
        layers,
        heads,
        patch,
        merge,
        grid,
        mlp_ratio: ratio as u32,
        proj_hidden,
        text_hidden: text_hidden_out,
        eps,
    })
}

fn parse_mtp(
    o: &serde_json::Map<String, serde_json::Value>,
    t: &Text,
    why: &mut Why,
) -> Result<Mtp, Error> {
    let mut m = Mtp {
        layers: int(o, "num_hidden_layers", why)?,
        q_heads: int(o, "num_attention_heads", why)?,
        kv_heads: int(o, "num_key_value_heads", why)?,
        head_dim: int(o, "head_dim", why)?,
        inter: int(o, "intermediate_size", why)?,
        rope_theta: float(o, "rope_theta", why)?,
        window: int(o, "sliding_window_size", why)?,
        block: int(o, "block_size", why)?,
        rank: int(o, "markov_rank", why)?,
        ..Mtp::default()
    };
    let ids = get(o, "local_layer_ids", why)?;
    let taps = get(o, "target_layer_ids", why)?;
    let ids_len = ids.as_array().map_or(0, |a| a.len());
    let taps_len = taps.as_array().map_or(0, |a| a.len());
    let bad = m.layers as usize > m.local.len()
        || m.q_heads % m.kv_heads != 0
        || ids_len == 0 && ids.as_array().is_none()
        || taps_len == 0
        || taps_len > m.taps.len()
        || int(o, "hidden_size", why)? != t.hidden;
    if bad || text(o, "markov_head_type").unwrap_or("") != "rnn_hidden" {
        why.set("mtp_config: a draft head of the backbone's width, with rnn_hidden Markov head and listed layers");
        return Err(Error::Layout);
    }
    for e in ids.as_array().unwrap() {
        match e.as_u64() {
            Some(v) if v < u64::from(m.layers) => m.local[v as usize] = true,
            _ => {
                why.set("mtp_config's local_layer_ids names a layer the head does not have");
                return Err(Error::Layout);
            }
        }
    }
    for e in taps.as_array().unwrap() {
        match e.as_u64() {
            Some(v) if v <= u64::from(t.visit_count()) => {
                m.taps[m.taps_n as usize] = v as u32;
                m.taps_n += 1;
            }
            _ => {
                why.set("mtp_config's target_layer_ids names a layer the backbone does not have");
                return Err(Error::Layout);
            }
        }
    }
    Ok(m)
}

/// Quantization must be ModelOpt NVFP4 or an EXL3 pack
/// (config.zig:404 quantization).
fn quantization(
    o: &serde_json::Map<String, serde_json::Value>,
    small: bool,
    why: &mut Why,
) -> Result<Quant, Error> {
    let Some(v) = o.get("quantization_config") else {
        return Ok(Quant::ModeloptNvfp4);
    };
    let q = match v.as_object() {
        Some(q) => q,
        None => {
            why.set("quantization_config is not an object");
            return Err(Error::Quant);
        }
    };
    let method = text(q, "quant_method").unwrap_or("");
    if method.eq_ignore_ascii_case("exl3") {
        let fmt = text(q, "format").unwrap_or("");
        if fmt == "kortexa-inkling2-exl3-v1" {
            if !small {
                why.set("quantization_config: kortexa-inkling2-exl3-v1 is admitted for Inkling 2 Small only");
                return Err(Error::Quant);
            }
            return Ok(Quant::Exl3KortexaV1);
        }
        if !small
            && (fmt.is_empty() || fmt == "inkling2-mini-exl3-v1" || fmt == "inkling2-mini-exl3-v2")
        {
            return Ok(Quant::Exl3MiniV1);
        }
        if !small {
            why.set("quantization_config: Inkling 2 Mini EXL3 format must be inkling2-mini-exl3-v1 or inkling2-mini-exl3-v2");
            return Err(Error::Quant);
        }
        why.set("quantization_config: EXL3 format must be kortexa-inkling2-exl3-v1");
        return Err(Error::Quant);
    }
    let is_mxfp8 = method.eq_ignore_ascii_case("fp8")
        && text(q, "scale_fmt")
            .unwrap_or("")
            .eq_ignore_ascii_case("ue8m0");
    let ok = is_mxfp8
        || (method.eq_ignore_ascii_case("modelopt")
            && text(q, "quant_algo")
                .unwrap_or("")
                .eq_ignore_ascii_case("NVFP4"));
    if !ok {
        why.set("quantization_config: the loader reads ModelOpt NVFP4 or MXFP8 fp8/ue8m0 experts");
        return Err(Error::Quant);
    }
    // Per-layer NVFP4 vs MXFP8 expert precision is detected from w13_weight
    // tensor dtypes in names.precisions.
    Ok(Quant::ModeloptNvfp4)
}

/// `config.json` as the reference and the checkpoint read it; a refusal is
/// in `why` (config.zig:443 parse).
///
/// # Errors
/// The named refusal.
pub fn parse(json: &[u8], why: &mut Why) -> Result<Config, Error> {
    let doc: serde_json::Value = match serde_json::from_slice(json) {
        Ok(doc) => doc,
        Err(_) => {
            why.set("config.json is not JSON");
            return Err(Error::BadConfig);
        }
    };
    let o = match doc.as_object() {
        Some(o) => o,
        None => {
            why.set("config.json is not an object");
            return Err(Error::BadConfig);
        }
    };
    let arch = o.get("architectures");
    let arch_name = arch
        .and_then(|a| a.as_array())
        .filter(|a| a.len() == 1)
        .and_then(|a| a[0].as_str())
        .unwrap_or("");
    let model_name = text(o, "model_type").unwrap_or("");
    let small = arch_name == "Inkling2ForConditionalGeneration" && model_name == "inkling2";
    let looped =
        arch_name == "Inkling2LoopForConditionalGeneration" && model_name == "inkling2_loop";
    if !small && !looped {
        why.set(
            "not an Inkling 2 checkpoint: Small or Mini model_type and architectures must match",
        );
        return Err(Error::NotInkling2);
    }
    fixed(o, "tie_word_embeddings", false, why)?;
    let quant = quantization(o, small, why)?;
    let t = parse_text(object(o, "text_config", why)?, why)?;
    if looped && t.loop_.is_none() {
        why.set("inkling2_loop requires text_config.loop_config");
        return Err(Error::BadConfig);
    }
    if small && t.loop_.is_some() {
        why.set("loop_config requires the inkling2_loop model and architecture");
        return Err(Error::Unsupported);
    }
    let eos = int(o, "eos_token_id", why)?;
    if eos >= t.vocab {
        why.set(format!(
            "eos_token_id is not a token of the {}-token vocabulary",
            t.vocab
        ));
        return Err(Error::BadConfig);
    }
    let mtp = if o.contains_key("mtp_config") {
        Some(parse_mtp(object(o, "mtp_config", why)?, &t, why)?)
    } else {
        None
    };
    let image_token = if o.contains_key("image_token_id") {
        int(o, "image_token_id", why)?
    } else {
        DEFAULT_IMAGE_TOKEN
    };
    Ok(Config {
        text: t,
        vision: parse_vision(object(o, "vision_config", why)?, t.hidden, why)?,
        mtp,
        eos,
        image_token,
        quant,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: &[u8] = include_bytes!("../tests/fixtures/config.json");
    const TINY: &[u8] = include_bytes!("../tests/fixtures/tiny_config.json");
    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");

    /// Upstream's Small walk (config_test.zig:20): 48 layers, 8 global, 384
    /// experts, 8 per token.
    #[test]
    fn small_parses() {
        let mut why = Why::default();
        let c = parse(REAL, &mut why).unwrap();
        assert_eq!(c.text.hidden, 4608);
        assert_eq!(c.text.layers, 48);
        assert_eq!(c.text.vocab, 201024);
        assert_eq!(c.text.unpadded_vocab, 200058);
        let h = Heads {
            q: 48,
            kv: 8,
            dim: 128,
        };
        assert_eq!((c.text.global, c.text.local), (h, h));
        assert_eq!(c.text.window, 1024);
        assert_eq!(c.text.d_rel, 16);
        assert_eq!(c.text.log_floor, 8192);
        assert_eq!(c.text.block, 6);
        assert_eq!((c.text.experts, c.text.topk), (384, 8));
        assert_eq!(c.text.expert_inter, 2304);
        assert_eq!(c.text.route_scale, 8.0);
        assert_eq!(c.text.logit_cap, 30.0);
        assert_eq!((c.eos, c.image_token), (200006, 200054));
        let global = (0..c.text.layers).filter(|i| is_global(*i)).count();
        assert_eq!(global, 8);
        assert_eq!((c.vision.layers, c.vision.hidden), (23, 1024));
        let m = c.mtp.unwrap();
        assert_eq!((m.layers, m.rank), (5, 256));
        assert_eq!(
            &m.taps[..m.taps_n as usize],
            [5, 11, 17, 23, 29, 35, 41, 48]
        );
        assert_eq!(&m.local[..5], [true, true, false, true, true]);
    }

    /// Upstream's Mini walk (config_test.zig:52): 24 weight layers, 48
    /// visits and four drafter taps.
    #[test]
    fn mini_parses() {
        let mut why = Why::default();
        let c = parse(MINI, &mut why).unwrap();
        assert_eq!(c.text.hidden, 2304);
        assert_eq!(c.text.layers, 24);
        assert_eq!(c.text.visit_count(), 48);
        assert_eq!(
            c.text.global,
            Heads {
                q: 24,
                kv: 8,
                dim: 128
            }
        );
        assert_eq!(c.text.log_floor, 8192);
        assert_eq!((c.text.experts, c.text.expert_inter), (128, 1152));
        assert_eq!(c.text.route_scale, 8.0);
        let l = c.text.loop_.unwrap();
        assert_eq!(
            (l.core_start, l.core_end, l.passes, l.gate_rank),
            (6, 18, 3, 64)
        );
        assert_eq!((c.vision.text_hidden, c.vision.eps), (2304, 1e-5));
        let m = c.mtp.unwrap();
        assert_eq!((m.layers, m.inter), (3, 9216));
        assert_eq!(&m.taps[..m.taps_n as usize], [5, 23, 41, 48]);
        assert_eq!(&m.local[..3], [true, false, true]);
    }

    /// Upstream's tiny-random walk (config_test.zig:87): 12 layers, 96
    /// experts, width 128, no quantization_config.
    #[test]
    fn tiny_parses() {
        let mut why = Why::default();
        let c = parse(TINY, &mut why).unwrap();
        assert_eq!((c.text.hidden, c.text.layers), (128, 12));
        assert_eq!(c.text.experts, 96);
        assert_eq!(c.vision.layers, 4);
        assert_eq!(
            &c.mtp.unwrap().taps[..c.mtp.unwrap().taps_n as usize],
            [5, 12]
        );
        assert_eq!((c.text.extent(0), c.text.extent(5)), (1024, 1024));
        assert_eq!(c.quant, Quant::ModeloptNvfp4);
    }

    /// Upstream's tiny-Mini walk (config_test.zig:99): 18 weight layers, a
    /// 6-layer core, 30 visits and no drafter.
    #[test]
    fn tiny_mini_parses() {
        let mut why = Why::default();
        let c = parse(TINY_MINI, &mut why).unwrap();
        assert_eq!((c.text.hidden, c.text.layers), (256, 18));
        assert_eq!(c.text.visit_count(), 30);
        let h = Heads {
            q: 4,
            kv: 2,
            dim: 128,
        };
        assert_eq!((c.text.global, c.text.local), (h, h));
        assert_eq!(c.text.log_floor, 8192);
        assert_eq!(
            (c.text.experts, c.text.topk, c.text.expert_inter),
            (16, 4, 256)
        );
        assert_eq!((c.text.extent(0), c.text.extent(5)), (128, 256));
        let l = c.text.loop_.unwrap();
        assert_eq!(
            (l.core_start, l.core_end, l.passes, l.gate_rank),
            (6, 12, 3, 64)
        );
        assert_eq!((c.vision.text_hidden, c.vision.layers), (256, 2));
        assert!(c.mtp.is_none());
    }

    /// Upstream's identity and root walks (config_test.zig:123,186): a config
    /// that is not Inkling 2 is refused by name, and the root must be a JSON
    /// object.
    #[test]
    fn the_identity_and_root_are_refused_by_name() {
        let mut why = Why::default();
        let tiny = std::str::from_utf8(TINY).unwrap();
        let other = tiny.replace("\"model_type\": \"inkling2\"", "\"model_type\": \"llama\"");
        assert!(matches!(
            parse(other.as_bytes(), &mut why),
            Err(Error::NotInkling2)
        ));
        assert!(why.text().contains("not an Inkling 2 checkpoint"));
        let arch = tiny.replace("Inkling2ForConditionalGeneration", "Inkling2ForCausalLM");
        assert!(matches!(
            parse(arch.as_bytes(), &mut why),
            Err(Error::NotInkling2)
        ));
        assert!(matches!(parse(b"[]", &mut why), Err(Error::BadConfig)));
        assert_eq!(why.text(), "config.json is not an object");
        assert!(matches!(parse(b"{", &mut why), Err(Error::BadConfig)));
        assert_eq!(why.text(), "config.json is not JSON");
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::*;
    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    fn refused(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(MINI).unwrap();
        assert_eq!(text.matches(from).count(), 1);
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }
    #[test]
    fn the_loop_refusals_are_named() {
        refused("\"is_varloop\": false", "\"is_varloop\": true", "is_varloop must be false");
        refused("\"core_start\": 6", "\"core_start\": 0", "must start after layer 0");
        refused("\"core_start\": 6", "\"core_start\": 7", "multiples of the 6-layer");
        refused("\"core_end\": 18", "\"core_end\": 24", "multiples of the 6-layer");
        refused("\"core_end\": 18,", "\"core_end\": 30,", "fit inside the 24 physical layers");
        refused("Inkling2LoopForConditionalGeneration", "Inkling2ForConditionalGeneration", "model_type and architectures must match");
        refused("\"model_type\": \"inkling2_loop\"", "\"model_type\": \"inkling2\"", "model_type and architectures must match");
    }
}

#[cfg(test)]
mod more_refusal_tests {
    use super::*;

    #[test]
    fn the_vision_key_is_named() {
        let tiny = include_bytes!("../tests/fixtures/tiny_config.json");
        let text = std::str::from_utf8(tiny).unwrap();
        let edited = text.replace("\"vision_config\"", "\"vision_cfg\"");
        let mut why = Why::default();
        assert!(parse(edited.as_bytes(), &mut why).is_err());
        assert!(why.text().contains("vision_config"));
    }
}

#[cfg(test)]
mod layout_refusal_tests {
    use super::*;

    fn tiny_refused(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(include_bytes!("../tests/fixtures/tiny_config.json")).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    #[test]
    fn the_fixed_keys_are_named() {
        tiny_refused("\"use_value_norm_no_gamma\": true", "\"use_value_norm_no_gamma\": false", "use_value_norm_no_gamma must be true");
    }
}

#[cfg(test)]
mod refusal_more {
    use super::*;

    fn tiny_refused(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(include_bytes!("../tests/fixtures/tiny_config.json")).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    #[test]
    fn the_more_fixed_keys_are_named() {
        tiny_refused("\"n_shared_experts\": 0", "\"n_shared_experts\": 1", "n_shared_experts must be 0");
        tiny_refused("\"sconv_kernel_size\": 4", "\"sconv_kernel_size\": 3", "sconv_kernel_size must be 4");
    }
}

#[cfg(test)]
mod refusal_layers {
    use super::*;

    fn refused(json: &[u8], from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(json).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    const TINY: &[u8] = include_bytes!("../tests/fixtures/tiny_config.json");
    const REAL: &[u8] = include_bytes!("../tests/fixtures/config.json");

    #[test]
    fn the_layer_list_is_the_every_sixth_rule() {
        refused(TINY, "4,\n      6,", "4,\n      5,", "global, repeated or missing layer");
        refused(REAL, "\"n_layers_per_attn_res_block\":", "\"n_layers_per_block\":", "n_layers_per_attn_res_block");
    }
}

#[cfg(test)]
mod refusal_geometry {
    use super::*;

    fn tiny(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(include_bytes!("../tests/fixtures/tiny_config.json")).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    #[test]
    fn the_expert_geometry_refusals_are_named() {
        tiny("\"hidden_size\": 128,\n    \"num_hidden_layers\": 12", "\"hidden_size\": 100,\n    \"num_hidden_layers\": 12", "hidden_size 100 is not a multiple of 32");
        tiny("\"intermediate_size\": 128,\n    \"mlp_gate_softcap\"", "\"intermediate_size\": 100,\n    \"mlp_gate_softcap\"", "intermediate_size 100 is not a multiple of 32");
    }
}

#[cfg(test)]
mod refusal_mtp {
    use super::*;

    fn tiny(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(include_bytes!("../tests/fixtures/tiny_config.json")).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    #[test]
    fn the_draft_head_refusals_are_named() {
        tiny("\"markov_head_type\": \"rnn_hidden\"", "\"markov_head_type\": \"gru\"", "rnn_hidden Markov head");
        tiny("\"hidden_size\": 128,\n    \"num_hidden_layers\": 5", "\"hidden_size\": 64,\n    \"num_hidden_layers\": 5", "the backbone's width");
    }
}

#[cfg(test)]
mod refusal_vision {
    use super::*;

    fn tiny(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(include_bytes!("../tests/fixtures/tiny_config.json")).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    #[test]
    fn the_vision_tower_refusals_are_named() {
        tiny("\"projector_bias\": false", "\"projector_bias\": true", "projector_bias must be false");
        tiny("\"mlp_ratio\": 4.0", "\"mlp_ratio\": 4.5", "whole mlp_ratio");
        tiny("\"num_attention_heads\": 4,\n    \"mlp_ratio\"", "\"num_attention_heads\": 5,\n    \"mlp_ratio\"", "heads that divide the width");
        tiny("\"text_hidden_size\": 128", "\"text_hidden_size\": 256", "text_hidden_size equal to hidden_size");
    }
}

#[cfg(test)]
mod refusal_blocks {
    use super::*;

    fn tiny(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(include_bytes!("../tests/fixtures/tiny_config.json")).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    #[test]
    fn the_ratio_and_block_refusals_are_named() {
        tiny("\"mlp_ratio\": 4.0", "\"mlp_ratio\": 1e30", "at most 1024");
        tiny("\"mlp_ratio\": 4.0", "\"mlp_ratio\": 1e39", "at most 1024");
        tiny("\"n_layers_per_attn_res_block\": 6", "\"n_layers_per_attn_res_block\": 13", "is past num_hidden_layers");
        tiny("\"n_layers_per_attn_res_block\": 6", "\"n_layers_per_attn_res_block\": 4294967295", "is past num_hidden_layers");
    }
}

#[cfg(test)]
mod refusal_attn {
    use super::*;

    fn tiny(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(include_bytes!("../tests/fixtures/tiny_config.json")).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    #[test]
    fn the_attention_widths_are_named() {
        tiny("\"head_dim\": 128,\n    \"d_rel\"", "\"head_dim\": 64,\n    \"d_rel\"", "head_dim 64 is not 128");
        tiny("\"swa_head_dim\": 128", "\"swa_head_dim\": 256", "swa_head_dim 256 is not 128");
        tiny("\"d_rel\": 16", "\"d_rel\": 32", "d_rel 32 is not 16");
    }
}

#[cfg(test)]
mod refusal_misc {
    use super::*;

    fn tiny(from: &str, to: &str, says: &str) {
        let text = std::str::from_utf8(include_bytes!("../tests/fixtures/tiny_config.json")).unwrap();
        let mut why = Why::default();
        assert!(parse(text.replace(from, to).as_bytes(), &mut why).is_err());
        assert!(why.text().contains(says), "{}", why.text());
    }

    #[test]
    fn the_misc_refusals_are_named() {
        tiny("\"use_gate_bias\": true,\n    \"tie_word_embeddings\"", "\"use_gate_bias\": true,\n    \"scoring_func\": \"softmax\",\n    \"tie_word_embeddings\"", "scoring_func must be");
        tiny("\"hidden_size\": 128,\n    \"num_hidden_layers\": 12", "\"hidden_size\": 128,\n    \"num_hidden_layers\": 129", "129 layers: the plan tables hold 128");
        tiny("\"model_type\": \"inkling2\",", "\"model_type\": \"inkling2\",\n  \"quantization_config\": 5,", "quantization_config is not an object");
    }
}

#[cfg(test)]
mod refusal_exl3 {
    use super::*;

    const FROM: &str = "  \"quantization_config\": {\n    \"quant_method\": \"modelopt\",\n    \"quant_algo\": \"NVFP4\"\n  }";
    const REAL: &[u8] = include_bytes!("../tests/fixtures/config.json");
    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY: &[u8] = include_bytes!("../tests/fixtures/tiny_config.json");

    /// Upstream: `config_test.zig:197`.
    #[test]
    fn the_small_exl3_format_is_accepted_on_small_and_refused_on_mini_or_other_formats() {
        let to = "  \"quantization_config\": {\n    \"quant_method\": \"exl3\",\n    \"format\": \"kortexa-inkling2-exl3-v1\"\n  }";
        let real = std::str::from_utf8(REAL).unwrap();
        let edited = real.replace(FROM, to);
        assert_ne!(edited, real);
        let mut why = Why::default();
        let c = parse(edited.as_bytes(), &mut why).unwrap();
        assert_eq!(c.quant, Quant::Exl3KortexaV1);
        let unknown = edited.replace("kortexa-inkling2-exl3-v1", "unknown-exl3-v2");
        let mut why = Why::default();
        assert!(matches!(
            parse(unknown.as_bytes(), &mut why),
            Err(Error::Quant)
        ));
        assert!(why.text().contains("kortexa-inkling2-exl3-v1"), "{}", why.text());
        let mini = std::str::from_utf8(MINI).unwrap();
        let edited_mini = mini.replace(FROM, to);
        assert_ne!(edited_mini, mini);
        let mut why = Why::default();
        assert!(matches!(
            parse(edited_mini.as_bytes(), &mut why),
            Err(Error::Quant)
        ));
        assert!(why.text().contains("Inkling 2 Small"), "{}", why.text());
    }

    /// Upstream: `config_test.zig:244`.
    #[test]
    fn the_small_mxfp8_fp8_ue8m0_quantization_config_is_accepted_and_non_ue8m0_refused() {
        let tiny = std::str::from_utf8(TINY).unwrap();
        let mxfp8 = tiny.replace(
            "\"model_type\": \"inkling2\",",
            "\"model_type\": \"inkling2\",\n  \"quantization_config\": {\"quant_method\": \"fp8\", \"scale_fmt\": \"ue8m0\"},",
        );
        assert_ne!(mxfp8, tiny);
        let mut why = Why::default();
        let c = parse(mxfp8.as_bytes(), &mut why).unwrap();
        assert_eq!(c.quant, Quant::ModeloptNvfp4);
        let refused = tiny.replace(
            "\"model_type\": \"inkling2\",",
            "\"model_type\": \"inkling2\",\n  \"quantization_config\": {\"quant_method\": \"fp8\", \"scale_fmt\": \"e4m3\"},",
        );
        assert_ne!(refused, tiny);
        let mut why = Why::default();
        assert!(matches!(
            parse(refused.as_bytes(), &mut why),
            Err(Error::Quant)
        ));
        assert!(
            why.text().contains("ModelOpt NVFP4 or MXFP8"),
            "{}",
            why.text()
        );
    }

    #[test]
    fn the_mini_exl3_formats_parse() {
        let mini = std::str::from_utf8(include_bytes!("../tests/fixtures/mini_config.json")).unwrap();
        for fmt in ["inkling2-mini-exl3-v1", "inkling2-mini-exl3-v2"] {
            let to = format!("  \"quantization_config\": {{\n    \"quant_method\": \"exl3\",\n    \"format\": \"{fmt}\"\n  }}");
            let text = mini.replace(FROM, &to);
            let mut why = Why::default();
            let c = parse(text.as_bytes(), &mut why).unwrap();
            assert_eq!(c.quant, Quant::Exl3MiniV1);
        }
        let bad = "  \"quantization_config\": {\n    \"quant_method\": \"exl3\",\n    \"format\": \"inkling2-mini-exl3-v9\"\n  }";
        let mut why = Why::default();
        assert!(parse(mini.replace(FROM, bad).as_bytes(), &mut why).is_err());
        assert!(why.text().contains("inkling2-mini-exl3-v1 or inkling2-mini-exl3-v2"));
    }
}
