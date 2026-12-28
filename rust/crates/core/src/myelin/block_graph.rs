//! Declarative Day-0 Block Graph auto-constructed from any Hugging Face
//! config.json + safetensors keys.
//!
//! Port of `zig/src/core/myelin/block_graph.zig` (467 lines) and its upstream
//! graph test: config parsing into GraphNode/LayerTemplate/FusionPlan IR,
//! index hint scanning, checkpoint directory loading, fusion verification
//! marks and the graph JSON renderer (including the nested ModelProfile).

use super::open_kernels::ModelProfile;
use super::policy::{copy_trunc, write_json_string};

/// `block_graph.zig:7  pub const max_templates`.
pub const MAX_TEMPLATES: usize = 4;
/// `block_graph.zig:8  pub const max_nodes`.
pub const MAX_NODES: usize = 24;
/// `block_graph.zig:9  pub const max_fusions`.
pub const MAX_FUSIONS: usize = 8;

/// `block_graph.zig:11  pub const MixerKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MixerKind {
    Gqa = 0,
    Mla = 1,
    Dsa = 2,
    Gdn = 3,
    Mamba2 = 4,
    ShortConv = 5,
}

impl MixerKind {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            MixerKind::Gqa => "gqa",
            MixerKind::Mla => "mla",
            MixerKind::Dsa => "dsa",
            MixerKind::Gdn => "gdn",
            MixerKind::Mamba2 => "mamba2",
            MixerKind::ShortConv => "short_conv",
        }
    }
}

/// `block_graph.zig:20  pub const PosKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PosKind {
    Rope = 0,
    Mrope = 1,
    Nope = 2,
}

impl PosKind {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            PosKind::Rope => "rope",
            PosKind::Mrope => "mrope",
            PosKind::Nope => "nope",
        }
    }
}

/// `block_graph.zig:21  pub const FfnKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FfnKind {
    DenseSwiglu = 0,
    DenseGeglu = 1,
    MoeSwiglu = 2,
}

impl FfnKind {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            FfnKind::DenseSwiglu => "dense_swiglu",
            FfnKind::DenseGeglu => "dense_geglu",
            FfnKind::MoeSwiglu => "moe_swiglu",
        }
    }
}

/// `block_graph.zig:23  pub const GraphNode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphNode {
    pub id: u16,
    pub name: &'static str,
    pub op: &'static str,
    pub in_dim: u32,
    pub out_dim: u32,
    pub dram_kb: f64,
    pub fusible_with: &'static str,
    pub oracle_kind: &'static str,
}

/// `block_graph.zig:33  pub const FusionPlan`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionPlan {
    pub id: &'static str,
    pub title: &'static str,
    pub ops: &'static str,
    pub dram_saved_kb_per_layer: f64,
    pub layers_applied: u32,
    pub executable_pass: &'static str,
    pub status: &'static str,
    pub verified_gain_pct: f64,
    pub verified_oracle_us: f64,
    pub verified_fused_us: f64,
    pub bit_exact: bool,
}

impl FusionPlan {
    fn new(
        id: &'static str,
        title: &'static str,
        ops: &'static str,
        dram_saved_kb_per_layer: f64,
        layers_applied: u32,
        executable_pass: &'static str,
        status: &'static str,
    ) -> FusionPlan {
        FusionPlan {
            id,
            title,
            ops,
            dram_saved_kb_per_layer,
            layers_applied,
            executable_pass,
            status,
            verified_gain_pct: 0.0,
            verified_oracle_us: 0.0,
            verified_fused_us: 0.0,
            bit_exact: true,
        }
    }
}

/// `block_graph.zig:48  pub const LayerTemplate`.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerTemplate {
    pub name: &'static str,
    pub mixer: MixerKind,
    pub pos: PosKind,
    pub ffn: FfnKind,
    pub layer_count: u32,
    pub nodes: Vec<GraphNode>,
}

/// `block_graph.zig:60  pub const BlockGraph`.
#[derive(Clone, Debug)]
pub struct BlockGraph {
    pub valid: bool,
    pub arch_buf: [u8; 64],
    pub arch_len: u8,
    pub model_type_buf: [u8; 48],
    pub model_type_len: u8,
    pub source_dir_buf: [u8; 192],
    pub source_dir_len: u8,
    pub layers: u32,
    pub hidden: u32,
    pub intermediate: u32,
    pub vocab: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub experts: u32,
    pub active_experts: u32,
    pub quant_bits: u8,
    pub quant_group: u16,
    pub has_safetensors_index: bool,
    pub safetensors_keys: u32,
    pub day0_supported: bool,
    pub day0_coverage_pct: f64,
    pub templates: Vec<LayerTemplate>,
    pub fusions: Vec<FusionPlan>,
}

impl Default for BlockGraph {
    fn default() -> BlockGraph {
        BlockGraph {
            valid: false,
            arch_buf: [0; 64],
            arch_len: 0,
            model_type_buf: [0; 48],
            model_type_len: 0,
            source_dir_buf: [0; 192],
            source_dir_len: 0,
            layers: 0,
            hidden: 0,
            intermediate: 0,
            vocab: 0,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            experts: 0,
            active_experts: 0,
            quant_bits: 16,
            quant_group: 0,
            has_safetensors_index: false,
            safetensors_keys: 0,
            day0_supported: true,
            day0_coverage_pct: 100.0,
            templates: Vec::new(),
            fusions: Vec::new(),
        }
    }
}

impl BlockGraph {
    /// `block_graph.zig:97  pub fn arch`.
    #[must_use]
    pub fn arch(&self) -> &[u8] {
        &self.arch_buf[..usize::from(self.arch_len).min(self.arch_buf.len())]
    }

    /// `block_graph.zig:100  pub fn modelType`.
    #[must_use]
    pub fn model_type(&self) -> &[u8] {
        &self.model_type_buf[..usize::from(self.model_type_len).min(self.model_type_buf.len())]
    }

    /// `block_graph.zig:103  pub fn sourceDir`.
    #[must_use]
    pub fn source_dir(&self) -> &[u8] {
        &self.source_dir_buf[..usize::from(self.source_dir_len).min(self.source_dir_buf.len())]
    }

    /// `block_graph.zig:106  pub fn markFusionVerified`.
    pub fn mark_fusion_verified(
        &mut self,
        pass_id: &str,
        oracle_us: f64,
        fused_us: f64,
        gain_pct: f64,
        exact: bool,
    ) {
        for f in &mut self.fusions {
            if f.id == pass_id || f.executable_pass == pass_id {
                f.status = if exact && gain_pct > 0.0 {
                    "fused_verified"
                } else if exact {
                    "exact_parity"
                } else {
                    "rejected"
                };
                f.verified_oracle_us = oracle_us;
                f.verified_fused_us = fused_us;
                f.verified_gain_pct = gain_pct;
                f.bit_exact = exact;
            }
        }
    }
}

/// Why graph construction failed (`block_graph.zig:113  buildFromCheckpoint`
/// error set plus JSON parse errors).
#[derive(Debug)]
pub enum GraphError {
    EmptyModelDir,
    Io(std::io::Error),
    Json(serde_json::Error),
    InvalidConfig,
}

impl From<std::io::Error> for GraphError {
    fn from(e: std::io::Error) -> GraphError {
        GraphError::Io(e)
    }
}

impl From<serde_json::Error> for GraphError {
    fn from(e: serde_json::Error) -> GraphError {
        GraphError::Json(e)
    }
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphError::EmptyModelDir => f.write_str("empty model dir"),
            GraphError::Io(e) => write!(f, "io error: {e}"),
            GraphError::Json(e) => write!(f, "json error: {e}"),
            GraphError::InvalidConfig => f.write_str("invalid config"),
        }
    }
}

impl std::error::Error for GraphError {}

fn read_limited(path: &std::path::Path, cap: usize) -> std::io::Result<Vec<u8>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() > cap {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file exceeds size limit",
        ));
    }
    Ok(bytes)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct IndexHints {
    keys: u32,
    linear: bool,
    mla: bool,
    moe: bool,
    conv: bool,
}

/// Auto-constructs a universal declarative Block Graph from any Hugging Face
/// checkpoint directory on disk
/// (`block_graph.zig:113  pub fn buildFromCheckpoint`).
pub fn build_from_checkpoint(dir: &str) -> Result<BlockGraph, GraphError> {
    if dir.is_empty() {
        return Err(GraphError::EmptyModelDir);
    }
    let base = std::path::Path::new(dir);
    let cfg_path = base.join("config.json");
    let raw = read_limited(&cfg_path, 4 << 20)?;

    let mut hints = IndexHints::default();
    let mut has_index = false;
    let idx_path = base.join("model.safetensors.index.json");
    if let Ok(idx_raw) = read_limited(&idx_path, 16 << 20) {
        has_index = true;
        hints = scan_index_hints(&idx_raw);
    }

    let raw_text = std::str::from_utf8(&raw).map_err(|_| GraphError::InvalidConfig)?;
    let mut graph = parse_config_to_graph(
        raw_text,
        hints.linear,
        hints.mla,
        hints.moe,
        hints.conv,
    )?;
    graph.has_safetensors_index = has_index;
    graph.safetensors_keys = hints.keys;
    copy_trunc(&mut graph.source_dir_buf, &mut graph.source_dir_len, dir.as_bytes());
    Ok(graph)
}

/// Parses config.json text into a declarative Block Graph IR with zero
/// per-family hand-written code
/// (`block_graph.zig:140  pub fn parseConfigToGraph`).
pub fn parse_config_to_graph(
    raw: &str,
    saw_linear_key: bool,
    saw_mla_key: bool,
    saw_moe_key: bool,
    saw_conv_key: bool,
) -> Result<BlockGraph, GraphError> {
    let parsed: serde_json::Value = serde_json::from_str(raw)?;
    let Some(root) = parsed.as_object() else {
        return Err(GraphError::InvalidConfig);
    };
    let tc = match root.get("text_config") {
        Some(v) if v.is_object() => v.as_object().expect("checked object"),
        _ => root,
    };

    let mut g = BlockGraph {
        valid: true,
        ..BlockGraph::default()
    };
    let mtype = get_str(root, "model_type")
        .or_else(|| get_str(tc, "model_type"))
        .unwrap_or("transformer");
    copy_trunc(&mut g.model_type_buf, &mut g.model_type_len, mtype.as_bytes());
    let arch_str = first_arch(root)
        .or_else(|| first_arch(tc))
        .unwrap_or(mtype);
    copy_trunc(&mut g.arch_buf, &mut g.arch_len, arch_str.as_bytes());

    g.layers = get_u32(tc, "num_hidden_layers")
        .or_else(|| get_u32(root, "num_hidden_layers"))
        .unwrap_or(32);
    g.hidden = get_u32(tc, "hidden_size")
        .or_else(|| get_u32(root, "hidden_size"))
        .unwrap_or(4096);
    g.intermediate = get_u32(tc, "intermediate_size")
        .or_else(|| get_u32(root, "intermediate_size"))
        .unwrap_or_else(|| g.hidden.saturating_mul(3));
    g.vocab = get_u32(tc, "vocab_size")
        .or_else(|| get_u32(root, "vocab_size"))
        .unwrap_or(128000);
    g.heads = get_u32(tc, "num_attention_heads")
        .or_else(|| get_u32(root, "num_attention_heads"))
        .unwrap_or(32);
    g.kv_heads = get_u32(tc, "num_key_value_heads")
        .or_else(|| get_u32(root, "num_key_value_heads"))
        .unwrap_or(g.heads);
    g.head_dim = get_u32(tc, "head_dim")
        .or_else(|| get_u32(root, "head_dim"))
        .unwrap_or_else(|| g.hidden.checked_div(g.heads).unwrap_or(128));
    g.experts = get_u32(tc, "num_local_experts")
        .or_else(|| get_u32(tc, "n_routed_experts"))
        .or_else(|| get_u32(tc, "num_experts"))
        .unwrap_or(if saw_moe_key { 8 } else { 0 });
    g.active_experts = get_u32(tc, "num_experts_per_tok")
        .or_else(|| get_u32(tc, "num_selected_experts"))
        .unwrap_or(if g.experts > 0 { 2 } else { 0 });

    if let Some(qv) = root.get("quantization").or_else(|| root.get("quantization_config")) {
        if let Some(qobj) = qv.as_object() {
            g.quant_bits = get_u32(qobj, "bits").unwrap_or(4) as u8;
            g.quant_group = get_u32(qobj, "group_size").unwrap_or(64) as u16;
        }
    }

    let pos: PosKind = if tc.contains_key("mrope_section") || root.contains_key("mrope_section") {
        PosKind::Mrope
    } else if tc.contains_key("no_rope_layer_interval") {
        PosKind::Nope
    } else {
        PosKind::Rope
    };

    let act = get_str(tc, "hidden_act").unwrap_or("silu");
    let ffn: FfnKind = if g.experts > 0 || saw_moe_key {
        FfnKind::MoeSwiglu
    } else if act.contains("gelu") {
        FfnKind::DenseGeglu
    } else {
        FfnKind::DenseSwiglu
    };

    let has_mla =
        saw_mla_key || tc.contains_key("kv_lora_rank") || tc.contains_key("q_lora_rank");
    let has_dsa = tc.contains_key("index_n_heads") || tc.contains_key("indexer_heads");
    let primary_attn: MixerKind = if has_dsa {
        MixerKind::Dsa
    } else if has_mla {
        MixerKind::Mla
    } else {
        MixerKind::Gqa
    };

    let mut gdn_layers: u32 = 0;
    let mut attn_layers: u32 = 0;
    let mut conv_layers: u32 = 0;
    let mut mamba_layers: u32 = 0;

    if let Some(ltv) = tc.get("layer_types").or_else(|| root.get("layer_types")) {
        if let Some(items) = ltv.as_array() {
            for it in items {
                let Some(s) = it.as_str() else { continue };
                if s.contains("linear") || s.contains("gdn") {
                    gdn_layers += 1;
                } else if s.contains("conv") {
                    conv_layers += 1;
                } else if s.contains("mamba") || s.contains("ssm") {
                    mamba_layers += 1;
                } else {
                    attn_layers += 1;
                }
            }
            if gdn_layers + attn_layers + conv_layers + mamba_layers > 0 {
                g.layers = gdn_layers + attn_layers + conv_layers + mamba_layers;
            }
        }
    } else if saw_linear_key || tc.contains_key("full_attention_interval") {
        let iv = get_u32(tc, "full_attention_interval").unwrap_or(4);
        attn_layers = g.layers.checked_div(iv).unwrap_or(g.layers);
        gdn_layers = g.layers.saturating_sub(attn_layers);
    } else if saw_conv_key || mtype.contains("lfm") {
        attn_layers = (g.layers / 3).max(1);
        conv_layers = g.layers.saturating_sub(attn_layers);
    } else {
        attn_layers = g.layers;
    }

    if gdn_layers > 0 {
        append_template(
            &mut g,
            "Gated DeltaNet Block",
            MixerKind::Gdn,
            pos,
            ffn,
            gdn_layers,
        );
    }
    if mamba_layers > 0 {
        append_template(
            &mut g,
            "Mamba-2 SSM Block",
            MixerKind::Mamba2,
            pos,
            ffn,
            mamba_layers,
        );
    }
    if conv_layers > 0 {
        append_template(
            &mut g,
            "ShortConv Hybrid Block",
            MixerKind::ShortConv,
            pos,
            ffn,
            conv_layers,
        );
    }
    if attn_layers > 0 {
        let name = if primary_attn == MixerKind::Mla {
            "MLA Attention Block"
        } else if primary_attn == MixerKind::Dsa {
            "DSA Sparse Attention Block"
        } else {
            "GQA Attention Block"
        };
        append_template(&mut g, name, primary_attn, pos, ffn, attn_layers);
    }

    build_fusion_plans(&mut g, gdn_layers, attn_layers);
    Ok(g)
}

#[allow(clippy::too_many_arguments, reason = "mirrors upstream addNode signature")]
fn add_node(
    tpl: &mut LayerTemplate,
    id: u16,
    name: &'static str,
    op: &'static str,
    in_dim: u32,
    out_dim: u32,
    dram_kb: f64,
    fuse: &'static str,
    oracle: &'static str,
) {
    if tpl.nodes.len() >= MAX_NODES {
        return;
    }
    tpl.nodes.push(GraphNode {
        id,
        name,
        op,
        in_dim,
        out_dim,
        dram_kb,
        fusible_with: fuse,
        oracle_kind: oracle,
    });
}

#[allow(clippy::too_many_arguments, reason = "mirrors upstream appendTemplate signature")]
fn append_template(
    g: &mut BlockGraph,
    name: &'static str,
    mixer: MixerKind,
    pos: PosKind,
    ffn: FfnKind,
    count: u32,
) {
    if g.templates.len() >= MAX_TEMPLATES {
        return;
    }
    let mut tpl = LayerTemplate {
        name,
        mixer,
        pos,
        ffn,
        layer_count: count,
        nodes: Vec::new(),
    };
    let h = g.hidden;
    let inter = g.intermediate;
    let h_kb = f64::from(h) * 2.0 / 1024.0;
    let inter_kb = f64::from(inter) * 2.0 / 1024.0;
    add_node(
        &mut tpl,
        1,
        "input_norm",
        "add_rms_norm",
        h,
        h,
        h_kb * 3.0,
        "xsum_prep",
        "open_norm_xs",
    );
    add_node(
        &mut tpl,
        2,
        "xsum_in",
        "xsum_prep",
        h,
        h / 64,
        h_kb,
        "input_norm",
        "open_xsum",
    );
    match mixer {
        MixerKind::Gdn => {
            add_node(
                &mut tpl,
                3,
                "gdn_qkv",
                "qkv_proj",
                h,
                h * 2,
                h_kb * 3.0,
                "input_norm",
                "matmul",
            );
            add_node(
                &mut tpl,
                4,
                "gdn_pre",
                "conv1d_silu_l2",
                h * 2,
                h * 2,
                h_kb * 4.0,
                "gdn_scan",
                "deltanet",
            );
            add_node(
                &mut tpl,
                5,
                "gdn_scan",
                "gdn_recurrence",
                h,
                h,
                h_kb * 2.0,
                "gdn_gate",
                "deltanet",
            );
            add_node(
                &mut tpl,
                6,
                "gdn_out",
                "o_proj",
                h,
                h,
                h_kb * 2.0,
                "post_norm",
                "matmul",
            );
        }
        MixerKind::Mamba2 => {
            add_node(
                &mut tpl,
                3,
                "ssm_in",
                "qkv_proj",
                h,
                h * 2,
                h_kb * 3.0,
                "ssm_scan",
                "matmul",
            );
            add_node(
                &mut tpl,
                4,
                "ssm_scan",
                "mamba2_ssd",
                h,
                h,
                h_kb * 2.0,
                "ssm_out",
                "ssm",
            );
            add_node(
                &mut tpl,
                5,
                "ssm_out",
                "o_proj",
                h,
                h,
                h_kb * 2.0,
                "post_norm",
                "matmul",
            );
        }
        MixerKind::ShortConv => {
            add_node(
                &mut tpl,
                3,
                "conv_in",
                "qkv_proj",
                h,
                h * 2,
                h_kb * 3.0,
                "short_conv",
                "matmul",
            );
            add_node(
                &mut tpl,
                4,
                "short_conv",
                "gated_conv1d",
                h,
                h,
                h_kb * 2.0,
                "conv_out",
                "conv",
            );
            add_node(
                &mut tpl,
                5,
                "conv_out",
                "o_proj",
                h,
                h,
                h_kb * 2.0,
                "post_norm",
                "matmul",
            );
        }
        MixerKind::Gqa | MixerKind::Mla | MixerKind::Dsa => {
            let hd = g.heads * g.head_dim;
            add_node(
                &mut tpl,
                3,
                "attn_qkv",
                "qkv_proj",
                h,
                hd,
                h_kb * 3.0,
                "rope_apply",
                "matmul",
            );
            add_node(
                &mut tpl,
                4,
                "pos_embed",
                pos.tag(),
                hd,
                hd,
                h_kb * 2.0,
                "attn_core",
                "pos",
            );
            add_node(
                &mut tpl,
                5,
                "attn_core",
                mixer.tag(),
                hd,
                hd,
                h_kb * 2.0,
                "attn_out",
                "attention",
            );
            add_node(
                &mut tpl,
                6,
                "attn_out",
                "o_proj",
                hd,
                h,
                h_kb * 2.0,
                "post_norm",
                "matmul",
            );
        }
    }
    add_node(
        &mut tpl,
        7,
        "post_norm",
        "add_rms_norm",
        h,
        h,
        h_kb * 3.0,
        "gate_up_proj",
        "open_norm_xs",
    );
    if ffn == FfnKind::MoeSwiglu {
        add_node(
            &mut tpl,
            8,
            "moe_gate",
            "moe_route",
            h,
            g.experts,
            h_kb,
            "moe_experts",
            "moe",
        );
        add_node(
            &mut tpl,
            9,
            "moe_ffn",
            "moe_experts",
            h,
            h,
            inter_kb * 2.0,
            "",
            "moe",
        );
    } else {
        add_node(
            &mut tpl,
            8,
            "mlp_gate_up",
            "gate_up_proj",
            h,
            inter * 2,
            inter_kb * 2.0,
            "mlp_act",
            "matmul",
        );
        add_node(
            &mut tpl,
            9,
            "mlp_act",
            if ffn == FfnKind::DenseGeglu {
                "gelu_mul_xs"
            } else {
                "silu_mul_xs"
            },
            inter * 2,
            inter,
            inter_kb * 3.0,
            "mlp_down",
            "open_mlp_xs",
        );
        add_node(
            &mut tpl,
            10,
            "mlp_down",
            "down_proj",
            inter,
            h,
            inter_kb + h_kb,
            "next_input_norm",
            "matmul",
        );
    }
    g.templates.push(tpl);
}

fn push_fusion(g: &mut BlockGraph, f: FusionPlan) {
    if g.fusions.len() >= MAX_FUSIONS {
        return;
    }
    g.fusions.push(f);
}

fn build_fusion_plans(g: &mut BlockGraph, gdn_layers: u32, attn_layers: u32) {
    let h_kb = f64::from(g.hidden) * 2.0 / 1024.0;
    let inter_kb = f64::from(g.intermediate) * 2.0 / 1024.0;
    let layers = g.layers;
    push_fusion(
        g,
        FusionPlan::new(
            "fuse_add_norm_xs",
            "Fused Residual + RMSNorm + Group Sums",
            "residual_add + rms_norm + xsum_prep",
            h_kb * 4.0,
            layers * 2,
            "fuse_add_norm_xs",
            "ready",
        ),
    );
    if g.experts == 0 {
        push_fusion(
            g,
            FusionPlan::new(
                "fuse_silu_mul_xs",
                "Fused SwiGLU Activation + Group Sums",
                "silu(gate) * up + xsum_prep",
                inter_kb * 2.0,
                layers,
                "fuse_silu_mul_xs",
                "ready",
            ),
        );
    }
    push_fusion(
        g,
        FusionPlan::new(
            "fuse_norm_quant_gemm",
            "In-SRAM RMSNorm -> Q4/Q8 NAX Projection",
            "rms_norm + inline_xsum + tf_lane_reg",
            h_kb * 2.5,
            layers * 2,
            "inline_sums_matmul",
            "tier1_active",
        ),
    );
    if gdn_layers > 0 {
        push_fusion(
            g,
            FusionPlan::new(
                "fuse_gdn_pre_conv",
                "Single-Pass DeltaNet Conv1D + SiLU + L2 + Decay Gate",
                "conv1d + silu + l2_norm + decay_beta",
                h_kb * 6.0,
                gdn_layers,
                "gdn_pre_fused",
                "kernel_active",
            ),
        );
    }
    if attn_layers > 0 {
        push_fusion(
            g,
            FusionPlan::new(
                "fuse_rope_kv_write",
                "Fused QK-Norm + RoPE/M-RoPE + Paged KV Write",
                "qk_norm + rope + paged_kv_store",
                h_kb * 3.0,
                attn_layers,
                "attn_prepare_fused",
                "kernel_active",
            ),
        );
    }
}

/// `block_graph.zig:344  pub fn renderGraphJson`.
#[must_use]
pub fn render_graph_json(g: &BlockGraph, mp: &ModelProfile) -> String {
    let mut o = String::new();
    o.push_str(&format!(
        "{{\"valid\":{},\"day0_supported\":{},\"day0_coverage_pct\":{:.1},\"arch\":",
        g.valid, g.day0_supported, g.day0_coverage_pct
    ));
    write_json_string(&mut o, g.arch());
    o.push_str(",\"model_type\":");
    write_json_string(&mut o, g.model_type());
    o.push_str(",\"source_dir\":");
    write_json_string(&mut o, g.source_dir());
    o.push_str(&format!(
        ",\"layers\":{},\"hidden\":{},\"intermediate\":{},\"vocab\":{},\"heads\":{},\"kv_heads\":{},\"head_dim\":{},\"experts\":{},\"active_experts\":{},\"quant_bits\":{},\"quant_group\":{},\"safetensors_indexed\":{},\"safetensors_keys\":{}",
        g.layers,
        g.hidden,
        g.intermediate,
        g.vocab,
        g.heads,
        g.kv_heads,
        g.head_dim,
        g.experts,
        g.active_experts,
        g.quant_bits,
        g.quant_group,
        g.has_safetensors_index,
        g.safetensors_keys
    ));
    o.push_str(",\"inherited_capabilities\":[\"paged_kv\",\"continuous_batching\",\"myelin_0ulp_sandbox\",\"witness_proof\",\"living_weights\",\"hive_pckg\"]");
    o.push_str(",\"templates\":[");
    for (ti, tpl) in g.templates.iter().enumerate() {
        if ti > 0 {
            o.push(',');
        }
        o.push_str("{\"name\":");
        write_json_string(&mut o, tpl.name.as_bytes());
        o.push_str(&format!(
            ",\"mixer\":\"{}\",\"pos\":\"{}\",\"ffn\":\"{}\",\"layer_count\":{},\"nodes\":[",
            tpl.mixer.tag(),
            tpl.pos.tag(),
            tpl.ffn.tag(),
            tpl.layer_count
        ));
        for (ni, nd) in tpl.nodes.iter().enumerate() {
            if ni > 0 {
                o.push(',');
            }
            o.push_str(&format!(
                "{{\"id\":{},\"name\":\"{}\",\"op\":\"{}\",\"in\":{},\"out\":{},\"dram_kb\":{:.1},\"fusible_with\":\"{}\",\"oracle\":\"{}\"}}",
                nd.id,
                nd.name,
                nd.op,
                nd.in_dim,
                nd.out_dim,
                nd.dram_kb,
                nd.fusible_with,
                nd.oracle_kind
            ));
        }
        o.push_str("]}");
    }
    o.push_str("],\"fusions\":[");
    for (fi, f) in g.fusions.iter().enumerate() {
        if fi > 0 {
            o.push(',');
        }
        o.push_str(&format!("{{\"id\":\"{}\",\"title\":", f.id));
        write_json_string(&mut o, f.title.as_bytes());
        o.push_str(",\"ops\":");
        write_json_string(&mut o, f.ops.as_bytes());
        o.push_str(&format!(
            ",\"dram_saved_kb_per_layer\":{:.1},\"dram_saved_mb_per_tok\":{:.2},\"layers_applied\":{},\"executable_pass\":\"{}\",\"status\":\"{}\",\"verified_oracle_us\":{:.2},\"verified_fused_us\":{:.2},\"verified_gain_pct\":{:.2},\"bit_exact\":{}}}",
            f.dram_saved_kb_per_layer,
            f.dram_saved_kb_per_layer * f64::from(f.layers_applied) / 1024.0,
            f.layers_applied,
            f.executable_pass,
            f.status,
            f.verified_oracle_us,
            f.verified_fused_us,
            f.verified_gain_pct,
            f.bit_exact
        ));
    }
    o.push_str("],\"model_profile\":");
    o.push_str(&mp.write_json());
    o.push('}');
    o
}

fn has_sub(hay: &[u8], needle: &str) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle.as_bytes())
}

fn scan_index_hints(raw: &[u8]) -> IndexHints {
    let mut hints = IndexHints {
        keys: raw.iter().filter(|&&b| b == b'\n').count() as u32,
        ..IndexHints::default()
    };
    if has_sub(raw, "linear_attn") || has_sub(raw, "A_log") {
        hints.linear = true;
    }
    if has_sub(raw, "kv_a_proj_with_mqa") || has_sub(raw, "kv_b_proj") {
        hints.mla = true;
    }
    if has_sub(raw, ".experts.") || has_sub(raw, "block_sparse_moe") {
        hints.moe = true;
    }
    if has_sub(raw, "short_conv") {
        hints.conv = true;
    }
    hints
}

fn get_str<'a>(obj: &'a serde_json::Map<String, serde_json::Value>, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(serde_json::Value::as_str)
}

fn first_arch(obj: &serde_json::Map<String, serde_json::Value>) -> Option<&str> {
    let v = obj.get("architectures")?;
    let arr = v.as_array()?;
    arr.first()?.as_str()
}

fn get_u32(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<u32> {
    let v = obj.get(key)?;
    let n = v.as_u64()?;
    u32::try_from(n).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `block_graph.zig:440` test "auto-constructs declarative block
    /// graph from Qwen3.8 hybrid and Llama dense configs".
    #[test]
    fn auto_constructs_block_graph_from_qwen_hybrid_and_llama_dense_configs() {
        let qwen_cfg = r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5",
"quantization":{"bits":4,"group_size":64},
"text_config":{"hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
"num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"full_attention_interval":4}}"#;
        let g = parse_config_to_graph(qwen_cfg, true, false, false, false).unwrap();
        assert_eq!(64, g.layers);
        assert_eq!(2, g.templates.len());
        assert_eq!(MixerKind::Gdn, g.templates[0].mixer);
        assert_eq!(48, g.templates[0].layer_count);
        assert_eq!(MixerKind::Gqa, g.templates[1].mixer);
        assert_eq!(16, g.templates[1].layer_count);
        assert!(g.fusions.len() >= 4);

        let llama_cfg = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":4096,
"intermediate_size":14336,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8}"#;
        let lg = parse_config_to_graph(llama_cfg, false, false, false, false).unwrap();
        assert_eq!(1, lg.templates.len());
        assert_eq!(MixerKind::Gqa, lg.templates[0].mixer);
        let mp = ModelProfile::default();
        let js_out = render_graph_json(&lg, &mp);
        assert!(js_out.contains("\"LlamaForCausalLM\""));
    }

    /// Port-added: layer_types mixtures, MLA/DSA/moe/geglu/pos variants,
    /// defaults, fusion verification marks, JSON shape and checkpoint directory
    /// loading with index hints and error paths.
    #[test]
    fn block_graph_variants_fusions_json_and_checkpoint_dir() {
        let cfg = r#"{"model_type":"custom","architectures":["CustomForCausalLM"],
"hidden_size":512,"num_hidden_layers":8,"num_attention_heads":8,"head_dim":64,
"mrope_section":[1,2,3],"hidden_act":"gelu_pytorch_tanh",
"layer_types":["linear_attention","mamba","short_conv","full_attention","full_attention","full_attention","full_attention","full_attention"],
"quantization_config":{"bits":8,"group_size":32}}"#;
        let g = parse_config_to_graph(cfg, false, false, false, false).unwrap();
        assert!(g.valid);
        assert_eq!(b"custom", g.model_type());
        assert_eq!(b"CustomForCausalLM", g.arch());
        assert_eq!(8, g.layers);
        assert_eq!(4, g.templates.len());
        assert_eq!(MixerKind::Gdn, g.templates[0].mixer);
        assert_eq!(1, g.templates[0].layer_count);
        assert_eq!(MixerKind::Mamba2, g.templates[1].mixer);
        assert_eq!(9, g.templates[1].nodes.len());
        assert_eq!(MixerKind::ShortConv, g.templates[2].mixer);
        assert_eq!(MixerKind::Gqa, g.templates[3].mixer);
        assert_eq!(PosKind::Mrope, g.templates[0].pos);
        assert_eq!(FfnKind::DenseGeglu, g.templates[0].ffn);
        assert_eq!(8, g.quant_bits);
        assert_eq!(32, g.quant_group);
        assert_eq!(512, g.hidden);
        assert_eq!(1536, g.intermediate);
        assert_eq!(scoped_node(&g, 0, "mlp_act").op, "gelu_mul_xs");
        let attn_node = scoped_node(&g, 3, "attn_core");
        assert_eq!("gqa", attn_node.op);
        assert_eq!("mrope", scoped_node(&g, 3, "pos_embed").op);
        assert_eq!(5, g.fusions.len());

        let mut g = g;
        g.mark_fusion_verified("fuse_add_norm_xs", 10.0, 9.0, 10.0, true);
        assert_eq!("fused_verified", g.fusions[0].status);
        assert_eq!(10.0, g.fusions[0].verified_gain_pct);
        g.mark_fusion_verified("inline_sums_matmul", 10.0, 10.0, 0.0, true);
        assert_eq!("exact_parity", g.fusions[2].status);
        g.mark_fusion_verified("fuse_norm_quant_gemm", 10.0, 11.0, -10.0, false);
        assert_eq!("rejected", g.fusions[2].status);
        assert!(!g.fusions[2].bit_exact);

        let mp = ModelProfile::default();
        let js = render_graph_json(&g, &mp);
        assert!(js.contains("\"safetensors_indexed\":false"));
        assert!(js.contains("\"inherited_capabilities\":["));
        assert!(js.contains("\"templates\":[{\"name\":\"Gated DeltaNet Block\",\"mixer\":\"gdn\""));
        assert!(js.contains("\"dram_saved_mb_per_tok\":"));
        assert!(js.contains("\"model_profile\":{\"sampled\":false"));
        assert!(js.ends_with("}}") || js.ends_with('}'));

        // MLA + DSA + moe + nope
        let mla = parse_config_to_graph(
            r#"{"text_config":{"kv_lora_rank":64,"num_local_experts":16,"no_rope_layer_interval":2},"layer_types":["foo","bar"]}"#,
            false,
            true,
            false,
            false,
        )
        .unwrap();
        assert_eq!(2, mla.layers);
        assert_eq!(1, mla.templates.len());
        assert_eq!(MixerKind::Mla, mla.templates[0].mixer);
        assert_eq!("MLA Attention Block", mla.templates[0].name);
        assert_eq!(PosKind::Nope, mla.templates[0].pos);
        assert_eq!(FfnKind::MoeSwiglu, mla.templates[0].ffn);
        assert_eq!(16, mla.experts);
        assert_eq!(2, mla.active_experts);
        assert_eq!(9, mla.templates[0].nodes.len());
        assert_eq!(3, mla.fusions.len());
        let dsa = parse_config_to_graph(
            r#"{"index_n_heads":8,"text_config":null}"#,
            false,
            false,
            false,
            false,
        );
        assert!(dsa.is_err() || dsa.unwrap().templates[0].mixer == MixerKind::Dsa);

        let conv = parse_config_to_graph(r#"{"model_type":"lfm2"}"#, false, false, false, false)
            .unwrap();
        assert_eq!(32, conv.layers);
        assert_eq!(2, conv.templates.len());
        assert_eq!(MixerKind::ShortConv, conv.templates[0].mixer);
        assert_eq!(22, conv.templates[0].layer_count);
        assert_eq!(MixerKind::Gqa, conv.templates[1].mixer);
        assert_eq!(10, conv.templates[1].layer_count);

        let moe_hint =
            parse_config_to_graph(r#"{"model_type":"m"}"#, false, false, true, false).unwrap();
        assert_eq!(8, moe_hint.experts);
        assert_eq!(FfnKind::MoeSwiglu, moe_hint.templates[0].ffn);

        assert!(matches!(
            parse_config_to_graph("[]", false, false, false, false),
            Err(GraphError::InvalidConfig)
        ));
        assert!(matches!(
            parse_config_to_graph("{", false, false, false, false),
            Err(GraphError::Json(_))
        ));

        // checkpoint directory: config + safetensors index hints + source dir
        let root = std::env::temp_dir().join(format!("tf-block-graph-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let root_text = root.to_string_lossy().into_owned();
        assert!(matches!(
            build_from_checkpoint(""),
            Err(GraphError::EmptyModelDir)
        ));
        assert!(matches!(
            build_from_checkpoint(&root_text),
            Err(GraphError::Io(_))
        ));
        std::fs::write(
            root.join("config.json"),
            r#"{"model_type":"qwen3_5","architectures":["Qwen"],"text_config":{"hidden_size":256,"num_hidden_layers":8}}"#,
        )
        .unwrap();
        std::fs::write(
            root.join("model.safetensors.index.json"),
            "{\n\"a\": \"linear_attn\": 1,\n\"b\": \"kv_b_proj\": 2,\n\"c\": \".experts.\": 3,\n\"d\": \"short_conv\": 4\n}\n",
        )
        .unwrap();
        let cp = build_from_checkpoint(&root_text).unwrap();
        assert!(cp.has_safetensors_index);
        assert_eq!(6, cp.safetensors_keys);
        assert_eq!(root_text.as_bytes(), cp.source_dir());
        assert_eq!(2, cp.templates.len());
        assert_eq!(MixerKind::Gdn, cp.templates[0].mixer);
        assert_eq!(6, cp.templates[0].layer_count);
        assert_eq!(MixerKind::Mla, cp.templates[1].mixer);
        assert_eq!(FfnKind::MoeSwiglu, cp.templates[1].ffn);
        assert_eq!(8, cp.experts);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn scoped_node<'a>(g: &'a BlockGraph, ti: usize, name: &str) -> &'a GraphNode {
        g.templates[ti]
            .nodes
            .iter()
            .find(|n| n.name == name)
            .unwrap()
    }
}
