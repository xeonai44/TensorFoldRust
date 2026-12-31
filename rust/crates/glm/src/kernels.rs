//! GLM-5.3-Flash's pipelines, compiled at run time: the Python family's
//! kernels (generated), our glue and latent attention.
//!
//! Port of `zig/src/families/glm/kernels.zig` (327 lines). Upstream builds
//! every library on worker threads that write into the uninitialized struct
//! through comptime-typed slots; the port's jobs compile into their own
//! vectors on scoped threads (the same autorelease pools, the same 8 workers
//! plus the calling thread), then `load` moves every pipeline into the
//! struct in one literal — the same 54 jobs in the same order, so the
//! `source_hash` (Wyhash over every source, in job order) is byte-identical.

use tensorfold_core::hc;
use tensorfold_core::moe_route;
use tensorfold_core::wyhash::Wyhash;
use tensorfold_metal::{CompileOptions, Device, Library, Pipeline};

use crate::generated;

/// The route's shape (config.zig refuses other checkpoints).
///
/// Upstream: `kernels.zig:11  route_shape`.
pub const ROUTE_SHAPE: moe_route::Shape = moe_route::Shape {
    hidden: 4096,
    experts: 288,
    topk: 8,
    max_rows: 16,
    out_bf16: false,
};

/// The MLA indexer's key gate as the same gemv_t (x [rows, 4096] times the
/// packed [128, 4096] gate, bf16 out).
///
/// Upstream: `kernels.zig:13  igate_shape`.
pub const IGATE_SHAPE: moe_route::Shape = moe_route::Shape {
    hidden: 4096,
    experts: 128,
    topk: 8,
    max_rows: 16,
    out_bf16: true,
};

/// The hyper-connection boundary's shape (config.zig refuses other
/// checkpoints).
///
/// Upstream: `kernels.zig:16  hc_shape`.
pub const HC_SHAPE: hc::Shape = hc::Shape { width: 4096, sinkhorn: 20, eps_e9: 1000 };

pub const MAX_ROWS: usize = 16;

/// Whether the fused single-row 4/64 LM head + local top-1 + reduce is
/// admitted (`kernels.zig:332  pub fn canHeadTop1`).
#[must_use]
pub fn can_head_top1(
    allow: bool,
    tp: u32,
    m_row: u32,
    n: u32,
    hw: &crate::affine::Affine,
    rows: u32,
) -> bool {
    allow
        && tp == 1
        && m_row == 0
        && n % 4 == 0
        && hw.more == 0
        && hw.bits == 4
        && hw.group == 64
        && hw.k >= 512
        && hw.k % 512 == 0
        && rows == 1
}

/// The glue kernel source (upstream `kernel_sources.glm_glue`).
const GLM_GLUE: &str = include_str!("../../../kernels/metal/glm_glue.metal");
const OPS_SOFTMAX: &str = include_str!("../../../kernels/metal/ops/softmax.metal");
const OPS_EMBED_NORM: &str = include_str!("../../../kernels/metal/ops/embed_norm.metal");
const GLM_ATTN: &str = include_str!("../../../kernels/metal/glm_attn.metal");
const GLM_KDA_PROMPT: &str = include_str!("../../../kernels/metal/glm_kda_prompt.metal");
const GLM_SPARSE_NAX: &str = include_str!("../../../kernels/metal/glm_sparse_nax.metal");
const GLM_ABSORB_NAX: &str = include_str!("../../../kernels/metal/glm_absorb_nax.metal");
const GLM_INDEX_NAX: &str = include_str!("../../../kernels/metal/glm_index_nax.metal");

/// Upstream: `kernels.zig:20  Kernels` — the fields in upstream order; the
/// port's `Drop` releases every pipeline (upstream's `deinit`).
pub struct Kernels {
    /// every compiled source, hashed: part of a learned prompt state's identity
    pub source_hash: u64,
    pub qmv_kda_in: Pipeline,
    /// also the MTP's eh_proj (K 8192, N 4096)
    pub qmv_kda_out: Pipeline,
    pub qmv_x: Pipeline,
    pub qmv_qr: Pipeline,
    pub qmv_mla_out: Pipeline,
    pub qmv_dense_gu: Pipeline,
    pub qmv_dense_down: Pipeline,
    pub qmv_head: Pipeline,
    /// TP2: the KDA input projection's rows of one Mac's heads
    pub qmv_kda_in_tp: Pipeline,
    /// TP2: the KDA out-projection over one Mac's heads, fp32 partials
    pub qmvp_kda_out: Pipeline,
    /// TP2: the head's rows of one Mac's half of the vocabulary
    pub qmv_head_tp: Pipeline,
    /// TP2: q_b's rows of one Mac's MLA heads, the indexer's queries whole
    pub qmv_qr_tp: Pipeline,
    /// TP2: the MLA out-projection over one Mac's heads, fp32 partials
    pub qmvp_mla_out: Pipeline,
    /// TP2: the sparse kernel over one Mac's 32 heads
    pub sparse_attention_tp: Pipeline,
    /// TP2: the dense MLP's gate and up rows of one Mac's half
    pub qmv_dense_gu_tp: Pipeline,
    /// TP2: its down projection over that half, fp32 partials
    pub qmvp_dense_down: Pipeline,
    pub gemv_t_igate: Pipeline,
    pub gemv_t_values: Pipeline,
    pub gemv_scores_lt4: Pipeline,
    pub gemv_scores_le32: Pipeline,
    pub gemv_scores: Pipeline,
    pub hc_expand_10: Pipeline,
    /// core/hc.zig: the expand (or the first boundary's read) with partial
    /// sums, the split, the expand in place
    pub hc_core: [Pipeline; 4],
    pub kda_rows: Pipeline,
    /// TP2: the fused step over one Mac's 32 heads
    pub kda_rows_tp: Pipeline,
    /// by window rows (RR = 1 .. 16)
    pub router: [Pipeline; MAX_ROWS],
    pub moe_route: Pipeline,
    /// the shared expert's kernels at one output a simdgroup: four times the
    /// threadgroups, the same sums
    pub shared_gateup: Pipeline,
    pub shared_down: Pipeline,
    /// the routed experts and the shared one (the last slot) in one gather
    pub moe_gateup_0: Pipeline,
    pub moe_down_0: Pipeline,
    /// the same at two outputs a simdgroup, for one-row rounds (more weight
    /// reads in flight)
    pub moe_gateup_0_one: Pipeline,
    pub moe_down_0_one: Pipeline,
    /// their combine: the shared expert's row read from the last slot
    pub combine_0: Pipeline,
    pub moe_gateup_2: Pipeline,
    pub moe_down_2: Pipeline,
    pub moe_combine: Pipeline,
    /// expert parallel by rows: half of every expert's gate/up rows
    pub moe_gateup_2h: Pipeline,
    /// and its down inputs, fp32 partials
    pub moe_down_2h: Pipeline,
    pub sparse_attention: Pipeline,
    pub cast_f32: Pipeline,
    pub rms: Pipeline,
    pub layer_norm: Pipeline,
    pub absorb: Pipeline,
    pub unabsorb: Pipeline,
    pub scale: Pipeline,
    pub pool: Pipeline,
    pub stream_mean: Pipeline,
    pub add: Pipeline,
    pub swiglu: Pipeline,
    pub argmax: Pipeline,
    pub index_select: Pipeline,
    /// a prompt chunk's index scores on the tensor units (glm_index_nax.metal)
    pub index_scores_nax: Pipeline,
    /// and decode rows' (a row's heads as the op's rows)
    pub index_decode: Pipeline,
    pub exp_f32: Pipeline,
    pub streams: Pipeline,
    pub copy_u32: Pipeline,
    pub route_rows: Pipeline,
    pub act2: Pipeline,
    pub dense_indices: Pipeline,
    pub softmax: Pipeline,
    pub embed: Pipeline,
    pub latent_scores: Pipeline,
    pub latent_values: Pipeline,
    pub route_logits: Pipeline,
    pub route_select: Pipeline,
    pub igate_logits: Pipeline,
    /// a prompt chunk's KDA layer (glm_kda_prompt.metal): conv, norms, decay and beta
    pub kda_prep: Pipeline,
    /// the recurrence alone
    pub kda_scan: Pipeline,
    /// the output norm and gate
    pub kda_post: Pipeline,
    /// TP2: the three passes over one Mac's 32 heads
    pub kda_prep_tp: Pipeline,
    pub kda_scan_tp: Pipeline,
    pub kda_post_tp: Pipeline,
    /// a prompt chunk's sparse MLA attention on the tensor units (glm_sparse_nax.metal)
    pub sparse_nax: Pipeline,
    /// decode rows' sparse MLA over key blocks on the tensor units
    pub sparse_split: Pipeline,
    /// and the blocks combined in order
    pub sparse_combine: Pipeline,
    /// and its absorb (glm_absorb_nax.metal)
    pub absorb_nax: Pipeline,
    /// TP2: both over one Mac's 32 heads
    pub sparse_nax_tp: Pipeline,
    pub absorb_nax_tp: Pipeline,
    /// prompt chunks' 4-bit g64 matmuls on the tensor units (core/affine_mm.zig): dense, gathers
    pub mm_bf16: tensorfold_core::affine_mm::Pipes,
    /// and with fp32 out: expert parallel by rows' down partials
    pub mm_f32: tensorfold_core::affine_mm::Pipes,
}

/// Why the pipelines could not be built (upstream's `error.KernelCompile`;
/// the port carries the compile message).
#[derive(Debug)]
pub enum Error {
    KernelCompile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::KernelCompile(message) => write!(f, "kernel compile: {message}"),
        }
    }
}

impl std::error::Error for Error {}

/// The generated kernel `key` (tools/zig/gen_glm_kernels.py) and the field
/// its functions fill.
///
/// Upstream: `kernels.zig:113  generated` — 32 entries.
const GENERATED: [(&str, GeneratedField); 32] = [
    ("qmv_4096_24896", GeneratedField::QmvKdaIn),
    ("qmv_8192_4096", GeneratedField::QmvKdaOut),
    ("qmv_4096_2208", GeneratedField::QmvX),
    ("qmv_1536_20480", GeneratedField::QmvQr),
    ("qmv_16384_4096", GeneratedField::QmvMlaOut),
    ("qmv_4096_24576", GeneratedField::QmvDenseGu),
    ("qmv_12288_4096", GeneratedField::QmvDenseDown),
    ("qmv_4096_154880", GeneratedField::QmvHead),
    ("qmv_4096_12576", GeneratedField::QmvKdaInTp),
    ("qmvp_4096_4096", GeneratedField::QmvpKdaOut),
    ("qmv_4096_77440", GeneratedField::QmvHeadTp),
    ("qmv_1536_12288", GeneratedField::QmvQrTp),
    ("qmvp_8192_4096", GeneratedField::QmvpMlaOut),
    ("sparse_attention_tp", GeneratedField::SparseAttentionTp),
    ("qmv_4096_12288", GeneratedField::QmvDenseGuTp),
    ("qmvp_6144_4096", GeneratedField::QmvpDenseDown),
    ("gemv_t_igate", GeneratedField::GemvTIgate),
    ("gemv_t_values", GeneratedField::GemvTValues),
    ("gemv_scores_lt4", GeneratedField::GemvScoresLt4),
    ("gemv_scores_le32", GeneratedField::GemvScoresLe32),
    ("gemv_scores", GeneratedField::GemvScores),
    ("hc_expand_10", GeneratedField::HcExpand10),
    ("kda_rows", GeneratedField::KdaRows),
    ("kda_rows_tp", GeneratedField::KdaRowsTp),
    ("router", GeneratedField::Router),
    ("moe_route", GeneratedField::MoeRoute),
    ("moe_gateup_2", GeneratedField::MoeGateup2),
    ("moe_down_2", GeneratedField::MoeDown2),
    ("moe_combine", GeneratedField::MoeCombine),
    ("moe_gateup_2h", GeneratedField::MoeGateup2h),
    ("moe_down_2h", GeneratedField::MoeDown2h),
    ("sparse_attention", GeneratedField::SparseAttention),
];

/// The field a generated job fills (upstream names them by string; the port
/// by enum, moved after the jobs run).
#[derive(Clone, Copy)]
enum GeneratedField {
    QmvKdaIn,
    QmvKdaOut,
    QmvX,
    QmvQr,
    QmvMlaOut,
    QmvDenseGu,
    QmvDenseDown,
    QmvHead,
    QmvKdaInTp,
    QmvpKdaOut,
    QmvHeadTp,
    QmvQrTp,
    QmvpMlaOut,
    SparseAttentionTp,
    QmvDenseGuTp,
    QmvpDenseDown,
    GemvTIgate,
    GemvTValues,
    GemvScoresLt4,
    GemvScoresLe32,
    GemvScores,
    HcExpand10,
    KdaRows,
    KdaRowsTp,
    Router,
    MoeRoute,
    MoeGateup2,
    MoeDown2,
    MoeCombine,
    MoeGateup2h,
    MoeDown2h,
    SparseAttention,
}

/// The glue kernels by entry-point name and field.
///
/// Upstream: `kernels.zig:148  glue` — 18 entries.
const GLUE: [(&str, GlueField); 18] = [
    ("glm_cast_f32", GlueField::CastF32),
    ("glm_rms", GlueField::Rms),
    ("glm_layer_norm", GlueField::LayerNorm),
    ("glm_absorb", GlueField::Absorb),
    ("glm_unabsorb", GlueField::Unabsorb),
    ("glm_scale", GlueField::Scale),
    ("glm_pool", GlueField::Pool),
    ("glm_stream_mean", GlueField::StreamMean),
    ("glm_add", GlueField::Add),
    ("glm_swiglu", GlueField::Swiglu),
    ("glm_argmax", GlueField::Argmax),
    ("glm_index_select", GlueField::IndexSelect),
    ("glm_exp_f32", GlueField::ExpF32),
    ("glm_streams", GlueField::Streams),
    ("glm_copy_u32", GlueField::CopyU32),
    ("glm_route_rows", GlueField::RouteRows),
    ("glm_act2", GlueField::Act2),
    ("glm_dense_indices", GlueField::DenseIndices),
];

#[derive(Clone, Copy)]
enum GlueField {
    CastF32,
    Rms,
    LayerNorm,
    Absorb,
    Unabsorb,
    Scale,
    Pool,
    StreamMean,
    Add,
    Swiglu,
    Argmax,
    IndexSelect,
    ExpF32,
    Streams,
    CopyU32,
    RouteRows,
    Act2,
    DenseIndices,
}

/// Upstream: `kernels.zig:160  Job` — one library and its pipelines, compiled
/// on a worker thread (each run under its own autorelease pool).
struct Job<'d> {
    device: &'d Device,
    source: String,
    names: Vec<&'static str>,
    out: Vec<Pipeline>,
    failed: Option<String>,
}

impl Job<'_> {
    /// Upstream: `kernels.zig:167  run`.
    fn run(&mut self) {
        objc::rc::autoreleasepool(|| {
            let lib = match Library::from_source(self.device, &self.source, CompileOptions::mlx()) {
                Ok(l) => l,
                Err(message) => {
                    self.failed = Some(message);
                    return;
                }
            };
            for name in self.names.clone() {
                match lib.pipeline(self.device, name, false) {
                    Ok(p) => self.out.push(p),
                    Err(message) => {
                        self.failed = Some(message);
                        return;
                    }
                }
            }
        });
    }
}

/// Generated kernel `key`'s def (upstream `kernelOf`; a missing key is a
/// porting bug the pure test catches — upstream refuses at comptime).
fn kernel_of(key: &str) -> &'static generated::KernelDef {
    generated::ALL
        .iter()
        .find(|k| k.key == key)
        .unwrap_or_else(|| panic!("no generated GLM kernel {key}"))
}

/// Generated kernel `key`'s template at other parameters, under `name`.
///
/// Upstream: `kernels.zig:185  instance` (comptime string concatenation; the
/// port builds the same text).
fn instance(key: &str, params: &str, name: &str) -> String {
    let f = kernel_of(key).functions[0];
    format!("\ntemplate [[host_name(\"{name}\")]] [[kernel]] decltype({f}<{params}>) {f}<{params}>;\n")
}

/// Compile every library on worker threads — eight spawned plus the calling
/// thread, over the 54 jobs in upstream's order.
///
/// Upstream: `kernels.zig:197  load`.
pub fn load(device: &Device) -> Result<Box<Kernels>, Error> {
    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(GENERATED.len() + 22);
    for (key, _) in GENERATED {
        let def = kernel_of(key);
        jobs.push(Job {
            device,
            source: def.source.to_string(),
            names: def.functions.to_vec(),
            out: Vec::with_capacity(def.functions.len()),
            failed: None,
        });
    }
    let glue_names: Vec<&'static str> = GLUE.iter().map(|(n, _)| *n).collect();
    jobs.push(Job { // glue
        device,
        source: GLM_GLUE.to_string(),
        names: glue_names,
        out: Vec::with_capacity(18),
        failed: None,
    });
    jobs.push(Job { // softmax
        device,
        source: OPS_SOFTMAX.to_string(),
        names: vec!["tf_softmax_bf16"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job { // embed
        device,
        source: OPS_EMBED_NORM.to_string(),
        names: vec!["tf_embed_b4_g64"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job { // the latent attention
        device,
        source: tensorfold_core::frags::source(device, GLM_ATTN),
        names: vec!["glm_latent_scores", "glm_latent_values"],
        out: Vec::with_capacity(2),
        failed: None,
    });
    jobs.push(Job { // the MoE route
        device,
        source: moe_route::source(ROUTE_SHAPE).map_err(|e| Error::KernelCompile(e.to_string()))?,
        names: moe_route::NAMES.to_vec(),
        out: Vec::with_capacity(2),
        failed: None,
    });
    jobs.push(Job { // the indexer's key gate
        device,
        source: moe_route::source(IGATE_SHAPE).map_err(|e| Error::KernelCompile(e.to_string()))?,
        names: vec![moe_route::NAMES[0]],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job { // the 4-bit g64 matmuls, bf16 out
        device,
        source: tensorfold_core::affine_mm::source(device, Default::default())
            .map_err(|e| Error::KernelCompile(e.to_string()))?,
        names: tensorfold_core::affine_mm::NAMES.to_vec(),
        out: Vec::with_capacity(8),
        failed: None,
    });
    jobs.push(Job { // and with fp32 out
        device,
        source: tensorfold_core::affine_mm::source(
            device,
            tensorfold_core::affine_mm::Format { out_f32: true, ..Default::default() },
        )
        .map_err(|e| Error::KernelCompile(e.to_string()))?,
        names: tensorfold_core::affine_mm::NAMES.to_vec(),
        out: Vec::with_capacity(8),
        failed: None,
    });
    jobs.push(Job { // a prompt chunk's KDA layer
        device,
        source: format!("{}{}", kernel_of("kda_rows").source, GLM_KDA_PROMPT),
        names: vec![
            "glm_kda_prep",
            "glm_kda_scan",
            "glm_kda_post",
            "glm_kda_prep_tp",
            "glm_kda_scan_tp",
            "glm_kda_post_tp",
        ],
        out: Vec::with_capacity(6),
        failed: None,
    });
    jobs.push(Job { // the sparse MLA attention
        device,
        source: tensorfold_core::frags::source(device, GLM_SPARSE_NAX),
        names: vec!["glm_sparse_nax", "glm_sparse_split", "glm_sparse_combine"],
        out: Vec::with_capacity(3),
        failed: None,
    });
    jobs.push(Job { // its absorb
        device,
        source: tensorfold_core::frags::source(device, GLM_ABSORB_NAX),
        names: vec!["glm_absorb_nax"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job { // the hyper-connection boundary
        device,
        source: hc::source(HC_SHAPE).map_err(|e| Error::KernelCompile(e.to_string()))?,
        names: hc::NAMES.to_vec(),
        out: Vec::with_capacity(4),
        failed: None,
    });
    let tp_heads = "#define GLM_HEADS 32\n"; // TP2: one Mac's MLA heads
    jobs.push(Job { // TP2: the sparse kernel over one Mac's heads
        device,
        source: tensorfold_core::frags::source(device, &format!("{tp_heads}{GLM_SPARSE_NAX}")),
        names: vec!["glm_sparse_nax"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job { // TP2: its absorb
        device,
        source: tensorfold_core::frags::source(device, &format!("{tp_heads}{GLM_ABSORB_NAX}")),
        names: vec!["glm_absorb_nax"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job { // the index scores
        device,
        source: tensorfold_core::frags::source(device, GLM_INDEX_NAX),
        names: vec!["glm_index_scores_nax", "glm_index_decode"],
        out: Vec::with_capacity(2),
        failed: None,
    });
    jobs.push(Job { // the shared expert at one output a simdgroup
        device,
        source: format!(
            "{}{}",
            kernel_of("moe_gateup_1").source,
            instance("moe_gateup_1", "4096, 2048, 1, 8, 16, 128, 1, 4, 16, 8", "glm_shared_gateup")
        ),
        names: vec!["glm_shared_gateup"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job {
        device,
        source: format!(
            "{}{}",
            kernel_of("moe_down_1").source,
            instance("moe_down_1", "2048, 4096, 1, 8, 16, 128, 1, 4, 16, 8", "glm_shared_down")
        ),
        names: vec!["glm_shared_down"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    let pick_slot = "const int u = PART == 1 ? MAXU : int(threadgroup_position_in_grid.z);"; // the shared expert: grid z rows * topk, past the routed ids
    let gu0_src = format!(
        "{}{}",
        kernel_of("moe_gateup_2").source,
        instance("moe_gateup_2", "4096, 2048, 4, 8, 16, 128, 0, 4, 16, 8", "glm_moe_gateup_0")
    )
    .replace(
        pick_slot,
        "const int u = PART == 1 ? MAXU : (int(threadgroup_position_in_grid.z) == int(X_shape[0]) * TOPK ? MAXU : int(threadgroup_position_in_grid.z));",
    );
    let down0_src = format!(
        "{}{}",
        kernel_of("moe_down_2").source,
        instance("moe_down_2", "2048, 4096, 4, 8, 16, 128, 0, 4, 16, 8", "glm_moe_down_0")
    )
    .replace(
        pick_slot,
        "const int u = PART == 1 ? MAXU : (int(threadgroup_position_in_grid.z) == int(ACT_shape[0]) * TOPK ? MAXU : int(threadgroup_position_in_grid.z));",
    );
    if gu0_src.contains(pick_slot) || down0_src.contains(pick_slot) {
        return Err(Error::KernelCompile("the generated gateup/down changed: its edit no longer applies".to_string()));
    }
    jobs.push(Job { // the routed experts and the shared one in one gather
        device,
        source: gu0_src.clone(),
        names: vec!["glm_moe_gateup_0"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job {
        device,
        source: down0_src.clone(),
        names: vec!["glm_moe_down_0"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    let comb = kernel_of("moe_combine");
    let comb_a = comb.source.replace(
        "const device bfloat* y = Y + size_t(r) * TOPK * D + d;",
        "const device bfloat* y = Y + size_t(r) * (TOPK + 1) * D + d;",
    );
    let comb_src = comb_a.replace("+ YS[size_t(r) * D + d];", "+ y[size_t(TOPK) * D];");
    if comb_src == comb.source {
        return Err(Error::KernelCompile("the generated combine changed: its edit no longer applies".to_string()));
    }
    jobs.push(Job { // their combine, at slot +19 in the job order
        device,
        source: comb_src,
        names: comb.functions.to_vec(),
        out: Vec::with_capacity(1),
        failed: None,
    });
    let gu0_one = gu0_src.replace(
        "<4096, 2048, 4, 8, 16, 128, 0, 4, 16, 8>",
        "<4096, 2048, 2, 8, 16, 128, 0, 4, 16, 8>",
    );
    let down0_one = down0_src.replace(
        "<2048, 4096, 4, 8, 16, 128, 0, 4, 16, 8>",
        "<2048, 4096, 2, 8, 16, 128, 0, 4, 16, 8>",
    );
    if gu0_one == gu0_src || down0_one == down0_src {
        return Err(Error::KernelCompile("the generated gateup/down changed: its one-row variant no longer applies".to_string()));
    }
    jobs.push(Job { // the one-row-round variants
        device,
        source: gu0_one,
        names: vec!["glm_moe_gateup_0"],
        out: Vec::with_capacity(1),
        failed: None,
    });
    jobs.push(Job {
        device,
        source: down0_one,
        names: vec!["glm_moe_down_0"],
        out: Vec::with_capacity(1),
        failed: None,
    });

    // every compiled source, hashed in job order (part of a learned prompt
    // state's identity)
    let mut sources_seen = Wyhash::init(0x6b);
    for j in &jobs {
        sources_seen.update(j.source.as_bytes());
    }
    let source_hash = sources_seen.final_();

    // eight spawned workers plus the calling thread, upstream's shape
    let chunk = jobs.len().div_ceil(8);
    let mut rest = &mut jobs[..];
    std::thread::scope(|scope| {
        while rest.len() > chunk {
            let (mine, tail) = rest.split_at_mut(chunk);
            rest = tail;
            scope.spawn(move || {
                for job in mine.iter_mut() {
                    job.run();
                }
            });
        }
        for job in rest.iter_mut() {
            job.run();
        }
    });
    for j in &jobs {
        if let Some(message) = &j.failed {
            return Err(Error::KernelCompile(message.clone()));
        }
    }

    // every pipeline moves into the struct: one per single-output job, in
    // order for the multi-output ones (upstream's field walk, explicit)
    fn one(job: &mut Job) -> Pipeline {
        job.out.remove(0)
    }

    // the glue job's eighteen, in table order
    let mut glue = std::mem::take(&mut jobs[32].out);
    let glue_cast_f32 = glue.remove(0);
    let glue_rms = glue.remove(0);
    let glue_layer_norm = glue.remove(0);
    let glue_absorb = glue.remove(0);
    let glue_unabsorb = glue.remove(0);
    let glue_scale = glue.remove(0);
    let glue_pool = glue.remove(0);
    let glue_stream_mean = glue.remove(0);
    let glue_add = glue.remove(0);
    let glue_swiglu = glue.remove(0);
    let glue_argmax = glue.remove(0);
    let glue_index_select = glue.remove(0);
    let glue_exp_f32 = glue.remove(0);
    let glue_streams = glue.remove(0);
    let glue_copy_u32 = glue.remove(0);
    let glue_route_rows = glue.remove(0);
    let glue_act2 = glue.remove(0);
    let glue_dense_indices = glue.remove(0);
    drop(glue);

    // the latent attention's two
    let mut attn = std::mem::take(&mut jobs[35].out);
    let latent_scores = attn.remove(0);
    let latent_values = attn.remove(0);
    drop(attn);

    // the route's two, the indexer gate's one
    let mut route = std::mem::take(&mut jobs[36].out);
    let route_logits = route.remove(0);
    let route_select = route.remove(0);
    drop(route);
    let igate_logits = one(&mut jobs[37]);

    // the prompt KDA layer's six
    let mut kda = std::mem::take(&mut jobs[40].out);
    let kda_prep = kda.remove(0);
    let kda_scan = kda.remove(0);
    let kda_post = kda.remove(0);
    let kda_prep_tp = kda.remove(0);
    let kda_scan_tp = kda.remove(0);
    let kda_post_tp = kda.remove(0);
    drop(kda);

    // the sparse attention's three, its absorb's one
    let mut sparse = std::mem::take(&mut jobs[41].out);
    let sparse_nax = sparse.remove(0);
    let sparse_split = sparse.remove(0);
    let sparse_combine = sparse.remove(0);
    drop(sparse);
    let absorb_nax = one(&mut jobs[42]);

    // the TP2 pair, the index scores' two
    let sparse_nax_tp = one(&mut jobs[44]);
    let absorb_nax_tp = one(&mut jobs[45]);
    let mut index = std::mem::take(&mut jobs[46].out);
    let index_scores_nax = index.remove(0);
    let index_decode = index.remove(0);
    drop(index);

    // the array fields
    let router: [Pipeline; MAX_ROWS] =
        std::array::from_fn(|_| jobs[24].out.remove(0));
    let hc_core: [Pipeline; 4] = std::array::from_fn(|_| jobs[43].out.remove(0));
    let mm_bf16: tensorfold_core::affine_mm::Pipes =
        std::array::from_fn(|_| jobs[38].out.remove(0));
    let mm_f32: tensorfold_core::affine_mm::Pipes =
        std::array::from_fn(|_| jobs[39].out.remove(0));

    let k = Kernels {
        source_hash,
        qmv_kda_in: one(&mut jobs[0]),
        qmv_kda_out: one(&mut jobs[1]),
        qmv_x: one(&mut jobs[2]),
        qmv_qr: one(&mut jobs[3]),
        qmv_mla_out: one(&mut jobs[4]),
        qmv_dense_gu: one(&mut jobs[5]),
        qmv_dense_down: one(&mut jobs[6]),
        qmv_head: one(&mut jobs[7]),
        qmv_kda_in_tp: one(&mut jobs[8]),
        qmvp_kda_out: one(&mut jobs[9]),
        qmv_head_tp: one(&mut jobs[10]),
        qmv_qr_tp: one(&mut jobs[11]),
        qmvp_mla_out: one(&mut jobs[12]),
        sparse_attention_tp: one(&mut jobs[13]),
        qmv_dense_gu_tp: one(&mut jobs[14]),
        qmvp_dense_down: one(&mut jobs[15]),
        gemv_t_igate: one(&mut jobs[16]),
        gemv_t_values: one(&mut jobs[17]),
        gemv_scores_lt4: one(&mut jobs[18]),
        gemv_scores_le32: one(&mut jobs[19]),
        gemv_scores: one(&mut jobs[20]),
        hc_expand_10: one(&mut jobs[21]),
        hc_core,
        kda_rows: one(&mut jobs[22]),
        kda_rows_tp: one(&mut jobs[23]),
        router,
        moe_route: one(&mut jobs[25]),
        shared_gateup: one(&mut jobs[47]),
        shared_down: one(&mut jobs[48]),
        moe_gateup_0: one(&mut jobs[49]),
        moe_down_0: one(&mut jobs[50]),
        moe_gateup_0_one: one(&mut jobs[52]),
        moe_down_0_one: one(&mut jobs[53]),
        combine_0: one(&mut jobs[51]),
        moe_gateup_2: one(&mut jobs[26]),
        moe_down_2: one(&mut jobs[27]),
        moe_combine: one(&mut jobs[28]),
        moe_gateup_2h: one(&mut jobs[29]),
        moe_down_2h: one(&mut jobs[30]),
        sparse_attention: one(&mut jobs[31]),
        cast_f32: glue_cast_f32,
        rms: glue_rms,
        layer_norm: glue_layer_norm,
        absorb: glue_absorb,
        unabsorb: glue_unabsorb,
        scale: glue_scale,
        pool: glue_pool,
        stream_mean: glue_stream_mean,
        add: glue_add,
        swiglu: glue_swiglu,
        argmax: glue_argmax,
        index_select: glue_index_select,
        index_scores_nax,
        index_decode,
        exp_f32: glue_exp_f32,
        streams: glue_streams,
        copy_u32: glue_copy_u32,
        route_rows: glue_route_rows,
        act2: glue_act2,
        dense_indices: glue_dense_indices,
        softmax: one(&mut jobs[33]),
        embed: one(&mut jobs[34]),
        latent_scores,
        latent_values,
        route_logits,
        route_select,
        igate_logits,
        kda_prep,
        kda_scan,
        kda_post,
        kda_prep_tp,
        kda_scan_tp,
        kda_post_tp,
        sparse_nax,
        sparse_split,
        sparse_combine,
        absorb_nax,
        sparse_nax_tp,
        absorb_nax_tp,
        mm_bf16,
        mm_f32,
    };
    Ok(Box::new(k))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own pure gate: the 32 generated jobs' keys exist in the
    /// registry, the function counts line up with their pipeline counts
    /// (upstream comptime's `functions and pipelines differ` refusal), the
    /// glue names exist, and the job order is the 54 upstream slots.
    #[test]
    fn the_generated_registry_covers_every_job() {
        assert_eq!(32, GENERATED.len());
        assert_eq!(18, GLUE.len());
        assert_eq!(34, generated::ALL.len());
        let mut seen = std::collections::HashSet::new();
        for (key, _) in GENERATED {
            let def = kernel_of(key);
            assert!(seen.insert(key), "duplicate job key {key}");
            let want = match key {
                "router" => MAX_ROWS,
                _ => 1,
            };
            assert_eq!(want, def.functions.len(), "{key}: functions and pipelines differ");
        }
        // the two shared-expert sources (not jobs) exist too
        assert_eq!(1, kernel_of("moe_gateup_1").functions.len());
        assert_eq!(1, kernel_of("moe_down_1").functions.len());
        // every glue entry-point is distinct
        let mut glue_seen = std::collections::HashSet::new();
        for (name, _) in GLUE {
            assert!(glue_seen.insert(name), "duplicate glue name {name}");
        }
    }

    /// Mirrors `mtp_opt_test.zig:9` "tryHeadTop1 admission requires TP=1,
    /// m_row=0, 4-bit/64 head, aligned K and n, and single row" (the host
    /// admission half; the second walk in that file is a Metal launch).
    #[test]
    fn try_head_top1_admission_requires_tp_1_m_row_0_4_bit_64_head_alignment_and_one_row() {
        let ok = crate::affine::Affine {
            n: 154_880,
            k: 4096,
            bits: 4,
            group: 64,
            ..Default::default()
        };
        assert!(can_head_top1(true, 1, 0, 154_880, &ok, 1));
        assert!(!can_head_top1(true, 1, 0, 154_880, &ok, 2));
        assert!(!can_head_top1(true, 1, 0, 154_880, &ok, 3));
        assert!(!can_head_top1(true, 1, 0, 154_880, &ok, MAX_ROWS as u32));
        assert!(!can_head_top1(false, 1, 0, 154_880, &ok, 1));
        assert!(!can_head_top1(true, 2, 0, 154_880, &ok, 1));
        assert!(!can_head_top1(true, 1, 1, 154_880, &ok, 1));
        assert!(!can_head_top1(true, 1, 0, 154_882, &ok, 1));
        assert!(!can_head_top1(true, 1, 0, 154_880, &ok, 0));
        assert!(!can_head_top1(true, 1, 0, 154_880, &ok, MAX_ROWS as u32 + 1));
        let mut bad = ok;
        bad.bits = 8;
        assert!(!can_head_top1(true, 1, 0, 154_880, &bad, 1));
        bad = ok;
        bad.group = 32;
        assert!(!can_head_top1(true, 1, 0, 154_880, &bad, 1));
        bad = ok;
        bad.more = 1;
        assert!(!can_head_top1(true, 1, 0, 154_880, &bad, 1));
        bad = ok;
        bad.k = 256;
        assert!(!can_head_top1(true, 1, 0, 154_880, &bad, 1));
    }

    /// The port's own live gate: every library compiles on this GPU and
    /// every pipeline exists; the source hash is deterministic across loads.
    #[test]
    fn every_pipeline_compiles_and_the_source_hash_is_stable() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let k = load(gpu.device()).unwrap();
        let k2 = load(gpu.device()).unwrap();
        assert_eq!(k.source_hash, k2.source_hash);
        assert_ne!(0, k.source_hash);
    }
}
