//! Nemotron's pipelines, compiled at run time from the embedded sources
//! with MLX's custom-kernel options.
//!
//! Port of `zig/src/families/nemotron/kernels.zig` (303 lines) — the name
//! tables, the pipeline index, the source hash (a learned prompt state's
//! identity), the tensor-inline probe with its prebuilt-metallib fallback,
//! and the threaded compile. macOS-gated. The generated kernels ride
//! `kernel_sources`; the fixed sources are the same embedded files
//! upstream's `kernels/metal/sources.zig` carries.

#![cfg(target_os = "macos")]

use tensorfold_core::row_projection;
use tensorfold_core::wyhash::Wyhash;
use tensorfold_metal::library::Library;
use tensorfold_metal::{CompileOptions, Device, Pipeline};

use crate::{error::Error, kernel_sources, prefill_kernels, simd_attention};

/// The glue kernels around the generated ones: embedding, MLX's RMS
/// arithmetic, argmax, layout moves.
///
/// Upstream: `kernels.zig:8  glue_names`.
pub const GLUE_NAMES: [&str; 9] = [
    "tf_embed_q4",
    "tf_rms_mlx",
    "tf_argmax_bf16",
    "tf_kv_write",
    "tf_attn_q",
    "tf_attn_out",
    "tf_copy_rows",
    "tf_copy_u32",
    "tf_coop_combine",
];

/// Tree windows (nemotron_tree.metal): Mamba by parent for every forward,
/// tree attention, compaction, gathers, top-k.
///
/// Upstream: `kernels.zig:11  tree_names`.
pub const TREE_NAMES: [&str; 8] = [
    "tf_tree_conv",
    "tf_tree_scan",
    "tf_tree_tail",
    "tf_tree_merge",
    "tf_kv_compact",
    "tf_gather_rows",
    "tf_topk_probs",
    "tf_lane_tokens",
];

/// A lone stream's GPU-side round (nemotron_round.metal): the verify's
/// arguments, the accept, the stop, a row gather.
///
/// Upstream: `kernels.zig:14  round_names`.
pub const ROUND_NAMES: [&str; 9] = [
    "tf_round_args",
    "tf_round_accept",
    "tf_round_gather",
    "tf_round_root",
    "tf_round_top1",
    "tf_round_copy",
    "tf_round_tail",
    "tf_round_sib",
    "tf_round_attsel",
];

/// The MTP head's fused one-row kernels (nemotron_head.metal).
///
/// Upstream: `kernels.zig:17  head_names`.
pub const HEAD_NAMES: [&str; 2] = ["tf_head_prep", "tf_head_norm"];

/// Keyed draws over the whole vocabulary for rows whose top_k is off or
/// above tf_gpu_sample's 1,024.
///
/// Upstream: `kernels.zig:20  sample_names`.
pub const SAMPLE_NAMES: [&str; 2] = ["tf_sample_full", "tf_sample_full_ids"];

/// Learning in the weights (train.metal, train_mixers.metal): the low-rank
/// change, Adam, and each layer's backward.
///
/// Upstream: `kernels.zig:23-24  train_names, mixer_names`.
pub const TRAIN_NAMES: [&str; 25] = [
    "tf_train_head_t",
    "tf_train_softmax",
    "tf_train_dequant_t",
    "tf_train_narrow",
    "tf_train_add",
    "tf_train_experts_part",
    "tf_train_experts_sum",
    "tf_train_rms_back",
    "tf_train_lora_in",
    "tf_train_gate",
    "tf_train_project",
    "tf_train_lora_out",
    "tf_train_lora_db",
    "tf_train_lora_dxa",
    "tf_train_lora_dx",
    "tf_train_sketch",
    "tf_train_relu2_back",
    "tf_train_pairs_in",
    "tf_train_pairs_out",
    "tf_train_adam",
    "tf_train_zero",
    "tf_train_widen",
    "tf_residual",
    "tf_train_route_back",
    "tf_train_rest_back",
];
pub const MIXER_NAMES: [&str; 9] = [
    "tf_train_dt",
    "tf_train_ssm_fwd",
    "tf_train_ssm_back",
    "tf_train_ssm_bc",
    "tf_train_gate_back",
    "tf_train_conv_back",
    "tf_train_dt_back",
    "tf_train_attn_q",
    "tf_train_attn_kv",
];

/// Routed experts taking an expert's member rows two or four at a time
/// (nemotron_experts.metal).
///
/// Upstream: `kernels.zig:27  rows_names`.
pub const ROWS_NAMES: [&str; 6] = [
    "tf_xup_rows2",
    "tf_xdown_rows2",
    "tf_xup_rows4",
    "tf_xdown_rows4",
    "tf_xup_w3",
    "tf_xdown_w3",
];

/// Routed-expert kernels at other (rows a simdgroup, simdgroups a
/// threadgroup): each row's arithmetic is unchanged.
///
/// Upstream: `kernels.zig:30  geometries`.
pub const GEOMETRIES: [[usize; 2]; 6] = [[2, 2], [8, 2], [4, 4], [8, 4], [4, 1], [2, 4]];

/// Upstream: `kernels.zig:32-34  geoName`.
fn geo_name(which: &str, g: [usize; 2]) -> String {
    format!("tf_x{which}_{}_{}", g[0], g[1])
}

/// Upstream builds these at comptime (`kernels.zig:36-43  geo_names`): the
/// up geometries then the down ones.
pub const GEO_NAMES: [&str; 12] = [
    "tf_xup_2_2",
    "tf_xup_8_2",
    "tf_xup_4_4",
    "tf_xup_8_4",
    "tf_xup_4_1",
    "tf_xup_2_4",
    "tf_xdown_2_2",
    "tf_xdown_8_2",
    "tf_xdown_4_4",
    "tf_xdown_8_4",
    "tf_xdown_4_1",
    "tf_xdown_2_4",
];

/// Upstream: `kernels.zig:45-48  generated` (unreachable on a bad key).
fn generated(key: &str) -> &'static kernel_sources::Kernel {
    kernel_sources::ALL
        .iter()
        .find(|k| k.key == key)
        .unwrap_or_else(|| panic!("no generated kernel {key}"))
}

/// The generated expert source with explicit instantiations at each
/// geometry (template args after RPS, SG).
///
/// Upstream: `kernels.zig:51-59  geoSource`.
fn geo_source(key: &str, which: &str, head: &str, tail: &str) -> String {
    let k = generated(key);
    let f = k.function;
    let mut text = k.source.to_string();
    for g in GEOMETRIES {
        let args = format!("<{head}, {}, {}{tail}>", g[0], g[1]);
        let name = geo_name(which, g);
        text.push_str(&format!(
            "\ntemplate [[host_name(\"{name}\")]] [[kernel]] decltype({f}{args}) {f}{args};"
        ));
    }
    text.push('\n');
    text
}

/// The fixed sources upstream embeds (`kernels/metal/sources.zig:10-25`).
const GLUE: &str = include_str!("../../../kernels/metal/nemotron_glue.metal");
const EXPERTS: &str = include_str!("../../../kernels/metal/nemotron_experts.metal");
const TREE: &str = include_str!("../../../kernels/metal/nemotron_tree.metal");
const ROUND: &str = include_str!("../../../kernels/metal/nemotron_round.metal");
const HEAD: &str = include_str!("../../../kernels/metal/nemotron_head.metal");
const SAMPLE: &str = include_str!("../../../kernels/metal/nemotron_sample.metal");
const TRAIN: &str = include_str!("../../../kernels/metal/train.metal");
const TRAIN_MIXERS: &str = include_str!("../../../kernels/metal/train_mixers.metal");
/// Upstream: `kernels/metal/sources.zig` `nax` — the prefill files' shared
/// header, hashed for the source hash though the decode sources never
/// include it.
const NAX_H: &str = include_str!("../../../kernels/metal/nax.h");
const CORE_ROW_PROJECTION: &str =
    include_str!("../../../kernels/metal/core/row_projection.metal");

/// The packed kernels' prebuilt metallib, built ahead of time by build.rs
/// (upstream embeds it from build.zig's `nemotron_packed_metallib`).
/// Empty: the build had no Metal toolchain and the load refuses only when
/// the probe refuses too.
const PACKED_METALLIB: &[u8] = include_bytes!(env!("TF_NEMOTRON_PACKED_PATH"));

/// Slot offsets (upstream computes them inline in `index`/`keyOf`).
const N_GENERATED: usize = kernel_sources::ALL.len();
const GLUE_BASE: usize = N_GENERATED;
const GEO_BASE: usize = GLUE_BASE + GLUE_NAMES.len();
const ROWS_BASE: usize = GEO_BASE + GEO_NAMES.len();
const TREE_BASE: usize = ROWS_BASE + ROWS_NAMES.len();
const ROUND_BASE: usize = TREE_BASE + TREE_NAMES.len();
const HEAD_BASE: usize = ROUND_BASE + ROUND_NAMES.len();
const SAMPLE_BASE: usize = HEAD_BASE + HEAD_NAMES.len();
const TRAIN_BASE: usize = SAMPLE_BASE + SAMPLE_NAMES.len();
const MIXER_BASE: usize = TRAIN_BASE + TRAIN_NAMES.len();

/// The whole pipeline set.
///
/// Upstream: `kernels.zig:64  total`.
pub const TOTAL: usize = MIXER_BASE + MIXER_NAMES.len();

/// A pipeline index's kernel key (generated) or function name (glue).
///
/// Upstream: `kernels.zig:67-84  keyOf`.
pub fn key_of(i: usize) -> &'static str {
    let mut i = i;
    if i < N_GENERATED {
        return kernel_sources::ALL[i].key;
    }
    i -= N_GENERATED;
    if i < GLUE_NAMES.len() {
        return GLUE_NAMES[i];
    }
    i -= GLUE_NAMES.len();
    if i < GEO_NAMES.len() {
        return GEO_NAMES[i];
    }
    i -= GEO_NAMES.len();
    if i < ROWS_NAMES.len() {
        return ROWS_NAMES[i];
    }
    i -= ROWS_NAMES.len();
    if i < TREE_NAMES.len() {
        return TREE_NAMES[i];
    }
    i -= TREE_NAMES.len();
    if i < ROUND_NAMES.len() {
        return ROUND_NAMES[i];
    }
    i -= ROUND_NAMES.len();
    if i < HEAD_NAMES.len() {
        return HEAD_NAMES[i];
    }
    i -= HEAD_NAMES.len();
    if i < SAMPLE_NAMES.len() {
        return SAMPLE_NAMES[i];
    }
    i -= SAMPLE_NAMES.len();
    if i < TRAIN_NAMES.len() {
        return TRAIN_NAMES[i];
    }
    i -= TRAIN_NAMES.len();
    if i < MIXER_NAMES.len() {
        return MIXER_NAMES[i];
    }
    // upstream reads past mixer_names would be undefined; the port refuses
    panic!("no Nemotron kernel at pipeline index {i}");
}

/// Every source the pipelines compile from and the prebuilt library,
/// hashed: a learned prompt state's identity.
///
/// Upstream: `kernels.zig:87-93  sourceHash` — the generated sources, the
/// six fixed decode files, nax.h, the core's row projection and the packed
/// metallib, then the prefill files. (The train sources ride the
/// pipelines but upstream's list does not hash them; the port keeps that
/// shape byte for byte.)
pub fn source_hash() -> u64 {
    let mut h = Wyhash::init(0x6e);
    for k in &kernel_sources::ALL {
        h.update(k.source.as_bytes());
    }
    for s in [GLUE, EXPERTS, TREE, ROUND, HEAD, SAMPLE, NAX_H, CORE_ROW_PROJECTION] {
        h.update(s.as_bytes());
    }
    h.update(PACKED_METALLIB);
    for (_, text) in prefill_kernels::FILES {
        h.update(text.as_bytes());
    }
    h.final_()
}

/// The pipeline set (upstream `kernels.zig:95-124  Kernels`): every
/// pipeline in slot order, and the core's row projections on chips
/// without tensor units.
pub struct Kernels {
    pub pipelines: Vec<Pipeline>,
    pub rows: Option<row_projection::Pipelines>,
}

impl Kernels {
    /// The pipeline of a generated kernel (by its generator key) or a glue
    /// kernel (by function name).
    ///
    /// Upstream: `kernels.zig:100-102  get` — comptime keys, a
    /// `@compileError` on an unknown one; the port panics.
    pub fn get(&self, key: &str) -> &Pipeline {
        &self.pipelines[index(key)]
    }

    /// A generated kernel whose Metal function name starts with `prefix`
    /// (fixture checks look kernels up by name).
    ///
    /// Upstream: `kernels.zig:105-110  byPrefix`.
    pub fn by_prefix(&self, prefix: &str) -> Option<&Pipeline> {
        kernel_sources::ALL
            .iter()
            .position(|k| k.function.starts_with(prefix))
            .map(|i| &self.pipelines[i])
    }

    /// A glue kernel by function name.
    ///
    /// Upstream: `kernels.zig:113-118  glue`.
    pub fn glue(&self, name: &str) -> Option<&Pipeline> {
        GLUE_NAMES
            .iter()
            .position(|n| *n == name)
            .map(|i| &self.pipelines[GLUE_BASE + i])
    }
}

/// A key's pipeline index: the manifest's order, then the fixed sources in
/// load order.
///
/// Upstream: `kernels.zig:126-139  index` — comptime, `@compileError` on
/// an unknown key.
fn index(key: &str) -> usize {
    if let Some(i) = kernel_sources::ALL.iter().position(|k| k.key == key) {
        return i;
    }
    if let Some(i) = GLUE_NAMES.iter().position(|n| *n == key) {
        return GLUE_BASE + i;
    }
    if let Some(i) = GEO_NAMES.iter().position(|n| *n == key) {
        return GEO_BASE + i;
    }
    if let Some(i) = ROWS_NAMES.iter().position(|n| *n == key) {
        return ROWS_BASE + i;
    }
    if let Some(i) = TREE_NAMES.iter().position(|n| *n == key) {
        return TREE_BASE + i;
    }
    if let Some(i) = ROUND_NAMES.iter().position(|n| *n == key) {
        return ROUND_BASE + i;
    }
    if let Some(i) = HEAD_NAMES.iter().position(|n| *n == key) {
        return HEAD_BASE + i;
    }
    if let Some(i) = SAMPLE_NAMES.iter().position(|n| *n == key) {
        return SAMPLE_BASE + i;
    }
    if let Some(i) = TRAIN_NAMES.iter().position(|n| *n == key) {
        return TRAIN_BASE + i;
    }
    if let Some(i) = MIXER_NAMES.iter().position(|n| *n == key) {
        return MIXER_BASE + i;
    }
    panic!("no Nemotron kernel {key}");
}

/// One library and its pipelines, compiled on a worker thread (each run
/// under its own autorelease pool).
///
/// Upstream: `kernels.zig:141-149  Job`.
struct Job<'d> {
    device: &'d Device,
    source: String,
    names: Vec<&'static str>,
    out: Vec<Pipeline>,
    /// The prebuilt metallib for packed sources when the runtime compiler
    /// refuses uint4b_format; the loader owns it.
    prebuilt: Option<&'d Library>,
    failed: Option<String>,
}

impl Job<'_> {
    /// Upstream: `kernels.zig:175-190  compile`.
    fn run(&mut self) {
        objc::rc::autoreleasepool(|| {
            let temp;
            let lib: &Library = match self.prebuilt {
                Some(l) => l,
                None => match Library::from_source(self.device, &self.source, CompileOptions::mlx())
                {
                    Ok(l) => {
                        temp = l;
                        &temp
                    }
                    Err(message) => {
                        self.failed = Some(message);
                        return;
                    }
                },
            };
            for name in &self.names {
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

/// The packed kernels' tensor-inline construct: macOS 26.3's runtime
/// compiler refuses it, the offline one accepts it.
///
/// Upstream: `kernels.zig:152-159  probe_source`.
const PROBE_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void tf_uint4b_probe(device uchar* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> w((device uchar*)out, dextents<int32_t, 2>(4, 8));
  if (i > 8) out[i] = out[i] + 1;
}
"#;

/// Whether this runtime compiler accepts the packed kernels' sources: one
/// probe, compiled now.
///
/// Upstream: `kernels.zig:162-168  tensorInlineOk`.
pub fn tensor_inline_ok(device: &Device) -> bool {
    objc::rc::autoreleasepool(|| {
        Library::from_source(device, PROBE_SOURCE, CompileOptions::mlx()).is_ok()
    })
}

/// Whether a source is one of the packed kernels the prebuilt metallib
/// carries.
///
/// Upstream: `kernels.zig:171-173  usesPacked`.
fn uses_packed(source: &str) -> bool {
    source.contains("uint4b_format")
}

/// Compile every source on worker threads, one library each as MLX does;
/// refused packed kernels use the metallib.
///
/// Upstream: `kernels.zig:193-256  load`.
pub fn load(device: &Device) -> Result<Kernels, Error> {
    let mut prebuilt = None;
    if !tensor_inline_ok(device) {
        if PACKED_METALLIB.is_empty() {
            return Err(Error::PrebuiltMetallibMissing);
        }
        prebuilt = Some(Library::from_bytes(device, PACKED_METALLIB).map_err(Error::Backend)?);
        eprintln!("packed kernels from the prebuilt metallib: this runtime compiler refuses uint4b_format");
    }
    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(kernel_sources::ALL.len() + 10);
    for kernel in &kernel_sources::ALL {
        jobs.push(Job {
            device,
            source: kernel.source.to_string(),
            names: vec![kernel.function],
            out: Vec::with_capacity(1),
            prebuilt: if uses_packed(kernel.source) {
                prebuilt.as_ref()
            } else {
                None
            },
            failed: None,
        });
    }
    // before the M5 the attention partials read their results in the
    // simdgroup-matrix layout (upstream kernels.zig:210-217)
    if !device.tensor_units() {
        for (i, kernel) in kernel_sources::ALL.iter().enumerate() {
            if kernel.key.starts_with("attn_partial") {
                jobs[i].source = simd_attention::rewrite(kernel.source)
                    .map_err(|e| Error::Backend(e.to_string()))?;
            }
        }
    }
    jobs.push(Job {
        // glue
        device,
        source: GLUE.to_string(),
        names: GLUE_NAMES.to_vec(),
        out: Vec::with_capacity(GLUE_NAMES.len()),
        prebuilt: None,
        failed: None,
    });
    jobs.push(Job {
        // the generated expert source instantiated at each geometry
        device,
        source: geo_source("expert_up", "up", "2688, 1856, 64", ", 6"),
        names: GEO_NAMES[..GEOMETRIES.len()].to_vec(),
        out: Vec::with_capacity(GEOMETRIES.len()),
        prebuilt: None,
        failed: None,
    });
    jobs.push(Job {
        // its down projection
        device,
        source: geo_source("expert_down", "down", "1856, 2688, 64", ""),
        names: GEO_NAMES[GEOMETRIES.len()..].to_vec(),
        out: Vec::with_capacity(GEOMETRIES.len()),
        prebuilt: None,
        failed: None,
    });
    jobs.push(Job {
        // the rows-at-a-time experts
        device,
        source: EXPERTS.to_string(),
        names: ROWS_NAMES.to_vec(),
        out: Vec::with_capacity(ROWS_NAMES.len()),
        prebuilt: None,
        failed: None,
    });
    // before the M5 the tree tail reads tensor-op results in the
    // simdgroup-matrix layout, like the rewritten attention (upstream
    // kernels.zig:226-228)
    let tree_source = if device.tensor_units() {
        TREE.to_string()
    } else {
        format!("#define TF_SIMD_LAYOUT 1\n{TREE}")
    };
    jobs.push(Job {
        // the tree windows
        device,
        source: tree_source,
        names: TREE_NAMES.to_vec(),
        out: Vec::with_capacity(TREE_NAMES.len()),
        prebuilt: None,
        failed: None,
    });
    jobs.push(Job {
        // a lone stream's GPU-side round
        device,
        source: ROUND.to_string(),
        names: ROUND_NAMES.to_vec(),
        out: Vec::with_capacity(ROUND_NAMES.len()),
        prebuilt: None,
        failed: None,
    });
    jobs.push(Job {
        // the MTP head's one-row kernels
        device,
        source: HEAD.to_string(),
        names: HEAD_NAMES.to_vec(),
        out: Vec::with_capacity(HEAD_NAMES.len()),
        prebuilt: None,
        failed: None,
    });
    jobs.push(Job {
        // the full-vocabulary draws
        device,
        source: SAMPLE.to_string(),
        names: SAMPLE_NAMES.to_vec(),
        out: Vec::with_capacity(SAMPLE_NAMES.len()),
        prebuilt: None,
        failed: None,
    });
    jobs.push(Job {
        // the low-rank change, Adam, each layer's backward
        device,
        source: TRAIN.to_string(),
        names: TRAIN_NAMES.to_vec(),
        out: Vec::with_capacity(TRAIN_NAMES.len()),
        prebuilt: None,
        failed: None,
    });
    jobs.push(Job {
        // the mixers' backward
        device,
        source: TRAIN_MIXERS.to_string(),
        names: MIXER_NAMES.to_vec(),
        out: Vec::with_capacity(MIXER_NAMES.len()),
        prebuilt: None,
        failed: None,
    });

    // ten spawned workers and the calling thread, upstream's shape
    // (upstream kernels.zig:238-252 hands jobs out of an atomic counter)
    let chunk = jobs.len().div_ceil(11);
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

    // the flat pipeline set in slot order: the generated kernels, then the
    // fixed sources in the job order above (upstream's `k.pipelines`
    // slices, laid end to end)
    let mut pipelines = Vec::with_capacity(TOTAL);
    for job in &mut jobs {
        pipelines.append(&mut job.out);
    }
    assert_eq!(TOTAL, pipelines.len(), "the compiled pipelines and the index differ");

    let mut k = Kernels {
        pipelines,
        rows: None,
    };
    if !device.tensor_units() {
        k.rows = Some(
            row_projection::Pipelines::load(device)
                .map_err(|e| Error::KernelCompile(e.to_string()))?,
        );
    }
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own pure gate: every slot's key maps back to its slot,
    /// no name repeats, and the geo names are the comptime print
    /// (upstream's geoName over the geometry table).
    #[test]
    fn the_pipeline_indices_round_trip() {
        assert_eq!(158, TOTAL);
        let mut seen = std::collections::HashSet::new();
        for i in 0..TOTAL {
            let key = key_of(i);
            assert!(seen.insert(key), "duplicate kernel key {key}");
            assert_eq!(i, index(key));
        }
        for (i, g) in GEOMETRIES.iter().enumerate() {
            assert_eq!(format!("tf_xup_{}_{}", g[0], g[1]), GEO_NAMES[i]);
            assert_eq!(
                format!("tf_xdown_{}_{}", g[0], g[1]),
                GEO_NAMES[GEOMETRIES.len() + i]
            );
        }
    }

    /// Upstream: `kernels.zig:272-281` — the packed selection flags
    /// exactly the generated sources with uint4b_format.
    #[test]
    fn the_packed_selection_flags_exactly_the_generated_sources_with_uint4b_format() {
        let mut packed_count = 0;
        for kernel in &kernel_sources::ALL {
            if uses_packed(kernel.source) {
                packed_count += 1;
                assert!(
                    kernel.key.starts_with("coop") || kernel.key.starts_with("up_relu2"),
                    "{}: packed but not a coop/up_relu2 kernel",
                    kernel.key
                );
            } else {
                assert!(
                    !kernel.key.starts_with("coop") && !kernel.key.starts_with("up_relu2"),
                    "{}: a coop/up_relu2 kernel the packed selection misses",
                    kernel.key
                );
            }
        }
        assert!(packed_count >= 30, "only {packed_count} packed kernels"); // the generator's coop and up_relu2 families
    }

    /// Upstream: `kernels.zig:258-270` — the full-vocabulary sampler
    /// compiles at this macOS's Metal language with 1,024 threads a row.
    #[test]
    fn the_full_vocabulary_sampler_compiles_at_1024_threads_a_row() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the sampler test skips");
            return;
        };
        let device = gpu.device();
        objc::rc::autoreleasepool(|| {
            let lib = Library::from_source(device, SAMPLE, CompileOptions::mlx())
                .expect("the sampler source compiles");
            for name in SAMPLE_NAMES {
                let p = lib.pipeline(device, name, false).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(p.max_threads() >= 1024, "{name}: {} threads a row", p.max_threads());
            }
        });
    }

    /// Upstream: `kernels.zig:283-288` — the probe accepts this runtime
    /// compiler, or the prebuilt metallib is present.
    #[test]
    fn the_probe_accepts_this_runtime_compiler_or_the_prebuilt_metallib_is_present() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the probe test skips");
            return;
        };
        if tensor_inline_ok(gpu.device()) {
            return; // the sources compile: no fallback needed here
        }
        assert!(
            !PACKED_METALLIB.is_empty(),
            "no prebuilt metallib: load fails with PrebuiltMetallibMissing"
        );
    }

    /// Upstream: `kernels.zig:290-303` — the prebuilt metallib carries
    /// every packed kernel function.
    #[test]
    fn the_prebuilt_metallib_carries_every_packed_kernel_function() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the packed metallib test skips");
            return;
        };
        if PACKED_METALLIB.is_empty() {
            eprintln!("no prebuilt metallib; the packed metallib test skips");
            return;
        }
        objc::rc::autoreleasepool(|| {
            let lib = Library::from_bytes(gpu.device(), PACKED_METALLIB)
                .expect("the prebuilt metallib opens");
            for kernel in &kernel_sources::ALL {
                if !uses_packed(kernel.source) {
                    continue;
                }
                lib.pipeline(gpu.device(), kernel.function, false)
                    .unwrap_or_else(|e| panic!("{}: {e}", kernel.key));
            }
        });
    }

    /// The port's own live gate: the full set compiles on this GPU — every
    /// pipeline in slot order — and the source hash is deterministic
    /// across loads.
    #[test]
    fn the_full_set_loads_and_the_source_hash_is_deterministic() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the kernels load test skips");
            return;
        };
        let k = load(gpu.device()).expect("the Nemotron pipelines load");
        assert_eq!(TOTAL, k.pipelines.len());
        assert_ne!(0, source_hash());
        assert_eq!(source_hash(), source_hash());
    }
}
