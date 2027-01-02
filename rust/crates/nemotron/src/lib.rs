//! Nemotron-H on CUDA: the family's config, its draft vocabulary, the
//! glue's host math and references, and the kernel launch layers.
//!
//! Port of `zig/src/families/nemotron/cuda.zig` (37 lines) — the root's
//! public surface, grown tranche by tranche. This tranche: the
//! foundation (config, draft ids, glue math and references) and the
//! launch layers (torch ops, Triton dispatch, glue, kernels); the
//! weights/state/engine layers follow.

// The lanes Backend's stream pointers carry their safety contract in the
// trait's docs (tensorfold-lanes/src/lib.rs); this family's backend
// implements it, so the raw-pointer deref lint fires on the port's own
// shape — the qwen35 backend's allowance.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod cuda_prompt_cuts;
pub mod config;
pub mod geo_source;
pub mod xpu_config;
pub mod config_bolt;
pub mod limits;
pub mod config_types;
pub mod hip_admit;
pub mod hip_embedding;
pub mod hip_forward;
pub mod hip_model;
pub mod hip_pages;
pub mod hip_plan;
pub mod hip_round;
pub mod hip_tensors;
pub mod hip_widths;
#[cfg(target_os = "macos")]
pub mod weights;
pub mod cuda_glue;
pub mod cuda_kernels;
pub mod cuda_prompt_grid;
pub mod cuda_sampler;
pub mod cuda_costs;
pub mod cuda_decode;
pub mod cuda_drafts;
pub mod cuda_profile_window;
pub mod cuda_engine;
pub mod cuda_lanes;
pub mod cuda_lanes_fill;
pub mod cuda_lone;
pub mod cuda_native;
pub mod cuda_memory;
pub mod cuda_family_memory;
pub mod pool_after_warmup;
// The prompt-chunk Metal kernels (upstream families/nemotron/prefill_kernels.zig),
#[cfg(target_os = "macos")]
pub mod prefill_kernels;
#[cfg(target_os = "macos")]
pub mod state;
pub mod native_decisions;
pub mod cuda_reuse;
pub mod cuda_mtp;
/// The bound-stream MTP probability policy over lanes::mtp_policy
/// (upstream families/nemotron/cuda_mtp_policy.zig).
pub mod cuda_mtp_policy;
pub mod cuda_omni_slide;
pub mod cuda_train_source;
pub mod cuda_mtp_projection;
pub mod cuda_segments;
pub mod cuda_source;
pub mod cuda_state;
pub mod cuda_wide;
pub mod cuda_dump;
pub mod cuda_forward;
pub mod cuda_weights;
pub mod cuda_worker;
pub mod cuda_torch_ops;
pub mod cuda_triton;
pub mod draft_ids;
pub mod error;
#[cfg(target_os = "macos")]
pub mod encoder;
/// The generated kernels' manifest (upstream kernels/metal/nemotron/kernels.zig).
pub mod kernel_sources;
/// The family's pipelines, compiled at run time (upstream
/// families/nemotron/kernels.zig).
#[cfg(target_os = "macos")]
pub mod kernels;
/// The forward pass over the streams' row segments (upstream
/// families/nemotron/forward.zig) — ported beside its two mutuals
/// (layers, tree): the three pass `Forward` through each other, one
/// tranche.
#[cfg(target_os = "macos")]
pub mod forward;
/// The MTP draft head (upstream families/nemotron/mtp.zig) and its
/// one-pass block's learned inputs (head_block.zig) — over the
/// forward/layers/tree cluster.
#[cfg(target_os = "macos")]
pub mod mtp;
#[cfg(target_os = "macos")]
pub mod head_block;
/// The GPU round's foundations (upstream families/nemotron/
/// round_depth.zig, gpu_round_api.zig, copy_lanes.zig) — the depth
/// rule, the options/result/hooks and the copy rows' pricing; the GPU
/// round and its backend follow.
#[cfg(target_os = "macos")]
pub mod round_depth;
#[cfg(target_os = "macos")]
pub mod gpu_round_api;
#[cfg(target_os = "macos")]
pub mod copy_lanes;
/// The lessons' small dense linear algebra (upstream
/// families/nemotron/subspace.zig).
#[cfg(target_os = "macos")]
pub mod subspace;
/// The prefill kernels' launches (upstream
/// families/nemotron/prefill_launch.zig).
#[cfg(target_os = "macos")]
pub mod prefill_launch;
/// The training kernels as calls (upstream
/// families/nemotron/train_ops.zig).
#[cfg(target_os = "macos")]
pub mod train_ops;
/// Each layer's learned change, a block of ranks a lesson (upstream
/// families/nemotron/adapters.zig).
#[cfg(target_os = "macos")]
pub mod adapters;
/// Output projections lessons changed (upstream
/// families/nemotron/learned.zig).
#[cfg(target_os = "macos")]
pub mod learned;
/// A loaded model: config, checkpoint, weights, pipelines (upstream
/// families/nemotron/model.zig).
#[cfg(target_os = "macos")]
pub mod model;
/// The MTP head drafting a tree of lanes (upstream
/// families/nemotron/head_tree.zig).
#[cfg(target_os = "macos")]
pub mod head_tree;
/// The lane core's Metal backend, its timings and the prompt states
/// (upstream families/nemotron/backend.zig, timing.zig, snapshot.zig)
/// — drafted; the integration pass gates them.
#[cfg(target_os = "macos")]
pub mod backend;
#[cfg(target_os = "macos")]
pub mod timing;
#[cfg(target_os = "macos")]
pub mod snapshot;
/// The lone stream's GPU rounds (upstream
/// families/nemotron/gpu_round.zig).
#[cfg(target_os = "macos")]
pub mod gpu_round;
/// Each kind of layer undone for one sequence (upstream
/// families/nemotron/train_back.zig).
#[cfg(target_os = "macos")]
pub mod train_back;
/// One step of learning in the weights (upstream
/// families/nemotron/train.zig).
#[cfg(target_os = "macos")]
pub mod train;
/// The Sliding Weights learner (upstream families/nemotron/slide.zig).
#[cfg(target_os = "macos")]
pub mod metal_host;
pub mod pocket_clock;
pub mod slide;
#[cfg(target_os = "macos")]
pub mod slide_engine;
/// The learned prompt states (--learn) (upstream
/// families/nemotron/learned_prompts.zig).
#[cfg(target_os = "macos")]
pub mod learned_prompts;
/// A lesson's block chosen at every layer (upstream
/// families/nemotron/choice.zig).
#[cfg(target_os = "macos")]
pub mod choice;
/// The prompt chunks' launches and their mixers (upstream
/// families/nemotron/prefill.zig and prefill_mixers.zig).
#[cfg(target_os = "macos")]
pub mod prefill;
#[cfg(target_os = "macos")]
pub mod prefill_mixers;
#[cfg(target_os = "macos")]
pub mod layers;
#[cfg(target_os = "macos")]
pub mod tree;
#[cfg(target_os = "macos")]
pub mod simd_attention;
pub mod glue_math;
pub mod glue_ref;
pub mod uring;

pub use config::{Config, Kind};
pub use cuda_kernels::{Experts, Kernels, Ops, Plan, QLinear};
pub use error::Error;

// Upstream: `Drafter`/`Head`/`Lanes` (cuda.zig:14-20) arrive with the
// state and engine tranches; `weights` with the loader tranche.
pub mod lora_zero_skip;
pub mod learn_shape;
pub mod living;
pub mod pocket_layout;
pub mod pocket_shards;
pub mod kv_pages;
pub mod memory_adapter;
pub mod train_check;
pub mod train_job;
pub mod xpu_host;
/// The Intel GPU family root (upstream families/nemotron/xpu.zig).
pub mod xpu;
/// The Metal family root index (upstream families/nemotron/nemotron.zig).
#[cfg(all(test, target_os = "macos"))]
pub mod zero_budget_test;
pub mod nemotron;
/// Prompt chunks' routed-expert gather selection (upstream prefill_w.zig).
pub mod prefill_w;
/// Stepped prompt passes: cuts, absorb and cancel (upstream prefill_steps.zig).
pub mod prefill_steps;
/// Pipelined prompt flights: cuts, one-chunk lookahead, landing and forget
/// (upstream prompt_flight.zig).
pub mod prompt_flight;
/// TF_KV_SHARE prompt passes over the store's kept pages (upstream
/// families/nemotron/prompt_pages.zig): the host Pass, with Metal cache
/// resume/mark/keep staying device gaps.
pub mod prompt_pages;
/// Host predicates for decode attention and Bolt's dense head
/// (upstream decode_attention.zig / weights_bolt.zig).
pub mod decode_attention_host;
