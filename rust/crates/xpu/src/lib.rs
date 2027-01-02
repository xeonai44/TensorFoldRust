// The XPU host layer carries Level Zero handles as raw pointers and the
// upstream close/teardown topology; the documented invariants keep them valid.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

//! TensorFold's Intel XPU host logic (port of `zig/src/xpu`).
//!
//! Upstream's `root.zig` re-exports the Level Zero runtime (`ze`, `context`,
//! `memory`, `stream`, `module`, `launch`, `rt`, `loader`, `pool`, `stop`,
//! `decode`, `kernels`). This port carries the host-visible types, pure
//! checks and tests for each module; the hardware/FFI walks (loader,
//! context/device creation, module/kernel tables, runner forward and probes)
//! remain for the XPU runtime layer.

pub mod attn_round;
pub mod biascorr;
pub mod cand;
pub mod context;
pub mod decode;
pub mod dev;
pub mod device_id;
pub mod dflash2;
pub mod drafter_attention;
pub mod drafter_tree;
pub mod fp64_bias_audit;
pub mod fp64_bias_oracle;
pub mod fp64_fidelity;
pub mod fp64_freeze;
pub mod fp64_gdn;
pub mod fp64_ref;
pub mod launch;
pub mod limits;
pub mod loader;
pub mod logrow;
pub mod memory;
pub mod pool;
pub mod prompt_tail;
pub mod qwen27;
pub mod qwen27_config;
pub mod rope_table;
pub mod safetensors;
pub mod ze;

