//! The backend-neutral Qwen tower tensor map also feeds the HIP sink, which
//! widens BF16 tensors without loss.
//!
//! Upstream: `qwen_hip_weights.zig:2  pub const load = @import("qwen_cuda_weights.zig").load`.

pub use crate::qwen_cuda_weights::load;
