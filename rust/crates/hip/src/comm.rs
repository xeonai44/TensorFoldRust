//! HIP/ROCm tensor-parallel communication (port of `zig/src/hip/comm/`).

pub mod identity;
pub mod link;
pub mod loopback;
pub mod rccl;
