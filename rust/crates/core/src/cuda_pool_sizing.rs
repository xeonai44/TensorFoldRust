//! The pool sizing record: free bytes sampled at different phases.

/// Free bytes are sampled at different phases: before pool allocation,
/// then with the old pool still resident.
///
/// Port of `zig/src/core/cuda_pool_sizing.zig` (12 lines).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaPoolSizing {
    pub estimated_free_bytes: u64,
    pub measured_free_bytes: u64,
    pub final_free_bytes: u64,
    pub reserve_bytes: u64,
    pub growth_room_bytes: u64,
    pub estimated_pages: u64,
    pub measured_pages: u64,
    pub page_bytes: u64,
    pub page_tokens: u32,
}
