//! Inkling 2 Mini lane execution and snapshot adapter.
//!
//! Port of `zig/src/families/inkling2/loop_backend.zig` (502 lines). The
//! vtable capability shape (notably the absent grammar-constrained first draw)
//! and the token-ring constant are ported. The CUDA `Backend`, `Lane`
//! buffers, `Model` calls and all launches stay a documented GPU/runtime gap.

use crate::loop_engine::MAX_SLOTS;

/// Tokens whose drawn handles stay readable (upstream `loop_backend.zig:15`).
pub const TOKEN_RING: usize = 1024;

/// The backend vtable's presence shape (`loop_backend.zig:362
/// const vtable: be.Backend.VTable`). Optional slots are `None`.
#[derive(Clone, Copy)]
pub struct Vtable {
    pub prefill: bool,
    pub prefill_step: bool,
    pub first: bool,
    pub first_masked: Option<fn()>,
    pub queue: bool,
    pub prepare_features: bool,
    pub features: bool,
    pub prefill_features: bool,
    pub read: bool,
    pub verify: bool,
    pub keep: bool,
    pub draft: bool,
    pub release: bool,
    pub first_row: Option<fn()>,
    pub reports_fill: bool,
    pub max_streams: usize,
}

/// Mini CUDA's backend vtable: no grammar first draw (`first_masked` is null),
/// but it does report fill counts and serves a first-row logprob row
/// (upstream `loop_backend.zig:362-377`).
pub const VTABLE: Vtable = Vtable {
    prefill: true,
    prefill_step: true,
    first: true,
    first_masked: None,
    queue: true,
    prepare_features: true,
    features: true,
    prefill_features: true,
    read: true,
    verify: true,
    keep: true,
    draft: true,
    release: true,
    first_row: Some(|| {}),
    reports_fill: true,
    max_streams: MAX_SLOTS,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `loop_backend.zig:500  test "Mini CUDA offers no grammar first draw: discovery reports no structures, and named tool choices refuse early"`.
    #[test]
    fn mini_cuda_offers_no_grammar_first_draw() {
        let vtable = std::hint::black_box(VTABLE);
        assert!(vtable.first_masked.is_none());
        assert_eq!(MAX_SLOTS, vtable.max_streams);
        assert!(vtable.reports_fill);
    }
}
