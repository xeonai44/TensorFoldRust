//! sparse_attention.cu's launch: rows over listed keys, a block a (row, key
//! head), every SM (nvcc 13.0 and 13.2 alike).
//!
//! Port of `zig/src/core/contract/sparse_attention_records.zig` (14 lines).

use crate::contract::limits::{CudaLaunch, SMS, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

/// Upstream's `use`: the launch's one measured record.
const USE: Usage = Usage {
    regs: 168,
    static_: 0,
    bound: 128,
    ..Usage::DEFAULT
};

pub const CUDA: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "sparse attention tf_sparse_attention (up to 16 query heads a key head)",
        symbol: "tf_sparse_attention",
        image: "sparse_attention",
        threads: 128,
        dynamic: 65536,
        opt_in: true,
        ..CudaLaunch::DEFAULT
    },
    usage: [USE; SMS.len()],
    ..CudaRecord::DEFAULT
}];

#[test]
fn sparse_attention_records_the_launch_fits_every_sm_by_its_measured_record() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
