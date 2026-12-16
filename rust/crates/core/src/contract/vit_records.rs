//! RADIO's fused epilogue launch, measured with the release fatbins' nvcc.
//!
//! Port of `zig/src/core/contract/vit_records.zig` (18 lines). Upstream's walk
//! also checks the record appears exactly once in `registry.all_cuda`, whose
//! union is unported, so the port pins the fit check.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORD: CudaRecord = CudaRecord {
    launch: CudaLaunch {
        name: "vit tf_vit_bias_act",
        symbol: "tf_vit_bias_act",
        image: "vit",
        threads: 256,
        ..CudaLaunch::DEFAULT
    },
    usage: [
        Usage {
            regs: 15,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 16,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 16,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 14,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 14,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
    ],
    ..CudaRecord::DEFAULT
};

#[test]
fn radio_fused_epilogue_fits_every_sm() {
    use crate::contract::registry;
    assert_eq!(registry::check_cuda(std::slice::from_ref(&RECORD), true), 0);
}
