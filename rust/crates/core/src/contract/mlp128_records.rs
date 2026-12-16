//! Launch limits for the dense 27B MLP column tile.
//!
//! Port of `zig/src/core/contract/mlp128_records.zig` (14 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "qmm_group MLP128",
        symbol: "_ZN12tf_qmm_group12group_kernelILi64ELi16ELi128ELi1ELi8ELi4ELb0ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfNS_5PartsEiiiii",
        image: "qmm_group",
        threads: 256,
        dynamic: 26880,
        min_sm: 120,
        ..CudaLaunch::DEFAULT
    },
    usage: [
        Usage {
            regs: 0,
            static_: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 0,
            static_: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 0,
            static_: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 54,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 54,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
    ],
    later_pending: true,
    ..CudaRecord::DEFAULT
}];

#[test]
fn mlp128_compiler_receipts_remain_independently_qualified() {
    use crate::contract::limits::Nvcc;
    use crate::contract::registry;
    use crate::contract::registry_shared_attention::NONE;
    let row = RECORDS[0];
    assert_eq!(
        row.usage,
        registry::usage_for(
            &row,
            Some(Nvcc {
                major: 13,
                minor: 0
            })
        )
    );
    assert_eq!(
        row.usage,
        registry::usage_for(
            &row,
            Some(Nvcc {
                major: 13,
                minor: 3
            })
        )
    );
    for compiler in [
        Nvcc {
            major: 13,
            minor: 2,
        },
        Nvcc {
            major: 13,
            minor: 4,
        },
        Nvcc {
            major: 14,
            minor: 0,
        },
    ] {
        assert_eq!(registry::usage_for(&row, Some(compiler)), NONE);
    }
}
