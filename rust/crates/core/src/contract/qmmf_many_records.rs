//! Grouped NVFP4 geometry and its registers on the five release SMs,
//! measured by the full kernel contract on a GB10.
//!
//! Port of `zig/src/core/contract/qmmf_many_records.zig` (52 lines).
//! Upstream builds the six records in a comptime loop over the row counts and
//! cluster flag, with `regsFor` supplying each SM's registers; the port writes
//! the expanded table.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf grouped NVFP4 16 rows",
            symbol: "tf_qmmf_many16",
            image: "qmmf",
            threads: 128,
            dynamic: 17408,
            cluster: 1,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 96,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_80
            Usage {
                regs: 96,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_86
            Usage {
                regs: 117,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_89
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_120
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_121
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf grouped NVFP4 16 rows, cluster of 8",
            symbol: "tf_qmmf_many16c",
            image: "qmmf",
            threads: 128,
            dynamic: 17408,
            cluster: 8,
            min_sm: 90,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_80
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_86
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_89
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_120
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_121
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf grouped NVFP4 32 rows",
            symbol: "tf_qmmf_many32",
            image: "qmmf",
            threads: 128,
            dynamic: 25600,
            cluster: 1,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 113,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_80
            Usage {
                regs: 113,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_86
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_89
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_120
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_121
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf grouped NVFP4 32 rows, cluster of 8",
            symbol: "tf_qmmf_many32c",
            image: "qmmf",
            threads: 128,
            dynamic: 25600,
            cluster: 8,
            min_sm: 90,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_80
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_86
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_89
            Usage {
                regs: 65,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_120
            Usage {
                regs: 65,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_121
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf grouped NVFP4 64 rows",
            symbol: "tf_qmmf_many64",
            image: "qmmf",
            threads: 128,
            dynamic: 41984,
            cluster: 1,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 155,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_80
            Usage {
                regs: 155,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_86
            Usage {
                regs: 178,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_89
            Usage {
                regs: 88,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_120
            Usage {
                regs: 88,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_121
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf grouped NVFP4 64 rows, cluster of 8",
            symbol: "tf_qmmf_many64c",
            image: "qmmf",
            threads: 128,
            dynamic: 41984,
            cluster: 8,
            min_sm: 90,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_80
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_86
            Usage {
                regs: 0,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_89
            Usage {
                regs: 88,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_120
            Usage {
                regs: 88,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }, // sm_121
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn grouped_nvfp4_records_keep_each_release_sms_measured_registers() {
    use crate::contract::registry;
    let qmmf_tile = [17408u32, 17408, 25600, 25600, 41984, 41984]; // qmmf.sharedBytes(.fp4, 16 / 32 / 64)
    let sm121 = [56u32, 56, 80, 65, 88, 88];
    for ((record, dynamic), r) in RECORDS.iter().zip(qmmf_tile).zip(sm121) {
        assert_eq!(record.launch.dynamic, dynamic);
        assert_eq!(record.usage[4].regs, r);
        assert_eq!(registry::check_cuda(std::slice::from_ref(record), true), 0);
        // a cluster needs sm_90 on: sm_120 and sm_121 of the five keep records; the plain tiles keep all five
        let kept = if record.launch.cluster > 1 { 2 } else { 5 };
        let n = record.usage.iter().filter(|u| u.regs > 0).count();
        assert_eq!(n, kept);
        for u in record.usage {
            assert_eq!(u.static_, 0);
        }
    }
}
