//! BF16 K64 and unfused K32 prompt receipts from nvcc 13.0 on sm_12x; later
//! compilers remain pending.
//!
//! Port of `zig/src/core/contract/qmmf_prompt_records.zig` (70 lines).
//! Upstream builds the six records through two comptime helpers; the port
//! keeps `usage` as a const fn and writes the records out.

use crate::contract::limits::{CudaLaunch, SMS, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

/// Upstream's `usage`: the first three SMs unmeasured, the last two at `regs`.
const fn usage(regs: u32) -> [Usage; SMS.len()] {
    let mut out = [Usage::DEFAULT; SMS.len()];
    out[3] = Usage {
        regs,
        static_: 0,
        bound: 256,
        ..Usage::DEFAULT
    };
    out[4] = Usage {
        regs,
        static_: 0,
        bound: 256,
        ..Usage::DEFAULT
    };
    out
}

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 prompt 128x128 bf16 unsplit",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 256,
            dynamic: 98432,
            opt_in: true,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: usage(95),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 prompt 128x128 bf16 fused slices",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 256,
            dynamic: 98432,
            opt_in: true,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: usage(255),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 prompt 128x128 fp32 unsplit",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 256,
            dynamic: 98432,
            opt_in: true,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: usage(95),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 prompt 128x128 fp32 fused slices",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 256,
            dynamic: 98432,
            opt_in: true,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: usage(255),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 prompt K32 128x128 bf16 unsplit",
            symbol: "_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 256,
            dynamic: 49152,
            opt_in: true,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: usage(120),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 prompt K32 128x128 fp32 unsplit",
            symbol: "_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 256,
            dynamic: 49152,
            opt_in: true,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: usage(120),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

/// Upstream: `qmmf_prompt_records.zig:42  test "qmmf prompt launch records
/// hold nvcc 13.0's usage on sm_12x, later releases pending"`.
#[test]
fn qmmf_prompt_launch_records_hold_nvcc_13_0s_usage_on_sm_12x_later_releases_pending() {
    use crate::contract::limits::Nvcc;
    use crate::contract::registry;
    use crate::contract::registry_shared_attention::NONE;
    assert_eq!(registry::check_cuda(&RECORDS[0..4], true), 0);
    for r in &RECORDS[0..4] {
        assert_eq!(r.launch.threads, 256);
        assert_eq!(r.launch.dynamic, 98432);
        assert!(r.launch.opt_in && !r.geometry_pending);
        assert!(
            registry::usage_for(
                r,
                Some(Nvcc {
                    major: 13,
                    minor: 0
                })
            )[4]
            .regs
                > 0
        );
        for rel in [
            Nvcc {
                major: 13,
                minor: 2,
            },
            Nvcc {
                major: 13,
                minor: 3,
            },
        ] {
            assert_eq!(registry::usage_for(r, Some(rel)), NONE);
        }
    }
}

/// Upstream: `qmmf_prompt_records.zig:54  test "qmmf prompt K32 records hold
/// nvcc 13.0 usage and keep later compilers pending"`.
#[test]
fn qmmf_prompt_k32_records_hold_nvcc_13_0_usage_and_keep_later_compilers_pending() {
    use crate::contract::limits::Nvcc;
    use crate::contract::registry;
    use crate::contract::registry_shared_attention::NONE;
    for r in &RECORDS[4..] {
        assert_eq!(r.launch.threads, 256);
        assert_eq!(r.launch.dynamic, 49152);
        assert!(r.launch.opt_in && !r.geometry_pending);
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
        let measured = registry::usage_for(
            r,
            Some(Nvcc {
                major: 13,
                minor: 0,
            }),
        );
        for u in &measured[0..3] {
            assert_eq!(u.regs, 0);
        }
        for u in &measured[3..] {
            assert_eq!(u.regs, 120);
            assert_eq!(u.static_, 0);
            assert_eq!(u.bound, 256);
        }
        for release in [
            Nvcc {
                major: 13,
                minor: 2,
            },
            Nvcc {
                major: 13,
                minor: 3,
            },
        ] {
            assert_eq!(registry::usage_for(r, Some(release)), NONE);
        }
    }
}
