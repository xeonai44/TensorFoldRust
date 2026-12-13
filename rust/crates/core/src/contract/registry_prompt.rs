//! Prompt launches whose compiler records are pending or measured.
//!
//! Port of `zig/src/core/contract/exl3_prompt_pending.zig` (28 lines) and
//! `qwen_prompt_stages2_records.zig` (20 lines). The tables are functions
//! because Rust's `Default` is not const.

use super::limits::Usage;
use super::registry_shared_attention::{CudaRecord, NONE};
use crate::contract::limits::CudaLaunch;

/// Shared-id prompt kernels require measured compiler resource records for
/// their current ABI: every usage is pending.
///
/// Upstream: `exl3_prompt_pending.zig:5  pub const records`.
pub fn exl3_prompt_pending() -> [CudaRecord; 10] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_gu",
                symbol: "tf_exl3_prompt_gu",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_down",
                symbol: "tf_exl3_prompt_down",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_gu_k6",
                symbol: "tf_exl3_prompt_gu_k6",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_down_k6",
                symbol: "tf_exl3_prompt_down_k6",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_gu_m4",
                symbol: "tf_exl3_prompt_gu_m4",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_down_m4",
                symbol: "tf_exl3_prompt_down_m4",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_gu_m6",
                symbol: "tf_exl3_prompt_gu_m6",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_down_m6",
                symbol: "tf_exl3_prompt_down_m6",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_gu_m8",
                symbol: "tf_exl3_prompt_gu_m8",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_down_m8",
                symbol: "tf_exl3_prompt_down_m8",
                image: "exl3_experts",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
    ]
}

/// Whether a launch name is one of the EXL3 prompt records.
///
/// Upstream: `exl3_prompt_pending.zig:18  pub fn owns`.
pub fn exl3_prompt_owns(name: &str) -> bool {
    exl3_prompt_pending().iter().any(|r| r.launch.name == name)
}

/// The opt-in two-stage prompt launch with its measured sm121 compiler
/// receipt; lower SMs remain inapplicable.
///
/// Upstream: `qwen_prompt_stages2_records.zig:10  pub const cuda`.
pub fn qwen_prompt_stages2() -> [CudaRecord; 1] {
    [CudaRecord {
        launch: CudaLaunch {
            name: "qmm_prefill 2x4 two-stage Qwen prompt",
            symbol: "_ZN14tf_qmm_prefill14prefill_kernelILi64ELi128ELi128ELi2ELi4ELi2ELb0EEEvPK13__nv_bfloat16PKjS3_S3_Pviiiiii",
            image: "qmm_prefill",
            threads: 256,
            dynamic: 41984,
            min_sm: 121,
            ..CudaLaunch::default()
        },
        usage: [
            Usage::default(),
            Usage::default(),
            Usage::default(),
            Usage::default(),
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream EXL3 walk needs `registry.usageFor`/`checkCuda`
    /// (unported); this one pins the records and the owner lookup.
    #[test]
    fn the_prompt_records_are_whole() {
        let exl3 = exl3_prompt_pending();
        assert_eq!(exl3.len(), 10);
        assert!(exl3.iter().all(|r| r.usage == NONE));
        for r in &exl3 {
            assert!(exl3_prompt_owns(r.launch.name));
        }
        assert!(!exl3_prompt_owns("not a launch"));
        let two = qwen_prompt_stages2();
        assert_eq!(two.len(), 1);
        assert_eq!(two[0].launch.min_sm, 121);
        assert_eq!(two[0].launch.dynamic, 41984);
        assert_eq!(two[0].usage[4].bound, 256);
        assert!(two[0].usage[..4].iter().all(|u| u.regs == 0));
    }
}
