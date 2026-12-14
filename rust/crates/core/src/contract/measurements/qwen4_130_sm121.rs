//! nvcc 13.0 live resources on sm_121 only; absent targets and independent
//! later compilers remain pending.
//!
//! Port of `measurements/qwen4_130_sm121.zig` (52 lines). The table is a
//! function because Rust's `Default` is not const.

use crate::contract::limits::{Usage, SMS};

/// One measured launch: its name and the usage sm_121 recorded.
///
/// Upstream: `qwen4_130_sm121.zig:5  const Row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub name: &'static str,
    pub usage: Usage,
}

/// The sm_121 receipts, one a launch.
///
/// Upstream: `qwen4_130_sm121.zig:8  pub const records`.
pub fn records() -> [Row; 32] {
    [
        Row {
            name: "qwen4_projection tf_qwen4_projection",
            usage: Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_projection tf_qwen4_projection_bad_nan",
            usage: Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_projection tf_qwen4_projection_bad_repeat",
            usage: Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_projection tf_qwen4_projection_bad_tail",
            usage: Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_projection tf_qwen4_projection_bad_sums",
            usage: Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_gdn qwen4_gdn_chain",
            usage: Usage {
                regs: 61,
                static_: 2060,
                bound: 1024,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_hc_activation",
            usage: Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_hc_activation_bad_nan",
            usage: Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_hc_activation_bad_repeat",
            usage: Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_hc_activation_bad_tail",
            usage: Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_hc_pointwise",
            usage: Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_hc_pointwise_bad_nan",
            usage: Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_hc_pointwise_bad_repeat",
            usage: Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_hc_pointwise_bad_tail",
            usage: Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_dense_act",
            usage: Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_dense_act_bad_nan",
            usage: Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_dense_act_bad_repeat",
            usage: Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_hc qwen4_dense_act_bad_tail",
            usage: Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_gate",
            usage: Usage {
                regs: 37,
                static_: 128,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_gate_bad_nan",
            usage: Usage {
                regs: 37,
                static_: 128,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_gate_bad_repeat",
            usage: Usage {
                regs: 38,
                static_: 128,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_gate_bad_tail",
            usage: Usage {
                regs: 38,
                static_: 128,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_gate_bad_sums",
            usage: Usage {
                regs: 37,
                static_: 128,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_conv",
            usage: Usage {
                regs: 35,
                static_: 0,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_conv_bad_nan",
            usage: Usage {
                regs: 35,
                static_: 0,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_conv_bad_repeat",
            usage: Usage {
                regs: 35,
                static_: 0,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_conv_bad_tail",
            usage: Usage {
                regs: 8,
                static_: 0,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_ple qwen4_ple_conv_bad_sums",
            usage: Usage {
                regs: 35,
                static_: 0,
                bound: 512,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_gdn qwen4_gdn_chain_bad_nan",
            usage: Usage {
                regs: 61,
                static_: 2060,
                bound: 1024,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_gdn qwen4_gdn_chain_bad_repeat",
            usage: Usage {
                regs: 61,
                static_: 2060,
                bound: 1024,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_gdn qwen4_gdn_chain_bad_tail",
            usage: Usage {
                regs: 62,
                static_: 2060,
                bound: 1024,
                ..Usage::default()
            },
        },
        Row {
            name: "qwen4_gdn qwen4_gdn_chain_bad_sums",
            usage: Usage {
                regs: 61,
                static_: 2060,
                bound: 1024,
                ..Usage::default()
            },
        },
    ]
}

/// A launch's nvcc 13.0 usage: the sm_121 receipt, every other SM zero.
///
/// Upstream: `qwen4_130_sm121.zig:42  pub fn usage`. Upstream's missing-name
/// case is a comptime error; the port panics, since the name is not a type.
pub fn usage(name: &str) -> [Usage; SMS.len()] {
    let measured = records()
        .iter()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("no sm_121 nvcc 13.0 Qwen4 receipt for {name}"))
        .usage;
    let mut out = [Usage::default(); SMS.len()];
    for (sm, slot) in SMS.iter().zip(out.iter_mut()) {
        if sm.sm == 121 {
            *slot = measured;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's lookup is comptime; this one pins the names' uniqueness,
    /// the sm_121-only placement and the missing-name refusal.
    #[test]
    fn the_receipts_land_on_sm_121_only() {
        let records = records();
        assert_eq!(records.len(), 32);
        for (i, r) in records.iter().enumerate() {
            assert!(records[..i].iter().all(|p| p.name != r.name));
            let u = usage(r.name);
            for (sm, got) in SMS.iter().zip(u) {
                if sm.sm == 121 {
                    assert_eq!(got, r.usage);
                } else {
                    assert_eq!(got, Usage::default());
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "no sm_121 nvcc 13.0 Qwen4 receipt")]
    fn a_missing_receipt_is_refused() {
        usage("not a registered launch");
    }
}
