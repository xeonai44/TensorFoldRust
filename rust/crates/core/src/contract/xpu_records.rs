//! The XPU launches gate 5 checks: Qwen3.8-27B glue and decode attention,
//! their recorded compiles, and controls, joined with Inkling 2's attention
//! launches (`xpu_records_inkling2.rs`).
//!
//! Port of `zig/src/core/contract/xpu_records.zig` (268 lines) and its three
//! inline walks (`:222`, `:236`, `:252`), plus the joined records table from
//! [`xpu_records_inkling2`]. The diagnostic writer becomes a `String` (as in
//! the sibling [`crate::contract::qwen3_asr_xpu_records`]); the `quiet` flag
//! is the caller's decision to print the returned text.

use crate::contract::xpu_limits::{self, Format, XpuLaunch, XpuUsage};

/// A launch and what ocloc made of it per card class; `compiled` false or
/// `later_pending`: declaration only.
///
/// Upstream: `xpu_records.zig:9  pub const Record`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    pub launch: XpuLaunch<'static>,
    /// One record per card class in [`xpu_limits::XE`] (upstream
    /// `[limits.xe.len]XpuUsage`).
    pub usage: [XpuUsage; 1],
    pub compiled: bool,
    pub later_pending: bool,
}

const GLUE: Format = Format::Native;

const fn usage(threads: [u32; 3], slm: u32, sub_group: u32, grf: u32) -> XpuUsage {
    XpuUsage {
        threads,
        slm,
        sub_group,
        grf,
        spill: 0,
        private: 0,
    }
}

const fn launch(
    name: &'static str,
    symbol: &'static str,
    image: &'static str,
    threads: [u32; 3],
    slm: u32,
    sub_group: u32,
    grf: u32,
) -> XpuLaunch<'static> {
    XpuLaunch {
        name,
        symbol,
        image,
        format: GLUE,
        threads,
        slm,
        sub_group,
        grf,
    }
}

/// A flashnext_fp8 launch at sub-group 16 and 128 GRF.
///
/// Upstream: `xpu_records.zig:13  fn flashnextRecord`.
const fn flashnext_record(symbol: &'static str, threads: u32, slm: u32) -> Record {
    let t = [threads, 1, 1];
    Record {
        launch: launch(symbol, symbol, "flashnext_fp8", t, slm, 16, 128),
        usage: [usage(t, slm, 16, 128)],
        compiled: true,
        later_pending: false,
    }
}

/// A native glue/attention launch whose usage equals its launch.
///
/// Upstream: `xpu_records.zig:21-128` table entries (glue, tp, decode and
/// the upstream/planted contract launches).
const fn rec(
    name: &'static str,
    symbol: &'static str,
    image: &'static str,
    threads: [u32; 3],
    slm: u32,
) -> Record {
    Record {
        launch: launch(name, symbol, image, threads, slm, 16, 256),
        usage: [usage(threads, slm, 16, 256)],
        compiled: true,
        later_pending: false,
    }
}

/// XPU_ATTN_PREF's decode-image launches (attn_pref's 8-query tile: 4096
/// SLM bytes); no Intel GPU receipt yet.
///
/// Upstream: `xpu_records.zig:139  fn prefRecord`.
const fn pref_record(symbol: &'static str, slm: u32) -> Record {
    let t = [16, 1, 1];
    Record {
        launch: launch(symbol, symbol, "decode", t, slm, 16, 256),
        usage: [XpuUsage {
            threads: [0, 0, 0],
            slm: 0,
            sub_group: 0,
            grf: 0,
            spill: 0,
            private: 0,
        }],
        compiled: true,
        later_pending: true,
    }
}

/// Qwen3.8-27B glue and attention, including the replaced pair and the
/// attention-specific shape control.
///
/// Upstream: `xpu_records.zig:21  const qwen27`.
pub const QWEN27: [Record; 36] = [
    flashnext_record("fn_moe_up_1", 64, 512),
    flashnext_record("fn_moe_up_dpas", 256, 8320),
    flashnext_record("fn_moe_down_1", 64, 256),
    flashnext_record("fn_moe_down_dpas", 128, 8192),
    flashnext_record("fn_qsa_select", 256, 3104),
    flashnext_record("fn_split_columns", 256, 0),
    flashnext_record("fn_moe_combine_pair", 256, 0),
    rec("add_rmsnorm", "add_rmsnorm", "glue", [128, 1, 1], 10272),
    rec(
        "add_rmsnorm_dec",
        "add_rmsnorm_dec",
        "glue",
        [512, 1, 1],
        10368,
    ),
    rec("gated_norm", "gated_norm", "glue", [256, 1, 1], 12288),
    rec("swiglu", "swiglu", "glue", [256, 1, 1], 2048),
    rec("argmax", "argmax", "glue", [256, 1, 1], 2048),
    rec("topk_part", "topk_part", "glue", [256, 1, 1], 192),
    rec("topk_merge", "topk_merge", "glue", [256, 1, 1], 192),
    rec("embed", "embed", "glue", [256, 1, 1], 0),
    rec(
        "tp2_allreduce_f16",
        "tp2_allreduce_f16",
        "tp",
        [256, 1, 1],
        0,
    ),
    rec(
        "tp4_allreduce_f16",
        "tp4_allreduce_f16",
        "tp",
        [256, 1, 1],
        0,
    ),
    rec("tp2_rs_f16", "tp2_rs_f16", "tp", [256, 1, 1], 0),
    rec("tp4_rs_f16", "tp4_rs_f16", "tp", [256, 1, 1], 0),
    rec(
        "tp2_allreduce_bf16",
        "tp2_allreduce_bf16",
        "tp",
        [256, 1, 1],
        0,
    ),
    rec(
        "tp4_allreduce_bf16",
        "tp4_allreduce_bf16",
        "tp",
        [256, 1, 1],
        0,
    ),
    rec(
        "tp2_allreduce_f32",
        "tp2_allreduce_f32",
        "tp",
        [256, 1, 1],
        0,
    ),
    rec(
        "tp4_allreduce_f32",
        "tp4_allreduce_f32",
        "tp",
        [256, 1, 1],
        0,
    ),
    rec("tp4_rs_f32", "tp4_rs_f32", "tp", [256, 1, 1], 0),
    rec("attn_decode", "attn_decode", "decode", [16, 1, 1], 0),
    rec("attn_merge", "attn_merge", "decode", [16, 1, 1], 0),
    rec(
        "upstream attn_decode",
        "attn_decode",
        "contract_attn_upstream",
        [16, 1, 1],
        0,
    ),
    rec(
        "upstream attn_merge",
        "attn_merge",
        "contract_attn_upstream",
        [16, 1, 1],
        0,
    ),
    rec(
        "planted attn_merge dropping last slice",
        "tf_ctl_attn_drop_slice",
        "contract_gate_controls",
        [16, 1, 1],
        0,
    ),
    rec(
        "planted attn_decode with its exponential vector half filled",
        "tf_ctl_attn_exp_lanes",
        "contract_gate_controls",
        [16, 1, 1],
        0,
    ),
    rec(
        "upstream standalone attn_merge",
        "attn_merge",
        "contract_merge_upstream",
        [16, 1, 1],
        0,
    ),
    rec(
        "planted attn_merge weighing past its last slice",
        "tf_ctl_attn_merge_unguarded",
        "contract_gate_controls",
        [16, 1, 1],
        0,
    ),
    pref_record("attn_pref", 4096),
    pref_record("attn_pref8", 4096),
    pref_record("attn_tail", 0),
    pref_record("attn_merge2", 0),
];

/// Every registered launch: the Qwen3.8-27B glue and attention, then
/// Inkling 2's attention (`xpu_records_inkling2.rs`).
///
/// Upstream: `xpu_records.zig:136  pub const records`.
#[must_use]
pub fn records() -> Vec<Record> {
    let mut out = QWEN27.to_vec();
    out.extend_from_slice(&crate::contract::xpu_records_inkling2::RECORDS);
    out
}

/// Gate 5's planted XPU controls: one for each fit rule the audit must fire.
///
/// Upstream: `xpu_records.zig:148  pub const controls`.
pub const CONTROLS: [Record; 6] = [
    Record {
        launch: launch(
            "control: 2048 work-items a work-group",
            "tf_ctl_wide_group",
            "contract_controls",
            [2048, 1, 1],
            0,
            16,
            256,
        ),
        usage: [usage([256, 1, 1], 0, 16, 256)],
        compiled: true,
        later_pending: false,
    },
    Record {
        launch: launch(
            "control: 200 work-items, not a multiple of sub-group 16",
            "tf_ctl_wide_group",
            "contract_controls",
            [200, 1, 1],
            0,
            16,
            256,
        ),
        usage: [usage([256, 1, 1], 0, 16, 256)],
        compiled: true,
        later_pending: false,
    },
    Record {
        launch: launch(
            "control: 160 KiB of SLM",
            "tf_ctl_big_slm",
            "contract_controls",
            [256, 1, 1],
            160 * 1024,
            16,
            256,
        ),
        usage: [usage([256, 1, 1], 160 * 1024, 16, 256)],
        compiled: true,
        later_pending: false,
    },
    Record {
        launch: launch(
            "control: 1024 work-items at 256 GRF",
            "tf_ctl_large_grf",
            "contract_controls",
            [1024, 1, 1],
            0,
            16,
            256,
        ),
        usage: [usage([1024, 1, 1], 0, 16, 256)],
        compiled: true,
        later_pending: false,
    },
    Record {
        launch: launch(
            "control: sub-group 32 at 256 GRF",
            "tf_ctl_subgroup32",
            "contract_controls",
            [256, 1, 1],
            0,
            32,
            256,
        ),
        usage: [usage([256, 1, 1], 0, 32, 256)],
        compiled: true,
        later_pending: false,
    },
    Record {
        launch: launch(
            "control: sub-group 8",
            "tf_ctl_subgroup8",
            "contract_controls_sg8",
            [256, 1, 1],
            0,
            8,
            256,
        ),
        usage: [usage([256, 1, 1], 0, 8, 256)],
        compiled: false,
        later_pending: false,
    },
];

/// A usage record with nothing compiled into it.
fn empty(u: &XpuUsage) -> bool {
    u.grf == 0 && u.sub_group == 0 && u.threads[0] == 0
}

/// Every record's problems on every card class, appended to `out`; returns
/// how many (a record with no compile is one).
///
/// Upstream: `xpu_records.zig:181  pub fn check`.
pub fn check(list: &[Record], out: &mut String) -> usize {
    let mut n = 0;
    for r in list {
        for (t, u) in xpu_limits::XE.iter().zip(r.usage.iter()) {
            if !r.compiled || r.later_pending {
                n += xpu_limits::fits(&r.launch, t, out);
                continue;
            }
            if empty(u) {
                out.push_str(&format!(
                    "{} on {}: no compiled usage recorded\n",
                    r.launch.name, t.name
                ));
                n += 1;
            } else {
                n += xpu_limits::xpu(&r.launch, u, t, out);
            }
        }
    }
    n
}

/// A planted control needs a compiled usage and a real limit violation on
/// every card class; returns missed rows, appended to `out`.
///
/// Upstream: `xpu_records.zig:200  pub fn controlProblems`.
pub fn control_problems(r: &Record, out: &mut String) -> usize {
    let mut n = 0;
    for (t, u) in xpu_limits::XE.iter().zip(r.usage.iter()) {
        if !r.compiled {
            if xpu_limits::fits(&r.launch, t, out) == 0 {
                n += 1;
                out.push_str(&format!(
                    "{} on {}: planted control fits\n",
                    r.launch.name, t.name
                ));
            }
        } else if empty(u) {
            n += 1;
            out.push_str(&format!(
                "{} on {}: no compiled usage for control\n",
                r.launch.name, t.name
            ));
        } else if xpu_limits::fits(&r.launch, t, out) == 0 {
            n += 1;
            out.push_str(&format!(
                "{} on {}: planted control fits\n",
                r.launch.name, t.name
            ));
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `xpu_records.zig:222` test "every registered XPU launch fits
    /// the BMG card, and each planted control breaks one".
    #[test]
    fn every_registered_xpu_launch_fits_the_bmg_card_and_each_planted_control_breaks_one() {
        let mut out = String::new();
        assert_eq!(check(&records(), &mut out), 0, "{out}");
        for r in &CONTROLS {
            let mut why = String::new();
            assert_eq!(control_problems(r, &mut why), 0, "{why}");
        }
        for r in &CONTROLS {
            let mut good = *r;
            good.launch.threads = [256, 1, 1];
            good.launch.slm = 0;
            good.launch.sub_group = 16;
            for u in &mut good.usage {
                *u = usage([256, 1, 1], 0, 16, 256);
            }
            let mut why = String::new();
            assert_eq!(check(&[good], &mut why), 0, "{why}");
        }
    }

    /// Mirrors `xpu_records.zig:236` test "a pending receipt is checked from
    /// its declaration, and a declaration that cannot fit still fails".
    #[test]
    fn a_pending_receipt_is_checked_from_its_declaration_and_an_unfit_one_still_fails() {
        let mut pending = 0usize;
        let all = records();
        for r in &all {
            if !r.later_pending {
                continue;
            }
            pending += 1;
            assert!(empty(&r.usage[0]));
            let mut wide = *r;
            wide.launch.threads = [2048, 1, 1];
            let mut why = String::new();
            assert!(check(&[wide], &mut why) > 0);
            let mut done = *r;
            done.later_pending = false;
            let mut why = String::new();
            assert_eq!(check(&[done], &mut why), 1);
        }
        assert_eq!(pending, 4);
    }

    /// Mirrors `xpu_records.zig:252` test "a control cannot fit or lack a
    /// compile on any card class".
    #[test]
    fn a_control_cannot_fit_or_lack_a_compile_on_any_card_class() {
        for r in &CONTROLS {
            for (i, _t) in xpu_limits::XE.iter().enumerate() {
                let mut legal = *r;
                legal.launch.threads = [256, 1, 1];
                legal.launch.slm = 0;
                legal.launch.sub_group = 16;
                legal.usage[i] = usage([256, 1, 1], 0, 16, 256);
                let mut why = String::new();
                assert_eq!(control_problems(&legal, &mut why), 1, "{why}");
                if !r.compiled {
                    continue;
                }
                let mut missing = *r;
                missing.usage[i] = XpuUsage::default();
                let mut why = String::new();
                assert_eq!(control_problems(&missing, &mut why), 1, "{why}");
            }
        }
    }
}
