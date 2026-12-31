//! Mini Metal selector decisions and their opt-in explanations; no device or
//! shader imports.
//!
//! Port of `zig/src/families/inkling2/metal/explain.zig` (304 lines) and its
//! host walks `metal/explain_test.zig` (8 tests). The decisions are computed by
//! the same host planners the selectors use ([`crate::dense_plan`],
//! [`crate::loop_plan`], [`crate::mini_attention_plan`] and
//! [`crate::decode_depth`]); every report emits through
//! `tensorfold_core::explain`.

use std::io::Write;

use tensorfold_core::explain::{self, Group, Key, Shape};

use crate::decode_depth;
use crate::dense_plan;
use crate::loop_plan;
use crate::mini_attention_plan as attention_plan;
use crate::plan::Precision;

/// Upstream: `explain.zig:8  pub const Projection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    DenseMma,
    DenseTiled,
    Dense,
}

/// Upstream: `explain.zig:9  pub const Expert`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expert {
    Tfq5,
    Tfq3,
    Mma,
    Grouped,
    Scalar,
}

impl Expert {
    /// Upstream `@backingInt(choice)` in the explanation key's flags.
    fn backing(self) -> u32 {
        match self {
            Expert::Tfq5 => 0,
            Expert::Tfq3 => 1,
            Expert::Mma => 2,
            Expert::Grouped => 3,
            Expert::Scalar => 4,
        }
    }
}

/// Upstream: `explain.zig:10  pub const Gate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Mma,
    Split,
    Scalar,
}

impl Gate {
    /// Upstream `@backingInt(choice)` in the explanation key's flags.
    fn backing(self) -> u32 {
        match self {
            Gate::Mma => 0,
            Gate::Split => 1,
            Gate::Scalar => 2,
        }
    }
}

/// Upstream: `explain.zig:12  fn denseRows`.
fn dense_rows(rows: u32) -> u32 {
    if rows <= 1 {
        1
    } else if rows <= 2 {
        2
    } else if rows <= 4 {
        4
    } else if rows <= 8 {
        8
    } else if rows <= 16 {
        16
    } else {
        32
    }
}

/// Upstream `@backingInt(format)` for `plan.Precision`.
fn precision_backing(format: Precision) -> u16 {
    match format {
        Precision::Nvfp4 => 0,
        Precision::Mxfp8 => 1,
        Precision::Exl3 => 2,
        Precision::Tfq3 => 3,
        Precision::Tfq5 => 4,
    }
}

/// Upstream `@backingInt(launch.path)` for `attention_plan.Path`.
fn path_backing(path: attention_plan::Path) -> u16 {
    match path {
        attention_plan::Path::Decode => 0,
        attention_plan::Path::DecodeGqa => 1,
        attention_plan::Path::Prompt => 2,
        attention_plan::Path::SlidingPrompt => 3,
    }
}

/// This is the production selector; explicit `on` and `writer` make host
/// parity checks exact.
///
/// Upstream: `explain.zig:23  pub fn project`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's eight facts
pub fn project(
    rows: u32,
    n: u32,
    k: u32,
    ldy: u32,
    mma_loaded: bool,
    tiled_loaded: bool,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> Projection {
    let call = dense_plan::Call { rows, n, k, ldy };
    let valid = dense_plan::valid(call);
    let choice = if mma_loaded {
        if dense_plan::mma(call) {
            Projection::DenseMma
        } else {
            Projection::Dense
        }
    } else if tiled_loaded {
        if dense_plan::tiled(call) {
            Projection::DenseTiled
        } else {
            Projection::Dense
        }
    } else {
        Projection::Dense
    };
    let dense_rows = if choice != Projection::Dense {
        0
    } else {
        dense_rows(rows)
    };
    let flags = u32::from(mma_loaded)
        | (u32::from(tiled_loaded) << 1)
        | (u32::from(valid) << 2)
        | (dense_rows << 8);
    let key = Key {
        group: Group::InklingMetalProjection,
        shape: Shape {
            rows: explain::row_class(rows as usize),
            n,
            k,
            flags,
            ..Shape::default()
        },
    };
    let chosen = match choice {
        Projection::DenseMma => "tf_ink2_dense_mma",
        Projection::DenseTiled => "tf_ink2_dense_tiled",
        Projection::Dense => "tf_ink2_dense_1/2/4/8/16/32",
    };
    let alternatives = match choice {
        Projection::DenseMma => {
            "dense_tiled: not loaded without tensor units; dense: rows >= 16 and n/k/ldy are MMA-valid"
        }
        Projection::DenseTiled => {
            "dense_mma: pipeline not loaded on tensor units; dense: rows >= 8 and n/k/ldy are tiled-valid"
        }
        Projection::Dense => {
            if mma_loaded {
                if rows < 16 {
                    "dense_mma: rows below 16; dense_tiled: skipped whenever dense_mma is loaded"
                } else {
                    "dense_mma: n/k/ldy invalid; dense_tiled: skipped whenever dense_mma is loaded"
                }
            } else if tiled_loaded {
                if rows < 8 {
                    "dense_mma: pipeline not loaded; dense_tiled: rows below 8"
                } else {
                    "dense_mma: pipeline not loaded; dense_tiled: n/k/ldy invalid"
                }
            } else {
                "dense_mma/dense_tiled: pipelines not loaded; matvec fallback is the available path"
            }
        }
    };
    let _ = explain::emit(on, key, chosen, alternatives, writer);
    choice
}

/// Upstream: `explain.zig:88  pub fn reportProject`.
pub fn report_project(
    rows: u32,
    n: u32,
    k: u32,
    ldy: u32,
    mma_loaded: bool,
    tiled_loaded: bool,
) -> Projection {
    project(
        rows,
        n,
        k,
        ldy,
        mma_loaded,
        tiled_loaded,
        explain::enabled(),
        None,
    )
}

/// Stored TFQ formats stay direct; NVFP4/MXFP8 rows use the existing 16/2-row gates.
///
/// Upstream: `explain.zig:94  pub fn expert`.
pub fn expert(
    format: Precision,
    rows: usize,
    mma_loaded: bool,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> Expert {
    let choice = match format {
        Precision::Tfq5 => Expert::Tfq5,
        Precision::Tfq3 => Expert::Tfq3,
        Precision::Nvfp4 | Precision::Mxfp8 => {
            if mma_loaded && rows >= 16 {
                Expert::Mma
            } else if rows >= 2 {
                Expert::Grouped
            } else {
                Expert::Scalar
            }
        }
        Precision::Exl3 => Expert::Scalar, // loader rejects EXL3 before this selector is useful
    };
    let key = Key {
        group: Group::InklingMetalExperts,
        shape: Shape {
            rows: explain::row_class(rows),
            format: precision_backing(format),
            flags: u32::from(mma_loaded) | (choice.backing() << 1),
            ..Shape::default()
        },
    };
    let chosen = match choice {
        Expert::Tfq5 => "dispatchTfq5Moe",
        Expert::Tfq3 => "tfq3_pipes.dispatch",
        Expert::Mma => "experts.group + experts.mma",
        Expert::Grouped => "experts.groupBuckets + grouped GU/down",
        Expert::Scalar => "experts.gu + direct down",
    };
    let alternatives = match choice {
        Expert::Tfq5 => {
            "NVFP4/MXFP8 alternatives: TFQ5 stored format; TFQ3: different stored format"
        }
        Expert::Tfq3 => {
            "NVFP4/MXFP8 alternatives: TFQ3 stored format; TFQ5: different stored format"
        }
        Expert::Mma => "grouped/direct: MMA is loaded and rows >= 16 take the wide batched path",
        Expert::Grouped => {
            if mma_loaded {
                "mma: rows below 16; direct: batched rows take grouped kernels"
            } else {
                "mma: pipeline not loaded; direct: batched rows take grouped kernels"
            }
        }
        Expert::Scalar => {
            if format == Precision::Exl3 {
                "no kernel selected: EXL3 is rejected by the Metal weight loader"
            } else {
                "grouped: one-row decode takes the direct path; mma: one row is below 16"
            }
        }
    };
    let _ = explain::emit(on, key, chosen, alternatives, writer);
    choice
}

/// Upstream: `explain.zig:134  pub fn reportExpert`.
pub fn report_expert(format: Precision, rows: usize, mma_loaded: bool) -> Expert {
    expert(format, rows, mma_loaded, explain::enabled(), None)
}

/// Upstream: `explain.zig:138  pub fn gate`.
pub fn gate(rows: usize, mma_loaded: bool, on: bool, writer: Option<&mut dyn Write>) -> Gate {
    let choice = if mma_loaded && rows >= 8 {
        Gate::Mma
    } else if loop_plan::split_rows(rows) {
        Gate::Split
    } else {
        Gate::Scalar
    };
    let key = Key {
        group: Group::InklingMetalGates,
        shape: Shape {
            rows: explain::row_class(rows),
            flags: u32::from(mma_loaded) | (choice.backing() << 1),
            ..Shape::default()
        },
    };
    let chosen = match choice {
        Gate::Mma => "tf_inkling2_loop_gates_mma",
        Gate::Split => "tf_inkling2_loop_norm+tf_inkling2_loop_down+tf_inkling2_loop_apply",
        Gate::Scalar => "tf_inkling2_loop_gates (one launch per row)",
    };
    let alternatives = match choice {
        Gate::Mma => {
            "scalar: batched rows avoid one launch per row; split: MMA is loaded and rows >= 8"
        }
        Gate::Split => {
            if mma_loaded {
                "mma: rows below 8; scalar: batched rows take the split path"
            } else {
                "mma: pipeline not loaded; scalar: batched rows take the split path"
            }
        }
        Gate::Scalar => "split: one-row decode has no split work; mma: one row is below 8",
    };
    let _ = explain::emit(on, key, chosen, alternatives, writer);
    choice
}

/// Upstream: `explain.zig:171  pub fn reportGate`.
pub fn report_gate(rows: usize, mma_loaded: bool) -> Gate {
    gate(rows, mma_loaded, explain::enabled(), None)
}

/// Reports the launch already selected by `attention_plan.attend`; it does not
/// re-plan.
///
/// Upstream: `explain.zig:176  pub fn attention`.
pub fn attention(
    launch: attention_plan::Launch,
    rows: u32,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> bool {
    let chosen = match launch.path {
        attention_plan::Path::Decode => "tf_ink2_attn_scalar+tf_ink2_merge",
        attention_plan::Path::DecodeGqa => "tf_ink2_attn_scalar_gqa+tf_ink2_merge",
        attention_plan::Path::Prompt => "tf_ink2_attn_prompt+tf_ink2_merge",
        attention_plan::Path::SlidingPrompt => "tf_ink2_attn_sliding_prompt+tf_ink2_merge",
    };
    let alternatives = match launch.path {
        attention_plan::Path::Decode => {
            "prompt: decode row count or short-context policy chooses scalar\
             ; sliding_prompt: its window/GQA/rows predicate failed\
             ; decode_gqa: GQA packing unavailable or below its row/chunk gate"
        }
        attention_plan::Path::DecodeGqa => {
            "decode: GQA 3:1 packing with rows >= 2 or active chunks >= 16\
             ; prompt/sliding_prompt: their layout predicates did not win"
        }
        attention_plan::Path::Prompt => {
            "decode/decode_gqa: non-split global one-stream prompt avoids scalar decode\
             ; sliding_prompt: global layer has no sliding window"
        }
        attention_plan::Path::SlidingPrompt => {
            "decode: multi-row sliding GQA takes prompt tiles; prompt: layer has a sliding window"
        }
    };
    explain::emit(
        on,
        Key {
            group: Group::InklingMetalAttention,
            shape: Shape {
                rows: explain::row_class(rows as usize),
                segments: launch.grid[2],
                format: path_backing(launch.path),
                flags: launch.c0 | (launch.subs << 24),
                n: launch.partials_rh,
                k: launch.threads,
                ..Shape::default()
            },
        },
        chosen,
        alternatives,
        writer,
    )
}

/// Upstream: `explain.zig:209  pub fn reportAttention`.
pub fn report_attention(launch: attention_plan::Launch, rows: u32) {
    let _ = attention(launch, rows, explain::enabled(), None);
}

/// Upstream: `explain.zig:213  pub fn depth`.
pub fn depth(launch: decode_depth::Plan, on: bool, writer: Option<&mut dyn Write>) -> bool {
    if !on {
        return false;
    }
    let detail = format!(
        "live_keys={}; prompt: one-row global decode stages shared KV once per original 1K state, then preserves both fold levels",
        launch.live_keys
    );
    explain::emit(
        on,
        Key {
            group: Group::InklingMetalAttention,
            shape: Shape {
                rows: explain::row_class(1),
                context: explain::context_class(launch.live_keys as usize),
                segments: launch.active_subs,
                format: 4,
                n: launch.raw_stride,
                k: 256,
                ..Shape::default()
            },
        },
        "tf_ink2_attn_depth_raw+tf_ink2_attn_depth_fold+tf_ink2_merge",
        &detail,
        writer,
    )
}

/// Upstream: `explain.zig:229  pub fn reportDepth`.
pub fn report_depth(launch: decode_depth::Plan) {
    let _ = depth(launch, explain::enabled(), None);
}

/// Upstream: `explain.zig:233  pub fn attentionSource`.
pub fn attention_source(tensor_units: bool, on: bool, writer: Option<&mut dyn Write>) -> bool {
    let key = Key {
        group: Group::InklingMetalAttention,
        shape: Shape {
            flags: u32::from(tensor_units) | 2,
            ..Shape::default()
        },
    };
    let chosen = if tensor_units {
        "prompt_attention source"
    } else {
        "prompt_attention_pre_m5 source"
    };
    let alternatives = if tensor_units {
        "prompt_attention_pre_m5: tensor-unit GPU takes the prompt source"
    } else {
        "prompt_attention: GPU has no tensor units"
    };
    explain::emit(on, key, chosen, alternatives, writer)
}

/// Upstream: `explain.zig:246  pub fn reportAttentionSource`.
pub fn report_attention_source(tensor_units: bool) {
    let _ = attention_source(tensor_units, explain::enabled(), None);
}

/// Upstream: `explain.zig:250  pub fn batched`.
pub fn batched(
    launch: attention_plan::BatchedLaunch,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> bool {
    let key = Key {
        group: Group::InklingMetalAttention,
        shape: Shape {
            rows: explain::row_class(launch.total_rows as usize),
            segments: launch.max_chunks,
            format: 8,
            ..Shape::default()
        },
    };
    explain::emit(
        on,
        key,
        "tf_ink2_attn_scalar_gqa_batched+tf_ink2_merge",
        "ordinary per-segment paths: all batched GQA/layout/stride gates passed",
        writer,
    )
}

/// Upstream: `explain.zig:268  pub fn reportBatched`.
pub fn report_batched(launch: attention_plan::BatchedLaunch) {
    let _ = batched(launch, explain::enabled(), None);
}

/// Upstream: `explain.zig:272  pub fn tree`.
pub fn tree(
    launch: attention_plan::TreeLaunch,
    rows: u32,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> bool {
    let prefix = launch.global && launch.p_tile > 0;
    let key = Key {
        group: Group::InklingMetalAttention,
        shape: Shape {
            rows: explain::row_class(rows as usize),
            segments: launch.tail_grid[2],
            format: u16::from(launch.global),
            flags: u32::from(prefix) | 4,
            ..Shape::default()
        },
    };
    let chosen = if !launch.global {
        "tf_ink2_attn_scalar_tree+tf_ink2_merge"
    } else if prefix {
        "tf_ink2_attn_prompt_tree_prefix+tf_ink2_attn_prompt_tree_tail+tf_ink2_merge"
    } else {
        "tf_ink2_attn_prompt_tree_tail+tf_ink2_merge"
    };
    let alternatives = if launch.global {
        "decode_tree: global layer; ordinary paths lack parent paths; prefix requires p_tile > 0"
    } else {
        "prompt_tree: sliding layer; ordinary batched paths do not implement parent paths"
    };
    explain::emit(on, key, chosen, alternatives, writer)
}

/// Upstream: `explain.zig:294  pub fn reportTree`.
pub fn report_tree(launch: attention_plan::TreeLaunch, rows: u32) {
    let _ = tree(launch, rows, explain::enabled(), None);
}

/// Upstream: `explain.zig:298  pub fn roles`.
pub fn roles(rows: usize, count: usize, on: bool, writer: Option<&mut dyn Write>) -> bool {
    explain::emit(
        on,
        Key {
            group: Group::InklingMetalRoles,
            shape: Shape {
                rows: explain::row_class(rows),
                segments: count as u32,
                ..Shape::default()
            },
        },
        "tf_inkling2_loop_roles_norm+tf_inkling2_loop_roles_zeta+tf_inkling2_loop_roles_blend",
        "per-role gates: these role controllers share the fused norm, zeta and blend launches",
        writer,
    )
}

/// Upstream: `explain.zig:307  pub fn reportRoles`.
pub fn report_roles(rows: usize, count: usize) {
    let _ = roles(rows, count, explain::enabled(), None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    use crate::mini_attention_plan as ap;

    static EXPLAIN_LOCK: Mutex<()> = Mutex::new(());

    /// Serializes these walks and resets the core seen set before and after
    /// each one (upstream's `core.resetForTest()` / `defer`). Labelled
    /// adaptation: Rust unit tests run in parallel and `seen` is process-wide.
    struct Guard {
        _lock: MutexGuard<'static, ()>,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            explain::reset_for_test();
        }
    }

    fn test_guard() -> Guard {
        let lock = EXPLAIN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        explain::reset_for_test();
        Guard { _lock: lock }
    }

    fn count(haystack: &str, needle: &str) -> usize {
        haystack.matches(needle).count()
    }

    /// Mirrors `explain_test.zig:8  test "TF_EXPLAIN Inkling projection choices are unchanged and explain rejected alternatives"`.
    #[test]
    fn project_choices_are_unchanged_and_explained() {
        let _guard = test_guard();
        let mut buf: Vec<u8> = Vec::new();
        let cases = [
            (1u32, 64u32, true, false, Projection::Dense),
            (16, 64, true, false, Projection::DenseMma),
            (16, 64, false, true, Projection::DenseTiled),
            (4, 64, false, true, Projection::Dense),
            (16, 7, true, true, Projection::Dense),
        ];
        for (rows, n, mma, tiled, want) in cases {
            let mut off: Vec<u8> = Vec::new();
            let without_log = project(rows, n, 256, n, mma, tiled, false, Some(&mut off));
            let with_log = project(rows, n, 256, n, mma, tiled, true, Some(&mut buf));
            assert_eq!(without_log, with_log);
            assert_eq!(want, with_log);
            assert_eq!(0, off.len());
        }
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert_eq!(
            cases.len(),
            count(text, "TF_EXPLAIN inkling_metal_projection")
        );
        assert!(text.contains("chosen=tf_ink2_dense_mma"));
        assert!(text.contains("chosen=tf_ink2_dense_tiled"));
        assert!(text.contains("chosen=tf_ink2_dense_1/2/4/8/16/32"));
        assert!(text.contains("dense_mma: rows below 16"));
        assert!(text.contains("dense_mma: pipeline not loaded"));
        assert!(text.contains("dense_tiled: skipped whenever dense_mma is loaded"));
    }

    /// Mirrors `explain_test.zig:43  test "TF_EXPLAIN Inkling expert choices preserve stored-format fallback order"`.
    #[test]
    fn expert_choices_preserve_stored_format_fallback_order() {
        let _guard = test_guard();
        let mut buf: Vec<u8> = Vec::new();
        for mma in [false, true] {
            for rows in [1usize, 4, 16, 32] {
                for format in [Precision::Nvfp4, Precision::Mxfp8] {
                    let mut off: Vec<u8> = Vec::new();
                    let without_log = expert(format, rows, mma, false, Some(&mut off));
                    let with_log = expert(format, rows, mma, true, Some(&mut buf));
                    assert_eq!(without_log, with_log);
                    assert_eq!(0, off.len());
                    if rows < 2 {
                        assert_eq!(Expert::Scalar, with_log);
                    } else if mma && rows >= 16 {
                        assert_eq!(Expert::Mma, with_log);
                    } else {
                        assert_eq!(Expert::Grouped, with_log);
                    }
                }
            }
        }
        assert_eq!(
            Expert::Tfq5,
            expert(Precision::Tfq5, 64, true, true, Some(&mut buf))
        );
        assert_eq!(
            Expert::Tfq3,
            expert(Precision::Tfq3, 64, true, true, Some(&mut buf))
        );
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert!(text.contains("chosen=experts.group + experts.mma"));
        assert!(text.contains("chosen=experts.groupBuckets + grouped GU/down"));
        assert!(text.contains("chosen=experts.gu + direct down"));
        assert!(text.contains("chosen=dispatchTfq5Moe"));
        assert!(text.contains("chosen=tfq3_pipes.dispatch"));
        assert!(text.contains("mma: rows below 16"));
        assert!(text.contains("grouped: one-row decode takes the direct path"));
        assert!(text.contains("NVFP4/MXFP8 alternatives: TFQ5 stored format"));
    }

    /// Mirrors `explain_test.zig:86  test "TF_EXPLAIN Inkling recurrent gates choose the same split, scalar and MMA paths"`.
    #[test]
    fn recurrent_gates_choose_the_same_split_scalar_and_mma_paths() {
        let _guard = test_guard();
        let mut buf: Vec<u8> = Vec::new();
        for mma in [false, true] {
            for rows in [1usize, 4, 8, 31] {
                let mut off: Vec<u8> = Vec::new();
                let without_log = gate(rows, mma, false, Some(&mut off));
                let with_log = gate(rows, mma, true, Some(&mut buf));
                assert_eq!(without_log, with_log);
                assert_eq!(0, off.len());
                let want = if mma && rows >= 8 {
                    Gate::Mma
                } else if rows == 1 {
                    Gate::Scalar
                } else {
                    Gate::Split
                };
                assert_eq!(want, with_log);
            }
        }
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert!(text.contains("chosen=tf_inkling2_loop_gates_mma"));
        assert!(
            text.contains(
                "chosen=tf_inkling2_loop_norm+tf_inkling2_loop_down+tf_inkling2_loop_apply"
            )
        );
        assert!(text.contains("chosen=tf_inkling2_loop_gates (one launch per row)"));
        assert!(text.contains("split: one-row decode has no split work"));
        assert!(text.contains("scalar: batched rows take the split path"));
    }

    /// Mirrors `explain_test.zig:120  test "TF_EXPLAIN Inkling attention names the selected kernel and merge"`.
    #[test]
    fn attention_names_the_selected_kernel_and_merge() {
        let _guard = test_guard();
        let mut buf: Vec<u8> = Vec::new();
        let sl = ap::Layer::sliding(1024, 8);
        let launches = [
            ap::attend(
                ap::Rows {
                    rows: 1,
                    last_pos: 500,
                    ..ap::Rows::default()
                },
                sl,
                5,
                0,
            )
            .unwrap(),
            ap::attend(
                ap::Rows {
                    rows: 8,
                    last_pos: 4095,
                    streams: 2,
                    ..ap::Rows::default()
                },
                sl,
                5,
                8 * 24 * 5,
            )
            .unwrap(),
            ap::attend(
                ap::Rows {
                    rows: 2,
                    last_pos: 1024,
                    ..ap::Rows::default()
                },
                sl,
                5,
                0,
            )
            .unwrap(),
            ap::attend(
                ap::Rows {
                    rows: 130,
                    last_pos: 20000,
                    ..ap::Rows::default()
                },
                ap::Layer::global(1_048_576),
                2,
                130 * 24 * 3,
            )
            .unwrap(),
        ];
        for (launch, rows) in launches.into_iter().zip([1u32, 8, 2, 130]) {
            let mut off: Vec<u8> = Vec::new();
            assert!(!attention(launch, rows, false, Some(&mut off)));
            assert!(attention(launch, rows, true, Some(&mut buf)));
            assert_eq!(0, off.len());
        }
        let text = std::str::from_utf8(&buf).expect("utf8");
        for kernel in [
            "tf_ink2_attn_scalar",
            "tf_ink2_attn_scalar_gqa",
            "tf_ink2_attn_sliding_prompt",
            "tf_ink2_attn_prompt",
        ] {
            assert!(text.contains(kernel), "missing {kernel}");
        }
        assert_eq!(4, count(text, "+tf_ink2_merge"));
        assert!(text.contains("prompt: decode row count or short-context policy chooses scalar"));
    }

    /// Mirrors `explain_test.zig:156  test "TF_EXPLAIN Inkling source, batched and tree attention retain computed launches"`.
    #[test]
    fn source_batched_and_tree_attention_retain_computed_launches() {
        let _guard = test_guard();
        let mut buf: Vec<u8> = Vec::new();
        let mut off: Vec<u8> = Vec::new();
        assert!(!attention_source(false, false, Some(&mut off)));
        assert!(attention_source(false, true, Some(&mut buf)));
        assert!(attention_source(true, true, Some(&mut buf)));
        let specs = [
            ap::BatchedSegSpec {
                rows: 1,
                last_pos: 500,
                layer: ap::Layer::global(4096),
                is_tree: false,
            },
            ap::BatchedSegSpec {
                rows: 2,
                last_pos: 17450,
                layer: ap::Layer::global(32768),
                is_tree: false,
            },
        ];
        let slots = 64 * 24 * 64 * ap::SUBS as usize;
        let batched_launch = ap::plan_batched(&specs, 24, 8, 64, slots).unwrap();
        let batched_off = ap::plan_batched(&specs, 24, 8, 64, slots).unwrap();
        assert_eq!(batched_off, batched_launch);
        assert!(!batched(batched_launch, false, Some(&mut off)));
        assert!(batched(batched_launch, true, Some(&mut buf)));
        let global = ap::attend_tree(
            ap::Rows {
                rows: 4,
                last_pos: 20000,
                ..ap::Rows::default()
            },
            ap::Layer::global(1_048_576),
            3,
            128,
        )
        .unwrap();
        let sliding = ap::attend_tree(
            ap::Rows {
                rows: 2,
                last_pos: 1024,
                ..ap::Rows::default()
            },
            ap::Layer::sliding(1024, 8),
            5,
            0,
        )
        .unwrap();
        let repeated = ap::attend_tree(
            ap::Rows {
                rows: 4,
                last_pos: 20000,
                ..ap::Rows::default()
            },
            ap::Layer::global(1_048_576),
            3,
            128,
        )
        .unwrap();
        assert_eq!(global, repeated);
        assert!(!tree(global, 4, false, Some(&mut off)));
        assert!(tree(global, 4, true, Some(&mut buf)));
        assert!(tree(sliding, 2, true, Some(&mut buf)));
        assert_eq!(0, off.len());
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert!(text.contains("chosen=prompt_attention_pre_m5 source"));
        assert!(text.contains("chosen=prompt_attention source"));
        assert!(text.contains("chosen=tf_ink2_attn_scalar_gqa_batched+tf_ink2_merge"));
        assert!(text.contains(
            "chosen=tf_ink2_attn_prompt_tree_prefix+tf_ink2_attn_prompt_tree_tail+tf_ink2_merge"
        ));
        assert!(text.contains("chosen=tf_ink2_attn_scalar_tree+tf_ink2_merge"));
        assert!(text.contains("ordinary batched paths do not implement parent paths"));
    }

    /// Mirrors `explain_test.zig:213  test "TF_EXPLAIN Inkling boundary choices survive the same row bucket"`.
    #[test]
    fn boundary_choices_survive_the_same_row_bucket() {
        let _guard = test_guard();
        let mut buf: Vec<u8> = Vec::new();
        let _ = gate(7, true, true, Some(&mut buf));
        let _ = gate(8, true, true, Some(&mut buf));
        let _ = expert(Precision::Nvfp4, 15, true, true, Some(&mut buf));
        let _ = expert(Precision::Nvfp4, 16, true, true, Some(&mut buf));
        let _ = gate(8, true, true, Some(&mut buf));
        let _ = expert(Precision::Nvfp4, 16, true, true, Some(&mut buf));
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert_eq!(2, count(text, "TF_EXPLAIN inkling_metal_gates"));
        assert_eq!(2, count(text, "TF_EXPLAIN inkling_metal_experts"));
    }

    /// Mirrors `explain_test.zig:228  test "TF_EXPLAIN Inkling attention records input row classes and fused-role symbols"`.
    #[test]
    fn attention_records_input_row_classes_and_fused_role_symbols() {
        let _guard = test_guard();
        let mut buf: Vec<u8> = Vec::new();
        let launch = ap::attend(
            ap::Rows {
                rows: 8,
                last_pos: 4095,
                streams: 2,
                ..ap::Rows::default()
            },
            ap::Layer::sliding(1024, 8),
            5,
            8 * 24 * 5,
        )
        .unwrap();
        assert_ne!(launch.grid[0], 8);
        assert!(attention(launch, 8, true, Some(&mut buf)));
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert!(text.contains("shape rows=8 "));
        let tree_launch = ap::attend_tree(
            ap::Rows {
                rows: 4,
                last_pos: 20000,
                ..ap::Rows::default()
            },
            ap::Layer::global(1_048_576),
            3,
            128,
        )
        .unwrap();
        let mut tree_buf: Vec<u8> = Vec::new();
        assert!(tree(tree_launch, 4, true, Some(&mut tree_buf)));
        assert!(
            std::str::from_utf8(&tree_buf)
                .expect("utf8")
                .contains("shape rows=4 ")
        );
        let mut role_buf: Vec<u8> = Vec::new();
        assert!(!roles(8, 3, false, Some(&mut role_buf)));
        assert_eq!(0, role_buf.len());
        assert!(roles(8, 3, true, Some(&mut role_buf)));
        assert!(!roles(8, 3, true, Some(&mut role_buf)));
        assert!(std::str::from_utf8(&role_buf).expect("utf8").contains(
            "tf_inkling2_loop_roles_norm+tf_inkling2_loop_roles_zeta+tf_inkling2_loop_roles_blend"
        ));
    }

    /// Mirrors `explain_test.zig:244  test "TF_EXPLAIN depth names all three dispatches and stays opt-in"`.
    #[test]
    fn depth_names_all_three_dispatches_and_stays_opt_in() {
        let _guard = test_guard();
        let mut buf: Vec<u8> = Vec::new();
        let launch = decode_depth::geometry(16384, 2, 64).unwrap();
        assert!(!depth(launch, false, Some(&mut buf)));
        assert_eq!(0, buf.len());
        assert!(depth(launch, true, Some(&mut buf)));
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert!(text.contains("tf_ink2_attn_depth_raw+tf_ink2_attn_depth_fold+tf_ink2_merge"));
        assert!(text.contains("context=8192 "));
        assert!(text.contains("live_keys=16385;"));
        let before = buf.len();
        let next = decode_depth::geometry(16385, 2, 64).unwrap();
        assert!(!depth(next, true, Some(&mut buf)));
        assert_eq!(before, buf.len());
        let further = decode_depth::geometry(17408, 2, 64).unwrap();
        assert!(depth(further, true, Some(&mut buf)));
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert!(text.contains("live_keys=17409;"));
    }
}
