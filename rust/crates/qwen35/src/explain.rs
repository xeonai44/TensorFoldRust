//! Qwen3.5's native Metal path explanations; the forward selectors remain
//! authoritative.
//!
//! Port of `zig/src/families/qwen3_5/explain.zig` (129 lines), emitting
//! through `tensorfold_core::explain`. The captured writer is any safe
//! `std::io::Write` (upstream's `?*std.Io.Writer`), and every selector keeps
//! its return value unchanged when the switch is off.

use std::io::Write;

use tensorfold_core::explain::{self, Group, Key, Shape};

/// The registered QMM projection's name and stored format tag
/// (`explain.zig:6  fn projectionName`).
fn projection_name(n: usize, k: usize) -> Option<(&'static str, u16)> {
    match (n, k) {
        (6144, 2048) => Some(("qmm_6144_2048", 1)),
        (2048, 2048) => Some(("qmm_2048_2048", 2)),
        (16, 2048) => Some(("qmm_16_2048", 3)),
        (4096, 2048) => Some(("qmm_4096_2048", 4)),
        (512, 2048) => Some(("qmm_512_2048", 5)),
        (2048, 6144) => Some(("qmm_2048_6144", 6)),
        (248320, 2048) => Some(("qmm_248320_2048", 7)),
        _ => None,
    }
}

/// Reports one of the fixed QMM projections by its n/k pair; unregistered
/// shapes return `None` (`explain.zig:18  pub fn projection`).
pub fn projection(
    n: usize,
    k: usize,
    rows: usize,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> Option<&'static str> {
    let (name, format) = projection_name(n, k)?;
    let key = Key {
        group: Group::QwenMetalProjection,
        shape: Shape {
            rows: explain::row_class(rows),
            n: n as u32,
            k: k as u32,
            format,
            ..Shape::default()
        },
    };
    let _ = explain::emit(
        on,
        key,
        name,
        "other fixed QMM kernels: their n/k differs; rows use the same affine decoder and arithmetic",
        writer,
    );
    Some(name)
}

/// `explain.zig:33  pub fn reportProjection`.
pub fn report_projection(n: usize, k: usize, rows: usize) {
    let _ = projection(n, k, rows, explain::enabled(), None);
}

/// Paged and contiguous attention kernel decisions (`explain.zig:37
/// pub fn attention`).
pub fn attention(
    paged: bool,
    rows: usize,
    context: usize,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> bool {
    let key = Key {
        group: Group::QwenMetalAttention,
        shape: Shape {
            rows: explain::row_class(rows),
            context: explain::context_class(context),
            flags: u32::from(paged),
            ..Shape::default()
        },
    };
    let chosen = if paged {
        "qwen35_keys_paged + qwen35_attn_partial_paged + attn_merge"
    } else {
        "qwen35_keys + attn_partial + attn_merge"
    };
    let alternatives = if paged {
        "contiguous kernels: this cache has a paged layout; merging partials is still required"
    } else {
        "paged kernels: this cache has contiguous storage; merging partials is still required"
    };
    let _ = explain::emit(on, key, chosen, alternatives, writer);
    paged
}

/// `explain.zig:60  pub fn reportAttention`.
pub fn report_attention(paged: bool, rows: usize, context: usize) {
    let _ = attention(paged, rows, context, explain::enabled(), None);
}

/// GDN recurrence kernel decisions (`explain.zig:64  pub fn recurrence`).
pub fn recurrence(record: bool, rows: usize, on: bool, writer: Option<&mut dyn Write>) -> bool {
    let key = Key {
        group: Group::QwenMetalRecurrence,
        shape: Shape {
            rows: explain::row_class(rows),
            flags: u32::from(record),
            ..Shape::default()
        },
    };
    let chosen = if record {
        "gdn_pre + gdn_chain(record=1) + gdn_post"
    } else {
        "gdn_pre + gdn_chain(record=0) + gdn_post"
    };
    let alternatives = if record {
        "no alternate recurrence kernel: snapshot recording is required for draft acceptance/replay"
    } else {
        "no alternate recurrence kernel: snapshot writes are omitted because this forward does not record"
    };
    let _ = explain::emit(on, key, chosen, alternatives, writer);
    record
}

/// `explain.zig:87  pub fn reportRecurrence`.
pub fn report_recurrence(record: bool, rows: usize) {
    let _ = recurrence(record, rows, explain::enabled(), None);
}

/// Tied affine head decisions (`explain.zig:91  pub fn head`).
pub fn head(all: bool, rows: usize, on: bool, writer: Option<&mut dyn Write>) -> bool {
    let key = Key {
        group: Group::QwenMetalHead,
        shape: Shape {
            rows: explain::row_class(rows),
            flags: u32::from(all),
            ..Shape::default()
        },
    };
    let chosen = if all {
        "qmm_248320_2048 (all rows)"
    } else {
        "qmm_248320_2048 (last row only)"
    };
    let alternatives = if all {
        "last-only: verification requested every row's logits; same head kernel, different row count"
    } else {
        "all-rows: only the final row's logits are required; avoids unnecessary vocabulary work"
    };
    let _ = explain::emit(on, key, chosen, alternatives, writer);
    all
}

/// `explain.zig:114  pub fn reportHead`.
pub fn report_head(all: bool, rows: usize) {
    let _ = head(all, rows, explain::enabled(), None);
}

/// Wide-lane admission choice (`explain.zig:118  pub fn width`).
pub fn width(value: u32, on: bool, writer: Option<&mut dyn Write>) -> u32 {
    let key = Key {
        group: Group::QwenMetalLanes,
        shape: Shape {
            rows: value,
            flags: 1,
            ..Shape::default()
        },
    };
    let alternatives = if value > 1 {
        "one-row lanes: real-weight wide multi-row output and committed state matched exactly"
    } else {
        "wide lanes: real-weight exactness qualification failed; one-row rounds retained"
    };
    let chosen = if value > 1 {
        "wide lanes (window_rows=16)"
    } else {
        "one-row lanes"
    };
    let _ = explain::emit(on, key, chosen, alternatives, writer);
    value
}

/// `explain.zig:129  pub fn reportWidth`.
pub fn report_width(value: u32) {
    let _ = width(value, explain::enabled(), None);
}

/// Paged KV storage choice (`explain.zig:133  pub fn storage`).
pub fn storage(paged: bool, on: bool, writer: Option<&mut dyn Write>) -> bool {
    let key = Key {
        group: Group::QwenMetalLanes,
        shape: Shape {
            format: 1,
            flags: u32::from(paged),
            ..Shape::default()
        },
    };
    let alternatives = if paged {
        "contiguous KV: paged storage was enabled and admitted; a full pool returns LaneMemory, not a silent layout fallback"
    } else {
        "paged KV: paged storage was not selected; contiguous streams use their existing capacity"
    };
    let chosen = if paged {
        "paged KV lanes"
    } else {
        "contiguous KV lanes"
    };
    let _ = explain::emit(on, key, chosen, alternatives, writer);
    paged
}

/// `explain.zig:153  pub fn reportStorage`.
pub fn report_storage(paged: bool) {
    let _ = storage(paged, explain::enabled(), None);
}
