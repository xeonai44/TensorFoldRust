//! Pure Inkling 2 Mini runtime launch geometry and independent FP64
//! references.
//!
//! Port of `zig/src/families/inkling2/metal/runtime_plan.zig` (247 lines) and
//! its host walks `runtime_kernels_test.zig` (156 lines, 7 tests).
//!
//! Labelled adaptations:
//! - `CopyRowsArgs` is the existing [`crate::reset_batch::CopyArgs`] (upstream
//!   imports `metal/glue_plan.zig`'s `reset_batch.CopyArgs`, whose host half
//!   is `reset_batch.rs`).
//! - The shader-source identity walk uses byte-identical copies of
//!   `zig/kernels/metal/inkling2/runtime.metal` and `runtime_conv.metal`
//!   (`tests/fixtures/inkling2_runtime.metal`, `inkling2_runtime_conv.metal`;
//!   `cmp` verified) through [`normalize_source`], a safe port of
//!   `zig/kernels/metal/threadgroup_source.zig`'s duplicate-reservation
//!   removal. Rust has no `metal/model` or build-generated `kernel_sources`
//!   module, so the identity check compares the one exported
//!   [`runtime_source`] against the normalized fixture pair and the
//!   `runtime_names` table mirrored from `metal/model.zig:80` in the test.
//! - `round_bf16` takes any value convertible to `f64` (upstream `anytype`).

/// Upstream: `runtime_plan.zig:4  pub const hidden`.
pub const HIDDEN: usize = 2304;
/// Upstream: `runtime_plan.zig:5  pub const block_slots`.
pub const BLOCK_SLOTS: usize = 4;
/// Upstream: `runtime_plan.zig:6  pub const tap_channels`.
pub const TAP_CHANNELS: usize = 4;
/// Upstream: `runtime_plan.zig:7  pub const max_rows`.
pub const MAX_ROWS: usize = 1024;
/// Upstream: `runtime_plan.zig:8  pub const max_stage_rows`.
pub const MAX_STAGE_ROWS: usize = 1024;
/// Upstream: `runtime_plan.zig:9  pub const batch_rows`.
pub const BATCH_ROWS: usize = 32;
/// Upstream: `runtime_plan.zig:10  pub const visit_slots`.
pub const VISIT_SLOTS: usize = 48;
/// Upstream: `runtime_plan.zig:11  pub const window_rows`.
pub const WINDOW_ROWS: usize = 16;
/// Upstream: `runtime_plan.zig:12  pub const conv_states`.
pub const CONV_STATES: usize = 4;
/// Upstream: `runtime_plan.zig:13  pub const conv_widths`.
pub const CONV_WIDTHS: [usize; CONV_STATES] = [1024, 1024, 2304, 2304];
/// Upstream: `runtime_plan.zig:14  pub const conv_row_values`.
pub const CONV_ROW_VALUES: usize = 1024 + 1024 + 2304 + 2304;
/// Upstream: `runtime_plan.zig:15  pub const threads`.
pub const THREADS: u32 = 256;

pub use crate::reset_batch::CopyArgs as CopyRowsArgs;

/// Upstream: `runtime_plan.zig:18  pub const RuntimeArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeArgs {
    pub count: u32,
    pub boundary: u32,
}

/// Upstream: `runtime_plan.zig:19  pub const StageConvArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageConvArgs {
    pub rows: u32,
    pub width: u32,
    pub commit: u32,
    pub pairs: u32,
}

/// Upstream: `runtime_plan.zig:20  pub const InkConvSeg`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InkConvSeg {
    pub hist0: u64,
    pub raw0: u64,
    pub staged0: u64,
    pub out0: u64,
    pub hist1: u64,
    pub raw1: u64,
    pub staged1: u64,
    pub out1: u64,
    pub rows: u32,
    pub commit: u32,
}

/// Upstream: `runtime_plan.zig:32  pub const StageConvSegsArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageConvSegsArgs {
    pub width: u32,
    pub n_segs: u32,
    pub pairs: u32,
}

/// Upstream: `runtime_plan.zig:33  pub const CommitHistoriesArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitHistoriesArgs {
    pub offset: u32,
    pub slots: u32,
    pub tap_rows: u32,
}

/// Upstream: `runtime_plan.zig:35  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    CopyBf16,
    CopyF32,
    Widen,
    AttentionPartial,
    MlpPartial,
    CaptureTap,
    StageConv,
    StageConvSegs,
    StageConvStatic,
    CommitHistories,
    CopyBf16Rows,
}

impl Kind {
    /// Declaration order, matching `std.enums.values(Kind)`.
    pub const ALL: [Kind; 11] = [
        Kind::CopyBf16,
        Kind::CopyF32,
        Kind::Widen,
        Kind::AttentionPartial,
        Kind::MlpPartial,
        Kind::CaptureTap,
        Kind::StageConv,
        Kind::StageConvSegs,
        Kind::StageConvStatic,
        Kind::CommitHistories,
        Kind::CopyBf16Rows,
    ];

    /// Upstream: `runtime_plan.zig:48  pub fn symbol`.
    #[must_use]
    pub fn symbol(self) -> &'static str {
        match self {
            Kind::CopyBf16 => "tf_ink2_copy_bf16",
            Kind::CopyF32 => "tf_ink2_copy_f32",
            Kind::Widen => "tf_ink2_widen",
            Kind::AttentionPartial => "tf_ink2_attention_partial",
            Kind::MlpPartial => "tf_ink2_mlp_partial",
            Kind::CaptureTap => "tf_ink2_capture_tap",
            Kind::StageConv => "tf_ink2_stage_conv",
            Kind::StageConvSegs => "tf_ink2_stage_conv_segs",
            Kind::StageConvStatic => "tf_ink2_stage_conv_static",
            Kind::CommitHistories => "tf_ink2_commit_histories",
            Kind::CopyBf16Rows => "tf_ink2_copy_bf16_rows",
        }
    }

    /// Upstream: `runtime_plan.zig:63  pub fn label`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Kind::CopyBf16 => "metal inkling2 runtime copy_bf16 tf_ink2_copy_bf16",
            Kind::CopyF32 => "metal inkling2 runtime copy_f32 tf_ink2_copy_f32",
            Kind::Widen => "metal inkling2 runtime widen tf_ink2_widen",
            Kind::AttentionPartial => {
                "metal inkling2 runtime attention_partial tf_ink2_attention_partial"
            }
            Kind::MlpPartial => "metal inkling2 runtime mlp_partial tf_ink2_mlp_partial",
            Kind::CaptureTap => "metal inkling2 runtime capture_tap tf_ink2_capture_tap",
            Kind::StageConv => "metal inkling2 runtime stage_conv tf_ink2_stage_conv",
            Kind::StageConvSegs => "metal inkling2 runtime stage_conv_segs tf_ink2_stage_conv_segs",
            Kind::StageConvStatic => {
                "metal inkling2 runtime stage_conv_static tf_ink2_stage_conv_static"
            }
            Kind::CommitHistories => {
                "metal inkling2 runtime commit_histories tf_ink2_commit_histories"
            }
            Kind::CopyBf16Rows => "metal inkling2 runtime copy_bf16_rows tf_ink2_copy_bf16_rows",
        }
    }
}

/// `k` is 1 for moves, boundary/tap channel, stage_conv mode
/// (`commit|(pairs-1)<<1`), or commit_histories offset.
///
/// Upstream: `runtime_plan.zig:81  pub const Call`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
}

/// Upstream: `runtime_plan.zig:82  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub count: usize,
    pub threads: u32,
    pub tg_memory: u32,
}

/// Upstream: `runtime_plan.zig:84  pub fn stagePairs`.
#[must_use]
pub fn stage_pairs(k: usize) -> usize {
    (k >> 1) + 1
}

/// Upstream: `runtime_plan.zig:88  pub fn stageCommit`.
#[must_use]
pub fn stage_commit(k: usize) -> bool {
    (k & 1) != 0
}

/// Upstream: `runtime_plan.zig:92  pub fn segCount`.
#[must_use]
pub fn seg_count(total_rows: usize) -> usize {
    if total_rows >= 16 {
        return 4;
    }
    if total_rows >= 6 {
        return 3;
    }
    if total_rows >= 2 {
        return 2;
    }
    1
}

/// Upstream: `runtime_plan.zig:99  pub fn valid`.
#[must_use]
pub fn valid(kind: Kind, c: Call) -> bool {
    if c.rows == 0 || c.n == 0 {
        return false;
    }
    let max = u32::MAX as usize;
    let Some(rows3) = c.rows.checked_add(3) else {
        return false;
    };
    match kind {
        Kind::StageConv => {
            c.rows <= MAX_STAGE_ROWS
                && c.k <= 3
                && rows3 <= max / c.n
                && stage_pairs(c.k) <= max / c.n
        }
        Kind::StageConvSegs | Kind::StageConvStatic => {
            c.rows <= MAX_STAGE_ROWS
                && c.k <= 3
                && c.n <= HIDDEN
                && rows3 <= max / c.n
                && stage_pairs(c.k) <= max / c.n
        }
        Kind::CommitHistories => {
            c.rows <= VISIT_SLOTS && c.n >= 3 && c.n <= 3 + BATCH_ROWS && c.k + 3 <= c.n
        }
        _ => {
            if c.rows > MAX_ROWS || c.rows > max / c.n {
                return false;
            }
            match kind {
                Kind::CopyBf16 | Kind::CopyF32 => c.k == 1,
                Kind::CopyBf16Rows => c.k == 1 && c.n == HIDDEN,
                Kind::CaptureTap => c.n == HIDDEN && c.k < TAP_CHANNELS,
                Kind::Widen | Kind::AttentionPartial | Kind::MlpPartial => {
                    c.n == HIDDEN
                        && match kind {
                            Kind::AttentionPartial => c.k <= BLOCK_SLOTS,
                            _ => c.k == 1,
                        }
                }
                Kind::StageConv
                | Kind::StageConvSegs
                | Kind::StageConvStatic
                | Kind::CommitHistories => unreachable!(),
            }
        }
    }
}

/// Upstream: `runtime_plan.zig:121  pub fn geometry`.
#[must_use]
pub fn geometry(c: Call) -> Geometry {
    Geometry {
        count: c.rows * c.n,
        threads: THREADS,
        tg_memory: 0,
    }
}

/// Upstream: `runtime_plan.zig:125  pub fn dispatchCount`.
#[must_use]
pub fn dispatch_count(kind: Kind, c: Call) -> usize {
    match kind {
        Kind::StageConv | Kind::StageConvSegs | Kind::StageConvStatic => stage_pairs(c.k) * c.n,
        Kind::CommitHistories => c.rows * 3 * CONV_ROW_VALUES,
        _ => c.rows * c.n,
    }
}

/// Values in the destination outputs for one launch.
///
/// Upstream: `runtime_plan.zig:134  pub fn outputCount`.
#[must_use]
pub fn output_count(kind: Kind, c: Call) -> usize {
    match kind {
        Kind::CaptureTap => c.rows * c.n * TAP_CHANNELS,
        Kind::StageConv => stage_pairs(c.k) * (6 + c.rows) * c.n,
        Kind::StageConvSegs => stage_pairs(c.k) * (6 * seg_count(c.rows) + c.rows) * c.n,
        Kind::StageConvStatic => stage_pairs(c.k) * (6 * seg_count(c.rows) + 2 * c.rows) * c.n,
        Kind::CommitHistories => c.rows * 3 * CONV_ROW_VALUES,
        _ => c.rows * c.n,
    }
}

/// Upstream: `runtime_plan.zig:145  pub fn args`.
///
/// # Panics
/// When `valid(kind, c)` is false (upstream debug assert).
#[must_use]
pub fn args(kind: Kind, c: Call) -> RuntimeArgs {
    assert!(valid(kind, c));
    RuntimeArgs {
        count: (c.rows * c.n) as u32,
        boundary: if kind == Kind::AttentionPartial || kind == Kind::CaptureTap {
            c.k as u32
        } else {
            0
        },
    }
}

/// Upstream: `runtime_plan.zig:150  pub fn copyRowsArgs`.
///
/// # Panics
/// When `valid(CopyBf16Rows, c)` is false (upstream debug assert).
#[must_use]
pub fn copy_rows_args(c: Call) -> CopyRowsArgs {
    assert!(valid(Kind::CopyBf16Rows, c));
    crate::reset_batch::copy_args(c.rows)
}

/// Upstream: `runtime_plan.zig:155  pub fn stageConvArgs`.
///
/// # Panics
/// When `valid(StageConv, c)` is false (upstream debug assert).
#[must_use]
pub fn stage_conv_args(c: Call) -> StageConvArgs {
    assert!(valid(Kind::StageConv, c));
    StageConvArgs {
        rows: c.rows as u32,
        width: c.n as u32,
        commit: u32::from(stage_commit(c.k)),
        pairs: stage_pairs(c.k) as u32,
    }
}

/// Upstream: `runtime_plan.zig:160  pub fn commitHistoriesArgs`.
///
/// # Panics
/// When `valid(CommitHistories, c)` is false (upstream debug assert).
#[must_use]
pub fn commit_histories_args(c: Call) -> CommitHistoriesArgs {
    assert!(valid(Kind::CommitHistories, c));
    CommitHistoriesArgs {
        offset: c.k as u32,
        slots: c.rows as u32,
        tap_rows: c.n as u32,
    }
}

/// Completed blocks are `[row][four BF16 blocks][H]`; the separate partial is
/// not stored here.
///
/// Upstream: `runtime_plan.zig:166  pub fn blockOffset`.
///
/// # Panics
/// When `row >= MAX_ROWS` or `boundary` is outside `1..=BLOCK_SLOTS`.
#[must_use]
pub fn block_offset(row: usize, boundary: usize) -> usize {
    assert!(
        row < MAX_ROWS && (1..=BLOCK_SLOTS).contains(&boundary),
        "block offset out of range"
    );
    (row * BLOCK_SLOTS + boundary - 1) * HIDDEN
}

/// DSpark features are `[row][four taps][H]`; a capture launch writes one tap
/// channel.
///
/// Upstream: `runtime_plan.zig:172  pub fn tapOffset`.
///
/// # Panics
/// When `row >= MAX_ROWS` or `channel >= TAP_CHANNELS`.
#[must_use]
pub fn tap_offset(row: usize, channel: usize) -> usize {
    assert!(
        row < MAX_ROWS && channel < TAP_CHANNELS,
        "tap offset out of range"
    );
    (row * TAP_CHANNELS + channel) * HIDDEN
}

/// Round through binary32 and nearest-even BF16, returning an exactly
/// representable FP64 value.
///
/// Upstream: `runtime_plan.zig:178  pub fn roundBf16`.
#[must_use]
pub fn round_bf16<V: Into<f64>>(v: V) -> f64 {
    let x = v.into() as f32;
    let bits = x.to_bits();
    let rounded: u16 = if x.is_nan() {
        ((bits >> 16) | 0x40) as u16
    } else {
        ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16
    };
    f64::from(f32::from_bits(u32::from(rounded) << 16))
}

/// Boundary restarts the FP32 partial; otherwise the two exact BF16 inputs
/// undergo one FP32 add.
///
/// Upstream: `runtime_plan.zig:190  pub fn attentionPartial`.
///
/// # Panics
/// When `boundary > BLOCK_SLOTS` (upstream debug assert).
#[must_use]
pub fn attention_partial(p: f32, x: f32, boundary: usize) -> f64 {
    assert!(boundary <= BLOCK_SLOTS, "boundary out of range");
    if boundary != 0 {
        f64::from(x)
    } else {
        f64::from(p + x)
    }
}

/// FP32 residual addition followed by the required BF16 endpoint.
///
/// Upstream: `runtime_plan.zig:196  pub fn mlpPartial`.
#[must_use]
pub fn mlp_partial(t: f32, x: f32) -> f64 {
    round_bf16(t + x)
}

/// Upstream: `runtime_plan.zig:200  pub fn stageConvRef`.
///
/// # Panics
/// When slice lengths disagree with `width`/`rows` (upstream debug asserts).
pub fn stage_conv_ref(
    hist_before: &[u16],
    raw: &[u16],
    width: usize,
    rows: usize,
    commit: bool,
    hist_out: &mut [u16],
    staged_out: &mut [u16],
) {
    assert!(hist_before.len() == 3 * width && raw.len() == rows * width);
    assert!(hist_out.len() == 3 * width && staged_out.len() == (3 + rows) * width);
    staged_out[..3 * width].copy_from_slice(hist_before);
    staged_out[3 * width..].copy_from_slice(raw);
    if !commit {
        hist_out.copy_from_slice(hist_before);
        return;
    }
    if rows == 1 {
        hist_out[..2 * width].copy_from_slice(&hist_before[width..3 * width]);
        hist_out[2 * width..3 * width].copy_from_slice(raw);
    } else if rows == 2 {
        hist_out[..width].copy_from_slice(&hist_before[2 * width..3 * width]);
        hist_out[width..3 * width].copy_from_slice(raw);
    } else {
        hist_out.copy_from_slice(&raw[(rows - 3) * width..rows * width]);
    }
}

/// Upstream: `runtime_plan.zig:220  pub fn fromBf16`.
#[must_use]
pub fn from_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Upstream: `runtime_plan.zig:224  pub fn stageConvStaticRef`.
///
/// # Panics
/// When slice lengths disagree with `width`/`rows` (upstream debug asserts).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn stage_conv_static_ref(
    hist_before: &[u16],
    raw: &[u16],
    weight: &[u16],
    width: usize,
    rows: usize,
    commit: bool,
    hist_out: &mut [u16],
    staged_out: &mut [u16],
    conv_out: &mut [f64],
) {
    stage_conv_ref(hist_before, raw, width, rows, commit, hist_out, staged_out);
    let inv = 1.0 / 5.0_f64.sqrt();
    for (r, out_row) in conv_out.chunks_exact_mut(width).take(rows).enumerate() {
        for (ch, out) in out_row.iter_mut().enumerate() {
            let mut sum = f64::from(from_bf16(staged_out[(3 + r) * width + ch]));
            for tap in 0..4 {
                sum += f64::from(from_bf16(weight[ch * 4 + tap]))
                    * f64::from(from_bf16(staged_out[(r + tap) * width + ch]));
            }
            *out = sum * inv;
        }
    }
}

/// Upstream: `runtime_plan.zig:234  pub fn commitHistoriesRef`.
///
/// # Panics
/// When slice lengths disagree with `slots`/`tap_rows` or `offset + 3 >
/// tap_rows` (upstream debug asserts).
pub fn commit_histories_ref(
    taps: &[u16],
    conv_out: &mut [u16],
    slots: usize,
    tap_rows: usize,
    offset: usize,
) {
    assert!(
        taps.len() == slots * tap_rows * CONV_ROW_VALUES
            && conv_out.len() == slots * 3 * CONV_ROW_VALUES
    );
    assert!(offset + 3 <= tap_rows);
    for slot in 0..slots {
        let mut tap_base = slot * tap_rows * CONV_ROW_VALUES;
        let mut conv_base = slot * 3 * CONV_ROW_VALUES;
        for w in CONV_WIDTHS {
            let src = tap_base + offset * w;
            conv_out[conv_base..conv_base + 3 * w].copy_from_slice(&taps[src..src + 3 * w]);
            tap_base += tap_rows * w;
            conv_base += 3 * w;
        }
    }
}

const RESERVATION_NAME: &[u8] = b"max_total_threads_per_threadgroup";
const RUNTIME_METAL: &str = include_str!("../tests/fixtures/inkling2_runtime.metal");
const RUNTIME_CONV_METAL: &str = include_str!("../tests/fixtures/inkling2_runtime_conv.metal");

fn skip_quoted(source: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    while i < source.len() {
        if source[i] == b'\\' {
            i += usize::from(i + 1 < source.len());
        } else if source[i] == source[start] {
            return i + 1;
        }
        i += 1;
    }
    source.len()
}

fn same_ws(a: &[u8], b: &[u8]) -> bool {
    let (mut i, mut j) = (0, 0);
    loop {
        while i < a.len() && a[i].is_ascii_whitespace() {
            i += 1;
        }
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if i == a.len() || j == b.len() {
            return i == a.len() && j == b.len();
        }
        if a[i] != b[j] {
            return false;
        }
        i += 1;
        j += 1;
    }
}

fn starts_with(source: &[u8], at: usize, needle: &[u8]) -> bool {
    source.get(at..).is_some_and(|s| s.starts_with(needle))
}

fn find_from(source: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    source
        .get(from..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

#[derive(Clone)]
struct Reservation {
    value: Vec<u8>,
    start: usize,
    end: usize,
    standalone: bool,
}

/// A bad threadgroup reservation in Metal source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormalizeError;

/// Safe port of `zig/kernels/metal/threadgroup_source.zig` `write` (only
/// duplicate attribute spans are removed; comments, declarations and kernel
/// bodies retain their bytes).
///
/// # Errors
/// [`NormalizeError`] for a malformed, conflicting or repeated reservation
/// attribute.
pub fn normalize_source(source: &[u8]) -> Result<Vec<u8>, NormalizeError> {
    let mut out: Vec<u8> = Vec::with_capacity(source.len());
    let mut cursor = 0;
    let mut copied = 0;
    let mut previous: Option<Reservation> = None;
    while cursor < source.len() {
        if starts_with(source, cursor, b"//") {
            cursor = source[cursor..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(source.len(), |i| cursor + i + 1);
            continue;
        }
        if starts_with(source, cursor, b"/*") {
            cursor = find_from(source, cursor + 2, b"*/").ok_or(NormalizeError)? + 2;
            continue;
        }
        if source[cursor] == b'"' || source[cursor] == b'\'' {
            cursor = skip_quoted(source, cursor);
            continue;
        }
        if starts_with(source, cursor, b"[[") {
            let end = find_from(source, cursor + 2, b"]]").ok_or(NormalizeError)? + 2;
            let attrs = &source[cursor + 2..end - 2];
            if let Some(at) = find_from(attrs, 0, RESERVATION_NAME) {
                if attrs
                    .windows(RESERVATION_NAME.len())
                    .filter(|w| *w == RESERVATION_NAME)
                    .count()
                    != 1
                {
                    return Err(NormalizeError);
                }
                let mut open = at + RESERVATION_NAME.len();
                while open < attrs.len() && attrs[open].is_ascii_whitespace() {
                    open += 1;
                }
                if open == attrs.len() || attrs[open] != b'(' {
                    return Err(NormalizeError);
                }
                let mut close = open + 1;
                let mut depth: usize = 1;
                while close < attrs.len() && depth != 0 {
                    if attrs[close] == b'(' {
                        depth += 1;
                    }
                    if attrs[close] == b')' {
                        depth -= 1;
                    }
                    close += 1;
                }
                if depth != 0 || close == open + 2 {
                    return Err(NormalizeError);
                }
                let value = attrs[open + 1..close - 1].to_vec();
                let standalone = same_ws(attrs, &attrs[at..close]);
                let stop = end + usize::from(end < source.len() && source[end] == b'\n');
                out.extend_from_slice(&source[copied..cursor]);
                if let Some(p) = previous.take() {
                    if !same_ws(&p.value, &value) {
                        return Err(NormalizeError);
                    }
                    if standalone {
                        copied = stop;
                        cursor = stop;
                        continue;
                    }
                    if !p.standalone {
                        return Err(NormalizeError);
                    }
                    out.drain(p.start..p.end);
                }
                let start = out.len();
                out.extend_from_slice(&source[cursor..stop]);
                previous = Some(Reservation {
                    value,
                    start,
                    end: out.len(),
                    standalone,
                });
                copied = stop;
                cursor = stop;
                continue;
            }
            cursor = end;
            continue;
        }
        if b"{};".contains(&source[cursor]) {
            previous = None;
        }
        cursor += 1;
    }
    out.extend_from_slice(&source[copied..]);
    Ok(out)
}

/// The one normalized Mini runtime source: `runtime.metal` + newline +
/// `runtime_conv.metal` from the byte-identical fixture copies.
///
/// Upstream: `zig/kernels/metal/inkling2/runtime_sources.zig:3`
/// (`guard.normalize(@embedFile("runtime.metal") ++ "\n" ++
/// @embedFile("runtime_conv.metal"))`).
#[must_use]
pub fn runtime_source() -> &'static str {
    static SOURCE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        let mut raw = String::with_capacity(RUNTIME_METAL.len() + 1 + RUNTIME_CONV_METAL.len());
        raw.push_str(RUNTIME_METAL);
        raw.push('\n');
        raw.push_str(RUNTIME_CONV_METAL);
        let normalized = normalize_source(raw.as_bytes())
            .expect("embedded Inkling 2 Mini runtime source has consistent reservations");
        String::from_utf8(normalized).expect("embedded Metal source is UTF-8")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(want: f64, got: f64) {
        if want == got {
            return;
        }
        assert!((want - got).abs() <= 1e-12, "want {want}, got {got}");
    }

    /// `metal/model.zig:80  pub const runtime_names` (mirrored; Rust has no
    /// host `metal/model.rs`).
    const MODEL_RUNTIME_NAMES: [&str; 11] = [
        "tf_ink2_copy_bf16",
        "tf_ink2_copy_f32",
        "tf_ink2_widen",
        "tf_ink2_attention_partial",
        "tf_ink2_mlp_partial",
        "tf_ink2_capture_tap",
        "tf_ink2_stage_conv",
        "tf_ink2_stage_conv_segs",
        "tf_ink2_stage_conv_static",
        "tf_ink2_commit_histories",
        "tf_ink2_copy_bf16_rows",
    ];

    /// Upstream: `runtime_kernels_test.zig:13`.
    #[test]
    fn runtime_source_is_the_one_exported_source_and_every_helper_has_one_launch_record() {
        let shader = runtime_source();
        assert_eq!(shader, runtime_source());
        let records = &tensorfold_core::contract::inkling2_runtime_metal_records::RECORDS;
        assert_eq!(Kind::ALL.len(), MODEL_RUNTIME_NAMES.len());
        assert_eq!(Kind::ALL.len(), records.len());
        for ((kind, record), runtime_name) in Kind::ALL
            .iter()
            .zip(records.iter())
            .zip(MODEL_RUNTIME_NAMES.iter())
        {
            assert_eq!(kind.label(), record.name);
            assert_eq!(kind.symbol(), *runtime_name);
            let decl = format!("{}(", kind.symbol());
            assert_eq!(1, shader.matches(&decl).count());
            assert_eq!(THREADS, record.threads);
            assert_eq!(record.threads, record.reserved);
            assert_eq!(0, record.tg_memory);
            let reserved = format!(
                "[[max_total_threads_per_threadgroup({})]]\nkernel void {}(",
                record.threads,
                kind.symbol()
            );
            assert_eq!(1, shader.matches(&reserved).count());
            // a repeated attribute makes the M5 Metal compiler refuse the whole library (LibraryLoad)
            let doubled = format!(
                "[[max_total_threads_per_threadgroup({})]]\n{}",
                record.threads, reserved
            );
            assert_eq!(0, shader.matches(&doubled).count());
        }
        assert_eq!(1, shader.matches("#pragma METAL fp contract(off)").count());
        assert_eq!(
            1,
            shader
                .matches("struct InkRuntimeArgs { uint count, boundary; };")
                .count()
        );
        assert_eq!(
            1,
            shader
                .matches("struct InkCopyRowsArgs { uint count, width, x_stride, y_stride; };")
                .count()
        );
    }

    /// Upstream: `runtime_kernels_test.zig:40`.
    #[test]
    fn linear_launches_bind_h2304_rows_and_the_exact_eight_byte_argument_abi() {
        assert_eq!(8, std::mem::size_of::<RuntimeArgs>());
        assert_eq!(0, std::mem::offset_of!(RuntimeArgs, count));
        assert_eq!(4, std::mem::offset_of!(RuntimeArgs, boundary));
        for kind in Kind::ALL {
            if matches!(
                kind,
                Kind::StageConv
                    | Kind::StageConvSegs
                    | Kind::StageConvStatic
                    | Kind::CommitHistories
                    | Kind::CopyBf16Rows
            ) {
                continue;
            }
            let call = Call {
                rows: 7,
                n: HIDDEN,
                k: if kind == Kind::AttentionPartial { 4 } else { 1 },
            };
            assert!(valid(kind, call));
            let a = args(kind, call);
            assert_eq!((7 * HIDDEN) as u32, a.count);
            assert_eq!(
                if kind == Kind::AttentionPartial {
                    4
                } else if kind == Kind::CaptureTap {
                    1
                } else {
                    0
                },
                a.boundary
            );
            assert_eq!(7 * HIDDEN, geometry(call).count);
            assert_eq!(THREADS, geometry(call).threads);
            assert_eq!(0, geometry(call).tg_memory);
            let outputs = 7
                * HIDDEN
                * (if kind == Kind::CaptureTap {
                    TAP_CHANNELS
                } else {
                    1
                });
            assert_eq!(outputs, output_count(kind, call));
            assert!(!valid(
                kind,
                Call {
                    rows: 0,
                    n: HIDDEN,
                    k: call.k
                }
            ));
            if matches!(kind, Kind::CopyBf16 | Kind::CopyF32) {
                assert!(valid(
                    kind,
                    Call {
                        rows: 5,
                        n: 1024,
                        k: 1
                    }
                ));
            } else {
                assert!(!valid(
                    kind,
                    Call {
                        rows: 1,
                        n: HIDDEN - 1,
                        k: call.k
                    }
                ));
            }
        }
        let rows_call = Call {
            rows: 256,
            n: HIDDEN,
            k: 1,
        };
        let rows_args = copy_rows_args(rows_call);
        assert_eq!(16, std::mem::size_of::<CopyRowsArgs>());
        assert_eq!(4, std::mem::offset_of!(CopyRowsArgs, width));
        assert_eq!(8, std::mem::offset_of!(CopyRowsArgs, src_stride));
        assert_eq!(12, std::mem::offset_of!(CopyRowsArgs, dst_stride));
        assert_eq!((256 * HIDDEN) as u32, rows_args.count);
        assert_eq!((4 * HIDDEN) as u32, rows_args.src_stride);
        assert_eq!(HIDDEN as u32, rows_args.dst_stride);
        assert!(!valid(
            Kind::CopyBf16Rows,
            Call {
                rows: 256,
                n: 1024,
                k: 1
            }
        ));
        assert!(!valid(
            Kind::CopyBf16,
            Call {
                rows: 1,
                n: 0,
                k: 1
            }
        ));
        assert!(valid(
            Kind::AttentionPartial,
            Call {
                rows: 1,
                n: HIDDEN,
                k: 0
            }
        ));
        assert!(!valid(
            Kind::AttentionPartial,
            Call {
                rows: 1,
                n: HIDDEN,
                k: 5
            }
        ));
        assert!(!valid(
            Kind::Widen,
            Call {
                rows: 1,
                n: HIDDEN,
                k: 0
            }
        ));
        assert!(valid(
            Kind::CaptureTap,
            Call {
                rows: 1,
                n: HIDDEN,
                k: 3
            }
        ));
        assert!(!valid(
            Kind::CaptureTap,
            Call {
                rows: 1,
                n: HIDDEN,
                k: 4
            }
        ));
        assert_eq!(16, std::mem::size_of::<StageConvArgs>());
        assert_eq!(12, std::mem::size_of::<CommitHistoriesArgs>());
        assert_eq!(72, std::mem::size_of::<InkConvSeg>());
        assert!(valid(
            Kind::StageConv,
            Call {
                rows: MAX_ROWS,
                n: 2304,
                k: 1
            }
        ));
        assert!(valid(
            Kind::StageConv,
            Call {
                rows: 1,
                n: 1024,
                k: 3
            }
        ));
        assert!(!valid(
            Kind::StageConv,
            Call {
                rows: MAX_ROWS + 1,
                n: 2304,
                k: 1
            }
        ));
        assert!(!valid(
            Kind::StageConv,
            Call {
                rows: 1,
                n: 1024,
                k: 4
            }
        ));
        assert!(valid(
            Kind::CommitHistories,
            Call {
                rows: 48,
                n: 19,
                k: 16
            }
        ));
        assert!(!valid(
            Kind::CommitHistories,
            Call {
                rows: 49,
                n: 19,
                k: 1
            }
        ));
        assert!(!valid(
            Kind::CommitHistories,
            Call {
                rows: 48,
                n: 19,
                k: 17
            }
        ));
        let sc = stage_conv_args(Call {
            rows: 1,
            n: 1024,
            k: 3,
        });
        assert_eq!(1, sc.rows);
        assert_eq!(1024, sc.width);
        assert_eq!(1, sc.commit);
        assert_eq!(2, sc.pairs);
        let ch = commit_histories_args(Call {
            rows: 48,
            n: 19,
            k: 7,
        });
        assert_eq!(7, ch.offset);
        assert_eq!(48, ch.slots);
        assert_eq!(19, ch.tap_rows);
    }

    /// Upstream: `runtime_kernels_test.zig:100`.
    #[test]
    fn dspark_capture_channels_are_packed_row_tap_h_in_visit_order() {
        assert_eq!(4, TAP_CHANNELS);
        assert_eq!(0, tap_offset(0, 0));
        assert_eq!(HIDDEN, tap_offset(0, 1));
        assert_eq!(3 * HIDDEN, tap_offset(0, 3));
        assert_eq!(4 * HIDDEN, tap_offset(1, 0));
        assert_eq!(7 * HIDDEN, tap_offset(1, 3));
        assert_eq!(
            2 * 4 * HIDDEN,
            output_count(
                Kind::CaptureTap,
                Call {
                    rows: 2,
                    n: HIDDEN,
                    k: 0
                }
            )
        );
        assert_eq!(
            2 * HIDDEN,
            args(
                Kind::CaptureTap,
                Call {
                    rows: 2,
                    n: HIDDEN,
                    k: 0
                }
            )
            .count as usize
        );
    }

    /// Upstream: `runtime_kernels_test.zig:111`.
    #[test]
    fn four_completed_bf16_blocks_are_row_major_and_disjoint_from_the_partial_source() {
        assert_eq!(0, block_offset(0, 1));
        assert_eq!(3 * HIDDEN, block_offset(0, 4));
        assert_eq!(4 * HIDDEN, block_offset(1, 1));
        assert_eq!(15 * HIDDEN, block_offset(3, 4));
        let mut previous: usize = 0;
        for row in 0..4 {
            for boundary in 1..5 {
                let at = block_offset(row, boundary);
                if at != 0 {
                    assert_eq!(previous + HIDDEN, at);
                }
                previous = at;
            }
        }
        assert_eq!(4 * 4 * HIDDEN, previous + HIDDEN);
    }

    /// Upstream: `runtime_kernels_test.zig:125`.
    #[test]
    fn attention_restart_and_addition_references_cover_every_valid_boundary() {
        let partial: f32 = 1.5;
        let attention: f32 = -0.25;
        near(1.25, attention_partial(partial, attention, 0));
        for boundary in 1..5 {
            near(-0.25, attention_partial(partial, attention, boundary));
        }
        // One binary32 addition rounds this midpoint to one; unrounded FP64 addition would not.
        let ulp: f32 = 2f32.powi(-24);
        near(1.0, attention_partial(1.0, ulp, 0));
        assert!(attention_partial(1.0, ulp, 0) != 1.0 + f64::from(ulp));
        for boundary in 1..5 {
            near(f64::from(ulp), attention_partial(f32::NAN, ulp, boundary));
        }
    }

    /// Upstream: `runtime_kernels_test.zig:137`.
    #[test]
    fn mlp_partial_rounds_its_fp32_sum_to_nearest_even_bf16() {
        near(1.0, round_bf16(1.0_f32 + 1.0 / 256.0));
        near(1.015625, round_bf16(1.0_f32 + 3.0 / 256.0));
        near(1.0, mlp_partial(1.0, 0.00390625));
        near(1.015625, mlp_partial(1.0, 0.01171875));
        assert!(mlp_partial(1.0, 0.00390625) != 1.00390625);
    }

    /// Upstream: `runtime_kernels_test.zig:145`.
    #[test]
    fn copy_and_widening_witnesses_preserve_actual_bf16_and_fp32_values() {
        let bf_values = [-0.0_f32, 1.0, -2.5, 0.0078125, f32::INFINITY];
        for x in bf_values {
            let bits = crate::bf16_round::bits(x);
            let stored = f32::from_bits(u32::from(bits) << 16);
            assert_eq!(x.to_bits(), u32::from(bits) << 16);
            near(f64::from(x), f64::from(stored));
        }
        let f32_values = [-0.0_f32, 1.0_f32 + f32::EPSILON, -8192.25];
        for x in f32_values {
            let widened = (f64::from(x)) as f32;
            assert_eq!(x.to_bits(), widened.to_bits());
        }
    }
}
