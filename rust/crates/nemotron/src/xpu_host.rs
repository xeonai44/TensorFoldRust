//! Nemotron-H XPU host planning: checkpoint format admission, timing
//! median, window buckets and the decode options.
//!
//! Port of the host surface of `zig/src/families/nemotron/xpu_model.zig`,
//! `xpu_engine.zig` and `xpu_win.zig`. The Level Zero runtime, kernels and
//! buffers stay device-bound gaps.

/// Upstream split-K attention chunk (xpu_model.zig:17 `attn_chunk`).
pub const ATTN_CHUNK: u32 = 512;
/// Split-K scratch holds at least this many chunks (xpu_model.zig:18
/// `min_chunks`).
pub const MIN_CHUNKS: u32 = 64;
/// Longest context (xpu_model.zig:19 `max_ctx`).
pub const MAX_CTX: u32 = 1 << 20;
/// Argmax partials (xpu_model.zig:20 `argmax_parts`).
pub const ARGMAX_PARTS: u32 = 64;
/// Experts a routed row takes (xpu_model.zig:21 `top_k`).
pub const TOP_K: u32 = 6;
/// Row capacity of a window (xpu_win.zig:21 `max_rows`).
pub const MAX_ROWS: u32 = 16;
/// Default rows of the next window (xpu_win.zig:19 `default_rows`).
pub const DEFAULT_ROWS: u32 = 16;
/// Prompt rows a `nem_prow.cl` sub-group holds (xpu_win.zig:24 `p_rows`).
pub const P_ROWS: u32 = 8;

/// Why an XPU checkpoint is refused (xpu_model.zig:24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatError {
    UnsupportedFormat,
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FormatError::UnsupportedFormat => "UnsupportedFormat",
        })
    }
}

impl std::error::Error for FormatError {}

/// Rejects checkpoint tensor names the kernels do not read (NVFP4 experts,
/// FP8 Mamba projections) (xpu_model.zig:24 `checkFormat`).
///
/// # Errors
/// [`FormatError::UnsupportedFormat`] when a name carries an NVFP4 or FP8
/// scale suffix.
pub fn check_format<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<(), FormatError> {
    for name in names {
        if name.ends_with(".weight_scale_2") || name.ends_with(".input_scale") {
            return Err(FormatError::UnsupportedFormat);
        }
    }
    Ok(())
}

/// The median of `v`: sorted ascending, the middle element (xpu_engine.zig:30
/// `median`).
#[must_use]
pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
    v[v.len() / 2]
}

/// The row bucket for a window of `n` rows: 1, 2, 4, 8 or 16 at most
/// (xpu_win.zig:365 `bucket`).
#[must_use]
pub fn row_bucket(n: u32) -> usize {
    if n <= 1 {
        0
    } else if n <= 2 {
        1
    } else if n <= 4 {
        2
    } else if n <= 8 {
        3
    } else {
        4
    }
}

/// Engine decode options (xpu_engine.zig:14 `Options`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub context: usize,
    pub progress: bool,
    pub window_rows: u32,
    pub mtp: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            context: 4096,
            progress: false,
            window_rows: 0,
            mtp: false,
        }
    }
}

/// Why a window call is refused (xpu_win.zig:326 `forward`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowError {
    Invalid,
    ContextFull,
    TokenOutsideVocabulary,
}

impl std::fmt::Display for WindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WindowError::Invalid => "Invalid",
            WindowError::ContextFull => "ContextFull",
            WindowError::TokenOutsideVocabulary => "TokenOutsideVocabulary",
        })
    }
}

impl std::error::Error for WindowError {}

/// The argument checks of a window forward (xpu_win.zig:326): rows 1..=rcap,
/// head rows within rows, context left, prompt chunks only in place and with
/// one head row. `tokens`: the row count and whether any token is outside
/// the vocabulary.
///
/// # Errors
/// Each of the three refusals named.
pub fn check_window(
    n: u32,
    rcap: u32,
    head_rows: u32,
    pos: u32,
    cap: u32,
    inplace: bool,
) -> Result<(), WindowError> {
    if n == 0 || n > rcap || head_rows > n {
        return Err(WindowError::Invalid);
    }
    if pos.checked_add(n).is_none_or(|end| end > cap) {
        return Err(WindowError::ContextFull);
    }
    if n > MAX_ROWS && (!inplace || head_rows > 1) {
        return Err(WindowError::Invalid);
    }
    Ok(())
}

/// Whether every token is inside the vocabulary (xpu_win.zig:319
/// `uploadIds`).
///
/// # Errors
/// [`WindowError::TokenOutsideVocabulary`] for the first token at or past
/// `vocab`.
pub fn check_tokens(tokens: &[u32], vocab: u32) -> Result<(), WindowError> {
    if tokens.iter().any(|&t| t >= vocab) {
        return Err(WindowError::TokenOutsideVocabulary);
    }
    Ok(())
}

/// The thresholded top-k row count a routed MoE bucket covers (xpu_win.zig:21
/// `top_k`).
#[must_use]
pub fn window_top_k() -> u32 {
    TOP_K
}

/// Split-K chunks the attention scratch holds for a context capacity: at
/// least 64, else ceil(cap / 512) (xpu_model.zig:142 `max_chunks`).
#[must_use]
pub fn max_chunks(cap: u32) -> u32 {
    (cap.saturating_add(ATTN_CHUNK - 1) / ATTN_CHUNK).max(MIN_CHUNKS)
}

/// The split-K chunk count an attention step writes: max(1,
/// ceil((pos0 + n) / 512)) (xpu_win.zig:432 `nch_all`; xpu_win.zig:419
/// `nch1`).
#[must_use]
pub fn attn_chunks(pos0: u32, n: u32) -> u32 {
    ((pos0.saturating_add(n).saturating_add(ATTN_CHUNK - 1)) / ATTN_CHUNK).max(1)
}

/// Row block an attention launch covers: max(16, min(n,
/// (16 * max_chunks) / nch_all)) (xpu_win.zig:433 `blk`).
#[must_use]
pub fn attention_row_block(n: u32, pos0: u32, max_chunks: u32) -> u32 {
    let nch_all = attn_chunks(pos0, n);
    let sized = (MAX_ROWS.saturating_mul(max_chunks)) / nch_all;
    MAX_ROWS.max(n.min(sized))
}

/// Prompt sub-group count of `nem_prow.cl`: ceil(rows / 8) (xpu_win.zig:381,
/// 391 and 393).
#[must_use]
pub fn prompt_groups(rows: u32) -> u32 {
    rows.div_ceil(P_ROWS)
}

/// Routed expert groups a window runs: the distinct experts among the row
/// top-k picks, min(experts, rows * top_k) (xpu_win.zig:387 `ng`).
#[must_use]
pub fn expert_groups(n_routed_experts: u32, rows: u32) -> u32 {
    n_routed_experts.min(rows.saturating_mul(TOP_K))
}

/// The MTP drafter's counters (xpu_mtp.zig:24 `Stats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MtpStats {
    pub windows: u64,
    pub plain: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub tokens: u64,
    pub win_ns: u64,
    pub mtp_ns: u64,
    pub steps: u64,
    pub absorbs: u64,
}

/// Whether `t` is one of the configured EOS ids (xpu_mtp.zig:109 `isEos`;
/// xpu_engine.zig:245 `isEos`).
#[must_use]
pub fn is_eos(t: u32, eos: &[u32]) -> bool {
    eos.contains(&t)
}

/// Drafts a speculative window may propose: min(min(k, 15), n_new -
/// produced - 1) (xpu_mtp.zig:169 `room`).
#[must_use]
pub fn draft_room(k: usize, n_new: usize, produced: usize) -> usize {
    k.min(15).min(n_new.saturating_sub(produced).saturating_sub(1))
}

/// Draft rows a round uses: min(available drafts, room) (xpu_mtp.zig:170
/// `kd`).
#[must_use]
pub fn draft_count(nd: usize, room: usize) -> usize {
    nd.min(room)
}

/// Draft chain length a head step returns: min(depth, out.len()), 0 at zero
/// depth (xpu_engine.zig:445 `chain`).
#[must_use]
pub fn chain_rows(depth: u32, out_len: usize) -> usize {
    if depth == 0 {
        0
    } else {
        (depth as usize).min(out_len)
    }
}

/// Prompt rows the MTP head absorbs for a window: all but the last on the
/// prompt's final window (xpu_engine.zig:282 `absorb`).
#[must_use]
pub fn absorb_rows(n: u32, last: bool) -> u32 {
    if last {
        n.saturating_sub(1)
    } else {
        n
    }
}

/// The number of 16-row head steps that absorb `absorb` rows
/// (xpu_engine.zig:284 `while (j < absorb) : (j += nw.max_rows)`).
#[must_use]
pub fn absorb_step_count(absorb: u32) -> u32 {
    absorb.div_ceil(MAX_ROWS)
}

/// Device bytes a snapshot after `at` prompt tokens takes (xpu_engine.zig:304
/// `snapBytes`): mamba state per mamba layer, plus KV rows per attention
/// layer and the optional MTP head.
#[must_use]
pub fn snap_bytes(
    c: &crate::xpu_config::Config,
    mamba_layers: u64,
    attn_layers: u64,
    head: bool,
    at: u32,
) -> u64 {
    let conv = u64::from(c.conv_kernel.saturating_sub(1)) * u64::from(c.conv_dim()) * 2;
    let ssm = u64::from(c.mamba_num_heads)
        * u64::from(c.mamba_head_dim)
        * u64::from(c.ssm_state_size)
        * 4;
    let row = u64::from(c.num_key_value_heads) * u64::from(c.head_dim) * 2;
    let kvs = attn_layers + u64::from(head);
    mamba_layers * (conv + ssm) + 2 * kvs * u64::from(at) * row
}

/// A sequence's saved window record: rows, inplace, pos0, head_rows
/// (xpu_engine.zig:49 `Seq.win` default).
pub const SEQ_WIN_DEFAULT: [u32; 4] = [0, 1, 0, 0];

/// Whether the matrix-engine decode-attention kernels cover this geometry
/// (`head_dim == 128`, 32 heads over 2 KV heads) (xpu_model.zig:148
/// `dec_shape`).
///
/// Upstream: `xpu_model.zig:148` (`dec_shape`).
#[must_use]
pub fn dec_shape(c: &crate::xpu_config::Config) -> bool {
    c.head_dim == 128 && c.num_attention_heads == 32 && c.num_key_value_heads == 2
}

/// Why a decode capacity refused (xpu_model.zig:140-142).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityError {
    ContextTooLarge,
}

impl std::fmt::Display for CapacityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CapacityError::ContextTooLarge => "ContextTooLarge",
        })
    }
}

impl std::error::Error for CapacityError {}

/// Admit `cap` and return the split-K chunk scratch count (xpu_model.zig:141-142):
/// `cap > max_ctx` refuses, else max(64, ceil(cap / 512)).
///
/// # Errors
/// [`CapacityError::ContextTooLarge`] past [`MAX_CTX`].
pub fn admit_capacity(cap: u32) -> Result<u32, CapacityError> {
    if cap > MAX_CTX {
        return Err(CapacityError::ContextTooLarge);
    }
    Ok(max_chunks(cap))
}

/// Whether the embedding table buffers match `[vocab, hidden]` with 4-bit
/// words and bf16 scales/biases (xpu_model.zig:225 `UnexpectedShape`).
///
/// Upstream: `xpu_model.zig:225`.
#[must_use]
pub fn embedding_shapes_ok(
    words_len: usize,
    scales_len: usize,
    biases_len: usize,
    vocab: usize,
    hidden: usize,
) -> bool {
    words_len == vocab * (hidden / 8) * 4
        && scales_len == vocab * (hidden / 64) * 2
        && biases_len == scales_len
}

/// Per-mamba-layer state bytes: conv tail and SSM state
/// (xpu_model.zig:268-269 `loadMamba`, xpu_engine.zig:145-146).
///
/// Upstream: `xpu_model.zig:268-269`.
#[must_use]
pub fn mamba_state_bytes(c: &crate::xpu_config::Config) -> (usize, usize) {
    let conv = (c.conv_kernel.saturating_sub(1)) as usize * c.conv_dim() as usize * 2;
    let ssm = c.mamba_num_heads as usize
        * c.mamba_head_dim as usize
        * c.ssm_state_size as usize
        * 4;
    (conv, ssm)
}

/// One attention layer's KV buffer bytes for a context of `cap`
/// (xpu_model.zig:284-292 `loadAttn`).
///
/// Upstream: `xpu_model.zig:285`.
#[must_use]
pub fn kv_cache_bytes(c: &crate::xpu_config::Config, cap: u32) -> usize {
    cap as usize * c.num_key_value_heads as usize * c.head_dim as usize * 2
}

/// Snapshot KV bytes for `at` tokens (xpu_engine.zig:318, 357).
///
/// Upstream: `xpu_engine.zig:318`.
#[must_use]
pub fn kv_snapshot_bytes(c: &crate::xpu_config::Config, at: u32) -> usize {
    at as usize * c.num_key_value_heads as usize * c.head_dim as usize * 2
}

/// Per-mamba window scratch bytes for `rows` rows (xpu_win.zig:194-201
/// `MState`, xpu_engine.zig:149-152 `newSeq`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MambaScratchBytes {
    pub proj: usize,
    pub xc: usize,
    pub cstate: usize,
    pub sstate: usize,
}

/// The window's per-mamba-layer scratch sizes (xpu_win.zig:192 `MState`).
///
/// Upstream: `xpu_win.zig:196-201`.
#[must_use]
pub fn mamba_scratch_bytes(c: &crate::xpu_config::Config, rows: u32) -> MambaScratchBytes {
    let (conv, ssm) = mamba_state_bytes(c);
    MambaScratchBytes {
        proj: rows as usize * c.proj_dim() as usize * 2,
        xc: rows as usize * c.conv_dim() as usize * 2,
        cstate: conv,
        sstate: ssm,
    }
}

/// Counts of layers by mixer (xpu_model.zig:205-208 `nm`, xpu_engine.zig:108
/// `ownSeq`): mamba layers and attention layers (MoE layers own neither).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerCounts {
    pub mamba: usize,
    pub attention: usize,
}

/// Count each mixer kind over the configured layers.
///
/// Upstream: `xpu_model.zig:205-208`, `xpu_engine.zig:109-118`.
#[must_use]
pub fn layer_counts(c: &crate::xpu_config::Config) -> LayerCounts {
    let mut out = LayerCounts {
        mamba: 0,
        attention: 0,
    };
    for i in 0..c.num_hidden_layers as usize {
        match c.kind(i) {
            crate::xpu_config::Kind::Mamba => out.mamba += 1,
            crate::xpu_config::Kind::Attention => out.attention += 1,
            crate::xpu_config::Kind::Moe => {}
        }
    }
    out
}

/// Layer-trace statistics of a residual and block-output pair
/// (xpu_model.zig:369-382 `traceLayer`): the bf16 bit patterns widened to
/// f32, counting non-finite rows and taking max abs and RMS over the finite
/// ones (the divisor stays the model width 2688 as upstream).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TraceStats {
    pub bad: u32,
    pub xmax: f32,
    pub dmax: f32,
    pub rms: f64,
}

/// The host arithmetic of `traceLayer` (xpu_model.zig:369-382).
///
/// Upstream: `xpu_model.zig:369-382`.
#[must_use]
pub fn trace_stats(x: &[u16], d: &[u16]) -> TraceStats {
    let mut out = TraceStats::default();
    let mut ss: f64 = 0.0;
    for (&xv, &dv) in x.iter().zip(d.iter()) {
        let xf = f32::from_bits((u32::from(xv)) << 16);
        let df = f32::from_bits((u32::from(dv)) << 16);
        if !xf.is_finite() || !df.is_finite() {
            out.bad += 1;
        } else {
            out.xmax = out.xmax.max(xf.abs());
            out.dmax = out.dmax.max(df.abs());
            ss += f64::from(xf) * f64::from(xf);
        }
    }
    out.rms = (ss / 2688.0).sqrt();
    out
}

/// The named window record `Seq.win` stores: rows, inplace, pos0, head_rows
/// (xpu_engine.zig:47, 219-225).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinRecord {
    pub rows: u32,
    pub inplace: bool,
    pub pos0: u32,
    pub head_rows: u32,
}

/// Encode the window record a sequence holds (xpu_engine.zig:219).
///
/// Upstream: `xpu_engine.zig:219`.
#[must_use]
pub fn encode_win_record(w: WinRecord) -> [u32; 4] {
    [w.rows, u32::from(w.inplace), w.pos0, w.head_rows]
}

/// Decode a sequence's window record (xpu_engine.zig:222-225).
///
/// Upstream: `xpu_engine.zig:222-225`.
#[must_use]
pub fn decode_win_record(r: [u32; 4]) -> WinRecord {
    WinRecord {
        rows: r[0],
        inplace: r[1] != 0,
        pos0: r[2],
        head_rows: r[3],
    }
}

/// What `commit(c)` does after a non-inplace window (xpu_win.zig:446-471):
/// no-op, swap the pending states in (all rows kept), or replay the first `c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitAction {
    Noop,
    Swap,
    Replay(u32),
}

/// The commit's action and position advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitPlan {
    pub action: CommitAction,
    pub advance: u32,
}

/// Admit and plan `commit(c)` (xpu_win.zig:446-471): an inplace window or
/// `c > rows` refuses as Invalid; `c == 0` is a no-op.
///
/// # Errors
/// [`WindowError::Invalid`] for an inplace window or too many rows.
pub fn plan_commit(inplace: bool, rows: u32, c: u32) -> Result<CommitPlan, WindowError> {
    if inplace || c > rows {
        return Err(WindowError::Invalid);
    }
    let plan = if c == 0 {
        CommitPlan {
            action: CommitAction::Noop,
            advance: 0,
        }
    } else if c == rows {
        CommitPlan {
            action: CommitAction::Swap,
            advance: c,
        }
    } else {
        CommitPlan {
            action: CommitAction::Replay(c),
            advance: c,
        }
    };
    Ok(plan)
}

/// The byte offset of `row0` in a hidden buffer of bf16 rows
/// (xpu_win.zig:341 `normRowsAt`).
///
/// Upstream: `xpu_win.zig:341`.
#[must_use]
pub fn norm_rows_offset(row0: u32, hidden: usize) -> usize {
    row0 as usize * hidden * 2
}

/// The `pdense` launch groups for `rows` output rows over `n` input rows
/// (xpu_win.zig:349 `lin`): (ceil(rows/16), ceil(n/8)).
///
/// Upstream: `xpu_win.zig:349`.
#[must_use]
pub fn pdense_groups(rows: u32, n: u32) -> [u32; 2] {
    [
        rows.saturating_add(15) / 16,
        n.saturating_add(P_ROWS - 1) / P_ROWS,
    ]
}

/// One top-level MTP prefill window (xpu_mtp.zig:119-139 `prefill`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillWindow {
    pub at: usize,
    pub rows: u32,
    pub last: bool,
    pub head_rows: u32,
    /// Whether the head steps with `draft` (the last window when `k > 0`).
    pub drafts_first: bool,
}

/// The top-level MTP prefill windows: 16-row chunks in place, the last
/// window's head row set to 1 and first-drafting when `k > 0`
/// (xpu_mtp.zig:119-139).
///
/// Upstream: `xpu_mtp.zig:121-133`.
#[must_use]
pub fn mtp_prefill_windows(prompt_len: usize, k: usize) -> Vec<PrefillWindow> {
    let mut out = Vec::new();
    let mut t = 0usize;
    while t < prompt_len {
        let rows = MAX_ROWS.min((prompt_len - t) as u32);
        let last = t + rows as usize == prompt_len;
        out.push(PrefillWindow {
            at: t,
            rows,
            last,
            head_rows: u32::from(last),
            drafts_first: last && k > 0,
        });
        t += rows as usize;
    }
    out
}

/// The tokens staged into one top-level MTP prefill step (xpu_mtp.zig:131):
/// the prompt's next row after each row, the first generated token after the
/// last prompt row.
///
/// Upstream: `xpu_mtp.zig:131`.
#[must_use]
pub fn mtp_prefill_stage(prompt: &[u32], at: usize, rows: usize, first: u32) -> Vec<u32> {
    (0..rows)
        .map(|j| {
            if at + j + 1 < prompt.len() {
                prompt[at + j + 1]
            } else {
                first
            }
        })
        .collect()
}

/// The draft chain length after the top-level prefill: 1 when `k > 0`, 0
/// otherwise (xpu_mtp.zig:140), then each chained draft extends it to `k`.
///
/// Upstream: `xpu_mtp.zig:140-148`.
#[must_use]
pub fn mtp_prefill_chain(k: usize) -> usize {
    if k > 0 {
        1
    } else {
        0
    }
}

/// Initial draft count before a speculative run: min(drafts_in.len(), 15)
/// (xpu_mtp.zig:157).
///
/// Upstream: `xpu_mtp.zig:157`.
#[must_use]
pub fn initial_drafts(drafts_in_len: usize) -> usize {
    drafts_in_len.min(15)
}

/// How many drafted tokens the verify window accepted: while
/// `win[1 + a] == g[a]` and `a < kd` (xpu_mtp.zig:172-173).
///
/// Upstream: `xpu_mtp.zig:173`.
#[must_use]
pub fn accepted_prefix(win: &[u32], g: &[i32], kd: usize) -> usize {
    let mut a = 0usize;
    while a < kd && 1 + a < win.len() && a < g.len() && win[1 + a] == g[a] as u32 {
        a += 1;
    }
    a
}

/// Whether the next round needs drafts: `produced + a + 1 < n_new`
/// (xpu_mtp.zig:182).
///
/// Upstream: `xpu_mtp.zig:182`.
#[must_use]
pub fn round_wants_more(produced: usize, accepted: usize, n_new: usize) -> bool {
    produced + accepted + 1 < n_new
}

/// Drafts chained after the first in a speculative round: `nd = 1`, then
/// while `nd < k && nd < 15`, ending at `min(k, 15)` steps total, so
/// `min(k, 15) - 1` extra steps (xpu_mtp.zig:188-197).
///
/// Upstream: `xpu_mtp.zig:193`.
#[must_use]
pub fn drafts_after_first(k: usize) -> usize {
    k.min(15).saturating_sub(1)
}

/// One prompt-span window with its head-absorb schedule (xpu_engine.zig:285-298
/// `prefillSpan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanWindow {
    pub at: usize,
    pub rows: u32,
    pub last: bool,
    pub head_rows: u32,
    /// Rows the head absorbs (all but the last on the prompt's final window).
    pub absorb: u32,
    /// (row offset, rows) chunks of `MAX_ROWS` the head steps over.
    pub chunks: Vec<(u32, u32)>,
    /// Whether the final row is saved to `last_h` (only on the last window).
    pub save_last_h: bool,
}

/// Prompt-span windows of `rows` from `from` to `to` with prompt length
/// `prompt_len` (xpu_engine.zig:284-299).
///
/// Upstream: `xpu_engine.zig:285-298`.
#[must_use]
pub fn prefill_span_windows(
    from: usize,
    to: usize,
    prompt_len: usize,
    rows: u32,
) -> Vec<SpanWindow> {
    let mut out = Vec::new();
    let mut t = from;
    while t < to {
        let n = rows.min((to - t) as u32);
        let last = t + n as usize == prompt_len;
        let absorb = absorb_rows(n, last);
        let mut chunks = Vec::new();
        let mut j = 0u32;
        while j < absorb {
            let k = MAX_ROWS.min(absorb - j);
            chunks.push((j, k));
            j += MAX_ROWS;
        }
        out.push(SpanWindow {
            at: t,
            rows: n,
            last,
            head_rows: u32::from(last),
            absorb,
            chunks,
            save_last_h: last,
        });
        t += n as usize;
    }
    out
}

/// The prompt-head window chunks of `prefillWindows` (xpu_engine.zig:490-497):
/// `(at, rows, head_rows=0)` for chunks of `rows`.
///
/// Upstream: `xpu_engine.zig:492-496`.
#[must_use]
pub fn prefill_head_windows(len: usize, rows: u32) -> Vec<(usize, u32)> {
    let mut out = Vec::new();
    let mut t = 0usize;
    while t < len {
        let n = rows.min((len - t) as u32);
        out.push((t, n));
        t += n as usize;
    }
    out
}

/// Train-forward host arithmetic: the routed-expert gather path chosen when
/// `n >= 16 && n / E >= 4` (train_forward.zig:188 `moe`).
///
/// Upstream: `train_forward.zig:188`.
#[must_use]
pub fn train_take_gather(n: usize, experts: usize) -> bool {
    experts > 0 && n >= 16 && n / experts >= 4
}

/// Train-forward Mamba SSD step chunks of 256 rows over each span
/// (train_forward.zig:73-76 `mamba`).
///
/// Upstream: `train_forward.zig:75-76`.
#[must_use]
pub fn train_ssd_steps(span_at: usize, span_rows: u32, ssd_step: u32) -> Vec<(usize, u32)> {
    let mut out = Vec::new();
    let mut at = span_at;
    let end = span_at + span_rows as usize;
    while at < end {
        let r = ssd_step.min((end - at) as u32);
        out.push((at, r));
        at += r as usize;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: format admission refuses NVFP4/FP8 scale suffixes and
    /// admits plain MLX 4-bit names.
    #[test]
    fn port_added_format_admission_refuses_nvfp4_and_fp8_scale_suffixes() {
        assert_eq!(
            Ok(()),
            check_format([
                "backbone.layers.0.mixer.experts.0.up_proj.weight",
                "backbone.layers.0.mixer.experts.0.up_proj.scales",
            ])
        );
        assert_eq!(
            Err(FormatError::UnsupportedFormat),
            check_format(["backbone.layers.0.mixer.in_proj.weight_scale_2"])
        );
        assert_eq!(
            Err(FormatError::UnsupportedFormat),
            check_format(["backbone.layers.0.mixer.in_proj.input_scale"])
        );
    }

    /// Port-added: the median sorts and takes the middle element; buckets
    /// follow the row ranges.
    #[test]
    fn port_added_median_buckets_and_window_checks() {
        assert_eq!(2.0, median(&mut [3.0, 1.0, 2.0]));
        assert_eq!(3.0, median(&mut [4.0, 3.0, 1.0, 2.0]));
        assert_eq!(0, row_bucket(1));
        assert_eq!(1, row_bucket(2));
        assert_eq!(2, row_bucket(4));
        assert_eq!(3, row_bucket(8));
        assert_eq!(4, row_bucket(16));
        assert_eq!(4, row_bucket(32));
        assert_eq!(Err(WindowError::Invalid), check_window(0, 16, 0, 0, 64, true));
        assert_eq!(Ok(()), check_window(16, 16, 1, 0, 64, true));
        assert_eq!(
            Err(WindowError::ContextFull),
            check_window(16, 16, 1, 50, 64, true)
        );
        assert_eq!(Ok(()), check_window(32, 64, 1, 0, 64, true));
        assert_eq!(
            Err(WindowError::Invalid),
            check_window(32, 64, 1, 0, 64, false)
        );
        assert_eq!(
            Err(WindowError::TokenOutsideVocabulary),
            check_tokens(&[0, 1, 16], 16)
        );
        assert_eq!(Ok(()), check_tokens(&[0, 15], 16));
        assert_eq!(Options { context: 4096, progress: false, window_rows: 0, mtp: false }, Options::default());
        assert_eq!(6, window_top_k());
    }

    /// Port-added: the pure planning formulas of xpu_model/xpu_win/xpu_mtp/
    /// xpu_engine, cited at each helper.
    #[test]
    fn port_added_xpu_host_planning_formulas() {
        assert_eq!(64, max_chunks(0));
        assert_eq!(64, max_chunks(32_768));
        assert_eq!(65, max_chunks(32_769));
        assert_eq!(1, attn_chunks(0, 1));
        assert_eq!(2, attn_chunks(0, 513));
        assert_eq!(3, attn_chunks(512, 513));
        assert_eq!(32, attention_row_block(32, 0, 64));
        assert_eq!(32, attention_row_block(32, 0, 128));
        assert_eq!(16, attention_row_block(4096, 0, 8));
        assert_eq!(128, attention_row_block(4096, 0, 64));
        assert_eq!(256, attention_row_block(4096, 0, 128));
        assert_eq!(10, prompt_groups(73));
        assert_eq!(0, prompt_groups(0));
        assert_eq!(6, expert_groups(128, 1));
        assert_eq!(128, expert_groups(128, 100));
        assert_eq!(15, draft_room(32, 100, 0));
        assert_eq!(1, draft_room(32, 2, 0));
        assert_eq!(0, draft_room(32, 1, 0));
        assert_eq!(3, draft_count(8, 3));
        assert_eq!(0, chain_rows(0, 8));
        assert_eq!(4, chain_rows(8, 4));
        assert_eq!(4, absorb_rows(5, true));
        assert_eq!(5, absorb_rows(5, false));
        assert_eq!(2, absorb_step_count(17));
        assert!(is_eos(2, &[2, 11]));
        assert!(!is_eos(1, &[2, 11]));
        let c = crate::xpu_config::parse(
            br#"{"hidden_size":2688,"vocab_size":1,"num_hidden_layers":3,"layers_block_type":["mamba","moe","attention"],
            "mamba_num_heads":64,"mamba_head_dim":64,"ssm_state_size":128,"n_groups":8,"conv_kernel":4,
            "num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"n_routed_experts":128,
            "num_experts_per_tok":6,"moe_intermediate_size":1,"moe_shared_expert_intermediate_size":1,
            "routed_scaling_factor":1,"norm_eps":1e-5,"layer_norm_epsilon":1e-5,"eos_token_id":[]}"#,
        )
        .unwrap();
        let conv = 3 * u64::from(c.conv_dim()) * 2;
        let ssm = 64u64 * 64 * 128 * 4;
        let row = 2u64 * 128 * 2;
        assert_eq!(conv + ssm + 20 * row, snap_bytes(&c, 1, 1, false, 10));
        assert_eq!(
            conv + ssm + 2 * 2 * 10 * row,
            snap_bytes(&c, 1, 1, true, 10)
        );
        assert_eq!([0, 1, 0, 0], SEQ_WIN_DEFAULT);
        let st = MtpStats::default();
        assert_eq!(0, st.windows + st.plain + st.steps);
    }

    /// Port-added: the remaining xpu_model/xpu_win/xpu_engine host formulas,
    /// cited at each helper.
    #[test]
    fn port_added_remaining_xpu_model_win_engine_formulas() {
        let c = crate::xpu_config::parse(
            br#"{"hidden_size":2688,"vocab_size":131072,"num_hidden_layers":3,"layers_block_type":["mamba","moe","attention"],
            "mamba_num_heads":64,"mamba_head_dim":64,"ssm_state_size":128,"n_groups":8,"conv_kernel":4,
            "num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"n_routed_experts":128,
            "num_experts_per_tok":6,"moe_intermediate_size":1,"moe_shared_expert_intermediate_size":1,
            "routed_scaling_factor":1,"norm_eps":1e-5,"layer_norm_epsilon":1e-5,"eos_token_id":[]}"#,
        )
        .unwrap();
        assert!(dec_shape(&c));
        let mut bad = c.clone();
        bad.head_dim = 64;
        assert!(!dec_shape(&bad));
        assert_eq!(Ok(64), admit_capacity(0));
        assert_eq!(Ok(64), admit_capacity(32_768));
        assert_eq!(Ok(65), admit_capacity(32_769));
        assert_eq!(Err(CapacityError::ContextTooLarge), admit_capacity(MAX_CTX + 1));
        assert!(embedding_shapes_ok(
            131072 * (2688 / 8) * 4,
            131072 * (2688 / 64) * 2,
            131072 * (2688 / 64) * 2,
            131072,
            2688
        ));
        assert!(!embedding_shapes_ok(1, 2, 2, 131072, 2688));
        let (conv, ssm) = mamba_state_bytes(&c);
        assert_eq!(3 * c.conv_dim() as usize * 2, conv);
        assert_eq!(64 * 64 * 128 * 4, ssm);
        assert_eq!(10 * 2 * 128 * 2, kv_cache_bytes(&c, 10));
        assert_eq!(10 * 2 * 128 * 2, kv_snapshot_bytes(&c, 10));
        let sb = mamba_scratch_bytes(&c, 16);
        assert_eq!(16 * c.proj_dim() as usize * 2, sb.proj);
        assert_eq!(16 * c.conv_dim() as usize * 2, sb.xc);
        assert_eq!(conv, sb.cstate);
        assert_eq!(ssm, sb.sstate);
        assert_eq!(LayerCounts { mamba: 1, attention: 1 }, layer_counts(&c));
        // trace: 1.0 (0x3f80) and 2.0 (0x4000) are finite; 0x7f81 is nonfinite
        let x = [0x3f80u16, 0x7f81, 0x4000];
        let d = [0x3f80u16, 0x3f80, 0x4000];
        let st = trace_stats(&x, &d);
        assert_eq!(1, st.bad);
        assert_eq!(2.0, st.xmax);
        assert_eq!(2.0, st.dmax);
        assert!((st.rms - ((1.0f64 + 4.0) / 2688.0).sqrt()).abs() < 1e-15);
        let rec = WinRecord { rows: 5, inplace: false, pos0: 12, head_rows: 1 };
        assert_eq!([5, 0, 12, 1], encode_win_record(rec));
        assert_eq!(rec, decode_win_record(encode_win_record(rec)));
        assert_eq!(SEQ_WIN_DEFAULT, encode_win_record(WinRecord { rows: 0, inplace: true, pos0: 0, head_rows: 0 }));
        assert_eq!(
            Ok(CommitPlan { action: CommitAction::Noop, advance: 0 }),
            plan_commit(false, 4, 0)
        );
        assert_eq!(
            Ok(CommitPlan { action: CommitAction::Swap, advance: 4 }),
            plan_commit(false, 4, 4)
        );
        assert_eq!(
            Ok(CommitPlan { action: CommitAction::Replay(2), advance: 2 }),
            plan_commit(false, 4, 2)
        );
        assert_eq!(Err(WindowError::Invalid), plan_commit(true, 4, 2));
        assert_eq!(Err(WindowError::Invalid), plan_commit(false, 4, 5));
        assert_eq!(5 * 2688 * 2, norm_rows_offset(5, 2688));
        assert_eq!([2, 3], pdense_groups(17, 17));
        assert_eq!([1, 1], pdense_groups(16, 8));
    }

    /// Port-added: xpu_mtp/xpu_engine prefill, acceptance and span helpers.
    #[test]
    fn port_added_mtp_prefill_and_span_planning() {
        let ws = mtp_prefill_windows(37, 3);
        assert_eq!(3, ws.len());
        assert_eq!(
            PrefillWindow { at: 0, rows: 16, last: false, head_rows: 0, drafts_first: false },
            ws[0]
        );
        assert_eq!(
            PrefillWindow { at: 32, rows: 5, last: true, head_rows: 1, drafts_first: true },
            ws[2]
        );
        assert!(!mtp_prefill_windows(37, 0)[2].drafts_first);
        let prompt = [10u32, 11, 12, 13];
        assert_eq!(vec![11, 12, 13], mtp_prefill_stage(&prompt, 0, 3, 99));
        assert_eq!(vec![13, 99], mtp_prefill_stage(&prompt, 2, 2, 99));
        assert_eq!(1, mtp_prefill_chain(4));
        assert_eq!(0, mtp_prefill_chain(0));
        assert_eq!(15, initial_drafts(20));
        assert_eq!(2, initial_drafts(2));
        let win = [5u32, 6, 7, 8, 9];
        assert_eq!(3, accepted_prefix(&win, &[6, 7, 8, 1], 4));
        assert_eq!(0, accepted_prefix(&win, &[9, 7], 2));
        assert_eq!(2, accepted_prefix(&win, &[6, 7], 2));
        assert!(round_wants_more(0, 2, 4));
        assert!(!round_wants_more(0, 3, 4));
        assert_eq!(3, drafts_after_first(4));
        assert_eq!(14, drafts_after_first(20));
        assert_eq!(0, drafts_after_first(1));
        let sw = prefill_span_windows(0, 37, 37, 16);
        assert_eq!(3, sw.len());
        assert_eq!(16, sw[0].absorb);
        assert_eq!(vec![(0, 16)], sw[0].chunks);
        assert!(!sw[0].last);
        assert_eq!(4, sw[2].absorb);
        assert_eq!(1, sw[2].head_rows);
        assert!(sw[2].save_last_h);
        let big = prefill_span_windows(0, 40, 40, 64);
        assert_eq!(1, big.len());
        assert_eq!(39, big[0].absorb);
        assert_eq!(vec![(0, 16), (16, 16), (32, 7)], big[0].chunks);
        assert_eq!(vec![(0, 16), (16, 16), (32, 5)], prefill_head_windows(37, 16));
        assert!(train_take_gather(512, 128));
        assert!(!train_take_gather(256, 128));
        assert!(!train_take_gather(16, 128));
        assert!(!train_take_gather(100, 0));
        assert_eq!(vec![(0, 256), (256, 256), (512, 44)], train_ssd_steps(0, 556, 256));
        assert_eq!(vec![(100, 10)], train_ssd_steps(100, 10, 256));
    }
}
