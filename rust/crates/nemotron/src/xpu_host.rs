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
}
