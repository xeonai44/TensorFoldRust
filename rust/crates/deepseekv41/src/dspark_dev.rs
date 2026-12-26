//! DSpark's pass with candidates on the GPU, in CUDA graphs; the host pure
//! knobs and copy plan.
//!
//! Port of the host-only parts of `zig/src/families/deepseek_v41/dspark_dev.zig`
//! (469 lines): [`Mode`], [`mode_from_env`], [`chain_from_env`], [`Copy2D`],
//! [`reorder`] and [`Check`]. The `Dev` and `Chain` structs and their CUDA
//! graph execution are device-only and not ported.

/// Upstream: `dspark_dev.zig:11  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Host,
    Device,
    Graphs,
}

impl Mode {
    /// The upstream enum tag text.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Mode::Host => "host",
            Mode::Device => "device",
            Mode::Graphs => "graphs",
        }
    }
}

/// The module's refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftGraphs,
    BadDraftChain,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftGraphs => "BadDraftGraphs",
            Error::BadDraftChain => "BadDraftChain",
        })
    }
}

impl std::error::Error for Error {}

/// Registry blank defaults include whitespace-only text; DSpark's old
/// exact-string readers rejected it (`dspark_dev.zig:16`).
fn invalid_legacy_blank(raw: Option<&str>) -> bool {
    raw.is_some_and(|r| !r.is_empty() && r.trim_matches([' ', '\t', '\r', '\n']).is_empty())
}

/// `TF_DSV41_DRAFT_GRAPHS`: 1 = device candidates + graphed passes, `device`
/// = eager device candidates, 0 = host step (`dspark_dev.zig:24  modeFromEnv`).
///
/// # Errors
/// [`Error::BadDraftGraphs`] for a blank-only or out-of-range value.
pub fn mode_from_env() -> Result<Mode, Error> {
    let raw = tensorfold_core::environment_read::raw_text("TF_DSV41_DRAFT_GRAPHS");
    if invalid_legacy_blank(raw.as_deref()) {
        return Err(Error::BadDraftGraphs);
    }
    let v = tensorfold_core::environment_read::value(
        "TF_DSV41_DRAFT_GRAPHS",
        raw.as_deref(),
        0u64,
    )
    .map_err(|_| Error::BadDraftGraphs)?;
    match v {
        0 => Ok(Mode::Host),
        1 => Ok(Mode::Graphs),
        2 => Ok(Mode::Device),
        _ => Err(Error::BadDraftGraphs),
    }
}

/// `TF_DSV41_DRAFT_CHAIN`: 1 = the chain on the device (with
/// `TF_DSV41_DRAFT_GRAPHS`' device path), unset / 0 = the host's
/// (`dspark_dev.zig:307  pub fn chainFromEnv`).
///
/// # Errors
/// [`Error::BadDraftChain`] for a blank-only or malformed value.
pub fn chain_from_env() -> Result<bool, Error> {
    let raw = tensorfold_core::environment_read::raw_text("TF_DSV41_DRAFT_CHAIN");
    if invalid_legacy_blank(raw.as_deref()) {
        return Err(Error::BadDraftChain);
    }
    tensorfold_core::environment_read::value("TF_DSV41_DRAFT_CHAIN", raw.as_deref(), false)
        .map_err(|_| Error::BadDraftChain)
}

/// One strided copy of `ds_out`'s reorder: `height` rows of `width` bytes;
/// `ids`: into cand, else cval (`dspark_dev.zig:312  pub const Copy2D`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy2D {
    pub src: usize,
    pub src_pitch: usize,
    pub dst: usize,
    pub dst_pitch: usize,
    pub width: usize,
    pub height: usize,
    pub ids: bool,
}

/// The gathered region at round row `at` (`[W][rows][2 k]`) laid out as cand
/// / cval `[rows, W k]`: `2 W` copies (`dspark_dev.zig:315  pub fn reorder`).
#[must_use]
pub fn reorder(world: usize, rows: usize, k: usize, at: usize, out: &mut [Copy2D]) -> usize {
    let c = world * k;
    let region = at * 2 * k * 4 * world;
    let mut written = 0;
    for w in 0..world {
        for half in 0..2usize {
            let src = region + w * rows * 2 * k * 4 + half * k * 4;
            if written < out.len() {
                out[written] = Copy2D {
                    src,
                    src_pitch: 2 * k * 4,
                    dst: (at * c + w * k) * 4,
                    dst_pitch: c * 4,
                    width: k * 4,
                    height: rows,
                    ids: half == 1,
                };
                written += 1;
            }
        }
    }
    written
}

/// A pass's statics region bytes (`int64 [n64]`, `int32 [n32]`), padded so
/// each region starts int64-aligned (`dspark_dev.zig:132  Dev.regionBytes`).
#[must_use]
pub fn region_bytes(n64: usize, n32: usize) -> usize {
    (8 * n64 + 4 * n32).div_ceil(8) * 8
}

/// The host/device check pass count (`dspark_dev.zig:39`).
pub const CHECK_PASSES: u32 = 8;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: dspark_dev.zig:467 "draft graphs: the knob". Requires
    /// `TF_DSV41_DRAFT_GRAPHS` unset in the test environment (as upstream's
    /// default).
    #[test]
    fn draft_graphs_the_knob() {
        assert_eq!(mode_from_env().unwrap(), Mode::Host);
    }

    /// Port-added: reorder lays out `2 W` copies per round row, ids second.
    #[test]
    fn port_added_reorder_copies_each_rank_and_half() {
        let mut out = [Copy2D {
            src: 0,
            src_pitch: 0,
            dst: 0,
            dst_pitch: 0,
            width: 0,
            height: 0,
            ids: false,
        }; 4];
        let n = reorder(2, 3, 4, 1, &mut out);
        assert_eq!(n, 4);
        // round row 1, rank 0, values half: region = 1 * 2 * 4 * 4 * 2 = 64
        assert_eq!(out[0].src, 64);
        assert_eq!(out[0].src_pitch, 32);
        assert_eq!(out[0].dst, 32);
        assert_eq!(out[0].dst_pitch, 32);
        assert_eq!(out[0].width, 16);
        assert_eq!(out[0].height, 3);
        assert!(!out[0].ids);
        assert_eq!(out[1].src, 64 + 16);
        assert!(out[1].ids);
        assert_eq!(out[2].src, 64 + 3 * 32);
        assert_eq!(region_bytes(1, 1), 16);
        assert_eq!(CHECK_PASSES, 8);
        assert_eq!(Mode::Graphs.tag(), "graphs");
    }
}
