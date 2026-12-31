//! Host admission/sizing arithmetic of `zig/src/families/qwen3_asr/cuda/{model,tower}.zig`.
//!
//! Ports the host-portable parts that run before any CUDA call:
//! - `cuda/model.zig:26  spec`: the Qwen3 spec of the checkpoint's text config
//!   (tied, as the loader checks; the unported `q3.config.Spec` is now
//!   `tensorfold_qwen3::config::Spec`);
//! - `cuda/model.zig:60-62` option admission in `Model.load`:
//!   the 512-aligned cache capacity (`qwen3/cuda/lm.zig:13 chunk_keys`), context
//!   ceiling, pass/head row bounds, and `Model.pass`'s per-pass bounds (`:146-150`);
//! - `cuda/tower.zig:46-49` convex-column scratch sizing through `store.tapsLd`
//!   and `cuda/tower.zig:68` conv `ld = tapsLd(9 * c)`.
//!
//! The `Model`/`Tower` CUDA handles, buffers, kernels and uploads stay excluded.

use crate::config::{Audio, Text};
use crate::store;

/// Keys one attention chunk holds (`zig/src/families/qwen3/cuda/lm.zig:13`).
pub const CHUNK_KEYS: usize = 512;

/// The Qwen3 spec of the checkpoint's text config: tied, as the loader checks.
///
/// Upstream: `cuda/model.zig:26  pub fn spec(t: cfg.Text) q3.config.Spec`.
/// Labelled adaptation: `eps` widens the f32 config value to f64 (`@floatCast`/
/// widening upstream) and `tied` is always true, as the loader's tied-head
/// check requires.
#[must_use]
pub fn spec(t: Text) -> tensorfold_qwen3::config::Spec {
    tensorfold_qwen3::config::Spec {
        layers: t.layers,
        hidden: t.hidden,
        heads: t.heads,
        kv_heads: t.kv_heads,
        head_dim: t.head_dim,
        inter: t.intermediate,
        vocab: t.vocab,
        eps: f64::from(t.eps),
        theta: t.theta,
        max_positions: t.context,
        tied: true,
    }
}

/// The `Model`/`Options` row knobs relevant to host admission
/// (`cuda/model.zig:18`). `group` defaults to 16; `head_rows` defaults to 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub group: usize,
    pub audio_rows: usize,
    pub pass_rows: usize,
    pub positions: usize,
    pub head_rows: usize,
}

impl Options {
    #[must_use]
    pub fn new(audio_rows: usize, pass_rows: usize, positions: usize) -> Options {
        Options {
            group: 16,
            audio_rows,
            pass_rows,
            positions,
            head_rows: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ContextTooLong,
    PassRows,
    PassHeads,
    ContextFull,
    InvalidBatch,
    Overflow,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::ContextTooLong => "ContextTooLong",
            Error::PassRows => "PassRows",
            Error::PassHeads => "PassHeads",
            Error::ContextFull => "ContextFull",
            Error::InvalidBatch => "InvalidBatch",
            Error::Overflow => "Overflow",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Align `positions` up to the 512-key attention chunk.
/// Upstream: `cuda/model.zig:60  std.mem.alignForward(usize, o.positions, chunk_keys)`.
///
/// # Errors
/// [`Error::Overflow`] on an overflowing round-up (safe adaptation of Zig's trap).
pub fn aligned_positions(positions: usize) -> Result<usize, Error> {
    positions
        .checked_add(CHUNK_KEYS - 1)
        .map(|v| v & !(CHUNK_KEYS - 1))
        .ok_or(Error::Overflow)
}

/// `Model.load`'s cache/row admission (`cuda/model.zig:60-62`).
///
/// # Errors
/// [`Error::ContextTooLong`] when the aligned capacity exceeds `t.context`,
/// [`Error::PassRows`] for a zero/oversized pass or head row bound.
pub fn admit_options(t: Text, o: Options) -> Result<usize, Error> {
    let cap = aligned_positions(o.positions)?;
    if cap > t.context {
        return Err(Error::ContextTooLong);
    }
    if o.pass_rows == 0
        || o.pass_rows > o.positions
        || o.head_rows == 0
        || o.head_rows > o.pass_rows
    {
        return Err(Error::PassRows);
    }
    Ok(cap)
}

/// `Model.pass`'s per-pass checks (`cuda/model.zig:146-150`) over the admitted
/// capacity and pass/head row maxima.
///
/// # Errors
/// [`Error::PassRows`] / [`Error::PassHeads`] / [`Error::ContextFull`] /
/// [`Error::InvalidBatch`] in upstream's check order.
pub fn pass_check(
    ids: &[u32],
    pos: usize,
    heads: usize,
    pass_rows: usize,
    head_rows: usize,
    cap: usize,
    vocab: usize,
) -> Result<(), Error> {
    let rows = ids.len();
    if rows == 0 || rows > pass_rows {
        return Err(Error::PassRows);
    }
    if heads == 0 || heads > rows || heads > head_rows {
        return Err(Error::PassHeads);
    }
    if pos.checked_add(rows).is_none_or(|end| end > cap) {
        return Err(Error::ContextFull);
    }
    if ids.iter().any(|&t| t as usize >= vocab) {
        return Err(Error::InvalidBatch);
    }
    Ok(())
}

/// The taps row width of a 3x3 conv over `c` input channels:
/// `cuda/tower.zig:68  store.tapsLd(9 * c)`.
#[must_use]
pub fn tower_conv_ld(conv_channels: usize) -> usize {
    store::taps_ld(9 * conv_channels)
}

/// The conv-column scratch values `cuda/tower.zig:48-49` reserves:
/// `2 * max(p1 * tapsLd(9), (p1 / 4 + 1) * tapsLd(9 * a.conv))` where
/// `p1 = group * ((mels - 1) / 2 + 1) * ((chunk_frames - 1) / 2 + 1)`.
///
/// # Errors
/// [`Error::Overflow`] on an overflowing term (safe adaptation of Zig's trap).
pub fn tower_cols_values(a: &Audio, group: usize) -> Result<usize, Error> {
    let cf = a.chunk_frames();
    let p1 = group
        .checked_mul((a.mels - 1) / 2 + 1)
        .and_then(|v| v.checked_mul((cf - 1) / 2 + 1))
        .ok_or(Error::Overflow)?;
    let taps1 = p1.checked_mul(store::taps_ld(9)).ok_or(Error::Overflow)?;
    let taps2 = (p1 / 4 + 1)
        .checked_mul(store::taps_ld(9 * a.conv))
        .ok_or(Error::Overflow)?;
    taps1.max(taps2).checked_mul(2).ok_or(Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(context: usize) -> Text {
        Text {
            hidden: 16,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            intermediate: 24,
            vocab: 40,
            eps: 1e-6,
            theta: 1e6,
            context,
        }
    }

    fn audio() -> Audio {
        Audio {
            d: 8,
            layers: 2,
            heads: 2,
            ffn: 16,
            mels: 16,
            conv: 4,
            out: 6,
            window: 50,
            window_infer: 200,
            positions: 1500,
            conv_chunks: 500,
        }
    }

    /// Port-added: `cuda/model.zig:26 spec` maps every text field and pins
    /// `tied = true`; `eps` widens the f32 value to f64 exactly.
    #[test]
    fn model_spec_maps_the_text_config_and_ties_the_head() {
        let t = Text {
            hidden: 1024,
            layers: 28,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 3072,
            vocab: 151936,
            eps: 1e-6,
            theta: 1e6,
            context: 65536,
        };
        let s = spec(t);
        assert_eq!(s.layers, 28);
        assert_eq!(s.hidden, 1024);
        assert_eq!(s.heads, 16);
        assert_eq!(s.kv_heads, 8);
        assert_eq!(s.head_dim, 128);
        assert_eq!(s.inter, 3072);
        assert_eq!(s.vocab, 151936);
        assert_eq!(s.eps, f64::from(1e-6f32));
        assert_eq!(s.theta, 1e6);
        assert_eq!(s.max_positions, 65536);
        assert!(s.tied);
        let other = spec(Text { eps: 1e-5, ..t });
        assert_eq!(other.eps, f64::from(1e-5f32));
        assert!(other.tied);
    }

    /// Port-added: the aligned cache capacity and context/row admission
    /// (`cuda/model.zig:60-62`), plus the pass bounds (`:146-150`).
    #[test]
    fn model_admission_aligns_positions_and_checks_rows_and_pass_bounds() {
        assert_eq!(aligned_positions(0), Ok(0));
        assert_eq!(aligned_positions(1), Ok(512));
        assert_eq!(aligned_positions(512), Ok(512));
        assert_eq!(aligned_positions(513), Ok(1024));
        assert_eq!(aligned_positions(usize::MAX), Err(Error::Overflow));
        let t = text(1024);
        let o = Options::new(10, 10, 10);
        assert_eq!(admit_options(t, o), Ok(512));
        let bad = Options {
            positions: 64,
            pass_rows: 10,
            ..o
        };
        assert_eq!(admit_options(t, bad), Ok(512));
        let over = Options {
            positions: 1025,
            pass_rows: 10,
            ..o
        };
        assert_eq!(admit_options(t, over), Err(Error::ContextTooLong));
        for (pass_rows, head_rows) in [(0, 1), (11, 1), (10, 0), (10, 11)] {
            let wrong = Options {
                pass_rows,
                head_rows,
                ..Options::new(10, 10, 10)
            };
            assert_eq!(admit_options(text(1024), wrong), Err(Error::PassRows));
        }
        let ids = [1u32, 2, 3];
        assert_eq!(pass_check(&ids, 0, 1, 10, 2, 512, 40), Ok(()));
        assert_eq!(pass_check(&[], 0, 1, 10, 2, 512, 40), Err(Error::PassRows));
        assert_eq!(
            pass_check(&ids, 0, 0, 10, 2, 512, 40),
            Err(Error::PassHeads)
        );
        assert_eq!(
            pass_check(&ids, 0, 3, 10, 2, 512, 40),
            Err(Error::PassHeads)
        );
        assert_eq!(
            pass_check(&ids, 510, 1, 10, 2, 512, 40),
            Err(Error::ContextFull)
        );
        assert_eq!(
            pass_check(&[1, 40], 0, 1, 10, 2, 512, 40),
            Err(Error::InvalidBatch)
        );
    }

    /// Port-added: the tower's conv `ld` and column scratch sizing through
    /// `store.tapsLd` (`cuda/tower.zig:46-49`, `:68`).
    #[test]
    fn tower_conv_ld_and_column_scratch_follow_taps_ld() {
        let a = audio();
        assert_eq!(tower_conv_ld(1), 16);
        assert_eq!(tower_conv_ld(a.conv), 40);
        assert_eq!(tower_conv_ld(8), 72);
        // small config, group 3: cf = 100, p1 = 3 * 8 * 50 = 1200
        let cf = a.chunk_frames();
        assert_eq!(cf, 100);
        let p1 = 3 * ((a.mels - 1) / 2 + 1) * ((cf - 1) / 2 + 1);
        assert_eq!(p1, 1200);
        let want = 2 * (p1 * 16).max((p1 / 4 + 1) * store::taps_ld(9 * a.conv));
        assert_eq!(tower_cols_values(&a, 3), Ok(want));
    }
}
