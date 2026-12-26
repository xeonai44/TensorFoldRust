//! Exact in-memory K3 prompt states include recurrent replay logs,
//! convolution history, MLA keys and last logits.
//!
//! Port of `zig/src/families/kimi_k3/snapshot.zig` (130 lines). The host
//! `bound` (per-snapshot memory estimate), the `Snap` record and `restore`'s
//! admission checks (`check_restore`: health, max_ctx, the K3.1 ceiling and
//! the prompt prefix) are ported. Copying Metal cache buffers (`parts`, `save`,
//! `restore`'s copies) stays a documented GPU/runtime gap.

use crate::backend::StreamPos;
use crate::config::{Config, Kind};

/// An owned in-memory prompt state
/// (upstream `snapshot.zig:9  pub const Snap`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snap {
    pub owner: usize,
    pub position: StreamPos,
    pub data: Vec<u8>,
    pub tokens: Vec<u32>,
    pub logits: Vec<u16>,
}

impl Snap {
    /// Bytes charged for this snapshot (upstream `snapshot.zig:20  pub fn charge`).
    #[must_use]
    pub fn charge(&self) -> u64 {
        std::mem::size_of::<Snap>() as u64
            + self.data.len() as u64
            + self.tokens.len() as u64 * 4
            + self.logits.len() as u64 * 2
    }
}

/// Upper bound on one prompt state's bytes
/// (upstream `snapshot.zig:24  pub fn bound`).
#[must_use]
pub fn bound(c: &Config, at: u32, window: u32) -> u64 {
    let w = u64::from(c.kda_heads) * u64::from(c.kda_dim);
    let recurrent = w * u64::from(c.kda_dim) * 4
        + u64::from(c.conv - 1) * 3 * w * 2
        + u64::from(window) * w * (3 * 4 + 3 * 2);
    let mla = u64::from(at) * u64::from(c.kv_lora + c.rope) * 2;
    std::mem::size_of::<Snap>() as u64
        + u64::from(at) * 4
        + u64::from(c.vocab) * 2
        + recurrent * u64::from(c.count_kind(Kind::Kda))
        + mla * u64::from(c.count_kind(Kind::Mla))
}

/// Snapshot restore refusals (upstream `snapshot.zig`'s error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    KimiEngineFailed,
    KimiSnapshotCapacity,
    K31ContextLimit,
    KimiSnapshotPrefix,
    KimiSnapshotShape,
    KimiSnapshotPosition,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::KimiEngineFailed => "KimiEngineFailed",
            Error::KimiSnapshotCapacity => "KimiSnapshotCapacity",
            Error::K31ContextLimit => "K31ContextLimit",
            Error::KimiSnapshotPrefix => "KimiSnapshotPrefix",
            Error::KimiSnapshotShape => "KimiSnapshotShape",
            Error::KimiSnapshotPosition => "KimiSnapshotPosition",
        })
    }
}

impl std::error::Error for Error {}

/// The host inputs `restore` checks before any cache buffer or last-logit
/// copy (upstream `snapshot.zig:90  pub fn restore`).
pub struct RestoreRequest<'a> {
    pub config: &'a Config,
    pub healthy: bool,
    pub at: u32,
    pub max_ctx: u32,
    pub prompt: &'a [u32],
    pub owner_matches: bool,
    pub vocab: u32,
}

/// `restore`'s pre-copy admission: health, max_ctx, then the K3.1 ceiling,
/// then the same-owner/prefix/logits checks
/// (upstream `snapshot.zig:91-104`).
///
/// # Errors
/// [`Error::KimiEngineFailed`], [`Error::KimiSnapshotCapacity`],
/// [`Error::K31ContextLimit`] or [`Error::KimiSnapshotPrefix`].
pub fn check_restore(req: &RestoreRequest<'_>, snap: &Snap) -> Result<(), Error> {
    if !req.healthy {
        return Err(Error::KimiEngineFailed);
    }
    // A prompt-cache restore must obey max_ctx before any cache buffer or
    // last-logit copy.
    if req.at > req.max_ctx || snap.position.pos > req.max_ctx {
        return Err(Error::KimiSnapshotCapacity);
    }
    req.config
        .check_end(0, snap.position.pos)
        .map_err(|_| Error::K31ContextLimit)?;
    let at = req.at as usize;
    if !req.owner_matches
        || req.at != snap.position.pos
        || at > req.prompt.len()
        || snap.tokens.len() != at
        || req.prompt[..at] != snap.tokens[..]
        || snap.logits.len() != req.vocab as usize
    {
        return Err(Error::KimiSnapshotPrefix);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsa_config::Indexer;

    /// Mirrors `snapshot.zig:110  test "Kimi prompt-cache restore checks max_ctx and the K3.1 ceiling before copying"`.
    #[test]
    fn kimi_prompt_cache_restore_checks_max_ctx_and_the_k3_1_ceiling_before_copying() {
        let c = Config::default();
        let mut saved = Snap {
            owner: 1,
            position: StreamPos { pos: 33, kept: 0 },
            data: Vec::new(),
            tokens: Vec::new(),
            logits: Vec::new(),
        };
        let req = RestoreRequest {
            config: &c,
            healthy: true,
            at: 33,
            max_ctx: 32,
            prompt: &[],
            owner_matches: true,
            vocab: c.vocab,
        };
        assert_eq!(
            Err(Error::KimiSnapshotCapacity),
            check_restore(&req, &saved)
        );
        let mut k31 = c.clone();
        k31.dsa = Some(Indexer::default());
        saved.position.pos = 2048;
        let req = RestoreRequest {
            config: &k31,
            healthy: true,
            at: 2048,
            max_ctx: 4096,
            prompt: &[],
            owner_matches: true,
            vocab: k31.vocab,
        };
        assert_eq!(Err(Error::K31ContextLimit), check_restore(&req, &saved));
    }

    /// Mirrors `snapshot.zig:127  test "Kimi snapshot bound includes recurrent logs even at the last prompt row"`.
    #[test]
    fn kimi_snapshot_bound_includes_recurrent_logs() {
        let c = Config::default();
        let base = bound(&c, 2047, 0);
        let logged = bound(&c, 2047, 16);
        let w = u64::from(c.kda_width());
        assert_eq!(
            u64::from(c.count_kind(Kind::Kda)) * 16 * w * 18,
            logged - base
        );
        assert_eq!(
            u64::from(c.count_kind(Kind::Mla)) * u64::from(c.kv_lora + c.rope) * 2 + 4,
            bound(&c, 2047, 16) - bound(&c, 2046, 16)
        );
    }
}
