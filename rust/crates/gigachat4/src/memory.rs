//! Memory floors for one device: stored weights from the weight map,
//! per-position caches and per-stream state.
//!
//! Port of `zig/src/families/gigachat4/memory.zig` (74 lines).

use crate::config::Config;
use crate::names::{self, Sizer};
use crate::plan::{self, Mixer};

/// GB10's memory (121.7 GiB) as the ricursive family budgets it.
pub const GB10_BYTES: u64 = (121.7_f64 * (1u64 << 30) as f64) as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Backbone,
    WithMtp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Overflow,
    Map(names::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Overflow => f.write_str("Overflow"),
            Error::Map(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}

fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

/// Stored bytes of the checkpoint's tensors, as the weight map names them.
///
/// Upstream: `memory.zig  pub fn weightBytes`.
pub fn weight_bytes(c: &Config, which: Weights) -> Result<u64, Error> {
    let mut s = Sizer::default();
    names::backbone(c, &mut |n, d, dims| s.put(n, d, dims)).map_err(Error::Map)?;
    if which == Weights::WithMtp {
        names::mtp(c, &mut |n, d, dims| s.put(n, d, dims)).map_err(Error::Map)?;
    }
    Ok(s.bytes)
}

/// One position's BF16 cache in the decoder.
///
/// Upstream: `memory.zig  pub fn tokenBytes`.
#[must_use]
pub fn token_bytes(c: &Config) -> u64 {
    let p = plan::build(c);
    let latent = (u64::from(c.mla.kv_lora) + u64::from(c.mla.rope)) * 2;
    let index = u64::from(c.index.dim) * 2;
    let mut n = 0u64;
    for l in &p.layers[..p.n as usize] {
        n += match l.mixer {
            Mixer::GatedDeltanet => 0,
            Mixer::MlaDsa => latent + index,
            Mixer::MlaDense => latent,
        };
    }
    n
}

/// One position's BF16 cache in the MTP layer.
///
/// Upstream: `memory.zig  pub fn mtpTokenBytes`.
#[must_use]
pub fn mtp_token_bytes(c: &Config) -> u64 {
    (u64::from(c.mla.kv_lora) + u64::from(c.mla.rope)) * 2
}

/// One stream's Gated DeltaNet state.
///
/// Upstream: `memory.zig  pub fn streamBytes`.
pub fn stream_bytes(c: &Config) -> Result<u64, Error> {
    let d = c.delta;
    let width = add(
        mul(2 * u64::from(d.key_heads), u64::from(d.key_dim))?,
        mul(u64::from(d.value_heads), u64::from(d.value_dim))?,
    )?;
    let conv = mul(mul(u64::from(d.conv) - 1, width)?, 2)?;
    let recurrent = mul(
        mul(
            mul(u64::from(d.value_heads), u64::from(d.value_dim))?,
            u64::from(d.key_dim),
        )?,
        4,
    )?;
    let p = plan::build(c);
    mul(p.count(Mixer::GatedDeltanet) as u64, add(conv, recurrent)?)
}

/// One stream's bytes at `context` positions: its caches and its Gated DeltaNet state.
///
/// Upstream: `memory.zig  pub fn perStream`.
pub fn per_stream(c: &Config, which: Weights, context: u64) -> Result<u64, Error> {
    let mut per_position = token_bytes(c);
    if which == Weights::WithMtp {
        per_position += mtp_token_bytes(c);
    }
    add(mul(per_position, context)?, stream_bytes(c)?)
}

/// The bytes a device must hold for `streams` streams of `context` positions.
///
/// Upstream: `memory.zig  pub fn floor`.
pub fn floor(c: &Config, which: Weights, context: u64, streams: u64) -> Result<u64, Error> {
    let weights = weight_bytes(c, which)?;
    if streams == 0 {
        return Ok(weights);
    }
    add(weights, mul(per_stream(c, which, context)?, streams)?)
}

/// The most streams of `context` positions whose floor fits `room`.
///
/// Upstream: `memory.zig  pub fn streamsIn`.
pub fn streams_in(c: &Config, which: Weights, context: u64, room: u64) -> Result<u64, Error> {
    let weights = weight_bytes(c, which)?;
    if weights > room {
        return Ok(0);
    }
    let Ok(one) = per_stream(c, which, context) else {
        return Ok(0);
    };
    if one == 0 {
        return Ok(u64::MAX);
    }
    Ok((room - weights) / one)
}
