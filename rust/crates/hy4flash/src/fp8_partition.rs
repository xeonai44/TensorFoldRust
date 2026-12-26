//! W8A16 tensor-parallel partition helpers over `fp8/config.Config`.
//!
//! Port of `zig/src/families/hy4_flash/fp8/partition.zig` (93 lines), whose
//! geometry math was delegated to `../fp8_partition.zig` (128 lines). The
//! device-free `Share` / `even` / `Attn` / `Engram` / `expert` / `vocab` /
//! `check` surface is ported here; `ffn` is included because `memory.zig`
//! calls it directly.
#![allow(non_upper_case_globals)]

use crate::fp8_config::{Config, Why};

pub const max_world: usize = 4;
pub const block: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub lo: usize,
    pub len: usize,
}

impl Share {
    #[must_use]
    pub fn scaled(self, by: usize) -> Share {
        Share {
            lo: self.lo * by,
            len: self.len * by,
        }
    }
}

/// Partition `count` items into `world` (1, 2 or 4) equal shares aligned to `unit`.
///
/// Upstream: `fp8_partition.zig:22  pub fn even`.
///
/// # Errors
/// `UnsupportedWorld` for worlds other than 1, 2, 4 or a rank past `world`;
/// `SplitNotOnBlocks` when `unit` is zero or `count` does not divide evenly.
pub fn even(count: usize, unit: usize, rank: usize, world: usize) -> Result<Share, crate::fp8_config::Error> {
    use crate::fp8_config::Error;
    if (world != 1 && world != 2 && world != 4) || rank >= world {
        return Err(Error::UnsupportedWorld);
    }
    if unit == 0 || count % (world * unit) != 0 {
        return Err(Error::SplitNotOnBlocks);
    }
    let len = count / world;
    Ok(Share {
        lo: rank * len,
        len,
    })
}

/// Per-rank FFN intermediate slice aligned to 128-row FP8 blocks.
///
/// Upstream: `fp8_partition.zig:59  pub fn ffn`.
///
/// # Errors
/// Propagates [`even`]'s refusals.
pub fn ffn(width: usize, rank: usize, world: usize) -> Result<Share, crate::fp8_config::Error> {
    even(width, block, rank, world)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attn {
    pub heads: Share,
    pub q_rows: Share,
    pub gate_rows: Share,
    pub kv_rows: Share,
    pub o_cols: Share,
    /// `partition.zig` carries this as an unused fourth field defaulting to
    /// `{0, 0}`; it is kept so the struct mirrors the file.
    pub q_a_rows: Share,
}

impl Attn {
    /// Upstream: `partition.zig:25  Attn.of`.
    ///
    /// # Errors
    /// `UnsupportedWorld` or `SplitNotOnBlocks`, including when q_b,
    /// linear_gate or o_proj is not aligned to 128-element blocks.
    pub fn of(c: &Config, layer: usize, rank: usize, world: usize) -> Result<Attn, crate::fp8_config::Error> {
        use crate::fp8_config::Error;
        let h = c.heads(layer);
        let hs = even(h.count, 1, rank, world)?;
        let qa = even(c.q_lora, 1, rank, world).unwrap_or(Share { lo: 0, len: 0 });
        let a = Attn {
            heads: hs,
            q_rows: hs.scaled(h.nope + h.rope),
            gate_rows: hs.scaled(h.v),
            kv_rows: hs.scaled(h.nope + h.v),
            o_cols: hs.scaled(h.v),
            q_a_rows: qa,
        };
        for s in [a.q_rows, a.gate_rows, a.o_cols] {
            if s.lo % block != 0 || s.len % block != 0 {
                return Err(Error::SplitNotOnBlocks);
            }
        }
        Ok(a)
    }
}

/// Upstream: `partition.zig:48  pub fn expert`.
///
/// # Errors
/// Propagates [`even`]'s refusals.
pub fn expert(c: &Config, rank: usize, world: usize) -> Result<Share, crate::fp8_config::Error> {
    even(c.expert_width, block, rank, world)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Engram {
    pub heads: Share,
    pub cols: Share,
    pub bias: bool,
}

impl Engram {
    /// Upstream: `partition.zig:55  Engram.of`.
    ///
    /// # Errors
    /// `UnsupportedWorld` when the world is outside 1..=4, the rank is out of
    /// range, or the release's 16 heads do not divide by the world.
    pub fn of(c: &Config, rank: usize, world: usize) -> Result<Engram, crate::fp8_config::Error> {
        use crate::fp8_config::{Error, engram_heads};
        let total = engram_heads;
        if world == 0 || world > max_world || rank >= world || total % world != 0 {
            return Err(Error::UnsupportedWorld);
        }
        let h = even(total, 1, rank, world)?;
        Ok(Engram {
            heads: h,
            cols: Share {
                lo: h.lo * c.engram_dim,
                len: h.len * c.engram_dim,
            },
            bias: rank == 0,
        })
    }

    /// Upstream: `partition.zig:72  Engram.rows`.
    #[must_use]
    pub fn rows(self, c: &Config, slot: usize) -> Share {
        let mut lo = 0usize;
        for &p in &c.engram_sizes[slot][..self.heads.lo] {
            lo += p as usize;
        }
        let mut len = 0usize;
        for &p in &c.engram_sizes[slot][self.heads.lo..self.heads.lo + self.heads.len] {
            len += p as usize;
        }
        Share { lo, len }
    }
}

/// Upstream: `partition.zig:84  pub fn vocab`.
///
/// # Errors
/// Propagates [`even`]'s refusals.
pub fn vocab(c: &Config, rank: usize, world: usize) -> Result<Share, crate::fp8_config::Error> {
    even(c.vocab, 1, rank, world)
}

/// Upstream: `partition.zig:88  pub fn check`.
///
/// # Errors
/// `UnsupportedWorld`, `SplitNotOnBlocks`, or the refusal from the first
/// unsplittable geometry, with `why` naming it.
pub fn check(c: &Config, world: usize, why: &mut Why) -> Result<(), crate::fp8_config::Error> {
    use crate::fp8_config::Error;
    if world != 1 && world != 2 && world != 4 {
        why.set(format!("Hy4-flash supports TP=1, 2 or 4 (got {world})"));
        return Err(Error::UnsupportedWorld);
    }
    for r in 0..world {
        for l in 0..c.layers {
            if let Err(e) = Attn::of(c, l, r, world) {
                why.set(format!(
                    "layer {l}: {} heads do not split over {world} ranks on {block}-row blocks",
                    c.heads(l).count
                ));
                return Err(e);
            }
        }
        if let Err(e) = expert(c, r, world) {
            return refuse(why, "routed expert width", c.expert_width, world, e);
        }
        if let Err(e) = ffn(c.shared_width, r, world) {
            return refuse(why, "shared expert width", c.shared_width, world, e);
        }
        if let Err(e) = ffn(c.dense_width, r, world) {
            return refuse(why, "dense FFN width", c.dense_width, world, e);
        }
        if let Err(e) = Engram::of(c, r, world) {
            return refuse(why, "Engram heads", crate::fp8_config::engram_heads, world, e);
        }
        if let Err(e) = vocab(c, r, world) {
            return refuse(why, "vocabulary", c.vocab, world, e);
        }
    }
    Ok(())
}

fn refuse(
    why: &mut Why,
    what: &str,
    n: usize,
    world: usize,
    e: crate::fp8_config::Error,
) -> Result<(), crate::fp8_config::Error> {
    why.set(format!("{what} {n} does not split over {world} ranks"));
    Err(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_config::parse;

    fn release() -> Config {
        let mut why = Why::default();
        parse(std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"), &mut why).expect("release config")
    }

    /// Upstream: `fp8/partition.zig` had no tests of its own; the split behavior
    /// is pinned by `memory_test.zig` (ported in `fp8_memory`) and these
    /// port-added direct checks of `even`, `ffn` and the block refusals.
    #[test]
    fn even_shares_tile_and_refuse_unaligned_worlds() {
        let c = release();
        assert_eq!(even(12, 1, 1, 2), Ok(Share { lo: 6, len: 6 }));
        assert_eq!(ffn(1536, 2, 4), Ok(Share { lo: 768, len: 384 }));
        assert_eq!(even(10, 1, 0, 3), Err(crate::fp8_config::Error::UnsupportedWorld));
        assert_eq!(even(10, 0, 0, 2), Err(crate::fp8_config::Error::SplitNotOnBlocks));
        assert_eq!(even(10, 1, 2, 2), Err(crate::fp8_config::Error::UnsupportedWorld));
        // Attn.of on layer 0 indexed heads (32) at world 2 gives 16 heads and
        // 128-row aligned q/gate/o slices; the release's 4-rank splits are
        // pinned by fp8_memory's test.
        let a = Attn::of(&c, 0, 1, 2).expect("layer 0 splits");
        assert_eq!(a.heads, Share { lo: 16, len: 16 });
        assert_eq!(a.o_cols.lo % block, 0);
        assert!(!Engram::of(&c, 1, 2).expect("engram").bias);
    }
}
