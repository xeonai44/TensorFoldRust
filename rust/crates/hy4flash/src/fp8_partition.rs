//! W8A16 tensor-parallel partitioning (world 1/2/4 on 128-row FP8 blocks)
//! and the host-side config geometry the ported fp8 runtime reads.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/partition.zig` (93 lines). Because
//! `fp8/config.zig` is assigned to another tranche, [`Fp8Config`] carries the
//! subset of its fields and helpers these host modules consume; its
//! [`Default`] matches the released `fp8/fixtures/config.json` geometry.
//! Device buffer allocation and loading stay gaps.

/// Upstream: `fp8/config.zig:5  pub const max_layers`.
pub const MAX_LAYERS: usize = 64;
/// Upstream: `fp8/config.zig:8  pub const engram_layers`.
pub const ENGRAM_LAYERS: usize = 4;
/// Upstream: `fp8/config.zig:9  pub const engram_orders`.
pub const ENGRAM_ORDERS: usize = 2;
/// Upstream: `fp8/config.zig:10  pub const engram_heads_per_order`.
pub const ENGRAM_HEADS_PER_ORDER: usize = 8;
/// Upstream: `fp8/config.zig:11  pub const engram_heads`.
pub const ENGRAM_HEADS: usize = ENGRAM_ORDERS * ENGRAM_HEADS_PER_ORDER;
/// Upstream: `fp8_partition.zig:8  pub const max_world`.
pub const MAX_WORLD: usize = 4;
/// Upstream: `fp8_partition.zig:9  pub const block` (`core.quant.fp8.block`).
pub const BLOCK: usize = 128;

/// Upstream's side-channel refusal message (`fp8/config.zig:14  pub const Why`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    message: String,
}

impl Why {
    /// Upstream: `Why.set`.
    pub fn set(&mut self, message: impl Into<String>) {
        self.message = message.into();
    }

    /// Upstream: `Why.text`.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.message
    }
}

/// Upstream: `fp8/config.zig:25  pub const Attention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Indexed,
    Sliding,
}

/// Upstream: `fp8/config.zig:28  pub const Heads`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heads {
    pub count: usize,
    pub nope: usize,
    pub rope: usize,
    pub v: usize,
    pub theta: f64,
}

/// The host subset of `fp8/config.zig:30  pub const Config` read by the
/// ported fp8 modules.
#[derive(Clone, Debug, PartialEq)]
pub struct Fp8Config {
    pub layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub max_positions: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub indexed: Heads,
    pub sliding: Heads,
    pub window: usize,
    pub kind: [Attention; MAX_LAYERS],
    pub dense: [bool; MAX_LAYERS],
    pub dense_width: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_width: usize,
    pub latent: usize,
    pub shared_width: usize,
    pub routed_scale: f32,
    pub swiglu_limit: f32,
    pub norm_topk: bool,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub eps: f32,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_ratio: usize,
    pub index_groups: usize,
    pub engram_ids: [u32; ENGRAM_LAYERS],
    pub engram_sizes: [[u64; ENGRAM_HEADS]; ENGRAM_LAYERS],
    pub engram_dim: usize,
    pub engram_pad: u32,
    pub engram_seed: u64,
    pub engram_map: usize,
    pub engram_fp8_embedding: bool,
    pub image_token: u32,
    pub video_token: u32,
    pub vision: bool,
}

impl Default for Fp8Config {
    fn default() -> Self {
        Fp8Config {
            layers: 42,
            hidden: 3072,
            vocab: 120_832,
            max_positions: 1_048_576,
            q_lora: 1024,
            kv_lora: 512,
            indexed: Heads {
                count: 32,
                nope: 192,
                rope: 64,
                v: 256,
                theta: 10_000_000.0,
            },
            sliding: Heads {
                count: 64,
                nope: 192,
                rope: 64,
                v: 256,
                theta: 10_000.0,
            },
            window: 512,
            kind: [Attention::Sliding; MAX_LAYERS],
            dense: [false; MAX_LAYERS],
            dense_width: 13_824,
            experts: 512,
            top_k: 16,
            expert_width: 1536,
            latent: 1536,
            shared_width: 1536,
            routed_scale: 3.998,
            swiglu_limit: 10.0,
            norm_topk: true,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            eps: 1e-5,
            index_heads: 16,
            index_dim: 128,
            index_ratio: 4,
            index_groups: 512,
            engram_ids: [2, 12, 22, 32],
            engram_sizes: [[0; ENGRAM_HEADS]; ENGRAM_LAYERS],
            engram_dim: 96,
            engram_pad: 120_002,
            engram_seed: 0,
            engram_map: 120_818,
            engram_fp8_embedding: true,
            image_token: 120_120,
            video_token: 120_124,
            vision: false,
        }
    }
}

impl Fp8Config {
    /// Upstream: `fp8/config.zig:74  Config.heads`.
    #[must_use]
    pub fn heads(&self, layer: usize) -> Heads {
        if self.kind[layer] == Attention::Indexed {
            self.indexed
        } else {
            self.sliding
        }
    }

    /// Upstream: `fp8/config.zig:79  Config.recall`.
    #[must_use]
    pub fn recall(&self) -> usize {
        self.index_groups * self.index_ratio
    }

    /// Upstream: `fp8/config.zig:85  Config.engramSlot`.
    #[must_use]
    pub fn engram_slot(&self, layer: usize) -> Option<usize> {
        self.engram_ids
            .iter()
            .position(|&id| id == (layer + 1) as u32)
    }

    /// Upstream: `fp8/config.zig:99  Config.isEngramMasked`.
    #[must_use]
    pub fn is_engram_masked(&self, token: u32) -> bool {
        token == self.engram_pad || token == self.image_token || token == self.video_token
    }
}

/// The partition errors (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedWorld,
    SplitNotOnBlocks,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedWorld => "UnsupportedWorld",
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `fp8_partition.zig:12  pub const Share`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Share {
    pub lo: usize,
    pub len: usize,
}

impl Share {
    /// Upstream: `Share.scaled`.
    #[must_use]
    pub fn scaled(self, by: usize) -> Share {
        Share {
            lo: self.lo * by,
            len: self.len * by,
        }
    }
}

/// Upstream: `fp8_partition.zig:23  pub fn even`.
///
/// # Errors
/// [`Error::UnsupportedWorld`] for a world outside 1/2/4 or a bad rank,
/// [`Error::SplitNotOnBlocks`] for a zero unit or an uneven split.
pub fn even(count: usize, unit: usize, rank: usize, world: usize) -> Result<Share, Error> {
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

/// Upstream: `fp8_partition.zig:35  pub const Attn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attn {
    pub heads: Share,
    pub q_rows: Share,
    pub gate_rows: Share,
    pub kv_rows: Share,
    pub o_cols: Share,
    pub q_a_rows: Share,
}

impl Attn {
    /// Upstream: `fp8_partition.zig:44  Attn.of`.
    ///
    /// # Errors
    /// [`Error::UnsupportedWorld`] or [`Error::SplitNotOnBlocks`].
    pub fn of(c: &Fp8Config, layer: usize, rank: usize, world: usize) -> Result<Attn, Error> {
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
            if s.lo % BLOCK != 0 || s.len % BLOCK != 0 {
                return Err(Error::SplitNotOnBlocks);
            }
        }
        Ok(a)
    }
}

/// Upstream: `fp8_partition.zig:68  pub fn expert`.
///
/// # Errors
/// [`Error::UnsupportedWorld`] or [`Error::SplitNotOnBlocks`].
pub fn expert(c: &Fp8Config, rank: usize, world: usize) -> Result<Share, Error> {
    even(c.expert_width, BLOCK, rank, world)
}

/// Upstream: `fp8_partition.zig:43  pub const Engram`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Engram {
    pub heads: Share,
    pub cols: Share,
    pub bias: bool,
}

impl Engram {
    /// Upstream: `fp8_partition.zig:48  Engram.of`.
    ///
    /// # Errors
    /// [`Error::UnsupportedWorld`] or [`Error::SplitNotOnBlocks`].
    pub fn of(c: &Fp8Config, rank: usize, world: usize) -> Result<Engram, Error> {
        let total = ENGRAM_HEADS;
        if world == 0 || world > MAX_WORLD || rank >= world || total % world != 0 {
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

    /// Upstream: `fp8_partition.zig:62  Engram.rows`.
    #[must_use]
    pub fn rows(&self, c: &Fp8Config, slot: usize) -> Share {
        let mut lo: usize = 0;
        for &p in &c.engram_sizes[slot][..self.heads.lo] {
            lo += p as usize;
        }
        let mut len: usize = 0;
        for &p in &c.engram_sizes[slot][self.heads.lo..][..self.heads.len] {
            len += p as usize;
        }
        Share { lo, len }
    }
}

/// Upstream: `fp8_partition.zig:72  pub fn vocab`.
///
/// # Errors
/// [`Error::UnsupportedWorld`] or [`Error::SplitNotOnBlocks`].
pub fn vocab(c: &Fp8Config, rank: usize, world: usize) -> Result<Share, Error> {
    even(c.vocab, 1, rank, world)
}

fn refuse(why: &mut Why, what: &str, n: usize, world: usize) {
    why.set(format!("{what} {n} does not split over {world} ranks"));
}

/// Upstream: `fp8_partition.zig:76  pub fn check`.
///
/// # Errors
/// The first [`Error`] its per-rank splits raise, with `why` naming it.
pub fn check(c: &Fp8Config, world: usize, why: &mut Why) -> Result<(), Error> {
    if world != 1 && world != 2 && world != 4 {
        why.set(format!("Hy4-flash supports TP=1, 2 or 4 (got {world})"));
        return Err(Error::UnsupportedWorld);
    }
    for r in 0..world {
        for l in 0..c.layers {
            if let Err(e) = Attn::of(c, l, r, world) {
                why.set(format!(
                    "layer {l}: {} heads do not split over {world} ranks on {BLOCK}-row blocks",
                    c.heads(l).count
                ));
                return Err(e);
            }
        }
        if let Err(e) = expert(c, r, world) {
            refuse(why, "routed expert width", c.expert_width, world);
            return Err(e);
        }
        if let Err(e) = even(c.shared_width, BLOCK, r, world) {
            refuse(why, "shared expert width", c.shared_width, world);
            return Err(e);
        }
        if let Err(e) = even(c.dense_width, BLOCK, r, world) {
            refuse(why, "dense FFN width", c.dense_width, world);
            return Err(e);
        }
        if let Err(e) = Engram::of(c, r, world) {
            refuse(why, "Engram heads", ENGRAM_HEADS, world);
            return Err(e);
        }
        if let Err(e) = vocab(c, r, world) {
            refuse(why, "vocabulary", c.vocab, world);
            return Err(e);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins `even`, `Attn`, `Engram::rows` and `check` over the
    /// released geometry (partition.zig has no upstream test block).
    #[test]
    fn port_added_partition_splits_and_refusals() {
        let mut c = Fp8Config::default();
        c.kind[0] = Attention::Indexed;
        assert_eq!(even(8, 1, 1, 4), Ok(Share { lo: 2, len: 2 }));
        assert_eq!(even(8, 1, 0, 3), Err(Error::UnsupportedWorld));
        assert_eq!(even(8, 1, 4, 4), Err(Error::UnsupportedWorld));
        assert_eq!(even(100, 128, 0, 1), Err(Error::SplitNotOnBlocks));
        let a = Attn::of(&c, 0, 1, 2).expect("split");
        assert_eq!(a.heads, Share { lo: 16, len: 16 });
        assert_eq!(a.q_rows, Share { lo: 4096, len: 4096 });
        assert_eq!(a.gate_rows, Share { lo: 4096, len: 4096 });
        assert_eq!(a.kv_rows, Share { lo: 7168, len: 7168 });
        assert_eq!(a.o_cols, Share { lo: 4096, len: 4096 });
        let s = Attn::of(&c, 1, 0, 4).expect("sliding split");
        assert_eq!(s.heads, Share { lo: 0, len: 16 });
        assert_eq!(s.q_rows, Share { lo: 0, len: 4096 });
        // 16-head indexed layers divide by 8 only up to world 2 in whole 128-row blocks
        let mut bad = Fp8Config::default();
        bad.kind[0] = Attention::Indexed;
        bad.indexed.count = 16;
        assert_eq!(Attn::of(&bad, 0, 0, 2).map(|x| x.heads.len), Ok(8));
        assert_eq!(Attn::of(&bad, 0, 0, 4).map(|x| x.heads.len), Ok(4));
        let e = Engram::of(&c, 1, 2).expect("engram split");
        assert_eq!(e.heads, Share { lo: 8, len: 8 });
        assert_eq!(e.cols, Share { lo: 768, len: 768 });
        assert!(!e.bias);
        c.engram_sizes[0] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        assert_eq!(e.rows(&c, 0), Share { lo: 36, len: 100 });
        let mut why = Why::default();
        check(&c, 2, &mut why).expect("TP=2 geometry");
        why = Why::default();
        assert_eq!(check(&c, 3, &mut why), Err(Error::UnsupportedWorld));
        assert_eq!(why.text(), "Hy4-flash supports TP=1, 2 or 4 (got 3)");
        c.vocab = 7;
        why = Why::default();
        assert_eq!(check(&c, 2, &mut why), Err(Error::SplitNotOnBlocks));
        assert_eq!(why.text(), "vocabulary 7 does not split over 2 ranks");
        // Engram rows cover every prime exactly once across ranks
        let mut owned = Fp8Config::default();
        owned.engram_sizes[0] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let mut total = 0usize;
        for r in 0..4 {
            let e = Engram::of(&owned, r, 4).expect("split");
            let s = e.rows(&owned, 0);
            assert_eq!(s.lo, total);
            total += s.len;
        }
        assert_eq!(total, 136);
    }
}
