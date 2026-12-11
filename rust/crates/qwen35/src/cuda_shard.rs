//! A TP rank's share of the dense Qwen3.5 hybrids on CUDA (the 27B): whole
//! heads, widths in 128s (EXL3 tiles).
//!
//! Port of `zig/src/families/qwen3_5/cuda_shard.zig` (239 lines).

/// Elements of an EXL3 tile: every n and k of a cut weight is a multiple of
/// it (cuda_shard.zig:6).
pub const UNIT: usize = 128;
/// A qwen35.cu attention head's rows (cuda_shard.zig:8).
pub const HEAD_DIM: usize = 256;
/// A linear-attention head's rows.
pub const DK: usize = 128;
/// The most ranks a group holds (cuda_shard.zig:11).
pub const MAX_WORLD: usize = 256;

/// The shard's refusals (cuda_shard.zig:14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadRank,
    UnevenSplit,
    KvHeads,
    NotOnTiles,
    EmptyShare,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadRank => "BadRank",
            Error::UnevenSplit => "UnevenSplit",
            Error::KvHeads => "KvHeads",
            Error::NotOnTiles => "NotOnTiles",
            Error::EmptyShare => "EmptyShare",
        })
    }
}

impl std::error::Error for Error {}

/// A half-open span of rows (cuda_shard.zig:16).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub lo: usize,
    pub hi: usize,
}

impl Span {
    pub fn len(self) -> usize {
        self.hi - self.lo
    }

    pub fn is_empty(self) -> bool {
        self.lo == self.hi
    }
}

/// The widths a plan cuts, as Geometry reads them (cuda_shard.zig:26).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub k_heads: usize,
    pub v_heads: usize,
}

/// One rank's spans (cuda_shard.zig:37).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Share {
    pub rank: usize,
    pub world: usize,
    pub q: Span,
    pub kv: Span,
    pub o: Span,
    pub qkv: [Span; 3],
    pub z: Span,
    pub heads: Span,
    pub out: Span,
    pub mlp: Span,
    pub vocab: Span,
    pub hidden: Span,
}

impl Share {
    /// Rank `rank` of `world`; refused where a count does not split evenly or
    /// a cut would leave the 128-tiles (cuda_shard.zig:52 of).
    ///
    /// # Errors
    /// [`Error::BadRank`], [`Error::NotOnTiles`], [`Error::UnevenSplit`],
    /// [`Error::KvHeads`] or [`Error::EmptyShare`].
    pub fn of(s: Shape, rank: usize, world: usize) -> Result<Share, Error> {
        if world == 0 || world > MAX_WORLD || rank >= world {
            return Err(Error::BadRank);
        }
        if s.hidden % UNIT != 0 {
            return Err(Error::NotOnTiles);
        }
        let q = evenly(s.q_heads, rank, world)?;
        let kv = kv_heads(s.kv_heads, rank, world)?;
        let k = evenly(s.k_heads, rank, world)?;
        let v = evenly(s.v_heads, rank, world)?;
        let mlp = tiles(s.intermediate, rank, world)?;
        let vocab = tiles(s.vocab, rank, world)?;
        let hidden = tiles(s.hidden, rank, world)?;
        let keys = s.k_heads * DK;
        Ok(Share {
            rank,
            world,
            q: scale(q, 2 * HEAD_DIM),
            kv: scale(kv, HEAD_DIM),
            o: scale(q, HEAD_DIM),
            qkv: [
                scale(k, DK),
                shift(scale(k, DK), keys),
                shift(scale(v, DK), 2 * keys),
            ],
            z: scale(v, DK),
            heads: v,
            out: scale(v, DK),
            mlp,
            vocab,
            hidden,
        })
    }

    /// conv1d's channels are in_proj_qkv's rows, cut by the same three spans
    /// (cuda_shard.zig:80).
    pub fn conv(self) -> [Span; 3] {
        self.qkv
    }
}

/// Rank `rank`'s `[lo, hi)` of `total` units, split evenly
/// (cuda_shard.zig:86).
fn evenly(total: usize, rank: usize, world: usize) -> Result<Span, Error> {
    if total % world != 0 {
        return Err(Error::UnevenSplit);
    }
    if total == 0 {
        return Err(Error::EmptyShare);
    }
    let part = total / world;
    Ok(Span {
        lo: rank * part,
        hi: (rank + 1) * part,
    })
}

/// Whole KV heads a rank, or, with fewer heads than ranks, one head kept by
/// its query ranks (cuda_shard.zig:94).
fn kv_heads(total: usize, rank: usize, world: usize) -> Result<Span, Error> {
    if total >= world {
        if total % world != 0 {
            return Err(Error::KvHeads);
        }
        return evenly(total, rank, world);
    }
    if total == 0 || world % total != 0 {
        return Err(Error::KvHeads);
    }
    let head = rank / (world / total);
    Ok(Span {
        lo: head,
        hi: head + 1,
    })
}

/// `[lo, hi)` of `total` elements in whole 128-tiles; refused, not rounded,
/// where a half would leave them (cuda_shard.zig:105).
fn tiles(total: usize, rank: usize, world: usize) -> Result<Span, Error> {
    if total % UNIT != 0 {
        return Err(Error::NotOnTiles);
    }
    let part = match evenly(total / UNIT, rank, world) {
        Ok(p) => p,
        Err(Error::UnevenSplit) => return Err(Error::NotOnTiles),
        Err(e) => return Err(e),
    };
    Ok(scale(part, UNIT))
}

fn scale(s: Span, by: usize) -> Span {
    Span {
        lo: s.lo * by,
        hi: s.hi * by,
    }
}

fn shift(s: Span, by: usize) -> Span {
    Span {
        lo: s.lo + by,
        hi: s.hi + by,
    }
}

/// The 27B's widths: 24 query heads over 4 KV heads, 48 value heads over 16
/// (cuda_shard.zig:120).
pub const QWEN27: Shape = Shape {
    hidden: 5120,
    intermediate: 17408,
    vocab: 248320,
    q_heads: 24,
    kv_heads: 4,
    k_heads: 16,
    v_heads: 48,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (cuda_shard.zig:122): TP=2 halves every weight
    /// of the 27B.
    #[test]
    fn tp2_halves_every_weight() {
        let r0 = Share::of(QWEN27, 0, 2).unwrap();
        let r1 = Share::of(QWEN27, 1, 2).unwrap();
        assert_eq!(r0.q, Span { lo: 0, hi: 6144 });
        assert_eq!(
            r1.q,
            Span {
                lo: 6144,
                hi: 12288
            }
        );
        assert_eq!(r0.kv, Span { lo: 0, hi: 512 });
        assert_eq!(r1.kv, Span { lo: 512, hi: 1024 });
        assert_eq!(r0.o, Span { lo: 0, hi: 3072 });
        assert_eq!(r1.o, Span { lo: 3072, hi: 6144 });
        assert_eq!(
            r0.qkv,
            [
                Span { lo: 0, hi: 1024 },
                Span { lo: 2048, hi: 3072 },
                Span { lo: 4096, hi: 7168 }
            ]
        );
        assert_eq!(
            r1.qkv,
            [
                Span { lo: 1024, hi: 2048 },
                Span { lo: 3072, hi: 4096 },
                Span {
                    lo: 7168,
                    hi: 10240
                }
            ]
        );
        assert_eq!(r1.conv(), r1.qkv);
        assert_eq!(r0.z, Span { lo: 0, hi: 3072 });
        assert_eq!(r1.z, Span { lo: 3072, hi: 6144 });
        assert_eq!(r0.heads, Span { lo: 0, hi: 24 });
        assert_eq!(r1.heads, Span { lo: 24, hi: 48 });
        assert_eq!(r0.out, Span { lo: 0, hi: 3072 });
        assert_eq!(r1.out, Span { lo: 3072, hi: 6144 });
        assert_eq!(r0.mlp, Span { lo: 0, hi: 8704 });
        assert_eq!(
            r1.mlp,
            Span {
                lo: 8704,
                hi: 17408
            }
        );
        assert_eq!(r0.vocab, Span { lo: 0, hi: 124160 });
        assert_eq!(
            r1.vocab,
            Span {
                lo: 124160,
                hi: 248320
            }
        );
        assert_eq!(r0.hidden, Span { lo: 0, hi: 2560 });
        assert_eq!(r1.hidden, Span { lo: 2560, hi: 5120 });
    }

    /// Upstream's second walk (cuda_shard.zig:148): TP=1 keeps everything.
    #[test]
    fn tp1_keeps_every_weight_whole() {
        let r = Share::of(QWEN27, 0, 1).unwrap();
        assert_eq!(r.q, Span { lo: 0, hi: 12288 });
        assert_eq!(r.kv, Span { lo: 0, hi: 1024 });
        assert_eq!(
            r.qkv,
            [
                Span { lo: 0, hi: 2048 },
                Span { lo: 2048, hi: 4096 },
                Span {
                    lo: 4096,
                    hi: 10240
                }
            ]
        );
        assert_eq!(r.vocab, Span { lo: 0, hi: 248320 });
        assert_eq!(r.hidden, Span { lo: 0, hi: 5120 });
    }

    /// Upstream's third walk (cuda_shard.zig:157): TP=4 and TP=8, the
    /// latter's head split and tile refusal.
    #[test]
    fn tp4_and_tp8_split_heads_and_tiles() {
        let r3 = Share::of(QWEN27, 3, 4).unwrap();
        assert_eq!(
            r3.q,
            Span {
                lo: 9216,
                hi: 12288
            }
        );
        assert_eq!(r3.kv, Span { lo: 768, hi: 1024 });
        assert_eq!(
            r3.mlp,
            Span {
                lo: 13056,
                hi: 17408
            }
        );
        assert_eq!(
            r3.vocab,
            Span {
                lo: 186240,
                hi: 248320
            }
        );
        assert_eq!(r3.hidden, Span { lo: 3840, hi: 5120 });
        // 1,940 vocabulary tiles do not split by 8
        assert_eq!(Share::of(QWEN27, 5, 8).err(), Some(Error::NotOnTiles));
        let wide = Shape {
            vocab: 248832,
            ..QWEN27
        };
        let r5 = Share::of(wide, 5, 8).unwrap();
        assert_eq!(r5.q, Span { lo: 7680, hi: 9216 });
        assert_eq!(r5.kv, Span { lo: 512, hi: 768 });
        assert_eq!(r5.qkv[0], Span { lo: 1280, hi: 1536 });
        assert_eq!(r5.hidden, Span { lo: 3200, hi: 3840 });
    }

    /// Upstream's fourth walk (cuda_shard.zig:175): a width or half off the
    /// tiles is refused by name.
    #[test]
    fn off_tile_widths_are_refused() {
        let mut s = Shape {
            intermediate: 17408 + 64,
            ..QWEN27
        };
        assert_eq!(Share::of(s, 0, 2).err(), Some(Error::NotOnTiles));
        s = Shape {
            intermediate: 3 * 128,
            ..QWEN27
        };
        assert_eq!(Share::of(s, 1, 2).err(), Some(Error::NotOnTiles));
        s = Shape {
            hidden: 5120 + 64,
            ..QWEN27
        };
        assert_eq!(Share::of(s, 0, 1).err(), Some(Error::NotOnTiles));
        s = Shape {
            vocab: 248320 + 1,
            ..QWEN27
        };
        assert_eq!(Share::of(s, 0, 2).err(), Some(Error::NotOnTiles));
        s = Shape {
            hidden: 41 * 128,
            ..QWEN27
        };
        assert_eq!(Share::of(s, 0, 2).err(), Some(Error::NotOnTiles));
        assert!(Share::of(s, 0, 1).is_ok());
    }

    /// Upstream's fifth walk (cuda_shard.zig:194): unsplittable heads and
    /// absent ranks are refused.
    #[test]
    fn bad_heads_and_ranks_are_refused() {
        assert_eq!(Share::of(QWEN27, 0, 3).err(), Some(Error::KvHeads));
        assert_eq!(Share::of(QWEN27, 0, 16).err(), Some(Error::UnevenSplit));
        assert_eq!(Share::of(QWEN27, 2, 2).err(), Some(Error::BadRank));
        assert_eq!(Share::of(QWEN27, 0, 0).err(), Some(Error::BadRank));
        assert_eq!(
            Share::of(QWEN27, 0, MAX_WORLD + 1).err(),
            Some(Error::BadRank)
        );
        let s = Shape {
            v_heads: 0,
            ..QWEN27
        };
        assert_eq!(Share::of(s, 0, 2).err(), Some(Error::EmptyShare));
    }

    /// Upstream's sixth walk (cuda_shard.zig:205): a rank keeps the key head
    /// of each of its value heads and the KV head of each of its query heads.
    #[test]
    fn a_rank_keeps_the_heads_of_its_spans() {
        let s = Shape {
            vocab: 248832,
            ..QWEN27
        };
        for world in [1usize, 2, 4, 8] {
            for rank in 0..world {
                let p = Share::of(s, rank, world).unwrap();
                let keys = s.k_heads * DK;
                let key_lo = (p.qkv[1].lo - keys) / DK;
                let key_hi = (p.qkv[1].hi - keys) / DK;
                for hv in p.heads.lo..p.heads.hi {
                    let hk = hv / (s.v_heads / s.k_heads);
                    assert!(hk >= key_lo && hk < key_hi);
                }
                assert_eq!(p.heads.lo * DK, p.z.lo);
                assert_eq!(p.heads.hi * DK, p.z.hi);
                for h in p.q.lo / (2 * HEAD_DIM)..p.q.hi / (2 * HEAD_DIM) {
                    let kv_head = h / (s.q_heads / s.kv_heads);
                    assert!(kv_head * HEAD_DIM >= p.kv.lo);
                    assert!((kv_head + 1) * HEAD_DIM <= p.kv.hi);
                }
            }
        }
    }

    /// Upstream's seventh walk (cuda_shard.zig:226): the ranks' hidden spans
    /// tile the width in whole 128-tiles, in rank order.
    #[test]
    fn the_hidden_spans_tile_the_width() {
        let s = Shape {
            vocab: 248832,
            ..QWEN27
        };
        for world in [1usize, 2, 4, 8] {
            let mut next = 0usize;
            for rank in 0..world {
                let h = Share::of(s, rank, world).unwrap().hidden;
                assert_eq!(next, h.lo);
                assert!(h.len() % UNIT == 0 && !h.is_empty());
                next = h.hi;
            }
            assert_eq!(next, s.hidden);
        }
    }
}
