//! Qwen3.5's tensor-parallel cuts as mesh declarations, mirrored from
//! `zig/src/families/qwen3_5/slicing_decl_test.zig` and
//! `zig/src/families/qwen3_5/cuda_shard_decl_test.zig`.
//!
//! The declarations themselves are the already-ported
//! `tensorfold_cluster::mesh_shard` (`zig/src/fabric/mesh/shard.zig`); these
//! walks prove that the host slicing (`crate::slicing`) and dense CUDA share
//! (`crate::cuda_shard`) arithmetic agree with them at every world and
//! refusal.

use tensorfold_cluster::mesh_shard as shard;
use tensorfold_core::quant::slice::{Rank, Span};

use crate::config_checks::Mrope;
use crate::cuda_shard as cs;
use crate::spec::Spec;

const WORLDS: [usize; 4] = [1, 2, 4, 8];

fn group(rank: usize, world: usize) -> tensorfold_fabric::mesh::Group {
    tensorfold_fabric::mesh::tensor_group(rank as u32, world as u32)
}

fn to_span(r: shard::Range) -> Span {
    Span {
        from: r.lo as usize,
        to: r.hi as usize,
    }
}

/// Whether `even` refuses one of `widths` at `world`.
fn uneven(widths: &[usize], world: usize) -> bool {
    widths.iter().any(|w| w % world != 0)
}

/// Mirrors `slicing_decl_test.zig:29  test "packed outputs: each segment cut evenly at its offset, as segments cuts q | k | v and in_proj_qkv"`.
#[test]
fn packed_outputs_each_segment_cut_evenly_at_its_offset() {
    let packs: [&[usize]; 5] = [
        &[2048, 2048, 4096],
        &[4096, 4096, 8192],
        &[1536, 1536, 3072],
        &[4096 * 2],
        &[6, 6, 12],
    ];
    for widths in packs {
        for world in WORLDS {
            let mut segs = [0u64; 3];
            let mut total: u64 = 0;
            for (i, w) in widths.iter().enumerate() {
                segs[i] = *w as u64;
                total += *w as u64;
            }
            let d = shard::Decl {
                kind: shard::Kind::Column,
                unit: 1,
                rule: shard::Rule::Even,
                segments: &segs[..widths.len()],
                ..shard::Decl::default()
            };
            for rank in 0..world {
                let mut out = [shard::Range { lo: 0, hi: 0 }; 3];
                let got = shard::ranges(d, total, group(rank, world), &mut out);
                if uneven(widths, world) {
                    assert_eq!(got.err(), Some(shard::Error::Uneven));
                    continue;
                }
                let mut buf = [Span { from: 0, to: 0 }; 3];
                let n = crate::slicing::segments(widths, Rank { rank, world }, &mut buf, "q_proj")
                    .unwrap();
                let g = got.unwrap();
                assert_eq!(n, g.len());
                for (w, x) in buf[..n].iter().zip(g.iter()) {
                    assert_eq!(*w, to_span(*x));
                }
            }
        }
    }
}

/// Mirrors `slicing_decl_test.zig:55  test "gate and up are two projections that share one range of the intermediate width"`.
#[test]
fn gate_and_up_share_one_range_of_the_intermediate_width() {
    for width in [12288usize, 17408, 6] {
        for world in WORLDS {
            for rank in 0..world {
                let d = shard::Decl {
                    kind: shard::Kind::Column,
                    unit: 1,
                    rule: shard::Rule::Even,
                    ..shard::Decl::default()
                };
                let got = shard::range(d, width as u64, group(rank, world));
                if uneven(&[width], world) {
                    assert_eq!(got.err(), Some(shard::Error::Uneven));
                    continue;
                }
                let mut buf = [Span { from: 0, to: 0 }; 1];
                let n = crate::slicing::segments(&[width], Rank { rank, world }, &mut buf, "mlp")
                    .unwrap();
                assert_eq!(buf[..n][0], to_span(got.unwrap()));
            }
        }
    }
}

/// Mirrors `slicing_decl_test.zig:68  test "kv heads: whole heads a rank, or one head kept by its query ranks, refused as kvSpan refuses"`.
#[test]
fn kv_heads_whole_a_rank_or_one_head_kept_by_its_query_ranks() {
    let head_dim = 128usize;
    for kv_heads in [1usize, 2, 3, 4, 6, 8] {
        for world in WORLDS.into_iter().chain([3usize, 6]) {
            for rank in 0..world {
                let mut buf = [Span { from: 0, to: 0 }; 1];
                let want = crate::slicing::kv_span(
                    kv_heads * head_dim,
                    kv_heads,
                    Rank { rank, world },
                    &mut buf,
                );
                let d = shard::Decl {
                    kind: shard::Kind::Column,
                    unit: head_dim as u64,
                    rule: shard::Rule::Even,
                    replicate: true,
                    ..shard::Decl::default()
                };
                let got = shard::range(d, (kv_heads * head_dim) as u64, group(rank, world));
                match got {
                    Err(shard::Error::Uneven) | Err(shard::Error::ReplicaMismatch) => {
                        assert!(matches!(want, Err(crate::slicing::Error::KvHeads)));
                        continue;
                    }
                    Err(e) => panic!("unexpected mesh error {e:?}"),
                    Ok(range) => {
                        let n = want.unwrap();
                        assert_eq!(buf[..n][0], to_span(range));
                    }
                }
            }
        }
    }
}

/// Mirrors `slicing_decl_test.zig:85  test "localSpec's head counts are whole even shares of heads, key heads and value heads; the kv count stays its own"`.
#[test]
fn local_spec_head_counts_are_whole_even_shares() {
    let mut s = Spec {
        hidden: 4096,
        intermediate: 12288,
        n_layers: 4,
        heads: 32,
        kv_heads: 2,
        head_dim: 256,
        key_heads: 16,
        value_heads: 32,
        key_dim: 128,
        value_dim: 128,
        conv: 4,
        vocab: 248320,
        eps: 1e-6,
        rope_theta: 1e7,
        rotary_dim: 64,
        bits: 4,
        group: 64,
        experts: 0,
        top_k: 0,
        moe_width: 0,
        shared_width: 0,
        mtp_layers: 0,
        full_layers: [false; crate::config_checks::MAX_LAYERS],
        mrope: Mrope::default(),
        max_position: 262144,
    };
    // heads, key heads, value heads, vocabulary: each fixture past the first
    // breaks one count at world 8.
    let fixtures = [
        [32usize, 16, 32, 248320],
        [36, 16, 32, 248320],
        [32, 12, 32, 248320],
        [32, 16, 36, 248320],
        [32, 16, 32, 248324],
    ];
    for h in fixtures {
        for world in WORLDS {
            s.heads = h[0];
            s.key_heads = h[1];
            s.value_heads = h[2];
            s.vocab = h[3];
            let even = shard::Decl {
                kind: shard::Kind::Column,
                unit: 1,
                rule: shard::Rule::Even,
                ..shard::Decl::default()
            };
            let counts = [s.heads, s.key_heads, s.value_heads, s.vocab];
            for count in counts {
                for rank in 0..world {
                    let got = shard::range(even, count as u64, group(rank, world));
                    if uneven(&[count], world) {
                        assert_eq!(got.err(), Some(shard::Error::Uneven));
                    } else {
                        assert_eq!(got.unwrap().len(), (count / world) as u64);
                    }
                }
            }
            if uneven(&counts, world) {
                continue;
            }
            for rank in 0..world {
                let local = crate::slicing::local_spec(&s, Rank { rank, world }).unwrap();
                assert_eq!(
                    local.heads as u64,
                    shard::range(even, s.heads as u64, group(rank, world))
                        .unwrap()
                        .len()
                );
                assert_eq!(
                    local.key_heads as u64,
                    shard::range(even, s.key_heads as u64, group(rank, world))
                        .unwrap()
                        .len()
                );
                assert_eq!(
                    local.value_heads as u64,
                    shard::range(even, s.value_heads as u64, group(rank, world))
                        .unwrap()
                        .len()
                );
                assert_eq!(local.kv_heads, (s.kv_heads / world).max(1));
            }
        }
    }
}

/// The refusal `Share.of` names for a mesh refusal; `uneven` is the name of
/// an even split that does not divide.
fn named(e: shard::Error, uneven: cs::Error) -> cs::Error {
    match e {
        shard::Error::BadGroup => cs::Error::BadRank,
        shard::Error::NotOnUnits => cs::Error::NotOnTiles,
        shard::Error::EmptyShare => cs::Error::EmptyShare,
        shard::Error::Uneven => uneven,
        shard::Error::ReplicaMismatch => cs::Error::KvHeads,
        shard::Error::BadWeights | shard::Error::NotPowerOfTwo => {
            unreachable!("range does not return weighted errors")
        }
    }
}

fn span(
    d: shard::Decl<'_>,
    total: usize,
    rank: usize,
    world: usize,
    uneven: cs::Error,
) -> Result<cs::Span, cs::Error> {
    match shard::range(d, total as u64, group(rank, world)) {
        Ok(r) => Ok(cs::Span {
            lo: r.lo as usize,
            hi: r.hi as usize,
        }),
        Err(e) => Err(named(e, uneven)),
    }
}

fn segment(r: shard::Range) -> cs::Span {
    cs::Span {
        lo: r.lo as usize,
        hi: r.hi as usize,
    }
}

/// Every weight's share declared as the mesh declares it, in the order
/// `Share.of` reads the widths (mirrors `cuda_shard_decl_test.zig:31`).
fn declared_of(s: cs::Shape, rank: usize, world: usize) -> Result<cs::Share, cs::Error> {
    let hidden = shard::Decl {
        kind: shard::Kind::Replicated,
        unit: cs::UNIT as u64,
        ..shard::Decl::default()
    };
    let _ = span(hidden, s.hidden, rank, world, cs::Error::NotOnTiles)?;
    let heads = shard::Decl {
        kind: shard::Kind::Column,
        unit: 1,
        rule: shard::Rule::Even,
        ..shard::Decl::default()
    };
    let q_rows = shard::Decl {
        kind: shard::Kind::Column,
        unit: (2 * cs::HEAD_DIM) as u64,
        rule: shard::Rule::Even,
        ..shard::Decl::default()
    };
    let q = span(
        q_rows,
        s.q_heads * 2 * cs::HEAD_DIM,
        rank,
        world,
        cs::Error::UnevenSplit,
    )?;
    let kv_rows = shard::Decl {
        kind: shard::Kind::Column,
        unit: cs::HEAD_DIM as u64,
        rule: shard::Rule::Even,
        replicate: true,
        ..shard::Decl::default()
    };
    let kv = span(
        kv_rows,
        s.kv_heads * cs::HEAD_DIM,
        rank,
        world,
        cs::Error::KvHeads,
    )?;
    let o_cols = shard::Decl {
        kind: shard::Kind::Row,
        unit: cs::HEAD_DIM as u64,
        rule: shard::Rule::Even,
        ..shard::Decl::default()
    };
    let o = span(
        o_cols,
        s.q_heads * cs::HEAD_DIM,
        rank,
        world,
        cs::Error::UnevenSplit,
    )?;
    let segments = [
        (s.k_heads * cs::DK) as u64,
        (s.k_heads * cs::DK) as u64,
        (s.v_heads * cs::DK) as u64,
    ];
    let qkv_rows = shard::Decl {
        kind: shard::Kind::Column,
        unit: cs::DK as u64,
        rule: shard::Rule::Even,
        segments: &segments,
        ..shard::Decl::default()
    };
    let mut cut = [shard::Range { lo: 0, hi: 0 }; 3];
    let qkv = shard::ranges(
        qkv_rows,
        segments[0] + segments[1] + segments[2],
        group(rank, world),
        &mut cut,
    )
    .map_err(|e| named(e, cs::Error::UnevenSplit))?;
    let z_rows = shard::Decl {
        kind: shard::Kind::Column,
        unit: cs::DK as u64,
        rule: shard::Rule::Even,
        ..shard::Decl::default()
    };
    let z = span(
        z_rows,
        s.v_heads * cs::DK,
        rank,
        world,
        cs::Error::UnevenSplit,
    )?;
    let heads_rows = span(heads, s.v_heads, rank, world, cs::Error::UnevenSplit)?;
    let out_cols = shard::Decl {
        kind: shard::Kind::Row,
        unit: cs::DK as u64,
        rule: shard::Rule::Even,
        ..shard::Decl::default()
    };
    let out = span(
        out_cols,
        s.v_heads * cs::DK,
        rank,
        world,
        cs::Error::UnevenSplit,
    )?;
    let tile_rows = shard::Decl {
        kind: shard::Kind::Column,
        unit: cs::UNIT as u64,
        rule: shard::Rule::Even,
        ..shard::Decl::default()
    };
    let tile_cols = shard::Decl {
        kind: shard::Kind::Row,
        unit: cs::UNIT as u64,
        rule: shard::Rule::Even,
        ..shard::Decl::default()
    };
    let gate = span(
        tile_rows,
        s.intermediate,
        rank,
        world,
        cs::Error::NotOnTiles,
    )?;
    let down = span(
        tile_cols,
        s.intermediate,
        rank,
        world,
        cs::Error::NotOnTiles,
    )?;
    // gate_proj, up_proj and down_proj cut one range
    assert_eq!(gate, down);
    let head = shard::Decl {
        kind: shard::Kind::Vocab,
        unit: cs::UNIT as u64,
        rule: shard::Rule::Even,
        ..shard::Decl::default()
    };
    let vocab = span(head, s.vocab, rank, world, cs::Error::NotOnTiles)?;
    // o_proj, out_proj and down_proj rows
    let hidden_rows = span(tile_rows, s.hidden, rank, world, cs::Error::NotOnTiles)?;
    Ok(cs::Share {
        rank,
        world,
        q,
        kv,
        o,
        qkv: [segment(qkv[0]), segment(qkv[1]), segment(qkv[2])],
        z,
        heads: heads_rows,
        out,
        mlp: gate,
        vocab,
        hidden: hidden_rows,
    })
}

fn expect_same(s: cs::Shape, rank: usize, world: usize) {
    let want = cs::Share::of(s, rank, world);
    let got = declared_of(s, rank, world);
    match want {
        Ok(w) => assert_eq!(Ok(w), got),
        Err(e) => assert_eq!(Err(e), got),
    }
}

/// The 27B's widths (`cuda_geometry.zig`'s test of them).
fn qwen27() -> cs::Shape {
    cs::Shape {
        hidden: 5120,
        intermediate: 17408,
        vocab: 248320,
        q_heads: 24,
        kv_heads: 4,
        k_heads: 16,
        v_heads: 48,
    }
}

/// Mirrors `cuda_shard_decl_test.zig:83  test "the declared shares equal Share.of at every world to 16, its refusals and their order included"`.
#[test]
fn declared_shares_equal_share_of_at_every_world_to_16() {
    let mut shapes = [qwen27(); 9];
    shapes[1].hidden = 5120 + 64; // off the tiles: refused first, at every world
    shapes[2].kv_heads = 2; // fewer KV heads than ranks past world 2
    shapes[3].kv_heads = 3; // 3 does not split over 2 or 4 ranks
    shapes[4].intermediate = 17408 + 64; // the width is off the tiles
    shapes[5].k_heads = 12; // key heads that do not split by 8
    shapes[6].q_heads = 20; // two axes wrong at once: the query heads refuse first
    shapes[6].vocab = 248320 + 64;
    shapes[7].v_heads = 0; // nothing to cut: EmptyShare
    shapes[8].hidden = 41 * 128; // on the tiles, but 41 tiles do not split past world 1
    for s in shapes {
        for world in 1..17usize {
            for rank in 0..world {
                expect_same(s, rank, world);
            }
        }
        expect_same(s, 0, 0);
        expect_same(s, 2, 2);
        expect_same(s, 0, cs::MAX_WORLD + 1);
    }
}

/// Mirrors `cuda_shard_decl_test.zig:101  test "the declared 27B shares at worlds 1, 2, 4 and 8 are the ones Share.of pins"`.
#[test]
fn declared_27b_shares_at_worlds_1_2_4_and_8_match_share_of() {
    let s = qwen27();
    for world in [1usize, 2, 4, 8] {
        for rank in 0..world {
            let got = declared_of(s, rank, world);
            if world == 8 {
                // 1,940 vocabulary tiles do not split by 8
                assert_eq!(got.err(), Some(cs::Error::NotOnTiles));
            } else {
                assert_eq!(got, cs::Share::of(s, rank, world));
            }
        }
    }
}
