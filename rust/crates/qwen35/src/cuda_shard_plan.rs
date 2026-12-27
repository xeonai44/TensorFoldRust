//! Which output columns of each dense Qwen3.5 EXL3 weight a rank cuts, and
//! the K splits its launches keep.
//!
//! Port of `zig/src/families/qwen3_5/cuda_shard_plan.zig` (158 lines) and its
//! three host tests. The pure shape/plan arithmetic runs on the host over
//! `cuda_shard` and `tensorfold_cuda::exl3`; no storage is touched.

use crate::cuda_shard as cs;
use tensorfold_cuda::exl3;

/// The EXL3 weights of the dense hybrids and the head: each cut along its n
/// (outputs), every rank reading the whole k
/// (`cuda_shard_plan.zig:10  pub const Part`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    QProj,
    KProj,
    VProj,
    OProj,
    InProjQkv,
    InProjZ,
    OutProj,
    GateProj,
    UpProj,
    DownProj,
    LmHead,
}

/// Every part in upstream enum order (`std.enums.values(Part)`; port
/// addition for iteration).
pub const ALL_PARTS: [Part; 11] = [
    Part::QProj,
    Part::KProj,
    Part::VProj,
    Part::OProj,
    Part::InProjQkv,
    Part::InProjZ,
    Part::OutProj,
    Part::GateProj,
    Part::UpProj,
    Part::DownProj,
    Part::LmHead,
];

/// A whole weight's shape: n outputs of k inputs
/// (`cuda_shard_plan.zig:13  pub const Dims`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dims {
    pub n: usize,
    pub k: usize,
}

/// `part`'s whole shape at the widths of `s`
/// (`cuda_shard_plan.zig:16  pub fn dims`).
#[must_use]
pub fn dims(s: cs::Shape, part: Part) -> Dims {
    match part {
        Part::QProj => Dims {
            n: s.q_heads * 2 * cs::HEAD_DIM,
            k: s.hidden,
        },
        Part::KProj | Part::VProj => Dims {
            n: s.kv_heads * cs::HEAD_DIM,
            k: s.hidden,
        },
        Part::OProj => Dims {
            n: s.hidden,
            k: s.q_heads * cs::HEAD_DIM,
        },
        Part::InProjQkv => Dims {
            n: (2 * s.k_heads + s.v_heads) * cs::DK,
            k: s.hidden,
        },
        Part::InProjZ => Dims {
            n: s.v_heads * cs::DK,
            k: s.hidden,
        },
        Part::OutProj => Dims {
            n: s.hidden,
            k: s.v_heads * cs::DK,
        },
        Part::GateProj | Part::UpProj => Dims {
            n: s.intermediate,
            k: s.hidden,
        },
        Part::DownProj => Dims {
            n: s.hidden,
            k: s.intermediate,
        },
        Part::LmHead => Dims {
            n: s.vocab,
            k: s.hidden,
        },
    }
}

/// A weight of `d`'s shape with no storage behind it: all that `plan_of` and
/// the column views read (`cuda_shard_plan.zig:31  fn unplaced`).
fn unplaced(d: Dims) -> exl3::Weight {
    exl3::Weight {
        trellis: 0,
        suh: 0,
        svh: 0,
        bias: 0,
        k: u32_of(d.k),
        n: u32_of(d.n),
        halves: 8,
        codebook: exl3::Codebook::Mul1,
        stride_k: 0,
        stride_nb: 0,
        sk: 0,
        wk: 0,
    }
}

/// One weight as a rank cuts it: its spans of the whole n, and the whole
/// weight's (sk, wk) for every launch of them
/// (`cuda_shard_plan.zig:36  pub const Cut`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    pub whole: Dims,
    pub spans: [cs::Span; 3],
    /// The spans in use: `in_proj_qkv`'s three segments, else one.
    pub len: usize,
    pub sk: u32,
    pub wk: u32,
}

impl Cut {
    #[must_use]
    pub fn items(&self) -> &[cs::Span] {
        &self.spans[..self.len]
    }
}

/// `part` as the rank of `share` cuts it; the plan is the whole weight's, the
/// one TP=1 launches (`cuda_shard_plan.zig:49  pub fn cutOf`).
#[must_use]
pub fn cut_of(part: Part, s: cs::Shape, share: cs::Share) -> Cut {
    let d = dims(s, part);
    let p = exl3::plan_of(unplaced(d));
    let mut spans = [cs::Span { lo: 0, hi: 0 }; 3];
    let mut len = 1usize;
    match part {
        Part::QProj => spans[0] = share.q,
        Part::KProj | Part::VProj => spans[0] = share.kv,
        Part::OProj | Part::OutProj | Part::DownProj => spans[0] = share.hidden,
        Part::InProjQkv => {
            spans = share.qkv;
            len = 3;
        }
        Part::InProjZ => spans[0] = share.z,
        Part::GateProj | Part::UpProj => spans[0] = share.mlp,
        Part::LmHead => spans[0] = share.vocab,
    }
    Cut {
        whole: d,
        spans,
        len,
        sk: p.sk,
        wk: p.wk,
    }
}

/// A rank's view of `whole` (the whole weight on the device) over `span` of
/// its n, launching the whole's plan (`cuda_shard_plan.zig:70  pub fn view`).
///
/// # Errors
/// The EXL3 shape refusal from `pinned_columns`.
pub fn view(whole: exl3::Weight, span: cs::Span) -> Result<exl3::Weight, exl3::Error> {
    whole.pinned_columns(u32_of(span.lo), u32_of(span.len()))
}

fn u32_of(v: usize) -> u32 {
    u32::try_from(v).expect("EXL3 dimension or span exceeds u32")
}

/// What `columns` would launch for `span`: the plan of the span's own shape,
/// as a weight cut without the pin plans (`cuda_shard_plan.zig:77  fn ownPlan`).
///
/// # Errors
/// The EXL3 shape refusal from `columns`.
#[cfg(test)]
fn own_plan(d: Dims, span: cs::Span) -> Result<exl3::Plan, exl3::Error> {
    let v = unplaced(d).columns(u32_of(span.lo), u32_of(span.len()))?;
    Ok(exl3::plan_of(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn sp(lo: usize, hi: usize) -> cs::Span {
        cs::Span { lo, hi }
    }

    struct Want {
        part: Part,
        n: usize,
        k: usize,
        sk: u32,
        wk: u32,
        r0: &'static [cs::Span],
        r1: &'static [cs::Span],
    }

    /// The 27B at TP=2, the plan of each whole weight as `exl3.plan` gives it
    /// (K splits, warps) (`cuda_shard_plan.zig:90  const tp2`).
    const TP2: [Want; 11] = [
        Want { part: Part::QProj, n: 12288, k: 5120, sk: 1, wk: 8, r0: &[sp(0, 6144)], r1: &[sp(6144, 12288)] },
        Want { part: Part::KProj, n: 1024, k: 5120, sk: 8, wk: 4, r0: &[sp(0, 512)], r1: &[sp(512, 1024)] },
        Want { part: Part::VProj, n: 1024, k: 5120, sk: 8, wk: 4, r0: &[sp(0, 512)], r1: &[sp(512, 1024)] },
        Want { part: Part::OProj, n: 5120, k: 6144, sk: 8, wk: 4, r0: &[sp(0, 2560)], r1: &[sp(2560, 5120)] },
        Want { part: Part::InProjQkv, n: 10240, k: 5120, sk: 1, wk: 8, r0: &[sp(0, 1024), sp(2048, 3072), sp(4096, 7168)], r1: &[sp(1024, 2048), sp(3072, 4096), sp(7168, 10240)] },
        Want { part: Part::InProjZ, n: 6144, k: 5120, sk: 4, wk: 4, r0: &[sp(0, 3072)], r1: &[sp(3072, 6144)] },
        Want { part: Part::OutProj, n: 5120, k: 6144, sk: 8, wk: 4, r0: &[sp(0, 2560)], r1: &[sp(2560, 5120)] },
        Want { part: Part::GateProj, n: 17408, k: 5120, sk: 1, wk: 8, r0: &[sp(0, 8704)], r1: &[sp(8704, 17408)] },
        Want { part: Part::UpProj, n: 17408, k: 5120, sk: 1, wk: 8, r0: &[sp(0, 8704)], r1: &[sp(8704, 17408)] },
        Want { part: Part::DownProj, n: 5120, k: 17408, sk: 8, wk: 4, r0: &[sp(0, 2560)], r1: &[sp(2560, 5120)] },
        Want { part: Part::LmHead, n: 248320, k: 5120, sk: 1, wk: 8, r0: &[sp(0, 124160)], r1: &[sp(124160, 248320)] },
    ];

    /// Mirrors `cuda_shard_plan.zig:104` test "TP=2 on the 27B: each weight's
    /// spans of n, and the whole weight's (sk, wk) for both halves".
    #[test]
    fn tp2_27b_spans_and_whole_plan() {
        for w in &TP2 {
            for (rank, want) in [w.r0, w.r1].into_iter().enumerate() {
                let c = cut_of(w.part, cs::QWEN27, cs::Share::of(cs::QWEN27, rank, 2).unwrap());
                assert_eq!(Dims { n: w.n, k: w.k }, c.whole);
                assert_eq!(exl3::Plan { sk: w.sk, wk: w.wk }, exl3::Plan { sk: c.sk, wk: c.wk });
                assert_eq!(want, c.items());
            }
        }
    }

    /// Mirrors `cuda_shard_plan.zig:113` test "at worlds 1, 2 and 4 the spans
    /// tile each weight's n in 128-tiles and every cut keeps the whole
    /// weight's plan".
    #[test]
    fn worlds_tile_n_and_keep_whole_plan() {
        let keys = cs::QWEN27.k_heads * cs::DK; // in_proj_qkv's q and k segments are this wide, v the rest
        for world in [1usize, 2, 4] {
            for part in ALL_PARTS {
                let d = dims(cs::QWEN27, part);
                let whole = exl3::plan_of(unplaced(d));
                let segments: usize = if part == Part::InProjQkv { 3 } else { 1 };
                let starts = [0usize, keys, 2 * keys];
                let ends = [
                    if segments == 3 { keys } else { d.n },
                    2 * keys,
                    d.n,
                ];
                let mut next = [0usize; 3];
                for rank in 0..world {
                    let c = cut_of(part, cs::QWEN27, cs::Share::of(cs::QWEN27, rank, world).unwrap());
                    assert_eq!(exl3::Plan { sk: whole.sk, wk: whole.wk }, exl3::Plan { sk: c.sk, wk: c.wk });
                    for (j, span) in c.items().iter().enumerate() {
                        if rank == 0 {
                            next[j] = starts[j];
                        }
                        assert_eq!(next[j], span.lo);
                        assert!(span.lo % cs::UNIT == 0 && span.len() % cs::UNIT == 0 && !span.is_empty());
                        next[j] = span.hi;
                    }
                }
                for j in 0..segments {
                    assert_eq!(ends[j], next[j]);
                }
            }
        }
    }

    const OWN_AT_2: [Part; 4] = [Part::QProj, Part::InProjQkv, Part::InProjZ, Part::DownProj];
    const OWN_AT_4: [Part; 6] = [
        Part::QProj,
        Part::InProjQkv,
        Part::InProjZ,
        Part::GateProj,
        Part::UpProj,
        Part::DownProj,
    ];

    /// Mirrors `cuda_shard_plan.zig:140` test "a half cut without the pin
    /// plans its own (sk, wk) for q_proj, in_proj_qkv, in_proj_z and
    /// down_proj; the view keeps the whole's".
    #[test]
    fn unpinned_half_cut_plans_own_while_view_keeps_whole() {
        for world in [2usize, 4] {
            for part in ALL_PARTS {
                let own_set: &[Part] = if world == 2 { &OWN_AT_2 } else { &OWN_AT_4 };
                let listed = own_set.contains(&part);
                for rank in 0..world {
                    let c = cut_of(part, cs::QWEN27, cs::Share::of(cs::QWEN27, rank, world).unwrap());
                    for span in c.items() {
                        let pinned = exl3::plan_of(view(unplaced(c.whole), *span).unwrap());
                        assert_eq!(exl3::Plan { sk: c.sk, wk: c.wk }, exl3::Plan { sk: pinned.sk, wk: pinned.wk });
                        let own = own_plan(c.whole, *span).unwrap();
                        assert_eq!(listed, own.sk != c.sk || own.wk != c.wk);
                    }
                }
            }
        }
        // q_proj's half plans 4 splits of 4 warps (the whole 1 of 8), in_proj_z's 8 of 4, down_proj's 16 of 4
        assert_eq!(exl3::Plan { sk: 4, wk: 4 }, own_plan(dims(cs::QWEN27, Part::QProj), sp(0, 6144)).unwrap());
        assert_eq!(exl3::Plan { sk: 8, wk: 4 }, own_plan(dims(cs::QWEN27, Part::InProjZ), sp(0, 3072)).unwrap());
        assert_eq!(exl3::Plan { sk: 16, wk: 4 }, own_plan(dims(cs::QWEN27, Part::DownProj), sp(0, 2560)).unwrap());
    }
}
