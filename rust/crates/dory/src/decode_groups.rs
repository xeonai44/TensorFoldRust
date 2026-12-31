//! Host planning of Dory's decode groups: which same-input NVFP4 projections
//! share one `qmmf_many` launch, their tile descriptors, and the fallback to
//! separate `matmulOut`/`decode` calls.
//!
//! Port of the host halves of `zig/src/cuda/qmmf_many.zig` (`tiles` `:14`,
//! `locate` `:20`, `eligible` `:32`, `matmulMany` planning `:58`-`:90`,
//! `Part`/`Parts` `:7`-`:8`), `zig/src/cuda/qlinear_many.zig` (`decodeMany`
//! selection `:8`-`:20`), and the Dory decode-group walk in
//! `zig/src/families/dory/cuda_model.zig:487`-`:500` (`projMany` `:452`-
//! `:456`). Kernel launches, loaded lanes and device buffers stay unported.

use tensorfold_cuda::nvfp4;
use tensorfold_cuda::qmmf::{self, Mode, Weight};

/// Members one grouped launch takes.
///
/// Upstream: `qmmf_many.zig:6` `[4]` descriptors (`Parts.p`).
pub const MAX_PARTS: usize = 4;

/// The grouped kernel instance names, per row tile (16, 32, 64) and plain /
/// cluster.
///
/// Upstream: `qmmf_many.zig:9  pub const symbols`.
pub const SYMBOLS: [&str; 6] = [
    "tf_qmmf_many16",
    "tf_qmmf_many16c",
    "tf_qmmf_many32",
    "tf_qmmf_many32c",
    "tf_qmmf_many64",
    "tf_qmmf_many64c",
];

/// One member's packed NVFP4 weight and output address.
///
/// Upstream: `qmmf_many.zig:5  pub const Many`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Many {
    pub w: Weight,
    pub out: u64,
}

/// One member's grouped-launch descriptor.
///
/// Upstream: `qmmf_many.zig:6  pub const Part`.
///
/// Labelled adaptation: a plain host record rather than an `extern` kernel
/// argument; `n`/`npad`/`tiles` keep upstream's `i32` argument widths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Part {
    pub codes: u64,
    pub scales: u64,
    pub out: u64,
    pub scale: f32,
    pub n: i32,
    pub npad: i32,
    pub tiles: i32,
}

impl Default for Part {
    fn default() -> Part {
        Part {
            codes: 0,
            scales: 0,
            out: 0,
            scale: 0.0,
            n: 0,
            npad: 0,
            tiles: 0,
        }
    }
}

/// Up to `MAX_PARTS` descriptors and how many are used.
///
/// Upstream: `qmmf_many.zig:7  pub const Parts`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parts {
    pub p: [Part; MAX_PARTS],
    pub count: i32,
}

impl Default for Parts {
    fn default() -> Parts {
        Parts {
            p: [Part::default(); MAX_PARTS],
            count: 0,
        }
    }
}

/// A running-prefix mapping: which member and member-local tile a block is.
///
/// Upstream: `qmmf_many.zig:20  pub fn locate` return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Located {
    pub part: usize,
    pub tile: usize,
}

/// Blocks one member's output columns take at `rows` decode rows: one row
/// tile times the 64-column tiles.
///
/// Upstream: `qmmf_many.zig:14  pub fn tiles`.
///
/// Labelled adaptation: `div_ceil` replaces `(rows + bm - 1) / bm`.
#[must_use]
pub fn tiles(rows: usize, n: usize) -> usize {
    let bm = qmmf::bucket(rows) as usize;
    rows.div_ceil(bm) * n.div_ceil(64)
}

/// The kernel's running-prefix map, with no ownership assigned beyond the
/// final member tile.
///
/// Upstream: `qmmf_many.zig:20  pub fn locate`.
#[must_use]
pub fn locate(counts: &[usize], block: usize) -> Option<Located> {
    let mut local = block;
    for (i, &count) in counts.iter().enumerate() {
        if local < count {
            return Some(Located {
                part: i,
                tile: local,
            });
        }
        local -= count;
    }
    None
}

/// The lane admission bit `eligible` reads. Upstream: `qmmf.Lane.clusters`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane {
    pub clusters: bool,
}

/// Whether `matmulMany` takes `parts` in one grouped launch rather than one
/// `matmulOut` each.
///
/// Upstream: `qmmf_many.zig:32  pub fn eligible` (alias
/// `qmmf.zig:60  manyEligible`).
#[must_use]
pub fn eligible(l: Lane, rows: usize, parts: &[Many]) -> bool {
    if rows == 0 || rows > 128 || parts.len() < 2 || parts.len() > MAX_PARTS {
        return false;
    }
    let first = parts[0].w;
    let sk = qmmf::slices(first);
    if first.mode != Mode::Fp4 || first.k == 0 || first.k % 64 != 0 {
        return false;
    }
    if sk == 0
        || sk > 8
        || !sk.is_power_of_two()
        || (first.k / 64) % sk != 0
        || (sk > 1 && !l.clusters)
    {
        return false;
    }
    for (i, part) in parts.iter().enumerate() {
        let w = part.w;
        if w.mode != first.mode
            || w.k != first.k
            || qmmf::slices(w) != sk
            || w.n == 0
            || w.npad < w.n
            || w.npad % 128 != 0
        {
            return false;
        }
        for before in &parts[..i] {
            let end = u128::from(part.out) + rows as u128 * u128::from(w.n) * 2;
            let before_end = u128::from(before.out) + rows as u128 * u128::from(before.w.n) * 2;
            if u128::from(part.out) < before_end && u128::from(before.out) < end {
                return false;
            }
        }
    }
    true
}

/// The host half of one compatible `matmulMany` launch.
///
/// Upstream: `qmmf_many.zig:58-90` inside `matmulMany`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ManyPlan {
    pub parts: Parts,
    pub total: usize,
    pub bm: usize,
    pub row_tiles: usize,
    pub sk: u32,
    pub cluster: bool,
    pub tile: usize,
    pub band: usize,
    pub grid: (u32, u32, u32),
    pub shared: u32,
}

/// The grouped launch plan for `parts`, or `None` when members keep their
/// separate `matmulOut` launches.
///
/// Upstream: `qmmf_many.zig:58-90` (eligible check, `planFor`, descriptors,
/// band and grid).
#[must_use]
pub fn plan_many(l: Lane, rows: usize, parts: &[Many]) -> Option<ManyPlan> {
    if !eligible(l, rows, parts) {
        return None;
    }
    let w = parts[0].w;
    let p = qmmf::plan_for(rows, w, l.clusters);
    let bm = p.bm as usize;
    let row_tiles = rows.div_ceil(bm);
    let mut descriptors = Parts::default();
    let mut total: usize = 0;
    for (i, part) in parts.iter().enumerate() {
        let count = tiles(rows, part.w.n as usize);
        descriptors.p[i] = Part {
            codes: part.w.codes,
            scales: part.w.scales,
            out: part.out,
            scale: part.w.scale,
            n: part.w.n as i32,
            npad: part.w.npad as i32,
            tiles: count as i32,
        };
        total += count;
    }
    descriptors.count = parts.len() as i32;
    let band = 1.max(row_tiles.min((12 << 20) / (bm * w.k as usize * 2)));
    let tile = if bm == 16 {
        0
    } else if bm == 32 {
        1
    } else {
        2
    };
    Some(ManyPlan {
        parts: descriptors,
        total,
        bm,
        row_tiles,
        sk: p.sk,
        cluster: p.cluster,
        tile,
        band,
        grid: (total as u32, 1, p.sk),
        shared: qmmf::shared_bytes(Mode::Fp4, p.bm),
    })
}

/// One projection member of a same-input decode call: an NVFP4 qmmf weight,
/// or another `qlinear.Weight` that falls back to its own `decode`.
///
/// Upstream: `qlinear.zig:16  Weight` union (the port's `qlinear::Weight`
/// carries no NVFP4 variant, so this host record names inputs directly).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecodeWeight {
    Nvfp4(Weight),
    Other { inputs: usize },
}

impl DecodeWeight {
    /// Input columns of the member (`Upstream: qlinear.zig:30  inputs`).
    #[must_use]
    pub fn inputs(&self) -> usize {
        match self {
            DecodeWeight::Nvfp4(w) => w.k as usize,
            DecodeWeight::Other { inputs } => *inputs,
        }
    }
}

/// The rows shared by a same-input decode call (`qlinear.zig:37  Rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeRows {
    pub x: u64,
    pub ldx: usize,
    pub part: u64,
}

/// Why `decodeMany` refused: members and outputs disagree in count.
///
/// Upstream: `qlinear_many.zig:10  error.ShapeMismatch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    ShapeMismatch,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ShapeMismatch")
    }
}

impl std::error::Error for DecodeError {}

/// What `decodeMany` runs: one grouped `matmulMany`, or `decode` per member.
///
/// Upstream: `qlinear_many.zig:8  pub fn decodeMany`.
#[derive(Clone, Debug, PartialEq)]
pub enum DecodeDecision {
    Grouped {
        parts: Vec<Many>,
        x: u64,
        ldx: usize,
        part: u64,
        plan: Box<ManyPlan>,
    },
    Separate {
        x: u64,
        ldx: usize,
        part: u64,
        widths: Vec<usize>,
    },
}

/// Decode rows of projections sharing `in`: one grouped launch if the lane
/// takes every member, else `decode` each at its own row width.
///
/// Upstream: `qlinear_many.zig:8  pub fn decodeMany`.
///
/// # Errors
/// [`DecodeError::ShapeMismatch`] when `weights` is empty or `outs` has a
/// different length.
pub fn decode_many(
    lane: Option<Lane>,
    weights: &[DecodeWeight],
    ins: DecodeRows,
    outs: &[u64],
    rows: usize,
) -> Result<DecodeDecision, DecodeError> {
    if weights.is_empty() || weights.len() != outs.len() {
        return Err(DecodeError::ShapeMismatch);
    }
    if let Some(lane) = lane {
        if (2..=MAX_PARTS).contains(&weights.len()) {
            let mut parts: Vec<Many> = Vec::with_capacity(weights.len());
            let mut all_nvfp4_fp4 = true;
            for (w, out) in weights.iter().zip(outs) {
                match w {
                    DecodeWeight::Nvfp4(q) if q.mode == Mode::Fp4 => {
                        parts.push(Many { w: *q, out: *out });
                    }
                    _ => {
                        all_nvfp4_fp4 = false;
                        break;
                    }
                }
            }
            if all_nvfp4_fp4 && let Some(plan) = plan_many(lane, rows, &parts) {
                let ldx = if ins.ldx == 0 {
                    weights[0].inputs()
                } else {
                    ins.ldx
                };
                return Ok(DecodeDecision::Grouped {
                    parts,
                    x: ins.x,
                    ldx,
                    part: ins.part,
                    plan: Box::new(plan),
                });
            }
        }
    }
    // Incompatible members keep their separate calls, each at its own row width.
    let widths = weights
        .iter()
        .map(|w| if ins.ldx == 0 { w.inputs() } else { ins.ldx })
        .collect();
    Ok(DecodeDecision::Separate {
        x: ins.x,
        ldx: ins.ldx,
        part: ins.part,
        widths,
    })
}

/// The NVFP4 weight view Dory builds for a projection shape.
///
/// Upstream: `zig/src/cuda/nvfp4.zig:59  pub fn weight` (labels 1, 2, 1).
#[must_use]
pub fn dory_nvfp4_weight(n: usize, k: usize) -> Weight {
    Weight::new(Mode::Fp4, 1, 2, n as u32, k as u32, nvfp4::padded(n) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;
    use crate::cuda_model::{ROUND_ROWS, WINDOW_ROWS};

    /// Mirrors `qmmf_many.zig:69`: every uneven member tile maps exactly once
    /// at every decode row tile.
    #[test]
    fn qmmf_many_every_uneven_member_tile_maps_exactly_once_at_every_decode_row_tile() {
        for rows in [1usize, 2, 8, 16, 17, 32, 64, 65, 128] {
            let ns = [1usize, 65, 127, 2047];
            let counts: Vec<usize> = ns.iter().map(|&n| tiles(rows, n)).collect();
            for parts in 1..5 {
                let mut seen = [[false; 64]; 4];
                let total: usize = counts[..parts].iter().sum();
                for block in 0..total {
                    let mapped = locate(&counts[..parts], block).expect("block maps");
                    assert!(
                        mapped.part < parts && mapped.tile < counts[mapped.part],
                        "rows {rows} parts {parts} block {block}: {mapped:?}"
                    );
                    assert!(
                        !seen[mapped.part][mapped.tile],
                        "duplicate rows {rows} parts {parts} block {block}"
                    );
                    seen[mapped.part][mapped.tile] = true;
                }
                for (part, &count) in counts[..parts].iter().enumerate() {
                    assert!(
                        seen[part][..count].iter().all(|&v| v),
                        "unvisited rows {rows} parts {parts} part {part}"
                    );
                }
                assert_eq!(None, locate(&counts[..parts], total));
            }
        }
    }

    /// Mirrors `qmmf_many.zig:87`: incompatible modes, K slices and output
    /// aliases retain separate-launch eligibility.
    #[test]
    fn qmmf_many_incompatible_modes_k_slices_and_output_aliases_retain_separate_launch_eligibility()
    {
        let mut lane = Lane { clusters: true };
        let w = Weight {
            mode: Mode::Fp4,
            codes: 1,
            scales: 2,
            n: 129,
            k: 4096,
            npad: 256,
            sk: 4,
            ..Weight::new(Mode::Fp4, 1, 2, 129, 4096, 256)
        };
        let mut parts = [Many { w, out: 0x10000 }, Many { w, out: 0x20000 }];
        assert!(eligible(lane, 16, &parts));
        parts[1].w.mode = Mode::Bf16;
        assert!(!eligible(lane, 16, &parts));
        parts[1].w = w;
        parts[1].w.k = 2048;
        assert!(!eligible(lane, 16, &parts));
        parts[1].w = w;
        parts[1].w.sk = 2;
        assert!(!eligible(lane, 16, &parts));
        parts[1].w = w;
        parts[1].out = parts[0].out + 2;
        assert!(!eligible(lane, 16, &parts));
        parts[1].out = 0x20000;
        lane.clusters = false;
        assert!(!eligible(lane, 16, &parts));
        lane.clusters = true;
        assert!(!eligible(lane, 129, &parts));
    }

    /// Mirrors `qmmf_many.zig:108`: compatible members launch once and
    /// incompatible members call `matmulOut` separately.
    ///
    /// Labelled adaptation: without device launches, the single grouped
    /// launch is pinned through its host plan (one descriptor count of two,
    /// grid x = five member tiles); the incompatible K then has no plan and
    /// falls back to separate launches.
    #[test]
    fn qmmf_many_compatible_members_launch_once_and_incompatible_members_call_matmulout_separately()
    {
        let lane = Lane { clusters: false };
        let w = Weight {
            mode: Mode::Fp4,
            codes: 1,
            scales: 2,
            n: 129,
            k: 512,
            npad: 256,
            sk: 1,
            ..Weight::new(Mode::Fp4, 1, 2, 129, 512, 256)
        };
        let mut parts = [Many { w, out: 0x10000 }, Many { w, out: 0x20000 }];
        parts[1].w.n = 65;
        let plan = plan_many(lane, 8, &parts).expect("grouped plan");
        assert_eq!(5, plan.total); // one grouped launch over five member tiles
        assert_eq!(2, plan.parts.count);
        assert_eq!(5, plan.grid.0);
        assert_eq!(3, plan.parts.p[0].tiles);
        assert_eq!(2, plan.parts.p[1].tiles);
        assert_eq!(16, plan.bm);
        assert_eq!(1, plan.sk);
        assert!(!plan.cluster);
        assert_eq!(0, plan.tile);
        assert_eq!(1, plan.band);
        assert_eq!(qmmf::shared_bytes(Mode::Fp4, 16), plan.shared);
        parts[1].w.k = 1024;
        assert_eq!(None, plan_many(lane, 8, &parts));
    }

    /// Mirrors `qlinear_many.zig:35`: members the lane cannot group decode as
    /// separate calls do, each at its own row width.
    #[test]
    fn qlinear_many_members_the_lane_cannot_group_decode_as_separate_calls_do_each_at_its_own_row_width()
     {
        let lane = Lane { clusters: false };
        let narrow = dory_nvfp4_weight(129, 512);
        let mut wide = narrow;
        wide.k = 1024;
        let weights = [DecodeWeight::Nvfp4(narrow), DecodeWeight::Nvfp4(wide)];
        let decision = decode_many(
            Some(lane),
            &weights,
            DecodeRows {
                x: 0x1000,
                ldx: 0,
                part: 0,
            },
            &[0x10000, 0x20000],
            2,
        )
        .expect("decision");
        match decision {
            DecodeDecision::Separate {
                x,
                ldx,
                part,
                widths,
            } => {
                assert_eq!(0x1000, x);
                assert_eq!(0, ldx);
                assert_eq!(0, part);
                assert_eq!(vec![512, 1024], widths);
            }
            other => panic!("expected separate decode calls, got {other:?}"),
        }
    }

    /// Mirrors `families/dory/cuda_model.zig:487`: Dory's decode groups share
    /// K slices at the pinned shapes: q, k, v and g 4, gate and up 2.
    #[test]
    fn dorys_decode_groups_share_k_slices_at_the_pinned_shapes_q_k_v_and_g_4_gate_and_up_2() {
        let text = config::pinned_text();
        let mut why = config::Why::default();
        let c = config::parse(&text, &mut why).expect("pinned config");
        let d = c.hidden;
        let lane = Lane { clusters: true }; // sm_90 on: K slices meet in a cluster
        let groups: [(u32, &[usize]); 2] = [
            (4, &[c.q_dim(), c.kv_dim(), c.kv_dim(), c.q_dim()]),
            (2, &[c.intermediate, c.intermediate]),
        ];
        for (sk, ns) in groups {
            let mut parts: Vec<Many> = Vec::with_capacity(ns.len());
            for (i, &n) in ns.iter().enumerate() {
                let w = dory_nvfp4_weight(n, d);
                assert_eq!(sk, qmmf::slices(w), "n {n}");
                parts.push(Many {
                    w,
                    out: ((i + 1) as u64) << 32,
                });
            }
            for rows in [1usize, 2, 16, WINDOW_ROWS, ROUND_ROWS] {
                assert!(
                    eligible(lane, rows, &parts),
                    "sk {sk} rows {rows} ns {ns:?}"
                );
            }
        }
    }

    /// Port-added: `decodeMany` keeps its count guard, groups compatible
    /// NVFP4 members with the first member's inputs as the default stride,
    /// and falls back for other counts, formats, modes and explicit strides.
    #[test]
    fn port_added_decode_many_count_guard_grouping_and_stride_rules() {
        let lane = Some(Lane { clusters: true });
        let w = dory_nvfp4_weight(1024, 2560); // sk 4
        let weights = [DecodeWeight::Nvfp4(w), DecodeWeight::Nvfp4(w)];
        let outs = [0x10000u64, 0x20000];
        assert_eq!(
            Err(DecodeError::ShapeMismatch),
            decode_many(
                lane,
                &[],
                DecodeRows {
                    x: 1,
                    ldx: 0,
                    part: 0
                },
                &[],
                2
            )
        );
        assert_eq!(
            Err(DecodeError::ShapeMismatch),
            decode_many(
                lane,
                &weights,
                DecodeRows {
                    x: 1,
                    ldx: 0,
                    part: 0
                },
                &[0x10000],
                2
            )
        );
        // two matching NVFP4 members group with ldx defaulted to the first member's inputs
        let grouped = decode_many(
            lane,
            &weights,
            DecodeRows {
                x: 0x1000,
                ldx: 0,
                part: 0x2000,
            },
            &outs,
            8,
        )
        .expect("grouped decision");
        match grouped {
            DecodeDecision::Grouped {
                parts,
                x,
                ldx,
                part,
                plan,
            } => {
                assert_eq!(2, parts.len());
                assert_eq!(0x1000, x);
                assert_eq!(2560, ldx);
                assert_eq!(0x2000, part);
                assert_eq!(2, plan.parts.count);
                assert_eq!(16, plan.bm);
            }
            other => panic!("expected grouped decode, got {other:?}"),
        }
        // an explicit stride is kept for both grouped and separate paths
        match decode_many(
            lane,
            &weights,
            DecodeRows {
                x: 0x1000,
                ldx: 1280,
                part: 0,
            },
            &outs,
            8,
        )
        .expect("grouped explicit ldx")
        {
            DecodeDecision::Grouped { ldx, .. } => assert_eq!(1280, ldx),
            other => panic!("expected grouped decode, got {other:?}"),
        }
        match decode_many(
            lane,
            &weights,
            DecodeRows {
                x: 0x1000,
                ldx: 1280,
                part: 0,
            },
            &[0x10000, 0x10000],
            8,
        )
        .expect("separate explicit ldx")
        {
            DecodeDecision::Separate { widths, .. } => assert_eq!(vec![1280, 1280], widths),
            other => panic!("expected separate decode, got {other:?}"),
        }
        // no lane, too many members, a non-NVFP4 member or a non-FP4 mode all fall back
        match decode_many(
            None,
            &weights,
            DecodeRows {
                x: 1,
                ldx: 0,
                part: 0,
            },
            &outs,
            2,
        )
        .expect("no lane")
        {
            DecodeDecision::Separate { widths, .. } => assert_eq!(vec![2560, 2560], widths),
            other => panic!("expected separate decode, got {other:?}"),
        }
        let five = vec![DecodeWeight::Nvfp4(w); 5];
        let five_outs = [1u64, 2, 3, 4, 5];
        assert!(matches!(
            decode_many(
                lane,
                &five,
                DecodeRows {
                    x: 1,
                    ldx: 0,
                    part: 0
                },
                &five_outs,
                2
            ),
            Ok(DecodeDecision::Separate { .. })
        ));
        let mixed = [DecodeWeight::Nvfp4(w), DecodeWeight::Other { inputs: 2560 }];
        assert!(matches!(
            decode_many(
                lane,
                &mixed,
                DecodeRows {
                    x: 1,
                    ldx: 0,
                    part: 0
                },
                &outs,
                2
            ),
            Ok(DecodeDecision::Separate { .. })
        ));
        let mut bf16 = w;
        bf16.mode = Mode::Bf16;
        let non_fp4 = [DecodeWeight::Nvfp4(bf16), DecodeWeight::Nvfp4(bf16)];
        assert!(matches!(
            decode_many(
                lane,
                &non_fp4,
                DecodeRows {
                    x: 1,
                    ldx: 0,
                    part: 0
                },
                &outs,
                2
            ),
            Ok(DecodeDecision::Separate { .. })
        ));
    }
}
