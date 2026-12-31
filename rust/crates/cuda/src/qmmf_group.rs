//! Same-input lane projections in one qmmf launch, each keeping its own
//! tile, K slices and cluster sum (qmmf.cu).
//!
//! Port of the host planning half of `zig/src/cuda/qmmf_group.zig` (165
//! lines): `most` `:9`, `max_rows` `:11`, `Seg`/`Segs` `:14`/`:15`, `Kind`
//! `:21`, `Shape` `:41` and `plan` `:44`-`:83`. Module loading and the
//! grouped launch stay unported device gaps.

use crate::qmmf::{self, Mode, Weight};

/// Projections a launch takes, and the decode rows (one 16-row tile) it
/// serves.
///
/// Upstream: `qmmf_group.zig:9  pub const most`, `:11  pub const max_rows`.
pub const MOST: usize = 4;
/// Upstream: `qmmf_group.zig:11  pub const max_rows`.
pub const MAX_ROWS: usize = 16;

/// The mode and column tile (64, or the 32-column half tile).
///
/// Upstream: `qmmf_group.zig:21  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fp4,
    Fp8,
    Bf16,
    Bf16Half,
}

/// The instances, in `Kind` order and then plain/cluster.
///
/// Upstream: `qmmf_group.zig:24  const symbols`.
pub const SYMBOLS: [[&str; 2]; 4] = [
    ["tf_qmmf_group_fp4", "tf_qmmf_group_fp4_c"],
    ["tf_qmmf_group_fp8", "tf_qmmf_group_fp8_c"],
    ["tf_qmmf_group_bf16", "tf_qmmf_group_bf16_c"],
    ["tf_qmmf_group_bf16_half", "tf_qmmf_group_bf16_half_c"],
];

/// `Kind` in upstream symbol order (`qmmf_group.zig:22  const kinds`).
pub const KINDS: [Kind; 4] = [Kind::Fp4, Kind::Fp8, Kind::Bf16, Kind::Bf16Half];

/// Dynamic shared bytes of a grouped launch kind.
///
/// Upstream: `qmmf_group.zig:33  fn shared`.
#[must_use]
pub fn shared(kind: Kind) -> u32 {
    match kind {
        Kind::Fp4 => qmmf::shared_bytes(Mode::Fp4, 16),
        Kind::Fp8 => qmmf::shared_bytes(Mode::Fp8, 16),
        Kind::Bf16 => qmmf::shared_bytes(Mode::Bf16, 16),
        Kind::Bf16Half => qmmf::half_shared(Mode::Bf16),
    }
}

/// One projection's weights, output, scale, shape, K slices and first block.
///
/// Upstream: `qmmf_group.zig:14  pub const Seg`.
///
/// Labelled adaptation: the host descriptor is a plain Rust record, not an
/// `extern` kernel argument.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seg {
    pub w: u64,
    pub bs: u64,
    pub out: u64,
    pub scale: f32,
    pub n: i32,
    pub sk: i32,
    pub npad: i32,
    pub first: i32,
    pub tiles: i32,
}

impl Default for Seg {
    fn default() -> Seg {
        // Upstream's `Seg{}` field defaults: sk starts at 1.
        Seg {
            w: 0,
            bs: 0,
            out: 0,
            scale: 0.0,
            n: 0,
            sk: 1,
            npad: 0,
            first: 0,
            tiles: 0,
        }
    }
}

/// Up to `MOST` segments and how many are used.
///
/// Upstream: `qmmf_group.zig:15  pub const Segs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segs {
    pub s: [Seg; MOST],
    pub count: i32,
}

impl Default for Segs {
    fn default() -> Segs {
        Segs {
            s: [Seg::default(); MOST],
            count: 0,
        }
    }
}

/// One grouped launch: its instance, cluster width (the widest K split),
/// blocks and projections.
///
/// Upstream: `qmmf_group.zig:41  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub kind: Kind,
    pub cluster: u32,
    pub blocks: u32,
    pub segs: Segs,
}

/// The lane fields `qmmf_group.plan` reads.
///
/// Upstream: `qmmf.Lane` (`clusters` `:202`, `fuse_split_n` `:191`,
/// `half_below` `:192`, prompt loaded/SMs for `usesPrompt` `:338`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane {
    pub clusters: bool,
    pub fuse_split_n: usize,
    pub half_below: usize,
    pub prompt_present: bool,
    pub prompt_sms: usize,
}

impl Default for Lane {
    fn default() -> Lane {
        Lane {
            clusters: false,
            fuse_split_n: 0,
            half_below: qmmf::HALF_BELOW_DEFAULT,
            prompt_present: false,
            prompt_sms: 0,
        }
    }
}

/// The grouped launch of `ws` into `outs` over `m` rows, or `None` where any
/// projection's own launch differs in form.
///
/// Upstream: `qmmf_group.zig:44  pub fn plan`.
#[must_use]
pub fn plan(l: Lane, ws: &[Weight], outs: &[u64], m: usize) -> Option<Shape> {
    if ws.len() < 2 || ws.len() > MOST || ws.len() != outs.len() || m == 0 || m > MAX_ROWS {
        return None;
    }
    if !l.clusters || l.fuse_split_n != 0 {
        return None; // pre-sm_90 slices meet in reduce_kernel; fused calls differ
    }
    let mode = ws[0].mode;
    if mode != Mode::Fp4 && mode != Mode::Fp8 && mode != Mode::Bf16 {
        return None;
    }
    let mut half: Option<bool> = None;
    let mut widest: u32 = 1;
    for (i, w) in ws.iter().enumerate() {
        if w.mode != mode || w.k != ws[0].k || w.k % qmmf::GROUP as u32 != 0 || w.n == 0 {
            return None;
        }
        if outs[i + 1..].contains(&outs[i]) {
            return None;
        }
        // matmulOut's own choice: half tiles for small BF16 grids
        let p = qmmf::plan_for(m, *w, l.clusters);
        if p.bm != 16
            || p.fused
            || p.reduce
            || p.cluster != (p.sk > 1)
            || qmmf::uses_prompt(m, *w, l.clusters, l.prompt_present, l.prompt_sms)
        {
            return None;
        }
        let h = qmmf::half_mode_index(w.mode).is_some()
            && u64::from(w.n).div_ceil(64) * u64::from(p.sk) < l.half_below as u64;
        if let Some(prev) = half {
            if prev != h {
                return None;
            }
        }
        half = Some(h);
        widest = widest.max(p.sk);
    }
    let cols: u32 = if half == Some(true) { 32 } else { 64 };
    let mut segs = Segs {
        count: ws.len() as i32,
        ..Segs::default()
    };
    let mut first: u32 = 0;
    for (i, (w, o)) in ws.iter().zip(outs).enumerate() {
        let sk = qmmf::slices(*w);
        let tiles = w.n.div_ceil(cols);
        segs.s[i] = Seg {
            w: w.codes,
            bs: w.scales,
            out: *o,
            scale: w.scale,
            n: w.n as i32,
            sk: sk as i32,
            npad: w.npad as i32,
            first: first as i32,
            tiles: tiles as i32,
        };
        // a cluster never spans two projections
        first += (tiles * sk).div_ceil(widest) * widest;
    }
    let kind = match mode {
        Mode::Fp4 => Kind::Fp4,
        Mode::Fp8 => Kind::Fp8,
        _ => {
            if half == Some(true) {
                Kind::Bf16Half
            } else {
                Kind::Bf16
            }
        }
    };
    Some(Shape {
        kind,
        cluster: widest,
        blocks: first,
        segs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_lane(clusters: bool) -> Lane {
        Lane {
            clusters,
            ..Lane::default()
        }
    }

    fn weight(mode: Mode, n: u32, k: u32) -> Weight {
        Weight::new(mode, 0x1000 * u64::from(n), 0, n, k, n.div_ceil(128) * 128)
    }

    /// Mirrors `qmmf_group.zig:100`: the served Qwen3.8-27B groups keep each
    /// projection's slices, tiles and blocks.
    #[test]
    fn grouped_projections_the_served_qwen38_27b_groups_keep_each_projections_slices_tiles_and_blocks()
     {
        let l = test_lane(true);
        let outs = [0x10u64, 0x20, 0x30, 0x40];
        for m in 1..=MAX_ROWS {
            // MLP gate + up, NVFP4: one slice each, 272 + 272 blocks, no cluster
            let mlp = plan(
                l,
                &[
                    weight(Mode::Fp4, 17408, 5120),
                    weight(Mode::Fp4, 17408, 5120),
                ],
                &outs[..2],
                m,
            )
            .expect("mlp plan");
            assert!(
                mlp.kind == Kind::Fp4 && mlp.cluster == 1 && mlp.blocks == 544,
                "mlp {m}: {mlp:?}"
            );
            assert_eq!(272, mlp.segs.s[1].first);
            // GDN qkv + z, FP8: two slices each, 320 + 192 blocks in clusters of 2
            let gdn = plan(
                l,
                &[
                    weight(Mode::Fp8, 10240, 5120),
                    weight(Mode::Fp8, 6144, 5120),
                ],
                &outs[..2],
                m,
            )
            .expect("gdn plan");
            assert!(
                gdn.kind == Kind::Fp8
                    && gdn.cluster == 2
                    && gdn.blocks == 512
                    && gdn.segs.s[1].sk == 2,
                "gdn {m}: {gdn:?}"
            );
            // GDN a + b, BF16 heads: half tiles as their own launches, 8 slices, 16 + 16 blocks
            let ab = plan(
                l,
                &[weight(Mode::Bf16, 48, 5120), weight(Mode::Bf16, 48, 5120)],
                &outs[..2],
                m,
            )
            .expect("ab plan");
            assert!(
                ab.kind == Kind::Bf16Half
                    && ab.cluster == 8
                    && ab.blocks == 32
                    && ab.segs.s[0].tiles == 2,
                "ab {m}: {ab:?}"
            );
            // attention q + k + v, FP8: q one slice (192 blocks), k and v 8 slices (128 each);
            // clusters of 8 by projection
            let qkv = plan(
                l,
                &[
                    weight(Mode::Fp8, 12288, 5120),
                    weight(Mode::Fp8, 1024, 5120),
                    weight(Mode::Fp8, 1024, 5120),
                ],
                &outs[..3],
                m,
            )
            .expect("qkv plan");
            assert!(
                qkv.cluster == 8 && qkv.blocks == 448 && qkv.segs.count == 3,
                "qkv {m}: {qkv:?}"
            );
            assert_eq!(1, qkv.segs.s[0].sk);
            assert_eq!(8, qkv.segs.s[2].sk);
            assert_eq!(320, qkv.segs.s[2].first);
        }
        // 193 one-slice tiles round up to 200 blocks so the 8-slice projection's clusters start on a cluster
        let pad = plan(
            l,
            &[weight(Mode::Fp4, 12352, 4096), weight(Mode::Fp4, 200, 4096)],
            &outs[..2],
            3,
        )
        .expect("pad plan");
        assert!(
            pad.cluster == 8
                && pad.segs.s[0].tiles == 193
                && pad.segs.s[1].first == 200
                && pad.blocks == 232,
            "{pad:?}"
        );
    }

    /// Mirrors `qmmf_group.zig:132`: grouped projections refuse what their
    /// own launches would run another way.
    #[test]
    fn grouped_projections_refuse_what_their_own_launches_would_run_another_way() {
        let l = test_lane(true);
        let outs = [0x10u64, 0x20, 0x30, 0x40, 0x50];
        let gate = weight(Mode::Fp4, 17408, 5120);
        assert_eq!(None, plan(l, &[gate, gate], &outs[..2], 17)); // a 32-row tile
        assert_eq!(None, plan(l, &[gate, gate], &outs[..2], 0));
        assert_eq!(None, plan(l, &[gate], &outs[..1], 1));
        assert_eq!(
            None,
            plan(l, &[gate, gate, gate, gate, gate], &outs[..5], 1)
        );
        assert_eq!(None, plan(l, &[gate, gate], &[0x10, 0x10], 1)); // one output twice
        assert_eq!(
            None,
            plan(l, &[gate, weight(Mode::Fp8, 17408, 5120)], &outs[..2], 1)
        ); // two modes
        assert_eq!(
            None,
            plan(l, &[gate, weight(Mode::Fp4, 17408, 4096)], &outs[..2], 1)
        ); // two inputs' widths
        assert_eq!(
            None,
            plan(
                l,
                &[
                    weight(Mode::Fp8g, 1024, 5120),
                    weight(Mode::Fp8g, 1024, 5120)
                ],
                &outs[..2],
                1
            )
        );
        assert_eq!(None, plan(test_lane(false), &[gate, gate], &outs[..2], 1)); // slices meet in reduce_kernel
        let fused = Lane {
            fuse_split_n: 1,
            ..test_lane(true)
        };
        assert_eq!(None, plan(fused, &[gate, gate], &outs[..2], 1));
        // BF16: a half-tile projection and a 64-column one are two instances
        assert_eq!(
            None,
            plan(
                l,
                &[
                    weight(Mode::Bf16, 48, 5120),
                    weight(Mode::Bf16, 12288, 5120)
                ],
                &outs[..2],
                1
            )
        );
        let no_half = Lane {
            half_below: 0,
            ..test_lane(true)
        };
        assert_eq!(
            Some(Kind::Bf16),
            plan(
                no_half,
                &[weight(Mode::Bf16, 48, 5120), weight(Mode::Bf16, 48, 5120)],
                &outs[..2],
                1
            )
            .map(|s| s.kind)
        );
    }

    /// Port-added: the grouped instance table order, shared bytes and the
    /// unused-segment defaults match `qmmf_group.zig`'s host records.
    #[test]
    fn port_added_grouped_kinds_symbols_and_shared_bytes_keep_upstream_order() {
        assert_eq!(KINDS.len(), SYMBOLS.len());
        assert_eq!(shared(Kind::Fp4), qmmf::shared_bytes(Mode::Fp4, 16));
        assert_eq!(shared(Kind::Fp8), qmmf::shared_bytes(Mode::Fp8, 16));
        assert_eq!(shared(Kind::Bf16), qmmf::shared_bytes(Mode::Bf16, 16));
        assert_eq!(shared(Kind::Bf16Half), qmmf::half_shared(Mode::Bf16));
        let d = Seg::default();
        assert_eq!(1, d.sk);
        assert_eq!(0, d.tiles);
        let s = Segs::default();
        assert_eq!(0, s.count);
        assert_eq!([d; MOST], s.s);
    }
}
