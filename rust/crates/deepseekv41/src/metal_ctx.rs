//! Host context geometry of the DeepSeek V4.1 Metal decode launches.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/ctx.zig` (143 lines):
//! the launch's [`Seg`] record, its total rows, [`Ctx::parts`] (one context
//! per slot segment), row/record offsets (`row`, `metaRow`, `byRatio`, `meta`),
//! table kind selection (`table`), [`Ctx::keys`] and the dense linear
//! selection helpers ([`Lin`], [`fp8_of`], [`exl3_of`]) with `cv`/`plus`.
//! The inline walk `:135` is mirrored; port-added walks cover the segment
//! helpers and linear selection.
//!
//! Labelled adaptations: upstream's `c`/`p`/`s`/`slot`/`tables` are device
//! pointers (`Config`, `Pipelines`, `Scratch`, `kv.Slot`, `rope.Tables`), so
//! this host [`Ctx`] carries the host [`Config`], an opaque slot id, and the
//! two scratch byte bases (`meta_base` for `Scratch.metaAt`, `segs_base` for
//! `Scratch.segs`) that the offset methods add to. [`Ref`] is the host byte
//! offset of a device place (the Metal buffer handle is omitted); `cv` is the
//! identity over that one host Ref type. `table` returns the selected
//! [`TableKind`] instead of a `rope.Tables.of` buffer; `fp8_of` reads the
//! host [`DenseFp8`] mirror of `weights.Layer`'s five dense fields and
//! `exl3_of` is generic over [`DenseX3`]'s matrix value (a host clone of the
//! unported `weights.X3Matrix`).
//!
//! Device blocker: `proj`, `lin`, `x3Proj` and `projBatch` encode Metal
//! pipelines/encoders and stay out of this host module, as does `whole` (a
//! Metal buffer handle).

use crate::config::Config;

/// Rows a decode launch carries at most (`pipelines.zig:25  pub const max_rows`).
pub const MAX_ROWS: usize = 16;

/// Bytes of one slot's entry in a layer's segment table (`scratch.zig:221
/// pub const seg_bytes`, the kernels' TfDsv41Seg).
pub const SEG_BYTES: usize = 72;

/// One slot's rows of a launch: its state, first position and row count; rows
/// follow in order from row `r0` (`ctx.zig:15  pub const Seg`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    /// Host slot index standing in for upstream's `slot: *const kv.Slot`.
    pub slot: u32,
    pub p0: u32,
    pub r0: u32,
    pub n: u32,
}

/// A launch's working place at a byte offset (`glue.zig:6  pub const Ref`,
/// device buffer handle omitted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ref {
    pub off: usize,
}

/// The layer's dense linears `Ctx.lin` takes, by the forward's names
/// (`ctx.zig:111  pub const Lin`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lin {
    WqA,
    Wkv,
    WqB,
    WoB,
    IxWqB,
}

impl Lin {
    /// The field name `@tagName(f)` gives upstream.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Lin::WqA => "wq_a",
            Lin::Wkv => "wkv",
            Lin::WqB => "wq_b",
            Lin::WoB => "wo_b",
            Lin::IxWqB => "ix_wq_b",
        }
    }
}

/// A dense FP8 projection (`weights.zig:30  pub const Fp8`, host offsets).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fp8 {
    pub w: Ref,
    pub s: Ref,
    pub k: u32,
    pub n: u32,
}

/// Host mirror of the five dense FP8 fields of `weights.Layer`
/// (`weights.zig:64  pub const Layer`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseFp8 {
    pub wq_a: Fp8,
    pub wkv: Fp8,
    pub wq_b: Fp8,
    pub wo_b: Fp8,
    pub ix_wq_b: Option<Fp8>,
}

/// Host mirror of the five dense EXL3 fields of `weights_exl3.Dense(Matrix)`
/// (`weights_exl3.zig:24`), generic over the unported matrix value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DenseX3<T> {
    pub wq_a: T,
    pub wkv: T,
    pub wq_b: T,
    pub wo_b: T,
    pub ix_wq_b: Option<T>,
}

/// The RoPE table a layer reads (`rope.zig:7  pub const Kind`): sliding-window
/// layers at `rope_theta`, compressed layers at `compress_rope_theta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableKind {
    Window,
    Compressed,
}

/// A launch's host context (`ctx.zig:17  pub const Ctx`).
#[derive(Clone, Copy, Debug)]
pub struct Ctx<'a> {
    pub cfg: &'a Config,
    /// Host slot index standing in for upstream's `slot: *const kv.Slot`.
    pub slot: u32,
    /// The launch's first position and its row count (consecutive positions
    /// of one stream).
    pub p0: u32,
    pub rows: u32,
    /// Rows of several slots, one segment each in row order (empty: the
    /// launch is one stream's `p0`, `rows`).
    pub segs: &'a [Seg],
    /// First row of this context inside the launch's buffers (nonzero only
    /// in a segment's context of `parts`).
    pub r0: u32,
    /// Byte offset of `Scratch.meta` (`s.meta.off`).
    pub meta_base: usize,
    /// Byte offset of `Scratch.segs` (`s.segs.off`).
    pub segs_base: usize,
}

impl<'a> Ctx<'a> {
    /// Total rows of the launch (`ctx.zig:32  Ctx.total`).
    #[must_use]
    pub fn total(&self) -> u32 {
        if self.segs.is_empty() {
            self.rows
        } else {
            let last = self.segs[self.segs.len() - 1];
            last.r0 + last.n
        }
    }

    /// The contexts of the slot-bound stages: one a segment, each over its
    /// rows only (just this one without segments) (`ctx.zig:37  Ctx.parts`).
    ///
    /// # Panics
    /// When `out` is shorter than the segment count (upstream's fixed
    /// `[pipelines.max_rows]Ctx` output bounds check).
    pub fn parts<'b>(&self, out: &'b mut [Ctx<'a>]) -> &'b [Ctx<'a>] {
        if self.segs.is_empty() {
            out[0] = *self;
            return &out[..1];
        }
        assert!(
            out.len() >= self.segs.len(),
            "parts output smaller than the segment count"
        );
        for (i, sg) in self.segs.iter().enumerate() {
            out[i] = Ctx {
                slot: sg.slot,
                p0: sg.p0,
                rows: sg.n,
                r0: sg.r0,
                segs: &[],
                ..*self
            };
        }
        &out[..self.segs.len()]
    }

    /// A row-indexed buffer at this context's first row, `bytes` a row
    /// (`ctx.zig:54  Ctx.row`).
    #[must_use]
    pub fn row(&self, r: Ref, bytes: usize) -> Ref {
        plus(r, self.r0 as usize * bytes)
    }

    /// The row records at Meta index `at`, `stride` entries a row, from this
    /// context's first row (`ctx.zig:59  Ctx.metaRow`).
    #[must_use]
    pub fn meta_row(&self, at: usize, stride: usize) -> Ref {
        self.meta_at(at + stride * self.r0 as usize)
    }

    /// The byte place of Meta index `at` (`Scratch.metaAt`, `scratch.zig:161`).
    #[must_use]
    pub fn meta_at(&self, at: usize) -> Ref {
        Ref {
            off: self.meta_base + 4 * at,
        }
    }

    /// The row records of a compress ratio (1 or 2) at Meta index `base`
    /// (`ctx.zig:92  Ctx.byRatio`).
    #[must_use]
    pub fn by_ratio(&self, base: usize, ratio: u32) -> Ref {
        self.meta_at(base + (ratio - 1) as usize * MAX_ROWS + self.r0 as usize)
    }

    /// The row record at Meta index `at` (`ctx.zig:96  Ctx.meta`).
    #[must_use]
    pub fn meta(&self, at: usize) -> Ref {
        self.meta_at(at + self.r0 as usize)
    }

    /// The RoPE table kind of `layer` (`ctx.zig:100  Ctx.table`): compressed
    /// when the layer has a compress ratio, else the window table.
    #[must_use]
    pub fn table(&self, layer: u32) -> TableKind {
        if self.cfg.compress_ratio(layer) > 0 {
            TableKind::Compressed
        } else {
            TableKind::Window
        }
    }

    /// Keys the launch's last row reaches at a compress ratio
    /// (`ctx.zig:105  Ctx.keys`).
    #[must_use]
    pub fn keys(&self, ratio: u32) -> u32 {
        (self.p0 + self.rows) / ratio
    }
}

/// The dense FP8 field `f` of a host layer (`ctx.zig:113  fp8Of`).
#[must_use]
pub fn fp8_of(w: &DenseFp8, f: Lin) -> Option<Fp8> {
    match f {
        Lin::WqA => Some(w.wq_a),
        Lin::Wkv => Some(w.wkv),
        Lin::WqB => Some(w.wq_b),
        Lin::WoB => Some(w.wo_b),
        Lin::IxWqB => w.ix_wq_b,
    }
}

/// The dense EXL3 field `f` of a host EXL3 layer (`ctx.zig:117  exl3Of`);
/// labelled: the unported matrix value is cloned by the host mirror.
#[must_use]
pub fn exl3_of<T: Clone>(m: &DenseX3<T>, f: Lin) -> Option<T> {
    match f {
        Lin::WqA => Some(m.wq_a.clone()),
        Lin::Wkv => Some(m.wkv.clone()),
        Lin::WqB => Some(m.wq_b.clone()),
        Lin::WoB => Some(m.wo_b.clone()),
        Lin::IxWqB => m.ix_wq_b.clone(),
    }
}

/// A buffer place as another helper's Ref type (`ctx.zig:122  cv`); labelled:
/// all host places share the one [`Ref`] offset type, so this is the identity.
#[must_use]
pub fn cv(r: Ref) -> Ref {
    r
}

/// A buffer at an offset from a place (`ctx.zig:127  plus`).
#[must_use]
pub fn plus(r: Ref, bytes: usize) -> Ref {
    Ref { off: r.off + bytes }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch<'a>(cfg: &'a Config, p0: u32, rows: u32) -> Ctx<'a> {
        Ctx {
            cfg,
            slot: 0,
            p0,
            rows,
            segs: &[],
            r0: 0,
            meta_base: 0,
            segs_base: 0,
        }
    }

    /// Mirrors `ctx.zig:135`: a launch's keys follow its last row.
    #[test]
    fn a_launchs_keys_follow_its_last_row() {
        let c = Config::default();
        let x = launch(&c, 9, 4);
        assert_eq!(13, x.keys(1));
        assert_eq!(6, x.keys(2));
    }

    /// Port-added: totals, per-segment parts, row/meta offsets and table kind.
    #[test]
    fn port_added_parts_row_offsets_and_table_kind() {
        let c = Config::default();
        let segments = [
            Seg {
                slot: 0,
                p0: 1,
                r0: 0,
                n: 2,
            },
            Seg {
                slot: 1,
                p0: 5,
                r0: 2,
                n: 3,
            },
        ];
        let x = Ctx {
            cfg: &c,
            slot: 0,
            p0: 1,
            rows: 5,
            segs: &segments,
            r0: 4,
            meta_base: 100,
            segs_base: 4096,
        };
        assert_eq!(5, x.total());
        let mut out = [x; MAX_ROWS];
        let parts = x.parts(&mut out);
        assert_eq!(2, parts.len());
        assert_eq!(
            (0, 1, 0, 2),
            (parts[0].slot, parts[0].p0, parts[0].r0, parts[0].rows)
        );
        assert!(parts[0].segs.is_empty());
        assert_eq!(
            (1, 5, 2, 3),
            (parts[1].slot, parts[1].p0, parts[1].r0, parts[1].rows)
        );
        assert!(parts[1].segs.is_empty());

        let single = launch(&c, 9, 4);
        assert_eq!(4, single.total());
        let mut one = [x; MAX_ROWS];
        let only = single.parts(&mut one);
        assert_eq!(1, only.len());
        assert_eq!(4, only[0].rows);
        assert!(only[0].segs.is_empty());

        assert_eq!(132, x.row(Ref { off: 100 }, 8).off);
        // metaRow: at 5, stride 2, r0 4 -> index 13, 100 + 4 * 13
        assert_eq!(152, x.meta_row(5, 2).off);
        // byRatio base 10 ratio 2 r0 4 -> 10 + 16 + 4 = 30
        assert_eq!(220, x.by_ratio(10, 2).off);
        // meta at 3 r0 4 -> 7
        assert_eq!(128, x.meta(3).off);
        assert_eq!(TableKind::Window, x.table(0));
        assert_eq!(TableKind::Compressed, x.table(2));
        assert_eq!(13, plus(Ref { off: 3 }, 10).off);
        assert_eq!(Ref { off: 7 }, cv(Ref { off: 7 }));
    }

    /// Port-added: dense linear field selection by [`Lin`].
    #[test]
    fn port_added_dense_linear_selection() {
        let fp8 = |k: u32| Fp8 {
            w: Ref { off: k as usize },
            s: Ref {
                off: k as usize + 1,
            },
            k,
            n: k + 2,
        };
        let layer = DenseFp8 {
            wq_a: fp8(1),
            wkv: fp8(2),
            wq_b: fp8(3),
            wo_b: fp8(4),
            ix_wq_b: None,
        };
        assert_eq!(Some(fp8(1)), fp8_of(&layer, Lin::WqA));
        assert_eq!(Some(fp8(2)), fp8_of(&layer, Lin::Wkv));
        assert_eq!(Some(fp8(3)), fp8_of(&layer, Lin::WqB));
        assert_eq!(Some(fp8(4)), fp8_of(&layer, Lin::WoB));
        assert_eq!(None, fp8_of(&layer, Lin::IxWqB));
        assert_eq!("ix_wq_b", Lin::IxWqB.name());

        let x3 = DenseX3 {
            wq_a: 10u32,
            wkv: 20,
            wq_b: 30,
            wo_b: 40,
            ix_wq_b: Some(50),
        };
        assert_eq!(Some(10), exl3_of(&x3, Lin::WqA));
        assert_eq!(Some(20), exl3_of(&x3, Lin::Wkv));
        assert_eq!(Some(30), exl3_of(&x3, Lin::WqB));
        assert_eq!(Some(40), exl3_of(&x3, Lin::WoB));
        assert_eq!(Some(50), exl3_of(&x3, Lin::IxWqB));
        let no_ix: DenseX3<u32> = DenseX3 {
            ix_wq_b: None,
            ..x3
        };
        assert_eq!(None, exl3_of(&no_ix, Lin::IxWqB));
    }
}
