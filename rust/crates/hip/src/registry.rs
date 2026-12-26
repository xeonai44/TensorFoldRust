//! Kernel choice: `select` takes the cheapest entry by tuning table, so
//! ranks agree; one family writes equal bits.
//!
//! Port of `zig/src/core/registry.zig` (254 lines), with the launch type
//! concrete (host selection only: the kernel launches stay device-bound).

use crate::tuning::{self, Row, Table};
use tensorfold_core::quant::types::{Format, Tables};

/// What is launched: a product, up to four sharing x, a plan over stacked
/// experts, or its gate and up with activation.
///
/// Upstream: `registry.zig:8  pub const Op`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Project,
    Group,
    Routed,
    RoutedAct,
}

/// A prompt's span, or anything that decodes (a lane round, the logits head,
/// a draft).
///
/// Upstream: `registry.zig:11  pub const Path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Decode,
    Prefill,
}

/// Entries that write the same bytes for any row. gfx12's matrix tiles, 1
/// fp32 ULP off dot2, are a family apart.
///
/// Upstream: `registry.zig:14  pub const Family`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Stream,
    Row,
    Lanes,
    Wide,
    Tiled,
    Reference,
    Split,
    Gemm,
    Matrix12,
}

/// A product as the choice sees it.
///
/// Upstream: `registry.zig:17  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// Rows of x; a plan's most rows in an item.
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub bits: u8,
    pub group: u16,
    /// x is fp16 (bf16 otherwise).
    pub fp16: bool,
    pub tables: Tables,
    pub tables_alike: bool,
    /// x on 16 bytes.
    pub x_aligned: bool,
    /// The words on the load size of their width.
    pub words_aligned: bool,
    /// A plan's items; 0 is a plain product.
    pub items: u32,
    /// A routed plan's pairs (rows x slots); 0: not given, and no pairs bound refuses it.
    pub plan_pairs: u32,
    /// A routed prompt plan's average rows per expert; 0: not given.
    pub expert_rows: u32,
    /// Parts the groups are split into.
    pub parts: u32,
    /// Inside a lane round: the decode tile keeps every row count.
    pub round: bool,
    /// The activation of a stacked gate and up is the epilogue.
    pub pairs: bool,
}

impl Default for Shape {
    fn default() -> Shape {
        Shape {
            m: 0,
            n: 0,
            k: 0,
            bits: 0,
            group: 0,
            fp16: false,
            tables: Tables::Bf16,
            tables_alike: true,
            x_aligned: true,
            words_aligned: true,
            items: 0,
            plan_pairs: 0,
            expert_rows: 0,
            parts: 1,
            round: false,
            pairs: false,
        }
    }
}

/// What the GPU has and the run switched on.
///
/// Upstream: `registry.zig:47  pub const Env`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Env {
    /// bf16 activations (fp16 otherwise).
    pub bf16: bool,
    /// Matrix cores a tile can use exist.
    pub matrix: bool,
    /// ...and they are gfx11's (dot2's bytes, the routed few-row tile);
    /// else gfx12's, their own family (matrix12).
    pub matrix_item: bool,
    /// ...and the run lets them take the rows above the decode tiles'.
    pub matrix_on: bool,
    pub stream_on: bool,
    /// The GEMM tile (else the reference one) takes the products.
    pub gemm_on: bool,
}

/// Whether an entry writes the activation type itself instead of fp32.
///
/// Upstream: `registry.zig:64  pub const Rounds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounds {
    Never,
    Always,
    Fp16,
}

/// Upstream: `registry.zig:68  Entry` → `Entry(Launch)`.
#[derive(Clone, Copy)]
pub struct Entry {
    pub id: &'static str,
    pub format: Format,
    pub op: Op,
    pub path: Path,
    pub family: Family,
    /// What the GPU must have.
    pub caps: fn(Env) -> bool,
    /// What the run must not have switched off.
    pub policy: fn(Env) -> bool,
    /// What the kernel can do: alignments, widths, row counts it has code for.
    pub fits: fn(Shape) -> bool,
    pub rounds: Rounds,
    /// A lane round takes it at any row count its shape fits.
    pub round_any: bool,
    /// The device launch (not executed by the host selection slice).
    pub launch: fn(),
}

impl Entry {
    /// Whether the entry writes the activation type at this shape.
    ///
    /// Upstream: `registry.zig:86  pub fn roundsAct`.
    pub fn rounds_act(&self, s: Shape) -> bool {
        match self.rounds {
            Rounds::Never => false,
            Rounds::Always => true,
            Rounds::Fp16 => s.fp16,
        }
    }
}

/// Room for the entries' tuned rows: a Registry sits in a backend's kernel
/// table, so its size is fixed.
///
/// Upstream: `registry.zig:94  pub const max_entries`.
pub const MAX_ENTRIES: usize = 64;

/// The widths a format's codes come in.
pub const WIDTHS: [u8; 6] = tuning::WIDTHS;

/// The most rows the family rule is checked at.
///
/// Upstream: `registry.zig:100  pub const rule_rows`.
pub const RULE_ROWS: u32 = 256;

/// Kernel choice over the tuning tables.
///
/// Upstream: `registry.zig:102  pub fn Registry`.
pub struct Registry<'t, 'a> {
    entries: &'static [Entry],
    table: &'t Table<'a>,
    tuned: Vec<Option<Row>>,
}

impl<'t, 'a> Registry<'t, 'a> {
    /// Upstream: `registry.zig:110  pub fn init`.
    ///
    /// # Panics
    /// When `entries` exceeds [`MAX_ENTRIES`] (upstream `std.debug.assert`).
    pub fn init(table: &'t Table<'a>, entries: &'static [Entry]) -> Registry<'t, 'a> {
        assert!(entries.len() <= MAX_ENTRIES);
        let tuned = entries
            .iter()
            .map(|e| tuning::find(table, e.id))
            .collect();
        Registry {
            entries,
            table,
            tuned,
        }
    }

    /// The entries the registry holds.
    pub fn entries(&self) -> &'static [Entry] {
        self.entries
    }

    /// The tuning table the registry reads.
    pub fn table(&self) -> &'t Table<'a> {
        self.table
    }

    /// The tuned row of entry `e`, or None for one this GPU's table does not
    /// name or the registry does not hold.
    ///
    /// Upstream: `registry.zig:120  pub fn rowOf`.
    pub fn row_of(&self, e: &Entry) -> Option<Row> {
        let at = e as *const Entry as usize;
        let first = self.entries.as_ptr() as usize;
        if at < first {
            return None;
        }
        let size = std::mem::size_of::<Entry>();
        let i = (at - first) / size;
        if i < self.entries.len() {
            self.tuned[i]
        } else {
            None
        }
    }

    /// The cost of entry `i` at `shape`, or None where its row has no room
    /// for the shape.
    ///
    /// Upstream: `registry.zig:130  fn cost`.
    fn cost(&self, i: usize, shape: Shape, env: Env) -> Option<f32> {
        let e = &self.entries[i];
        let t = self.tuned[i]?;
        let plan = shape.items > 0;
        if plan && !t.routed {
            return None;
        }
        if !plan && !t.plain {
            return None;
        }
        if t.items != 0 && plan && shape.items > t.items {
            return None;
        }
        if t.pairs_per_item > 0.0
            && plan
            && shape.plan_pairs != 0
            && (f64::from(shape.plan_pairs))
                > f64::from(t.pairs_per_item) * f64::from(shape.items)
        {
            return None;
        }
        // wider codes than the bound are refused; so is a row made by hand
        // whose bound is no code width
        if !tuning::width_bound(t.max_bits) || (t.max_bits != 0 && shape.bits > t.max_bits) {
            return None;
        }
        // a routed prompt's kernel ignores the rows one item holds (`m`): its
        // items and pairs bound it
        if !plan || e.path == Path::Decode {
            let limit = if t.rows_matrix != 0 && env.matrix_on && env.matrix {
                t.rows_matrix
            } else {
                t.rows
            };
            if !(e.round_any && shape.round) && limit != 0 && shape.m > limit {
                return None;
            }
            if shape.m < t.min_rows {
                return None;
            }
        }
        Some(t.cost)
    }

    /// The cheapest entry of (format, op, path) the GPU, run and shape allow;
    /// None when none takes the shape.
    ///
    /// Upstream: `registry.zig:153  pub fn select`.
    pub fn select(
        &self,
        env: Env,
        format: Format,
        op: Op,
        path: Path,
        shape: Shape,
    ) -> Option<&Entry> {
        let mut best: Option<&Entry> = None;
        let mut best_cost = f32::INFINITY;
        for (i, e) in self.entries.iter().enumerate() {
            if e.format != format
                || e.op != op
                || e.path != path
                || !(e.caps)(env)
                || !(e.policy)(env)
                || !(e.fits)(shape)
            {
                continue;
            }
            let Some(c) = self.cost(i, shape, env) else {
                continue;
            };
            if c < best_cost {
                best = Some(e);
                best_cost = c;
            }
        }
        best
    }

    /// The family rule for one (op, path) of a format: at every row count it
    /// selects the one family.
    ///
    /// Upstream: `registry.zig:170  fn rule`.
    fn rule(
        &self,
        env: Env,
        format: Format,
        op: Op,
        path: Path,
        base: Shape,
        quiet: bool,
    ) -> Result<(), FamilyChanges> {
        let mut shape = base;
        let mut seen: Option<Family> = None;
        for m in 1..=RULE_ROWS {
            shape.m = m;
            let Some(e) = self.select(env, format, op, path, shape) else {
                continue;
            };
            if let Some(f) = seen {
                if f != e.family {
                    if !quiet {
                        eprintln!(
                            "registry: {} at {m} rows is {:?}, not {f:?} ({} bits, group {})",
                            e.id, e.family, shape.bits, shape.group
                        );
                    }
                    return Err(FamilyChanges);
                }
            } else {
                seen = Some(e.family);
            }
        }
        Ok(())
    }

    /// Checks the family rule for a round's decode, a prompt's products and
    /// routed plans, at every width and group.
    ///
    /// Upstream: `registry.zig:189  pub fn verify`.
    pub fn verify(&self, env: Env, format: Format) -> Result<(), FamilyChanges> {
        // the reference decode tiles and the reference GEMM tile are the
        // Python engine's rules, by row count
        if !env.stream_on || !env.gemm_on {
            return Ok(());
        }
        for bits in WIDTHS {
            for group in [32u16, 64, 128] {
                let mut base = Shape {
                    m: 1,
                    n: 4096,
                    k: 4096,
                    bits,
                    group,
                    fp16: !env.bf16,
                    tables: if env.bf16 { Tables::Bf16 } else { Tables::F16 },
                    ..Shape::default()
                };
                base.round = true;
                self.rule(env, format, Op::Project, Path::Decode, base, false)?;
                base.round = false;
                self.rule(env, format, Op::Project, Path::Prefill, base, false)?;
                base.items = 64;
                self.rule(env, format, Op::Routed, Path::Prefill, base, false)?;
            }
        }
        Ok(())
    }
}

/// The family rule's refusal.
///
/// Upstream: `error{FamilyChanges}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilyChanges;

impl std::fmt::Display for FamilyChanges {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FamilyChanges")
    }
}

impl std::error::Error for FamilyChanges {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caps::Act;

    /// Upstream: `registry.zig:226  The Toy rules, on entries of no backend`.
    type ToyEntry = Entry;

    fn nothing() {}

    fn any_env(_: Env) -> bool {
        true
    }

    fn any_shape(_: Shape) -> bool {
        true
    }

    const fn toy(id: &'static str, path: Path, family: Family, round_any: bool) -> ToyEntry {
        Entry {
            id,
            format: Format::Mlx,
            op: Op::Project,
            path,
            family,
            caps: any_env,
            policy: any_env,
            fits: any_shape,
            rounds: Rounds::Never,
            round_any,
            launch: nothing,
        }
    }

    const TOY_ENV: Env = Env {
        bf16: true,
        matrix: true,
        matrix_item: true,
        matrix_on: true,
        stream_on: true,
        gemm_on: true,
    };

    const TOY_SHAPE: Shape = Shape {
        m: 1,
        n: 64,
        k: 64,
        bits: 4,
        group: 32,
        fp16: false,
        tables: Tables::Bf16,
        tables_alike: true,
        x_aligned: true,
        words_aligned: true,
        items: 0,
        plan_pairs: 0,
        expert_rows: 0,
        parts: 1,
        round: false,
        pairs: false,
    };

    #[allow(clippy::too_many_arguments)]
    const fn row(
        id: &'static str,
        cost: f32,
        rows: u32,
        rows_matrix: u32,
        min_rows: u32,
        items: u32,
        pairs_per_item: f32,
        max_bits: u8,
        plain: bool,
        routed: bool,
    ) -> Row {
        Row {
            id,
            cost,
            rows,
            rows_matrix,
            min_rows,
            items,
            pairs_per_item,
            few_rows: 0,
            max_bits,
            plain,
            routed,
        }
    }

    /// Mirrors `registry.zig:270  test "the cheapest entry that has room for the rows runs"`.
    #[test]
    fn the_cheapest_entry_that_has_room_for_the_rows_runs() {
        static ENTRIES: [ToyEntry; 3] = [
            toy("a.decode.few", Path::Decode, Family::Stream, true),
            toy("a.decode.cores", Path::Decode, Family::Gemm, false),
            toy("a.decode.any", Path::Decode, Family::Lanes, false),
        ];
        static ROWS: [Row; 3] = [
            row("a.decode.few", 1.0, 16, 15, 0, 0, 0.0, 0, true, true),
            row("a.decode.cores", 2.0, 0, 0, 16, 0, 0.0, 0, true, true),
            row("a.decode.any", 3.0, 0, 0, 0, 0, 0.0, 0, true, true),
        ];
        static TABLE: Table<'static> = Table {
            gfx: "toy",
            rows: &ROWS,
        };
        let r = Registry::init(&TABLE, &ENTRIES);
        let mut shape = TOY_SHAPE;
        for (m, want) in [
            (1u32, "few"),
            (15, "few"),
            (16, "cores"),
            (100, "cores"),
        ] {
            shape.m = m;
            assert!(
                r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Decode, shape)
                    .unwrap()
                    .id
                    .ends_with(want)
            );
        }
        let mut off = TOY_ENV;
        off.matrix_on = false;
        shape.m = 16;
        assert!(
            r.select(off, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .id
                .ends_with("few")
        );
        shape.round = true;
        shape.m = 200;
        assert!(
            r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .id
                .ends_with("few")
        );
        assert!(
            r.select(TOY_ENV, Format::Dense, Op::Project, Path::Decode, shape)
                .is_none()
        );
        assert!(r.row_of(&ENTRIES[0]).is_some());
        let _ = Act::Bf16;
    }

    /// Mirrors `registry.zig:305  test "a plan is chosen by its items, a plain product by its rows"`.
    #[test]
    fn a_plan_is_chosen_by_its_items_a_plain_product_by_its_rows() {
        static ENTRIES: [ToyEntry; 3] = [
            toy("a.prefill.short", Path::Prefill, Family::Gemm, false),
            toy("a.prefill.plan", Path::Prefill, Family::Gemm, false),
            toy("a.prefill.big", Path::Prefill, Family::Gemm, false),
        ];
        static ROWS: [Row; 3] = [
            row("a.prefill.short", 1.0, 4, 0, 0, 0, 0.0, 0, true, false),
            row("a.prefill.plan", 2.0, 0, 0, 0, 300, 0.0, 0, false, true),
            row("a.prefill.big", 3.0, 0, 0, 0, 0, 0.0, 0, true, true),
        ];
        static TABLE: Table<'static> = Table {
            gfx: "toy",
            rows: &ROWS,
        };
        let r = Registry::init(&TABLE, &ENTRIES);
        let mut shape = TOY_SHAPE;
        shape.m = 3;
        assert!(
            r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("short")
        );
        shape.m = 5;
        assert!(
            r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("big")
        );
        shape.items = 100;
        shape.m = 40;
        assert!(
            r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("plan")
        );
        shape.items = 301;
        assert!(
            r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("big")
        );
    }

    /// Mirrors `registry.zig:336  test "a plan past its entry's pairs per item takes the next entry"`.
    #[test]
    fn a_plan_past_its_entry_s_pairs_per_item_takes_the_next_entry() {
        static ENTRIES: [ToyEntry; 3] = [
            toy("a.prefill.k3", Path::Prefill, Family::Gemm, false),
            toy("a.prefill.k1", Path::Prefill, Family::Gemm, false),
            toy("a.prefill.big", Path::Prefill, Family::Gemm, false),
        ];
        static ROWS: [Row; 3] = [
            row("a.prefill.k3", 1.0, 0, 0, 0, 300, 3.0, 0, false, true),
            row("a.prefill.k1", 2.0, 0, 0, 0, 300, 4.0, 0, true, true),
            row("a.prefill.big", 3.0, 0, 0, 0, 0, 0.0, 0, true, true),
        ];
        static TABLE: Table<'static> = Table {
            gfx: "toy",
            rows: &ROWS,
        };
        let r = Registry::init(&TABLE, &ENTRIES);
        let mut shape = TOY_SHAPE;
        shape.items = 100;
        for (pairs, want) in [
            (0u32, "k3"),
            (1, "k3"),
            (300, "k3"),
            (301, "k1"),
            (400, "k1"),
            (401, "big"),
        ] {
            shape.plan_pairs = pairs;
            assert!(
                r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                    .unwrap()
                    .id
                    .ends_with(want)
            );
        }
        shape.plan_pairs = 1;
        shape.items = 301;
        assert!(
            r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("big")
        );
        shape.items = 0;
        shape.plan_pairs = 5000;
        assert!(
            r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("k1")
        );
        static HALF: [Row; 3] = [
            row("a.prefill.k3", 1.0, 0, 0, 0, 300, 3.5, 0, false, true),
            row("a.prefill.k1", 2.0, 0, 0, 0, 300, 4.0, 0, true, true),
            row("a.prefill.big", 3.0, 0, 0, 0, 0, 0.0, 0, true, true),
        ];
        static HALF_TABLE: Table<'static> = Table {
            gfx: "toy",
            rows: &HALF,
        };
        let h = Registry::init(&HALF_TABLE, &ENTRIES);
        shape.items = 100;
        shape.plan_pairs = 350;
        assert!(
            h.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("k3")
        );
        shape.plan_pairs = 351;
        assert!(
            h.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("k1")
        );
    }

    /// Mirrors `registry.zig:376  test "an entry bounded by the codes' width takes no wider product, and none when its bound is no code width"`.
    #[test]
    fn an_entry_bounded_by_the_codes_width_takes_no_wider_product_and_none_when_its_bound_is_no_code_width()
    {
        static ENTRIES: [ToyEntry; 2] = [
            toy("a.prefill.narrow", Path::Prefill, Family::Gemm, false),
            toy("a.prefill.any", Path::Prefill, Family::Gemm, false),
        ];
        static ROWS: [Row; 2] = [
            row("a.prefill.narrow", 1.0, 0, 0, 0, 0, 0.0, 3, true, true),
            row("a.prefill.any", 2.0, 0, 0, 0, 0, 0.0, 0, true, true),
        ];
        static TABLE: Table<'static> = Table {
            gfx: "toy",
            rows: &ROWS,
        };
        let r = Registry::init(&TABLE, &ENTRIES);
        let mut shape = TOY_SHAPE;
        for items in [0u32, 100] {
            shape.items = items;
            for (bits, want) in [
                (2u8, "narrow"),
                (3, "narrow"),
                (4, "any"),
                (5, "any"),
                (6, "any"),
                (8, "any"),
            ] {
                shape.bits = bits;
                assert!(
                    r.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                        .unwrap()
                        .id
                        .ends_with(want)
                );
            }
        }
        shape.items = 0;
        for bound in [1u8, 7, 9, 255] {
            let mut rows = ROWS;
            rows[0].max_bits = bound;
            let table = Table {
                gfx: "toy",
                rows: &rows,
            };
            let w = Registry::init(&table, &ENTRIES);
            for bits in WIDTHS {
                shape.bits = bits;
                assert!(
                    w.select(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, shape)
                        .unwrap()
                        .id
                        .ends_with("any")
                );
            }
        }
    }

    /// Mirrors `registry.zig:415  test "the family rule refuses a path whose family changes with the rows"`.
    #[test]
    fn the_family_rule_refuses_a_path_whose_family_changes_with_the_rows() {
        static ENTRIES: [ToyEntry; 3] = [
            toy("a.decode.small", Path::Decode, Family::Stream, false),
            toy("a.decode.large", Path::Decode, Family::Gemm, false),
            toy("a.prefill.all", Path::Prefill, Family::Gemm, false),
        ];
        static ROWS: [Row; 3] = [
            row("a.decode.small", 1.0, 8, 0, 0, 0, 0.0, 0, true, true),
            row("a.decode.large", 2.0, 0, 0, 9, 0, 0.0, 0, true, true),
            row("a.prefill.all", 1.0, 0, 0, 0, 0, 0.0, 0, true, true),
        ];
        static TABLE: Table<'static> = Table {
            gfx: "toy",
            rows: &ROWS,
        };
        let r = Registry::init(&TABLE, &ENTRIES);
        r.rule(TOY_ENV, Format::Mlx, Op::Project, Path::Prefill, TOY_SHAPE, true)
            .unwrap();
        assert_eq!(
            Err(FamilyChanges),
            r.rule(TOY_ENV, Format::Mlx, Op::Project, Path::Decode, TOY_SHAPE, true)
        );
    }

    /// Port-added: every width/group a shape carries is priced through
    /// `width_bound`, and `rounds_act` follows the entry's declaration.
    #[test]
    fn port_added_width_bound_and_rounds_act() {
        assert!(tuning::width_bound(0));
        for width in WIDTHS {
            assert!(tuning::width_bound(width));
        }
        for bad in [1u8, 7, 9, 255] {
            assert!(!tuning::width_bound(bad));
        }
        let mut e = toy("x", Path::Decode, Family::Stream, false);
        assert!(!e.rounds_act(TOY_SHAPE));
        e.rounds = Rounds::Always;
        assert!(e.rounds_act(TOY_SHAPE));
        e.rounds = Rounds::Fp16;
        assert!(!e.rounds_act(TOY_SHAPE));
        assert!(e.rounds_act(Shape {
            fp16: true,
            ..TOY_SHAPE
        }));
    }
}
