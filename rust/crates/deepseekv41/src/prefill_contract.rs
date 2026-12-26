//! `tf-dsv41-prefill-contract AOT [TEXT]`: the prefill core `_fused` and its
//! copies, as emitted, through gates 1-4.
//!
//! Host part of `zig/src/families/deepseek_v41/prefill_contract.zig` (556
//! lines): the registration table, the control/gate names and the served
//! shapes with their depth function. The CUDA AOT launch harness (`Op`,
//! `Memory`, `main`) drives device buffers and kernels and is skipped; its
//! two host tests are mirrored here.

use tensorfold_core::contract::{Accum, Elem, Shape, Tile};

use crate::prefill_contract_pages::PageFault;
use crate::prefill_contract_ref as rf;

/// A planted fault: a copy or a list the engine would get wrong, or the
/// served kernel under a range too narrow
/// (`prefill_contract.zig:18  const Ctl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ctl {
    None,
    ExtractLate,
    ExtractPast,
    Sink16,
    LastKey,
    ExactP,
    Twice,
    PageLate,
    PageSwap,
    PageRow,
    PageShift,
}

/// The gate a control is red at (`prefill_contract.zig:20  fn gateOf`).
#[must_use]
pub fn gate_of(ctl: Ctl) -> Option<&'static str> {
    match ctl {
        Ctl::None => None,
        Ctl::ExtractLate => Some("nonfinite"),
        Ctl::ExtractPast => Some("repeat"),
        Ctl::Sink16
        | Ctl::LastKey
        | Ctl::ExactP
        | Ctl::PageLate
        | Ctl::PageSwap
        | Ctl::PageRow
        | Ctl::PageShift => Some("shapes"),
        Ctl::Twice => Some("sums"),
    }
}

/// A share (heads at a world and rank) and the launch's varying constexprs:
/// compressed rows, the ring, PSH (0: flat)
/// (`prefill_contract.zig:35  const Reg`).
#[derive(Clone, Debug, PartialEq)]
pub struct Reg {
    pub name: String,
    pub heads: usize,
    pub world: u32,
    pub rank: u32,
    pub comp: bool,
    pub ring: usize,
    pub psh: u8,
    pub ctl: Ctl,
}

/// `prefill_contract.zig:37  fn pageFault`.
#[must_use]
pub fn page_fault(ctl: Ctl) -> PageFault {
    match ctl {
        Ctl::PageLate => PageFault::Late,
        Ctl::PageSwap => PageFault::Swap,
        Ctl::PageRow => PageFault::Row,
        Ctl::PageShift => PageFault::Shift,
        _ => PageFault::None,
    }
}

/// The served shapes of a registration (`prefill_contract.zig:48  fn served`).
#[must_use]
pub fn served(r: &Reg) -> Vec<Shape> {
    let n = r.heads * rf::D;
    let big: usize = match r.ring {
        256 => 129,
        4096 => 2048,
        _ => 4096,
    };
    let k = if r.comp { 512 } else { 0 };
    vec![
        Shape {
            rows: 17,
            n,
            k: if r.comp { 37 } else { 0 },
        },
        Shape { rows: 1, n, k },
        Shape { rows: big, n, k },
    ]
}

/// `prefill_contract.zig:61  fn depth`.
#[must_use]
pub fn depth(s: Shape) -> usize {
    2 * (rf::WINDOW + s.k) + 40
}

/// `prefill_contract.zig:64  const why`.
pub const WHY: &str = "queries of +-1 against keys mirrored over the dims make every score an exact 0 and every weight 1: o is a plain sum of the keys' integers, exact in fp32 in any order; fp16 sums overflow, bf16 lanes lose a long list's 1s beside its 240s";
/// `prefill_contract.zig:65  const nan_rule`.
pub const NAN_RULE: &str = "as float64 on the kernel's formula: a 32-key tile's max drops a NaN score (max.f32), so a tile with no other score above -inf is skipped NaN and all, and otherwise the NaN's exp keeps it; the inverse RoPE multiplies each NoPE pair by (1, 0), so a non-finite NoPE output turns its pair partner NaN";

/// The owned host mirror of a registration's `contract.Spec` (upstream's
/// `served` borrows a comptime array; Rust owns the shapes).
#[derive(Clone, Debug)]
pub struct KernelSpec {
    pub name: String,
    pub accum: Accum,
    pub depth: fn(Shape) -> usize,
    pub ops: f64,
    pub out: Elem,
    pub tiles: [Tile; 3],
    pub served: Vec<Shape>,
    pub sums_why: &'static str,
    pub nan_stated: &'static str,
}

/// `prefill_contract.zig:67  fn spec`.
#[must_use]
pub fn spec(r: &Reg) -> KernelSpec {
    KernelSpec {
        name: r.name.clone(),
        accum: Accum::F32,
        depth,
        ops: 4.0,
        out: Elem::Bf16,
        tiles: [
            Tile {
                size: 16,
                ..Tile::default()
            },
            Tile::default(),
            if r.comp {
                Tile {
                    size: rf::KT,
                    step: 1,
                    min: 0,
                }
            } else {
                Tile::default()
            },
        ],
        served: served(r),
        sums_why: WHY,
        nan_stated: NAN_RULE,
    }
}

/// The base name (`prefill_contract.zig:389  const base`).
pub const BASE: &str = "cuda dsv41 prefill core _fused (H 32, BMQ 32, HG 8)";

const CTL_REG: Reg = Reg {
    name: String::new(),
    heads: 24,
    world: 3,
    rank: 0,
    comp: true,
    ring: 256,
    psh: 0,
    ctl: Ctl::None,
};

fn with_ctl(ctl: Ctl, name: &str) -> Reg {
    Reg {
        name: format!("control: {name}"),
        ctl,
        ..CTL_REG.clone()
    }
}

/// The page controls run paged at PSH 7 (8 logical pages of 128 rows), the
/// smaller of the two served pages
/// (`prefill_contract.zig:405  fn withPageCtl`).
fn with_page_ctl(ctl: Ctl, name: &str) -> Reg {
    Reg {
        psh: 7,
        ..with_ctl(ctl, name)
    }
}

/// The compressed rows paged through a table: PSH 8 (ratio 1's family, 256
/// rows a page) or 7 (ratio 2's, 128)
/// (`prefill_contract.zig:411  fn pagedReg`).
fn paged_reg(heads: usize, world: u32, rank: u32, ring: usize, psh: u8) -> Reg {
    let rows = 1 << psh;
    let share = format!("{heads} heads ({world} ranks, rank {rank})");
    Reg {
        name: format!(
            "{BASE}, {share}, compressed rows paged (PSH {psh}, {rows} rows a page), ring {ring}"
        ),
        heads,
        world,
        rank,
        comp: true,
        ring,
        psh,
        ctl: Ctl::None,
    }
}

/// Paged ones need a paged `_fused`: a kit with none names them not run; one
/// missing a single PSH still fails it (`prefill_contract.zig:423  fn runs`).
#[must_use]
pub fn runs(r: &Reg, kit_pages: bool) -> bool {
    r.psh == 0 || kit_pages
}

fn plain_reg(heads: usize, world: u32, rank: u32, comp: bool, ring: usize) -> Reg {
    let share = format!("{heads} heads ({world} ranks, rank {rank})");
    let rows = if comp { "compressed rows" } else { "window only" };
    Reg {
        name: format!("{BASE}, {share}, {rows}, ring {ring}"),
        heads,
        world,
        rank,
        comp,
        ring,
        psh: 0,
        ctl: Ctl::None,
    }
}

/// Each kit share (32 heads direct; 24 and 16 padded), with and without
/// compressed rows, then paged, then the controls
/// (`prefill_contract.zig:428  const regs`).
#[must_use]
pub fn regs() -> Vec<Reg> {
    vec![
        plain_reg(24, 3, 0, true, 256),
        plain_reg(24, 3, 0, false, 256),
        plain_reg(24, 3, 0, true, 4096),
        plain_reg(24, 3, 0, false, 4096),
        plain_reg(24, 3, 0, true, 8192),
        plain_reg(24, 3, 0, false, 8192),
        plain_reg(16, 3, 2, true, 256),
        plain_reg(16, 3, 2, false, 256),
        plain_reg(16, 4, 0, true, 256),
        plain_reg(16, 4, 0, false, 256),
        plain_reg(32, 2, 0, true, 256),
        plain_reg(32, 2, 0, false, 256),
        paged_reg(24, 3, 0, 256, 8),
        paged_reg(24, 3, 0, 256, 7),
        paged_reg(24, 3, 0, 4096, 7),
        paged_reg(24, 3, 0, 8192, 8),
        paged_reg(16, 3, 2, 256, 7),
        paged_reg(16, 4, 0, 256, 8),
        paged_reg(32, 2, 0, 256, 7),
        with_ctl(Ctl::ExtractLate, "the extract copy reads the core's groups one late"),
        with_ctl(Ctl::ExtractPast, "the extract copy writes one element past its output"),
        with_ctl(Ctl::Sink16, "the sink copy cut to 16 of 24 heads"),
        with_ctl(Ctl::LastKey, "each row's last compressed key dropped"),
        with_ctl(Ctl::ExactP, "P checked as exact where the core rounds it to bf16"),
        with_ctl(Ctl::Twice, "a row's first compressed key in place of its last"),
        with_page_ctl(Ctl::PageLate, "the page table read one entry late"),
        with_page_ctl(
            Ctl::PageSwap,
            "two page-table entries swapped after the rows were stored",
        ),
        with_page_ctl(Ctl::PageRow, "each page's rows stored one slot late"),
        with_page_ctl(
            Ctl::PageShift,
            "the rows stored with half the page the core reads",
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const GATES: [&str; 4] = ["nonfinite", "repeat", "shapes", "sums"];

    /// Mirrors `prefill_contract.zig:470  test "controls are named as controls
    /// and cover gates 1 to 4; registrations cover each kit share"`.
    #[test]
    fn controls_are_named_as_controls_and_cover_gates_1_to_4_registrations_cover_each_kit_share() {
        let regs = regs();
        let mut covered = [false; 4];
        for r in &regs {
            assert_eq!(r.ctl != Ctl::None, r.name.starts_with("control: "));
            if let Some(gate) = gate_of(r.ctl) {
                for (want, seen) in GATES.iter().zip(covered.iter_mut()) {
                    if gate == *want {
                        *seen = true;
                    }
                }
            }
        }
        assert_eq!([true; 4], covered);
        // paged: every page control and at least one share at each served page,
        // PSH 7 and 8, always with compressed rows
        let mut psh_seen = [false; 2];
        let mut page_ctls = 0usize;
        for r in &regs {
            if r.psh > 0 {
                assert!(r.comp && (r.psh == 7 || r.psh == 8));
            }
            if r.psh > 0 && r.ctl == Ctl::None {
                psh_seen[usize::from(r.psh - 7)] = true;
            }
            if page_fault(r.ctl) != PageFault::None {
                assert!(r.psh > 0);
                page_ctls += 1;
            }
        }
        assert_eq!([true; 2], psh_seen);
        assert_eq!(4, page_ctls);
        for r in &regs {
            let s = spec(r);
            for x in &s.served {
                assert!(x.rows + rf::WINDOW - 1 <= r.ring && x.n == r.heads * rf::D);
            }
        }
    }

    /// Mirrors `prefill_contract.zig:498  test "a kit with no paged _fused runs
    /// the flat registrations and still has a control red at each of gates 1 to
    /// 4"`.
    #[test]
    fn a_kit_with_no_paged_fused_runs_the_flat_registrations_and_still_has_a_control_red_at_each_of_gates_1_to_4() {
        let regs = regs();
        let mut covered = [false; 4];
        let mut flat = 0usize;
        let mut paged = 0usize;
        let mut page_ctls = 0usize;
        for r in &regs {
            assert_eq!(r.psh == 0, runs(r, false));
            if page_fault(r.ctl) != PageFault::None {
                assert!(!runs(r, false));
            }
            if !runs(r, false) {
                if r.ctl == Ctl::None {
                    paged += 1;
                } else {
                    page_ctls += 1;
                }
                continue;
            }
            if r.ctl == Ctl::None {
                flat += 1;
            }
            if let Some(gate) = gate_of(r.ctl) {
                for (want, seen) in GATES.iter().zip(covered.iter_mut()) {
                    if gate == *want {
                        *seen = true;
                    }
                }
            }
        }
        assert_eq!(12, flat);
        assert_eq!(7, paged);
        assert_eq!(4, page_ctls);
        assert_eq!([true; 4], covered);
    }
}
