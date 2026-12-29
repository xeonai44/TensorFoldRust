//! DSpark's statics layout, ring rows and blocks, and the overlapped
//! ingest's renamed scratch roles.
//!
//! Port of `zig/src/families/deepseek_v41/dspark_layout.zig` (157 lines).
//!
//! Labelled adaptation: `sideRoles`/`renameRoles` in Zig return
//! `[]calls.Call` with freshly allocated role strings; [`crate::block_calls`]
//! borrows its role strings, so the Rust result is an owned mirror
//! ([`SideCall`], [`SideArg`], [`SideTensor`], [`SideRole`]) in the same
//! shape as `rowmode`'s owned call tree. Role scope/renaming, field copies
//! and argument recursion match upstream exactly.

use crate::block_calls::{Arg, Begin, Call, Dt, Role, Tensor};
use crate::buffers::{Scope, scope_of};
use crate::config::Config;

/// The rows of one ring (a power of two holding the window and a block).
///
/// Upstream: `dspark_layout.zig:11  pub fn ringRows`.
///
/// # Panics
/// When `window + dspark_block` does not fit a `u32` power of two, matching
/// upstream's `catch unreachable`.
#[must_use]
pub fn ring_rows(cfg: &Config) -> i64 {
    let sum = cfg
        .window
        .checked_add(cfg.dspark_block)
        .and_then(u32::checked_next_power_of_two)
        .expect("ring rows fit u32");
    i64::from(sum)
}

/// The DSpark blocks' layer indices (after the backbone).
///
/// Upstream: `dspark_layout.zig:16  pub fn blocks`.
pub fn blocks<'a>(cfg: &Config, out: &'a mut [u32]) -> &'a mut [u32] {
    let k = (out.len() as u64).min(u64::from(cfg.mtp_layers)) as usize;
    for (i, b) in out[..k].iter_mut().enumerate() {
        *b = cfg.layers + i as u32;
    }
    &mut out[..k]
}

/// `"w.ds.i64"` / `"w.ds.i32"` element offsets for one slot of `n` rows;
/// `lay`: a several-slot pass (`Layout::of`).
///
/// Upstream: `dspark_layout.zig:23  pub const Statics`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Statics {
    pub n: i64,
    pub window: i64,
    pub lay: Option<Layout>,
}

impl Statics {
    /// Upstream: `dspark_layout.zig:29  Statics.ids`.
    #[must_use]
    pub fn ids(self) -> i64 {
        self.lay.map_or(0, |l| l.ids)
    }

    /// Upstream: `dspark_layout.zig:32  Statics.positions`.
    #[must_use]
    pub fn positions(self) -> i64 {
        self.lay.map_or(self.n, |l| l.positions)
    }

    /// Upstream: `dspark_layout.zig:35  Statics.ipar`.
    #[must_use]
    pub fn ipar(self) -> i64 {
        2 * self.n
    }

    /// Upstream: `dspark_layout.zig:38  Statics.readRows`.
    #[must_use]
    pub fn read_rows(self) -> i64 {
        self.lay.map_or(2 * self.n + 4, |l| l.read)
    }

    /// Upstream: `dspark_layout.zig:41  Statics.writeRows`.
    #[must_use]
    pub fn write_rows(self) -> i64 {
        self.lay.map_or(3 * self.n + 4, |l| l.write)
    }

    /// Upstream: `dspark_layout.zig:44  Statics.len64`.
    #[must_use]
    pub fn len64(self) -> i64 {
        self.lay.map_or(4 * self.n + 4, |l| l.len64)
    }

    /// Upstream: `dspark_layout.zig:47  Statics.start`.
    #[must_use]
    pub fn start(self) -> i64 {
        0
    }

    /// Upstream: `dspark_layout.zig:50  Statics.tokens`.
    #[must_use]
    pub fn tokens(self) -> i64 {
        self.lay.map_or(1, |l| l.tokens)
    }

    /// Upstream: `dspark_layout.zig:53  Statics.counts`.
    #[must_use]
    pub fn counts(self) -> i64 {
        self.lay.map_or(1 + self.n * self.window, |l| l.counts)
    }

    /// Upstream: `dspark_layout.zig:56  Statics.lo`.
    #[must_use]
    pub fn lo(self) -> i64 {
        self.lay.map_or(1 + self.n * self.window + self.n, |l| l.lo)
    }

    /// Upstream: `dspark_layout.zig:59  Statics.hi`.
    #[must_use]
    pub fn hi(self) -> i64 {
        self.lay
            .map_or(1 + self.n * self.window + 2 * self.n, |l| l.hi)
    }

    /// Upstream: `dspark_layout.zig:62  Statics.anchor`.
    #[must_use]
    pub fn anchor(self) -> i64 {
        1 + self.n * self.window + 3 * self.n
    }

    /// Upstream: `dspark_layout.zig:65  Statics.fpar`.
    #[must_use]
    pub fn fpar(self) -> i64 {
        2 + self.n * self.window + 3 * self.n
    }

    /// Upstream: `dspark_layout.zig:68  Statics.len32`.
    #[must_use]
    pub fn len32(self) -> i64 {
        self.lay
            .map_or(5 + self.n * self.window + 3 * self.n, |l| l.len32)
    }
}

/// A pass over `slots` slots of `n` rows: arrays back to back, each keeping
/// the one-slot pass's 16-byte residue.
///
/// Upstream: `dspark_layout.zig:72  pub const Layout`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub ids: i64,
    pub positions: i64,
    pub read: i64,
    pub write: i64,
    pub len64: i64,
    pub tokens: i64,
    pub counts: i64,
    pub lo: i64,
    pub hi: i64,
    pub len32: i64,
    /// the i32 elements the launches read (staged up to here: the role ends
    /// here)
    pub end32: i64,
}

impl Layout {
    /// The first offset >= `at` with the one-slot offset's residue mod `m`
    /// elements (`dspark_layout.zig:87  Layout.place`).
    fn place(at: i64, one: i64, m: i64) -> i64 {
        at + (one - at).rem_euclid(m)
    }

    /// Upstream: `dspark_layout.zig:91  Layout.of`.
    #[must_use]
    pub fn of(slots: i64, n: i64, window: i64) -> Layout {
        let one = Statics {
            n,
            window,
            lay: None,
        };
        let r = slots * n;
        let mut l = Layout::default();
        // DraftInputs' arrays in its order and sizes (the chain's parameters,
        // starts and anchors kept as gaps)
        l.ids = Layout::place(0, one.ids(), 2);
        l.positions = Layout::place(l.ids + r, one.positions(), 2);
        l.read = Layout::place(l.positions + r + 4 * slots, one.read_rows(), 2);
        l.write = Layout::place(l.read + r, one.write_rows(), 2);
        l.len64 = l.write + r;
        l.tokens = Layout::place(slots, one.tokens(), 4);
        l.counts = Layout::place(l.tokens + r * window, one.counts(), 4);
        l.lo = Layout::place(l.counts + r, one.lo(), 4);
        l.hi = Layout::place(l.lo + r, one.hi(), 4);
        l.end32 = l.hi + r;
        l.len32 = l.end32 + 4 * slots;
        l
    }
}

/// Several slots' DSpark state: each block's ring holds `ring_slots` stacked
/// rings; ingest from `taps_role`.
///
/// Upstream: `dspark_layout.zig:112  pub const Slots`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slots<'a> {
    pub ring_slots: i64,
    pub slot: i64,
    pub taps_role: &'a str,
}

impl Default for Slots<'_> {
    fn default() -> Self {
        Slots {
            ring_slots: 1,
            slot: 0,
            taps_role: "w.taps",
        }
    }
}

/// A tensor's bytes location in an owned side-role call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SideRole {
    Weight(String),
    Buf(String),
    Empty,
}

/// One tensor argument (owned role names, shape and stride).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SideTensor {
    pub role: SideRole,
    pub dt: Dt,
    pub shape: Vec<i64>,
    pub stride: Vec<i64>,
    pub offset: i64,
}

/// One launch argument in an owned side-role call.
#[derive(Clone, Debug, PartialEq)]
pub enum SideArg {
    T(SideTensor),
    I(i64),
    F(f64),
    B(bool),
    None,
    List(Vec<SideArg>),
    OpaqueTable(SideTensor),
}

/// A named argument in an owned side-role call.
#[derive(Clone, Debug, PartialEq)]
pub struct SideNamed {
    pub name: String,
    pub arg: SideArg,
}

/// One launch in an owned side-role call, mirroring [`crate::block_calls::Call`].
#[derive(Clone, Debug, PartialEq)]
pub struct SideCall {
    pub triton: bool,
    pub glue: bool,
    pub begin: Begin,
    pub name: String,
    pub grid: [i64; 3],
    pub args: Vec<SideNamed>,
    pub side: bool,
    pub fork: bool,
    pub join: bool,
    pub mark: u8,
    pub wait: u8,
    pub defer_side: bool,
    pub defer_join: bool,
}

/// `TF_DSV41_DRAFT_OVERLAP`: `cs` (an ingest) with scratch roles renamed
/// `"w.ovl.<role>"` so it can run on its own stream.
///
/// Upstream: `dspark_layout.zig:115  pub fn sideRoles`.
#[must_use]
pub fn side_roles(cs: &[Call<'_>]) -> Vec<SideCall> {
    rename_roles(cs, "w.ovl.")
}

/// `cs` with every role [`side_role`] names renamed `prefix` ++ role.
///
/// Upstream: `dspark_layout.zig:120  pub fn renameRoles`.
#[must_use]
pub fn rename_roles(cs: &[Call<'_>], prefix: &str) -> Vec<SideCall> {
    cs.iter()
        .map(|c| SideCall {
            triton: c.triton,
            glue: c.glue,
            begin: c.begin,
            name: c.name.to_owned(),
            grid: c.grid,
            args: c
                .args
                .iter()
                .map(|x| SideNamed {
                    name: x.name.to_owned(),
                    arg: side_arg(&x.arg, prefix),
                })
                .collect(),
            side: c.side,
            fork: c.fork,
            join: c.join,
            mark: c.mark,
            wait: c.wait,
            defer_side: c.defer_side,
            defer_join: c.defer_join,
        })
        .collect()
}

/// A role [`side_roles`] renames.
///
/// Upstream: `dspark_layout.zig:131  pub fn sideRole`.
#[must_use]
pub fn side_role(role: &str) -> bool {
    scope_of(role) != Scope::Persistent && role != "w.taps"
}

fn side_arg(x: &Arg<'_>, prefix: &str) -> SideArg {
    match x {
        Arg::T(t) => SideArg::T(side_tensor(t, prefix)),
        Arg::OpaqueTable(t) => SideArg::OpaqueTable(side_tensor(t, prefix)),
        Arg::List(items) => SideArg::List(items.iter().map(|y| side_arg(y, prefix)).collect()),
        Arg::I(v) => SideArg::I(*v),
        Arg::F(v) => SideArg::F(*v),
        Arg::B(v) => SideArg::B(*v),
        Arg::None => SideArg::None,
    }
}

fn side_tensor(t: &Tensor<'_>, prefix: &str) -> SideTensor {
    let role = match t.role {
        Role::Weight(w) => SideRole::Weight(w.to_owned()),
        Role::Buf(r) if side_role(r) => SideRole::Buf(format!("{prefix}{r}")),
        Role::Buf(r) => SideRole::Buf(r.to_owned()),
        Role::Empty => SideRole::Empty,
    };
    SideTensor {
        role,
        dt: t.dt,
        shape: t.shape.to_vec(),
        stride: t.stride.to_vec(),
        offset: t.offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::Named;

    /// Port-added: ring rows and block indices follow the config.
    #[test]
    fn port_added_ring_rows_and_blocks() {
        let mut cfg = Config::default();
        assert_eq!(ring_rows(&cfg), 256);
        let mut out = [0u32; 4];
        assert_eq!(blocks(&cfg, &mut out), [40, 41, 42]);
        assert_eq!(out, [40, 41, 42, 0]);
        assert_eq!(blocks(&cfg, &mut out[..2]), [40, 41]);
        cfg.dspark_block = 128;
        cfg.window = 128;
        assert_eq!(ring_rows(&cfg), 256);
        cfg.dspark_block = 129;
        assert_eq!(ring_rows(&cfg), 512);
        cfg.layers = 7;
        cfg.mtp_layers = 1;
        assert_eq!(blocks(&cfg, &mut out), [7]);
    }

    /// Port-added: side roles rename window/layer buffers (including lists
    /// and opaque tables), keep persistent roles, `"w.taps"`, weights and
    /// scalars, and preserve every call flag.
    #[test]
    fn port_added_side_roles_rename_only_scratch_roles() {
        const SHAPE: [i64; 2] = [2, 3];
        const STRIDE: [i64; 2] = [3, 1];
        fn tensor<'a>(role: Role<'a>) -> Tensor<'a> {
            Tensor {
                role,
                dt: Dt::Bf16,
                shape: &SHAPE,
                stride: &STRIDE,
                offset: 16,
            }
        }
        let weight = Tensor {
            role: Role::Weight("L1.w"),
            dt: Dt::Bf16,
            shape: &SHAPE,
            stride: &STRIDE,
            offset: 0,
        };
        let persistent = tensor(Role::Buf("s.L1.ring.v"));
        let taps = tensor(Role::Buf("w.taps"));
        let scratch = tensor(Role::Buf("L.ds.mp"));
        let empty = Tensor {
            role: Role::Empty,
            dt: Dt::I32,
            shape: &SHAPE,
            stride: &STRIDE,
            offset: 8,
        };
        let inner = [Arg::T(persistent), Arg::T(taps)];
        let args = [
            Named {
                name: "W",
                arg: Arg::T(weight),
            },
            Named {
                name: "SCRATCH",
                arg: Arg::T(scratch),
            },
            Named {
                name: "EMPTY",
                arg: Arg::T(empty),
            },
            Named {
                name: "OP",
                arg: Arg::OpaqueTable(scratch),
            },
            Named {
                name: "LIST",
                arg: Arg::List(&inner),
            },
            Named {
                name: "I",
                arg: Arg::I(7),
            },
            Named {
                name: "F",
                arg: Arg::F(0.5),
            },
            Named {
                name: "B",
                arg: Arg::B(true),
            },
            Named {
                name: "N",
                arg: Arg::None,
            },
        ];
        let call = Call {
            triton: true,
            glue: false,
            begin: Begin::Layer,
            name: "_probe",
            grid: [4, 1, 1],
            args: &args,
            side: true,
            fork: false,
            join: true,
            mark: 2,
            wait: 3,
            defer_side: true,
            defer_join: false,
        };
        assert!(side_role("L.ds.mp"));
        assert!(side_role("w.ds.mx"));
        assert!(!side_role("s.L1.ring.v"));
        assert!(!side_role("w.taps"));

        let got = side_roles(&[call]);
        assert_eq!(got.len(), 1);
        let c = &got[0];
        assert_eq!(c.name, "_probe");
        assert_eq!(c.grid, [4, 1, 1]);
        assert_eq!(c.begin, Begin::Layer);
        assert!(c.triton && c.side && c.join && c.defer_side);
        assert!(!c.glue && !c.fork && !c.defer_join);
        assert_eq!((c.mark, c.wait), (2, 3));
        assert_eq!(c.args.len(), args.len());
        assert_eq!(c.args[0].name, "W");
        assert_eq!(
            c.args[0].arg,
            SideArg::T(SideTensor {
                role: SideRole::Weight("L1.w".to_owned()),
                dt: Dt::Bf16,
                shape: vec![2, 3],
                stride: vec![3, 1],
                offset: 0,
            })
        );
        let SideArg::T(scratch_t) = &c.args[1].arg else {
            panic!("scratch is a tensor");
        };
        assert_eq!(scratch_t.role, SideRole::Buf("w.ovl.L.ds.mp".to_owned()));
        assert_eq!(scratch_t.offset, 16);
        let SideArg::T(empty_t) = &c.args[2].arg else {
            panic!("empty is a tensor");
        };
        assert_eq!(empty_t.role, SideRole::Empty);
        let SideArg::OpaqueTable(op_t) = &c.args[3].arg else {
            panic!("opaque table");
        };
        assert_eq!(op_t.role, SideRole::Buf("w.ovl.L.ds.mp".to_owned()));
        let SideArg::List(list) = &c.args[4].arg else {
            panic!("list");
        };
        assert_eq!(list.len(), 2);
        let SideArg::T(persist_t) = &list[0] else {
            panic!("persistent tensor");
        };
        assert_eq!(persist_t.role, SideRole::Buf("s.L1.ring.v".to_owned()));
        let SideArg::T(taps_t) = &list[1] else {
            panic!("taps tensor");
        };
        assert_eq!(taps_t.role, SideRole::Buf("w.taps".to_owned()));
        assert_eq!(c.args[5].arg, SideArg::I(7));
        assert_eq!(c.args[6].arg, SideArg::F(0.5));
        assert_eq!(c.args[7].arg, SideArg::B(true));
        assert_eq!(c.args[8].arg, SideArg::None);

        let renamed = rename_roles(&[call], "w.chk.");
        let SideArg::T(t) = &renamed[0].args[1].arg else {
            panic!("scratch tensor");
        };
        assert_eq!(t.role, SideRole::Buf("w.chk.L.ds.mp".to_owned()));
        let SideArg::T(t) = &renamed[0].args[0].arg else {
            panic!("weight tensor");
        };
        assert_eq!(t.role, SideRole::Weight("L1.w".to_owned()));
    }
}
