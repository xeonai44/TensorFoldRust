//! Row mode's program: a decode window's CSA2 steps rewritten to read
//! positions and slots from the row table.
//!
//! Port of `zig/src/families/deepseek_v41/rowmode.zig` (229 lines). The
//! call-tree types are owned mirrors of [`crate::block_calls`]'s borrowed
//! ones: transformed calls allocate their shapes and strides, so each call
//! owns its arguments.

use std::collections::HashMap;

use crate::block_calls::{Begin, Dt};
use crate::rowtab::{self, Col};

/// The row-mode refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnknownRowsCall,
    NoPool,
    UnionInRows,
    BadCall,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnknownRowsCall => "UnknownRowsCall",
            Error::NoPool => "NoPool",
            Error::UnionInRows => "UnionInRows",
            Error::BadCall => "BadCall",
        })
    }
}

impl std::error::Error for Error {}

/// The row table's role name (upstream `rowmode.zig:11  pub const table_role`).
pub const TABLE_ROLE: &str = "s.rows.tab";

/// A tensor's bytes location in a row-mode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role<'a> {
    Weight(&'a str),
    Buf(&'a str),
    Empty,
}

/// One tensor argument (owned shape and stride).
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor<'a> {
    pub role: Role<'a>,
    pub dt: Dt,
    pub shape: Vec<i64>,
    pub stride: Vec<i64>,
    pub offset: i64,
}

/// One launch argument.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg<'a> {
    T(Tensor<'a>),
    I(i64),
    F(f64),
    B(bool),
    None,
    List(Vec<Arg<'a>>),
    OpaqueTable(Tensor<'a>),
}

/// A named argument.
#[derive(Clone, Debug, PartialEq)]
pub struct Named<'a> {
    pub name: &'a str,
    pub arg: Arg<'a>,
}

/// One launch as the forward issues it, with owned argument storage.
#[derive(Clone, Debug, PartialEq)]
pub struct Call<'a> {
    pub triton: bool,
    pub glue: bool,
    pub begin: Begin,
    pub name: &'a str,
    pub grid: [i64; 3],
    pub args: Vec<Named<'a>>,
    pub side: bool,
    pub fork: bool,
    pub join: bool,
    pub mark: u8,
    pub wait: u8,
    pub defer_side: bool,
    pub defer_join: bool,
}

impl<'a> Call<'a> {
    /// A call with only its flags, name and arguments set (the rest default).
    pub fn new(triton: bool, glue: bool, name: &'a str, args: Vec<Named<'a>>) -> Call<'a> {
        Call {
            triton,
            glue,
            begin: Begin::None,
            name,
            grid: [1, 1, 1],
            args,
            side: false,
            fork: false,
            join: false,
            mark: 0,
            wait: 0,
            defer_side: false,
            defer_join: false,
        }
    }
}

/// Upstream: `rowmode.zig:15  pub const Spec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    /// stacked slots
    pub slots: u32,
    /// the row table's columns hold this many rows
    pub rmax: u32,
    /// pages a slot's table holds (the stacked tables' row stride)
    pub pts: i64,
}

/// A row block of the program: rows [a, a + n).
///
/// Upstream: `rowmode.zig:27  const Block`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    a: i64,
    n: i64,
}

/// Upstream: `rowmode.zig:30  pub const Rewriter`.
pub struct Rewriter<'a> {
    pub s: Spec,
    /// rows of the program (the bucket)
    pub r: i64,
    /// backend._blocked's row blocks by their position role
    blocks: HashMap<&'a str, Block>,
}

impl<'a> Rewriter<'a> {
    fn col(&self, c: Col) -> Arg<'a> {
        self.col_of(c, Block { a: 0, n: self.r })
    }

    /// Rows [b.a, b.a + b.n) of column `c` (`rowmode.zig:39  fn colOf`).
    fn col_of(&self, c: Col, b: Block) -> Arg<'a> {
        Arg::T(Tensor {
            role: Role::Buf(TABLE_ROLE),
            dt: Dt::I64,
            shape: vec![b.n],
            stride: vec![1],
            offset: rowtab::col_offset(c, self.s.rmax) as i64 + 8 * b.a,
        })
    }

    /// The rows a call's POS names: a row block's, else the program's
    /// (`rowmode.zig:44  fn rowsOf`).
    fn rows_of(&self, args: &[Named<'a>]) -> Block {
        let Some(p) = find(args, "POS") else {
            return Block { a: 0, n: self.r };
        };
        let role = match &args[p].arg {
            Arg::T(t) => match t.role {
                Role::Buf(b) => Some(b),
                _ => None,
            },
            _ => None,
        };
        let Some(role) = role else {
            return Block { a: 0, n: self.r };
        };
        self.blocks
            .get(role)
            .copied()
            .unwrap_or(Block { a: 0, n: self.r })
    }

    /// A stacked role's tensor as the row program sees it: S x the rows
    /// (rings), [S, cols] (carries, page tables) (`rowmode.zig:61  fn stacked`).
    fn stacked(&self, t: &Tensor<'a>) -> Result<Tensor<'a>, Error> {
        let Role::Buf(b) = t.role else {
            return Ok(t.clone());
        };
        let slots = i64::from(self.s.slots);
        let mut x = t.clone();
        if is_ring(b) || is_carry(b) {
            if t.offset != 0 || t.shape.len() != 2 {
                return Err(Error::BadCall);
            }
            if is_ring(b) {
                x.shape = vec![slots * t.shape[0], t.shape[1]];
            } else {
                x.shape = vec![slots, t.shape[1]];
                x.stride = vec![t.shape[1], 1];
            }
            return Ok(x);
        }
        if is_table(b) {
            if t.offset != 0 || t.shape.len() != 1 || t.shape[0] != self.s.pts {
                return Err(Error::BadCall);
            }
            x.shape = vec![slots, self.s.pts];
            x.stride = vec![self.s.pts, 1];
            return Ok(x);
        }
        Ok(t.clone())
    }

    fn arg(&self, x: &Arg<'a>) -> Result<Arg<'a>, Error> {
        match x {
            Arg::T(t) => Ok(Arg::T(self.stacked(t)?)),
            other => Ok(other.clone()),
        }
    }

    /// One call in row mode (a fresh Call; the input is not changed).
    ///
    /// Upstream: `rowmode.zig:87  pub fn call`.
    ///
    /// # Errors
    /// [`Error::BadCall`], [`Error::UnionInRows`] or
    /// [`Error::UnknownRowsCall`] for a call the row program cannot express.
    pub fn call(&mut self, c: &Call<'a>) -> Result<Call<'a>, Error> {
        let mut args = Vec::with_capacity(c.args.len());
        for x in &c.args {
            args.push(Named {
                name: x.name,
                arg: self.arg(&x.arg)?,
            });
        }
        let mut out = c.clone();
        out.args = args;
        if c.glue {
            if c.name == "glue.kx_union" {
                return Err(Error::UnionInRows);
            }
            if c.name == "glue.block_pos" {
                // [position role, start + a, a, rows]: the block's rows of the
                // table from here on
                if out.args.len() != 4 {
                    return Err(Error::BadCall);
                }
                let role = match &out.args[0].arg {
                    Arg::T(t) => match t.role {
                        Role::Buf(b) => b,
                        _ => return Err(Error::BadCall),
                    },
                    _ => return Err(Error::BadCall),
                };
                let (Arg::I(a), Arg::I(n)) = (&out.args[2].arg, &out.args[3].arg) else {
                    return Err(Error::BadCall);
                };
                let b = Block { a: *a, n: *n };
                if b.a < 0 || b.n < 1 || b.a + b.n > self.r {
                    return Err(Error::BadCall);
                }
                self.blocks.insert(role, b);
            }
            if c.name == "glue.counts" {
                // [sel, counts, positions int64 [R], ratio]: each row's own position
                if out.args.len() != 4 {
                    return Err(Error::BadCall);
                }
                out.args[2].arg = self.col(Col::Pos);
            }
            return Ok(out);
        }
        if c.triton {
            return self.triton(out);
        }
        if c.name == "tf_dsv41_kv_glue_v1.norm_store" {
            if out.args.len() != 15 {
                return Err(Error::BadCall);
            }
            out.args[5].arg = self.col(Col::Pos);
            out.args[6].arg = self.col(Col::Wslot);
            out.args[14].arg = Arg::B(true);
            return Ok(out);
        }
        if c.name == "tf_dsv41_attn_cuda_v1.attn" {
            if out.args.len() < 23 {
                return Err(Error::BadCall);
            }
            out.args[9].arg = self.col(Col::Pos);
            out.args[10].arg = self.col(Col::Rslot);
            let pt_on = is_tensor(&out.args[11].arg);
            out.args[21].arg = Arg::I(if pt_on { self.s.pts } else { 0 });
            return Ok(out);
        }
        if c.name == "tf_dsv41_attn_cuda_v1.topk" || c.name == "tf_dsv41_topk_b_v1.topk" {
            if out.args.len() < 22 {
                return Err(Error::BadCall);
            }
            out.args[17].arg = self.col(Col::Pos);
            return Ok(out);
        }
        Ok(out)
    }

    /// `triton` (`rowmode.zig:146`).
    fn triton(&self, mut c: Call<'a>) -> Result<Call<'a>, Error> {
        let writes = c.name == "_kv_store" || c.name == "_pool_norm" || c.name == "_index_k";
        let reads = c.name == "_scores" || c.name == "_scores_b";
        if c.name == "_rope" {
            let p = find(&c.args, "POS").ok_or(Error::BadCall)?;
            c.args[p].arg = self.col(Col::Pos);
            return Ok(c);
        }
        let b = self.rows_of(&c.args);
        if c.name == "_dtopk" || c.name == "_dtopk_b" || c.name == "_block_keys" {
            // dtopk select / blocks and candidate blocks with rows on: q = POS[r]
            // (the scores are the row's already)
            let p = find(&c.args, "POS").ok_or(Error::BadCall)?;
            let r = find(&c.args, "ROWS").ok_or(Error::BadCall)?;
            if find(&c.args, "SL").is_some() {
                return Err(Error::UnknownRowsCall);
            }
            c.args[p].arg = self.col_of(Col::Pos, b);
            c.args[r].arg = Arg::B(true);
            return Ok(c);
        }
        if !writes && !reads {
            // a call with row knobs that is not one of the above: refused
            // rather than run with one slot's view
            for x in &c.args {
                if x.name == "ROWS" || x.name == "SL" {
                    return Err(Error::UnknownRowsCall);
                }
            }
            return Ok(c);
        }
        for x in &mut c.args {
            if x.name == "POS" {
                x.arg = self.col_of(Col::Pos, b);
            }
            if x.name == "SL" {
                x.arg = self.col_of(if writes { Col::Wslot } else { Col::Rslot }, b);
            }
            if x.name == "ROWS" {
                x.arg = Arg::B(true);
            }
        }
        if let Some(i) = find(&c.args, "PTS") {
            let pt = find(&c.args, "PT").ok_or(Error::BadCall)?;
            let on = is_tensor(&c.args[pt].arg);
            c.args[i].arg = Arg::I(if on { self.s.pts } else { 0 });
        }
        if c.name == "_pool_norm" {
            let split = match find(&c.args, "SPLIT") {
                Some(i) => matches!(c.args[i].arg, Arg::B(true)),
                None => false,
            };
            let prev = find(&c.args, "PREV").ok_or(Error::BadCall)?;
            c.args[prev].arg = self.col(Col::Prev);
            let off = find(&c.args, "OFF").ok_or(Error::BadCall)?;
            c.args[off].arg = Arg::I(if split { i64::from(self.s.slots) } else { 0 });
        }
        Ok(c)
    }
}

/// The row-mode program of `cs` (block.emit's window of R rows); `cs` is not
/// changed.
///
/// Upstream: `rowmode.zig:195  pub fn transform`.
///
/// # Errors
/// [`Error::NoPool`] when `s.pts` is not positive, or a call's refusal.
pub fn transform<'a>(cs: &[Call<'a>], r: u32, s: Spec) -> Result<Vec<Call<'a>>, Error> {
    if s.pts <= 0 {
        return Err(Error::NoPool);
    }
    let mut w = Rewriter {
        s,
        r: i64::from(r),
        blocks: HashMap::new(),
    };
    let mut out = Vec::with_capacity(cs.len());
    for c in cs {
        out.push(w.call(c)?);
    }
    Ok(out)
}

fn find(args: &[Named<'_>], name: &str) -> Option<usize> {
    args.iter().position(|x| x.name == name)
}

fn is_tensor(x: &Arg<'_>) -> bool {
    matches!(x, Arg::T(t) if t.role != Role::Empty)
}

/// "s.L<i>.swa.v" / ".s": a layer's SWA ring
///
/// Upstream: `rowmode.zig:212  pub fn isRing`.
#[must_use]
pub fn is_ring(b: &str) -> bool {
    b.starts_with("s.L") && (b.ends_with(".swa.v") || b.ends_with(".swa.s"))
}

/// "s.L<i>.carry": a ratio-2 kv source's carry
///
/// Upstream: `rowmode.zig:217  pub fn isCarry`.
#[must_use]
pub fn is_carry(b: &str) -> bool {
    b.starts_with("s.L") && b.ends_with(".carry")
}

/// "s.kv.pt" / "s.kv.ct": a slot's page table / split table
///
/// Upstream: `rowmode.zig:222  pub fn isTable`.
#[must_use]
pub fn is_table(b: &str) -> bool {
    b == "s.kv.pt" || b == "s.kv.ct"
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `rowmode.zig:225  test "rowmode: stacked roles by name"`.
    #[test]
    fn rowmode_stacked_roles_by_name() {
        assert!(is_ring("s.L7.swa.v") && is_ring("s.L7.swa.s") && !is_ring("s.L7.comp.v"));
        assert!(is_carry("s.L2.carry") && !is_carry("w.L2.comp"));
        assert!(is_table("s.kv.pt") && is_table("s.kv.ct") && !is_table("s.kv.comp.L2"));
    }

    /// Port-added: a transform rewrites positions and stacked roles and
    /// refuses a union in rows (upstream's only test covers the predicates).
    #[test]
    fn port_added_transform_rewrites_positions_and_stacks_ring() {
        let s = Spec {
            slots: 2,
            rmax: 64,
            pts: 128,
        };
        let args = vec![
            Named {
                name: "X",
                arg: Arg::T(Tensor {
                    role: Role::Buf("s.L0.swa.v"),
                    dt: Dt::Bf16,
                    shape: vec![8, 16],
                    stride: vec![16, 1],
                    offset: 0,
                }),
            },
            Named {
                name: "POS",
                arg: Arg::I(0),
            },
        ];
        let cs = vec![Call::new(true, false, "_scores", args)];
        let out = transform(&cs, 8, s).unwrap();
        assert_eq!(1, out.len());
        match &out[0].args[0].arg {
            Arg::T(t) => assert_eq!(vec![16, 16], t.shape),
            other => panic!("unexpected arg {other:?}"),
        }
        match &out[0].args[1].arg {
            Arg::T(t) => {
                assert_eq!(Role::Buf(TABLE_ROLE), t.role);
                assert_eq!(rowtab::col_offset(Col::Pos, 64) as i64, t.offset);
            }
            other => panic!("unexpected arg {other:?}"),
        }
        let union = vec![Call::new(false, true, "glue.kx_union", vec![])];
        assert_eq!(Err(Error::UnionInRows), transform(&union, 8, s));
        assert_eq!(
            Err(Error::NoPool),
            transform(&[], 8, Spec { pts: 0, ..s })
        );
    }
}
