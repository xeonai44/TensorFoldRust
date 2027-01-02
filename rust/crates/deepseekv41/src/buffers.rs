//! The buffer plan: every role a window's calls name, sized by its largest
//! view, over every row bucket.
//!
//! Port of `zig/src/families/deepseek_v41/buffers.zig` (89 lines).

use std::collections::{BTreeMap, BTreeSet};

use crate::block_calls::{Arg, Call, Dt, Role, Tensor};

/// The module's refusal (upstream's error set; allocation failure only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OutOfMemory")
    }
}

impl std::error::Error for Error {}

/// Upstream: `buffers.zig:5  pub const Scope`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Persistent,
    Window,
    Layer,
}

impl Scope {
    fn index(self) -> usize {
        match self {
            Scope::Persistent => 0,
            Scope::Window => 1,
            Scope::Layer => 2,
        }
    }
}

/// `"s."` own allocation; `"w."` / `"L."` one arena
/// (`buffers.zig:7  scopeOf`).
#[must_use]
pub fn scope_of(role: &str) -> Scope {
    if role.starts_with("s.") {
        Scope::Persistent
    } else if role.starts_with("w.") {
        Scope::Window
    } else {
        Scope::Layer
    }
}

/// Upstream: `buffers.zig:13  dtSize`.
#[must_use]
pub fn dt_size(dt: Dt) -> u64 {
    match dt {
        Dt::Bool | Dt::I8 | Dt::U8 => 1,
        Dt::Bf16 | Dt::F16 | Dt::I16 => 2,
        Dt::F32 | Dt::I32 => 4,
        Dt::F64 | Dt::I64 => 8,
    }
}

/// Bytes from the role's first byte that a view reaches (0: an empty tensor)
/// (`buffers.zig:23  extent`).
///
/// # Errors
/// [`Error::OutOfMemory`] never in practice; kept for signature parity with
/// the allocations upstream's `Plan` performs.
pub fn extent(t: &Tensor<'_>) -> Result<u64, Error> {
    let mut last: i64 = 0;
    for (&n, &s) in t.shape.iter().zip(t.stride.iter()) {
        if n == 0 {
            return Ok(0);
        }
        last = last
            .checked_add((n - 1).saturating_mul(s))
            .ok_or(Error::OutOfMemory)?;
    }
    Ok(t.offset as u64 + (last as u64 + 1) * dt_size(t.dt))
}

/// Upstream: `buffers.zig:74  pub const Totals`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub roles: [usize; 3],
    pub bytes: [u64; 3],
}

/// Upstream: `buffers.zig:33  pub const Plan`.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub sizes: BTreeMap<String, u64>,
    /// The weights the programs read by name (`forms_inplace.zig` leaves
    /// those in place).
    pub weights: BTreeSet<String>,
}

impl Plan {
    fn note(&mut self, x: &Arg<'_>) -> Result<(), Error> {
        match x {
            Arg::List(items) => {
                for y in *items {
                    self.note(y)?;
                }
            }
            Arg::T(t) | Arg::OpaqueTable(t) => match t.role {
                Role::Buf(r) => {
                    let n = extent(t)?;
                    if n == 0 {
                        return Ok(());
                    }
                    let slot = self.sizes.entry(r.to_owned()).or_insert(0);
                    *slot = (*slot).max(n);
                }
                Role::Weight(w) => {
                    self.weights.insert(w.to_owned());
                }
                Role::Empty => {}
            },
            _ => {}
        }
        Ok(())
    }

    /// Takes every role of `cs` into the plan (call once a row bucket)
    /// (`buffers.zig:69  Plan.add`).
    ///
    /// # Errors
    /// [`Error::OutOfMemory`] on allocation failure (infallible in Rust).
    pub fn add(&mut self, cs: &[Call<'_>]) -> Result<(), Error> {
        for c in cs {
            for x in c.args {
                self.note(&x.arg)?;
            }
        }
        Ok(())
    }

    fn note_owned(&mut self, x: &crate::block_window::OArg) -> Result<(), Error> {
        use crate::block_window::{OArg, ORole};
        match x {
            OArg::List(items) => {
                for y in items {
                    self.note_owned(y)?;
                }
            }
            OArg::T(t) | OArg::OpaqueTable(t) => match &t.role {
                ORole::Buf(r) => {
                    let mut last: i64 = 0;
                    for (&n, &s) in t.shape.iter().zip(t.stride.iter()) {
                        if n == 0 {
                            return Ok(());
                        }
                        last = last
                            .checked_add((n - 1).saturating_mul(s))
                            .ok_or(Error::OutOfMemory)?;
                    }
                    let n = t.offset as u64 + (last as u64 + 1) * dt_size(t.dt);
                    if n == 0 {
                        return Ok(());
                    }
                    let slot = self.sizes.entry(r.clone()).or_insert(0);
                    *slot = (*slot).max(n);
                }
                ORole::Weight(w) => {
                    self.weights.insert(w.clone());
                }
                ORole::Empty => {}
            },
            _ => {}
        }
        Ok(())
    }

    /// Takes every role of owned calls into the plan (`buffers.zig:69
    /// Plan.add`, owned-call mirror for the merged emitter seam).
    ///
    /// # Errors
    /// [`Error::OutOfMemory`] on allocation failure (infallible in Rust).
    pub fn add_owned(&mut self, cs: &[crate::block_window::OCall]) -> Result<(), Error> {
        for c in cs {
            for x in &c.args {
                self.note_owned(&x.arg)?;
            }
        }
        Ok(())
    }

    /// Bytes by scope, each role rounded up to 256 (its place in the arena or
    /// its own allocation) (`buffers.zig:78  Plan.totals`).
    #[must_use]
    pub fn totals(&self) -> Totals {
        let mut t = Totals::default();
        for (k, v) in &self.sizes {
            let s = scope_of(k).index();
            t.roles[s] += 1;
            t.bytes[s] += v.div_ceil(256) * 256;
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: buffers.zig:84 "extent: a view's reach from the role's first
    /// byte".
    #[test]
    fn extent_a_views_reach_from_the_roles_first_byte() {
        let t = Tensor {
            role: Role::Buf("w.x"),
            dt: Dt::Bf16,
            shape: &[3, 4096],
            stride: &[16_384, 1],
            offset: 8192,
        };
        assert_eq!(extent(&t).unwrap(), 8192 + (2 * 16_384 + 4095 + 1) * 2);
        let e = Tensor {
            role: Role::Buf("w.x"),
            dt: Dt::F32,
            shape: &[0],
            stride: &[1],
            offset: 0,
        };
        assert_eq!(extent(&e).unwrap(), 0);
    }

    /// Port-added: scopes, element sizes and totals round each role up to 256.
    #[test]
    fn port_added_scopes_sizes_and_totals() {
        assert_eq!(scope_of("s.x"), Scope::Persistent);
        assert_eq!(scope_of("w.x"), Scope::Window);
        assert_eq!(scope_of("L3.x"), Scope::Layer);
        assert_eq!(dt_size(Dt::Bool), 1);
        assert_eq!(dt_size(Dt::Bf16), 2);
        assert_eq!(dt_size(Dt::F32), 4);
        assert_eq!(dt_size(Dt::I64), 8);
        let mut plan = Plan::default();
        plan.sizes.insert("s.x".to_owned(), 1);
        plan.sizes.insert("w.y".to_owned(), 300);
        plan.sizes.insert("L.z".to_owned(), 0);
        let totals = plan.totals();
        assert_eq!(totals.roles, [1, 1, 1]);
        assert_eq!(totals.bytes, [256, 512, 0]);
    }
}
