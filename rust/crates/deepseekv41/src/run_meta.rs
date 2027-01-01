//! Host-only metadata of the call runner (`run.zig`) and the AOT trace key
//! (`cuda/aot.zig`), both pure host hashing/metadata over `block_calls`.
//!
//! Upstream:
//! - `zig/src/families/deepseek_v41/run.zig:421` `lastTaps`,
//!   `:434` `missingIn` + `:448` `alignedOf`/`:452` `emptyTensor`,
//!   `:459` `Params`/`:468` `paramsOfSpecs`/`:485` `freeParams`,
//!   `:492` `programKey`/`:509` `named`/`:514` `hashArg`
//! - `zig/src/cuda/aot.zig:240` `Trace.key` + `:257` `class`
//! - mirroring the unported host walk `aot_needs_test.zig:91`
//!   ("aot guard: a program's key is its lookups' as `find` tells them
//!   apart, the trace's the same")
//!
//! Labelled adaptations:
//! - `Params` owns its name lists (`HashMap<String, Vec<String>>`) so no
//!   allocator or `freeParams` is needed; insertion order only matters for
//!   iteration, never for lookups in `programKey`.
//! - `missingIn` takes the variant slice (`&[KernelJson]`) instead of a live
//!   `cuda.aot.Set` (which owns loaded cubins) and uses
//!   `aot_host::find_variant`; an owned/borrowed name `&str` is returned
//!   directly.
//! - `hashArg` writes Zig's native-endian bytes through `to_ne_bytes` and
//!   spells the active-tag backing integer out explicitly (union field order
//!   0..6). `emptyTensor` uses wrapping multiplication as the existing
//!   `aot_host::variants_base_address`.
//! - `Trace.key`/`class` work over `aot_host::{AotArg, ArgValue, AotConst}`
//!   (the same descriptors `triton_call` splits into); no trace file, stderr
//!   or cubin is touched.
//! - Process-env readers `guardOn`/`syncEach` (`run.zig:531`/`:538`) and the
//!   executor (`issue`/`window*`/`timedWindow`, `Runner`) stay device/runtime
//!   gaps.

use std::collections::HashMap;

use tensorfold_cuda::aot::KernelJson;

use crate::aot_host::{AotArg, AotConst, ArgValue, find_variant};
use crate::block_calls::{Arg, Call, Dt, Role, Tensor};
use crate::triton_call::{self, Address, Error as SplitError};
use tensorfold_core::wyhash::Wyhash;

/// Each Triton function's runtime parameter names over its variants
/// (`run.zig:459  pub const Params`).
pub type Params = HashMap<String, Vec<String>>;

/// The last call of `cs` with a `"w.taps"` tensor argument; `None` when none
/// does (`run.zig:421  pub fn lastTaps`).
#[must_use]
pub fn last_taps(cs: &[Call<'_>]) -> Option<usize> {
    let mut at = None;
    for (i, c) in cs.iter().enumerate() {
        for x in c.args {
            if let Arg::T(t) = x.arg {
                if matches!(t.role, Role::Buf("w.taps")) {
                    at = Some(i);
                }
            }
        }
    }
    at
}

/// A tensor's address with its role's base 16-aligned (aot-needs' rule); an
/// empty tensor or role is 0 (tensorAddr's) (`run.zig:448  fn alignedOf`).
fn aligned_of(t: Tensor<'_>) -> Result<u64, SplitError> {
    if empty_tensor(&t) {
        Ok(0)
    } else {
        let off = u64::try_from(t.offset).map_err(|_| SplitError::Address)?;
        Ok((1 << 20) + off)
    }
}

struct AlignedAddress;

impl Address for AlignedAddress {
    fn of(&self, t: Tensor<'_>) -> Result<u64, SplitError> {
        aligned_of(t)
    }
}

/// Whether a tensor has no elements or an empty role
/// (`run.zig:452  fn emptyTensor`).
fn empty_tensor(t: &Tensor<'_>) -> bool {
    let mut numel: i64 = 1;
    for n in t.shape {
        numel = numel.wrapping_mul(*n);
    }
    numel == 0 || matches!(t.role, Role::Empty)
}

/// The first Triton call of `cs` that `specs` has no variant for, every
/// role's base 16-aligned (`run.zig:434  pub fn missingIn`).
#[must_use]
pub fn missing_in<'a>(cs: &'a [Call<'a>], specs: &[KernelJson]) -> Option<&'a str> {
    for c in cs {
        if !c.triton {
            continue;
        }
        let mine: Vec<&KernelJson> = specs.iter().filter(|s| s.function == c.name).collect();
        let Ok(sp) = triton_call::split(c, &mine, &AlignedAddress) else {
            return Some(c.name);
        };
        if find_variant(specs, c.name, &sp.args, &sp.consts).is_none() {
            return Some(c.name);
        }
    }
    None
}

/// `run.zig:509  fn named`: whether `name` is in the runtime parameter list.
fn named(ps: &[String], name: &str) -> bool {
    ps.iter().any(|p| p == name)
}

/// Each Triton function's runtime parameter names over its variants
/// (`run.zig:468  pub fn paramsOfSpecs`).
#[must_use]
pub fn params_of_specs(specs: &[KernelJson]) -> Params {
    let mut lists: Vec<(String, Vec<String>)> = Vec::new();
    for sp in specs {
        let idx = match lists.iter().position(|(k, _)| *k == sp.function) {
            Some(i) => i,
            None => {
                lists.push((sp.function.clone(), Vec::new()));
                lists.len() - 1
            }
        };
        for q in &sp.params {
            if !named(&lists[idx].1, &q.name) {
                lists[idx].1.push(q.name.clone());
            }
        }
    }
    lists.into_iter().collect()
}

/// `@tagName(t.dt)` in `block_calls.Dt` declaration order.
fn dt_tag_name(dt: Dt) -> &'static str {
    match dt {
        Dt::Bf16 => "bf16",
        Dt::F16 => "f16",
        Dt::F32 => "f32",
        Dt::F64 => "f64",
        Dt::I8 => "i8",
        Dt::U8 => "u8",
        Dt::I16 => "i16",
        Dt::I32 => "i32",
        Dt::I64 => "i64",
        Dt::Bool => "bool",
    }
}

/// `run.zig:514  fn hashArg`.
fn hash_arg(h: &mut Wyhash, x: Arg<'_>) {
    // `@backingInt(std.meta.activeTag(x))`: Arg's union fields in declaration
    // order (t=0, i=1, f=2, b=3, none=4, list=5, opaque_table=6).
    let tag: u8 = match x {
        Arg::T(_) => 0,
        Arg::I(_) => 1,
        Arg::F(_) => 2,
        Arg::B(_) => 3,
        Arg::None => 4,
        Arg::List(_) => 5,
        Arg::OpaqueTable(_) => 6,
    };
    h.update(&[tag]);
    match x {
        Arg::T(t) | Arg::OpaqueTable(t) => {
            h.update(dt_tag_name(t.dt).as_bytes());
            h.update(&[u8::from(empty_tensor(&t)), u8::from(t.offset % 16 == 0)]);
        }
        Arg::I(v) => h.update(&v.to_ne_bytes()),
        Arg::F(v) => h.update(&v.to_ne_bytes()),
        Arg::B(v) => h.update(&[u8::from(v)]),
        Arg::None => {}
        Arg::List(items) => {
            for y in items {
                hash_arg(h, *y);
            }
        }
    }
}

/// A program's Triton lookups hashed as `find` tells them apart (launch ints
/// by class, tensors by dtype and alignment) (`run.zig:492  pub fn
/// programKey`).
#[must_use]
pub fn program_key(cs: &[Call<'_>], params: &Params) -> u64 {
    let mut h = Wyhash::init(0x5d41);
    for c in cs {
        if !c.triton {
            continue;
        }
        h.update(c.name.as_bytes());
        let empty: [String; 0] = [];
        let ps = params.get(c.name).map_or(&empty[..], Vec::as_slice);
        for x in c.args {
            h.update(x.name.as_bytes());
            if let (Arg::I(v), true) = (x.arg, named(ps, x.name)) {
                let class = [
                    u8::from(v == 1),
                    u8::from(v % 16 == 0),
                    u8::from(i32::try_from(v).is_ok()),
                ];
                h.update(&class);
            } else {
                hash_arg(&mut h, x.arg);
            }
        }
        h.update(b"|");
    }
    h.final_()
}

/// `cuda/aot.zig:257  fn class`: what `matches` tells apart in an argument.
fn trace_class(a: &AotArg<'_>) -> &'static str {
    match a.value {
        ArgValue::I32(x) => {
            if x == 1 {
                "1"
            } else if x % 16 == 0 {
                "div16"
            } else {
                "int"
            }
        }
        ArgValue::Ptr { addr, .. } => {
            if addr % 16 == 0 {
                "ptr/16"
            } else {
                "ptr"
            }
        }
        ArgValue::F32(_) => "fp32",
        ArgValue::U64(x) => {
            if x % 16 == 0 {
                "u64/16"
            } else {
                "u64"
            }
        }
    }
}

/// The key's hash: what `matches` tells apart, nothing else (equal keys pick
/// the same variant) (`cuda/aot.zig:240  Trace.key`).
#[must_use]
pub fn trace_key(function: &str, args: &[AotArg<'_>], consts: &[AotConst<'_>]) -> u64 {
    let mut h = Wyhash::init(0);
    h.update(function.as_bytes());
    for a in args {
        h.update(a.name.as_bytes());
        h.update(trace_class(a).as_bytes());
        if let ArgValue::Ptr { ty, .. } = a.value {
            h.update(ty.as_bytes());
        }
    }
    for c in consts {
        h.update(c.name.as_bytes());
        if let Some(x) = c.int {
            h.update(&x.to_ne_bytes());
        }
        if let Some(x) = c.f32 {
            h.update(&x.to_bits().to_ne_bytes());
        }
        h.update(b"|");
    }
    h.final_()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_host::{ci, int, ptr};
    use crate::block_calls::{Named, Tensor};

    fn guard_specs() -> Vec<KernelJson> {
        crate::aot_host::parse_specs(
            r#"{"kernels": [
              {"fn": "_k", "hash": "h", "name": "_k", "num_warps": 4,
               "params": [{"name": "X", "type": "*bf16", "div16": true, "nospec": false},
                          {"name": "N", "type": "i32", "div16": true, "nospec": false}]}
            ]}"#,
        )
        .unwrap()
    }

    /// Mirrors `aot_needs_test.zig:91  test "aot guard: a program's key is
    /// its lookups' as find tells them apart, the trace's the same"`.
    #[test]
    fn aot_guard_program_key_and_trace_key_match_upstream_walk() {
        let specs = guard_specs();
        let ps = params_of_specs(&specs);
        assert_eq!(ps.get("_k").unwrap(), &["X".to_string(), "N".to_string()]);
        let t = Tensor {
            role: Role::Buf("w.x"),
            dt: Dt::Bf16,
            shape: &[4],
            stride: &[1],
            offset: 0,
        };
        let mut u = t;
        u.role = Role::Buf("w.y");
        u.offset = 4096;
        let of = |p: &Params, x: Tensor<'_>, n: i64, b: i64| -> u64 {
            let args = [
                Named {
                    name: "X",
                    arg: Arg::T(x),
                },
                Named {
                    name: "N",
                    arg: Arg::I(n),
                },
                Named {
                    name: "B",
                    arg: Arg::I(b),
                },
            ];
            let ext = Call {
                triton: false,
                name: "ext.f",
                ..Call::default()
            };
            let k = Call {
                triton: true,
                name: "_k",
                args: &args,
                ..Call::default()
            };
            program_key(&[ext, k], p)
        };
        // not where a tensor lives (its role's base is taken 16-aligned); a
        // launch int's class, a constexpr's value
        assert_eq!(of(&ps, t, 32, 64), of(&ps, u, 48, 64));
        assert_ne!(of(&ps, t, 32, 64), of(&ps, t, 33, 64));
        assert_ne!(of(&ps, t, 32, 64), of(&ps, t, 1, 64));
        assert_ne!(of(&ps, t, 32, 64), of(&ps, t, 32, 128));
        assert_ne!(of(&ps, t, 32, 64), of(&ps, t, 1 << 40, 64));
        assert_ne!(of(&ps, t, 32, 64), program_key(&[], &ps));
        // the trace's key: an int's class, a pointer's dtype and alignment,
        // the constexprs
        let tk = |n: i32, addr: u64| -> u64 {
            trace_key(
                "_k",
                &[ptr("X", "*bf16", addr), int("N", n)],
                &[ci("B", 64)],
            )
        };
        assert_eq!(tk(32, 0x1000), tk(48, 0x2000));
        assert_ne!(tk(32, 0x1000), tk(33, 0x1000));
        assert_ne!(tk(32, 0x1000), tk(1, 0x1000));
        assert_ne!(tk(32, 0x1000), tk(32, 0x1008));
    }

    /// Port-added: `run.zig:421 lastTaps` keeps the last call with a direct
    /// `w.taps` buffer tensor (not opaque tables or other roles).
    #[test]
    fn last_taps_finds_the_last_direct_taps_tensor_argument() {
        let taps = Tensor {
            role: Role::Buf("w.taps"),
            dt: Dt::F32,
            shape: &[4],
            stride: &[1],
            offset: 0,
        };
        let other = Tensor {
            role: Role::Buf("w.x"),
            dt: Dt::F32,
            shape: &[4],
            stride: &[1],
            offset: 0,
        };
        let a1 = [Named {
            name: "t",
            arg: Arg::T(taps),
        }];
        let a2 = [Named {
            name: "t",
            arg: Arg::OpaqueTable(taps),
        }];
        let a3 = [Named {
            name: "t",
            arg: Arg::T(other),
        }];
        assert_eq!(last_taps(&[]), None);
        let c0 = Call {
            name: "c0",
            args: &a3,
            ..Call::default()
        };
        let c1 = Call {
            name: "c1",
            args: &a1,
            ..Call::default()
        };
        let c2 = Call {
            name: "c2",
            args: &a2,
            ..Call::default()
        };
        assert_eq!(last_taps(&[c0, c1, c2]), Some(1));
        assert_eq!(last_taps(&[c0, c2]), None);
    }

    /// Port-added: `run.zig:434 missingIn` reports a missing variant or a
    /// failed split by call name, and skips non-Triton calls.
    #[test]
    fn missing_in_reports_first_unmatched_triton_call() {
        let specs = guard_specs();
        let t = Tensor {
            role: Role::Buf("w.x"),
            dt: Dt::Bf16,
            shape: &[4],
            stride: &[1],
            offset: 0,
        };
        let args = [
            Named {
                name: "X",
                arg: Arg::T(t),
            },
            Named {
                name: "N",
                arg: Arg::I(32),
            },
        ];
        let glue = Call {
            triton: false,
            name: "_k",
            args: &[],
            ..Call::default()
        };
        let ok = Call {
            triton: true,
            name: "_k",
            args: &args,
            ..Call::default()
        };
        assert_eq!(missing_in(&[glue, ok], &specs), None);
        let absent = Call {
            triton: true,
            name: "_absent",
            args: &[],
            ..Call::default()
        };
        assert_eq!(missing_in(&[ok, absent], &specs), Some("_absent"));
        let list = [Arg::List(&[])];
        let bad = [Named {
            name: "L",
            arg: list[0],
        }];
        let unsplit = Call {
            triton: true,
            name: "_k",
            args: &bad,
            ..Call::default()
        };
        assert_eq!(missing_in(&[unsplit], &specs), Some("_k"));
        assert_eq!(aligned_of(t), Ok(1 << 20));
        let empty = Tensor { shape: &[0], ..t };
        assert_eq!(aligned_of(empty), Ok(0));
        let empty_role = Tensor {
            role: Role::Empty,
            ..t
        };
        assert_eq!(aligned_of(empty_role), Ok(0));
    }
}
