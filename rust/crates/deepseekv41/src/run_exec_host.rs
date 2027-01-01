//! Pure-host execution-plan metadata of `zig/src/families/deepseek_v41/run.zig`
//! (543 lines):
//!
//! - `lastTaps` (`:421`): the last call carrying a `"w.taps"` buffer tensor.
//! - `alignedOf`/`emptyTensor` (`:448`, `:452`): a tensor's AOT-guard address
//!   and whether its role/shape is empty.
//! - `Params`/`paramsOfSpecs` (`:459`, `:468`): each Triton function's runtime
//!   parameter names over its variants, first occurrence order.
//! - `programKey`/`hashArg` (`:492`, `:514`): a program's Triton lookups as
//!   `cuda.aot.Set.find` tells them apart, byte-exact Zig `Wyhash` seed
//!   `0x5d41` through `tensorfold_core::wyhash`.
//! - `guardOn`/`syncEach` (`:531`, `:538`): `TF_DSV41_AOT_GUARD` (default
//!   true) and `TF_DSV41_SYNC_EACH` (default false), injected as raw text so
//!   tests need no process environment.
//!
//! Labelled adaptations and gaps:
//! - `paramsOfSpecs` takes a minimal host [`FunctionSpec`] (function name and
//!   parameter names) instead of `cuda.aot.Spec`; the GPU `cuda.aot.Set`
//!   `paramsOf` and `freeParams` are dropped (Rust owns the map).
//! - `missingIn` (`:434`) needs `triton_call.split` and the `cuda.aot.Set`; it
//!   stays with the unported call/AOT driver (concurrent `triton_call`/
//!   `aot_host` slice).
//! - `Runner::{bind,tensorAddr,issue,window,timedWindow}` and the CUDA driver,
//!   streams, events, kernels and timers stay device gaps.

use std::collections::HashMap;

use tensorfold_core::environment_read;
use tensorfold_core::wyhash::Wyhash;

use crate::block_calls::{Arg, Call, Dt, Role, Tensor};

/// A minimal AOT kernel parameter (upstream `cuda.aot.Spec.params[].name`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelParam<'a> {
    pub name: &'a str,
}

/// A minimal AOT kernel specification for [`params_of_specs`]: its Triton
/// function name and its runtime parameter list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionSpec<'a> {
    pub function: &'a str,
    pub params: &'a [KernelParam<'a>],
}

/// Each Triton function's runtime parameter names over its variants.
///
/// Upstream: `run.zig:459  pub const Params`.
pub type Params = HashMap<String, Vec<String>>;

/// The module's refusals (upstream `error.InvalidEnvironment`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The last call of `cs` with a `"w.taps"` tensor argument; `None` when none
/// does.
///
/// Upstream: `run.zig:421  pub fn lastTaps`.
#[must_use]
pub fn last_taps(cs: &[Call<'_>]) -> Option<usize> {
    let mut at = None;
    for (i, c) in cs.iter().enumerate() {
        for x in c.args {
            if let Arg::T(t) = x.arg {
                if t.role == Role::Buf("w.taps") {
                    at = Some(i);
                }
            }
        }
    }
    at
}

/// A tensor's address with its role's base 16-aligned (aot-needs' rule); an
/// empty tensor or role is 0 (`tensorAddr`'s). `None` when the offset is
/// negative (upstream's `@intCast` would trap).
///
/// Upstream: `run.zig:448  fn alignedOf`.
#[must_use]
pub fn aligned_of(t: &Tensor<'_>) -> Option<u64> {
    if empty_tensor(t) {
        return Some(0);
    }
    let offset = u64::try_from(t.offset).ok()?;
    offset.checked_add(1 << 20)
}

/// Whether a tensor has no elements (a zero shape dimension) or an empty role.
///
/// Upstream: `run.zig:452  fn emptyTensor`.
#[must_use]
pub fn empty_tensor(t: &Tensor<'_>) -> bool {
    let mut numel: i64 = 1;
    for &n in t.shape {
        numel = numel.saturating_mul(n);
    }
    numel == 0 || matches!(t.role, Role::Empty)
}

/// Each Triton function's runtime parameter names over its variants (deduped,
/// first occurrence order).
///
/// Upstream: `run.zig:468  pub fn paramsOfSpecs`.
#[must_use]
pub fn params_of_specs(specs: &[FunctionSpec<'_>]) -> Params {
    let mut lists: HashMap<&str, Vec<&str>> = HashMap::new();
    for sp in specs {
        let list = lists.entry(sp.function).or_default();
        for q in sp.params {
            if !list.contains(&q.name) {
                list.push(q.name);
            }
        }
    }
    lists
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.into_iter().map(str::to_owned).collect()))
        .collect()
}

fn named(ps: &[String], name: &str) -> bool {
    ps.iter().any(|p| p == name)
}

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

/// A program's Triton lookups hashed as `find` tells them apart (launch ints
/// by class, tensors by dtype and alignment).
///
/// Upstream: `run.zig:492  pub fn programKey`.
#[must_use]
pub fn program_key(cs: &[Call<'_>], params: &Params) -> u64 {
    let mut h = Wyhash::init(0x5d41);
    for c in cs {
        if !c.triton {
            continue;
        }
        h.update(c.name.as_bytes());
        let ps = params.get(c.name).map_or(&[][..], Vec::as_slice);
        for x in c.args {
            h.update(x.name.as_bytes());
            if let Arg::I(v) = x.arg {
                if named(ps, x.name) {
                    h.update(&[
                        u8::from(v == 1),
                        u8::from(v.rem_euclid(16) == 0),
                        u8::from(i32::try_from(v).is_ok()),
                    ]);
                    continue;
                }
            }
            hash_arg(&mut h, &x.arg);
        }
        h.update(b"|");
    }
    h.final_()
}

fn hash_arg(h: &mut Wyhash, x: &Arg<'_>) {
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
            h.update(&[
                u8::from(empty_tensor(t)),
                u8::from(t.offset.rem_euclid(16) == 0),
            ]);
        }
        Arg::I(v) => h.update(&v.to_le_bytes()),
        Arg::F(v) => h.update(&v.to_bits().to_le_bytes()),
        Arg::B(v) => h.update(&[u8::from(*v)]),
        Arg::None => {}
        Arg::List(items) => {
            for y in *items {
                hash_arg(h, y);
            }
        }
    }
}

/// `TF_DSV41_AOT_GUARD` (default true): a raw value read through the shared
/// environment rules.
///
/// Upstream: `run.zig:531  fn guardOn` (`sys.environment.read(bool, ...)`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for malformed text.
pub fn guard_on_from(raw: Option<&str>) -> Result<bool, Error> {
    environment_read::value::<bool>("TF_DSV41_AOT_GUARD", raw, true)
        .map_err(|_| Error::InvalidEnvironment)
}

/// `TF_DSV41_SYNC_EACH` (default false): a raw value read through the shared
/// environment rules.
///
/// Upstream: `run.zig:538  fn syncEach` (`sys.environment.read(bool, ...)`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for malformed text.
pub fn sync_each_from(raw: Option<&str>) -> Result<bool, Error> {
    environment_read::value::<bool>("TF_DSV41_SYNC_EACH", raw, false)
        .map_err(|_| Error::InvalidEnvironment)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor<'a>(
        role: Role<'a>,
        dt: Dt,
        shape: &'a [i64],
        stride: &'a [i64],
        offset: i64,
    ) -> Tensor<'a> {
        Tensor {
            role,
            dt,
            shape,
            stride,
            offset,
        }
    }

    /// Mirrors the host program-key half of `aot_needs_test.zig:91`
    /// "aot guard: a program's key is its lookups' as `find` tells them
    /// apart, the trace's the same". Labelled: the `aot.Trace.key` half
    /// (`:116-125`) belongs to the unported trace/AOT driver and stays out.
    #[test]
    fn aot_guard_program_key_distinguishes_lookups_as_find_does() {
        let pj = [KernelParam { name: "X" }, KernelParam { name: "N" }];
        let specs = [FunctionSpec {
            function: "_k",
            params: &pj,
        }];
        let ps = params_of_specs(&specs);
        assert_eq!(ps.get("_k").unwrap(), &vec!["X".to_owned(), "N".to_owned()]);
        let shape = [4i64];
        let stride = [1i64];
        let t = tensor(Role::Buf("w.x"), Dt::Bf16, &shape, &stride, 0);
        let mut u = t;
        u.role = Role::Buf("w.y");
        u.offset = 4096;

        let of = |x: Tensor<'_>, n: i64, b: i64| -> u64 {
            let args = [
                crate::block_calls::Named {
                    name: "X",
                    arg: Arg::T(x),
                },
                crate::block_calls::Named {
                    name: "N",
                    arg: Arg::I(n),
                },
                crate::block_calls::Named {
                    name: "B",
                    arg: Arg::I(b),
                },
            ];
            let calls = [
                Call {
                    triton: false,
                    name: "ext.f",
                    ..Call::default()
                },
                Call {
                    triton: true,
                    name: "_k",
                    args: &args,
                    ..Call::default()
                },
            ];
            program_key(&calls, &ps)
        };
        // not where a tensor lives (its role's base is taken 16-aligned); a
        // launch int's class, a constexpr's value
        assert_eq!(of(t, 32, 64), of(u, 48, 64));
        assert_ne!(of(t, 32, 64), of(t, 33, 64));
        assert_ne!(of(t, 32, 64), of(t, 1, 64));
        assert_ne!(of(t, 32, 64), of(t, 32, 128));
        assert_ne!(of(t, 32, 64), of(t, 1 << 40, 64));
        assert_ne!(of(t, 32, 64), program_key(&[], &ps));
    }

    /// Port-added: `lastTaps` selects the last call with a `"w.taps"` buffer
    /// tensor argument, ignoring weights, other buffers and nested lists
    /// (`run.zig:421`).
    #[test]
    fn port_added_last_taps_selects_the_last_taps_buffer_argument() {
        let shape = [4i64];
        let stride = [1i64];
        let other = [
            crate::block_calls::Named {
                name: "o",
                arg: Arg::T(tensor(Role::Buf("w.other"), Dt::Bf16, &shape, &stride, 0)),
            },
            crate::block_calls::Named {
                name: "w",
                arg: Arg::T(tensor(Role::Weight("w.taps"), Dt::Bf16, &shape, &stride, 0)),
            },
        ];
        let taps = [crate::block_calls::Named {
            name: "t",
            arg: Arg::T(tensor(Role::Buf("w.taps"), Dt::Bf16, &shape, &stride, 0)),
        }];
        let calls = [
            Call {
                name: "a",
                args: &other,
                ..Call::default()
            },
            Call {
                name: "b",
                args: &taps,
                ..Call::default()
            },
            Call {
                name: "c",
                args: &other,
                ..Call::default()
            },
        ];
        assert_eq!(last_taps(&calls), Some(1));
        assert_eq!(last_taps(&calls[..1]), None);
        assert_eq!(last_taps(&[]), None);
        let empty = [crate::block_calls::Named {
            name: "t",
            arg: Arg::T(tensor(Role::Empty, Dt::Bf16, &shape, &stride, 0)),
        }];
        let opaque = [crate::block_calls::Named {
            name: "t",
            arg: Arg::OpaqueTable(tensor(Role::Buf("w.taps"), Dt::Bf16, &shape, &stride, 0)),
        }];
        let tail = [
            Call {
                name: "d",
                args: &empty,
                ..Call::default()
            },
            Call {
                name: "e",
                args: &opaque,
                ..Call::default()
            },
        ];
        // only a `.t` tensor with role `.buf == "w.taps"` counts (`run.zig:423`)
        assert_eq!(last_taps(&tail), None);
    }

    /// Port-added: `paramsOfSpecs` merges variants, dedupes repeated parameter
    /// names and keeps first occurrence order; `alignedOf`/`emptyTensor` follow
    /// the AOT guard's rule (`run.zig:448`, `:468`).
    #[test]
    fn port_added_params_merge_and_aligned_addresses() {
        let first = [
            KernelParam { name: "X" },
            KernelParam { name: "N" },
            KernelParam { name: "X" },
        ];
        let second = [KernelParam { name: "M" }, KernelParam { name: "N" }];
        let specs = [
            FunctionSpec {
                function: "_k",
                params: &first,
            },
            FunctionSpec {
                function: "_k",
                params: &second,
            },
            FunctionSpec {
                function: "_j",
                params: &[],
            },
        ];
        let ps = params_of_specs(&specs);
        assert_eq!(
            ps.get("_k").unwrap(),
            &vec!["X".to_owned(), "N".to_owned(), "M".to_owned()]
        );
        assert!(ps.get("_j").unwrap().is_empty());

        let shape = [4i64];
        let stride = [1i64];
        let t = tensor(Role::Buf("w.x"), Dt::Bf16, &shape, &stride, 16);
        assert_eq!(aligned_of(&t), Some((1 << 20) + 16));
        let mut e = t;
        e.role = Role::Empty;
        assert!(empty_tensor(&e));
        assert_eq!(aligned_of(&e), Some(0));
        let empty_shape = [0i64];
        let z = tensor(Role::Buf("w.x"), Dt::F32, &empty_shape, &stride, 8);
        assert!(empty_tensor(&z));
        assert_eq!(aligned_of(&z), Some(0));
        let mut neg = t;
        neg.offset = -16;
        assert_eq!(aligned_of(&neg), None);
    }

    /// Port-added: the guard and sync-each readers accept unset, blank and the
    /// shared boolean words, and refuse garbage by name (`run.zig:531`, `:538`).
    #[test]
    fn port_added_guard_and_sync_env_readers() {
        assert_eq!(guard_on_from(None), Ok(true));
        assert_eq!(guard_on_from(Some("1")), Ok(true));
        assert_eq!(guard_on_from(Some("0")), Ok(false));
        assert_eq!(guard_on_from(Some(" ")), Ok(true));
        assert_eq!(sync_each_from(None), Ok(false));
        assert_eq!(sync_each_from(Some("1")), Ok(true));
        assert_eq!(sync_each_from(Some("0")), Ok(false));
        for raw in ["garbage", "2", "yes"] {
            assert_eq!(guard_on_from(Some(raw)), Err(Error::InvalidEnvironment));
            assert_eq!(sync_each_from(Some(raw)), Err(Error::InvalidEnvironment));
        }
    }
}
