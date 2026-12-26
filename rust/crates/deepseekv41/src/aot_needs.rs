//! `tf-dsv41 aot-needs SIGS OUT`: every Triton variant the served config can
//! launch, from the engine's own plan.
//!
//! Port of the host pure half of `zig/src/families/deepseek_v41/aot_needs.zig`
//! (590 lines) and its first two host tests
//! (`aot_needs_test.zig`): the launch-to-specialization reduction
//! ([`Needs::reduce`]) with [`Sigs`] parsing, and the served pool rule
//! ([`pool_from_env`], upstream `cuda_kv.zig:38 optionsFromEnv` +
//! `aot_needs.zig:193 poolFromEnv`). The emitter enumeration (`enumerate`,
//! `scan`, `prompts`, `images`, `main`), the AOT guard key test (`run.zig`
//! params, `cuda.aot.Trace`) and the emitter-dependent PF_4K test are not
//! portable until `block.emit` / `block_prefill` are ported.

use std::collections::HashMap;

use serde_json::Value;

use crate::block::Pool;
use crate::block_calls::{Arg, Call, Dt};
use crate::serve_knobs;

/// Upstream: `aot_needs.zig:14  pub const Param`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub constexpr: bool,
    pub nospec: bool,
    pub noalign: bool,
}

/// Upstream: `aot_needs.zig:15  pub const Fn`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fn {
    pub function: String,
    pub params: Vec<Param>,
}

/// Upstream: `aot_needs.zig:16  Sigs = std.json.ArrayHashMap([]Fn)`.
pub type Sigs = HashMap<String, Vec<Fn>>;

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoKernel,
    AmbiguousKernel,
    UnknownParam,
    UnsupportedArg,
    BadSigs,
    SplitNeedsTp,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoKernel => "NoKernel",
            Error::AmbiguousKernel => "AmbiguousKernel",
            Error::UnknownParam => "UnknownParam",
            Error::UnsupportedArg => "UnsupportedArg",
            Error::BadSigs => "BadSigs",
            Error::SplitNeedsTp => "SplitNeedsTp",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

/// Parse the sigs JSON document (`{"kernels": {name: [Fn]}}`), ignoring
/// unknown fields as upstream's `std.json.parseFromSlice` does
/// (`aot_needs.zig:536`).
///
/// # Errors
/// [`Error::BadSigs`] for malformed JSON or missing fields.
pub fn parse_sigs(text: &str) -> Result<Sigs, Error> {
    let doc: Value = serde_json::from_str(text).map_err(|_| Error::BadSigs)?;
    let kernels = doc
        .get("kernels")
        .and_then(Value::as_object)
        .ok_or(Error::BadSigs)?;
    let mut sigs = HashMap::with_capacity(kernels.len());
    for (name, list) in kernels {
        let arr = list.as_array().ok_or(Error::BadSigs)?;
        let mut fns = Vec::with_capacity(arr.len());
        for f in arr {
            let function = f
                .get("function")
                .and_then(Value::as_str)
                .ok_or(Error::BadSigs)?
                .to_owned();
            let params_arr = f
                .get("params")
                .and_then(Value::as_array)
                .ok_or(Error::BadSigs)?;
            let mut params = Vec::with_capacity(params_arr.len());
            for p in params_arr {
                let get_bool = |key: &str| -> Result<bool, Error> {
                    p.get(key)
                        .and_then(Value::as_bool)
                        .ok_or(Error::BadSigs)
                };
                params.push(Param {
                    name: p
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or(Error::BadSigs)?
                        .to_owned(),
                    constexpr: get_bool("constexpr")?,
                    nospec: get_bool("nospec")?,
                    noalign: get_bool("noalign")?,
                });
            }
            fns.push(Fn { function, params });
        }
        sigs.insert(name.clone(), fns);
    }
    Ok(sigs)
}

/// Upstream: `aot_needs.zig:22  pub const Needs` (the variant table and its
/// launching program count; `program`'s Wyhash fingerprint is not needed by
/// the host reduction and is skipped).
#[derive(Clone, Debug)]
pub struct Needs<'a> {
    pub sigs: &'a Sigs,
    pub keys: Vec<(String, u64)>,
    pub programs: u64,
}

/// One launch's specialization constant (`aot_needs.zig:112  const Const`).
enum Const {
    Null,
    B(bool),
    I(i64),
    F(f64),
}

impl Const {
    fn write(&self, out: &mut String) {
        match self {
            Const::Null => out.push_str("null"),
            Const::B(v) => out.push_str(if *v { "true" } else { "false" }),
            Const::I(v) => out.push_str(&v.to_string()),
            Const::F(v) => {
                out.push_str(&format!("{{\"fp64_bits\":\"0x{:016x}\"}}", v.to_bits()));
            }
        }
    }
}

fn ptr_type(dt: Dt) -> &'static str {
    match dt {
        Dt::Bf16 => "*bf16",
        Dt::F16 => "*fp16",
        Dt::F32 => "*fp32",
        Dt::F64 => "*fp64",
        Dt::I8 => "*i8",
        Dt::U8 => "*u8",
        Dt::I16 => "*i16",
        Dt::I32 => "*i32",
        Dt::I64 => "*i64",
        Dt::Bool => "*i1",
    }
}

fn param_of<'a>(f: &'a Fn, name: &str) -> Option<&'a Param> {
    f.params.iter().find(|p| p.name == name)
}

impl<'a> Needs<'a> {
    /// A fresh needs table over parsed signatures.
    #[must_use]
    pub fn new(sigs: &'a Sigs) -> Needs<'a> {
        Needs {
            sigs,
            keys: Vec::new(),
            programs: 0,
        }
    }

    /// The kernel function a launch names: the one whose parameters hold
    /// every argument the call passes (`aot_needs.zig:56  Needs.resolve`).
    fn resolve(&self, c: &Call<'_>) -> Result<&Fn, Error> {
        let fns = self.sigs.get(c.name).ok_or(Error::NoKernel)?;
        let mut hit: Option<&Fn> = None;
        for f in fns {
            let fits = c.args.iter().all(|x| param_of(f, x.name).is_some());
            if !fits {
                continue;
            }
            if hit.is_some() {
                return Err(Error::AmbiguousKernel);
            }
            hit = Some(f);
        }
        hit.ok_or(Error::NoKernel)
    }

    /// Upstream: `aot_needs.zig:67  Needs.reduce`: one launch's variant key
    /// `{"fn","function","consts":{...},"runtime":{...}}` in the call's
    /// argument order.
    ///
    /// # Errors
    /// [`Error::NoKernel`], [`Error::AmbiguousKernel`],
    /// [`Error::UnknownParam`] or [`Error::UnsupportedArg`].
    pub fn reduce(&self, c: &Call<'_>) -> Result<String, Error> {
        let f = self.resolve(c)?;
        let mut consts = String::new();
        let mut rt = String::new();
        let mut nc = 0usize;
        let mut nr = 0usize;
        for x in c.args {
            let p = param_of(f, x.name).ok_or(Error::UnknownParam)?;
            let as_const: Option<Const> = if p.constexpr {
                Some(match x.arg {
                    Arg::None => Const::Null,
                    Arg::B(v) => Const::B(v),
                    Arg::I(v) => Const::I(v),
                    Arg::F(v) => Const::F(v),
                    _ => return Err(Error::UnsupportedArg),
                })
            } else {
                match x.arg {
                    Arg::None => Some(Const::Null),
                    Arg::B(v) => Some(Const::B(v)),
                    // Triton folds a runtime int 1 into a constexpr unless
                    // the parameter is do_not_specialize.
                    Arg::I(v) if v == 1 && !p.nospec => Some(Const::I(1)),
                    _ => None,
                }
            };
            if let Some(k) = as_const {
                if nc > 0 {
                    consts.push(',');
                }
                consts.push_str(&format!("\"{}\":", x.name));
                k.write(&mut consts);
                nc += 1;
                continue;
            }
            if nr > 0 {
                rt.push(',');
            }
            rt.push_str(&format!("\"{}\":", x.name));
            nr += 1;
            match x.arg {
                Arg::T(t) | Arg::OpaqueTable(t) => {
                    let div16 = !p.noalign && t.offset.rem_euclid(16) == 0;
                    rt.push_str(&format!(
                        "{{\"type\":\"{}\",\"div16\":{div16}}}",
                        ptr_type(t.dt)
                    ));
                }
                Arg::I(v) => {
                    let ty = if (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&v) {
                        "i32"
                    } else {
                        "i64"
                    };
                    let div16 = !p.nospec && v.rem_euclid(16) == 0;
                    rt.push_str(&format!("{{\"type\":\"{ty}\",\"div16\":{div16}}}"));
                }
                Arg::F(_) => rt.push_str("{\"type\":\"fp32\"}"),
                _ => return Err(Error::UnsupportedArg),
            }
        }
        Ok(format!(
            "{{\"fn\":\"{}\",\"function\":\"{}\",\"consts\":{{{consts}}},\"runtime\":{{{rt}}}}}",
            c.name, f.function
        ))
    }
}

/// `cuda_kv.zig:38  optionsFromEnv`'s pool settings.
struct KvOptions {
    split: bool,
    union_cap: i64,
}

fn env_bool(get: &serve_knobs::Get<'_>, name: &str, default: bool) -> Result<bool, Error> {
    tensorfold_core::environment_read::value(name, get(name).as_deref(), default)
        .map_err(|_| Error::InvalidEnvironment)
}

/// `cuda_kv.zig:38  optionsFromEnv`: pool tokens select the pool; rounding is
/// to whole pages of every residue.
fn options_from_env(
    capacity: u64,
    world: u32,
    get: &serve_knobs::Get<'_>,
) -> Result<Option<KvOptions>, Error> {
    let Some(tokens) = tensorfold_core::environment_read::value(
        "TF_DSV41_POOL_TOKENS",
        get("TF_DSV41_POOL_TOKENS").as_deref(),
        None::<u64>,
    )
    .map_err(|_| Error::InvalidEnvironment)?
    else {
        return Ok(None);
    };
    let _ = tokens;
    let split = env_bool(get, "TF_DSV41_KV_SPLIT", false)?;
    if split && world < 2 {
        return Err(Error::SplitNeedsTp);
    }
    let mib = tensorfold_core::environment_read::value(
        "TF_DSV41_KV_SPLIT_UNION_MIB",
        get("TF_DSV41_KV_SPLIT_UNION_MIB").as_deref(),
        128u64,
    )
    .map_err(|_| Error::InvalidEnvironment)?;
    let _ = capacity;
    Ok(Some(KvOptions {
        split,
        union_cap: (mib << 20) as i64,
    }))
}

/// The served pool as `model.zig` opens it (`kv_state.optionsFromEnv`; null:
/// no pool); `TF_DSV41_NEEDS_POOL=1 / 0` forces it
/// (`aot_needs.zig:193  pub fn poolFromEnv`).
///
/// # Errors
/// [`Error::SplitNeedsTp`] for split without TP, or
/// [`Error::InvalidEnvironment`] for a malformed switch.
pub fn pool_from_env(
    limit: i64,
    world: u32,
    get: &serve_knobs::Get<'_>,
) -> Result<Option<Pool>, Error> {
    let force = tensorfold_core::environment_read::value(
        "TF_DSV41_NEEDS_POOL",
        get("TF_DSV41_NEEDS_POOL").as_deref(),
        None::<bool>,
    )
    .map_err(|_| Error::InvalidEnvironment)?;
    let ko = options_from_env(limit.max(0) as u64, world, get)?;
    if !force.unwrap_or(ko.is_some()) {
        return Ok(None);
    }
    if limit % Pool::PAGE != 0 {
        return Err(Error::InvalidEnvironment);
    }
    let pages = limit / Pool::PAGE;
    let split = match &ko {
        Some(k) => k.split,
        None => env_bool(get, "TF_DSV41_KV_SPLIT", false)?,
    };
    Ok(Some(Pool {
        comp_pages: if split { pages / 2 + 2 } else { pages + 1 },
        ik_pages: pages + 1,
        pts: pages,
        split,
        early: split && env_bool(get, "TF_DSV41_KV_SPLIT_EARLY", false)?,
        union_cap: ko.map_or(128 << 20, |k| k.union_cap),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::{Role, Tensor};
    use std::collections::BTreeMap;

    fn env_table(pairs: &[(&str, &str)]) -> impl std::ops::Fn(&str) -> Option<String> {
        let map: BTreeMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name: &str| map.get(name).cloned()
    }

    /// Upstream: aot_needs_test.zig:20 "aot-needs: the pool is the serve
    /// path's (kv_state.optionsFromEnv, model.zig's rule), TF_DSV41_NEEDS_POOL
    /// aside". Process environment mutation is unsafe in Rust 2024, so each
    /// case injects its switch table through the same closure `serve_knobs`
    /// reads.
    #[test]
    fn aot_needs_pool_is_the_serve_paths_and_override_switches_it() {
        struct Case<'a> {
            tokens: Option<&'a str>,
            split: Option<&'a str>,
            force: Option<&'a str>,
            pool: bool,
        }
        let cases = [
            Case {
                tokens: None,
                split: None,
                force: None,
                pool: false,
            },
            Case {
                tokens: None,
                split: Some("1"),
                force: None,
                pool: false,
            },
            Case {
                tokens: Some("3000000"),
                split: None,
                force: None,
                pool: true,
            },
            Case {
                tokens: Some("3000000"),
                split: Some("1"),
                force: None,
                pool: true,
            },
            Case {
                tokens: None,
                split: None,
                force: Some("1"),
                pool: true,
            },
            Case {
                tokens: Some("3000000"),
                split: Some("1"),
                force: Some("0"),
                pool: false,
            },
        ];
        let limit: i64 = 1 << 20;
        let world = 2u32;
        for c in cases {
            let mut pairs: Vec<(&str, &str)> = Vec::new();
            if let Some(v) = c.tokens {
                pairs.push(("TF_DSV41_POOL_TOKENS", v));
            }
            if let Some(v) = c.split {
                pairs.push(("TF_DSV41_KV_SPLIT", v));
            }
            if let Some(v) = c.force {
                pairs.push(("TF_DSV41_NEEDS_POOL", v));
            }
            let get = env_table(&pairs);
            let got = pool_from_env(limit, world, &get).unwrap();
            assert_eq!(c.pool, got.is_some());
            // Unforced, the listing and the served engine agree: a pool
            // exactly when model.zig opens one, split alike.
            let served = options_from_env(limit as u64, world, &get).unwrap();
            if c.force.is_none() {
                assert_eq!(served.is_some(), got.is_some());
                if let (Some(k), Some(p)) = (served, got) {
                    assert_eq!(k.split, p.split);
                }
            }
            if let Some(p) = got {
                assert_eq!(p.pts, limit >> 8);
            }
        }
    }

    /// Upstream: aot_needs_test.zig:50 "aot-needs: a launch reduces to
    /// Triton's specialization (constexprs, == 1, % 16, width, alignment)".
    #[test]
    fn aot_needs_launch_reduces_to_triton_specialization() {
        let params = vec![
            Param {
                name: "X".to_owned(),
                constexpr: false,
                nospec: false,
                noalign: false,
            },
            Param {
                name: "Y".to_owned(),
                constexpr: false,
                nospec: false,
                noalign: true,
            },
            Param {
                name: "N".to_owned(),
                constexpr: false,
                nospec: false,
                noalign: false,
            },
            Param {
                name: "M".to_owned(),
                constexpr: false,
                nospec: true,
                noalign: false,
            },
            Param {
                name: "S".to_owned(),
                constexpr: false,
                nospec: false,
                noalign: false,
            },
            Param {
                name: "F".to_owned(),
                constexpr: false,
                nospec: false,
                noalign: false,
            },
            Param {
                name: "P".to_owned(),
                constexpr: false,
                nospec: false,
                noalign: false,
            },
            Param {
                name: "K".to_owned(),
                constexpr: true,
                nospec: false,
                noalign: false,
            },
            Param {
                name: "E".to_owned(),
                constexpr: true,
                nospec: false,
                noalign: false,
            },
        ];
        let mut sigs: Sigs = HashMap::new();
        sigs.insert(
            "_k".to_owned(),
            vec![Fn {
                function: "m._k".to_owned(),
                params,
            }],
        );
        let n = Needs::new(&sigs);
        let t = Tensor {
            role: Role::Buf("w.x"),
            dt: Dt::Bf16,
            shape: &[4],
            stride: &[1],
            offset: 8,
        };
        let y = Tensor {
            role: Role::Buf("w.y"),
            dt: Dt::F32,
            shape: &[4],
            stride: &[1],
            offset: 0,
        };
        let args = [
            crate::block_calls::Named {
                name: "X",
                arg: Arg::T(t),
            },
            crate::block_calls::Named {
                name: "Y",
                arg: Arg::T(y),
            },
            crate::block_calls::Named {
                name: "N",
                arg: Arg::I(1),
            },
            crate::block_calls::Named {
                name: "M",
                arg: Arg::I(32),
            },
            crate::block_calls::Named {
                name: "S",
                arg: Arg::I(1 << 33),
            },
            crate::block_calls::Named {
                name: "F",
                arg: Arg::F(0.5),
            },
            crate::block_calls::Named {
                name: "P",
                arg: Arg::None,
            },
            crate::block_calls::Named {
                name: "K",
                arg: Arg::I(7),
            },
            crate::block_calls::Named {
                name: "E",
                arg: Arg::F(0.125),
            },
        ];
        let c = Call {
            triton: true,
            name: "_k",
            args: &args,
            ..Call::default()
        };
        let key = n.reduce(&c).unwrap();
        assert_eq!(
            key,
            "{\"fn\":\"_k\",\"function\":\"m._k\",\"consts\":{\"N\":1,\"P\":null,\"K\":7,\"E\":{\"fp64_bits\":\"0x3fc0000000000000\"}},\"runtime\":{\"X\":{\"type\":\"*bf16\",\"div16\":false},\"Y\":{\"type\":\"*fp32\",\"div16\":false},\"M\":{\"type\":\"i32\",\"div16\":false},\"S\":{\"type\":\"i64\",\"div16\":true},\"F\":{\"type\":\"fp32\"}}}"
        );
        let bad_args = [crate::block_calls::Named {
            name: "Z",
            arg: Arg::I(3),
        }];
        let bad = Call {
            triton: true,
            name: "_k",
            args: &bad_args,
            ..Call::default()
        };
        assert_eq!(n.reduce(&bad), Err(Error::NoKernel));
    }

    /// Port-added: the packaged signature fixture parses, and a malformed
    /// document is refused.
    #[test]
    fn port_added_parse_sigs_fixture() {
        let sigs = parse_sigs(include_str!("../fixtures/aot-sigs.json")).unwrap();
        assert!(sigs.contains_key("_attend"));
        assert!(parse_sigs("{}").is_err());
    }
}
