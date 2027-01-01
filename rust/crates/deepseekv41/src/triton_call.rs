//! A block's Triton call split into runtime arguments and constexprs
//! against the compiled variants' parameters, so `Set.find` picks Triton's
//! variant.
//!
//! Port of `zig/src/families/deepseek_v41/triton_call.zig` (61 lines):
//! [`ptr_type`] (`:8`), [`Split`] (`:25`), [`Address`] (`:28`), and
//! [`split`] (`:35`-`:61`). Used by `prefill_heads_check.zig:52`,
//! `prefill_contract.zig:123`, `run.zig:334`/`:441` and
//! `calls_check.zig:296`.
//!
//! Labelled adaptations:
//! - The AOT descriptors are the host borrowed-name types from
//!   [`crate::aot_host`] (`AotArg`/`AotConst`), because upstream's
//!   `cuda.aot.Arg`/`Const` borrow names while `tensorfold_cuda::aot::{Arg,
//!   Const}` name `&'static str`. The `variants` parameter accepts anything
//!   borrowing `KernelJson` (`&[KernelJson]` or `&[&KernelJson]`).
//! - `Address` is a trait taking a `Tensor` and returning
//!   `Result<u64, Error>`; a closure `Fn(Tensor<'_>) -> Result<u64, Error>`
//!   implements it. Address-provider failures map to [`Error::Address`].
//! - The output owns its `Vec`s instead of an arena slice; the split rules
//!   (parameter lookup, int i32/u64/i64 vs constexpr, float runtime vs
//!   constexpr, list refusal, error names) are upstream's.

use std::borrow::Borrow;

use tensorfold_cuda::aot::KernelJson;

use crate::aot_host::{AotArg, AotConst, cf, ci, float, int, ptr, word};
use crate::block_calls::{Arg, Call, Dt, Tensor};

/// Triton's pointer type of a dtype (`"*bf16"` ...) (`triton_call.zig:8
/// pub fn ptrType`).
#[must_use]
pub fn ptr_type(dt: Dt) -> &'static str {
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

/// A call's split arguments (`triton_call.zig:25  pub const Split`).
#[derive(Clone, Debug, PartialEq)]
pub struct Split<'a> {
    pub args: Vec<AotArg<'a>>,
    pub consts: Vec<AotConst<'a>>,
}

/// Why splitting a call failed (upstream's inferred error set plus the
/// caller's address error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    IntRange,
    UnsupportedParam,
    UnsupportedArg,
    Address,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::IntRange => "IntRange",
            Error::UnsupportedParam => "UnsupportedParam",
            Error::UnsupportedArg => "UnsupportedArg",
            Error::Address => "Address",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The device address of a tensor argument (`triton_call.zig:28  pub const
/// Address`): the caller's buffers, 0 for an empty one.
pub trait Address {
    /// # Errors
    /// [`Error::Address`] (or any mapping to it) when the tensor has no bound
    /// buffer.
    fn of(&self, t: Tensor<'_>) -> Result<u64, Error>;
}

impl<F> Address for F
where
    F: for<'a> Fn(Tensor<'a>) -> Result<u64, Error>,
{
    fn of(&self, t: Tensor<'_>) -> Result<u64, Error> {
        self(t)
    }
}

/// Splits `c`'s named arguments over `variants` (every compiled variant of
/// `c.name`) (`triton_call.zig:35  pub fn split`).
///
/// # Errors
/// [`Error::IntRange`] when an `i32` parameter's integer does not fit;
/// [`Error::UnsupportedParam`] when an int has a parameter of an unsupported
/// type; [`Error::UnsupportedArg`] for a list argument; [`Error::Address`]
/// when the address provider fails.
pub fn split<'a, V: Borrow<KernelJson>>(
    c: &Call<'a>,
    variants: &[V],
    addr: &impl Address,
) -> Result<Split<'a>, Error> {
    let mut args: Vec<AotArg<'a>> = Vec::new();
    let mut consts: Vec<AotConst<'a>> = Vec::new();
    for x in c.args {
        // The first variant carrying a parameter named like this argument,
        // then that variant's parameter (upstream's nested `for`).
        let param = variants
            .iter()
            .find_map(|v| v.borrow().params.iter().find(|p| p.name == x.name));
        match x.arg {
            Arg::None => {}
            Arg::T(t) | Arg::OpaqueTable(t) => {
                let a = addr.of(t).map_err(|_| Error::Address)?;
                args.push(ptr(x.name, ptr_type(t.dt), a));
            }
            Arg::B(v) => consts.push(ci(x.name, i64::from(v))),
            Arg::I(v) => {
                if let Some(p) = param {
                    if p.ty == "i32" {
                        let v32 = i32::try_from(v).map_err(|_| Error::IntRange)?;
                        args.push(int(x.name, v32));
                    } else if p.ty == "u64" || p.ty == "i64" {
                        args.push(word(x.name, v as u64));
                    } else {
                        return Err(Error::UnsupportedParam);
                    }
                } else {
                    consts.push(ci(x.name, v));
                }
            }
            Arg::F(v) => {
                if param.is_some() {
                    args.push(float(x.name, v as f32));
                } else {
                    consts.push(cf(x.name, v as f32));
                }
            }
            Arg::List(_) => return Err(Error::UnsupportedArg),
        }
    }
    Ok(Split { args, consts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_host::ArgValue;
    use crate::aot_host::parse_specs;
    use crate::block_calls::{Named, Role};

    fn tensor<'a>(role: &'a str, shape: &'a [i64], offset: i64) -> Tensor<'a> {
        Tensor {
            role: Role::Buf(role),
            dt: Dt::Bf16,
            shape,
            stride: shape,
            offset,
        }
    }

    /// Port-added: every dtype names its Triton pointer type
    /// (`triton_call.zig:8`).
    #[test]
    fn pointer_types_match_triton_names() {
        assert_eq!(ptr_type(Dt::Bf16), "*bf16");
        assert_eq!(ptr_type(Dt::F16), "*fp16");
        assert_eq!(ptr_type(Dt::F32), "*fp32");
        assert_eq!(ptr_type(Dt::F64), "*fp64");
        assert_eq!(ptr_type(Dt::I8), "*i8");
        assert_eq!(ptr_type(Dt::U8), "*u8");
        assert_eq!(ptr_type(Dt::I16), "*i16");
        assert_eq!(ptr_type(Dt::I32), "*i32");
        assert_eq!(ptr_type(Dt::I64), "*i64");
        assert_eq!(ptr_type(Dt::Bool), "*i1");
    }

    /// Port-added: `split` routes tensors/bools/ints/floats by the variant's
    /// parameter types (`triton_call.zig:35`-`:61`).
    #[test]
    fn split_routes_arguments_and_constexprs_by_variant_parameters() {
        let specs = parse_specs(
            r#"{"kernels":[
             {"fn":"k","hash":"a","name":"k","num_warps":4,
              "params":[{"name":"X","type":"*bf16","div16":false,"nospec":false},
                        {"name":"N","type":"i32","div16":false,"nospec":false},
                        {"name":"W","type":"u64","div16":false,"nospec":false},
                        {"name":"S","type":"i64","div16":false,"nospec":false},
                        {"name":"F","type":"f32","div16":false,"nospec":false}],
              "consts":{}},
             {"fn":"k","hash":"b","name":"k","num_warps":4,
              "params":[{"name":"N","type":"u64","div16":false,"nospec":false},
                        {"name":"Z","type":"bf16","div16":false,"nospec":false}],
              "consts":{}}
            ]}"#,
        )
        .unwrap();
        let shape = [2i64, 4];
        let t = tensor("L.x", &shape, 16);
        let tuple = tensor("L.t", &shape, 0);
        let args = [
            Named {
                name: "X",
                arg: Arg::T(t),
            },
            Named {
                name: "T",
                arg: Arg::OpaqueTable(tuple),
            },
            Named {
                name: "B",
                arg: Arg::B(true),
            },
            Named {
                name: "N",
                arg: Arg::I(64),
            },
            Named {
                name: "W",
                arg: Arg::I(-2),
            },
            Named {
                name: "S",
                arg: Arg::I(32),
            },
            Named {
                name: "C",
                arg: Arg::I(7),
            },
            Named {
                name: "F",
                arg: Arg::F(1.5),
            },
            Named {
                name: "G",
                arg: Arg::F(0.25),
            },
            Named {
                name: "U",
                arg: Arg::None,
            },
        ];
        let c = Call {
            triton: true,
            name: "k",
            args: &args,
            ..Call::default()
        };
        let addr = |t: Tensor<'_>| match t.role {
            Role::Buf(role) => Ok(0x1000 + t.offset as u64 + if role == "L.t" { 8 } else { 0 }),
            _ => Err(Error::Address),
        };
        let sp = split(&c, &specs, &addr).unwrap();
        assert_eq!(
            sp.args,
            vec![
                ptr("X", "*bf16", 0x1010),
                ptr("T", "*bf16", 0x1008),
                int("N", 64), // first variant's i32 parameter wins
                word("W", (-2i64) as u64),
                word("S", 32),
                float("F", 1.5),
            ]
        );
        assert_eq!(sp.consts, vec![ci("B", 1), ci("C", 7), cf("G", 0.25)]);
        assert!(sp.args.iter().all(|a| a.name != "U" && a.name != "Z"));
    }

    /// Port-added: split refusals and address errors (`IntRange`,
    /// `UnsupportedParam`, `UnsupportedArg`, `Address`), plus accepting
    /// `&[KernelJson]` directly.
    #[test]
    fn split_refuses_bad_ints_lists_params_and_addresses() {
        let specs = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[{"name":"N","type":"i32","div16":false,"nospec":false},
                       {"name":"Q","type":"bf16","div16":false,"nospec":false}],
             "consts":{}}]}"#,
        )
        .unwrap();
        let shape = [1i64];
        let t = tensor("L.x", &shape, 0);
        let ok_args = [Named {
            name: "N",
            arg: Arg::I(64),
        }];
        let ok_call = Call {
            triton: true,
            name: "k",
            args: &ok_args,
            ..Call::default()
        };
        let addr = |_t: Tensor<'_>| Ok(0x2000);
        let sp = split(&ok_call, &specs, &addr).unwrap();
        assert_eq!(sp.args, vec![int("N", 64)]);
        assert!(sp.consts.is_empty());

        let big = [Named {
            name: "N",
            arg: Arg::I(i64::from(i32::MAX) + 1),
        }];
        let c_big = Call {
            triton: true,
            name: "k",
            args: &big,
            ..Call::default()
        };
        assert_eq!(split(&c_big, &specs, &addr), Err(Error::IntRange));

        let bad_param = [Named {
            name: "Q",
            arg: Arg::I(4),
        }];
        let c_param = Call {
            triton: true,
            name: "k",
            args: &bad_param,
            ..Call::default()
        };
        assert_eq!(split(&c_param, &specs, &addr), Err(Error::UnsupportedParam));

        let items = [Arg::I(1)];
        let list_args = [Named {
            name: "items",
            arg: Arg::List(&items),
        }];
        let c_list = Call {
            triton: true,
            name: "k",
            args: &list_args,
            ..Call::default()
        };
        assert_eq!(split(&c_list, &specs, &addr), Err(Error::UnsupportedArg));

        let t_args = [Named {
            name: "X",
            arg: Arg::T(t),
        }];
        let c_t = Call {
            triton: true,
            name: "k",
            args: &t_args,
            ..Call::default()
        };
        let bad_addr = |_t: Tensor<'_>| Err(Error::Address);
        assert_eq!(split(&c_t, &specs, &bad_addr), Err(Error::Address));
        // Parameter lookup in a later variant when the first has none.
        let two = parse_specs(
            r#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,
                 "params":[{"name":"OTHER","type":"i32","div16":false,"nospec":false}],"consts":{}},
                 {"fn":"k","hash":"b","name":"k","num_warps":4,
                 "params":[{"name":"N","type":"u64","div16":false,"nospec":false}],"consts":{}}]}"#,
        )
        .unwrap();
        let refs: Vec<&KernelJson> = two.iter().collect();
        let n_args = [Named {
            name: "N",
            arg: Arg::I(16),
        }];
        let c_n = Call {
            triton: true,
            name: "k",
            args: &n_args,
            ..Call::default()
        };
        let sp2 = split(&c_n, &refs, &addr).unwrap();
        assert_eq!(sp2.args, vec![word("N", 16)]);
        assert!(matches!(sp2.args[0].value, ArgValue::U64(16)));
    }
}
