//! Checked capture ABI and operation packing, independent of module loading
//! and GPU execution.
//!
//! Port of `zig/src/families/deepseek_v41/capture_args.zig` (131 lines; no
//! upstream inline tests). The three host pack tests in
//! `triton_capture.zig:130`, `:155`, `:165` are mirrored without a GPU;
//! cubin loading, launch and the module `Set` stay excluded.
//!
//! Labelled adaptations:
//! - JSON values are `serde_json::Value` (Zig `std.json.Value`); the numeric
//!   `integer` helper accepts serde's signed and unsigned integers (Zig's
//!   `.integer` plus `.number_string` for values above `i64::MAX`).
//! - `Resolve` is a `FnMut(&Value) -> Result<Option<u64>, Error>` closure
//!   instead of a C-style function pointer with an opaque context.
//! - `scratch_bytes` carries the pure host scratch arithmetic of
//!   `triton_capture.zig:118` (grid volume × CTAs × global scratch, checked)
//!   so the `:155` overflow check can be mirrored beside the pack grid check;
//!   no cubin/kernel object is involved.

use serde_json::{Map, Value};
use tensorfold_cuda::abi::Dim3;
use tensorfold_cuda::launch::Args;

/// The capture scalar kinds (`capture_args.zig:5  pub const Type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    Pointer,
    I1,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Fp32,
    Fp64,
}

impl Type {
    fn from_name(text: &str) -> Option<Type> {
        Some(match text {
            "pointer" => Type::Pointer,
            "i1" => Type::I1,
            "i8" => Type::I8,
            "i16" => Type::I16,
            "i32" => Type::I32,
            "i64" => Type::I64,
            "u8" => Type::U8,
            "u16" => Type::U16,
            "u32" => Type::U32,
            "u64" => Type::U64,
            "fp32" => Type::Fp32,
            "fp64" => Type::Fp64,
            _ => return None,
        })
    }
}

/// One kernel parameter: its name and ABI type (`capture_args.zig:6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Param<'a> {
    pub name: &'a str,
    pub ty: Type,
}

/// The operation's refusals, named as upstream (`capture_args.zig`'s
/// `error.*` set plus `Overflow` from `triton_capture.zig:159`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedScalar,
    BadOperation,
    WrongScalar,
    IntRange,
    BadGrid,
    WrongArgument,
    DuplicateArgument,
    MissingArgument,
    Overflow,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnsupportedScalar => "UnsupportedScalar",
            Error::BadOperation => "BadOperation",
            Error::WrongScalar => "WrongScalar",
            Error::IntRange => "IntRange",
            Error::BadGrid => "BadGrid",
            Error::WrongArgument => "WrongArgument",
            Error::DuplicateArgument => "DuplicateArgument",
            Error::MissingArgument => "MissingArgument",
            Error::Overflow => "Overflow",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The packed launch arguments and grid (`capture_args.zig:8  pub const Packed`).
pub struct Packed {
    pub args: Args,
    pub grid: Dim3,
}

/// The C type a parameter type string names, including pointers
/// (`*fp16`/`*bf16` and `*` of every scalar kind except `pointer`).
///
/// Upstream: `capture_args.zig:9  pub fn typeOf`.
///
/// # Errors
/// [`Error::UnsupportedScalar`] for an empty, unknown or bare-pointer name.
pub fn type_of(text: &str) -> Result<Type, Error> {
    if text.is_empty() {
        return Err(Error::UnsupportedScalar);
    }
    if let Some(base) = text.strip_prefix('*') {
        if base == "fp16" || base == "bf16" {
            return Ok(Type::Pointer);
        }
        let t = Type::from_name(base).ok_or(Error::UnsupportedScalar)?;
        if t == Type::Pointer {
            return Err(Error::UnsupportedScalar);
        }
        return Ok(Type::Pointer);
    }
    let t = Type::from_name(text).ok_or(Error::UnsupportedScalar)?;
    if t == Type::Pointer {
        return Err(Error::UnsupportedScalar);
    }
    Ok(t)
}

/// A parameter/argument identifier: 1..=256 ASCII bytes, alphabetic or `_`
/// first, then alphanumeric or `_`.
///
/// Upstream: `capture_args.zig:22  pub fn identifier`.
#[must_use]
pub fn identifier(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.is_empty()
        || bytes.len() > 256
        || (!bytes[0].is_ascii_alphabetic() && bytes[0] != b'_')
    {
        return false;
    }
    bytes
        .iter()
        .all(|&ch| ch.is_ascii_alphanumeric() || ch == b'_')
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::BadOperation)
}

fn string(v: &Value) -> Result<&str, Error> {
    v.as_str().ok_or(Error::BadOperation)
}

trait IntCast: Copy {
    fn from_i64(n: i64) -> Option<Self>;
    fn from_u64(n: u64) -> Option<Self>;
    fn parse_decimal(s: &str) -> Option<Self>;
    fn from_bool(b: bool) -> Self;
}

macro_rules! int_cast {
    ($($t:ty),* $(,)?) => {
        $(
            impl IntCast for $t {
                fn from_i64(n: i64) -> Option<Self> {
                    <$t>::try_from(n).ok()
                }
                fn from_u64(n: u64) -> Option<Self> {
                    <$t>::try_from(n).ok()
                }
                fn parse_decimal(s: &str) -> Option<Self> {
                    s.parse::<$t>().ok()
                }
                fn from_bool(b: bool) -> Self {
                    if b { 1 } else { 0 }
                }
            }
        )*
    };
}

int_cast!(i8, i16, i32, i64, u8, u16, u32, u64);

/// Upstream: `capture_args.zig:33  fn integer`: a checked scalar integer in `T`
/// from an integer value, numeric string or bool.
fn integer<T: IntCast>(v: &Value) -> Result<T, Error> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                T::from_i64(i).ok_or(Error::IntRange)
            } else if let Some(u) = n.as_u64() {
                T::from_u64(u).ok_or(Error::IntRange)
            } else {
                Err(Error::BadOperation)
            }
        }
        Value::String(s) => T::parse_decimal(s).ok_or(Error::IntRange),
        Value::Bool(b) => Ok(T::from_bool(*b)),
        _ => Err(Error::BadOperation),
    }
}

fn is_integer_number(v: &Value) -> bool {
    matches!(v, Value::Number(n) if n.is_i64() || n.is_u64())
}

/// Pack one scalar argument into `args`: float bit patterns as exact `0x`
/// strings, ints/bools range-checked for the parameter's C type.
///
/// Upstream: `capture_args.zig:41  pub fn scalar`.
///
/// # Errors
/// [`Error::BadOperation`], [`Error::WrongScalar`], [`Error::IntRange`] or
/// [`Error::UnsupportedScalar`] as upstream refuses.
pub fn scalar(args: &mut Args, ty: Type, v: &Value) -> Result<(), Error> {
    if !v.is_object() || args.count() >= Args::MAX_ARGS - 2 {
        return Err(Error::BadOperation);
    }
    let Some(o) = v.as_object() else {
        return Err(Error::BadOperation);
    };
    let kind = string(field(o, "t")?)?;
    if ty == Type::Fp32 || ty == Type::Fp64 {
        if kind != "float" {
            return Err(Error::WrongScalar);
        }
        let bits = string(field(o, if ty == Type::Fp32 { "f32" } else { "f64" })?)?;
        let want_len = if ty == Type::Fp32 { 10 } else { 18 };
        if bits.len() != want_len
            || !bits.starts_with("0x")
            || !bits.as_bytes()[2..].iter().all(u8::is_ascii_hexdigit)
        {
            return Err(Error::BadOperation);
        }
        if ty == Type::Fp32 {
            let x = u32::from_str_radix(&bits[2..], 16).map_err(|_| Error::BadOperation)?;
            args.add(x);
        } else {
            let x = u64::from_str_radix(&bits[2..], 16).map_err(|_| Error::BadOperation)?;
            args.add(x);
        }
        return Ok(());
    }
    let value = field(o, "v")?;
    if kind == "bool" {
        if !value.is_boolean() {
            return Err(Error::WrongScalar);
        }
    } else if kind != "int" || !is_integer_number(value) {
        return Err(Error::WrongScalar);
    }
    match ty {
        Type::I1 => {
            let x: u8 = integer(value)?;
            if x > 1 {
                return Err(Error::IntRange);
            }
            args.add(x as i8);
        }
        Type::I8 => args.add(integer::<i8>(value)?),
        Type::I16 => args.add(integer::<i16>(value)?),
        Type::I32 => args.add(integer::<i32>(value)?),
        Type::I64 => args.add(integer::<i64>(value)?),
        Type::U8 => args.add(integer::<u8>(value)?),
        Type::U16 => args.add(integer::<u16>(value)?),
        Type::U32 => args.add(integer::<u32>(value)?),
        Type::U64 => args.add(integer::<u64>(value)?),
        Type::Fp32 | Type::Fp64 | Type::Pointer => return Err(Error::UnsupportedScalar),
    }
    Ok(())
}

/// A launch grid: three integers, `x` in `1..=2147483647`, `y`/`z` in
/// `1..=65535`.
///
/// Upstream: `capture_args.zig:74  pub fn grid`.
///
/// # Errors
/// [`Error::BadOperation`] when `grid` is missing, [`Error::BadGrid`] for a
/// wrong shape, non-integer or out-of-range dimension.
pub fn grid(op: &Map<String, Value>) -> Result<Dim3, Error> {
    let v = field(op, "grid")?;
    let Some(items) = v.as_array() else {
        return Err(Error::BadGrid);
    };
    if items.len() != 3 {
        return Err(Error::BadGrid);
    }
    let mut out = [0u32; 3];
    for (i, x) in items.iter().enumerate() {
        let Some(n) = x.as_i64() else {
            return Err(Error::BadGrid);
        };
        let d = u32::try_from(n).map_err(|_| Error::BadGrid)?;
        let max = if i == 0 { 2_147_483_647 } else { 65_535 };
        if d == 0 || d > max {
            return Err(Error::BadGrid);
        }
        out[i] = d;
    }
    Ok(Dim3 {
        x: out[0],
        y: out[1],
        z: out[2],
    })
}

/// Validate one pointer argument (`none`, an `int`, or a tensor descriptor:
/// at most 8 non-negative shape dimensions whose product fits `i64`, a checked
/// `offset`, and either a non-empty `weight` name or a non-negative integer
/// `buf`).
///
/// Upstream: `capture_args.zig:85  fn pointer`.
fn pointer(v: &Value) -> Result<(), Error> {
    let o = v.as_object().ok_or(Error::BadOperation)?;
    let kind = string(field(o, "t")?)?;
    if kind == "none" {
        return Ok(());
    }
    if kind == "int" {
        let _ = integer::<i64>(field(o, "v")?)?;
        return Ok(());
    }
    if kind != "tensor" {
        return Err(Error::WrongArgument);
    }
    let shape = field(o, "shape")?;
    let Some(items) = shape.as_array() else {
        return Err(Error::BadOperation);
    };
    if items.len() > 8 {
        return Err(Error::BadOperation);
    }
    let mut count: i64 = 1;
    for d in items {
        let Some(n) = d.as_i64() else {
            return Err(Error::BadOperation);
        };
        if n < 0 {
            return Err(Error::BadOperation);
        }
        count = count.checked_mul(n).ok_or(Error::BadOperation)?;
    }
    let _ = count;
    let _ = integer::<i64>(field(o, "offset")?)?;
    if let Some(w) = o.get("weight") {
        if string(w)?.is_empty() {
            return Err(Error::BadOperation);
        }
    } else {
        let b = field(o, "buf")?;
        let n = b.as_i64().ok_or(Error::BadOperation)?;
        if n < 0 {
            return Err(Error::BadOperation);
        }
    }
    Ok(())
}

/// Pack a captured operation against `params`, in parameter order, resolving
/// pointer addresses through `resolve` (None = null).
///
/// Upstream: `capture_args.zig:109  pub fn pack`.
///
/// # Errors
/// Grid errors, [`Error::BadOperation`], [`Error::DuplicateArgument`],
/// [`Error::MissingArgument`], pointer/scalar errors and any resolver error.
pub fn pack<F>(
    params: &[Param<'_>],
    op: &Map<String, Value>,
    resolve: &mut F,
) -> Result<Packed, Error>
where
    F: FnMut(&Value) -> Result<Option<u64>, Error>,
{
    let launch_grid = grid(op)?;
    let args = field(op, "args")?;
    let Some(given) = args.as_array() else {
        return Err(Error::BadOperation);
    };
    if params.len() > Args::MAX_ARGS - 2 || given.len() > 4096 {
        return Err(Error::BadOperation);
    }
    for (i, arg) in given.iter().enumerate() {
        let Some(obj) = arg.as_object() else {
            return Err(Error::BadOperation);
        };
        let name = string(field(obj, "name")?)?;
        if !identifier(name) {
            return Err(Error::BadOperation);
        }
        for prior in &given[..i] {
            let Some(prior_obj) = prior.as_object() else {
                return Err(Error::BadOperation);
            };
            let prior_name = string(field(prior_obj, "name")?)?;
            if name == prior_name {
                return Err(Error::DuplicateArgument);
            }
        }
    }
    let mut packed_args = Args::new();
    for p in params {
        let mut found: Option<&Value> = None;
        for g in given {
            let Some(g_obj) = g.as_object() else {
                return Err(Error::BadOperation);
            };
            if string(field(g_obj, "name")?)? == p.name {
                found = Some(g);
                break;
            }
        }
        let arg = found.ok_or(Error::MissingArgument)?;
        if p.ty == Type::Pointer {
            pointer(arg)?;
            let addr = resolve(arg)?.unwrap_or(0);
            packed_args.add(addr);
        } else {
            scalar(&mut packed_args, p.ty, arg)?;
        }
    }
    Ok(Packed {
        args: packed_args,
        grid: launch_grid,
    })
}

/// The launch's global scratch bytes: grid volume times CTAs times the
/// kernel's per-CTA scratch, checked for `usize` overflow; zero scratch still
/// validates the grid.
///
/// Upstream: `triton_capture.zig:118  pub fn scratchBytes` (host arithmetic
/// only; kernel loading and launch are excluded).
///
/// # Errors
/// Grid errors, or [`Error::Overflow`] when any product overflows `usize`.
pub fn scratch_bytes(
    op: &Map<String, Value>,
    num_ctas: u32,
    global_scratch: u32,
) -> Result<usize, Error> {
    let g = grid(op)?;
    if global_scratch == 0 {
        return Ok(0);
    }
    let size = (g.x as usize)
        .checked_mul(g.y as usize)
        .ok_or(Error::Overflow)?;
    let size = size.checked_mul(g.z as usize).ok_or(Error::Overflow)?;
    let size = size.checked_mul(num_ctas as usize).ok_or(Error::Overflow)?;
    size.checked_mul(global_scratch as usize)
        .ok_or(Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn dummy_resolve(_: &Value) -> Result<Option<u64>, Error> {
        Ok(Some(16))
    }

    /// Mirrors `triton_capture.zig:130  test "capture operation rejects
    /// malformed grids scalars and argument identities before launch"`.
    #[test]
    fn capture_operation_rejects_malformed_grids_scalars_and_argument_identities_before_launch() {
        let mut dummy = dummy_resolve;
        let bad_ops = [
            "{}",
            "{\"grid\":[],\"args\":[]}",
            "{\"grid\":[1,1],\"args\":[]}",
            "{\"grid\":[1,1,1,1],\"args\":[]}",
            "{\"grid\":[0,1,1],\"args\":[]}",
            "{\"grid\":[-1,1,1],\"args\":[]}",
            "{\"grid\":[4294967296,1,1],\"args\":[]}",
            "{\"grid\":[1.0,1,1],\"args\":[]}",
            "{\"grid\":[1,1,1],\"args\":[{}]}",
            "{\"grid\":[1,1,1],\"args\":[{\"name\":\"x\"},{\"name\":\"x\"}]}",
        ];
        for text in bad_ops {
            let json: Value = serde_json::from_str(text).expect("json");
            let op = json.as_object().expect("object");
            assert!(pack(&[], op, &mut dummy).is_err(), "{text}");
        }
        let cases = [
            "{}",
            "{\"t\":\"int\",\"v\":128}",
            "{\"t\":\"int\",\"v\":-129}",
            "{\"t\":\"float\",\"f32\":\"x\"}",
            "{\"t\":\"float\",\"f32\":\"0x100000000\"}",
            "{\"t\":\"float\",\"f64\":\"0x3\"}",
        ];
        for (i, text) in cases.iter().enumerate() {
            let json: Value = serde_json::from_str(text).expect("json");
            let ty = if i < 3 {
                "i8"
            } else if i == 5 {
                "fp64"
            } else {
                "fp32"
            };
            let mut args = Args::new();
            assert!(
                scalar(&mut args, type_of(ty).expect("type"), &json).is_err(),
                "{text}"
            );
        }
    }

    /// Mirrors `triton_capture.zig:155  test "capture scratch rejects
    /// overflow and validates grids even when scratch is zero"`.
    #[test]
    fn capture_scratch_rejects_overflow_and_validates_grids_even_when_scratch_is_zero() {
        let mut dummy = dummy_resolve;
        let json: Value =
            serde_json::from_str("{\"grid\":[2147483647,65535,65535]}").expect("json");
        let op = json.as_object().expect("object");
        assert_eq!(Err(Error::Overflow), scratch_bytes(op, 16, 4_294_967_295));
        let bad: Value = serde_json::from_str("{\"grid\":[],\"args\":[]}").expect("json");
        let bad_op = bad.as_object().expect("object");
        assert!(pack(&[], bad_op, &mut dummy).is_err());
        assert_eq!(
            Err(Error::BadGrid),
            scratch_bytes(bad_op, 16, 4_294_967_295)
        );
    }

    /// Mirrors `triton_capture.zig:165  test "capture scalar boundaries and
    /// exact float bit encodings pack without a GPU"`.
    #[test]
    fn capture_scalar_boundaries_and_exact_float_bit_encodings_pack_without_a_gpu() {
        struct C {
            ty: &'static str,
            json: &'static str,
            bytes: usize,
            bits: u64,
        }
        let cases = [
            C {
                ty: "i1",
                json: "{\"t\":\"bool\",\"v\":true}",
                bytes: 1,
                bits: 1,
            },
            C {
                ty: "i8",
                json: "{\"t\":\"int\",\"v\":-128}",
                bytes: 1,
                bits: 128,
            },
            C {
                ty: "u8",
                json: "{\"t\":\"int\",\"v\":255}",
                bytes: 1,
                bits: 255,
            },
            C {
                ty: "i16",
                json: "{\"t\":\"int\",\"v\":-32768}",
                bytes: 2,
                bits: 32768,
            },
            C {
                ty: "u16",
                json: "{\"t\":\"int\",\"v\":65535}",
                bytes: 2,
                bits: 65535,
            },
            C {
                ty: "i32",
                json: "{\"t\":\"int\",\"v\":-2147483648}",
                bytes: 4,
                bits: 2_147_483_648,
            },
            C {
                ty: "u32",
                json: "{\"t\":\"int\",\"v\":4294967295}",
                bytes: 4,
                bits: 4_294_967_295,
            },
            C {
                ty: "i64",
                json: "{\"t\":\"int\",\"v\":-9223372036854775808}",
                bytes: 8,
                bits: 0x8000_0000_0000_0000,
            },
            C {
                ty: "u64",
                json: "{\"t\":\"int\",\"v\":18446744073709551615}",
                bytes: 8,
                bits: 0xffff_ffff_ffff_ffff,
            },
            C {
                ty: "fp32",
                json: "{\"t\":\"float\",\"f32\":\"0x3fa00000\"}",
                bytes: 4,
                bits: 0x3fa0_0000,
            },
            C {
                ty: "fp64",
                json: "{\"t\":\"float\",\"f64\":\"0x8000000000000000\"}",
                bytes: 8,
                bits: 0x8000_0000_0000_0000,
            },
        ];
        for c in cases {
            let json: Value = serde_json::from_str(c.json).expect("json");
            let mut args = Args::new();
            scalar(&mut args, type_of(c.ty).expect("type"), &json).expect("scalar");
            let stored = args.bytes(0).expect("arg 0");
            assert_eq!(c.bytes, stored.len());
            for (i, byte) in stored.iter().enumerate() {
                assert_eq!((c.bits >> (i * 8)) as u8, *byte);
            }
        }
        let jsons = [
            ("i1", "{\"t\":\"int\",\"v\":2}"),
            ("u8", "{\"t\":\"int\",\"v\":-1}"),
            ("u64", "{\"t\":\"int\",\"v\":-1}"),
            ("u32", "{\"t\":\"int\",\"v\":4294967296}"),
        ];
        for (ty, text) in jsons {
            let json: Value = serde_json::from_str(text).expect("json");
            let mut args = Args::new();
            assert_eq!(
                Err(Error::IntRange),
                scalar(&mut args, type_of(ty).expect("type"), &json)
            );
        }
        let mut dummy = dummy_resolve;
        let json: Value = serde_json::from_str(
            "{\"grid\":[1,2,3],\"args\":[{\"name\":\"x\",\"t\":\"int\",\"v\":16}]}",
        )
        .expect("json");
        let op = json.as_object().expect("object");
        let params = [Param {
            name: "x",
            ty: Type::Pointer,
        }];
        let packed = pack(&params, op, &mut dummy).expect("pack");
        assert_eq!(Some(16), packed.args.integer(0));
        assert_eq!(Ok(0), scratch_bytes(op, 4, 0));
    }

    /// Port-added: type names, identifiers, pointer descriptors and missing
    /// arguments follow the checked ABI rules.
    #[test]
    fn port_added_types_identifiers_pointers_and_missing_arguments_are_checked() {
        assert_eq!(Ok(Type::Pointer), type_of("*fp16"));
        assert_eq!(Ok(Type::Pointer), type_of("*bf16"));
        assert_eq!(Ok(Type::Pointer), type_of("*i32"));
        assert_eq!(Err(Error::UnsupportedScalar), type_of(""));
        assert_eq!(Err(Error::UnsupportedScalar), type_of("pointer"));
        assert_eq!(Err(Error::UnsupportedScalar), type_of("*pointer"));
        assert_eq!(Err(Error::UnsupportedScalar), type_of("f16"));
        assert!(identifier("_x1"));
        assert!(!identifier(""));
        assert!(!identifier("1x"));
        assert!(!identifier("a-b"));
        assert!(!identifier("é"));

        let mut resolve = |v: &Value| {
            assert_eq!(v.get("t").and_then(Value::as_str), Some("tensor"));
            Ok(Some(64))
        };
        let op = json!({
            "grid": [2, 1, 1],
            "args": [
                {"name": "p", "t": "tensor", "shape": [2, 3], "offset": 0, "buf": 1},
                {"name": "n", "t": "bool", "v": false},
            ]
        });
        let params = [
            Param {
                name: "p",
                ty: Type::Pointer,
            },
            Param {
                name: "n",
                ty: Type::I1,
            },
        ];
        let packed = pack(&params, op.as_object().unwrap(), &mut resolve).expect("pack");
        assert_eq!(Some(64), packed.args.integer(0));
        // i1 bool false packs as 1 byte after the 8-byte pointer: verify the
        // pointer came first in parameter order and the scalar size.
        assert_eq!(Some(8), packed.args.bytes(0).map(|b| b.len()));
        assert_eq!(Some(1), packed.args.bytes(1).map(|b| b.len()));
        assert_eq!((packed.grid.x, packed.grid.y, packed.grid.z), (2, 1, 1));
        let mut dummy = dummy_resolve;
        let missing = [Param {
            name: "absent",
            ty: Type::I32,
        }];
        assert_eq!(
            Err(Error::MissingArgument),
            pack(&missing, op.as_object().unwrap(), &mut dummy).map(|_| ())
        );
        let bad_tensor = json!({
            "grid": [1, 1, 1],
            "args": [
                {"name": "p", "t": "tensor", "shape": [2, -1], "offset": 0, "buf": 1},
            ]
        });
        let pointer_params = [Param {
            name: "p",
            ty: Type::Pointer,
        }];
        assert_eq!(
            Err(Error::BadOperation),
            pack(&pointer_params, bad_tensor.as_object().unwrap(), &mut dummy).map(|_| ())
        );
    }
}
