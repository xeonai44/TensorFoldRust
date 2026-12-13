//! A block's launches as the forward issues them, tensors named by role, and
//! the check of each against a captured op.
//!
//! Port of `zig/src/families/deepseek_v41/block_calls.zig` (257 lines), with
//! serde_json in place of std.json.

use serde_json::Value;
use std::collections::HashMap;

/// A tensor's element type.
///
/// Upstream: `block_calls.zig:6  pub const Dt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dt {
    Bf16,
    F16,
    F32,
    F64,
    I8,
    U8,
    I16,
    I32,
    I64,
    Bool,
}

impl Dt {
    fn name(self) -> &'static str {
        match self {
            Dt::Bf16 => "bfloat16",
            Dt::F16 => "float16",
            Dt::F32 => "float32",
            Dt::F64 => "float64",
            Dt::I8 => "int8",
            Dt::U8 => "uint8",
            Dt::I16 => "int16",
            Dt::I32 => "int32",
            Dt::I64 => "int64",
            Dt::Bool => "bool",
        }
    }
}

/// Where a tensor's bytes live: one of our loader's weights, a named buffer of
/// the forward, or nothing (numel 0).
///
/// Upstream: `block_calls.zig:9  pub const Role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role<'a> {
    Weight(&'a str),
    /// Scope by prefix: "s." across windows (slot state, tables), "L`<i>`." its
    /// layer, anything else the window.
    Buf(&'a str),
    Empty,
}

/// One tensor argument.
///
/// Upstream: `block_calls.zig:16  pub const Tensor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor<'a> {
    pub role: Role<'a>,
    pub dt: Dt,
    pub shape: &'a [i64],
    pub stride: &'a [i64],
    /// Bytes from the role's first byte.
    pub offset: i64,
}

/// One launch argument.
///
/// Upstream: `block_calls.zig:25  pub const Arg`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arg<'a> {
    T(Tensor<'a>),
    I(i64),
    F(f64),
    B(bool),
    None,
    List(&'a [Arg<'a>]),
    /// The capture's table contents are not compared (an L2 prefetch list of
    /// addresses).
    OpaqueTable(Tensor<'a>),
}

/// A named argument.
///
/// Upstream: `block_calls.zig:36  pub const Named`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Named<'a> {
    pub name: &'a str,
    pub arg: Arg<'a>,
}

/// Where a call starts a scope: the window's or a layer's roles begin fresh
/// there.
///
/// Upstream: `block_calls.zig:39  pub const Begin`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Begin {
    #[default]
    None,
    Window,
    Layer,
}

impl Begin {
    fn rank(self) -> u8 {
        match self {
            Begin::None => 0,
            Begin::Window => 1,
            Begin::Layer => 2,
        }
    }
}

/// One launch as the forward issues it.
///
/// Upstream: `block_calls.zig:41  pub const Call`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Call<'a> {
    pub triton: bool,
    /// The forward's own step (positions, exchanges, Engram rows): no
    /// captured launch.
    pub glue: bool,
    pub begin: Begin,
    /// The compiled kernel's name (Triton) or `<extension>.<function>`.
    pub name: &'a str,
    pub grid: [i64; 3],
    pub args: &'a [Named<'a>],
    /// TF_DSV41_BRANCHES: issued on the side stream (same launch; checks
    /// compare launches).
    pub side: bool,
    /// The side stream first waits for every main-stream launch so far.
    pub fork: bool,
    /// The main stream first waits for the side stream.
    pub join: bool,
    /// TF_DSV41_PF_OVERLAP_SITE: on a side call, record side mark m after it.
    pub mark: u8,
    /// On a main call, wait for mark m only (a `join` still waits for all).
    pub wait: u8,
    /// TF_DSV41_MHC_DEFER: an mHC coefficient launch on the deferred stream.
    pub defer_side: bool,
    /// The main stream waits for it first (the coefficients' reader).
    pub defer_join: bool,
}

impl<'a> Default for Call<'a> {
    fn default() -> Call<'a> {
        Call {
            triton: false,
            glue: false,
            begin: Begin::None,
            name: "",
            grid: [1, 1, 1],
            args: &[],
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

/// TF_DSV41_MHC_DEFER_AT=exchange: move each deferred launch to just before
/// the next exchange or its join, in-region.
///
/// Upstream: `block_calls.zig:59  pub fn holdDeferred`.
pub fn hold_deferred(cs: &mut [Call<'_>]) {
    let mut i: usize = 0;
    while i < cs.len() {
        let c = cs[i];
        if !c.defer_side || c.defer_join || c.side || c.fork || c.join || c.begin != Begin::None {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < cs.len() && !cs[j].defer_join && !cs[j].defer_side && !is_exchange(&cs[j]) {
            j += 1;
        }
        if j == cs.len() || cs[j].defer_side {
            // No exchange or join after it: left where it was.
            i += 1;
            continue;
        }
        cs.copy_within(i + 1..j, i);
        cs[j - 1] = c;
        // Zig's loop increment lands at j; Rust's continue skips it.
        i = j;
    }
}

/// Whether the call is a collective exchange step of the forward
/// (`glue.exchange` / `glue.exchange_f32`).
///
/// Upstream: `block_calls.zig:74  pub fn isExchange`.
pub fn is_exchange(c: &Call<'_>) -> bool {
    c.glue && c.name.starts_with("glue.exchange")
}

/// The calls a capture records (the glue steps left out), in order; a
/// dropped step's scope start moves to the next.
///
/// Upstream: `block_calls.zig:79  pub fn launches`.
pub fn launches<'a>(cs: &[Call<'a>]) -> Vec<Call<'a>> {
    let mut out = Vec::new();
    let mut pending = Begin::None;
    for c in cs {
        if c.glue {
            if c.begin.rank() > pending.rank() {
                pending = c.begin;
            }
            continue;
        }
        let mut x = *c;
        if pending == Begin::Window || (pending == Begin::Layer && x.begin == Begin::None) {
            x.begin = pending;
        }
        pending = Begin::None;
        out.push(x);
    }
    out
}

/// Contiguous strides of `shape` (elements).
///
/// Upstream: `block_calls.zig:96  pub fn contiguous`.
pub fn contiguous(shape: &[i64]) -> Vec<i64> {
    let mut s = vec![0i64; shape.len()];
    let mut acc: i64 = 1;
    let mut i = shape.len();
    while i > 0 {
        i -= 1;
        s[i] = acc;
        acc *= shape[i].max(1);
    }
    s
}

/// Role -> captured storage key within its scope, learned as the check goes;
/// another key for a role is a mismatch.
///
/// Upstream: `block_calls.zig:124  pub const Roles`.
#[derive(Clone, Debug, Default)]
pub struct Roles {
    pub keys: HashMap<String, String>,
    /// Storage size a role maps to (the GPU run sizes its buffer from it).
    pub sizes: HashMap<String, u64>,
}

impl Roles {
    /// Forgets the roles whose scope ends at `b`: "L." at a layer, "L." and
    /// "w." at a window.
    ///
    /// Upstream: `block_calls.zig:131  pub fn begin`.
    pub fn begin(&mut self, b: Begin) {
        match b {
            Begin::None => {}
            Begin::Layer => self.end_scope("w."),
            Begin::Window => self.end_scope(""),
        }
    }

    /// Forgets every role but the persistent ("s.") ones and those starting
    /// with `prefix_keep`.
    ///
    /// Upstream: `block_calls.zig:140  pub fn endScope`.
    pub fn end_scope(&mut self, prefix_keep: &str) {
        let drop: Vec<String> = self
            .keys
            .keys()
            .filter(|k| !k.starts_with("s."))
            .filter(|k| prefix_keep.is_empty() || !k.starts_with(prefix_keep))
            .cloned()
            .collect();
        for k in drop {
            self.keys.remove(&k);
        }
    }
}

/// The first difference between `c` and the captured op `op` (none: they
/// agree); learns the roles' storage keys.
///
/// Upstream: `block_calls.zig:157  pub fn check`.
///
/// # Panics
/// When the capture lacks a field the comparison reads (upstream unwraps it
/// too).
pub fn check(
    c: &Call<'_>,
    op: &serde_json::Map<String, Value>,
    roles: &mut Roles,
) -> Option<String> {
    let name = op
        .get("name")
        .and_then(Value::as_str)
        .expect("a captured name");
    if name != c.name {
        return Some(format!("name {} vs captured {name}", c.name));
    }
    if c.triton {
        let g = op.get("grid").and_then(Value::as_array).expect("a grid");
        for (i, &x) in c.grid.iter().enumerate() {
            if g[i].as_i64().expect("a grid int") != x {
                return Some(format!(
                    "grid {:?} vs captured [{},{},{}]",
                    c.grid,
                    g[0].as_i64().expect("grid"),
                    g[1].as_i64().expect("grid"),
                    g[2].as_i64().expect("grid")
                ));
            }
        }
    }
    let got = op.get("args").and_then(Value::as_array).expect("args");
    if got.len() != c.args.len() {
        return Some(format!("{} args vs captured {}", c.args.len(), got.len()));
    }
    // This op's role -> buffer id (aliasing within the op).
    let mut keys: HashMap<String, i64> = HashMap::new();
    let bufs = op
        .get("buffers")
        .and_then(Value::as_array)
        .expect("buffers");
    for (i, (want, cap)) in c.args.iter().zip(got).enumerate() {
        if c.triton {
            let cn = cap
                .get("name")
                .and_then(Value::as_str)
                .expect("an arg name");
            if cn != want.name {
                return Some(format!("arg {i} named {} vs captured {cn}", want.name));
            }
        }
        if let Some(why) = arg_check(&want.arg, cap, roles, &mut keys, bufs) {
            let label = if want.name.is_empty() { "-" } else { want.name };
            return Some(format!("arg {i} ({label}): {why}"));
        }
    }
    None
}

fn arg_check(
    want: &Arg<'_>,
    cap: &Value,
    roles: &mut Roles,
    keys: &mut HashMap<String, i64>,
    bufs: &[Value],
) -> Option<String> {
    let o = cap.as_object().expect("an object");
    let t = o.get("t").and_then(Value::as_str).expect("a kind");
    match want {
        Arg::None => {
            if t == "none" {
                None
            } else {
                Some(format!("none vs {t}"))
            }
        }
        Arg::B(v) => {
            if t != "bool" {
                return Some(format!("bool vs {t}"));
            }
            let got = o.get("v").and_then(Value::as_bool).expect("a bool");
            if got == *v {
                None
            } else {
                Some(format!("{v} vs {got}"))
            }
        }
        Arg::I(v) => {
            if t != "int" {
                return Some(format!("int {v} vs {t}"));
            }
            let got = o.get("v").and_then(Value::as_i64).expect("an int");
            if got == *v {
                None
            } else {
                Some(format!("{v} vs {got}"))
            }
        }
        Arg::F(v) => {
            if t != "float" {
                return Some(format!("float vs {t}"));
            }
            let text = o.get("f64").and_then(Value::as_str).expect("f64 bits");
            let bits = u64::from_str_radix(&text[2..], 16).expect("hex bits");
            if bits == v.to_bits() {
                None
            } else {
                Some(format!("{v:e} vs {:e}", f64::from_bits(bits)))
            }
        }
        Arg::List(items) => {
            if t != "list" {
                return Some(format!("list vs {t}"));
            }
            let ci = o.get("items").and_then(Value::as_array).expect("items");
            if ci.len() != items.len() {
                return Some(format!("list of {} vs {}", items.len(), ci.len()));
            }
            for (j, (x, y)) in items.iter().zip(ci).enumerate() {
                if let Some(why) = arg_check(x, y, roles, keys, bufs) {
                    return Some(format!("[{j}] {why}"));
                }
            }
            None
        }
        Arg::T(w) | Arg::OpaqueTable(w) => {
            if t != "tensor" {
                return Some(format!("tensor vs {t}"));
            }
            let dtype = o.get("dtype").and_then(Value::as_str).expect("a dtype");
            if dtype != w.dt.name() {
                return Some(format!("dtype {} vs {dtype}", w.dt.name()));
            }
            let shape = o.get("shape").and_then(Value::as_array).expect("a shape");
            if !ints_eq(w.shape, shape) {
                return Some(format!("shape {:?} vs captured", w.shape));
            }
            let mut numel: i64 = 1;
            for &d in w.shape {
                numel *= d;
            }
            // An empty tensor: only its dtype and shape count.
            if numel == 0 {
                return None;
            }
            if !w.shape.is_empty()
                && !ints_eq(
                    w.stride,
                    o.get("stride").and_then(Value::as_array).expect("a stride"),
                )
            {
                return Some(format!("stride {:?} vs captured", w.stride));
            }
            match w.role {
                Role::Empty => Some(format!("empty role for a tensor of {numel} elements")),
                Role::Weight(name) => {
                    let Some(cw) = o.get("weight").and_then(Value::as_str) else {
                        return Some(format!("weight {name} vs a captured buffer"));
                    };
                    if cw != name {
                        return Some(format!("weight {name} vs {cw}"));
                    }
                    let offset = o.get("offset").and_then(Value::as_i64).expect("an offset");
                    if offset == w.offset {
                        None
                    } else {
                        Some(format!("offset {} vs {offset}", w.offset))
                    }
                }
                Role::Buf(role) => {
                    if let Some(cw) = o.get("weight").and_then(Value::as_str) {
                        return Some(format!("buffer {role} vs captured weight {cw}"));
                    }
                    let offset = o.get("offset").and_then(Value::as_i64).expect("an offset");
                    if offset != w.offset {
                        return Some(format!("{role} offset {} vs {offset}", w.offset));
                    }
                    let id = o.get("buf").and_then(Value::as_i64).expect("a buffer id");
                    // Within the op: the same role is the same buffer and two
                    // roles are two buffers.
                    if let Some(prev) = keys.get(role) {
                        if *prev != id {
                            return Some(format!("{role} is two captured buffers"));
                        }
                    } else {
                        for (k, v) in keys.iter() {
                            if *v == id {
                                return Some(format!("{role} and {k} are one captured buffer"));
                            }
                        }
                        keys.insert(role.to_string(), id);
                    }
                    let key = bufs
                        .iter()
                        .find(|b| b.get("id").and_then(Value::as_i64) == Some(id))
                        .map(|b| b.get("key").and_then(Value::as_str).expect("a buffer key"));
                    let Some(key) = key else {
                        return Some("no buffer entry".to_string());
                    };
                    match roles.keys.get_mut(role) {
                        Some(existing) => {
                            if existing != key {
                                return Some(format!("{role} moved to another captured storage"));
                            }
                        }
                        None => {
                            roles.keys.insert(role.to_string(), key.to_string());
                        }
                    }
                    let size: u64 = bufs
                        .iter()
                        .find(|b| b.get("id").and_then(Value::as_i64) == Some(id))
                        .and_then(|b| b.get("nbytes").and_then(Value::as_u64))
                        .unwrap_or(0);
                    let entry = roles.sizes.entry(role.to_string()).or_insert(0);
                    if *entry < size {
                        *entry = size;
                    }
                    None
                }
            }
        }
    }
}

fn ints_eq(w: &[i64], c: &[Value]) -> bool {
    if w.len() != c.len() {
        return false;
    }
    w.iter().zip(c).all(|(&x, y)| y.as_i64() == Some(x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream has no walk; the port pins the launch filtering with the
    /// scope-start carry and the deferred reordering.
    #[test]
    fn glue_steps_drop_and_scope_starts_move() {
        let calls = [
            Call {
                glue: true,
                begin: Begin::Window,
                ..Call::default()
            },
            Call {
                name: "k",
                ..Call::default()
            },
            Call {
                glue: true,
                begin: Begin::Layer,
                ..Call::default()
            },
            Call {
                name: "k2",
                begin: Begin::Window,
                ..Call::default()
            },
        ];
        let out = launches(&calls);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].name, "k");
        assert_eq!(out[0].begin, Begin::Window);
        assert_eq!(out[1].name, "k2");
        // A window start overrides, a layer start does not.
        assert_eq!(out[1].begin, Begin::Window);
    }

    /// Upstream has no walk; the port pins the deferred call moving before the
    /// next exchange.
    #[test]
    fn deferred_calls_move_before_the_next_exchange() {
        let mut calls = [
            Call {
                name: "a",
                ..Call::default()
            },
            Call {
                name: "coef",
                defer_side: true,
                ..Call::default()
            },
            Call {
                name: "b",
                ..Call::default()
            },
            Call {
                name: "glue.exchange",
                glue: true,
                ..Call::default()
            },
        ];
        hold_deferred(&mut calls);
        assert_eq!(calls.map(|c| c.name), ["a", "b", "coef", "glue.exchange"]);
        assert!(is_exchange(&calls[3]));
    }

    /// Upstream has no walk; the port pins the captured-op check over roles,
    /// aliasing and a moved storage.
    #[test]
    fn the_check_learns_roles_and_reports_mismatches() {
        let buf = "w.k";
        let shape = [2i64, 3];
        let stride = [3i64, 1];
        let args = [
            Named {
                name: "x",
                arg: Arg::T(Tensor {
                    role: Role::Buf(buf),
                    dt: Dt::Bf16,
                    shape: &shape,
                    stride: &stride,
                    offset: 0,
                }),
            },
            Named {
                name: "y",
                arg: Arg::I(7),
            },
        ];
        let c = Call {
            triton: true,
            name: "k",
            grid: [4, 1, 1],
            args: &args,
            ..Call::default()
        };
        let op = json!({
            "name": "k",
            "grid": [4, 1, 1],
            "args": [
                {"name": "x", "t": "tensor", "dtype": "bfloat16", "shape": [2, 3], "stride": [3, 1], "offset": 0, "buf": 5},
                {"name": "y", "t": "int", "v": 7}
            ],
            "buffers": [{"id": 5, "key": "storage-1", "nbytes": 4096}]
        });
        let op = op.as_object().expect("object");
        let mut roles = Roles::default();
        assert_eq!(check(&c, op, &mut roles), None);
        assert_eq!(roles.keys["w.k"], "storage-1");
        assert_eq!(roles.sizes["w.k"], 4096);

        let bad = json!({
            "name": "k",
            "grid": [4, 1, 1],
            "args": [
                {"name": "x", "t": "tensor", "dtype": "bfloat16", "shape": [2, 3], "stride": [3, 1], "offset": 0, "buf": 6},
                {"name": "y", "t": "int", "v": 8}
            ],
            "buffers": [{"id": 6, "key": "storage-2", "nbytes": 4096}]
        });
        let why = check(&c, bad.as_object().expect("object"), &mut roles).expect("a mismatch");
        assert!(why.contains("moved to another captured storage"), "{why}");
    }

    /// `ints_eq` and `contiguous` are pinned directly.
    #[test]
    fn the_small_helpers_agree() {
        assert!(ints_eq(&[1, 2], &[json!(1), json!(2)]));
        assert!(!ints_eq(&[1, 2], &[json!(1)]));
        assert!(!ints_eq(&[1, 2], &[json!(2), json!(1)]));
        assert_eq!(contiguous(&[2, 3]), [3, 1]);
        assert_eq!(contiguous(&[2, 0]), [1, 1]);
    }
}
