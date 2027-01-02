//! Host-safe `calls_check` capture seam over the owned emitter calls
//! ([`crate::block_window::OCall`]): the per-window comparison, dataflow,
//! variant gate and log lines of [`crate::calls_check_host::check_windows`],
//! without borrowing an arena call list.
//!
//! Mirrors `zig/src/families/deepseek_v41/calls_check.zig:333`-`:382`
//! (`checkAll`'s window loop) over owned calls: `OCall`/`OArg` are converted
//! one call at a time for the Triton variant gate, while argument checks and
//! dataflow bindings read the owned tree directly. Labelled adaptation: the
//! Triton variant gate only sees scalar/tensor arguments (lists are passed as
//! an empty list; emitter Triton launches carry no list arguments).

use std::collections::HashMap;
use std::path::Path;

use serde_json::{Map, Value};

use crate::aot_host::Variants;
use crate::block_calls::{Arg, Begin, Call, Dt, Named, Role, Roles, Tensor};
use crate::block_window::{OArg, OCall, ORole};
use crate::calls_check::{Error as CaptureError, Window};
use crate::calls_check_host::{CheckError, aot_variants_from_dir, capture_plan, options_notices};
use crate::config::Config;
use crate::triton_call;

fn rank(b: Begin) -> u8 {
    match b {
        Begin::None => 0,
        Begin::Window => 1,
        Begin::Layer => 2,
    }
}

/// `block_calls.launches` over owned calls (`block_calls.zig:79`).
#[must_use]
pub fn owned_launches(cs: &[OCall]) -> Vec<OCall> {
    let mut out = Vec::new();
    let mut pending = Begin::None;
    for c in cs {
        if c.glue {
            if rank(c.begin) > rank(pending) {
                pending = c.begin;
            }
            continue;
        }
        let mut x = c.clone();
        if pending == Begin::Window || (pending == Begin::Layer && x.begin == Begin::None) {
            x.begin = pending;
        }
        pending = Begin::None;
        out.push(x);
    }
    out
}

fn dt_name(dt: Dt) -> &'static str {
    match dt {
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

fn ints_eq(w: &[i64], c: &[Value]) -> bool {
    w.len() == c.len() && w.iter().zip(c).all(|(&x, y)| y.as_i64() == Some(x))
}

fn arg_check_owned(
    want: &OArg,
    cap: &Value,
    roles: &mut Roles,
    keys: &mut HashMap<String, i64>,
    bufs: &[Value],
) -> Option<String> {
    let o = cap.as_object().expect("an object");
    let t = o.get("t").and_then(Value::as_str).expect("a kind");
    match want {
        OArg::None => {
            if t == "none" {
                None
            } else {
                Some(format!("none vs {t}"))
            }
        }
        OArg::B(v) => {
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
        OArg::I(v) => {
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
        OArg::F(v) => {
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
        OArg::List(items) => {
            if t != "list" {
                return Some(format!("list vs {t}"));
            }
            let ci = o.get("items").and_then(Value::as_array).expect("items");
            if ci.len() != items.len() {
                return Some(format!("list of {} vs {}", items.len(), ci.len()));
            }
            for (j, (x, y)) in items.iter().zip(ci).enumerate() {
                if let Some(why) = arg_check_owned(x, y, roles, keys, bufs) {
                    return Some(format!("[{j}] {why}"));
                }
            }
            None
        }
        OArg::T(w) | OArg::OpaqueTable(w) => {
            if t != "tensor" {
                return Some(format!("tensor vs {t}"));
            }
            let dtype = o.get("dtype").and_then(Value::as_str).expect("a dtype");
            if dtype != dt_name(w.dt) {
                return Some(format!("dtype {} vs {dtype}", dt_name(w.dt)));
            }
            let shape = o.get("shape").and_then(Value::as_array).expect("a shape");
            if !ints_eq(&w.shape, shape) {
                return Some(format!("shape {:?} vs captured", w.shape));
            }
            let mut numel: i64 = 1;
            for &d in &w.shape {
                numel *= d;
            }
            if numel == 0 {
                return None;
            }
            if !w.shape.is_empty()
                && !ints_eq(
                    &w.stride,
                    o.get("stride").and_then(Value::as_array).expect("a stride"),
                )
            {
                return Some(format!("stride {:?} vs captured", w.stride));
            }
            match &w.role {
                ORole::Empty => Some(format!("empty role for a tensor of {numel} elements")),
                ORole::Weight(name) => {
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
                ORole::Buf(role) => {
                    if let Some(cw) = o.get("weight").and_then(Value::as_str) {
                        return Some(format!("buffer {role} vs captured weight {cw}"));
                    }
                    let offset = o.get("offset").and_then(Value::as_i64).expect("an offset");
                    if offset != w.offset {
                        return Some(format!("{role} offset {} vs {offset}", w.offset));
                    }
                    let id = o.get("buf").and_then(Value::as_i64).expect("a buffer id");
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
                        keys.insert(role.clone(), id);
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
                            roles.keys.insert(role.clone(), key.to_owned());
                        }
                    }
                    let size: u64 = bufs
                        .iter()
                        .find(|b| b.get("id").and_then(Value::as_i64) == Some(id))
                        .and_then(|b| b.get("nbytes").and_then(Value::as_u64))
                        .unwrap_or(0);
                    let entry = roles.sizes.entry(role.clone()).or_insert(0);
                    if *entry < size {
                        *entry = size;
                    }
                    None
                }
            }
        }
    }
}

/// `block_calls.check` over an owned call (`block_calls.zig:157`).
///
/// # Panics
/// When the capture lacks a field the comparison reads (upstream unwraps too).
pub fn check_owned(c: &OCall, op: &Map<String, Value>, roles: &mut Roles) -> Option<String> {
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
        if let Some(why) = arg_check_owned(&want.arg, cap, roles, &mut keys, bufs) {
            let label = if want.name.is_empty() {
                "-"
            } else {
                &want.name
            };
            return Some(format!("arg {i} ({label}): {why}"));
        }
    }
    None
}

fn owned_bindings(
    want: &OArg,
    cap: &Value,
    out: &mut Vec<crate::calls_check::Binding>,
) -> Result<(), CaptureError> {
    match want {
        OArg::List(items) => {
            let got = cap
                .get("items")
                .and_then(Value::as_array)
                .ok_or(CaptureError::BadJson)?;
            for (x, y) in items.iter().zip(got.iter()) {
                owned_bindings(x, y, out)?;
            }
        }
        OArg::T(t) | OArg::OpaqueTable(t) => {
            if let ORole::Buf(r) = &t.role {
                if let Some(id) = cap.get("buf").and_then(Value::as_i64) {
                    let mut numel: i64 = 1;
                    for d in &t.shape {
                        numel = numel.saturating_mul(*d);
                    }
                    if numel > 0 {
                        out.push(crate::calls_check::Binding {
                            role: r.clone(),
                            id,
                        });
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn str_field<'a>(o: &'a Map<String, Value>, name: &str) -> Result<&'a str, CaptureError> {
    o.get(name)
        .and_then(Value::as_str)
        .ok_or(CaptureError::BadJson)
}

fn bump(list: &mut Vec<(String, u32)>, role: &str) {
    if let Some(e) = list.iter_mut().find(|(k, _)| k == role) {
        e.1 += 1;
    } else {
        list.push((role.to_owned(), 1));
    }
}

/// The window dataflow tracker over owned calls (`calls_check.zig:78  Flow`).
#[derive(Clone, Debug, Default)]
pub struct OwnedFlow {
    pub last: HashMap<String, (String, String)>,
    pub glue: Vec<(String, u32)>,
    pub inputs: Vec<(String, u32)>,
    pub glued: std::collections::HashSet<String>,
    pub miswired: u32,
}

impl OwnedFlow {
    pub fn begin(&mut self, b: Begin) {
        if b == Begin::None {
            return;
        }
        self.last.retain(|k, _| {
            if k.starts_with("s.") {
                return true;
            }
            !(b == Begin::Window || !k.starts_with("w."))
        });
        self.glued.retain(|k| {
            if k.starts_with("s.") {
                return true;
            }
            !(b == Begin::Window || !k.starts_with("w."))
        });
    }

    pub fn glue_call(&mut self, c: &OCall) {
        for x in &c.args {
            if let OArg::T(t) = &x.arg {
                if let ORole::Buf(b) = &t.role {
                    self.glued.insert(b.clone());
                }
            }
        }
    }

    pub fn call(
        &mut self,
        c: &OCall,
        op: &Map<String, Value>,
        log: &mut String,
        at: &str,
    ) -> Result<(), CaptureError> {
        let mut bs = Vec::new();
        let got = op
            .get("args")
            .and_then(Value::as_array)
            .ok_or(CaptureError::BadJson)?;
        let m = c.args.len().min(got.len());
        for i in 0..m {
            owned_bindings(&c.args[i].arg, &got[i], &mut bs)?;
        }
        let bufs = op
            .get("buffers")
            .and_then(Value::as_array)
            .ok_or(CaptureError::BadJson)?;
        for b in &bs {
            let Some(o) = bufs
                .iter()
                .filter_map(Value::as_object)
                .find(|v| v.get("id").and_then(Value::as_i64) == Some(b.id))
            else {
                continue;
            };
            let Some(before) = o.get("before") else {
                continue;
            };
            let Some(before) = before.as_str() else {
                continue;
            };
            let key = str_field(o, "key")?;
            let after = str_field(o, "after")?;
            if let Some(h) = self.last.get(&b.role) {
                if h.1 != before {
                    bump(&mut self.glue, &b.role);
                }
                continue;
            }
            if !b.role.starts_with("s.") && before == after {
                bump(&mut self.inputs, &b.role);
            }
            let read = before == after && !self.glued.contains(&b.role);
            if read {
                let mut hit: Option<&str> = None;
                for (role, (storage, digest)) in &self.last {
                    if storage == key && digest == before {
                        hit = Some(role.as_str());
                        break;
                    }
                }
                if let Some(role) = hit {
                    self.miswired += 1;
                    log.push_str(&format!(
                        "  {at} {}: {} first read holds what {role} last held\n",
                        c.name, b.role
                    ));
                }
            }
        }
        for b in &bs {
            let Some(o) = bufs
                .iter()
                .filter_map(Value::as_object)
                .find(|v| v.get("id").and_then(Value::as_i64) == Some(b.id))
            else {
                continue;
            };
            self.last.insert(
                b.role.clone(),
                (
                    str_field(o, "key")?.to_owned(),
                    str_field(o, "after")?.to_owned(),
                ),
            );
        }
        Ok(())
    }
}

fn arg_for_variants(a: &OArg) -> Arg<'_> {
    match a {
        OArg::T(t) | OArg::OpaqueTable(t) => {
            let role = match &t.role {
                ORole::Weight(w) => Role::Weight(w),
                ORole::Buf(b) => Role::Buf(b),
                ORole::Empty => Role::Empty,
            };
            let tensor = Tensor {
                role,
                dt: t.dt,
                shape: &t.shape,
                stride: &t.stride,
                offset: t.offset,
            };
            if matches!(a, OArg::T(_)) {
                Arg::T(tensor)
            } else {
                Arg::OpaqueTable(tensor)
            }
        }
        OArg::I(v) => Arg::I(*v),
        OArg::F(v) => Arg::F(*v),
        OArg::B(v) => Arg::B(*v),
        OArg::None => Arg::None,
        OArg::List(_) => Arg::List(&[]),
    }
}

pub(crate) fn variant_check(
    v: &mut Variants<'_>,
    c: &OCall,
    op: &Map<String, Value>,
) -> Result<Option<String>, triton_call::Error> {
    if !c.triton {
        return Ok(None);
    }
    let args: Vec<Named<'_>> = c
        .args
        .iter()
        .map(|x| Named {
            name: &x.name,
            arg: arg_for_variants(&x.arg),
        })
        .collect();
    let call = Call {
        triton: c.triton,
        glue: c.glue,
        begin: c.begin,
        name: &c.name,
        grid: c.grid,
        args: &args,
        side: c.side,
        fork: c.fork,
        join: c.join,
        mark: c.mark,
        wait: c.wait,
        defer_side: c.defer_side,
        defer_join: c.defer_join,
    };
    v.check(&call, op)
}

fn layers_text(layers: &[u32]) -> String {
    let parts: Vec<String> = layers.iter().map(u32::to_string).collect();
    format!("{{ {} }}", parts.join(", "))
}

/// `checkAll`'s per-window compare/log loop over owned calls
/// (`calls_check.zig:333`-`:382`), the owned counterpart of
/// [`crate::calls_check_host::check_windows`].
///
/// # Errors
/// [`CheckError::InvalidInput`] when windows and emitted lists differ in
/// length or a launch has no post-glue slot; otherwise the capture/variant
/// errors of a call check.
pub fn check_windows_owned<'v>(
    windows: &[Window],
    emitted: &[Vec<OCall>],
    mut variants: Option<&mut Variants<'v>>,
    log: &mut String,
    show: usize,
) -> Result<usize, CheckError> {
    if windows.len() != emitted.len() {
        return Err(CheckError::InvalidInput);
    }
    let mut bad: usize = 0;
    let mut roles = Roles::default();
    let mut flow = OwnedFlow::default();
    let mut last_set = String::new();
    for (win, all) in windows.iter().zip(emitted) {
        if last_set != win.set {
            roles = Roles::default();
            flow.last.clear();
        }
        last_set.clone_from(&win.set);
        let cs = owned_launches(all);
        let mut equal: usize = 0;
        let mut shown: usize = 0;
        let m = cs.len().min(win.ops.len());
        let mut g: usize = 0;
        for (i, (c, op)) in cs[..m].iter().zip(win.ops[..m].iter()).enumerate() {
            roles.begin(c.begin);
            while g < all.len() && all[g].glue {
                flow.begin(all[g].begin);
                flow.glue_call(&all[g]);
                g += 1;
            }
            if g >= all.len() {
                return Err(CheckError::InvalidInput);
            }
            flow.begin(all[g].begin);
            g += 1;
            let at = format!("{} {} #{}", win.set, win.phase, i);
            flow.call(c, op, log, &at)?;
            let vwhy = match variants.as_mut() {
                Some(v) => variant_check(v, c, op)?,
                None => None,
            };
            if let Some(why) = vwhy {
                bad += 1;
                if shown < show {
                    log.push_str(&format!(
                        "  {} {} #{} {}: variant: {why}\n",
                        win.set, win.phase, i, c.name
                    ));
                }
                shown += 1;
            }
            if let Some(why) = check_owned(c, op, &mut roles) {
                bad += 1;
                if shown < show {
                    log.push_str(&format!(
                        "  {} {} #{} {}: {why}\n",
                        win.set, win.phase, i, c.name
                    ));
                }
                shown += 1;
            } else {
                equal += 1;
            }
        }
        if cs.len() != win.ops.len() {
            bad += 1;
        }
        log.push_str(&format!(
            "{} {} (layers {}, n {}, from {}): {}/{} calls equal, {} emitted\n",
            win.set,
            win.phase,
            layers_text(&win.layers),
            win.n,
            win.start,
            equal,
            win.ops.len(),
            cs.len()
        ));
    }
    log.push_str(&format!(
        "dataflow: {} first reads hold another role's bytes; roles written between calls by uncaptured ops (reads):",
        flow.miswired
    ));
    for (k, v) in &flow.glue {
        log.push_str(&format!(" {k}={v}"));
    }
    match variants {
        Some(v) => log.push_str(&format!(
            "\nTriton variants: {} calls, {} picked wrong",
            v.checked, v.wrong
        )),
        None => log.push_str("\nTriton variants: not checked (no aot.json with constexprs)"),
    }
    log.push_str("\nread-only first touches (inputs glue fills; in-place updates not listed):");
    for (k, v) in &flow.inputs {
        log.push_str(&format!(" {k}={v}"));
    }
    log.push('\n');
    Ok(bad + flow.miswired as usize)
}

/// The capture-dir driver over the owned seam: `checkAll`'s front half
/// ([`capture_plan`]), option notices, `aot.json` variant gate, and owned
/// emission of every capture window (`block_prefill.emitPrefill` for prefill
/// windows, `block.emit` for decode windows), compared through
/// [`check_windows_owned`] (`calls_check.zig:312  checkAll`).
///
/// # Errors
/// [`CheckError::Capture`] for capture read/parse errors,
/// [`CheckError::Window`] when a window's emitter refuses, [`CheckError::Spec`]
/// for an `aot.json` descriptor error, or the call-check errors of
/// [`check_windows_owned`].
pub fn check_all_owned(
    dir: &Path,
    experts: &str,
    log: &mut String,
    show: usize,
) -> Result<usize, CheckError> {
    let plan = capture_plan(dir, experts).map_err(CheckError::Capture)?;
    log.push_str(&options_notices(&plan.options));
    let specs = aot_variants_from_dir(dir).map_err(CheckError::Spec)?;
    let mut variants = specs.as_ref().map(|s| Variants::new(s));
    let cfg = Config::default();
    let mut emitted = Vec::with_capacity(plan.windows.len());
    for win in &plan.windows {
        let all = if win.prefill {
            crate::block_prefill_window::emit_prefill(
                &cfg,
                &plan.widths,
                plan.options,
                &win.layers,
                win.n,
                win.start,
                true,
            )
        } else {
            crate::block_window::emit(
                &cfg,
                &plan.widths,
                plan.options,
                &win.layers,
                win.n,
                win.start,
                true,
            )
        }
        .map_err(CheckError::Window)?;
        emitted.push(all);
    }
    check_windows_owned(&plan.windows, &emitted, variants.as_mut(), log, show)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Options;
    use crate::block_window::{ONamed, ORole};
    use crate::calls_check::Window;
    use crate::config::Config;
    use crate::widths_listing::{parse_dense, parse_experts};
    use serde_json::json;

    fn widths() -> crate::block::Widths {
        let mut w = crate::block::Widths::default();
        parse_dense(&mut w, include_str!("../fixtures/dense-k2.txt")).unwrap();
        parse_experts(&mut w, include_str!("../fixtures/expert-k2.txt")).unwrap();
        w
    }

    fn arg_json(
        a: &OArg,
        roles: &mut HashMap<String, i64>,
        used: &mut Vec<i64>,
    ) -> serde_json::Value {
        match a {
            OArg::T(t) | OArg::OpaqueTable(t) => {
                let mut m = serde_json::Map::new();
                m.insert("t".to_owned(), json!("tensor"));
                m.insert("dtype".to_owned(), json!(dt_name(t.dt)));
                m.insert("shape".to_owned(), json!(t.shape));
                let numel: i64 = t.shape.iter().product::<i64>().max(0);
                if numel == 0 {
                    return Value::Object(m);
                }
                m.insert("stride".to_owned(), json!(t.stride));
                match &t.role {
                    ORole::Weight(w) => {
                        m.insert("weight".to_owned(), json!(w));
                        m.insert("offset".to_owned(), json!(t.offset));
                    }
                    ORole::Buf(b) => {
                        let next = roles.len() as i64 + 1;
                        let id = *roles.entry(b.clone()).or_insert(next);
                        used.push(id);
                        m.insert("buf".to_owned(), json!(id));
                        m.insert("offset".to_owned(), json!(t.offset));
                    }
                    ORole::Empty => {}
                }
                Value::Object(m)
            }
            OArg::I(v) => json!({"t": "int", "v": v}),
            OArg::F(v) => json!({"t": "float", "f64": format!("0x{:016x}", v.to_bits())}),
            OArg::B(v) => json!({"t": "bool", "v": v}),
            OArg::None => json!({"t": "none"}),
            OArg::List(items) => {
                let inner: Vec<Value> = items.iter().map(|y| arg_json(y, roles, used)).collect();
                json!({"t": "list", "items": inner})
            }
        }
    }

    fn op_for_call(c: &OCall, roles: &mut HashMap<String, i64>) -> serde_json::Value {
        let mut args = Vec::new();
        let mut used = Vec::new();
        for x in &c.args {
            let mut v = arg_json(&x.arg, roles, &mut used);
            if let Value::Object(m) = &mut v {
                m.insert("name".to_owned(), json!(x.name));
            }
            args.push(v);
        }
        used.sort_unstable();
        used.dedup();
        let bufs: Vec<Value> = used
            .iter()
            .map(|id| {
                json!({
                    "id": id,
                    "key": format!("storage-{id}"),
                    "nbytes": 1u64 << 20,
                    "before": format!("d{id}"),
                    "after": format!("d{id}")
                })
            })
            .collect();
        let mut m = serde_json::Map::new();
        m.insert("name".to_owned(), json!(c.name));
        if c.triton {
            m.insert("grid".to_owned(), json!(c.grid));
        }
        m.insert("args".to_owned(), Value::Array(args));
        m.insert("buffers".to_owned(), Value::Array(bufs));
        Value::Object(m)
    }

    /// Port-added: the owned seam compares a real emitted prefill call list
    /// against captured ops built from it, using `check_windows`' exact log
    /// format and the owned dataflow tracker.
    #[test]
    fn check_windows_owned_compares_emitted_prefill_calls_against_captures() {
        let cfg = Config::default();
        let w = widths();
        let o = Options {
            gm_v2: crate::knob_types::GmMode::One,
            ..Options::default()
        };
        let launched: Vec<OCall> = owned_launches(
            &crate::block_prefill_window::emit_prefill(&cfg, &w, o, &[0], 8, 0, false).unwrap(),
        );
        let mut roles = HashMap::new();
        let ops: Vec<Map<String, Value>> = launched
            .iter()
            .map(|c| op_for_call(c, &mut roles).as_object().unwrap().clone())
            .collect();
        let ws = [Window {
            set: "s".to_owned(),
            phase: "p8".to_owned(),
            layers: vec![0],
            n: 8,
            start: 0,
            ops,
            prefill: true,
        }];
        let all =
            [crate::block_prefill_window::emit_prefill(&cfg, &w, o, &[0], 8, 0, false).unwrap()];
        let mut log = String::new();
        let bad = check_windows_owned(&ws, &all, None, &mut log, 4).unwrap();
        assert!(log.contains("s p8 (layers { 0 }, n 8, from 0): "), "{log}");
        assert!(log.contains("/") && log.contains("calls equal, "), "{log}");
        assert_eq!(bad, 0, "{log}");
        assert!(
            log.contains("dataflow: 0 first reads hold another role's bytes"),
            "{log}"
        );
    }

    /// Port-added: the owned seam reports mismatches, caps shown lines, flags
    /// length mismatches and tracks glue/flow/dataflow like `check_windows`.
    #[test]
    fn check_windows_owned_reports_mismatches_and_keeps_log_format() {
        let mk = |name: &str| OCall {
            triton: false,
            glue: false,
            begin: Begin::None,
            name: name.to_owned(),
            grid: [1, 1, 1],
            args: vec![ONamed {
                name: "x".to_owned(),
                arg: OArg::I(1),
            }],
            side: false,
            fork: false,
            join: false,
            mark: 0,
            wait: 0,
            defer_side: false,
            defer_join: false,
        };
        let ok_op = |name: &str| {
            json!({"name": name, "args": [{"t": "int", "v": 1}], "buffers": []})
                .as_object()
                .unwrap()
                .clone()
        };
        let ws = [Window {
            set: "s".to_owned(),
            phase: "w16".to_owned(),
            layers: vec![0, 1],
            n: 16,
            start: 100,
            ops: vec![ok_op("k.a"), ok_op("other"), ok_op("other2")],
            prefill: false,
        }];
        let all = [vec![mk("k.a"), mk("k.b"), mk("k.c")]];
        let mut log = String::new();
        let bad = check_windows_owned(&ws, &all, None, &mut log, 1).unwrap();
        assert_eq!(bad, 2);
        assert!(
            log.contains("  s w16 #1 k.b: name k.b vs captured other\n"),
            "{log}"
        );
        assert!(!log.contains("#2 k.c: name"), "show cap: {log}");
        assert!(
            log.contains("s w16 (layers { 0, 1 }, n 16, from 100): 1/3 calls equal, 3 emitted\n"),
            "{log}"
        );
        assert!(log.contains("Triton variants: not checked"), "{log}");

        // Length mismatch adds one; parallel lengths must agree.
        let ws_short = [Window {
            set: "s".to_owned(),
            phase: "w16".to_owned(),
            layers: vec![0],
            n: 16,
            start: 100,
            ops: vec![ok_op("k.a")],
            prefill: false,
        }];
        let mut log2 = String::new();
        assert_eq!(
            check_windows_owned(&ws_short, &all, None, &mut log2, 2).unwrap(),
            1
        );
        assert!(log2.contains("1/1 calls equal, 3 emitted\n"), "{log2}");
        assert_eq!(
            check_windows_owned(&ws, &[], None, &mut String::new(), 1),
            Err(CheckError::InvalidInput)
        );
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-dsv41-calls-check-owned-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_weights(dir: &std::path::Path) {
        let mut dense = crate::block::Widths::default();
        parse_dense(&mut dense, include_str!("../fixtures/dense-k2.txt")).unwrap();
        let k2 = dense.k2("L40.attn.wkv").unwrap();
        dense.dense.insert("dspark.main_proj".to_owned(), k2);
        let mut root = serde_json::Map::new();
        for (name, k2) in &dense.dense {
            root.insert(format!("{name}.trellis"), json!({"shape": [1, 1, k2 * 8]}));
        }
        std::fs::write(dir.join("weights.json"), Value::Object(root).to_string()).unwrap();
    }

    fn write_ops(
        dir: &std::path::Path,
        set: &str,
        phase: &str,
        all: &[OCall],
        roles: &mut HashMap<String, i64>,
    ) -> usize {
        let launched = owned_launches(all);
        let mut lines = Vec::new();
        for c in &launched {
            let mut op = op_for_call(c, roles).as_object().unwrap().clone();
            op.insert("set".to_owned(), json!(set));
            op.insert("phase".to_owned(), json!(phase));
            lines.push(Value::Object(op).to_string());
        }
        std::fs::write(dir.join("ops.jsonl"), lines.join("\n")).unwrap();
        launched.len()
    }

    /// Port-added: `checkDraft` (`dspark_emit.zig:490`-`:542`) over the owned
    /// seam: reads the dSpark capture's weights and phases, emits each phase
    /// through `phaseCalls` (i1 here) and logs the phase/dataflow/variant
    /// summary with zero mismatches.
    #[test]
    fn check_draft_owned_drives_a_dspark_capture_phase() {
        let experts = include_str!("../fixtures/expert-k2.txt");
        let cfg = Config::default();
        let mut w = widths();
        let k2 = w.k2("L40.attn.wkv").unwrap();
        w.dense.insert("dspark.main_proj".to_owned(), k2);
        let dir = temp_dir("draft");
        write_weights(&dir);
        std::fs::write(dir.join("meta.json"), r#"{"prompt": 17}"#).unwrap();
        let o = Options {
            taps: true,
            ..Options::default()
        };
        let all = crate::dspark_emit_window::emit_ingest(&cfg, &w, o, 1, 0).unwrap();
        let mut roles = HashMap::new();
        let n = write_ops(&dir, "P", "i1", &all, &mut roles);
        assert!(n > 0);
        let mut log = String::new();
        let bad = crate::dspark_phases::check_draft(&dir, experts, &mut log, 4).unwrap();
        assert_eq!(bad, 0, "{log}");
        assert!(log.contains("P i1 (n 1): "), "{log}");
        assert!(
            log.contains(&format!("/{n} calls equal, {n} emitted\n")),
            "{log}"
        );
        assert!(
            log.contains("dataflow: 0 miswired; glue-written roles:"),
            "{log}"
        );
        assert!(log.contains("\ninputs:"), "{log}");
        // malformed/missing capture refuses through DriverError
        assert_eq!(
            crate::dspark_phases::check_draft(&dir.join("missing"), experts, &mut String::new(), 4),
            Err(CheckError::Capture(CaptureError::Io))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: `checkAll` over the owned seam
    /// (`calls_check.zig:312`-`:382`) as a capture-dir driver: capture_plan
    /// derives widths/options from weights/meta/ops, the window is re-emitted
    /// by `emitPrefill` and compared through `check_windows_owned`.
    #[test]
    fn check_all_owned_drives_a_capture_dir_through_the_owned_seam() {
        let experts = include_str!("../fixtures/expert-k2.txt");
        let cfg = Config::default();
        let w = widths();
        let dir = temp_dir("checkall");
        write_weights(&dir);
        std::fs::write(
            dir.join("meta.json"),
            r#"{"prompt": 100, "windows": [], "sets": {"a": {"layers": [0]}}}"#,
        )
        .unwrap();
        let o = Options {
            gm_v2: crate::knob_types::GmMode::One,
            ..Options::default()
        };
        let all =
            crate::block_prefill_window::emit_prefill(&cfg, &w, o, &[0], 8, 100, true).unwrap();
        let mut roles = HashMap::new();
        let n = write_ops(&dir, "a", "p8", &all, &mut roles);
        assert!(n > 0);
        let mut log = String::new();
        let bad = check_all_owned(&dir, experts, &mut log, 4).unwrap();
        assert_eq!(bad, 0, "{log}");
        assert!(
            log.contains("a p8 (layers { 0 }, n 8, from 100): "),
            "{log}"
        );
        assert!(
            log.contains(&format!("/{n} calls equal, {n} emitted\n")),
            "{log}"
        );
        assert!(
            log.contains("dataflow: 0 first reads hold another role's bytes"),
            "{log}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
