//! `tf-dsv41 check`: host planning against a capture's launches (widths from
//! weights.json, options from meta.json, windows from ops.jsonl, routed K2s,
//! R1 signature, dataflow of buffer bindings and Triton variant choice).
//!
//! Host subset of `zig/src/families/deepseek_v41/calls_check.zig` (383
//! lines): [`widths_from_capture`] (`:13`), [`bindings`] (`:62`), [`Binding`]
//! (`:75`), [`Flow`] (`:78`, `begin` `:90`, `glueCall` `:108`, `call`
//! `:113`), [`options_of`] (`:169`), [`Window`] (`:199`), [`windows`]
//! (`:202`), [`gm_widths`] (`:245`), [`r1_sig`] (`:263`), [`r1_sig_of`]
//! (`:279`), [`gm_mode`] (`:285`). The capture replay emitters
//! (`checkAll` `:338`, `planAll` `:29`) need the unported `block`/`block_prefill`
//! call emitters, and [`Variants`] (`:304`) needs the unported `triton_call`
//! split plus `cuda::aot` specs; both stay documented gaps (no upstream
//! inline tests; port-added walks here cover the host surface).
//!
//! Labelled adaptations: owned `serde_json::Value` maps and named temp-free
//! text/dir readers replace `std.json` arena parsing and `std.Io.Dir`; the
//! `Flow` log is appended to a `String` rather than a writer.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::{Map, Value};

use crate::block::Options;
use crate::block_calls::{Arg, Begin, Call, Role};
use crate::knob_types::GmMode;
pub use crate::block::Widths;

/// The module's refusal (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadJson,
    Invalid,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadJson => "BadJson",
            Error::Invalid => "Invalid",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

impl From<crate::widths_listing::Error> for Error {
    fn from(_: crate::widths_listing::Error) -> Self {
        Error::Invalid
    }
}

pub(crate) fn str_field<'a>(o: &'a Map<String, Value>, name: &str) -> Result<&'a str, Error> {
    o.get(name)
        .and_then(Value::as_str)
        .ok_or(Error::BadJson)
}

fn int_field(o: &Map<String, Value>, name: &str) -> Result<i64, Error> {
    o.get(name)
        .and_then(Value::as_i64)
        .ok_or(Error::BadJson)
}

/// Dense K2s from the capture's weights.json (each "<prefix>.trellis"), the
/// experts' ranges from a listing (`calls_check.zig:13  widthsFromCapture`).
///
/// # Errors
/// [`Error::BadJson`] for malformed JSON or missing fields.
pub fn widths_from_capture(weights_json: &str, experts: &str) -> Result<Widths, Error> {
    let mut w = Widths::default();
    let root: Value = serde_json::from_str(weights_json).map_err(|_| Error::BadJson)?;
    let root = root.as_object().ok_or(Error::BadJson)?;
    for (name, value) in root {
        let Some(prefix) = name.strip_suffix(".trellis") else {
            continue;
        };
        let shape = value
            .get("shape")
            .and_then(Value::as_array)
            .ok_or(Error::BadJson)?;
        if shape.len() != 3 {
            continue;
        }
        let k = shape[2].as_i64().ok_or(Error::BadJson)?;
        if k <= 0 || k % 8 != 0 {
            return Err(Error::Invalid);
        }
        w.dense.insert(prefix.to_owned(), (k / 8) as u32);
    }
    crate::widths_listing::parse_experts(&mut w, experts)?;
    Ok(w)
}

/// (role, captured buffer id) of every buffer-backed tensor of a call (its
/// arguments and the capture's, same shape)
/// (`calls_check.zig:62  bindings`).
///
/// # Errors
/// [`Error::BadJson`] for a malformed capture item list.
pub fn bindings(want: &Arg<'_>, cap: &Value, out: &mut Vec<Binding>) -> Result<(), Error> {
    match want {
        Arg::List(items) => {
            let got = cap
                .get("items")
                .and_then(Value::as_array)
                .ok_or(Error::BadJson)?;
            for (x, y) in items.iter().zip(got.iter()) {
                bindings(x, y, out)?;
            }
        }
        Arg::T(t) | Arg::OpaqueTable(t) => {
            if let Role::Buf(r) = t.role {
                if let Some(id) = cap.get("buf").and_then(Value::as_i64) {
                    let mut numel: i64 = 1;
                    for d in t.shape {
                        numel = numel.saturating_mul(*d);
                    }
                    if numel > 0 {
                        out.push(Binding {
                            role: r.to_owned(),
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

/// Upstream: `calls_check.zig:75  pub const Binding`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub role: String,
    pub id: i64,
}

/// The window's dataflow by content: a role read from another role's
/// leftover storage is wired wrong (reported) (`calls_check.zig:78  Flow`).
#[derive(Clone, Debug, Default)]
pub struct Flow {
    /// role -> (captured storage, its bytes' digest) after the role's last call
    pub last: HashMap<String, (String, String)>,
    /// role -> number of calls that changed a role's storage after its last call
    pub glue: Vec<(String, u32)>,
    /// window / layer roles first touched by a call that leaves them
    /// unchanged: inputs the forward's glue fills
    pub inputs: Vec<(String, u32)>,
    /// roles a glue step touched since coming into scope
    pub glued: HashSet<String>,
    pub miswired: u32,
}

fn bump(list: &mut Vec<(String, u32)>, role: &str) {
    if let Some(e) = list.iter_mut().find(|(k, _)| k == role) {
        e.1 += 1;
    } else {
        list.push((role.to_owned(), 1));
    }
}

impl Flow {
    /// Drops roles whose scope ends at `b` (`calls_check.zig:90  Flow.begin`).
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

    /// A glue step of ours (no captured launch): the roles it reads or writes
    /// (`calls_check.zig:108  Flow.glueCall`).
    pub fn glue_call(&mut self, c: &Call<'_>) {
        for x in c.args {
            if let Arg::T(t) = x.arg {
                if let Role::Buf(b) = t.role {
                    self.glued.insert(b.to_owned());
                }
            }
        }
    }

    /// Checks `c` against the captured op, recording dataflow
    /// (`calls_check.zig:113  Flow.call`).
    ///
    /// # Errors
    /// [`Error::BadJson`] for malformed op/buffer fields.
    pub fn call(
        &mut self,
        c: &Call<'_>,
        op: &Map<String, Value>,
        log: &mut String,
        at: &str,
    ) -> Result<(), Error> {
        let mut bs = Vec::new();
        let got = op
            .get("args")
            .and_then(Value::as_array)
            .ok_or(Error::BadJson)?;
        let m = c.args.len().min(got.len()); // a count mismatch is calls.check's to report
        for i in 0..m {
            bindings(&c.args[i].arg, &got[i], &mut bs)?;
        }
        let bufs = op
            .get("buffers")
            .and_then(Value::as_array)
            .ok_or(Error::BadJson)?;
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
            // a first touch the call leaves as it was is a read: something outside the calls filled it
            if !b.role.starts_with("s.") && before == after {
                bump(&mut self.inputs, &b.role);
            }
            // a first touch that writes overwrites whatever a freed storage
            // held; only a read can be miswired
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

/// The emitter options a capture ran with, from meta.json's env (R1 when its
/// knobs were set) (`calls_check.zig:169  optionsOf`).
///
/// # Errors
/// [`Error::BadJson`] for malformed JSON, [`Error::Invalid`] for a malformed
/// integer string.
pub fn options_of_text(text: &str) -> Result<Options, Error> {
    let meta: Value = serde_json::from_str(text).map_err(|_| Error::BadJson)?;
    let root = meta.as_object().ok_or(Error::BadJson)?;
    let mut o = Options::default();
    let Some(env) = root.get("env").and_then(Value::as_object) else {
        return Ok(o);
    };
    if let Some(v) = env.get("TF_TP_WORLD").and_then(Value::as_str) {
        o.world = v.parse().map_err(|_| Error::Invalid)?;
    }
    if let Some(v) = env.get("TF_TP_RANK").and_then(Value::as_str) {
        o.rank = v.parse().map_err(|_| Error::Invalid)?;
    }
    fn on(env: &Map<String, Value>, k: &str) -> bool {
        env.get(k).and_then(Value::as_str) == Some("1")
    }
    o.r1 = on(env, "TF_DSV41_MHC_DEFER")
        && on(env, "TF_DSV41_RG_PRUNE")
        && on(env, "TF_DSV41_ATTN_ROPE")
        && on(env, "TF_DSV41_RMS_FOLD");
    Ok(o)
}

/// [`options_of_text`] over `<dir>/meta.json`.
///
/// # Errors
/// [`Error::Io`] when the file cannot be read, plus the text errors.
pub fn options_of(dir: &Path) -> Result<Options, Error> {
    let text = std::fs::read_to_string(dir.join("meta.json")).map_err(|_| Error::Io)?;
    options_of_text(&text)
}

/// Upstream: `calls_check.zig:199  pub const Window`.
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    pub set: String,
    pub phase: String,
    pub layers: Vec<u32>,
    pub n: i64,
    pub start: i64,
    pub ops: Vec<Map<String, Value>>,
    pub prefill: bool,
}

/// The capture's phases in order: each set's decode windows from the prompt's
/// end, then its prefill segment (`calls_check.zig:202  windows`).
///
/// # Errors
/// [`Error::BadJson`] / [`Error::Invalid`] for malformed capture text.
pub fn windows_text(meta_text: &str, ops_text: &str) -> Result<Vec<Window>, Error> {
    let meta: Value = serde_json::from_str(meta_text).map_err(|_| Error::BadJson)?;
    let root = meta.as_object().ok_or(Error::BadJson)?;
    let prompt = int_field(root, "prompt")?;
    let sizes: Vec<i64> = root
        .get("windows")
        .and_then(Value::as_array)
        .ok_or(Error::BadJson)?
        .iter()
        .map(|v| v.as_i64().ok_or(Error::BadJson))
        .collect::<Result<_, _>>()?;
    let sets = root
        .get("sets")
        .and_then(Value::as_object)
        .ok_or(Error::BadJson)?;
    let mut out: Vec<Window> = Vec::new();
    let mut ops: Vec<Map<String, Value>> = Vec::new();
    let mut cur: Option<usize> = None;
    for line in ops_text.split('\n') {
        if line.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).map_err(|_| Error::BadJson)?;
        let op = value.as_object().ok_or(Error::BadJson)?.clone();
        let set = str_field(&op, "set")?.to_owned();
        let phase = str_field(&op, "phase")?.to_owned();
        let pb = phase.as_bytes();
        if pb.len() < 2 || (pb[0] != b'w' && pb[0] != b'p') {
            continue;
        }
        let is_w = pb[0] == b'w';
        let is_p = pb[0] == b'p';
        let same = cur.is_some_and(|i| {
            out[i].set == set && out[i].phase == phase
        });
        if !same {
            if let Some(i) = cur {
                out[i].ops = std::mem::take(&mut ops);
            }
            let n: i64 = phase[1..].parse().map_err(|_| Error::Invalid)?;
            let mut start = prompt;
            for s in &sizes {
                if is_w && *s == n {
                    break;
                }
                start += *s;
            }
            let ls = sets
                .get(&set)
                .and_then(Value::as_object)
                .and_then(|s| s.get("layers"))
                .and_then(Value::as_array)
                .ok_or(Error::BadJson)?;
            let layers = ls
                .iter()
                .map(|x| {
                    let n = x.as_i64().ok_or(Error::BadJson)?;
                    u32::try_from(n).map_err(|_| Error::Invalid)
                })
                .collect::<Result<Vec<u32>, _>>()?;
            out.push(Window {
                set,
                phase,
                layers,
                n,
                start,
                ops: Vec::new(),
                prefill: is_p,
            });
            cur = Some(out.len() - 1);
        }
        ops.push(op);
    }
    if let Some(i) = cur {
        out[i].ops = ops;
    }
    Ok(out)
}

/// [`windows_text`] over `<dir>/meta.json` and `<dir>/ops.jsonl`.
///
/// # Errors
/// [`Error::Io`] when a file cannot be read, plus the text errors.
pub fn windows(dir: &Path) -> Result<Vec<Window>, Error> {
    let meta = std::fs::read_to_string(dir.join("meta.json")).map_err(|_| Error::Io)?;
    let ops = std::fs::read_to_string(dir.join("ops.jsonl")).map_err(|_| Error::Io)?;
    windows_text(&meta, &ops)
}

/// The routed experts' K2s per layer (Widths.gm) from the prefill phases'
/// x3gm launches (the widths launched) (`calls_check.zig:245  gmWidths`).
///
/// # Errors
/// [`Error::BadJson`] / [`Error::Invalid`] for malformed launches.
pub fn gm_widths(w: &mut Widths, ws: &[Window]) -> Result<(), Error> {
    for win in ws {
        for op in &win.ops {
            let name = str_field(op, "name")?;
            let down = name == "tf_dsv41_x3gm_v1.down";
            if !down && name != "tf_dsv41_x3gm_v1.gateup" {
                continue;
            }
            let args = op
                .get("args")
                .and_then(Value::as_array)
                .ok_or(Error::BadJson)?;
            let svh = args
                .get(if down { 8 } else { 10 })
                .and_then(Value::as_object)
                .and_then(|o| o.get("weight"))
                .and_then(Value::as_str)
                .ok_or(Error::BadJson)?;
            let dot = svh.find('.').ok_or(Error::Invalid)?;
            let l: u32 = svh
                .get(1..dot)
                .ok_or(Error::Invalid)?
                .parse()
                .map_err(|_| Error::Invalid)?;
            let k2 = args
                .get(if down { 12 } else { 16 })
                .and_then(Value::as_object)
                .and_then(|o| o.get("v"))
                .and_then(Value::as_i64)
                .ok_or(Error::BadJson)?;
            if !(0..32).contains(&k2) {
                return Err(Error::Invalid);
            }
            let slot = w.gm.entry(l).or_insert([0, 0]);
            slot[usize::from(down)] |= 1u32 << k2;
        }
    }
    Ok(())
}

/// True for a capture whose mHC boundary launched with 26 arguments and spin
/// -1 (`block.Options.r1_sig`) (`calls_check.zig:263  r1Sig`).
#[must_use]
pub fn r1_sig(ops_lists: &[&[Map<String, Value>]]) -> bool {
    for ops in ops_lists {
        for op in *ops {
            let Some(name) = op.get("name") else {
                continue;
            };
            if name.as_str() != Some("tf_dsv41_mhc_cuda_v1.run") {
                continue;
            }
            let Some(args) = op.get("args").and_then(Value::as_array) else {
                continue;
            };
            if args.len() != 26 {
                return false;
            }
            let Some(spin) = args[24].as_object().and_then(|o| o.get("v")) else {
                return false;
            };
            return spin.is_i64() && spin.as_i64().is_some_and(|v| v < 0);
        }
    }
    false
}

/// [`r1_sig`] over a capture's windows (`calls_check.zig:279  r1SigOf`).
#[must_use]
pub fn r1_sig_of(ws: &[Window]) -> bool {
    let lists: Vec<&[Map<String, Value>]> = ws.iter().map(|w| w.ops.as_slice()).collect();
    r1_sig(&lists)
}

/// The capture's x3gm v2 mode from its windows' launch names
/// (`calls_check.zig:285  gmMode`).
#[must_use]
pub fn gm_mode(ws: &[Window]) -> GmMode {
    let names = ws
        .iter()
        .flat_map(|w| w.ops.iter())
        .filter_map(|op| op.get("name").and_then(Value::as_str));
    crate::gm2pf::of_launches(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::{Dt, Named, Tensor};

    fn op(name: &str, args: Value, buffers: Value) -> Map<String, Value> {
        serde_json::json!({"name": name, "args": args, "buffers": buffers})
            .as_object()
            .expect("object")
            .clone()
    }

    fn buf_obj(id: i64, key: &str, before: &str, after: &str) -> Value {
        serde_json::json!({"id": id, "key": key, "before": before, "after": after})
    }

    /// Port-added: `widthsFromCapture` reads only `<prefix>.trellis` shapes of
    /// rank 3, divides the last dimension by 8, and appends the experts
    /// listing (`calls_check.zig:13`). Uses the byte-identical copied
    /// `dense-k2.txt` / `expert-k2.txt` fixtures for the listing parser.
    #[test]
    fn widths_from_capture_reads_trellis_shapes_and_the_listing() {
        let dense = include_str!("../fixtures/dense-k2.txt");
        let experts = include_str!("../fixtures/expert-k2.txt");
        let mut w = Widths::default();
        crate::widths_listing::parse_dense(&mut w, dense).unwrap();
        crate::widths_listing::parse_experts(&mut w, experts).unwrap();
        assert!(!w.dense.is_empty());
        assert!(!w.experts.is_empty());

        let weights = r#"{
            "L0.attn.wq_a.trellis": {"shape": [2, 4, 64]},
            "L0.attn.wq_a.svh": {"shape": [128]},
            "L3.moe.w1.trellis": {"shape": [4, 8, 80]},
            "plain": {"shape": [1]}
        }"#;
        let got = widths_from_capture(weights, "").unwrap();
        assert_eq!(got.k2("L0.attn.wq_a"), Ok(8));
        assert_eq!(got.k2("L3.moe.w1"), Ok(10));
        assert_eq!(got.k2("L0.attn.wq_a.svh"), Err(crate::block::Error::NoWidth));
        assert_eq!(
            widths_from_capture(r#"{"x.trellis": {"shape": [1, 2, 7]}}"#, ""),
            Err(Error::Invalid)
        );
        assert_eq!(widths_from_capture("[]", ""), Err(Error::BadJson));
        // combined with the real expert listing
        let mut with_experts = widths_from_capture(weights, experts).unwrap();
        assert_eq!(with_experts.experts.len(), w.experts.len());
        with_experts.dense.clear();
        assert_eq!(with_experts.experts, w.experts);
    }

    /// Port-added: `bindings` flattens nested list args against the capture's
    /// `items` and keeps buffer-backed tensors with numel > 0
    /// (`calls_check.zig:62`).
    #[test]
    fn bindings_reads_nested_args_and_skips_empty_tensors() {
        let t = |role: Role<'static>, shape: &'static [i64]| -> Arg<'static> {
            Arg::T(Tensor {
                role,
                dt: Dt::Bf16,
                shape,
                stride: shape,
                offset: 0,
            })
        };
        let inner = [
            t(Role::Buf("L.a"), &[2, 3]),
            t(Role::Weight("w.x"), &[4]),
            t(Role::Buf("L.empty"), &[0]),
        ];
        let args = [
            Arg::List(&inner),
            Arg::I(7),
            Arg::T(Tensor {
                role: Role::Buf("w.b"),
                dt: Dt::F32,
                shape: &[1],
                stride: &[1],
                offset: 0,
            }),
        ];
        let cap = serde_json::json!({
            "items": [
                {"items": [{"buf": 11}, {"weight": "w.x"}, {"buf": 12}, {"buf": 13}]},
                {"v": 7},
                {"buf": 21}
            ]
        });
        let mut out = Vec::new();
        bindings(&Arg::List(&args), &cap, &mut out).unwrap();
        assert_eq!(
            out,
            vec![
                Binding { role: "L.a".to_owned(), id: 11 },
                Binding { role: "w.b".to_owned(), id: 21 },
            ]
        );
    }

    /// Port-added: `Flow` dataflow (`calls_check.zig:90`-`:167`): scope drops,
    /// glue touched roles, first read of freed storage counted as miswired,
    /// read-only inputs counted, glue-changed storage counted, and the log
    /// line naming the previous holder.
    #[test]
    fn flow_tracks_scopes_inputs_glue_and_miswired_reads() {
        let t = |role: &'static str| {
            Arg::T(Tensor {
                role: Role::Buf(role),
                dt: Dt::Bf16,
                shape: &[4],
                stride: &[4],
                offset: 0,
            })
        };
        let a1 = [Named { name: "x", arg: t("L.a") }];
        let a2 = [Named { name: "x", arg: t("w.in") }];
        let c_a = Call {
            name: "k.a",
            args: &a1,
            ..Call::default()
        };
        let c_b = Call {
            name: "k.b",
            args: &a2,
            ..Call::default()
        };
        let mut flow = Flow::default();
        let mut log = String::new();
        let op1 = op(
            "k.a",
            serde_json::json!([{"buf": 1}]),
            serde_json::json!([buf_obj(1, "storage-1", "dA", "dA")]),
        );
        flow.call(&c_a, &op1, &mut log, "s w0 #0").unwrap();
        assert_eq!(flow.inputs, vec![("L.a".to_owned(), 1)]);
        assert_eq!(flow.glue, vec![]);
        assert_eq!(flow.miswired, 0);
        // second call reads L.a at a different digest than its last after:
        // counted as glue-changed (not miswired; storage still matches? no:
        // h[1] differs, so glue increments and `continue` skips miswired).
        let op2 = op(
            "k.a",
            serde_json::json!([{"buf": 1}]),
            serde_json::json!([buf_obj(1, "storage-1", "dA0", "dA3")]),
        );
        flow.call(&c_a, &op2, &mut log, "s w0 #1").unwrap();
        assert_eq!(flow.glue, vec![("L.a".to_owned(), 1)]);
        assert_eq!(flow.miswired, 0);
        assert!(log.is_empty());

        // a new layer role reads a freed storage with the same digest the
        // previous role last wrote: miswired (unless a glue call touched it).
        let b1 = [Named { name: "x", arg: t("L.b") }];
        let c_new = Call {
            name: "k.c",
            args: &b1,
            ..Call::default()
        };
        let op3 = op(
            "k.c",
            serde_json::json!([{"buf": 2}]),
            serde_json::json!([buf_obj(2, "storage-1", "dA3", "dA3")]),
        );
        // Layer scope keeps "w." and drops other non-s. roles; L.a is gone, so
        // its storage is free to reuse: write a fresh L.a then begin layer? A
        // first read of storage-1 with digest dA3 after L.b's write below.
        let mut flow2 = Flow::default();
        let op_w = op(
            "k.w",
            serde_json::json!([{"buf": 3}]),
            serde_json::json!([buf_obj(3, "storage-9", "dB", "dB2")]),
        );
        let w1 = [Named { name: "x", arg: t("L.old") }];
        let c_w = Call {
            name: "k.w",
            args: &w1,
            ..Call::default()
        };
        flow2.call(&c_w, &op_w, &mut String::new(), "x").unwrap();
        flow2.begin(Begin::Layer); // drops L.old
        let op_r = op(
            "k.c",
            serde_json::json!([{"buf": 4}]),
            serde_json::json!([buf_obj(4, "storage-10", "dB2", "dB2")]),
        );
        flow2.call(&c_new, &op_r, &mut String::new(), "x").unwrap();
        // L.old was dropped at the layer boundary, so its storage is gone from
        // `last`: no miswired report.
        assert_eq!(flow2.miswired, 0);

        // same without the scope drop: the first read matches L.old's storage
        // and digest, and is reported.
        let mut flow3 = Flow::default();
        flow3.call(&c_w, &op_w, &mut String::new(), "x").unwrap();
        let op_r2 = op(
            "k.c",
            serde_json::json!([{"buf": 5}]),
            serde_json::json!([buf_obj(5, "storage-9", "dB2", "dB2")]),
        );
        let mut log3 = String::new();
        flow3.call(&c_new, &op_r2, &mut log3, "s w0 #2").unwrap();
        assert_eq!(flow3.miswired, 1);
        assert_eq!(
            log3,
            "  s w0 #2 k.c: L.b first read holds what L.old last held\n"
        );
        // glue_call marks the role, so a first read no longer counts as miswired
        let mut flow4 = Flow::default();
        flow4.call(&c_w, &op_w, &mut String::new(), "x").unwrap();
        flow4.glue_call(&c_new);
        flow4.call(&c_new, &op_r2, &mut String::new(), "x").unwrap();
        assert_eq!(flow4.miswired, 0);
        // writes are not reads even when the storage matches
        let mut flow5 = Flow::default();
        flow5.call(&c_w, &op_w, &mut String::new(), "x").unwrap();
        let op_wr = op(
            "k.c",
            serde_json::json!([{"buf": 6}]),
            serde_json::json!([buf_obj(6, "storage-9", "dB2", "dC")]),
        );
        flow5.call(&c_new, &op_wr, &mut String::new(), "x").unwrap();
        assert_eq!(flow5.miswired, 0);
        // s. roles survive a window scope; w. roles do not
        let s1 = [Named { name: "x", arg: t("s.tab") }];
        let c_s = Call {
            name: "k.s",
            args: &s1,
            ..Call::default()
        };
        let op_s = op(
            "k.s",
            serde_json::json!([{"buf": 7}]),
            serde_json::json!([buf_obj(7, "storage-s", "dS", "dS")]),
        );
        let mut flow6 = Flow::default();
        flow6.call(&c_s, &op_s, &mut String::new(), "x").unwrap();
        flow6.begin(Begin::Window);
        assert!(flow6.last.contains_key("s.tab"));
        assert_eq!(flow6.inputs, vec![]);
        let _ = c_b;
        let _ = op3;
    }

    /// Port-added: `optionsOf` (`calls_check.zig:169`): world/rank from env
    /// strings and R1 only when all four knobs are "1"; a missing env keeps
    /// defaults.
    #[test]
    fn options_of_reads_world_rank_and_r1_from_meta_env() {
        let base = options_of_text("{}").unwrap();
        assert_eq!(base, Options::default());
        let meta = r#"{"env": {"TF_TP_WORLD": "4", "TF_TP_RANK": "3",
            "TF_DSV41_MHC_DEFER": "1", "TF_DSV41_RG_PRUNE": "1",
            "TF_DSV41_ATTN_ROPE": "1", "TF_DSV41_RMS_FOLD": "1"}}"#;
        let o = options_of_text(meta).unwrap();
        assert_eq!((o.world, o.rank, o.r1), (4, 3, true));
        let partial = r#"{"env": {"TF_DSV41_MHC_DEFER": "1", "TF_DSV41_RG_PRUNE": "1"}}"#;
        assert!(!options_of_text(partial).unwrap().r1);
        assert_eq!(
            options_of_text(r#"{"env": {"TF_TP_WORLD": "x"}}"#),
            Err(Error::Invalid)
        );
        // the directory reader hits meta.json
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-dsv41-calls-check-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("meta.json"), r#"{"env": {"TF_TP_WORLD": "2"}}"#).unwrap();
        assert_eq!(options_of(&dir).unwrap().world, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: `windows` (`calls_check.zig:202`): windows start from the
    /// prompt plus earlier decode sizes, prefill phases are flagged, layers
    /// come from the set, non-w/p phases are skipped, and ops are grouped per
    /// (set, phase) in order.
    #[test]
    fn windows_build_phases_from_meta_and_ops() {
        let meta = r#"{
            "prompt": 4000,
            "windows": [16, 16],
            "sets": {"a": {"layers": [0, 1, 2]}}
        }"#;
        let ops = [
            r#"{"set": "a", "phase": "w16", "name": "k.one"}"#,
            r#"{"set": "a", "phase": "x9", "name": "skip"}"#,
            r#"{"set": "a", "phase": "w16", "name": "k.two"}"#,
            r#"{"set": "a", "phase": "w16", "name": "k.three"}"#,
            r#"{"set": "a", "phase": "p16", "name": "k.pre"}"#,
            "",
        ]
        .join("\n");
        let ws = windows_text(meta, &ops).unwrap();
        assert_eq!(ws.len(), 2);
        let raw = |name: &str| {
            serde_json::json!({"set": "a", "phase": "w16", "name": name})
                .as_object()
                .expect("object")
                .clone()
        };
        assert_eq!(
            ws[0],
            Window {
                set: "a".to_owned(),
                phase: "w16".to_owned(),
                layers: vec![0, 1, 2],
                n: 16,
                start: 4000,
                ops: vec![raw("k.one"), raw("k.two"), raw("k.three")],
                prefill: false,
            }
        );
        // a prefill phase starts at the prompt plus every window size (w16
        // never matched the first size? it did: start stays 4000? decode loop
        // adds sizes for prefill alway).
        assert_eq!(ws[1].start, 4032);
        assert_eq!(ws[1].n, 16);
        assert!(ws[1].prefill);
        assert_eq!(ws[1].ops.len(), 1);
    }

    /// Port-added: `gmWidths` reads K2 bits from x3gm down/gateup launch
    /// weights and arg 12/16; `gmMode` classifies from launch names; `r1Sig`
    /// checks the 26-arg spin -1 signature (`calls_check.zig:245`-`:302`).
    #[test]
    fn gm_widths_gm_mode_and_r1_signature_read_capture_launches() {
        let meta = r#"{"prompt": 0, "windows": [16], "sets": {"a": {"layers": [3]}}}"#;
        let gateup = serde_json::json!({
            "set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.gateup",
            "args": [null,null,null,null,null,null,null,null,null,null,
                     {"weight": "L3.moe.w1.svh"}, null,null,null,null,null, {"v": 4}]
        });
        let down = serde_json::json!({
            "set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.down",
            "args": [null,null,null,null,null,null,null,null,
                     {"weight": "L3.moe.w2.svh"}, null, null, null,
                     {"v": 10}]
        });
        let rot = serde_json::json!({"set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.rot"});
        let gu2 = serde_json::json!({"set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.gateup2"});
        let ops = [gateup, down, rot, gu2]
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let ws = windows_text(meta, &ops).unwrap();
        let mut w = Widths::default();
        gm_widths(&mut w, &ws).unwrap();
        assert_eq!(w.gm.get(&3), Some(&[1 << 4, 1 << 10]));
        assert_eq!(gm_mode(&ws), GmMode::One);
        // no gateup2: off; more gateup2 than rot: split
        let mut ws_off = ws.clone();
        ws_off[0].ops.retain(|o| {
            o["name"] != "tf_dsv41_x3gm_v1.rot" && o["name"] != "tf_dsv41_x3gm_v1.gateup2"
        });
        assert_eq!(gm_mode(&ws_off), GmMode::Off);
        let mut ws_split = ws.clone();
        ws_split[0].ops.push(serde_json::json!({"set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.gateup2"}).as_object().unwrap().clone());
        ws_split[0].ops.push(serde_json::json!({"set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.gateup2"}).as_object().unwrap().clone());
        assert_eq!(gm_mode(&ws_split), GmMode::Split);

        assert!(!r1_sig(&[]));
        let mut args26 = vec![serde_json::json!({"v": 0}); 26];
        args26[24] = serde_json::json!({"v": -1});
        let run_op = serde_json::json!({"name": "tf_dsv41_mhc_cuda_v1.run", "args": args26});
        let list = [run_op.as_object().unwrap().clone()];
        assert!(r1_sig(&[&list]));
        let mut ws26 = vec![serde_json::json!({"v": 0}); 26];
        ws26[24] = serde_json::json!({"v": 5});
        let not_r1 = [serde_json::json!({"name": "tf_dsv41_mhc_cuda_v1.run", "args": ws26})
            .as_object()
            .unwrap()
            .clone()];
        assert!(!r1_sig(&[&not_r1]));
        let short = [serde_json::json!({"name": "tf_dsv41_mhc_cuda_v1.run", "args": [{"v": -1}]})
            .as_object()
            .unwrap()
            .clone()];
        assert!(!r1_sig(&[&short]));
        let win = Window {
            set: "a".to_owned(),
            phase: "w16".to_owned(),
            layers: vec![],
            n: 16,
            start: 0,
            ops: list.to_vec(),
            prefill: false,
        };
        assert!(r1_sig_of(std::slice::from_ref(&win)));
    }
}
