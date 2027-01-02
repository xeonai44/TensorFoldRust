//! DSpark capture-dir orchestration: a capture's draft phases, their emitted
//! calls, and the host gate against the capture's set P
//! (`zig/src/families/deepseek_v41/dspark_emit.zig:447`-`:542`
//! `phases`/`slotsOf`/`phaseCalls`/`checkDraft`).
//!
//! Labelled adaptations: `std.Io.Dir` reads become `std::fs::read_to_string`
//! with [`crate::calls_check::Error`] mapping; the capture's ordered
//! `StringArrayHashMap` grouping becomes an order-preserving `Vec<Phase>`;
//! the owned emitter calls are compared through
//! [`crate::calls_check_owned`] (the merged capture seam).

use std::path::Path;

use serde_json::{Map, Value};

use crate::aot_host::Variants;
use crate::block::{Options, Widths};
use crate::block_calls::Roles;
use crate::block_window::{OCall, WindowError};
use crate::calls_check::{
    Error as CaptureError, options_of, r1_sig, str_field, widths_from_capture,
};
use crate::calls_check_host::{CheckError, aot_variants_from_dir};
use crate::calls_check_owned::{check_owned, owned_launches, variant_check};
use crate::config::Config;
use crate::dspark_emit_window::{emit_ingest, emit_pass, emit_pass_slots};

/// One capture set-P drafter phase grouped by its phase name
/// (`dspark_emit.zig:448  pub const Phase`).
#[derive(Clone, Debug, PartialEq)]
pub struct Phase {
    pub name: String,
    pub n: i64,
    pub skip: i64,
    pub ops: Vec<Map<String, Value>>,
}

/// "q<k>": a capture's pass over k slots (`dspark_emit.zig:474  slotsOf`).
///
/// # Errors
/// [`CaptureError::Invalid`] when the suffix is not a base-10 integer.
pub fn slots_of(name: &str) -> Result<i64, CaptureError> {
    name.get(1..)
        .ok_or(CaptureError::Invalid)?
        .parse()
        .map_err(|_| CaptureError::Invalid)
}

/// A capture's set-P ops grouped by drafter phase (i0, d0, i1, d1), without
/// `_keys` / `_chain`, with rows and taps row skip
/// (`dspark_emit.zig:450  phases`).
///
/// # Errors
/// [`CaptureError::Io`] when `meta.json` or `ops.jsonl` cannot be read;
/// [`CaptureError::BadJson`]/[`CaptureError::Invalid`] for malformed capture
/// text.
pub fn phases_text(
    meta_text: &str,
    ops_text: &str,
    cfg: &Config,
) -> Result<Vec<Phase>, CaptureError> {
    let meta: Value = serde_json::from_str(meta_text).map_err(|_| CaptureError::BadJson)?;
    let root = meta.as_object().ok_or(CaptureError::BadJson)?;
    let prompt = root
        .get("prompt")
        .and_then(Value::as_i64)
        .ok_or(CaptureError::BadJson)?;
    let mut order: Vec<String> = Vec::new();
    let mut grouped: Vec<Vec<Map<String, Value>>> = Vec::new();
    for line in ops_text.split('\n') {
        if line.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).map_err(|_| CaptureError::BadJson)?;
        let op = value.as_object().ok_or(CaptureError::BadJson)?;
        if str_field(op, "set")? != "P" {
            continue;
        }
        let name = str_field(op, "name")?;
        if name == "_keys" || name == "_chain" {
            continue;
        }
        let phase = str_field(op, "phase")?.to_owned();
        match order.iter().position(|p| *p == phase) {
            Some(i) => grouped[i].push(op.clone()),
            None => {
                order.push(phase);
                grouped.push(vec![op.clone()]);
            }
        }
    }
    let mut out = Vec::with_capacity(order.len());
    for (name, ops) in order.into_iter().zip(grouped) {
        // rows: the prompt's last `window` (i0) or the decode row (i1); a
        // pass: the block; "q<k>": k blocks
        let n = if name.starts_with('i') {
            if name == "i0" {
                i64::from(cfg.window)
            } else {
                1
            }
        } else if name.starts_with('q') {
            slots_of(&name)? * i64::from(cfg.dspark_block)
        } else {
            i64::from(cfg.dspark_block)
        };
        let skip = if name == "i0" {
            prompt - i64::from(cfg.window)
        } else {
            0
        };
        out.push(Phase { name, n, skip, ops });
    }
    Ok(out)
}

/// [`phases_text`] over `<dir>/meta.json` and `<dir>/ops.jsonl`
/// (`dspark_emit.zig:450  phases`).
///
/// # Errors
/// [`CaptureError::Io`] when a file cannot be read, plus the text errors.
pub fn phases(dir: &Path, cfg: &Config) -> Result<Vec<Phase>, CaptureError> {
    let meta = std::fs::read_to_string(dir.join("meta.json")).map_err(|_| CaptureError::Io)?;
    let ops = std::fs::read_to_string(dir.join("ops.jsonl")).map_err(|_| CaptureError::Io)?;
    phases_text(&meta, &ops, cfg)
}

/// A phase's launches (glue left out) (`dspark_emit.zig:481  phaseCalls`).
///
/// # Errors
/// [`WindowError`] from the ingest/pass emitters or the slot-name parser.
pub fn phase_calls(
    cfg: &Config,
    w: &Widths,
    o: Options,
    p: &Phase,
) -> Result<Vec<OCall>, WindowError> {
    let all = if p.name.starts_with('i') {
        emit_ingest(cfg, w, o, p.n, p.skip)?
    } else if p.name.starts_with('q') {
        let k = slots_of(&p.name).map_err(|_| WindowError::InvalidBlock)?;
        emit_pass_slots(cfg, w, o, i64::from(cfg.dspark_block), k, k)?
    } else {
        emit_pass(cfg, w, o, p.n)?
    };
    Ok(owned_launches(&all))
}

/// Host gate of the emitters against a capture's set P: each drafter phase's
/// launches, Triton variants and dataflow (`dspark_emit.zig:490  checkDraft`).
///
/// # Errors
/// Capture-read/parse errors map to [`CheckError::Capture`], emitter refusals
/// to [`CheckError::Window`], and a variant split refusal through
/// [`CheckError::Split`].
pub fn check_draft(
    dir: &Path,
    experts: &str,
    log: &mut String,
    show: usize,
) -> Result<usize, CheckError> {
    let weights_text = std::fs::read_to_string(dir.join("weights.json"))
        .map_err(|_| CheckError::Capture(CaptureError::Io))?;
    let w = widths_from_capture(&weights_text, experts).map_err(CheckError::Capture)?;
    let cfg = Config::default();
    let specs = aot_variants_from_dir(dir).map_err(CheckError::Spec)?;
    let mut variants = specs.as_ref().map(|s| Variants::new(s));
    let mut roles = Roles::default();
    let mut flow = crate::calls_check_owned::OwnedFlow::default();
    let mut bad: usize = 0;
    let mut opts = options_of(dir).map_err(CheckError::Capture)?;
    let ps = phases(dir, &cfg).map_err(CheckError::Capture)?;
    {
        let lists: Vec<&[Map<String, Value>]> = ps.iter().map(|p| p.ops.as_slice()).collect();
        opts.r1_sig = !opts.r1 && r1_sig(&lists);
    }
    for p in &ps {
        let cs = phase_calls(&cfg, &w, opts, p).map_err(CheckError::Window)?;
        let mut equal: usize = 0;
        let mut shown: usize = 0;
        let m = cs.len().min(p.ops.len());
        for (i, (c, op)) in cs[..m].iter().zip(p.ops[..m].iter()).enumerate() {
            roles.begin(c.begin);
            flow.begin(c.begin);
            let at = format!("P {} #{}", p.name, i);
            flow.call(c, op, log, &at).map_err(CheckError::Capture)?;
            let vwhy = match variants.as_mut() {
                Some(v) => variant_check(v, c, op)?,
                None => None,
            };
            let why = match vwhy {
                Some(why) => Some(why),
                None => check_owned(c, op, &mut roles),
            };
            if let Some(why) = why {
                bad += 1;
                if shown < show {
                    log.push_str(&format!("  {at} {}: {why}\n", c.name));
                }
                shown += 1;
            } else {
                equal += 1;
            }
        }
        if cs.len() != p.ops.len() {
            bad += 1;
        }
        log.push_str(&format!(
            "P {} (n {}): {equal}/{} calls equal, {} emitted\n",
            p.name,
            p.n,
            p.ops.len(),
            cs.len()
        ));
    }
    log.push_str(&format!(
        "dataflow: {} miswired; glue-written roles:",
        flow.miswired
    ));
    for (k, v) in &flow.glue {
        log.push_str(&format!(" {k}={v}"));
    }
    if let Some(v) = &variants {
        log.push_str(&format!(
            "\nTriton variants: {} calls, {} picked wrong",
            v.checked, v.wrong
        ));
    }
    log.push_str("\ninputs:");
    for (k, v) in &flow.inputs {
        log.push_str(&format!(" {k}={v}"));
    }
    log.push('\n');
    Ok(bad + flow.miswired as usize)
}
