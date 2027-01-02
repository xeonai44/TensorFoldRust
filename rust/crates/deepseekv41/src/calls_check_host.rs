//! Host orchestration of the remaining `calls_check.zig` `checkAll`/`planAll`
//! planning surfaces, over the merged capture/emitter-host/Variants pieces.
//!
//! Host subset of `zig/src/families/deepseek_v41/calls_check.zig` (383 lines)
//! beyond the already-ported [`crate::calls_check`] helpers:
//! - [`capture_plan`] (`:317`-`:323`): read `weights.json`, windows, routed
//!   K2s, meta options, launched x3gm v2 mode and R1 signature.
//! - [`options_notices`] (`:324`-`:326`): the three option log lines.
//! - [`aot_variants_from_dir`] / [`aot_variants_from_text`] (`:330`-`:332`):
//!   the `aot.json` `"consts"` gate through [`crate::aot_host::parse_specs`].
//! - [`check_windows`] (`:333`-`:382`): the per-window call comparison loop
//!   (`Roles`, `Flow` scope starts/glue calls, `Variants::check` [`crate::aot_host::Variants`]
//!   and `block_calls::check`), the per-window equal/emitted line, and the
//!   dataflow/variant/input summary.
//! - [`plan_backbone_bucket`], [`plan_dspark_bucket`], [`plan_totals_lines`]
//!   (`:44`-`:62`): the host call-count/plan bookkeeping and log lines of
//!   `planAll`.
//!
//! Blocked emitter gaps (labelled): `block.emit` and
//! `block_prefill.emitPrefill` are still unported call emitters, so
//! `planAll`'s backbone/DSpark emit loop (`:44`-`:59`) and `checkAll`'s window
//! emit call (`:342`-`:345`) are supplied by the caller as emitted
//! [`Call`] lists; [`check_windows`] and [`plan_backbone_bucket`] /
//! [`plan_dspark_bucket`] mirror the host logic applied to them. `cuda.aot`
//! cubin loading/launch and the CUDA driver stay excluded.
//!
//! Labelled adaptations: owned `Vec<Call>` per window replace the arena
//! `all` slice emitted inline; a length mismatch between windows and emitted
//! call lists, or a missing launch after glue steps, returns
//! [`CheckError::InvalidInput`] instead of trapping/panicking; layers print
//! in Zig's `{ 0, 1 }` slice form; [`GmMode`] notice names use the enum tag
//! names (`off`/`one`/`split`); the log is appended to a `String` like the
//! rest of the port.

use std::path::Path;

use tensorfold_cuda::aot::KernelJson;

use crate::aot_host::{self, SpecError, Variants};
use crate::block::Options;
use crate::block_calls::{self, Call};
use crate::buffers::{self, Plan};
use crate::calls_check::{
    Error as CaptureError, Flow, Window, gm_mode, gm_widths, options_of, r1_sig_of,
    widths_from_capture, windows,
};
use crate::knob_types::GmMode;
use crate::triton_call;

/// Backbone layer indices `planAll` emits (`calls_check.zig:41`-`:42`).
pub const BACKBONE_LAYERS: usize = 40;
/// Backbone row buckets `planAll` plans (`calls_check.zig:44`).
pub const ROW_BUCKETS: [i64; 6] = [1, 2, 3, 4, 8, 16];
/// Backbone window start `4096 - 16` (`calls_check.zig:45`).
pub const BACKBONE_START: i64 = 4096 - 16;
/// DSpark blocks `planAll` emits (`calls_check.zig:55`).
pub const DSPARK_BLOCKS: [u32; 3] = [40, 41, 42];
/// DSpark block rows (`calls_check.zig:56`).
pub const DSPARK_ROWS: i64 = 16;

/// The capture's host planning inputs and derived options
/// (`calls_check.zig:317`-`:323` `checkAll`'s front half).
#[derive(Clone, Debug, PartialEq)]
pub struct CapturePlan {
    pub widths: crate::block::Widths,
    pub windows: Vec<Window>,
    pub options: Options,
}

/// Loads `<dir>`'s capture into the widths, windows and derived emitter
/// options `checkAll` builds before emitting (`calls_check.zig:317`-`:323`).
///
/// # Errors
/// [`CaptureError::Io`] when `weights.json`, `meta.json` or `ops.jsonl`
/// cannot be read; otherwise the parser/listing errors of
/// [`widths_from_capture`], [`windows`], [`gm_widths`] or [`options_of`].
pub fn capture_plan(dir: &Path, experts: &str) -> Result<CapturePlan, CaptureError> {
    let weights_text =
        std::fs::read_to_string(dir.join("weights.json")).map_err(|_| CaptureError::Io)?;
    let widths = widths_from_capture(&weights_text, experts)?;
    let ws = windows(dir)?;
    let mut plan = CapturePlan {
        widths,
        windows: ws,
        options: Options::default(),
    };
    gm_widths(&mut plan.widths, &plan.windows)?;
    let mut opts = options_of(dir)?;
    opts.gm_v2 = gm_mode(&plan.windows);
    opts.r1_sig = !opts.r1 && r1_sig_of(&plan.windows);
    plan.options = opts;
    Ok(plan)
}

/// The option notices `checkAll` logs before the window loop
/// (`calls_check.zig:324`-`:326`).
#[must_use]
pub fn options_notices(o: &Options) -> String {
    let mut out = String::new();
    if o.r1 {
        out.push_str("options: R1 (the capture's knobs)\n");
    }
    if o.r1_sig {
        out.push_str(
            "options: R1's trailing arguments at their off values (the twin's bindings)\n",
        );
    }
    if o.gm_v2 != GmMode::Off {
        let mode = match o.gm_v2 {
            GmMode::Off => "off",
            GmMode::One => "one",
            GmMode::Split => "split",
        };
        out.push_str(&format!(
            "options: x3gm v2 {mode} (the capture's launches)\n"
        ));
    }
    out
}

/// The `aot.json` variant gate from its text (`calls_check.zig:330`-`:332`):
/// specs only when the text carries a `"consts"` key, parsed with
/// [`aot_host::parse_specs`].
///
/// # Errors
/// [`SpecError`] from [`aot_host::parse_specs`] when the text is malformed.
pub fn aot_variants_from_text(text: &str) -> Result<Option<Vec<KernelJson>>, SpecError> {
    if !text.contains("\"consts\"") {
        return Ok(None);
    }
    aot_host::parse_specs(text).map(Some)
}

/// The variant gate over `<dir>/aot/aot.json` (`calls_check.zig:330`-`:332`):
/// a missing or unreadable file is no gate, as upstream ignores the read
/// error (`else |_| {}`).
///
/// # Errors
/// [`SpecError`] when a readable file carries `"consts"` but fails
/// [`aot_host::parse_specs`].
pub fn aot_variants_from_dir(dir: &Path) -> Result<Option<Vec<KernelJson>>, SpecError> {
    let Ok(text) = std::fs::read_to_string(dir.join("aot").join("aot.json")) else {
        return Ok(None);
    };
    aot_variants_from_text(&text)
}

/// Why [`check_windows`] refused a capture/emitted pair or a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckError {
    /// `Flow::call` refused malformed op/buffer fields.
    Flow(CaptureError),
    /// `Variants::check` refused splitting a Triton call.
    Split(triton_call::Error),
    /// A capture-dir driver failed to read/parse its capture.
    Capture(CaptureError),
    /// A capture-dir driver's emitter refused a window or phase.
    Window(crate::block_window::WindowError),
    /// `aot_host::parse_specs` refused an `aot.json` descriptor set.
    Spec(SpecError),
    /// Labelled safe guard: windows and emitted call lists differ in length,
    /// or a launched call had no slot after its glue steps.
    InvalidInput,
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CheckError::Flow(e) => write!(f, "{e}"),
            CheckError::Split(e) => write!(f, "{e}"),
            CheckError::Capture(e) => write!(f, "{e}"),
            CheckError::Window(e) => write!(f, "{e}"),
            CheckError::Spec(e) => write!(f, "{e}"),
            CheckError::InvalidInput => f.write_str("InvalidInput"),
        }
    }
}

impl std::error::Error for CheckError {}

impl From<CaptureError> for CheckError {
    fn from(e: CaptureError) -> Self {
        CheckError::Flow(e)
    }
}

impl From<triton_call::Error> for CheckError {
    fn from(e: triton_call::Error) -> Self {
        CheckError::Split(e)
    }
}

fn layers_text(layers: &[u32]) -> String {
    let parts: Vec<String> = layers.iter().map(u32::to_string).collect();
    format!("{{ {} }}", parts.join(", "))
}

/// The `checkAll` window loop and final summary (`calls_check.zig:333`-`:382`)
/// over capture `windows` and their already-emitted `all` call lists.
/// `emitted[i]` is the full call list for `windows[i]` (glue steps included);
/// launched calls are filtered with [`block_calls::launches`]. Returns
/// `bad + flow.miswired` and appends the mismatch, window and summary lines
/// to `log`; at most `show` mismatches are printed per window.
///
/// # Errors
/// [`CheckError::InvalidInput`] when `windows` and `emitted` differ in
/// length or a launched call has no post-glue slot; otherwise the
/// [`calls_check::Error`] / [`triton_call::Error`] of a call check.
pub fn check_windows<'a, 'v>(
    windows: &[Window],
    emitted: &[Vec<Call<'a>>],
    mut variants: Option<&mut Variants<'v>>,
    log: &mut String,
    show: usize,
) -> Result<usize, CheckError> {
    if windows.len() != emitted.len() {
        return Err(CheckError::InvalidInput);
    }
    let mut bad: usize = 0;
    let mut roles = block_calls::Roles::default();
    let mut flow = Flow::default();
    let mut last_set = String::new();
    for (win, all) in windows.iter().zip(emitted) {
        if last_set != win.set {
            // each set ran in its own engine
            roles = block_calls::Roles::default();
            flow.last.clear();
        }
        last_set.clone_from(&win.set);
        let cs = block_calls::launches(all);
        let mut equal: usize = 0;
        let mut shown: usize = 0;
        let m = cs.len().min(win.ops.len());
        let mut g: usize = 0; // the next of `all`: our glue steps and the scopes in emission order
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
                Some(v) => v.check(c, op)?,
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
            if let Some(why) = block_calls::check(c, op, &mut roles) {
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

/// One planned backbone row bucket (`calls_check.zig:44`-`:53`): takes `cs`
/// into `plan` and returns the exact log line (`triton` calls counted,
/// extension = total - triton, L2 prefetch = names starting
/// `tf_dsv41_l2p`).
///
/// # Errors
/// [`buffers::Error`] from [`Plan::add`].
pub fn plan_backbone_bucket(
    plan: &mut Plan,
    n: i64,
    cs: &[Call<'_>],
) -> Result<String, buffers::Error> {
    plan.add(cs)?;
    let tri = cs.iter().filter(|c| c.triton).count();
    let pf = cs
        .iter()
        .filter(|c| c.name.starts_with("tf_dsv41_l2p"))
        .count();
    Ok(format!(
        "backbone window, {n} rows: {} launches ({tri} Triton, {} extension incl. {pf} L2 prefetch)\n",
        cs.len(),
        cs.len() - tri
    ))
}

/// One planned DSpark block bucket (`calls_check.zig:56`-`:58`): takes `cs`
/// into `plan` and returns the exact log line.
///
/// # Errors
/// [`buffers::Error`] from [`Plan::add`].
pub fn plan_dspark_bucket(
    plan: &mut Plan,
    layer: u32,
    cs: &[Call<'_>],
) -> Result<String, buffers::Error> {
    plan.add(cs)?;
    Ok(format!(
        "DSpark block {layer}, 16 rows: {} launches\n",
        cs.len()
    ))
}

/// The `planAll` scope totals lines (`calls_check.zig:60`-`:62`): one line
/// per persistent/window/layer scope, each `"{name}: {roles} roles, {MiB:.1}
/// MiB\n"` with 1 MiB = 1 << 20.
#[must_use]
pub fn plan_totals_lines(plan: &Plan) -> [String; 3] {
    let t = plan.totals();
    let names = ["persistent (s.)", "window (w.)", "layer (L.)"];
    std::array::from_fn(|i| {
        format!(
            "{}: {} roles, {:.1} MiB\n",
            names[i],
            t.roles[i],
            t.bytes[i] as f64 / (1u64 << 20) as f64
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::{Arg, Begin, Dt, Named, Role, Tensor};
    use serde_json::{Map, Value, json};

    fn tensor<'a>(role: &'a str, shape: &'a [i64], stride: &'a [i64]) -> Tensor<'a> {
        Tensor {
            role: Role::Buf(role),
            dt: Dt::Bf16,
            shape,
            stride,
            offset: 0,
        }
    }

    fn window(
        set: &str,
        phase: &str,
        layers: Vec<u32>,
        n: i64,
        start: i64,
        ops: Vec<Map<String, Value>>,
    ) -> Window {
        Window {
            set: set.to_owned(),
            phase: phase.to_owned(),
            layers,
            n,
            start,
            ops,
            prefill: phase.starts_with('p'),
        }
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-dsv41-calls-check-host-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Port-added: `capture_plan` mirrors `checkAll`'s front half
    /// (`calls_check.zig:317`-`:323`) over the copied `expert-k2.txt`
    /// fixture: trellis widths from weights.json, windows from meta/ops,
    /// routed K2 bits from x3gm launches, x3gm v2 mode and the R1 signature.
    #[test]
    fn capture_plan_reads_widths_windows_gm_and_derived_options() {
        let experts = include_str!("../fixtures/expert-k2.txt");
        let dir = temp_dir("capture");
        std::fs::write(
            dir.join("weights.json"),
            r#"{"L0.attn.wq_a.trellis": {"shape": [2, 4, 64]}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("meta.json"),
            r#"{"prompt": 100, "windows": [16, 16],
                "sets": {"a": {"layers": [0, 1]}},
                "env": {"TF_TP_WORLD": "2", "TF_TP_RANK": "1"}}"#,
        )
        .unwrap();
        let mut run_args = vec![json!({"v": 0}); 26];
        run_args[24] = json!({"v": -1});
        let gateup = json!({
            "set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.gateup",
            "args": [null,null,null,null,null,null,null,null,null,null,
                     {"weight": "L3.moe.w1.svh"}, null,null,null,null,null, {"v": 4}]
        });
        let down = json!({
            "set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.down",
            "args": [null,null,null,null,null,null,null,null,
                     {"weight": "L3.moe.w2.svh"}, null, null, null,
                     {"v": 10}]
        });
        let rot = json!({"set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.rot"});
        let gu2 = json!({"set": "a", "phase": "p16", "name": "tf_dsv41_x3gm_v1.gateup2"});
        let run = json!({
            "set": "a", "phase": "p16", "name": "tf_dsv41_mhc_cuda_v1.run",
            "args": run_args
        });
        let ops = [
            json!({"set": "a", "phase": "w16", "name": "k.one"}),
            gateup,
            down,
            rot,
            gu2,
            run,
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        std::fs::write(dir.join("ops.jsonl"), ops).unwrap();
        let plan = capture_plan(&dir, experts).unwrap();
        assert_eq!(plan.widths.k2("L0.attn.wq_a"), Ok(8));
        assert!(!plan.widths.experts.is_empty());
        assert_eq!(plan.widths.gm.get(&3), Some(&[1 << 4, 1 << 10]));
        assert_eq!(plan.windows.len(), 2);
        assert_eq!((plan.windows[0].n, plan.windows[0].start), (16, 100));
        assert_eq!((plan.windows[1].n, plan.windows[1].start), (16, 132));
        assert!(plan.windows[1].prefill);
        assert_eq!((plan.options.world, plan.options.rank), (2, 1));
        assert!(!plan.options.r1);
        assert!(plan.options.r1_sig);
        assert_eq!(plan.options.gm_v2, GmMode::One);
        let missing = capture_plan(&dir.join("missing"), experts);
        assert_eq!(missing, Err(CaptureError::Io));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: `optionsNotices` (`calls_check.zig:324`-`:326`) logs R1,
    /// R1's signature and the launched x3gm v2 mode only when set.
    #[test]
    fn options_notices_print_r1_signature_and_gm_mode_when_enabled() {
        let base = Options::default();
        assert_eq!(options_notices(&base), "");
        let r1 = Options {
            r1: true,
            r1_sig: true,
            ..base
        };
        // Upstream sets r1_sig only when !r1, but the two notices are
        // independent lines in `checkAll`.
        assert_eq!(
            options_notices(&r1),
            "options: R1 (the capture's knobs)\n\
             options: R1's trailing arguments at their off values (the twin's bindings)\n"
        );
        let sig = Options {
            r1_sig: true,
            gm_v2: GmMode::Split,
            ..base
        };
        assert_eq!(
            options_notices(&sig),
            "options: R1's trailing arguments at their off values (the twin's bindings)\n\
             options: x3gm v2 split (the capture's launches)\n"
        );
        let one = Options {
            gm_v2: GmMode::One,
            ..base
        };
        assert_eq!(
            options_notices(&one),
            "options: x3gm v2 one (the capture's launches)\n"
        );
    }

    /// Port-added: the `aot.json` variant gate (`calls_check.zig:330`-`:332`)
    /// only parses when the text carries `"consts"`; a missing file ignores
    /// the read error and a malformed gated file refuses `BadJson`.
    #[test]
    fn aot_variants_gate_requires_consts_and_ignores_missing_file() {
        assert!(
            aot_variants_from_text(r#"{"kernels":[]}"#)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            aot_variants_from_text(r#"{"kernels":not json"consts""#).err(),
            Some(SpecError::BadJson)
        );
        let good = r#"{"kernels":[
            {"fn":"k","hash":"aaaa1111bbbb2222","name":"k","num_warps":4,
             "params":[{"name":"X","type":"*bf16","div16":false,"nospec":false},
                       {"name":"N","type":"i32","div16":false,"nospec":false}],
             "consts":{"TILE":{"int":16}}}]}"#;
        let specs = aot_variants_from_text(good).unwrap().unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].function, "k");
        assert_eq!(specs[0].hash, "aaaa1111bbbb2222");

        let dir = temp_dir("aot");
        assert!(aot_variants_from_dir(&dir).unwrap().is_none());
        std::fs::create_dir_all(dir.join("aot")).unwrap();
        std::fs::write(dir.join("aot").join("aot.json"), r#"{"kernels":[]}"#).unwrap();
        assert!(aot_variants_from_dir(&dir).unwrap().is_none());
        std::fs::write(dir.join("aot").join("aot.json"), good).unwrap();
        assert!(aot_variants_from_dir(&dir).unwrap().is_some());
        std::fs::write(dir.join("aot").join("aot.json"), r#"{"consts":0}"#).unwrap();
        assert_eq!(aot_variants_from_dir(&dir).err(), Some(SpecError::BadJson));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: `check_windows` mirrors the per-window compare/log half
    /// of `checkAll` (`calls_check.zig:346`-`:374`): equality counts, name
    /// mismatches, the `show` cap, the length mismatch penalty and the log
    /// lines for a non-Triton window without variants.
    #[test]
    fn check_windows_matches_reports_mismatches_and_caps_shown_lines() {
        let a = [Named {
            name: "x",
            arg: Arg::I(1),
        }];
        let c1 = Call {
            name: "k.a",
            args: &a,
            ..Call::default()
        };
        let c2 = Call {
            name: "k.b",
            args: &a,
            ..Call::default()
        };
        let c3 = Call {
            name: "k.c",
            args: &a,
            ..Call::default()
        };
        let op_a = json!({"name": "k.a", "args": [{"t": "int", "v": 1}], "buffers": []})
            .as_object()
            .unwrap()
            .clone();
        let op_b = json!({"name": "other", "args": [{"t": "int", "v": 1}], "buffers": []})
            .as_object()
            .unwrap()
            .clone();
        let op_c = json!({"name": "other2", "args": [{"t": "int", "v": 1}], "buffers": []})
            .as_object()
            .unwrap()
            .clone();
        let ws = [window(
            "s",
            "w16",
            vec![0, 1],
            16,
            100,
            vec![op_a.clone(), op_b, op_c],
        )];
        let all = [vec![c1, c2, c3]];
        let mut log = String::new();
        let bad = check_windows(&ws, &all, None, &mut log, 1).unwrap();
        assert_eq!(bad, 2);
        assert_eq!(
            log,
            "  s w16 #1 k.b: name k.b vs captured other\n\
             s w16 (layers { 0, 1 }, n 16, from 100): 1/3 calls equal, 3 emitted\n\
             dataflow: 0 first reads hold another role's bytes; roles written between calls by uncaptured ops (reads):\n\
             Triton variants: not checked (no aot.json with constexprs)\n\
             read-only first touches (inputs glue fills; in-place updates not listed):\n"
        );

        // Length mismatch adds one to bad and is reflected in "emitted".
        let ws_short = [window("s", "w16", vec![0], 16, 100, vec![op_a])];
        let mut log2 = String::new();
        let bad2 = check_windows(&ws_short, &all, None, &mut log2, 2).unwrap();
        assert_eq!(bad2, 1);
        assert!(log2.contains("1/1 calls equal, 3 emitted\n"));

        // Parallel lengths must agree.
        assert_eq!(
            check_windows(&ws, &[], None, &mut String::new(), 1),
            Err(CheckError::InvalidInput)
        );
    }

    /// Port-added: `check_windows` runs glue scope starts/`glue_call`,
    /// Flow dataflow (inputs/glue/miswired log), set-change resets and the
    /// final summary (`calls_check.zig:336`-`:382`).
    #[test]
    fn check_windows_tracks_glue_flow_scopes_and_dataflow_summary() {
        let shape = [4i64];
        let stride = [1i64];
        let t = |role: &'static str| {
            Arg::T(Tensor {
                role: Role::Buf(role),
                dt: Dt::Bf16,
                shape: &shape,
                stride: &stride,
                offset: 0,
            })
        };
        let args_a = [Named {
            name: "x",
            arg: t("L.a"),
        }];
        let args_b = [Named {
            name: "x",
            arg: t("L.b"),
        }];
        let glue_args = [Named {
            name: "g",
            arg: t("L.g"),
        }];
        let op = |name: &str, id: i64, before: &str, after: &str| {
            json!({
                "name": name,
                "args": [{"name": "x", "t": "tensor", "dtype": "bfloat16",
                          "shape": [4], "stride": [1], "offset": 0, "buf": id}],
                "buffers": [{"id": id, "key": "storage-1",
                             "before": before, "after": after, "nbytes": 16}]
            })
            .as_object()
            .unwrap()
            .clone()
        };
        let glue = Call {
            glue: true,
            begin: Begin::Window,
            name: "glue.copy",
            args: &glue_args,
            ..Call::default()
        };
        let c1 = Call {
            name: "k.a",
            begin: Begin::Window,
            args: &args_a,
            ..Call::default()
        };
        let c2 = Call {
            name: "k.b",
            args: &args_b,
            ..Call::default()
        };
        let c3 = Call {
            name: "k.c",
            args: &args_a,
            ..Call::default()
        };
        let ops = vec![
            op("k.a", 1, "d1", "d1"),
            op("k.b", 2, "d1", "d1"),
            op("k.c", 3, "d0", "d2"),
        ];
        let ws = [window("a", "w16", vec![0], 16, 100, ops)];
        let all = [vec![glue, c1, c2, c3]];
        let mut log = String::new();
        let bad = check_windows(&ws, &all, None, &mut log, 4).unwrap();
        assert_eq!(bad, 1); // only the miswired first read
        assert_eq!(
            log,
            "  a w16 #1 k.b: L.b first read holds what L.a last held\n\
             a w16 (layers { 0 }, n 16, from 100): 3/3 calls equal, 3 emitted\n\
             dataflow: 1 first reads hold another role's bytes; roles written between calls by uncaptured ops (reads): L.a=1\n\
             Triton variants: not checked (no aot.json with constexprs)\n\
             read-only first touches (inputs glue fills; in-place updates not listed): L.a=1 L.b=1\n"
        );

        // A new set clears roles and flow.last (so the same role/storage read
        // is no longer miswired), while inputs are cumulative as in upstream.
        let op_b = op("k.b", 4, "d1", "d1");
        let ws2 = [
            window("a", "w16", vec![0], 16, 100, vec![op("k.a", 1, "d1", "d1")]),
            window("b", "w16", vec![0], 16, 100, vec![op_b]),
        ];
        let c1b = Call {
            name: "k.a",
            begin: Begin::Window,
            args: &args_a,
            ..Call::default()
        };
        let c2b = Call {
            name: "k.b",
            args: &args_b,
            ..Call::default()
        };
        let all2 = [vec![c1b], vec![c2b]];
        let mut log2 = String::new();
        let bad2 = check_windows(&ws2, &all2, None, &mut log2, 4).unwrap();
        assert_eq!(bad2, 0);
        assert!(log2.contains("dataflow: 0 first reads"));
        assert!(log2.contains("reads):\nTriton variants"));
        assert!(log2.ends_with("listed): L.a=1 L.b=1\n"));
    }

    /// Port-added: `check_windows` runs the `Variants` gate over the emitted
    /// Triton calls when specs are given, counting checked/wrong and logging
    /// the 12-character wanted hash; a matching variant passes
    /// (`calls_check.zig:360`-`:365`).
    #[test]
    fn check_windows_applies_the_variants_gate_and_summarizes_counters() {
        let specs = aot_host::parse_specs(
            r#"{"kernels":[
             {"fn":"k","hash":"aaaa1111bbbb2222","name":"k","num_warps":4,
              "params":[{"name":"X","type":"*bf16","div16":false,"nospec":false},
                        {"name":"N","type":"i32","div16":false,"nospec":false}],
              "consts":{"TILE":{"int":16}}}]}"#,
        )
        .unwrap();
        let shape = [3i64, 4];
        let stride = [4i64, 1];
        let x = tensor("L.x", &shape, &stride);
        let args = [
            Named {
                name: "X",
                arg: Arg::T(x),
            },
            Named {
                name: "N",
                arg: Arg::I(7),
            },
        ];
        let call = Call {
            triton: true,
            name: "k",
            grid: [1, 1, 1],
            args: &args,
            ..Call::default()
        };
        let op = |hash: &str| {
            json!({
                "name": "k",
                "grid": [1, 1, 1],
                "hash": hash,
                "args": [
                    {"name": "X", "t": "tensor", "dtype": "bfloat16",
                     "shape": [3, 4], "stride": [4, 1], "offset": 0, "buf": 5},
                    {"name": "N", "t": "int", "v": 7}
                ],
                "buffers": [{"id": 5, "key": "storage-1", "nbytes": 4096,
                             "before": "dA", "after": "dA"}]
            })
            .as_object()
            .unwrap()
            .clone()
        };
        let ws = [window(
            "s",
            "w16",
            vec![0],
            16,
            0,
            vec![op("aaaa1111bbbb2222"), op("0000aaaa1111")],
        )];
        let all = [vec![call]];
        let mut v = Variants::new(&specs);
        let mut log = String::new();
        let bad = check_windows(&ws, &all, Some(&mut v), &mut log, 4).unwrap();
        // Only the first captured op is paired (m = min(1, 2)); the extra op
        // makes the lengths differ and adds one to bad.
        assert_eq!(bad, 1);
        assert_eq!((v.checked, v.wrong), (1, 0));
        assert!(log.contains("1/2 calls equal, 1 emitted\n"));
        assert!(log.contains("Triton variants: 1 calls, 0 picked wrong\n"));
        // Two windows: one matching, one wrong hash.
        let ws2 = [
            window("s", "w16", vec![0], 16, 0, vec![op("aaaa1111bbbb2222")]),
            window("s", "w16", vec![0], 16, 0, vec![op("0000aaaa1111")]),
        ];
        let all2 = [vec![call], vec![call]];
        let mut v2 = Variants::new(&specs);
        let mut log2 = String::new();
        let bad2 = check_windows(&ws2, &all2, Some(&mut v2), &mut log2, 4).unwrap();
        assert_eq!(bad2, 1);
        assert_eq!((v2.checked, v2.wrong), (2, 1));
        assert!(
            log2.contains("  s w16 #0 k: variant: 1 of 1 variants match (want 0000aaaa1111)\n")
        );
        assert!(log2.contains("Triton variants: 2 calls, 1 picked wrong\n"));
    }

    /// Port-added: `planAll`'s host bucket bookkeeping and exact log lines
    /// (`calls_check.zig:44`-`:62`): Triton/extension/L2-prefetch counts,
    /// DSpark lines, Plan accumulation and per-scope rounded MiB totals.
    #[test]
    fn plan_buckets_count_calls_feed_the_plan_and_format_totals() {
        assert_eq!(BACKBONE_LAYERS, 40);
        assert_eq!(ROW_BUCKETS, [1, 2, 3, 4, 8, 16]);
        assert_eq!(BACKBONE_START, 4080);
        assert_eq!(DSPARK_BLOCKS, [40, 41, 42]);
        assert_eq!(DSPARK_ROWS, 16);
        let shape = [2i64, 4];
        let stride = [4i64, 1];
        let st = tensor("s.tab", &shape, &stride);
        let wv = tensor("w.k", &shape, &stride);
        let lv = tensor("L.a", &shape, &stride);
        let args = [
            Named {
                name: "s",
                arg: Arg::T(st),
            },
            Named {
                name: "w",
                arg: Arg::T(wv),
            },
            Named {
                name: "l",
                arg: Arg::T(lv),
            },
        ];
        let tri = Call {
            triton: true,
            name: "tf_dsv41_l2p.v1.x",
            args: &args,
            ..Call::default()
        };
        let ext = Call {
            name: "ext.k",
            args: &args,
            ..Call::default()
        };
        let cs = [tri, ext];
        let mut plan = Plan::default();
        let line = plan_backbone_bucket(&mut plan, 1, &cs).unwrap();
        assert_eq!(
            line,
            "backbone window, 1 rows: 2 launches (1 Triton, 1 extension incl. 1 L2 prefetch)\n"
        );
        let dline = plan_dspark_bucket(&mut plan, 40, &cs).unwrap();
        assert_eq!(dline, "DSpark block 40, 16 rows: 2 launches\n");
        let totals = plan_totals_lines(&plan);
        // Each role is 2*4*2 = 16 bytes, rounded to 256; three scopes.
        assert_eq!(
            totals,
            [
                "persistent (s.): 1 roles, 0.0 MiB\n".to_owned(),
                "window (w.): 1 roles, 0.0 MiB\n".to_owned(),
                "layer (L.): 1 roles, 0.0 MiB\n".to_owned(),
            ]
        );
        assert_eq!(plan.totals().bytes, [256, 256, 256]);
    }
}
