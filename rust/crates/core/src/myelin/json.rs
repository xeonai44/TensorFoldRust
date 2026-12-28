//! JSON and SSE telemetry rendering for TensorFold Myelin HTTP endpoints.
//!
//! Port of `zig/src/core/myelin/json.zig` (301 lines): `renderStatusJson` /
//! `renderStatusJsonWithOpen`, `copySourceJson`, `renderEventsSse` and
//! `writeEventJson` over the host State, OpenTarget list, ModelProfile,
//! BlockGraph and Ledger. HTTP transport remains a server/runtime concern.

use super::bench;
use super::codegen;
use super::open_kernels::{OpenTarget, write_open_targets_json};
use super::policy::{write_json_string, JobOrigin};
use super::state::{
    Event, EventKind, Mode, ShapeState, State, MAX_EVENTS, MAX_PREFILL_POINTS,
    MAX_SPEED_POINTS,
};
use super::genome::Phase;

fn mode_tag(m: Mode) -> &'static str {
    match m {
        Mode::Myelin => "myelin",
        Mode::Baseline => "baseline",
    }
}

fn shape_state_tag(s: ShapeState) -> &'static str {
    match s {
        ShapeState::Discovered => "discovered",
        ShapeState::Compiling => "compiling",
        ShapeState::Benchmarking => "benchmarking",
        ShapeState::Evolved => "evolved",
        ShapeState::Optimal => "optimal",
        ShapeState::Foraging => "foraging",
        ShapeState::Proven => "proven",
    }
}

fn event_kind_tag(k: EventKind) -> &'static str {
    match k {
        EventKind::Discovered => "discovered",
        EventKind::Compiled => "compiled",
        EventKind::Promoted => "promoted",
        EventKind::Rejected => "rejected",
        EventKind::Cached => "cached",
        EventKind::Policy => "policy",
        EventKind::ModeChange => "mode_change",
        EventKind::Reset => "reset",
        EventKind::Transfer => "transfer",
        EventKind::Breed => "breed",
        EventKind::Forage => "forage",
    }
}

fn origin_tag(o: JobOrigin) -> &'static str {
    match o {
        JobOrigin::Stage1 => "stage1",
        JobOrigin::Stage2 => "stage2",
        JobOrigin::Breed => "breed",
        JobOrigin::Transfer => "transfer",
        JobOrigin::Cache => "cache",
        JobOrigin::Forage => "forage",
        JobOrigin::Custom => "custom",
    }
}

fn phase_tag(p: Phase) -> &'static str {
    match p {
        Phase::Decode => "decode",
        Phase::Prefill => "prefill",
    }
}

/// Renders full JSON telemetry for GET /v1/myelin/status
/// (`json.zig:11  pub fn renderStatusJson`).
#[must_use]
pub fn render_status_json(st: &State) -> String {
    render_status_json_with_open(st, &[])
}

/// Renders full JSON telemetry including registered Open Non-Matmul Kernels,
/// Witness, Journal, Profile, and Receipts
/// (`json.zig:16  pub fn renderStatusJsonWithOpen`).
#[must_use]
pub fn render_status_json_with_open(st: &State, open_targets: &[OpenTarget]) -> String {
    let mut evolved_n: u32 = 0;
    let mut proven_n: u32 = 0;
    let mut total_explored: u64 = 0;
    let mut total_space: u64 = 0;
    let mut weighted_base: f64 = 0.0;
    let mut weighted_active: f64 = 0.0;
    let mut peak_gbs: f64 = 0.0;
    for s in &st.shapes[..st.shape_count] {
        if s.promotions > 0 {
            evolved_n += 1;
        }
        if s.stage >= 4 {
            proven_n += 1;
        }
        total_explored += u64::from(s.visited.count);
        total_space += u64::from(s.space_size.max(s.visited.count));
        if s.baseline_us > 0.0 && s.active_us > 0.0 {
            let weight = s.calls.max(1) as f64;
            weighted_base += s.baseline_us * weight;
            weighted_active += s.active_us * weight;
            let gbs = s.weight_bytes as f64 / (s.active_us * 1e3);
            if gbs > peak_gbs {
                peak_gbs = gbs;
            }
        }
    }
    let overall_gain = if weighted_base > 0.0 {
        (weighted_base - weighted_active) / weighted_base * 100.0
    } else {
        0.0
    };
    let continuous = st.continuous.load(std::sync::atomic::Ordering::Acquire);
    let paused = st.paused.load(std::sync::atomic::Ordering::Acquire);
    let uptime = super::state::now_ms().saturating_sub(st.started_ms).max(0);
    let mut o = format!(
        "{{\"enabled\":true,\"mode\":\"{}\",\"continuous\":{},\"paused\":{},\"uptime_ms\":{},\"activity\":",
        mode_tag(st.current_mode()),
        continuous,
        paused,
        uptime
    );
    write_json_string(
        &mut o,
        &st.activity_buf[..usize::from(st.activity_len).min(st.activity_buf.len())],
    );
    o.push_str(",\"chip\":");
    write_json_string(&mut o, st.policy.chip());
    o.push_str(&format!(
        ",\"live\":{{\"shape_id\":{},\"origin\":\"{}\",\"dna\":",
        st.live_shape_id,
        origin_tag(st.live_origin)
    ));
    write_json_string(
        &mut o,
        &st.live_dna_buf[..usize::from(st.live_dna_len).min(st.live_dna_buf.len())],
    );
    o.push_str("},\"model\":");
    write_json_string(&mut o, st.policy.model());
    o.push_str(&format!(
        ",\"chip_gbs\":{:.1},\"chip_tflops\":{:.1},\"peak_gbs\":{:.1},\"allow_sk\":{},\"cache_hits\":{},\"commit_every\":{},\"commit_baseline\":{},\"commit_gain_pct\":{:.2}",
        st.policy.chip_gbs,
        st.policy.chip_tflops,
        peak_gbs,
        st.policy.allow_sk,
        st.policy.cache_hits,
        st.policy.commit_every,
        st.policy.commit_baseline,
        st.policy.commit_gain_pct
    ));
    o.push_str(&format!(
        ",\"summary\":{{\"shapes\":{},\"evolved\":{},\"proven\":{},\"max_gen\":{},\"explored\":{},\"space_total\":{},\"compiled\":{},\"promoted\":{},\"rejected\":{},\"transfers\":{},\"breeds\":{},\"forage_wins\":{},\"exact_checks\":{},\"exact_passes\":{},\"overall_gain_pct\":{:.2},\"baseline_decode_tps\":{:.2},\"latest_decode_tps\":{:.2},\"peak_decode_tps\":{:.2},\"baseline_prefill_tps\":{:.1},\"latest_prefill_tps\":{:.1},\"peak_prefill_tps\":{:.1}}}",
        st.shape_count,
        evolved_n,
        proven_n,
        st.max_generation,
        total_explored,
        total_space,
        st.total_compiled,
        st.total_promoted,
        st.total_rejected,
        st.total_transfers,
        st.total_breeds,
        st.total_forage_wins,
        st.total_exact_checks,
        st.total_exact_passes,
        overall_gain,
        st.baseline_decode_tps,
        st.latest_decode_tps,
        st.peak_decode_tps,
        st.baseline_prefill_tps,
        st.latest_prefill_tps,
        st.peak_prefill_tps
    ));
    o.push_str(",\"shapes\":[");
    for (i, s) in st.shapes[..st.shape_count].iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let achieved_gbs = if s.active_us > 0.0 {
            s.weight_bytes as f64 / (s.active_us * 1e3)
        } else {
            0.0
        };
        let bw_pct = if st.policy.chip_gbs > 0.0 {
            (achieved_gbs / st.policy.chip_gbs * 100.0).min(100.0)
        } else {
            0.0
        };
        let rows_f = f64::from(if s.bench_rows > 0 {
            s.bench_rows
        } else {
            s.last_rows
        })
        .max(1.0);
        let flops = 2.0 * rows_f * f64::from(s.key.n) * f64::from(s.key.k);
        let total_bytes =
            s.weight_bytes as f64 + 2.0 * rows_f * f64::from(s.key.k + s.key.n);
        let ai = if total_bytes > 0.0 {
            flops / total_bytes
        } else {
            0.0
        };
        let base_gflops = if s.baseline_us > 0.0 {
            flops / (s.baseline_us * 1e3)
        } else {
            0.0
        };
        let active_gflops = if s.active_us > 0.0 {
            flops / (s.active_us * 1e3)
        } else {
            0.0
        };
        o.push_str(&format!("{{\"id\":{},\"role\":", s.id));
        write_json_string(&mut o, s.role());
        o.push_str(&format!(
            ",\"phase\":\"{}\",\"n\":{},\"k\":{},\"bits\":{},\"group\":{},\"sk\":{},\"external_sums\":{},\"calls\":{},\"last_rows\":{},\"peak_rows\":{},\"checked_rows\":{},\"served_blocks\":{},\"weight_mb\":{:.2},\"state\":\"{}\",\"stage\":{},\"gen\":{},\"explored\":{},\"space\":{},\"tested\":{},\"promotions\":{},\"bit_exact\":{}",
            phase_tag(s.key.phase),
            s.key.n,
            s.key.k,
            s.key.bits,
            s.key.group,
            s.active_genome.effective_sk(&s.key),
            s.key.external_sums,
            s.calls,
            s.last_rows,
            s.peak_rows,
            s.checked_rows,
            s.served_blocks,
            s.weight_bytes as f64 / 1e6,
            shape_state_tag(s.state),
            s.stage,
            s.generation,
            s.visited.count,
            s.space_size.max(s.visited.count),
            s.candidates_tested,
            s.promotions,
            s.bit_exact
        ));
        o.push_str(&format!(
            ",\"baseline_us\":{:.2},\"active_us\":{:.2},\"roofline_us\":{:.2},\"achieved_gbs\":{:.1},\"bw_pct\":{:.1},\"ai\":{:.2},\"base_gflops\":{:.1},\"active_gflops\":{:.1},\"base_occ\":{},\"active_occ\":{},\"base_tgem\":{},\"active_tgem\":{},\"gain_pct\":{:.2},\"compile_ms\":{:.1},\"has_source\":true,\"custom\":{},\"witness_calls\":{},\"witness_proven\":{},\"journal_depth\":{},\"tx_id\":{},\"code_sha256\":\"{}\",\"baseline_dna\":",
            s.baseline_us,
            s.active_us,
            s.roofline_us,
            achieved_gbs,
            bw_pct,
            ai,
            base_gflops,
            active_gflops,
            s.base_max_threads,
            s.active_max_threads,
            s.base_tgem_bytes,
            s.active_tgem_bytes,
            s.gain_pct,
            s.compile_ms_last,
            s.custom,
            s.witness_calls,
            (s.promotions > 0 || s.custom) && s.witness_calls > 0,
            s.journal_depth,
            s.tx_id,
            String::from_utf8_lossy(&s.code_sha256)
        ));
        let base_dna = s.baseline_genome.format_dna();
        write_json_string(&mut o, base_dna.as_bytes());
        o.push_str(",\"active_dna\":");
        let active_dna = if s.custom && s.custom_label_len > 0 {
            s.custom_label().to_vec()
        } else {
            s.active_genome.format_dna().into_bytes()
        };
        write_json_string(&mut o, &active_dna);
        o.push('}');
    }
    o.push_str("],\"open_kernels\":");
    o.push_str(&write_open_targets_json(open_targets));
    o.push_str(",\"model_profile\":");
    o.push_str(&st.model_profile.write_json());
    o.push_str(&format!(
        ",\"receipts\":{{\"verified\":{},\"total_tx\":{},\"retained\":{},\"head_hash\":\"{}\"}}",
        st.ledger.verify_chain(),
        st.ledger.next_tx_id.saturating_sub(1),
        st.ledger.count,
        String::from_utf8_lossy(&st.ledger.head_hash)
    ));
    o.push_str(",\"speed\":[");
    let sp_start = if st.speed_count < MAX_SPEED_POINTS {
        0
    } else {
        st.speed_head
    };
    for k in 0..st.speed_count {
        if k > 0 {
            o.push(',');
        }
        let pt = st.speed[(sp_start + k) % MAX_SPEED_POINTS];
        o.push_str(&format!(
            "{{\"ts\":{},\"decode_tps\":{:.2},\"prefill_tps\":{:.1},\"evolved\":{},\"mode\":\"{}\"}}",
            pt.ts_ms,
            pt.decode_tps,
            pt.prefill_tps,
            pt.evolved_shapes,
            mode_tag(pt.mode)
        ));
    }
    o.push_str("],\"prefill_speed\":[");
    let pf_start = if st.prefill_count < MAX_PREFILL_POINTS {
        0
    } else {
        st.prefill_head
    };
    for k in 0..st.prefill_count {
        if k > 0 {
            o.push(',');
        }
        let pt = st.prefill_speed[(pf_start + k) % MAX_PREFILL_POINTS];
        o.push_str(&format!(
            "{{\"ts\":{},\"prefill_tps\":{:.1},\"evolved\":{},\"mode\":\"{}\"}}",
            pt.ts_ms,
            pt.prefill_tps,
            pt.evolved_shapes,
            mode_tag(pt.mode)
        ));
    }
    o.push_str("],\"events\":[");
    let ev_start = if st.event_count < MAX_EVENTS {
        0
    } else {
        st.event_head
    };
    for k in 0..st.event_count {
        if k > 0 {
            o.push(',');
        }
        let ev = st.events[(ev_start + k) % MAX_EVENTS];
        write_event_json(&mut o, &ev);
    }
    o.push_str("]}");
    o
}

/// `json.zig:195  pub fn copySourceJson` (returns `None` when the shape id is
/// not found).
#[must_use]
pub fn copy_source_json(st: &State, shape_id: u32) -> Option<String> {
    let s = st.shapes[..st.shape_count]
        .iter()
        .find(|s| s.id == shape_id)?;
    let mut o = format!("{{\"id\":{},\"target_kind\":\"matmul\",\"role\":", s.id);
    write_json_string(&mut o, s.role());
    o.push_str(&format!(",\"phase\":\"{}\",\"dna\":", phase_tag(s.key.phase)));
    let active_dna = if s.custom && s.custom_label_len > 0 {
        s.custom_label().to_vec()
    } else {
        s.active_genome.format_dna().into_bytes()
    };
    write_json_string(&mut o, &active_dna);
    o.push_str(",\"baseline_dna\":");
    let baseline_dna = s.baseline_genome.format_dna();
    write_json_string(&mut o, baseline_dna.as_bytes());
    o.push_str(&format!(
        ",\"baseline_us\":{:.2},\"active_us\":{:.2},\"base_occ\":{},\"active_occ\":{},\"base_tgem\":{},\"active_tgem\":{},\"gen\":{},\"bit_exact\":{},\"gain_pct\":{:.2},\"custom\":{},\"witness_calls\":{},\"journal_depth\":{},\"tx_id\":{},\"code_sha256\":\"{}\",\"row_mult\":{},\"tile_mult\":{},\"sg_m\":{},\"compact_m1\":{},\"inline_sums\":{},\"lineage\":[",
        s.baseline_us,
        s.active_us,
        s.base_max_threads,
        s.active_max_threads,
        s.base_tgem_bytes,
        s.active_tgem_bytes,
        s.generation,
        s.bit_exact,
        s.gain_pct,
        s.custom,
        s.witness_calls,
        s.journal_depth,
        s.tx_id,
        String::from_utf8_lossy(&s.code_sha256),
        s.active_genome.row_blocks(),
        s.active_genome.tn,
        s.active_genome.sg_m,
        s.active_genome.compact_m1,
        s.active_genome.inline_sums
    ));
    let lineage_len = usize::from(s.lineage_len).min(s.lineage.len());
    for (li, step) in s.lineage[..lineage_len].iter().enumerate() {
        if li > 0 {
            o.push(',');
        }
        o.push_str(&format!(
            "{{\"gen\":{},\"origin\":\"{}\",\"us\":{:.2},\"gain_pct\":{:.2},\"donor_id\":{},\"dna\":",
            step.generation,
            origin_tag(step.origin),
            step.us,
            step.gain_pct,
            step.donor_id
        ));
        let dna = step.genome.format_dna();
        write_json_string(&mut o, dna.as_bytes());
        o.push('}');
    }
    o.push_str("],\"source\":");
    if let Some(src) = s.active_source.as_deref() {
        write_json_string(&mut o, src.as_bytes());
    } else {
        let mut ranges = [(0usize, 0usize); 2];
        let layout = bench::layout_for(s.key, s.active_genome, &mut ranges);
        let gen_src = codegen::emit_reg_kernel(&layout, s.active_genome)
            .unwrap_or_else(|_| "// Static baseline tf_lane_reg\n".to_owned());
        write_json_string(&mut o, gen_src.as_bytes());
    }
    o.push('}');
    Some(o)
}

/// `json.zig:264  pub fn renderEventsSse`.
#[must_use]
pub fn render_events_sse(st: &State, after_seq: u64, last_seq: &mut u64) -> String {
    let mut buf = [Event::default(); 32];
    let n = st.events_since(after_seq, &mut buf);
    if n == 0 {
        return String::new();
    }
    let mut o = String::new();
    for ev in &buf[..n] {
        o.push_str("event: myelin\ndata: ");
        write_event_json(&mut o, ev);
        o.push_str("\n\n");
        if ev.seq > *last_seq {
            *last_seq = ev.seq;
        }
    }
    o
}

/// `json.zig:280  pub fn writeEventJson`.
pub fn write_event_json(o: &mut String, ev: &Event) {
    o.push_str(&format!(
        "{{\"seq\":{},\"ts\":{},\"kind\":\"{}\",\"shape_id\":{},\"donor_id\":{},\"label\":",
        ev.seq,
        ev.ts_ms,
        event_kind_tag(ev.kind),
        ev.shape_id,
        ev.donor_id
    ));
    write_json_string(o, ev.label());
    o.push_str(",\"dna\":");
    write_json_string(o, ev.dna());
    o.push_str(&format!(
        ",\"compile_ms\":{:.1},\"baseline_us\":{:.2},\"candidate_us\":{:.2},\"gain_pct\":{:.2},\"bit_exact\":{},\"message\":",
        ev.compile_ms, ev.baseline_us, ev.candidate_us, ev.gain_pct, ev.bit_exact
    ));
    write_json_string(o, ev.msg());
    o.push('}');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::myelin::open_kernels::{OpenKey, OpenKind};
    use crate::myelin::policy::Regime;
    use crate::myelin::state::LineageStep;
    use serde_json::Value;

    /// Port-added: full status JSON over a populated state, open targets,
    /// profile, receipts, speed curves and events validates and pins fields.
    #[test]
    fn status_json_with_open_shapes_speed_receipts_and_events() {
        let mut st = State::new("Apple M5 Max", "toy", false, None);
        let k = crate::myelin::genome::ShapeKey {
            n: 100_000,
            k: 4096,
            bits: 4,
            group: 64,
            ..Default::default()
        };
        let (idx, _) = st.find_or_add_locked(k, 4, false).unwrap();
        assert_eq!(0, idx);
        let mut g = st.shapes[0].baseline_genome;
        g.tn = 2;
        g.max_tg = true;
        st.shapes[0].active_genome = g;
        st.shapes[0].baseline_us = 10.0;
        st.shapes[0].active_us = 5.0;
        st.shapes[0].gain_pct = 50.0;
        st.shapes[0].stage = 4;
        st.shapes[0].promotions = 1;
        st.shapes[0].witness_calls = 3;
        st.shapes[0].active_source = Some("kernel void tf_lane_reg() {}".to_owned());
        st.shapes[0].custom = true;
        st.shapes[0].custom_label_buf[..3].copy_from_slice(b"MYL");
        st.shapes[0].custom_label_len = 3;
        st.shapes[0].record_lineage(LineageStep {
            generation: 3,
            origin: JobOrigin::Breed,
            genome: g,
            us: 6.5,
            gain_pct: 42.0,
            donor_id: 7,
        });
        st.hall.record(Regime::DecodeBatch, g, 42.0, 2);
        st.policy.commit_every = 16;
        st.policy.commit_gain_pct = 1.25;
        st.policy.cache_hits = 2;
        st.total_compiled = 5;
        st.total_promoted = 1;
        st.total_rejected = 1;
        st.total_transfers = 1;
        st.total_breeds = 1;
        st.total_forage_wins = 1;
        st.total_exact_checks = 2;
        st.total_exact_passes = 2;
        st.max_generation = 4;
        st.set_live_target(1, "DNA", JobOrigin::Transfer);
        st.record_speed(10.0, 100.0);
        st.record_speed(12.5, 110.0);
        let mut open = OpenTarget {
            id: 2,
            key: OpenKey {
                kind: OpenKind::AttnRope,
                k: 64,
                n: 128,
                xs: false,
            },
            ..OpenTarget::default()
        };
        open.calls.store(3, std::sync::atomic::Ordering::Relaxed);
        open.evolved = true;
        open.witness_calls.store(1, std::sync::atomic::Ordering::Relaxed);
        open.active_sha256 = [b'c'; 64];
        open.label_buf[..3].copy_from_slice(b"LBL");
        open.label_len = 3;
        let js = render_status_json_with_open(&st, &[open]);
        let v: Value = serde_json::from_str(&js).unwrap();
        assert_eq!(true, v["enabled"]);
        assert_eq!("myelin", v["mode"]);
        assert_eq!(true, v["continuous"]);
        assert_eq!("Apple M5 Max", v["chip"]);
        assert_eq!("toy", v["model"]);
        assert_eq!(1, v["live"]["shape_id"]);
        assert_eq!("transfer", v["live"]["origin"]);
        assert_eq!("DNA", v["live"]["dna"]);
        assert_eq!(1, v["summary"]["shapes"]);
        assert_eq!(1, v["summary"]["evolved"]);
        assert_eq!(1, v["summary"]["proven"]);
        assert_eq!(50.0, v["summary"]["overall_gain_pct"]);
        assert_eq!(1, v["shapes"].as_array().unwrap().len());
        let sh = &v["shapes"][0];
        assert_eq!("lm_head", sh["role"]);
        assert_eq!("decode", sh["phase"]);
        assert_eq!("MYL", sh["active_dna"]);
        assert_eq!(true, sh["has_source"]);
        assert_eq!(true, sh["custom"]);
        assert_eq!(true, sh["witness_proven"]);
        assert_eq!(1, sh["promotions"]);
        assert_eq!(1, v["open_kernels"].as_array().unwrap().len());
        assert_eq!("attn_rope", v["open_kernels"][0]["kind"]);
        assert_eq!("LBL", v["open_kernels"][0]["label"]);
        assert_eq!(false, v["model_profile"]["sampled"]);
        assert_eq!(true, v["receipts"]["verified"]);
        assert_eq!(0, v["receipts"]["total_tx"]);
        assert_eq!(2, v["speed"].as_array().unwrap().len());
        assert_eq!(12.5, v["speed"][1]["decode_tps"]);
        assert_eq!(110.0, v["speed"][1]["prefill_tps"]);
        assert_eq!(2, v["prefill_speed"].as_array().unwrap().len());
        assert_eq!(1, v["events"].as_array().unwrap().len());
        assert_eq!("discovered", v["events"][0]["kind"]);
        assert_eq!("decode 100000x4096 q4g64 sk1", v["events"][0]["label"]);
        // baseline wrapper without open targets is also valid JSON
        let v0: Value = serde_json::from_str(&render_status_json(&st)).unwrap();
        assert_eq!(0, v0["open_kernels"].as_array().unwrap().len());
    }

    /// Port-added: copySourceJson generated/custom source, lineage, missing id
    /// and SSE framing/version updates plus event JSON validity.
    #[test]
    fn source_json_sse_and_event_json() {
        let mut st = State::new("chip", "model", true, None);
        assert_eq!(None, copy_source_json(&st, 1));
        let k = crate::myelin::genome::ShapeKey {
            n: 4096,
            k: 4096,
            bits: 4,
            group: 64,
            sk: 2,
            ..Default::default()
        };
        st.find_or_add_locked(k, 4, false).unwrap();
        st.shapes[0].base_max_threads = 128;
        st.shapes[0].active_max_threads = 64;
        st.shapes[0].base_tgem_bytes = 4096;
        st.shapes[0].active_tgem_bytes = 8192;
        st.shapes[0].generation = 5;
        st.shapes[0].gain_pct = 9.5;
        st.shapes[0].witness_calls = 2;
        st.shapes[0].journal_depth = 1;
        st.shapes[0].tx_id = 3;
        st.shapes[0].code_sha256 = [b'd'; 64];
        let mut g = st.shapes[0].active_genome;
        g.tn = 2;
        g.inline_sums = true;
        st.shapes[0].active_genome = g;
        st.shapes[0].record_lineage(LineageStep {
            generation: 2,
            origin: JobOrigin::Custom,
            genome: g,
            us: 7.25,
            gain_pct: 9.5,
            donor_id: 4,
        });
        let js = copy_source_json(&st, 1).unwrap();
        let v: Value = serde_json::from_str(&js).unwrap();
        assert_eq!(1, v["id"]);
        assert_eq!("matmul", v["target_kind"]);
        assert_eq!("decode", v["phase"]);
        assert_eq!(5, v["gen"]);
        assert_eq!(3, v["tx_id"]);
        assert_eq!(1, v["lineage"].as_array().unwrap().len());
        assert_eq!("custom", v["lineage"][0]["origin"]);
        assert!(v["source"].as_str().unwrap().contains("tf_lane_reg"));
        assert!(v["source"].as_str().unwrap().contains("#define TF_TN 2"));
        assert!(v["source"].as_str().unwrap().contains("#define TF_INLINE_SUMS 1"));
        // invalid active genome falls back to the static baseline comment
        let saved = st.shapes[0].active_genome;
        st.shapes[0].active_genome.sk_override = 33;
        let js_bad = copy_source_json(&st, 1).unwrap();
        let v_bad: Value = serde_json::from_str(&js_bad).unwrap();
        assert_eq!("// Static baseline tf_lane_reg\n", v_bad["source"]);
        st.shapes[0].active_genome = saved;

        // explicit custom source is emitted verbatim (escaped JSON)
        st.shapes[0].custom = true;
        st.shapes[0].custom_label_buf[..3].copy_from_slice(b"CUS");
        st.shapes[0].custom_label_len = 3;
        st.shapes[0].active_source = Some("line1\n\"quoted\"".to_owned());
        assert!(st.shapes[0].custom);
        let jc = copy_source_json(&st, 1).unwrap();
        let vc: Value = serde_json::from_str(&jc).unwrap();
        assert_eq!("line1\n\"quoted\"", vc["source"]);
        assert_eq!("CUS", vc["dna"]);

        // SSE: drains events in order, updates last_seq, then returns empty
        let mut last_seq = 0u64;
        let sse = render_events_sse(&st, 0, &mut last_seq);
        assert!(sse.starts_with("event: myelin\ndata: {\"seq\":1,"));
        assert!(sse.ends_with("\n\n"));
        let frames: Vec<&str> = sse.split("\n\n").filter(|s| !s.is_empty()).collect();
        assert_eq!(1, frames.len());
        assert_eq!(1, last_seq);
        assert!(render_events_sse(&st, last_seq, &mut last_seq).is_empty());
        let mut evj = String::new();
        let ev = st.events[0];
        write_event_json(&mut evj, &ev);
        let ve: Value = serde_json::from_str(&evj).unwrap();
        assert_eq!(1, ve["seq"]);
        assert_eq!("discovered", ve["kind"]);
    }
}
