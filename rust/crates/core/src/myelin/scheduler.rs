//! Multi-generational candidate scheduler and outcome recorder for TensorFold
//! Myelin.
//!
//! Host port of `zig/src/core/myelin/scheduler.zig` (332 lines): candidate
//! selection across cache/stage1/stage2-transfer/breed/crossover/forage/sweep
//! over the host `State`, plus outcome recording (exactness gates, elite and
//! Hall-of-Fame updates, promotion gain composition, generation rollover,
//! sibling resets, receipts, cache save and events). Device benchmarking that
//! produces `EvalOutcome` and Metal install/rollback stay runtime gaps.

use super::bench::EvalOutcome;
use super::exact;
use super::explore;
use super::genome::{CacheEntry, Genome, ShapeKey};
use super::policy::{self, HallEntry, JobOrigin};
use super::receipts::{Action, EntryInput, TargetKind};
use super::state::{self, EventKind, ShapeState, State};
use std::sync::atomic::Ordering;

/// `scheduler.zig:13  pub const NextJob`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NextJob {
    pub shape_idx: usize,
    pub key: ShapeKey,
    pub genome: Genome,
    pub origin: JobOrigin,
    pub donor_id: u32,
}

/// `scheduler.zig:21  pub const FastIdleNs`.
pub const FAST_IDLE_NS: i64 = 250_000_000;
/// `scheduler.zig:22  pub const ForageIdleNs`.
pub const FORAGE_IDLE_NS: i64 = 900_000_000;
/// `scheduler.zig:23  pub const ForageCadenceNs`.
pub const FORAGE_CADENCE_NS: i64 = 350_000_000;

fn origin_name(o: JobOrigin) -> &'static str {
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

/// Picks the next unvisited candidate across fast convergence (stages 0-2) or
/// continuous idle foraging (stage 3)
/// (`scheduler.zig:27  pub fn pickNextCandidate`).
#[allow(clippy::too_many_arguments, reason = "mirrors upstream pickNextCandidate")]
pub fn pick_next_candidate(
    state: &mut State,
    cached_entries: &[CacheEntry],
    cached_tried: &mut [bool],
    allow_sk: bool,
    force_step: bool,
    now_ns: i64,
    last_infer_ns: i64,
    last_forage_ns: &mut i64,
) -> Option<NextJob> {
    if state.paused.load(Ordering::Acquire) || state.current_mode() == state::Mode::Baseline {
        return None;
    }
    if !force_step && last_infer_ns > 0 && now_ns - last_infer_ns < FAST_IDLE_NS {
        return None;
    }

    while let Some(idx) = pick_best_fast_shape(state) {
        if state.shapes[idx].stage == 0 {
            state.shapes[idx].stage = 1;
            state.shapes[idx].cand_cursor = 0;
            for (ci, entry) in cached_entries.iter().enumerate() {
                let s = &mut state.shapes[idx];
                if !cached_tried.get(ci).copied().unwrap_or(false)
                    && entry.key == s.key
                    && !s.visited.contains(entry.genome)
                {
                    if ci < cached_tried.len() {
                        cached_tried[ci] = true;
                    }
                    s.visited.insert(entry.genome);
                    s.state = ShapeState::Compiling;
                    return Some(NextJob {
                        shape_idx: idx,
                        key: s.key,
                        genome: entry.genome,
                        origin: JobOrigin::Cache,
                        donor_id: 0,
                    });
                }
            }
        }
        let mut cands = [Genome::default(); 32];
        if state.shapes[idx].stage == 1 {
            let key = state.shapes[idx].key;
            let base = state.shapes[idx].baseline_genome;
            let rows = state.shapes[idx].last_rows;
            let n = Genome::stage1_candidates(&key, base, rows, allow_sk, &mut cands);
            let s = &mut state.shapes[idx];
            while usize::from(s.cand_cursor) < n {
                let cand = cands[usize::from(s.cand_cursor)];
                s.cand_cursor += 1;
                if s.visited.contains(cand) {
                    continue;
                }
                s.visited.insert(cand);
                s.state = ShapeState::Compiling;
                return Some(NextJob {
                    shape_idx: idx,
                    key: s.key,
                    genome: cand,
                    origin: JobOrigin::Stage1,
                    donor_id: 0,
                });
            }
            s.stage = 2;
            s.cand_cursor = 0;
        }
        if state.shapes[idx].stage == 2 {
            let key = state.shapes[idx].key;
            let rows = state.shapes[idx].last_rows;
            let regime = policy::regime_for(key, rows);
            let hall: Vec<HallEntry> = state.hall.slice(regime).to_vec();
            {
                let s = &mut state.shapes[idx];
                while s.transfer_cursor < hall.len() as u8 {
                    let he = hall[usize::from(s.transfer_cursor)];
                    s.transfer_cursor += 1;
                    if he.source_id == s.id || !he.genome.is_valid(&s.key, allow_sk) {
                        continue;
                    }
                    if s.key.phase == crate::myelin::genome::Phase::Decode
                        && s.last_rows > 1
                        && he.genome.compact_m1
                    {
                        continue;
                    }
                    if s.visited.contains(he.genome) {
                        continue;
                    }
                    s.visited.insert(he.genome);
                    s.state = ShapeState::Compiling;
                    return Some(NextJob {
                        shape_idx: idx,
                        key: s.key,
                        genome: he.genome,
                        origin: JobOrigin::Transfer,
                        donor_id: he.source_id,
                    });
                }
            }
            if state.shapes[idx].promotions > 0 {
                let key = state.shapes[idx].key;
                let active = state.shapes[idx].active_genome;
                let rows = state.shapes[idx].last_rows;
                let ru_opt = state.shapes[idx].runner_up();
                let mut bred_n = 0usize;
                if let Some(ru) = ru_opt {
                    let mut tmp_b = [Genome::default(); 8];
                    bred_n = Genome::crossover_breed(&key, active, ru, allow_sk, &mut tmp_b);
                }
                let n = Genome::stage2_mutations(
                    &key, active, ru_opt, rows, allow_sk, &mut cands,
                );
                let s = &mut state.shapes[idx];
                while usize::from(s.cand_cursor) < n {
                    let ci = usize::from(s.cand_cursor);
                    let cand = cands[ci];
                    s.cand_cursor += 1;
                    if s.visited.contains(cand) {
                        continue;
                    }
                    s.visited.insert(cand);
                    s.state = ShapeState::Compiling;
                    let origin = if ci < bred_n {
                        JobOrigin::Breed
                    } else {
                        JobOrigin::Stage2
                    };
                    return Some(NextJob {
                        shape_idx: idx,
                        key: s.key,
                        genome: cand,
                        origin,
                        donor_id: 0,
                    });
                }
            }
            let s = &mut state.shapes[idx];
            s.stage = 3;
            s.state = if s.promotions > 0 {
                ShapeState::Evolved
            } else {
                ShapeState::Optimal
            };
        }
    }

    if state.shape_count == 0 {
        return None;
    }
    if !state.continuous.load(Ordering::Acquire) {
        update_idle_activity_locked(state, false);
        return None;
    }
    if !force_step {
        if last_infer_ns > 0 && now_ns - last_infer_ns < FORAGE_IDLE_NS {
            return None;
        }
        if *last_forage_ns > 0 && now_ns - *last_forage_ns < FORAGE_CADENCE_NS {
            return None;
        }
    }

    while let Some(idx) = pick_best_forage_shape(state) {
        let key = state.shapes[idx].key;
        let rows = state.shapes[idx].last_rows;
        let regime = policy::regime_for(key, rows);
        let hall: Vec<HallEntry> = state.hall.slice(regime).to_vec();
        let mut el_buf = [Genome::default(); 4];
        let mut el_n = 0usize;
        for e in state.shapes[idx].elites {
            if e.valid {
                el_buf[el_n] = e.genome;
                el_n += 1;
            }
        }
        let prop = {
            let s = &mut state.shapes[idx];
            explore::next_forage_candidate(
                s.key,
                s.last_rows,
                allow_sk,
                s.active_genome,
                &el_buf[..el_n],
                &hall,
                &s.visited,
                &mut s.rng_state,
            )
        };
        if let Some(prop) = prop {
            let s = &mut state.shapes[idx];
            s.visited.insert(prop.genome);
            s.state = ShapeState::Foraging;
            *last_forage_ns = now_ns;
            return Some(NextJob {
                shape_idx: idx,
                key: s.key,
                genome: prop.genome,
                origin: prop.origin,
                donor_id: prop.donor_id,
            });
        }
        let s = &mut state.shapes[idx];
        s.stage = 4;
        s.state = ShapeState::Proven;
    }

    state.clear_live_target_locked();
    update_idle_activity_locked(state, true);
    None
}

/// Records verification outcome, advances generations on breakthroughs,
/// ripples Hall-of-Fame DNA, and saves cache
/// (`scheduler.zig:139  pub fn recordOutcome`, returns the event message in
/// place of the caller's `mbuf`).
#[allow(clippy::too_many_arguments, reason = "mirrors upstream recordOutcome")]
pub fn record_outcome(
    state: &mut State,
    shape_idx: usize,
    key: &ShapeKey,
    genome: Genome,
    origin: JobOrigin,
    donor_id: u32,
    source_owned: Option<String>,
    out: &EvalOutcome,
    bench_rows: u32,
    journal_depth: u32,
    promoted: bool,
    lbl: &str,
    dna: &str,
) -> String {
    state.clear_live_target_locked();
    if shape_idx >= state.shape_count {
        return String::new();
    }
    let rec = &mut state.shapes[shape_idx];
    rec.visited.insert(genome);
    rec.candidates_tested += 1;
    rec.bench_rows = bench_rows;
    rec.compile_ms_last = out.compile_ms;
    state.total_exact_checks += 1;
    if out.passed_exact {
        state.total_exact_passes += 1;
        state.shapes[shape_idx].record_elite(genome, out.candidate_us);
    }
    let rec = &mut state.shapes[shape_idx];
    if rec.baseline_us == 0.0 && out.baseline_us > 0.0 {
        rec.baseline_us = out.baseline_us;
        let base = rec.baseline_genome;
        rec.record_elite(base, out.baseline_us);
    }
    if rec.base_max_threads == 0 && out.base_max_threads > 0 {
        rec.base_max_threads = out.base_max_threads;
        rec.base_tgem_bytes = out.base_tgem_bytes;
        if rec.active_max_threads == 0 {
            rec.active_max_threads = out.base_max_threads;
            rec.active_tgem_bytes = out.base_tgem_bytes;
        }
    }
    if rec.active_us == 0.0 && out.baseline_us > 0.0 {
        rec.active_us = out.baseline_us;
    }

    if promoted {
        let sha = match source_owned.as_deref() {
            Some(src) => super::receipts::sha256_hex(src.as_bytes()),
            None => [b'0'; 64],
        };
        rec.active_source = source_owned;
        rec.code_sha256 = sha;
        rec.custom = false;
        rec.custom_label_len = 0;
        rec.witness_calls = 0;
        rec.journal_depth = journal_depth;
        rec.active_genome = genome;
        rec.active_max_threads = out.cand_max_threads;
        rec.active_tgem_bytes = out.cand_tgem_bytes;
        rec.bit_exact = out.bit_exact && genome.bit_exact(key);
        rec.checked_rows = out.served_rows;
        rec.served_blocks = exact::block_bit(bench_rows.min(out.served_rows));
        if rec.promotions == 0 || out.vs_main {
            rec.baseline_us = out.baseline_us;
            rec.active_us = out.candidate_us;
            rec.gain_pct = out.gain_pct;
        } else {
            let prev = rec.gain_pct.max(0.0);
            let comp = 100.0 - (100.0 - prev) * (100.0 - out.gain_pct) / 100.0;
            rec.gain_pct = comp;
            rec.active_us = rec.baseline_us * (1.0 - comp / 100.0);
        }
        rec.promotions += 1;
        let mut max_gen_candidate = None;
        if rec.stage >= 2 {
            rec.generation += 1;
            max_gen_candidate = Some(rec.generation);
            rec.stage = 2;
            rec.cand_cursor = 0;
            rec.transfer_cursor = 0;
        }
        let generation = rec.generation;
        let lineage_gain = rec.gain_pct;
        let lineage_us = rec.active_us;
        rec.record_lineage(state::LineageStep {
            generation,
            origin,
            genome,
            us: lineage_us,
            gain_pct: lineage_gain,
            donor_id,
        });
        rec.state = ShapeState::Evolved;
        let rec_id = rec.id;
        let rec_key = rec.key;
        let rec_role = String::from_utf8_lossy(rec.role()).into_owned();
        let rec_gain_pct = rec.gain_pct;
        let rec_bit_exact = rec.bit_exact;
        let rec_code_sha = rec.code_sha256;
        let rec_generation = rec.generation;

        state.total_promoted += 1;
        if origin == JobOrigin::Cache {
            state.policy.cache_hits += 1;
        }
        if origin == JobOrigin::Transfer {
            state.total_transfers += 1;
        }
        if origin == JobOrigin::Breed {
            state.total_breeds += 1;
        }
        if origin == JobOrigin::Forage {
            state.total_forage_wins += 1;
        }
        if let Some(g) = max_gen_candidate {
            if g > state.max_generation {
                state.max_generation = g;
            }
        }
        let regime = policy::regime_for(rec_key, bench_rows);
        state.hall.record(regime, genome, rec_gain_pct, rec_id);
        for sib in &mut state.shapes[..state.shape_count] {
            if sib.id != rec_id
                && sib.stage >= 3
                && policy::regime_for(sib.key, sib.last_rows) == regime
                && !sib.visited.contains(genome)
            {
                sib.stage = 2;
                sib.cand_cursor = 999;
                sib.transfer_cursor = 0;
            }
        }
        let kind: EventKind = match origin {
            JobOrigin::Cache => EventKind::Cached,
            JobOrigin::Transfer => EventKind::Transfer,
            JobOrigin::Breed => EventKind::Breed,
            JobOrigin::Forage => EventKind::Forage,
            _ => EventKind::Promoted,
        };
        let msg = format!(
            "{} {} (Gen {}): {} ({:.1} -> {:.1} us, +{:.1}%, {})",
            origin.verb(),
            rec_role,
            rec_generation,
            dna,
            out.baseline_us,
            out.candidate_us,
            out.gain_pct,
            if rec_bit_exact { "0-ULP" } else { "SK-gated" }
        );
        state.set_activity_locked(&msg);
        let tx_id = state.ledger.append(EntryInput {
            ts_ms: state::now_ms(),
            action: Action::Promote,
            target_kind: TargetKind::Matmul,
            target_id: rec_id,
            target_name: &rec_role,
            origin: origin_name(origin),
            dna,
            code_sha256: rec_code_sha,
            compile_ms: out.compile_ms,
            baseline_us: out.baseline_us,
            candidate_us: out.candidate_us,
            gain_pct: out.gain_pct,
            bit_exact: rec_bit_exact,
            tgem_bytes: out.cand_tgem_bytes,
            occ: out.cand_max_threads,
            note: &msg,
            ..EntryInput::default()
        });
        state.shapes[shape_idx].tx_id = tx_id;
        state.push_event_donor_locked(
            kind,
            rec_id,
            donor_id,
            lbl.as_bytes(),
            dna.as_bytes(),
            out.compile_ms,
            out.baseline_us,
            out.candidate_us,
            out.gain_pct,
            rec_bit_exact,
            msg.as_bytes(),
        );
        state.save_cache_locked();
        msg
    } else {
        state.total_rejected += 1;
        let rec = &mut state.shapes[shape_idx];
        rec.state = if rec.stage >= 4 {
            ShapeState::Proven
        } else if rec.promotions > 0 {
            ShapeState::Evolved
        } else if rec.stage >= 3 {
            ShapeState::Optimal
        } else {
            ShapeState::Discovered
        };
        let rec_id = rec.id;
        let rec_role = String::from_utf8_lossy(rec.role()).into_owned();
        let msg = if !out.passed_exact {
            format!(
                "Rejected {} ({}): exactness gate failed (max err {:.4})",
                rec_role, dna, out.max_abs_err
            )
        } else {
            format!(
                "Kept incumbent for {}: {} measured {:.1} vs {:.1} us",
                rec_role, dna, out.candidate_us, out.baseline_us
            )
        };
        state.push_event_donor_locked(
            EventKind::Rejected,
            rec_id,
            donor_id,
            lbl.as_bytes(),
            dna.as_bytes(),
            out.compile_ms,
            out.baseline_us,
            out.candidate_us,
            out.gain_pct,
            out.bit_exact,
            msg.as_bytes(),
        );
        msg
    }
}

fn pick_best_fast_shape(state: &State) -> Option<usize> {
    let mut best_idx = None;
    let mut best_score = -1.0f64;
    for (i, s) in state.shapes[..state.shape_count].iter().enumerate() {
        if s.stage >= 3 {
            continue;
        }
        let bonus = if s.stage == 0 {
            1000.0
        } else if s.stage == 1 {
            10.0
        } else {
            1.0
        };
        let score = s.heat() * bonus;
        if score > best_score {
            best_score = score;
            best_idx = Some(i);
        }
    }
    best_idx
}

fn pick_best_forage_shape(state: &State) -> Option<usize> {
    let mut best_idx = None;
    let mut best_score = -1.0f64;
    for (i, s) in state.shapes[..state.shape_count].iter().enumerate() {
        if s.stage != 3 {
            continue;
        }
        let sp = f64::from(s.space_size.max(1));
        let ex = f64::from(s.visited.count);
        let ratio = (ex / sp).min(1.0);
        let score = s.heat() / (1.0 + ratio * 6.0);
        if score > best_score {
            best_score = score;
            best_idx = Some(i);
        }
    }
    best_idx
}

fn update_idle_activity_locked(state: &mut State, all_proven: bool) {
    let ev_n = state.shapes[..state.shape_count]
        .iter()
        .filter(|s| s.promotions > 0)
        .count();
    let msg = if all_proven {
        format!(
            "Proven optimal (Gen {}): {}/{} pathways exhausted reachable DNA",
            state.max_generation, ev_n, state.shape_count
        )
    } else {
        format!(
            "Converged (Gen {}): {}/{} pathways myelinated (Continuous paused)",
            state.max_generation, ev_n, state.shape_count
        )
    };
    state.set_activity_locked(&msg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::myelin::genome::{CacheEntry, Phase};
    use crate::myelin::policy::Regime;

    fn shape_key() -> ShapeKey {
        ShapeKey {
            n: 5120,
            k: 5120,
            bits: 4,
            group: 64,
            sk: 2,
            phase: Phase::Decode,
            external_sums: true,
            ..ShapeKey::default()
        }
    }

    fn outcome(passed: bool) -> EvalOutcome {
        EvalOutcome {
            passed_exact: passed,
            served_rows: 16,
            bit_exact: passed,
            max_abs_err: if passed { 0.0 } else { 0.25 },
            compile_ms: 12.5,
            baseline_us: 100.0,
            candidate_us: 80.0,
            gain_pct: 20.0,
            base_max_threads: 128,
            base_tgem_bytes: 4096,
            cand_max_threads: 64,
            cand_tgem_bytes: 8192,
            vs_main: true,
            projection: None,
            ..EvalOutcome::default()
        }
    }

    /// Port-added: candidate selection through cache, stage1, Hall transfer,
    /// stage2 crossover/mutations, converging and idle foraging gates.
    #[test]
    fn candidate_selection_stages_cache_transfer_and_forage() {
        let mut st = State::new("Apple M5 Max", "toy", true, None);
        let key = shape_key();
        st.find_or_add_locked(key, 4, false).unwrap();
        st.find_or_add_locked(key, 4, false).unwrap();
        assert_eq!(1, st.shape_count);
        let mut last_forage = 0i64;
        let mut tried = [false; 2];
        // baseline mode refuses
        st.set_mode(state::Mode::Baseline);
        assert!(pick_next_candidate(&mut st, &[], &mut tried, true, true, 0, 0, &mut last_forage).is_none());
        st.set_mode(state::Mode::Myelin);
        // paused refuses
        st.paused.store(true, Ordering::Release);
        assert!(pick_next_candidate(&mut st, &[], &mut tried, true, true, 0, 0, &mut last_forage).is_none());
        st.paused.store(false, Ordering::Release);
        // idle gate suppresses fast step unless forced
        assert!(pick_next_candidate(&mut st, &[], &mut tried, true, false, 1000, 999, &mut last_forage).is_none());

        // cache entry match at stage 0 wins first
        let cache_genome = Genome {
            tn: 2,
            ..st.shapes[0].baseline_genome
        };
        let entries = [
            CacheEntry {
                key: shape_key(),
                genome: cache_genome,
                baseline_us: 100.0,
                evolved_us: 90.0,
                gain_pct: 10.0,
                bit_exact: true,
            },
            CacheEntry {
                key: ShapeKey {
                    n: 64,
                    ..shape_key()
                },
                genome: cache_genome,
                baseline_us: 0.0,
                evolved_us: 0.0,
                gain_pct: 0.0,
                bit_exact: true,
            },
        ];
        let job = pick_next_candidate(&mut st, &entries, &mut tried, true, true, 0, 0, &mut last_forage).unwrap();
        assert_eq!(JobOrigin::Cache, job.origin);
        assert_eq!(0, job.shape_idx);
        assert_eq!(cache_genome, job.genome);
        assert!(tried[0]);
        assert!(!tried[1]);
        assert_eq!(ShapeState::Compiling, st.shapes[0].state);
        assert_eq!(1, st.shapes[0].stage);
        assert!(st.shapes[0].visited.contains(cache_genome));

        // next stage1 candidate
        let job1 = pick_next_candidate(&mut st, &entries, &mut tried, true, true, 0, 0, &mut last_forage).unwrap();
        assert_eq!(JobOrigin::Stage1, job1.origin);
        assert!(job1.genome.is_valid(&key, true));
        // force the shape into stage 2 with a Hall donor
        st.shapes[0].stage = 2;
        st.shapes[0].cand_cursor = 0;
        st.shapes[0].transfer_cursor = 0;
        st.shapes[0].promotions = 0;
        let donor = Genome {
            tn: 2,
            pf: 0,
            unroll: 4,
            max_tg: true,
            ..st.shapes[0].baseline_genome
        };
        st.hall.record(Regime::DecodeBatch, donor, 7.5, 2);
        // own-source hall entry (source_id == shape id 1) is skipped, donor accepted
        st.hall.record(
            Regime::DecodeBatch,
            Genome {
                tn: 1,
                ..st.shapes[0].baseline_genome
            },
            1.0,
            1,
        );
        let jt = pick_next_candidate(&mut st, &[], &mut tried, true, true, 0, 0, &mut last_forage).unwrap();
        assert_eq!(JobOrigin::Transfer, jt.origin);
        assert_eq!(2, jt.donor_id);
        assert_eq!(donor, jt.genome);

        // stage 2 with promotions > 0 breeds from runner-up elites then mutations
        st.shapes[0].stage = 2;
        st.shapes[0].promotions = 1;
        st.shapes[0].cand_cursor = 0;
        st.shapes[0].transfer_cursor = 0;
        st.shapes[0].active_genome = donor;
        st.shapes[0].record_elite(
            Genome {
                tn: 4,
                ..st.shapes[0].baseline_genome
            },
            50.0,
        );
        let jb = pick_next_candidate(&mut st, &[], &mut tried, true, true, 0, 0, &mut last_forage).unwrap();
        assert!(matches!(jb.origin, JobOrigin::Breed | JobOrigin::Stage2));
        // exhaust stage 2 -> stage 3; continuous disabled converges with activity
        st.set_continuous(false);
        st.shapes[0].stage = 2;
        st.shapes[0].cand_cursor = 5;
        st.shapes[0].transfer_cursor = 255;
        st.shapes[0].promotions = 0;
        let none = pick_next_candidate(&mut st, &[], &mut tried, true, true, 0, 0, &mut last_forage);
        assert!(none.is_none());
        assert_eq!(3, st.shapes[0].stage);
        assert_eq!(ShapeState::Optimal, st.shapes[0].state);
        assert!(String::from_utf8_lossy(&st.activity_buf[..usize::from(st.activity_len)])
            .contains("Converged"));

        // continuous foraging: stage 3 advances candidate / eventually exhausts
        st.set_continuous(true);
        st.shapes[0].stage = 3;
        st.shapes[0].state = ShapeState::Evolved;
        let mut last_forage = 0i64;
        let jf = pick_next_candidate(&mut st, &[], &mut tried, true, true, 5000, 0, &mut last_forage);
        assert!(jf.is_some());
        assert_eq!(5000, last_forage);
        // idle gates: recent infer blocks non-forced; cadence blocks last_forage
        st.shapes[0].stage = 3;
        assert!(pick_next_candidate(&mut st, &[], &mut tried, true, false, 1000, 999, &mut last_forage).is_none());
        assert!(pick_next_candidate(&mut st, &[], &mut tried, true, false, 1_000_000_000, 1, &mut last_forage).is_some());
        // exhaust all reachable genomes -> proven, live cleared
        let mut guard = 0;
        loop {
            st.shapes[0].stage = 3;
            match pick_next_candidate(&mut st, &[], &mut tried, true, true, 9_000_000_000, 0, &mut last_forage) {
                Some(_) => {
                    guard += 1;
                    assert!(guard < 2000);
                }
                None => break,
            }
        }
        assert_eq!(4, st.shapes[0].stage);
        assert_eq!(ShapeState::Proven, st.shapes[0].state);
        assert!(String::from_utf8_lossy(&st.activity_buf[..usize::from(st.activity_len)])
            .contains("Proven optimal"));

        // empty state returns None
        let mut empty = State::new("c", "m", false, None);
        assert!(pick_next_candidate(&mut empty, &[], &mut [], true, true, 0, 0, &mut last_forage).is_none());
    }

    /// Port-added: promoted/rejected outcomes, gain composition, lineage,
    /// hall/sibling ripple, receipts, cache and out-of-range guard.
    #[test]
    fn record_outcome_promotes_rejects_and_ripples() {
        let mut st = State::new("chip", "model", true, Some("/tmp/tf-sched-cache/c.v3".to_owned()));
        let key = shape_key();
        st.find_or_add_locked(key, 4, false).unwrap();
        let base = st.shapes[0].baseline_genome;
        let cand = Genome {
            tn: 2,
            max_tg: true,
            ..base
        };
        assert!(record_outcome(&mut st, 9, &key, cand, JobOrigin::Stage1, 0, None, &outcome(true), 4, 1, true, "l", "d").is_empty());
        // exactness failure rejects
        let mut failed = outcome(false);
        failed.gain_pct = -5.0;
        let msg = record_outcome(&mut st, 0, &key, cand, JobOrigin::Stage1, 0, None, &failed, 4, 0, false, "lbl", "DNAX");
        assert!(msg.contains("Rejected linear (DNAX): exactness gate failed (max err 0.2500)"));
        assert_eq!(1, st.total_exact_checks);
        assert_eq!(0, st.total_exact_passes);
        assert_eq!(1, st.total_rejected);
        assert_eq!(ShapeState::Discovered, st.shapes[0].state);
        // slower candidate with exactness passes gate but isn't promoted
        let mut slower = outcome(true);
        slower.candidate_us = 120.0;
        slower.baseline_us = 100.0;
        slower.gain_pct = -20.0;
        let msg2 = record_outcome(&mut st, 0, &key, cand, JobOrigin::Stage1, 0, None, &slower, 4, 0, false, "lbl", "DNAY");
        assert!(msg2.contains("Kept incumbent for linear: DNAY measured 120.0 vs 100.0 us"));
        assert_eq!(2, st.total_exact_checks);
        assert_eq!(1, st.total_exact_passes);
        assert_eq!(2, st.total_rejected);
        assert_eq!(2, st.shapes[0].elites.iter().filter(|e| e.valid).count());

        // promotion with generated source (audit tx, cache, lineage, hall, event)
        let mut good = outcome(true);
        good.baseline_us = 100.0;
        good.candidate_us = 80.0;
        good.gain_pct = 20.0;
        good.vs_main = true;
        st.shapes[0].stage = 2;
        st.shapes[0].promotions = 0;
        // sibling shape for ripple reset
        let sib_key = ShapeKey {
            n: 64,
            k: 64,
            ..key
        };
        st.find_or_add_locked(sib_key, 2, false).unwrap();
        st.shapes[1].stage = 3;
        st.shapes[1].state = ShapeState::Evolved;
        st.shapes[1].cand_cursor = 7;
        let msg3 = record_outcome(
            &mut st,
            0,
            &key,
            cand,
            JobOrigin::Transfer,
            3,
            Some("kernel void tf_lane_reg() {}".to_owned()),
            &good,
            4,
            2,
            true,
            "lbl",
            "CAND",
        );
        assert!(msg3.contains("Cross-layer transfer linear (Gen 2): CAND (100.0 -> 80.0 us, +20.0%, 0-ULP)"));
        assert_eq!(1, st.total_promoted);
        assert_eq!(1, st.total_transfers);
        assert_eq!(3, st.total_exact_checks);
        assert_eq!(2, st.total_exact_passes);
        let s = &st.shapes[0];
        assert_eq!(ShapeState::Evolved, s.state);
        assert_eq!(1, s.promotions);
        assert_eq!(2, s.generation);
        assert_eq!(20.0, s.gain_pct);
        assert_eq!(80.0, s.active_us);
        assert_eq!(100.0, s.baseline_us);
        assert_eq!(cand, s.active_genome);
        assert_eq!(16, s.checked_rows);
        assert_eq!(exact::block_bit(4), s.served_blocks);
        assert_eq!(2, s.journal_depth);
        assert!(s.witness_calls == 0);
        assert!(s.active_source.is_some());
        assert_eq!(super::super::receipts::sha256_hex(b"kernel void tf_lane_reg() {}"), s.code_sha256);
        assert_eq!(1, s.tx_id);
        assert_eq!(1, st.ledger.count);
        assert!(st.ledger.verify_chain());
        assert_eq!(1, s.lineage_len);
        assert_eq!(JobOrigin::Transfer, s.lineage[0].origin);
        assert_eq!(3, s.lineage[0].donor_id);
        assert_eq!(1, st.hall.slice(Regime::DecodeBatch).len());
        assert_eq!(2, st.shapes[1].stage);
        assert_eq!(999, st.shapes[1].cand_cursor);
        assert_eq!(0, st.shapes[1].transfer_cursor);
        let ev = st.events[(st.event_head + 127) % 128];
        assert_eq!(EventKind::Transfer, ev.kind);
        assert_eq!(3, ev.donor_id);
        assert!(String::from_utf8_lossy(ev.msg()).contains("Cross-layer transfer"));
        assert!(std::path::Path::new("/tmp/tf-sched-cache/c.v3").is_file());
        let _ = std::fs::remove_dir_all("/tmp/tf-sched-cache");

        // second promotion stage>=2 increments generation and composes gain
        let mut second = outcome(true);
        second.vs_main = false;
        second.gain_pct = 10.0;
        second.baseline_us = 100.0;
        second.candidate_us = 72.0;
        st.shapes[0].stage = 2;
        let msg4 = record_outcome(
            &mut st,
            0,
            &key,
            Genome {
                tn: 4,
                ..cand
            },
            JobOrigin::Breed,
            0,
            None,
            &second,
            4,
            0,
            true,
            "lbl",
            "CAND2",
        );
        assert!(msg4.contains("Evolutionary breed"));
        let s = &st.shapes[0];
        assert_eq!(2, s.promotions);
        assert_eq!(3, s.generation);
        assert_eq!(3, st.max_generation);
        assert_eq!(2, s.stage);
        assert_eq!(0, s.cand_cursor);
        let expected = 100.0 - (100.0 - 20.0) * (100.0 - 10.0) / 100.0;
        assert!((s.gain_pct - expected).abs() < 1e-9);
        assert!((s.active_us - s.baseline_us * (1.0 - expected / 100.0)).abs() < 1e-9);
        assert_eq!(2, st.total_promoted);
        assert_eq!(1, st.total_breeds);
        assert_eq!(2, st.ledger.count);
        assert_eq!(2, st.ledger.next_tx_id - 1);
        assert_eq!(2, s.tx_id);
    }
}
