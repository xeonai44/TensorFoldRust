//! Living-memory bank calibration (whiteners, shared prefix) and teachChunk compilation of one chunk into a unit.
//!
//! Port of `zig/src/living/memory/teach.zig`.

use super::bank::Bank;
use super::compress::recurrent_deltas;
use super::gate;
use super::types::{KvLayerData, RawState, RecLayerData, TeachChunkInput, Unit};
use super::whitener;
use super::Error;

/// Calibrates and compiles the shared prefix once; if loaded calibrated, keeps units and rebuilds `cal_prompts`.
///
/// Upstream: `teach.zig:15  pub fn ensureCalibrated`.
pub fn ensure_calibrated(
    bank: &mut Bank,
    cal_ids: &[&[u32]],
    prefix_ids: &[u32],
    suffix_ids: &[u32],
) -> Result<(), Error> {
    let arch = bank.backend.arch();
    if bank.calibrated
        && bank.w_lex.is_some()
        && bank.w_sem.is_some()
        && bank.prefix_state.is_some()
    {
        if bank.cal_prompts.is_empty() && !cal_ids.is_empty() {
            populate_cal_prompts(bank, cal_ids)?;
        }
        return Ok(());
    }
    bank.clear_memory();

    // Extract dual-layer hidden states on all calibration texts
    let mut lex_all: Vec<f32> = Vec::new();
    let mut sem_all: Vec<f32> = Vec::new();
    let mut lengths: Vec<usize> = Vec::new();

    for ids in cal_ids {
        if ids.is_empty() {
            continue;
        }
        let n = ids.len();
        let mut hl = vec![0f32; n * arch.hidden];
        let mut hs = vec![0f32; n * arch.hidden];
        bank.backend
            .extract_hidden(ids, arch.layer_lex, arch.layer_sem, &mut hl, &mut hs)
            .map_err(Error::Backend)?;
        lex_all.extend_from_slice(&hl);
        sem_all.extend_from_slice(&hs);
        lengths.push(n);
    }
    let total_toks = lex_all.len() / arch.hidden;
    if total_toks == 0 {
        return Err(Error::EmptyCalibration);
    }

    let w_lex = whitener::LayerWhitener::fit(&lex_all, total_toks, arch.hidden, 16, 560);
    let w_sem = whitener::LayerWhitener::fit(&sem_all, total_toks, arch.hidden, 32, 480);

    let mut off: usize = 0;
    let mut cal_prompts: Vec<super::types::CalPrompt> = Vec::new();
    for &n in &lengths {
        let hl = &lex_all[off * arch.hidden..off * arch.hidden + n * arch.hidden];
        let hs = &sem_all[off * arch.hidden..off * arch.hidden + n * arch.hidden];
        let tl = w_lex.transform(hl, n);
        let ts = w_sem.transform(hs, n);
        cal_prompts.push(super::types::CalPrompt { lex: tl, sem: ts });
        off += n;
    }
    bank.w_lex = Some(w_lex);
    bank.w_sem = Some(w_sem);
    bank.cal_prompts = cal_prompts;

    // Compile shared prefix state (KV + recurrent state)
    bank.prefix_ids = prefix_ids.to_vec();
    bank.suffix_ids = suffix_ids.to_vec();
    let mut pref = RawState::new(arch, prefix_ids.len() as u32);
    bank.backend
        .compile_state(None, prefix_ids, &mut pref)
        .map_err(Error::Backend)?;
    bank.prefix_state = Some(pref);
    bank.calibrated = true;
    Ok(())
}

fn populate_cal_prompts(bank: &mut Bank, cal_ids: &[&[u32]]) -> Result<(), Error> {
    let arch = bank.backend.arch();
    let mut prompts = Vec::new();
    for ids in cal_ids {
        if ids.is_empty() {
            continue;
        }
        let n = ids.len();
        let mut hl = vec![0f32; n * arch.hidden];
        let mut hs = vec![0f32; n * arch.hidden];
        bank.backend
            .extract_hidden(ids, arch.layer_lex, arch.layer_sem, &mut hl, &mut hs)
            .map_err(Error::Backend)?;
        let tl = bank.w_lex.as_ref().ok_or(Error::BankNotCalibrated)?.transform(&hl, n);
        let ts = bank.w_sem.as_ref().ok_or(Error::BankNotCalibrated)?.transform(&hs, n);
        prompts.push(super::types::CalPrompt { lex: tl, sem: ts });
    }
    bank.cal_prompts.extend(prompts);
    Ok(())
}

fn hidden_transform(
    bank: &mut Bank,
    ids: &[u32],
) -> Result<(whitener::Transformed, whitener::Transformed, f32, f32), Error> {
    let arch = bank.backend.arch();
    let n = ids.len();
    let mut hl = vec![0f32; n * arch.hidden];
    let mut hs = vec![0f32; n * arch.hidden];
    bank.backend
        .extract_hidden(ids, arch.layer_lex, arch.layer_sem, &mut hl, &mut hs)
        .map_err(Error::Backend)?;
    let w_lex = bank.w_lex.as_ref().ok_or(Error::BankNotCalibrated)?;
    let w_sem = bank.w_sem.as_ref().ok_or(Error::BankNotCalibrated)?;
    Ok((
        w_lex.transform(&hl, n),
        w_sem.transform(&hs, n),
        w_lex.norm_floor,
        w_sem.norm_floor,
    ))
}

/// Compiles one chunk (fact, doc section, digest or policy) into KV, recurrent deltas, gate prototypes and bridges.
///
/// Upstream: `teach.zig:93  pub fn teachChunk`.
pub fn teach_chunk(bank: &mut Bank, inp: TeachChunkInput<'_>) -> Result<u32, Error> {
    if !bank.calibrated
        || bank.prefix_state.is_none()
        || bank.w_lex.is_none()
        || bank.w_sem.is_none()
    {
        return Err(Error::BankNotCalibrated);
    }
    if inp.body_ids.is_empty() {
        return Err(Error::EmptyChunk);
    }
    if !inp.is_standing && !inp.is_digest && inp.gate_ids.is_empty() {
        return Err(Error::EmptyChunk);
    }
    if bank.next_unit_id == u32::MAX {
        return Err(Error::UnitIdExhausted);
    }
    if bank.next_epoch == u64::MAX {
        return Err(Error::EpochExhausted);
    }
    let arch = bank.backend.arch();
    let b_len: usize = inp.body_ids.len();

    // 1. Compile KV + recurrent state by running body_ids on top of shared prefix
    let mut body_raw = RawState::new(arch, b_len as u32);
    {
        let pref = bank.prefix_state.as_ref().ok_or(Error::BankNotCalibrated)?;
        bank.backend
            .compile_state(Some(pref), inp.body_ids, &mut body_raw)
            .map_err(Error::Backend)?;
    }

    // 2. K and V kept exactly as computed (BF16, K at rows prefix_len + t): compose shifts K, never rounds twice
    let mut kv: Vec<KvLayerData> = Vec::with_capacity(arch.num_attn);
    for a in 0..arch.num_attn {
        kv.push(KvLayerData {
            k: body_raw.kv_k[a].clone(),
            v: body_raw.kv_v[a].clone(),
        });
    }

    // 3. Each recurrent layer's change, whole in F32 as computed, with its conv state (none for pure attention)
    let rec: Vec<RecLayerData> = if arch.num_rec == 0 {
        Vec::new()
    } else {
        let pref = bank.prefix_state.as_ref().ok_or(Error::BankNotCalibrated)?;
        recurrent_deltas(arch, pref, &body_raw)
    };

    // 4. Build dual-layer gate prototypes (standing & digest units skip Hop-1 gating -> 0 prototype bytes!)
    let mut ug: gate::UnitGate;
    if inp.is_standing || inp.is_digest {
        ug = gate::UnitGate {
            dim: arch.hidden,
            lex_protos: Vec::new(),
            lex_weights: Vec::new(),
            n_lex: 0,
            n_body_lex: 0,
            sem_protos: Vec::new(),
            sem_weights: Vec::new(),
            n_sem: 0,
            neg_lex_max: 0.0,
            neg_sem_max: 0.0,
            is_small_fact: false,
            is_standing: inp.is_standing,
            is_digest: inp.is_digest,
            ..gate::UnitGate::default()
        };
    } else {
        let mut lex_vecs: Vec<f32> = Vec::new();
        let mut lex_wts: Vec<f32> = Vec::new();
        let mut sem_vecs: Vec<f32> = Vec::new();
        let mut sem_wts: Vec<f32> = Vec::new();

        let n_body_lex: usize;
        {
            let n = inp.gate_ids.len();
            let (tl, ts, lex_floor, sem_floor) = hidden_transform(bank, inp.gate_ids)?;

            let max_lex = 180usize.min((n / 2).max(24));
            let max_sem = 96usize.min((n / 3).max(16));
            let lp = whitener::select_prototypes(&tl, arch.hidden, lex_floor, max_lex, 0.35, 0.93);
            let sp = whitener::select_prototypes(&ts, arch.hidden, sem_floor, max_sem, 0.30, 0.87);

            lex_vecs.extend_from_slice(&lp.vecs);
            lex_wts.extend_from_slice(&lp.weights);
            sem_vecs.extend_from_slice(&sp.vecs);
            sem_wts.extend_from_slice(&sp.weights);
            n_body_lex = lp.count;

            // Small-fact pooled semantic centroid, used to match paraphrases without cue words.
            if inp.is_small_fact && sp.count >= 2 {
                let mut mean_s = vec![0f32; arch.hidden];
                let mut wsum: f32 = 0.0;
                for pi in 0..sp.count {
                    let w = sp.weights[pi].max(0.15);
                    let v = &sp.vecs[pi * arch.hidden..pi * arch.hidden + arch.hidden];
                    for (dst, x) in mean_s.iter_mut().zip(v.iter()) {
                        *dst += w * *x;
                    }
                    wsum += w;
                }
                let mut sq: f32 = 0.0;
                for &x in &mean_s {
                    sq += x * x;
                }
                if sq > 1e-12 {
                    let inv = 1.0 / sq.sqrt();
                    for x in mean_s.iter_mut() {
                        *x *= inv;
                    }
                    sem_vecs.extend_from_slice(&mean_s);
                    sem_wts.push((wsum / sp.count as f32 + 0.08).min(0.95));
                }
            }
        }

        if !inp.title_ids.is_empty() {
            let (tl, _ts, lex_floor, _sem_floor) = hidden_transform(bank, inp.title_ids)?;
            let lp = whitener::select_prototypes(&tl, arch.hidden, lex_floor, 12, 0.40, 0.92);
            lex_vecs.extend_from_slice(&lp.vecs);
            for &w in &lp.weights {
                lex_wts.push(w * 0.72);
            }
        }

        if !inp.cue_ids.is_empty() {
            let (tl, ts, lex_floor, sem_floor) = hidden_transform(bank, inp.cue_ids)?;
            let lp = whitener::select_prototypes(&tl, arch.hidden, lex_floor, 18, 0.35, 0.92);
            let sp = whitener::select_prototypes(&ts, arch.hidden, sem_floor, 20, 0.25, 0.87);
            lex_vecs.extend_from_slice(&lp.vecs);
            for &w in &lp.weights {
                lex_wts.push(w * 0.90);
            }
            sem_vecs.extend_from_slice(&sp.vecs);
            for &w in &sp.weights {
                sem_wts.push(w * 0.94);
            }
        }

        let n_lex = lex_wts.len();
        let n_sem = sem_wts.len();
        ug = gate::UnitGate {
            dim: arch.hidden,
            lex_protos: lex_vecs,
            lex_weights: lex_wts,
            n_lex,
            n_body_lex,
            sem_protos: sem_vecs,
            sem_weights: sem_wts,
            n_sem,
            neg_lex_max: 0.0,
            neg_sem_max: 0.0,
            is_small_fact: inp.is_small_fact,
            is_standing: false,
            is_digest: inp.is_digest,
            ..gate::UnitGate::default()
        };

        // Calibrate negative semantic ceiling against the background calibration prompts
        let lex_floor = bank.w_lex.as_ref().ok_or(Error::BankNotCalibrated)?.norm_floor;
        let sem_floor = bank.w_sem.as_ref().ok_or(Error::BankNotCalibrated)?.norm_floor;
        let mut neg_sem_max: f32 = 0.0;
        for cp in &bank.cal_prompts {
            let sc = gate::score_unit_dual(&ug, &cp.lex, &cp.sem, lex_floor, sem_floor);
            if sc.sem_score > neg_sem_max {
                neg_sem_max = sc.sem_score;
            }
        }
        ug.neg_sem_max = neg_sem_max;
    }

    let uid = bank.next_unit_id;
    bank.next_unit_id = uid.checked_add(1).ok_or(Error::UnitIdExhausted)?;
    ug.epoch = bank.next_epoch;
    bank.next_epoch = ug.epoch.checked_add(1).ok_or(Error::EpochExhausted)?;
    ug.superseded_by = 0;
    ug.reinforcements = 1;
    ug.compute_summaries();
    if ug.is_standing && !inp.staged {
        bank.free_skill_rec();
    }
    if bank.trace {
        eprintln!(
            "lw6 teach: uid={} pid={} ep={} tok={} kv=q16 rk={} n_lex={}(body={}) n_sem={} small={} standing={} digest={} neg_sem={:.3}",
            uid, inp.parent_id, ug.epoch, b_len, rec.len(), ug.n_lex, ug.n_body_lex, ug.n_sem,
            ug.is_small_fact, ug.is_standing, ug.is_digest, ug.neg_sem_max
        );
    }
    let unit = Unit {
        unit_id: uid,
        parent_id: inp.parent_id,
        n_tokens: b_len as u32,
        gate: ug,
        kv,
        rec,
    };
    if inp.staged {
        // unseen until its lesson is published: no index change either
        bank.staged.push(unit);
        return Ok(uid);
    }
    bank.units.push(unit);
    bank.rebuild_bridges();
    bank.version += 1;
    Ok(uid)
}
