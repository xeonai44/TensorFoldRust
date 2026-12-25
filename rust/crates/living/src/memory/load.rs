//! Living-memory bank loading: reads the base file, recompiles or reads the
//! prefix and replays the delta journal.
//!
//! Port of `zig/src/living/memory/load.zig` (242 lines).

use super::bank::Bank;
use super::journal::{self, DeltaOp};
use super::store::{self, LoadedFile};
use super::types::{ArchSpec, RawState, RecLayerData};
use super::unit_store;
use super::Error;
use serde_json::Value;

fn checked_product(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::BadLivingWeights)
}

fn advance_unit_id(next: &mut u32, uid: u32) -> Result<(), Error> {
    if uid < *next {
        return Ok(());
    }
    *next = uid.checked_add(1).ok_or(Error::BadLivingWeights)?;
    Ok(())
}

fn advance_epoch(next: &mut u64, epoch: u64) -> Result<(), Error> {
    if epoch < *next {
        return Ok(());
    }
    *next = epoch.checked_add(1).ok_or(Error::BadLivingWeights)?;
    Ok(())
}

fn decode_u16_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes(b.try_into().expect("2")))
        .collect()
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("4")))
        .collect()
}

fn load_prefix(bank: &mut Bank, lf: &LoadedFile, prefix_len: usize) -> Result<RawState, Error> {
    let arch = bank.backend.arch();
    if bank.prefix_ids.len() != prefix_len {
        return Err(Error::BadLivingWeights);
    }
    let plen_u32 = u32::try_from(prefix_len).map_err(|_| Error::BadLivingWeights)?;
    let mut pref = RawState::new(arch, plen_u32);
    if lf.get_tensor("p.kv.0.k").is_some() {
        let p_kv_elems = arch.kv_layer_elems(prefix_len);
        for l in 0..arch.num_attn {
            let tk = lf
                .get_tensor(&format!("p.kv.{l}.k"))
                .ok_or(Error::MissingTensor)?;
            if tk.bytes.len() != checked_product(p_kv_elems, 2)? {
                return Err(Error::BadTensorShape);
            }
            pref.kv_k[l] = decode_u16_le(&tk.bytes);
            let tv = lf
                .get_tensor(&format!("p.kv.{l}.v"))
                .ok_or(Error::MissingTensor)?;
            if tv.bytes.len() != checked_product(p_kv_elems, 2)? {
                return Err(Error::BadTensorShape);
            }
            pref.kv_v[l] = decode_u16_le(&tv.bytes);
        }
        let st_elems = arch.rec_state_elems();
        for r in 0..arch.num_rec {
            let ts = lf
                .get_tensor(&format!("p.rec.{r}.st"))
                .ok_or(Error::MissingTensor)?;
            if ts.bytes.len() != checked_product(st_elems, 4)? {
                return Err(Error::BadTensorShape);
            }
            pref.rec_state[r] = decode_f32_le(&ts.bytes);
            let tc = lf
                .get_tensor(&format!("p.rec.{r}.cv"))
                .ok_or(Error::MissingTensor)?;
            if tc.bytes.len() != checked_product(arch.conv_elems, 2)? {
                return Err(Error::BadTensorShape);
            }
            pref.rec_conv[r] = decode_u16_le(&tc.bytes);
        }
    } else {
        let ids = bank.prefix_ids.clone();
        bank.backend
            .compile_state(None, &ids, &mut pref)
            .map_err(Error::Backend)?;
    }
    Ok(pref)
}

fn forget_parent_no_rebuild(bank: &mut Bank, parent_id: u32) -> u32 {
    let mut removed = 0u32;
    let mut i = 0usize;
    while i < bank.units.len() {
        if bank.units[i].parent_id == parent_id {
            bank.units.remove(i);
            removed += 1;
        } else {
            if bank.units[i].gate.superseded_by == parent_id {
                bank.units[i].gate.superseded_by = 0;
            }
            i += 1;
        }
    }
    removed
}

/// Loads `living-weights.safetensors` (v8), replays `living-weights.delta`,
/// rebuilds prefix and indexes.
///
/// Upstream: `load.zig:62  pub fn loadIfPresent`.
pub fn load_if_present(bank: &mut Bank) -> Result<bool, Error> {
    let path = bank.file_path();
    if !store::probe_folded_memory_file(&path).map_err(Error::from)? {
        return Ok(false); // unreadable errs, not empty
    }
    let result = load_inner(bank, &path);
    if result.is_err() {
        bank.clear_memory();
    }
    result
}

fn load_inner(bank: &mut Bank, path: &str) -> Result<bool, Error> {
    let lf = store::read_file(path).map_err(Error::from)?;
    let fmt = lf.get_meta("format").ok_or(Error::BadLivingWeights)?;
    // v3, v4 and v6 banks stored Q4/Q8 KV and Q8 prototypes: not as computed, so refused by name
    if store::inexact_format(fmt) {
        return Err(Error::LivingWeightsInexact);
    }
    if fmt != store::FORMAT_TAG {
        return Err(Error::BadLivingWeights);
    }
    let arch = bank.backend.arch();
    // the whole geometry, not only three counts: a bank from another model or revision of its shape is refused
    let saved_arch = lf
        .get_meta("arch")
        .ok_or(Error::LivingWeightsArchMismatch)?;
    if saved_arch != arch.signature() {
        return Err(Error::LivingWeightsArchMismatch);
    }
    if lf.get_meta("data_crc32").is_none() {
        return Err(Error::LivingWeightsUnchecked); // every v7+ base carries its data's CRC
    }
    let hidden = unit_store::parse_usize_meta(&lf, "hidden").map_err(Error::from)?;
    let num_attn = unit_store::parse_usize_meta(&lf, "num_attn").map_err(Error::from)?;
    let num_rec = unit_store::parse_usize_meta(&lf, "num_rec").map_err(Error::from)?;
    if hidden != arch.hidden || num_attn != arch.num_attn || num_rec != arch.num_rec {
        return Err(Error::LivingWeightsArchMismatch);
    }

    bank.clear_memory();

    let prefix_len = unit_store::parse_usize_meta(&lf, "prefix_len").map_err(Error::from)?;
    let lex_k = unit_store::parse_usize_meta(&lf, "lex_k").map_err(Error::from)?;
    let lex_cal = unit_store::parse_usize_meta(&lf, "lex_cal").map_err(Error::from)?;
    let lex_floor = unit_store::parse_bits_meta(&lf, "lex_floor_bits").map_err(Error::from)?;
    let sem_k = unit_store::parse_usize_meta(&lf, "sem_k").map_err(Error::from)?;
    let sem_cal = unit_store::parse_usize_meta(&lf, "sem_cal").map_err(Error::from)?;
    let sem_floor = unit_store::parse_bits_meta(&lf, "sem_floor_bits").map_err(Error::from)?;
    // These are the maxima used by ensureCalibrated; larger values cannot come from this writer.
    if lex_k > 16 || lex_cal > 560 || sem_k > 32 || sem_cal > 480 {
        return Err(Error::BadLivingWeights);
    }
    let lex_basis = checked_product(lex_k, arch.hidden)?;
    let lex_calibration = checked_product(lex_cal, arch.hidden)?;
    let sem_basis = checked_product(sem_k, arch.hidden)?;
    let sem_calibration = checked_product(sem_cal, arch.hidden)?;
    for elems in [lex_basis, lex_calibration, sem_basis, sem_calibration] {
        let _ = checked_product(elems, std::mem::size_of::<f32>())?;
    }
    let next_uid_n = unit_store::parse_usize_meta(&lf, "next_uid").map_err(Error::from)?;
    bank.next_unit_id = u32::try_from(next_uid_n).map_err(|_| Error::BadLivingWeights)?;
    bank.journal_gen = match lf.get_meta("journal_gen") {
        Some(s) => s.parse::<u64>().map_err(|_| Error::BadLivingWeights)?,
        None => 0,
    };
    bank.next_epoch = match lf.get_meta("next_epoch") {
        Some(s) => s.parse::<u64>().map_err(|_| Error::BadLivingWeights)?,
        None => 1,
    };

    bank.prefix_ids = lf.copy_u32("frame.prefix_ids").map_err(Error::from)?;
    bank.suffix_ids = lf.copy_u32("frame.suffix_ids").map_err(Error::from)?;

    // each read whole before the bank owns it: from then on only clearMemory frees it
    bank.w_lex = Some(
        unit_store::load_whitener(&lf, "w.lex", lex_k, lex_cal, lex_floor, arch.hidden)
            .map_err(Error::from)?,
    );
    bank.w_sem = Some(
        unit_store::load_whitener(&lf, "w.sem", sem_k, sem_cal, sem_floor, arch.hidden)
            .map_err(Error::from)?,
    );

    // Recompile static prefix_state on load for v4/v6 (0 bytes on disk!); read from disk for legacy v3
    let prefix_state = load_prefix(bank, &lf, prefix_len)?;
    bank.prefix_state = Some(prefix_state);

    // Optional sleep-time consolidated spectral skill steering
    let skill_rk: u16 = match lf.get_meta("skill_rk") {
        Some(s) => s.parse::<u16>().unwrap_or(0),
        None => 0,
    };
    let skill_pols: u32 = match lf.get_meta("skill_pols") {
        Some(s) => s.parse::<u32>().unwrap_or(0),
        None => 0,
    };
    if skill_rk > 1 {
        return Err(Error::BadLivingWeights); // 1: the whole steering is stored
    }
    if skill_rk == 1 && arch.num_rec > 0 {
        let rec_rows = checked_product(arch.rec_heads, arch.rec_rows)?;
        let rec_elems = checked_product(rec_rows, arch.rec_cols)?;
        let _ = checked_product(rec_elems, std::mem::size_of::<f32>())?;
        let mut arr = Vec::with_capacity(arch.num_rec);
        for r in 0..arch.num_rec {
            let d = lf
                .copy_f32(&format!("sk.rc.{r}.d"), rec_elems)
                .map_err(Error::from)?;
            arr.push(RecLayerData {
                delta: d,
                conv: Vec::new(),
            });
        }
        bank.skill_rec = arr;
        bank.skill_policy_count = skill_pols;
    }

    let units_json = lf.get_meta("units").ok_or(Error::BadLivingWeights)?;
    let parsed: Value =
        serde_json::from_str(units_json).map_err(|_| Error::BadLivingWeights)?;
    let items = parsed.as_array().ok_or(Error::BadLivingWeights)?;
    let kv_per_token = checked_product(arch.num_attn, arch.kv_heads)?;
    let kv_elems = checked_product(kv_per_token, arch.head_dim)?;
    let min_unit_kv_bytes = checked_product(kv_elems, 4)?; // K and V, two bytes each, at least one token
    if min_unit_kv_bytes == 0 || items.len() > lf.raw.len() / min_unit_kv_bytes {
        return Err(Error::BadLivingWeights);
    }
    for (ui, item) in items.iter().enumerate() {
        let u = unit_store::load_unit_from_object(&lf, arch, item, ui).map_err(Error::from)?;
        advance_unit_id(&mut bank.next_unit_id, u.unit_id)?;
        advance_epoch(&mut bank.next_epoch, u.gate.epoch)?;
        bank.units.push(u);
    }

    bank.calibrated = true;
    bank.base_saved = true;
    bank.last_bytes = lf.raw.len() as u64;

    // Replay any uncompacted crash-safe delta journal frames (`living-weights.delta`)!
    let dpath = bank.delta_path();
    let frames = journal::read_delta_frames(&dpath, bank.journal_gen).map_err(Error::from)?;
    for fr in &frames {
        match fr.op {
            DeltaOp::AddUnit => {
                let dlf = store::parse_owned_bytes(fr.payload.clone()).map_err(Error::from)?;
                let uj = dlf.get_meta("unit").ok_or(Error::MissingMetadata)?;
                let up: Value =
                    serde_json::from_str(uj).map_err(|_| Error::BadLivingWeights)?;
                let u = unit_store::load_unit_from_object(&dlf, arch, &up, 0)
                    .map_err(Error::from)?;
                advance_unit_id(&mut bank.next_unit_id, u.unit_id)?;
                advance_epoch(&mut bank.next_epoch, u.gate.epoch)?;
                bank.units.push(u);
            }
            DeltaOp::ForgetParent => {
                if fr.payload.len() != 4 {
                    return Err(Error::BadDeltaFrame);
                }
                let pid = u32::from_le_bytes(fr.payload[0..4].try_into().expect("4"));
                let _ = forget_parent_no_rebuild(bank, pid);
            }
            DeltaOp::SupersedeParent => {
                if fr.payload.len() != 8 {
                    return Err(Error::BadDeltaFrame);
                }
                let old_pid = u32::from_le_bytes(fr.payload[0..4].try_into().expect("4"));
                let new_pid = u32::from_le_bytes(fr.payload[4..8].try_into().expect("4"));
                for u in &mut bank.units {
                    if u.parent_id == old_pid && u.gate.superseded_by == 0 {
                        u.gate.superseded_by = new_pid;
                    }
                }
            }
            DeltaOp::ReinforceParent => {
                if fr.payload.len() != 4 {
                    return Err(Error::BadDeltaFrame);
                }
                let pid = u32::from_le_bytes(fr.payload[0..4].try_into().expect("4"));
                let _ = bank.reinforce_parent(pid);
            }
            DeltaOp::Generation => {} // only a journal's first frame, which the read checks and does not return
        }
        bank.pending_deltas = bank
            .pending_deltas
            .checked_add(1)
            .ok_or(Error::BadDeltaFrame)?;
        let add = (fr.payload.len() as u64)
            .checked_add(24)
            .ok_or(Error::BadDeltaFrame)?;
        bank.last_bytes = bank
            .last_bytes
            .checked_add(add)
            .ok_or(Error::BadDeltaFrame)?;
    }
    bank.unflushed_from = bank.units.len();
    bank.rebuild_bridges();
    Ok(true)
}

// Keeps ArchSpec imported for documentation parity with upstream load.zig.
#[allow(dead_code)]
fn _arch_touch(_: ArchSpec) {}
