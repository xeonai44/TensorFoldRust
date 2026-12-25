//! Living-memory bank routing and composition: conflict search, gate routing and prefix + unit state assembly.
//!
//! Port of `zig/src/living/memory/compose.zig`.

use super::bank::Bank;
use super::compress::add_scaled;
use super::gate;
use super::quant;
use super::types::{RawState, SnapHandle};
use super::Error;

/// Vector-only entity conflict search: returns up to `max_out` active small-fact parent IDs overlapping `gate_ids`.
///
/// Upstream: `compose.zig:12  pub fn findConflictParents`.
pub fn find_conflict_parents(
    bank: &mut Bank,
    gate_ids: &[u32],
    max_out: usize,
) -> Result<Vec<gate::ConflictMatch>, Error> {
    if !bank.has_units() || gate_ids.is_empty() {
        return Ok(Vec::new());
    }
    let arch = bank.backend.arch();
    let q_slice = if gate_ids.len() > 128 {
        &gate_ids[..128]
    } else {
        gate_ids
    };
    let n = q_slice.len();
    let mut hl = vec![0f32; n * arch.hidden];
    let mut hs = vec![0f32; n * arch.hidden];
    bank.backend
        .extract_hidden(q_slice, arch.layer_lex, arch.layer_sem, &mut hl, &mut hs)
        .map_err(Error::Backend)?;

    let w_lex = bank.w_lex.as_ref().ok_or(Error::BankNotCalibrated)?;
    let w_sem = bank.w_sem.as_ref().ok_or(Error::BankNotCalibrated)?;
    let tl = w_lex.transform(&hl, n);
    let ts = w_sem.transform(&hs, n);

    let views: Vec<gate::UnitView<'_>> = bank
        .units
        .iter()
        .enumerate()
        .map(|(idx, u)| gate::UnitView {
            index: idx,
            parent_id: u.parent_id,
            n_tokens: u.n_tokens,
            gate: &u.gate,
        })
        .collect();
    Ok(gate::find_conflict_parents(
        &views,
        &tl,
        &ts,
        w_lex.norm_floor,
        w_sem.norm_floor,
        max_out,
    ))
}

/// Runs the gate (ClusterIndex, token guard, coverage, 2-hop bridges, policies) on `query_ids`; None on miss.
///
/// Upstream: `compose.zig:37  pub fn routeAndCompose`.
pub fn route_and_compose(
    bank: &mut Bank,
    query_ids: &[u32],
) -> Result<Option<SnapHandle>, Error> {
    if !bank.has_units() || query_ids.is_empty() {
        return Ok(None);
    }
    let arch = bank.backend.arch();

    // Clamp very long queries to the last 256 tokens for fast O(1) gating
    let q_slice = if query_ids.len() > 256 {
        &query_ids[query_ids.len() - 256..]
    } else {
        query_ids
    };
    let n = q_slice.len();
    let mut hl = vec![0f32; n * arch.hidden];
    let mut hs = vec![0f32; n * arch.hidden];
    bank.backend
        .extract_hidden(q_slice, arch.layer_lex, arch.layer_sem, &mut hl, &mut hs)
        .map_err(Error::Backend)?;

    let (tl, ts, lex_floor, sem_floor) = {
        let w_lex = bank.w_lex.as_ref().ok_or(Error::BankNotCalibrated)?;
        let w_sem = bank.w_sem.as_ref().ok_or(Error::BankNotCalibrated)?;
        (
            w_lex.transform(&hl, n),
            w_sem.transform(&hs, n),
            w_lex.norm_floor,
            w_sem.norm_floor,
        )
    };

    let active = {
        let views: Vec<gate::UnitView<'_>> = bank
            .units
            .iter()
            .enumerate()
            .map(|(idx, u)| gate::UnitView {
                index: idx,
                parent_id: u.parent_id,
                n_tokens: u.n_tokens,
                gate: &u.gate,
            })
            .collect();
        let cidx = if bank.cluster_index.is_ready() {
            Some(&bank.cluster_index)
        } else {
            None
        };
        gate::route_units_indexed(
            &views,
            &bank.bridges,
            cidx,
            &tl,
            &ts,
            lex_floor,
            sem_floor,
            bank.route_cfg,
        )
    };
    if bank.trace {
        eprintln!("lw6 route: q_len={} active={:?}", n, active);
    }
    if active.is_empty() {
        return Ok(None);
    }

    let composed = compose_raw_state(bank, &active)?;
    bank.backend
        .build_snap(&composed, &bank.suffix_ids)
        .map(Some)
        .map_err(Error::Backend)
}

/// Assembles prefix + active-unit KV (K shifted to contiguous offsets) and SVD recurrent state (prefix if rank 0).
///
/// Upstream: `compose.zig:101  pub fn composeRawState`.
pub fn compose_raw_state(bank: &Bank, active_indices: &[usize]) -> Result<RawState, Error> {
    let arch = bank.backend.arch();
    let pref = bank
        .prefix_state
        .as_ref()
        .ok_or(Error::BankNotCalibrated)?;

    let mut total_len: usize = pref.len as usize;
    for &idx in active_indices {
        total_len += bank.units[idx].n_tokens as usize;
    }

    let mut out = RawState::new(arch, total_len as u32);

    // 1. Attention KV: the prefix at [0..p_len), then each active unit's own K and V, K shifted to `cur`
    for a in 0..arch.num_attn {
        for h in 0..arch.kv_heads {
            let p_len = pref.len as usize;
            let span = p_len * arch.head_dim;
            let src_k = &pref.kv_k[a][h * span..h * span + span];
            let src_v = &pref.kv_v[a][h * span..h * span + span];
            let dst_k = &mut out.kv_k[a][h * total_len * arch.head_dim..h * total_len * arch.head_dim + span];
            let dst_v = &mut out.kv_v[a][h * total_len * arch.head_dim..h * total_len * arch.head_dim + span];
            dst_k.copy_from_slice(src_k);
            dst_v.copy_from_slice(src_v);
        }

        let mut cur: usize = pref.len as usize;
        for &idx in active_indices {
            let u = &bank.units[idx];
            let u_len = u.n_tokens as usize;
            let rows = arch.kv_heads * u_len;
            let elems = rows * arch.head_dim;
            let mut tmp_k = u.kv[a].k.clone();
            let tmp_v = u.kv[a].v.clone();
            assert!(tmp_k.len() == elems && tmp_v.len() == elems);
            quant::rope_shift_kv_bf16(
                &mut tmp_k,
                arch.kv_heads,
                u_len,
                arch.head_dim,
                cur - pref.len as usize,
                arch.rotary_dim,
                arch.rope_theta,
            );

            for h in 0..arch.kv_heads {
                let span = u_len * arch.head_dim;
                let sk = &tmp_k[h * span..h * span + span];
                let sv = &tmp_v[h * span..h * span + span];
                let at = (h * total_len + cur) * arch.head_dim;
                out.kv_k[a][at..at + span].copy_from_slice(sk);
                out.kv_v[a][at..at + span].copy_from_slice(sv);
            }
            cur += u_len;
        }
    }

    // 2. Pure-attention transformers (`num_rec == 0`) finish immediately after KV assembly!
    if arch.num_rec == 0 {
        return Ok(out);
    }

    // 3. Parent-balanced SVD recurrent state blending (plus sleep-time consolidated `skill_rec` steering!)
    let mut has_standing_active = false;
    let mut any_rec = false;
    for &idx in active_indices {
        let u = &bank.units[idx];
        if u.gate.is_standing {
            has_standing_active = true;
        }
        if !u.rec.is_empty() {
            any_rec = true;
        }
    }
    let use_skill_rec = has_standing_active && bank.skill_rec.len() == arch.num_rec;
    if !any_rec && !use_skill_rec {
        for r in 0..arch.num_rec {
            out.rec_state[r].copy_from_slice(&pref.rec_state[r]);
            out.rec_conv[r].copy_from_slice(&pref.rec_conv[r]);
        }
        return Ok(out);
    }

    let mut unique_parents = [0u32; 16];
    let mut parent_counts = [0usize; 16];
    let mut n_parents: usize = 0;
    for &idx in active_indices {
        let u = &bank.units[idx];
        if use_skill_rec && u.gate.is_standing {
            continue; // represented jointly by `skill_rec`
        }
        let pid = u.parent_id;
        let found_p = unique_parents[..n_parents].iter().position(|&p| p == pid);
        if let Some(pi) = found_p {
            parent_counts[pi] += 1;
        } else if n_parents < unique_parents.len() {
            unique_parents[n_parents] = pid;
            parent_counts[n_parents] = 1;
            n_parents += 1;
        }
    }
    let total_groups: usize = 1.max(n_parents + usize::from(use_skill_rec));

    let mut weights = vec![0f32; active_indices.len()];
    for (idx, w) in active_indices.iter().zip(weights.iter_mut()) {
        let u = &bank.units[*idx];
        if use_skill_rec && u.gate.is_standing {
            *w = 0.0;
            continue;
        }
        let pid = u.parent_id;
        let mut pc: usize = 1;
        if let Some(pi) = unique_parents[..n_parents].iter().position(|&p| p == pid) {
            pc = parent_counts[pi];
        }
        *w = 1.0 / (1.max(total_groups * pc)) as f32;
    }
    let skill_w: f32 = if use_skill_rec {
        1.0 / total_groups as f32
    } else {
        0.0
    };

    for r in 0..arch.num_rec {
        out.rec_state[r].copy_from_slice(&pref.rec_state[r]);
        if use_skill_rec {
            add_scaled(&bank.skill_rec[r].delta, skill_w, &mut out.rec_state[r]);
        }
        for (idx, &w) in active_indices.iter().zip(weights.iter()) {
            if w == 0.0 {
                continue;
            }
            let u = &bank.units[*idx];
            if u.rec.len() <= r {
                continue;
            }
            add_scaled(&u.rec[r].delta, w, &mut out.rec_state[r]);
        }
        let use_unit_conv = active_indices.len() == 1
            && bank.units[active_indices[0]].rec.len() > r
            && bank.units[active_indices[0]].rec[r].conv.len() == arch.conv_elems;
        let conv_src = if use_unit_conv {
            &bank.units[active_indices[0]].rec[r].conv
        } else {
            &pref.rec_conv[r]
        };
        out.rec_conv[r].copy_from_slice(conv_src);
    }
    Ok(out)
}
