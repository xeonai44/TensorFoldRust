//! A bank saved and reloaded is the bank that was taught: the same values,
//! the same routes, the same composed bytes.
//!
//! Port of `zig/src/living/memory/exact_test.zig` (94 lines).

use super::bank::Bank;
use super::bank_test::{taught_in, taught_with, Mock, TempDir, CAL_IDS, FACT_IDS, PREF_IDS, SUF_IDS};
use super::types::{Backend, RawState, TeachChunkInput};
use super::whitener::LayerWhitener;
use std::cell::RefCell;
use std::rc::Rc;

fn same_whitener(a: &LayerWhitener, b: &LayerWhitener) {
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    assert_eq!(bytes(&a.mean), bytes(&b.mean));
    assert_eq!(bytes(&a.basis), bytes(&b.basis));
    assert_eq!(bytes(&a.cal_tokens), bytes(&b.cal_tokens));
    assert_eq!(a.norm_floor.to_bits(), b.norm_floor.to_bits());
}

/// Every query's composed state from `b`, in order, with a miss as no bytes.
fn compose_all(
    b: &mut Bank,
    capture: &Rc<RefCell<Vec<u8>>>,
    queries: &[&[u32]],
) -> Vec<u8> {
    let mut out = Vec::new();
    capture.borrow_mut().clear();
    for q in queries {
        match b.route_and_compose(q).unwrap() {
            None => out.extend_from_slice(b"miss"),
            Some(snap) => {
                let composed = capture.borrow().clone();
                out.extend_from_slice(&composed);
                out.extend_from_slice(&snap.at.to_le_bytes());
                b.backend.drop_snap(snap);
                capture.borrow_mut().clear();
            }
        }
    }
    out
}

#[test]
fn bank_exact_a_saved_and_reloaded_bank_holds_bit_for_bit_the_values_routes_and_composed_states_of_the_taught_one() {
    let tmp = TempDir::new("exact");
    let cap_fresh = Rc::new(RefCell::new(Vec::new()));
    let mut fresh = taught_with(&tmp.path, false, Mock::with_capture(cap_fresh.clone()));
    let more = [40u32, 41, 42, 43];
    fresh
        .teach_chunk(TeachChunkInput {
            parent_id: 8,
            body_ids: &more,
            gate_ids: &more,
            is_small_fact: true,
            ..TeachChunkInput::default()
        })
        .unwrap();
    let rule = [50u32, 51, 52];
    fresh
        .teach_chunk(TeachChunkInput {
            parent_id: 9,
            body_ids: &rule,
            gate_ids: &[],
            is_standing: true,
            ..TeachChunkInput::default()
        })
        .unwrap();
    fresh.save_full().unwrap();
    let cap_back = Rc::new(RefCell::new(Vec::new()));
    let mut back = Bank::new(&tmp.path, Box::new(Mock::with_capture(cap_back.clone())));
    assert!(back.load_if_present().unwrap());

    same_whitener(fresh.w_lex.as_ref().unwrap(), back.w_lex.as_ref().unwrap());
    same_whitener(fresh.w_sem.as_ref().unwrap(), back.w_sem.as_ref().unwrap());
    assert_eq!(fresh.units.len(), back.units.len());
    for (a, b) in fresh.units.iter().zip(back.units.iter()) {
        assert_eq!(a.unit_id, b.unit_id);
        assert_eq!(a.gate.lex_protos, b.gate.lex_protos);
        assert_eq!(a.gate.sem_protos, b.gate.sem_protos);
        assert_eq!(a.gate.lex_weights, b.gate.lex_weights);
        assert_eq!(a.gate.sem_weights, b.gate.sem_weights);
        assert_eq!(a.gate.neg_sem_max.to_bits(), b.gate.neg_sem_max.to_bits());
    }
    let queries: [&[u32]; 5] = [&[30, 31, 32], &[40, 41], &[30, 41, 33], &[45, 46, 47], &FACT_IDS];
    let a = compose_all(&mut fresh, &cap_fresh, &queries);
    let b = compose_all(&mut back, &cap_back, &queries);
    assert!(!a.is_empty());
    assert_eq!(a, b);
}

#[test]
fn bank_exact_a_facts_recurrent_change_and_conv_state_are_stored_whole_so_composing_it_gives_exactly_the_bodys() {
    let tmp = TempDir::new("exact-fact");
    let b = taught_in(&tmp.path, true);
    let mut back = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(back.load_if_present().unwrap());
    // the fact's state as the model computes it on the shared prefix
    let mut mock = Mock::new();
    let mut body = RawState::new(mock.arch(), FACT_IDS.len() as u32);
    mock.compile_state(b.prefix_state.as_ref(), &FACT_IDS, &mut body)
        .unwrap();
    let pref = b.prefix_state.as_ref().unwrap();
    for bank in [&b, &back] {
        let out = bank.compose_raw_state(&[0]).unwrap(); // the fact alone: one parent, weight 1
        for r in 0..pref.rec_state.len() {
            for ((got, p), s) in out.rec_state[r]
                .iter()
                .zip(pref.rec_state[r].iter())
                .zip(body.rec_state[r].iter())
            {
                let want = (*s - *p).mul_add(1.0, *p);
                assert_eq!(want.to_bits(), got.to_bits());
            }
            assert_eq!(body.rec_conv[r], out.rec_conv[r]);
        }
    }
}

// Keep the upstream fixture constants referenced from this module even when only
// the second test reads FACT_IDS directly.
#[allow(dead_code)]
fn _fixtures() {
    let _ = (CAL_IDS, PREF_IDS, SUF_IDS);
}
