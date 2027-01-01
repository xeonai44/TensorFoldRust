//! Host layer-plan walks over the tiny, Mini and tiny-Mini configs and folded
//! safetensors headers.
//!
//! Upstream: `zig/src/families/inkling2/names_test.zig` walks `:223` (tiny's
//! global/local layers, block boundaries and query counts), `:254` (Mini's
//! 48-visit loop plan and banked previous passes) and `:300` (tiny-Mini's
//! 30-visit loop plan). The fixtures already exist under
//! `crates/inkling2/tests/fixtures/` and are byte-identical to
//! `zig/src/families/inkling2/fixtures/` (verified with `cmp`); no fixture was
//! copied or edited.
//!
//! The existing `plan.rs` walk covers the Mini loop's pass sequence and the
//! `names.rs` tiny walk checks only visit count/global count/precision
//! refusal; these three walks pin the layer kinds, attention queries, source
//! counts, per-visit layer/pass mapping and previous-pass banking end to end.

use crate::config::{self, Config, Why};
use crate::names;
use crate::plan::{self, Kind, Plan, Precision};

const TINY: &[u8] = include_bytes!("../tests/fixtures/tiny_config.json");
const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");
const TINY_MODEL: &str = include_str!("../tests/fixtures/tiny_model_header.txt");
const MINI_MODEL: &str = include_str!("../tests/fixtures/mini_model_header.txt");
const TINY_MINI_MODEL: &str = include_str!("../tests/fixtures/tiny_mini_model_header.txt");

fn load(json: &[u8]) -> Config {
    let mut why = Why::default();
    config::parse(json, &mut why).unwrap()
}

fn plan_of(c: &Config, header: &str, tag: &str, layers: usize) -> Plan {
    let entries = names::unfold(header, tag).unwrap();
    let mut prec = vec![Precision::Nvfp4; layers];
    names::precisions(&entries, layers as u32, &mut prec).unwrap();
    plan::build(&c.text, &prec).unwrap()
}

/// Mirrors `names_test.zig:223`: the plan has global layers 5 and 11, blocks
/// of six, three attention queries before each global layer, and source
/// counts derived from the block partial.
#[test]
fn tiny_plan_names_global_layers_blocks_queries_and_refuses_short_precisions() {
    let c = load(TINY);
    let entries = names::unfold(TINY_MODEL, "inkling2-tiny-model").unwrap();
    let mut prec = [Precision::Nvfp4; 12];
    names::precisions(&entries, 12, &mut prec).unwrap();
    let p = plan::build(&c.text, &prec).unwrap();

    assert_eq!(p.count(Kind::Global), 2);
    assert_eq!(p.count(Kind::Local), 10);
    for i in 0..12u32 {
        assert_eq!(i == 5 || i == 11, p.at(i).kind == Kind::Global);
    }
    assert!(p.at(0).boundary && p.at(6).boundary && !p.at(5).boundary);
    assert_eq!(p.at(0).attn_queries, 0);
    assert_eq!(p.at(5).attn_queries, 3);
    assert_eq!(p.at(6).attn_queries, 1);
    // Layer 0: no attention input, the MLP input sees its own input as a block
    // and the partial output.
    assert_eq!(p.at(0).mlp_sources, 2);
    assert_eq!(p.at(1).attn_sources, 2);
    assert_eq!(p.at(6).mlp_sources, 3);
    assert_eq!(p.at(11).attn_sources, 3);
    assert_eq!(p.final_sources, 3);
    assert_eq!(
        plan::build(&c.text, &prec[..11]).err(),
        Some(plan::PrecisionCount)
    );
    assert_eq!(p.n_visits, 12);
    for i in 0..p.n_visits {
        let v = p.visit(i);
        assert_eq!(v.layer, i);
        assert_eq!(v.cache_slot, i);
        assert!(!v.has_messages());
    }
}

/// Mirrors `names_test.zig:254`: Mini's visit plan repeats only the core,
/// gives all 48 visits private state and banks the previous pass.
#[test]
fn mini_plan_repeats_core_private_cache_slots_and_banks_previous_pass() {
    let c = load(MINI);
    let p = plan_of(&c, MINI_MODEL, "inkling2-mini-model", 24);

    assert_eq!(p.n_visits, 48);
    assert_eq!(p.visit_count(Kind::Global), 8);
    assert_eq!(p.visit_count(Kind::Local), 40);
    for i in 0..p.n_visits {
        let v = p.visit(i);
        let layer: u32 = if i < 6 {
            i
        } else if i < 42 {
            6 + (i - 6) % 12
        } else {
            i - 24
        };
        let pass: u32 = if (6..42).contains(&i) {
            1 + (i - 6) / 12
        } else {
            0
        };
        assert_eq!(layer, v.layer);
        assert_eq!(pass, v.pass);
        assert_eq!(v.cache_slot, i);
        assert_eq!(v.has_messages(), pass >= 2);
        let previous: Option<u32> = if pass == 2 {
            Some(6)
        } else if pass == 3 {
            Some(18)
        } else {
            None
        };
        assert_eq!(previous, v.previous_core_start);
    }
    assert_eq!(p.final_sources, 5);
}

/// Mirrors `names_test.zig:300`: tiny-Mini's visit plan repeats its six-layer
/// core three times over 30 visits and banks the previous pass.
#[test]
fn tiny_mini_plan_repeats_core_three_times_over_30_visits_and_banks_previous_pass() {
    let c = load(TINY_MINI);
    let p = plan_of(&c, TINY_MINI_MODEL, "inkling2-tiny-mini-model", 18);

    assert_eq!(p.n_visits, 30);
    assert_eq!(p.visit_count(Kind::Global), 5);
    assert_eq!(p.visit_count(Kind::Local), 25);
    for i in 0..p.n_visits {
        let v = p.visit(i);
        let layer: u32 = if i < 6 {
            i
        } else if i < 24 {
            6 + (i - 6) % 6
        } else {
            i - 12
        };
        let pass: u32 = if (6..24).contains(&i) {
            1 + (i - 6) / 6
        } else {
            0
        };
        assert_eq!(layer, v.layer);
        assert_eq!(pass, v.pass);
        assert_eq!(v.cache_slot, i);
        assert_eq!(v.has_messages(), pass >= 2);
        let previous: Option<u32> = if pass == 2 {
            Some(6)
        } else if pass == 3 {
            Some(12)
        } else {
            None
        };
        assert_eq!(previous, v.previous_core_start);
    }
    assert_eq!(p.final_sources, 4);
}
