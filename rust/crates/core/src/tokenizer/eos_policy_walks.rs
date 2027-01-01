//! Mirrors `zig/src/core/tokenizer/eos_policy_test.zig` (5 walks): every
//! named EOS policy over one fixture set, the served `resolve` mapping, and
//! the planted controls for the single root/text_config/generation rule.
//!
//! The production policy code already lives in `tokenizer/eos.rs`; this
//! module only restores the missing upstream fixture/control walks without
//! touching `eos.rs`.

use super::eos;
use serde_json::{Value, json};

struct Case {
    config: &'static str,
    generation: &'static str,
    served: &'static str,
    qwen35: &'static str,
}

/// Upstream `eos_policy_test.zig:11` cases, verbatim.
const CASES: &[Case] = &[
    Case {
        config: r#"{"eos_token_id":1,"text_config":{"eos_token_id":2}}"#,
        generation: r#"{"eos_token_id":[3]}"#,
        served: "1,3",
        qwen35: "1,3",
    },
    Case {
        config: r#"{"text_config":{"eos_token_id":2}}"#,
        generation: "",
        served: "2",
        qwen35: "2",
    },
    Case {
        config: r#"{"eos_token_id":null,"text_config":{"eos_token_id":2}}"#,
        generation: "",
        served: "2",
        qwen35: "2",
    },
    Case {
        config: r#"{"eos_token_id":[],"text_config":{"eos_token_id":2}}"#,
        generation: "",
        served: "2",
        qwen35: "2",
    },
    Case {
        config: r#"{"eos_token_id":[1,1]}"#,
        generation: "",
        served: "1",
        qwen35: "1",
    },
    Case {
        config: r#"{"eos_token_id":[1,2,3,4,5,6,7,8]}"#,
        generation: r#"{"eos_token_id":8}"#,
        served: "1,2,3,4,5,6,7,8",
        qwen35: "1,2,3,4,5,6,7,8",
    },
    Case {
        config: r#"{"eos_token_id":[1,2,3,4,5,6,7,8]}"#,
        generation: r#"{"eos_token_id":9}"#,
        served: "1,2,3,4,5,6,7,8,9",
        qwen35: "TooManyEos",
    },
    Case {
        config: r#"{"eos_token_id":[[1,2]]}"#,
        generation: "",
        served: "BadEosValue",
        qwen35: "1,2",
    },
    Case {
        config: r#"{"eos_token_id":[1,null]}"#,
        generation: "",
        served: "1",
        qwen35: "1",
    },
    Case {
        config: r#"{"eos_token_id":"1"}"#,
        generation: "",
        served: "BadEosValue",
        qwen35: "BadEosValue",
    },
    Case {
        config: r#"{"eos_token_id":1.0}"#,
        generation: "",
        served: "BadEosValue",
        qwen35: "BadEosValue",
    },
    Case {
        config: r#"{"eos_token_id":-1}"#,
        generation: "",
        served: "BadEosValue",
        qwen35: "BadEosValue",
    },
    Case {
        config: r#"{"eos_token_id":4294967296}"#,
        generation: "",
        served: "BadEosValue",
        qwen35: "BadEosValue",
    },
    Case {
        config: r#"{"eos_token_id":[1,true]}"#,
        generation: "",
        served: "BadEosValue",
        qwen35: "BadEosValue",
    },
    Case {
        config: r#"{"eos_token_id":10}"#,
        generation: "",
        served: "BadEos",
        qwen35: "BadEos",
    },
    Case {
        config: "{}",
        generation: r#"{"eos_token_id":3}"#,
        served: "3",
        qwen35: "3",
    },
    Case {
        config: "{}",
        generation: r#"{"eos_token_id":[9,10]}"#,
        served: "BadEos",
        qwen35: "BadEos",
    },
    Case {
        config: "{}",
        generation: "",
        served: "-",
        qwen35: "MissingEos",
    },
    Case {
        config: "{}",
        generation: r#"{"eos_token_id":null}"#,
        served: "-",
        qwen35: "MissingEos",
    },
];

fn parse(text: &str) -> Value {
    if text.is_empty() {
        Value::Null
    } else {
        serde_json::from_str(text).expect("the fixture spells JSON")
    }
}

fn spell(ids: &[u32]) -> String {
    if ids.is_empty() {
        "-".to_string()
    } else {
        ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
    }
}

fn collect_vec(
    policy: eos::Policy,
    root: &Value,
    text: &Value,
    generation: &Value,
    vocab: usize,
) -> Result<Vec<u32>, eos::BufferError> {
    let mut buf = [0u32; 16];
    eos::collect(&mut buf, policy, root, text, generation, vocab).map(<[u32]>::to_vec)
}

fn tower(root: &Value) -> &Value {
    root.get("text_config").unwrap_or(root)
}

fn answer(policy: eos::Policy, root: &Value, generation: &Value) -> String {
    let text = root.get("text_config").unwrap_or(root);
    match collect_vec(policy, root, text, generation, 10) {
        Ok(ids) => spell(&ids),
        Err(e) => e.to_string(),
    }
}

/// Mirrors `eos_policy_test.zig:102`: each fixture's ids or refusal under
/// both policies, in upstream order.
#[test]
fn eos_policies_each_fixtures_ids_or_refusal_under_served_and_qwen35() {
    for case in CASES {
        let root = parse(case.config);
        let generation = parse(case.generation);
        assert_eq!(
            answer(eos::SERVED, &root, &generation),
            case.served,
            "config {} generation {}",
            case.config,
            case.generation
        );
        assert_eq!(
            answer(eos::QWEN35, &root, &generation),
            case.qwen35,
            "config {} generation {}",
            case.config,
            case.generation
        );
    }
}

/// Mirrors `eos_policy_test.zig:116`: `resolve` is the served policy and
/// every malformed value is named `BadEos`.
#[test]
fn eos_policies_resolve_is_served_policy_and_every_malformed_value_is_bad_eos() {
    for case in CASES {
        let root = parse(case.config);
        let generation = parse(case.generation);
        let want = if case.served == "BadEosValue" {
            "BadEos"
        } else {
            case.served
        };
        match eos::resolve(&root, &generation, 10) {
            Ok(ids) => assert_eq!(spell(&ids), want),
            Err(e) => assert_eq!(e.to_string(), want),
        }
    }
}

/// Mirrors `eos_policy_test.zig:129`.
#[test]
fn eos_policies_a_source_that_is_not_an_object_is_malformed_under_every_policy() {
    let root = json!({});
    for policy in [eos::SERVED, eos::QWEN35] {
        assert_eq!(
            collect_vec(policy, &root, &root, &json!(1), 10),
            Err(eos::BufferError::BadEosValue)
        );
    }
}

/// Mirrors `eos_policy_test.zig:136`: a root `null` or `[]` falls through
/// to `text_config`, while the planted root-only control names `MissingEos`.
#[test]
fn one_rule_root_null_or_empty_array_gives_towers_ids_and_root_only_control_refuses() {
    for raw in [
        r#"{"eos_token_id":null,"text_config":{"eos_token_id":2}}"#,
        r#"{"eos_token_id":[],"text_config":{"eos_token_id":2}}"#,
    ] {
        let root = parse(raw);
        assert_eq!(
            collect_vec(eos::QWEN35, &root, tower(&root), &Value::Null, 10),
            Ok(vec![2])
        );
        assert_eq!(eos::resolve(&root, &Value::Null, 10), Ok(vec![2]));
        assert_eq!(
            collect_vec(eos::QWEN35, &root, &Value::Null, &Value::Null, 10),
            Err(eos::BufferError::MissingEos)
        );
    }
}

/// Planted control `unionSources` (`eos_policy_test.zig:86`): each source
/// collected alone as the root, deduplicated in order, at most 8.
fn union_sources(
    root: &Value,
    text: &Value,
    generation: &Value,
    vocab: usize,
) -> Result<Vec<u32>, eos::BufferError> {
    let mut out: Vec<u32> = Vec::new();
    for source in [root, text, generation] {
        let mut part = [0u32; 8];
        for id in eos::collect(
            &mut part,
            eos::QWEN35,
            source,
            &Value::Null,
            &Value::Null,
            vocab,
        )? {
            if out.contains(id) {
                continue;
            }
            if out.len() == 8 {
                return Err(eos::BufferError::TooManyEos);
            }
            out.push(*id);
        }
    }
    Ok(out)
}

/// Mirrors `eos_policy_test.zig:153`: the root's ids win over
/// `text_config`'s, and the planted tower-only, union and no-generation
/// controls each give a different answer.
#[test]
fn one_rule_roots_ids_win_over_towers_and_every_planted_control_differs() {
    let root = parse(r#"{"eos_token_id":1,"text_config":{"eos_token_id":2}}"#);
    let generation = parse(r#"{"eos_token_id":[3]}"#);
    let ids = collect_vec(eos::QWEN35, &root, tower(&root), &generation, 10).expect("ids");
    assert_eq!(ids, vec![1, 3]);
    assert_eq!(eos::resolve(&root, &generation, 10), Ok(ids));
    // the tower in place of the root: 2 where the rule has 1
    assert_eq!(
        collect_vec(eos::QWEN35, &Value::Null, tower(&root), &generation, 10),
        Ok(vec![2, 3])
    );
    // the union: the tower's id joins where the rule stops at the root's
    assert_eq!(
        union_sources(&root, tower(&root), &generation, 10),
        Ok(vec![1, 2, 3])
    );
    // without generation_config.json the served id 3 is missing
    assert_eq!(
        collect_vec(eos::QWEN35, &root, tower(&root), &Value::Null, 10),
        Ok(vec![1])
    );
}
