//! The opt-in reply binding (`"execution_witness": true`): the witness at admission and at the end, and what ran.
//!
//! Port of `zig/src/server/witness_reply.zig` (219 lines). The server's witness
//! state is passed in as [`crate::witness::Snapshot`] values (admission and
//! end), so the binding functions need no server handle. The `witness_reply_test`
//! HTTP harness is not ported; port-added unit tests pin every digest.

use crate::witness::{reason_name, Composed, Result as WitnessResult, Snapshot};
use crate::errors::Refused;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tensorfold_engine::request::{CallGate, Structure};
use tensorfold_engine::Request;

/// Whether the body asks for a binding: a boolean, and true only on a server started with --execution-witness.
///
/// Upstream: `asked` (witness_reply.zig:14).
pub fn asked(witness_enabled: bool, body: &Value) -> Result<bool, Refused> {
    let Some(v) = body.get("execution_witness").filter(|v| !v.is_null()) else {
        return Ok(false);
    };
    let Value::Bool(on) = v else {
        return Err(Refused::request("execution_witness must be a boolean"));
    };
    if *on && !witness_enabled {
        return Err(Refused::request(
            "execution_witness needs a server started with --execution-witness",
        ));
    }
    Ok(*on)
}

/// What a reply binds before the engine takes it: the witness as admitted, the prompt ids and the resolved request.
///
/// Upstream: `Admitted` (witness_reply.zig:23).
#[derive(Clone, Debug)]
pub struct Admitted {
    pub snap: Snapshot,
    pub prompt: String,
    pub request: Value,
    pub request_sha: String,
}

/// Read just before submit, while the request holds the idle manager's active count, so no reload can come between.
///
/// Upstream: `admit` (witness_reply.zig:26). The caller reads the snapshot
/// from its witness state immediately before the submit.
pub fn admit(snap: Snapshot, request: &Request<'_>, stops: &[&str]) -> Admitted {
    let resolved = resolved_of(request, stops);
    let prompt = String::from_utf8_lossy(&crate::tokens::token_sha256(request.prompt)).into_owned();
    let request_sha = crate::witness::hex32(&request_digest(&resolved));
    Admitted {
        snap,
        prompt,
        request: resolved,
        request_sha,
    }
}

/// Every resolved value the engine reads to choose tokens, after defaults, clamps and the seed the server drew.
///
/// Upstream: `resolvedOf` (witness_reply.zig:33).
pub fn resolved_of(r: &Request<'_>, stops: &[&str]) -> Value {
    let mut o = Map::new();
    o.insert("max_tokens".into(), json!(r.max_tokens));
    o.insert(
        "sampling".into(),
        match r.sampling {
            Some(s) => {
                let mut so = Map::new();
                so.insert("seed".into(), json!(s.seed));
                so.insert("temperature".into(), json!(s.temperature));
                so.insert("top_k".into(), json!(s.top_k));
                so.insert("top_p".into(), json!(s.top_p));
                so.insert("min_p".into(), json!(s.min_p));
                Value::Object(so)
            }
            None => Value::Null,
        },
    );
    o.insert(
        "presence_penalty".into(),
        json!(f64::from(r.penalties.presence)),
    );
    o.insert(
        "frequency_penalty".into(),
        json!(f64::from(r.penalties.frequency)),
    );
    o.insert("eos".into(), ids_of(r.eos));
    o.insert("stop".into(), strings_of(stops));
    o.insert("drafts".into(), json!(r.drafts));
    o.insert("think_budget".into(), json!(r.think_budget));
    o.insert("think_close".into(), ids_of(r.think_close));
    o.insert(
        "think_end".into(),
        r.think_end.map_or(Value::Null, |e| json!(e)),
    );
    o.insert("answer_max".into(), json!(r.answer_max));
    o.insert("loop_guard".into(), json!(r.loop_guard));
    o.insert("loop_stop".into(), json!(r.loop_stop));
    o.insert(
        "call".into(),
        r.call.as_ref().map_or(Value::Null, call_of),
    );
    o.insert(
        "structure".into(),
        r.structure.as_ref().map_or(Value::Null, structure_of),
    );
    o.insert(
        "logprobs".into(),
        r.logprobs.map_or(Value::Null, |n| json!(n)),
    );
    o.insert(
        "prompt_logprobs".into(),
        r.prompt_logprobs.map_or(Value::Null, |n| json!(n)),
    );
    o.insert(
        "decide".into(),
        r.decide.map_or(Value::Null, |d| json!(d)),
    );
    o.insert("untaught".into(), json!(r.untaught));
    Value::Object(o)
}

fn call_of(c: &CallGate<'_>) -> Value {
    let mut o = Map::new();
    o.insert("opener".into(), json!(c.opener));
    o.insert("lead".into(), json!(c.lead));
    o.insert("tail".into(), json!(c.tail));
    o.insert("names".into(), strings_of(c.names));
    o.insert(
        "think_open".into(),
        c.think_open.map_or(Value::Null, |x| json!(x)),
    );
    o.insert(
        "think_end".into(),
        c.think_end.map_or(Value::Null, |x| json!(x)),
    );
    Value::Object(o)
}

fn structure_of(s: &Structure<'_>) -> Value {
    let mut o = Map::new();
    o.insert("kind".into(), json!(s.kind.name()));
    o.insert(
        "text_sha256".into(),
        json!(crate::witness::hex32(&sha256(s.text.as_bytes()))),
    );
    o.insert("after".into(), s.after.map_or(Value::Null, |x| json!(x)));
    o.insert("budget".into(), json!(s.budget));
    Value::Object(o)
}

fn ids_of(list: &[u32]) -> Value {
    Value::Array(list.iter().map(|id| json!(id)).collect())
}

fn strings_of(list: &[impl AsRef<str>]) -> Value {
    Value::Array(
        list.iter()
            .map(|s| Value::String(s.as_ref().to_string()))
            .collect(),
    )
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// `request_sha256`: the resolved request walked in order, each value tagged and length-prefixed.
///
/// Upstream: `requestDigest` (witness_reply.zig:121).
pub fn request_digest(v: &Value) -> [u8; 32] {
    let mut h = Sha256::new();
    crate::witness::field(&mut h, b"tensorfold resolved request v1");
    encode(&mut h, v);
    h.finalize().into()
}

/// null n, bool b and 0 or 1, int i and its decimal text, float f and its IEEE bits, string s, array a, object o.
fn encode(h: &mut Sha256, v: &Value) {
    match v {
        Value::Null => crate::witness::field(h, b"n"),
        Value::Bool(b) => tagged(h, b"b", if *b { b"1" } else { b"0" }),
        Value::String(s) => tagged(h, b"s", s.as_bytes()),
        Value::Array(items) => {
            tagged(h, b"a", &(items.len() as u64).to_le_bytes());
            for item in items {
                encode(h, item);
            }
        }
        Value::Object(o) => {
            tagged(h, b"o", &(o.len() as u64).to_le_bytes());
            for (k, item) in o {
                crate::witness::field(h, k.as_bytes());
                encode(h, item);
            }
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                tagged(h, b"i", i.to_string().as_bytes());
            } else if let Some(u) = n.as_u64() {
                tagged(h, b"i", u.to_string().as_bytes());
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                tagged(h, b"f", &f.to_bits().to_le_bytes());
            }
        }
    }
}

fn tagged(h: &mut Sha256, tag: &[u8], bytes: &[u8]) {
    crate::witness::field(h, tag);
    crate::witness::field(h, bytes);
}

/// `binding`: the witness, prompt, request and token digests (as their hex text) and the finish reason.
///
/// Upstream: `bindingDigest` (witness_reply.zig:165).
pub fn binding_digest(
    witness_hex: &str,
    prompt: &str,
    request: &str,
    reply_tokens: &str,
    finish_reason: &str,
) -> [u8; 32] {
    let mut h = Sha256::new();
    crate::witness::field(&mut h, b"tensorfold execution binding v1");
    for f in [witness_hex, prompt, request, reply_tokens, finish_reason] {
        crate::witness::field(&mut h, f.as_bytes());
    }
    h.finalize().into()
}

/// The reply's binding: known only when the witness was known at admission and is the same, same epoch, at the end.
///
/// Upstream: `value` (witness_reply.zig:172).
pub fn value(
    admitted: &Admitted,
    end: &Snapshot,
    reply_tokens: &[u32],
    finish_reason: &str,
) -> Value {
    let mut o = Map::new();
    o.insert("schema".into(), json!(1));
    if end.confidential {
        o.insert("confidential".into(), json!(true));
    }
    let mut known: Option<&Composed> = None;
    match (&admitted.snap.result, &end.result) {
        (WitnessResult::Unknown { reason, feature }, _) => {
            unknown_into(&mut o, reason_name(*reason), feature.map(|f| f));
        }
        (WitnessResult::Known(_), WitnessResult::Unknown { reason, feature }) => {
            unknown_into(&mut o, reason_name(*reason), feature.map(|f| f));
        }
        (WitnessResult::Known(_), WitnessResult::Known(last)) => {
            if admitted.snap.epoch != end.epoch {
                unknown_into(&mut o, "epoch_changed", None);
            } else if let WitnessResult::Known(first) = &admitted.snap.result {
                if first.witness != last.witness {
                    unknown_into(&mut o, "witness_changed", None);
                } else {
                    known = Some(last);
                }
            }
        }
    }
    let token_sha =
        String::from_utf8_lossy(&crate::tokens::token_sha256(reply_tokens)).into_owned();
    if let Some(k) = known {
        let w = crate::witness::hex32(&k.witness);
        let binding = crate::witness::hex32(&binding_digest(
            &w,
            &admitted.prompt,
            &admitted.request_sha,
            &token_sha,
            finish_reason,
        ));
        o.insert("state".into(), json!("known"));
        o.insert("binding".into(), json!(binding));
        o.insert("witness".into(), json!(w));
        o.insert("path".into(), json!(k.path));
    }
    o.insert(
        "instance".into(),
        json!(crate::witness::hex16(&end.instance)),
    );
    o.insert("epoch".into(), json!(end.epoch));
    if known.is_none() {
        o.insert("admitted_epoch".into(), json!(admitted.snap.epoch));
    }
    o.insert("prompt_sha256".into(), json!(admitted.prompt));
    o.insert("request_sha256".into(), json!(admitted.request_sha));
    o.insert("token_sha256".into(), json!(token_sha));
    o.insert("finish_reason".into(), json!(finish_reason));
    // under --confidential the resolved request (stop strings, tool text) is bound by request_sha256 alone
    if !admitted.snap.confidential {
        o.insert("request".into(), admitted.request.clone());
    }
    Value::Object(o)
}

fn unknown_into(o: &mut Map<String, Value>, reason: &str, feature: Option<&str>) {
    o.insert("state".into(), json!("unknown"));
    o.insert("reason".into(), json!(reason));
    if let Some(f) = feature {
        o.insert("feature".into(), json!(f));
    }
}

/// A reply that asked but took a path that binds nothing (compaction, Cortheon): the witness's reason, or unbound.
///
/// Upstream: `missing` (witness_reply.zig:209).
pub fn missing(snap: &Snapshot) -> Value {
    let mut o = Map::new();
    o.insert("schema".into(), json!(1));
    if snap.confidential {
        o.insert("confidential".into(), json!(true));
    }
    match &snap.result {
        WitnessResult::Unknown { reason, feature } => {
            unknown_into(&mut o, reason_name(*reason), *feature);
        }
        WitnessResult::Known(_) => {
            unknown_into(&mut o, "unbound", None);
        }
    }
    o.insert(
        "instance".into(),
        json!(crate::witness::hex16(&snap.instance)),
    );
    o.insert("epoch".into(), json!(snap.epoch));
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::witness::{compose, Result as WitnessResult};
    use tensorfold_core::engine_witness::{Known, Reason};
    use tensorfold_engine::{Sampling, StructureKind};

    fn snap(known: bool) -> Snapshot {
        let result = if known {
            WitnessResult::Known(compose(
                [9u8; 16],
                1,
                Known {
                    path: "metal/tp1",
                    digest: [5u8; 32],
                },
                [[1u8; 32], [2u8; 32], [3u8; 32], [4u8; 32]],
            ))
        } else {
            WitnessResult::Unknown {
                reason: Reason::UnsupportedPath,
                feature: None,
            }
        };
        Snapshot {
            instance: [9u8; 16],
            epoch: 1,
            confidential: false,
            result,
        }
    }

    /// Port-added: `asked`'s boolean rule and the flag's refusal.
    #[test]
    fn asked_refuses_a_non_boolean_and_true_without_the_flag() {
        assert_eq!(asked(false, &json!({})), Ok(false));
        assert_eq!(asked(false, &json!({"execution_witness": false})), Ok(false));
        assert_eq!(asked(true, &json!({"execution_witness": true})), Ok(true));
        assert_eq!(
            asked(false, &json!({"execution_witness": 1})),
            Err(Refused::request("execution_witness must be a boolean"))
        );
        assert_eq!(
            asked(false, &json!({"execution_witness": true})),
            Err(Refused::request(
                "execution_witness needs a server started with --execution-witness"
            ))
        );
    }

    /// Port-added: `resolved_of` carries every control the engine reads,
    /// and `request_digest` matches the documented walk over the reply JSON.
    /// Upstream: witness_reply_test.zig:49 `requestSha`.
    #[test]
    fn resolved_request_and_its_digest_match_the_documented_walk() {
        let call = CallGate {
            opener: 7,
            lead: "call:",
            tail: ")",
            names: &["lookup"],
            think_open: Some(1),
            think_end: None,
        };
        let structure = Structure {
            kind: StructureKind::Json,
            field: "response_format",
            text: "{\"type\":\"object\"}",
            after: Some(3),
            compiler: None,
            compiled: None,
            budget: true,
        };
        let req = Request {
            prompt: &[104, 105],
            max_tokens: 1,
            sampling: Some(Sampling {
                seed: 5,
                temperature: 0.7,
                top_p: 0.9,
                top_k: 3,
                min_p: 0.0,
            }),
            penalties: tensorfold_engine::Penalties {
                presence: 0.5,
                frequency: 0.25,
            },
            eos: &[2, 3],
            drafts: true,
            think_budget: 4,
            think_close: &[8, 9],
            think_end: Some(8),
            answer_max: 2,
            loop_guard: true,
            loop_stop: true,
            call: Some(call),
            structure: Some(structure),
            logprobs: Some(2),
            prompt_logprobs: Some(1),
            decide: Some(4),
            untaught: true,
            ..Request::default()
        };
        let v = resolved_of(&req, &["END", "x"]);
        assert_eq!(v["max_tokens"], 1);
        assert_eq!(v["sampling"]["seed"], 5);
        assert_eq!(v["sampling"]["temperature"], 0.7);
        assert_eq!(v["presence_penalty"], 0.5);
        assert_eq!(v["frequency_penalty"], 0.25);
        assert_eq!(v["eos"], json!([2, 3]));
        assert_eq!(v["stop"], json!(["END", "x"]));
        assert_eq!(v["call"]["lead"], "call:");
        assert_eq!(v["call"]["names"], json!(["lookup"]));
        assert_eq!(v["structure"]["kind"], "json");
        assert_eq!(v["think_end"], 8);
        assert_eq!(v["decide"], 4);
        assert_eq!(v["untaught"], true);

        // The test's own walk of the documented encoding, from the JSON as a client parses it.
        let mut h = Sha256::new();
        lengthed(&mut h, b"tensorfold resolved request v1");
        walk(&mut h, &v);
        assert_eq!(
            crate::witness::hex32(&request_digest(&v)),
            crate::witness::hex32(&h.finalize().into())
        );
        let admitted = admit(snap(true), &req, &["END", "x"]);
        assert_eq!(admitted.prompt.len(), 64);
        assert_eq!(admitted.request_sha.len(), 64);
    }

    fn walk(h: &mut Sha256, v: &Value) {
        match v {
            Value::Null => lengthed(h, b"n"),
            Value::Bool(b) => pair(h, b"b", if *b { b"1" } else { b"0" }),
            Value::String(s) => pair(h, b"s", s.as_bytes()),
            Value::Array(items) => {
                pair(h, b"a", &(items.len() as u64).to_le_bytes());
                for item in items {
                    walk(h, item);
                }
            }
            Value::Object(o) => {
                pair(h, b"o", &(o.len() as u64).to_le_bytes());
                for (k, item) in o {
                    lengthed(h, k.as_bytes());
                    walk(h, item);
                }
            }
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    pair(h, b"i", i.to_string().as_bytes());
                } else if let Some(u) = n.as_u64() {
                    pair(h, b"i", u.to_string().as_bytes());
                } else {
                    pair(h, b"f", &n.as_f64().unwrap().to_bits().to_le_bytes());
                }
            }
        }
    }
    fn pair(h: &mut Sha256, tag: &[u8], bytes: &[u8]) {
        lengthed(h, tag);
        lengthed(h, bytes);
    }
    fn lengthed(h: &mut Sha256, bytes: &[u8]) {
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }

    /// Port-added: a known binding names the witness, prompt, request and
    /// tokens, recomputes its binding, and reports epoch/witness changes and
    /// unsupported paths as unknown with the digests. Upstream:
    /// witness_reply_test.zig:158-300.
    #[test]
    fn known_bindings_recompute_and_changed_epoch_witness_or_unsupported_bind_unknown() {
        let req = Request {
            prompt: &[104, 105],
            max_tokens: 1,
            ..Request::default()
        };
        let admitted = admit(snap(true), &req, &[]);
        let reply_tokens = [b'x' as u32];
        let b = value(&admitted, &snap(true), &reply_tokens, "stop");
        assert_eq!(b["schema"], 1);
        assert_eq!(b["state"], "known");
        assert_eq!(b["finish_reason"], "stop");
        assert!(b.get("reason").is_none() && b.get("admitted_epoch").is_none());
        assert_eq!(
            b["token_sha256"],
            std::str::from_utf8(&crate::tokens::token_sha256(&reply_tokens)).unwrap()
        );
        assert_eq!(
            b["prompt_sha256"],
            std::str::from_utf8(&crate::tokens::token_sha256(&[104, 105])).unwrap()
        );
        // recompute the binding from the fields beside it
        let mut h = Sha256::new();
        lengthed(&mut h, b"tensorfold execution binding v1");
        for k in ["witness", "prompt_sha256", "request_sha256", "token_sha256", "finish_reason"] {
            lengthed(&mut h, b[k].as_str().unwrap().as_bytes());
        }
        assert_eq!(b["binding"], crate::witness::hex32(&h.finalize().into()));
        assert_eq!(b["request"]["max_tokens"], 1);
        assert!(b["request"]["sampling"].is_null());

        // epoch moved
        let mut moved = snap(true);
        moved.epoch = 2;
        let b = value(&admitted, &moved, &reply_tokens, "stop");
        assert_eq!(b["state"], "unknown");
        assert_eq!(b["reason"], "epoch_changed");
        assert_eq!(b["admitted_epoch"], 1);
        assert_eq!(b["epoch"], 2);
        assert!(b.get("binding").is_none());

        // witness changed at the same epoch
        let mut changed = snap(true);
        changed.result = WitnessResult::Known(compose(
            [9u8; 16],
            1,
            Known {
                path: "metal/tp1",
                digest: [6u8; 32],
            },
            [[1u8; 32], [2u8; 32], [3u8; 32], [4u8; 32]],
        ));
        let b = value(&admitted, &changed, &reply_tokens, "stop");
        assert_eq!(b["state"], "unknown");
        assert_eq!(b["reason"], "witness_changed");

        // unsupported path
        let admitted_unknown = admit(snap(false), &req, &[]);
        let b = value(&admitted_unknown, &snap(false), &reply_tokens, "stop");
        assert_eq!(b["state"], "unknown");
        assert_eq!(b["reason"], "unsupported_path");
        assert_eq!(b["admitted_epoch"], 1);

        // confidential omits the resolved request and flags itself
        let mut secret = snap(true);
        secret.confidential = true;
        let admitted_secret = admit(secret.clone(), &req, &[]);
        let b = value(&admitted_secret, &secret, &reply_tokens, "stop");
        assert_eq!(b["confidential"], true);
        assert!(b.get("request").is_none());
        assert!(b.get("binding").is_some());
    }

    /// Port-added: a reply that binds nothing reports the witness reason or
    /// unbound with instance and epoch. Upstream: witness_reply.zig:209.
    #[test]
    fn missing_reports_the_reason_or_unbound() {
        let m = missing(&snap(true));
        assert_eq!(m["schema"], 1);
        assert_eq!(m["state"], "unknown");
        assert_eq!(m["reason"], "unbound");
        assert_eq!(m["epoch"], 1);
        assert_eq!(m["instance"].as_str().unwrap().len(), 32);
        let m = missing(&snap(false));
        assert_eq!(m["reason"], "unsupported_path");
    }
}
