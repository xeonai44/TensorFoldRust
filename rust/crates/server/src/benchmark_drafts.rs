//! The local draft counts beside a receipt (rounds, drafted, accepted per
//! attempt); never uploaded to the board.
//!
//! Port of `zig/src/server/benchmark_drafts.zig` (159 lines).

use crate::benchmark_receipt;
use crate::benchmark_suite::{Drafts, Sample};
use serde_json::{Map, Value};
use std::io::Write as _;
use std::path::Path;

/// Upstream: `benchmark_drafts.zig:9  pub const schema`.
pub const SCHEMA: &str = "tensorfold-benchmark-drafts/1";

/// Upstream: `benchmark_drafts.zig:12  pub const Totals`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Totals {
    pub attempts: usize,
    pub reported: usize,
    pub sums: Option<Drafts>,
}

impl Default for Totals {
    fn default() -> Totals {
        Totals {
            attempts: 0,
            reported: 0,
            sums: Some(Drafts {
                rounds: 0,
                drafted: 0,
                accepted: 0,
            }),
        }
    }
}

/// The attempts' counts summed over those whose server reported them; ``sums`` is null once a sum passes 64 bits.
///
/// Upstream: `benchmark_drafts.zig:14  pub fn totals`.
pub fn totals(samples: &[Sample]) -> Totals {
    let mut t = Totals {
        attempts: samples.len(),
        ..Totals::default()
    };
    for s in samples {
        if let Some(d) = s.drafts {
            t.reported += 1;
            if let Some(sum) = t.sums {
                t.sums = add(sum, d);
            }
        }
    }
    t
}

/// Each counter of ``x`` plus ``y``; null when one passes 64 bits, so two large counts give no totals, not a panic.
///
/// Upstream: `benchmark_drafts.zig:24  fn add`.
fn add(x: Drafts, y: Drafts) -> Option<Drafts> {
    Some(Drafts {
        rounds: x.rounds.checked_add(y.rounds)?,
        drafted: x.drafted.checked_add(y.drafted)?,
        accepted: x.accepted.checked_add(y.accepted)?,
    })
}

/// ``run.json`` -> ``run.drafts.json``; any other name gets ``.drafts.json`` appended.
///
/// Upstream: `benchmark_drafts.zig:33  pub fn path`.
pub fn path(receipt_path: &str) -> String {
    let stem = receipt_path.strip_suffix(".json").unwrap_or(receipt_path);
    format!("{stem}.drafts.json")
}

/// The note when a drafter was passed and the server proposed no tokens with it.
///
/// Upstream: `benchmark_drafts.zig:48  pub const not_drafted`.
pub const NOT_DRAFTED: &str =
    "A drafter was passed, but the server drafted no tokens: this run does not show that the drafter ran.";

/// What a run's draft counts show; ``passed``: a drafter went to the server (null when attached and unknown).
///
/// Upstream: `benchmark_drafts.zig:39  pub fn verdict`.
pub fn verdict(t: &Totals, passed: Option<bool>, file: &str) -> String {
    if t.reported == 0 {
        return format!("Draft counts: the server reported none; saved: {file}");
    }
    let Some(sum) = t.sums else {
        return format!(
            "Draft counts: no totals, as a sum passes 64 bits ({} of {} attempts reported counts); saved: {file}",
            t.reported, t.attempts
        );
    };
    let line = format!(
        "Draft counts: {} of {} drafted tokens accepted over {} rounds ({} of {} attempts reported them); saved: {file}",
        sum.accepted, sum.drafted, sum.rounds, t.reported, t.attempts
    );
    if passed.unwrap_or(false) && sum.drafted == 0 {
        return format!("{line}\n{NOT_DRAFTED}");
    }
    line
}

/// The file: the run it belongs to, the drafter, the totals and one entry per receipt sample, in receipt order.
///
/// Upstream: `benchmark_drafts.zig:51  pub fn value`.
pub fn value(
    run_id: &str,
    receipt_name: &str,
    drafter_repo_id: Option<&str>,
    passed: Option<bool>,
    samples: &[Sample],
) -> Value {
    let mut top = Map::new();
    top.insert("schema".into(), Value::String(SCHEMA.into()));
    top.insert("run_id".into(), Value::String(run_id.into()));
    top.insert("receipt".into(), Value::String(receipt_name.into()));
    top.insert(
        "drafter_repo_id".into(),
        drafter_repo_id
            .map(|s| Value::String(s.into()))
            .unwrap_or(Value::Null),
    );
    top.insert(
        "drafter_passed".into(),
        passed.map(Value::Bool).unwrap_or(Value::Null),
    );
    let t = totals(samples);
    let mut sum = Map::new();
    sum.insert("attempts".into(), Value::from(t.attempts as u64));
    sum.insert("reported".into(), Value::from(t.reported as u64));
    for (k, field) in [
        ("rounds", 0usize),
        ("drafted", 1),
        ("accepted", 2),
    ] {
        let v = match t.sums {
            Some(d) => Value::from(match field {
                0 => d.rounds,
                1 => d.drafted,
                _ => d.accepted,
            }),
            None => Value::Null,
        };
        sum.insert(k.into(), v);
    }
    top.insert("totals".into(), Value::Object(sum));
    let rows: Vec<Value> = samples
        .iter()
        .map(|s| {
            let mut o = Map::new();
            o.insert("fixture_id".into(), Value::String(s.fixture_id.clone()));
            o.insert(
                "temperature".into(),
                serde_json::Number::from_f64(s.temperature)
                    .map(Value::Number)
                    .unwrap_or(Value::Null),
            );
            o.insert("repeat".into(), Value::from(s.repeat));
            o.insert("status".into(), Value::String(s.status.name().into()));
            o.insert(
                "completion_tokens".into(),
                s.completion_tokens.map(Value::from).unwrap_or(Value::Null),
            );
            for (k, field) in [("rounds", 0usize), ("drafted", 1), ("accepted", 2)] {
                let v = match s.drafts {
                    Some(d) => Value::from(match field {
                        0 => d.rounds,
                        1 => d.drafted,
                        _ => d.accepted,
                    }),
                    None => Value::Null,
                };
                o.insert(k.into(), v);
            }
            Value::Object(o)
        })
        .collect();
    top.insert("samples".into(), Value::Array(rows));
    Value::Object(top)
}

/// Writes ``v`` as canonical JSON plus a newline, privately and atomically, as the receipt is written.
///
/// Upstream: `benchmark_drafts.zig:81  pub fn save`.
pub fn save(v: &Value, file: &Path, problem: &mut String) -> bool {
    let mut bytes = benchmark_receipt::canonical(v);
    bytes.push(b'\n');
    let dir = file.parent().unwrap_or_else(|| Path::new("."));
    let temp = dir.join(format!(".benchmark-{}", benchmark_receipt::random_hex()));
    *problem = format!("Could not save the draft counts to {}", file.display());
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut f = match options.open(&temp) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let written = f.write_all(&bytes).is_ok();
    drop(f);
    if !written || std::fs::rename(&temp, file).is_err() {
        let _ = std::fs::remove_file(&temp);
        return false;
    }
    problem.clear();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::benchmark_suite::Status;

    /// Upstream: `benchmark_drafts.zig:100  test "the file's name sits beside the receipt"`.
    #[test]
    fn the_files_name_sits_beside_the_receipt() {
        assert_eq!(path("/r/run.json"), "/r/run.drafts.json");
        assert_eq!(path("/r/run.out"), "/r/run.out.drafts.json");
    }

    fn sample(fixture: &str, repeat: i32, status: Status, drafts: Option<Drafts>) -> Sample {
        let mut s = Sample::new(fixture, 0.0, repeat, 1);
        s.status = status;
        s.drafts = drafts;
        s
    }

    /// Upstream: `benchmark_drafts.zig:108  test "totals sum only the
    /// attempts that reported counts, and the verdict says when a passed
    /// drafter drafted nothing"`.
    #[test]
    fn totals_sum_only_the_attempts_that_reported_counts_and_the_verdict_says_when_a_passed_drafter_drafted_nothing() {
        let drafted = [
            sample("code", 0, Status::Ok, Some(Drafts { rounds: 14, drafted: 13, accepted: 10 })),
            sample("chat", 0, Status::Ok, Some(Drafts { rounds: 6, drafted: 5, accepted: 2 })),
            sample("chat", 1, Status::Error, None),
        ];
        let t = totals(&drafted);
        assert!(t.attempts == 3 && t.reported == 2);
        assert_eq!(
            t.sums,
            Some(Drafts {
                rounds: 20,
                drafted: 18,
                accepted: 12
            })
        );
        let shown = verdict(&t, Some(true), "f");
        assert!(shown.starts_with("Draft counts: 12 of 18 drafted tokens accepted over 20 rounds (2 of 3 attempts"));
        assert!(!shown.contains(NOT_DRAFTED));
        let plain = [sample("code", 0, Status::Ok, Some(Drafts { rounds: 32, drafted: 0, accepted: 0 }))];
        assert!(verdict(&totals(&plain), Some(true), "f").ends_with(NOT_DRAFTED));
        for p in [Some(false), None] {
            assert!(!verdict(&totals(&plain), p, "f").contains(NOT_DRAFTED));
        }
        let silent = [sample("code", 0, Status::Ok, None)];
        assert_eq!(verdict(&totals(&silent), Some(true), "f"), "Draft counts: the server reported none; saved: f");
        let v = value("00000000-0000-4000-8000-000000000001", "run.json", Some("z-lab/Qwen3.8-27B-DFlash2"), Some(true), &drafted);
        let text = crate::json::stringify(
            &v,
            &crate::json_write::Options {
                ascii: true,
                compact: true,
            },
        );
        assert!(text.contains("\"totals\":{\"attempts\":3,\"reported\":2,\"rounds\":20,\"drafted\":18,\"accepted\":12}"));
        assert!(text.contains("\"repeat\":1,\"status\":\"error\",\"completion_tokens\":null,\"rounds\":null,\"drafted\":null,\"accepted\":null"));
    }

    /// Upstream: `benchmark_drafts.zig:134  test "sums that would pass 64
    /// bits give no totals rather than a panic, and the attempts keep their own counts"`.
    #[test]
    fn sums_that_would_pass_64_bits_give_no_totals_rather_than_a_panic_and_the_attempts_keep_their_own_counts() {
        let max = u64::MAX;
        let at = |repeat: i32, d: Drafts| sample("code", repeat, Status::Ok, Some(d));
        let fits = [
            at(0, Drafts { rounds: 1, drafted: max - 1, accepted: 1 }),
            at(1, Drafts { rounds: 1, drafted: 1, accepted: 0 }),
        ];
        assert_eq!(
            totals(&fits).sums,
            Some(Drafts {
                rounds: 2,
                drafted: max,
                accepted: 1
            })
        );
        let big = Drafts {
            rounds: max - 1,
            drafted: max,
            accepted: max - 1,
        };
        for second in [
            big,
            Drafts { rounds: 2, drafted: 0, accepted: 0 },
            Drafts { rounds: 0, drafted: 1, accepted: 0 },
        ] {
            let over = [
                at(0, big),
                at(1, second),
                sample("chat", 0, Status::Error, None),
            ];
            let t = totals(&over);
            assert!(t.attempts == 3 && t.reported == 2 && t.sums.is_none());
            assert_eq!(
                verdict(&t, Some(true), "f"),
                "Draft counts: no totals, as a sum passes 64 bits (2 of 3 attempts reported counts); saved: f"
            );
            let text = crate::json::stringify(
                &value("00000000-0000-4000-8000-000000000001", "run.json", None, Some(true), &over),
                &crate::json_write::Options {
                    ascii: true,
                    compact: true,
                },
            );
            assert!(text.contains("\"totals\":{\"attempts\":3,\"reported\":2,\"rounds\":null,\"drafted\":null,\"accepted\":null}"));
            assert!(text.contains("\"rounds\":18446744073709551614,\"drafted\":18446744073709551615,\"accepted\":18446744073709551614"));
        }
    }
}
