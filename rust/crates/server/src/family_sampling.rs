//! Served sampling: family defaults, generation_config.json, the flags; and
//! `--instruct-sampling`'s thinking-off set.
//!
//! Port of `zig/src/server/family_sampling.zig` (296 lines, 4 tests).

use serde_json::{json, Map, Value};

/// The serve flags' sampling values; each set one replaces what the layers
/// below gave.
///
/// Upstream: `family_sampling.zig:6  pub const Flags`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Flags {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
}

/// The request fields `--instruct-sampling` may name.
///
/// Upstream: `family_sampling.zig:14  pub const instruct_fields`.
pub const INSTRUCT_FIELDS: [&str; 6] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
];

const PAIRS_FORM: &str = "expected none, card, or comma-separated name=value pairs naming temperature, top_p, top_k, min_p, presence_penalty or frequency_penalty";

/// `--instruct-sampling` errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstructError {
    NoInstructSet,
    InvalidInstructSampling,
}

/// What the server does with `--instruct-sampling` at startup.
///
/// Upstream: `family_sampling.zig:119  pub const Startup`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Startup {
    /// The set thinking-off sampled chats start from; None: none is served.
    pub set: Option<Value>,
    /// A startup line about what is not served, else None.
    pub note: Option<String>,
    /// Why the server refuses to start, else None.
    pub problem: Option<String>,
}

/// DeepSeek-V4.x: temperature 1.0, top_p 1.0, no top_k.
///
/// Upstream: `family_sampling.zig:19  pub fn put`.
pub fn put(out: &mut Map<String, Value>, model_type: &str) {
    if model_type != "deepseek_v41" && model_type != "deepseek_v4" {
        return;
    }
    out.insert("temperature".into(), json!(1.0));
    out.insert("top_p".into(), json!(1.0));
}

/// Qwen 3.5, 3.6, 27B, SenseNova-Loop and Flash-Next: thinking set and
/// instruct set.
///
/// Upstream: `family_sampling.zig:27  pub fn hasInstruct`.
pub fn has_instruct(model_type: &str) -> bool {
    matches!(
        model_type,
        "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen4_exp"
            | "qwen4_exp_text"
            | "sensenova_loop"
    )
}

/// The Qwen cards' instruct set.
///
/// Upstream: `family_sampling.zig:35  pub fn putInstruct`.
pub fn put_instruct(out: &mut Map<String, Value>, model_type: &str, penalties: bool) -> bool {
    if !has_instruct(model_type) {
        return false;
    }
    out.insert("temperature".into(), json!(0.7));
    out.insert("top_p".into(), json!(0.8));
    out.insert("top_k".into(), json!(20));
    if penalties {
        out.insert("presence_penalty".into(), json!(1.5));
    }
    true
}

/// The three layers over each other (`do_sample` false is greedy); None when
/// none sets a value.
///
/// Upstream: `family_sampling.zig:48  pub fn resolve`.
pub fn resolve(model_type: &str, generation_config: Option<&str>, flags: Flags) -> Option<Value> {
    let mut out = Map::new();
    base(&mut out, model_type, generation_config);
    apply_flags(&mut out, flags);
    if out.is_empty() {
        None
    } else {
        Some(Value::Object(out))
    }
}

/// True when generation_config.json says `do_sample: false`.
///
/// Upstream: `family_sampling.zig:57  pub fn greedyConfig`.
pub fn greedy_config(generation_config: Option<&str>) -> bool {
    let Some(bytes) = generation_config else {
        return false;
    };
    let Ok(Value::Object(cfg)) = serde_json::from_str::<Value>(bytes) else {
        return false;
    };
    cfg.get("do_sample").and_then(Value::as_bool) == Some(false)
}

/// `--instruct-sampling`'s set: the layers, the card set (`card`, or under
/// pairs), then the flags; `none`: None.
///
/// Upstream: `family_sampling.zig:70  pub fn resolveInstruct`.
pub fn resolve_instruct(
    model_type: &str,
    generation_config: Option<&str>,
    flags: Flags,
    penalties: bool,
    text: &str,
) -> Result<Option<Value>, InstructError> {
    let word = text.trim_matches(' ');
    if word == "none" {
        return Ok(None);
    }
    let card = word == "card";
    if card && !has_instruct(model_type) {
        return Err(InstructError::NoInstructSet);
    }
    let mut out = Map::new();
    base(&mut out, model_type, generation_config);
    let _ = put_instruct(&mut out, model_type, penalties);
    if !card && read_pairs(&mut out, word).is_some() {
        return Err(InstructError::InvalidInstructSampling);
    }
    apply_flags(&mut out, flags);
    Ok(Some(Value::Object(out)))
}

/// `--instruct-sampling text` at startup: the set and a note, or the problem
/// that refuses the start.
///
/// Upstream: `family_sampling.zig:133  pub fn startup`.
pub fn startup(
    model_type: &str,
    generation_config: Option<&str>,
    flags: Flags,
    penalties: bool,
    text: &str,
) -> Startup {
    if greedy_config(generation_config) {
        return Startup {
            set: None,
            note: Some(
                "--instruct-sampling is not served: generation_config.json has do_sample false, so replies decode greedily"
                    .into(),
            ),
            problem: None,
        };
    }
    let set = match resolve_instruct(model_type, generation_config, flags, penalties, text) {
        Ok(Some(set)) => set,
        Ok(None) => return Startup::default(),
        Err(InstructError::NoInstructSet) => {
            return Startup {
                set: None,
                note: None,
                problem: Some(format!(
                    "--instruct-sampling card: model type {model_type} has no instruct set in its family defaults; give name=value pairs"
                )),
            };
        }
        Err(InstructError::InvalidInstructSampling) => {
            let why = pairs_problem(text).unwrap_or_else(|| PAIRS_FORM.to_string());
            return Startup {
                set: None,
                note: None,
                problem: Some(format!("argument --instruct-sampling: {why}: '{text}'")),
            };
        }
    };
    if penalties {
        return Startup {
            set: Some(set),
            note: None,
            problem: None,
        };
    }
    for k in ["presence_penalty", "frequency_penalty"] {
        if let Some(v) = set.get(k) {
            let x = v.as_f64().unwrap_or(0.0);
            if x != 0.0 {
                return Startup {
                    set: None,
                    note: None,
                    problem: Some(format!(
                        "--instruct-sampling names {k} {}, but this engine applies no penalties: name 0 or leave it out",
                        format_float(x)
                    )),
                };
            }
        }
    }
    let note = if has_instruct(model_type) && !text.contains("presence_penalty") {
        Some(
            "presence_penalty 1.5 from the model card's instruct set is not served: this engine applies no penalties"
                .into(),
        )
    } else {
        None
    };
    Startup {
        set: Some(set),
        note,
        problem: None,
    }
}

fn format_float(x: f64) -> String {
    if x.fract() == 0.0 {
        format!("{x:.1}")
    } else {
        crate::pyrepr::float_repr(x)
    }
}

/// `--instruct-sampling`'s text checked: None when it reads, else what is
/// wrong with it.
///
/// Upstream: `family_sampling.zig:165  pub fn pairsProblem`.
pub fn pairs_problem(text: &str) -> Option<String> {
    let word = text.trim_matches(' ');
    if word == "none" || word == "card" {
        return None;
    }
    let mut out = Map::new();
    read_pairs(&mut out, word)
}

/// Comma-separated `name=value` instruct pairs into `out`, each in a
/// request's range: None, or the problem.
///
/// Upstream: `family_sampling.zig:173  pub fn readPairs`.
pub fn read_pairs(out: &mut Map<String, Value>, text: &str) -> Option<String> {
    let mut any = false;
    for raw in text.split(',') {
        let pair = raw.trim_matches(' ');
        if pair.is_empty() {
            continue;
        }
        let Some(eq) = pair.find('=') else {
            return Some(PAIRS_FORM.into());
        };
        let name = pair[..eq].trim_matches(' ');
        let value = pair[eq + 1..].trim_matches(' ');
        if !INSTRUCT_FIELDS.contains(&name) {
            return Some(PAIRS_FORM.into());
        }
        if name == "top_k" {
            let Ok(k) = value.parse::<i64>() else {
                return Some("top_k must be an integer".into());
            };
            if k < 0 {
                return Some("top_k must be 0 (off) or more".into());
            }
            out.insert(name.to_string(), json!(k));
        } else {
            let Ok(x) = value.parse::<f64>() else {
                return Some(format!("{name} must be a finite number"));
            };
            if !x.is_finite() {
                return Some(format!("{name} must be a finite number"));
            }
            if name == "temperature" && x < 0.0 {
                return Some("temperature must be 0 (greedy) or more".into());
            }
            if name == "top_p" && !(x > 0.0 && x <= 1.0) {
                return Some("top_p must be above 0 and at most 1".into());
            }
            if name == "min_p" && !(0.0..=1.0).contains(&x) {
                return Some("min_p must be between 0 and 1".into());
            }
            if name.ends_with("_penalty") && !(-2.0..=2.0).contains(&x) {
                return Some(format!("{name} must be between -2 and 2"));
            }
            out.insert(name.to_string(), json!(x));
        }
        any = true;
    }
    if any {
        None
    } else {
        Some(PAIRS_FORM.into())
    }
}

/// Family defaults, then generation_config.json's sampling (`do_sample`
/// false: temperature 0).
fn base(out: &mut Map<String, Value>, model_type: &str, generation_config: Option<&str>) {
    put(out, model_type);
    let Some(bytes) = generation_config else {
        return;
    };
    let Ok(Value::Object(cfg)) = serde_json::from_str::<Value>(bytes) else {
        return;
    };
    for k in ["temperature", "top_k", "top_p", "min_p"] {
        if let Some(v) = cfg.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    if let Some(d) = cfg.get("do_sample").and_then(Value::as_bool) {
        if !d {
            out.insert("temperature".into(), json!(0.0));
        } else if !out.contains_key("temperature") {
            out.insert("temperature".into(), json!(1.0));
        }
    }
}

/// The serve flags over everything below them.
fn apply_flags(out: &mut Map<String, Value>, flags: Flags) {
    if let Some(t) = flags.temperature {
        out.insert("temperature".into(), json!(t));
    }
    if let Some(t) = flags.top_p {
        out.insert("top_p".into(), json!(t));
    }
    if let Some(k) = flags.top_k {
        out.insert("top_k".into(), json!(k));
    }
    if let Some(t) = flags.min_p {
        out.insert("min_p".into(), json!(t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFG: &str = "{\"do_sample\": true, \"temperature\": 1.0, \"top_k\": 20, \"top_p\": 0.95}";

    /// Upstream: `family_sampling.zig:216  test "DeepSeek-V4.x serves its cards' sampling defaults; other families keep none"`.
    #[test]
    fn deepseek_v4_x_serves_its_cards_sampling_defaults_other_families_keep_none() {
        for kind in ["deepseek_v41", "deepseek_v4"] {
            let out = resolve(kind, None, Flags::default()).unwrap();
            assert_eq!(out["temperature"], json!(1.0));
            assert_eq!(out["top_p"], json!(1.0));
            assert!(out.get("top_k").is_none());
        }
        assert!(resolve("glm5_next", None, Flags::default()).is_none());
    }

    /// Upstream: `family_sampling.zig:229  test "family sampling defaults sit under generation_config.json and the serve flags"`.
    #[test]
    fn family_sampling_defaults_sit_under_generation_config_and_the_serve_flags() {
        let cfg = resolve(
            "deepseek_v41",
            Some("{\"temperature\": 0.6, \"top_k\": 40}"),
            Flags::default(),
        )
        .unwrap();
        assert_eq!(cfg["temperature"], json!(0.6));
        assert_eq!(cfg["top_k"], json!(40));
        assert_eq!(cfg["top_p"], json!(1.0));
        let flag = resolve(
            "deepseek_v41",
            Some("{\"temperature\": 0.6}"),
            Flags {
                temperature: Some(0.3),
                top_p: Some(0.9),
                ..Flags::default()
            },
        )
        .unwrap();
        assert_eq!(flag["temperature"], json!(0.3));
        assert_eq!(flag["top_p"], json!(0.9));
        let greedy = resolve(
            "deepseek_v41",
            Some("{\"do_sample\": false}"),
            Flags::default(),
        )
        .unwrap();
        assert_eq!(greedy["temperature"], json!(0.0));
    }

    /// Upstream: `family_sampling.zig:247  test "--instruct-sampling card serves the Qwen cards' instruct set under the flags; pairs edit it; none serves none"`.
    #[test]
    fn instruct_sampling_card_pairs_and_none() {
        for kind in [
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_5_moe",
            "qwen3_5_moe_text",
            "qwen4_exp",
            "qwen4_exp_text",
            "sensenova_loop",
        ] {
            let thinking = resolve(kind, Some(CFG), Flags::default()).unwrap();
            assert_eq!(thinking["temperature"], json!(1.0));
            assert!(thinking.get("presence_penalty").is_none());
            let out = resolve_instruct(kind, Some(CFG), Flags::default(), true, "card")
                .unwrap()
                .unwrap();
            assert_eq!(out["temperature"], json!(0.7));
            assert_eq!(out["top_p"], json!(0.8));
            assert_eq!(out["top_k"], json!(20));
            assert_eq!(out["presence_penalty"], json!(1.5));
            assert!(out.get("frequency_penalty").is_none());
        }
        let plain = resolve_instruct("qwen3_5", Some(CFG), Flags::default(), false, " card ")
            .unwrap()
            .unwrap();
        assert_eq!(plain["temperature"], json!(0.7));
        assert!(plain.get("presence_penalty").is_none());
        let flagged = resolve_instruct(
            "qwen3_5",
            Some(CFG),
            Flags {
                temperature: Some(0.0),
                top_k: Some(40),
                ..Flags::default()
            },
            true,
            "card",
        )
        .unwrap()
        .unwrap();
        assert_eq!(flagged["temperature"], json!(0.0));
        assert_eq!(flagged["top_k"], json!(40));
        assert_eq!(flagged["presence_penalty"], json!(1.5));
        let pairs = resolve_instruct(
            "qwen3_5",
            Some(CFG),
            Flags::default(),
            true,
            "temperature=0.6, presence_penalty=0,top_k=10",
        )
        .unwrap()
        .unwrap();
        assert_eq!(pairs["temperature"], json!(0.6));
        assert_eq!(pairs["presence_penalty"], json!(0.0));
        assert_eq!(pairs["top_k"], json!(10));
        assert_eq!(pairs["top_p"], json!(0.8));
        let under = resolve_instruct(
            "qwen3_5",
            Some(CFG),
            Flags {
                temperature: Some(0.0),
                top_k: Some(40),
                ..Flags::default()
            },
            true,
            "temperature=0.6,top_k=10",
        )
        .unwrap()
        .unwrap();
        assert_eq!(under["temperature"], json!(0.0));
        assert_eq!(under["top_k"], json!(40));
        assert!(
            resolve_instruct("qwen3_5", Some(CFG), Flags::default(), true, "none")
                .unwrap()
                .is_none()
        );
        assert_eq!(
            resolve_instruct("deepseek_v41", None, Flags::default(), true, "card"),
            Err(InstructError::NoInstructSet)
        );
        assert_eq!(
            resolve_instruct("glm5_next", Some(CFG), Flags::default(), true, "card"),
            Err(InstructError::NoInstructSet)
        );
        let given = resolve_instruct(
            "glm5_next",
            Some(CFG),
            Flags::default(),
            true,
            "presence_penalty=1",
        )
        .unwrap()
        .unwrap();
        assert_eq!(given["temperature"], json!(1.0));
        assert_eq!(given["presence_penalty"], json!(1.0));
        assert!(greedy_config(Some("{\"do_sample\": false}")));
        assert!(!greedy_config(Some(CFG)));
        assert!(!greedy_config(None));
        for bad in [
            "",
            " ",
            "temperature",
            "temperature=x",
            "foo=1",
            "top_k=1.5",
            "temperature=inf",
            "=0.5",
            "cards",
        ] {
            assert_eq!(
                resolve_instruct("qwen3_5", Some(CFG), Flags::default(), true, bad),
                Err(InstructError::InvalidInstructSampling),
                "bad {bad:?}"
            );
            assert!(pairs_problem(bad).is_some(), "bad {bad:?}");
        }
        let ranges = [
            ("temperature=-1", "temperature must be 0 (greedy) or more"),
            ("top_p=0", "top_p must be above 0 and at most 1"),
            ("top_p=1.5", "top_p must be above 0 and at most 1"),
            ("top_k=-1", "top_k must be 0 (off) or more"),
            ("min_p=2", "min_p must be between 0 and 1"),
            ("presence_penalty=3", "presence_penalty must be between -2 and 2"),
            ("frequency_penalty=-2.5", "frequency_penalty must be between -2 and 2"),
            ("temperature=0.7,top_p=nan", "top_p must be a finite number"),
            ("foo=1", PAIRS_FORM),
        ];
        for (text, want) in ranges {
            assert_eq!(pairs_problem(text).as_deref(), Some(want), "for {text:?}");
            assert_eq!(
                resolve_instruct("qwen3_5", Some(CFG), Flags::default(), true, text),
                Err(InstructError::InvalidInstructSampling)
            );
        }
        for good in [
            "none",
            "card",
            "top_k=0",
            "temperature=0",
            "top_p=1",
            "temperature=0.7,top_p=0.8,top_k=20,min_p=0,presence_penalty=1.5,frequency_penalty=0",
            "presence_penalty=-2,frequency_penalty=2",
        ] {
            assert!(pairs_problem(good).is_none(), "good {good:?}");
        }
    }

    /// Upstream: `family_sampling.zig:303  test "--instruct-sampling at startup: the set and its notes, or the problem that refuses the start"`.
    #[test]
    fn instruct_sampling_at_startup() {
        let served = startup("qwen3_5", Some(CFG), Flags::default(), true, "card");
        assert_eq!(served.set.unwrap()["presence_penalty"], json!(1.5));
        assert!(served.note.is_none() && served.problem.is_none());
        let greedy = startup(
            "qwen3_5",
            Some("{\"do_sample\": false}"),
            Flags::default(),
            true,
            "card",
        );
        assert!(greedy.set.is_none() && greedy.problem.is_none());
        assert!(greedy.note.unwrap().contains("do_sample false"));
        let plain = startup("qwen3_5", Some(CFG), Flags::default(), false, "card");
        let set = plain.set.unwrap();
        assert_eq!(set["temperature"], json!(0.7));
        assert!(set.get("presence_penalty").is_none());
        assert!(plain.note.unwrap().contains("presence_penalty 1.5"));
        assert!(plain.problem.is_none());
        let zeroed = startup(
            "qwen3_5",
            Some(CFG),
            Flags::default(),
            false,
            "presence_penalty=0",
        );
        assert!(zeroed.set.is_some() && zeroed.note.is_none() && zeroed.problem.is_none());
        let refused = startup(
            "qwen3_5",
            Some(CFG),
            Flags::default(),
            false,
            "temperature=0.6,frequency_penalty=0.5",
        );
        assert!(refused.set.is_none());
        assert_eq!(
            refused.problem.unwrap(),
            "--instruct-sampling names frequency_penalty 0.5, but this engine applies no penalties: name 0 or leave it out"
        );
        let none = startup("glm5_next", Some(CFG), Flags::default(), true, "card");
        assert!(none.problem.unwrap().contains("glm5_next has no instruct set"));
        let off = startup("qwen3_5", Some(CFG), Flags::default(), true, "none");
        assert!(off.set.is_none() && off.note.is_none() && off.problem.is_none());
        let range = startup("qwen3_5", Some(CFG), Flags::default(), true, "min_p=2");
        assert_eq!(
            range.problem.unwrap(),
            "argument --instruct-sampling: min_p must be between 0 and 1: 'min_p=2'"
        );
    }
}
