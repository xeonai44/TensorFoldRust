//! What a Qwen3 checkpoint folder serves, read from its sentence-transformers
//! files, and the window a budget holds.
//!
//! Port of `zig/src/families/qwen3/head.zig` (185 lines, host logic).

use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Refused,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Refused")
    }
}

impl std::error::Error for Refused {}

/// A reranker's yes and no token ids (`engine_api.Rerank`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rerank {
    pub yes: u32,
    pub no: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    /// sentence-transformers last-token pooling, unit-normed when modules.json lists Normalize.
    Embedding { normalize: bool },
    /// A reranker: `1_LogitScore` names the yes and no tokens its last row's logits score.
    Rerank(Rerank),
}

const POOLING_MODES: [&str; 6] = [
    "pooling_mode_cls_token",
    "pooling_mode_mean_tokens",
    "pooling_mode_max_tokens",
    "pooling_mode_mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens",
    "pooling_mode_lasttoken",
];

fn refuse(problem: &mut String, text: String) -> Refused {
    *problem = text;
    Refused::Refused
}

fn read_json(dir: &std::path::Path, name: &str, problem: &mut String) -> Result<Option<Value>, Refused> {
    let path = dir.join(name);
    let bytes = match std::fs::read_to_string(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(refuse(problem, format!("{name}: cannot read it ({e})")));
        }
    };
    match serde_json::from_str(&bytes) {
        Ok(v) => Ok(Some(v)),
        Err(e) => Err(refuse(problem, format!("{name} is not valid JSON ({e})"))),
    }
}

fn labels_of(v: &Value, problem: &mut String) -> Result<Rerank, Refused> {
    let name = "1_LogitScore/config.json";
    let Some(o) = v.as_object() else {
        return Err(refuse(problem, format!("{name} is not a JSON object")));
    };
    let mut ids = [0u32; 2];
    for (key, id) in ["true_token_id", "false_token_id"].into_iter().zip(ids.iter_mut()) {
        let Some(x) = o.get(key) else {
            return Err(refuse(problem, format!("{name} has no {key}")));
        };
        let Some(n) = x.as_i64() else {
            return Err(refuse(problem, format!("{name}: {key} is not a token id")));
        };
        if !(0..=i64::from(u32::MAX)).contains(&n) {
            return Err(refuse(problem, format!("{name}: {key} is not a token id")));
        }
        *id = n as u32;
    }
    if ids[0] == ids[1] {
        return Err(refuse(
            problem,
            format!("{name} names token {} for both answers", ids[0]),
        ));
    }
    Ok(Rerank {
        yes: ids[0],
        no: ids[1],
    })
}

/// Pooling/Normalize metadata, or a refusal naming the missing field and backend.
///
/// Upstream: `head.zig  pub fn headOf`.
pub fn head_of(
    dir: &std::path::Path,
    backend: &str,
    problem: &mut String,
) -> Result<Head, Refused> {
    if let Some(v) = read_json(dir, "1_LogitScore/config.json", problem)? {
        return Ok(Head::Rerank(labels_of(&v, problem)?));
    }
    let Some(pooling) = read_json(dir, "1_Pooling/config.json", problem)? else {
        return Err(refuse(
            problem,
            format!(
                "qwen3 on {backend} serves sentence-transformers embedding checkpoints: {} has no 1_Pooling/config.json",
                dir.display()
            ),
        ));
    };
    let Some(po) = pooling.as_object() else {
        return Err(refuse(problem, "1_Pooling/config.json is not a JSON object".to_string()));
    };
    for mode in POOLING_MODES {
        let on = po.get(mode).and_then(Value::as_bool).unwrap_or(false);
        let want = mode == "pooling_mode_lasttoken";
        if on != want {
            return Err(refuse(
                problem,
                format!(
                    "1_Pooling/config.json: {mode} is {}; qwen3 on {backend} pools the last token only",
                    if on { "on" } else { "off" }
                ),
            ));
        }
    }
    let mut normalize = false;
    if let Some(mods) = read_json(dir, "modules.json", problem)? {
        let Some(items) = mods.as_array() else {
            return Err(refuse(problem, "modules.json is not a JSON list of modules".to_string()));
        };
        for m in items {
            let Some(kind) = m.as_object().and_then(|o| o.get("type")).and_then(Value::as_str) else {
                return Err(refuse(
                    problem,
                    "modules.json: a module without a string \"type\"".to_string(),
                ));
            };
            if kind == "sentence_transformers.models.Normalize" {
                normalize = true;
            }
        }
    }
    Ok(Head::Embedding { normalize })
}

/// Whether a reranker's yes or no token is past the vocabulary's rows: its head row would not exist.
///
/// Upstream: `cuda/native.zig:109  labelOutside` (also `native.zig`'s inline admission).
#[must_use]
pub fn label_outside(labels: Rerank, vocab: usize) -> bool {
    labels.yes as usize >= vocab || labels.no as usize >= vocab
}

/// The window the budget holds: `asked`, halved while its scratch passes `room`, down to `least`.
///
/// Upstream: `head.zig  pub fn fitWindow`.
pub fn fit_window<E>(
    asked: usize,
    room: usize,
    least: usize,
    mut bytes_for: impl FnMut(usize) -> Result<usize, E>,
) -> Result<Option<usize>, E> {
    let mut window = asked;
    loop {
        if bytes_for(window)? <= room {
            return Ok(Some(window));
        }
        if window <= least {
            return Ok(None);
        }
        window = (window / 2).max(least);
    }
}
