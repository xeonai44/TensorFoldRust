//! What a Qwen3.5 text tower must declare for the kernels, as named rows;
//! each backend's column says which it reads.
//!
//! Port of `zig/src/core/qwen35_rules.zig` (195 lines).

use serde_json::{Map, Value};

/// One word per refusal, the same on every backend (qwen35_rules.zig:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedActivation,
    UnsupportedAttentionGate,
    UnsupportedStateType,
    BadTiedHead,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedActivation => "UnsupportedActivation",
            Error::UnsupportedAttentionGate => "UnsupportedAttentionGate",
            Error::UnsupportedStateType => "UnsupportedStateType",
            Error::BadTiedHead => "BadTiedHead",
        })
    }
}

impl std::error::Error for Error {}

/// The config entry points that read the rows: CUDA, Metal's 27B, Metal's 2B,
/// HIP (qwen35_rules.zig:8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cuda,
    Metal27,
    Metal2b,
    Hip,
}

impl Backend {
    pub const ALL: [Backend; 4] = [
        Backend::Cuda,
        Backend::Metal27,
        Backend::Metal2b,
        Backend::Hip,
    ];
}

/// How a backend reads a row: not at all, when present, or refusing a tower
/// without it (qwen35_rules.zig:11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    Skip,
    Optional,
    Required,
}

/// The value the kernels compute: a string, or a JSON boolean
/// (qwen35_rules.zig:14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want<'a> {
    Text(&'a str),
    Flag(bool),
}

impl Want<'_> {
    /// Whether `v` is the wanted value; `numeric` also takes the 0 or 1 some
    /// conversions write for a boolean (qwen35_rules.zig:19).
    pub fn holds(&self, v: &Value, numeric: bool) -> bool {
        match self {
            Want::Text(s) => v.as_str() == Some(s),
            Want::Flag(b) => {
                v.as_bool() == Some(*b) || (numeric && v.as_i64() == Some(i64::from(*b)))
            }
        }
    }
}

/// Each backend's reading of one row (qwen35_rules.zig:28).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Columns {
    pub cuda: Read,
    pub metal27: Read,
    pub metal2b: Read,
    pub hip: Read,
}

impl Columns {
    pub fn by(&self, b: Backend) -> Read {
        match b {
            Backend::Cuda => self.cuda,
            Backend::Metal27 => self.metal27,
            Backend::Metal2b => self.metal2b,
            Backend::Hip => self.hip,
        }
    }
}

/// A key, the value the kernels compute, the refusal when the tower declares
/// another, and who reads it (qwen35_rules.zig:42).
#[derive(Clone, Copy, Debug)]
pub struct Row<'a> {
    pub key: &'a str,
    pub want: Want<'a>,
    pub refusal: Error,
    pub read: Columns,
}

impl Row<'_> {
    pub fn by(&self, b: Backend) -> Read {
        self.read.by(b)
    }
}

/// The table: a backend's `skip` is a row it does not check today
/// (qwen35_rules.zig:54).
pub static ROWS: [Row<'static>; 6] = [
    Row {
        key: "hidden_act",
        want: Want::Text("silu"),
        refusal: Error::UnsupportedActivation,
        read: Columns {
            cuda: Read::Required,
            metal27: Read::Optional,
            metal2b: Read::Required,
            hip: Read::Optional,
        },
    },
    Row {
        // "swish": att * sigmoid(gate), as the kernels apply it
        key: "output_gate_type",
        want: Want::Text("swish"),
        refusal: Error::UnsupportedAttentionGate,
        read: Columns {
            cuda: Read::Skip,
            metal27: Read::Optional,
            metal2b: Read::Skip,
            hip: Read::Optional,
        },
    },
    Row {
        key: "attn_output_gate",
        want: Want::Flag(true),
        refusal: Error::UnsupportedAttentionGate,
        read: Columns {
            cuda: Read::Required,
            metal27: Read::Optional,
            metal2b: Read::Required,
            hip: Read::Optional,
        },
    },
    Row {
        key: "attention_bias",
        want: Want::Flag(false),
        refusal: Error::UnsupportedAttentionGate,
        read: Columns {
            cuda: Read::Required,
            metal27: Read::Skip,
            metal2b: Read::Required,
            hip: Read::Optional,
        },
    },
    Row {
        key: "linear_attn_state_dtype",
        want: Want::Text("float32"),
        refusal: Error::UnsupportedStateType,
        read: Columns {
            cuda: Read::Skip,
            metal27: Read::Optional,
            metal2b: Read::Skip,
            hip: Read::Optional,
        },
    },
    Row {
        key: "mamba_ssm_dtype",
        want: Want::Text("float32"),
        refusal: Error::UnsupportedStateType,
        read: Columns {
            cuda: Read::Skip,
            metal27: Read::Skip,
            metal2b: Read::Required,
            hip: Read::Optional,
        },
    },
];

/// Only HIP's reader takes 0 and 1 for a boolean row (qwen35_rules.zig:94).
pub fn numeric_flags(b: Backend) -> bool {
    b == Backend::Hip
}

/// Refuses `tower` by the first row `b` reads whose value is absent (when
/// required) or not the wanted one (qwen35_rules.zig:99).
///
/// # Errors
/// The row's own refusal word.
pub fn check(tower: &Map<String, Value>, b: Backend) -> Result<(), Error> {
    for r in &ROWS {
        let read = r.by(b);
        if read == Read::Skip {
            continue;
        }
        let Some(v) = tower.get(r.key) else {
            if read == Read::Required {
                return Err(r.refusal);
            }
            continue;
        };
        if !r.want.holds(v, numeric_flags(b)) {
            return Err(r.refusal);
        }
    }
    Ok(())
}

/// `tie_word_embeddings`: the Metal 2B requires it in `text_config`; the
/// others read it where present (qwen35_rules.zig:112).
pub const TIE_READ: Columns = Columns {
    cuda: Read::Optional,
    metal27: Read::Optional,
    metal2b: Read::Required,
    hip: Read::Optional,
};

/// The head is the embedding: the tower's key, else the root's, else untied;
/// a non-flag or a disagreement is refused (qwen35_rules.zig:115).
///
/// # Errors
/// [`Error::BadTiedHead`] for a non-flag, a disagreement, or a missing
/// required value.
pub fn tied(
    root: &Map<String, Value>,
    tower: &Map<String, Value>,
    b: Backend,
) -> Result<bool, Error> {
    let inner = tie(tower.get("tie_word_embeddings"), b)?;
    let outer = tie(root.get("tie_word_embeddings"), b)?;
    if inner.is_none() && TIE_READ.by(b) == Read::Required {
        return Err(Error::BadTiedHead);
    }
    if let (Some(i), Some(o)) = (inner, outer)
        && i != o
    {
        return Err(Error::BadTiedHead);
    }
    Ok(inner.or(outer).unwrap_or(false))
}

fn tie(v: Option<&Value>, b: Backend) -> Result<Option<bool>, Error> {
    let Some(x) = v else {
        return Ok(None);
    };
    for f in [false, true] {
        if (Want::Flag(f)).holds(x, numeric_flags(b)) {
            return Ok(Some(f));
        }
    }
    Err(Error::BadTiedHead)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Map<String, Value> {
        serde_json::from_str::<Value>(text)
            .expect("the walk passes JSON")
            .as_object()
            .expect("an object")
            .clone()
    }

    /// A tower holding every row's wanted value (qwen35_rules.zig:134).
    const FULL: &str = r#"{"hidden_act":"silu","output_gate_type":"swish","attn_output_gate":true,"attention_bias":false,
 "linear_attn_state_dtype":"float32","mamba_ssm_dtype":"float32"}"#;

    /// Upstream's first walk: every backend admits the wanted values, and
    /// refuses each row it reads by the row's word.
    #[test]
    fn every_backend_admits_the_wanted_values_and_refuses_each_read_row() {
        for b in Backend::ALL {
            check(&parsed(FULL), b).unwrap();
            for r in &ROWS {
                let mut tower = parsed(FULL);
                let other = match r.want {
                    Want::Text(_) => Value::String("other".into()),
                    Want::Flag(f) => Value::Bool(!f),
                };
                tower.insert(r.key.to_owned(), other);
                let got = check(&tower, b);
                if r.by(b) == Read::Skip {
                    got.unwrap();
                } else {
                    assert_eq!(got, Err(r.refusal), "{b:?} {r:?}");
                }
                tower.remove(r.key);
                let absent = check(&tower, b);
                if r.by(b) == Read::Required {
                    assert_eq!(absent, Err(r.refusal), "{b:?} {r:?}");
                } else {
                    absent.unwrap();
                }
            }
        }
    }

    /// Upstream's second walk: an empty tower passes where no row is
    /// required; 0 and 1 count as flags on HIP only.
    #[test]
    fn an_empty_tower_passes_where_no_row_is_required_and_numerics_are_hip() {
        check(&parsed("{}"), Backend::Hip).unwrap();
        check(&parsed("{}"), Backend::Metal27).unwrap();
        assert_eq!(
            check(&parsed("{}"), Backend::Cuda),
            Err(Error::UnsupportedActivation)
        );
        assert_eq!(
            check(&parsed("{}"), Backend::Metal2b),
            Err(Error::UnsupportedActivation)
        );
        let numeric = r#"{"attn_output_gate":1,"attention_bias":0}"#;
        check(&parsed(numeric), Backend::Hip).unwrap();
        assert_eq!(
            check(&parsed(numeric), Backend::Metal27),
            Err(Error::UnsupportedAttentionGate)
        );
        assert_eq!(
            check(&parsed(r#"{"attn_output_gate":null}"#), Backend::Hip),
            Err(Error::UnsupportedAttentionGate)
        );
    }

    /// Upstream's third walk: the tied head reads text_config, then the root,
    /// untied when absent; a disagreement is refused.
    #[test]
    fn the_tied_head_reads_the_tower_then_the_root() {
        let none = parsed("{}");
        let yes = parsed(r#"{"tie_word_embeddings":true}"#);
        let no = parsed(r#"{"tie_word_embeddings":false}"#);
        let one = parsed(r#"{"tie_word_embeddings":1}"#);
        for b in Backend::ALL {
            let needs = TIE_READ.by(b) == Read::Required;
            if needs {
                assert_eq!(tied(&none, &none, b), Err(Error::BadTiedHead));
            } else {
                assert!(!tied(&none, &none, b).unwrap());
            }
            if needs {
                assert_eq!(tied(&yes, &none, b), Err(Error::BadTiedHead));
            } else {
                assert!(tied(&none, &yes, b).unwrap());
            }
            assert!(tied(&none, &yes, b).unwrap());
            assert!(!tied(&none, &no, b).unwrap());
            assert!(tied(&yes, &yes, b).unwrap());
            assert_eq!(tied(&yes, &no, b), Err(Error::BadTiedHead));
            assert_eq!(tied(&no, &yes, b), Err(Error::BadTiedHead));
            if numeric_flags(b) {
                assert!(tied(&none, &one, b).unwrap());
            } else {
                assert_eq!(tied(&none, &one, b), Err(Error::BadTiedHead));
            }
            assert_eq!(
                tied(&none, &parsed(r#"{"tie_word_embeddings":null}"#), b),
                Err(Error::BadTiedHead)
            );
        }
    }
}
