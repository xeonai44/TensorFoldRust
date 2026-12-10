//! Qwen3.5's attention-layer pattern from a text config: one rule for
//! `layer_types` and `full_attention_interval`.
//!
//! Port of `zig/src/core/qwen35_layers.zig` (113 lines).

use serde_json::{Map, Value};

/// Each refusal names the key at fault; a contradiction names both
/// (qwen35_layers.zig:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLayerTypes,
    UnsupportedLayerTypes,
    BadFullAttentionInterval,
    LayerTypesContradictFullAttentionInterval,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadLayerTypes => "BadLayerTypes",
            Error::UnsupportedLayerTypes => "UnsupportedLayerTypes",
            Error::BadFullAttentionInterval => "BadFullAttentionInterval",
            Error::LayerTypesContradictFullAttentionInterval => {
                "LayerTypesContradictFullAttentionInterval"
            }
        })
    }
}

impl std::error::Error for Error {}

/// transformers' `full_attention_interval` when config.json names none
/// (qwen35_layers.zig:8).
pub const DEFAULT_INTERVAL: usize = 4;

/// `full_attention_interval`: absent; unset (null, 0 or false); or every
/// `n`-th layer is full attention (qwen35_layers.zig:11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Interval {
    Absent,
    Unset,
    Every(usize),
}

/// A positive whole number (4 or 4.0) is an interval; null, 0 and false leave
/// it unset; anything else is refused (qwen35_layers.zig:40).
fn interval_of(v: Option<&Value>) -> Result<Interval, Error> {
    let Some(v) = v else {
        return Ok(Interval::Absent);
    };
    match v {
        Value::Null => Ok(Interval::Unset),
        Value::Bool(true) => Err(Error::BadFullAttentionInterval),
        Value::Bool(false) => Ok(Interval::Unset),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i == 0 {
                    Ok(Interval::Unset)
                } else if i > 0 {
                    usize::try_from(i)
                        .map(Interval::Every)
                        .map_err(|_| Error::BadFullAttentionInterval)
                } else {
                    Err(Error::BadFullAttentionInterval)
                }
            } else {
                let f = n.as_f64().ok_or(Error::BadFullAttentionInterval)?;
                if f == 0.0 {
                    Ok(Interval::Unset)
                } else if (1.0..=((1u64 << 32) as f64)).contains(&f) && f == f.floor() {
                    Ok(Interval::Every(f as usize))
                } else {
                    Err(Error::BadFullAttentionInterval)
                }
            }
        }
        _ => Err(Error::BadFullAttentionInterval),
    }
}

/// Whether layer `i` is full attention when every `n`-th layer is
/// (qwen35_layers.zig:35).
pub fn every(n: usize, i: usize) -> bool {
    (i + 1) % n == 0
}

/// Into `full` (true: full attention): `layer_types`, checked against a given
/// interval; else every interval-th layer (qwen35_layers.zig:14).
///
/// # Errors
/// The named key's refusal; a contradiction names both.
pub fn read(full: &mut [bool], tower: &Map<String, Value>) -> Result<(), Error> {
    let interval = interval_of(tower.get("full_attention_interval"))?;
    let list = tower.get("layer_types").unwrap_or(&Value::Null);
    if list.is_null() {
        let n = match interval {
            Interval::Absent => DEFAULT_INTERVAL,
            Interval::Unset => return Err(Error::BadFullAttentionInterval),
            Interval::Every(n) => n,
        };
        for (i, f) in full.iter_mut().enumerate() {
            *f = every(n, i);
        }
        return Ok(());
    }
    let Value::Array(items) = list else {
        return Err(Error::BadLayerTypes);
    };
    if items.len() != full.len() {
        return Err(Error::BadLayerTypes);
    }
    for (item, f) in items.iter().zip(full.iter_mut()) {
        let Some(kind) = item.as_str() else {
            return Err(Error::BadLayerTypes);
        };
        if kind == "full_attention" {
            *f = true;
        } else if kind == "linear_attention" {
            *f = false;
        } else {
            return Err(Error::UnsupportedLayerTypes);
        }
    }
    if let Interval::Every(n) = interval {
        for (i, f) in full.iter().enumerate() {
            if *f != every(n, i) {
                return Err(Error::LayerTypesContradictFullAttentionInterval);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOUR: [bool; 8] = [false, false, false, true, false, false, false, true];
    const TYPES4: &str = "\"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\
\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"]";

    /// `read` of a tower whose JSON text is `fmt`, for `layers` layers
    /// (qwen35_layers.zig:56).
    fn pattern(fmt: &str, layers: usize) -> Result<Vec<bool>, Error> {
        let text = format!("{{{fmt}}}");
        let value: Value = serde_json::from_str(&text).expect("the walk passes JSON");
        let tower = value.as_object().expect("an object");
        let mut full = vec![false; layers];
        read(&mut full, tower)?;
        Ok(full)
    }

    /// Upstream's first walk: no layer_types, or null, is every fourth layer
    /// with no interval, every n-th when it names n.
    #[test]
    fn no_layer_types_is_every_fourth_or_every_nth() {
        assert_eq!(pattern("", 8).unwrap(), FOUR);
        assert_eq!(pattern("\"layer_types\":null", 8).unwrap(), FOUR);
        assert_eq!(pattern("\"full_attention_interval\":4.0", 8).unwrap(), FOUR);
        assert_eq!(
            pattern("\"full_attention_interval\":2", 4).unwrap(),
            [false, true, false, true]
        );
        assert_eq!(
            pattern("\"layer_types\":null,\"full_attention_interval\":1", 2).unwrap(),
            [true, true]
        );
        assert_eq!(
            pattern("\"full_attention_interval\":9", 2).unwrap(),
            [false, false]
        );
    }

    /// Upstream's second walk: an unset or malformed interval is refused by
    /// its name.
    #[test]
    fn an_unset_or_malformed_interval_is_refused() {
        for v in [
            "null", "0", "false", "true", "-4", "4.5", "\"4\"", "[4]", "{}", "0.5",
        ] {
            assert_eq!(
                pattern(&format!("\"full_attention_interval\":{v}"), 8),
                Err(Error::BadFullAttentionInterval),
                "{v}"
            );
            assert_eq!(
                pattern(
                    &format!("\"layer_types\":null,\"full_attention_interval\":{v}"),
                    8
                ),
                Err(Error::BadFullAttentionInterval),
                "{v}"
            );
        }
    }

    /// Upstream's third walk: layer_types read as written when the interval
    /// is absent or unset.
    #[test]
    fn layer_types_read_as_written() {
        let mixed = "\"layer_types\":[\"full_attention\",\"linear_attention\",\"full_attention\"]";
        for interval in [
            "",
            ",\"full_attention_interval\":null",
            ",\"full_attention_interval\":0",
            ",\"full_attention_interval\":false",
        ] {
            assert_eq!(
                pattern(&format!("{mixed}{interval}"), 3).unwrap(),
                [true, false, true]
            );
        }
    }

    /// Upstream's fourth walk: layer_types and an interval agree or are
    /// refused by both names.
    #[test]
    fn layer_types_and_an_interval_must_agree() {
        assert_eq!(
            pattern(&format!("{TYPES4},\"full_attention_interval\":4"), 8).unwrap(),
            FOUR
        );
        assert_eq!(
            pattern(&format!("{TYPES4},\"full_attention_interval\":4.0"), 8).unwrap(),
            FOUR
        );
        for n in ["1", "2", "3", "5", "8", "9"] {
            assert_eq!(
                pattern(&format!("{TYPES4},\"full_attention_interval\":{n}"), 8),
                Err(Error::LayerTypesContradictFullAttentionInterval),
                "{n}"
            );
        }
        for v in ["4.5", "\"4\""] {
            assert_eq!(
                pattern(&format!("{TYPES4},\"full_attention_interval\":{v}"), 8),
                Err(Error::BadFullAttentionInterval),
                "{v}"
            );
        }
    }

    /// Upstream's fifth walk: layer_types that are not a list of the layers'
    /// kinds.
    #[test]
    fn layer_types_must_be_the_layers_own_kinds() {
        assert_eq!(pattern(TYPES4, 7), Err(Error::BadLayerTypes));
        assert_eq!(pattern(TYPES4, 9), Err(Error::BadLayerTypes));
        for v in [
            "true",
            "\"full_attention\"",
            "{}",
            "4",
            "[\"full_attention\",null]",
            "[\"full_attention\",4]",
        ] {
            assert_eq!(
                pattern(&format!("\"layer_types\":{v}"), 2),
                Err(Error::BadLayerTypes),
                "{v}"
            );
        }
        for kind in [
            "sliding_attention",
            "indexed_attention",
            "Full_attention",
            "",
        ] {
            assert_eq!(
                pattern(
                    &format!("\"layer_types\":[\"linear_attention\",\"{kind}\"]"),
                    2
                ),
                Err(Error::UnsupportedLayerTypes),
                "{kind}"
            );
        }
    }
}
