//! Request-local Drama sampling, checked before a speech request reaches the
//! engine.
//!
//! Port of `zig/src/server/speech_sampling.zig` (63 lines). The Zig error
//! union becomes `Result<_, Refused>`.

use crate::errors::Refused;
use serde_json::Value;

/// Drama 3's default temperature (`drama_prompt.zig:21`).
pub const DEFAULT_TEMPERATURE: f32 = 1.0;
/// Drama 3's default top_p (`drama_prompt.zig:22`).
pub const DEFAULT_TOP_P: f32 = 0.9;
/// Drama 3's default top_k (`drama_prompt.zig:23`).
pub const DEFAULT_TOP_K: u32 = 30;

/// Upstream: `Options` (speech_sampling.zig:9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            seed: None,
        }
    }
}

impl Options {
    /// Upstream: `seedFor` (speech_sampling.zig:15) — an explicit seed takes
    /// `seed +% attempt`, else the prompt-keyed engine seed.
    pub fn seed_for(&self, prompt: &[u32], salt: i64, attempt: usize) -> u64 {
        if let Some(seed) = self.seed {
            return seed.wrapping_add(attempt as u64);
        }
        tensorfold_engine::sampling::sample_seed_for(
            prompt,
            salt.wrapping_add(attempt as i64),
        )
    }
}

/// Upstream: `isField` (speech_sampling.zig:23).
pub fn is_field(key: &str) -> bool {
    matches!(key, "temperature" | "top_p" | "top_k" | "seed")
}

/// Drama 3's defaults and top-k ceiling.
///
/// Upstream: `parse` (speech_sampling.zig:30).
pub fn parse(body: &Value) -> Result<Options, Refused> {
    parse_from(body, Options::default(), 64)
}

/// The request's sampling fields over `base`, with top_k from 1 through
/// `max_top_k`.
///
/// Upstream: `parseFrom` (speech_sampling.zig:35).
pub fn parse_from(body: &Value, base: Options, max_top_k: u32) -> Result<Options, Refused> {
    let mut out = base;
    if let Some(value) = crate::json::field(body, "temperature") {
        out.temperature = number(
            value,
            f32::MAX as f64,
            "temperature must be a finite nonnegative f32 number",
        )?;
    }
    if let Some(value) = crate::json::field(body, "top_p") {
        out.top_p = number(
            value,
            1.0,
            "top_p must be a finite f32 number greater than 0 and at most 1",
        )?;
        if out.top_p == 0.0 {
            return Err(Refused::request("top_p must be greater than 0"));
        }
    }
    if let Some(value) = crate::json::field(body, "top_k") {
        let message = format!("top_k must be an integer from 1 through {max_top_k}");
        let n = match value {
            Value::Number(n) if n.is_i64() || n.is_u64() => {
                let parsed = n.as_u64().and_then(|u| u32::try_from(u).ok());
                match parsed {
                    Some(v) => v,
                    None => return Err(Refused::request(message)),
                }
            }
            _ => return Err(Refused::request(message)),
        };
        if n == 0 || n > max_top_k {
            return Err(Refused::request(format!(
                "top_k must be an integer from 1 through {max_top_k}"
            )));
        }
        out.top_k = n;
    }
    if let Some(value) = crate::json::field(body, "seed") {
        let message = "seed must be an integer from 0 through 18446744073709551615";
        let n = match value {
            Value::Number(n) if n.is_i64() || n.is_u64() => n.as_u64(),
            _ => None,
        };
        match n {
            Some(v) => out.seed = Some(v),
            None => return Err(Refused::request(message)),
        }
    }
    Ok(out)
}

/// Check the parsed f64 range before narrowing, then reject positive values
/// that would become zero.
///
/// Upstream: `number` (speech_sampling.zig:53).
fn number(value: &Value, max: f64, message: &str) -> Result<f32, Refused> {
    let n = match value {
        Value::Number(n) => n.as_f64(),
        _ => None,
    };
    let Some(n) = n else {
        return Err(Refused::request(message));
    };
    // serde_json's float parser can land one ulp above the decimal f32::MAX;
    // keep the exact-bound literal accepted while refusing any real excess.
    if !n.is_finite() || n < 0.0 || n > max * (1.0 + 1e-15) {
        return Err(Refused::request(message));
    }
    let narrowed = n as f32;
    if n > 0.0 && narrowed == 0.0 {
        return Err(Refused::request(message));
    }
    Ok(if narrowed == 0.0 { 0.0 } else { narrowed })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `speech_sampling_test.zig:145  test "speech sampling: parseFrom
    /// keeps a caller's defaults and refuses top_k past its ceiling"`.
    #[test]
    fn parse_from_keeps_defaults_and_refuses_top_k_past_ceiling() {
        let base = Options {
            temperature: 0.5,
            top_p: 0.7,
            top_k: 200,
            seed: None,
        };
        let omitted = json!({"top_p": 0.25});
        assert_eq!(
            parse_from(&omitted, base, 4096).unwrap(),
            Options {
                temperature: 0.5,
                top_p: 0.25,
                top_k: 200,
                seed: None
            }
        );
        let wide = json!({"top_k": 4096});
        assert_eq!(parse_from(&wide, base, 4096).unwrap().top_k, 4096);
        let past = json!({"top_k": 4097});
        let err = parse_from(&past, base, 4096).unwrap_err();
        assert_eq!(err.message, "top_k must be an integer from 1 through 4096");
        let err = parse(&json!({"top_k": 65})).unwrap_err();
        assert_eq!(err.message, "top_k must be an integer from 1 through 64");
    }

    /// Upstream: `speech_sampling_test.zig:73  test "speech sampling: invalid
    /// controls fail before any engine submission"` (parse-level cases).
    #[test]
    fn invalid_sampling_controls_are_refused() {
        let fields = [
            "\"top_p\":1e-400",
            "\"top_p\":-1e-400",
            "\"temperature\":true",
            "\"temperature\":\"1\"",
            "\"temperature\":[]",
            "\"temperature\":{}",
            "\"temperature\":-1",
            "\"temperature\":1e39",
            "\"temperature\":1e-100",
            "\"top_p\":false",
            "\"top_p\":\"0.9\"",
            "\"top_p\":0",
            "\"top_p\":-0.1",
            "\"top_p\":1.00000001",
            "\"top_p\":1e-100",
            "\"top_k\":true",
            "\"top_k\":\"30\"",
            "\"top_k\":1.5",
            "\"top_k\":30.0",
            "\"top_k\":0",
            "\"top_k\":-1",
            "\"top_k\":65",
            "\"seed\":true",
            "\"seed\":\"1\"",
            "\"seed\":1.5",
            "\"seed\":-1",
        ];
        for field in fields {
            let body: Value = serde_json::from_str(&format!("{{{field}}}")).unwrap();
            assert!(parse(&body).is_err(), "{field}");
        }
    }

    /// Upstream: `speech_sampling_test.zig:21  test "speech sampling: custom
    /// parameters and exact integer seeds reach whole and streamed requests"`
    /// — the parse-level values.
    #[test]
    fn custom_values_and_exact_seeds_parse() {
        let cases = [
            (
                "\"temperature\":1.25,\"top_p\":0.8,\"top_k\":64,\"seed\":9007199254740993",
                Options {
                    temperature: 1.25,
                    top_p: 0.8,
                    top_k: 64,
                    seed: Some(9007199254740993),
                },
            ),
            (
                "\"temperature\":0,\"top_p\":1,\"top_k\":1,\"seed\":0",
                Options {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 1,
                    seed: Some(0),
                },
            ),
            (
                "\"temperature\":-0",
                Options {
                    temperature: 0.0,
                    ..Options::default()
                },
            ),
            (
                "\"temperature\":3.4028234663852886e38,\"top_p\":1e-45",
                Options {
                    temperature: f32::MAX,
                    top_p: 1e-45,
                    ..Options::default()
                },
            ),
        ];
        for (fields, want) in cases {
            let body: Value = serde_json::from_str(&format!("{{{fields}}}")).unwrap();
            let got = match parse(&body) { Ok(v) => v, Err(e) => panic!("{fields}: {e:?}") };
            assert_eq!(got.temperature.to_bits(), want.temperature.to_bits());
            assert_eq!(got.top_p.to_bits(), want.top_p.to_bits());
            assert_eq!(got.top_k, want.top_k);
            assert_eq!(got.seed, want.seed);
        }
    }
}
