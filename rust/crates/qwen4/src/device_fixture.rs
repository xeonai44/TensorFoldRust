//! Device gates compare raw BF16 outputs with the binary64 fixtures.
//!
//! Port of the host half of `zig/src/families/qwen4/device_fixture.zig`
//! (68 lines): the oracle document, the reference fixtures, `same` and
//! `oracle`. The device-fixture directory writer (`Fixture.open`/`close`,
//! which needs the unported Host/Engine stack and reader fixture) and the
//! global `say` diagnostic switch are excluded/documented.
//!
//! Labelled adaptation: upstream's mutable global `say` controls whether
//! mismatch lines print; this port returns the named refusal without
//! printing.

use serde_json::Value;

/// The synthetic dense config the device gates open
/// (upstream device_fixture.zig:5).
pub const CONFIG: &str = include_str!("../tests/fixtures/native-dense.json");
/// The Metal binary64 oracle (upstream device_fixture.zig:6).
pub const METAL_REFERENCE: &str = include_str!("../tests/fixtures/native-metal-binary64.json");
/// The CUDA binary64 oracle (upstream device_fixture.zig:7).
pub const CUDA_REFERENCE: &str = include_str!("../tests/fixtures/native-cuda-binary64.json");
/// The earlier binary64 oracle (upstream device_fixture.zig:8).
pub const LEGACY_REFERENCE: &str = include_str!("../tests/fixtures/native-binary64.json");
/// The default reference (upstream `reference = cuda_reference`).
pub const REFERENCE: &str = CUDA_REFERENCE;

/// The gate fixture's refusals (upstream's named errors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureError {
    Qwen4DeviceExactness,
    Qwen4OracleShape,
    Qwen4OracleMismatch,
}

impl std::fmt::Display for FixtureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FixtureError::Qwen4DeviceExactness => "Qwen4DeviceExactness",
            FixtureError::Qwen4OracleShape => "Qwen4OracleShape",
            FixtureError::Qwen4OracleMismatch => "Qwen4OracleMismatch",
        })
    }
}

impl std::error::Error for FixtureError {}

/// One gate oracle document (upstream device_fixture.zig:4 Oracle).
#[derive(Clone, Debug, PartialEq)]
pub struct Oracle {
    pub schema: u32,
    pub oracle: String,
    pub tokens: Vec<u32>,
    pub logits: Vec<Vec<f64>>,
    pub picks: Vec<u32>,
    pub trace: Value,
}

impl Oracle {
    /// Parse an oracle document (upstream `std.json.parseFromSlice(Oracle,
    /// ...)`).
    pub fn parse(text: &str) -> Result<Oracle, serde_json::Error> {
        let doc: Value = serde_json::from_str(text)?;
        let u32s = |v: Option<&Value>| -> Vec<u32> {
            v.and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .filter_map(Value::as_u64)
                        .map(|n| n as u32)
                        .collect()
                })
                .unwrap_or_default()
        };
        let logits = doc
            .get("logits")
            .and_then(Value::as_array)
            .map(|rows| {
                rows.iter()
                    .map(|row| {
                        row.as_array()
                            .map(|cols| cols.iter().filter_map(Value::as_f64).collect())
                            .unwrap_or_default()
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(Oracle {
            schema: doc.get("schema").and_then(Value::as_u64).unwrap_or(0) as u32,
            oracle: doc
                .get("oracle")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            tokens: u32s(doc.get("tokens")),
            logits,
            picks: u32s(doc.get("picks")),
            trace: doc.get("trace").cloned().unwrap_or(Value::Null),
        })
    }
}

/// Values equal, or upstream `Qwen4DeviceExactness` (upstream
/// device_fixture.zig:37 same).
pub fn same<T: PartialEq>(want: &[T], got: &[T]) -> Result<(), FixtureError> {
    if want == got {
        Ok(())
    } else {
        Err(FixtureError::Qwen4DeviceExactness)
    }
}

/// Compare raw logits with the oracle's binary64 rows rounded to BF16, then
/// the token picks (upstream device_fixture.zig:44 oracle).
pub fn oracle(want: &Oracle, logits: &[u16], picks: &[u32]) -> Result<(), FixtureError> {
    if want.schema != 1
        || want.logits.len() != want.tokens.len()
        || want.picks.len() != want.tokens.len()
    {
        return Err(FixtureError::Qwen4OracleShape);
    }
    let mut at: usize = 0;
    let mut different: usize = 0;
    for row in &want.logits {
        for &value in row {
            if at >= logits.len() {
                return Err(FixtureError::Qwen4OracleShape);
            }
            let expected = tensorfold_core::bf16_round::bits(value as f32);
            if expected != logits[at] {
                different += 1;
            }
            at += 1;
        }
    }
    if at != logits.len() {
        return Err(FixtureError::Qwen4OracleShape);
    }
    if different != 0 {
        return Err(FixtureError::Qwen4OracleMismatch);
    }
    same(&want.picks, picks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_wrong_logit_or_gpu_token_cannot_pass_the_oracle() {
        // upstream device_gate_test.zig:22's test
        let doc = Oracle::parse(REFERENCE).unwrap();
        let mut logits: Vec<u16> = doc
            .logits
            .iter()
            .flat_map(|row| {
                row.iter()
                    .map(|&value| tensorfold_core::bf16_round::bits(value as f32))
            })
            .collect();
        let mut picks = doc.picks.clone();
        assert_eq!(oracle(&doc, &logits, &picks), Ok(()));
        let last = logits.len() - 1;
        logits[last] ^= 1;
        assert_eq!(
            oracle(&doc, &logits, &picks),
            Err(FixtureError::Qwen4OracleMismatch)
        );
        logits[last] ^= 1;
        let last_pick = picks.len() - 1;
        picks[last_pick] ^= 1;
        assert_eq!(
            oracle(&doc, &logits, &picks),
            Err(FixtureError::Qwen4DeviceExactness)
        );
    }

    #[test]
    fn the_metal_profile_preserves_the_reported_probability_precision_counterexample() {
        // upstream device_gate_test.zig:95's test
        let old = Oracle::parse(LEGACY_REFERENCE).unwrap();
        let metal = Oracle::parse(METAL_REFERENCE).unwrap();
        let columns = [1usize, 2, 4, 5, 6, 7, 10, 11];
        let bits = [
            0x3f7du16, 0xc03d, 0xbfb7, 0x3e4e, 0xc018, 0xbdf9, 0xbee1, 0xbfa6,
        ];
        for (col, want) in columns.iter().zip(bits) {
            assert_eq!(
                tensorfold_core::bf16_round::bits(metal.logits[1][*col] as f32),
                want
            );
            assert_ne!(
                tensorfold_core::bf16_round::bits(old.logits[1][*col] as f32),
                want
            );
        }
        let mut different: usize = 0;
        for (before_row, after_row) in old.logits.iter().zip(&metal.logits) {
            for (before, after) in before_row.iter().zip(after_row) {
                different += usize::from(
                    tensorfold_core::bf16_round::bits(*before as f32)
                        != tensorfold_core::bf16_round::bits(*after as f32),
                );
            }
        }
        assert_eq!(different, 219);
    }

    #[test]
    fn the_real_cuda_probability_store_and_merge_preserve_the_counterexample() {
        // upstream cuda_node_test.zig:24's test
        let old = Oracle::parse(LEGACY_REFERENCE).unwrap();
        let corrected = Oracle::parse(CUDA_REFERENCE).unwrap();
        let columns = [1usize, 2, 4, 5, 6, 7, 8, 10];
        let words = [
            0x3f7fu16, 0xc03d, 0xbfb6, 0x3e4a, 0xc018, 0xbe02, 0x3f6d, 0xbee2,
        ];
        for (col, want) in columns.iter().zip(words) {
            assert_eq!(
                tensorfold_core::bf16_round::bits(corrected.logits[1][*col] as f32),
                want
            );
            assert_ne!(
                tensorfold_core::bf16_round::bits(old.logits[1][*col] as f32),
                want
            );
        }
        let mut different: usize = 0;
        for (before_row, after_row) in old.logits.iter().zip(&corrected.logits) {
            for (before, after) in before_row.iter().zip(after_row) {
                different += usize::from(
                    tensorfold_core::bf16_round::bits(*before as f32)
                        != tensorfold_core::bf16_round::bits(*after as f32),
                );
            }
        }
        assert_eq!(different, 219);
    }
}
