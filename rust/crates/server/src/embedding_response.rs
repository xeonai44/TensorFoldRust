//! Completed vectors retain their full-width stride while optional MRL crops
//! and encodings stay row independent.
//!
//! Port of `zig/src/server/embedding_response.zig` (49 lines; `encode` `:8`).
//!
//! Labelled adaptations: upstream's `Cx`/`json.Value` become `Result<Value,
//! Refused>` and `serde_json::Value`; normalization reuses
//! `tensorfold_core::embedding_vector::normalize` (upstream
//! `api.embedding_vector.normalize`); the little-endian base64 encoding is
//! written here (standard alphabet with `=` padding, RFC 4648) instead of
//! adding a dependency.

use crate::embedding_request::Parsed;
use crate::errors::Refused;
use serde_json::{Map, Value, json};

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(BASE64[((n >> 18) & 63) as usize] as char);
        out.push(BASE64[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(BASE64[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(BASE64[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Upstream: `encode` (`embedding_response.zig:8`).
pub fn encode(model: &str, parsed: &Parsed, output: &mut [f32]) -> Result<Value, Refused> {
    let full = parsed.full_dimensions as usize;
    let wanted = parsed.dimensions as usize;
    let size = parsed
        .ends
        .len()
        .checked_mul(full)
        .ok_or_else(|| Refused::request("embedding output size overflows"))?;
    if full == 0 || wanted == 0 || wanted > full || output.len() != size {
        return Err(Refused::server("invalid embedding output shape"));
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err(Refused::server("embedding output is not finite"));
    }
    let mut data = Vec::with_capacity(parsed.ends.len());
    for i in 0..parsed.ends.len() {
        let values = &mut output[i * full..i * full + wanted];
        if wanted < full && tensorfold_core::embedding_vector::normalize(values).is_err() {
            return Err(Refused::server(
                "embedding truncation has no finite nonzero norm",
            ));
        }
        let encoded: Value = match parsed.format {
            crate::embedding_request::Format::Float => Value::Array(
                values
                    .iter()
                    .map(|value| Value::from(f64::from(*value)))
                    .collect(),
            ),
            crate::embedding_request::Format::Base64 => {
                let byte_count = wanted
                    .checked_mul(4)
                    .ok_or_else(|| Refused::server("embedding encoding size overflows"))?;
                let mut bytes = Vec::with_capacity(byte_count);
                for value in values.iter() {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
                Value::String(base64_encode(&bytes))
            }
        };
        let mut object = Map::new();
        object.insert("object".into(), json!("embedding"));
        object.insert("index".into(), json!(i));
        object.insert("embedding".into(), encoded);
        data.push(Value::Object(object));
    }
    let prompt_tokens = parsed.tokens.len();
    let usage = json!({
        "prompt_tokens": prompt_tokens,
        "total_tokens": prompt_tokens,
    });
    Ok(json!({
        "object": "list",
        "data": data,
        "model": model,
        "usage": usage,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding_request::{EncodeError, Format, Parsed, Text, parse};
    use crate::errors::Kind;
    use tensorfold_lanes::embedding::Info;

    struct ByteText;

    impl Text for ByteText {
        fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, EncodeError> {
            Ok(text.bytes().map(u32::from).collect())
        }
    }

    const CAP: Info<'static> = Info {
        dimensions: 3,
        vocabulary: 256,
        max_batch_tokens: 8,
        max_inputs: 4,
        mrl_dimensions: &[1, 2],
        mrl_min: 0,
    };

    fn base64_decode(input: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let mut acc: u32 = 0;
        let mut bits = 0;
        for &byte in input.as_bytes() {
            if byte == b'=' {
                continue;
            }
            let value = BASE64.iter().position(|&b| b == byte).unwrap() as u32;
            acc = (acc << 6) | value;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(((acc >> bits) & 0xff) as u8);
            }
        }
        out
    }

    #[test]
    fn float_and_little_endian_base64_preserve_mrl_rows_and_full_width_strides() {
        // upstream embedding_protocol_test.zig:87
        let mut got = [[0f32; 4]; 2];
        for (kind, format) in ["float", "base64"].into_iter().enumerate() {
            let body: Value = serde_json::from_str(&format!(
                r#"{{"input":[[3,4],[5,12]],"dimensions":2,"encoding_format":"{format}"}}"#
            ))
            .unwrap();
            let parsed = parse(&ByteText, CAP, 4, &body).unwrap();
            let mut vectors = [3f32, 4.0, 12.0, 5.0, 12.0, 0.0];
            let value = encode("embedding-test", &parsed, &mut vectors).unwrap();
            assert_eq!(
                value["usage"]["prompt_tokens"]
                    .as_u64()
                    .unwrap()
                    .to_string(),
                "4"
            );
            assert_eq!(value["model"].as_str().unwrap(), "embedding-test");
            let rows = value["data"].as_array().unwrap();
            assert_eq!(rows.len(), 2);
            for (i, row) in rows.iter().enumerate() {
                let embedding = &row["embedding"];
                if kind == 0 {
                    for (j, number) in embedding.as_array().unwrap().iter().enumerate() {
                        got[kind][i * 2 + j] = number.as_f64().unwrap() as f32;
                    }
                } else {
                    let bytes = base64_decode(embedding.as_str().unwrap());
                    assert_eq!(bytes.len(), 8);
                    for j in 0..2 {
                        let word = u32::from_le_bytes(bytes[j * 4..j * 4 + 4].try_into().unwrap());
                        got[kind][i * 2 + j] = f32::from_bits(word);
                    }
                }
            }
        }
        assert_eq!(got[0], [0.6f32, 0.8, 5.0 / 13.0, 12.0 / 13.0]);
        let bytes0: Vec<u8> = got[0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let bytes1: Vec<u8> = got[1].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(bytes0, bytes1);

        let body: Value = serde_json::from_str(r#"{"input":[1],"dimensions":2}"#).unwrap();
        let parsed = parse(&ByteText, CAP, 4, &body).unwrap();
        let mut zero = [0f32, 0.0, 1.0];
        let err = encode("m", &parsed, &mut zero).unwrap_err();
        assert_eq!(err.kind, Kind::Server);
        let mut nan = [3f32, 4.0, f32::NAN];
        let err = encode("m", &parsed, &mut nan).unwrap_err();
        assert_eq!(err.kind, Kind::Server);
    }

    #[test]
    fn base64_matches_rfc4648_vectors_and_parsed_shape_is_preserved() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");

        let parsed = Parsed {
            tokens: vec![1, 2],
            ends: vec![1, 2],
            full_dimensions: 2,
            dimensions: 2,
            format: Format::Float,
        };
        let mut output = [1f32, 2.0, 3.0, 4.0];
        let value = encode("m", &parsed, &mut output).unwrap();
        assert_eq!(
            value,
            json!({
                "object": "list",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [1.0, 2.0]},
                    {"object": "embedding", "index": 1, "embedding": [3.0, 4.0]},
                ],
                "model": "m",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            })
        );
        // wrong output length is a server shape refusal
        let mut short = [0f32; 3];
        assert_eq!(
            encode("m", &parsed, &mut short).unwrap_err().kind,
            Kind::Server
        );
    }
}
