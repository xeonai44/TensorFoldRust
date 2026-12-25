//! Host-side GGUF inspection against the Gemma 4 E4B IT Q4_0 export's text
//! tensor layout.
//!
//! Port of `zig/src/cli/info_hexagon.zig` (308 lines).

use std::io::Write;
use tensorfold_core::gguf::{Document, File, Limits, MetadataKind, TensorKind, Value};

const LAYERS: usize = 42;
const WIDTH: u64 = 2560;
const FF_WIDTH: u64 = 10240;
const HEADS: u64 = 8;
const KV_HEADS: u64 = 2;
const VOCAB: usize = 262144;
const LAYER_INPUT: u64 = 256;
const SHARED_KV: usize = 18;
const FULL_HEAD: u64 = 512;
const SWA_HEAD: u64 = 256;

/// Upstream: `info_hexagon.zig:18  const integers`.
const INTEGERS: &[(&str, u64)] = &[
    ("general.quantization_version", 2),
    ("general.file_type", 2),
    ("gemma4.block_count", LAYERS as u64),
    ("gemma4.context_length", 131072),
    ("gemma4.embedding_length", WIDTH),
    ("gemma4.feed_forward_length", FF_WIDTH),
    ("gemma4.attention.head_count", HEADS),
    ("gemma4.attention.head_count_kv", KV_HEADS),
    ("gemma4.attention.key_length", FULL_HEAD),
    ("gemma4.attention.value_length", FULL_HEAD),
    ("gemma4.attention.sliding_window", 512),
    ("gemma4.attention.shared_kv_layers", SHARED_KV as u64),
    ("gemma4.embedding_length_per_layer_input", LAYER_INPUT),
    ("gemma4.attention.key_length_swa", SWA_HEAD),
    ("gemma4.attention.value_length_swa", SWA_HEAD),
    ("gemma4.rope.dimension_count", FULL_HEAD),
    ("gemma4.rope.dimension_count_swa", SWA_HEAD),
];

/// Upstream: `info_hexagon.zig:37  const floats`.
const FLOATS: &[(&str, f32)] = &[
    ("gemma4.rope.freq_base", 1_000_000.0),
    ("gemma4.rope.freq_base_swa", 10_000.0),
    ("gemma4.attention.layer_norm_rms_epsilon", 0.000001),
    ("gemma4.final_logit_softcapping", 30.0),
];

const SWA_KEY: &str = "gemma4.attention.sliding_window_pattern";
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";

#[derive(Clone, Copy)]
struct Spec {
    name: &'static str,
    kind: TensorKind,
    shape: &'static [u64],
}

/// Upstream: `info_hexagon.zig:54  const globals`.
const GLOBALS: &[Spec] = &[
    Spec { name: "output_norm.weight", kind: TensorKind::F32, shape: &[WIDTH] },
    Spec { name: "per_layer_model_proj.weight", kind: TensorKind::F16, shape: &[WIDTH, LAYERS as u64 * LAYER_INPUT] },
    Spec { name: "per_layer_proj_norm.weight", kind: TensorKind::F32, shape: &[LAYER_INPUT] },
    Spec { name: "per_layer_token_embd.weight", kind: TensorKind::Q6K, shape: &[LAYERS as u64 * LAYER_INPUT, VOCAB as u64] },
    Spec { name: "rope_freqs.weight", kind: TensorKind::F32, shape: &[FULL_HEAD / 2] },
    Spec { name: "token_embd.weight", kind: TensorKind::Q6K, shape: &[WIDTH, VOCAB as u64] },
];

/// Upstream: `info_hexagon.zig:64  const layer_weights`.
const LAYER_WEIGHTS: &[Spec] = &[
    Spec { name: "attn_norm.weight", kind: TensorKind::F32, shape: &[WIDTH] },
    Spec { name: "ffn_down.weight", kind: TensorKind::Q4_0, shape: &[FF_WIDTH, WIDTH] },
    Spec { name: "ffn_gate.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, FF_WIDTH] },
    Spec { name: "ffn_norm.weight", kind: TensorKind::F32, shape: &[WIDTH] },
    Spec { name: "ffn_up.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, FF_WIDTH] },
    Spec { name: "inp_gate.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, LAYER_INPUT] },
    Spec { name: "layer_output_scale.weight", kind: TensorKind::F32, shape: &[1] },
    Spec { name: "post_attention_norm.weight", kind: TensorKind::F32, shape: &[WIDTH] },
    Spec { name: "post_ffw_norm.weight", kind: TensorKind::F32, shape: &[WIDTH] },
    Spec { name: "post_norm.weight", kind: TensorKind::F32, shape: &[WIDTH] },
    Spec { name: "proj.weight", kind: TensorKind::Q4_0, shape: &[LAYER_INPUT, WIDTH] },
];

fn is_swa(layer: usize) -> bool {
    layer % 6 != 5
}

// The `attention` shape arrays depend on the head width, so each width
// (SWA's 256 and full's 512) has its own static spec table.
const SWA_ATT: [Spec; 6] = [
    Spec { name: "attn_output.weight", kind: TensorKind::Q4_0, shape: &[HEADS * SWA_HEAD, WIDTH] },
    Spec { name: "attn_q.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, HEADS * SWA_HEAD] },
    Spec { name: "attn_q_norm.weight", kind: TensorKind::F32, shape: &[SWA_HEAD] },
    Spec { name: "attn_k.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, KV_HEADS * SWA_HEAD] },
    Spec { name: "attn_k_norm.weight", kind: TensorKind::F32, shape: &[SWA_HEAD] },
    Spec { name: "attn_v.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, KV_HEADS * SWA_HEAD] },
];

const FULL_ATT: [Spec; 6] = [
    Spec { name: "attn_output.weight", kind: TensorKind::Q4_0, shape: &[HEADS * FULL_HEAD, WIDTH] },
    Spec { name: "attn_q.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, HEADS * FULL_HEAD] },
    Spec { name: "attn_q_norm.weight", kind: TensorKind::F32, shape: &[FULL_HEAD] },
    Spec { name: "attn_k.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, KV_HEADS * FULL_HEAD] },
    Spec { name: "attn_k_norm.weight", kind: TensorKind::F32, shape: &[FULL_HEAD] },
    Spec { name: "attn_v.weight", kind: TensorKind::Q4_0, shape: &[WIDTH, KV_HEADS * FULL_HEAD] },
];

struct Refusal {
    reason: &'static str,
    field: String,
}

fn matches_string(doc: &Document<'_>, key: &str, text: &str) -> bool {
    matches!(doc.get(key.as_bytes()), Some(Value::String(s)) if s == text.as_bytes())
}

/// Upstream: `info_hexagon.zig:105  fn metadata`.
fn metadata(doc: &Document<'_>) -> Option<Refusal> {
    if !matches_string(doc, "general.architecture", "gemma4") {
        return Some(Refusal {
            reason: "UnsupportedArchitecture",
            field: "general.architecture".into(),
        });
    }
    if !matches_string(doc, "general.type", "model") {
        return Some(Refusal {
            reason: "UnsupportedCheckpointType",
            field: "general.type".into(),
        });
    }
    for key in ["split.no", "split.count", "split.tensors.count"] {
        if doc.get(key.as_bytes()).is_some() {
            return Some(Refusal {
                reason: "UnsupportedSplitCheckpoint",
                field: "split".into(),
            });
        }
    }
    for (key, value) in INTEGERS {
        let Some(v) = doc.get(key.as_bytes()) else {
            return Some(Refusal {
                reason: "MissingMetadata",
                field: (*key).into(),
            });
        };
        if v.unsigned().ok() != Some(*value) {
            return Some(Refusal {
                reason: "UnsupportedGeometry",
                field: (*key).into(),
            });
        }
    }
    for (key, value) in FLOATS {
        let Some(v) = doc.get(key.as_bytes()) else {
            return Some(Refusal {
                reason: "MissingMetadata",
                field: (*key).into(),
            });
        };
        if !matches!(v, Value::Float32(f) if f == *value) {
            return Some(Refusal {
                reason: "UnsupportedGeometry",
                field: (*key).into(),
            });
        }
    }
    let Some(Value::Array(pattern)) = doc.get(SWA_KEY.as_bytes()) else {
        return Some(Refusal {
            reason: "MissingMetadata",
            field: SWA_KEY.into(),
        });
    };
    if pattern.kind != MetadataKind::Boolean || pattern.len != LAYERS {
        return Some(Refusal {
            reason: "UnsupportedGeometry",
            field: SWA_KEY.into(),
        });
    }
    for layer in 0..LAYERS {
        let ok = match pattern.at(layer) {
            Ok(Value::Boolean(b)) => b == is_swa(layer),
            _ => false,
        };
        if !ok {
            return Some(Refusal {
                reason: "UnsupportedGeometry",
                field: SWA_KEY.into(),
            });
        }
    }
    let Some(Value::Array(tokens)) = doc.get(TOKENS_KEY.as_bytes()) else {
        return Some(Refusal {
            reason: "MissingMetadata",
            field: TOKENS_KEY.into(),
        });
    };
    if tokens.kind != MetadataKind::String || tokens.len != VOCAB {
        return Some(Refusal {
            reason: "UnsupportedGeometry",
            field: TOKENS_KEY.into(),
        });
    }
    None
}

fn kind_name(kind: TensorKind) -> &'static str {
    // Upstream's enum tags are the lower-case GGUF names.
    match kind {
        TensorKind::F32 => "f32",
        TensorKind::F16 => "f16",
        TensorKind::Q4_0 => "q4_0",
        TensorKind::Q4_1 => "q4_1",
        TensorKind::Q5_0 => "q5_0",
        TensorKind::Q5_1 => "q5_1",
        TensorKind::Q8_0 => "q8_0",
        TensorKind::Q8_1 => "q8_1",
        TensorKind::Q2K => "q2_k",
        TensorKind::Q3K => "q3_k",
        TensorKind::Q4K => "q4_k",
        TensorKind::Q5K => "q5_k",
        TensorKind::Q6K => "q6_k",
        TensorKind::Q8K => "q8_k",
        TensorKind::I8 => "i8",
        TensorKind::I16 => "i16",
        TensorKind::I32 => "i32",
        TensorKind::I64 => "i64",
        TensorKind::F64 => "f64",
        TensorKind::Bf16 => "bf16",
    }
}

fn refuse(err: &mut dyn Write, reason: &str, field: &str) -> std::io::Result<bool> {
    writeln!(err, "Hexagon inspection refused ({reason}): {field}")?;
    Ok(false)
}

/// Upstream: `info_hexagon.zig:146  fn checkTensor`.
fn check_tensor(doc: &Document<'_>, name: &str, spec: Spec, err: &mut dyn Write) -> std::io::Result<bool> {
    let Some(got) = doc.get_tensor(name.as_bytes()) else {
        return refuse(err, "MissingTensor", name);
    };
    if got.kind != spec.kind {
        writeln!(
            err,
            "Hexagon inspection refused (UnsupportedTensorKind): {name} is {}, expected {}",
            kind_name(got.kind),
            kind_name(spec.kind)
        )?;
        return Ok(false);
    }
    if got.shape[..got.rank as usize] != spec.shape[..] {
        return refuse(err, "UnsupportedTensorShape", name);
    }
    Ok(true)
}

/// Upstream: `info_hexagon.zig:162  fn validate`.
fn validate(doc: &Document<'_>, err: &mut dyn Write) -> std::io::Result<bool> {
    if let Some(failure) = metadata(doc) {
        return refuse(err, failure.reason, &failure.field);
    }
    for spec in GLOBALS {
        if !check_tensor(doc, spec.name, *spec, err)? {
            return Ok(false);
        }
    }
    let mut count = GLOBALS.len();
    for layer in 0..LAYERS {
        let layer_attention: &[Spec] = if is_swa(layer) { &SWA_ATT } else { &FULL_ATT };
        let used_attention = &layer_attention[..if layer < LAYERS - SHARED_KV { 6 } else { 3 }];
        for specs in [LAYER_WEIGHTS, used_attention] {
            for spec in specs {
                let name = format!("blk.{layer}.{}", spec.name);
                if !check_tensor(doc, &name, *spec, err)? {
                    return Ok(false);
                }
                count += 1;
            }
        }
    }
    if doc.tensors.len() != count {
        writeln!(
            err,
            "Hexagon inspection refused (UnexpectedTensor): expected {count} tensors, found {}",
            doc.tensors.len()
        )?;
        return Ok(false);
    }
    Ok(true)
}

/// Upstream: `info_hexagon.zig:183  pub fn run`.
pub fn run(out: &mut dyn Write, err: &mut dyn Write, path: &str) -> u8 {
    let file = match File::open(path, Limits::default()) {
        Ok(file) => file,
        Err(problem) => {
            let reason = problem.to_string();
            let _ = refuse(err, &reason, "could not read a valid GGUF");
            return 2;
        }
    };
    match validate(file.document(), err) {
        Ok(true) => {}
        Ok(false) => return 2,
        Err(_) => return 2,
    }
    if out
        .write_all(
            b"Hexagon inspection: accepted Gemma 4 E4B IT Q4_0 text layout (GGUF)\nDevice execution: unverified\n",
        )
        .is_err()
    {
        return 2;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FixtureCase {
        Accepted,
        Architecture,
        Geometry,
        Missing,
        Extra,
        Kind,
        Shape,
        Truncated,
    }

    fn write_u8(w: &mut Vec<u8>, value: u8) {
        w.push(value);
    }

    fn write_u32(w: &mut Vec<u8>, value: u32) {
        w.extend_from_slice(&value.to_le_bytes());
    }

    fn write_u64(w: &mut Vec<u8>, value: u64) {
        w.extend_from_slice(&value.to_le_bytes());
    }

    fn write_string(w: &mut Vec<u8>, s: &str) {
        write_u64(w, s.len() as u64);
        w.extend_from_slice(s.as_bytes());
    }

    fn write_key(w: &mut Vec<u8>, s: &str, kind: MetadataKind) {
        write_string(w, s);
        write_u32(w, kind as u32);
    }

    fn write_tensor(w: &mut Vec<u8>, offset: &mut u64, name: &str, spec: Spec) {
        write_string(w, name);
        write_u32(w, spec.shape.len() as u32);
        let mut size: u64 = 1;
        for dim in spec.shape {
            write_u64(w, *dim);
            size *= *dim;
        }
        write_u32(w, spec.kind as u32);
        *offset = (*offset + 31) & !31;
        write_u64(w, *offset);
        let block = spec.kind.block();
        *offset += size / block.values as u64 * block.bytes as u64;
    }

    fn fixture(w: &mut Vec<u8>, which: FixtureCase) -> u64 {
        w.extend_from_slice(b"GGUF");
        write_u32(w, 3);
        let tensors: u64 = match which {
            FixtureCase::Missing => 665,
            FixtureCase::Extra => 667,
            _ => 666,
        };
        write_u64(w, tensors);
        write_u64(w, (4 + INTEGERS.len() + FLOATS.len()) as u64);
        write_key(w, "general.architecture", MetadataKind::String);
        write_string(
            w,
            if which == FixtureCase::Architecture {
                "gemma3"
            } else {
                "gemma4"
            },
        );
        write_key(w, "general.type", MetadataKind::String);
        write_string(w, "model");
        for (key, value) in INTEGERS {
            write_key(w, key, MetadataKind::Uint32);
            let v = if which == FixtureCase::Geometry && *key == "gemma4.block_count" {
                41u32
            } else {
                *value as u32
            };
            write_u32(w, v);
        }
        for (key, value) in FLOATS {
            write_key(w, key, MetadataKind::Float32);
            write_u32(w, value.to_bits());
        }
        write_key(w, SWA_KEY, MetadataKind::Array);
        write_u32(w, MetadataKind::Boolean as u32);
        write_u64(w, LAYERS as u64);
        for layer in 0..LAYERS {
            write_u8(w, u8::from(is_swa(layer)));
        }
        write_key(w, TOKENS_KEY, MetadataKind::Array);
        write_u32(w, MetadataKind::String as u32);
        write_u64(w, VOCAB as u64);
        w.extend(std::iter::repeat_n(0u8, VOCAB * 8));
        let mut offset: u64 = 0;
        match which {
            FixtureCase::Missing => {}
            FixtureCase::Kind => write_tensor(
                w,
                &mut offset,
                "output_norm.weight",
                Spec { name: "", kind: TensorKind::F16, shape: &[WIDTH] },
            ),
            FixtureCase::Shape => write_tensor(
                w,
                &mut offset,
                "output_norm.weight",
                Spec { name: "", kind: TensorKind::F32, shape: &[WIDTH, 1] },
            ),
            _ => write_tensor(w, &mut offset, GLOBALS[0].name, GLOBALS[0]),
        }
        for spec in &GLOBALS[1..] {
            write_tensor(w, &mut offset, spec.name, *spec);
        }
        for layer in 0..LAYERS {
            let layer_attention: &[Spec] = if is_swa(layer) { &SWA_ATT } else { &FULL_ATT };
            let used = &layer_attention[..if layer < LAYERS - SHARED_KV { 6 } else { 3 }];
            for specs in [LAYER_WEIGHTS, used] {
                for spec in specs {
                    write_tensor(
                        w,
                        &mut offset,
                        &format!("blk.{layer}.{}", spec.name),
                        *spec,
                    );
                }
            }
        }
        if which == FixtureCase::Extra {
            write_tensor(
                w,
                &mut offset,
                "extra.weight",
                Spec { name: "", kind: TensorKind::F32, shape: &[1] },
            );
        }
        offset
    }

    /// Upstream: `info_hexagon.zig:246  test "info prints family for an accepted Hexagon GGUF and names each layout refusal"`.
    #[test]
    fn info_prints_family_for_an_accepted_hexagon_gguf_and_names_each_layout_refusal() {
        let dir = std::env::temp_dir().join(format!("tf-info-hex-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("layout.gguf");
        let cases: [(FixtureCase, &str, &str); 8] = [
            (FixtureCase::Accepted, "", ""),
            (
                FixtureCase::Architecture,
                "(UnsupportedArchitecture): general.architecture",
                "",
            ),
            (
                FixtureCase::Geometry,
                "(UnsupportedGeometry): gemma4.block_count",
                "",
            ),
            (FixtureCase::Missing, "(MissingTensor): output_norm.weight", ""),
            (
                FixtureCase::Extra,
                "(UnexpectedTensor): expected 666 tensors, found 667",
                "",
            ),
            (
                FixtureCase::Kind,
                "(UnsupportedTensorKind): output_norm.weight is f16, expected f32",
                "",
            ),
            (
                FixtureCase::Shape,
                "(UnsupportedTensorShape): output_norm.weight",
                "",
            ),
            (FixtureCase::Truncated, "(TensorOutsideFile)", ""),
        ];
        for (which, want_err, _) in cases {
            let mut bytes = Vec::new();
            let payload = fixture(&mut bytes, which);
            let mut length = (bytes.len() as u64).next_multiple_of(32) + payload;
            if which == FixtureCase::Truncated {
                length -= 1;
            }
            // Sparse like upstream's setLength: the tensor payload is huge.
            {
                use std::io::Write;
                let mut f = std::fs::File::create(&path).unwrap();
                f.write_all(&bytes).unwrap();
                f.set_len(length).unwrap();
            }
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = run(&mut out, &mut err, path.to_str().unwrap());
            let accepted = which == FixtureCase::Accepted;
            assert_eq!(code, if accepted { 0 } else { 2 }, "{want_err}");
            if accepted {
                assert!(err.is_empty(), "{}", String::from_utf8_lossy(&err));
                assert!(
                    String::from_utf8_lossy(&out).contains("Device execution: unverified")
                );
            } else {
                assert!(out.is_empty(), "{}", String::from_utf8_lossy(&out));
                let text = String::from_utf8_lossy(&err);
                assert!(text.contains(want_err), "wanted {want_err:?} in {text:?}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
