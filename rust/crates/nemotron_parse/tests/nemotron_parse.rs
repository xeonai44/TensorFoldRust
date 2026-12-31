//! Device-free Nemotron Parse host tests mirroring `zig/src/families/nemotron_parse/host_test.zig`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use tensorfold_core::picture::Rgb;
use tensorfold_nemotron_parse::checkpoint;
use tensorfold_nemotron_parse::config::{self, Error as ConfigError};
use tensorfold_nemotron_parse::media::{self, Error as MediaError, Image};
use tensorfold_nemotron_parse::processor::{self, Error as ProcError, Geometry, Size};
use tensorfold_nemotron_parse::schema::{self, Entry, Error as SchemaError, Sink};
use tensorfold_safetensors::dtype::DType;

const VALID: &str = r#"{"model_type":"nemotron_parse","legacy_causal_vision_prefix":true,"tie_word_embeddings":true,
"navit_position_embedding_mode":"content_normalized_2d_interpolate","navit_coordinate_frame":"content_normalized",
"navit_packing":true,"max_sequence_length":16384,"num_extra_heads":1,"vision_spatial_dim":1152,
"vision_summary_dim":2304,"decoder_start_token_id":2,"eos_token_id":2,"pad_token_id":1,
"decoder":{"model_type":"nemotron_parse_text","activation_function":"gelu","scale_embedding":true,
"tie_word_embeddings":true,"causal_vision_prefix":true,"add_cross_attention":false,
"d_model":1024,"decoder_layers":10,"decoder_ffn_dim":4096,"vocab_size":72512,
"decoder_attention_heads":16,"self_attention_kv_heads":8,"cross_attention_kv_heads":0},
"encoder":{"version":"c-radio_v4-so400m","patch_size":16,"max_resolution":2048,
"args":{"model":"vit_so400m_patch16_224","cpe_max_size":2048,"register_multiple":10}}}"#;

fn replace(text: &str, old: &str, new: &str) -> String {
    let at = text.find(old).expect("MissingTestField");
    format!("{}{}{}", &text[..at], new, &text[at + old.len()..])
}

#[test]
fn parse_config_accepts_its_graph_and_refuses_wrong_arithmetic_and_conflicting_aliases() {
    config::validate(VALID).unwrap();
    for (from, to) in [
        ("\"d_model\":1024", "\"d_model\":2048"),
        ("\"self_attention_kv_heads\":8", "\"self_attention_kv_heads\":16"),
        ("\"gelu\"", "\"gelu_new\""),
        ("\"scale_embedding\":true", "\"scale_embedding\":false"),
        ("\"max_sequence_length\":16384", "\"max_sequence_length\":32768"),
        ("\"num_extra_heads\":1", "\"num_extra_heads\":0"),
        ("\"model_type\":\"nemotron_parse\"", "\"model_type\":\"nemotron_h\""),
        ("\"pad_token_id\":1", "\"pad_token_id\":1,\"hidden_size\":2048"),
        ("\"pad_token_id\":1", "\"pad_token_id\":1,\"quantization\":{}"),
    ] {
        let bad = replace(VALID, from, to);
        assert_eq!(
            config::validate(&bad),
            Err(ConfigError::UnsupportedParseConfig),
            "{from} -> {to}"
        );
    }
    assert_eq!(config::validate("[]"), Err(ConfigError::BadParseConfig));
}

struct Collector(BTreeMap<String, Entry>);

impl Sink for Collector {
    fn tensor(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), SchemaError> {
        self.0.insert(
            name.to_string(),
            Entry {
                dtype,
                shape: shape.to_vec(),
            },
        );
        Ok(())
    }
}

#[test]
fn parse_tensor_admission_rejects_missing_wrong_shape_mixed_dtype_and_extra_tensors() {
    let mut fixture = Collector(BTreeMap::new());
    schema::each(&mut fixture).unwrap();
    schema::validate(&fixture.0).unwrap();
    assert_eq!(fixture.0.len(), 510);
    let name = "encoder.conv2.weight";
    let original = fixture.0.get(name).unwrap().clone();
    fixture.0.get_mut(name).unwrap().shape[3] = 2;
    assert_eq!(schema::validate(&fixture.0), Err(SchemaError::BadParseTensor));
    *fixture.0.get_mut(name).unwrap() = original.clone();
    fixture.0.get_mut(name).unwrap().dtype = DType::BF16;
    assert_eq!(schema::validate(&fixture.0), Err(SchemaError::BadParseTensor));
    *fixture.0.get_mut(name).unwrap() = original;
    fixture.0.insert(
        "decoder.embed_positions.weight".into(),
        Entry {
            dtype: DType::F32,
            shape: vec![16384, 1024],
        },
    );
    assert_eq!(schema::validate(&fixture.0), Err(SchemaError::UnexpectedParseTensor));
    fixture.0.remove("decoder.embed_positions.weight");
    fixture.0.remove(name);
    assert_eq!(schema::validate(&fixture.0), Err(SchemaError::MissingParseTensor));
}

#[test]
fn parse_geometry_keeps_small_pages_and_counts_prefix_slots_and_context_edges() {
    let small = processor::geometry(17, 65).unwrap();
    assert_eq!(small.content, Size { h: 17, w: 65 });
    assert_eq!(small.padded, Size { h: 32, w: 128 });
    assert_eq!(small.tokens(), 5);
    let large = processor::geometry(4096, 3328).unwrap();
    assert_eq!(large.content, Size { h: 2048, w: 1664 });
    assert_eq!(large.tokens(), 3329);
    large.fits(config::CONTEXT as usize - 3329, config::CONTEXT as usize).unwrap();
    assert_eq!(
        large.fits(config::CONTEXT as usize - 3328, config::CONTEXT as usize),
        Err(ProcError::ContextExceeded)
    );
    assert_eq!(large.fits(1, 3329), Err(ProcError::ContextExceeded));
    assert_eq!(processor::geometry(0, 7), Err(ProcError::Invalid));
    assert_eq!(processor::geometry(8192, 1), Err(ProcError::ImageTooSmall));
}

#[test]
fn parse_patches_preserve_channel_row_column_order_and_white_padding() {
    let mut pixels = vec![0u8; 17 * 65 * 3];
    for (i, v) in pixels.iter_mut().enumerate() {
        *v = (i * 37) as u8;
    }
    let p = processor::prepare_rgb(&Rgb {
        height: 17,
        width: 65,
        pixels: pixels.clone(),
    })
    .unwrap();
    assert_eq!(p.pixels.len(), 16 * 768);
    assert_eq!(
        (pixels[3] as f32 / 255.0 - config::MEAN[0]) / config::DEVIATION[0],
        p.pixels[1]
    );
    assert_eq!(
        (pixels[1] as f32 / 255.0 - config::MEAN[1]) / config::DEVIATION[1],
        p.pixels[256]
    );
    let pad = 7 * 768 + 256 + 15;
    assert_eq!((1.0 - config::MEAN[1]) / config::DEVIATION[1], p.pixels[pad]);
    assert_eq!(
        processor::prepare_rgb(&Rgb {
            height: 17,
            width: 65,
            pixels: pixels[..3].to_vec()
        }),
        Err(ProcError::BadPixels)
    );
}

#[test]
fn parse_processor_matches_independent_pillow_and_numpy_fingerprints() {
    for cell in serde_json::from_str::<serde_json::Value>(include_str!(
        "../fixtures/processor.json"
    ))
    .unwrap()["cases"]
        .as_array()
        .unwrap()
    {
        let height = cell["height"].as_u64().unwrap() as usize;
        let width = cell["width"].as_u64().unwrap() as usize;
        let mut pixels = vec![0u8; height * width * 3];
        for y in 0..height {
            for x in 0..width {
                for ch in 0..3 {
                    pixels[(y * width + x) * 3 + ch] = (y * 17 + x * 29 + ch * 83) as u8;
                }
            }
        }
        let p = processor::prepare_rgb(&Rgb {
            height,
            width,
            pixels,
        })
        .unwrap();
        assert_eq!(
            p.geometry.content,
            Size {
                h: cell["content_h"].as_u64().unwrap() as usize,
                w: cell["content_w"].as_u64().unwrap() as usize
            }
        );
        assert_eq!(
            p.geometry.padded,
            Size {
                h: cell["padded_h"].as_u64().unwrap() as usize,
                w: cell["padded_w"].as_u64().unwrap() as usize
            }
        );
        assert_eq!(p.geometry.tokens(), cell["tokens"].as_u64().unwrap() as usize);
        let mut h = Sha256::new();
        for v in &p.pixels {
            h.update(v.to_bits().to_le_bytes());
        }
        let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(got, cell["sha256"].as_str().unwrap(), "{height}x{width}");
    }
}

#[test]
fn parse_processor_config_rejects_an_effective_canvas_conflicting_with_size_metadata() {
    let text = r#"{"navit_packing":true,"do_normalize":true,"do_rescale":true,
"navit_padding_mode":"top_left_white","navit_coordinate_frame":"content_normalized",
"size":{"height":2048,"width":1664},"final_size":[2048,1664],
"image_mean":[0.48145466,0.4578275,0.40821073],"image_std":[0.26862954,0.26130258,0.27577711],
"rescale_factor":0.00392156862745098}"#;
    config::validate_processor(text).unwrap();
    for (from, to) in [
        ("[2048,1664]", "[512,512]"),
        ("top_left_white", "center_white"),
        ("0.48145466", "0.5"),
        ("0.00392156862745098", "1.0"),
    ] {
        let bad = replace(text, from, to);
        assert_eq!(
            config::validate_processor(&bad),
            Err(ConfigError::UnsupportedParseConfig),
            "{from} -> {to}"
        );
    }
}

#[test]
fn parse_image_identity_includes_content_dimensions_when_padded_pixels_are_equal() {
    let p = processor::prepare_rgb(&Rgb {
        height: 17,
        width: 65,
        pixels: vec![255; 17 * 65 * 3],
    })
    .unwrap();
    let q = processor::prepare_rgb(&Rgb {
        height: 18,
        width: 66,
        pixels: vec![255; 18 * 66 * 3],
    })
    .unwrap();
    assert_eq!(p.pixels, q.pixels);
    assert_ne!(p.hash, q.hash);
    assert_eq!(processor::geometry(usize::MAX, 7), Err(ProcError::Oversized));
}

#[test]
fn parse_media_admission_preserves_unpadded_content_and_refuses_malformed_visual_prefixes() {
    let pixels = vec![0.0f32; 2 * 8 * 768];
    let mut image = Image {
        pixels: &pixels,
        gh: 2,
        gw: 8,
        at: 0,
        tokens: 5,
        content_size: Some([17, 65]),
    };
    let valid = media::geometry(image).unwrap();
    assert_eq!(valid.content, Size { h: 17, w: 65 });
    image.at = 1;
    assert_eq!(media::geometry(image), Err(MediaError::ParseImageMustBePrefix));
    image.at = 0;
    image.content_size = None;
    assert_eq!(media::geometry(image), Err(MediaError::ParseContentSizeRequired));
    for bad in [[0, 65], [33, 65], [17, 129], [17, 64]] {
        image.content_size = Some(bad);
        assert_eq!(media::geometry(image), Err(MediaError::BadParseImage), "{bad:?}");
    }
    image.content_size = Some([17, 65]);
    image.tokens = 4;
    assert_eq!(media::geometry(image), Err(MediaError::BadParseImage));
    image.tokens = 5;
    image.pixels = &pixels[..3];
    assert_eq!(media::geometry(image), Err(MediaError::BadParseImage));
    image.pixels = &pixels;
    image.gw = 7;
    assert_eq!(media::geometry(image), Err(MediaError::BadParseImage));
}

#[allow(dead_code)]
fn _geometry(_: Geometry) {}

const PROCESSOR: &str = r#"{"navit_packing":true,"do_normalize":true,"do_rescale":true,
"navit_padding_mode":"top_left_white","navit_coordinate_frame":"content_normalized",
"size":{"height":2048,"width":1664},"final_size":[2048,1664],
"image_mean":[0.48145466,0.4578275,0.40821073],"image_std":[0.26862954,0.26130258,0.27577711],
"rescale_factor":0.00392156862745098}"#;

fn temp_parse_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("tf-parse-{name}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build a header-only/sparse safetensors checkpoint with the full 510-tensor
/// schema and the given `summary_idxs` pair.
fn write_parse_checkpoint(dir: &std::path::Path, summary: [i64; 2]) {
    fs::write(dir.join("config.json"), VALID).unwrap();
    fs::write(dir.join("preprocessor_config.json"), PROCESSOR).unwrap();
    let mut emitter = schema::Emitter::default();
    schema::each(&mut emitter).unwrap();
    let summary_name = format!("{}summary_idxs", schema::RADIO);
    let mut offsets: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut at = 16usize;
    offsets.insert(summary_name.clone(), (0, 16));
    for t in &emitter.tensors {
        if t.name == summary_name {
            continue;
        }
        let mut n = t.dtype.size();
        for &d in &t.shape {
            n *= d;
        }
        offsets.insert(t.name.clone(), (at, at + n));
        at += n;
    }
    let mut header = serde_json::Map::new();
    for t in &emitter.tensors {
        let (start, end) = offsets[&t.name];
        let mut o = serde_json::Map::new();
        o.insert("dtype".into(), t.dtype.as_str().into());
        o.insert(
            "shape".into(),
            serde_json::Value::Array(t.shape.iter().map(|&d| d.into()).collect()),
        );
        o.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![start.into(), end.into()]),
        );
        header.insert(t.name.clone(), serde_json::Value::Object(o));
    }
    let text = serde_json::Value::Object(header).to_string();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(text.as_bytes());
    let data_start = bytes.len();
    for v in summary {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let path = dir.join("model.safetensors");
    fs::write(&path, &bytes).unwrap();
    let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len((data_start + at) as u64).unwrap();
}

/// Mirrors `host_test.zig:61`-style schema + summary admission for a synthetic
/// 510-tensor checkpoint; upstream `checkpoint.zig:11` has no inline walk.
#[test]
fn parse_checkpoint_open_checks_schema_summary_and_lookups() {
    let dir = temp_parse_dir("open");
    write_parse_checkpoint(&dir, [0, 1]);
    let ck = checkpoint::Checkpoint::open(&dir).unwrap();
    assert_eq!(ck.names().len(), 510);
    assert_eq!(ck.dir(), dir.as_path());
    let embed = ck.get("decoder.embed_tokens.weight").unwrap();
    assert_eq!(embed.dtype, DType::F32);
    assert_eq!(embed.shape, vec![config::VOCAB, config::HIDDEN as usize]);
    let entry = ck.entry("decoder.embed_tokens.weight").unwrap();
    assert_eq!(
        entry.end - entry.start,
        4 * config::VOCAB * config::HIDDEN as usize
    );
    assert!(matches!(
        ck.get("missing"),
        Err(checkpoint::Error::MissingParseTensor)
    ));
    fs::remove_dir_all(&dir).unwrap();
}

/// Port-added: `summary_idxs` must read `[0, 1]`, and a swapped order is
/// refused with `BadParseSummary` before any use.
#[test]
fn parse_checkpoint_refuses_reordered_summary_indices() {
    let dir = temp_parse_dir("summary");
    write_parse_checkpoint(&dir, [1, 0]);
    assert!(matches!(
        checkpoint::Checkpoint::open(&dir),
        Err(checkpoint::Error::BadParseSummary)
    ));
    // Rewrite the pair in place to the admitted [0, 1] and reopen.
    let meta = tensorfold_safetensors::safetensors::Metadata::read(&dir.join("model.safetensors"))
        .unwrap();
    let entry = &meta.names[&format!("{}summary_idxs", schema::RADIO)];
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.join("model.safetensors"))
        .unwrap();
    file.seek(SeekFrom::Start((meta.data + entry.start) as u64))
        .unwrap();
    file.write_all(&0i64.to_le_bytes()).unwrap();
    file.write_all(&1i64.to_le_bytes()).unwrap();
    let mut bytes = [0u8; 16];
    file.seek(SeekFrom::Start((meta.data + entry.start) as u64))
        .unwrap();
    file.read_exact(&mut bytes).unwrap();
    assert!(checkpoint::Checkpoint::open(&dir).is_ok());
    fs::remove_dir_all(&dir).unwrap();
}

/// Mirrors `host_test.zig:82`: the real checkpoint (when `TF_PARSE_DIR` is
/// set) validates all 510 tensors without GPU initialization.
#[test]
fn parse_real_checkpoint_validates_all_510_tensors_without_gpu_initialization() {
    let Ok(dir) = std::env::var("TF_PARSE_DIR") else {
        return;
    };
    let ck = checkpoint::Checkpoint::open(std::path::Path::new(&dir)).unwrap();
    assert_eq!(ck.names().len(), 510);
    let embed = ck.get("decoder.embed_tokens.weight").unwrap();
    assert_eq!(embed.dtype, DType::F32);
    assert_eq!(embed.shape, vec![config::VOCAB, config::HIDDEN as usize]);
    let st = ck.entry("decoder.embed_tokens.weight").unwrap();
    assert_eq!(
        st.end - st.start,
        4 * config::VOCAB * config::HIDDEN as usize
    );
}
