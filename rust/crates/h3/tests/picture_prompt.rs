//! MiniMax-H3-Image's prompt rules against hand-worked cases, each failing
//! without its rule.
//!
//! Port of `zig/src/families/h3/picture_prompt_test.zig` (248 lines).

use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::picture::Rgb;
use tensorfold_core::picture_resample::{Filter, Kind, View};
use tensorfold_core::wyhash;

use tensorfold_h3::picture_prompt::{self as pp, Error, Tokenizer};

const MARKS: pp::Marks = pp::Marks {
    start: 151652,
    image: 151655,
    end: 151653,
};

/// One id per segment: the hash of the whole text, so a segment merged with
/// its neighbour would show (picture_prompt_test.zig:10).
struct Whole;

impl Tokenizer for Whole {
    fn encode(&mut self, text: &str) -> Result<Vec<u32>, Error> {
        Ok(vec![hash(text)])
    }
}

/// One id per byte (picture_prompt_test.zig:19).
struct Bytes;

impl Tokenizer for Bytes {
    fn encode(&mut self, text: &str) -> Result<Vec<u32>, Error> {
        Ok(text.bytes().map(u32::from).collect())
    }
}

fn hash(text: &str) -> u32 {
    wyhash::Wyhash::hash(0, text.as_bytes()) as u32
}

/// Upstream: `picture_prompt_test.zig:31  test "h3 prompt: t2i's ids are the
/// prompt's alone, every row tagged text"`.
#[test]
fn t2is_ids_are_the_prompts_alone_every_row_tagged_text() {
    let p = pp::present(&mut Bytes, MARKS, &[], "A red fox").unwrap();
    let want: Vec<u32> = "A red fox".bytes().map(u32::from).collect();
    assert_eq!(p.ids, want);
    for t in &p.tags {
        assert_eq!(*t, pp::TAG_TEXT);
    }
    assert_eq!(
        pp::present(&mut Bytes, MARKS, &[], "").err(),
        Some(Error::H3EmptyPrompt)
    );
}

/// Upstream: `picture_prompt_test.zig:40  test "h3 prompt: each reference's
/// label and the prompt tokenised alone, vision blocks between, tags 0
/// inside"`.
#[test]
fn each_references_label_and_the_prompt_tokenised_alone() {
    let p = pp::present(&mut Whole, MARKS, &[2, 3], "Put <Picture 1> on <Picture 2>").unwrap();
    let (s, i, e) = (MARKS.start, MARKS.image, MARKS.end);
    assert_eq!(
        p.ids,
        [
            hash("Picture 1: "),
            s,
            i,
            i,
            e,
            hash("Picture 2: "),
            s,
            i,
            i,
            i,
            e,
            hash("Put <Picture 1> on <Picture 2>"),
        ]
    );
    assert_eq!(p.tags, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]);
    assert_eq!(p.at, [2, 7]);
    assert_eq!(
        pp::present(&mut Whole, MARKS, &[0], "x").err(),
        Some(Error::H3BadVisionGrid)
    );
}

/// Upstream: `picture_prompt_test.zig:53  test "h3 prompt: the image pads'
/// rows, each reference's run in order"`.
#[test]
fn the_image_pads_rows_each_references_run_in_order() {
    let p = pp::present(&mut Whole, MARKS, &[2, 3], "x").unwrap();
    assert_eq!(pp::pads(&p, MARKS, &[2, 3]).unwrap(), [2, 3, 7, 8, 9]);
    assert_eq!(
        pp::pads(&p, MARKS, &[3, 3]).err(),
        Some(Error::H3BadVisionGrid)
    );
}

/// Upstream: `picture_prompt_test.zig:63  test "h3 prompt: each segment cut
/// to its first 4,096 tokens on its own"`.
#[test]
fn each_segment_cut_to_its_first_4096_tokens_on_its_own() {
    let long: Vec<u8> = (0..5000).map(|k| b'a' + (k % 26) as u8).collect();
    let text = std::str::from_utf8(&long).unwrap();
    let p = pp::present(&mut Bytes, MARKS, &[1], text).unwrap();
    let label = "Picture 1: ".len();
    assert_eq!(p.ids.len(), label + 3 + 4096);
    assert_eq!(
        p.ids[0..3],
        [u32::from(b'P'), u32::from(b'i'), u32::from(b'c')]
    );
    assert_eq!(p.ids[p.ids.len() - 1], u32::from(b'a') + 4095 % 26);
    assert_eq!(p.ids.len(), p.tags.len());
}

/// Upstream: `picture_prompt_test.zig:77  test "h3 prompt: a reference's
/// vision tokens are grid_h x grid_w / 4"`.
#[test]
fn a_references_vision_tokens_are_the_grid_over_four() {
    assert_eq!(pp::vision_tokens(64, 64).unwrap(), 1024);
    assert_eq!(pp::vision_tokens(4, 6).unwrap(), 6);
    assert_eq!(pp::vision_tokens(4, 102).unwrap(), 2 * 51);
    assert_eq!(pp::vision_tokens(3, 4).err(), Some(Error::H3BadVisionGrid));
    assert_eq!(pp::vision_tokens(0, 4).err(), Some(Error::H3BadVisionGrid));
}

/// Upstream: `picture_prompt_test.zig:85  test "h3 prompt: positions count up
/// through text and sit on a reference's merged grid"`.
#[test]
fn positions_count_up_through_text_and_sit_on_a_references_merged_grid() {
    let t2i = pp::present(&mut Bytes, MARKS, &[], "abc").unwrap();
    let flat = pp::positions(&t2i, MARKS, &[]).unwrap();
    assert_eq!(flat, [[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
    let edit = pp::present(&mut Whole, MARKS, &[6], "x").unwrap();
    let pos = pp::positions(&edit, MARKS, &[[4, 6]]).unwrap();
    // label 0, start 1, the 2 x 3 merged grid at base 2, end at 2 + max(2, 3),
    // the prompt after it
    let want = [
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [2, 2, 3],
        [2, 2, 4],
        [2, 3, 2],
        [2, 3, 3],
        [2, 3, 4],
        [5, 5, 5],
        [6, 6, 6],
    ];
    assert_eq!(pos, want);
    assert_eq!(
        pp::positions(&edit, MARKS, &[[4, 4]]).err(),
        Some(Error::H3BadVisionGrid)
    );
}

/// Upstream: `picture_prompt_test.zig:102  test "h3 prompt: rotary frequency
/// i turns by its interleaved axis' position, rounded to bf16"`.
#[test]
fn rotary_frequency_turns_by_its_interleaved_axis_position_rounded_to_bf16() {
    let pos = [[3i32, 3, 3], [5, 7, 9]];
    let mut cos = vec![0f32; 2 * 64];
    let mut sin = vec![0f32; 2 * 64];
    pp::rotary(&mut cos, &mut sin, &pos, 5e6, [24, 20, 20]);
    let at = |p: i32, i: usize, s: bool| -> f32 {
        let freq: f32 = 1.0 / 5e6f32.powf((2 * i) as f32 / 128.0);
        let angle: f64 = f64::from(p as f32 * freq);
        let v = if s { angle.sin() } else { angle.cos() } as f32;
        tensorfold_core::bf16_round::round32(v)
    };
    for (i, v) in cos[..64].iter().enumerate() {
        assert_eq!(*v, at(3, i, false), "{i}");
    }
    // frequencies 1, 4, ... take h and 2, 5, ... take w below 60; the rest,
    // and 0, 3, ..., take t
    let axis = [
        (0usize, 5i32),
        (1, 7),
        (2, 9),
        (3, 5),
        (58, 7),
        (59, 9),
        (60, 5),
        (61, 5),
        (62, 5),
        (63, 5),
    ];
    for (i, p) in axis {
        assert_eq!(cos[64 + i], at(p, i, false), "{i}");
        assert_eq!(sin[64 + i], at(p, i, true), "{i}");
    }
    assert!(cos[64 + 1] != at(5, 1, false));
    for v in cos {
        assert_eq!(v, tensorfold_core::bf16_round::round32(v));
    }
}

/// Upstream: `picture_prompt_test.zig:128  test "h3 prompt: the Qwen bound
/// keeps a 1,024 short edge and snaps scaled sides to 32, ties to even"`.
#[test]
fn the_qwen_bound_keeps_a_1024_short_edge_and_snaps_scaled_sides() {
    use pp::Size;
    assert_eq!(
        pp::qwen_bound(512, 768).unwrap(),
        Size {
            width: 1024,
            height: 1536
        }
    );
    assert_eq!(
        pp::qwen_bound(2048, 1536).unwrap(),
        Size {
            width: 1376,
            height: 1024
        }
    );
    assert_eq!(
        pp::qwen_bound(1024, 1050).unwrap(),
        Size {
            width: 1024,
            height: 1050
        }
    );
    // 2080 x 0.5 = 1040 = 32 x 32.5 rounds down to even; 2144 x 0.5 = 33.5 x 32
    // rounds up to even
    assert_eq!(
        pp::qwen_bound(2048, 2080).unwrap(),
        Size {
            width: 1024,
            height: 1024
        }
    );
    assert_eq!(
        pp::qwen_bound(2144, 2048).unwrap(),
        Size {
            width: 1088,
            height: 1024
        }
    );
    assert_eq!(
        pp::qwen_bound(31, 1024).err(),
        Some(tensorfold_h3::qwen_copy::Error::H3ReferenceTooSmall)
    );
    // the processor's smart resize then snaps a kept odd side: 1050 to 1056
    assert_eq!(
        pp::qwen_processed(
            Size {
                width: 1024,
                height: 1050
            },
            65536,
            16777216
        )
        .unwrap(),
        Size {
            width: 1024,
            height: 1056
        }
    );
    assert_eq!(
        pp::qwen_processed(
            Size {
                width: 1376,
                height: 1024
            },
            65536,
            16777216
        )
        .unwrap(),
        Size {
            width: 1376,
            height: 1024
        }
    );
}

/// Upstream: `picture_prompt_test.zig:142  test "h3 prompt: the Qwen copy
/// keeps a 1,024 short edge's pixels and resamples others with Pillow's
/// LANCZOS"`.
#[test]
fn the_qwen_copy_keeps_a_1024_short_edges_pixels_and_resamples_others() {
    let mut r = Random::new(31);
    let kept_px: Vec<u8> = (0..1024 * 1040 * 3).map(|_| r.u8()).collect();
    let kept = pp::qwen_copy(&Rgb {
        width: 1040,
        height: 1024,
        pixels: kept_px.clone(),
    })
    .unwrap();
    assert_eq!(kept.width, 1040);
    assert_eq!(kept.pixels, kept_px);
    let small: Vec<u8> = (0..40 * 48 * 3).map(|_| r.u8()).collect();
    let grown = pp::qwen_copy(&Rgb {
        width: 40,
        height: 48,
        pixels: small.clone(),
    })
    .unwrap();
    assert_eq!(
        pp::Size {
            width: grown.width,
            height: grown.height
        },
        pp::Size {
            width: 1024,
            height: 1216
        }
    );
    let view = View::of(&small, 40, 48);
    let lanczos = tensorfold_core::picture_resample::resize_with(
        Kind::Pillow,
        Filter::Lanczos,
        view,
        1024,
        1216,
    );
    let cubic = tensorfold_core::picture_resample::resize_with(
        Kind::Pillow,
        Filter::Bicubic,
        view,
        1024,
        1216,
    );
    assert_eq!(lanczos, grown.pixels);
    assert!(cubic != grown.pixels);
}

const ENCODER_CONFIG: &str = "{\"model_type\": \"qwen3_vl\", \"image_token_id\": 151655, \"vision_start_token_id\": 151652, \"vision_end_token_id\": 151653,\n \"text_config\": {\"attention_bias\": false, \"head_dim\": 128, \"hidden_act\": \"silu\", \"hidden_size\": 5120,\n  \"intermediate_size\": 25600, \"num_attention_heads\": 64, \"num_hidden_layers\": 64, \"num_key_value_heads\": 8,\n  \"rms_norm_eps\": 1e-06, \"rope_scaling\": {\"mrope_interleaved\": true, \"mrope_section\": [24, 20, 20],\n  \"rope_type\": \"default\"}, \"rope_theta\": 5000000, \"vocab_size\": 151936},\n \"vision_config\": {\"out_hidden_size\": 5120, \"patch_size\": 16, \"spatial_merge_size\": 2, \"temporal_patch_size\": 2}}";

/// A config change refused (picture_prompt_test.zig:176).
fn refused(want: Error, json: &str, from: &str, to: &str, check: impl Fn(&str) -> Option<Error>) {
    let changed = json.replace(from, to);
    assert_ne!(changed, json);
    assert_eq!(check(&changed), Some(want), "{from} -> {to}");
}

/// Upstream: `picture_prompt_test.zig:185  test "h3 prompt: only the
/// released Qwen3-VL text encoder's config passes"`.
#[test]
fn only_the_released_qwen3_vl_text_encoders_config_passes() {
    let e = pp::check_encoder(ENCODER_CONFIG).unwrap();
    assert_eq!(e.text, pp::RELEASED_TEXT);
    assert_eq!(e.marks, MARKS);
    let no = Error::H3UnsupportedPromptModel;
    for (from, to) in [
        ("\"qwen3_vl\"", "\"qwen3_5\""),
        ("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 4"),
        ("1e-06", "1e-05"),
        ("5000000", "1000000"),
        ("[24, 20, 20]", "[16, 24, 24]"),
        (
            "\"mrope_interleaved\": true",
            "\"mrope_interleaved\": false",
        ),
        ("\"attention_bias\": false", "\"attention_bias\": true"),
        ("\"spatial_merge_size\": 2", "\"spatial_merge_size\": 4"),
    ] {
        refused(no, ENCODER_CONFIG, from, to, |j| pp::check_encoder(j).err());
    }
    refused(
        Error::H3BadPromptConfig,
        ENCODER_CONFIG,
        "\"image_token_id\"",
        "\"video_token_id\"",
        |j| pp::check_encoder(j).err(),
    );
}

const TRANSFORMER_CONFIG: &str = "{\"hidden_size\": 5376, \"num_layers\": 50, \"token_refiner_num_layers\": 2, \"num_attention_heads\": 56,\n \"attention_head_dim\": 128, \"ffn_hidden_size\": 14336, \"text_dim\": 5120, \"norm_eps\": 1e-05,\n \"qk_norm_eps\": 1e-05, \"final_norm_eps\": 1e-05, \"audio_enabled\": false}";

/// Upstream: `picture_prompt_test.zig:212  test "h3 prompt: the transformer's
/// text front end at the released geometry, its epsilons read"`.
#[test]
fn the_transformers_text_front_end_at_the_released_geometry() {
    assert_eq!(
        pp::check_refiner(TRANSFORMER_CONFIG).unwrap(),
        pp::RELEASED_REFINER
    );
    let other = TRANSFORMER_CONFIG.replace("\"qk_norm_eps\": 1e-05", "\"qk_norm_eps\": 1e-06");
    assert_eq!(pp::check_refiner(&other).unwrap().qk_eps, 1e-6);
    let no = Error::H3UnsupportedPromptModel;
    for (from, to) in [
        ("\"text_dim\": 5120", "\"text_dim\": 4096"),
        (
            "\"token_refiner_num_layers\": 2",
            "\"token_refiner_num_layers\": 3",
        ),
        ("\"ffn_hidden_size\": 14336", "\"ffn_hidden_size\": 14335"),
    ] {
        refused(no, TRANSFORMER_CONFIG, from, to, |j| {
            pp::check_refiner(j).err()
        });
    }
    refused(
        Error::H3BadPromptConfig,
        TRANSFORMER_CONFIG,
        "\"final_norm_eps\": 1e-05",
        "\"final_norm_eps\": 0",
        |j| pp::check_refiner(j).err(),
    );
}

/// Upstream: `picture_prompt_test.zig:228  test "h3 prompt: the text model's
/// tensor prefix, the vision tower's names left out"`.
#[test]
fn the_text_models_tensor_prefix_leaves_the_vision_tower_out() {
    let names = [
        "model.visual.blocks.0.norm1.weight",
        "model.visual.layers.0.input_layernorm.weight",
        "lm_head.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.1.input_layernorm.weight",
    ];
    assert_eq!(pp::text_prefix(&names).unwrap(), "model.language_model.");
    assert_eq!(
        pp::text_prefix(&["layers.0.input_layernorm.weight"]).unwrap(),
        ""
    );
    assert_eq!(
        pp::text_prefix(&names[..3]).err(),
        Some(Error::H3NoTextModel)
    );
    assert_eq!(
        pp::text_prefix(&[
            "a.layers.0.input_layernorm.weight",
            "b.layers.0.input_layernorm.weight"
        ])
        .err(),
        Some(Error::H3AmbiguousTextModel)
    );
}

/// Upstream: `picture_prompt_test.zig:236  test "h3 prompt: the tensor tables
/// follow their structs' fields, at the released shapes"`.
#[test]
fn the_tensor_tables_follow_their_structs_fields_at_the_released_shapes() {
    let layer = pp::layer_tensors(pp::RELEASED_TEXT);
    for (f, t) in [
        "norm1", "norm2", "q", "k", "v", "o", "q_norm", "k_norm", "gate", "up", "down",
    ]
    .iter()
    .zip(&layer)
    {
        assert_eq!(*f, t.0);
    }
    let block = pp::block_tensors(pp::RELEASED_REFINER);
    for (f, t) in [
        "norm1", "norm2", "qkv", "q_norm", "k_norm", "out", "fc1", "fc2",
    ]
    .iter()
    .zip(&block)
    {
        assert_eq!(*f, t.0);
    }
    assert_eq!(layer[2].2, [8192, 5120]);
    assert_eq!(layer[3].2, [1024, 5120]);
    assert_eq!(layer[10].2, [5120, 25600]);
    assert_eq!(block[2].2, [21504, 5376]);
    assert_eq!(block[5].2, [5376, 7168]);
    assert_eq!(block[6].2, [28672, 5376]);
    assert_eq!(pp::front_tensors(pp::RELEASED_REFINER)[0].2, [5376, 5120]);
}
