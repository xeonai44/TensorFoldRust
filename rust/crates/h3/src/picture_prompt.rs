//! MiniMax-H3-Image's prompt rules on the host: the encoder's ids, tags and
//! positions, references' sizes, configs.
//!
//! Port of `zig/src/families/h3/picture_prompt.zig` (295 lines).

use serde_json::{Map, Value};
use tensorfold_core::bf16_round;
use tensorfold_core::qwen_vl_rope as rope;

pub use crate::qwen_copy::{
    MERGE, QWEN_EDGE, QWEN_FACTOR, Size, qwen_bound, qwen_copy, qwen_processed,
};

/// Each text segment (a reference's label, the prompt) is cut to its first
/// this many tokens on its own (picture_prompt.zig:7).
pub const SEGMENT_TOKENS: usize = 4096;
/// The transformer reads the hidden state leaving the encoder's decoder layer
/// index 49: 50 layers are run (picture_prompt.zig:9).
pub const ENCODER_LAYERS: usize = 50;
pub const HEAD_DIM: usize = 128;
/// Each row's tag selects its AdaLN group in the transformer: vision-block
/// rows 0, all other text rows 1 (picture_prompt.zig:20).
pub const TAG_VISUAL: i32 = 0;
pub const TAG_TEXT: i32 = 1;

/// The prompt rules' refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3BadVisionGrid,
    H3PromptTooLong,
    H3EmptyPrompt,
    H3BadPromptConfig,
    H3UnsupportedPromptModel,
    H3NoTextModel,
    H3AmbiguousTextModel,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3BadVisionGrid => "H3BadVisionGrid",
            Error::H3PromptTooLong => "H3PromptTooLong",
            Error::H3EmptyPrompt => "H3EmptyPrompt",
            Error::H3BadPromptConfig => "H3BadPromptConfig",
            Error::H3UnsupportedPromptModel => "H3UnsupportedPromptModel",
            Error::H3NoTextModel => "H3NoTextModel",
            Error::H3AmbiguousTextModel => "H3AmbiguousTextModel",
        })
    }
}

impl std::error::Error for Error {}

/// The encoder's text model as run: `layers` of its decoder layers (50 of the
/// released 64), heads of 128 (picture_prompt.zig:24).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Text {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub layers: usize,
    pub eps: f32,
    pub theta: f32,
    /// Interleaved M-RoPE's frequencies per axis (t, h, w).
    pub sections: [u32; 3],
}

/// The released Qwen3-VL text geometry (picture_prompt.zig:37).
pub const RELEASED_TEXT: Text = Text {
    hidden: 5120,
    heads: 64,
    kv_heads: 8,
    ffn: 25600,
    vocab: 151936,
    layers: ENCODER_LAYERS,
    eps: 1e-6,
    theta: 5e6,
    sections: [24, 20, 20],
};

/// The transformer's text front end: condition_proj `text` to `hidden` wide,
/// then refiner blocks of `heads` x 128 (picture_prompt.zig:40).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refiner {
    pub text: usize,
    pub hidden: usize,
    pub heads: usize,
    pub mlp: usize,
    pub blocks: usize,
    pub eps: f32,
    pub qk_eps: f32,
    pub final_eps: f32,
}

/// The released refiner geometry (picture_prompt.zig:51).
pub const RELEASED_REFINER: Refiner = Refiner {
    text: 5120,
    hidden: 5376,
    heads: 56,
    mlp: 14336,
    blocks: 2,
    eps: 1e-5,
    qk_eps: 1e-5,
    final_eps: 1e-5,
};

/// The vision block's tokens: `vision_start_token_id`, `image_token_id` and
/// `vision_end_token_id` (picture_prompt.zig:54).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Marks {
    pub start: u32,
    pub image: u32,
    pub end: u32,
}

/// The encoder's input: the ids, each id's tag, and where each reference's
/// image-pad run starts (picture_prompt.zig:57).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Presentation {
    pub ids: Vec<u32>,
    pub tags: Vec<i32>,
    pub at: Vec<u32>,
}

/// The merged vision tokens of a reference whose patch grid is `gh` x `gw`:
/// one per 2 x 2 patches (picture_prompt.zig:70).
///
/// # Errors
/// [`Error::H3BadVisionGrid`] for an empty or unmerged grid.
pub fn vision_tokens(gh: usize, gw: usize) -> Result<usize, Error> {
    if gh == 0 || gw == 0 || gh % MERGE != 0 || gw % MERGE != 0 {
        return Err(Error::H3BadVisionGrid);
    }
    Ok(gh / MERGE * (gw / MERGE))
}

/// The encoder's tokenizer: text to ids (upstream's `tok.encode`).
pub trait Tokenizer {
    /// # Errors
    /// The tokenizer's refusal.
    fn encode(&mut self, text: &str) -> Result<Vec<u32>, Error>;
}

/// `tok`'s ids of each segment on its own, cut to 4,096: per reference
/// `Picture i: ` and its vision block, the prompt (picture_prompt.zig:76).
///
/// # Errors
/// A zero reference count, an empty prompt, a too-long one, or the
/// tokenizer's refusal.
pub fn present(
    tok: &mut dyn Tokenizer,
    marks: Marks,
    references: &[usize],
    prompt: &str,
) -> Result<Presentation, Error> {
    let mut ids: Vec<u32> = Vec::new();
    let mut tags: Vec<i32> = Vec::new();
    let mut at = vec![0u32; references.len()];
    for (i, n) in references.iter().enumerate() {
        if *n == 0 {
            return Err(Error::H3BadVisionGrid);
        }
        segment(tok, &format!("Picture {}: ", i + 1), &mut ids, &mut tags)?;
        ids.push(marks.start);
        at[i] = u32::try_from(ids.len()).map_err(|_| Error::H3PromptTooLong)?;
        ids.extend(std::iter::repeat_n(marks.image, *n));
        ids.push(marks.end);
        tags.extend(std::iter::repeat_n(TAG_VISUAL, n + 2));
    }
    segment(tok, prompt, &mut ids, &mut tags)?;
    if ids.is_empty() {
        return Err(Error::H3EmptyPrompt);
    }
    if ids.len() > u32::MAX as usize {
        return Err(Error::H3PromptTooLong);
    }
    Ok(Presentation { ids, tags, at })
}

/// One segment's ids and text tags, cut to [`SEGMENT_TOKENS`]
/// (picture_prompt.zig:101).
fn segment(
    tok: &mut dyn Tokenizer,
    text: &str,
    ids: &mut Vec<u32>,
    tags: &mut Vec<i32>,
) -> Result<(), Error> {
    let all = tok.encode(text)?;
    let kept = &all[..all.len().min(SEGMENT_TOKENS)];
    ids.extend_from_slice(kept);
    tags.extend(std::iter::repeat_n(TAG_TEXT, kept.len()));
    Ok(())
}

/// The image pads' rows of `p`, whose references hold `counts` vision tokens
/// each, checked against its ids (picture_prompt.zig:110).
///
/// # Errors
/// [`Error::H3BadVisionGrid`] for a count list of another length or an id
/// that is not an image pad.
pub fn pads(p: &Presentation, marks: Marks, counts: &[usize]) -> Result<Vec<u32>, Error> {
    if counts.len() != p.at.len() {
        return Err(Error::H3BadVisionGrid);
    }
    let n: usize = counts.iter().sum();
    let mut out = vec![0u32; n];
    let mut k: usize = 0;
    for (at, c) in p.at.iter().zip(counts) {
        for j in 0..*c {
            let row = *at as usize + j;
            if row >= p.ids.len() || p.ids[row] != marks.image {
                return Err(Error::H3BadVisionGrid);
            }
            out[k] = row as u32;
            k += 1;
        }
    }
    Ok(out)
}

/// Each row's (t, h, w): text counts up; a reference's pads sit at its grid;
/// text resumes past the larger side (picture_prompt.zig:127).
///
/// # Errors
/// [`Error::H3BadVisionGrid`] for a grid list of another length, too many
/// images, or a placeholder refusal.
pub fn positions(
    p: &Presentation,
    marks: Marks,
    grids: &[[u32; 2]],
) -> Result<Vec<[i32; 3]>, Error> {
    if grids.len() != p.at.len() || grids.len() > rope::MAX_IMAGES {
        return Err(Error::H3BadVisionGrid);
    }
    let images: Vec<rope::Image> = grids
        .iter()
        .zip(&p.at)
        .map(|(g, at)| {
            Ok(rope::Image {
                at: *at,
                gh: g[0],
                gw: g[1],
                tokens: vision_tokens(g[0] as usize, g[1] as usize)? as u32,
            })
        })
        .collect::<Result<_, Error>>()?;
    let layout = rope::Layout::init(
        &p.ids,
        &images,
        rope::Ids {
            start: marks.start,
            image: marks.image,
            end: marks.end,
        },
        MERGE as u32,
    )
    .map_err(|_| Error::H3BadVisionGrid)?;
    Ok((0..p.ids.len() as u32)
        .map(|i| layout.position(i))
        .collect())
}

/// The encoder's rotary tables [rows, 64]: frequency i at its interleaved
/// axis' position, fp32 angles, bf16 cos, sin (picture_prompt.zig:138).
pub fn rotary(cos: &mut [f32], sin: &mut [f32], pos: &[[i32; 3]], theta: f32, sections: [u32; 3]) {
    let half = HEAD_DIM / 2;
    assert!(
        cos.len() == pos.len() * half && sin.len() == cos.len(),
        "rotary tables are rows x 64"
    );
    for i in 0..half {
        let exponent: f32 = (2 * i) as f32 / HEAD_DIM as f32;
        let freq: f32 = 1.0 / theta.powf(exponent);
        let axis = rope::axis(i as u32, sections) as usize;
        for (r, p) in pos.iter().enumerate() {
            let angle: f32 = p[axis] as f32 * freq;
            cos[r * half + i] = bf16_round::round32(f64::from(angle).cos() as f32);
            sin[r * half + i] = bf16_round::round32(f64::from(angle).sin() as f32);
        }
    }
}

/// One required object field (picture_prompt.zig:153).
fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::H3BadPromptConfig)
}

/// One required object field as an object (picture_prompt.zig:160).
fn object<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Map<String, Value>, Error> {
    field(o, key)?.as_object().ok_or(Error::H3BadPromptConfig)
}

/// One required integer field (picture_prompt.zig:165).
fn integer(o: &Map<String, Value>, key: &str) -> Result<i64, Error> {
    field(o, key)?.as_i64().ok_or(Error::H3BadPromptConfig)
}

/// One required number field (picture_prompt.zig:170).
fn number(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    field(o, key)?.as_f64().ok_or(Error::H3BadPromptConfig)
}

/// Each `want` pair's integer field equal to its value, else the released
/// geometry is refused (picture_prompt.zig:179).
fn expect(o: &Map<String, Value>, want: &[(&str, i64)]) -> Result<(), Error> {
    for (key, value) in want {
        if integer(o, key)? != *value {
            return Err(Error::H3UnsupportedPromptModel);
        }
    }
    Ok(())
}

/// One string field equal to `want` (picture_prompt.zig:186).
fn expect_string(o: &Map<String, Value>, key: &str, want: &str) -> Result<(), Error> {
    if field(o, key)?.as_str() != Some(want) {
        return Err(Error::H3UnsupportedPromptModel);
    }
    Ok(())
}

/// The checked text encoder: its text model as run, the vision block's ids
/// (picture_prompt.zig:192).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Encoder {
    pub text: Text,
    pub marks: Marks,
}

/// MiniMax-H3's `text_encoder/config.json`: Qwen3-VL at the released
/// geometry, else an error (picture_prompt.zig:195).
///
/// # Errors
/// [`Error::H3BadPromptConfig`] for a malformed document,
/// [`Error::H3UnsupportedPromptModel`] for another geometry.
pub fn check_encoder(json: &str) -> Result<Encoder, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::H3BadPromptConfig)?;
    let o = doc.as_object().ok_or(Error::H3BadPromptConfig)?;
    expect_string(o, "model_type", "qwen3_vl")?;
    let t = object(o, "text_config")?;
    let r = RELEASED_TEXT;
    expect(
        t,
        &[
            ("hidden_size", r.hidden as i64),
            ("num_hidden_layers", 64),
            ("num_attention_heads", r.heads as i64),
            ("num_key_value_heads", r.kv_heads as i64),
            ("head_dim", HEAD_DIM as i64),
            ("intermediate_size", r.ffn as i64),
            ("vocab_size", r.vocab as i64),
        ],
    )?;
    expect_string(t, "hidden_act", "silu")?;
    match field(t, "attention_bias")?.as_bool() {
        Some(false) => {}
        _ => return Err(Error::H3UnsupportedPromptModel),
    }
    if number(t, "rms_norm_eps")? as f32 != r.eps || number(t, "rope_theta")? != f64::from(r.theta) {
        return Err(Error::H3UnsupportedPromptModel);
    }
    let rs = object(t, "rope_scaling")?;
    match field(rs, "mrope_interleaved")?.as_bool() {
        Some(true) => {}
        _ => return Err(Error::H3UnsupportedPromptModel),
    }
    expect_string(rs, "rope_type", "default")?;
    let sec = field(rs, "mrope_section")?
        .as_array()
        .ok_or(Error::H3UnsupportedPromptModel)?;
    if sec.len() != 3 {
        return Err(Error::H3UnsupportedPromptModel);
    }
    for (v, want) in sec.iter().zip(r.sections) {
        if v.as_i64() != Some(i64::from(want)) {
            return Err(Error::H3UnsupportedPromptModel);
        }
    }
    let v = object(o, "vision_config")?;
    expect(
        v,
        &[
            ("spatial_merge_size", MERGE as i64),
            ("patch_size", (QWEN_FACTOR / MERGE) as i64),
            ("temporal_patch_size", 2),
            ("out_hidden_size", r.hidden as i64),
        ],
    )?;
    let mut marks = Marks::default();
    for (target, key) in [
        (&mut marks.start, "vision_start_token_id"),
        (&mut marks.image, "image_token_id"),
        (&mut marks.end, "vision_end_token_id"),
    ] {
        let id = integer(o, key)?;
        if id < 0 || id >= r.vocab as i64 {
            return Err(Error::H3BadPromptConfig);
        }
        *target = id as u32;
    }
    Ok(Encoder { text: r, marks })
}

/// `transformer/config.json`'s text front end at the released geometry:
/// condition_proj and the 2-block refiner (picture_prompt.zig:225).
///
/// # Errors
/// [`Error::H3BadPromptConfig`] for a malformed document or an epsilon out of
/// range, [`Error::H3UnsupportedPromptModel`] for another geometry.
pub fn check_refiner(json: &str) -> Result<Refiner, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::H3BadPromptConfig)?;
    let o = doc.as_object().ok_or(Error::H3BadPromptConfig)?;
    let mut r = RELEASED_REFINER;
    expect(
        o,
        &[
            ("text_dim", r.text as i64),
            ("hidden_size", r.hidden as i64),
            ("num_attention_heads", r.heads as i64),
            ("attention_head_dim", HEAD_DIM as i64),
            ("ffn_hidden_size", r.mlp as i64),
            ("token_refiner_num_layers", r.blocks as i64),
        ],
    )?;
    for (target, key) in [
        (&mut r.eps, "norm_eps"),
        (&mut r.qk_eps, "qk_norm_eps"),
        (&mut r.final_eps, "final_norm_eps"),
    ] {
        let e = number(o, key)?;
        if !(e > 0.0 && e < 1.0) {
            return Err(Error::H3BadPromptConfig);
        }
        *target = e as f32;
    }
    Ok(r)
}

/// The text model's tensor prefix in a checkpoint index's names: what
/// precedes its first layer's input norm (picture_prompt.zig:240).
///
/// # Errors
/// [`Error::H3NoTextModel`] or [`Error::H3AmbiguousTextModel`].
pub fn text_prefix<'a>(names: &[&'a str]) -> Result<&'a str, Error> {
    let tail = "layers.0.input_layernorm.weight";
    let mut found: Option<&str> = None;
    for n in names {
        if !n.ends_with(tail) || n.contains("visual") {
            continue;
        }
        let p = &n[..n.len() - tail.len()];
        if let Some(f) = found {
            if f != p {
                return Err(Error::H3AmbiguousTextModel);
            }
        }
        found = Some(p);
    }
    found.ok_or(Error::H3NoTextModel)
}

/// A tensor's shape: [rows, columns], or [rows] when columns is 0
/// (picture_prompt.zig:253).
pub type Shape = [usize; 2];

/// A text model layer's tensors, by field (picture_prompt.zig:256).
pub struct Layer<T> {
    pub norm1: T,
    pub norm2: T,
    pub q: T,
    pub k: T,
    pub v: T,
    pub o: T,
    pub q_norm: T,
    pub k_norm: T,
    pub gate: T,
    pub up: T,
    pub down: T,
}

/// Each layer field's checkpoint name under its `layers.N.`, and its shape at
/// `g` (picture_prompt.zig:261).
#[must_use]
pub fn layer_tensors(g: Text) -> [(&'static str, &'static str, Shape); 11] {
    let h = g.hidden;
    let q = g.heads * HEAD_DIM;
    let kv = g.kv_heads * HEAD_DIM;
    [
        ("norm1", "input_layernorm.weight", [h, 0]),
        ("norm2", "post_attention_layernorm.weight", [h, 0]),
        ("q", "self_attn.q_proj.weight", [q, h]),
        ("k", "self_attn.k_proj.weight", [kv, h]),
        ("v", "self_attn.v_proj.weight", [kv, h]),
        ("o", "self_attn.o_proj.weight", [h, q]),
        ("q_norm", "self_attn.q_norm.weight", [HEAD_DIM, 0]),
        ("k_norm", "self_attn.k_norm.weight", [HEAD_DIM, 0]),
        ("gate", "mlp.gate_proj.weight", [g.ffn, h]),
        ("up", "mlp.up_proj.weight", [g.ffn, h]),
        ("down", "mlp.down_proj.weight", [h, g.ffn]),
    ]
}

/// A token refiner block's tensors, by field: fused q k v rows per head
/// [q 128 | k 128 | v 128], fc1 [gate ; value] (picture_prompt.zig:276).
pub struct Block<T> {
    pub norm1: T,
    pub norm2: T,
    pub qkv: T,
    pub q_norm: T,
    pub k_norm: T,
    pub out: T,
    pub fc1: T,
    pub fc2: T,
}

/// Each block field's checkpoint name under its `token_refiner.blocks.N.`,
/// and its shape at `g` (picture_prompt.zig:281).
#[must_use]
pub fn block_tensors(g: Refiner) -> [(&'static str, &'static str, Shape); 8] {
    let h = g.hidden;
    let inner = g.heads * HEAD_DIM;
    [
        ("norm1", "norm1.weight", [h, 0]),
        ("norm2", "norm2.weight", [h, 0]),
        ("qkv", "attn.qkv_proj.weight", [3 * inner, h]),
        ("q_norm", "attn.q_norm.weight", [HEAD_DIM, 0]),
        ("k_norm", "attn.k_norm.weight", [HEAD_DIM, 0]),
        ("out", "attn.out_proj.weight", [h, inner]),
        ("fc1", "mlp.fc1.weight", [2 * g.mlp, h]),
        ("fc2", "mlp.fc2.weight", [h, g.mlp]),
    ]
}

/// The transformer's text front end outside its blocks: condition_proj's
/// weight and bias, the refiner's final norm (picture_prompt.zig:293).
#[must_use]
pub fn front_tensors(g: Refiner) -> [(&'static str, &'static str, Shape); 3] {
    [
        ("cond_w", "condition_proj.weight", [g.hidden, g.text]),
        ("cond_b", "condition_proj.bias", [g.hidden, 0]),
        (
            "final_norm",
            "token_refiner.final_norm.weight",
            [g.hidden, 0],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_copy;
    use tensorfold_core::picture::Rgb;
    use tensorfold_core::picture_resample::{self, Filter, Kind, View};

    const MARKS: Marks = Marks {
        start: 151652,
        image: 151655,
        end: 151653,
    };

    fn wy_hash(text: &str) -> u32 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in text.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h as u32
    }

    /// One id per segment: a hash of the whole text, so a segment merged with
    /// its neighbour would show.
    struct Whole;

    impl Tokenizer for Whole {
        fn encode(&mut self, text: &str) -> Result<Vec<u32>, Error> {
            Ok(vec![wy_hash(text)])
        }
    }

    /// One id per byte.
    struct Bytes;

    impl Tokenizer for Bytes {
        fn encode(&mut self, text: &str) -> Result<Vec<u32>, Error> {
            Ok(text.bytes().map(u32::from).collect())
        }
    }

    /// Mirrors `picture_prompt_test.zig:31  test "h3 prompt: t2i's ids are the prompt's alone, every row tagged text"`.
    #[test]
    fn h3_prompt_t2is_ids_are_the_prompts_alone_every_row_tagged_text() {
        let p = present(&mut Bytes, MARKS, &[], "A red fox").unwrap();
        assert_eq!(
            b"A red fox".iter().map(|c| u32::from(*c)).collect::<Vec<_>>(),
            p.ids
        );
        for t in &p.tags {
            assert_eq!(TAG_TEXT, *t);
        }
        assert_eq!(
            Err(Error::H3EmptyPrompt),
            present(&mut Bytes, MARKS, &[], "")
        );
    }

    /// Mirrors `picture_prompt_test.zig:40  test "h3 prompt: each reference's label and the prompt tokenised alone, vision blocks between, tags 0 inside"`.
    #[test]
    fn h3_prompt_each_references_label_and_prompt_tokenised_alone_vision_blocks_between() {
        let p = present(&mut Whole, MARKS, &[2, 3], "Put <Picture 1> on <Picture 2>").unwrap();
        let s = MARKS.start;
        let i = MARKS.image;
        let e = MARKS.end;
        assert_eq!(
            vec![
                wy_hash("Picture 1: "),
                s,
                i,
                i,
                e,
                wy_hash("Picture 2: "),
                s,
                i,
                i,
                i,
                e,
                wy_hash("Put <Picture 1> on <Picture 2>")
            ],
            p.ids
        );
        assert_eq!(vec![1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1], p.tags);
        assert_eq!(vec![2, 7], p.at);
        assert_eq!(
            Err(Error::H3BadVisionGrid),
            present(&mut Whole, MARKS, &[0], "x")
        );
    }

    /// Mirrors `picture_prompt_test.zig:53  test "h3 prompt: the image pads' rows, each reference's run in order"`.
    #[test]
    fn h3_prompt_image_pads_rows_each_references_run_in_order() {
        let p = present(&mut Whole, MARKS, &[2, 3], "x").unwrap();
        let rows = pads(&p, MARKS, &[2, 3]).unwrap();
        assert_eq!(vec![2, 3, 7, 8, 9], rows);
        assert_eq!(Err(Error::H3BadVisionGrid), pads(&p, MARKS, &[3, 3]));
    }

    /// Mirrors `picture_prompt_test.zig:63  test "h3 prompt: each segment cut to its first 4,096 tokens on its own"`.
    #[test]
    fn h3_prompt_each_segment_cut_to_first_4096_tokens_on_its_own() {
        let long: String = (0..5000).map(|k| (b'a' + (k % 26) as u8) as char).collect();
        let p = present(&mut Bytes, MARKS, &[1], &long).unwrap();
        let label = "Picture 1: ".len();
        assert_eq!(label + 3 + 4096, p.ids.len());
        assert_eq!(
            vec![u32::from(b'P'), u32::from(b'i'), u32::from(b'c')],
            p.ids[..3]
        );
        assert_eq!(u32::from(b'a' + (4095 % 26) as u8), p.ids[p.ids.len() - 1]);
        assert_eq!(p.ids.len(), p.tags.len());
    }

    /// Mirrors `picture_prompt_test.zig:77  test "h3 prompt: a reference's vision tokens are grid_h x grid_w / 4"`.
    #[test]
    fn h3_prompt_a_references_vision_tokens_are_grid_h_x_grid_w_over_4() {
        assert_eq!(1024, vision_tokens(64, 64).unwrap());
        assert_eq!(6, vision_tokens(4, 6).unwrap());
        assert_eq!(2 * 51, vision_tokens(4, 102).unwrap());
        assert_eq!(Err(Error::H3BadVisionGrid), vision_tokens(3, 4));
        assert_eq!(Err(Error::H3BadVisionGrid), vision_tokens(0, 4));
    }

    /// Mirrors `picture_prompt_test.zig:85  test "h3 prompt: positions count up through text and sit on a reference's merged grid"`.
    #[test]
    fn h3_prompt_positions_count_up_through_text_and_sit_on_a_references_merged_grid() {
        let t2i = present(&mut Bytes, MARKS, &[], "abc").unwrap();
        let flat = positions(&t2i, MARKS, &[]).unwrap();
        assert_eq!(
            vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]],
            flat
        );
        let edit = present(&mut Whole, MARKS, &[6], "x").unwrap();
        let pos = positions(&edit, MARKS, &[[4, 6]]).unwrap();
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
        assert_eq!(&want[..], pos.as_slice());
        assert_eq!(Err(Error::H3BadVisionGrid), positions(&edit, MARKS, &[[4, 4]]));
    }

    /// Mirrors `picture_prompt_test.zig:102  test "h3 prompt: rotary frequency i turns by its interleaved axis' position, rounded to bf16"`.
    #[test]
    fn h3_prompt_rotary_frequency_i_turns_by_its_interleaved_axis_position() {
        let pos = [[3, 3, 3], [5, 7, 9]];
        let mut cos = vec![0f32; 2 * 64];
        let mut sin = vec![0f32; 2 * 64];
        rotary(&mut cos, &mut sin, &pos, 5e6, [24, 20, 20]);
        let want = |p: i32, i: usize, s: bool| -> f32 {
            let freq: f32 = 1.0 / 5e6f32.powf((2 * i) as f32 / 128.0);
            let angle: f64 = f64::from(p as f32 * freq);
            bf16_round::round32((if s { angle.sin() } else { angle.cos() }) as f32)
        };
        for (i, v) in cos[..64].iter().enumerate() {
            assert_eq!(want(3, i, false), *v, "cos {i}");
        }
        let axis = [
            (0, 5),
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
            assert_eq!(want(p, i, false), cos[64 + i], "cos {i}");
            assert_eq!(want(p, i, true), sin[64 + i], "sin {i}");
        }
        assert_ne!(cos[64 + 1], want(5, 1, false));
        for v in &cos {
            assert_eq!(*v, bf16_round::round32(*v));
        }
    }

    /// Mirrors `picture_prompt_test.zig:128  test "h3 prompt: the Qwen bound keeps a 1,024 short edge and snaps scaled sides to 32, ties to even"`.
    #[test]
    fn h3_prompt_qwen_bound_keeps_1024_short_edge_and_snaps_to_32() {
        assert_eq!(
            Size {
                width: 1024,
                height: 1536
            },
            qwen_bound(512, 768).unwrap()
        );
        assert_eq!(
            Size {
                width: 1376,
                height: 1024
            },
            qwen_bound(2048, 1536).unwrap()
        );
        assert_eq!(
            Size {
                width: 1024,
                height: 1050
            },
            qwen_bound(1024, 1050).unwrap()
        );
        assert_eq!(
            Size {
                width: 1024,
                height: 1024
            },
            qwen_bound(2048, 2080).unwrap()
        );
        assert_eq!(
            Size {
                width: 1088,
                height: 1024
            },
            qwen_bound(2144, 2048).unwrap()
        );
        assert_eq!(
            Err(qwen_copy::Error::H3ReferenceTooSmall),
            qwen_bound(31, 1024)
        );
        assert_eq!(
            Size {
                width: 1024,
                height: 1056
            },
            qwen_processed(
                Size {
                    width: 1024,
                    height: 1050
                },
                65536,
                16777216
            )
            .unwrap()
        );
        assert_eq!(
            Size {
                width: 1376,
                height: 1024
            },
            qwen_processed(
                Size {
                    width: 1376,
                    height: 1024
                },
                65536,
                16777216
            )
            .unwrap()
        );
    }

    /// Mirrors `picture_prompt_test.zig:142  test "h3 prompt: the Qwen copy keeps a 1,024 short edge's pixels and resamples others with Pillow's LANCZOS"`.
    #[test]
    fn h3_prompt_qwen_copy_keeps_1024_short_edge_pixels_and_resamples_others() {
        let kept_len = 1024 * 1040 * 3;
        let kept_px: Vec<u8> = (0..kept_len).map(|i| (i * 37 + 11) as u8).collect();
        let kept = qwen_copy(&Rgb {
            width: 1040,
            height: 1024,
            pixels: kept_px.clone(),
        })
        .unwrap();
        assert_eq!(1040, kept.width);
        assert_eq!(kept_px, kept.pixels);
        let small: Vec<u8> = (0..40 * 48 * 3).map(|i| (i * 53 + 7) as u8).collect();
        let grown = qwen_copy(&Rgb {
            width: 40,
            height: 48,
            pixels: small.clone(),
        })
        .unwrap();
        assert_eq!(
            Size {
                width: 1024,
                height: 1216
            },
            Size {
                width: grown.width,
                height: grown.height
            }
        );
        let view = View::of(&small, 40, 48);
        let lanczos = picture_resample::resize_with(Kind::Pillow, Filter::Lanczos, view, 1024, 1216);
        let cubic = picture_resample::resize_with(Kind::Pillow, Filter::Bicubic, view, 1024, 1216);
        assert_eq!(lanczos, grown.pixels);
        assert_ne!(cubic, grown.pixels);
    }

    const ENCODER_CONFIG: &str = r#"{"model_type": "qwen3_vl", "image_token_id": 151655, "vision_start_token_id": 151652, "vision_end_token_id": 151653,
 "text_config": {"attention_bias": false, "head_dim": 128, "hidden_act": "silu", "hidden_size": 5120,
  "intermediate_size": 25600, "num_attention_heads": 64, "num_hidden_layers": 64, "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06, "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20],
  "rope_type": "default"}, "rope_theta": 5000000, "vocab_size": 151936},
 "vision_config": {"out_hidden_size": 5120, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}}"#;

    fn refused(
        want: Error,
        json: &str,
        from: &str,
        to: &str,
        check: fn(&str) -> Result<(), Error>,
    ) {
        let changed = json.replace(from, to);
        assert_ne!(changed, json);
        let got = check(&changed);
        assert_eq!(Err(want), got, "{changed}");
    }

    /// Mirrors `picture_prompt_test.zig:185  test "h3 prompt: only the released Qwen3-VL text encoder's config passes"`.
    #[test]
    fn h3_prompt_only_released_qwen3_vl_text_encoder_config_passes() {
        let e = check_encoder(ENCODER_CONFIG).unwrap();
        assert_eq!(RELEASED_TEXT, e.text);
        assert_eq!(MARKS, e.marks);
        let no = Error::H3UnsupportedPromptModel;
        refused(no, ENCODER_CONFIG, "\"qwen3_vl\"", "\"qwen3_5\"", |s| check_encoder(s).map(|_| ()));
        refused(no, ENCODER_CONFIG, "\"num_key_value_heads\": 8", "\"num_key_value_heads\": 4", |s| check_encoder(s).map(|_| ()));
        refused(no, ENCODER_CONFIG, "1e-06", "1e-05", |s| check_encoder(s).map(|_| ()));
        refused(no, ENCODER_CONFIG, "5000000", "1000000", |s| check_encoder(s).map(|_| ()));
        refused(no, ENCODER_CONFIG, "[24, 20, 20]", "[16, 24, 24]", |s| check_encoder(s).map(|_| ()));
        refused(no, ENCODER_CONFIG, "\"mrope_interleaved\": true", "\"mrope_interleaved\": false", |s| check_encoder(s).map(|_| ()));
        refused(no, ENCODER_CONFIG, "\"attention_bias\": false", "\"attention_bias\": true", |s| check_encoder(s).map(|_| ()));
        refused(no, ENCODER_CONFIG, "\"spatial_merge_size\": 2", "\"spatial_merge_size\": 4", |s| check_encoder(s).map(|_| ()));
        refused(Error::H3BadPromptConfig, ENCODER_CONFIG, "\"image_token_id\"", "\"video_token_id\"", |s| check_encoder(s).map(|_| ()));
    }

    const TRANSFORMER_CONFIG: &str = r#"{"hidden_size": 5376, "num_layers": 50, "token_refiner_num_layers": 2, "num_attention_heads": 56,
 "attention_head_dim": 128, "ffn_hidden_size": 14336, "text_dim": 5120, "norm_eps": 1e-05,
 "qk_norm_eps": 1e-05, "final_norm_eps": 1e-05, "audio_enabled": false}"#;

    /// Mirrors `picture_prompt_test.zig:212  test "h3 prompt: the transformer's text front end at the released geometry, its epsilons read"`.
    #[test]
    fn h3_prompt_transformers_text_front_end_at_released_geometry() {
        assert_eq!(RELEASED_REFINER, check_refiner(TRANSFORMER_CONFIG).unwrap());
        let other = TRANSFORMER_CONFIG.replace(
            "\"qk_norm_eps\": 1e-05",
            "\"qk_norm_eps\": 1e-06",
        );
        assert_eq!(1e-6, check_refiner(&other).unwrap().qk_eps);
        let no = Error::H3UnsupportedPromptModel;
        refused(no, TRANSFORMER_CONFIG, "\"text_dim\": 5120", "\"text_dim\": 4096", |s| check_refiner(s).map(|_| ()));
        refused(no, TRANSFORMER_CONFIG, "\"token_refiner_num_layers\": 2", "\"token_refiner_num_layers\": 3", |s| check_refiner(s).map(|_| ()));
        refused(no, TRANSFORMER_CONFIG, "\"ffn_hidden_size\": 14336", "\"ffn_hidden_size\": 14335", |s| check_refiner(s).map(|_| ()));
        refused(Error::H3BadPromptConfig, TRANSFORMER_CONFIG, "\"final_norm_eps\": 1e-05", "\"final_norm_eps\": 0", |s| check_refiner(s).map(|_| ()));
    }

    /// Mirrors `picture_prompt_test.zig:228  test "h3 prompt: the text model's tensor prefix, the vision tower's names left out"`.
    #[test]
    fn h3_prompt_text_models_tensor_prefix_vision_names_left_out() {
        let names = [
            "model.visual.blocks.0.norm1.weight",
            "model.visual.layers.0.input_layernorm.weight",
            "lm_head.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.1.input_layernorm.weight",
        ];
        assert_eq!("model.language_model.", text_prefix(&names).unwrap());
        assert_eq!("", text_prefix(&["layers.0.input_layernorm.weight"]).unwrap());
        assert_eq!(Err(Error::H3NoTextModel), text_prefix(&names[..3]));
        assert_eq!(
            Err(Error::H3AmbiguousTextModel),
            text_prefix(&[
                "a.layers.0.input_layernorm.weight",
                "b.layers.0.input_layernorm.weight"
            ])
        );
    }

    /// Mirrors `picture_prompt_test.zig:236  test "h3 prompt: the tensor tables follow their structs' fields, at the released shapes"`.
    #[test]
    fn h3_prompt_tensor_tables_follow_their_structs_fields_at_released_shapes() {
        let layer = layer_tensors(RELEASED_TEXT);
        for (i, name) in [
            "norm1", "norm2", "q", "k", "v", "o", "q_norm", "k_norm", "gate", "up", "down",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(*name, layer[i].0);
        }
        let block = block_tensors(RELEASED_REFINER);
        for (i, name) in [
            "norm1", "norm2", "qkv", "q_norm", "k_norm", "out", "fc1", "fc2",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(*name, block[i].0);
        }
        assert_eq!([8192, 5120], layer[2].2);
        assert_eq!([1024, 5120], layer[3].2);
        assert_eq!([5120, 25600], layer[10].2);
        assert_eq!([21504, 5376], block[2].2);
        assert_eq!([5376, 7168], block[5].2);
        assert_eq!([28672, 5376], block[6].2);
        assert_eq!([5376, 5120], front_tensors(RELEASED_REFINER)[0].2);
    }
}
