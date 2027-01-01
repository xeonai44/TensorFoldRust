//! Mirrored walks for `image_decoder.zig` from `image_decoder_test.zig` (7
//! inline tests): axis ids/angles/rotary tables, the token suffix,
//! unpatchify, the 297-tensor plan/header check and tiling geometry.
//!
//! Upstream: `zig/src/families/h3/image_decoder_test.zig:13`–`:182`.

use tensorfold_core::bf16_round;
use tensorfold_safetensors::{Header, parse_header};

use crate::image_decoder as h;
use crate::picture_vae as vae;

fn ids<const N: usize>() -> [f32; N] {
    std::array::from_fn(|i| h::axis_id(i, N))
}

/// Upstream `image_decoder_test.zig:113`: a header of `items` as F32, item
/// `skip` left out, `bend` a row longer, `retype` BF16; plus the mask and an
/// encoder tensor, with `extra` appended when non-empty.
fn header(
    items: &[h::Item],
    skip: Option<usize>,
    bend: Option<usize>,
    retype: Option<usize>,
    extra: &str,
) -> Header {
    let mut json = String::from(
        "{\"decoder.mask_token\": {\"dtype\": \"F32\", \"shape\": [1, 1, 1024], \"data_offsets\": [0, 4096]}",
    );
    json.push_str(
        ", \"encoder.conv_in.bias\": {\"dtype\": \"F32\", \"shape\": [128], \"data_offsets\": [4096, 4608]}",
    );
    let mut at: usize = 4608;
    if !extra.is_empty() {
        json.push_str(&format!(
            ", \"{extra}\": {{\"dtype\": \"F32\", \"shape\": [1024], \"data_offsets\": [{at}, {}]}}",
            at + 4096
        ));
        at += 4096;
    }
    for (i, it) in items.iter().enumerate() {
        if skip == Some(i) {
            continue;
        }
        let base: usize = if retype == Some(i) { 2 } else { 4 };
        let dims: Vec<usize> = it
            .part
            .shape
            .iter()
            .enumerate()
            .map(|(k, d)| if bend == Some(i) && k == 0 { d + 1 } else { *d })
            .collect();
        let n: usize = base * dims.iter().product::<usize>();
        let shape = dims
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        json.push_str(&format!(
            ", \"{}\": {{\"dtype\": \"{}\", \"shape\": [{shape}], \"data_offsets\": [{at}, {}]}}",
            it.name,
            if retype == Some(i) { "BF16" } else { "F32" },
            at + n
        ));
        at += n;
    }
    json.push('}');
    parse_header(&json, at).expect("a well-formed header")
}

/// Mirrors `image_decoder_test.zig:13` "picture decoder ids: each step
/// rounds to bf16, so axes of 6, 10 and 12 cells lose their symmetry".
#[test]
fn picture_decoder_ids_round_each_step_to_bf16() {
    assert_eq!(
        ids::<6>(),
        [-0.83203125, -0.5, -0.16796875, 0.1640625, 0.5, 0.8359375]
    );
    assert_eq!(
        ids::<10>(),
        [
            -0.8984375,
            -0.69921875,
            -0.5,
            -0.30078125,
            -0.1015625,
            0.1015625,
            0.296875,
            0.5,
            0.703125,
            0.8984375,
        ]
    );
    assert_eq!(
        ids::<12>(),
        [
            -0.91796875,
            -0.75,
            -0.5859375,
            -0.41796875,
            -0.25,
            -0.08203125,
            0.0859375,
            0.25,
            0.4140625,
            0.5859375,
            0.75,
            0.9140625,
        ]
    );
    for i in 0..16 {
        let want = (2 * i + 1) as f32 / 16.0 - 1.0;
        assert_eq!(h::axis_id(i, 16), want);
    }
}

/// Mirrors `image_decoder_test.zig:28` "picture decoder angles: 8
/// frequencies an axis, 2 pi id rounded to bf16, laid [h 8 | w 8] twice".
#[test]
fn picture_decoder_angles_are_two_pi_id_times_eight_frequencies_twice() {
    let inv = h::inverse_frequencies(100.0);
    assert_eq!(inv[0], 1.0);
    assert_eq!(inv[4], 0.1);
    assert_eq!(inv[3], 1.0 / (f64::from(100.0f32).powf(0.375)) as f32);
    let a = h::angles(0.5, -0.25, inv);
    assert_eq!(a[0], 3.140625);
    assert_eq!(a[8], -1.5703125);
    for j in 0..8 {
        assert_eq!(a[j], 3.140625 * inv[j]);
        assert_eq!(a[8 + j], -1.5703125 * inv[j]);
        assert_eq!(a[j], a[16 + j]);
        assert_eq!(a[8 + j], a[24 + j]);
    }
}

/// Mirrors `image_decoder_test.zig:45` "picture decoder rotary table: cells
/// row-major at their ids, the suffix at (0, 0), cos and sin in bf16".
#[test]
fn picture_decoder_rotary_table_places_cells_then_suffix_at_zero() {
    const LEN: usize = (6 + h::SUFFIX) * 32;
    let mut cos = [0u16; LEN];
    let mut sin = [0u16; LEN];
    h::rotary(2, 3, 100.0, &mut cos, &mut sin).unwrap();
    let inv = h::inverse_frequencies(100.0);
    let angle = 3.140625f32 * inv[3];
    assert_eq!(
        cos[4 * 32 + 3],
        bf16_round::bits(f64::from(angle).cos() as f32)
    );
    assert_eq!(
        sin[4 * 32 + 19],
        bf16_round::bits(f64::from(angle).sin() as f32)
    );
    assert_eq!(cos[4 * 32 + 8], 0x3f80);
    assert_eq!(h::axis_id(0, 3), -0.6640625);
    let turned = bf16_round::round32(h::TWO_PI * -0.6640625) * inv[5];
    assert_eq!(
        cos[3 * 32 + 13],
        bf16_round::bits(f64::from(turned).cos() as f32)
    );
    for t in 6..6 + h::SUFFIX {
        for i in 0..32 {
            assert_eq!(cos[t * 32 + i], 0x3f80);
            assert_eq!(sin[t * 32 + i], 0);
        }
    }
    let mut short_cos = [0u16; 32];
    let mut short_sin = [0u16; 32];
    assert_eq!(
        h::rotary(2, 3, 100.0, &mut short_cos, &mut short_sin),
        Err(h::Error::H3BadRotary)
    );
}

/// Mirrors `image_decoder_test.zig:66` "picture decoder suffix: the cells,
/// then 4 registers, then one zero token; 1 to 16 cells a side".
#[test]
fn picture_decoder_suffix_is_cells_four_registers_and_one_zero() {
    for t in 0..6 {
        assert_eq!(h::token(t, 6), Ok(h::Token::Cell(t)));
    }
    for r in 0..4 {
        assert_eq!(h::token(6 + r, 6), Ok(h::Token::Register(r)));
    }
    assert_eq!(h::token(10, 6), Ok(h::Token::Zero));
    assert_eq!(h::token(11, 6), Err(h::Error::H3BadTokenIndex));
    assert_eq!(h::tokens(16, 16), Ok(261));
    assert_eq!(h::tokens(1, 2), Ok(7));
    assert_eq!(h::tokens(17, 16), Err(h::Error::H3UnsupportedVae));
    assert_eq!(h::tokens(4, 0), Err(h::Error::H3UnsupportedVae));
}

/// Mirrors `image_decoder_test.zig:77` "picture decoder unpatchify: a
/// token's 768 values are colour, then row, then column of its 16 x 16
/// pixels".
#[test]
fn picture_decoder_unpatchify_places_colour_row_column() {
    let rows: Vec<u16> = (1..=6u16 * 768).collect();
    let mut out = vec![0f32; rows.len()];
    h::unpatchify(&rows, 2, 3, &mut out).unwrap();
    assert_eq!(out[21], bf16_round::value(774));
    assert_eq!(out[1536 + 18 * 48 + 3], bf16_round::value(2596));
    assert_eq!(
        out[out.len() - 1],
        bf16_round::value(u16::try_from(rows.len()).unwrap())
    );
    let mut short_out = vec![0f32; out.len() - 1];
    assert_eq!(
        h::unpatchify(&rows[1..], 2, 3, &mut short_out),
        Err(h::Error::H3BadLatentLength)
    );
}

/// Mirrors `image_decoder_test.zig:121` "picture decoder tensors: the
/// released names and shapes, read in full; others refused, the mask
/// ignored".
#[test]
fn picture_decoder_tensors_are_the_released_names_and_shapes() {
    let plan = h::Plan::init(vae::LAYERS).unwrap();
    let items = plan.items();
    assert_eq!(items.len(), 297);
    assert_eq!(items[0].name, "post_quant_conv.weight");
    assert_eq!(items[0].part.shape, &[24, 24, 1, 1]);
    let qkv = &items[5 + 23 * 12 + 1];
    assert_eq!(qkv.name, "decoder.transformer_blocks.23.attn.to_qkv.weight");
    assert_eq!(qkv.part.shape, &[3072, 1024]);
    assert_eq!(
        items[5 + 9].name,
        "decoder.transformer_blocks.0.ff.w2.weight"
    );
    assert_eq!(items[5 + 9].part.shape, &[1024, 4096]);
    assert_eq!(items[items.len() - 2].name, "decoder.proj_out.weight");
    assert_eq!(items[items.len() - 2].part.shape, &[768, 1024]);
    for pair in items[..items.len() - 1].windows(2) {
        let p = &pair[0];
        let q = &pair[1];
        assert_eq!(p.offset % 128, 0);
        assert!(p.offset + h::count(p.part) <= q.offset);
    }
    let last = &items[items.len() - 1];
    assert_eq!(
        plan.total(),
        (last.offset + h::count(last.part)).next_multiple_of(128)
    );
    let mut culprit = String::new();
    h::check(&header(&items, None, None, None, ""), &items, &mut culprit).unwrap();
    assert_eq!(
        h::check(
            &header(&items, Some(40), None, None, ""),
            &items,
            &mut culprit
        ),
        Err(h::Error::H3MissingVaeTensor)
    );
    assert_eq!(culprit, items[40].name);
    assert_eq!(
        h::check(
            &header(&items, None, Some(41), None, ""),
            &items,
            &mut culprit
        ),
        Err(h::Error::H3BadVaeTensor)
    );
    assert_eq!(culprit, items[41].name);
    assert_eq!(
        h::check(
            &header(&items, None, None, Some(42), ""),
            &items,
            &mut culprit
        ),
        Err(h::Error::H3BadVaeTensor)
    );
    assert_eq!(culprit, items[42].name);
    let extra = "decoder.transformer_blocks.24.scale1";
    assert_eq!(
        h::check(
            &header(&items, None, None, None, extra),
            &items,
            &mut culprit
        ),
        Err(h::Error::H3UnexpectedVaeTensor)
    );
    assert_eq!(culprit, extra);
}

/// Mirrors `image_decoder_test.zig:156` "picture decoder geometry: tiles of
/// at most 16 cells, latent lengths, requested sizes refused when
/// malformed".
#[test]
fn picture_decoder_geometry_tiles_latents_and_sizes() {
    let mut c = vae::Config {
        mean: [0.0; vae::LATENT_CHANNELS],
        std: [1.0; vae::LATENT_CHANNELS],
        tile: 256,
        overlap: 64,
        rope_theta: 100.0,
    };
    let big = h::tiles(&c, 128, 128).unwrap();
    assert_eq!(big.total(), 121);
    assert_eq!(big.h, 16);
    let last = big.at(120);
    assert_eq!(last.row, 112);
    assert_eq!(last.c, 10);
    let small = h::tiles(&c, 6, 10).unwrap();
    assert_eq!(small.total(), 1);
    assert_eq!(small.h, 6);
    assert_eq!(small.w, 10);
    c.tile = 272;
    assert_eq!(h::tiles(&c, 128, 128), Err(h::Error::H3UnsupportedVae));
    assert_eq!(h::tiles(&c, 0, 4), Err(h::Error::H3BadPictureGrid));
    assert_eq!(h::latent_length(6, 10), Ok(24 * 6 * 10));
    assert_eq!(
        h::latent_length(usize::MAX / 2, 3),
        Err(h::Error::H3BufferSizeOverflow)
    );
    assert_eq!(
        h::size("1280x720"),
        Ok(h::Size {
            width: 1280,
            height: 720,
        })
    );
    for bad in [
        "1280", "0x720", "x720", "1280x", "1280x-1", "65537x8", "12x8x4",
    ] {
        assert_eq!(h::size(bad), Err(h::Error::H3BadPictureSize));
    }
    assert_eq!(h::Plan::init(0), Err(h::Error::H3UnsupportedVae));
}
