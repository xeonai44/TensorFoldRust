//! MiniMax-H3-Image's image decoder host rules (image_decoder.zig): ids,
//! angles, the suffix, unpatchify, tensors.
//!
//! Port of `zig/src/families/h3/image_decoder_test.zig` (182 lines).

use tensorfold_core::bf16_round;
use tensorfold_h3::image_decoder as h;
use tensorfold_h3::picture_vae as vae;
use tensorfold_safetensors::{Header, parse_header};

/// The ids of `n` cells on one axis (image_decoder_test.zig:22).
fn ids<const N: usize>() -> [f32; N] {
    std::array::from_fn(|i| h::axis_id(i, N))
}

/// Upstream: `image_decoder_test.zig:13  test "picture decoder ids: each step
/// rounds to bf16, so axes of 6, 10 and 12 cells lose their symmetry"`.
#[test]
fn ids_round_each_step_to_bf16() {
    // worked by hand in bf16: the exact values are -5/6, -1/2, -1/6, 1/6, 1/2,
    // 5/6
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
            0.8984375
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
            0.9140625
        ]
    );
    // a full tile's 16 cells are exact: (2i + 1) / 16 - 1
    for i in 0..16 {
        assert_eq!(h::axis_id(i, 16), (2 * i + 1) as f32 / 16.0 - 1.0);
    }
}

/// Upstream: `image_decoder_test.zig:28  test "picture decoder angles: 8
/// frequencies an axis, 2 pi id rounded to bf16, laid [h 8 | w 8] twice"`.
#[test]
fn angles_are_8_frequencies_an_axis_laid_twice() {
    let inv = h::inverse_frequencies(100.0);
    assert_eq!(inv[0], 1.0);
    assert_eq!(inv[4], 0.1);
    assert_eq!(inv[3], 1.0 / (100f64.powf(0.375) as f32));
    let a = h::angles(0.5, -0.25, inv);
    // 2 pi x 0.5 is 3.1415927 in f32 and 3.140625 in bf16; -pi / 2 becomes
    // -1.5703125
    assert_eq!(a[0], 3.140625);
    assert_eq!(a[8], -1.5703125);
    for j in 0..8 {
        assert_eq!(a[j], 3.140625 * inv[j]);
        assert_eq!(a[8 + j], -1.5703125 * inv[j]);
        assert_eq!(a[j], a[16 + j]);
        assert_eq!(a[8 + j], a[24 + j]);
    }
}

/// Upstream: `image_decoder_test.zig:45  test "picture decoder rotary table:
/// cells row-major at their ids, the suffix at (0, 0), cos and sin in bf16"`.
#[test]
fn rotary_cells_row_major_suffix_at_zero() {
    let mut cos = vec![0u16; (6 + h::SUFFIX) * 32];
    let mut sin = vec![0u16; cos.len()];
    h::rotary(2, 3, 100.0, &mut cos, &mut sin).unwrap();
    // token 4 is cell (1, 1): ids 0.5 on the 2-cell axis and 0 on the 3-cell
    let inv = h::inverse_frequencies(100.0);
    let angle: f32 = 3.140625 * inv[3];
    assert_eq!(
        bf16_round::bits(f64::from(angle).cos() as f32),
        cos[4 * 32 + 3]
    );
    assert_eq!(
        bf16_round::bits(f64::from(angle).sin() as f32),
        sin[4 * 32 + 19]
    );
    assert_eq!(cos[4 * 32 + 8], 0x3f80);
    // cell 3 is (1, 0): its w id on 3 cells is -2/3, which bf16's steps make
    // -0.6640625
    assert_eq!(h::axis_id(0, 3), -0.6640625);
    let turned: f32 = bf16_round::round32(h::TWO_PI * -0.6640625) * inv[5];
    assert_eq!(
        bf16_round::bits(f64::from(turned).cos() as f32),
        cos[3 * 32 + 13]
    );
    for t in 6..6 + h::SUFFIX {
        for i in 0..32 {
            assert_eq!(cos[t * 32 + i], 0x3f80);
            assert_eq!(sin[t * 32 + i], 0);
        }
    }
    assert_eq!(
        h::rotary(2, 3, 100.0, &mut cos[0..32], &mut sin[0..32]).err(),
        Some(h::Error::H3BadRotary)
    );
}

/// Upstream: `image_decoder_test.zig:66  test "picture decoder suffix: the
/// cells, then 4 registers, then one zero token; 1 to 16 cells a side"`.
#[test]
fn suffix_is_the_cells_then_registers_then_one_zero_token() {
    for t in 0..6 {
        assert_eq!(h::token(t, 6).unwrap(), h::Token::Cell(t));
    }
    for r in 0..4 {
        assert_eq!(h::token(6 + r, 6).unwrap(), h::Token::Register(r));
    }
    assert_eq!(h::token(10, 6).unwrap(), h::Token::Zero);
    assert_eq!(h::token(11, 6).err(), Some(h::Error::H3BadTokenIndex));
    assert_eq!(h::tokens(16, 16).unwrap(), 261);
    assert_eq!(h::tokens(1, 2).unwrap(), 7);
    assert_eq!(h::tokens(17, 16).err(), Some(h::Error::H3UnsupportedVae));
    assert_eq!(h::tokens(4, 0).err(), Some(h::Error::H3UnsupportedVae));
}

/// Upstream: `image_decoder_test.zig:77  test "picture decoder unpatchify: a
/// token's 768 values are colour, then row, then column of its 16 x 16
/// pixels"`.
#[test]
fn unpatchify_lays_a_tokens_values_out_by_colour_row_column() {
    // a 2 x 3 tile: 6 tokens, distinct bf16 bit patterns everywhere
    let rows: Vec<u16> = (0..6 * h::PATCH).map(|i| (i + 1) as u16).collect();
    let mut out = vec![0f32; rows.len()];
    h::unpatchify(&rows, 2, 3, &mut out).unwrap();
    // token (0, 1), red, pixel row 0, column 5 (its value 773, holding 774)
    // lands at row 0, column 16 + 5
    assert_eq!(out[21], bf16_round::value(774));
    // token (1, 0), green, pixel row 2, column 3 (its value 2,595) lands at
    // plane 1, row 16 + 2, column 3 of 48
    assert_eq!(out[1536 + 18 * 48 + 3], bf16_round::value(2596));
    // token (1, 2), blue, pixel row 15, column 15: the last value
    assert_eq!(out[out.len() - 1], bf16_round::value(rows.len() as u16));
    assert_eq!(
        h::unpatchify(&rows[1..], 2, 3, &mut out[1..]).err(),
        Some(h::Error::H3BadLatentLength)
    );
}

/// A header of `items` as F32: item `skip` left out, `bend` a row longer,
/// `retype` BF16; the mask, an encoder tensor (image_decoder_test.zig:96).
fn header(
    items: &[h::Item],
    skip: Option<usize>,
    bend: Option<usize>,
    retype: Option<usize>,
    extra: &str,
) -> Header {
    let mut json = String::from(
        "{\"decoder.mask_token\": {\"dtype\": \"F32\", \"shape\": [1, 1, 1024], \"data_offsets\": [0, 4096]}, \"encoder.conv_in.bias\": {\"dtype\": \"F32\", \"shape\": [128], \"data_offsets\": [4096, 4608]}",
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
        if Some(i) == skip {
            continue;
        }
        let mut n: usize = if Some(i) == retype { 2 } else { 4 };
        json.push_str(&format!(
            ", \"{}\": {{\"dtype\": \"{}\", \"shape\": [",
            it.name,
            if Some(i) == retype { "BF16" } else { "F32" }
        ));
        for (k, d) in it.part.shape.iter().enumerate() {
            let dim = if Some(i) == bend && k == 0 { d + 1 } else { *d };
            n *= dim;
            json.push_str(&format!("{}{dim}", if k == 0 { "" } else { ", " }));
        }
        json.push_str(&format!("], \"data_offsets\": [{at}, {}]}}", at + n));
        at += n;
    }
    json.push('}');
    parse_header(&json, at).unwrap()
}

/// Upstream: `image_decoder_test.zig:121  test "picture decoder tensors: the
/// released names and shapes, read in full; others refused, the mask
/// ignored"`.
#[test]
fn tensors_released_names_and_shapes_others_refused_mask_ignored() {
    let plan = h::Plan::init(vae::LAYERS).unwrap();
    let items = plan.items();
    // the released file's decoder side: 297 tensors read, decoder.mask_token
    // not
    assert_eq!(items.len(), 297);
    assert_eq!(items[0].name, "post_quant_conv.weight");
    assert_eq!(items[0].part.shape, [24, 24, 1, 1]);
    let qkv = &items[5 + 23 * 12 + 1];
    assert_eq!(qkv.name, "decoder.transformer_blocks.23.attn.to_qkv.weight");
    assert_eq!(qkv.part.shape, [3072, 1024]);
    assert_eq!(
        items[5 + 9].name,
        "decoder.transformer_blocks.0.ff.w2.weight"
    );
    assert_eq!(items[5 + 9].part.shape, [1024, 4096]);
    assert_eq!(items[items.len() - 2].name, "decoder.proj_out.weight");
    assert_eq!(items[items.len() - 2].part.shape, [768, 1024]);
    // places: aligned to 128 values, in order, none overlapping, the last
    // ending at the total
    for pair in items.windows(2) {
        let (p, q) = (&pair[0], &pair[1]);
        assert!(p.offset % 128 == 0 && p.offset + h::count(p.part) <= q.offset);
    }
    assert_eq!(
        plan.total(),
        (items[items.len() - 1].offset + 768).next_multiple_of(128)
    );
    let mut culprit = String::new();
    h::check(&header(&items, None, None, None, ""), &items, &mut culprit).unwrap();
    assert_eq!(
        h::check(
            &header(&items, Some(40), None, None, ""),
            &items,
            &mut culprit
        )
        .err(),
        Some(h::Error::H3MissingVaeTensor)
    );
    assert_eq!(culprit, items[40].name);
    assert_eq!(
        h::check(
            &header(&items, None, Some(41), None, ""),
            &items,
            &mut culprit
        )
        .err(),
        Some(h::Error::H3BadVaeTensor)
    );
    assert_eq!(culprit, items[41].name);
    assert_eq!(
        h::check(
            &header(&items, None, None, Some(42), ""),
            &items,
            &mut culprit
        )
        .err(),
        Some(h::Error::H3BadVaeTensor)
    );
    assert_eq!(culprit, items[42].name);
    let extra = "decoder.transformer_blocks.24.scale1";
    assert_eq!(
        h::check(
            &header(&items, None, None, None, extra),
            &items,
            &mut culprit
        )
        .err(),
        Some(h::Error::H3UnexpectedVaeTensor)
    );
    assert_eq!(culprit, extra);
}

/// Upstream: `image_decoder_test.zig:156  test "picture decoder geometry:
/// tiles of at most 16 cells, latent lengths, requested sizes refused when
/// malformed"`.
#[test]
fn geometry_tiles_of_at_most_16_cells_latent_lengths_sizes() {
    let mut c = vae::Config {
        mean: [0.0; 24],
        std: [1.0; 24],
        tile: 256,
        overlap: 64,
        rope_theta: 100.0,
    };
    // a 2048 x 2048 canvas: 11 x 11 tiles of 16 x 16 cells; a small one is a
    // single tile of its own size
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
    assert_eq!(
        h::tiles(&c, 128, 128).err(),
        Some(h::Error::H3UnsupportedVae)
    );
    assert_eq!(h::tiles(&c, 0, 4).err(), Some(h::Error::H3BadPictureGrid));
    assert_eq!(h::latent_length(6, 10).unwrap(), 24 * 6 * 10);
    assert_eq!(
        h::latent_length(usize::MAX / 2, 3).err(),
        Some(h::Error::H3BufferSizeOverflow)
    );
    assert_eq!(
        h::size("1280x720").unwrap(),
        h::Size {
            width: 1280,
            height: 720
        }
    );
    for bad in [
        "1280", "0x720", "x720", "1280x", "1280x-1", "65537x8", "12x8x4",
    ] {
        assert_eq!(
            h::size(bad).err(),
            Some(h::Error::H3BadPictureSize),
            "{bad}"
        );
    }
    assert_eq!(h::Plan::init(0).err(), Some(h::Error::H3UnsupportedVae));
}
