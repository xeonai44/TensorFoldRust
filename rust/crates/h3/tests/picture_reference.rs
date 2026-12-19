//! MiniMax-H3-Image's edit reference rules (picture_reference.zig): sizes,
//! crops, grids, layers, weights, rows.
//!
//! Port of `zig/src/families/h3/picture_reference_test.zig` (219 lines).

use tensorfold_h3::picture_reference as r;
use tensorfold_h3::picture_vae as vae;
use tensorfold_safetensors::{Header, parse_header};

/// One header entry: name, dtype, shape (the walk's `Entry`).
type E = (String, &'static str, Vec<usize>);

fn expect_size(want: [usize; 2], got: r::Size) {
    assert_eq!(want[0], got.width);
    assert_eq!(want[1], got.height);
}

/// Upstream: `picture_reference_test.zig:17  test "picture reference sizes:
/// the VAE bound's and the Qwen bound's examples, halves to even, refusals"`.
#[test]
fn reference_sizes_the_vae_and_qwen_bound_examples_halves_to_even_refusals() {
    expect_size([1024, 1536], r::bounded(512, 768, r::VAE_BOUND).unwrap());
    expect_size([2048, 2720], r::bounded(3000, 4000, r::VAE_BOUND).unwrap());
    expect_size([1536, 2048], r::bounded(1536, 2048, r::VAE_BOUND).unwrap());
    expect_size([1024, 1376], r::bounded(1500, 2000, r::QWEN_BOUND).unwrap());
    // inside the VAE's range a side need not be a multiple of 32
    expect_size([1500, 2000], r::bounded(1500, 2000, r::VAE_BOUND).unwrap());
    expect_size([1024, 1024], r::bounded(1024, 1024, r::QWEN_BOUND).unwrap());
    // 520 x 2 / 32 = 32.5 goes down to 32, 536 x 2 / 32 = 33.5 up to 34
    expect_size([1024, 1024], r::bounded(520, 512, r::VAE_BOUND).unwrap());
    expect_size([1088, 1024], r::bounded(536, 512, r::VAE_BOUND).unwrap());
    expect_size([1024, 4096], r::bounded(32, 128, r::VAE_BOUND).unwrap());
    assert_eq!(
        r::bounded(31, 2000, r::VAE_BOUND).err(),
        Some(r::Error::H3ReferenceTooSmall)
    );
    assert_eq!(
        r::bounded(2000, 20, r::QWEN_BOUND).err(),
        Some(r::Error::H3ReferenceTooSmall)
    );
    assert_eq!(
        r::bounded(32, 8192, r::VAE_BOUND).err(),
        Some(r::Error::H3ReferenceTooLarge)
    );
    assert_eq!(
        r::bounded(2048, 32769, r::VAE_BOUND).err(),
        Some(r::Error::H3ReferenceTooLarge)
    );
}

/// Upstream: `picture_reference_test.zig:35  test "picture reference grids:
/// 16-pixel crop, full grid, even grid"`.
#[test]
fn reference_grids_16_pixel_crop_full_grid_even_grid() {
    let square = r::cropped(r::Size {
        width: 1024,
        height: 1024,
    })
    .unwrap();
    assert_eq!(
        r::even_grid(r::full_grid(square)).unwrap(),
        r::Grid {
            rows: 64,
            columns: 64
        }
    );
    // width 1050, height 1000: 1040 x 992 pixels, 62 x 65 cells, then 62 rows
    // by 64 columns
    let wide = r::cropped(r::Size {
        width: 1050,
        height: 1000,
    })
    .unwrap();
    expect_size([1040, 992], wide);
    assert_eq!(
        r::full_grid(wide),
        r::Grid {
            rows: 62,
            columns: 65
        }
    );
    assert_eq!(
        r::even_grid(r::full_grid(wide)).unwrap(),
        r::Grid {
            rows: 62,
            columns: 64
        }
    );
    assert_eq!(
        r::even_grid(r::Grid {
            rows: 3,
            columns: 5
        })
        .unwrap(),
        r::Grid {
            rows: 2,
            columns: 4
        }
    );
    assert_eq!(
        r::cropped(r::Size {
            width: 15,
            height: 40
        })
        .err(),
        Some(r::Error::H3ReferenceTooSmall)
    );
    assert_eq!(
        r::even_grid(r::Grid {
            rows: 1,
            columns: 8
        })
        .err(),
        Some(r::Error::H3ReferenceTooSmall)
    );
}

/// Upstream: `picture_reference_test.zig:48  test "picture reference input:
/// cropped top-left to 16s, x / 255 then ImageNet's statistics, in fp32"`.
#[test]
fn reference_input_cropped_to_16s_then_imagenet_statistics() {
    let (w, h) = (18, 17);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 256) as u8).collect();
    let mut out = vec![0f32; 16 * 16 * 3];
    expect_size([16, 16], r::input(&rgb, w, h, &mut out).unwrap());
    for y in 0..16 {
        for col in 0..16 {
            for c in 0..3 {
                let b = f32::from(rgb[(y * w + col) * 3 + c]);
                assert_eq!(
                    (b / 255.0 - vae::PIXEL_MEAN[c]) / vae::PIXEL_STD[c],
                    out[(y * 16 + col) * 3 + c]
                );
            }
        }
    }
    assert_eq!(
        r::input(&rgb, w, h, &mut out[1..]).err(),
        Some(r::Error::H3BadPictureSize)
    );
    assert_eq!(
        r::input(&rgb[3..], w, h, &mut out).err(),
        Some(r::Error::H3BadPictureSize)
    );
}

/// Upstream: `picture_reference_test.zig:66  test "picture reference reflect
/// padding: -1 reads 1, n reads n - 2, the inside as is"`.
#[test]
fn reference_reflect_padding() {
    assert_eq!(r::reflect(-1, 5), 1);
    assert_eq!(r::reflect(5, 5), 3);
    for i in 0..5 {
        assert_eq!(r::reflect(i, 5), i as usize);
    }
    // a downsample's right and bottom pad, and the smallest axis reflect allows
    assert_eq!(r::reflect(256, 256), 254);
    assert_eq!(r::reflect(-1, 2), 1);
    assert_eq!(r::reflect(2, 2), 0);
}

/// A safetensors header for `entries`, laid end to end (picture_reference_test.zig:83).
fn header(entries: &[E]) -> Header {
    let mut json = String::from("{");
    let mut at: usize = 0;
    for (i, (name, dtype, shape)) in entries.iter().enumerate() {
        let mut n: usize = if *dtype == "BF16" { 2 } else { 4 };
        for d in shape {
            n *= d;
        }
        let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
        json.push_str(&format!(
            "{}{name:?}:{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}",
            if i == 0 { "" } else { "," },
            dims.join(","),
            at + n
        ));
        at += n;
    }
    json.push('}');
    parse_header(&json, at).unwrap()
}

/// The released encoder's entries, with `change` applied to the one named
/// (None drops it), plus the decoder's (picture_reference_test.zig:96).
fn released(name: &str, change: Option<E>) -> Vec<E> {
    let mut list: Vec<E> = vec![
        ("decoder.norm_out.weight".to_owned(), "F32", vec![1024]),
        (
            "post_quant_conv.weight".to_owned(),
            "F32",
            vec![24, 24, 1, 1],
        ),
    ];
    for it in r::items(r::RELEASED).unwrap() {
        for part in [".weight", ".bias"] {
            let full = format!("{}{part}", it.name);
            let dims = if part.as_bytes()[1] == b'w' {
                r::weight_shape(&it).slice().to_vec()
            } else {
                vec![it.cout]
            };
            if full != name {
                list.push((full, "F32", dims));
            } else if let Some((n, d, sh)) = &change {
                list.push((n.clone(), d, sh.clone()));
            }
        }
    }
    list
}

/// Upstream: `picture_reference_test.zig:110  test "picture reference
/// layers: the released names and shapes pass the header check, every
/// difference refused"`.
#[test]
fn reference_layers_pass_the_header_check_every_difference_refused() {
    let list = r::items(r::RELEASED).unwrap();
    assert_eq!(list.len(), 59);
    assert_eq!(list[0].name, "encoder.conv_in");
    assert_eq!(list[0].cin, 3);
    let mut shortcuts: usize = 0;
    let mut downs: usize = 0;
    for it in &list {
        if it.name.ends_with("nin_shortcut") {
            shortcuts += 1;
            assert!(it.kind == r::Kind::Conv1 && it.cin * 2 == it.cout);
        }
        if it.name.ends_with("downsample.conv") {
            downs += 1;
        }
    }
    assert_eq!(shortcuts, 3);
    assert_eq!(downs, 4);
    assert_eq!(list[14].name, "encoder.down.1.block.0.nin_shortcut");
    assert_eq!(list[58].name, "quant_conv");
    assert_eq!(list[57].cin, 1024);
    let mut culprit = String::new();
    let good = header(&released("", None));
    r::check_header(&good, &mut culprit).unwrap();
    let conv_in = "encoder.conv_in.weight";
    assert_eq!(
        r::check_header(&header(&released(conv_in, None)), &mut culprit).err(),
        Some(r::Error::H3MissingEncoderTensor)
    );
    assert_eq!(culprit, conv_in);
    let flat: E = (conv_in.to_owned(), "F32", vec![128, 3, 3, 3]);
    assert_eq!(
        r::check_header(&header(&released(conv_in, Some(flat))), &mut culprit).err(),
        Some(r::Error::H3BadEncoderTensor)
    );
    let half: E = ("quant_conv.bias".to_owned(), "BF16", vec![48]);
    assert_eq!(
        r::check_header(
            &header(&released("quant_conv.bias", Some(half))),
            &mut culprit
        )
        .err(),
        Some(r::Error::H3BadEncoderTensor)
    );
    assert_eq!(culprit, "quant_conv.bias");
    let mut extra = released("", None);
    extra.push((
        "encoder.mid.block_1.conv1.weight".to_owned(),
        "F32",
        vec![8, 8, 3, 3, 3],
    ));
    assert_eq!(
        r::check_header(&header(&extra), &mut culprit).err(),
        Some(r::Error::H3UnexpectedEncoderTensor)
    );
    assert_eq!(
        r::items(r::Arch {
            widths: [128, 256, 256, 500, 512, 1024]
        })
        .err(),
        Some(r::Error::H3BadEncoderWidths)
    );
}

/// Upstream: `picture_reference_test.zig:149  test "picture reference
/// weights: a 3x3x3 kernel's last time slice, a 1x1x1 kernel, rows padded to
/// 64"`.
#[test]
fn reference_weights_3x3x3_last_time_slice_1x1x1_rows_padded_to_64() {
    let conv = r::Item {
        name: "c".to_owned(),
        kind: r::Kind::Conv3,
        cin: 2,
        cout: 3,
    };
    let mut w = vec![0f32; 3 * 2 * 27];
    for co in 0..3 {
        for ci in 0..2 {
            for t in 0..3 {
                for tap in 0..9 {
                    w[((co * 2 + ci) * 3 + t) * 9 + tap] =
                        (co * 1000 + ci * 100 + t * 10 + tap) as f32;
                }
            }
        }
    }
    let mut out = vec![0f32; 9 * 2 * 64];
    r::pack(&conv, &w, &mut out).unwrap();
    for tap in 0..9 {
        for ci in 0..2 {
            for co in 0..64 {
                let want: f32 = if co < 3 {
                    (co * 1000 + ci * 100 + 20 + tap) as f32
                } else {
                    0.0
                };
                assert_eq!(want, out[(tap * 2 + ci) * 64 + co]);
            }
        }
    }
    let one = r::Item {
        name: "q".to_owned(),
        kind: r::Kind::Conv1,
        cin: 2,
        cout: 65,
    };
    let w1: Vec<f32> = (0..65 * 2).map(|i| i as f32).collect();
    let mut out1 = vec![0f32; 2 * 128];
    r::pack(&one, &w1, &mut out1).unwrap();
    assert_eq!(out1[128 + 64], (64 * 2 + 1) as f32);
    assert_eq!(out1[128 + 65], 0.0);
    assert_eq!(
        r::pack(&conv, &w[1..], &mut out).err(),
        Some(r::Error::H3BadEncoderTensor)
    );
    let norm = r::Item {
        name: "n".to_owned(),
        kind: r::Kind::Norm,
        cin: 2,
        cout: 2,
    };
    assert_eq!(
        r::pack(&norm, &w1[0..2], &mut out1[0..2]).err(),
        Some(r::Error::H3BadEncoderTensor)
    );
}

/// Upstream: `picture_reference_test.zig:175  test "picture reference
/// config: encoder tiling must stay on"`.
#[test]
fn reference_config_encoder_tiling_must_stay_on() {
    r::check_tiling("{\"vae_encoder_tiling\": 1}").unwrap();
    assert_eq!(
        r::check_tiling("{\"vae_encoder_tiling\": 0}").err(),
        Some(r::Error::H3UnsupportedVae)
    );
    assert_eq!(
        r::check_tiling("{\"vae_decoder_tiling\": 1}").err(),
        Some(r::Error::H3BadVaeConfig)
    );
}

/// Upstream: `picture_reference_test.zig:183  test "picture reference clean
/// rows: sampled as fp16, normalised, the full grid cropped top-left to even,
/// patchified"`.
#[test]
fn reference_clean_rows_sampled_normalised_cropped_patchified() {
    let mut c = vae::Config {
        mean: [0.0; 24],
        std: [0.0; 24],
        tile: 256,
        overlap: 64,
        rope_theta: 100.0,
    };
    for i in 0..24 {
        c.mean[i] = i as f32 * 0.1 - 1.0;
        c.std[i] = 0.5 + i as f32 * 0.05;
    }
    let full = r::Grid {
        rows: 3,
        columns: 5,
    };
    let n = 24 * 15;
    let m: Vec<f32> = (0..2 * n).map(|i| (i % 97) as f32 * 0.0137 - 0.5).collect();
    let noise: Vec<f32> = (0..n).map(|i| (i % 13) as f32 * 0.21 - 1.3).collect();
    let got = r::clean(&c, &m, full, &noise).unwrap();
    assert_eq!(
        got.grid,
        r::Grid {
            rows: 2,
            columns: 4
        }
    );
    assert_eq!(got.rows.len(), 2 * 96);
    for pc in 0..2 {
        for ch in 0..24 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let at = (ch * 3 + dy) * 5 + 2 * pc + dx;
                    let s = (0.5 * m[n + at].clamp(-30.0, 20.0)).exp();
                    let kept: f32 = tensorfold_core::tfq4_format::half_to_f32(
                        tensorfold_h3::picture_vae::f16_bits(m[at] + s * noise[at]),
                    );
                    assert_eq!(
                        (kept - c.mean[ch]) / c.std[ch],
                        got.rows[pc * 96 + ch * 4 + dy * 2 + dx]
                    );
                }
            }
        }
    }
    assert_eq!(
        r::clean(&c, &m[1..], full, &noise).err(),
        Some(r::Error::H3BadLatentLength)
    );
    assert_eq!(
        r::clean(
            &c,
            &m[0..2 * 24 * 5],
            r::Grid {
                rows: 1,
                columns: 5
            },
            &noise[0..24 * 5]
        )
        .err(),
        Some(r::Error::H3ReferenceTooSmall)
    );
}

/// Upstream: `picture_reference_test.zig:211  test "picture reference
/// anchors: 0.999 of the clean row and 1 - 0.999 in fp32 of the noise"`.
#[test]
fn reference_anchors_0999_of_the_clean_row_and_the_noise_rest() {
    assert_eq!(1.0f64 - f64::from(0.999f32), f64::from(r::ANCHOR_NOISE));
    let noise_rest = r::ANCHOR_NOISE;
    assert_ne!(noise_rest.to_bits(), 0.001f32.to_bits());
    let mut out = [0f32; 2];
    r::anchors(&[2.0, -1.0], &[4.0, 0.5], &mut out).unwrap();
    assert_eq!(0.999f32 * 2.0 + r::ANCHOR_NOISE * 4.0, out[0]);
    assert_eq!(-0.999f32 + r::ANCHOR_NOISE * 0.5, out[1]);
    assert_eq!(
        r::anchors(&[1.0], &[1.0, 2.0], &mut out).err(),
        Some(r::Error::H3BadLatentLength)
    );
}
