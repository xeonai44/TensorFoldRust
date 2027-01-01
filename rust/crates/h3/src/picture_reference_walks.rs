//! Mirrored walks for `picture_reference.zig` from `picture_reference_test.zig`
//! (9 inline tests): copy sizing, grids, encoder input, reflect padding, the
//! 59-layer encoder header, weight packing, tiling admission, clean rows and
//! anchor rows.
//!
//! Upstream: `zig/src/families/h3/picture_reference_test.zig:17`–`:219`.

use tensorfold_core::tfq4_format::half_to_f32;
use tensorfold_safetensors::{Header, parse_header};

use crate::picture::Grid;
use crate::picture_reference as r;
use crate::picture_vae as vae;

type Entry = (String, String, Vec<usize>);

/// Upstream `picture_reference_test.zig:99`: a safetensors header for
/// `entries` (name, dtype, shape), laid end to end.
fn header(entries: &[Entry]) -> Header {
    let mut json = String::from("{");
    let mut at: usize = 0;
    for (i, (name, dtype, dims)) in entries.iter().enumerate() {
        let base: usize = if dtype == "BF16" { 2 } else { 4 };
        let n: usize = base * dims.iter().product::<usize>();
        let shape = dims
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape}],\"data_offsets\":[{at},{}]}}",
            at + n
        ));
        at += n;
    }
    json.push('}');
    parse_header(&json, at).expect("a well-formed header")
}

/// Upstream `picture_reference_test.zig:112`: the released encoder's
/// entries, with `change` applied to the one named (none drops it), plus
/// two decoder-side keys.
fn released(name: &str, change: Option<Entry>) -> Vec<Entry> {
    let mut list: Vec<Entry> = vec![
        (
            "decoder.norm_out.weight".to_owned(),
            "F32".to_owned(),
            vec![1024],
        ),
        (
            "post_quant_conv.weight".to_owned(),
            "F32".to_owned(),
            vec![24, 24, 1, 1],
        ),
    ];
    for it in r::items(r::RELEASED).unwrap() {
        for part in [".weight", ".bias"] {
            let full = format!("{}{part}", it.name);
            let shape = r::weight_shape(&it);
            let dims = if part.as_bytes()[1] == b'w' {
                shape.slice().to_vec()
            } else {
                vec![it.cout]
            };
            let e = (full.clone(), "F32".to_owned(), dims);
            if full != name {
                list.push(e);
            } else if let Some(change) = change.as_ref() {
                list.push(change.clone());
            }
        }
    }
    list
}

fn expect_size(want: (usize, usize), got: r::Size) {
    assert_eq!((got.width, got.height), want);
}

/// Mirrors `picture_reference_test.zig:17` "picture reference sizes: the
/// VAE bound's and the Qwen bound's examples, halves to even, refusals".
#[test]
fn picture_reference_sizes_follow_vae_and_qwen_bounds() {
    expect_size((1024, 1536), r::bounded(512, 768, r::VAE_BOUND).unwrap());
    expect_size((2048, 2720), r::bounded(3000, 4000, r::VAE_BOUND).unwrap());
    expect_size((1536, 2048), r::bounded(1536, 2048, r::VAE_BOUND).unwrap());
    expect_size((1024, 1376), r::bounded(1500, 2000, r::QWEN_BOUND).unwrap());
    expect_size((1500, 2000), r::bounded(1500, 2000, r::VAE_BOUND).unwrap());
    expect_size((1024, 1024), r::bounded(1024, 1024, r::QWEN_BOUND).unwrap());
    expect_size((1024, 1024), r::bounded(520, 512, r::VAE_BOUND).unwrap());
    expect_size((1088, 1024), r::bounded(536, 512, r::VAE_BOUND).unwrap());
    expect_size((1024, 4096), r::bounded(32, 128, r::VAE_BOUND).unwrap());
    assert_eq!(
        r::bounded(31, 2000, r::VAE_BOUND),
        Err(r::Error::H3ReferenceTooSmall)
    );
    assert_eq!(
        r::bounded(2000, 20, r::QWEN_BOUND),
        Err(r::Error::H3ReferenceTooSmall)
    );
    assert_eq!(
        r::bounded(32, 8192, r::VAE_BOUND),
        Err(r::Error::H3ReferenceTooLarge)
    );
    assert_eq!(
        r::bounded(2048, 32769, r::VAE_BOUND),
        Err(r::Error::H3ReferenceTooLarge)
    );
}

/// Mirrors `picture_reference_test.zig:35` "picture reference grids:
/// 16-pixel crop, full grid, even grid".
#[test]
fn picture_reference_crops_and_even_grids() {
    let square = r::cropped(r::Size {
        width: 1024,
        height: 1024,
    })
    .unwrap();
    assert_eq!(
        r::even_grid(r::full_grid(square)),
        Ok(Grid {
            rows: 64,
            columns: 64,
        })
    );
    let wide = r::cropped(r::Size {
        width: 1050,
        height: 1000,
    })
    .unwrap();
    expect_size((1040, 992), wide);
    assert_eq!(
        r::full_grid(wide),
        Grid {
            rows: 62,
            columns: 65,
        }
    );
    assert_eq!(
        r::even_grid(r::full_grid(wide)),
        Ok(Grid {
            rows: 62,
            columns: 64,
        })
    );
    assert_eq!(
        r::even_grid(Grid {
            rows: 3,
            columns: 5,
        }),
        Ok(Grid {
            rows: 2,
            columns: 4,
        })
    );
    assert_eq!(
        r::cropped(r::Size {
            width: 15,
            height: 40,
        }),
        Err(r::Error::H3ReferenceTooSmall)
    );
    assert_eq!(
        r::even_grid(Grid {
            rows: 1,
            columns: 8,
        }),
        Err(r::Error::H3ReferenceTooSmall)
    );
}

/// Mirrors `picture_reference_test.zig:48` "picture reference input: cropped
/// top-left to 16s, x / 255 then ImageNet's statistics, in fp32".
#[test]
fn picture_reference_input_crops_and_normalises_rgb() {
    let w = 18;
    let h = 17;
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i * 37) % 256) as u8).collect();
    let mut out = vec![0f32; 16 * 16 * 3];
    expect_size((16, 16), r::input(&rgb, w, h, &mut out).unwrap());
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
    let mut short_user = vec![0f32; out.len() - 1];
    assert_eq!(
        r::input(&rgb, w, h, &mut short_user),
        Err(r::Error::H3BadPictureSize)
    );
    let mut untouched = vec![0f32; out.len()];
    assert_eq!(
        r::input(&rgb[3..], w, h, &mut untouched),
        Err(r::Error::H3BadPictureSize)
    );
}

/// Mirrors `picture_reference_test.zig:66` "picture reference reflect
/// padding: -1 reads 1, n reads n - 2, the inside as is".
#[test]
fn picture_reference_reflect_padding_reads_mirrored_edges() {
    assert_eq!(r::reflect(-1, 5), 1);
    assert_eq!(r::reflect(5, 5), 3);
    for i in 0..5 {
        assert_eq!(r::reflect(i, 5), i as usize);
    }
    assert_eq!(r::reflect(256, 256), 254);
    assert_eq!(r::reflect(-1, 2), 1);
    assert_eq!(r::reflect(2, 2), 0);
}

/// Mirrors `picture_reference_test.zig:110` "picture reference layers: the
/// released names and shapes pass the header check, every difference
/// refused".
#[test]
fn picture_reference_layers_pass_header_check_and_refuse_differences() {
    let list = r::items(r::RELEASED).unwrap();
    assert_eq!(list.len(), 59);
    assert_eq!(list[0].name, "encoder.conv_in");
    assert_eq!(list[0].cin, 3);
    let mut shortcuts = 0usize;
    let mut downs = 0usize;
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
    let missing = header(&released(conv_in, None));
    assert_eq!(
        r::check_header(&missing, &mut culprit),
        Err(r::Error::H3MissingEncoderTensor)
    );
    assert_eq!(culprit, conv_in);
    let flat = header(&released(
        conv_in,
        Some((conv_in.to_owned(), "F32".to_owned(), vec![128, 3, 3, 3])),
    ));
    assert_eq!(
        r::check_header(&flat, &mut culprit),
        Err(r::Error::H3BadEncoderTensor)
    );
    let half = header(&released(
        "quant_conv.bias",
        Some(("quant_conv.bias".to_owned(), "BF16".to_owned(), vec![48])),
    ));
    assert_eq!(
        r::check_header(&half, &mut culprit),
        Err(r::Error::H3BadEncoderTensor)
    );
    assert_eq!(culprit, "quant_conv.bias");
    let mut extra = released("", None);
    extra.push((
        "encoder.mid.block_1.conv1.weight".to_owned(),
        "F32".to_owned(),
        vec![8, 8, 3, 3, 3],
    ));
    let extra = header(&extra);
    assert_eq!(
        r::check_header(&extra, &mut culprit),
        Err(r::Error::H3UnexpectedEncoderTensor)
    );
    assert_eq!(
        r::items(r::Arch {
            widths: [128, 256, 256, 500, 512, 1024],
        }),
        Err(r::Error::H3BadEncoderWidths)
    );
}

/// Mirrors `picture_reference_test.zig:149` "picture reference weights: a
/// 3x3x3 kernel's last time slice, a 1x1x1 kernel, rows padded to 64".
#[test]
fn picture_reference_weights_pack_last_slice_and_pad_rows() {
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
                let want = if co < 3 {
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
    assert_eq!(out1[128 + 64], 64.0 * 2.0 + 1.0);
    assert_eq!(out1[128 + 65], 0.0);
    assert_eq!(
        r::pack(&conv, &w[1..], &mut out),
        Err(r::Error::H3BadEncoderTensor)
    );
    let norm = r::Item {
        name: "n".to_owned(),
        kind: r::Kind::Norm,
        cin: 2,
        cout: 2,
    };
    assert_eq!(
        r::pack(&norm, &w1[..2], &mut out1[..2]),
        Err(r::Error::H3BadEncoderTensor)
    );
}

/// Mirrors `picture_reference_test.zig:175` "picture reference config:
/// encoder tiling must stay on".
#[test]
fn picture_reference_encoder_tiling_must_stay_on() {
    r::check_tiling("{\"vae_encoder_tiling\": 1}").unwrap();
    assert_eq!(
        r::check_tiling("{\"vae_encoder_tiling\": 0}"),
        Err(r::Error::H3UnsupportedVae)
    );
    assert_eq!(
        r::check_tiling("{\"vae_decoder_tiling\": 1}"),
        Err(r::Error::H3BadVaeConfig)
    );
}

/// Mirrors `picture_reference_test.zig:183` "picture reference clean rows:
/// sampled as fp16, normalised, the full grid cropped top-left to even,
/// patchified".
#[test]
fn picture_reference_clean_rows_sample_round_normalise_and_patchify() {
    let mut c = vae::Config {
        mean: [0.0; vae::LATENT_CHANNELS],
        std: [0.0; vae::LATENT_CHANNELS],
        tile: 256,
        overlap: 64,
        rope_theta: 100.0,
    };
    for i in 0..vae::LATENT_CHANNELS {
        c.mean[i] = i as f32 * 0.1 - 1.0;
        c.std[i] = 0.5 + i as f32 * 0.05;
    }
    let full = Grid {
        rows: 3,
        columns: 5,
    };
    let n = 24 * 15;
    let m: Vec<f32> = (0..2 * n).map(|i| (i % 97) as f32 * 0.0137 - 0.5).collect();
    let noise: Vec<f32> = (0..n).map(|i| (i % 13) as f32 * 0.21 - 1.3).collect();
    let got = r::clean(&c, &m, full, &noise).unwrap();
    assert_eq!(
        got.grid,
        Grid {
            rows: 2,
            columns: 4,
        }
    );
    assert_eq!(got.rows.len(), 2 * 96);
    for pc in 0..2 {
        for ch in 0..24 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let at = (ch * 3 + dy) * 5 + 2 * pc + dx;
                    let s = (0.5 * m[n + at].clamp(-30.0, 20.0)).exp();
                    // upstream rounds the sampled value through fp16
                    let kept = half_to_f32(vae::f16_bits(m[at] + s * noise[at]));
                    let want = (kept - c.mean[ch]) / c.std[ch];
                    assert_eq!(got.rows[pc * 96 + ch * 4 + dy * 2 + dx], want);
                }
            }
        }
    }
    assert_eq!(
        r::clean(&c, &m[1..], full, &noise),
        Err(r::Error::H3BadLatentLength)
    );
    assert_eq!(
        r::clean(
            &c,
            &m[..2 * 24 * 5],
            Grid {
                rows: 1,
                columns: 5,
            },
            &noise[..24 * 5],
        ),
        Err(r::Error::H3ReferenceTooSmall)
    );
}

/// Mirrors `picture_reference_test.zig:211` "picture reference anchors:
/// 0.999 of the clean row and 1 - 0.999 in fp32 of the noise".
#[test]
fn picture_reference_anchors_use_f32_complement() {
    assert_eq!(1.0f64 - f64::from(0.999f32), f64::from(r::ANCHOR_NOISE));
    assert_ne!(r::ANCHOR_NOISE.to_bits(), 0.001f32.to_bits());
    let mut out = [0f32; 2];
    r::anchors(&[2.0, -1.0], &[4.0, 0.5], &mut out).unwrap();
    assert_eq!(out[0], 0.999 * 2.0 + r::ANCHOR_NOISE * 4.0);
    assert_eq!(out[1], -0.999 + r::ANCHOR_NOISE * 0.5);
    assert_eq!(
        r::anchors(&[1.0], &[1.0, 2.0], &mut out),
        Err(r::Error::H3BadLatentLength)
    );
}
