//! Mirrored walks for `picture_vae.zig` from `picture_vae_test.zig` (5
//! inline tests): config admission, tile splits, the band-weight assembler,
//! byte quantisation, statistics and the fp16 posterior sample.
//!
//! Upstream: `zig/src/families/h3/picture_vae_test.zig:25`–`:143`.

use crate::picture_vae as v;

const CONFIG_BASE: &str = r#"{"_class_name": "MiniMaxH3ImageVAE", "latent_channels": 24, "latents_mean": [__MEAN__], "latents_std": [__MEAN__],
"vae_tile_size": 256, "vae_tile_overlap_min": 64, "vae_token_drop": 0, "vit_decoder_2d": true,
"vae_decoder_tiling": 1, "vit_decoder_kwargs": {"dim_head": 64, "ffn_activation_fn": "silu",
"ffn_use_gated": true, "heads": 16, "norm_affine": true, "norm_type": "rms_norm", "num_layers": 24,
"qk_norm_affine": false, "qk_norm_type": "rms_norm", "rope_dim_ratio": 0.5, "rope_theta": 100.0}}"#;

fn config_json(change: Option<(&str, &str)>) -> String {
    let mean = vec!["0.5"; 24].join(", ");
    let base = CONFIG_BASE.replace("__MEAN__", &mean);
    match change {
        None => base,
        Some((from, to)) => base.replace(from, to),
    }
}

fn expect_split(length: usize, starts: &[usize], overlaps: &[usize]) {
    let s = v::split(length, 256, 64).unwrap();
    assert_eq!(s.len(), starts.len());
    for (span, (start, overlap)) in s.iter().zip(starts.iter().zip(overlaps)) {
        assert_eq!(span.start, *start);
        assert_eq!(span.overlap, *overlap);
    }
}

/// Mirrors `picture_vae_test.zig:25` "picture vae config: the released
/// geometry, and every difference refused".
#[test]
fn picture_vae_config_admits_released_geometry_and_refuses_changes() {
    let c = v::config(&config_json(None)).unwrap();
    assert_eq!(c.tile, 256);
    assert_eq!(c.overlap, 64);
    assert_eq!(c.rope_theta, 100.0);
    assert_eq!(c.std[23], 0.5);
    for change in [
        ("MiniMaxH3ImageVAE", "AutoencoderKL"),
        ("\"vae_token_drop\": 0", "\"vae_token_drop\": 1"),
        ("\"qk_norm_affine\": false", "\"qk_norm_affine\": true"),
        ("\"num_layers\": 24", "\"num_layers\": 26"),
        ("\"rope_dim_ratio\": 0.5", "\"rope_dim_ratio\": 1.0"),
        ("\"vit_decoder_2d\": true", "\"vit_decoder_2d\": false"),
    ] {
        assert_eq!(
            v::config(&config_json(Some(change))),
            Err(v::Error::H3UnsupportedVae)
        );
    }
    for change in [
        ("\"vae_tile_size\": 256", "\"vae_tile_size\": 250"),
        (
            "\"vae_tile_overlap_min\": 64",
            "\"vae_tile_overlap_min\": 256",
        ),
        ("[0.5, 0.5", "[0.5"),
        ("\"rope_theta\": 100.0", "\"rope_theta\": 0"),
    ] {
        assert_eq!(
            v::config(&config_json(Some(change))),
            Err(v::Error::H3BadVaeConfig)
        );
    }
}

/// Mirrors `picture_vae_test.zig:56` "picture vae tiles: 1024, 2048 and
/// 4096 pixels at 256 with at least 64 shared".
#[test]
fn picture_vae_tiles_split_1024_2048_and_4096_with_minimum_overlap() {
    expect_split(1024, &[0, 192, 384, 576, 768], &[64, 64, 64, 64, 0]);
    expect_split(
        2048,
        &[0, 176, 352, 528, 704, 880, 1056, 1232, 1408, 1600, 1792],
        &[80, 80, 80, 80, 80, 80, 80, 80, 64, 64, 0],
    );
    let big = v::split(4096, 256, 64).unwrap();
    assert_eq!(big.len(), 21);
    for span in &big[..20] {
        assert_eq!(span.overlap, 64);
    }
    let one = v::split(192, 256, 64).unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].len, 192);
    assert_eq!(v::split(1000, 256, 64), Err(v::Error::H3BadTiles));
}

/// Mirrors `picture_vae_test.zig:70` "picture vae tiles: every 32-pixel
/// length ends its last tile on the edge, overlaps at least the least".
#[test]
fn picture_vae_tiles_end_on_edge_with_aligned_overlaps() {
    let mut n = 32;
    while n <= 8192 {
        let s = v::split(n, 256, 64).unwrap();
        let last = s[s.len() - 1];
        assert_eq!(last.start + last.len, n);
        for pair in s.windows(2) {
            let (x, y) = (&pair[0], &pair[1]);
            assert!(x.overlap >= 64 && x.overlap % 16 == 0 && x.overlap < 256);
            assert_eq!(x.start + x.len - x.overlap, y.start);
        }
        n += 32;
    }
}

/// Mirrors `picture_vae_test.zig:85` "picture vae assembly: band weights,
/// copies of one picture reassemble it, a band blends its two tiles".
#[test]
fn picture_vae_assembly_weights_reassemble_and_blend_a_band() {
    assert_eq!(v::Assembler::weights(0, 80), [1.0, 0.0]);
    assert_eq!(
        v::Assembler::weights(40, 80),
        [(1.0f64 - 40.0 / 80.0) as f32, (40.0f64 / 80.0) as f32]
    );
    let rows = v::split(1024, 256, 64).unwrap();
    let src: Vec<f32> = (0..2 * 1024 * 1024).map(|i| (i % 7) as f32).collect();
    let mut out = vec![0f32; src.len()];
    {
        let mut asm = v::Assembler::init(&rows, &rows, 2, &mut out).unwrap();
        let mut tile = vec![0f32; 2 * 256 * 256];
        for (ri, r) in rows.iter().enumerate() {
            for (ci, c) in rows.iter().enumerate() {
                for ch in 0..2 {
                    for y in 0..256 {
                        for col in 0..256 {
                            tile[(ch * 256 + y) * 256 + col] =
                                src[(ch * 1024 + r.start + y) * 1024 + c.start + col];
                        }
                    }
                }
                asm.place(ri, ci, &tile).unwrap();
            }
        }
    }
    for (o, s) in out.iter().zip(&src) {
        assert!((o - s).abs() <= 1e-5);
    }
    let cols = v::split(448, 256, 64).unwrap();
    let one = [v::Span {
        start: 0,
        len: 16,
        overlap: 0,
    }];
    let mut two = vec![0f32; 16 * 448];
    {
        let mut pair = v::Assembler::init(&one, &cols, 1, &mut two).unwrap();
        let left = vec![0f32; 16 * 256];
        let right = vec![1f32; 16 * 256];
        pair.place(0, 0, &left).unwrap();
        pair.place(0, 1, &right).unwrap();
    }
    assert_eq!(cols[1].start, 192);
    for p in 0..64 {
        assert_eq!(v::Assembler::weights(p, 64)[1], two[5 * 448 + 192 + p]);
    }
    assert_eq!(two[5 * 448 + 191], 0.0);
    assert_eq!(two[5 * 448 + 447], 1.0);
}

/// Mirrors `picture_vae_test.zig:122` "picture vae bytes truncate;
/// statistics go both ways; the posterior is kept as fp16".
#[test]
fn picture_vae_bytes_statistics_and_fp16_posterior() {
    assert_eq!(v::quantise(0.0), 0);
    assert_eq!(v::quantise(0.5), 127);
    assert_eq!(v::quantise(254.9 / 255.0), 254);
    assert_eq!(v::quantise(1.0), 255);
    assert_eq!(v::quantise(-0.25), 0);
    assert_eq!(v::byte(100.0, 0), 255);
    assert_eq!(v::byte(-100.0, 2), 0);
    let mut c = v::Config {
        mean: [0.25; v::LATENT_CHANNELS],
        std: [2.0; v::LATENT_CHANNELS],
        tile: 256,
        overlap: 64,
        rope_theta: 100.0,
    };
    c.mean[1] = -1.0;
    let mut lat = [0.5f32; 48];
    v::denormalize(&c, &mut lat).unwrap();
    assert_eq!(lat[0], 1.25);
    assert_eq!(lat[2], 0.0);
    v::normalize(&c, &mut lat).unwrap();
    for p in lat {
        assert_eq!(p, 0.5);
    }
    let mut out = [0f32; 3];
    v::posterior(
        &[1.0, 0.0, 0.0],
        &[0.0, 100.0, -100.0],
        &[1.0 / 3.0, 1.0, 1.0],
        &mut out,
    )
    .unwrap();
    // fp16 bits 0x3d55, 0x7561 and 0x0005 in f32.
    assert_eq!(out[0], f32::from_bits(0x3faa_a000));
    assert_eq!(out[1], f32::from_bits(0x46ac_2000));
    assert_eq!(out[2], f32::from_bits(0x34a0_0000));
}
