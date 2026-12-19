//! MiniMax-H3-Image's VAE host rules (picture_vae.zig): config, tiles, blend,
//! statistics, bytes, posterior.
//!
//! Port of `zig/src/families/h3/picture_vae_test.zig` (143 lines).

use tensorfold_core::tfq4_format::half_to_f32;
use tensorfold_h3::picture_vae::{self as v, Assembler, Config, Span};

/// The released config JSON with `change` (a `from=>to` pair) applied
/// (picture_vae_test.zig:10).
fn config_json(change: &str) -> String {
    let mean = vec!["0.5"; 24].join(", ");
    let base = format!(
        "{{\"_class_name\": \"MiniMaxH3ImageVAE\", \"latent_channels\": 24, \"latents_mean\": [{mean}], \"latents_std\": [{mean}],\n\"vae_tile_size\": 256, \"vae_tile_overlap_min\": 64, \"vae_token_drop\": 0, \"vit_decoder_2d\": true,\n\"vae_decoder_tiling\": 1, \"vit_decoder_kwargs\": {{\"dim_head\": 64, \"ffn_activation_fn\": \"silu\",\n\"ffn_use_gated\": true, \"heads\": 16, \"norm_affine\": true, \"norm_type\": \"rms_norm\", \"num_layers\": 24,\n\"qk_norm_affine\": false, \"qk_norm_type\": \"rms_norm\", \"rope_dim_ratio\": 0.5, \"rope_theta\": 100.0}}}}"
    );
    if change.is_empty() {
        return base;
    }
    let (from, to) = change.split_once("=>").unwrap();
    base.replace(from, to)
}

/// Upstream: `picture_vae_test.zig:25  test "picture vae config: the released
/// geometry, and every difference refused"`.
#[test]
fn the_released_geometry_and_every_difference_refused() {
    let c = v::config(&config_json("")).unwrap();
    assert_eq!(c.tile, 256);
    assert_eq!(c.overlap, 64);
    assert_eq!(c.rope_theta, 100.0);
    assert_eq!(c.std[23], 0.5);
    for change in [
        "MiniMaxH3ImageVAE=>AutoencoderKL",
        "\"vae_token_drop\": 0=>\"vae_token_drop\": 1",
        "\"qk_norm_affine\": false=>\"qk_norm_affine\": true",
        "\"num_layers\": 24=>\"num_layers\": 26",
        "\"rope_dim_ratio\": 0.5=>\"rope_dim_ratio\": 1.0",
        "\"vit_decoder_2d\": true=>\"vit_decoder_2d\": false",
    ] {
        assert_eq!(
            v::config(&config_json(change)).err(),
            Some(v::Error::H3UnsupportedVae),
            "{change}"
        );
    }
    for change in [
        "\"vae_tile_size\": 256=>\"vae_tile_size\": 250",
        "\"vae_tile_overlap_min\": 64=>\"vae_tile_overlap_min\": 256",
        "[0.5, 0.5=>[0.5",
        "\"rope_theta\": 100.0=>\"rope_theta\": 0",
    ] {
        assert_eq!(
            v::config(&config_json(change)).err(),
            Some(v::Error::H3BadVaeConfig),
            "{change}"
        );
    }
}

/// One split's starts and overlaps (picture_vae_test.zig:45).
fn expect_split(length: usize, starts: &[usize], overlaps: &[usize]) {
    let s = v::split(length, 256, 64).unwrap();
    assert_eq!(s.len(), starts.len());
    for (span, (start, o)) in s.iter().zip(starts.iter().zip(overlaps)) {
        assert_eq!(span.start, *start);
        assert_eq!(span.overlap, *o);
    }
}

/// Upstream: `picture_vae_test.zig:56  test "picture vae tiles: 1024, 2048
/// and 4096 pixels at 256 with at least 64 shared"`.
#[test]
fn tiles_at_1024_2048_and_4096_pixels() {
    expect_split(1024, &[0, 192, 384, 576, 768], &[64, 64, 64, 64, 0]);
    expect_split(
        2048,
        &[0, 176, 352, 528, 704, 880, 1056, 1232, 1408, 1600, 1792],
        &[80, 80, 80, 80, 80, 80, 80, 80, 64, 64, 0],
    );
    let big = v::split(4096, 256, 64).unwrap();
    assert_eq!(big.len(), 21);
    for s in &big[..20] {
        assert_eq!(s.overlap, 64);
    }
    let one = v::split(192, 256, 64).unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].len, 192);
    assert_eq!(v::split(1000, 256, 64).err(), Some(v::Error::H3BadTiles));
}

/// Upstream: `picture_vae_test.zig:70  test "picture vae tiles: every 32-pixel
/// length ends its last tile on the edge, overlaps at least the least"`.
#[test]
fn every_32_pixel_length_ends_its_last_tile_on_the_edge() {
    let mut n: usize = 32;
    while n <= 8192 {
        let s = v::split(n, 256, 64).unwrap();
        let last = s[s.len() - 1];
        assert_eq!(last.start + last.len, n);
        for pair in s.windows(2) {
            let (x, y) = (pair[0], pair[1]);
            assert!(x.overlap >= 64 && x.overlap % 16 == 0 && x.overlap < 256);
            assert_eq!(x.start + x.len - x.overlap, y.start);
        }
        n += 32;
    }
}

/// Upstream: `picture_vae_test.zig:85  test "picture vae assembly: band
/// weights, copies of one picture reassemble it, a band blends its two tiles"`.
#[test]
fn assembly_band_weights_copies_and_blend() {
    assert_eq!(Assembler::weights(0, 80), [1.0, 0.0]);
    assert_eq!(
        Assembler::weights(40, 80),
        [(1.0f64 - 40.0 / 80.0) as f32, (40.0f64 / 80.0) as f32]
    );
    // a 2-channel 1024 x 1024 picture of small integers, cut into its tiles and
    // put back
    let rows = v::split(1024, 256, 64).unwrap();
    let src: Vec<f32> = (0..2 * 1024 * 1024).map(|i| (i % 7) as f32).collect();
    let mut out = vec![0f32; src.len()];
    let mut tile = vec![0f32; 2 * 256 * 256];
    {
        let mut asm = Assembler::init(&rows, &rows, 2, &mut out).unwrap();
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
        assert!((o - s).abs() <= 1e-5, "{o} {s}");
    }
    // two tiles of 0 and 1 side by side: column p of the band is
    // 0 * (1 - p / 64) + 1 * p / 64
    let cols = v::split(448, 256, 64).unwrap();
    let one = [Span {
        start: 0,
        len: 16,
        overlap: 0,
    }];
    let mut two = vec![0f32; 16 * 448];
    {
        let mut pair = Assembler::init(&one, &cols, 1, &mut two).unwrap();
        pair.place(0, 0, &[0f32; 16 * 256]).unwrap();
        pair.place(0, 1, &[1f32; 16 * 256]).unwrap();
    }
    assert_eq!(cols[1].start, 192);
    for p in 0..64 {
        assert_eq!(Assembler::weights(p, 64)[1], two[5 * 448 + 192 + p]);
    }
    assert_eq!(two[5 * 448 + 191], 0.0);
    assert_eq!(two[5 * 448 + 447], 1.0);
}

/// Upstream: `picture_vae_test.zig:122  test "picture vae bytes truncate;
/// statistics go both ways; the posterior is kept as fp16"`.
#[test]
fn bytes_truncate_statistics_go_both_ways_and_the_posterior_is_kept_as_fp16() {
    assert_eq!(v::quantise(0.0), 0);
    assert_eq!(v::quantise(0.5), 127);
    assert_eq!(v::quantise(254.9 / 255.0), 254);
    assert_eq!(v::quantise(1.0), 255);
    assert_eq!(v::quantise(-0.25), 0);
    assert_eq!(v::byte(100.0, 0), 255);
    assert_eq!(v::byte(-100.0, 2), 0);
    let mut c = Config {
        mean: [0.25; 24],
        std: [2.0; 24],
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
    assert_eq!(out[0], half_to_f32(v::f16_bits(1.0 + 1.0 / 3.0)));
    assert_eq!(out[1], half_to_f32(v::f16_bits(10.0f32.exp())));
    assert_eq!(out[2], half_to_f32(v::f16_bits((-15.0f32).exp())));
}

/// The fp16 keep rounds to nearest, ties to even.
#[test]
fn the_fp16_keep_rounds_to_nearest_even() {
    assert_eq!(v::f16_bits(0.0), 0x0000);
    assert_eq!(v::f16_bits(1.0), 0x3C00);
    assert_eq!(v::f16_bits(-2.0), 0xC000);
    assert_eq!(v::f16_bits(0.5), 0x3800);
    assert_eq!(v::f16_bits(65504.0), 0x7BFF);
    assert_eq!(v::f16_bits(65520.0), 0x7C00); // ties to the even infinity
    assert_eq!(v::f16_bits(2.0f32.powi(-24)), 0x0001);
    assert_eq!(v::f16_bits(2.0f32.powi(-25)), 0x0000); // ties to even zero
}
