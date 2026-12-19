//! MiniMax-H3-Image's picture rules (picture.zig) against hand-worked
//! examples, without a Metal device.
//!
//! Port of `zig/src/families/h3/picture_test.zig` (263 lines).

use tensorfold_h3::geometry as g;
use tensorfold_h3::picture as p;

/// One canvas expectation (picture_test.zig:9).
fn expect_canvas(w: usize, h: usize, area: u64, cw: usize, ch: usize) {
    assert_eq!(
        p::canvas(w, h, area).unwrap(),
        p::Size {
            width: cw,
            height: ch
        }
    );
}

/// Upstream: `picture_test.zig:17  test "picture canvas: small sizes grow to
/// the area at their ratio, others snap to 32"`.
#[test]
fn canvas_small_sizes_grow_to_the_area_at_their_ratio_others_snap_to_32() {
    let area = p::DEFAULT_MIN_AREA;
    expect_canvas(1024, 1024, area, 2048, 2048);
    expect_canvas(1280, 720, area, 2720, 1536);
    expect_canvas(720, 1280, area, 1536, 2720);
    expect_canvas(1024, 768, area, 2368, 1760);
    expect_canvas(1536, 1024, area, 2496, 1664);
    expect_canvas(2100, 900, area, 3136, 1344);
    expect_canvas(4736, 3552, area, 4736, 3552);
    expect_canvas(4096, 4096, area, 4096, 4096);
    // 3000 / 32 = 93.75: snapped up; at or above the area nothing grows
    expect_canvas(4000, 3000, area, 4000, 3008);
    // the smallest area never grows a picture, only snaps it
    expect_canvas(1024, 1024, p::MIN_AREA_FLOOR, 1024, 1024);
    expect_canvas(1000, 1000, p::MIN_AREA_FLOOR, 992, 992);
    expect_canvas(1, 1, p::MIN_AREA_FLOOR, 32, 32);
    assert_eq!(
        p::canvas(1024, 1024, p::MIN_AREA_FLOOR - 1).err(),
        Some(p::Error::H3BadMinArea)
    );
    assert_eq!(
        p::canvas(1024, 1024, p::MIN_AREA_CEILING + 1).err(),
        Some(p::Error::H3BadMinArea)
    );
    assert_eq!(
        p::canvas(0, 1024, area).err(),
        Some(p::Error::H3BadPictureSize)
    );
}

/// Upstream: `picture_test.zig:39  test "picture canvas: sides round half to
/// even, as Python's round"`.
#[test]
fn canvas_sides_round_half_to_even() {
    assert_eq!(p::round_even(2.5), 2.0);
    assert_eq!(p::round_even(3.5), 4.0);
    assert_eq!(p::round_even(2.5000001), 3.0);
    assert_eq!(p::round_even(2.4999999), 2.0);
    // 1040 / 32 = 32.5 and 1072 / 32 = 33.5: to 32 and 34 rows of 32 pixels
    expect_canvas(1040, 1072, p::MIN_AREA_FLOOR, 1024, 1088);
}

const PDD_JSON: &str =
    "{\"num_inference_steps\": 4, \"sigmas\": [1.0, 0.9675236940383911, 0.3, 0.125, 0.0]}";

/// Upstream: `picture_test.zig:52  test "picture pdd: sigmas through float32
/// timesteps, t + sigma exactly 1, float32 deltas"`.
#[test]
fn pdd_sigmas_through_float32_timesteps() {
    let s = p::pdd(PDD_JSON).unwrap();
    assert_eq!(s.steps(), 4);
    assert_eq!(s.sigmas.len(), 5);
    assert_eq!(s.sigmas[0], 1.0);
    assert_eq!(s.timesteps[0], 0.0);
    assert_eq!(s.sigmas[4], 0.0);
    for (t, sg) in s.timesteps.iter().zip(&s.sigmas[..4]) {
        assert_eq!(*t + sg, 1.0);
    }
    // sigma 0.3: u = f32(0.7), and 1 - u is exact
    assert_eq!(s.sigmas[2], 1.0 - 0.7f64 as f32);
    // sigma near 1: u is small, so 1 - u rounds and t is 1 - sigma', not u
    let u: f32 = (1.0 - 0.9675236940383911) as f32;
    assert_eq!(s.sigmas[1], 1.0 - u);
    assert_eq!(s.timesteps[1], 1.0 - s.sigmas[1]);
    for (k, d) in s.deltas.iter().enumerate() {
        assert_eq!(*d, s.sigmas[k] - s.sigmas[k + 1]);
    }
}

/// Upstream: `picture_test.zig:69  test "picture pdd: a config other than
/// steps + 1 sigmas falling strictly from 1 to 0 is refused"`.
#[test]
fn pdd_refuses_a_config_that_is_not_steps_plus_one_falling_sigmas() {
    for (json, want) in [
        (
            "{\"num_inference_steps\": 3, \"sigmas\": [1.0, 0.5, 0.0]}",
            p::Error::H3PddSigmaCount,
        ),
        (
            "{\"num_inference_steps\": 2, \"sigmas\": [0.9, 0.5, 0.0]}",
            p::Error::H3PddEnds,
        ),
        (
            "{\"num_inference_steps\": 2, \"sigmas\": [1.0, 0.5, 0.1]}",
            p::Error::H3PddEnds,
        ),
        (
            "{\"num_inference_steps\": 3, \"sigmas\": [1.0, 0.5, 0.5, 0.0]}",
            p::Error::H3PddNotFalling,
        ),
        (
            "{\"num_inference_steps\": 3, \"sigmas\": [1.0, 0.4, 0.6, 0.0]}",
            p::Error::H3PddNotFalling,
        ),
        (
            "{\"num_inference_steps\": 0, \"sigmas\": [1.0]}",
            p::Error::H3BadPdd,
        ),
        (
            "{\"num_inference_steps\": 2.0, \"sigmas\": [1.0, 0.5, 0.0]}",
            p::Error::H3BadPdd,
        ),
        ("{\"sigmas\": [1.0, 0.5, 0.0]}", p::Error::H3BadPdd),
        ("[1.0, 0.0]", p::Error::H3BadPdd),
        (
            "{\"num_inference_steps\": 1, \"sigmas\": [1.0, \"0\"]}",
            p::Error::H3BadPdd,
        ),
    ] {
        assert_eq!(p::pdd(json).err(), Some(want), "{json}");
    }
}

/// Upstream: `picture_test.zig:85  test "picture euler: the plain form, x +
/// delta * v, not the clip tool's ratio form"`.
#[test]
fn euler_is_the_plain_form() {
    let mut x = [1f32, -2.0, 0.5];
    p::euler(&mut x, &[2.0, 4.0, -1.0], 0.25);
    assert_eq!(x, [1.5, -1.0, 0.25]);
}

/// Upstream: `picture_test.zig:91  test "picture positions: text on t, each
/// block centred on 16 by its own area"`.
#[test]
fn positions_text_on_t_each_block_centred_by_its_own_area() {
    // three text rows, a 1024-pixel square reference (64 x 64 cells), a
    // 2048-pixel square target (128 x 128)
    let refs = [p::Grid {
        rows: 64,
        columns: 64,
    }];
    let l = p::Layout {
        text: 3,
        references: &refs,
        target: p::Grid {
            rows: 128,
            columns: 128,
        },
    };
    assert_eq!(l.rows().unwrap(), 3 + 32 * 32 + 64 * 64);
    let pos = p::positions(&l).unwrap();
    for (i, p) in pos.iter().take(3).enumerate() {
        assert_eq!(*p, [i as f32, 0.0, 0.0]);
    }
    // the reference: t = text + 0, steps of 1 from 0
    assert_eq!(pos[3], [3.0, 0.0, 0.0]);
    assert_eq!(pos[4], [3.0, 0.0, 1.0]);
    assert_eq!(pos[3 + 32 * 32 - 1], [3.0, 31.0, 31.0]);
    // the target: t = text + one reference, steps of 0.5 from 0, inside [0, 32)
    let t0 = 3 + 32 * 32;
    assert_eq!(pos[t0], [4.0, 0.0, 0.0]);
    assert_eq!(pos[t0 + 1], [4.0, 0.0, 0.5]);
    assert_eq!(pos[t0 + 64], [4.0, 0.5, 0.0]);
    assert_eq!(pos[pos.len() - 1], [4.0, 31.5, 31.5]);
}

/// Upstream: `picture_test.zig:112  test "picture positions: a wide block's
/// long axis passes [0, 32), its short one stays inside"`.
#[test]
fn positions_a_wide_blocks_long_axis_passes_its_short_one_stays_inside() {
    // 4736 x 3552: 296 x 222 cells, 148 x 111 rows
    let l = p::Layout {
        text: 0,
        references: &[],
        target: p::Grid {
            rows: 222,
            columns: 296,
        },
    };
    let pos = p::positions(&l).unwrap();
    assert_eq!(pos.len(), 111 * 148);
    let area = (222.0f64 * 296.0).sqrt();
    let h0: f32 = ((1.0 - 222.0 / area) / 2.0 * 32.0) as f32;
    let w0: f32 = ((1.0 - 296.0 / area) / 2.0 * 32.0) as f32;
    assert_eq!(pos[0], [0.0, h0, w0]);
    assert!(h0 > 2.14 && h0 < 2.15);
    assert!(w0 < -2.47 && w0 > -2.48);
    let last = pos[pos.len() - 1];
    assert!(last[1] < 32.0 - h0 && last[1] > 29.0);
    assert!(last[2] > 32.0 && last[2] < 32.0 - w0);
}

/// Upstream: `picture_test.zig:130  test "picture layout: odd or empty grids
/// are refused"`.
#[test]
fn layout_refuses_odd_or_empty_grids() {
    assert_eq!(
        p::grid_rows(p::Grid {
            rows: 63,
            columns: 64
        })
        .err(),
        Some(p::Error::H3BadPictureGrid)
    );
    assert_eq!(
        p::grid_rows(p::Grid {
            rows: 64,
            columns: 0
        })
        .err(),
        Some(p::Error::H3BadPictureGrid)
    );
    assert_eq!(
        p::grid_of(p::Size {
            width: 4736,
            height: 3552
        })
        .unwrap(),
        p::Grid {
            rows: 222,
            columns: 296
        }
    );
    assert_eq!(
        p::grid_of(p::Size {
            width: 4736,
            height: 3550
        })
        .err(),
        Some(p::Error::H3BadPictureSize)
    );
}

/// Upstream: `picture_test.zig:137  test "picture rotary: 48 angles a row from
/// rope.inv_freq, each laid twice over the 96 rotated dims"`.
#[test]
fn rotary_48_angles_a_row_each_laid_twice() {
    let freq: [f32; 16] = std::array::from_fn(|j| 1.0 / (j + 1) as f32);
    let pos = [[7f32, 0.0, 0.0], [9.0, 2.5, -1.25]];
    let r = p::rotary(&pos, &freq).unwrap();
    assert_eq!(r.cos.len(), 2 * 96);
    for (i, row) in pos.iter().enumerate() {
        for (ax, value) in row.iter().enumerate() {
            for (j, f) in freq.iter().enumerate() {
                let at = i * 96 + ax * 16 + j;
                let angle = value * f;
                assert_eq!(r.cos[at], angle.cos());
                assert_eq!(r.sin[at], angle.sin());
                assert_eq!(r.cos[at], r.cos[at + 48]);
                assert_eq!(r.sin[at], r.sin[at + 48]);
            }
        }
    }
    // a text row turns only on t
    for c in 16..48 {
        assert_eq!(r.cos[c], 1.0);
        assert_eq!(r.sin[c], 0.0);
    }
    assert_eq!(
        p::rotary(&pos, &freq[..15]).err(),
        Some(p::Error::H3BadRotary)
    );
}

/// Upstream: `picture_test.zig:161  test "picture rows: channel-major 2 x 2
/// patches in row-major order, and back"`.
#[test]
fn rows_are_channel_major_patches_in_row_major_order_and_back() {
    let grid = p::Grid {
        rows: 4,
        columns: 6,
    };
    let n = 24 * 4 * 6;
    let latent: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let mut rows = vec![0f32; n];
    p::patchify(&latent, grid, &mut rows).unwrap();
    // row 4 is patch (1, 1): cells (2..3, 2..3); its channel 5's (dy 1, dx 0)
    // is at 5 * 4 + 2
    let plane = 4 * 6;
    assert_eq!(rows[4 * 96 + 5 * 4 + 2], latent[5 * plane + 3 * 6 + 2]);
    assert_eq!(rows[0], latent[0]);
    assert_eq!(rows[1], latent[1]);
    assert_eq!(rows[2], latent[6]);
    assert_eq!(rows[4], latent[plane]);
    let mut back = vec![0f32; n];
    p::unpatchify(&rows, grid, &mut back).unwrap();
    assert_eq!(back, latent);
    assert_eq!(
        p::patchify(&latent[1..], grid, &mut rows[1..]).err(),
        Some(p::Error::H3BadLatentLength)
    );
}

/// Upstream: `picture_test.zig:183  test "picture tiles: prefix then target
/// in tiles of up to 64, admitted by the case reader's counts"`.
#[test]
fn tiles_prefix_then_target_in_tiles_of_up_to_64() {
    let t = p::tiles(65, 130).unwrap();
    assert_eq!(t.prefix, 2);
    assert_eq!(t.target, 3);
    assert_eq!(t.sizes, [64, 1, 64, 64, 2]);
    assert_eq!(t.slot[64], 64);
    assert_eq!(t.slot[65], 128);
    assert_eq!(t.slot[194], 4 * 64 + 1);
    // 60 text rows and 5 reference rows: the counts a picture's case carries
    let r = g::counts_for(&[2, 3, 3, 60, 0, 130, 5], false).unwrap();
    assert_eq!(r.rows, 195);
    assert_eq!(p::tiles(0, 1).err(), Some(p::Error::H3EmptyMedia));
}

/// Upstream: `picture_test.zig:199  test "picture model folder: the image
/// pipeline and partition, its heads file, an audio-free transformer"`.
#[test]
fn model_folder_the_image_pipeline_partition_heads_file_and_audio_free_transformer() {
    let index = "{\"_class_name\": \"MiniMaxH3ImagePipeline\", \"_minimax_h3\": {\"partition\": \"image\", \"pdd_fused_heads\": \"pdd_fused_heads.safetensors\", \"tasks\": [\"t2i\", \"edit\"]}}";
    assert_eq!(
        p::check_index(index).unwrap(),
        "pdd_fused_heads.safetensors"
    );
    for bad in [
        "{\"_class_name\": \"MiniMaxH3Pipeline\", \"_minimax_h3\": {\"partition\": \"image\", \"pdd_fused_heads\": \"h.safetensors\"}}",
        "{\"_class_name\": \"MiniMaxH3ImagePipeline\", \"_minimax_h3\": {\"partition\": \"video\", \"pdd_fused_heads\": \"h.safetensors\"}}",
        "{\"_class_name\": \"MiniMaxH3ImagePipeline\", \"_minimax_h3\": {\"partition\": \"image\", \"pdd_fused_heads\": \"../h.safetensors\"}}",
        "{\"_class_name\": \"MiniMaxH3ImagePipeline\", \"_minimax_h3\": {\"partition\": \"image\"}}",
    ] {
        assert_eq!(
            p::check_index(bad).err(),
            Some(p::Error::H3NotPictureModel),
            "{bad}"
        );
    }
    let config = "{\"latents_dim\": 24, \"patch_size\": [1, 2, 2], \"rope_inv_freq_len\": 16, \"attention_head_dim\": 128, \"audio_enabled\": false}";
    p::check_transformer(config).unwrap();
    assert_eq!(
        p::check_transformer("{\"latents_dim\": 24, \"patch_size\": [1, 2, 2], \"rope_inv_freq_len\": 16, \"attention_head_dim\": 128, \"audio_enabled\": true}").err(),
        Some(p::Error::H3PictureHasAudio)
    );
    assert_eq!(
        p::check_transformer("{\"latents_dim\": 24, \"patch_size\": [1, 1, 2], \"rope_inv_freq_len\": 16, \"attention_head_dim\": 128, \"audio_enabled\": false}").err(),
        Some(p::Error::H3UnsupportedPictureModel)
    );
    assert_eq!(
        p::check_transformer("{\"latents_dim\": 32, \"patch_size\": [1, 2, 2], \"rope_inv_freq_len\": 16, \"attention_head_dim\": 128, \"audio_enabled\": false}").err(),
        Some(p::Error::H3UnsupportedPictureModel)
    );
}

/// Upstream: `picture_test.zig:220  test "picture shard count from the
/// transformer's index"`.
#[test]
fn shard_count_from_the_transformers_index() {
    assert_eq!(
        p::shard_count("{\"weight_map\": {\"a\": \"model-00001-of-00012.safetensors\", \"b\": \"model-00012-of-00012.safetensors\"}}").unwrap(),
        12
    );
    for bad in [
        "{\"weight_map\": {\"a\": \"model-00001-of-00012.safetensors\", \"b\": \"model-00001-of-00011.safetensors\"}}",
        "{\"weight_map\": {\"a\": \"diffusion-00001-of-00002.safetensors\"}}",
        "{\"weight_map\": {}}",
    ] {
        assert_eq!(p::shard_count(bad).err(), Some(p::Error::H3BadShardIndex));
    }
}

/// Upstream: `picture_test.zig:230  test "picture distance and gates: cosine,
/// relative error, worst row; bf16 ULPs across zero"`.
#[test]
fn distance_and_gates_bf16_ulps_across_zero() {
    let d = p::distance(&[1.0, 0.0, 0.0, 2.0], &[1.0, 0.0, 0.0, 2.0], 2).unwrap();
    assert_eq!(d.cosine, 1.0);
    assert_eq!(d.relative, 0.0);
    let e = p::distance(&[1.0, 0.0, 0.0, 3.0], &[1.0, 0.0, 0.0, 2.0], 2).unwrap();
    assert_eq!(e.worst_row, 0.5);
    assert!(!p::step_passes(e));
    assert!(p::step_passes(d));
    assert_eq!(
        p::distance(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 2).err(),
        Some(p::Error::H3BadLatentLength)
    );
    assert_eq!(p::ulps(0x3f80, 0x3f80), 0);
    assert_eq!(p::ulps(0x3f80, 0x3f81), 1);
    assert_eq!(p::ulps(0x0001, 0x8001), 2);
    assert_eq!(p::bf16(1.0), 0x3f80);
}

/// Upstream: `picture_test.zig:245  test "picture start rows: one draw of
/// the whole channel-major latent, seeded, then patchified"`.
#[test]
fn start_rows_one_draw_of_the_whole_channel_major_latent_seeded_then_patchified() {
    let grid = p::Grid {
        rows: 4,
        columns: 6,
    };
    let (seen, len, rows) = {
        let mut seen = 0u64;
        let mut len = 0usize;
        let mut draw = |seed: u64, out: &mut [f32]| {
            seen = seed;
            len = out.len();
            for (i, v) in out.iter_mut().enumerate() {
                *v = i as f32;
            }
        };
        let rows = p::start_rows(grid, 42, &mut draw).unwrap();
        (seen, len, rows)
    };
    assert_eq!(seen, 42);
    assert_eq!(len, 24 * 4 * 6);
    // row 4 is patch (1, 1); its channel 5's (dy 1, dx 0) is draw index
    // 5 * 24 + 3 * 6 + 2
    assert_eq!(rows[4 * 96 + 5 * 4 + 2], (5 * 24 + 3 * 6 + 2) as f32);
    let mut draw = |_: u64, _: &mut [f32]| {};
    assert_eq!(
        p::start_rows(
            p::Grid {
                rows: 3,
                columns: 6
            },
            0,
            &mut draw
        )
        .err(),
        Some(p::Error::H3BadPictureGrid)
    );
}
