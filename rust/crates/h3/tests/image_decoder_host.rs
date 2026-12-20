//! The host image decoder (image_decoder_host.zig): tiles across cores,
//! blended as the reference chain does.
//!
//! Port of `zig/src/families/h3/image_decoder_host_test.zig` (85 lines).

use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_core::bf16_round;
use tensorfold_core::contract::zig_random::Random;
use tensorfold_h3::image_decoder as host;
use tensorfold_h3::image_decoder_host as d;
use tensorfold_h3::image_decoder_reference as r;
use tensorfold_h3::picture_vae as vae;

/// Upstream: `image_decoder_host_test.zig:10  test "the host image decoder:
/// tiles across cores, the reference chain tile by tile, bit for bit"`.
#[test]
fn the_host_image_decoder_tiles_across_cores_the_reference_chain_bit_for_bit() {
    // 7 x 7 cells as 2 x 2 tiles of 4 x 4 cells overlapping one cell: both
    // blends exercised
    let c = vae::Config {
        mean: [0.0; 24],
        std: [1.0; 24],
        tile: 64,
        overlap: 16,
        rope_theta: 100.0,
    };
    let mut decoder = d::Decoder::init(2).unwrap();
    decoder.synthetic(0x5eed);
    let mut prng = Random::new(0x9);
    let mut latent = vec![0f32; host::latent_length(7, 7).unwrap()];
    for v in &mut latent {
        *v = ((prng.float() as f32) * 2.0 - 1.0) * 2.0;
    }
    let t = host::tiles(&c, 7, 7).unwrap();
    assert_eq!(t.total(), 4);
    // the serial chain the self-test runs beside the GPU: crop, embed, the
    // blocks, proj_out, unpatchify
    let model = r::Model {
        w: &decoder.weights,
        plan: decoder.plan,
    };
    let n = host::tokens(t.h, t.w).unwrap();
    let cells = t.h * t.w;
    let mut cos = vec![0u16; n * vae::ROTATED];
    let mut sin = vec![0u16; cos.len()];
    host::rotary(t.h, t.w, c.rope_theta, &mut cos, &mut sin).unwrap();
    let mut scratch = r::Scratch::init(n);
    let mut x = vec![0f32; n * host::WIDTH];
    let mut proj = vec![0f32; cells * host::PATCH];
    let mut bits = vec![0u16; proj.len()];
    let mut tile_latent = vec![0f32; host::CHANNELS * cells];
    let mut tile = vec![0f32; 3 * t.rows[0].len * t.cols[0].len];
    let mut want = vec![0f32; 3 * 112 * 112];
    {
        let mut assembly = vae::Assembler::init(&t.rows, &t.cols, 3, &mut want).unwrap();
        for k in 0..t.total() {
            let at = t.at(k);
            r::crop(&latent, 7, 7, at.row, at.col, t.h, t.w, &mut tile_latent);
            r::embed(&model, &tile_latent, t.h, t.w, &mut x).unwrap();
            for i in 0..2 {
                r::layer(&model, &mut scratch, i, &mut x, n, &cos, &sin).unwrap();
            }
            r::final_(&model, &mut scratch, &x, cells, &mut proj).unwrap();
            for (o, v) in bits.iter_mut().zip(&proj) {
                *o = bf16_round::bits(*v);
            }
            host::unpatchify(&bits, t.h, t.w, &mut tile).unwrap();
            assembly.place(at.r, at.c, &tile).unwrap();
        }
    }
    let mut got = vec![0f32; want.len()];
    decoder.decode(&c, &latent, 7, 7, 2, &mut got).unwrap();
    assert_eq!(want, got);
}

/// The worker starts made, across every walk.
static SPAWNED: AtomicUsize = AtomicUsize::new(0);

/// A spawner whose second spawn fails, as when the process runs out of
/// threads (image_decoder_host_test.zig:55).
struct Exhausted;

impl d::Spawner for Exhausted {
    type Join<'scope, 'env: 'scope> = std::thread::ScopedJoinHandle<'scope, ()>;

    fn spawn<'scope, 'env: 'scope, F: FnOnce() + Send + 'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        f: F,
    ) -> std::io::Result<Self::Join<'scope, 'env>> {
        let n = SPAWNED.fetch_add(1, Ordering::SeqCst) + 1;
        if n > 1 {
            return Err(std::io::Error::other("thread quota"));
        }
        std::thread::Builder::new().spawn_scoped(scope, f)
    }

    fn join<'scope, 'env: 'scope>(handle: Self::Join<'scope, 'env>) {
        let _ = handle.join();
    }
}

/// Upstream: `image_decoder_host_test.zig:70  test "the host image decoder
/// fails, not a partial picture, when a worker cannot be spawned"`.
#[test]
fn the_host_image_decoder_fails_not_a_partial_picture_when_a_worker_cannot_spawn() {
    let c = vae::Config {
        mean: [0.0; 24],
        std: [1.0; 24],
        tile: 64,
        overlap: 16,
        rope_theta: 100.0,
    };
    let mut decoder = d::Decoder::init(2).unwrap();
    decoder.synthetic(0x5eed);
    let latent = vec![0.5f32; host::latent_length(7, 7).unwrap()];
    let mut got = vec![-7f32; 3 * 112 * 112];
    SPAWNED.store(0, Ordering::SeqCst);
    let result = decoder.decode_with::<Exhausted>(&c, &latent, 7, 7, 2, &mut got, 4);
    assert!(matches!(result, Err(d::Error::Spawn)));
    assert_eq!(SPAWNED.load(Ordering::SeqCst), 2);
    assert!(got.iter().all(|v| *v == -7.0));
}
