//! Mirrored walks for `image_decoder_host.zig` (`image_decoder_host_test.zig`,
//! 2 tests).
//!
//! Upstream: `zig/src/families/h3/image_decoder_host_test.zig:10` and `:70`.

use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_core::bf16_round;

use crate::image_decoder as host;
use crate::image_decoder_host::{Decoder, Error, Spawner, Threads};
use crate::image_decoder_reference as reference;
use crate::picture_vae as vae;

fn config() -> vae::Config {
    vae::Config {
        mean: [0.0; vae::LATENT_CHANNELS],
        std: [1.0; vae::LATENT_CHANNELS],
        tile: 64,
        overlap: 16,
        rope_theta: 100.0,
    }
}

/// A deterministic stream in [-2, 2] standing in for Zig's
/// `DefaultPrng.init(0x9)` (labelled adaptation).
fn fill_latent(out: &mut [f32]) {
    let mut state: u64 = 0x9;
    for v in out.iter_mut() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
        *v = (unit * 2.0 - 1.0) * 2.0;
    }
}

/// Mirrors `image_decoder_host_test.zig:10` "the host image decoder: tiles
/// across cores, the reference chain tile by tile, bit for bit".
#[test]
fn the_host_image_decoder_tiles_across_cores_bit_for_bit() {
    let c = config();
    let mut decoder = Decoder::init(2).unwrap();
    decoder.synthetic(0x5eed);
    let mut latent = vec![0.0f32; host::latent_length(7, 7).unwrap()];
    fill_latent(&mut latent);
    let t = host::tiles(&c, 7, 7).unwrap();
    assert_eq!(4, t.total());
    let model = reference::Model {
        w: &decoder.weights,
        plan: decoder.plan,
    };
    let n = host::tokens(t.h, t.w).unwrap();
    let cells = t.h * t.w;
    let mut cos = vec![0u16; n * vae::ROTATED];
    let mut sin = vec![0u16; cos.len()];
    host::rotary(t.h, t.w, c.rope_theta, &mut cos, &mut sin).unwrap();
    let mut scratch = reference::Scratch::init(n);
    let mut x = vec![0.0f32; n * host::WIDTH];
    let mut proj = vec![0.0f32; cells * host::PATCH];
    let mut bits = vec![0u16; proj.len()];
    let mut tile_latent = vec![0.0f32; host::CHANNELS * cells];
    let mut tile = vec![0.0f32; 3 * t.rows[0].len * t.cols[0].len];
    let mut want = vec![0.0f32; 3 * 112 * 112];
    let mut assembly = vae::Assembler::init(&t.rows, &t.cols, 3, &mut want).unwrap();
    for k in 0..t.total() {
        let at = t.at(k);
        reference::crop(&latent, 7, 7, at.row, at.col, t.h, t.w, &mut tile_latent);
        reference::embed(&model, &tile_latent, t.h, t.w, &mut x).unwrap();
        for i in 0..2 {
            reference::layer(&model, &mut scratch, i, &mut x, n, &cos, &sin).unwrap();
        }
        reference::final_(&model, &mut scratch, &x, cells, &mut proj).unwrap();
        for (o, v) in bits.iter_mut().zip(&proj) {
            *o = bf16_round::bits(*v);
        }
        host::unpatchify(&bits, t.h, t.w, &mut tile).unwrap();
        assembly.place(at.r, at.c, &tile).unwrap();
    }
    let mut got = vec![0.0f32; want.len()];
    decoder.decode(&c, &latent, 7, 7, 2, &mut got).unwrap();
    assert_eq!(want, got);

    // The real spawner still decodes the same picture.
    let mut real = vec![0.0f32; want.len()];
    decoder
        .decode_with::<Threads>(&c, &latent, 7, 7, 2, &mut real, 2)
        .unwrap();
    assert_eq!(want, real);
}

/// `std.Thread` whose second spawn fails, as when the process runs out of
/// threads (image_decoder_host_test.zig:56).
struct Exhausted;

static SPAWNED: AtomicUsize = AtomicUsize::new(0);

impl Spawner for Exhausted {
    type Join<'scope, 'env: 'scope> = std::thread::ScopedJoinHandle<'scope, ()>;

    fn spawn<'scope, 'env: 'scope, F: FnOnce() + Send + 'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        f: F,
    ) -> std::io::Result<Self::Join<'scope, 'env>> {
        let n = SPAWNED.fetch_add(1, Ordering::SeqCst) + 1;
        if n > 1 {
            return Err(std::io::Error::other("ThreadQuotaExceeded"));
        }
        std::thread::Builder::new().spawn_scoped(scope, f)
    }

    fn join<'scope, 'env: 'scope>(handle: Self::Join<'scope, 'env>) {
        let _ = handle.join();
    }
}

/// Mirrors `image_decoder_host_test.zig:70` "the host image decoder fails,
/// not a partial picture, when a worker cannot be spawned".
#[test]
fn the_host_image_decoder_fails_when_a_worker_cannot_be_spawned() {
    SPAWNED.store(0, Ordering::SeqCst);
    let c = config();
    let mut decoder = Decoder::init(2).unwrap();
    decoder.synthetic(0x5eed);
    let latent = vec![0.5f32; host::latent_length(7, 7).unwrap()];
    let mut got = vec![-7.0f32; 3 * 112 * 112];
    let result = decoder.decode_with::<Exhausted>(&c, &latent, 7, 7, 2, &mut got, 4);
    assert!(matches!(result, Err(Error::Spawn)));
    assert_eq!(2, SPAWNED.load(Ordering::SeqCst));
    assert!(got.iter().all(|&v| v == -7.0));
}
