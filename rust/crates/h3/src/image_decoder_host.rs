//! MiniMax-H3-Image's image decoder on the host: the reference decoder over
//! every tile, all cores, no GPU.
//!
//! Port of `zig/src/families/h3/image_decoder_host.zig` (167 lines). The
//! workers' buffers are split by tile ranges (each tile's output is
//! independent), the port's safe form of upstream's shared pointer.

use std::io::ErrorKind;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use tensorfold_core::bf16_round;
use tensorfold_core::picture_resample::{self, Filter, Kind, View};
use tensorfold_moss_image::png;

pub use crate::image_decoder as host;
pub use crate::image_decoder_reference as reference;
pub use crate::picture_vae as vae;

const W: usize = host::WIDTH;

/// The host decoder's refusals.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    H3BadLatentLength,
    H3BadTiles,
    /// A worker thread could not start.
    Spawn,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::H3BadLatentLength => f.write_str("H3BadLatentLength"),
            Error::H3BadTiles => f.write_str("H3BadTiles"),
            Error::Spawn => f.write_str("ThreadQuotaExceeded"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<vae::Error> for Error {
    fn from(e: vae::Error) -> Self {
        match e {
            vae::Error::H3BadLatentLength => Error::H3BadLatentLength,
            _ => Error::H3BadTiles,
        }
    }
}

impl From<host::Error> for Error {
    fn from(e: host::Error) -> Self {
        match e {
            host::Error::H3BadLatentLength => Error::H3BadLatentLength,
            _ => Error::H3BadTiles,
        }
    }
}

impl From<reference::Error> for Error {
    fn from(e: reference::Error) -> Self {
        match e {
            reference::Error::H3BadLatentLength => Error::H3BadLatentLength,
            reference::Error::Spawn(_) => Error::Spawn,
        }
    }
}

/// A file's bytes, or why they cannot be read (image_decoder_host.zig:12).
///
/// # Errors
/// The file's IO failure, or one past `most` bytes.
pub fn read(path: &Path, most: usize) -> Result<Vec<u8>, Error> {
    let result = (|| -> std::io::Result<Vec<u8>> {
        let meta = std::fs::metadata(path)?;
        if meta.len() > most as u64 {
            return Err(std::io::Error::new(ErrorKind::InvalidData, "file too big"));
        }
        std::fs::read(path)
    })();
    result.map_err(|err| {
        eprintln!("cannot read {}: {err}", path.display());
        Error::Io(err)
    })
}

/// `MODEL_DIR/vae/config.json` as a checked `Config`
/// (image_decoder_host.zig:20).
///
/// # Errors
/// The file's IO, its encoding, or the config's refusal.
pub fn config(model_dir: &Path) -> Result<vae::Config, Error> {
    let json = read(&model_dir.join("vae/config.json"), 1 << 20)?;
    let text = std::str::from_utf8(&json).map_err(|_| Error::H3BadTiles)?;
    vae::config(text).map_err(|e| match e {
        vae::Error::H3BadVaeConfig => Error::H3BadTiles,
        vae::Error::H3UnsupportedVae => Error::H3BadTiles,
        _ => Error::H3BadTiles,
    })
}

/// The decoded picture to RGB bytes and a PNG at `path`, LANCZOS-resized to
/// `want_width` x `want_height` when needed (image_decoder_host.zig:26).
///
/// # Errors
/// A pixel mapping refusal, the PNG's, or the file's IO.
pub fn write(
    decoded: &[f32],
    height: usize,
    width: usize,
    want_width: usize,
    want_height: usize,
    path: &Path,
) -> Result<(), Error> {
    let mut rgb = vec![0u8; 3 * width * height];
    vae::pixels(decoded, height, width, &mut rgb)?;
    let picture = if want_width == width && want_height == height {
        rgb
    } else {
        picture_resample::resize_with(
            Kind::Pillow,
            Filter::Lanczos,
            View::of(&rgb, width, height),
            want_width,
            want_height,
        )
    };
    let file =
        png::encode(&picture, want_width, want_height).map_err(|_| Error::H3BadLatentLength)?;
    std::fs::write(path, file)?;
    Ok(())
}

/// The decoder on the host: every parameter in bf16 as `plan` says, tiles
/// decoded across every core (image_decoder_host.zig:35).
pub struct Decoder {
    pub plan: host::Plan,
    pub weights: Vec<u16>,
}

impl Decoder {
    /// `layers` blocks; fill `weights` with [`Decoder::load`] or
    /// [`Decoder::synthetic`] before [`Decoder::decode`]
    /// (image_decoder_host.zig:41).
    ///
    /// # Errors
    /// The plan's refusal.
    pub fn init(layers: usize) -> Result<Decoder, Error> {
        Ok(Decoder {
            plan: host::Plan::init(layers)?,
            weights: Vec::new(),
        })
    }

    /// The decoder's tensors of `MODEL_DIR/vae/diffusion_pytorch_model.safetensors`,
    /// checked, rounded to bf16 (image_decoder_host.zig:50).
    ///
    /// # Errors
    /// The file's IO, or the header's refusal.
    pub fn load(&mut self, model_dir: &Path) -> Result<(), Error> {
        let bytes = read(
            &model_dir.join("vae/diffusion_pytorch_model.safetensors"),
            8usize << 30,
        )?;
        let w = host::weights(&bytes, self.plan)?;
        self.weights = vec![0u16; self.plan.total()];
        host::read(&w, &mut self.weights);
        Ok(())
    }

    /// Synthetic weights from `seed` for a test, in the decoder's own buffer
    /// (image_decoder_host.zig:59).
    pub fn synthetic(&mut self, seed: u64) {
        self.weights = vec![0u16; self.plan.total()];
        host::synthetic(self.plan, seed, &mut self.weights);
    }

    /// The raw latent [24, rows, cols] decoded to `out` [3, 16 rows,
    /// 16 cols]: a tile a worker, blended in f32
    /// (image_decoder_host.zig:65).
    ///
    /// # Errors
    /// As [`Decoder::decode_with`].
    pub fn decode(
        &self,
        c: &vae::Config,
        raw: &[f32],
        rows: usize,
        cols: usize,
        layers: usize,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        self.decode_with::<Threads>(c, raw, rows, cols, layers, out, workers)
    }

    /// [`Decoder::decode`] with up to `workers` workers (64 at most) from
    /// `S`, which a test swaps for one whose spawn fails
    /// (image_decoder_host.zig:70).
    ///
    /// # Errors
    /// A bad latent or output length, a tile refusal, or a failed worker
    /// start.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_with<S: Spawner>(
        &self,
        c: &vae::Config,
        raw: &[f32],
        rows: usize,
        cols: usize,
        layers: usize,
        out: &mut [f32],
        workers: usize,
    ) -> Result<(), Error> {
        if raw.len() != host::latent_length(rows, cols)? {
            return Err(Error::H3BadLatentLength);
        }
        let t = host::tiles(c, rows, cols)?;
        if layers > self.plan.layers {
            return Err(Error::H3BadTiles);
        }
        let height = rows * vae::CELL_PIXELS;
        let width = cols * vae::CELL_PIXELS;
        if out.len() != 3 * height * width {
            return Err(Error::H3BadLatentLength);
        }
        let model = reference::Model {
            w: &self.weights,
            plan: self.plan,
        };
        let n = host::tokens(t.h, t.w)?;
        let cells = t.h * t.w;
        let mut cos = vec![0u16; n * vae::ROTATED];
        let mut sin = vec![0u16; cos.len()];
        host::rotary(t.h, t.w, c.rope_theta, &mut cos, &mut sin)?;
        let pixels = 3 * t.rows[0].len * t.cols[0].len;
        let count = t.total().min(64).min(workers.max(1));
        let failed = AtomicBool::new(false);
        let mut picture = vec![0f32; t.total() * pixels];
        let chunk = t.total().div_ceil(count).max(1);
        let mut spawn_failed = false;
        std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (me, pic) in picture.chunks_mut(chunk * pixels).enumerate() {
                let first = me * chunk;
                let last = (first + chunk).min(t.total());
                if first >= last {
                    break;
                }
                let mut stream = vec![0f32; n * W];
                let mut proj = vec![0f32; cells * host::PATCH];
                let mut bits = vec![0u16; proj.len()];
                let mut tile = vec![0f32; host::CHANNELS * cells];
                let mut scratch = reference::Scratch::init(n);
                scratch.workers = 1; // the tiles already take every core
                let (t, cos, sin, failed) = (&t, &cos, &sin, &failed);
                let mut job = move || {
                    for (j, k) in (first..last).enumerate() {
                        if failed.load(Ordering::Relaxed) {
                            return;
                        }
                        let at = t.at(k);
                        let run = (|| -> Result<(), Error> {
                            reference::crop(raw, rows, cols, at.row, at.col, t.h, t.w, &mut tile);
                            reference::embed(&model, &tile, t.h, t.w, &mut stream)?;
                            for i in 0..layers {
                                reference::layer(
                                    &model,
                                    &mut scratch,
                                    i,
                                    &mut stream,
                                    n,
                                    cos,
                                    sin,
                                )?;
                            }
                            reference::final_(&model, &mut scratch, &stream, cells, &mut proj)?;
                            for (o, v) in bits.iter_mut().zip(&proj) {
                                *o = bf16_round::bits(*v);
                            }
                            host::unpatchify(&bits, t.h, t.w, &mut pic[j * pixels..][..pixels])?;
                            Ok(())
                        })();
                        if run.is_err() {
                            failed.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                };
                if me == 0 {
                    job();
                } else if !spawn_failed {
                    match S::spawn(scope, job) {
                        Ok(handle) => joins.push(handle),
                        Err(_) => {
                            failed.store(true, Ordering::Relaxed);
                            spawn_failed = true;
                        }
                    }
                }
            }
            for handle in joins {
                S::join(handle);
            }
        });
        if spawn_failed {
            return Err(Error::Spawn);
        }
        if failed.load(Ordering::Relaxed) {
            return Err(Error::H3BadTiles);
        }
        let mut assembly = vae::Assembler::init(&t.rows, &t.cols, 3, out)?;
        for k in 0..t.total() {
            let at = t.at(k);
            assembly.place(at.r, at.c, &picture[k * pixels..][..pixels])?;
        }
        Ok(())
    }
}

/// How a decode starts its workers; the self-test swaps an exhausted one
/// (upstream's comptime `Thread`).
pub trait Spawner {
    /// One worker's join handle.
    type Join<'scope, 'env: 'scope>;

    /// Starts `f` on a worker.
    fn spawn<'scope, 'env: 'scope, F: FnOnce() + Send + 'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        f: F,
    ) -> std::io::Result<Self::Join<'scope, 'env>>;

    /// Waits for the worker.
    fn join<'scope, 'env: 'scope>(handle: Self::Join<'scope, 'env>);
}

/// The real spawner.
pub struct Threads;

impl Spawner for Threads {
    type Join<'scope, 'env: 'scope> = std::thread::ScopedJoinHandle<'scope, ()>;

    fn spawn<'scope, 'env: 'scope, F: FnOnce() + Send + 'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        f: F,
    ) -> std::io::Result<Self::Join<'scope, 'env>> {
        std::thread::Builder::new().spawn_scoped(scope, f)
    }

    fn join<'scope, 'env: 'scope>(handle: Self::Join<'scope, 'env>) {
        let _ = handle.join();
    }
}
