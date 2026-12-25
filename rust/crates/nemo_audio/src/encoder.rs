//! Transcribe's audio encoder on CUDA: log-mel, the ASR and streaming speaker
//! models by window, fusion, projection.
//!
//! Port of `zig/src/families/nemo_audio/encoder.zig` (291 lines). Host slice:
//! the dump hook types, the chunk/scratch geometry, the width admission and the
//! clip-length checks. The `Encoder` device orchestration (CUDA driver, `vit`
//! kernels, weights upload, per-window launches) waits for the CUDA runtime
//! tranche.

use crate::config::Config;

/// The widest LayerNorm row the shared vision/audio tower kernels take
/// (`zig/src/cuda/vit.zig:18  pub const norm_most = 8 * threads`, threads 256).
pub const NORM_MOST: usize = 8 * 256;

/// Upstream: `encoder.zig:15  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bf16,
    F32,
}

/// Where the check CLI takes each stage: `rows` x `cols` values `ld` apart at
/// `at` (from `row0`), stream not synced.
///
/// Upstream: `encoder.zig:18  pub const Dump`. The raw `ctx` and function
/// pointer become an object-safe sink (safe owned Rust shape).
pub trait DumpSink {
    /// Record one stage view. `name`, `at`, `row0`, `rows`, `cols` and `ld`
    /// are upstream's arguments (the stream stays with the caller).
    #[allow(clippy::too_many_arguments)] // upstream Dump.put's parameter list
    fn put(
        &mut self,
        name: &str,
        at: u64,
        row0: usize,
        rows: usize,
        cols: usize,
        ld: usize,
        kind: Kind,
    ) -> Result<(), Box<dyn std::error::Error>>;
}

/// Upstream: `encoder.zig:18  pub const Dump` (the sink and `layers` switch).
pub struct Dump<'a> {
    pub sink: &'a mut dyn DumpSink,
    /// every transformer layer's input, q k v and output too
    pub layers: bool,
}

impl<'a> Dump<'a> {
    pub fn new(sink: &'a mut dyn DumpSink, layers: bool) -> Dump<'a> {
        Dump { sink, layers }
    }

    /// Upstream: `encoder.zig:23  fn emit` (every stage dumps `ld = cols`).
    pub fn emit(
        &mut self,
        name: &str,
        at: u64,
        row0: usize,
        rows: usize,
        cols: usize,
        kind: Kind,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.sink.put(name, at, row0, rows, cols, cols, kind)
    }
}

/// `Dump.emit` with an optional dump (`encoder.zig:23  fn emit`).
pub fn emit(
    dump: Option<&mut Dump<'_>>,
    name: &str,
    at: u64,
    row0: usize,
    rows: usize,
    cols: usize,
    kind: Kind,
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(d) = dump else {
        return Ok(());
    };
    d.emit(name, at, row0, rows, cols, kind)
}

/// Samples staged to the device at once: the frames of one mel launch and
/// their context (`encoder.zig:30  const chunk_frames`).
pub const CHUNK_FRAMES: usize = 4096;
/// Upstream: `encoder.zig:31  const chunk_samples`.
pub const CHUNK_SAMPLES: usize = CHUNK_FRAMES * Config::HOP + 2 * Config::FFT;
/// The most rows one transformer call holds: an ASR window, or the speaker
/// cache, queue and a window (`encoder.zig:33  const asr_rows`).
pub const ASR_ROWS: usize = (Config::CORE + 2 * Config::CONTEXT) / Config::STACK;
/// Upstream: `encoder.zig:34  const spk_rows`.
pub const SPK_ROWS: usize = Config::CACHE_ROWS + Config::FIFO_ROWS + ASR_ROWS;

/// The encoder's refusals (upstream's encode/init error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    AudioTooShort,
    AudioTooLong,
    UnsupportedAudio,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::AudioTooShort => "AudioTooShort",
            Error::AudioTooLong => "AudioTooLong",
            Error::UnsupportedAudio => "UnsupportedAudio",
        })
    }
}

impl std::error::Error for Error {}

/// The rows a clip of n samples takes.
///
/// Upstream: `encoder.zig:102  pub fn rows`.
pub fn rows(n: usize) -> usize {
    Config::rows(n)
}

/// The widths the encoder's kernels run (`encoder.zig:59`): both stacks at
/// most the shared LayerNorm's row, the speaker stack's head 64 and the ASR
/// stack's head 128.
///
/// # Errors
/// [`Error::UnsupportedAudio`] for another stack geometry.
pub fn admit(c: &Config) -> Result<(), Error> {
    if c.asr.width > NORM_MOST || c.spk.width > NORM_MOST || c.spk.dim() != 64 || c.asr.dim() != 128
    {
        return Err(Error::UnsupportedAudio);
    }
    Ok(())
}

/// The clip-length checks `encode` runs before any work
/// (`encoder.zig:109-111`).
///
/// # Errors
/// [`Error::AudioTooShort`] under two valid frames, [`Error::AudioTooLong`]
/// past the one-hour limit.
pub fn validate_audio_len(n: usize) -> Result<(), Error> {
    let valid = n / Config::HOP;
    if valid < 2 {
        return Err(Error::AudioTooShort);
    }
    if n > Config::MAX_SECONDS * Config::RATE {
        return Err(Error::AudioTooLong);
    }
    Ok(())
}

/// The scratch buffers' sizes and 256-byte-aligned offsets.
///
/// Upstream: `encoder.zig:70-87` (`Buffers` and the `sizes` table in `init`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scratch {
    pub sizes: [usize; 12],
    pub offsets: [u64; 12],
    pub total: usize,
}

/// Upstream `std.mem.alignForward(usize, x, 256)`.
fn align_forward(x: usize) -> usize {
    x.div_ceil(256) * 256
}

/// The scratch layout of the checkpoint `c` (`encoder.zig:70-87`).
pub fn scratch(c: &Config) -> Scratch {
    let frames = Config::limit() as usize * Config::STACK;
    let row = (ASR_ROWS * c.asr.width)
        .max(SPK_ROWS * c.spk.width)
        .max(Config::STACK * SPK_ROWS * c.head_width);
    let wide = (ASR_ROWS * (3 * c.asr.width).max(c.asr.ffn))
        .max(
            SPK_ROWS
                * (3 * c.spk.width)
                    .max(c.spk.ffn)
                    .max(Config::STACK * c.head_width),
        )
        .max(ASR_ROWS * c.output);
    let sizes = [
        4 * CHUNK_SAMPLES,
        2 * frames * Config::FEATURES,
        2 * frames * Config::FEATURES,
        2 * row,
        2 * row,
        2 * row,
        2 * wide,
        4 * wide,
        2 * SPK_ROWS * c.spk.width,
        2 * Config::CACHE_ROWS * c.spk.width,
        2 * Config::FIFO_ROWS * c.spk.width,
        4 * SPK_ROWS * c.speakers,
    ];
    let mut offsets = [0u64; 12];
    let mut total: usize = 0;
    for (i, sz) in sizes.iter().enumerate() {
        offsets[i] = total as u64;
        total += align_forward(*sz);
    }
    Scratch {
        sizes,
        offsets,
        total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Stack;
    use crate::{kernels, weights};

    /// Mirrors `encoder.zig:287` "nemo audio encoder: scratch rows cover the
    /// largest calls".
    #[test]
    fn nemo_audio_encoder_scratch_rows_cover_the_largest_calls() {
        assert_eq!(600usize, ASR_ROWS);
        assert_eq!(828usize, SPK_ROWS);
        const {
            assert!(SPK_ROWS <= kernels::ATTENTION_ROWS);
            assert!(SPK_ROWS <= weights::ROPE_ROWS);
        }
    }

    /// Port-added: the host admission, clip checks, dump emit and scratch
    /// layout pin the host-visible half of `encoder.zig`.
    #[test]
    fn nemo_audio_encoder_admission_checks_and_scratch_layout() {
        let stack = Stack {
            width: 512,
            heads: 8,
            layers: 1,
            ffn: 2048,
            rot: 64,
            qk_norm: false,
            base: 10_000.0,
        };
        let mut asr = stack;
        asr.width = 1024;
        asr.heads = 8; // dim 128
        let mut c = Config {
            asr,
            spk: stack,
            speakers: 8,
            head_width: 192,
            output: 2688,
            threshold: 0.5,
            kernel_scale: 1.0,
            boost_latest: 0.05,
            score_clamp: 0.25,
            min_pos_rate: 0.5,
            strong_rate: 0.75,
            weak_rate: 1.5,
            sil_per_speaker: 1,
        };
        assert_eq!(admit(&c), Ok(()));
        c.spk.heads = 16; // dim 32
        assert_eq!(admit(&c), Err(Error::UnsupportedAudio));
        c.spk.heads = 8;
        c.asr.width = 4096;
        assert_eq!(admit(&c), Err(Error::UnsupportedAudio));

        assert_eq!(validate_audio_len(319), Err(Error::AudioTooShort));
        assert_eq!(validate_audio_len(320), Ok(()));
        assert_eq!(
            validate_audio_len(Config::MAX_SECONDS * Config::RATE + 1),
            Err(Error::AudioTooLong)
        );

        assert_eq!(CHUNK_FRAMES, 4096);
        assert_eq!(CHUNK_SAMPLES, 656_384);
        assert_eq!(rows(30560), 24);

        struct Rec {
            seen: Vec<(String, u64, usize, usize, usize, usize, Kind)>,
        }
        impl DumpSink for Rec {
            fn put(
                &mut self,
                name: &str,
                at: u64,
                row0: usize,
                rows: usize,
                cols: usize,
                ld: usize,
                kind: Kind,
            ) -> Result<(), Box<dyn std::error::Error>> {
                self.seen
                    .push((name.to_string(), at, row0, rows, cols, ld, kind));
                Ok(())
            }
        }
        let mut rec = Rec { seen: Vec::new() };
        let mut dump = Dump::new(&mut rec, true);
        dump.emit("mel.raw", 16, 2, 3, 128, Kind::Bf16).unwrap();
        emit(None, "skip", 0, 0, 0, 0, Kind::F32).unwrap();
        assert!(dump.layers);
        assert_eq!(
            rec.seen,
            vec![("mel.raw".to_string(), 16, 2, 3, 128, 128, Kind::Bf16)]
        );

        let s = scratch(&c);
        assert_eq!(s.sizes[0], 4 * CHUNK_SAMPLES);
        assert_eq!(s.offsets[0], 0);
        for i in 1..12 {
            let prev = align_forward(s.sizes[i - 1]);
            assert_eq!(s.offsets[i], s.offsets[i - 1] + prev as u64);
        }
        let last = align_forward(s.sizes[11]);
        assert_eq!(s.total as u64, s.offsets[11] + last as u64);
        for sz in s.sizes {
            assert_eq!(sz % 2, 0);
        }
    }
}
