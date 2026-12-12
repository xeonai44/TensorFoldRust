//! What both Drama 3 backends share: request settings, the parity probe,
//! streaming stats and the clock.
//!
//! Port of `zig/src/families/drama3/common.zig` (135 lines).

use std::ffi::c_void;

/// The prompt path's default: one row a chunk, the arithmetic the single-row
/// path used.
pub const SINGLE_ROW: usize = 1;

/// The engine's request settings.
///
/// Upstream: `common.zig:7  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub device: u32,
    /// Positions (prompt rows + frames).
    pub max_ctx: usize,
    /// Prompt rows a chunk (Metal's capacity; the CUDA path asks for its own).
    pub max_rows: usize,
    /// Query rows a prompt attention GEMM.
    pub attn_chunk: usize,
    pub max_frames: usize,
    pub threads: usize,
    /// CUDA: GEMVs launched with programmatic dependent launch.
    pub pdl: bool,
    /// A short prompt and frame at open: kernels, heuristics and the frame
    /// step ready.
    pub warmup: bool,
    /// CUDA: tower codes 2..9 on a second stream beside the next backbone row.
    pub split: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            device: 0,
            max_ctx: 4096,
            max_rows: 1024,
            attn_chunk: 512,
            max_frames: 2048,
            threads: 16,
            pdl: true,
            warmup: true,
            split: true,
        }
    }
}

impl Options {
    /// Checks the prefill capacities.
    ///
    /// Upstream: `common.zig:18  pub fn validatePrefill`.
    ///
    /// # Errors
    /// [`Error::BadPrefillRows`] past 8192 (or zero), and
    /// [`Error::BadAttentionChunk`] past 1024 (or zero).
    pub fn validate_prefill(&self) -> Result<(), Error> {
        if self.max_rows == 0 || self.max_rows > 8192 {
            return Err(Error::BadPrefillRows);
        }
        if self.attn_chunk == 0 || self.attn_chunk > 1024 {
            return Err(Error::BadAttentionChunk);
        }
        Ok(())
    }

    /// The rows one prompt chunk takes.
    ///
    /// Upstream: `common.zig:23  pub fn promptRows`.
    pub fn prompt_rows(&self, remaining: usize) -> usize {
        self.max_rows.min(remaining)
    }
}

/// The sampler's settings.
///
/// Upstream: `common.zig:28  pub const Sampling`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            temperature: 1.0,
            top_k: 30,
            top_p: 0.9,
            seed: 1,
        }
    }
}

impl Sampling {
    /// Whether the draw is greedy.
    ///
    /// Upstream: `common.zig:34  pub fn greedy`.
    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }
}

/// A callback's boxed error.
pub type CtxError = Box<dyn std::error::Error + Send + Sync>;

/// The probe callback: context, dump name, pointer, rows, width, f32 flag.
pub type ProbeFn = fn(*mut c_void, &str, u64, usize, usize, bool) -> Result<(), CtxError>;

/// The audio callback: context and samples.
pub type AudioFn = fn(*mut c_void, &[f32]) -> Result<(), CtxError>;

/// One layer's dump under the oracle's names, with device rows `[t, width]` in
/// bf16 or fp32.
///
/// Upstream: `common.zig:40  pub const Probe`.
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub ctx: *mut c_void,
    pub f: ProbeFn,
}

/// Where streamed audio goes.
///
/// Upstream: `common.zig:45  pub const Sink`.
#[derive(Clone, Copy, Debug)]
pub struct Sink {
    pub ctx: *mut c_void,
    pub audio: AudioFn,
}

/// The streaming cadence.
///
/// Upstream: `common.zig:50  pub const StreamOptions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamOptions {
    /// Frames before the first audio (4 = 186 ms of audio).
    pub first_chunk: usize,
    /// Frames a later chunk, reached by 1.25x steps from `first_chunk`
    /// (generation runs ~1.5x real time, so each chunk is made within the
    /// audio already handed over: no gap when played as it arrives).
    pub chunk: usize,
}

impl Default for StreamOptions {
    fn default() -> Self {
        StreamOptions {
            first_chunk: 4,
            chunk: 16,
        }
    }
}

/// A finished request's statistics.
///
/// Upstream: `common.zig:56  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub frames: usize,
    pub eos: bool,
    pub prompt_rows: usize,
    pub prefill_ms: f64,
    /// Request start to the first samples handed to the sink.
    pub first_audio_ms: f64,
    pub total_ms: f64,
    pub audio_s: f64,
}

impl Stats {
    /// Generated frames a second after the prefill.
    ///
    /// Upstream: `common.zig:65  pub fn fps`.
    pub fn fps(&self) -> f64 {
        self.frames as f64 / ((self.total_ms - self.prefill_ms) / 1e3)
    }
}

/// The monotonic clock in nanoseconds (the workspace's fixed-epoch clock).
///
/// Upstream: `common.zig:70  pub fn nowNs`.
pub fn now_ns() -> i128 {
    i128::from(tensorfold_core::keepalive::now_ns())
}

/// Milliseconds from `a` to `b`.
///
/// Upstream: `common.zig:74  pub fn ms`.
pub fn ms(a: i128, b: i128) -> f64 {
    (b - a) as f64 / 1e6
}

/// The byte offset of `rows` probe rows ending at `at` (None: the last rows).
///
/// Upstream: `common.zig:78  pub fn referenceOffset`.
///
/// # Errors
/// [`Error::BadProbeRows`] for a zero width, a ragged total, too many rows, or
/// an offset past the last ones.
pub fn reference_offset(
    total: usize,
    rows: usize,
    width: usize,
    at: Option<usize>,
) -> Result<usize, Error> {
    if width == 0 || total % width != 0 || rows > total / width {
        return Err(Error::BadProbeRows);
    }
    let last = total / width - rows;
    let first = at.unwrap_or(last);
    if first > last {
        return Err(Error::BadProbeRows);
    }
    Ok(first * width)
}

/// The shared settings' refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadPrefillRows,
    BadAttentionChunk,
    BadProbeRows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadPrefillRows => "BadPrefillRows",
            Error::BadAttentionChunk => "BadAttentionChunk",
            Error::BadProbeRows => "BadProbeRows",
        })
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors common.zig:86: prefill capacity rejects empty and oversized
    /// chunks.
    #[test]
    fn prefill_capacity_rejects_empty_and_oversized_chunks() {
        Options::default().validate_prefill().expect("the defaults");
        for rows in [1usize, 128, 1024, 8192] {
            Options {
                max_rows: rows,
                ..Options::default()
            }
            .validate_prefill()
            .expect("a valid row count");
        }
        for rows in [0usize, 8193, usize::MAX] {
            assert_eq!(
                Options {
                    max_rows: rows,
                    ..Options::default()
                }
                .validate_prefill(),
                Err(Error::BadPrefillRows)
            );
        }
        for rows in [0usize, 1025, usize::MAX] {
            assert_eq!(
                Options {
                    attn_chunk: rows,
                    ..Options::default()
                }
                .validate_prefill(),
                Err(Error::BadAttentionChunk)
            );
        }
    }

    /// Mirrors common.zig:98: prefill rounds cover the prompt and its partial
    /// tail.
    #[test]
    fn prefill_rounds_cover_the_prompt_and_tail() {
        let defaults = Options::default();
        assert_eq!(defaults.max_rows, 1024);
        assert_eq!(defaults.attn_chunk, 512);
        let single = Options {
            max_rows: SINGLE_ROW,
            attn_chunk: SINGLE_ROW,
            ..Options::default()
        };
        single.validate_prefill().expect("one row");
        assert_eq!(single.prompt_rows(1), 1);
        assert_eq!(single.prompt_rows(4096), 1);
        for capacity in [1usize, 2, 128, 1024] {
            let o = Options {
                max_rows: capacity,
                ..Options::default()
            };
            for n in [2usize, 127, 128, 129, 1025, 8192] {
                let mut at = 0usize;
                let mut rounds = 0usize;
                while at < n {
                    let count = o.prompt_rows(n - at);
                    assert!(count > 0 && count <= capacity && count <= n - at);
                    at += count;
                    rounds += 1;
                }
                assert_eq!(at, n);
                assert_eq!(rounds, n.div_ceil(capacity));
                assert_eq!(o.prompt_rows(n - at), 0);
            }
        }
    }

    /// Mirrors common.zig:126: prompt probes select matching rows instead of
    /// the reference tail.
    #[test]
    fn prompt_probes_select_matching_rows() {
        assert_eq!(reference_offset(128 * 16, 1, 16, Some(0)), Ok(0));
        assert_eq!(reference_offset(128 * 16, 64, 16, Some(64)), Ok(64 * 16));
        assert_eq!(reference_offset(128 * 16, 1, 16, None), Ok(127 * 16));
        assert_eq!(
            reference_offset(128 * 16, 2, 16, Some(127)),
            Err(Error::BadProbeRows)
        );
        assert_eq!(
            reference_offset(128 * 16, 129, 16, Some(0)),
            Err(Error::BadProbeRows)
        );
        assert_eq!(
            reference_offset(128 * 16, 1, 0, Some(0)),
            Err(Error::BadProbeRows)
        );
        assert_eq!(
            reference_offset(128 * 16, 1, 16, Some(usize::MAX)),
            Err(Error::BadProbeRows)
        );
    }

    /// Upstream has no walk for the sampler or the stream cadence; this one
    /// pins the greedy rule and the defaults.
    #[test]
    fn the_sampler_and_stream_defaults() {
        assert!(
            Sampling {
                temperature: 0.0,
                ..Sampling::default()
            }
            .greedy()
        );
        assert!(
            Sampling {
                top_k: 1,
                ..Sampling::default()
            }
            .greedy()
        );
        assert!(!Sampling::default().greedy());
        assert_eq!(
            StreamOptions::default(),
            StreamOptions {
                first_chunk: 4,
                chunk: 16
            }
        );
        let s = Stats {
            frames: 100,
            prefill_ms: 500.0,
            total_ms: 1500.0,
            ..Stats::default()
        };
        assert!((s.fps() - 100.0).abs() < 1e-12);
        assert!((ms(1_000_000, 3_500_000) - 2.5).abs() < 1e-12);
        let _ = now_ns();
    }
}
