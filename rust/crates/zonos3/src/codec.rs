//! ZONOS3's codec decoder: options and state/workspace device bytes, without a device.
//!
//! Port of `zig/src/families/zonos3/cuda/codec.zig`'s constants, `Options`
//! and `stateBytes` counting allocator (the GPU decoder and weight loader are
//! a device gap).

/// Upstream: `cuda/codec.zig:11  pub const sample_rate`.
pub const SAMPLE_RATE: u32 = 44100;
/// Output samples a code frame.
///
/// Upstream: `cuda/codec.zig:12  pub const frame_samples`.
pub const FRAME_SAMPLES: usize = 2940;
const INTERNAL_FRAME: usize = 2944;
const HEAD_RATE: usize = 16;
const WIDTH: usize = 768;
const SEM_BLOCKS: usize = 4;
const HEAD_BLOCKS: usize = 8;
const N_FFTS: [usize; 2] = [736, 2208];
/// Upstream `codec_weights.stages`: (d, layers) per stage.
const STAGES: [(usize, usize); 5] = [(1280, 2), (768, 2), (768, 2), (768, 2), (768, 2)];

/// The codec's options.
///
/// Upstream: `cuda/codec.zig:16  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// code frames a request
    pub max_frames: usize,
    /// code frames a pass through the trunk
    pub pass_frames: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            max_frames: 2048,
            pass_frames: 32,
        }
    }
}

/// Why the codec's options are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadFrameBudget,
    BadPassFrames,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadFrameBudget => "BadFrameBudget",
            Error::BadPassFrames => "BadPassFrames",
        })
    }
}

impl std::error::Error for Error {}

impl Options {
    /// Upstream: `cuda/codec.zig:20  pub fn validate`.
    ///
    /// # Errors
    /// [`Error::BadFrameBudget`] or [`Error::BadPassFrames`].
    pub fn validate(&self) -> Result<(), Error> {
        if self.max_frames == 0 || self.max_frames > 8192 {
            return Err(Error::BadFrameBudget);
        }
        if self.pass_frames == 0 || self.pass_frames > self.max_frames {
            return Err(Error::BadPassFrames);
        }
        Ok(())
    }

    /// Device bytes of the state and workspaces `o` allocates: the allocation code itself, counting.
    ///
    /// Upstream: `cuda/codec.zig:117  pub fn stateBytes`.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        let alloc = |bytes: usize| bytes.max(256);
        let t = self.max_frames;
        let r = HEAD_RATE * self.pass_frames;
        let one = WIDTH * 6 * 4;
        let mut total = alloc((SEM_BLOCKS + HEAD_BLOCKS) * one);
        for (si, &(d, layers)) in STAGES.iter().enumerate() {
            let bytes = (t << si) * d * 4;
            for _ in 0..2 * layers {
                total += alloc(bytes);
            }
        }
        for n in N_FFTS {
            total += alloc(HEAD_RATE * t * n * 4);
        }
        total += alloc(self.pass_frames * 10 * 4);
        for _ in 0..5 {
            total += alloc(r * WIDTH * 4);
        }
        total += alloc(r * 3072 * 4);
        total += alloc(2 * t * INTERNAL_FRAME * 4);
        total += alloc(t * INTERNAL_FRAME * 4);
        total += alloc(t * FRAME_SAMPLES * 4);
        total
    }
}
