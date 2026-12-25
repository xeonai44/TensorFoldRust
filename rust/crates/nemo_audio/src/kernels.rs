//! nemo_audio.cu's launches: mel features, their norm, q/k norm and rotary,
//! head-64 attention, speaker head, fusion.
//!
//! Port of `zig/src/families/nemo_audio/kernels.zig` (147 lines). The host
//! slice keeps the kernel name registry, the copied kernel sources, the launch
//! geometry and the host-visible refusals; the CUDA module load and launches
//! bind `tensorfold-cuda` in the device tranche and are skipped here.

/// The most rows one head-64 attention call takes (the kernel's score row in
/// shared memory).
///
/// Upstream: `kernels.zig:6  pub const attention_rows`.
pub const ATTENTION_ROWS: usize = 1024;

/// The launch block for every nemo_audio kernel (`launch.zig`'s 256 threads;
/// `kernels.zig:140`).
pub const BLOCK: u32 = 256;

/// The image the kernels load from (`kernels.zig:29  cuda.kernels.nemo_audio`).
pub const IMAGE: &str = "nemo_audio";

/// The functions `Kernels.load` resolves, in upstream's order
/// (`kernels.zig:33-40`).
pub const FUNCTIONS: [&str; 8] = [
    "tf_nemo_mel",
    "tf_nemo_norm",
    "tf_nemo_qk",
    "tf_nemo_attn64",
    "tf_nemo_taps",
    "tf_nemo_relu",
    "tf_nemo_preds",
    "tf_nemo_fuse",
];

/// The same entry points under a registry-oriented name.
pub const KERNEL_NAMES: [&str; 8] = FUNCTIONS;

/// The copied kernel sources, byte-identical under `rust/kernels/cuda/`.
/// Upstream embeds `nemo_audio`'s fatbin (`zig/src/cuda/kernels.zig:63`); the
/// port keeps the sources the kernel build reads.
///
/// Upstream: `kernels.zig:29`.
pub const SOURCE: &str = include_str!("../../../kernels/cuda/nemo_audio.cu");
/// Upstream: `zig/kernels/cuda/nemo_audio.cuh`.
pub const HEADER: &str = include_str!("../../../kernels/cuda/nemo_audio.cuh");
pub const GLUE_MATH: &str = include_str!("../../../kernels/cuda/common/glue_math.cuh");
pub const REDUCE: &str = include_str!("../../../kernels/cuda/common/reduce.cuh");
pub const VEC: &str = include_str!("../../../kernels/cuda/common/vec.cuh");

/// One file in the embedded kernel source registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelSource {
    pub path: &'static str,
    pub source: &'static str,
}

/// Every file the `nemo_audio` kernel translation unit includes.
pub const SOURCES: [KernelSource; 5] = [
    KernelSource {
        path: "cuda/nemo_audio.cu",
        source: SOURCE,
    },
    KernelSource {
        path: "cuda/nemo_audio.cuh",
        source: HEADER,
    },
    KernelSource {
        path: "cuda/common/glue_math.cuh",
        source: GLUE_MATH,
    },
    KernelSource {
        path: "cuda/common/reduce.cuh",
        source: REDUCE,
    },
    KernelSource {
        path: "cuda/common/vec.cuh",
        source: VEC,
    },
];

/// The host-visible refusals of the kernel launches (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BuiltWithoutKernels,
    AudioTooShort,
    UnsupportedShape,
    AudioRows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BuiltWithoutKernels => "BuiltWithoutKernels",
            Error::AudioTooShort => "AudioTooShort",
            Error::UnsupportedShape => "UnsupportedShape",
            Error::AudioRows => "AudioRows",
        })
    }
}

impl std::error::Error for Error {}

/// A launch grid (`Grid.x`, `Grid.y`; z is always 1). A zero `x` is `go`'s
/// skip.
///
/// Upstream: `kernels.zig:138  fn go` with `cuda.Dim3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub x: u32,
    pub y: u32,
}

impl Grid {
    pub const fn new(x: u32, y: u32) -> Grid {
        Grid { x, y }
    }

    /// `go` returns without a launch when `grid.x == 0` (`kernels.zig:139`).
    pub fn skipped(self) -> bool {
        self.x == 0
    }
}

/// Upstream: `kernels.zig:12  fn ceil`.
pub fn ceil(n: usize, d: usize) -> u32 {
    n.div_ceil(d) as u32
}

/// `mel`'s grid: one block a frame (`kernels.zig:49-60`).
pub fn mel_grid(frames: usize) -> Grid {
    Grid::new(frames as u32, 1)
}

/// `norm`'s grid: 128 features / 32 (`kernels.zig:63-72`).
pub fn norm_grid() -> Grid {
    Grid::new((128 / 32) as u32, 1)
}

/// `norm`'s host admission: valid < 2 refuses (`kernels.zig:64`).
pub fn norm_admit(valid: usize) -> Result<(), Error> {
    if valid < 2 {
        return Err(Error::AudioTooShort);
    }
    Ok(())
}

/// `qk`'s grid and host admission (`kernels.zig:75-85`).
///
/// # Errors
/// [`Error::UnsupportedShape`] for a head dim other than 64 or 128.
pub fn qk_grid(rows: usize, heads: usize, dim: usize) -> Result<Grid, Error> {
    if dim != 64 && dim != 128 {
        return Err(Error::UnsupportedShape);
    }
    Ok(Grid::new(rows as u32, ceil(2 * heads, 8)))
}

/// `attention`'s grid and host admission (`kernels.zig:88-98`).
///
/// # Errors
/// [`Error::AudioRows`] past [`ATTENTION_ROWS`]. A zero-row call succeeds with
/// a skipped grid, as upstream returns before the launch.
pub fn attention_grid(rows: usize, heads: usize) -> Result<Grid, Error> {
    if rows == 0 {
        return Ok(Grid::new(0, heads as u32));
    }
    if rows > ATTENTION_ROWS {
        return Err(Error::AudioRows);
    }
    Ok(Grid::new(ceil(rows, 8), heads as u32))
}

/// `taps`'s grid (`kernels.zig:101-108`).
pub fn taps_grid(rows: usize) -> Grid {
    Grid::new(rows as u32, 1)
}

/// `relu`'s grid (`kernels.zig:110-115`).
pub fn relu_grid(count: usize) -> Grid {
    Grid::new(ceil(count, 256), 1)
}

/// `preds`'s grid (`kernels.zig:118-124`).
pub fn preds_grid(rows: usize, spk: usize) -> Grid {
    Grid::new(ceil(rows * spk, 256), 1)
}

/// `fuse`'s grid: zero rows skip the launch (`kernels.zig:127-135`).
pub fn fuse_grid(rows: usize) -> Grid {
    Grid::new(rows as u32, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `kernels.zig:143` "nemo audio launch geometry".
    #[test]
    fn nemo_audio_launch_geometry() {
        assert_eq!(104u32, ceil(828, 8));
        assert_eq!(2u32, ceil(2 * 8, 8));
        assert_eq!(3u32, ceil(2 * 10, 8));
    }

    /// Port-added: the kernel name and source registry carries upstream's
    /// eight entry points and the five copied files.
    #[test]
    fn nemo_audio_kernel_registry_and_refusals_are_exact() {
        assert_eq!(IMAGE, "nemo_audio");
        assert_eq!(ATTENTION_ROWS, 1024);
        assert_eq!(BLOCK, 256);
        assert!(FUNCTIONS.iter().all(|f| SOURCE.contains(f)));
        for s in SOURCES {
            assert!(!s.source.is_empty(), "{}", s.path);
        }
        assert!(HEADER.contains("common/glue_math.cuh"));
        assert!(HEADER.contains("common/reduce.cuh"));
        assert_eq!(norm_grid(), Grid::new(4, 1));
        assert_eq!(qk_grid(600, 8, 64), Ok(Grid { x: 600, y: 2 }));
        assert_eq!(qk_grid(1, 10, 128), Ok(Grid { x: 1, y: 3 }));
        assert_eq!(qk_grid(1, 8, 96), Err(Error::UnsupportedShape));
        assert_eq!(attention_grid(0, 8), Ok(Grid { x: 0, y: 8 }));
        assert!(attention_grid(0, 8).is_ok_and(|g| g.skipped()));
        assert_eq!(attention_grid(828, 8), Ok(Grid { x: 104, y: 8 }));
        assert_eq!(attention_grid(1025, 8), Err(Error::AudioRows));
        assert_eq!(norm_admit(1), Err(Error::AudioTooShort));
        assert_eq!(norm_admit(2), Ok(()));
        assert!(mel_grid(0).skipped());
        assert_eq!(relu_grid(257), Grid::new(2, 1));
        assert_eq!(preds_grid(1, 8), Grid::new(1, 1));
        assert_eq!(preds_grid(33, 8), Grid::new(2, 1));
        assert!(fuse_grid(0).skipped());
        assert_eq!(taps_grid(5), Grid::new(5, 1));
    }
}
