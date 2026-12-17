//! Exact TFPN extent arithmetic and transactional output-directory
//! publication.
//!
//! Port of `zig/src/cli/tfq3_encode_output.zig` (114 lines). The io argument
//! is `std::fs`, the allocator is each container's own, and the temporary
//! directory's nonce comes from the wall clock.

use std::path::{Path, PathBuf};

use crate::tfq3_cli_output as output_guard;

/// Why an extent overflowed or a directory was refused.
#[derive(Debug)]
pub enum Error {
    OutputTooLarge,
    InvalidOutput,
    SourceOutputAlias,
    OutputNotEmpty,
    TempDirectoryUnavailable,
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::OutputTooLarge => "OutputTooLarge",
            Error::InvalidOutput => "InvalidOutput",
            Error::SourceOutputAlias => "SourceOutputAlias",
            Error::OutputNotEmpty => "OutputNotEmpty",
            Error::TempDirectoryUnavailable => "TempDirectoryUnavailable",
            Error::Io(e) => return write!(f, "{e}"),
        })
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// The halves and 32-bit words a matrix encodes to.
///
/// Upstream: `tfq3_encode_output.zig:6  pub const MatrixCounts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixCounts {
    pub halfs: u64,
    pub words: u64,
}

/// One shard's section offsets and total size.
///
/// Upstream: `tfq3_encode_output.zig:7  pub const ShardLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardLayout {
    pub off_meta: u64,
    pub off_scales: u64,
    pub off_weights: u64,
    pub halfs: u64,
    pub words: u64,
    pub size: u64,
}

/// A checked sum.
///
/// Upstream: `tfq3_encode_output.zig:9  fn add`.
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::OutputTooLarge)
}

/// A checked product.
///
/// Upstream: `tfq3_encode_output.zig:13  fn mul`.
fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::OutputTooLarge)
}

/// Round up to 16 KiB.
///
/// Upstream: `tfq3_encode_output.zig:17  fn align16k`.
fn align16k(x: u64) -> Result<u64, Error> {
    let rounded = add(x, 16383)?;
    mul(rounded / 16384, 16384)
}

/// A matrix's half and word counts for its rows, columns and bits.
///
/// Upstream: `tfq3_encode_output.zig:22  pub fn matrixCounts`.
///
/// # Errors
/// [`Error::OutputTooLarge`] on overflow.
pub fn matrix_counts(r: u32, c: u32, bits: u32) -> Result<MatrixCounts, Error> {
    let cells = mul(u64::from(r), u64::from(c))?;
    Ok(MatrixCounts {
        halfs: mul(u64::from(r) / 128, u64::from(c) / 128)?,
        words: mul(cells, u64::from(bits))? / 32,
    })
}

/// A shard's section offsets and total size for its metadata count, halves
/// and words.
///
/// Upstream: `tfq3_encode_output.zig:28  pub fn shardLayout`.
///
/// # Errors
/// [`Error::OutputTooLarge`] on overflow.
pub fn shard_layout(count: usize, halfs: u64, words: u64) -> Result<ShardLayout, Error> {
    let meta_end = add(64, mul(count as u64, 128)?)?;
    let off_scales = align16k(meta_end)?;
    let off_weights = align16k(add(off_scales, mul(halfs, 2)?)?)?;
    Ok(ShardLayout {
        off_meta: 64,
        off_scales,
        off_weights,
        halfs,
        words,
        size: align16k(add(off_weights, mul(words, 4)?)?)?,
    })
}

/// A staged output directory: the temp path, the final one and whether the
/// final one existed empty.
///
/// Upstream: `tfq3_encode_output.zig:40  pub const Stage`.
#[derive(Debug)]
pub struct Stage {
    pub path: PathBuf,
    pub out: PathBuf,
    pub existing_empty: bool,
    pub active: bool,
}

impl Stage {
    /// Output must be absent or empty and may never equal or contain the
    /// source, or be contained by it.
    ///
    /// Upstream: `tfq3_encode_output.zig:47  pub fn init`.
    ///
    /// # Errors
    /// [`Error::InvalidOutput`] for an empty or `.`/`..` output name,
    /// [`Error::SourceOutputAlias`] when source and output overlap,
    /// [`Error::OutputNotEmpty`] when the output exists and is not an empty
    /// directory, [`Error::TempDirectoryUnavailable`] when no temp name is
    /// free, and the file system's own errors.
    pub fn init(src: &Path, out: &Path) -> Result<Stage, Error> {
        if out.as_os_str().is_empty() {
            return Err(Error::InvalidOutput);
        }
        let base = out
            .file_name()
            .map(|s| s.to_os_string())
            .unwrap_or_default();
        if base.is_empty() || base == "." || base == ".." {
            return Err(Error::InvalidOutput);
        }
        if output_guard::overlaps(src, out)? {
            return Err(Error::SourceOutputAlias);
        }
        let mut exists = true;
        match std::fs::symlink_metadata(out) {
            Err(e)
                if e.kind() == std::io::ErrorKind::NotFound
                    || e.kind() == std::io::ErrorKind::NotADirectory =>
            {
                exists = false;
            }
            Err(e) => return Err(e.into()),
            Ok(st) => {
                if !st.is_dir() {
                    return Err(Error::OutputNotEmpty);
                }
                if std::fs::read_dir(out)?.next().is_some() {
                    return Err(Error::OutputNotEmpty);
                }
            }
        }
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        for _ in 0..100 {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("the clock is past the epoch")
                .as_nanos() as u64;
            let candidate = parent.join(format!(".{}.tfq3-tmp-{nonce:x}", base.to_string_lossy()));
            match std::fs::create_dir(&candidate) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
                Ok(()) => {
                    return Ok(Stage {
                        path: candidate,
                        out: out.to_path_buf(),
                        existing_empty: exists,
                        active: true,
                    });
                }
            }
        }
        Err(Error::TempDirectoryUnavailable)
    }

    /// Remove the temp directory, if still active.
    ///
    /// Upstream: `tfq3_encode_output.zig:84  pub fn cleanup`.
    pub fn cleanup(&mut self) {
        if self.active {
            let _ = std::fs::remove_dir_all(&self.path);
        }
        self.active = false;
    }

    /// Rename replaces an empty directory atomically; fallback publication is
    /// safe elsewhere.
    ///
    /// Upstream: `tfq3_encode_output.zig:90  pub fn publish`.
    ///
    /// # Errors
    /// The rename's own error, or [`Error::OutputNotEmpty`] when the fallback
    /// finds the output directory filled meanwhile.
    pub fn publish(&mut self) -> Result<(), Error> {
        match std::fs::rename(&self.path, &self.out) {
            Ok(()) => {
                self.active = false;
                Ok(())
            }
            Err(e) => {
                if !self.existing_empty {
                    return Err(e.into());
                }
                if e.kind() != std::io::ErrorKind::DirectoryNotEmpty {
                    return Err(e.into());
                }
                let empty = std::fs::read_dir(&self.out)?.next().is_none();
                if !empty {
                    return Err(Error::OutputNotEmpty);
                }
                std::fs::remove_dir(&self.out)?;
                if let Err(rename_error) = std::fs::rename(&self.path, &self.out) {
                    let _ = std::fs::create_dir_all(&self.out);
                    return Err(rename_error.into());
                }
                self.active = false;
                Ok(())
            }
        }
    }
}
