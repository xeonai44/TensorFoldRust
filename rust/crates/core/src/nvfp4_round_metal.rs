//! NVFP4 round trip on Metal (kernels/metal/core/nvfp4_round.metal): bf16
//! rows in place, as core/nvfp4_round.zig.
//!
//! Port of `zig/src/core/nvfp4_round_metal.zig` (49 lines) — the width
//! check, source selection and dispatch over the byte-identical kernel.
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Device, Encoder, Pipeline};

pub use crate::block_rows::Ref;

/// The byte-identical kernel (upstream `kernel_sources.core_nvfp4_round`).
const CORE_NVFP4_ROUND: &str = include_str!("../../../kernels/metal/core/nvfp4_round.metal");

/// Why an NVFP4 round width or pipeline refused (upstream
/// nvfp4_round_metal.zig's error set and the compile path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Nvfp4Width,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Nvfp4Width => {
                write!(f, "the NVFP4 round needs whole groups of 16, at least one")
            }
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// The library's text: `ctl` plants a contract control (0: none).
///
/// Upstream: `nvfp4_round_metal.zig:9  source` — the port's `String`
/// allocation cannot fail, so the allocator parameter is gone.
pub fn source(ctl: u8) -> String {
    format!("#define TF_CTL {ctl}\n{CORE_NVFP4_ROUND}")
}

/// Refuses what the kernel cannot take: whole groups of 16, at least one, a
/// u32 count of groups.
///
/// Upstream: `nvfp4_round_metal.zig:14  check`.
pub fn check(values: usize) -> Result<(), Error> {
    if values == 0 || values % 16 != 0 || values / 16 > u32::MAX as usize {
        return Err(Error::Nvfp4Width);
    }
    Ok(())
}

/// The round-trip pipeline (upstream nvfp4_round_metal.zig:18 `Pipe`).
pub struct Pipe {
    pub pipe: Pipeline,
}

impl Pipe {
    /// Compile the source and build the round pipeline.
    ///
    /// Upstream: `nvfp4_round_metal.zig:21  Pipe.init` —
    /// `math_functions = .precise`, which is the port's
    /// [`CompileOptions::plain`].
    pub fn init(device: &Device, ctl: u8) -> Result<Pipe, Error> {
        let text = source(ctl);
        let lib =
            Library::from_source(device, &text, CompileOptions::plain()).map_err(Error::Compile)?;
        let pipe = lib
            .pipeline(device, "tf_nvfp4_round", false)
            .map_err(Error::Compile)?;
        Ok(Pipe { pipe })
    }

    /// `values` bf16 at x (groups of 16 in a row) rounded to NVFP4 in place.
    ///
    /// Upstream: `nvfp4_round_metal.zig:33  rows`.
    pub fn rows(&self, e: &Encoder<'_>, x: &Ref, values: usize) -> Result<(), Error> {
        check(values)?;
        let groups = (values / 16) as u32;
        e.set_pipeline(&self.pipe);
        e.set_buffer(&x.buf, x.off, 0);
        e.set_value(&groups, 1);
        e.dispatch((u64::from(groups), 1, 1), (64, 1, 1));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole groups of 16 only (upstream nvfp4_round_metal.zig's test).
    #[test]
    fn nvfp4_round_on_metal_whole_groups_of_16_only() {
        check(512).unwrap();
        check(16).unwrap();
        assert_eq!(Err(Error::Nvfp4Width), check(0));
        assert_eq!(Err(Error::Nvfp4Width), check(24));
    }
}
