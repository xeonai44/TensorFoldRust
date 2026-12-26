//! CPU-only commands for the admitted adapter and serial oracle.
//!
//! Host CLI argument-validation part of
//! `zig/src/families/deepseek_v41/loop_asset_tool.zig` (86 lines) and its one
//! host test. The `check` and `entry` bodies call `Adapter::open` / the
//! serial oracle; the adapter admission is in [`crate::loop_adapter`] and the
//! serial oracle in [`crate::loop_reference`], while file I/O stubs are left
//! out of this port (the tool binary is not part of the library).

use crate::loop_adapter::{self, Depth};

/// The tool's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadArguments,
    BadLoopDigest,
    UnsupportedLoopDepth,
    UnsupportedOperation,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadArguments => "BadArguments",
            Error::BadLoopDigest => "BadLoopDigest",
            Error::UnsupportedLoopDepth => "UnsupportedLoopDepth",
            Error::UnsupportedOperation => "UnsupportedOperation",
        })
    }
}

impl std::error::Error for Error {}

/// `loop_asset_tool.zig:26  fn run`: parses the command line and refuses GPU
/// or incomplete operations (`loop_asset_tool.zig:80  test`). Valid commands
/// parse their digest and depth, then report [`Error::UnsupportedOperation`]
/// because the file-reading tool body is not part of the library port.
///
/// # Errors
/// [`Error::BadArguments`], [`Error::BadLoopDigest`] or
/// [`Error::UnsupportedLoopDepth`] for a malformed command line.
pub fn run(args: &[&str]) -> Result<(), Error> {
    if args.len() == 6 && args[1] == "adapter" {
        loop_adapter::parse_digest(args[4]).map_err(|_| Error::BadLoopDigest)?;
        Depth::parse(args[5]).map_err(|_| Error::UnsupportedLoopDepth)?;
        return Err(Error::UnsupportedOperation);
    }
    if args.len() == 8 && args[1] == "entry" {
        loop_adapter::parse_digest(args[4]).map_err(|_| Error::BadLoopDigest)?;
        return Err(Error::UnsupportedOperation);
    }
    Err(Error::BadArguments)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `loop_asset_tool.zig:80  test "loop check refuses GPU and
    /// incomplete operations"`.
    #[test]
    fn loop_check_refuses_gpu_and_incomplete_operations() {
        assert_eq!(
            Err(Error::BadArguments),
            run(&[
                "loop-check", "generate", "base", "adapter", "pin", "out"
            ])
        );
        assert_eq!(
            Err(Error::BadArguments),
            run(&["loop-check", "entry", "base", "adapter", "pin"])
        );
        assert_eq!(
            Err(Error::BadLoopDigest),
            run(&[
                "loop-check",
                "adapter",
                "base",
                "adapter",
                "pin",
                "2"
            ])
        );
    }
}
