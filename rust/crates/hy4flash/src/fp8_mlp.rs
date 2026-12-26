//! Hy4-flash's MLP sublayer on one rank: host declaration and row-shape check.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/mlp.zig` (296 lines). `Kernels`, `Scratch`,
//! `norm`, `partialProf`, `ffn`, `moe`, `finish` and `rankSum` are CUDA
//! launches and stay gaps; [`check_rows`] and the `ShardedComm` host struct
//! are complete.

/// The module's host-reachable refusal (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooManyRows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TooManyRows")
    }
}

impl std::error::Error for Error {}

/// Upstream: `mlp.zig:161  pub const ShardedComm` (the host callback shape;
/// the device function pointers themselves are the CUDA gap).
pub struct ShardedComm<C> {
    pub ctx: C,
    pub rank: u32,
}

/// The row-count refusal at the head of `partialProf` (`mlp.zig:174`).
///
/// # Errors
/// [`Error::TooManyRows`] when `rows` exceeds the scratch's planned rows.
pub fn check_rows(rows: usize, scratch_rows: usize) -> Result<(), Error> {
    if rows > scratch_rows {
        return Err(Error::TooManyRows);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adapted from `mlp.zig:291` "every launcher compiles on a host without
    /// kernels": only the host half is ported, so this pins `partialProf`'s
    /// row check and the `ShardedComm` declaration.
    #[test]
    fn mlp_host_row_check_and_declaration() {
        assert_eq!(check_rows(0, 8), Ok(()));
        assert_eq!(check_rows(8, 8), Ok(()));
        assert_eq!(check_rows(9, 8), Err(Error::TooManyRows));
        let comm = ShardedComm {
            ctx: (),
            rank: 1,
        };
        assert_eq!(comm.rank, 1);
    }
}
