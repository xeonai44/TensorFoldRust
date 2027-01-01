//! Host qualification predicate of Drama 3's staged tower GEMV speed probe.
//!
//! Port of the host subset of `zig/src/families/drama3/cuda/speed_probe.zig`
//! (`allowed` at `:5`) and its inline walk at `:50`. `verify`'s cuBLASLt
//! probe, module load, uploads, launches and downloads stay device gaps.

/// Whether a device with compute capability `sm` and cuBLASLt version `blas`
/// may run the staged tower GEMV candidate for an `n x k` projection: only
/// SM 121 with cuBLASLt 130101, whole row tiles of 8 and whole K blocks of
/// 256 (`speed_probe.zig:5`).
#[must_use]
pub fn allowed(sm: u32, blas: usize, n: usize, k: usize) -> bool {
    sm == 121 && blas == 130101 && n > 0 && n % 8 == 0 && k > 0 && k % 256 == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `speed_probe.zig:50` "unqualified architectures, libraries
    /// and partial row tiles keep the baseline".
    #[test]
    fn unqualified_architectures_libraries_and_partial_row_tiles_keep_the_baseline() {
        assert!(allowed(121, 130101, 2048, 2048));
        assert!(!allowed(89, 130101, 2048, 2048));
        assert!(!allowed(121, 130100, 2048, 2048));
        assert!(!allowed(121, 130101, 4097, 2048));
    }

    /// Port-added: every boundary of the predicate, including the zero
    /// denominators and the K tile edge.
    #[test]
    fn port_added_qualification_boundaries() {
        assert!(allowed(121, 130101, 8, 256));
        assert!(!allowed(121, 130101, 0, 256));
        assert!(!allowed(121, 130101, 8, 0));
        assert!(!allowed(121, 130101, 8, 512 - 1));
        assert!(allowed(121, 130101, 2048, 256));
        assert!(!allowed(120, 130101, 2048, 4096));
        assert!(!allowed(121, 130102, 2048, 4096));
    }
}
