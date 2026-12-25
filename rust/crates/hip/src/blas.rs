//! rocBLAS BF16 matrix products with FP32 accumulation on the caller's HIP
//! stream.
//!
//! Port of `zig/src/hip/blas.zig` (280 lines): the pure host half — geometry
//! and alias validation, head batch sizes and the workspace symbol table. The
//! dynamic library loading and rocBLAS launches stay with the recorded device
//! walks.

/// Upstream: `blas.zig:12  pub const workspace_bytes`.
pub const WORKSPACE_BYTES: usize = 32 << 20;

/// Upstream: `blas.zig:10  pub const Error`'s own names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    MissingSymbol,
    RocblasFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Invalid => "invalid BLAS arguments",
            Error::MissingSymbol => "the library is missing a symbol",
            Error::RocblasFailed => "rocBLAS failed",
        })
    }
}

impl std::error::Error for Error {}

/// The product calls' exact symbol table (the workspace calls are separate).
///
/// Upstream: `blas.zig:14  const Api`.
pub const API_SYMBOLS: [&str; 5] = [
    "rocblas_create_handle",
    "rocblas_destroy_handle",
    "rocblas_set_stream",
    "rocblas_gemm_ex",
    "rocblas_gemm_strided_batched_ex",
];

/// The workspace calls, which only the BF16 path makes: looked up when it
/// first sets a workspace, never at `open`.
///
/// Upstream: `blas.zig:23  pub const WorkspaceApi`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceApi {
    pub set_workspace: bool,
    pub get_device_memory_size: bool,
    pub is_managing_device_memory: bool,
}

/// Upstream: `blas.zig:29  pub fn resolveWorkspace`'s field names, in the
/// struct's declaration order.
pub const WORKSPACE_SYMBOLS: [&str; 3] = [
    "rocblas_set_workspace",
    "rocblas_get_device_memory_size",
    "rocblas_is_managing_device_memory",
];

/// A symbol lookup, as `std.DynLib.lookup` gives the loader.
pub trait SymbolLookup {
    fn has_symbol(&self, name: &str) -> bool;
}

/// Every call of `WorkspaceApi` from `lib`, or the name of the first one it
/// lacks.
///
/// Upstream: `blas.zig:29  pub fn resolveWorkspace`.
pub fn resolve_workspace<L: SymbolLookup>(
    lib: &L,
    out: &mut WorkspaceApi,
) -> Option<&'static str> {
    *out = WorkspaceApi::default();
    for name in WORKSPACE_SYMBOLS {
        if !lib.has_symbol(name) {
            return Some(name);
        }
    }
    out.set_workspace = true;
    out.get_device_memory_size = true;
    out.is_managing_device_memory = true;
    None
}

/// Upstream: `blas.zig:153  pub const Heads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heads {
    pub keys: usize,
    pub queries: usize,
    pub heads: usize,
    pub head_dim: usize,
}

/// Upstream: `blas.zig:162  Heads.sizes`'s result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadSizes {
    pub w: usize,
    pub rows: usize,
    pub block: usize,
}

impl Heads {
    /// The products the batches take, each checked: W, heads x queries and
    /// keys x queries (Invalid: zero or overflow).
    ///
    /// Upstream: `blas.zig:162  fn sizes`.
    pub fn sizes(self) -> Result<HeadSizes, Error> {
        if self.keys == 0 || self.queries == 0 || self.heads == 0 || self.head_dim == 0 {
            return Err(Error::Invalid);
        }
        Ok(HeadSizes {
            w: self
                .heads
                .checked_mul(self.head_dim)
                .ok_or(Error::Invalid)?,
            rows: self
                .heads
                .checked_mul(self.queries)
                .ok_or(Error::Invalid)?,
            block: self
                .keys
                .checked_mul(self.queries)
                .ok_or(Error::Invalid)?,
        })
    }
}

/// Upstream: `blas.zig:175  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub m: i32,
    pub n: i32,
    pub k: i32,
}

impl Shape {
    /// Upstream: `blas.zig:180  pub fn of`.
    pub fn of(m: usize, n: usize, k: usize) -> Result<Shape, Error> {
        if m == 0
            || n == 0
            || k == 0
            || m.max(n).max(k) > i32::MAX as usize
        {
            return Err(Error::Invalid);
        }
        Ok(Shape {
            m: m as i32,
            n: n as i32,
            k: k as i32,
        })
    }
}

fn extent(start: u64, rows: usize, width: usize, size: usize) -> Result<u64, Error> {
    let count = (rows as u64)
        .checked_mul(width as u64)
        .ok_or(Error::Invalid)?;
    let bytes = count
        .checked_mul(size as u64)
        .ok_or(Error::Invalid)?;
    start.checked_add(bytes).ok_or(Error::Invalid)?;
    Ok(bytes)
}

fn overlap(a: u64, an: u64, b: u64, bn: u64) -> bool {
    let (Some(ae), Some(be)) = (a.checked_add(an), b.checked_add(bn)) else {
        return true;
    };
    a < be && b < ae
}

/// Upstream: `blas.zig:198  fn check`.
pub fn check(status: i32) -> Result<(), Error> {
    if status != 0 {
        eprintln!("rocBLAS status {status}");
        return Err(Error::RocblasFailed);
    }
    Ok(())
}

/// The refusals `useWorkspace` makes before calling the library.
///
/// Upstream: `blas.zig:64  Blas.useWorkspace` (its refusal prefix).
pub fn check_use_workspace(ptr: u64, bytes: usize) -> Result<(), Error> {
    if ptr == 0 || bytes == 0 {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// The geometry, alignment and output-alias refusals `project` makes before
/// calling the library.
///
/// Upstream: `blas.zig:99  Blas.product` (its refusal prefix).
pub fn check_project(
    x: u64,
    w: u64,
    out: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Shape, Error> {
    let shape = Shape::of(m, n, k)?;
    if x == 0 || w == 0 || out == 0 || x % 2 != 0 || w % 2 != 0 || out % 2 != 0 {
        return Err(Error::Invalid);
    }
    let xb = extent(x, m, k, 2)?;
    let wb = extent(w, n, k, 2)?;
    let yb = extent(out, m, n, 2)?;
    if overlap(x, xb, out, yb) || overlap(w, wb, out, yb) {
        return Err(Error::Invalid);
    }
    Ok(shape)
}

/// The geometry, alignment and output-alias refusals `scores` makes before
/// calling the library.
///
/// Upstream: `blas.zig:135  Blas.scores` (its refusal prefix).
pub fn check_scores(
    q: u64,
    k: u64,
    out: u64,
    h: Heads,
) -> Result<HeadSizes, Error> {
    let z = h.sizes()?;
    let w = z.w;
    if q == 0 || k == 0 || out == 0 || q % 2 != 0 || k % 2 != 0 || out % 4 != 0 {
        return Err(Error::Invalid);
    }
    let qb = extent(q, h.queries, w, 2)?;
    let kb = extent(k, h.keys, w, 2)?;
    let sb = extent(out, z.rows, h.keys, 4)?;
    if overlap(q, qb, out, sb) || overlap(k, kb, out, sb) {
        return Err(Error::Invalid);
    }
    Ok(z)
}

/// The geometry, alignment and output-alias refusals `context` makes before
/// calling the library.
///
/// Upstream: `blas.zig:147  Blas.context` (its refusal prefix).
pub fn check_context(
    p: u64,
    v: u64,
    out: u64,
    h: Heads,
) -> Result<HeadSizes, Error> {
    let z = h.sizes()?;
    let w = z.w;
    if p == 0 || v == 0 || out == 0 || p % 4 != 0 || v % 4 != 0 || out % 4 != 0 {
        return Err(Error::Invalid);
    }
    let pb = extent(p, z.rows, h.keys, 4)?;
    let vb = extent(v, h.keys, w, 4)?;
    let ob = extent(out, h.queries, w, 4)?;
    if overlap(p, pb, out, ob) || overlap(v, vb, out, ob) {
        return Err(Error::Invalid);
    }
    Ok(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors blas.zig:237: BLAS refuses impossible geometry and output
    /// aliases before library calls.
    #[test]
    fn hip_blas_refuses_impossible_geometry_and_output_aliases_before_library_calls() {
        assert_eq!(check_project(2, 4, 6, 0, 1, 1), Err(Error::Invalid));
        assert_eq!(
            check_project(2, 4, 6, 1, 1, i32::MAX as usize + 1),
            Err(Error::Invalid)
        );
        assert_eq!(check_project(0, 4, 6, 1, 1, 1), Err(Error::Invalid));
        assert_eq!(check_project(2, 4, 3, 1, 1, 1), Err(Error::Invalid));
        assert_eq!(check_project(100, 200, 102, 2, 2, 2), Err(Error::Invalid));
        assert_eq!(check_project(100, 200, 202, 2, 2, 2), Err(Error::Invalid));
        assert_eq!(
            check_project(u64::MAX - 1, 100, 200, 1, 1, 2),
            Err(Error::Invalid)
        );
        assert_eq!(
            check_use_workspace(0, WORKSPACE_BYTES),
            Err(Error::Invalid)
        );
        assert_eq!(check_use_workspace(256, 0), Err(Error::Invalid));
        let h = Heads {
            keys: 4,
            queries: 2,
            heads: 2,
            head_dim: 8,
        };
        assert_eq!(check_scores(2, 1000, 1002, h), Err(Error::Invalid)); // FP32 out not on 4 bytes
        assert_eq!(
            check_scores(
                2,
                1000,
                4000,
                Heads {
                    keys: 0,
                    queries: 2,
                    heads: 2,
                    head_dim: 8
                }
            ),
            Err(Error::Invalid)
        );
        assert_eq!(check_scores(4000, 1000, 4000, h), Err(Error::Invalid)); // out over q
        assert_eq!(check_context(1000, 2002, 8000, h), Err(Error::Invalid)); // FP32 V on 2 bytes
        assert_eq!(
            check_context(8000, 4000, 8000 + 60, h),
            Err(Error::Invalid)
        ); // out over p
        assert_eq!(check_context(80000, 8000, 0, h), Err(Error::Invalid)); // a null output
        // products of the head fields that overflow, and zero dimensions, refuse before any extent
        let wide = Heads {
            keys: 4,
            queries: 2,
            heads: 1 << 63,
            head_dim: 2,
        };
        assert_eq!(check_scores(2, 1000, 4000, wide), Err(Error::Invalid));
        assert_eq!(
            check_context(4000, 8000, 16000, wide),
            Err(Error::Invalid)
        );
        let tall = Heads {
            keys: 1 << 62,
            queries: 8,
            heads: 1,
            head_dim: 8,
        };
        assert_eq!(
            check_context(4000, 8000, 16000, tall),
            Err(Error::Invalid)
        );
        assert_eq!(
            check_scores(
                2,
                1000,
                4000,
                Heads {
                    keys: 4,
                    queries: 2,
                    heads: 2,
                    head_dim: 0
                }
            ),
            Err(Error::Invalid)
        );
    }

    struct Fake {
        missing: Option<&'static str>,
    }

    impl SymbolLookup for Fake {
        fn has_symbol(&self, name: &str) -> bool {
            self.missing != Some(name)
        }
    }

    /// Mirrors blas.zig:274: the workspace calls resolve together, and the
    /// first one missing is named.
    #[test]
    fn hip_blas_the_workspace_calls_resolve_together_and_the_first_one_missing_is_named() {
        let mut w = WorkspaceApi::default();
        assert_eq!(
            resolve_workspace(&Fake { missing: None }, &mut w),
            None
        );
        assert!(w.set_workspace && w.get_device_memory_size && w.is_managing_device_memory);
        for name in WORKSPACE_SYMBOLS {
            assert_eq!(
                resolve_workspace(
                    &Fake {
                        missing: Some(name)
                    },
                    &mut w
                ),
                Some(name)
            );
            // `open` resolves the product calls only, so a loader that sets
            // no workspace never needs these
            assert!(!API_SYMBOLS.contains(&name));
        }
    }

    /// Port-added: status checks and `Shape::of` keep upstream's names.
    #[test]
    fn port_added_status_and_shape_checks() {
        assert_eq!(check(0), Ok(()));
        assert_eq!(check(3), Err(Error::RocblasFailed));
        assert_eq!(Shape::of(2, 3, 4), Ok(Shape { m: 2, n: 3, k: 4 }));
        assert_eq!(Shape::of(0, 3, 4), Err(Error::Invalid));
    }
}
