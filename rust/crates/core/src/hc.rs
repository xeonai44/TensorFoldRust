//! Hyper-connection block boundaries in two launches
//! (kernels/metal/core/hc_boundary.metal): the expand with partial sums,
//! then the split (in place: three).
//!
//! Port of `zig/src/core/hc.zig` (62 lines). The launches bind the same
//! structural refs as `moe_route` and `affine_mm`.

use tensorfold_metal::{Encoder, Pipeline};

use crate::moe_route::Ref;

/// Upstream: `hc.zig:7  Shape` — the boundary's shape: stream width (4
/// streams, a multiple of 1024), Sinkhorn iterations, the split's eps in
/// 1e-9.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub width: u32,
    pub sinkhorn: u32,
    pub eps_e9: u32,
}

/// The partial sums a row: 24 mixes and the squares, for each 1024-column
/// slice of the 4 streams.
///
/// Upstream: `hc.zig:10  partBytes`.
pub fn part_bytes(s: Shape) -> usize {
    (4 * s.width as usize / 1024) * 25 * 4
}

/// Why a boundary source was refused.
#[derive(Debug, PartialEq)]
pub enum Error {
    UnsupportedHcShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedHcShape => write!(f, "unsupported hc shape"),
        }
    }
}

impl std::error::Error for Error {}

/// The kernel source (upstream `kernel_sources.core_hc_boundary`, embedded
/// byte-identical).
const CORE_HC_BOUNDARY: &str = include_str!("../../../kernels/metal/core/hc_boundary.metal");

/// Upstream: `hc.zig:14  source`.
pub fn source(s: Shape) -> Result<String, Error> {
    if s.width % 1024 != 0 {
        return Err(Error::UnsupportedHcShape);
    }
    Ok(format!(
        "#define TF_D {}\n#define TF_ITERS {}\n#define TF_HC_EPS_INT {}\n{}",
        s.width, s.sinkhorn, s.eps_e9, CORE_HC_BOUNDARY
    ))
}

/// Upstream: `hc.zig:19  names` — the four entry points.
pub const NAMES: [&str; 4] = [
    "tf_hc_expand_mix",
    "tf_hc_first_mix",
    "tf_hc_split",
    "tf_hc_expand_inplace",
];

/// Upstream: `hc.zig:21  fn bind`.
fn bind(e: &Encoder, i: usize, r: Ref<'_>) {
    e.set_buffer(r.buf, r.off, i);
}

/// Streams written over themselves: one buffer for both (prompt chunks).
///
/// Upstream: `hc.zig:26  inPlace` — the same buffer id at the same offset.
pub fn in_place(x_old: Ref<'_>, x_new: Ref<'_>) -> bool {
    std::ptr::eq(x_old.buf, x_new.buf) && x_old.off == x_new.off
}

/// The boundary's buffers, the record upstream's anytype `b` carries
/// (`fn` is Rust's keyword; the packed-norm field is `fn_packed`).
pub struct Boundary<'a> {
    pub x_old: Ref<'a>,
    pub x_new: Ref<'a>,
    pub branch: Ref<'a>,
    pub post: Ref<'a>,
    pub comb: Ref<'a>,
    pub fn_packed: Ref<'a>,
    pub part: Ref<'a>,
    pub scale: Ref<'a>,
    pub base: Ref<'a>,
    pub norm: Ref<'a>,
    pub normed: Ref<'a>,
}

/// `x_old` expanded into `x_new` (one buffer: in place, then read as a first
/// boundary, the same sums), its mix sums into `part`, the split.
///
/// Upstream: `hc.zig:31  boundary`.
pub fn boundary(
    e: &Encoder,
    pipes: &[Pipeline; 4],
    s: Shape,
    expand: bool,
    rows: u32,
    eps: f32,
    b: &Boundary<'_>,
) {
    let one = expand && in_place(b.x_old, b.x_new);
    if one {
        expand_in_place(e, pipes, s, rows, b.x_old, b.branch, b.post, b.comb);
    }
    e.set_pipeline(&pipes[if expand && !one { 0 } else { 1 }]);
    for (i, r) in [b.x_old, b.branch, b.post, b.comb, b.fn_packed, b.x_new, b.part]
        .into_iter()
        .enumerate()
    {
        bind(e, i, r);
    }
    e.dispatch_groups((4 * s.width as u64 / 1024, rows as u64, 1), (256, 1, 1));
    e.set_pipeline(&pipes[2]);
    bind(e, 0, if expand { b.x_new } else { b.x_old });
    bind(e, 1, b.part);
    bind(e, 2, b.scale);
    bind(e, 3, b.base);
    bind(e, 4, b.norm);
    e.set_value(&eps, 5);
    for (i, r) in [b.normed, b.post, b.comb].into_iter().enumerate() {
        bind(e, 6 + i, r);
    }
    e.dispatch_groups((rows as u64, 1, 1), (1024, 1, 1));
}

/// A pending `branch` into the streams `x` in place (width / 4 threads a
/// row, so width <= 4096).
///
/// Upstream: `hc.zig:48  expandInPlace`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn expand_in_place(
    e: &Encoder,
    pipes: &[Pipeline; 4],
    s: Shape,
    rows: u32,
    x: Ref<'_>,
    branch: Ref<'_>,
    post: Ref<'_>,
    comb: Ref<'_>,
) {
    assert!(s.width <= 4096);
    e.set_pipeline(&pipes[3]);
    for (i, r) in [x, branch, post, comb].into_iter().enumerate() {
        bind(e, i, r);
    }
    e.dispatch_groups((rows as u64, 1, 1), (s.width as u64 / 4, 1, 1));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `hc.zig:55  test "the boundary's shape is checked"`.
    #[test]
    fn the_boundarys_shape_is_checked() {
        let src = source(Shape { width: 4096, sinkhorn: 20, eps_e9: 1000 }).unwrap();
        assert!(src.starts_with("#define TF_D 4096\n#define TF_ITERS 20\n#define TF_HC_EPS_INT 1000\n"));
        assert_eq!(
            Err(Error::UnsupportedHcShape),
            source(Shape { width: 4000, sinkhorn: 20, eps_e9: 1000 })
        );
        assert_eq!(1600, part_bytes(Shape { width: 4096, sinkhorn: 20, eps_e9: 1000 }));
    }
}
