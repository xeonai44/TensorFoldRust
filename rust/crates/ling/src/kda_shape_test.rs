//! `kda::Shape::of` over the tiny release config, mirrored from
//! `zig/src/families/ling/kda.zig:283`.

use crate::config::{self, Kind, Why};
use crate::kda::{self, Shape};

/// Mirrors `kda.zig:283  test "tiny KDA geometry is the k3_kda kernel's:
/// 16 heads, D=128, 4 taps, lower_bound -5"`.
#[test]
fn tiny_kda_geometry_is_the_k3_kda_kernels() {
    let mut why = Why::default();
    let c = config::parse(
        include_str!("../fixtures/tiny_config.json").as_bytes(),
        &mut why,
    )
    .unwrap();
    let s = Shape::of(&c);
    assert_eq!(s.heads, 16);
    assert_eq!(kda::DIM, 128);
    assert_eq!(kda::TAPS, 4);
    assert_eq!(c.count_kind(Kind::Kda), 18);
    assert!(c.lower_bound == -5.0);
}
