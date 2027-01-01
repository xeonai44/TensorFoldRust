//! `route::Shape::of` over the two release configs, mirrored from
//! `zig/src/families/ling/route.zig:449`.

use crate::config::{self, Why};
use crate::route::Shape;

/// Mirrors `route.zig:449  test "Shape.of: tiny's and flash's configs give the
/// served shapes, and both pass check"`.
#[test]
fn shape_of_tinys_and_flashs_configs_give_the_served_shapes_and_both_pass_check() {
    let mut why = Why::default();
    let tiny = config::parse(
        include_str!("../fixtures/tiny_config.json").as_bytes(),
        &mut why,
    )
    .unwrap();
    let tiny_shape = Shape::of(&tiny);
    assert_eq!(
        Shape {
            experts: 128,
            topk: 8,
            n_group: 8,
            topk_group: 4,
            scale: 2.5,
        },
        tiny_shape
    );
    tiny_shape.check().unwrap();
    let flash =
        config::parse(include_str!("../fixtures/config.json").as_bytes(), &mut why).unwrap();
    let flash_shape = Shape::of(&flash);
    assert_eq!(
        Shape {
            experts: 512,
            topk: 8,
            n_group: 8,
            topk_group: 4,
            scale: 2.5,
        },
        flash_shape
    );
    flash_shape.check().unwrap();
}
