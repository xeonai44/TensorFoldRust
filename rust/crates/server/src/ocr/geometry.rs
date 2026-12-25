//! Quad validation and the integer forms encoders send.
//!
//! Port of `zig/src/server/ocr/geometry.zig` (112 lines).

use tensorfold_engine::ocr::Quad;

/// Why a quad failed validation.
///
/// Upstream: `geometry.zig:4  error{Unreadable}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unreadable;

impl std::fmt::Display for Unreadable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Unreadable")
    }
}
impl std::error::Error for Unreadable {}

/// `q` clamped into the frame, corners kept; a degenerate quad becomes its
/// min/max box, sides widened to 1 px.
///
/// Upstream: `geometry.zig:7  pub fn validate`.
///
/// # Errors
/// [`Unreadable`] for a non-finite coordinate.
pub fn validate(q: Quad, w: u32, h: u32) -> Result<Quad, Unreadable> {
    let fw = w as f32;
    let fh = h as f32;
    let mut out: Quad = [[0.0; 2]; 4];
    for (p, o) in q.iter().zip(out.iter_mut()) {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(Unreadable);
        }
        o[0] = p[0].clamp(0.0, fw);
        o[1] = p[1].clamp(0.0, fh);
    }
    if is_simple_convex(out) {
        return Ok(out);
    }
    let b = min_max(out);
    let x = widen(b[0], b[2], fw);
    let y = widen(b[1], b[3], fh);
    Ok(make_box(x[0], y[0], x[1], y[1]))
}

/// The quad's `[xmin, ymin, xmax, ymax]`.
///
/// Upstream: `geometry.zig:26  pub fn minMax`.
pub fn min_max(q: Quad) -> [f32; 4] {
    let mut b = [q[0][0], q[0][1], q[0][0], q[0][1]];
    for p in &q[1..] {
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1]);
    }
    b
}

/// Whether the corners, in order, form a simple convex polygon: every turn
/// the same strict sign, shoelace area >= 1 px^2.
///
/// Upstream: `geometry.zig:41  pub fn isSimpleConvex`.
pub fn is_simple_convex(q: Quad) -> bool {
    let mut twice_area: f64 = 0.0;
    let mut sign: f64 = 0.0;
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        let c = q[(i + 2) % 4];
        twice_area += f64::from(a[0]) * f64::from(b[1]) - f64::from(b[0]) * f64::from(a[1]);
        let cross = (f64::from(b[0]) - f64::from(a[0])) * (f64::from(c[1]) - f64::from(b[1]))
            - (f64::from(b[1]) - f64::from(a[1])) * (f64::from(c[0]) - f64::from(b[0]));
        if cross == 0.0 {
            return false;
        }
        if sign == 0.0 {
            sign = cross;
        } else if (cross > 0.0) != (sign > 0.0) {
            return false;
        }
    }
    twice_area.abs() >= 2.0
}

/// Mistral's integer box `[x0, y0, x1, y1]`: the minimum floored, the
/// maximum ceiled, clamped to the i32 range.
///
/// Upstream: `geometry.zig:58  pub fn mistralBox`.
pub fn mistral_box(q: Quad) -> [i32; 4] {
    let b = min_max(q);
    [
        to_int(b[0].floor()),
        to_int(b[1].floor()),
        to_int(b[2].ceil()),
        to_int(b[3].ceil()),
    ]
}

/// PaddleX's polygon: corners rounded; a degenerate result becomes its
/// integer box, a zero side widened by 1 px.
///
/// Upstream: `geometry.zig:64  pub fn paddlePoly`.
pub fn paddle_poly(q: Quad, w: u32, h: u32) -> [[i32; 2]; 4] {
    let mut p: [[i32; 2]; 4] = [[0, 0]; 4];
    for (c, o) in q.iter().zip(p.iter_mut()) {
        o[0] = to_int(round_even(c[0]));
        o[1] = to_int(round_even(c[1]));
    }
    if is_simple_convex(to_quad(p)) {
        return p;
    }
    let mut b = [p[0][0], p[0][1], p[0][0], p[0][1]];
    for c in &p[1..] {
        b[0] = b[0].min(c[0]);
        b[1] = b[1].min(c[1]);
        b[2] = b[2].max(c[0]);
        b[3] = b[3].max(c[1]);
    }
    let x = widen_int(b[0], b[2], limit_int(w));
    let y = widen_int(b[1], b[3], limit_int(h));
    [[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]]
}

/// The integer polygon as a float quad (exact for page coordinates).
///
/// Upstream: `geometry.zig:83  pub fn toQuad`.
pub fn to_quad(p: [[i32; 2]; 4]) -> Quad {
    let mut q: Quad = [[0.0; 2]; 4];
    for (c, o) in p.iter().zip(q.iter_mut()) {
        o[0] = c[0] as f32;
        o[1] = c[1] as f32;
    }
    q
}

fn make_box(x0: f32, y0: f32, x1: f32, y1: f32) -> Quad {
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

/// `[lo, hi]` grown to at least 1 px inside `[0, limit]` (as far as the
/// limit allows).
///
/// Upstream: `geometry.zig:92  fn widen`.
fn widen(lo: f32, hi: f32, limit: f32) -> [f32; 2] {
    if hi - lo >= 1.0 {
        return [lo, hi];
    }
    if lo + 1.0 <= limit {
        return [lo, lo + 1.0];
    }
    [(limit - 1.0).max(0.0), limit]
}

/// Upstream: `geometry.zig:99  fn widenInt`.
fn widen_int(lo: i32, hi: i32, limit: i32) -> [i32; 2] {
    if hi > lo {
        return [lo, hi];
    }
    if lo.saturating_add(1) <= limit {
        return [lo, lo + 1];
    }
    [(limit - 1).max(0), limit]
}

/// Upstream: `geometry.zig:107  fn limitInt`.
fn limit_int(n: u32) -> i32 {
    n.min(i32::MAX as u32) as i32
}

/// Python's `round(x)`: to nearest, a tie to the even neighbour.
///
/// Upstream: `geometry.zig:111  pub fn roundEven`.
pub fn round_even(x: f32) -> f32 {
    let f = x.floor();
    let d = x - f;
    if d < 0.5 {
        return f;
    }
    if d > 0.5 {
        return f + 1.0;
    }
    if f.rem_euclid(2.0) == 0.0 { f } else { f + 1.0 }
}

/// `std.math.lossyCast(i32, x)`.
///
/// Upstream: `geometry.zig:119  fn toInt`.
fn to_int(x: f32) -> i32 {
    if x.is_nan() {
        return 0;
    }
    let lo = i32::MIN as f32;
    let hi = i32::MAX as f32;
    if x <= lo {
        return i32::MIN;
    }
    if x >= hi {
        return i32::MAX;
    }
    x as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Quad {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn expect_quad(want: Quad, got: Quad) {
        for (w, q) in want.iter().zip(got.iter()) {
            assert_eq!(w[0], q[0]);
            assert_eq!(w[1], q[1]);
        }
    }

    #[test]
    fn a_non_finite_coordinate_fails_the_page() {
        // upstream geometry_test.zig:17
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        assert_eq!(
            validate([[nan, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], 100, 100),
            Err(Unreadable)
        );
        assert_eq!(
            validate([[0.0, 0.0], [10.0, 0.0], [10.0, inf], [0.0, 10.0]], 100, 100),
            Err(Unreadable)
        );
        assert_eq!(
            validate([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [-inf, 10.0]], 100, 100),
            Err(Unreadable)
        );
    }

    #[test]
    fn points_clamp_into_the_frame_and_a_valid_quad_keeps_its_corner_order() {
        // upstream geometry_test.zig:27
        expect_quad(
            rect(0.0, 5.0, 100.0, 50.0),
            validate(rect(-20.0, 5.0, 140.0, 50.0), 100, 80).unwrap(),
        );
        expect_quad(
            rect(10.0, 70.0, 60.0, 80.0),
            validate(rect(10.0, 70.0, 60.0, 95.0), 100, 80).unwrap(),
        );
        let rotated: Quad = [[30.0, 0.0], [30.0, 60.0], [0.0, 60.0], [0.0, 0.0]];
        expect_quad(rotated, validate(rotated, 100, 100).unwrap());
        let upside: Quad = [[90.0, 40.0], [10.0, 40.0], [10.0, 20.0], [90.0, 20.0]];
        expect_quad(upside, validate(upside, 100, 100).unwrap());
        let slanted: Quad = [[5.0, 10.0], [50.0, 2.0], [52.0, 14.0], [7.0, 22.0]];
        expect_quad(slanted, validate(slanted, 100, 100).unwrap());
    }

    #[test]
    fn a_degenerate_quad_becomes_its_box_a_zero_side_widened_to_1_px_inside_the_frame() {
        // upstream geometry_test.zig:42
        expect_quad(
            rect(5.0, 5.0, 20.0, 6.0),
            validate([[5.0, 5.0], [20.0, 5.0], [20.0, 5.0], [5.0, 5.0]], 100, 100).unwrap(),
        );
        expect_quad(
            rect(0.0, 0.0, 10.0, 10.0),
            validate([[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]], 100, 100).unwrap(),
        );
        expect_quad(
            rect(10.0, 79.0, 30.0, 80.0),
            validate(rect(10.0, 85.0, 30.0, 90.0), 100, 80).unwrap(),
        );
        expect_quad(
            rect(99.0, 40.0, 100.0, 41.0),
            validate(rect(120.0, 40.0, 130.0, 40.0), 100, 100).unwrap(),
        );
        expect_quad(
            rect(0.0, 3.0, 1.5, 4.0),
            validate(rect(0.0, 3.0, 1.5, 3.5), 100, 100).unwrap(),
        );
    }

    #[test]
    fn validated_quads_are_simple_and_convex_and_validation_is_idempotent() {
        // upstream geometry_test.zig:58 (deterministic xorshift for the 2000 cases)
        let mut state: u64 = 0x0c7;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 33) as f32 / (1u64 << 31) as f32
        };
        for _ in 0..2000 {
            let mut q: Quad = [[0.0; 2]; 4];
            for p in &mut q {
                *p = [next() * 140.0 - 20.0, next() * 90.0 - 5.0];
            }
            if next() < 0.5 {
                q[2] = q[1];
            }
            let v = validate(q, 100, 64).unwrap();
            assert!(is_simple_convex(v));
            for p in v {
                assert!(p[0] >= 0.0 && p[0] <= 100.0 && p[1] >= 0.0 && p[1] <= 64.0);
            }
            expect_quad(v, validate(v, 100, 64).unwrap());
        }
    }

    #[test]
    fn simple_convex_needs_one_turn_sign_and_1_px_of_area() {
        // upstream geometry_test.zig:75
        assert!(is_simple_convex(rect(0.0, 0.0, 1.0, 1.0)));
        assert!(is_simple_convex([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]));
        assert!(!is_simple_convex(rect(0.0, 0.0, 0.9, 1.0)));
        assert!(!is_simple_convex([[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]]));
        assert!(!is_simple_convex([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [0.0, 10.0]]));
        assert!(!is_simple_convex([[0.0, 0.0], [10.0, 0.0], [2.0, 2.0], [0.0, 10.0]]));
        assert_eq!(
            min_max([[0.0, 1.0], [10.0, 11.0], [10.4, 10.6], [0.4, 1.0]]),
            [0.0, 1.0, 10.4, 11.0]
        );
    }

    #[test]
    fn mistral_floors_the_minimum_and_ceils_the_maximum() {
        // upstream geometry_test.zig:87
        assert_eq!(
            mistral_box([[1.2, 2.7], [10.1, 2.7], [10.1, 20.0001], [1.2, 20.0001]]),
            [1, 2, 11, 21]
        );
        assert_eq!(mistral_box(rect(3.0, 4.0, 7.0, 8.0)), [3, 4, 7, 8]);
        assert_eq!(
            mistral_box([[2.5, 1.5], [8.5, 3.0], [8.0, 8.5], [3.0, 7.0]]),
            [2, 1, 9, 9]
        );
    }

    #[test]
    fn paddlex_rounds_corners_and_keeps_a_polygon_that_stays_convex() {
        // upstream geometry_test.zig:95
        let q: Quad = [[1.4, 1.6], [50.6, 2.2], [50.2, 20.7], [0.6, 19.4]];
        assert_eq!(
            paddle_poly(q, 100, 100),
            [[1, 2], [51, 2], [50, 21], [1, 19]]
        );
        let turned: Quad = [[30.0, 0.0], [30.0, 60.0], [0.0, 60.0], [0.0, 0.0]];
        assert_eq!(
            paddle_poly(turned, 100, 100),
            [[30, 0], [30, 60], [0, 60], [0, 0]]
        );
    }

    #[test]
    fn paddlex_falls_back_to_the_integer_box_when_rounding_collapses_the_polygon() {
        // upstream geometry_test.zig:104
        let thin: Quad = [[0.0, 1.0], [10.0, 11.0], [10.4, 10.6], [0.4, 0.6]];
        assert!(is_simple_convex(thin));
        assert_eq!(
            paddle_poly(thin, 100, 100),
            [[0, 1], [10, 1], [10, 11], [0, 11]]
        );
        let narrow: Quad = [[4.6, 0.0], [5.4, 0.0], [5.4, 10.0], [4.6, 10.0]];
        assert_eq!(
            paddle_poly(narrow, 100, 100),
            [[5, 0], [6, 0], [6, 10], [5, 10]]
        );
        assert_eq!(
            paddle_poly(narrow, 5, 100),
            [[4, 0], [5, 0], [5, 10], [4, 10]]
        );
        for v in [thin, narrow] {
            assert!(is_simple_convex(to_quad(paddle_poly(v, 100, 100))));
        }
    }
}
