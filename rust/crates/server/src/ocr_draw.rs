//! Region outlines on a page's RGB pixels for the visualisation images
//! (PaddleX `ocrImage`).
//!
//! Port of `zig/src/server/ocr/draw.zig` (81 lines; upstream at
//! `server/ocr/draw.zig`, flat here).

/// The one outline colour the visualisations use.
pub const RED: [u8; 3] = [255, 0, 0];

/// Draws the closed polygon `poly` on `w` x `h` RGB rows, lines `width_px`
/// thick, every pixel clipped.
///
/// Upstream: `draw.zig:8  pub fn outline`.
pub fn outline(rgb: &mut [u8], w: u32, h: u32, poly: [[i32; 2]; 4], color: [u8; 3], width_px: u32) {
    assert!(rgb.len() >= w as usize * h as usize * 3);
    if w == 0 || h == 0 || width_px == 0 {
        return;
    }
    for i in 0..4 {
        segment(rgb, w, h, poly[i], poly[(i + 1) % 4], color, width_px);
    }
}

/// One Bresenham line, first clipped to the image grown by the line width so a
/// far-off corner costs no steps.
fn segment(rgb: &mut [u8], w: u32, h: u32, from: [i32; 2], to: [i32; 2], color: [u8; 3], n: u32) {
    let pad = f64::from(n);
    let mut p0 = [f64::from(from[0]), f64::from(from[1])];
    let mut p1 = [f64::from(to[0]), f64::from(to[1])];
    if !clip(
        &mut p0,
        &mut p1,
        [-pad, -pad, f64::from(w) + pad, f64::from(h) + pad],
    ) {
        return;
    }
    let mut x = p0[0].round() as i64;
    let mut y = p0[1].round() as i64;
    let x1 = p1[0].round() as i64;
    let y1 = p1[1].round() as i64;
    let dx = (x1 - x).abs();
    let dy = -(y1 - y).abs();
    let sx = if x < x1 { 1 } else { -1 };
    let sy = if y < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        dot(rgb, w, h, x, y, color, n);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// An `n` x `n` square centred on (x, y) (2 px: x-1..x), so an edge on the
/// image border stays visible.
fn dot(rgb: &mut [u8], w: u32, h: u32, x: i64, y: i64, color: [u8; 3], n: u32) {
    let back = i64::from(n / 2);
    for j in 0..n {
        for i in 0..n {
            let px = x - back + i64::from(i);
            let py = y - back + i64::from(j);
            if px < 0 || py < 0 || px >= i64::from(w) || py >= i64::from(h) {
                continue;
            }
            let at = (py as usize * w as usize + px as usize) * 3;
            rgb[at..at + 3].copy_from_slice(&color);
        }
    }
}

/// Liang-Barsky: trims the segment to the box `[xmin, ymin, xmax, ymax]`; false
/// when nothing is left.
fn clip(p0: &mut [f64; 2], p1: &mut [f64; 2], b: [f64; 4]) -> bool {
    let d = [p1[0] - p0[0], p1[1] - p0[1]];
    let ps = [-d[0], d[0], -d[1], d[1]];
    let qs = [p0[0] - b[0], b[2] - p0[0], p0[1] - b[1], b[3] - p0[1]];
    let mut t0: f64 = 0.0;
    let mut t1: f64 = 1.0;
    for (&p, &q) in ps.iter().zip(qs.iter()) {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
            continue;
        }
        let r = q / p;
        if p < 0.0 {
            if r > t1 {
                return false;
            }
            t0 = t0.max(r);
        } else {
            if r < t0 {
                return false;
            }
            t1 = t1.min(r);
        }
    }
    let start = *p0;
    *p0 = [start[0] + t0 * d[0], start[1] + t0 * d[1]];
    *p1 = [start[0] + t1 * d[0], start[1] + t1 * d[1]];
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(rgb: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
        let at = (y as usize * w as usize + x as usize) * 3;
        rgb[at..at + 3].try_into().expect("three bytes")
    }

    /// Upstream has no walk for the rasterizer; this one pins the outline's
    /// edges, its interior, and the clipped-away polygon.
    #[test]
    fn the_outline_draws_the_edges_only() {
        let (w, h) = (16u32, 16u32);
        let mut rgb = vec![0u8; w as usize * h as usize * 3];
        outline(&mut rgb, w, h, [[2, 2], [12, 2], [12, 12], [2, 12]], RED, 1);
        assert_eq!(pixel(&rgb, w, 2, 2), RED);
        assert_eq!(pixel(&rgb, w, 7, 2), RED);
        assert_eq!(pixel(&rgb, w, 12, 7), RED);
        assert_eq!(pixel(&rgb, w, 7, 12), RED);
        assert_eq!(pixel(&rgb, w, 2, 7), RED);
        assert_eq!(pixel(&rgb, w, 7, 7), [0, 0, 0]);
        assert_eq!(pixel(&rgb, w, 0, 0), [0, 0, 0]);
        // a polygon wholly outside the page draws nothing, and a zero width does nothing
        let mut rgb = vec![0u8; w as usize * h as usize * 3];
        outline(
            &mut rgb,
            w,
            h,
            [[-100, -100], [-50, -100], [-50, -50], [-100, -50]],
            RED,
            1,
        );
        assert!(rgb.iter().all(|&b| b == 0));
        outline(&mut rgb, w, h, [[2, 2], [12, 2], [12, 12], [2, 12]], RED, 0);
        assert!(rgb.iter().all(|&b| b == 0));
    }

    /// Upstream has no walk for the thickness; this one pins the 2-px square
    /// (x-1..x, y-1..y).
    #[test]
    fn a_thick_line_covers_its_square() {
        let (w, h) = (8u32, 8u32);
        let mut rgb = vec![0u8; w as usize * h as usize * 3];
        // a horizontal segment at y = 5, from x = 1 to x = 6
        outline(&mut rgb, w, h, [[1, 5], [6, 5], [6, 5], [1, 5]], RED, 2);
        for x in 1..=6 {
            assert_eq!(pixel(&rgb, w, x, 4), RED, "top of the square at {x}");
            assert_eq!(pixel(&rgb, w, x, 5), RED, "bottom of the square at {x}");
        }
        // the 2-px square reaches one back from each centre: x 0..6, y 4..5
        assert_eq!(pixel(&rgb, w, 0, 4), RED);
        assert_eq!(pixel(&rgb, w, 0, 5), RED);
        assert_eq!(pixel(&rgb, w, 7, 4), [0, 0, 0]);
        assert_eq!(pixel(&rgb, w, 3, 3), [0, 0, 0]);
        assert_eq!(pixel(&rgb, w, 3, 6), [0, 0, 0]);
    }

    /// Upstream has no walk for the clipper; this one pins its trims.
    #[test]
    fn the_clipper_trims_to_the_box() {
        let mut p0 = [-5.0, 5.0];
        let mut p1 = [20.0, 5.0];
        assert!(clip(&mut p0, &mut p1, [0.0, 0.0, 10.0, 10.0]));
        assert_eq!(p0, [0.0, 5.0]);
        assert_eq!(p1, [10.0, 5.0]);
        let mut p0 = [-5.0, 20.0];
        let mut p1 = [20.0, 25.0];
        assert!(!clip(&mut p0, &mut p1, [0.0, 0.0, 10.0, 10.0]));
        let mut p0 = [2.0, 2.0];
        let mut p1 = [8.0, 8.0];
        assert!(clip(&mut p0, &mut p1, [0.0, 0.0, 10.0, 10.0]));
        assert_eq!((p0, p1), ([2.0, 2.0], [8.0, 8.0]));
    }
}
