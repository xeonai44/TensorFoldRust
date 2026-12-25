//! Gating a decode against idol-sdk's: worst rows, count and topology
//! differences, activated fields, PLY columns.
//!
//! Port of `zig/src/families/idol/decode_reference.zig` (171 lines).

use std::cmp::Ordering;

use crate::gaussian as gs;
use crate::reference as refs;

/// The row of `width` with the largest relative L2 error, and that error.
///
/// Upstream: `decode_reference.zig:8  pub const Worst`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Worst {
    pub row: usize,
    pub err: f64,
}

/// Upstream: `decode_reference.zig:10  pub fn worst`.
#[must_use]
pub fn worst(ours: &[f32], theirs: &[f32], width: usize) -> Worst {
    assert!(ours.len() == theirs.len() && ours.len() % width == 0);
    let mut w = Worst { row: 0, err: 0.0 };
    for r in 0..ours.len() / width {
        let mut d: f64 = 0.0;
        let mut b: f64 = 0.0;
        for (&x, &y) in ours[r * width..][..width]
            .iter()
            .zip(&theirs[r * width..][..width])
        {
            let x = f64::from(x);
            let y = f64::from(y);
            d += (x - y) * (x - y);
            b += y * y;
        }
        let e = (d / b.max(1e-30)).sqrt();
        if !matches!(e.partial_cmp(&w.err), Some(Ordering::Less | Ordering::Equal)) {
            w = Worst { row: r, err: e };
        }
    }
    w
}

/// The distance a gate allows twice of: the worst of the SDK's own, the fp16
/// floor's and the SDK's nudged reruns'.
///
/// Upstream: `decode_reference.zig:31  pub fn reference`.
#[must_use]
pub fn reference(distances: &[refs::Match]) -> refs::Match {
    let mut r = distances[0];
    for d in &distances[1..] {
        r = refs::Match {
            max_abs: r.max_abs.max(d.max_abs),
            cosine: r.cosine.min(d.cosine),
            worst_row: r.worst_row.max(d.worst_row),
        };
    }
    r
}

/// Rows of `width` counts that differ, and the first.
///
/// Upstream: `decode_reference.zig:38  pub const Counts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts {
    pub rows: usize,
    pub first: Option<usize>,
}

/// Upstream: `decode_reference.zig:40  pub fn counts`.
#[must_use]
pub fn counts(ours: &[u32], theirs: &[u32], width: usize) -> Counts {
    if ours.len() != theirs.len() {
        return Counts {
            rows: ours.len().max(theirs.len()) / width,
            first: Some(0),
        };
    }
    let mut c = Counts {
        rows: 0,
        first: None,
    };
    for r in 0..ours.len() / width {
        if ours[r * width..][..width] == theirs[r * width..][..width] {
            continue;
        }
        c.rows += 1;
        if c.first.is_none() {
            c.first = Some(r);
        }
    }
    c
}

/// Element-wise: largest absolute difference and where, and how many exceed
/// |d| <= rel |theirs| + abs.
///
/// Upstream: `decode_reference.zig:52  pub const Field`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Field {
    pub max_abs: f64,
    pub at: usize,
    pub bad: usize,
    pub exact: usize,
}

impl Default for Field {
    fn default() -> Self {
        Field {
            max_abs: 0.0,
            at: 0,
            bad: 0,
            exact: 0,
        }
    }
}

/// Upstream: `decode_reference.zig:54  pub fn field`.
#[must_use]
pub fn field(ours: &[f32], theirs: &[f32], rel: f64, abs: f64) -> Field {
    assert!(ours.len() == theirs.len());
    let mut f = Field::default();
    for (i, (&x, &y)) in ours.iter().zip(theirs.iter()).enumerate() {
        let d = (f64::from(x) - f64::from(y)).abs();
        if x.to_bits() == y.to_bits() {
            f.exact += 1;
        }
        if !matches!(d.partial_cmp(&f.max_abs), Some(Ordering::Less | Ordering::Equal)) {
            f.max_abs = d;
            f.at = i;
        }
        let tol = rel * f64::from(y).abs() + abs;
        if !matches!(d.partial_cmp(&tol), Some(Ordering::Less | Ordering::Equal)) {
            f.bad += 1;
        }
    }
    f
}

/// A PLY file against the SDK's: headers, vertex counts, and each property
/// column's largest difference.
///
/// Upstream: `decode_reference.zig:71  pub const Ply`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ply {
    pub header_equal: bool,
    pub rows_equal: bool,
    pub rows: usize,
    pub max_abs: [f64; 17],
    pub worst_row: [usize; 17],
    pub differing: [usize; 17],
}

fn body(bytes: &[u8]) -> Option<&[u8]> {
    let end = b"end_header\n";
    let at = bytes.windows(end.len()).position(|w| w == end)?;
    Some(&bytes[at + end.len()..])
}

/// Upstream: `decode_reference.zig:82  pub fn ply`.
#[must_use]
pub fn ply(ours: &[u8], theirs: &[u8]) -> Ply {
    let mut p = Ply {
        header_equal: false,
        rows_equal: false,
        rows: 0,
        max_abs: [0.0; 17],
        worst_row: [0; 17],
        differing: [0; 17],
    };
    let Some(a) = body(ours) else { return p };
    let Some(b) = body(theirs) else { return p };
    p.header_equal = ours[..ours.len() - a.len()] == theirs[..theirs.len() - b.len()];
    p.rows_equal = a.len() == b.len() && a.len() % gs::ROW_BYTES == 0;
    if !p.rows_equal {
        return p;
    }
    p.rows = a.len() / gs::ROW_BYTES;
    for r in 0..p.rows {
        for c in 0..gs::PROPERTIES.len() {
            let at = r * gs::ROW_BYTES + c * 4;
            let x = f32::from_bits(u32::from_le_bytes(a[at..at + 4].try_into().unwrap()));
            let y = f32::from_bits(u32::from_le_bytes(b[at..at + 4].try_into().unwrap()));
            if x.to_bits() == y.to_bits() {
                continue;
            }
            p.differing[c] += 1;
            let d = (f64::from(x) - f64::from(y)).abs();
            if !matches!(d.partial_cmp(&p.max_abs[c]), Some(Ordering::Less | Ordering::Equal))
            {
                p.max_abs[c] = d;
                p.worst_row[c] = r;
            }
        }
    }
    p
}

/// The PLY gate: same header and rows; every column bit-equal but opacity and
/// scales (device logs), within `tol`.
///
/// Upstream: `decode_reference.zig:111  pub fn plyPass`.
#[must_use]
pub fn ply_pass(p: &Ply, tol: f64) -> bool {
    if !p.header_equal || !p.rows_equal {
        return false;
    }
    for c in 0..gs::PROPERTIES.len() {
        let transcendental = (9..=12).contains(&c);
        if transcendental {
            if !matches!(p.max_abs[c].partial_cmp(&tol), Some(Ordering::Less | Ordering::Equal))
            {
                return false;
            }
        } else if p.differing[c] != 0 {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gaussians(xyz: &[f32], f: &[f32], s: &[f32], q: &[f32], o: &[f32]) -> gs::Gaussians {
        gs::Gaussians {
            xyz: xyz.to_vec(),
            features_dc: f.to_vec(),
            scaling: s.to_vec(),
            rotation: q.to_vec(),
            opacity: o.to_vec(),
        }
    }

    /// Mirrors decode_reference.zig:126: the reference takes the worst distance
    /// of each kind; a planted error past twice it still fails.
    #[test]
    fn the_reference_takes_the_worst_distance_of_each_kind() {
        let lucky = refs::Match {
            max_abs: 1e-5,
            cosine: 1.0 - 1e-9,
            worst_row: 1e-4,
        };
        let nudged = refs::Match {
            max_abs: 2e-5,
            cosine: 1.0 - 4e-9,
            worst_row: 2e-4,
        };
        let floor = refs::Match {
            max_abs: 0.0,
            cosine: 1.0 - 1e-10,
            worst_row: 1e-5,
        };
        let r = reference(&[lucky, floor, nudged]);
        assert_eq!(nudged.worst_row, r.worst_row);
        assert_eq!(nudged.cosine, r.cosine);
        assert_eq!(lucky, reference(&[lucky]));
        assert!(refs::within(
            refs::Match {
                max_abs: 0.0,
                cosine: 1.0 - 7e-9,
                worst_row: 3.9e-4
            },
            r
        ));
        assert!(!refs::within(
            refs::Match {
                max_abs: 0.0,
                cosine: 1.0 - 7e-9,
                worst_row: 4.1e-4
            },
            r
        ));
        assert!(!refs::within(
            refs::Match {
                max_abs: 0.0,
                cosine: 1.0 - 9e-9,
                worst_row: 1e-4
            },
            r
        ));
    }

    /// Mirrors decode_reference.zig:143: a planted count difference is found at
    /// its row.
    #[test]
    fn a_planted_count_difference_is_found_at_its_row() {
        let a = [1u32, 0, 0, 0, 2, 0, 0, 0];
        let mut b = a;
        assert_eq!(
            Counts {
                rows: 0,
                first: None
            },
            counts(&a, &b, 4)
        );
        b[5] = 1;
        b[4] = 1;
        assert_eq!(
            Counts {
                rows: 1,
                first: Some(1)
            },
            counts(&a, &b, 4)
        );
        assert_eq!(2, counts(&a, &b[..4], 4).rows);
    }

    /// Mirrors decode_reference.zig:154: the worst row and a field's planted
    /// error are found where they were planted.
    #[test]
    fn the_worst_row_and_a_fields_planted_error_are_found_where_they_were_planted() {
        let mut x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = x;
        x[4] = 5.5;
        assert_eq!(2, worst(&x, &y, 2).row);
        let f = field(&x, &y, 1e-5, 0.0);
        assert_eq!(4, f.at);
        assert_eq!(1, f.bad);
        assert_eq!(5, f.exact);
        x[1] = f32::NAN;
        assert_eq!(2, field(&x, &y, 1e-5, 0.0).bad);
    }

    /// Mirrors decode_reference.zig:169: a PLY passes against itself; a planted
    /// header, row or quaternion bit fails.
    #[test]
    fn a_ply_passes_against_itself_and_a_planted_header_row_or_quaternion_bit_fails() {
        let g = gaussians(
            &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            &[1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5],
            &[0.2, 0.9],
        );
        let ours = gs::ply(&g);
        assert!(ply_pass(&ply(&ours, &ours), 1e-5));
        let mut theirs = ours.clone();
        // the last row's rot_3, one bit off
        let at = theirs.len() - 4;
        let bits = u32::from_le_bytes(theirs[at..at + 4].try_into().unwrap()) ^ 1;
        theirs[at..at + 4].copy_from_slice(&bits.to_le_bytes());
        let p = ply(&ours, &theirs);
        assert!(!ply_pass(&p, 1e-5));
        assert_eq!(1, p.differing[16]);
        assert_eq!(1, p.worst_row[16]);
        assert!(!ply_pass(
            &ply(&ours, &theirs[..theirs.len() - gs::ROW_BYTES]),
            1e-5
        ));
        theirs[0] = b'P';
        assert!(!ply_pass(&ply(&ours, &theirs), 1e-5));
    }
}
