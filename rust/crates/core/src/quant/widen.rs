//! Exact widening of MLX affine projections: codes re-packed at more bits,
//! group tables repeated for smaller groups.
//!
//! Port of `zig/src/core/quant/widen.zig` (321 lines). The allocator argument
//! of upstream is the owned [`Host`] here: its tensors carry their own shapes
//! and bytes.

use super::mlx_dequant;
use super::mlx_widths::{Width, BIT_WIDTHS};
use super::types;
use super::types::Tensor;
use tensorfold_safetensors::DType;

/// The widening's refusals (upstream `widen.zig:11 Error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The target has fewer bits than the source: codes would not fit.
    NarrowsBits,
    /// The target group does not divide the source group: one scale could
    /// not cover a target group.
    GroupDoesNotDivide,
    /// The target is not an affine width the kernels run (bits 2, 3, 4, 5,
    /// 6, 8; groups 32, 64, 128).
    UnsupportedQuantization,
    /// The words and tables disagree on shape, or fused members on K or
    /// table type.
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NarrowsBits => "NarrowsBits",
            Error::GroupDoesNotDivide => "GroupDoesNotDivide",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::UnexpectedTensor => "UnexpectedTensor",
        })
    }
}

impl std::error::Error for Error {}

/// One owned tensor: dtype, shape and bytes (the owned counterpart of the
/// borrowed [`Tensor`] views).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl OwnedTensor {
    /// The borrowed tensor view into these bytes.
    pub fn tensor(&self) -> Tensor<'_> {
        Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }

    /// The same tensor view for the borrowed MLX host.
    pub fn borrowed(&self) -> Tensor<'_> {
        self.tensor()
    }

    fn from_tensor(t: &Tensor<'_>) -> OwnedTensor {
        OwnedTensor {
            dtype: t.dtype,
            shape: t.shape.to_vec(),
            data: t.data.to_vec(),
        }
    }
}

/// An MLX affine projection with owned bytes: i32 words, group tables, the
/// bit width and group (upstream `mlx.Host`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Host {
    pub words: OwnedTensor,
    pub scales: OwnedTensor,
    pub biases: OwnedTensor,
    pub bits: u8,
    pub group: u16,
}

impl Host {
    /// Own a borrowed MLX host's tensors.
    pub fn from_borrowed(h: &mlx_dequant::Host<'_>) -> Host {
        Host {
            words: OwnedTensor::from_tensor(&h.words),
            scales: OwnedTensor::from_tensor(&h.scales),
            biases: OwnedTensor::from_tensor(&h.biases),
            bits: h.bits,
            group: h.group,
        }
    }

    /// The borrowed host view the dequant, reference and elements take.
    pub fn view(&self) -> mlx_dequant::Host<'_> {
        mlx_dequant::Host {
            words: self.words.tensor(),
            scales: self.scales.tensor(),
            biases: self.biases.tensor(),
            bits: self.bits,
            group: self.group,
        }
    }
}

/// The width a set of members widens to exactly: the most bits and the
/// smallest group among them (widen.zig:24 common).
pub fn common(widths: &[Width]) -> Width {
    assert!(!widths.is_empty(), "common width of no members");
    let mut w = widths[0];
    for &x in &widths[1..] {
        w = Width {
            bits: w.bits.max(x.bits),
            group: w.group.min(x.group),
        };
    }
    w
}

fn supported(w: Width) -> bool {
    let bits_ok = BIT_WIDTHS.contains(&w.bits);
    bits_ok && matches!(w.group, 32 | 64 | 128)
}

/// Rows of a host with its leading dimensions folded (a stack's experts
/// times N), after checking the three agree (widen.zig:36 foldedRows).
fn folded_rows(h: &Host) -> Result<usize, Error> {
    let r = h.words.shape.len();
    if r < 2 || h.scales.shape.len() != r || h.biases.shape.len() != r {
        return Err(Error::UnexpectedTensor);
    }
    if h.scales.dtype != h.biases.dtype {
        return Err(Error::UnexpectedTensor);
    }
    let mut n: usize = 1;
    for i in 0..r - 1 {
        if h.scales.shape[i] != h.words.shape[i] || h.biases.shape[i] != h.words.shape[i] {
            return Err(Error::UnexpectedTensor);
        }
        n = n.checked_mul(h.words.shape[i]).ok_or(Error::UnexpectedTensor)?;
    }
    if h.scales.shape[r - 1] != h.biases.shape[r - 1] {
        return Err(Error::UnexpectedTensor);
    }
    let lhs = h.words.shape[r - 1]
        .checked_mul(32)
        .ok_or(Error::UnexpectedTensor)?;
    let rhs = h.scales.shape[r - 1]
        .checked_mul(usize::from(h.group))
        .and_then(|v| v.checked_mul(usize::from(h.bits)))
        .ok_or(Error::UnexpectedTensor)?;
    if lhs != rhs {
        return Err(Error::UnexpectedTensor);
    }
    Ok(n)
}

/// The same dequantized values stored at width `to`: never fewer bits, and a
/// group that divides the source's (widen.zig:53 widen).
///
/// # Errors
/// [`Error::UnsupportedQuantization`] for a width the kernels do not run,
/// [`Error::NarrowsBits`] when bits would be lost, [`Error::GroupDoesNotDivide`]
/// when groups do not divide, or [`Error::UnexpectedTensor`] when the three
/// tensors disagree.
pub fn widen(h: &Host, to: Width) -> Result<Host, Error> {
    if !supported(to) {
        return Err(Error::UnsupportedQuantization);
    }
    let n = folded_rows(h)?;
    if to.bits == h.bits && to.group == h.group {
        return Ok(h.clone());
    }
    if to.bits < h.bits {
        return Err(Error::NarrowsBits);
    }
    if h.group % to.group != 0 {
        return Err(Error::GroupDoesNotDivide);
    }
    let reps = usize::from(h.group / to.group);
    Ok(Host {
        words: if to.bits == h.bits {
            h.words.clone()
        } else {
            repack(&h.words, n, h.bits, to.bits)?
        },
        scales: if reps == 1 {
            h.scales.clone()
        } else {
            repeat(&h.scales, n, reps)
        },
        biases: if reps == 1 {
            h.biases.clone()
        } else {
            repeat(&h.biases, n, reps)
        },
        bits: to.bits,
        group: to.group,
    })
}

/// Words of `bits`-wide codes re-packed at `wider` bits, code for code, low
/// code first (`n` folded rows) (widen.zig:70 repack).
fn repack(words: &OwnedTensor, n: usize, bits: u8, wider: u8) -> Result<OwnedTensor, Error> {
    let r = words.shape.len();
    let from_row = words.shape[r - 1];
    let k = from_row
        .checked_mul(32)
        .ok_or(Error::UnexpectedTensor)?
        / usize::from(bits);
    let to_row = k
        .checked_mul(usize::from(wider))
        .ok_or(Error::UnexpectedTensor)?
        / 32;
    let len = n
        .checked_mul(to_row)
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::UnexpectedTensor)?;
    let mut out = vec![0u8; len];
    let mask: u64 = (1u64 << bits) - 1;
    for row in 0..n {
        for c in 0..k {
            let code = code_at(&words.data, row * from_row, c * usize::from(bits)) & mask;
            let bit = c * usize::from(wider);
            let at = row * to_row + (bit >> 5);
            let v = code << (bit & 31);
            or_word(&mut out, at, v as u32);
            if (bit & 31) + usize::from(wider) > 32 {
                or_word(&mut out, at + 1, (v >> 32) as u32);
            }
        }
    }
    let mut t = words.clone();
    t.shape[r - 1] = to_row;
    t.data = out;
    Ok(t)
}

/// The (unmasked) code starting `bit` bits into the row of words beginning at
/// word `base` (widen.zig:93 codeAt).
fn code_at(bytes: &[u8], base: usize, bit: usize) -> u64 {
    let at = base + (bit >> 5);
    let lo = u64::from(u32::from_le_bytes(
        bytes[4 * at..][..4].try_into().expect("4 bytes"),
    ));
    let hi = if (bit & 31) != 0 && 4 * (at + 2) <= bytes.len() {
        u64::from(u32::from_le_bytes(
            bytes[4 * (at + 1)..][..4].try_into().expect("4 bytes"),
        ))
    } else {
        0
    };
    (lo | hi << 32) >> (bit & 31)
}

fn or_word(bytes: &mut [u8], at: usize, v: u32) {
    let w = &mut bytes[4 * at..][..4];
    let cur = u32::from_le_bytes(w.try_into().expect("4 bytes"));
    w.copy_from_slice(&(cur | v).to_le_bytes());
}

/// A group table with every entry repeated `reps` times along its last
/// dimension (`n` folded rows) (widen.zig:107 repeat).
fn repeat(t: &OwnedTensor, n: usize, reps: usize) -> OwnedTensor {
    let size = t.dtype.size();
    let groups = t.shape[t.shape.len() - 1];
    let mut out = vec![0u8; n * groups * reps * size];
    for g in 0..n * groups {
        let src = &t.data[g * size..][..size];
        for j in 0..reps {
            let at = (g * reps + j) * size;
            out[at..][..size].copy_from_slice(src);
        }
    }
    let mut o = t.clone();
    o.shape[t.shape.len() - 1] = groups * reps;
    o.data = out;
    o
}

/// One rank-2 projection of `hosts`' rows in order, all widened to their
/// `common` width; K and tables must agree (widen.zig:127 fuse).
///
/// # Errors
/// The widening's refusals or [`Error::UnexpectedTensor`] when the members'
/// shapes or table dtypes disagree.
pub fn fuse(hosts: &[Host]) -> Result<Host, Error> {
    if hosts.is_empty() {
        return Err(Error::UnexpectedTensor);
    }
    let mut to = Width {
        bits: hosts[0].bits,
        group: hosts[0].group,
    };
    for h in &hosts[1..] {
        to = common(&[
            to,
            Width {
                bits: h.bits,
                group: h.group,
            },
        ]);
    }
    let mut parts: Vec<Host> = Vec::with_capacity(hosts.len());
    let mut n: usize = 0;
    for h in hosts {
        if h.words.shape.len() != 2 || h.scales.dtype != hosts[0].scales.dtype {
            return Err(Error::UnexpectedTensor);
        }
        let k = h.scales.shape[1]
            .checked_mul(usize::from(h.group))
            .ok_or(Error::UnexpectedTensor)?;
        let first_k = hosts[0].scales.shape[1]
            .checked_mul(usize::from(hosts[0].group))
            .ok_or(Error::UnexpectedTensor)?;
        if k != first_k {
            return Err(Error::UnexpectedTensor);
        }
        let p = widen(h, to)?;
        n += p.words.shape[0];
        parts.push(p);
    }
    if hosts.len() == 1 {
        return Ok(parts[0].clone());
    }
    let mut out = parts[0].clone();
    out.words = concat_rows(&parts, |p| &p.words, n);
    out.scales = concat_rows(&parts, |p| &p.scales, n);
    out.biases = concat_rows(&parts, |p| &p.biases, n);
    Ok(out)
}

fn concat_rows(
    parts: &[Host],
    field: impl Fn(&Host) -> &OwnedTensor,
    n: usize,
) -> OwnedTensor {
    let total: usize = parts.iter().map(|p| field(p).data.len()).sum();
    let mut out = vec![0u8; total];
    let mut at = 0;
    for p in parts {
        let b = &field(p).data;
        out[at..][..b.len()].copy_from_slice(b);
        at += b.len();
    }
    let mut t = field(&parts[0]).clone();
    t.shape[0] = n;
    t.data = out;
    t
}

/// The explicit unused-import guard for `types` (upstream refers to
/// `types.Tensor` in its signatures).
#[allow(dead_code)]
fn _types_marker(_: types::Format) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_rng::Rng;

    const GROUPS_ALL: [u16; 3] = [32, 64, 128];

    fn tensor(dtype: DType, shape: &[usize], bytes: &[u8]) -> OwnedTensor {
        OwnedTensor {
            dtype,
            shape: shape.to_vec(),
            data: bytes.to_vec(),
        }
    }

    /// A host of `lead` x `k` codes of width `w` with bf16 tables: row 0 all
    /// zeros, row 1 all max, the rest random (widen.zig:146 sample).
    fn sample(rng: &mut Rng, lead: &[usize], k: usize, w: Width) -> Host {
        let mut n: usize = 1;
        for &d in lead {
            n *= d;
        }
        let row = k * usize::from(w.bits) / 32;
        let mut words = vec![0u8; n * row * 4];
        let max: u64 = (1u64 << w.bits) - 1;
        for r in 0..n {
            for c in 0..k {
                let code: u64 = match r % 4 {
                    0 => 0,
                    1 => max,
                    _ => u64::from(rng.less_than(u32::MAX)) & max,
                };
                let bit = c * usize::from(w.bits);
                let v = code << (bit & 31);
                or_word(&mut words, r * row + (bit >> 5), v as u32);
                if (bit & 31) + usize::from(w.bits) > 32 {
                    or_word(&mut words, r * row + (bit >> 5) + 1, (v >> 32) as u32);
                }
            }
        }
        let g = k / usize::from(w.group);
        let mut scales = vec![0u8; n * g * 2];
        let mut biases = vec![0u8; n * g * 2];
        for i in 0..n * g {
            // normal-ish: two uniforms summed, as the zig fixture's floatNorm
            let sn = (rng.float32() + rng.float32() - 1.0) * 0.02;
            let sb = (rng.float32() + rng.float32() - 1.0) * 0.1;
            let s = bf16_of(sn);
            let b = bf16_of(sb);
            scales[2 * i..][..2].copy_from_slice(&s.to_le_bytes());
            biases[2 * i..][..2].copy_from_slice(&b.to_le_bytes());
        }
        let mut ws = lead.to_vec();
        let mut ts = lead.to_vec();
        ws.push(row);
        ts.push(g);
        Host {
            words: tensor(DType::I32, &ws, &words),
            scales: tensor(DType::BF16, &ts, &scales),
            biases: tensor(DType::BF16, &ts, &biases),
            bits: w.bits,
            group: w.group,
        }
    }

    fn bf16_of(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    fn dequantized(h: &Host) -> Vec<f64> {
        let view = h.view();
        let mut out = vec![0f64; mlx_dequant::elements(&view)];
        mlx_dequant::reference(&view, &mut out).expect("reference");
        out
    }

    fn expect_bits(want: &[f64], got: &[f64]) {
        assert_eq!(want.len(), got.len());
        for (x, y) in want.iter().zip(got) {
            assert_eq!(x.to_bits(), y.to_bits(), "{x} vs {y}");
        }
    }

    /// Upstream: `widen.zig:189  test "every width widens to every wider one
    /// with the same fp64 values, bit for bit"`.
    #[test]
    fn every_width_widens_to_every_wider_one_with_the_same_fp64_values_bit_for_bit() {
        let mut rng = Rng::new(0x51de);
        let mut checked: usize = 0;
        for bits in BIT_WIDTHS {
            for group in GROUPS_ALL {
                let from = Width { bits, group };
                let h = sample(&mut rng, &[6], 256, from);
                let want = dequantized(&h);
                for to_bits in BIT_WIDTHS {
                    for to_group in GROUPS_ALL {
                        if to_bits < bits || group % to_group != 0 {
                            continue;
                        }
                        let to = Width {
                            bits: to_bits,
                            group: to_group,
                        };
                        let w = widen(&h, to).expect("widen");
                        assert_eq!(w.bits, to_bits);
                        assert_eq!(w.group, to_group);
                        assert_eq!(w.words.shape[1], 256 * usize::from(to_bits) / 32);
                        assert_eq!(w.scales.shape[1], 256 / usize::from(to_group));
                        expect_bits(&want, &dequantized(&w));
                        checked += 1;
                    }
                }
            }
        }
        // 18 sources; each reaches the wider-or-equal bits times the groups
        // dividing its own
        assert_eq!(checked, 126);
    }

    /// Upstream: `widen.zig:227  test "a stack of experts widens row for row"`.
    #[test]
    fn a_stack_of_experts_widens_row_for_row() {
        let mut rng = Rng::new(0xe0e1);
        let h = sample(&mut rng, &[3, 4], 384, Width { bits: 3, group: 128 });
        let w = widen(&h, Width { bits: 5, group: 32 }).expect("widen");
        assert_eq!(w.words.shape.len(), 3);
        assert_eq!(w.words.shape, [3, 4, 384 * 5 / 32]);
        assert_eq!(w.biases.shape, [3, 4, 12]);
        expect_bits(&dequantized(&h), &dequantized(&w));
    }

    /// Upstream: `widen.zig:244  test "the same width is returned as it is"`.
    #[test]
    fn the_same_width_is_returned_as_it_is() {
        let mut rng = Rng::new(1);
        let h = sample(&mut rng, &[2], 128, Width { bits: 4, group: 64 });
        let w = widen(&h, Width { bits: 4, group: 64 }).expect("widen");
        assert_eq!(h.words.data, w.words.data);
        assert_eq!(h.scales.data, w.scales.data);
    }

    /// Upstream: `widen.zig:254  test "narrowing bits, growing groups and
    /// widths the kernels do not run are refused"`.
    #[test]
    fn narrowing_bits_growing_groups_and_widths_the_kernels_do_not_run_are_refused() {
        let mut rng = Rng::new(2);
        let h = sample(&mut rng, &[2], 256, Width { bits: 5, group: 64 });
        assert_eq!(
            widen(&h, Width { bits: 4, group: 64 }),
            Err(Error::NarrowsBits)
        );
        assert_eq!(
            widen(&h, Width { bits: 2, group: 32 }),
            Err(Error::NarrowsBits)
        );
        assert_eq!(
            widen(&h, Width { bits: 5, group: 128 }),
            Err(Error::GroupDoesNotDivide)
        );
        assert_eq!(
            widen(&h, Width { bits: 8, group: 128 }),
            Err(Error::GroupDoesNotDivide)
        );
        assert_eq!(
            widen(&h, Width { bits: 7, group: 64 }),
            Err(Error::UnsupportedQuantization)
        );
        assert_eq!(
            widen(&h, Width { bits: 8, group: 16 }),
            Err(Error::UnsupportedQuantization)
        );
        assert_eq!(
            widen(&h, Width { bits: 8, group: 48 }),
            Err(Error::UnsupportedQuantization)
        );
        let mut bad = h.clone();
        bad.bits = 4;
        assert_eq!(
            widen(&bad, Width { bits: 8, group: 32 }),
            Err(Error::UnexpectedTensor)
        );
    }

    /// Upstream: `widen.zig:273  test "the common width takes the most bits and
    /// the smallest group"`.
    #[test]
    fn the_common_width_takes_the_most_bits_and_the_smallest_group() {
        assert_eq!(
            common(&[
                Width { bits: 4, group: 64 },
                Width { bits: 5, group: 128 },
                Width { bits: 2, group: 32 },
            ]),
            Width { bits: 5, group: 32 }
        );
        assert_eq!(
            common(&[Width { bits: 6, group: 32 }]),
            Width { bits: 6, group: 32 }
        );
    }

    /// Upstream: `widen.zig:278  test "fused members keep each one's values in
    /// order at the common width"`.
    #[test]
    fn fused_members_keep_each_ones_values_in_order_at_the_common_width() {
        let mut rng = Rng::new(0xf05e);
        let k = 512;
        let members = [
            sample(&mut rng, &[4], k, Width { bits: 4, group: 64 }),
            sample(&mut rng, &[3], k, Width { bits: 5, group: 128 }),
            sample(&mut rng, &[5], k, Width { bits: 2, group: 32 }),
        ];
        let f = fuse(&members).expect("fuse");
        assert_eq!(f.bits, 5);
        assert_eq!(f.group, 32);
        assert_eq!(f.words.shape[0], 12);
        let mut want: Vec<f64> = Vec::new();
        for m in &members {
            want.extend(dequantized(m));
        }
        expect_bits(&want, &dequantized(&f));
        let other = sample(&mut rng, &[2], 256, Width { bits: 4, group: 64 });
        assert_eq!(fuse(&[members[0].clone(), other]), Err(Error::UnexpectedTensor));
    }
}
