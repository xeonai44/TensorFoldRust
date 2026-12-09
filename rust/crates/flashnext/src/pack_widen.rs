//! Exact widening of MLX affine projections: codes repacked at more bits,
//! group tables repeated for smaller groups, and rows fused in order.
//!
//! Port of `zig/src/core/quant/widen.zig:23-153` and
//! `zig/src/families/flashnext/pack_widen.zig:9-23`.

use crate::affine::Spec;
use crate::pack::Q;
use tensorfold_safetensors::DType;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Host {
    pub words: Tensor,
    pub scales: Tensor,
    pub biases: Tensor,
    pub bits: u8,
    pub group: usize,
}

#[derive(Debug)]
pub struct OwnedQ {
    pub w: Vec<u8>,
    pub s: Vec<u8>,
    pub b: Vec<u8>,
    pub rows: usize,
    pub k: usize,
    pub kw: usize,
    pub spec: Spec,
}

impl OwnedQ {
    pub fn as_q(&self) -> Q<'_> {
        Q {
            w: &self.w,
            s: &self.s,
            b: &self.b,
            rows: self.rows,
            k: self.k,
            kw: self.kw,
            spec: self.spec,
        }
    }
}

pub enum Regrouped<'a> {
    Borrowed(Q<'a>),
    Owned(OwnedQ),
}

impl Regrouped<'_> {
    /// The regrouped linear, borrowed or owned.
    pub fn q(&self) -> Q<'_> {
        match self {
            Regrouped::Borrowed(q) => *q,
            Regrouped::Owned(o) => o.as_q(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NarrowsBits,
    GroupDoesNotDivide,
    UnsupportedQuantization,
    UnexpectedTensor,
    InexactRegroup,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NarrowsBits => "the target has fewer bits than the source",
            Self::GroupDoesNotDivide => "the target group does not divide the source group",
            Self::UnsupportedQuantization => "unsupported affine width",
            Self::UnexpectedTensor => "words and tables disagree on shape or type",
            Self::InexactRegroup => "the target group would not be exact",
        })
    }
}
impl std::error::Error for Error {}

/// The width a set of members widens to exactly: most bits, smallest group.
pub fn common(widths: &[Spec]) -> Result<Spec, Error> {
    let Some((&first, rest)) = widths.split_first() else {
        return Err(Error::UnexpectedTensor);
    };
    Ok(rest.iter().fold(first, |w, x| Spec {
        bits: w.bits.max(x.bits),
        group: w.group.min(x.group),
    }))
}

fn supported(w: Spec) -> bool {
    matches!(w.bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(w.group, 32 | 64 | 128)
}

fn folded_rows(h: &Host) -> Result<usize, Error> {
    let rank = h.words.shape.len();
    if rank < 2 || h.scales.shape.len() != rank || h.biases.shape.len() != rank {
        return Err(Error::UnexpectedTensor);
    }
    if h.scales.dtype != h.biases.dtype {
        return Err(Error::UnexpectedTensor);
    }
    let mut n = 1usize;
    for i in 0..rank - 1 {
        if h.scales.shape[i] != h.words.shape[i] || h.biases.shape[i] != h.words.shape[i] {
            return Err(Error::UnexpectedTensor);
        }
        n = n
            .checked_mul(h.words.shape[i])
            .ok_or(Error::UnexpectedTensor)?;
    }
    if h.scales.shape[rank - 1] != h.biases.shape[rank - 1] {
        return Err(Error::UnexpectedTensor);
    }
    let word_bits = h.words.shape[rank - 1]
        .checked_mul(32)
        .ok_or(Error::UnexpectedTensor)?;
    let table_bits = h.scales.shape[rank - 1]
        .checked_mul(h.group)
        .and_then(|v| v.checked_mul(usize::from(h.bits)))
        .ok_or(Error::UnexpectedTensor)?;
    if word_bits != table_bits {
        return Err(Error::UnexpectedTensor);
    }
    Ok(n)
}

fn read_word(bytes: &[u8], at: usize) -> u32 {
    let Some(chunk) = at.checked_mul(4).and_then(|i| bytes.get(i..i + 4)) else {
        return 0;
    };
    let mut word = [0u8; 4];
    word.copy_from_slice(chunk);
    u32::from_le_bytes(word)
}

/// The unmasked code starting `bit` bits into the row beginning at `base`.
fn code_at(bytes: &[u8], base: usize, bit: usize) -> u64 {
    let at = base + (bit >> 5);
    let lo = u64::from(read_word(bytes, at));
    let hi = if (bit & 31) != 0 && (at + 2) * 4 <= bytes.len() {
        u64::from(read_word(bytes, at + 1))
    } else {
        0
    };
    (lo | (hi << 32)) >> (bit & 31)
}

fn or_word(bytes: &mut [u8], at: usize, value: u32) -> Result<(), Error> {
    let i = at.checked_mul(4).ok_or(Error::UnexpectedTensor)?;
    let chunk = bytes.get_mut(i..i + 4).ok_or(Error::UnexpectedTensor)?;
    let old = u32::from_le_bytes(chunk.try_into().map_err(|_| Error::UnexpectedTensor)?);
    chunk.copy_from_slice(&(old | value).to_le_bytes());
    Ok(())
}

/// Words of `bits`-wide codes repacked at `wider` bits, low code first.
fn repack(words: Tensor, n: usize, bits: u8, wider: u8) -> Result<Tensor, Error> {
    let rank = words.shape.len();
    let from_row = words.shape[rank - 1];
    let k = from_row * 32 / usize::from(bits);
    let to_row = k * usize::from(wider) / 32;
    let len = n
        .checked_mul(to_row)
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::UnexpectedTensor)?;
    let mut out = vec![0u8; len];
    let mask = (1u64 << bits) - 1;
    for row in 0..n {
        for c in 0..k {
            let code = code_at(&words.bytes, row * from_row, c * usize::from(bits)) & mask;
            let bit = c * usize::from(wider);
            let at = row * to_row + (bit >> 5);
            let value = code << (bit & 31);
            or_word(&mut out, at, value as u32)?;
            if (bit & 31) + usize::from(wider) > 32 {
                or_word(&mut out, at + 1, (value >> 32) as u32)?;
            }
        }
    }
    let mut tensor = words;
    tensor.shape[rank - 1] = to_row;
    tensor.bytes = out;
    Ok(tensor)
}

/// Repeat every group-table entry `reps` times along the last dimension.
fn repeat(tensor: Tensor, n: usize, reps: usize) -> Result<Tensor, Error> {
    let size = tensor.dtype.size();
    let groups = tensor.shape[tensor.shape.len() - 1];
    let len = n
        .checked_mul(groups)
        .and_then(|v| v.checked_mul(reps))
        .and_then(|v| v.checked_mul(size))
        .ok_or(Error::UnexpectedTensor)?;
    let mut out = vec![0u8; len];
    for g in 0..n * groups {
        let src = tensor
            .bytes
            .get(g * size..(g + 1) * size)
            .ok_or(Error::UnexpectedTensor)?;
        for j in 0..reps {
            let at = (g * reps + j) * size;
            out[at..at + size].copy_from_slice(src);
        }
    }
    let mut tensor = tensor;
    let last = tensor.shape.len() - 1;
    tensor.shape[last] = groups * reps;
    tensor.bytes = out;
    Ok(tensor)
}

/// The same dequantized values stored at `to`: never fewer bits, and a
/// group that divides the source's. Same-width input moves through unchanged.
pub fn widen(host: Host, to: Spec) -> Result<Host, Error> {
    if !supported(to) {
        return Err(Error::UnsupportedQuantization);
    }
    let n = folded_rows(&host)?;
    if to.bits == host.bits && to.group == host.group {
        return Ok(host);
    }
    if to.bits < host.bits {
        return Err(Error::NarrowsBits);
    }
    if host.group % to.group != 0 {
        return Err(Error::GroupDoesNotDivide);
    }
    let reps = host.group / to.group;
    Ok(Host {
        words: if to.bits == host.bits {
            host.words
        } else {
            repack(host.words, n, host.bits, to.bits)?
        },
        scales: if reps == 1 {
            host.scales
        } else {
            repeat(host.scales, n, reps)?
        },
        biases: if reps == 1 {
            host.biases
        } else {
            repeat(host.biases, n, reps)?
        },
        bits: to.bits,
        group: to.group,
    })
}

fn from_q(q: Q<'_>) -> Host {
    let groups = q.s.len() / q.rows / 2;
    Host {
        words: Tensor {
            dtype: DType::U32,
            shape: vec![q.rows, q.kw],
            bytes: q.w.to_vec(),
        },
        scales: Tensor {
            dtype: DType::BF16,
            shape: vec![q.rows, groups],
            bytes: q.s.to_vec(),
        },
        biases: Tensor {
            dtype: DType::BF16,
            shape: vec![q.rows, groups],
            bytes: q.b.to_vec(),
        },
        bits: q.spec.bits,
        group: q.spec.group,
    }
}

fn into_q(host: Host) -> Result<OwnedQ, Error> {
    let rank = host.words.shape.len();
    if rank != 2 || host.scales.shape.len() != 2 || host.biases.shape.len() != 2 {
        return Err(Error::UnexpectedTensor);
    }
    let groups = host.scales.shape[1];
    Ok(OwnedQ {
        rows: host.words.shape[0],
        k: groups
            .checked_mul(host.group)
            .ok_or(Error::UnexpectedTensor)?,
        kw: host.words.shape[1],
        spec: Spec {
            bits: host.bits,
            group: host.group,
        },
        w: host.words.bytes,
        s: host.scales.bytes,
        b: host.biases.bytes,
    })
}

/// One projection of all members' rows in order at their exact common width.
pub fn fuse_q(members: &[Q<'_>]) -> Result<OwnedQ, Error> {
    if members.is_empty() {
        return Err(Error::UnexpectedTensor);
    }
    let specs: Vec<Spec> = members.iter().map(|q| q.spec).collect();
    let to = common(&specs)?;
    let mut hosts = Vec::with_capacity(members.len());
    for &q in members {
        if q.k != members[0].k {
            return Err(Error::UnexpectedTensor);
        }
        let host = from_q(q);
        if host.words.shape.len() != 2 || host.scales.dtype != DType::BF16 {
            return Err(Error::UnexpectedTensor);
        }
        if host.scales.shape[1] * host.group != q.k {
            return Err(Error::UnexpectedTensor);
        }
        hosts.push(widen(host, to)?);
    }
    if hosts.len() == 1 {
        return into_q(hosts.remove(0));
    }
    let rows = hosts.iter().try_fold(0usize, |n, h| {
        n.checked_add(h.words.shape[0])
            .ok_or(Error::UnexpectedTensor)
    })?;
    let mut out = hosts.remove(0);
    for field in 0..3 {
        let (dtype, shape, bytes) = {
            let first = match field {
                0 => &mut out.words,
                1 => &mut out.scales,
                _ => &mut out.biases,
            };
            (
                first.dtype,
                first.shape.clone(),
                std::mem::take(&mut first.bytes),
            )
        };
        let total = hosts.iter().try_fold(bytes.len(), |n, h| {
            let tensor = match field {
                0 => &h.words,
                1 => &h.scales,
                _ => &h.biases,
            };
            n.checked_add(tensor.bytes.len())
                .ok_or(Error::UnexpectedTensor)
        })?;
        let mut joined = Vec::with_capacity(total);
        joined.extend_from_slice(&bytes);
        for host in &hosts {
            let tensor = match field {
                0 => &host.words,
                1 => &host.scales,
                _ => &host.biases,
            };
            joined.extend_from_slice(&tensor.bytes);
        }
        let target = match field {
            0 => &mut out.words,
            1 => &mut out.scales,
            _ => &mut out.biases,
        };
        *target = Tensor {
            dtype,
            shape,
            bytes: joined,
        };
        target.shape[0] = rows;
    }
    into_q(out)
}

/// `q` in groups of `group`, which divides its own. Codes stay identical;
/// each scale and bias repeats. Same-group input stays borrowed.
pub fn regroup(q: Q<'_>, group: usize) -> Result<Regrouped<'_>, Error> {
    if group == q.spec.group {
        return Ok(Regrouped::Borrowed(q));
    }
    if group > q.spec.group || q.spec.group % group != 0 {
        return Err(Error::InexactRegroup);
    }
    let host = from_q(q);
    let widened = widen(
        host,
        Spec {
            bits: q.spec.bits,
            group,
        },
    )?;
    Ok(Regrouped::Owned(into_q(widened)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_code(bytes: &mut [u8], row_words: usize, row: usize, c: usize, bits: u8, code: u64) {
        let bit = c * usize::from(bits);
        let value = code << (bit & 31);
        let at = row * row_words + (bit >> 5);
        or_word(bytes, at, value as u32).unwrap();
        if (bit & 31) + usize::from(bits) > 32 {
            or_word(bytes, at + 1, (value >> 32) as u32).unwrap();
        }
    }

    fn sample(lead: &[usize], k: usize, spec: Spec, seed: &mut u64) -> Host {
        fn next(seed: &mut u64) -> u64 {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *seed
        }
        let n: usize = lead.iter().product();
        let row = k * usize::from(spec.bits) / 32;
        let groups = k / spec.group;
        let mut words = vec![0u8; n * row * 4];
        let max = (1u64 << spec.bits) - 1;
        for r in 0..n {
            for c in 0..k {
                let code = match r % 4 {
                    0 => 0,
                    1 => max,
                    _ => next(seed) & max,
                };
                put_code(&mut words, row, r, c, spec.bits, code);
            }
        }
        let mut scales = Vec::with_capacity(n * groups * 2);
        let mut biases = Vec::with_capacity(n * groups * 2);
        for _ in 0..n * groups {
            scales.extend_from_slice(&((next(seed) >> 16) as u16).to_le_bytes());
            biases.extend_from_slice(&((next(seed) >> 16) as u16).to_le_bytes());
        }
        let mut ws = lead.to_vec();
        ws.push(row);
        let mut ts = lead.to_vec();
        ts.push(groups);
        Host {
            words: Tensor {
                dtype: DType::U32,
                shape: ws,
                bytes: words,
            },
            scales: Tensor {
                dtype: DType::BF16,
                shape: ts.clone(),
                bytes: scales,
            },
            biases: Tensor {
                dtype: DType::BF16,
                shape: ts,
                bytes: biases,
            },
            bits: spec.bits,
            group: spec.group,
        }
    }

    fn bf16(bits: u16) -> f64 {
        f32::from_bits(u32::from(bits) << 16) as f64
    }

    fn dequantized(h: &Host) -> Vec<f64> {
        let n = folded_rows(h).unwrap();
        let groups = h.scales.shape[h.scales.shape.len() - 1];
        let k = groups * h.group;
        let words_row = h.words.shape[h.words.shape.len() - 1];
        let mask = (1u64 << h.bits) - 1;
        let mut out = Vec::with_capacity(n * k);
        for r in 0..n {
            for c in 0..k {
                let code = code_at(&h.words.bytes, r * words_row, c * usize::from(h.bits)) & mask;
                let g = (r * groups + c / h.group) * 2;
                let scale = bf16(u16::from_le_bytes(
                    h.scales.bytes[g..g + 2].try_into().unwrap(),
                ));
                let bias = bf16(u16::from_le_bytes(
                    h.biases.bytes[g..g + 2].try_into().unwrap(),
                ));
                out.push(code as f64 * scale + bias);
            }
        }
        out
    }

    fn expect_bits(want: &[f64], got: &[f64]) {
        assert_eq!(want.len(), got.len());
        for (x, y) in want.iter().zip(got) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn every_width_widens_with_identical_fp64_values() {
        let mut seed = 0x51de;
        let mut checked = 0;
        for bits in [2, 3, 4, 5, 6, 8] {
            for group in [32, 64, 128] {
                let host = sample(&[6], 256, Spec { bits, group }, &mut seed);
                let want = dequantized(&host);
                for to_bits in [2, 3, 4, 5, 6, 8] {
                    for to_group in [32, 64, 128] {
                        if to_bits < bits || group % to_group != 0 {
                            continue;
                        }
                        let widened = widen(
                            host.clone(),
                            Spec {
                                bits: to_bits,
                                group: to_group,
                            },
                        )
                        .unwrap();
                        assert_eq!(to_bits, widened.bits);
                        assert_eq!(to_group, widened.group);
                        assert_eq!(256 * to_bits as usize / 32, widened.words.shape[1]);
                        assert_eq!(256 / to_group, widened.scales.shape[1]);
                        expect_bits(&want, &dequantized(&widened));
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(126, checked);
    }

    #[test]
    fn stacks_same_width_and_refusals_pin() {
        let mut seed = 0xe0e1;
        let host = sample(
            &[3, 4],
            384,
            Spec {
                bits: 3,
                group: 128,
            },
            &mut seed,
        );
        let want = dequantized(&host);
        let widened = widen(host, Spec { bits: 5, group: 32 }).unwrap();
        assert_eq!(&[3, 4, 60], widened.words.shape.as_slice());
        assert_eq!(&[3, 4, 12], widened.biases.shape.as_slice());
        expect_bits(&want, &dequantized(&widened));

        let host = sample(&[2], 128, Spec { bits: 4, group: 64 }, &mut seed);
        let words = host.words.bytes.as_ptr();
        let scales = host.scales.bytes.as_ptr();
        let same = widen(host, Spec { bits: 4, group: 64 }).unwrap();
        assert_eq!(words, same.words.bytes.as_ptr());
        assert_eq!(scales, same.scales.bytes.as_ptr());

        let host = sample(&[2], 256, Spec { bits: 5, group: 64 }, &mut seed);
        assert!(matches!(
            widen(host.clone(), Spec { bits: 4, group: 64 }),
            Err(Error::NarrowsBits)
        ));
        assert!(matches!(
            widen(
                host.clone(),
                Spec {
                    bits: 5,
                    group: 128
                }
            ),
            Err(Error::GroupDoesNotDivide)
        ));
        assert!(matches!(
            widen(host.clone(), Spec { bits: 7, group: 64 }),
            Err(Error::UnsupportedQuantization)
        ));
        let mut bad = host;
        bad.bits = 4;
        assert!(matches!(
            widen(bad, Spec { bits: 8, group: 32 }),
            Err(Error::UnexpectedTensor)
        ));
    }

    #[test]
    fn fused_members_keep_values_in_order_at_common_width() {
        let mut seed = 0xf05e;
        let k = 512;
        let members = [
            sample(&[4], k, Spec { bits: 4, group: 64 }, &mut seed),
            sample(
                &[3],
                k,
                Spec {
                    bits: 5,
                    group: 128,
                },
                &mut seed,
            ),
            sample(&[5], k, Spec { bits: 2, group: 32 }, &mut seed),
        ];
        assert_eq!(
            Spec { bits: 5, group: 32 },
            common(&[
                Spec { bits: 4, group: 64 },
                Spec {
                    bits: 5,
                    group: 128
                },
                Spec { bits: 2, group: 32 },
            ])
            .unwrap()
        );
        let qs: Vec<Q> = members
            .iter()
            .map(|h| Q {
                w: &h.words.bytes,
                s: &h.scales.bytes,
                b: &h.biases.bytes,
                rows: h.words.shape[0],
                k,
                kw: h.words.shape[1],
                spec: Spec {
                    bits: h.bits,
                    group: h.group,
                },
            })
            .collect();
        let fused = fuse_q(&qs).unwrap();
        assert_eq!(Spec { bits: 5, group: 32 }, fused.spec);
        assert_eq!(12, fused.rows);
        let want: Vec<f64> = members.iter().flat_map(dequantized).collect();
        expect_bits(&want, &dequantized(&from_q(fused.as_q())));
    }

    #[test]
    fn regroup_repeats_tables_without_changing_codes() {
        let mut seed = 0x5eed;
        for (from, to) in [(128, 64), (128, 32), (64, 32)] {
            for bits in [2, 3, 4, 5, 6, 8] {
                let host = sample(&[4], 512, Spec { bits, group: from }, &mut seed);
                let q = Q {
                    w: &host.words.bytes,
                    s: &host.scales.bytes,
                    b: &host.biases.bytes,
                    rows: 4,
                    k: 512,
                    kw: host.words.shape[1],
                    spec: Spec { bits, group: from },
                };
                let Regrouped::Owned(out) = regroup(q, to).unwrap() else {
                    panic!("expected owned")
                };
                assert_eq!(q.w, out.w);
                expect_bits(&dequantized(&host), &dequantized(&from_q(out.as_q())));
            }
        }
        let host = sample(&[2], 128, Spec { bits: 6, group: 32 }, &mut seed);
        let q = Q {
            w: &host.words.bytes,
            s: &host.scales.bytes,
            b: &host.biases.bytes,
            rows: 2,
            k: 128,
            kw: host.words.shape[1],
            spec: Spec { bits: 6, group: 32 },
        };
        let Regrouped::Borrowed(same) = regroup(q, 32).unwrap() else {
            panic!("expected borrowed")
        };
        assert_eq!(q.s.as_ptr(), same.s.as_ptr());
        assert!(matches!(regroup(q, 64), Err(Error::InexactRegroup)));
    }
}
