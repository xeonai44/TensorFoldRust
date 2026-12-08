//! One MLX affine module's .weight, .scales and .biases read by name and
//! checked as a projection: views, no copies.
//!
//! Port of `zig/src/core/quant/mlx_affine.zig` (85 lines) over the port's
//! [`Storage`] trait and the quant [`Store`].

use crate::quant::fp8::Store;
use crate::quant::mlx_geometry::{self, Storage};
use crate::quant::types::DType;

/// The affine check's one refusal (upstream's `UnexpectedAffineTensor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnexpectedAffineTensor;

impl std::fmt::Display for UnexpectedAffineTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedAffineTensor")
    }
}

impl std::error::Error for UnexpectedAffineTensor {}

impl From<mlx_geometry::Error> for UnexpectedAffineTensor {
    fn from(_: mlx_geometry::Error) -> Self {
        UnexpectedAffineTensor
    }
}

/// What the family knows: `stack` projections [n, k] (1: one, rank 2),
/// and the bits and group it fixes, if any (upstream mlx_affine.zig:7
/// Want).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Want {
    pub stack: usize,
    pub n: usize,
    pub k: usize,
    pub bits: Option<u8>,
    pub group: Option<usize>,
}

impl Want {
    /// The fields with upstream's defaults (one projection, no fixed bits
    /// or group).
    pub fn new(n: usize, k: usize) -> Want {
        Want {
            stack: 1,
            n,
            k,
            bits: None,
            group: None,
        }
    }
}

/// The stored dims: u32 words [.., n, k * bits / 32], tables [.., n, k /
/// group]; `rank` 2, or 3 for a stack (upstream mlx_affine.zig:10 Dims).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub rank: usize,
    pub words: [usize; 3],
    pub tables: [usize; 3],
}

/// The three tensors as the checkpoint holds them, and the width their
/// shapes carry (upstream mlx_affine.zig:13 Triple).
#[derive(Clone, Debug)]
pub struct Triple<T> {
    pub weight: T,
    pub scales: T,
    pub biases: T,
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: usize,
}

/// The dims a projection of `bits` and `group` is stored in; refused unless
/// K packs into whole words and groups (upstream mlx_affine.zig:18 dims).
pub fn dims(want: Want, bits: usize, group: usize) -> Result<Dims, UnexpectedAffineTensor> {
    if want.stack == 0 || want.n == 0 || want.k == 0 || bits == 0 || group == 0 {
        return Err(UnexpectedAffineTensor);
    }
    if want.n > i32::MAX as usize || want.k > i32::MAX as usize {
        return Err(UnexpectedAffineTensor);
    }
    if want.k % group != 0 || (want.k * bits) % 32 != 0 {
        return Err(UnexpectedAffineTensor);
    }
    let words = want.k * bits / 32;
    let groups = want.k / group;
    if want.stack == 1 {
        return Ok(Dims {
            rank: 2,
            words: [want.n, words, 0],
            tables: [want.n, groups, 0],
        });
    }
    Ok(Dims {
        rank: 3,
        words: [want.stack, want.n, words],
        tables: [want.stack, want.n, groups],
    })
}

/// `t` is `dtype` with exactly `want`, its bytes that extent (upstream
/// mlx_affine.zig:33 require).
pub fn require(t: &impl Storage, dtype: DType, want: &[usize]) -> Result<(), UnexpectedAffineTensor> {
    if t.dtype() != dtype || t.rank() != want.len() || t.rank() > t.shape().len() {
        return Err(UnexpectedAffineTensor);
    }
    if t.shape()[..t.rank()] != *want {
        return Err(UnexpectedAffineTensor);
    }
    let mut bytes: usize = dtype.size();
    for n in want {
        if *n == 0 {
            return Err(UnexpectedAffineTensor);
        }
        bytes = bytes.checked_mul(*n).ok_or(UnexpectedAffineTensor)?;
    }
    if t.length() != bytes {
        return Err(UnexpectedAffineTensor);
    }
    Ok(())
}

/// The width the stored shapes carry (bits from the words per row, group
/// from the tables), or the one `want` fixes (upstream mlx_affine.zig:45
/// width).
fn width(w: &impl Storage, s: &impl Storage, want: Want) -> Result<[usize; 2], UnexpectedAffineTensor> {
    if w.rank() != s.rank() || w.rank() < 2 || w.rank() > w.shape().len() {
        return Err(UnexpectedAffineTensor);
    }
    let words = w.shape()[w.rank() - 1];
    let groups = s.shape()[s.rank() - 1];
    let packed_bits = words.checked_mul(32).ok_or(UnexpectedAffineTensor)?;
    if groups == 0 || want.k == 0 || want.k % groups != 0 || packed_bits % want.k != 0 {
        return Err(UnexpectedAffineTensor);
    }
    if packed_bits / want.k > u8::MAX as usize {
        return Err(UnexpectedAffineTensor);
    }
    Ok([
        want.bits.map_or(packed_bits / want.k, |b| b as usize),
        want.group.unwrap_or(want.k / groups),
    ])
}

/// Weight, scales and biases checked against each other and `want`: u32
/// words, bf16 tables, every byte accounted for (upstream mlx_affine.zig:56
/// check).
pub fn check<T: Storage + Clone>(
    w: T,
    s: T,
    z: T,
    want: Want,
) -> Result<Triple<T>, UnexpectedAffineTensor> {
    let wg = width(&w, &s, want)?;
    let d = dims(want, wg[0], wg[1])?;
    require(&w, DType::U32, &d.words[..d.rank])?;
    require(&s, DType::BF16, &d.tables[..d.rank])?;
    require(&z, DType::BF16, &d.tables[..d.rank])?;
    Ok(Triple {
        weight: w,
        scales: s,
        biases: z,
        n: want.n,
        k: want.k,
        bits: wg[0] as u8,
        group: wg[1],
    })
}

/// `module`'s three tensors from `c`, checked by `check`; the log names a
/// refused one (upstream mlx_affine.zig:72 read).
pub fn read<'a, S: Store>(
    c: &'a S,
    module: &str,
    want: Want,
) -> Result<Triple<tensorfold_safetensors::Tensor<'a>>, Box<dyn std::error::Error>> {
    let w = c.get(&format!("{module}.weight"))?;
    let s = c.get(&format!("{module}.scales"))?;
    let z = c.get(&format!("{module}.biases"))?;
    match check(w, s, z, want) {
        Ok(t) => Ok(t),
        Err(e) => {
            eprintln!(
                "{module}: not an MLX affine [{}, {}, {}] projection",
                want.stack, want.n, want.k
            );
            Err(Box::new(e))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::types::Tensor;

    fn t(dtype: DType, shape: &'static [usize], data: &'static [u8]) -> Tensor<'static> {
        Tensor { dtype, shape, data }
    }

    #[test]
    fn the_dims_and_the_triple_check() {
        // upstream carries no test in this file; the walk pins the geometry
        let want = Want::new(4, 32);
        let d = dims(want, 8, 32).unwrap();
        assert_eq!(d.rank, 2);
        assert_eq!(d.words[..2], [4, 8]);
        assert_eq!(d.tables[..2], [4, 1]);
        // a stack is rank 3
        let d = dims(Want { stack: 2, ..want }, 8, 32).unwrap();
        assert_eq!(d.rank, 3);
        assert_eq!(d.words, [2, 4, 8]);
        // K must pack into whole words and groups
        assert_eq!(dims(Want::new(4, 33), 8, 32), Err(UnexpectedAffineTensor));
        assert_eq!(dims(Want::new(4, 32), 0, 32), Err(UnexpectedAffineTensor)); // no zero bits
        // the triple: u32 words [4, 8], bf16 tables [4, 1]
        let w = t(DType::U32, &[4, 8], &[0u8; 4 * 8 * 4]);
        let s = t(DType::BF16, &[4, 1], &[0u8; 8]);
        let triple = check(w.clone(), s.clone(), s.clone(), want).unwrap();
        assert_eq!((triple.n, triple.k, triple.bits, triple.group), (4, 32, 8, 32));
        // a wrong words dtype refuses
        let bad = t(DType::BF16, &[4, 8], &[0u8; 4 * 8 * 2]);
        assert_eq!(
            check(bad, s.clone(), s.clone(), want).err(),
            Some(UnexpectedAffineTensor)
        );
        // a mismatched table refuses
        let wrong = t(DType::BF16, &[4, 2], &[0u8; 4 * 2 * 2]);
        assert!(check(w, wrong, s, want).is_err());
    }
}
