//! Tensor-parallel cuts of host tensors, the same for every format: rows,
//! columns and experts, byte for byte.
//!
//! Port of `zig/src/core/quant/slice.zig` (97 lines). A cut is a
//! [`Sliced`] tensor whose bytes are borrowed from the source when one span
//! covers them and owned when several are joined (upstream's allocator
//! parameter disappears into the owned `Vec`).

use std::borrow::Cow;
use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::Tensor;

/// The cuts' refusal (upstream's `error.UnevenSplit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnevenSplit;

impl std::fmt::Display for UnevenSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnevenSplit")
    }
}

impl std::error::Error for UnevenSplit {}

/// A tensor-parallel rank of a group (upstream slice.zig:12 Rank).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
}

/// Rows [from, to) of a tensor's first dimension (upstream slice.zig:15
/// Span).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub from: usize,
    pub to: usize,
}

/// A cut tensor: the source's dtype and shape, its bytes shared or copied.
#[derive(Clone, Debug)]
pub struct Sliced<'a> {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Cow<'a, [u8]>,
}

impl<'a> Sliced<'a> {
    fn of(t: &Tensor<'a>) -> Sliced<'a> {
        Sliced {
            dtype: t.dtype,
            shape: t.shape.to_vec(),
            data: Cow::Borrowed(t.data),
        }
    }

    /// The sliced tensor as the shared [`Tensor`] view.
    pub fn tensor(&self) -> Tensor<'_> {
        Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }
}

/// The sliced tensor with its bytes and shape leaked into the caller's
/// lifetime: the port's shape for upstream's arena-owned copies.
pub fn leak(s: Sliced<'_>) -> Tensor<'static> {
    let shape: &'static [usize] = Box::leak(s.shape.into_boxed_slice());
    let data: &'static [u8] = match s.data {
        Cow::Owned(v) => Box::leak(v.into_boxed_slice()),
        Cow::Borrowed(b) => Box::leak(b.to_vec().into_boxed_slice()),
    };
    Tensor {
        dtype: s.dtype,
        shape,
        data,
    }
}

fn numel(t: &Tensor<'_>) -> usize {
    t.shape.iter().product()
}

/// `size` over `world` equal parts, or [`UnevenSplit`] (logged under
/// `what`) (upstream slice.zig:18 even).
pub fn even(size: usize, world: usize, what: &str) -> Result<usize, UnevenSplit> {
    if size % world != 0 {
        eprintln!("{what}: {size} does not split into {world} equal parts");
        return Err(UnevenSplit);
    }
    Ok(size / world)
}

fn row_bytes(t: &Tensor<'_>) -> usize {
    numel(t) / t.shape[0] * t.dtype.size()
}

/// `spans` of the tensor's rows joined in order; one span shares the
/// source's bytes (upstream slice.zig:31 takeRows).
pub fn take_rows<'a>(t: &Tensor<'a>, spans: &[Span]) -> Sliced<'a> {
    let row = row_bytes(t);
    let mut rows: usize = 0;
    for s in spans {
        rows += s.to - s.from;
    }
    let mut out = Sliced::of(t);
    out.shape[0] = rows;
    if spans.len() == 1 {
        out.data = Cow::Borrowed(&t.data[spans[0].from * row..spans[0].to * row]);
        return out;
    }
    let mut bytes = vec![0u8; rows * row];
    let mut at: usize = 0;
    for s in spans {
        let n = (s.to - s.from) * row;
        bytes[at..][..n].copy_from_slice(&t.data[s.from * row..][..n]);
        at += n;
    }
    out.data = Cow::Owned(bytes);
    out
}

/// Columns [from, to) of a rank-2 tensor, copied (upstream slice.zig:53
/// takeCols).
pub fn take_cols<'a>(t: &Tensor<'a>, from: usize, to: usize) -> Sliced<'a> {
    let size = t.dtype.size();
    let width = (to - from) * size;
    let mut bytes = vec![0u8; t.shape[0] * width];
    for r in 0..t.shape[0] {
        bytes[r * width..][..width]
            .copy_from_slice(&t.data[(r * t.shape[1] + from) * size..][..width]);
    }
    let mut out = Sliced::of(t);
    out.shape[1] = to - from;
    out.data = Cow::Owned(bytes);
    out
}

/// Experts [part * rank, ...) of a stacked tensor (E + 1 experts, the
/// shared one last), and the shared one on rank 0 (upstream slice.zig:65
/// takeExperts).
pub fn take_experts<'a>(t: &Tensor<'a>, r: Rank, part: usize) -> Sliced<'a> {
    let total = t.shape[0] - 1;
    let row = row_bytes(t);
    let mine = &t.data[r.rank * part * row..][..part * row];
    if r.rank != 0 {
        let mut out = Sliced::of(t);
        out.shape[0] = part;
        out.data = Cow::Borrowed(mine);
        return out;
    }
    let mut bytes = vec![0u8; (part + 1) * row];
    bytes[..part * row].copy_from_slice(mine);
    bytes[part * row..].copy_from_slice(&t.data[total * row..][..row]);
    let mut out = Sliced::of(t);
    out.shape[0] = part + 1;
    out.data = Cow::Owned(bytes);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_join_their_spans_and_a_column_cut_keeps_its_rows() {
        // upstream slice.zig:84's test
        let mut data = [0u16; 4 * 3];
        for (i, v) in data.iter_mut().enumerate() {
            *v = i as u16;
        }
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = Tensor {
            dtype: DType::U16,
            shape: &[4, 3],
            data: &bytes,
        };
        let rows = take_rows(&t, &[Span { from: 1, to: 2 }, Span { from: 3, to: 4 }]);
        let got: Vec<u16> = rows
            .tensor()
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, [3, 4, 5, 9, 10, 11]);
        // one span shares the source's bytes
        let shared = take_rows(&t, &[Span { from: 0, to: 1 }]);
        assert!(matches!(shared.data, Cow::Borrowed(_)));
        let cols = take_cols(&t, 1, 3);
        assert_eq!(cols.shape[1], 2);
        let got: Vec<u16> = cols
            .tensor()
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, [1, 2, 4, 5, 7, 8, 10, 11]);
        assert_eq!(even(4, 2, "test"), Ok(2));
        assert_eq!(even(5, 2, "test"), Err(UnevenSplit));
    }

    #[test]
    fn the_expert_cut_gives_rank_zero_the_shared_row() {
        // three experts plus the shared one, two u16 rows each
        let data = [0u16; 4 * 2];
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = Tensor {
            dtype: DType::U16,
            shape: &[4, 2],
            data: &bytes,
        };
        let first = take_experts(&t, Rank { rank: 0, world: 2 }, 2);
        assert_eq!(first.shape[0], 3); // two experts and the shared one
        let second = take_experts(&t, Rank { rank: 1, world: 2 }, 2);
        assert_eq!(second.shape[0], 2); // two experts, no shared
        assert!(matches!(second.data, Cow::Borrowed(_)));
    }
}
