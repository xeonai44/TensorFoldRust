//! H3 CUDA-loop case tables: the checkpoint stores each block's six modulation
//! tables as `(6, lines, hidden)` bf16, while the library reads
//! `(lines, 6, hidden)` f32.
//!
//! Port of the table-reorder host slice of `families/h3/cuda_loop.zig:72`-`:82`
//! inside `Case.read`. The case's other host copies, CUDA host
//! stage/readback, runtime fake, kernels and weight loader stay device gaps.
//! Labelled adaptation: a free function over owned raw rows replaces
//! `Case.read`'s arena allocation and `take`; the mapping and bf16 widening are
//! exact.

use tensorfold_core::bf16_round;

use crate::geometry::{self, Error};

/// Reorder one block's raw bf16 `(6, lines, hidden)` table into the library's
/// `(lines, 6, hidden)` f32 layout (`cuda_loop.zig:79`-`:81`).
///
/// # Errors
/// [`Error::H3BufferSizeOverflow`] when `6 * lines * hidden` overflows,
/// [`Error::H3BadTensorShape`] when `raw` is not exactly that many bf16 values
/// (`cuda_loop.zig:77` `take`).
pub fn reorder_tables(raw: &[u16], lines: usize, hidden: usize) -> Result<Vec<f32>, Error> {
    let per = geometry::product(&[6, lines, hidden])?;
    if raw.len() != per {
        return Err(Error::H3BadTensorShape);
    }
    let mut out = vec![0.0f32; per];
    for p in 0..6 {
        for l in 0..lines {
            for k in 0..hidden {
                out[(l * 6 + p) * hidden + k] =
                    bf16_round::value(raw[(p * lines + l) * hidden + k]);
            }
        }
    }
    Ok(out)
}

/// Reorder every block's raw table into the library's concatenated
/// `(blocks, lines, 6, hidden)` floats (`cuda_loop.zig:73`-`:82`).
///
/// # Errors
/// [`Error::H3BufferSizeOverflow`] when the per-block or total element count
/// overflows, [`Error::H3BadTensorShape`] when any block's raw slice has the
/// wrong length (`cuda_loop.zig:77`).
pub fn reorder_blocks(blocks: &[&[u16]], lines: usize, hidden: usize) -> Result<Vec<f32>, Error> {
    let per = geometry::product(&[6, lines, hidden])?;
    if blocks.iter().any(|raw| raw.len() != per) {
        return Err(Error::H3BadTensorShape);
    }
    let total = geometry::product(&[blocks.len(), per])?;
    let mut out = Vec::with_capacity(total);
    for raw in blocks {
        out.extend(reorder_tables(raw, lines, hidden)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_block(lines: usize, hidden: usize, seed: f32) -> Vec<u16> {
        (0..6 * lines * hidden)
            .map(|i| bf16_round::bits(seed + i as f32))
            .collect()
    }

    /// Port-added: pins the `(p, line, hidden) -> (line, p, hidden)` transpose
    /// and bf16 widening for one block over a non-square table; the upstream
    /// check is `cuda_loop_test.zig:226`.
    #[test]
    fn reorder_tables_transposes_six_parts_into_lines_major_f32() {
        let lines = 2;
        let hidden = 3;
        let raw = raw_block(lines, hidden, 0.0);
        let out = reorder_tables(&raw, lines, hidden).expect("reordered");
        assert_eq!(out.len(), 6 * lines * hidden);
        for p in 0..6 {
            for l in 0..lines {
                for k in 0..hidden {
                    assert_eq!(
                        out[(l * 6 + p) * hidden + k],
                        bf16_round::value(raw[(p * lines + l) * hidden + k]),
                        "p={p} l={l} k={k}"
                    );
                }
            }
        }
        let mut whole = out.clone();
        whole.sort_by(f32::total_cmp);
        let mut sorted: Vec<f32> = raw.iter().map(|v| bf16_round::value(*v)).collect();
        sorted.sort_by(f32::total_cmp);
        assert_eq!(whole, sorted);
    }

    /// Port-added: mirrors the two-block table layout checked by
    /// `cuda_loop_test.zig:226`: both blocks' tables occupy
    /// `2 * lines * 6 * hidden` floats, block 1 after block 0.
    #[test]
    fn reorder_blocks_concatenates_the_library_layout_over_every_block() {
        let lines = 2;
        let hidden = 256;
        let first = raw_block(lines, hidden, 0.0);
        let second = raw_block(lines, hidden, 10_000.0);
        let out = reorder_blocks(&[&first, &second], lines, hidden).expect("reordered");
        assert_eq!(out.len(), 2 * lines * 6 * hidden);
        let per = 6 * lines * hidden;
        assert_eq!(&out[..per], reorder_tables(&first, lines, hidden).unwrap());
        assert_eq!(&out[per..], reorder_tables(&second, lines, hidden).unwrap());
        assert_eq!(
            reorder_blocks(&[], lines, hidden).unwrap(),
            Vec::<f32>::new()
        );
    }

    /// Port-added: a short or long block is `H3BadTensorShape` before any
    /// output and an overflowing table size is `H3BufferSizeOverflow`.
    #[test]
    fn reorder_tables_refuse_wrong_lengths_and_overflow() {
        let raw = raw_block(2, 3, 0.0);
        assert_eq!(
            Err(Error::H3BadTensorShape),
            reorder_tables(&raw[..raw.len() - 1], 2, 3)
        );
        let mut long = raw.clone();
        long.push(0);
        assert_eq!(Err(Error::H3BadTensorShape), reorder_tables(&long, 2, 3));
        assert_eq!(
            Err(Error::H3BadTensorShape),
            reorder_blocks(&[&raw, &long], 2, 3)
        );
        assert_eq!(
            Err(Error::H3BufferSizeOverflow),
            reorder_tables(&[], usize::MAX, 1)
        );
        assert_eq!(
            Err(Error::H3BufferSizeOverflow),
            reorder_blocks(&[], usize::MAX, 1)
        );
    }
}
