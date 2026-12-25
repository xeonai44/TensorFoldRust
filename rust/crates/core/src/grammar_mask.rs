//! Structured output on Metal: the lane core's bits for a row turn its
//! disallowed logits to -inf before the draw.
//!
//! Port of `zig/src/core/grammar_mask.zig` (49 lines) and
//! `zig/kernels/metal/core/grammar_mask.metal`. The allocator and manual
//! `deinit` become owned `Buffer`/`Pipeline` drops.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Library, Pipeline};

/// The kernel source (upstream `kernel_sources.core_grammar_mask`).
const CORE_GRAMMAR_MASK: &str = include_str!("../../../kernels/metal/core/grammar_mask.metal");

/// Why a mask write refused (upstream's `error.InvalidGrammarMasks`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidGrammarMasks,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidGrammarMasks")
    }
}

impl std::error::Error for Error {}

/// Upstream: `grammar_mask.zig:6  pub const Masks`.
pub struct Masks {
    pipeline: Pipeline,
    /// u32 [rows + 1][words]: a forward's rows by their place in it, then a
    /// first token's row.
    bits: Buffer,
    rows: usize,
    words: usize,
}

impl Masks {
    /// Bits for `rows` rows of a forward and one first token over `vocab` logits.
    ///
    /// Upstream: `grammar_mask.zig:13  pub fn init`.
    pub fn init(device: &Device, rows: usize, vocab: usize) -> Result<Masks, String> {
        let lib = Library::from_source(device, CORE_GRAMMAR_MASK, CompileOptions::mlx())?;
        let pipeline = lib.pipeline(device, "tf_grammar_mask", false)?;
        let words = vocab.div_ceil(32);
        let bytes = (rows + 1)
            .checked_mul(words)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "grammar mask buffer overflows".to_string())?;
        let bits = device.buffer_with_options(
            bytes,
            tensorfold_metal::MTLResourceOptions::StorageModeShared
                | tensorfold_metal::MTLResourceOptions::HazardTrackingModeUntracked,
        );
        Ok(Masks {
            pipeline,
            bits,
            rows,
            words,
        })
    }

    /// Upstream `deinit` is the owned drop of the buffer and pipeline.
    pub fn deinit(self) {}

    /// The row a first token's bits go to.
    ///
    /// Upstream: `grammar_mask.zig:29  pub fn firstRow`.
    pub fn first_row(&self) -> usize {
        self.rows
    }

    /// Rows from `row` take `bits` (whole rows); the caller has no command in
    /// flight that reads them.
    ///
    /// Upstream: `grammar_mask.zig:34  pub fn put`.
    pub fn put(&mut self, row: usize, bits: &[u32]) -> Result<(), Error> {
        if self.words == 0 || bits.len() % self.words != 0 {
            return Err(Error::InvalidGrammarMasks);
        }
        let at = row
            .checked_mul(self.words)
            .ok_or(Error::InvalidGrammarMasks)?;
        let total = (self.rows + 1)
            .checked_mul(self.words)
            .ok_or(Error::InvalidGrammarMasks)?;
        let end = at
            .checked_add(bits.len())
            .ok_or(Error::InvalidGrammarMasks)?;
        if end > total {
            return Err(Error::InvalidGrammarMasks);
        }
        let byte_at = at * 4;
        let byte_len = bits.len() * 4;
        let dst = &mut self.bits.bytes_mut()[byte_at..byte_at + byte_len];
        for (chunk, word) in dst.chunks_exact_mut(4).zip(bits) {
            chunk.copy_from_slice(&word.to_ne_bytes());
        }
        Ok(())
    }

    /// `rows` rows of bf16 logits from `logits_off` (`vocab` apart) masked by
    /// the bits from row `row`.
    ///
    /// Upstream: `grammar_mask.zig:41  pub fn encode`.
    pub fn encode(
        &self,
        e: &Encoder<'_>,
        logits: &Buffer,
        logits_off: usize,
        vocab: usize,
        row: usize,
        rows: usize,
    ) {
        if rows == 0 || self.words == 0 {
            return;
        }
        e.set_pipeline(&self.pipeline);
        e.set_buffer(logits, logits_off, 0);
        e.set_buffer(&self.bits, row * self.words * 4, 1);
        let dims = [
            vocab as u32,
            self.words as u32,
            rows as u32,
            0u32,
        ];
        e.set_value(&dims, 2);
        // Upstream's caller wrapper runs dispatchThreads with the threadgroup
        // clamped to the grid (GLM's MaskEnc run).
        e.dispatch(
            (self.words as u64, rows as u64, 1),
            (256u64.min(self.words as u64), 1, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added walk of `Masks.put`'s whole-row bounds and `firstRow`.
    #[test]
    fn mask_rows_copy_whole_rows_and_refuse_misaligned_or_out_of_range_writes() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut masks = Masks::init(gpu.device(), 2, 64).expect("the mask pipeline compiles");
        assert_eq!(masks.first_row(), 2);
        assert_eq!(masks.words, 2);
        let row0 = [0xffff_ffffu32, 0x0000_0001];
        let row1 = [0x0000_0003u32, 0x8000_0000];
        masks.put(0, &row0).unwrap();
        masks.put(2, &row1).unwrap();
        // not a whole row, or past the final first-token row
        assert_eq!(masks.put(0, &row0[..1]), Err(Error::InvalidGrammarMasks));
        assert_eq!(masks.put(3, &row0), Err(Error::InvalidGrammarMasks));
        let bytes = masks.bits.bytes();
        assert_eq!(&bytes[0..8], &[0xff, 0xff, 0xff, 0xff, 1, 0, 0, 0]);
        assert_eq!(&bytes[16..24], &[3, 0, 0, 0, 0, 0, 0, 0x80]);
    }
}
