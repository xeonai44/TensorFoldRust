//! Shared CUDA TFQ4 (`PWV4` v4 + `TFP4` v4, 2.001/2.251 bpw 8D E8P) host
//! dense weight view.
//!
//! Host-only port of `zig/src/cuda/tfq4.zig:40` `DenseWeight`, `:53`
//! `sliceRows` and `:292`'s inline walk. Compiled kernels, launch helpers,
//! table uploads, device buffers, shard memory maps and `Tfp4Store` stay with
//! the unported CUDA runtime.

use tensorfold_core::tfq4_format;

/// Why the host TFQ4 view refused (upstream's error names across `tfq4.zig`
/// and `tfq4_format.zig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Tfq4Shape,
    InvalidTfq4Tables,
    InvalidTfq4Shard,
    InvalidTfq4Bits,
    InvalidTfq4Geometry,
    Tfq4ChecksumMismatch,
    Tfq4Overflow,
}

impl Error {
    /// Upstream's `@errorName`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Tfq4Shape => "Tfq4Shape",
            Error::InvalidTfq4Tables => "InvalidTfq4Tables",
            Error::InvalidTfq4Shard => "InvalidTfq4Shard",
            Error::InvalidTfq4Bits => "InvalidTfq4Bits",
            Error::InvalidTfq4Geometry => "InvalidTfq4Geometry",
            Error::Tfq4ChecksumMismatch => "Tfq4ChecksumMismatch",
            Error::Tfq4Overflow => "Tfq4Overflow",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<tfq4_format::Error> for Error {
    fn from(e: tfq4_format::Error) -> Error {
        match e {
            tfq4_format::Error::InvalidTfq4Tables => Error::InvalidTfq4Tables,
            tfq4_format::Error::InvalidTfq4Shard => Error::InvalidTfq4Shard,
            tfq4_format::Error::InvalidTfq4Bits => Error::InvalidTfq4Bits,
            tfq4_format::Error::InvalidTfq4Geometry => Error::InvalidTfq4Geometry,
            tfq4_format::Error::Tfq4ChecksumMismatch => Error::Tfq4ChecksumMismatch,
            tfq4_format::Error::Tfq4Overflow => Error::Tfq4Overflow,
        }
    }
}

/// One dense TFQ4 matrix `[n, k]` on the host: `words`/`scales` are the
/// record's base addresses or offsets, `lut` the table pointer/offset.
///
/// Upstream: `tfq4.zig:40  pub const DenseWeight`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseWeight {
    pub words: u64,
    pub scales: u64,
    pub lut: u64,
    pub table_kind: u32,
    pub n: u32,
    pub k: u32,
    pub bits: u16,
    pub sr_split: u32,
    pub row_off: u32,
    pub k_sign_off: u32,
}

impl DenseWeight {
    /// Output rows `[from, from + count)` as a 128-row-aligned view keeping
    /// exact row sign seeds.
    ///
    /// Upstream: `tfq4.zig:53  pub fn sliceRows`.
    ///
    /// # Errors
    /// [`Error::Tfq4Shape`] unless both bounds are 128-aligned, `count` is
    /// non-zero and the span fits within `n`; a width/geometry/tail shift
    /// refusal from the shared TFQ4 word arithmetic.
    pub fn slice_rows(&self, from: u32, count: u32) -> Result<DenseWeight, Error> {
        if from % 128 != 0
            || count % 128 != 0
            || count == 0
            || u64::from(from) + u64::from(count) > u64::from(self.n)
        {
            return Err(Error::Tfq4Shape);
        }
        let w_words: u64 = if from == 0 {
            0
        } else {
            tfq4_format::tfq4_mat_words(from, self.k, u32::from(self.bits))?
        };
        let s_halfs: u64 = tfq4_format::mat_scales(from, self.k);
        Ok(DenseWeight {
            words: self.words + w_words * 4,
            scales: self.scales + s_halfs * 2,
            lut: self.lut,
            table_kind: self.table_kind,
            n: count,
            k: self.k,
            bits: self.bits,
            sr_split: self.sr_split,
            row_off: self.row_off + from,
            k_sign_off: self.k_sign_off,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `tfq4.zig:292` "CUDA TFQ3: TFQ4 DenseWeight.sliceRows computes
    /// exact 2b and 225b row offsets".
    #[test]
    fn dense_weight_slice_rows_computes_exact_2b_and_225b_row_offsets() {
        let base2 = DenseWeight {
            words: 0x10000,
            scales: 0x20000,
            lut: 0x30040,
            table_kind: 2,
            n: 512,
            k: 256,
            bits: 2,
            ..DenseWeight::default()
        };
        let s0 = base2.slice_rows(0, 128).expect("slice 0");
        assert_eq!(base2.words, s0.words);
        let s2 = base2.slice_rows(128, 256).expect("slice 2");
        assert_eq!(0x10000 + 128 * 16 * 4, s2.words);
        assert_eq!(0x20000 + 2 * 2, s2.scales);
        assert_eq!(128, s2.row_off);

        let base225 = DenseWeight {
            words: 0x10000,
            scales: 0x20000,
            lut: 0x30040,
            table_kind: 3,
            n: 512,
            k: 256,
            bits: 225,
            ..DenseWeight::default()
        };
        let s225 = base225.slice_rows(256, 128).expect("slice 225");
        assert_eq!(0x10000 + 256 * 2 * 9 * 4, s225.words);
        assert_eq!(0x20000 + 2 * 2 * 2, s225.scales);
        assert_eq!(Error::Tfq4Shape, base225.slice_rows(64, 128).unwrap_err());
    }

    /// Port-added: zero/oversized/aligned-boundary refusals and preservation
    /// of the other view fields.
    #[test]
    fn slice_rows_refuses_unaligned_empty_and_past_end_spans() {
        let w = DenseWeight {
            words: 10,
            scales: 20,
            lut: 30,
            table_kind: 3,
            n: 512,
            k: 128,
            bits: 225,
            sr_split: 2,
            row_off: 4,
            k_sign_off: 8,
        };
        assert_eq!(Error::Tfq4Shape, w.slice_rows(0, 0).unwrap_err());
        assert_eq!(Error::Tfq4Shape, w.slice_rows(0, 1024).unwrap_err());
        let s = w.slice_rows(384, 128).expect("last block");
        assert_eq!(s.row_off, 388);
        assert_eq!(s.sr_split, 2);
        assert_eq!(s.k_sign_off, 8);
        assert_eq!(s.lut, 30);
    }
}
