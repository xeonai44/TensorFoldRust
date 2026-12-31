//! LFM2.5-24B-A2B's weights on CUDA: host stage sizing, quantization
//! admission and affine projection stage offsets.
//!
//! Port of the host-only logic of `zig/src/families/lfm2_moe/cuda_weights.zig`
//! (239 lines): `stageBytes(embed_bits)`, `load`'s 4-bit gate and the stage
//! accounting of `Ctx.{staged, linear}`. Device buffer allocation/upload,
//! kernel packing, expert packing, checkpoint reading and `Weights.load` need
//! a CUDA driver and are not part of this slice.
//!
//! Labelled adaptations:
//! - `Ctx.linear`'s three aligned specs become `linear_stage`, returning the
//!   byte offset of each part and refusing with `StageTooSmall` exactly where
//!   upstream does.
//! - `load`'s `config.bits != 4` check becomes `admit_quantization`.

use crate::config::{Config, EXPERTS, GROUP, HIDDEN, MOE_INTERMEDIATE, VOCAB};

/// Stage alignment between stacked tensor parts.
pub const STAGE_ALIGN: usize = 256;

/// Round `n` up to the stage's 256-byte alignment.
///
/// Upstream: `cuda_weights.zig`'s `(at + 255) / 256 * 256`.
#[must_use]
pub fn align256(n: usize) -> usize {
    n.div_ceil(STAGE_ALIGN) * STAGE_ALIGN
}

/// Why a host weight plan was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    StageTooSmall,
    UnsupportedLfmQuantization,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::StageTooSmall => "StageTooSmall",
            Error::UnsupportedLfmQuantization => "UnsupportedLfmQuantization",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Bytes the stage needs: the largest of the head's table as stored and one
/// expert table (words, scales, biases), plus alignment slack.
///
/// Upstream: `cuda_weights.zig:158  pub fn stageBytes`.
#[must_use]
pub fn stage_bytes(embed_bits: u8) -> usize {
    let head = VOCAB * HIDDEN * embed_bits as usize / 8 + 2 * VOCAB * (HIDDEN / GROUP) * 2;
    let table = EXPERTS * MOE_INTERMEDIATE * (HIDDEN / 2 + 2 * (HIDDEN / GROUP) * 2);
    head.max(table) + 4 * STAGE_ALIGN
}

/// The weights' quantization admission: the experts' kernels read 4-bit
/// tables.
///
/// Upstream: `cuda_weights.zig:167  load` (`config.bits != 4`).
///
/// # Errors
/// [`Error::UnsupportedLfmQuantization`] for any width other than 4.
pub fn admit_quantization(config: &Config) -> Result<(), Error> {
    if config.bits != 4 {
        return Err(Error::UnsupportedLfmQuantization);
    }
    Ok(())
}

/// The stage offsets of an MLX affine projection's three parts: words u32
/// `[rows, k * bits / 32]`, scales bf16 `[rows, k / 64]`, biases bf16
/// `[rows, k / 64]`, each part 256-byte aligned.
///
/// Upstream: `cuda_weights.zig:109  Ctx.linear`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearStage {
    pub raw: [usize; 3],
    pub end: usize,
}

/// Plan the three aligned parts of a stacked MLX affine projection at `bits`
/// over a stage of `stage_len` bytes.
///
/// Upstream: `cuda_weights.zig:109  Ctx.linear`.
///
/// # Errors
/// [`Error::StageTooSmall`] when any part upload passes `stage_len`.
pub fn linear_stage(
    rows: &[usize],
    k: usize,
    bits: u8,
    stage_len: usize,
) -> Result<LinearStage, Error> {
    let specs: [(usize, usize); 3] = [
        (k * bits as usize / 32, 4), // weight: u32 words
        (k / GROUP, 2),              // scales: bf16
        (k / GROUP, 2),              // biases: bf16
    ];
    let mut raw = [0usize; 3];
    let mut at: usize = 0;
    for (i, &(dim, width)) in specs.iter().enumerate() {
        raw[i] = at;
        for &r in rows {
            let bytes = r * dim * width;
            if at + bytes > stage_len {
                return Err(Error::StageTooSmall);
            }
            at += bytes;
        }
        at = align256(at);
    }
    Ok(LinearStage { raw, end: at })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_weights.zig:236  test "the stage holds the 6-bit head's table and one expert table"`.
    #[test]
    fn the_stage_holds_the_6_bit_heads_table_and_one_expert_table() {
        assert!(stage_bytes(6) >= VOCAB * HIDDEN * 6 / 8);
        assert!(stage_bytes(4) >= EXPERTS * MOE_INTERMEDIATE * HIDDEN / 2);
    }

    /// Port-added: exact head/table sizes across embedding widths and the
    /// affine stage offsets/refusals from `Ctx.linear`.
    #[test]
    fn port_added_stage_sizes_admission_and_affine_linear_stage() {
        let head = |bits: u8| VOCAB * HIDDEN * bits as usize / 8 + 2 * VOCAB * (HIDDEN / 64) * 2;
        let table = EXPERTS * MOE_INTERMEDIATE * (HIDDEN / 2 + 2 * (HIDDEN / 64) * 2);
        assert!(table < head(4));
        assert_eq!(stage_bytes(4), head(4) + 4 * 256);
        assert_eq!(stage_bytes(6), head(6) + 4 * 256);
        assert_eq!(stage_bytes(8), head(8) + 4 * 256);
        assert!(stage_bytes(8) > stage_bytes(4));
        assert_eq!(align256(0), 0);
        assert_eq!(align256(1), 256);
        assert_eq!(align256(256), 256);

        let mut config = Config {
            context: 4096,
            theta: 1.0,
            scale: 1.0,
            bits: 6,
            embed_bits: 6,
            attention: [false; crate::config::LAYERS],
        };
        assert_eq!(
            admit_quantization(&config),
            Err(Error::UnsupportedLfmQuantization)
        );
        config.bits = 4;
        assert_eq!(admit_quantization(&config), Ok(()));

        // head at 4 bits: one stacked [vocab] row at k = hidden
        let rows = [VOCAB];
        let len = stage_bytes(4);
        let s = linear_stage(&rows, HIDDEN, 4, len).expect("the head fits");
        let words = VOCAB * (HIDDEN * 4 / 32) * 4;
        let scales = VOCAB * (HIDDEN / 64) * 2;
        assert_eq!(
            s.raw,
            [0, align256(words), align256(align256(words) + scales)]
        );
        assert_eq!(s.end, align256(s.raw[2] + scales));
        assert_eq!(
            linear_stage(&[len], HIDDEN, 4, len),
            Err(Error::StageTooSmall)
        );
        // 6-bit words are wider, so the 6-bit head needs the 6-bit stage
        assert_eq!(
            linear_stage(&rows, HIDDEN, 6, len),
            Err(Error::StageTooSmall)
        );
        let six =
            linear_stage(&rows, HIDDEN, 6, stage_bytes(6)).expect("6-bit head fits its stage");
        assert_eq!(six.raw[0], 0);
        assert!(six.raw[1] > s.raw[1]);
    }
}
