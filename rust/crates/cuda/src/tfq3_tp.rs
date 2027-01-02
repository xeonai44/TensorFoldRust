//! CUDA TFQ3/TFQ4 Tensor Parallel (`Col-TP`, `Row-TP`, and Expert-Range
//! TP=2/4/8) host expert-range slicing.
//!
//! Host-only port of `zig/src/cuda/tfq3_tp.zig:16` `SlicedTfpwHost` and `:37`
//! `sliceTfpwHostExperts`. The device uploads, TFQ3/TFQ4 kernel launches,
//! `remapOwnPicks`, `denseRowTp` and `uploadTfpnTensorRowSlice` stay with the
//! unported CUDA runtime.

use tensorfold_core::tfq_tp;
use tensorfold_core::tfq_tp::TpError;
use tensorfold_core::tfq3_format::ExpertMeta;

use crate::tfq3_format::{self as fmt, Error as FormatError};

/// Why the host expert-range slice refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Format(FormatError),
    Tp(TpError),
    /// A converted offset or length did not fit `usize`, or a descriptor
    /// pointed past the validated section (a host adaptation; upstream's
    /// validated shard guarantees both fit).
    OutOfRange,
}

impl Error {
    /// Upstream's `@errorName`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Format(e) => e.name(),
            Error::Tp(e) => match e {
                TpError::InvalidTpConfig => "InvalidTpConfig",
                TpError::UnalignedTpShard => "UnalignedTpShard",
                TpError::InvalidMatrixGeometry => "InvalidMatrixGeometry",
                TpError::InvalidTfqBits => "InvalidTfqBits",
            },
            Error::OutOfRange => "OutOfRange",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<FormatError> for Error {
    fn from(e: FormatError) -> Error {
        Error::Format(e)
    }
}

impl From<TpError> for Error {
    fn from(e: TpError) -> Error {
        Error::Tp(e)
    }
}

/// Sliced host buffers for an expert-range (`[first, first + count)`) shard of
/// a hybrid `TFPW` layer.
///
/// Upstream: `tfq3_tp.zig:16  pub const SlicedTfpwHost`.
#[derive(Clone, Debug, PartialEq)]
pub struct SlicedTfpwHost {
    pub metas: Vec<ExpertMeta>,
    pub scales: Vec<u16>,
    pub words: Vec<u32>,
    pub first: u32,
    pub count: u32,
    pub dims: u32,
    pub inter: u32,
    pub has_tfq3: bool,
    pub has_tfq4: bool,
    pub needs_e8p1024: bool,
}

fn align_forward_4(value: usize) -> usize {
    (value + 3) & !3
}

fn le_u16(bytes: &[u8], off: usize, len: usize) -> Result<Vec<u16>, Error> {
    let end = off
        .checked_add(len.checked_mul(2).ok_or(Error::OutOfRange)?)
        .ok_or(Error::OutOfRange)?;
    let slice = bytes.get(off..end).ok_or(Error::OutOfRange)?;
    Ok(slice
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect())
}

fn le_u32(bytes: &[u8], off: usize, len: usize) -> Result<Vec<u32>, Error> {
    let end = off
        .checked_add(len.checked_mul(4).ok_or(Error::OutOfRange)?)
        .ok_or(Error::OutOfRange)?;
    let slice = bytes.get(off..end).ok_or(Error::OutOfRange)?;
    Ok(slice
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// Slices a validated `TFPW` layer file to this rank's expert range
/// `[first, first + count)`, preserving alignment.
///
/// Upstream: `tfq3_tp.zig:37  pub fn sliceTfpwHostExperts`.
///
/// # Errors
/// The expert-range refusal, the `TFPW` validation refusal, or an offset past
/// the validated sections.
#[allow(clippy::too_many_arguments)]
pub fn slice_tfpw_host_experts(
    mapped: &[u8],
    full_experts: u32,
    hidden: u32,
    inter: u32,
    expected_layer: Option<u32>,
    world: u32,
    rank: u32,
) -> Result<SlicedTfpwHost, Error> {
    let er = tfq_tp::compute_expert_range(full_experts, world, rank)?;
    let parsed = fmt::validate_tfpw(
        mapped,
        Some(full_experts),
        Some(hidden),
        Some(inter),
        expected_layer,
    )?;
    let h = parsed.header;
    let start = er.start as usize;
    let count = er.count as usize;
    let src_metas = parsed
        .metas
        .get(start..start + count)
        .ok_or(Error::OutOfRange)?;
    let src_scales = le_u16(mapped, h.off_scales as usize, h.scale_halfs as usize)?;
    let src_words = le_u32(mapped, h.off_weights as usize, h.stream_words as usize)?;

    let sc_gu = fmt::tensor_scales(inter, hidden) as usize;
    let sc_dn = fmt::tensor_scales(hidden, inter) as usize;
    let mut total_words: usize = 0;
    let mut total_scales: usize = 0;
    let mut has_tfq3 = false;
    let mut has_tfq4 = false;
    let mut needs_e8p1024 = false;
    for m in src_metas {
        has_tfq3 = has_tfq3 || (3..=5).contains(&m.b_bits);
        has_tfq4 = has_tfq4 || tensorfold_core::tfq4_format::is_tfq4_bits(m.b_bits);
        needs_e8p1024 = needs_e8p1024 || m.b_bits == 225;
        let w_gu = usize::try_from(fmt::tensor_words(inter, hidden, m.b_bits))
            .map_err(|_| Error::OutOfRange)?;
        let w_dn = usize::try_from(fmt::tensor_words(hidden, inter, m.b_bits))
            .map_err(|_| Error::OutOfRange)?;
        total_words = align_forward_4(total_words) + w_gu;
        total_words = align_forward_4(total_words) + w_gu;
        total_words = align_forward_4(total_words) + w_dn;
        total_scales += sc_gu + sc_gu + sc_dn;
    }

    let mut metas = Vec::with_capacity(count);
    let mut scales = vec![0u16; total_scales];
    let mut words = vec![0u32; total_words];
    let mut w_cur: usize = 0;
    let mut s_cur: usize = 0;
    for m in src_metas {
        let mut nm = *m;
        let w_gu = usize::try_from(fmt::tensor_words(inter, hidden, m.b_bits))
            .map_err(|_| Error::OutOfRange)?;
        let w_dn = usize::try_from(fmt::tensor_words(hidden, inter, m.b_bits))
            .map_err(|_| Error::OutOfRange)?;

        w_cur = align_forward_4(w_cur);
        nm.gate_word_off = w_cur as u64;
        copy_words(
            &mut words,
            w_cur,
            &src_words,
            usize::try_from(m.gate_word_off).map_err(|_| Error::OutOfRange)?,
            w_gu,
        )?;
        w_cur += w_gu;

        w_cur = align_forward_4(w_cur);
        nm.up_word_off = w_cur as u64;
        copy_words(
            &mut words,
            w_cur,
            &src_words,
            usize::try_from(m.up_word_off).map_err(|_| Error::OutOfRange)?,
            w_gu,
        )?;
        w_cur += w_gu;

        w_cur = align_forward_4(w_cur);
        nm.down_word_off = w_cur as u64;
        copy_words(
            &mut words,
            w_cur,
            &src_words,
            usize::try_from(m.down_word_off).map_err(|_| Error::OutOfRange)?,
            w_dn,
        )?;
        w_cur += w_dn;

        nm.gate_sc_off = s_cur as u32;
        copy_scales(
            &mut scales,
            s_cur,
            &src_scales,
            m.gate_sc_off as usize,
            sc_gu,
        )?;
        s_cur += sc_gu;

        nm.up_sc_off = s_cur as u32;
        copy_scales(&mut scales, s_cur, &src_scales, m.up_sc_off as usize, sc_gu)?;
        s_cur += sc_gu;

        nm.down_sc_off = s_cur as u32;
        copy_scales(
            &mut scales,
            s_cur,
            &src_scales,
            m.down_sc_off as usize,
            sc_dn,
        )?;
        s_cur += sc_dn;

        metas.push(nm);
    }

    Ok(SlicedTfpwHost {
        metas,
        scales,
        words,
        first: er.start,
        count: er.count,
        dims: hidden,
        inter,
        has_tfq3,
        has_tfq4,
        needs_e8p1024,
    })
}

fn copy_words(
    dst: &mut [u32],
    dst_at: usize,
    src: &[u32],
    src_at: usize,
    len: usize,
) -> Result<(), Error> {
    let dst = dst.get_mut(dst_at..dst_at + len).ok_or(Error::OutOfRange)?;
    let src = src.get(src_at..src_at + len).ok_or(Error::OutOfRange)?;
    dst.copy_from_slice(src);
    Ok(())
}

fn copy_scales(
    dst: &mut [u16],
    dst_at: usize,
    src: &[u16],
    src_at: usize,
    len: usize,
) -> Result<(), Error> {
    let dst = dst.get_mut(dst_at..dst_at + len).ok_or(Error::OutOfRange)?;
    let src = src.get(src_at..src_at + len).ok_or(Error::OutOfRange)?;
    dst.copy_from_slice(src);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::tfq3_format::{
        EXPERT_META_BYTES, FORMAT_VERSION, LAYER_HEADER_BYTES, MAGIC_LAYER, SECTION_ALIGN,
    };

    fn put_u32(buf: &mut [u8], at: usize, v: u32) {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(buf: &mut [u8], at: usize, v: u64) {
        buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    #[allow(clippy::too_many_arguments)]
    fn write_meta(
        buf: &mut [u8],
        at: usize,
        b_bits: u32,
        gw: u64,
        uw: u64,
        dw: u64,
        gs: u32,
        us: u32,
        ds: u32,
    ) {
        put_u32(buf, at, b_bits);
        put_u64(buf, at + 8, gw);
        put_u64(buf, at + 16, uw);
        put_u64(buf, at + 24, dw);
        put_u32(buf, at + 32, gs);
        put_u32(buf, at + 36, us);
        put_u32(buf, at + 40, ds);
    }

    /// Mirrors `tfq3_tp.zig:369` "CUDA TFQ3: TP=2 and TP=4 expert-range TFPW
    /// slicing reconstructs all experts bit-for-bit".
    #[test]
    fn expert_range_slicing_reconstructs_all_experts_bit_for_bit() {
        let bits_all = [4u32, 3, 2, 225, 5, 4, 3, 2];
        let n_exp = bits_all.len() as u32;
        let hidden = 128u32;
        let inter = 128u32;
        let mut total_words: u64 = 0;
        for &b in &bits_all {
            total_words +=
                fmt::tensor_words(inter, hidden, b) * 2 + fmt::tensor_words(hidden, inter, b);
        }
        let at = SECTION_ALIGN;
        let align = SECTION_ALIGN as u64;
        let file_len = (2 * align + total_words * 4).div_ceil(align) * align;
        let mut buf = vec![0u8; file_len as usize];

        let mut w_cur: u64 = 0;
        let mut s_cur: u32 = 0;
        for (i, &b) in bits_all.iter().enumerate() {
            let gw = fmt::tensor_words(inter, hidden, b);
            let dw = fmt::tensor_words(hidden, inter, b);
            let mut em = ExpertMeta {
                b_bits: b,
                heat_rank: 0,
                gate_word_off: w_cur,
                up_word_off: 0,
                down_word_off: 0,
                gate_sc_off: 0,
                up_sc_off: 0,
                down_sc_off: 0,
                gate_snr_db: 0.0,
                up_snr_db: 0.0,
                down_snr_db: 0.0,
                reserved: [0; 2],
            };
            w_cur += gw;
            em.up_word_off = w_cur;
            w_cur += gw;
            em.down_word_off = w_cur;
            w_cur += dw;
            em.gate_sc_off = s_cur;
            s_cur += 1;
            em.up_sc_off = s_cur;
            s_cur += 1;
            em.down_sc_off = s_cur;
            s_cur += 1;
            write_meta(
                &mut buf,
                LAYER_HEADER_BYTES + i * EXPERT_META_BYTES,
                em.b_bits,
                em.gate_word_off,
                em.up_word_off,
                em.down_word_off,
                em.gate_sc_off,
                em.up_sc_off,
                em.down_sc_off,
            );
        }
        // Raw scale halves and packed words.
        for (i, slot) in buf[at..at + bits_all.len() * 3 * 2]
            .chunks_exact_mut(2)
            .enumerate()
        {
            let v = (0x3800u16).wrapping_add(i as u16);
            slot.copy_from_slice(&v.to_le_bytes());
        }
        for (i, slot) in buf[2 * at..2 * at + total_words as usize * 4]
            .chunks_exact_mut(4)
            .enumerate()
        {
            let v = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(11);
            slot.copy_from_slice(&v.to_le_bytes());
        }
        // Header.
        put_u32(&mut buf, 0, MAGIC_LAYER);
        put_u32(&mut buf, 4, FORMAT_VERSION);
        put_u32(&mut buf, 8, 0);
        put_u32(&mut buf, 12, n_exp);
        put_u32(&mut buf, 16, n_exp * 3);
        put_u32(&mut buf, 20, hidden);
        put_u32(&mut buf, 24, inter);
        put_u64(&mut buf, 40, total_words);
        put_u64(&mut buf, 48, u64::from(n_exp * 3));
        put_u64(&mut buf, 56, LAYER_HEADER_BYTES as u64);
        put_u64(&mut buf, 64, SECTION_ALIGN as u64);
        put_u64(&mut buf, 72, 2 * SECTION_ALIGN as u64);

        assert_eq!(
            slice_tfpw_host_experts(&buf, n_exp, hidden, inter, Some(0), 3, 0),
            Err(Error::Tp(TpError::UnalignedTpShard))
        );

        let raw_s: Vec<u16> = buf[at..at + bits_all.len() * 3 * 2]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let raw_w: Vec<u32> = buf[2 * at..2 * at + total_words as usize * 4]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        for world in [2u32, 4] {
            let per = n_exp / world;
            for rk in 0..world {
                let sl = slice_tfpw_host_experts(&buf, n_exp, hidden, inter, Some(0), world, rk)
                    .expect("slice");
                assert_eq!(rk * per, sl.first);
                assert_eq!(per, sl.count);
                assert_eq!(hidden, sl.dims);
                assert_eq!(inter, sl.inter);
                for j in 0..per as usize {
                    let ge = sl.first as usize + j;
                    let orig =
                        ExpertMeta::read(&buf[LAYER_HEADER_BYTES + ge * EXPERT_META_BYTES..])
                            .expect("meta");
                    let got = sl.metas[j];
                    assert_eq!(orig.b_bits, got.b_bits);
                    if got.b_bits == 4 {
                        assert_eq!(0, got.gate_word_off % 4);
                        assert_eq!(0, got.up_word_off % 4);
                        assert_eq!(0, got.down_word_off % 4);
                    }
                    let gw = fmt::tensor_words(inter, hidden, orig.b_bits) as usize;
                    for wi in 0..gw {
                        assert_eq!(
                            raw_w[orig.gate_word_off as usize + wi],
                            sl.words[got.gate_word_off as usize + wi]
                        );
                    }
                    assert_eq!(
                        raw_s[orig.down_sc_off as usize],
                        sl.scales[got.down_sc_off as usize]
                    );
                }
            }
        }
    }

    /// Port-added: a truncated section and a rejected full-world shape refuse
    /// without panicking instead of indexing past the validated buffer.
    #[test]
    fn short_sections_and_bad_world_refuse() {
        let mut buf = vec![0u8; 64];
        put_u32(&mut buf, 0, MAGIC_LAYER);
        put_u32(&mut buf, 4, FORMAT_VERSION);
        assert!(matches!(
            slice_tfpw_host_experts(&buf, 4, 128, 128, None, 2, 0),
            Err(Error::Format(FormatError::InvalidTfq3Shard))
        ));
        assert_eq!(
            slice_tfpw_host_experts(&[], 4, 128, 128, None, 0, 0),
            Err(Error::Tp(TpError::InvalidTpConfig))
        );
    }
}
