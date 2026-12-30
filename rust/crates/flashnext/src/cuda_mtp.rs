//! The batched MTP head's host-side sampling helpers: bf16 promotion, argmax,
//! structured-output row masking, keyed row draws and pick probabilities.
//!
//! Port of the host-pure half of `zig/src/families/flashnext/cuda_mtp.zig`
//! (lines 165-255) and the `Pick` record of `cuda_mtp_draft.zig:42`. Device
//! heads, caches, forward passes and graph launches stay device-bound.

use tensorfold_lanes::sampling::{self, Sampling};

/// Upstream: `cuda_mtp.zig:30  pub const Sampling` (re-export of the lanes
/// sampler).
pub type MtpSampling = Sampling;

/// The longest speculative chain the head holds.
///
/// Upstream: `cuda_mtp.zig:33  pub const max_chain`.
pub const MAX_CHAIN: usize = 15;

/// A drafting round's rows at most: a shared verify's (`TF_FLASHNEXT_WINDOW_ROWS`
/// lowers it; 0: each alone).
///
/// Upstream: `cuda_mtp.zig:137  pub const round_rows`.
pub const ROUND_ROWS: usize = 64;

/// A verify window's rows at most (`cuda_mtp.zig:86  pub const max_rows =
/// batch.late_rows`; `cuda_batch_state.zig:161  late_rows = 48`).
pub const MAX_ROWS: usize = 48;

/// One draft and its temperature-1 probability under the head.
///
/// Upstream: `cuda_mtp_draft.zig:42  pub const Pick`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pick {
    pub token: u32,
    pub prob: f64,
}

/// A chain of drafts the head holds for the next window.
///
/// Upstream: `cuda_mtp_draft.zig:45  pub const Chain`.
#[derive(Clone, Copy, Debug)]
pub struct Chain {
    pub tokens: [u32; MAX_CHAIN],
    pub probs: [f64; MAX_CHAIN],
    pub n: usize,
}

impl Default for Chain {
    fn default() -> Chain {
        Chain {
            tokens: [0; MAX_CHAIN],
            probs: [0.0; MAX_CHAIN],
            n: 0,
        }
    }
}

impl Chain {
    /// Upstream: `cuda_mtp_draft.zig:51  pub fn slice`.
    #[must_use]
    pub fn slice(&self) -> &[u32] {
        &self.tokens[..self.n]
    }
}

/// The host sampling refusals (upstream's proposal error names plus the
/// shared sampler's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpError {
    ProposalScoreShape,
    ProposalNonfinite,
    ProposalPaddingPick,
    MismatchedSamplingInputs,
    NoAllowedToken,
}

impl std::fmt::Display for MtpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MtpError::ProposalScoreShape => "ProposalScoreShape",
            MtpError::ProposalNonfinite => "ProposalNonfinite",
            MtpError::ProposalPaddingPick => "ProposalPaddingPick",
            MtpError::MismatchedSamplingInputs => "MismatchedSamplingInputs",
            MtpError::NoAllowedToken => "NoAllowedToken",
        })
    }
}

impl std::error::Error for MtpError {}

impl From<sampling::SamplingError> for MtpError {
    fn from(e: sampling::SamplingError) -> MtpError {
        match e {
            sampling::SamplingError::MismatchedSamplingInputs => MtpError::MismatchedSamplingInputs,
            sampling::SamplingError::NoAllowedToken => MtpError::NoAllowedToken,
        }
    }
}

/// bf16 bits as f32.
///
/// Upstream: `cuda_mtp.zig:167  pub fn promote`.
#[must_use]
pub fn promote(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// A row's first maximum (argmax's choice): its column.
///
/// Upstream: `cuda_mtp.zig:172  pub fn argmaxRow`.
#[must_use]
pub fn argmax_row(row: &[u16]) -> usize {
    let mut best = promote(row[0]);
    let mut at = 0usize;
    for (i, &b) in row.iter().enumerate().skip(1) {
        let v = promote(b);
        if v > best {
            best = v;
            at = i;
        }
    }
    at
}

/// Structured output: every token whose bit is clear in `bits` (token `i` in
/// word `i / 32`) scores bf16 -inf.
///
/// Upstream: `cuda_mtp.zig:186  pub fn maskRow`.
pub fn mask_row(row: &mut [u16], bits: &[u32]) {
    for (i, v) in row.iter_mut().enumerate() {
        if i / 32 >= bits.len() || (bits[i / 32] >> (i % 32)) & 1 == 0 {
            *v = 0xFF80;
        }
    }
}

fn column_id(ids: Option<&[u32]>, col: usize) -> u64 {
    match ids {
        Some(m) => u64::from(m[col]),
        None => col as u64,
    }
}

/// The keyed draw over one bf16 score row, column `j` being token `ids[j]`
/// (or `j`), as `lanes.sampling.choose` draws.
///
/// Upstream: `cuda_mtp.zig:193  pub fn drawRow`.
///
/// # Errors
/// [`MtpError`] from the shared sampler.
pub fn draw_row(
    row: &[u16],
    ids: Option<&[u32]>,
    position: u64,
    sm: Option<Sampling>,
) -> Result<u32, MtpError> {
    let Some(s) = sm else {
        return Ok(column_id(ids, argmax_row(row)) as u32);
    };
    if s.temperature <= 0.0 {
        return Ok(column_id(ids, argmax_row(row)) as u32);
    }
    let n = row.len();
    let k = if s.top_k == 0 || s.top_k as usize >= n {
        n
    } else {
        s.top_k as usize
    };
    let mut vals = vec![0f64; k];
    let mut keys = vec![0u64; k];
    if k == n {
        for (((v, key), &b), col) in vals
            .iter_mut()
            .zip(keys.iter_mut())
            .zip(row.iter())
            .zip(0usize..)
        {
            *v = f64::from(promote(b));
            *key = column_id(ids, col);
        }
    } else {
        // the k best columns, best first; a later column with an equal value
        // ranks below (the id order)
        let mut top_v = vec![0f32; k];
        let mut top_c = vec![0usize; k];
        let mut held = 0usize;
        for (col, &b) in row.iter().enumerate() {
            let v = promote(b);
            if held == k
                && !matches!(
                    v.partial_cmp(&top_v[k - 1]),
                    Some(std::cmp::Ordering::Greater)
                )
            {
                continue;
            }
            let mut at = if held < k {
                held
            } else {
                k - 1
            };
            if held < k {
                held += 1;
            }
            while at > 0 && v > top_v[at - 1] {
                top_v[at] = top_v[at - 1];
                top_c[at] = top_c[at - 1];
                at -= 1;
            }
            top_v[at] = v;
            top_c[at] = col;
        }
        for i in 0..k {
            vals[i] = f64::from(top_v[i]);
            keys[i] = column_id(ids, top_c[i]);
        }
    }
    Ok(sampling::choose(&vals, &keys, position, s)? as u32)
}

/// Whether a stream's rule draws its drafts (a temperature above zero)
/// rather than taking each row's best column.
///
/// Upstream: `cuda_mtp.zig:240  pub fn isSampled`.
#[must_use]
pub fn is_sampled(sm: Option<Sampling>) -> bool {
    sm.is_some_and(|s| s.temperature > 0.0)
}

/// A draft drawn from a downloaded score row (column `j` is token `ids[j]`)
/// and its probability under the row's lse.
///
/// Upstream: `cuda_mtp.zig:245  pub fn drawPick`.
///
/// # Errors
/// [`MtpError`] from [`draw_row`].
pub fn draw_pick(
    row: &[u16],
    ids: &[u32],
    lse: f32,
    position: u64,
    sm: Option<Sampling>,
) -> Result<Pick, MtpError> {
    let tok = draw_row(row, Some(ids), position, sm)?;
    let Ok(col) = ids.binary_search(&tok) else {
        return Ok(Pick { token: tok, prob: 0.0 });
    };
    Ok(Pick {
        token: tok,
        prob: (f64::from(promote(row[col])) - f64::from(lse)).exp(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the host bf16 helpers and chain slice pin the pure
    /// declarations (`cuda_mtp.zig:167-192`, `cuda_mtp_draft.zig:42-55`).
    #[test]
    fn promote_argmax_mask_and_chain_slice_pin() {
        assert_eq!(promote(0x3f80), 1.0);
        assert_eq!(promote(0xbf80), -1.0);
        assert_eq!(argmax_row(&[0, 0x3f80, 0x4000]), 2);
        // ties keep the first column
        assert_eq!(argmax_row(&[0x3f80, 0x3f80]), 0);
        let mut row = [0x3f80u16; 40];
        mask_row(&mut row, &[1 << 17]);
        assert_eq!(row[17], 0x3f80);
        assert!(row[..17].iter().all(|v| *v == 0xFF80));
        assert!(row[18..].iter().all(|v| *v == 0xFF80));
        // a row longer than its mask words masks the tail too, leaving the
        // first word's bits as the previous mask set them
        mask_row(&mut row, &[u32::MAX]);
        assert_eq!(row[17], 0x3f80);
        assert_eq!(row[5], 0xFF80);
        assert!(row[32..].iter().all(|v| *v == 0xFF80));
        assert!(!is_sampled(None));
        assert!(!is_sampled(Some(Sampling { temperature: 0.0, ..Sampling::default() })));
        let mut chain = Chain::default();
        chain.tokens[0] = 7;
        chain.n = 1;
        assert_eq!(chain.slice(), &[7]);
        assert_eq!(chain.slice().len(), chain.n);
    }
}
