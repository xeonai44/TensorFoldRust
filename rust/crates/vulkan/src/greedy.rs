//! Vulkan greedy draw: max finite, +0/-0 ties to the lowest index, any
//! NaN/Inf refuses; chunked argreduce max over one row.
//!
//! Port of the pure-host subset of `zig/src/vulkan/greedy.zig` (231 lines,
//! 5 walks): the geometry plan, readback decode, host reference and staging
//! check, plus the readback `Result` record. The device `Greedy` pipelines,
//! buffers and `select` command recording stay a hardware gap.

use crate::dispatch;
use crate::memory::{Buffer, Kind as BufferKind};
use crate::params;

/// Every refusal of the greedy host side; upstream's `Error` is
/// `dispatch.Error || error{NonFinite}`.
///
/// Upstream: `greedy.zig:14  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Dispatch(dispatch::Error),
    NonFinite,
}

impl From<dispatch::Error> for Error {
    fn from(e: dispatch::Error) -> Error {
        Error::Dispatch(e)
    }
}

/// Each workgroup covers 256 lanes x 16 prefetched values, matching the
/// argreduce chunk kernel.
///
/// Upstream: `greedy.zig:24  const block_elements`.
pub const BLOCK_ELEMENTS: u64 = 4096;

/// The combine kernel folds at most 256 pairs in its single workgroup.
///
/// Upstream: `greedy.zig:26  const max_chunks`.
pub const MAX_CHUNKS: u64 = 256;

/// 12-byte readback stores verdict, first bad index, token; sentinels prevent
/// unwritten indices passing as token 0.
///
/// Upstream: `greedy.zig:29  pub const Result` (renamed so it does not
/// shadow `std::result::Result` in this module).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GreedyResult {
    pub finite_flag: u32,
    pub first_bad: u32,
    pub index: u32,
}

const _: () = {
    assert!(std::mem::size_of::<GreedyResult>() == 12);
    assert!(std::mem::offset_of!(params::Params, flags) + 4 == 60);
};

/// The argreduce kernels' push block ends at `flags`: the standard 15-word
/// prefix.
///
/// Upstream: `greedy.zig:41  const greedy_push_bytes`.
pub const GREEDY_PUSH_BYTES: u32 = 60;

/// finite_logits.comp reads only the row length.
///
/// Upstream: `greedy.zig:44  const FiniteParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FiniteParams {
    pub count: u32,
}

/// Pure plan: geometry only (Invalid empty, TooLarge huge); odd bf16 counts
/// fail View word-padding at the caller.
///
/// Upstream: `greedy.zig:47  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub count: u32,
    pub chunk_len: u32,
    pub chunks: u32,
}

/// Upstream: `greedy.zig:49  pub fn greedyPlan`.
pub fn greedy_plan(count: u64) -> Result<Plan, Error> {
    if count == 0 {
        return Err(dispatch::Error::Invalid.into());
    }
    let n = u32::try_from(count).map_err(|_| dispatch::Error::TooLarge)?;
    let chunks =
        u32::try_from(count.div_ceil(BLOCK_ELEMENTS)).map_err(|_| dispatch::Error::TooLarge)?;
    if chunks as u64 > MAX_CHUNKS {
        return Err(dispatch::Error::TooLarge.into()); // combine folds one row in a single workgroup
    }
    Ok(Plan {
        count: n,
        chunk_len: BLOCK_ELEMENTS as u32,
        chunks,
    })
}

/// Decode returns NonFinite on dirty flags and VulkanFailed on missing/bad
/// indices; otherwise it returns the token.
///
/// Upstream: `greedy.zig:58  pub fn decode`.
pub fn decode(count: u32, out: GreedyResult) -> Result<u32, Error> {
    if out.finite_flag != 0 {
        return Err(Error::NonFinite);
    }
    if out.index >= count {
        return Err(dispatch::Error::VulkanFailed.into());
    }
    Ok(out.index)
}

/// The host widens bf16 exactly, rejects non-finites, and keeps the first
/// max; ascending order resolves +0/-0 ties.
///
/// Upstream: `greedy.zig:65  pub fn greedyRef`.
pub fn greedy_ref(logits: &[f32]) -> Result<u32, Error> {
    if logits.is_empty() {
        return Err(dispatch::Error::Invalid.into());
    }
    let mut best = f32::NEG_INFINITY;
    let mut index: u32 = 0;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonFinite);
        }
        if v > best {
            best = v;
            index = u32::try_from(i).map_err(|_| dispatch::Error::TooLarge)?;
        }
    }
    Ok(index)
}

/// Rejects non-staging or undersized readback buffers before recording any
/// draw or copy. Upstream `Greedy.checkStaging` (`greedy.zig:125`): the
/// device-owning `Greedy` struct is not ported, so this is a free function.
pub fn check_staging(staging: &Buffer) -> Result<(), Error> {
    if staging.kind != BufferKind::Staging
        || staging.len < std::mem::size_of::<GreedyResult>() as u64
    {
        return Err(dispatch::Error::Invalid.into());
    }
    Ok(())
}

/// f32 exactly as the kernels widen a bf16 halfword.
///
/// Upstream: `greedy.zig:177  fn widen`.
pub fn widen(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::tensor::{Kind as TensorKind, View};

    fn fake_buffer(dev: &Device, len: u64, kind: BufferKind) -> Buffer {
        Buffer {
            dev: dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len,
            kind,
            mapped: None,
            coherent: kind == BufferKind::Staging,
        }
    }

    /// Mirrors `greedy.zig:183`: greedyPlan derives 4096-wide chunks and
    /// refuses empty, oversized and over-partitioned rows.
    #[test]
    fn greedy_plan_derives_4096_wide_chunks_and_refuses_empty_oversized_and_over_partitioned_rows()
    {
        let plan = greedy_plan(248320).expect("plan");
        assert_eq!(248320, plan.count);
        assert_eq!(4096, plan.chunk_len);
        assert_eq!(61, plan.chunks);
        assert_eq!(2, greedy_plan(4097).expect("plan").chunks);
        assert_eq!(Err(dispatch::Error::Invalid.into()), greedy_plan(0));
        assert_eq!(Err(dispatch::Error::TooLarge.into()), greedy_plan(1 << 32));
        assert_eq!(
            Err(dispatch::Error::TooLarge.into()),
            greedy_plan(MAX_CHUNKS * BLOCK_ELEMENTS + 1)
        );
    }

    /// Mirrors `greedy.zig:194`: greedyRef applies the draw rule: max wins,
    /// exact ties keep the lowest index, any non-finite refuses.
    #[test]
    fn greedy_ref_applies_the_draw_rule_max_wins_exact_ties_keep_the_lowest_index_any_non_finite_refuses()
     {
        assert_eq!(Ok(2), greedy_ref(&[-1.5, -1.5, -0.5, -2.0])); // all negative
        assert_eq!(Ok(0), greedy_ref(&[0.5, 0.5]));
        assert_eq!(Ok(0), greedy_ref(&[0.0, -0.0, -1.0])); // +0/-0 compare equal: first of the tie
        assert_eq!(Ok(0), greedy_ref(&[-0.0, 0.0, -1.0])); // whichever sign comes first
        assert_eq!(
            Ok(1),
            greedy_ref(&[widen(0x3f80), widen(0x4000), widen(0x4000), widen(0x4000)])
        );
        assert_eq!(Err(Error::NonFinite), greedy_ref(&[1.0, f32::NAN]));
        assert_eq!(Err(Error::NonFinite), greedy_ref(&[1.0, f32::INFINITY]));
        assert_eq!(
            Err(Error::NonFinite),
            greedy_ref(&[f32::NEG_INFINITY, -1.0])
        ); // losing -inf still refuses
        assert_eq!(Err(dispatch::Error::Invalid.into()), greedy_ref(&[]));
    }

    /// Mirrors `greedy.zig:206`: bf16 logits ride word-padded views: an odd
    /// count has no view and is refused before any dispatch.
    #[test]
    fn bf16_logits_ride_word_padded_views_and_an_odd_count_is_refused() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 248322 * 2, BufferKind::Device);
        assert_eq!(
            Err(crate::runtime::Error::Misaligned),
            View::init(&buf, TensorKind::Bf16, 0, 1).map(|_| ())
        );
        // Both rows fit the fake buffer; the odd row fails View word-padding rather than exceeding the buffer.
        assert_eq!(
            Err(crate::runtime::Error::Misaligned),
            View::init(&buf, TensorKind::Bf16, 0, 248321).map(|_| ())
        );
        let _ = View::init(&buf, TensorKind::Bf16, 0, 248320).expect("view");
    }

    /// Mirrors `greedy.zig:214`: decode refuses a dirty flag and an unwritten
    /// or out-of-row index and passes a real token.
    #[test]
    fn decode_refuses_a_dirty_flag_and_an_unwritten_or_out_of_row_index_and_passes_a_real_token() {
        let clean = GreedyResult {
            finite_flag: 0,
            first_bad: u32::MAX,
            index: 262,
        };
        assert_eq!(Ok(262), decode(248320, clean));
        assert_eq!(
            Err(Error::NonFinite),
            decode(
                248320,
                GreedyResult {
                    finite_flag: 1,
                    first_bad: 7,
                    index: 0
                }
            )
        );
        assert_eq!(
            Err(dispatch::Error::VulkanFailed.into()),
            decode(
                248320,
                GreedyResult {
                    finite_flag: 0,
                    first_bad: u32::MAX,
                    index: u32::MAX
                }
            )
        );
        assert_eq!(
            Err(dispatch::Error::VulkanFailed.into()),
            decode(
                248320,
                GreedyResult {
                    finite_flag: 0,
                    first_bad: u32::MAX,
                    index: 248320
                }
            )
        );
    }

    /// Mirrors `greedy.zig:222`: checkStaging refuses non-staging and
    /// undersized readback buffers before recording.
    #[test]
    fn check_staging_refuses_non_staging_and_undersized_readback_buffers() {
        let dev = Device::default();
        let size = std::mem::size_of::<GreedyResult>() as u64;
        let dev_buf = fake_buffer(&dev, size, BufferKind::Device);
        let small = fake_buffer(&dev, size - 1, BufferKind::Staging);
        let exact = fake_buffer(&dev, size, BufferKind::Staging);
        let roomy = fake_buffer(&dev, 64, BufferKind::Staging);
        assert_eq!(
            Err(dispatch::Error::Invalid.into()),
            check_staging(&dev_buf)
        );
        assert_eq!(Err(dispatch::Error::Invalid.into()), check_staging(&small));
        assert!(check_staging(&exact).is_ok());
        assert!(check_staging(&roomy).is_ok());
    }
}
