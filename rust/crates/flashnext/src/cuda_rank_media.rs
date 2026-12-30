//! Control carries bounded image spans. NCCL broadcasts encoded BF16 rows from
//! the only tower, on rank zero.
//!
//! Port of the host frame surface of `zig/src/families/flashnext/cuda_rank_media.zig`
//! (62 lines): `decode` (`:31`) and its inline walk (`:47`), reusing the shared
//! image plan from `tensorfold-qwen27::qwen_cuda_media` (upstream's
//! `qwen_vision`) for the test. `send` and `receive` (`:8`, `:20`) are device
//! seams: they need the rank `Session`, collective broadcast, command/ack wire
//! exchange and completion drain, which are not ported here.

use tensorfold_qwen27::qwen_cuda_media as shared_media;

/// The rank-media refusals (upstream's error name).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankMediaError {
    BadRankFrame,
}

impl std::fmt::Display for RankMediaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadRankFrame")
    }
}

impl std::error::Error for RankMediaError {}

/// Decode a bounded media payload of 12-byte little-endian `(at, gh, gw)`
/// triples into `out`.
///
/// Upstream: `cuda_rank_media.zig:31  pub fn decode`.
///
/// # Errors
/// [`RankMediaError::BadRankFrame`] for an empty payload, a length not a
/// multiple of 12, or more than 64 / `out.len()` runs.
pub fn decode(payload: &[u8], out: &mut [shared_media::Run]) -> Result<usize, RankMediaError> {
    if payload.is_empty()
        || payload.len() % 12 != 0
        || payload.len() / 12 > out.len()
        || payload.len() / 12 > 64
    {
        return Err(RankMediaError::BadRankFrame);
    }
    let n = payload.len() / 12;
    for (i, slot) in out[..n].iter_mut().enumerate() {
        let at = i * 12;
        *slot = shared_media::Run {
            at: u32::from_le_bytes([
                payload[at],
                payload[at + 1],
                payload[at + 2],
                payload[at + 3],
            ]),
            gh: u32::from_le_bytes([
                payload[at + 4],
                payload[at + 5],
                payload[at + 6],
                payload[at + 7],
            ]),
            gw: u32::from_le_bytes([
                payload[at + 8],
                payload[at + 9],
                payload[at + 10],
                payload[at + 11],
            ]),
        };
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_rank_media.zig:47  test "rank media frames are bounded and rebuild the same image plan"`.
    #[test]
    fn rank_media_frames_are_bounded_and_rebuild_the_same_image_plan() {
        let mut raw = [0u8; 24];
        for (i, x) in [2u32, 4, 6, 10, 2, 2].into_iter().enumerate() {
            raw[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let mut runs = [shared_media::Run {
            at: 0,
            gh: 0,
            gw: 0,
        }; 64];
        let n = decode(&raw, &mut runs).unwrap();
        let mut p =
            shared_media::Plan::init(14, &runs[..n], shared_media::Limits::default()).unwrap();
        assert_eq!(7, p.rows);
        assert_eq!(6, p.src[10]);
        p.deinit();
        assert_eq!(
            Err(RankMediaError::BadRankFrame),
            decode(&raw[..23], &mut runs).map(|_| ())
        );
        assert_eq!(
            Err(RankMediaError::BadRankFrame),
            decode(&raw, &mut runs[..1]).map(|_| ())
        );
    }
}
