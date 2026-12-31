//! Ripple (model_type ricursive) on two GB10s (sm_121, --tp 2): placement weight
//! share and hello agreement.
//!
//! Port of the host pure helpers of `zig/src/families/ricursive/tp2.zig`
//! (`share`, `admit` and `agree` with `Header`/`Op.hello`). Directory scans,
//! placement admission and the TP session need a device/filesystem and are not
//! part of this slice.

/// Plan-link ops of the two-rank forward: stop, rows, prompt, kept states,
/// hello, a drafter's calls.
///
/// Upstream: `tp2_forward.zig:61  pub const Op`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Op {
    Stop = 0,
    Rows = 1,
    Prompt = 2,
    Save = 3,
    Restore = 4,
    Drop = 5,
    Copy = 6,
    Hello = 7,
    Taps = 8,
    DraftOpen = 9,
    DraftAbsorb = 10,
    DraftHold = 11,
}

/// Rank 0's plan header fields the hello check reads.
///
/// Upstream: `tp2_forward.zig:64  pub const Header` (the hello-relevant fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub op: i32,
    pub n: i32,
    pub p0: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpError {
    RicursiveRequiresSm121,
    RicursiveNeedsTwoRanks,
    RicursiveRankPastWorld,
    RicursiveRanksDisagree,
    RicursiveContext,
    RicursiveSlots,
    RicursiveCut,
    RicursiveTaps,
    RicursiveRows,
}

impl std::fmt::Display for TpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TpError {}

/// Rows a forward call runs at once (`tp2_forward.max_rows`).
///
/// Upstream: `tp2_forward.zig:15  pub const max_rows`.
pub const MAX_ROWS: usize = 128;
/// Rows a tree attention call takes when prompt chunks go to the prompt rows.
///
/// Upstream: `tp2_forward.zig:17  pub const tree_rows`.
pub const TREE_ROWS: usize = 16;
/// Streams one decode call holds (each its own slot's rows).
///
/// Upstream: `tp2_forward.zig:19  pub const max_streams`.
pub const MAX_STREAMS: usize = 16;
/// Tap rows a slot's ring holds for a drafter.
///
/// Upstream: `tp2_forward.zig:21  pub const tap_rows`.
pub const TAP_ROWS: usize = 256;
/// A drafter's taps kept by one model (upstream `taps: [8]u32`).
pub const MAX_TAPS: usize = 8;

/// One stream's rows in a decode call: its slot, its cache length before them,
/// its token count.
///
/// Upstream: `tp2_forward.zig:80  pub const Entry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub slot: usize,
    pub p0: usize,
    pub tokens: usize,
}

/// The device bytes `slots` slots' caches take at `context` (a rank's key
/// heads `hk`).
///
/// Upstream: `tp2_forward.zig:181  pub fn cacheBytes`.
#[must_use]
pub fn cache_bytes(c: &crate::config::Config, hk: usize, context: usize, slots: usize) -> u64 {
    let mut total: u64 = 0;
    let hk = hk as u64;
    let slots = slots as u64;
    for i in 0..c.layers {
        let span = if c.global[i] {
            context as u64 + MAX_ROWS as u64
        } else {
            c.window as u64 + MAX_ROWS as u64
        };
        total += 2 * slots * span * hk * crate::config::HEAD_DIM as u64 * 2;
    }
    total
}

/// The host admission `TP2 Model.load` (`tp2_forward.zig:126`–`:137`) runs
/// before opening the checkpoint or the CUDA device: qualification (unless the
/// parity tool's `--truncated`), context within `i32::MAX - max_rows`, slots in
/// `1..=16`, and both head counts divisible by `world`.
///
/// # Errors
/// [`TpError`] naming the refusal (`RicursiveContext`, `RicursiveSlots`, or
/// `RicursiveCut` for a head count not divisible by `world`). The config's own
/// qualification check (`config.qualification()`) stays with the caller and
/// keeps its [`crate::config::ConfigError`] name.
pub fn load_check(
    c: &crate::config::Config,
    context: usize,
    slots: usize,
    world: usize,
) -> Result<(), TpError> {
    if context == 0 || context > i32::MAX as usize - MAX_ROWS {
        return Err(TpError::RicursiveContext);
    }
    if slots == 0 || slots > MAX_STREAMS {
        return Err(TpError::RicursiveSlots);
    }
    if c.heads % world != 0 || c.kv_heads % world != 0 {
        return Err(TpError::RicursiveCut);
    }
    Ok(())
}

/// A drafter's taps (`tp2_forward.zig:254`–`:259`): 1 to 8 taps, each a layer
/// of the model (`RicursiveTaps`).
///
/// # Errors
/// [`TpError::RicursiveTaps`] for an empty set, more than 8 taps or a layer
/// past `c.layers`.
pub fn set_taps_check(c: &crate::config::Config, taps: &[u32]) -> Result<(), TpError> {
    if taps.is_empty() || taps.len() > MAX_TAPS {
        return Err(TpError::RicursiveTaps);
    }
    for &t in taps {
        if t as usize >= c.layers {
            return Err(TpError::RicursiveTaps);
        }
    }
    Ok(())
}

/// The bounds of `Model.forward` (`tp2_forward.zig:296`–`:300`): a chunk of
/// 1..=`max_rows` rows within context, and either one full logits row per
/// input or the caller's `out.len() == vocab` last-row-only form for >1 tokens.
///
/// # Errors
/// [`TpError::RicursiveRows`] on a violated bound.
pub fn forward_check(
    ids_len: usize,
    p0: usize,
    chunk: usize,
    out_len: usize,
    vocab: usize,
    context: usize,
) -> Result<(), TpError> {
    if chunk == 0 || chunk > MAX_ROWS || p0 > context || ids_len > context - p0 {
        return Err(TpError::RicursiveRows);
    }
    let last = out_len == vocab && ids_len > 1;
    if !last && out_len != ids_len.saturating_mul(vocab) {
        return Err(TpError::RicursiveRows);
    }
    Ok(())
}

/// The bounds of `Model.prompt` (`tp2_forward.zig:330`–`:334`): 1..=`max_rows`
/// tokens of a live slot within context.
///
/// # Errors
/// [`TpError::RicursiveRows`] on a violated bound.
pub fn prompt_check(
    slot: usize,
    n: usize,
    p0: usize,
    slots: usize,
    context: usize,
) -> Result<(), TpError> {
    if n == 0 || n > MAX_ROWS || slot >= slots || p0 > context || n > context - p0 {
        return Err(TpError::RicursiveRows);
    }
    Ok(())
}

/// The bounds of `Model.decode` (`tp2_forward.zig:339`–`:348`): 1..=16 streams,
/// each a live slot of at least one row within `context + tree_rows`, all rows
/// at most `tree_rows`.
///
/// # Errors
/// [`TpError::RicursiveRows`] on a violated bound.
pub fn decode_check(entries: &[Entry], slots: usize, context: usize) -> Result<(), TpError> {
    if entries.is_empty() || entries.len() > MAX_STREAMS {
        return Err(TpError::RicursiveRows);
    }
    let limit = context.saturating_add(TREE_ROWS);
    let mut n = 0usize;
    for e in entries {
        if e.slot >= slots || e.tokens == 0 || e.p0 > limit || e.tokens > limit - e.p0 {
            return Err(TpError::RicursiveRows);
        }
        n = n.saturating_add(e.tokens);
    }
    if n > TREE_ROWS {
        return Err(TpError::RicursiveRows);
    }
    Ok(())
}

/// Bytes this rank's weights take: its share of the cut matrices, plus the bf16
/// embedding every rank holds whole.
///
/// Upstream: `tp2.zig:23  fn share`.
#[must_use]
pub fn share(total: u64, whole: u64, world: usize) -> u64 {
    if total < whole {
        return total;
    }
    (total - whole) / world as u64 + whole
}

/// What has been validated: sm_121 (GB10) at exactly two ranks; every other SM
/// or rank count is refused by name.
///
/// Upstream: `tp2_forward.zig:32  pub fn admit`.
///
/// # Errors
/// [`TpError`] naming the refusal.
pub fn admit(sm: Option<u32>, world: usize, rank: usize) -> Result<(), TpError> {
    if sm.is_some_and(|sm| sm != 121) {
        return Err(TpError::RicursiveRequiresSm121);
    }
    if world != 2 {
        return Err(TpError::RicursiveNeedsTwoRanks);
    }
    if rank >= world {
        return Err(TpError::RicursiveRankPastWorld);
    }
    Ok(())
}

/// Both ranks' hello words, which each rank checks alike: a hello from each,
/// with the same slots and context.
///
/// Upstream: `tp2_forward.zig:39  pub fn agree`.
///
/// # Errors
/// [`TpError::RicursiveRanksDisagree`] on any mismatch.
pub fn agree(both: [Header; 2]) -> Result<(), TpError> {
    for h in both {
        if h.op != Op::Hello as i32 || h.n != both[0].n || h.p0 != both[0].p0 {
            return Err(TpError::RicursiveRanksDisagree);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tp2.zig:41  test "ricursive weight share: the cut part halves, the embedding stays whole"`.
    #[test]
    fn ricursive_weight_share_the_cut_part_halves_the_embedding_stays_whole() {
        assert_eq!(share(1000, 2000, 2), 1000);
        assert_eq!(share(1000, 200, 2), 600);
    }

    /// Upstream: `tp2.zig:46  test "ricursive two-rank admission: sm_121 at exactly two ranks"`.
    #[test]
    fn ricursive_two_rank_admission_sm_121_at_exactly_two_ranks() {
        admit(Some(121), 2, 0).unwrap();
        admit(Some(121), 2, 1).unwrap();
        for sm in [80u32, 86, 89, 90, 100, 120] {
            assert_eq!(
                admit(Some(sm), 2, 0),
                Err(TpError::RicursiveRequiresSm121)
            );
        }
        for w in [0usize, 1, 3, 4, 8] {
            assert_eq!(
                admit(Some(121), w, 0),
                Err(TpError::RicursiveNeedsTwoRanks)
            );
        }
        assert_eq!(
            admit(Some(121), 2, 2),
            Err(TpError::RicursiveRankPastWorld)
        );
        admit(None, 2, 1).unwrap();
        assert_eq!(admit(None, 1, 0), Err(TpError::RicursiveNeedsTwoRanks));
    }

    /// Upstream: `tp2.zig:56  test "ricursive hello: both ranks refuse unless each sent a hello with the same slots and context"`.
    #[test]
    fn ricursive_hello_both_ranks_refuse_unless_each_sent_a_hello_with_the_same_slots_and_context() {
        let h = Header {
            op: Op::Hello as i32,
            n: 2,
            p0: 4096,
        };
        agree([h, h]).unwrap();
        for x in [
            Header { n: 3, ..h },
            Header { p0: 8192, ..h },
            Header { op: 0, ..h },
        ] {
            assert_eq!(agree([h, x]), Err(TpError::RicursiveRanksDisagree));
            assert_eq!(agree([x, h]), Err(TpError::RicursiveRanksDisagree));
        }
    }

    /// Port-added: `tp2_forward.zig:181` cache bytes for the qualified release
    /// at the default context and slots.
    #[test]
    fn port_added_tp2_cache_bytes_and_load_admission() {
        let c = crate::config::parse(crate::config::FIXTURE).unwrap();
        let hk = c.kv_heads / 2;
        let one = cache_bytes(&c, hk, 32768, 1);
        let mut want: u64 = 0;
        for i in 0..c.layers {
            let span = if c.global[i] {
                32768 + MAX_ROWS
            } else {
                c.window + MAX_ROWS
            };
            want += 2 * span as u64 * hk as u64 * crate::config::HEAD_DIM as u64 * 2;
        }
        assert_eq!(one, want);
        assert_eq!(cache_bytes(&c, hk, 32768, 2), 2 * one);
        assert_eq!(load_check(&c, 4096, 1, 2), Ok(()));
        assert_eq!(load_check(&c, 0, 1, 2), Err(TpError::RicursiveContext));
        assert_eq!(
            load_check(&c, i32::MAX as usize, 1, 2),
            Err(TpError::RicursiveContext)
        );
        assert_eq!(load_check(&c, 4096, 0, 2), Err(TpError::RicursiveSlots));
        assert_eq!(load_check(&c, 4096, 17, 2), Err(TpError::RicursiveSlots));
        assert_eq!(load_check(&c, 4096, 1, 3), Err(TpError::RicursiveCut));
        assert_eq!(set_taps_check(&c, &[0, 4, 8]), Ok(()));
        assert_eq!(set_taps_check(&c, &[]), Err(TpError::RicursiveTaps));
        assert_eq!(
            set_taps_check(&c, &[0; MAX_TAPS + 1]),
            Err(TpError::RicursiveTaps)
        );
        assert_eq!(
            set_taps_check(&c, &[c.layers as u32]),
            Err(TpError::RicursiveTaps)
        );
    }

    /// Port-added: `tp2_forward.zig:296`/`:330`/`:339` forward/prompt/decode
    /// row validation.
    #[test]
    fn port_added_tp2_forward_prompt_and_decode_bounds() {
        assert_eq!(forward_check(4, 0, 1, 4 * 10, 10, 64), Ok(()));
        assert_eq!(forward_check(4, 0, 1, 10, 10, 64), Ok(()));
        assert_eq!(
            forward_check(4, 0, 0, 40, 10, 64),
            Err(TpError::RicursiveRows)
        );
        assert_eq!(
            forward_check(4, 0, MAX_ROWS + 1, 40, 10, 64),
            Err(TpError::RicursiveRows)
        );
        assert_eq!(
            forward_check(4, 62, 1, 40, 10, 64),
            Err(TpError::RicursiveRows)
        );
        assert_eq!(
            forward_check(4, 0, 1, 41, 10, 64),
            Err(TpError::RicursiveRows)
        );
        assert_eq!(prompt_check(0, 4, 0, 1, 64), Ok(()));
        assert_eq!(prompt_check(0, 0, 0, 1, 64), Err(TpError::RicursiveRows));
        assert_eq!(prompt_check(1, 1, 0, 1, 64), Err(TpError::RicursiveRows));
        assert_eq!(prompt_check(0, 4, 62, 1, 64), Err(TpError::RicursiveRows));
        let e = Entry {
            slot: 0,
            p0: 0,
            tokens: 4,
        };
        assert_eq!(decode_check(&[e], 1, 64), Ok(()));
        assert_eq!(decode_check(&[], 1, 64), Err(TpError::RicursiveRows));
        assert_eq!(
            decode_check(&[Entry { slot: 1, ..e }], 1, 64),
            Err(TpError::RicursiveRows)
        );
        assert_eq!(
            decode_check(&[Entry { tokens: 0, ..e }], 1, 64),
            Err(TpError::RicursiveRows)
        );
        assert_eq!(
            decode_check(&[Entry { tokens: 17, ..e }], 1, 64),
            Err(TpError::RicursiveRows)
        );
        assert_eq!(
            decode_check(
                &[Entry {
                    p0: 64 + TREE_ROWS,
                    ..e
                }],
                1,
                64
            ),
            Err(TpError::RicursiveRows)
        );
    }
}
