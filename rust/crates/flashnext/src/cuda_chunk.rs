//! Prompt rows a pass: `TF_FLASHNEXT_CHUNK` while another stream decodes,
//! `TF_FLASHNEXT_CHUNK_SOLO` when none does.
//!
//! Port of `zig/src/families/flashnext/cuda_chunk.zig` (80 lines). The chunk
//! constants come from the unported batch state (`cuda_batch_state.zig:57`
//! and `:59`, re-exported by `cuda_batch.zig:53-54`), and the solo/pass rules
//! reuse `tensorfold_lanes::solo_chunk`.

use std::collections::HashMap;

use tensorfold_core::environment_read;
use tensorfold_lanes::solo_chunk;

/// The busy pass's default rows (`cuda_batch_state.zig:57`).
pub const DEFAULT_CHUNK: usize = 3072;
/// The widest measured pass (`cuda_batch_state.zig:59`).
pub const MAX_CHUNK: usize = 16_384;

/// The chunk setting's refusal (`cuda_chunk.zig:8  error.BadChunk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkError {
    BadChunk,
}

impl std::fmt::Display for ChunkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadChunk")
    }
}

impl std::error::Error for ChunkError {}

/// `TF_FLASHNEXT_CHUNK`'s rows a pass: unset or blank is the default; 1 to
/// `max_chunk`, the rest refused.
///
/// Upstream: `cuda_chunk.zig:7  pub fn parseChunk`.
///
/// # Errors
/// [`ChunkError::BadChunk`] for text the environment row refuses.
pub fn parse_chunk(v: Option<&str>) -> Result<usize, ChunkError> {
    environment_read::value::<usize>("TF_FLASHNEXT_CHUNK", v, DEFAULT_CHUNK)
        .map_err(|_| ChunkError::BadChunk)
}

/// Upstream: `cuda_chunk.zig:11  pub fn chunkRows`.
///
/// # Errors
/// [`ChunkError::BadChunk`] for a refused process value.
pub fn chunk_rows() -> Result<usize, ChunkError> {
    parse_chunk(environment_read::raw_text("TF_FLASHNEXT_CHUNK").as_deref())
}

/// A pass's rows on a server of one stream: no request waits on a pass there,
/// and this takes most of 16,384's gain.
///
/// Upstream: `cuda_chunk.zig:16  pub const lone_rows`.
pub const LONE_ROWS: usize = 8192;

/// `TF_FLASHNEXT_CHUNK_SOLO`'s rows: unset or blank, `lone_rows` when `lone`,
/// else `busy` (off); below `busy`, refused.
///
/// Upstream: `cuda_chunk.zig:19  pub fn parseSolo`.
///
/// # Errors
/// [`ChunkError::BadChunk`] for text the environment row or solo rule refuses.
pub fn parse_solo(v: Option<&str>, busy: usize, lone: bool) -> Result<usize, ChunkError> {
    let set = environment_read::parse("TF_FLASHNEXT_CHUNK_SOLO", v)
        .map_err(|_| ChunkError::BadChunk)?;
    let Some(set) = set else {
        return Ok(if lone { busy.max(LONE_ROWS) } else { busy });
    };
    match solo_chunk::parse(
        v,
        solo_chunk::Limits {
            busy,
            most: MAX_CHUNK,
            grid: 1,
        },
    ) {
        Ok(n) => Ok(n),
        Err(_) => {
            // a value below the busy chunk is the usual mistake, so it is
            // named before the plain refusal
            if !cfg!(test) && set < busy as u64 {
                eprintln!(
                    "TF_FLASHNEXT_CHUNK_SOLO=\"{}\": expected at least TF_FLASHNEXT_CHUNK ({})",
                    v.unwrap_or(""),
                    busy
                );
            }
            Err(ChunkError::BadChunk)
        }
    }
}

/// Upstream: `cuda_chunk.zig:29  pub fn soloRows`.
///
/// # Errors
/// [`ChunkError::BadChunk`] for a refused process value.
pub fn solo_rows(busy: usize, lone: bool) -> Result<usize, ChunkError> {
    parse_solo(
        environment_read::raw_text("TF_FLASHNEXT_CHUNK_SOLO").as_deref(),
        busy,
        lone,
    )
}

/// The rows the pass of stream `own` takes when it starts:
/// `lanes.solo_chunk`'s rule on the lanes' `filled`.
///
/// Upstream: `cuda_chunk.zig:34  pub fn passRows`.
pub fn pass_rows<K, V>(
    lanes: &HashMap<K, V>,
    own: &K,
    filled: impl Fn(&V) -> Option<usize>,
    solo: usize,
    busy: usize,
) -> usize
where
    K: Eq + std::hash::Hash,
{
    solo_chunk::pass_rows(lanes, own, filled, solo, busy)
}

/// Rows from which a read-out takes the tiles (`TF_FLASHNEXT_READOUT_ROWS`,
/// default 64, 0 never), read once at load.
///
/// Upstream: `cuda_chunk.zig:39  pub fn readoutTileRows`.
#[must_use]
pub fn readout_tile_rows() -> usize {
    // the startup check refused every malformed value already, so a plain
    // default stands here
    let r = environment_read::read::<usize>("TF_FLASHNEXT_READOUT_ROWS", 64).unwrap_or(64);
    if r == 0 {
        usize::MAX
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_chunk.zig:45`: TF_FLASHNEXT_CHUNK takes 1 to the largest
    /// measured pass and refuses the rest.
    #[test]
    fn flashnext_chunk_takes_1_to_the_largest_measured_pass_and_refuses_the_rest() {
        assert_eq!(Ok(DEFAULT_CHUNK), parse_chunk(None));
        assert_eq!(Ok(DEFAULT_CHUNK), parse_chunk(Some("")));
        assert_eq!(Ok(1536), parse_chunk(Some("1536")));
        assert_eq!(Ok(4096), parse_chunk(Some("4096")));
        assert_eq!(Ok(MAX_CHUNK), parse_chunk(Some("16384")));
        for bad in ["0", "16385", "-1", "4k"] {
            assert_eq!(Err(ChunkError::BadChunk), parse_chunk(Some(bad)));
        }
    }

    /// Mirrors `cuda_chunk.zig:54`: TF_FLASHNEXT_CHUNK_SOLO is off unset,
    /// takes the busy chunk to the largest pass and refuses the rest.
    #[test]
    fn flashnext_chunk_solo_is_off_unset_and_takes_busy_to_max() {
        assert_eq!(Ok(1536), parse_solo(None, 1536, false));
        assert_eq!(Ok(1536), parse_solo(Some(""), 1536, false));
        assert_eq!(Ok(8192), parse_solo(Some("8192"), 1536, false));
        assert_eq!(Ok(1536), parse_solo(Some("1536"), 1536, false));
        for bad in ["1024", "0", "16385", "8k"] {
            assert_eq!(
                Err(ChunkError::BadChunk),
                parse_solo(Some(bad), 1536, false)
            );
        }
    }

    /// Mirrors `cuda_chunk.zig:62`: a server of one stream takes the larger
    /// pass unless the variable or a larger busy chunk says otherwise.
    #[test]
    fn a_server_of_one_stream_takes_the_larger_pass() {
        assert_eq!(Ok(LONE_ROWS), parse_solo(None, 1536, true));
        assert_eq!(Ok(8192), parse_solo(Some(""), 1536, true));
        assert_eq!(Ok(1536), parse_solo(Some("1536"), 1536, true));
        assert_eq!(Ok(16384), parse_solo(None, 16384, true));
    }

    /// Mirrors `cuda_chunk.zig:69`: a pass takes the solo rows unless another
    /// lane decodes; prompts still filling do not count.
    #[test]
    fn a_pass_takes_the_solo_rows_unless_another_lane_decodes() {
        #[derive(Clone, Copy)]
        struct L {
            filled: Option<usize>,
        }
        let mut m: HashMap<u32, L> = HashMap::new();
        m.insert(0, L { filled: Some(0) });
        assert_eq!(8192, pass_rows(&m, &0, |l| l.filled, 8192, 1536));
        m.insert(1, L { filled: Some(3072) });
        assert_eq!(8192, pass_rows(&m, &0, |l| l.filled, 8192, 1536));
        m.get_mut(&1).expect("lane 1").filled = None;
        assert_eq!(1536, pass_rows(&m, &0, |l| l.filled, 8192, 1536));
        assert_eq!(1536, pass_rows(&m, &0, |l| l.filled, 1536, 1536));
    }
}
