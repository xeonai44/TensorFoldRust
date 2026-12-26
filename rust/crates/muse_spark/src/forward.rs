//! Muse Spark's decode forward host pieces: key buckets and chunk widths, ring
//! sizing, row staging checks, cache lists and head-slice placement.
//!
//! Port of the host half of `zig/src/families/muse_spark/forward.zig`
//! (`CK`, `DECODE_ROWS`, `NORM_THREADS`, `BUCKET`, `MAX_GRAPH_ROWS`,
//! `MAX_CHUNKS`, `GRAPH_BUCKET`, `bucketOf`, `chunkKeys`, `multi_k2s`,
//! `rowChunks`, `Row`, `ringSize`, `Model.stage` validation, `embedSrc`,
//! `Model.heads`, `Model.cacheLists`). The CUDA model, buffer allocation,
//! kernel launches, graph capture and embedding upload need a driver and are
//! not part of this slice.

/// Keys an attention chunk.
pub const CK: usize = 256;
/// The EXL3 GEMV's row limit.
pub const DECODE_ROWS: usize = 128;
pub const NORM_THREADS: u32 = 1024;
/// Graphs: the smallest key bucket (full layers read bucket / CK chunks).
pub const BUCKET: usize = 4096;
/// Wider windows (prompt chunks) run eagerly.
pub const MAX_GRAPH_ROWS: usize = 32;
/// Full layers' key chunks at most: chunks grow past CK keys with the context.
pub const MAX_CHUNKS: usize = 64;
/// Graphs key windows under this bucket at it (at most the context): one graph
/// a width, the same bits.
pub const GRAPH_BUCKET: usize = 1 << 20;

/// `linear_multi.cu`'s instantiations (EXL3 bits a weight; mul1 codebook, 4 warps).
pub const MULTI_K2S: [u32; 6] = [2, 3, 4, 5, 6, 8];

fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

/// The key bucket of a window ending at `end - 1`: a power of two from
/// `BUCKET`, at most the context (CK-rounded).
///
/// Upstream: `forward.zig:23  pub fn bucketOf`.
#[must_use]
pub fn bucket_of(context: usize, end: usize) -> usize {
    let full = context.div_ceil(CK) * CK;
    // Zig's `ceilPowerOfTwo(end) catch unreachable`; an overflowing end cannot
    // be a real window and clamps to the context.
    let pow = end.checked_next_power_of_two().unwrap_or(usize::MAX);
    full.min(BUCKET.max(pow))
}

/// Keys a full layer's chunk holds for a bucket: CK, or bucket / MAX_CHUNKS
/// rounded up to CK past 16K keys.
///
/// Upstream: `forward.zig:29  pub fn chunkKeys`.
#[must_use]
pub fn chunk_keys(bucket: usize) -> usize {
    let per = bucket.div_ceil(MAX_CHUNKS);
    CK.max(align_up(per, CK))
}

/// Key chunks a full layer's row at position `pos` reads eagerly (its own
/// chunk width).
///
/// Upstream: `forward.zig:37  pub fn rowChunks`.
#[must_use]
pub fn row_chunks(context: usize, pos: usize) -> usize {
    pos / chunk_keys(bucket_of(context, pos + 1)) + 1
}

/// One decode row: a stream's cache slot, its position, its input token.
///
/// Upstream: `forward.zig:42  pub const Row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub slot: u32,
    pub pos: u32,
    pub token: i64,
}

/// Sliding cache rows a slot keeps: the window, the row itself and a window's
/// other rows of the same slot.
///
/// Upstream: `forward.zig:45  pub fn ringSize`.
#[must_use]
pub fn ring_size(window: usize, rows: usize) -> usize {
    align_up(window + 1 + rows, 64)
}

/// Why `stage` refuses a window (forward.zig:313-327).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardError {
    WindowTooWide,
    BadSlot,
    PastContext,
    BadToken,
    RingOverrun,
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ForwardError {}

/// The host half of `Model.stage`: the window's size, slots, positions, tokens
/// and per-slot ring capacity. Upload and embedding copies need the driver.
///
/// Upstream: `forward.zig:312  pub fn stage`.
///
/// # Errors
/// [`ForwardError`] naming the refusal.
pub fn validate_stage(
    row_cap: usize,
    context: usize,
    slots: usize,
    ring: usize,
    window: usize,
    vocab: usize,
    rows: &[Row],
) -> Result<(), ForwardError> {
    if rows.is_empty() || rows.len() > row_cap {
        return Err(ForwardError::WindowTooWide);
    }
    let mut per = vec![0usize; slots];
    for r in rows {
        if r.slot as usize >= slots {
            return Err(ForwardError::BadSlot);
        }
        if r.pos as usize >= context {
            return Err(ForwardError::PastContext);
        }
        if r.token < 0 || r.token as usize >= vocab {
            return Err(ForwardError::BadToken);
        }
        per[r.slot as usize] += 1;
    }
    for c in per {
        if c + window + 1 > ring {
            return Err(ForwardError::RingOverrun);
        }
    }
    Ok(())
}

/// The embedding launch's (table, ids): the staged rows and iota (the table
/// stays on the host).
///
/// Upstream: `forward.zig:345  pub fn embedSrc`.
#[must_use]
pub fn embed_src(erow: u64, iota: u64) -> [u64; 2] {
    [erow, iota]
}

/// Where the rows' head slices are: rank 0's `[n, w0]`, rank 1's `[n, w1]`
/// offset in elements, `w0`, `w1`.
///
/// Upstream: `forward.zig:447  fn heads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heads {
    pub base: u64,
    pub part: usize,
    pub w0: usize,
    pub w1: usize,
}

/// Head-slice placement with or without a TP all-gather.
///
/// Upstream: `forward.zig:447  fn heads`.
#[must_use]
pub fn heads(
    comm: bool,
    head_base: u64,
    recv_base: u64,
    head_n: usize,
    head_stride: usize,
    head_rows: usize,
    n: usize,
) -> Heads {
    if !comm {
        return Heads {
            base: head_base,
            part: 0,
            w0: head_n,
            w1: 0,
        };
    }
    Heads {
        base: recv_base,
        part: n * head_stride,
        w0: head_stride,
        w1: head_rows - head_stride,
    }
}

/// fp16 K/V cache lists, one address per layer.
///
/// Upstream: `forward.zig:136  const CacheLists`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheLists {
    pub kc: Vec<u64>,
    pub vc: Vec<u64>,
}

/// One address per layer for keys and values; a refused second list drops the
/// first (safe owned `Vec`).
///
/// Upstream: `forward.zig:138  fn cacheLists`.
///
/// # Errors
/// [`TryReserveError`] when either list cannot be allocated.
pub fn cache_lists(layers: usize) -> Result<CacheLists, std::collections::TryReserveError> {
    let mut kc = Vec::new();
    kc.try_reserve_exact(layers)?;
    kc.resize(layers, 0);
    let mut vc = Vec::new();
    vc.try_reserve_exact(layers)?;
    vc.resize(layers, 0);
    Ok(CacheLists { kc, vc })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `forward.zig:485  test "chunks stay at 64 or fewer, and at CK keys up to 16K"`.
    #[test]
    fn chunks_stay_at_64_or_fewer_and_at_ck_keys_up_to_16k() {
        assert_eq!(bucket_of(4096, 2615), 4096);
        assert_eq!(chunk_keys(4096), 256);
        assert_eq!(chunk_keys(16384), 256);
        assert_eq!(chunk_keys(32768), 512);
        assert_eq!(chunk_keys(131072), 2048);
        assert_eq!(bucket_of(40960, 40000), 40960);
        assert!((40960 + chunk_keys(40960) - 1) / chunk_keys(40960) <= MAX_CHUNKS);
    }

    /// Upstream: `forward.zig:495  test "ring"`.
    #[test]
    fn ring() {
        assert_eq!(ring_size(2047, 128), 2176);
        assert_eq!(ring_size(2047, 1), 2112);
    }

    /// Upstream: `forward.zig:500  test "Muse Spark host cache lists: a refused second list frees the first"`.
    /// Adaptation: owned `Vec`s make the FailingAllocator balance implicit; an
    /// unrepresentable length refuses allocation at either list.
    #[test]
    fn muse_spark_host_cache_lists_a_refused_second_list_frees_the_first() {
        fn lists(
            kc_len: usize,
            vc_len: usize,
        ) -> Result<CacheLists, std::collections::TryReserveError> {
            let mut kc = Vec::new();
            kc.try_reserve_exact(kc_len)?;
            kc.resize(kc_len, 0);
            let mut vc = Vec::new();
            vc.try_reserve_exact(vc_len)?;
            vc.resize(vc_len, 0);
            Ok(CacheLists { kc, vc })
        }
        for fail_at in 0..2 {
            let r = lists(
                if fail_at == 0 { usize::MAX } else { 4 },
                if fail_at == 1 { usize::MAX } else { 4 },
            );
            assert!(r.is_err());
        }
        let got = cache_lists(4).unwrap();
        assert_eq!(got.kc.len(), 4);
        assert_eq!(got.vc.len(), 4);
    }

    /// Port-added: row staging checks and head-slice placement follow the
    /// forward's host rules.
    #[test]
    fn port_added_stage_validation_and_head_slices() {
        let rows = [
            Row {
                slot: 0,
                pos: 3,
                token: 7,
            },
            Row {
                slot: 1,
                pos: 4,
                token: 8,
            },
        ];
        assert_eq!(
            validate_stage(128, 4096, 2, ring_size(2047, 128), 2047, 100, &rows),
            Ok(())
        );
        assert_eq!(
            validate_stage(1, 4096, 2, 2176, 2047, 100, &rows),
            Err(ForwardError::WindowTooWide)
        );
        let bad = [Row {
            slot: 2,
            ..rows[0]
        }];
        assert_eq!(
            validate_stage(128, 4096, 2, 2176, 2047, 100, &bad),
            Err(ForwardError::BadSlot)
        );
        let past = [Row {
            pos: 4096,
            ..rows[0]
        }];
        assert_eq!(
            validate_stage(128, 4096, 2, 2176, 2047, 100, &past),
            Err(ForwardError::PastContext)
        );
        let tok = [Row {
            token: -1,
            ..rows[0]
        }];
        assert_eq!(
            validate_stage(128, 4096, 2, 2176, 2047, 100, &tok),
            Err(ForwardError::BadToken)
        );
        assert_eq!(embed_src(0x100, 0x200), [0x100, 0x200]);
        assert_eq!(
            heads(false, 0x10, 0x20, 8, 16, 24, 4),
            Heads {
                base: 0x10,
                part: 0,
                w0: 8,
                w1: 0
            }
        );
        assert_eq!(
            heads(true, 0x10, 0x20, 8, 16, 24, 4),
            Heads {
                base: 0x20,
                part: 64,
                w0: 16,
                w1: 8
            }
        );
        assert_eq!(row_chunks(131072, 0), 1);
        assert!(row_chunks(131072, 4096) >= 1);
        assert_eq!(MULTI_K2S, [2, 3, 4, 5, 6, 8]);
    }
}
