//! Deterministic parallel dispatch on top of `fast_bpe` for large prompts and
//! multi-segment chats.
//!
//! Port of `zig/src/core/tokenizer/fast_bpe_parallel.zig` (338 lines).
//! Adaptations (labelled where used):
//! - Zig's `LockedAllocator` serialized worker allocations for callers with a
//!   non-thread-safe allocator (an arena). Rust's global allocator is always
//!   thread-safe and each worker owns its output `Vec`, so there is no
//!   allocator wrapper; deterministic output is preserved by joining workers
//!   in job order and concatenating their token vectors in that same order.
//! - Fallible allocations become plain `Vec` growth.
//! - Parallel jobs run through `std::thread::scope`, one scoped thread per job
//!   beyond job 0 (job 0 runs on the caller's thread, matching upstream).
//!   A failed OS spawn cannot be retried synchronously inside `scope`, so
//!   `scope.spawn` propagates a panic were thread creation to fail; normal
//!   runs never take that arm.
//! - `Segment` is re-exported from `fast_bpe`.

use std::thread;

use super::fast_bpe::{self, BpeModel, FastPath, Scratch};
use super::fast_split;

pub use super::fast_bpe::Segment;

/// Thread-dispatch thresholds for parallel ByteLevel-BPE encoding
/// (`fast_bpe_parallel.zig:12  pub const Config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub parallel_min_bytes: usize,
    pub parallel_max_threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        DEFAULT_CONFIG
    }
}

pub const DEFAULT_CONFIG: Config = Config {
    parallel_min_bytes: 64 * 1024,
    parallel_max_threads: 10,
};

const MAX_CUT_THREADS: usize = 30; // fits in a [32]usize cuts array with leading 0 and trailing text.len

fn choose_threads(cfg: Config, len: usize) -> usize {
    let min_b = cfg.parallel_min_bytes.max(1);
    if len < min_b.saturating_mul(2) || cfg.parallel_max_threads <= 1 {
        return 1;
    }
    let cpus = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let max_t = cfg
        .parallel_max_threads
        .min(cpus.max(1))
        .min(MAX_CUT_THREADS);
    max_t.min(len / min_b)
}

/// Runs each job's closure, executing job 0 on the caller's thread and jobs
/// `1..` on scoped threads, then appends every job's output in job order
/// (`fast_bpe_parallel.zig:107  fn runJobs`).
fn run_jobs<F>(jobs: &[F], out: &mut Vec<u32>)
where
    F: Fn() -> Vec<u32> + Sync,
{
    let results: Vec<Vec<u32>> = thread::scope(|scope| {
        let handles: Vec<_> = jobs[1..].iter().map(|job| scope.spawn(job)).collect();
        let mut results = Vec::with_capacity(jobs.len());
        results.push(jobs[0]());
        for handle in handles {
            results.push(handle.join().expect("fast_bpe worker panicked"));
        }
        results
    });
    let total: usize = results.iter().map(Vec::len).sum();
    out.reserve(total);
    for chunk in results {
        out.extend_from_slice(&chunk);
    }
}

fn encode_parallel_chunks(
    fast: &FastPath,
    model: &BpeModel,
    text: &[u8],
    cuts: &[usize],
    out: &mut Vec<u32>,
) {
    let jobs: Vec<_> = cuts
        .windows(2)
        .map(|window| {
            let slice = &text[window[0]..window[1]];
            move || {
                let mut local = Vec::new();
                fast_bpe::encode_slice(fast, model, slice, &mut local);
                local
            }
        })
        .collect();
    run_jobs(&jobs, out);
}

fn encode_parallel_spans(
    fast: &FastPath,
    model: &BpeModel,
    text: &[u8],
    n_threads: usize,
    out: &mut Vec<u32>,
) {
    let mut spans = Vec::with_capacity(text.len() / 4 + 16);
    let mut pos = 0usize;
    while let Some(sp) = fast_split::next(fast.split, text, &mut pos) {
        spans.push(sp);
    }
    let n = n_threads.min((spans.len() / 256).max(1));
    if n <= 1 {
        return fast_bpe::encode_spans(fast, model, text, &spans, out);
    }

    let per = spans.len() / n;
    let jobs: Vec<_> = (0..n)
        .map(|i| {
            let lo = i * per;
            let hi = if i + 1 == n {
                spans.len()
            } else {
                (i + 1) * per
            };
            let chunk = &spans[lo..hi];
            move || {
                let mut local = Vec::new();
                fast_bpe::encode_spans(fast, model, text, chunk, &mut local);
                local
            }
        })
        .collect();
    run_jobs(&jobs, out);
}

fn encode_parallel_segments(
    fast: &FastPath,
    model: &BpeModel,
    text: &[u8],
    segs: &[Segment],
    total_bytes: usize,
    n_threads: usize,
    out: &mut Vec<u32>,
) {
    let target = (total_bytes / n_threads).max(1);
    let mut bounds: Vec<(usize, usize)> = Vec::with_capacity(n_threads);
    let mut acc = 0usize;
    let mut start = 0usize;
    let mut count = 0usize;
    for (idx, seg) in segs.iter().enumerate() {
        acc += if seg.id.is_some() {
            0
        } else {
            seg.end - seg.start
        };
        let remaining = segs.len() - (idx + 1);
        if count + 1 < n_threads && acc >= target && remaining >= n_threads - (count + 1) {
            bounds.push((start, idx + 1));
            count += 1;
            start = idx + 1;
            acc = 0;
        }
    }
    bounds.push((start, segs.len()));
    count += 1;
    if count <= 1 {
        return fast_bpe::encode_segments_serial(fast, model, text, segs, out);
    }
    let jobs: Vec<_> = bounds
        .iter()
        .map(|&(lo, hi)| {
            let chunk = &segs[lo..hi];
            move || {
                let mut local = Vec::new();
                fast_bpe::encode_segments_serial(fast, model, text, chunk, &mut local);
                local
            }
        })
        .collect();
    run_jobs(&jobs, out);
}

/// Encodes already-split added/text segments using default parallel thresholds
/// (`fast_bpe_parallel.zig:227  pub fn encodeSegments`).
pub fn encode_segments(
    fast: &FastPath,
    model: &BpeModel,
    text: &[u8],
    segs: &[Segment],
    out: &mut Vec<u32>,
) {
    encode_segments_with_config(fast, model, text, segs, out, DEFAULT_CONFIG);
}

/// Encodes already-split added/text segments with caller-supplied parallel
/// thresholds (`fast_bpe_parallel.zig:241  pub fn encodeSegmentsWithConfig`).
pub fn encode_segments_with_config(
    fast: &FastPath,
    model: &BpeModel,
    text: &[u8],
    segs: &[Segment],
    out: &mut Vec<u32>,
    cfg: Config,
) {
    let mut total_bytes = 0usize;
    let mut max_seg = 0usize;
    let mut text_segs = 0usize;
    for seg in segs {
        if seg.id.is_none() && seg.end > seg.start {
            let len = seg.end - seg.start;
            total_bytes += len;
            max_seg = max_seg.max(len);
            text_segs += 1;
        }
    }
    let n_threads = choose_threads(cfg, total_bytes);
    if n_threads <= 1 {
        return fast_bpe::encode_segments_serial(fast, model, text, segs, out);
    }
    if text_segs >= n_threads * 2 && max_seg <= total_bytes / (n_threads / 2).max(2) {
        return encode_parallel_segments(fast, model, text, segs, total_bytes, n_threads, out);
    }
    let mut s = Scratch::new();
    for seg in segs {
        if let Some(id) = seg.id {
            out.push(id);
            continue;
        }
        if seg.end == seg.start {
            continue;
        }
        let slice = &text[seg.start..seg.end];
        if choose_threads(cfg, slice.len()) > 1 {
            encode_with_config(fast, model, slice, out, cfg);
        } else {
            let mut pos = 0usize;
            while let Some(sp) = fast_split::next(fast.split, slice, &mut pos) {
                fast_bpe::encode_piece(
                    fast,
                    model,
                    &mut s,
                    text,
                    [seg.start + sp[0], seg.start + sp[1]],
                    out,
                );
            }
        }
    }
}

/// Encodes `text` using the fast ByteLevel BPE path with default parallel
/// thresholds (`fast_bpe_parallel.zig:289  pub fn encode`).
pub fn encode(fast: &FastPath, model: &BpeModel, text: &[u8], out: &mut Vec<u32>) {
    encode_with_config(fast, model, text, out, DEFAULT_CONFIG);
}

/// Encodes `text` using the fast ByteLevel BPE path and caller-supplied
/// parallel thresholds (`fast_bpe_parallel.zig:302  pub fn encodeWithConfig`).
pub fn encode_with_config(
    fast: &FastPath,
    model: &BpeModel,
    text: &[u8],
    out: &mut Vec<u32>,
    cfg: Config,
) {
    if text.is_empty() {
        return;
    }
    let n_threads = choose_threads(cfg, text.len());
    if n_threads <= 1 {
        return fast_bpe::encode_slice(fast, model, text, out);
    }

    let mut cuts_buf = [0usize; MAX_CUT_THREADS + 2];
    let mut count = 1usize;
    cuts_buf[0] = 0;
    let mut prev = 0usize;
    let step = text.len() / n_threads;
    for i in 1..n_threads {
        let target = i * step;
        let margin = step / 4;
        let lo = (prev + 1).max(target.saturating_sub(margin));
        let hi = (text.len() - 1).min(target.saturating_add(margin));
        if let Some(cut) = fast_split::find_safe_cut(fast.split, text, target, lo, hi) {
            cuts_buf[count] = cut;
            count += 1;
            prev = cut;
        }
    }
    cuts_buf[count] = text.len();
    count += 1;
    if count >= 3 {
        encode_parallel_chunks(fast, model, text, &cuts_buf[..count], out);
    } else {
        encode_parallel_spans(fast, model, text, n_threads, out);
    }
}
