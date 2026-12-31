//! Qwen3 dense CUDA host planning: the pass scratch layout and addresses,
//! the splice cut, the resumed/headed pass admission, the attention/row
//! geometry limits, the batch gate and the cuBLASLt one-K-order rule.
//!
//! Port of the host subset of `zig/src/families/qwen3/cuda/{lm,engine,store,gemm}.zig`
//! (and its inline walks). Device buffers, uploads, kernels, cuBLASLt handles
//! and the `Lm`/`Engine` runners stay excluded.

use crate::config::Spec;

/// Inputs one pass pools at most (the embedding lane's default batch).
/// Upstream: `cuda/engine.zig:10  max_inputs`.
pub const MAX_INPUTS: usize = 128;
/// The least window the budget may shrink a load to.
/// Upstream: `cuda/engine.zig:12  least_window`.
pub const LEAST_WINDOW: usize = 2048;

/// Keys a partial attention chunk covers (`cuda/lm.zig:13  chunk_keys`).
pub const CHUNK_KEYS: usize = 512;
/// The most chunk blocks a row launches (`cuda/lm.zig:14  chunk_blocks`).
pub const CHUNK_BLOCKS: usize = 64;
/// Rows one attention launch takes (`cuda/lm.zig:17  attn_rows`).
pub const ATTN_ROWS: usize = 512;
/// Rows the cuBLASLt algorithm is asked at (`cuda/gemm.zig:9  reference_rows`).
pub const REFERENCE_ROWS: usize = 4096;
/// Workspace bytes a plan may ask for (`cuda/gemm.zig:12  workspace_bytes`).
pub const WORKSPACE_BYTES: usize = 32 << 20;

/// Bytes between two scratch sections (`cuda/store.zig:6  unit`).
pub const UNIT: usize = 256;

/// `n` bytes rounded up to the sections' `unit`.
///
/// Upstream: `cuda/store.zig:9  up`. Safe adaptation: an overflowing
/// round-up saturates (Zig's `alignForward` traps); scratch sizes for served
/// geometries stay far below the bound.
#[must_use]
pub fn up(n: usize) -> usize {
    align_up_to(n, UNIT)
}

fn align_up_to(n: usize, unit: usize) -> usize {
    n.checked_add(unit - 1)
        .map_or(usize::MAX, |v| v & !(unit - 1))
}

/// Align `window` up to whole attention chunks (`std.mem.alignForward(usize, window, chunk_keys)`
/// at `cuda/lm.zig:50`). Safe adaptation: saturates on overflow.
fn align_chunk(window: usize) -> usize {
    align_up_to(window, CHUNK_KEYS)
}

/// The pass's scratch in one block: each section's offset, `total` bytes, and
/// the addresses `at` makes of them.
///
/// Upstream: `cuda/lm.zig:32  pub const Scratch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub ids: usize,
    pub pos: usize,
    pub cos: usize,
    pub sin: usize,
    pub x: usize,
    pub normed: usize,
    pub attn: usize,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub kb: usize,
    pub gate: usize,
    pub up: usize,
    pub z: usize,
    pub kc: usize,
    pub vc: usize,
    pub po: usize,
    pub pm: usize,
    pub pl: usize,
    pub xs: usize,
    pub rows: usize,
    pub total: usize,
}

/// `n` bytes at the block's cursor, a section unit in (`cuda/lm.zig:238  cut`).
fn cut(cursor: &mut usize, n: usize) -> usize {
    *cursor = up(*cursor);
    let at = *cursor;
    *cursor = (*cursor).saturating_add(n);
    at
}

impl Scratch {
    /// The sections one pass over `window` tokens holds, pooling `inputs` rows at most.
    ///
    /// Upstream: `cuda/lm.zig:44  Scratch.of`.
    #[must_use]
    pub fn of(s: &Spec, window: usize, inputs: usize) -> Scratch {
        let cap = align_chunk(window);
        let hd = s.head_dim;
        let qw = s.heads * hd;
        let kvw = s.kv_heads * hd;
        let chunks = cap / CHUNK_KEYS;
        let mut cursor: usize = 0;
        let ids = cut(&mut cursor, 4 * window);
        let pos = cut(&mut cursor, 4 * cap);
        let cos = cut(&mut cursor, 4 * cap * hd);
        let sin = cut(&mut cursor, 4 * cap * hd);
        let x = cut(&mut cursor, 2 * window * s.hidden);
        let normed = cut(&mut cursor, 2 * window * s.hidden);
        let attn = cut(&mut cursor, 2 * window * qw);
        let q = cut(&mut cursor, 2 * window * qw);
        let k = cut(&mut cursor, 2 * window * kvw);
        let v = cut(&mut cursor, 2 * window * kvw);
        // a row block's k rows, then its v rows, as the kernel writes them beside the cache
        let kb = cut(&mut cursor, 4 * ATTN_ROWS * kvw);
        let gate = cut(&mut cursor, 2 * window * s.inter);
        let up_off = cut(&mut cursor, 2 * window * s.inter);
        let z = cut(&mut cursor, 2 * window * s.hidden);
        let kc = cut(&mut cursor, 2 * cap * kvw);
        let vc = cut(&mut cursor, 2 * cap * kvw);
        let po = cut(&mut cursor, 4 * ATTN_ROWS * chunks * s.heads * hd);
        let pm = cut(&mut cursor, 4 * ATTN_ROWS * chunks * s.heads);
        let pl = cut(&mut cursor, 4 * ATTN_ROWS * chunks * s.heads);
        let xs = cut(&mut cursor, 4 * ATTN_ROWS * qw / 64);
        let rows = cut(&mut cursor, 2 * inputs * s.hidden);
        Scratch {
            ids,
            pos,
            cos,
            sin,
            x,
            normed,
            attn,
            q,
            k,
            v,
            kb,
            gate,
            up: up_off,
            z,
            kc,
            vc,
            po,
            pm,
            pl,
            xs,
            rows,
            total: up(cursor),
        }
    }

    /// The block's addresses.
    ///
    /// Upstream: `cuda/lm.zig:82  Scratch.at`.
    #[must_use]
    pub fn at(&self, base: u64) -> Addrs {
        Addrs {
            ids: base + self.ids as u64,
            pos: base + self.pos as u64,
            cos: base + self.cos as u64,
            sin: base + self.sin as u64,
            x: base + self.x as u64,
            normed: base + self.normed as u64,
            attn: base + self.attn as u64,
            q: base + self.q as u64,
            k: base + self.k as u64,
            v: base + self.v as u64,
            kb: base + self.kb as u64,
            gate: base + self.gate as u64,
            up: base + self.up as u64,
            z: base + self.z as u64,
            kc: base + self.kc as u64,
            vc: base + self.vc as u64,
            po: base + self.po as u64,
            pm: base + self.pm as u64,
            pl: base + self.pl as u64,
            xs: base + self.xs as u64,
            rows: base + self.rows as u64,
        }
    }
}

/// The scratch block's addresses, in the sections' order.
///
/// Upstream: `cuda/lm.zig:90  pub const Addrs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Addrs {
    pub ids: u64,
    pub pos: u64,
    pub cos: u64,
    pub sin: u64,
    pub x: u64,
    pub normed: u64,
    pub attn: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub kb: u64,
    pub gate: u64,
    pub up: u64,
    pub z: u64,
    pub kc: u64,
    pub vc: u64,
    pub po: u64,
    pub pm: u64,
    pub pl: u64,
    pub xs: u64,
    pub rows: u64,
}

/// Rows that stand in for embedded ones: `n` rows of hidden at `ptr`, at positions [at, at + n).
///
/// Upstream: `cuda/lm.zig:246  pub const Splice`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Splice {
    pub ptr: u64,
    pub at: usize,
    pub n: usize,
}

/// A splice cut to one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Within {
    pub src: usize,
    pub dst: usize,
    pub len: usize,
}

impl Splice {
    /// The rows standing in a pass over positions [pos, pos + rows): row `src` on, `len` of them, from pass row `dst`.
    ///
    /// Upstream: `cuda/lm.zig:253  Splice.within`.
    #[must_use]
    pub fn within(self, pos: usize, rows: usize) -> Option<Within> {
        let lo = self.at.max(pos);
        let hi = (self.at + self.n).min(pos + rows);
        (lo < hi).then(|| Within {
            src: lo - self.at,
            dst: lo - pos,
            len: hi - lo,
        })
    }
}

/// Every layer's k and v caches of `cap` positions: layer i's at kc + i * stride.
///
/// Upstream: `cuda/lm.zig:263  pub const Cache`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cache {
    pub kc: u64,
    pub vc: u64,
    pub stride: usize,
}

/// The final norm over the pass's last `rows` rows, then the tied head's logits into `logits`.
///
/// Upstream: `cuda/lm.zig:266  pub const Head`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Head {
    pub rows: usize,
    pub logits: u64,
}

/// What a resumed or spliced pass adds; each field is read only when set.
///
/// Upstream: `cuda/lm.zig:275  pub const Extra`. Labelled adaptation: the
/// device `tap` callback is omitted (the host admission never reads it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extra {
    /// The `at` the input's rows stand from: the pass continues a `cache` holding [0, start), one input, no trunk.
    pub start: usize,
    pub cache: Option<Cache>,
    pub splice: Option<Splice>,
    pub head: Option<Head>,
}

/// Refusals of [`admit`]. Upstream: `error{InvalidBatch, ContextFull}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitError {
    InvalidBatch,
    ContextFull,
}

impl std::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AdmitError::InvalidBatch => "InvalidBatch",
            AdmitError::ContextFull => "ContextFull",
        })
    }
}

impl std::error::Error for AdmitError {}

/// Refuses a start or head on several inputs, a trunk or no caches, a head
/// over 0 or too many rows, positions past cap.
///
/// Upstream: `cuda/lm.zig:282  pub fn admit`.
///
/// # Errors
/// [`AdmitError::InvalidBatch`] / [`AdmitError::ContextFull`] in upstream's order.
pub fn admit(x: Extra, trunk: usize, ends: &[u32], cap: usize) -> Result<(), AdmitError> {
    let Some(&last) = ends.last() else {
        return Err(AdmitError::InvalidBatch);
    };
    let total = last as usize;
    if (x.start > 0 || x.head.is_some()) && (ends.len() != 1 || x.cache.is_none() || trunk > 0) {
        return Err(AdmitError::InvalidBatch);
    }
    if x.start.saturating_add(total) > cap {
        return Err(AdmitError::ContextFull);
    }
    if let Some(h) = x.head
        && (h.rows == 0 || h.rows > total)
    {
        return Err(AdmitError::InvalidBatch);
    }
    Ok(())
}

/// Which of the CUDA kernels' geometry limits a spec breaks.
///
/// Upstream: `cuda/lm.zig:249  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    Ok,
    Heads,
    Widths,
}

/// The attention takes head_dim 128 and whole groups of up to 16 q heads a
/// kv head; the row kernels, widths of 64s.
///
/// Upstream: `cuda/lm.zig:252  pub fn geometry`.
#[must_use]
pub fn geometry(spec: &Spec) -> Geometry {
    let grp = spec.heads.checked_div(spec.kv_heads).unwrap_or(0);
    if spec.head_dim != 128 || spec.kv_heads == 0 || spec.heads % spec.kv_heads != 0 || grp > 16 {
        return Geometry::Heads;
    }
    if spec.hidden % 64 != 0 || spec.inter % 64 != 0 {
        return Geometry::Widths;
    }
    Geometry::Ok
}

/// A pass's arguments before any upload: the trunk's tokens, then inputs
/// ending at strictly rising `ends` past it.
///
/// Upstream: `cuda/engine.zig:11  checkBatch`.
///
/// # Errors
/// `InvalidBatch` when any bound is violated (same order as upstream).
pub fn check_batch(
    tokens: &[u32],
    trunk: u32,
    ends: &[u32],
    out_len: usize,
    window: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(), crate::engine::Error> {
    let Some(&last) = ends.last() else {
        return Err(crate::engine::Error::InvalidBatch);
    };
    if tokens.is_empty()
        || tokens.len() > window
        || ends.is_empty()
        || ends.len() > MAX_INPUTS
        || last as usize != tokens.len()
        || out_len != ends.len() * hidden
    {
        return Err(crate::engine::Error::InvalidBatch);
    }
    let mut begin = trunk;
    for &x in ends {
        if x <= begin {
            return Err(crate::engine::Error::InvalidBatch);
        }
        begin = x;
    }
    if tokens.iter().any(|&t| t as usize >= vocab) {
        return Err(crate::engine::Error::InvalidBatch);
    }
    Ok(())
}

/// An algorithm's split-K factor and its reduction scheme.
///
/// Upstream: `cuda/gemm.zig:15  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmConfig {
    pub splitk: i32,
    pub scheme: i32,
}

/// The plan cache's key: an (n, k) alone, the row count set per call.
///
/// Upstream: `cuda/gemm.zig:18  pub fn key`.
#[must_use]
pub fn key(n: usize, k: usize) -> [u64; 2] {
    [n as u64, k as u64]
}

/// A layout's column count as cuBLASLt reads it: CUBLASLT_MATRIX_LAYOUT_COLS is a uint64_t.
///
/// Upstream: `cuda/gemm.zig:23  pub fn columns`.
#[must_use]
pub fn columns(rows: usize) -> u64 {
    rows as u64
}

/// Whether an algorithm keeps a row's K sums in one order: split-K 1, no
/// reduction scheme; null claims nothing.
///
/// Upstream: `cuda/gemm.zig:28  pub fn oneOrder`.
#[must_use]
pub fn one_order(x: GemmConfig) -> bool {
    x.splitk <= 1 && x.scheme == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec28() -> Spec {
        Spec {
            layers: 28,
            hidden: 4096,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 12288,
            vocab: 151669,
            eps: 1e-6,
            theta: 1e6,
            max_positions: 40960,
            tied: false,
        }
    }

    /// Mirrors `cuda/store.zig:45` — the sections sit a unit apart, so a
    /// shifted address stays 16-byte aligned.
    #[test]
    fn the_sections_sit_a_unit_apart_so_a_shifted_address_stays_16_byte_aligned() {
        assert_eq!(up(1), 256);
        assert_eq!(up(256), 256);
        assert_eq!(up(257), 512);
        assert_eq!(up(0), 0);
    }

    /// Mirrors `cuda/lm.zig:218` — admit: forward's call passes; a start or
    /// head needs one input, no trunk and its caches, and stays in them.
    #[test]
    fn admit_forward_passes_and_a_start_or_head_needs_one_input_no_trunk_and_caches() {
        let c = Cache {
            kc: 256,
            vc: 512,
            stride: 256,
        };
        assert_eq!(admit(Extra::default(), 0, &[3, 7], 512), Ok(()));
        assert_eq!(admit(Extra::default(), 2, &[3, 7], 512), Ok(()));
        let headed = Extra {
            start: 5,
            cache: Some(c),
            head: Some(Head { rows: 7, logits: 0 }),
            ..Extra::default()
        };
        assert_eq!(admit(headed, 0, &[7], 512), Ok(()));
        let bad = Err(AdmitError::InvalidBatch);
        assert_eq!(
            admit(
                Extra {
                    start: 5,
                    ..Extra::default()
                },
                0,
                &[7],
                512
            ),
            bad
        );
        assert_eq!(
            admit(
                Extra {
                    start: 5,
                    cache: Some(c),
                    ..Extra::default()
                },
                0,
                &[3, 7],
                512
            ),
            bad
        );
        assert_eq!(
            admit(
                Extra {
                    start: 5,
                    cache: Some(c),
                    ..Extra::default()
                },
                2,
                &[7],
                512
            ),
            bad
        );
        assert_eq!(
            admit(
                Extra {
                    cache: Some(c),
                    head: Some(Head { rows: 1, logits: 0 }),
                    ..Extra::default()
                },
                2,
                &[7],
                512
            ),
            bad
        );
        assert_eq!(
            admit(
                Extra {
                    head: Some(Head { rows: 1, logits: 0 }),
                    ..Extra::default()
                },
                0,
                &[7],
                512
            ),
            bad
        );
        assert_eq!(
            admit(
                Extra {
                    cache: Some(c),
                    head: Some(Head { rows: 8, logits: 0 }),
                    ..Extra::default()
                },
                0,
                &[7],
                512
            ),
            bad
        );
        assert_eq!(
            admit(
                Extra {
                    cache: Some(c),
                    head: Some(Head { rows: 0, logits: 0 }),
                    ..Extra::default()
                },
                0,
                &[7],
                512
            ),
            bad
        );
        assert_eq!(
            admit(
                Extra {
                    start: 506,
                    cache: Some(c),
                    ..Extra::default()
                },
                0,
                &[7],
                512
            ),
            Err(AdmitError::ContextFull)
        );
        assert_eq!(
            admit(
                Extra {
                    start: 505,
                    cache: Some(c),
                    ..Extra::default()
                },
                0,
                &[7],
                512
            ),
            Ok(())
        );
        // port-added: no ends at all refuses
        assert_eq!(admit(Extra::default(), 0, &[], 512), bad);
    }

    /// Mirrors `cuda/lm.zig:234` — a splice is cut to the pass: the rows
    /// inside its positions, none outside.
    #[test]
    fn a_splice_is_cut_to_the_pass_the_rows_inside_its_positions_none_outside() {
        let sp = Splice {
            ptr: 0,
            at: 3,
            n: 4,
        }; // positions 3..6
        let inside = sp.within(0, 10).unwrap();
        assert_eq!(inside.src, 0);
        assert_eq!(inside.dst, 3);
        assert_eq!(inside.len, 4);
        let tail = sp.within(5, 1).unwrap(); // a one-row pass at position 5: the splice's row 2
        assert_eq!(tail.src, 2);
        assert_eq!(tail.dst, 0);
        assert_eq!(tail.len, 1);
        assert!(sp.within(7, 3).is_none());
        assert!(sp.within(0, 3).is_none());
        // port-added: a pass ending inside the splice cuts its tail
        let head = sp.within(1, 3).unwrap(); // positions 1..4 intersect 3..6 -> 3..4
        assert_eq!(
            head,
            Within {
                src: 0,
                dst: 2,
                len: 1
            }
        );
    }

    /// Mirrors `cuda/lm.zig:259` — the geometry limits: the attention's head
    /// size and groups, and the row kernels' multiples of 64.
    #[test]
    fn the_geometry_limits_the_attentions_head_size_and_groups_and_rows_multiples_of_64() {
        let ok = spec28();
        assert_eq!(geometry(&ok), Geometry::Ok);
        let mut s = ok;
        s.head_dim = 64;
        assert_eq!(geometry(&s), Geometry::Heads);
        let mut s = ok;
        s.kv_heads = 0;
        assert_eq!(geometry(&s), Geometry::Heads);
        let mut s = ok;
        s.heads = 30;
        assert_eq!(geometry(&s), Geometry::Heads); // not a whole number of groups
        let mut s = ok;
        s.heads = 136;
        assert_eq!(geometry(&s), Geometry::Heads); // 17 q heads a kv head
        s.heads = 128;
        assert_eq!(geometry(&s), Geometry::Ok); // 16 is the most
        let mut s = ok;
        s.hidden = 4000;
        assert_eq!(geometry(&s), Geometry::Widths);
        let mut s = ok;
        s.inter = 12000;
        assert_eq!(geometry(&s), Geometry::Widths);
    }

    /// Mirrors `cuda/lm.zig:284` — the published Qwen3 sizes, embedding and
    /// reranker alike, are within the geometry limits.
    #[test]
    fn the_published_qwen3_sizes_embedding_and_reranker_alike_are_within_the_geometry_limits() {
        let sizes = [
            (1024usize, 3072usize, 16usize),
            (2560, 9728, 32),
            (4096, 12288, 32),
        ]; // hidden, inter, q heads
        for (hidden, inter, heads) in sizes {
            let spec = Spec {
                layers: 28,
                hidden,
                heads,
                kv_heads: 8,
                head_dim: 128,
                inter,
                vocab: 151669,
                eps: 1e-6,
                theta: 1e6,
                max_positions: 40960,
                tied: hidden < 4096,
            };
            assert_eq!(geometry(&spec), Geometry::Ok);
        }
    }

    /// Mirrors `cuda/gemm.zig:149` — an algorithm keeps one K order unless it
    /// splits K or reduces partials.
    #[test]
    fn an_algorithm_keeps_one_k_order_unless_it_splits_k_or_reduces_partials() {
        assert!(one_order(GemmConfig {
            splitk: 1,
            scheme: 0
        }));
        assert!(!one_order(GemmConfig {
            splitk: 4,
            scheme: 0
        }));
        assert!(!one_order(GemmConfig {
            splitk: 1,
            scheme: 3
        }));
        assert!(!one_order(GemmConfig {
            splitk: 2,
            scheme: 2
        }));
        assert_eq!(key(4096, 1024), [4096, 1024]);
        assert_eq!(columns(4096), 4096);
        assert_eq!(REFERENCE_ROWS, 4096);
        assert_eq!(WORKSPACE_BYTES, 32 << 20);
    }

    /// Mirrors `cuda/engine.zig:162` — the scratch the count reports is the
    /// block size, and its sections never share a unit.
    #[test]
    fn the_scratch_count_is_the_block_size_and_its_sections_never_share_a_unit() {
        let spec = Spec {
            layers: 1,
            hidden: 128,
            heads: 4,
            kv_heads: 2,
            head_dim: 128,
            inter: 256,
            vocab: 32,
            eps: 1e-6,
            theta: 1e6,
            max_positions: 4096,
            tied: false,
        };
        let sc = Scratch::of(&spec, 2048, 4);
        assert!(sc.total >= sc.rows + 2 * 4 * spec.hidden);
        assert!(
            sc.po < sc.pm
                && sc.pm < sc.pl
                && sc.pl < sc.xs
                && sc.xs < sc.rows
                && sc.rows < sc.total
        );
        assert_eq!(sc.ids % UNIT, 0);
        // two windows: the sections only grow
        let wide = Scratch::of(&spec, 4096, 4);
        assert!(wide.total > sc.total && wide.x > sc.x && wide.po > sc.po);
        // port-added: every section and total sit on a unit boundary, and
        // `at(base)` is each offset added to the base
        for off in [
            sc.ids, sc.pos, sc.cos, sc.sin, sc.x, sc.normed, sc.attn, sc.q, sc.k, sc.v, sc.kb,
            sc.gate, sc.up, sc.z, sc.kc, sc.vc, sc.po, sc.pm, sc.pl, sc.xs, sc.rows, sc.total,
        ] {
            assert_eq!(off % UNIT, 0);
        }
        let a = sc.at(0x1000);
        assert_eq!(a.ids, 0x1000 + sc.ids as u64);
        assert_eq!(a.rows, 0x1000 + sc.rows as u64);
        assert_eq!(a.attn, 0x1000 + sc.attn as u64);
        // the chunk alignment: a 2048-window holds 4 chunks, 2049 holds 5
        assert_eq!(sc.sin - sc.cos, 4 * 2048 * 128);
        let odd = Scratch::of(&spec, 2049, 4);
        assert_eq!(odd.sin - odd.cos, 4 * 2560 * 128);
        assert_eq!(odd.pos, up(4 * 2049));
    }

    /// Mirrors `cuda/engine.zig:29` — a pass's arguments are checked before
    /// any upload: the trunk, the ends, the window, the vocabulary and the rows.
    #[test]
    fn cuda_check_batch_checks_trunk_rising_ends_window_vocabulary_and_rows() {
        let tokens = [1u32, 2, 3, 4];
        let bad = Err(crate::engine::Error::InvalidBatch);
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 8, 10, 3), Ok(()));
        assert_eq!(check_batch(&tokens, 1, &[2, 4], 6, 4, 10, 3), Ok(()));
        assert_eq!(check_batch(&tokens, 2, &[2, 4], 6, 8, 10, 3), bad); // the first input is empty
        assert_eq!(check_batch(&tokens, 3, &[2, 4], 6, 8, 10, 3), bad); // the trunk passes it
        assert_eq!(check_batch(&tokens, 0, &[3, 2, 4], 9, 8, 10, 3), bad); // ends that fall
        assert_eq!(check_batch(&tokens, 0, &[2, 2, 4], 9, 8, 10, 3), bad); // an empty input between
        assert_eq!(check_batch(&tokens, 0, &[], 0, 8, 10, 3), bad);
        assert_eq!(check_batch(&[], 0, &[0], 3, 8, 10, 3), bad);
        assert_eq!(check_batch(&tokens, 0, &[2, 3], 6, 8, 10, 3), bad); // the last end is not the count
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 5, 8, 10, 3), bad); // the rows do not fit `out`
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 3, 10, 3), bad); // past the window
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 8, 4, 3), bad); // a token outside the vocabulary
        let mut many = [0u32; MAX_INPUTS + 1];
        for (i, x) in many.iter_mut().enumerate() {
            *x = (i + 1) as u32;
        }
        let ids = [1u32; MAX_INPUTS + 1];
        assert_eq!(
            check_batch(&ids, 0, &many, many.len() * 3, many.len(), 10, 3),
            bad // more inputs than the rows hold
        );
        assert_eq!(MAX_INPUTS, 128);
        assert_eq!(LEAST_WINDOW, 2048);
        assert_eq!(CHUNK_KEYS, 512);
        assert_eq!(CHUNK_BLOCKS, 64);
        assert_eq!(ATTN_ROWS, 512);
    }
}
