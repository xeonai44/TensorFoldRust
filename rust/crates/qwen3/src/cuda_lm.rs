//! Host planning for the Qwen3 dense prompt pass on CUDA's shared rows:
//! scratch placement, pass admission, splice clipping and the kernel geometry
//! limits.
//!
//! Port of the host parts of `zig/src/families/qwen3/cuda/lm.zig` (`chunk_keys`
//! `:14`, `chunk_blocks` `:15`, `attn_rows` `:18`, `Scratch` `:32`, `Scratch.of`
//! `:58`, `Scratch.at` `:99`, `Addrs` `:107`, `Splice` `:188`, `Splice.within`
//! `:195`, `Cache` `:207`, `Head` `:211`, `Extra` `:220`, `admit` `:233`,
//! `Geometry` `:270`, `geometry` `:274`). The cuBLASLt/cuBLAS launches, RoPE
//! uploads and `Lm` kernel handles need a CUDA driver and are not part of this
//! slice.
//!
//! Labelled adaptations: `Extra.tap` is omitted because the host admission
//! never reads it; `start + total` and the section cursor arithmetic are
//! checked only where a refusal exists (`admit` maps overflow to
//! `ContextFull`), while section offsets keep upstream's plain `usize`
//! arithmetic.

use crate::config::Spec;
use crate::cuda_store::up;

/// nemotron_attention.cu's chunk: keys a partial covers, and the most chunk
/// blocks a row launches.
///
/// Upstream: `cuda/lm.zig:14  pub const chunk_keys`, `:15  pub const chunk_blocks`.
pub const CHUNK_KEYS: usize = 512;
pub const CHUNK_BLOCKS: usize = 64;

/// Rows one attention launch takes: its partials grow with rows x chunks, so
/// a long input runs in row blocks.
///
/// Upstream: `cuda/lm.zig:18  pub const attn_rows`.
pub const ATTN_ROWS: usize = 512;

/// The pass's scratch in one block: each section's offset and `total` bytes.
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

/// `n` bytes at the block's cursor, a section unit in.
///
/// Upstream: `cuda/lm.zig:180  fn cut`.
fn cut(cursor: &mut usize, n: usize) -> usize {
    *cursor = up(*cursor);
    let at = *cursor;
    *cursor += n;
    at
}

impl Scratch {
    /// The sections one pass over `window` tokens holds, pooling `inputs` rows
    /// at most.
    ///
    /// Upstream: `cuda/lm.zig:58  pub fn of`.
    #[must_use]
    pub fn of(s: &Spec, window: usize, inputs: usize) -> Scratch {
        let cap = window.div_ceil(CHUNK_KEYS) * CHUNK_KEYS;
        let hd = s.head_dim;
        let qw = s.heads * hd;
        let kvw = s.kv_heads * hd;
        let chunks = cap / CHUNK_KEYS;
        let mut cursor = 0usize;
        Scratch {
            ids: cut(&mut cursor, 4 * window),
            pos: cut(&mut cursor, 4 * cap),
            cos: cut(&mut cursor, 4 * cap * hd),
            sin: cut(&mut cursor, 4 * cap * hd),
            x: cut(&mut cursor, 2 * window * s.hidden),
            normed: cut(&mut cursor, 2 * window * s.hidden),
            attn: cut(&mut cursor, 2 * window * qw),
            q: cut(&mut cursor, 2 * window * qw),
            k: cut(&mut cursor, 2 * window * kvw),
            v: cut(&mut cursor, 2 * window * kvw),
            // a row block's k rows, then its v rows, as the kernel writes them beside the cache
            kb: cut(&mut cursor, 4 * ATTN_ROWS * kvw),
            gate: cut(&mut cursor, 2 * window * s.inter),
            up: cut(&mut cursor, 2 * window * s.inter),
            z: cut(&mut cursor, 2 * window * s.hidden),
            kc: cut(&mut cursor, 2 * cap * kvw),
            vc: cut(&mut cursor, 2 * cap * kvw),
            po: cut(&mut cursor, 4 * ATTN_ROWS * chunks * s.heads * hd),
            pm: cut(&mut cursor, 4 * ATTN_ROWS * chunks * s.heads),
            pl: cut(&mut cursor, 4 * ATTN_ROWS * chunks * s.heads),
            xs: cut(&mut cursor, 4 * ATTN_ROWS * qw / 64),
            rows: cut(&mut cursor, 2 * inputs * s.hidden),
            total: up(cursor),
        }
    }

    /// The block's addresses.
    ///
    /// Upstream: `cuda/lm.zig:99  pub fn at`.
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
/// Upstream: `cuda/lm.zig:107  pub const Addrs`.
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

/// Rows from elsewhere over the embedded ones: `n` rows of hidden at `ptr`,
/// standing at positions [at, at + n).
///
/// Upstream: `cuda/lm.zig:188  pub const Splice`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Splice {
    pub ptr: u64,
    pub at: usize,
    pub n: usize,
}

/// The clipped part of a splice inside a pass window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Within {
    pub src: usize,
    pub dst: usize,
    pub len: usize,
}

impl Splice {
    /// The rows standing in a pass over positions [pos, pos + rows): row `src`
    /// on, `len` of them, from pass row `dst`.
    ///
    /// Upstream: `cuda/lm.zig:195  pub fn within`.
    #[must_use]
    pub fn within(&self, pos: usize, rows: usize) -> Option<Within> {
        let lo = self.at.max(pos);
        let hi = (self.at + self.n).min(pos + rows);
        if lo < hi {
            Some(Within {
                src: lo - self.at,
                dst: lo - pos,
                len: hi - lo,
            })
        } else {
            None
        }
    }
}

/// Every layer's k and v caches of `cap` positions, in place of the scratch's
/// one: layer i's at kc + i * stride.
///
/// Upstream: `cuda/lm.zig:207  pub const Cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cache {
    pub kc: u64,
    pub vc: u64,
    pub stride: usize,
}

/// The final norm over the pass's last `rows` rows, then the tied head's
/// logits [rows, vocab] into `logits`.
///
/// Upstream: `cuda/lm.zig:211  pub const Head`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub rows: usize,
    pub logits: u64,
}

/// What a resumed or spliced pass adds; each field is read only when set, so
/// `Extra::default()` is forward's call.
///
/// Upstream: `cuda/lm.zig:220  pub const Extra`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extra {
    /// The `at` the input's rows stand from: the pass continues a `cache`
    /// holding [0, start), one input, no trunk.
    pub start: usize,
    pub cache: Option<Cache>,
    pub splice: Option<Splice>,
    pub head: Option<Head>,
}

/// Refusal from [`admit`].
///
/// Upstream: `cuda/lm.zig:233  error{InvalidBatch, ContextFull}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidBatch,
    ContextFull,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidBatch => "InvalidBatch",
            Error::ContextFull => "ContextFull",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Refuses a start or head on several inputs, a trunk or no caches, a head
/// over 0 or too many rows, positions past cap.
///
/// Upstream: `cuda/lm.zig:233  pub fn admit`.
///
/// # Errors
/// [`Error::InvalidBatch`] or [`Error::ContextFull`].
pub fn admit(x: &Extra, trunk: usize, ends: &[u32], cap: usize) -> Result<(), Error> {
    let Some(&last) = ends.last() else {
        return Err(Error::InvalidBatch);
    };
    let total = last as usize;
    if (x.start > 0 || x.head.is_some()) && (ends.len() != 1 || x.cache.is_none() || trunk > 0) {
        return Err(Error::InvalidBatch);
    }
    if x.start.saturating_add(total) > cap {
        return Err(Error::ContextFull);
    }
    if let Some(h) = x.head {
        if h.rows == 0 || h.rows > total {
            return Err(Error::InvalidBatch);
        }
    }
    Ok(())
}

/// Which of the CUDA kernels' geometry limits a spec breaks: the attention's
/// heads, the row kernels' widths, or none.
///
/// Upstream: `cuda/lm.zig:270  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    Ok,
    Heads,
    Widths,
}

/// The attention takes head_dim 128 and whole groups of up to 16 q heads a kv
/// head; the row kernels, widths of 64s.
///
/// Upstream: `cuda/lm.zig:274  pub fn geometry`.
#[must_use]
pub fn geometry(spec: &Spec) -> Geometry {
    let Some(grp) = spec.heads.checked_div(spec.kv_heads) else {
        return Geometry::Heads;
    };
    if spec.head_dim != 128 || spec.kv_heads == 0 || spec.heads % spec.kv_heads != 0 || grp > 16 {
        return Geometry::Heads;
    }
    if spec.hidden % 64 != 0 || spec.inter % 64 != 0 {
        return Geometry::Widths;
    }
    Geometry::Ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_spec() -> Spec {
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

    /// Mirrors `cuda/lm.zig:244` — admit: forward's call passes; a start or
    /// head needs one input, no trunk and its caches, and stays in them.
    #[test]
    fn admit_accepts_forward_and_gates_start_and_head() {
        let c = Cache {
            kc: 256,
            vc: 512,
            stride: 256,
        };
        assert_eq!(admit(&Extra::default(), 0, &[3, 7], 512), Ok(()));
        // the reranker's trunk
        assert_eq!(admit(&Extra::default(), 2, &[3, 7], 512), Ok(()));
        assert_eq!(
            admit(
                &Extra {
                    start: 5,
                    cache: Some(c),
                    head: Some(Head { rows: 7, logits: 0 }),
                    splice: None,
                },
                0,
                &[7],
                512,
            ),
            Ok(())
        );
        let bad = Err(Error::InvalidBatch);
        // no caches to resume
        assert_eq!(
            admit(
                &Extra {
                    start: 5,
                    ..Default::default()
                },
                0,
                &[7],
                512
            ),
            bad
        );
        assert_eq!(
            admit(
                &Extra {
                    start: 5,
                    cache: Some(c),
                    ..Default::default()
                },
                0,
                &[3, 7],
                512
            ),
            bad
        );
        // a trunk too
        assert_eq!(
            admit(
                &Extra {
                    start: 5,
                    cache: Some(c),
                    ..Default::default()
                },
                2,
                &[7],
                512
            ),
            bad
        );
        let head = Head { rows: 1, logits: 0 };
        assert_eq!(
            admit(
                &Extra {
                    cache: Some(c),
                    head: Some(head),
                    ..Default::default()
                },
                2,
                &[7],
                512,
            ),
            bad
        );
        assert_eq!(
            admit(
                &Extra {
                    head: Some(head),
                    ..Default::default()
                },
                0,
                &[7],
                512,
            ),
            bad
        );
        assert_eq!(
            admit(
                &Extra {
                    cache: Some(c),
                    head: Some(Head { rows: 8, logits: 0 }),
                    ..Default::default()
                },
                0,
                &[7],
                512,
            ),
            bad
        );
        assert_eq!(
            admit(
                &Extra {
                    cache: Some(c),
                    head: Some(Head { rows: 0, logits: 0 }),
                    ..Default::default()
                },
                0,
                &[7],
                512,
            ),
            bad
        );
        assert_eq!(
            admit(
                &Extra {
                    start: 506,
                    cache: Some(c),
                    ..Default::default()
                },
                0,
                &[7],
                512,
            ),
            Err(Error::ContextFull)
        );
        assert_eq!(
            admit(
                &Extra {
                    start: 505,
                    cache: Some(c),
                    ..Default::default()
                },
                0,
                &[7],
                512,
            ),
            Ok(())
        );
    }

    /// Mirrors `cuda/lm.zig:259` — a splice is cut to the pass: the rows
    /// inside its positions, none outside.
    #[test]
    fn a_splice_is_cut_to_the_pass() {
        // positions 3..6
        let sp = Splice {
            ptr: 0,
            at: 3,
            n: 4,
        };
        let inside = sp.within(0, 10).unwrap();
        assert_eq!(inside.src, 0);
        assert_eq!(inside.dst, 3);
        assert_eq!(inside.len, 4);
        // a one-row pass at position 5: the splice's row 2
        let tail = sp.within(5, 1).unwrap();
        assert_eq!(tail.src, 2);
        assert_eq!(tail.dst, 0);
        assert_eq!(tail.len, 1);
        assert!(sp.within(7, 3).is_none());
        assert!(sp.within(0, 3).is_none());
    }

    /// Mirrors `cuda/lm.zig:284` — the geometry limits: the attention's head
    /// size and groups, and the row kernels' multiples of 64.
    #[test]
    fn the_geometry_limits_cap_heads_and_require_widths_of_64s() {
        let ok = ok_spec();
        assert_eq!(geometry(&ok), Geometry::Ok);
        let mut s = ok;
        s.head_dim = 64;
        assert_eq!(geometry(&s), Geometry::Heads);
        s = ok;
        s.kv_heads = 0;
        assert_eq!(geometry(&s), Geometry::Heads);
        s = ok;
        s.heads = 30;
        // not a whole number of groups
        assert_eq!(geometry(&s), Geometry::Heads);
        s = ok;
        s.heads = 136;
        // 17 q heads a kv head
        assert_eq!(geometry(&s), Geometry::Heads);
        s.heads = 128;
        // 16 is the most
        assert_eq!(geometry(&s), Geometry::Ok);
        s = ok;
        s.hidden = 4000;
        assert_eq!(geometry(&s), Geometry::Widths);
        s = ok;
        s.inter = 12000;
        assert_eq!(geometry(&s), Geometry::Widths);
    }

    /// Mirrors `cuda/lm.zig:307` — the published Qwen3 sizes, embedding and
    /// reranker alike, are within the geometry limits.
    #[test]
    fn the_published_qwen3_sizes_are_within_the_geometry_limits() {
        // hidden, inter, q heads
        let sizes = [
            (1024usize, 3072usize, 16usize),
            (2560, 9728, 32),
            (4096, 12288, 32),
        ];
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

    /// Port-added walk over upstream `Scratch.of`/`Scratch.at` (the upstream
    /// file has no inline test): every section aligns to the 256-byte unit,
    /// layout order holds and `at` shifts every address by the base.
    #[test]
    fn port_added_scratch_sections_align_and_addresses_shift_with_base() {
        let s = ok_spec();
        let sc = Scratch::of(&s, 512, 64);
        assert_eq!(sc.ids, 0);
        assert_eq!(sc.pos, 2048);
        let fields = [
            sc.ids, sc.pos, sc.cos, sc.sin, sc.x, sc.normed, sc.attn, sc.q, sc.k, sc.v, sc.kb,
            sc.gate, sc.up, sc.z, sc.kc, sc.vc, sc.po, sc.pm, sc.pl, sc.xs, sc.rows,
        ];
        for pair in fields.windows(2) {
            assert!(pair[0] < pair[1]);
            assert_eq!(pair[1] % 256, 0);
        }
        assert_eq!(sc.kb % 256, 0);
        assert_eq!(sc.rows % 256, 0);
        assert!(sc.total >= sc.rows);
        assert_eq!(sc.total % 256, 0);
        assert!(sc.kb > sc.v);
        let base = 0x1_0000u64;
        let a = sc.at(base);
        assert_eq!(a.ids, base + sc.ids as u64);
        assert_eq!(a.rows, base + sc.rows as u64);
    }
}
