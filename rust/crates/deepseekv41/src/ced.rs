//! CED bounded replay prefill (`TF_DSV41_PREFILL=replay`): the replay rules and
//! the stash bookkeeping (host only).
//!
//! Port of `zig/src/families/deepseek_v41/ced.zig` (254 lines). The upstream
//! `Config` is not ported yet, so [`CedConfig`] is a local pure helper carrying
//! the release defaults and only the fields these rules read.

use std::fmt;

/// The decoder's rows over a prompt's end, its last token (the verify row)
/// included (`forward_types.zig:6`).
pub const REPLAY_ROWS: u32 = 128;
/// The stash rows a slot needs (the prefilled part of the tail)
/// (`forward_types.zig:8`).
pub const KEEP: u32 = REPLAY_ROWS - 1;
/// The stash ring's rows (position p at row p % ring): at least `keep`, a power
/// of two (`forward_types.zig:10`).
pub const RING: u32 = 128;
/// snapshot and piece alignment (`ced.zig:9  pub const grid`).
pub const GRID: u64 = 16;
/// a prompt snapshot needs this many tokens (`ced.zig:11  pub const session_min`).
pub const SESSION_MIN: u64 = 64;
/// session tag prefill field: the fast prefill path, prompt snapshots only;
/// exact-tag (0) turn entries never resume (`ced.zig:13  pub const tag_fast`).
pub const TAG_FAST: u32 = 1 << 8;
/// with the CED field (replay mode index << 4): replay entries never resume full
/// ones (`ced.zig:15  pub const tag`).
pub const TAG: u32 = TAG_FAST | (1 << 4);

/// The CED refusals (`ced.zig:17  pub const Error = error{...}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoDecoder,
    EngramInDecoder,
    StashGap,
}

impl Error {
    /// The upstream error's name.
    pub fn name(self) -> &'static str {
        match self {
            Error::NoDecoder => "NoDecoder",
            Error::EngramInDecoder => "EngramInDecoder",
            Error::StashGap => "StashGap",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The release geometry the replay rules read: a local pure helper for
/// `config.zig`'s `Config`, whose defaults it reproduces (`config.zig:50`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CedConfig {
    /// `Config.layers`
    pub layers: u32,
    /// `Config.window`
    pub window: u32,
    /// `Config.compress_ratios`
    pub compress_ratios: Vec<u32>,
    /// `Config.kv_sources`
    pub kv_sources: Vec<u32>,
    /// `Config.engram_layers`
    pub engram_layers: Vec<u32>,
}

impl Default for CedConfig {
    fn default() -> Self {
        CedConfig {
            layers: 40,
            window: 128,
            compress_ratios: vec![
                0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
            ],
            kv_sources: vec![2, 8, 14, 20],
            engram_layers: vec![1, 14],
        }
    }
}

impl CedConfig {
    /// `config.zig:265  pub fn compressRatio`.
    pub fn compress_ratio(&self, layer: u32) -> u32 {
        self.compress_ratios
            .get(layer as usize)
            .copied()
            .unwrap_or(0)
    }

    /// `config.zig:269  pub fn isBackbone`.
    pub fn is_backbone(&self, layer: u32) -> bool {
        layer < self.layers
    }

    /// `config.zig:287  pub fn isKvSource`.
    pub fn is_kv_source(&self, layer: u32) -> bool {
        self.is_backbone(layer) && self.kv_sources.contains(&layer)
    }
}

/// The first ratio-1 layer: must be a kv source, and no decoder layer may be an
/// Engram layer (`ced.zig:20  pub fn decoderStart`).
///
/// # Errors
/// `NoDecoder` when no backbone layer has ratio 1 or it is not a KV source;
/// `EngramInDecoder` when an Engram layer is at or after it.
pub fn decoder_start(cfg: &CedConfig) -> Result<u32, Error> {
    let mut d = cfg.layers;
    for i in 0..cfg.layers {
        if cfg.compress_ratio(i) == 1 {
            d = i;
            break;
        }
    }
    if d >= cfg.layers || !cfg.is_kv_source(d) {
        return Err(Error::NoDecoder);
    }
    for &layer in &cfg.engram_layers {
        if layer >= d {
            return Err(Error::EngramInDecoder);
        }
    }
    Ok(d)
}

/// The decoder replay of a prompt whose prefilled part ends at `end` (= n - 1):
/// rows [r0, end), m = end - r0 (`ced.zig:30  pub const Tail`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tail {
    pub r0: u64,
    pub m: u32,
}

/// `ced.zig:32  pub fn tailOf`.
pub fn tail_of(end: u64) -> Tail {
    let m = end.min(u64::from(KEEP)) as u32;
    Tail { r0: end - u64::from(m), m }
}

/// The last grid point strictly before a prompt's end
/// (`ced.zig:37  pub fn snapshotPoint`).
pub fn snapshot_point(n: u64) -> u64 {
    if n > 0 {
        (n - 1) / GRID * GRID
    } else {
        0
    }
}

/// Where a prompt of `n` tokens resumed at `cached` is snapshotted, or `None`
/// (`ced.zig:42  pub fn savePoint`).
pub fn save_point(n: u64, cached: u64) -> Option<u64> {
    let s = snapshot_point(n);
    if s > cached && s >= SESSION_MIN {
        Some(s)
    } else {
        None
    }
}

/// A suffix rule: how many rows the decoder's first layer consumes, and whether
/// those rows are the full forward's (`ced.zig:48  pub const Rule`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    pub rows: u32,
    pub exact: bool,
}

/// The exact rule for `kept` rows: the cone's rows, which the full forward's
/// bits match (`ced.zig:51  pub fn rule`).
///
/// # Errors
/// The decoder-start refusals.
pub fn rule(cfg: &CedConfig, kept: u32) -> Result<Rule, Error> {
    Ok(Rule {
        rows: suffix_rows(cfg, kept)?,
        exact: true,
    })
}

/// The decoder suffix cone: the rows the encoder's last layer must produce for
/// the decoder to stay exact (`ced.zig:56  pub fn suffixRows`).
///
/// # Errors
/// The decoder-start refusals.
pub fn suffix_rows(cfg: &CedConfig, kept: u32) -> Result<u32, Error> {
    let d = decoder_start(cfg)?;
    Ok(kept + (cfg.layers - d) * (cfg.window - 1))
}

/// Every row: an encoder layer is not cone-limited
/// (`ced.zig:62  pub const all_rows`).
pub const ALL_ROWS: u32 = u32::MAX;

/// The rows of layer `layer`'s output the cone needs: the decoder's cone, or
/// every row of an encoder layer (`ced.zig:65  pub fn layerRows`).
///
/// # Errors
/// The decoder-start refusals.
pub fn layer_rows(cfg: &CedConfig, kept: u32, layer: u32) -> Result<u32, Error> {
    let d = decoder_start(cfg)?;
    if layer < d {
        return Ok(ALL_ROWS);
    }
    Ok(kept + (cfg.layers - 1 - layer) * (cfg.window - 1))
}

/// The rows layer `layer` computes over a prompt of `n` rows: its cone's, or
/// all of them for an encoder layer (`ced.zig:72  pub fn layerRowsOf`).
///
/// # Errors
/// The decoder-start refusals.
pub fn layer_rows_of(cfg: &CedConfig, kept: u32, layer: u32, n: u32) -> Result<u32, Error> {
    let rows = layer_rows(cfg, kept, layer)?;
    Ok(if rows == ALL_ROWS { n } else { rows.min(n) })
}

/// The replay before a save at S: the cone's rows [S - R, S), or `None` when
/// the segment since `cached` is shorter (`ced.zig:79  pub const Replay`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replay {
    pub r0: u64,
    pub s: u64,
}

/// `ced.zig:81  pub fn snapshotReplayWith`.
///
/// # Errors
/// The decoder-start refusals.
pub fn snapshot_replay_with(
    cfg: &CedConfig,
    n: u64,
    cached: u64,
    kept: u32,
) -> Result<Option<Replay>, Error> {
    let Some(s) = save_point(n, cached) else {
        return Ok(None);
    };
    if s < cached {
        return Ok(None);
    }
    let r = u64::from(suffix_rows(cfg, kept)?);
    if s - cached < r {
        return Ok(None);
    }
    Ok(Some(Replay { r0: s - r, s }))
}

/// The replay before a save at S under the release config: the cone's rows
/// [S - R, S), or `None` when too short (`ced.zig:91  pub fn snapshotReplay`).
///
/// # Errors
/// The decoder-start refusals of the release config.
pub fn snapshot_replay(n: u64, cached: u64, kept: u32) -> Result<Option<Replay>, Error> {
    let cfg = CedConfig::default();
    snapshot_replay_with(&cfg, n, cached, kept)
}

/// The drafter hand-off before the first verify row: one ingest of the last
/// `window` taps rows from `row0` at `start` (`ced.zig:98  pub const Handoff`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handoff {
    pub start: u64,
    pub row0: u32,
    pub n: u32,
}

/// `ced.zig:100  pub fn handoff`.
pub fn handoff(at: u64, rows: u32, window: u32) -> Option<Handoff> {
    if rows == 0 || window == 0 {
        return None;
    }
    let skip = rows.saturating_sub(window);
    Some(Handoff {
        start: at + u64::from(skip),
        row0: skip,
        n: rows - skip,
    })
}

/// One contiguous run of positions in the ring: rows [row, row + n) hold
/// positions [at, at + n) of a range (`ced.zig:108  pub const Span`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub row: u32,
    pub n: u32,
    pub at: u32,
}

/// Positions [a, b) (at most `ring`) as at most two contiguous ring runs; `at`
/// counts from a (`ced.zig:111  pub fn spans`).
///
/// # Panics
/// When `b < a` or `b - a > ring`.
pub fn spans(a: u64, b: u64, out: &mut [Span; 2]) -> &[Span] {
    assert!(b >= a && b - a <= u64::from(RING));
    let total = (b - a) as u32;
    if total == 0 {
        return &out[..0];
    }
    let r = (a % u64::from(RING)) as u32;
    let first = total.min(RING - r);
    out[0] = Span { row: r, n: first, at: 0 };
    if first == total {
        return &out[..1];
    }
    out[1] = Span {
        row: 0,
        n: total - first,
        at: first,
    };
    &out[..2]
}

/// The stash roles (streams [ring, 4 D], normed input, fp32 pre / post
/// [ring, 4], comb [ring, 16]) in glue-step order (`ced.zig:121  pub const roles`).
pub const ROLES: [&str; 5] = ["s.ced.x", "s.ced.out", "s.ced.pre", "s.ced.post", "s.ced.comb"];

/// A slot's stash bookkeeping (rows on the device, "s.ced.*" row p % ring):
/// positions [max(from, hi - keep), hi), ids. Mirrors `forward_types.zig:14
/// StashOf(128)` / `forward_types.zig:45  pub const Stash`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stash {
    pub from: u64,
    pub hi: u64,
    pub ids: [u32; RING as usize],
}

impl Default for Stash {
    fn default() -> Self {
        Stash {
            from: 0,
            hi: 0,
            ids: [0; RING as usize],
        }
    }
}

impl Stash {
    /// A segment at `start`; a gap starts the stash over there
    /// (`forward_types.zig:21  pub fn extend`).
    pub fn extend(&mut self, start: u64, ids: &[u32]) {
        if self.hi != start {
            self.from = start;
        }
        for (i, &t) in ids.iter().enumerate() {
            let row = ((start + i as u64) % u64::from(RING)) as usize;
            self.ids[row] = t;
        }
        self.hi = start + ids.len() as u64;
    }

    /// The first position held (`forward_types.zig:28  pub fn lo`).
    pub fn lo(&self) -> u64 {
        self.from.max(self.hi.saturating_sub(u64::from(KEEP)))
    }

    /// The replay check: the stash ends at `end` and holds [r0, end)
    /// (`forward_types.zig:33  pub fn covers`).
    pub fn covers(&self, r0: u64, end: u64) -> bool {
        self.hi == end && self.lo() <= r0 && end >= r0 && end - r0 <= u64::from(KEEP)
    }

    /// The ids of positions [r0, end) (`covers` first)
    /// (`forward_types.zig:38  pub fn tail`).
    pub fn tail(&self, r0: u64, end: u64, out: &mut [u32]) {
        let n = (end - r0) as usize;
        for (i, slot) in out[..n].iter_mut().enumerate() {
            let row = ((r0 + i as u64) % u64::from(RING)) as usize;
            *slot = self.ids[row];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors ced.zig:124: replay rules as replay.py / sessions.py / batch.py.
    #[test]
    fn replay_rules_as_replay_py_sessions_py_batch_py() {
        let cfg = CedConfig::default();
        assert_eq!(decoder_start(&cfg).unwrap(), 20);
        // n <= 128: R0 = 0, the decoder sees the whole prefilled part
        assert_eq!(tail_of(0), Tail { r0: 0, m: 0 });
        assert_eq!(tail_of(44), Tail { r0: 0, m: 44 });
        assert_eq!(tail_of(127), Tail { r0: 0, m: 127 });
        // n = 129 (end 128): R0 = 1 = n - 128
        assert_eq!(tail_of(128), Tail { r0: 1, m: 127 });
        assert_eq!(tail_of(32767), Tail { r0: 32768 - 128, m: 127 });
        assert_eq!(snapshot_point(33), 32);
        assert_eq!(snapshot_point(48), 32);
        assert_eq!(snapshot_point(49), 48);
        assert_eq!(save_point(60, 0), None); // S = 48 < session_min
        assert_eq!(save_point(65, 0), Some(64));
        assert_eq!(save_point(65, 64), None); // nothing past the resumed position
        assert_eq!(save_point(4100, 1024), Some(4096));
        // a decoder layer with Engram, or no ratio-1 layer: refused
        let mut bad = cfg;
        bad.engram_layers = vec![1, 24];
        assert_eq!(decoder_start(&bad), Err(Error::EngramInDecoder));
    }

    /// Mirrors ced.zig:151: the DSpark hand-off: the decoder pass's rows whole,
    /// a longer run's last window.
    #[test]
    fn the_dspark_hand_off_the_decoder_passs_rows_whole_a_longer_runs_last_window() {
        // replay, n = 1,536: the tail [1408, 1535), 127 rows, one ingest at R0
        assert_eq!(
            handoff(tail_of(1535).r0, tail_of(1535).m, 128),
            Some(Handoff { start: 1408, row0: 0, n: 127 })
        );
        // a prompt of 45 tokens: its 44 prefilled rows from 0
        assert_eq!(
            handoff(tail_of(44).r0, tail_of(44).m, 128),
            Some(Handoff { start: 0, row0: 0, n: 44 })
        );
        // full mode, a last segment of 2,048 rows at 4,096: its last 128
        assert_eq!(
            handoff(4096, 2048, 128),
            Some(Handoff { start: 4096 + 1920, row0: 1920, n: 128 })
        );
        assert_eq!(handoff(0, 0, 128), None);
    }

    /// Mirrors ced.zig:161: the stash: the last rows of every segment, a gap
    /// restarts it, two ring runs at most.
    #[test]
    fn the_stash_the_last_rows_of_every_segment_a_gap_restarts_it_two_ring_runs_at_most() {
        let mut s = Stash::default();
        let ids: Vec<u32> = (0..300).map(|i| 1000 + i).collect();
        s.extend(0, &ids[0..100]);
        assert!(s.covers(0, 100));
        s.extend(100, &ids[100..300]);
        assert_eq!(s.lo(), 300 - u64::from(KEEP));
        assert!(s.covers(173, 300));
        assert!(!s.covers(172, 300));
        assert!(!s.covers(173, 299));
        let mut got = [0u32; KEEP as usize];
        s.tail(173, 300, &mut got);
        assert_eq!(got, ids[173..300]);
        // a segment that does not start at hi: the stash starts over there
        // (a restored slot whose stash ended elsewhere)
        s.extend(500, &ids[0..10]);
        assert_eq!(s.lo(), 500);
        assert!(!s.covers(495, 510));
        let mut sp = [Span::default(); 2];
        assert_eq!(
            spans(300, 427, &mut sp),
            &[
                Span { row: 44, n: 84, at: 0 },
                Span { row: 0, n: 43, at: 84 },
            ]
        );
        assert_eq!(
            spans(256, 383, &mut sp),
            &[Span { row: 0, n: 127, at: 0 }]
        );
        assert!(spans(7, 7, &mut sp).is_empty());
    }

    /// Mirrors ced.zig:176: CED compact tail and ring copies match a linear
    /// sliding-window oracle across chunk boundaries.
    #[test]
    fn ced_compact_tail_and_ring_copies_match_a_linear_sliding_window_oracle_across_chunk_boundaries()
    {
        let cfg = CedConfig::default();
        let ids: Vec<u32> = (0..521).map(|i| 10000 + 17 * i).collect();
        // The oracle scans absolute positions; it neither wraps a ring nor uses
        // tail_of to choose visible keys.
        for origin in [0u64, 65520, (1 << 20) - ids.len() as u64] {
            for chunk in [1usize, 15, 16, 17, 127, 128, 129, 257, ids.len()] {
                let mut stash = Stash::default();
                let mut device = [0u32; RING as usize];
                let mut used = 0usize;
                while used < ids.len() {
                    let next = (used + chunk).min(ids.len());
                    stash.extend(origin + used as u64, &ids[used..next]);
                    // Model the independent device stash, whose compact reads
                    // are driven by spans().
                    for (i, &id) in ids.iter().enumerate().take(next).skip(used) {
                        let row = ((origin + i as u64) % u64::from(RING)) as usize;
                        device[row] = id;
                    }
                    used = next;
                    let end = origin + used as u64;
                    let mut expected = [0u32; KEEP as usize];
                    let mut count = 0usize;
                    for (i, &id) in ids[..used].iter().enumerate() {
                        if end - (origin + i as u64) < u64::from(cfg.window) {
                            expected[count] = id;
                            count += 1;
                        }
                    }
                    let from = end - count as u64;
                    assert!(stash.covers(from, end));
                    let mut got = [0u32; KEEP as usize];
                    stash.tail(from, end, &mut got);
                    assert_eq!(&got[..count], &expected[..count]);
                    let mut copied = [0u32; KEEP as usize];
                    let mut pieces = [Span::default(); 2];
                    let mut total = 0usize;
                    for piece in spans(from, end, &mut pieces) {
                        let at = piece.at as usize;
                        let row = piece.row as usize;
                        let n = piece.n as usize;
                        copied[at..at + n].copy_from_slice(&device[row..row + n]);
                        total += n;
                    }
                    assert_eq!(total, count);
                    assert_eq!(&copied[..count], &expected[..count]);
                    if origin == 0 {
                        let tail = tail_of(end);
                        assert_eq!(from, tail.r0);
                        assert_eq!(count as u32, tail.m);
                    }
                    if from > 0 {
                        assert!(!stash.covers(from - 1, end));
                    }
                    assert!(!stash.covers(from, end + 1));
                }
            }
        }
    }

    /// Mirrors suffix_test.zig:62: the suffix cone's row counts match the
    /// release numbers.
    #[test]
    fn the_suffix_cones_row_counts_match_the_release_numbers() {
        let cfg = CedConfig::default();
        assert_eq!(decoder_start(&cfg).unwrap(), 20);
        assert_eq!(suffix_rows(&cfg, 1).unwrap(), 2541);
        assert_eq!(suffix_rows(&cfg, 128).unwrap(), 2668);
        // the decoder's layers shrink by a window each: the last layer keeps only the kept rows
        assert_eq!(layer_rows(&cfg, 1, 20).unwrap(), 2414);
        assert_eq!(layer_rows(&cfg, 1, 39).unwrap(), 1);
        assert_eq!(layer_rows(&cfg, 128, 39).unwrap(), 128);
        // an encoder layer keeps every row
        assert_eq!(layer_rows(&cfg, 1, 19).unwrap(), ALL_ROWS);
        assert_eq!(layer_rows(&cfg, 128, 19).unwrap(), ALL_ROWS);
        assert_eq!(layer_rows_of(&cfg, 1, 19, 4096).unwrap(), 4096);
        assert_eq!(layer_rows_of(&cfg, 1, 20, 4096).unwrap(), 2414);
        // a prompt shorter than the cone: the cone's rows are the prompt's
        assert_eq!(layer_rows_of(&cfg, 1, 39, 4096).unwrap(), 1);
        assert_eq!(layer_rows_of(&cfg, 128, 39, 4096).unwrap(), 128);
        // the rule at the cone's rows is exact
        let r = rule(&cfg, 1).unwrap();
        assert_eq!(r.rows, 2541);
        assert!(r.exact);
    }

    /// A toy model where every decoder layer's row p reads rows
    /// [p - (w - 1), p] of the layer below (suffix_test.zig:8 `Toy`).
    struct Toy {
        cfg: CedConfig,
        d: u32,
        layers: u32,
        w: u32,
        kept: u32,
        n: u64,
    }

    impl Toy {
        fn init(d: u32, layers: u32, w: u32, kept: u32, n: u64) -> Toy {
            let mut ratios = vec![1u32; 64];
            for r in &mut ratios[..d as usize] {
                *r = 0;
            }
            Toy {
                cfg: CedConfig {
                    layers,
                    window: w,
                    compress_ratios: ratios[..layers as usize].to_vec(),
                    kv_sources: vec![d],
                    engram_layers: Vec::new(),
                },
                d,
                layers,
                w,
                kept,
                n,
            }
        }

        /// Which rows of each layer a cone run of `suffix` rows makes exact;
        /// a row is exact iff its window below is.
        fn oracle(&self, suffix: u32) -> Vec<bool> {
            let n = self.n as usize;
            let mut exact = vec![false; self.layers as usize * n];
            // the encoder's layers below the boundary run whole
            for l in 0..self.d as usize - 1 {
                for p in 0..n {
                    exact[l * n + p] = true;
                }
            }
            // the boundary layer keeps the cone's rows
            let rows_e = (suffix as u64).min(self.n) as usize;
            let boundary = self.d as usize - 1;
            for p in 0..rows_e {
                exact[boundary * n + (n - rows_e + p)] = true;
            }
            for l in self.d as usize..self.layers as usize {
                let rows_l =
                    layer_rows_of(&self.cfg, self.kept, l as u32, self.n as u32).unwrap() as u64;
                let rows_l = rows_l.min(self.n) as usize;
                let lo = n - rows_l;
                for p in 0..rows_l {
                    let pos = lo + p;
                    let wlo = pos.saturating_sub(self.w as usize - 1);
                    let mut ok = true;
                    for q in wlo..pos + 1 {
                        if !exact[(l - 1) * n + q] {
                            ok = false;
                            break;
                        }
                    }
                    exact[l * n + pos] = ok;
                }
            }
            exact
        }
    }

    /// Mirrors suffix_test.zig:85: the cone oracle's rows are exact, one row
    /// fewer is not.
    #[test]
    fn the_cone_oracles_rows_are_exact_one_row_fewer_is_not() {
        let d = 2u32;
        let n = 8192u64;
        for w in [4u32, 128] {
            for layers in [8u32, 40] {
                for kept in [1u32, 128] {
                    let toy = Toy::init(d, layers, w, kept, n);
                    assert_eq!(decoder_start(&toy.cfg).unwrap(), d);
                    let r = suffix_rows(&toy.cfg, kept).unwrap();
                    // the oracle under the cone's rows
                    let exact = toy.oracle(r);
                    // the kept rows of the last layer are exact
                    let last_rows = (kept as u64).min(n) as usize;
                    let n_usize = n as usize;
                    for p in 0..last_rows {
                        assert!(exact[(layers as usize - 1) * n_usize + (n_usize - last_rows + p)]);
                    }
                    // every decoder layer's last window rows are exact
                    for l in d as usize..layers as usize {
                        let rows_l = (layer_rows_of(&toy.cfg, kept, l as u32, n as u32).unwrap()
                            as u64)
                            .min(n) as usize;
                        let lo = n_usize - rows_l;
                        let win = (w as usize).min(rows_l);
                        for p in 0..win {
                            assert!(exact[l * n_usize + (lo + rows_l - win + p)]);
                        }
                        // and so is every row the layer computes
                        for p in 0..rows_l {
                            assert!(exact[l * n_usize + (lo + p)]);
                        }
                    }
                    // one row fewer: the decoder's first layer's first row loses its input
                    let short = toy.oracle(r - 1);
                    let mut any_wrong = false;
                    for p in 0..last_rows {
                        if !short[(layers as usize - 1) * n_usize + (n_usize - last_rows + p)] {
                            any_wrong = true;
                        }
                    }
                    assert!(any_wrong);
                    // layerRows never drops a row the oracle needs: each layer's cone holds the next one's window
                    for l in d as usize..layers as usize - 1 {
                        let here = layer_rows_of(&toy.cfg, kept, l as u32, n as u32).unwrap();
                        let next = layer_rows_of(&toy.cfg, kept, l as u32 + 1, n as u32).unwrap();
                        assert!(here >= next);
                        assert!(next + (w - 1) <= here + (w - 1));
                        // the window the next layer reads lies inside this layer's computed rows
                        let lo = n as u32 - next;
                        let wlo = lo.saturating_sub(w - 1);
                        assert!(wlo >= n as u32 - here);
                    }
                }
            }
        }
    }

    /// Mirrors suffix_test.zig:134: the snapshot replay's cone's rows before
    /// the save, or none.
    #[test]
    fn the_snapshot_replays_the_cones_rows_before_the_save_or_none() {
        let cfg = CedConfig::default();
        let r = suffix_rows(&cfg, 1).unwrap();
        // a prompt of 4,096 tokens: S = 4,080, the cone's rows [S - R, S)
        let rep = snapshot_replay(4096, 0, 1).unwrap().unwrap();
        assert_eq!(rep.s, 4080);
        assert_eq!(rep.r0, 4080 - u64::from(r));
        assert_eq!(rep.s - rep.r0, u64::from(r));
        // a resumed prompt: the segment since the resume is shorter than the cone, so no replay
        assert_eq!(snapshot_replay(4096, 4000, 1), Ok(None));
        // a segment at least the cone long: the replay reaches back before the resume point
        let long = snapshot_replay(8192, 0, 1).unwrap().unwrap();
        assert_eq!(long.s, 8176);
        assert_eq!(long.r0, 8176 - u64::from(r));
        // a prompt too short to snapshot: no save, no replay
        assert_eq!(snapshot_replay(60, 0, 1), Ok(None));
    }

    /// Mirrors ced.zig:224: CED restore or rewind cannot reuse stale rows before
    /// the replacement segment.
    #[test]
    fn ced_restore_or_rewind_cannot_reuse_stale_rows_before_the_replacement_segment() {
        let old: Vec<u32> = (0..300).map(|i| i + 1).collect();
        let replacement = [901u32, 902, 903, 904];
        // Both a backward restore and a forward gap invalidate the old
        // contiguous history.
        for restart in [16u64, 127, 128, 255, 512] {
            let mut stash = Stash::default();
            stash.extend(0, &old);
            stash.extend(restart, &replacement);
            assert!(!stash.covers(restart - 1, restart + replacement.len() as u64));
            assert!(stash.covers(restart, restart + replacement.len() as u64));
            let mut got = [0u32; 4];
            stash.tail(restart, restart + replacement.len() as u64, &mut got);
            assert_eq!(got, replacement);
        }
    }
}
