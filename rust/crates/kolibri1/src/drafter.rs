//! Host pieces of Kolibri-1's published EAGLE-3 drafter: the release adapter,
//! its device byte accounting, EAGLE-3 dims/scratch/stream sizes, memory
//! admission and slot-table growth.
//!
//! Port of the host half of `zig/src/families/kolibri1/drafter.zig`
//! (`target_repo`, `chain`, `hold_streams`, `adapter`, `growSlots`,
//! `Drafter.dimsOf`, `Drafter.weightBytes`, `Drafter.need`, `Drafter.Load`,
//! `Drafter.tapRowBytes`, `Drafter.admit`, and the EAGLE-3 `Dims` arithmetic
//! from `cuda/eagle3.zig`). CUDA weights, caches, timing passes and the drafter
//! contract's device passes need a driver and are not part of this slice.

use tensorfold_core::drafter_published::{self as published, Target};
use tensorfold_core::drafter_release::{self as release, Adapter, Config as ReleaseConfig};

/// The one checkpoint of model type kolibri1: the target a published release
/// names.
///
/// Upstream: `drafter.zig:19  pub const target_repo`.
pub const TARGET_REPO: &str = "Aleph-Alpha/Kolibri-1";
/// Chain steps an eagle3 release may serve a round.
///
/// Upstream: `drafter.zig:20  const chain = release.most_chain`.
pub const CHAIN: usize = release::MOST_CHAIN as usize;
/// Stream counts a hold pass is timed at.
///
/// Upstream: `drafter.zig:22  const hold_streams`.
pub const HOLD_STREAMS: [u32; 4] = [1, 2, 4, 8];
/// Rows one pass takes (cuda/eagle3.zig:15 `pass_rows`).
pub const PASS_ROWS: usize = 256;
/// Key chunk of the window attention scratch (cuda/window_attention.zig:53).
const CHUNK_KEYS: usize = 256;

/// The target the server loaded, as a release's adapter compares it.
///
/// Upstream: `drafter.zig:25  pub fn adapter`.
#[must_use]
pub fn adapter(c: &crate::config::Config) -> Adapter {
    Adapter {
        layers: c.layers as u32,
        hidden: c.hidden as u32,
        vocab: c.vocab as u32,
        embed_scale: 1.0,
        tied: false,
        softcap: None,
        head_bias: false,
    }
}

/// The passes' shapes for release config `c` and a draft vocabulary of
/// `vocab` rows.
///
/// Upstream: `drafter.zig:102  fn dimsOf` (and `cuda/eagle3.zig:21  Dims`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dims {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub layers: usize,
    pub taps: usize,
    pub vocab: usize,
    pub window: usize,
    pub chain: usize,
    pub eps: f32,
}

impl Dims {
    fn att(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Ring rows a stream keeps: a pass's rows and a chain written before the
    /// first row reads its window.
    ///
    /// Upstream: `eagle3.zig:38  pub fn ring`.
    #[must_use]
    pub fn ring(&self) -> usize {
        (self.window + PASS_ROWS + self.chain).div_ceil(64) * 64
    }

    /// Device bytes one stream's keys and values take (every layer's) and its
    /// last output.
    ///
    /// Upstream: `eagle3.zig:43  pub fn streamBytes`.
    #[must_use]
    pub fn stream_bytes(&self) -> usize {
        2 * self.layers * self.ring() * self.att() * 2 + self.hidden * 2
    }

    /// Positions before a row that its read reaches through every layer.
    ///
    /// Upstream: `eagle3.zig:53  pub fn reach`.
    #[must_use]
    pub fn reach(&self) -> usize {
        self.layers * (self.window - 1)
    }

    fn wide(&self) -> bool {
        self.head_dim == 256 || self.head_dim == 512
    }

    fn chunks(&self, ring: usize) -> usize {
        if self.window > 0 {
            (self.window + CHUNK_KEYS - 2) / CHUNK_KEYS + 1
        } else {
            ring.div_ceil(CHUNK_KEYS)
        }
    }

    fn tiles(&self) -> usize {
        if self.window > 0 {
            (self.window + 62) / 64 + 1
        } else {
            (self.ring().div_ceil(64)) + 1
        }
    }

    /// The fp32 partials window_attention's decode writes (cuda/window_attention.zig:152
    /// `scratchBytes`).
    fn attention_scratch(&self, rows: usize) -> usize {
        let h = self.heads;
        let hk = self.heads;
        let d = self.head_dim;
        if self.wide() {
            let parts = rows * hk * self.chunks(self.ring()) * (h / hk);
            parts * d * 4 + 2 * parts * 4
        } else if d == 128 {
            16 // the tensor-core form keeps its partials in shared memory
        } else {
            let parts = rows * hk * self.tiles() * (h / hk);
            parts * d * 4 + 2 * parts * 4
        }
    }

    fn scratch(&self) -> [usize; 20] {
        let n = PASS_ROWS;
        let h = self.hidden;
        let wide = (self.taps * h).max((3 * self.att()).max(2 * self.ffn));
        let rows_att = n * self.att() * 2;
        [
            n * self.taps * h * 2,
            n * 4,
            n * 4,
            n * 4,
            n * self.chain * 4,
            n * 2 * h * 2,
            n * h * 2,
            n * h * 2,
            n * wide * 4,
            n * h * 4,
            n * h * 2,
            3 * rows_att,
            rows_att,
            rows_att,
            rows_att,
            rows_att,
            n * 2 * self.ffn * 2,
            n * self.ffn * 2,
            self.attention_scratch(n),
            n * self.vocab * 4,
        ]
    }

    /// Device bytes the scratch takes, each buffer at least 256.
    ///
    /// Upstream: `eagle3.72  pub fn scratchBytes`.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        self.scratch().iter().map(|&b| b.max(256)).sum()
    }
}

/// The passes' shapes for release config `c` and a draft vocabulary of
/// `vocab` rows.
///
/// Upstream: `drafter.zig:102  fn dimsOf`.
#[must_use]
pub fn dims_of(c: &ReleaseConfig, vocab: usize) -> Dims {
    let s = &c.drafter;
    Dims {
        hidden: s.hidden as usize,
        heads: s.heads as usize,
        head_dim: s.head_dim as usize,
        ffn: s.ffn as usize,
        layers: s.layers as usize,
        taps: c.taps.ids.len(),
        vocab,
        window: s.window as usize,
        chain: CHAIN,
        eps: s.eps as f32,
    }
}

/// Device bytes `upload` puts, from the shapes `core.drafter_layout` checked
/// (projections bf16, norms fp32).
///
/// Upstream: `drafter.zig:108  pub fn weightBytes`.
#[must_use]
pub fn weight_bytes(c: &ReleaseConfig, vocab: usize) -> usize {
    let s = &c.drafter;
    let d = s.hidden as usize;
    let att = s.heads as usize * s.head_dim as usize;
    let t = c.target.hidden as usize;
    let layer = [
        3 * att * d * 2,
        d * att * 2,
        2 * s.ffn as usize * d * 2,
        d * s.ffn as usize * 2,
        d * 4,
        d * 4,
    ];
    let rest = [
        vocab * 4,
        vocab * d * 2,
        d * c.taps.ids.len() * t * 2,
        d * (t + d) * 2,
        d * 4,
        (s.head_dim as usize / 2) * 4,
    ];
    let mut sum = 0usize;
    for b in layer {
        sum += s.layers as usize * b.max(256);
    }
    for b in rest {
        sum += b.max(256);
    }
    sum
}

/// Device bytes the drafter takes beside `slots` streams: weights, scratch,
/// each slot's caches and a timing slot's.
///
/// Upstream: `drafter.zig:122  pub fn need`.
#[must_use]
pub fn need(c: &ReleaseConfig, vocab: usize, slots: usize) -> usize {
    let dm = dims_of(c, vocab);
    weight_bytes(c, vocab) + dm.scratch_bytes() + (slots + 1) * dm.stream_bytes()
}

/// What a load holds once served, read before the drafter allocates anything.
///
/// Upstream: `drafter.zig:128  pub const Load`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Load {
    /// The streams `reserve()` gets at most, if known now.
    pub slots: usize,
    /// The first stream's target window, made after the drafter.
    pub first: u64,
    /// Drafter slots allocated at open.
    pub now: usize,
    /// The budget's room now (None: unread).
    pub left: Option<u64>,
    /// Rows of the taps the target keeps, allocated before the pool plan.
    pub tap_rows: usize,
}

/// Bytes of one tap row: every tapped layer's target hidden values, bf16.
///
/// Upstream: `drafter.zig:137  pub fn tapRowBytes`.
#[must_use]
pub fn tap_row_bytes(c: &ReleaseConfig) -> usize {
    c.taps.ids.len() * c.target.hidden as usize * 2
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterError {
    DrafterPastMemory,
}

impl DrafterError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            DrafterError::DrafterPastMemory => "DrafterPastMemory",
        }
    }
}

impl std::fmt::Display for DrafterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for DrafterError {}

/// `need`, the target's tap rows and the first window when `load.left` holds
/// them, else DrafterPastMemory. Takes numbers only: no allocator, no device.
///
/// Upstream: `drafter.zig:142  pub fn admit`.
///
/// # Errors
/// [`DrafterError::DrafterPastMemory`] when the budget leaves less.
pub fn admit(c: &ReleaseConfig, vocab: usize, load: Load) -> Result<usize, DrafterError> {
    let bytes = need(c, vocab, load.slots) + load.tap_rows * tap_row_bytes(c) + load.first as usize;
    if let Some(left) = load.left {
        if (left as usize) < bytes {
            return Err(DrafterError::DrafterPastMemory);
        }
    }
    Ok(bytes)
}

/// `free` as `n` slots, every one free but the last (the timing slot); the old
/// table is replaced only once the new one is allocated.
///
/// Upstream: `drafter.zig:36  fn growSlots`.
///
/// # Errors
/// [`TryReserveError`] when the grown table cannot be allocated; `free` is kept.
pub fn grow_slots(
    free: &mut Vec<bool>,
    n: usize,
) -> Result<(), std::collections::TryReserveError> {
    let mut grown = Vec::new();
    grown.try_reserve_exact(n)?;
    grown.resize(n, true);
    if n > 0 {
        grown[n - 1] = false;
    }
    *free = grown;
    Ok(())
}

/// Parse a published drafter config as Kolibri-1's adapter sees it.
///
/// Upstream: `drafter.zig:71  published.Release.open` config half (tests).
///
/// # Errors
/// The core release parse refusal.
pub fn parse_published(
    text: &str,
    target: &crate::config::Config,
) -> Result<ReleaseConfig, release::Error> {
    let mut why = release::Why::default();
    published::parse(
        text,
        Target {
            repo: TARGET_REPO,
            adapter: adapter(target),
        },
        &mut why,
    )
    .map(|p| p.config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;
    use crate::taps;

    /// Upstream: `drafter.zig:425  test "the loaded Kolibri-1 is the adapter its published drafters were trained against"`.
    #[test]
    fn the_loaded_kolibri_1_is_the_adapter_its_published_drafters_were_trained_against() {
        let mut why = config::Why::default();
        let c = config::parse(config::PINNED, &mut why).unwrap();
        let a = adapter(&c);
        assert_eq!(a.layers, 50);
        assert_eq!(a.hidden, 2560);
        assert_eq!(a.vocab, 128_000);
        assert_eq!(a.embed_scale, 1.0);
        assert!(!a.tied && a.softcap.is_none() && !a.head_bias);
    }

    const PUBLISHED: &str = r#"{"architecture": "kolibri1-eagle3-drafter", "target": "Aleph-Alpha/Kolibri-1",
 "drafter": {"hidden": 2560, "heads": 20, "head_dim": 128, "ffn": 4096, "eps": 1e-06, "theta": 10000.0,
  "layers": 1, "taps": 3}, "taps": [44, 47, 49], "draft_vocab": "draft_vocab.json", "draft_vocab_size": 32768}"#;

    fn pinned() -> config::Config {
        let mut why = config::Why::default();
        config::parse(config::PINNED, &mut why).unwrap()
    }

    /// Upstream: `drafter.zig:435  test "the drafter's device bytes come from its config alone; one byte short refuses by name, nothing allocated"`.
    #[test]
    fn the_drafters_device_bytes_come_from_its_config_alone_one_byte_short_refuses_by_name_nothing_allocated()
    {
        let kc = pinned();
        let c = parse_published(PUBLISHED, &kc).unwrap();
        let v = 32768;
        assert_eq!(weight_bytes(&c, v), 348_813_568);
        let stream: usize = 2 * 2368 * 2560 * 2 + 2560 * 2;
        let dm = dims_of(&c, v);
        assert_eq!(dm.scratch_bytes(), 70_528_256);
        assert_eq!(dm.stream_bytes(), stream);
        let one = need(&c, v, 1);
        assert_eq!(one, 348_813_568 + 70_528_256 + 2 * stream);
        assert_eq!(
            admit(
                &c,
                v,
                Load {
                    slots: 1,
                    now: 2,
                    left: Some(one as u64 - 1),
                    ..Load::default()
                }
            ),
            Err(DrafterError::DrafterPastMemory)
        );
        assert_eq!(
            admit(
                &c,
                v,
                Load {
                    slots: 1,
                    now: 2,
                    left: Some(one as u64),
                    ..Load::default()
                }
            ),
            Ok(one)
        );
        assert_eq!(
            admit(
                &c,
                v,
                Load {
                    slots: 8,
                    now: 9,
                    left: None,
                    ..Load::default()
                }
            ),
            Ok(one + 7 * stream)
        );
    }

    /// Upstream: `drafter.zig:461  test "DrafterPastMemory: --parallel 8 on pages counts 9 drafter slots and the first window, nothing allocated before"`.
    #[test]
    fn drafter_past_memory_parallel_8_on_pages_counts_9_drafter_slots_and_the_first_window_nothing_allocated_before()
    {
        let kc = pinned();
        let c = parse_published(PUBLISHED, &kc).unwrap();
        let v = 32768;
        let stream: usize = 2 * 2368 * 2560 * 2 + 2560 * 2;
        let window: u64 = 3 << 30; // the first stream's paged window, made after the drafter
        let final_ = 348_813_568 + 70_528_256 + 9 * stream + window as usize;
        let fixed = Load {
            slots: 8,
            first: window,
            now: 2,
            left: Some(final_ as u64 - 1),
            tap_rows: 0,
        };
        assert_eq!(admit(&c, v, fixed), Err(DrafterError::DrafterPastMemory));
        // the old check (one stream, no window) let this budget through
        assert!(admit(
            &c,
            v,
            Load {
                slots: 1,
                now: 2,
                left: Some(final_ as u64 - 1),
                ..Load::default()
            }
        )
        .is_ok());
        assert_eq!(
            admit(
                &c,
                v,
                Load {
                    slots: 8,
                    first: window,
                    now: 2,
                    left: Some(final_ as u64),
                    tap_rows: 0
                }
            ),
            Ok(final_)
        );
    }

    /// Upstream: `drafter.zig:489  test "DrafterPastMemory: the target's tap ring for 64 paged slots and a prompt chunk's tap rows count, one byte short"`.
    #[test]
    fn drafter_past_memory_the_targets_tap_ring_for_64_paged_slots_and_a_prompt_chunks_tap_rows_count_one_byte_short()
    {
        let kc = pinned();
        let c = parse_published(PUBLISHED, &kc).unwrap();
        let v = 32768;
        // paged: the ring spans every slot a round can name (64), a forward's tap rows a prompt chunk (8,192)
        let prompt_rows = 8192usize;
        let round_rows = 64usize;
        let rows = taps::held_rows(prompt_rows, round_rows);
        let ring: usize = 64 * (256 + 64) * 3 * 2560 * 2;
        let chunk: usize = 8192 * 3 * 2560 * 2 + 2048 * 3 * 2560 * 2;
        assert_eq!(ring + chunk, rows * tap_row_bytes(&c));
        let stream: usize = 2 * 2368 * 2560 * 2 + 2560 * 2;
        let window: u64 = 3 << 30;
        let untapped = 348_813_568 + 70_528_256 + 9 * stream + window as usize;
        let enough = untapped + ring + chunk;
        let mut load = Load {
            slots: 8,
            first: window,
            now: 2,
            left: Some(enough as u64 - 1),
            tap_rows: rows,
        };
        assert_eq!(admit(&c, v, load), Err(DrafterError::DrafterPastMemory));
        load.left = Some(enough as u64);
        assert_eq!(admit(&c, v, load), Ok(enough));
        // control: without the taps the same one-byte-short budget is admitted
        load = Load {
            slots: 8,
            first: window,
            now: 2,
            left: Some(enough as u64 - 1),
            tap_rows: 0,
        };
        assert_eq!(admit(&c, v, load), Ok(untapped));
    }

    /// Upstream: `drafter.zig:523  test "reserve's slot table: a larger reserve that fails to allocate keeps the smaller table, freed once at teardown"`.
    /// Adaptation: safe owned `Vec`s replace the FailingAllocator balance; an
    /// unrepresentable grow returns TryReserveError before touching `free`.
    #[test]
    fn reserves_slot_table_a_larger_reserve_that_fails_to_allocate_keeps_the_smaller_table_freed_once_at_teardown()
    {
        let mut free: Vec<bool> = Vec::new();
        grow_slots(&mut free, 3).unwrap();
        assert_eq!(free, [true, true, false]);
        assert!(grow_slots(&mut free, usize::MAX).is_err());
        assert_eq!(free, [true, true, false]);
    }

    /// Port-added: EAGLE-3 dims agree with the published ring/stream/reach
    /// formulas.
    #[test]
    fn port_added_eagle3_dims_ring_stream_and_reach() {
        let d = Dims {
            hidden: 2560,
            heads: 20,
            head_dim: 128,
            ffn: 4096,
            layers: 1,
            taps: 3,
            vocab: 32768,
            window: 2048,
            chain: 8,
            eps: 1e-6,
        };
        assert_eq!(d.ring(), 2368);
        assert!(d.ring() >= d.window + PASS_ROWS + d.chain && d.ring() % 64 == 0);
        assert_eq!(d.stream_bytes(), 2 * 2368 * 2560 * 2 + 2560 * 2);
        assert_eq!(d.reach(), 2047);
        assert_eq!(
            crate::drafter::Dims {
                layers: 1,
                window: 2048,
                ..d
            }
            .reach(),
            2047
        );
    }
}
