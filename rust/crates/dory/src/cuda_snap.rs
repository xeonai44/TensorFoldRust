//! A stream's attention caches at a prompt position: 8 + 20 L + 8 per_loop
//! caches, the sliding ones copied as rings.
//!
//! Port of the host planning of `zig/src/families/dory/cuda_snap.zig` (278
//! lines): `Mode`/`Key`/`keyOf`/`sameKey` `:10`-`:21`, `Saved` `:24`-`:35`,
//! `tail` `:38`-`:40`, `bytes` `:43`-`:45`, `copied` `:48`-`:53`, `chunk`
//! `:56`-`:58`, `regions` `:60`-`:62`, `blobPages` `:65`-`:67`, `fullCache`
//! `:70`-`:77`, `each` `:80`-`:108`, `pieceAt` `:127`-`:130`, and the three
//! host walks `:197`, `:230`, `:266`. Device storage (`DeviceBuffer`),
//! `blank`, `save`, `saveRings`, the device-copy half of `restore`, and
//! `drop` stay unported.

use crate::config::{Config, Kind};
use crate::cuda_pages::{Paging, TOKENS};
use crate::schedule::Schedule;
use tensorfold_core::kv_prompts::Blob;

/// What a state was made under: its loop count and KV mode (a state never
/// crosses either).
/// Upstream: `cuda_snap.zig:10  pub const Key`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Key {
    pub loops: u8,
    pub mode: Mode,
}

/// per_loop is the only mode served (last_loop is refused at config parse).
/// Upstream: `cuda_snap.zig:12  pub const Mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    #[default]
    PerLoop = 0,
}

/// The key every state of a model at `c` carries.
///
/// Upstream: `cuda_snap.zig:15  pub fn keyOf`.
#[must_use]
pub fn key_of(c: &Config) -> Key {
    Key {
        loops: c.loops as u8,
        mode: Mode::PerLoop,
    }
}

/// Whether two states share a loop count and KV mode.
///
/// Upstream: `cuda_snap.zig:19  pub fn sameKey`.
#[must_use]
pub fn same_key(a: Key, b: Key) -> bool {
    a.loops == b.loops && a.mode == b.mode
}

/// A kept state: per cache K then V, full caches' `[from, at)`, sliding
/// rings' last positions; `[0, from)` the store's.
///
/// Upstream: `cuda_snap.zig:24  pub const Saved`.
/// Labelled adaptation: the device `DeviceBuffer` is host planning only, so
/// `buf` records whether the state owns a buffer and `blob` is owned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Saved {
    pub at: u32,
    pub key: Key,
    pub has_buf: bool,
    pub from: u32,
    /// The copied rows in pages the store holds (TF_KV_SHARE), else empty.
    pub blob: Vec<u32>,
}

/// The model facts `bytes`, `each`, `blob_pages` and `restore` read.
///
/// Labelled adaptation: upstream `*fwd.Model`; the host view carries only the
/// config, schedule, cache geometry and device addresses.
pub struct ModelView<'a> {
    pub c: &'a Config,
    pub sched: &'a Schedule,
    pub context: usize,
    pub paged: bool,
    pub paging: Option<&'a Paging>,
    pub ring: usize,
    pub k: &'a [u64],
    pub v: &'a [u64],
}

impl ModelView<'_> {
    /// Cache `i`'s positions a slot: the context (full) or the ring (sliding).
    /// Upstream: `cuda_model.zig:108  pub fn cacheLen`.
    #[must_use]
    pub fn cache_len(&self, i: usize) -> usize {
        if self.sched.cache_kind[i] == Kind::Full {
            self.context
        } else {
            self.ring
        }
    }
}

/// Positions a sliding ring keeps at `at`: a later row at `at` or past reads
/// keys from `at - window + 1` on.
///
/// Upstream: `cuda_snap.zig:38  pub fn tail`.
#[must_use]
pub fn tail(window: usize, at: usize) -> usize {
    at.min(window - 1)
}

/// Bytes a state at `at` takes.
///
/// Upstream: `cuda_snap.zig:43  pub fn bytes`.
#[must_use]
pub fn bytes(m: &ModelView<'_>, at: usize) -> u64 {
    copied(m, at, 0)
}

/// Bytes a state at `at` copies with full caches from `from`.
///
/// Upstream: `cuda_snap.zig:48  fn copied`.
#[must_use]
pub fn copied(m: &ModelView<'_>, at: usize, from: usize) -> u64 {
    let row = m.c.kv_dim() * 2;
    let mut n: usize = 0;
    for &kind in &m.sched.cache_kind[..m.sched.caches] {
        n +=
            2 * if kind == Kind::Full {
                at - from
            } else {
                tail(m.c.window, at)
            } * row;
    }
    n as u64
}

/// The bytes a page holds in one full cache's K or V.
///
/// Upstream: `cuda_snap.zig:56  fn chunk`.
#[must_use]
pub fn chunk(m: &ModelView<'_>) -> u64 {
    (TOKENS * m.c.kv_dim() * 2) as u64
}

/// K and V regions of the full caches.
///
/// Upstream: `cuda_snap.zig:60  fn regions`.
#[must_use]
pub fn regions(m: &ModelView<'_>) -> usize {
    2 * m.sched.cache_count(Kind::Full)
}

/// Pages a state at `at` takes when the store holds its full rows and its
/// rings are kept in pool pages.
///
/// Upstream: `cuda_snap.zig:65  pub fn blobPages`.
#[must_use]
pub fn blob_pages(m: &ModelView<'_>, at: usize) -> usize {
    Blob::pages_for(copied(m, at, at), chunk(m), regions(m))
}

/// Cache index of the `j`th full cache.
///
/// Upstream: `cuda_snap.zig:70  fn fullCache`.
///
/// # Panics
/// When `j` is not below the full-cache count.
#[must_use]
pub fn full_cache(m: &ModelView<'_>, j: usize) -> usize {
    let mut n: usize = 0;
    for (i, &kind) in m.sched.cache_kind[..m.sched.caches].iter().enumerate() {
        if kind == Kind::Full {
            if n == j {
                return i;
            }
            n += 1;
        }
    }
    unreachable!("full cache index out of range");
}

/// One copy a run: device address, snapshot offset and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub dev: u64,
    pub off: usize,
    pub len: usize,
}

/// Each cache, K then V, of `slot`: rings' last rows, full caches'
/// `[from, at)`, one copy a run, in order.
///
/// Upstream: `cuda_snap.zig:80  pub fn each`.
/// Labelled adaptation: upstream invokes a copy callback; the host plan
/// returns the runs it would copy.
///
/// # Panics
/// When paged full-cache table indexing falls outside `pg.ids`, as upstream's
/// direct slice indexing does.
#[must_use]
pub fn each(m: &ModelView<'_>, slot: usize, at: usize, from: usize) -> Vec<Run> {
    let rb = m.c.kv_dim() * 2;
    let mut runs = Vec::new();
    let mut off: usize = 0;
    for i in 0..m.sched.caches {
        for cache in [m.k, m.v] {
            let full = m.sched.cache_kind[i] == Kind::Full;
            let len = m.cache_len(i);
            if full {
                if let Some(pg) = m.paging {
                    let per_slot = pg.per_slot;
                    let mut q = from;
                    while q < at {
                        let id = pg.ids[slot * per_slot + q / TOKENS];
                        let mut end = (q / TOKENS + 1) * TOKENS;
                        while end < at
                            && pg.ids[slot * per_slot + end / TOKENS]
                                == id.wrapping_add(((end - q) / TOKENS) as u32)
                        {
                            end += TOKENS;
                        }
                        let run = at.min(end) - q;
                        runs.push(Run {
                            dev: cache[i]
                                .wrapping_add(((id as usize * TOKENS + q % TOKENS) * rb) as u64),
                            off,
                            len: run * rb,
                        });
                        off += run * rb;
                        q += run;
                    }
                    continue;
                }
            }
            let base = cache[i].wrapping_add((slot * len * rb) as u64);
            let mut p = if full {
                from
            } else {
                at - tail(m.c.window, at)
            };
            while p < at {
                let row = p % len;
                let run = (at - p).min(len - row);
                runs.push(Run {
                    dev: base.wrapping_add((row * rb) as u64),
                    off,
                    len: run * rb,
                });
                off += run * rb;
                p += run;
            }
        }
    }
    runs
}

/// A full-cache region's row piece: region r is full cache r / 2's K (even)
/// or V (odd) at page id `id`.
///
/// Upstream: `cuda_snap.zig:127  fn pieceAt`.
#[must_use]
pub fn piece_at(m: &ModelView<'_>, region: usize, id: u32) -> u64 {
    let i = full_cache(m, region / 2);
    let base = if region % 2 == 0 { m.k[i] } else { m.v[i] };
    base.wrapping_add(u64::from(id) * chunk(m))
}

/// Why a host state operation refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapError {
    /// Upstream `error.StateOfAnotherLoopCount`.
    StateOfAnotherLoopCount,
    /// Upstream `error.PastContext`.
    PastContext,
    /// Upstream `error.NotAtMark`.
    NotAtMark,
}

impl std::fmt::Display for SnapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SnapError::StateOfAnotherLoopCount => "StateOfAnotherLoopCount",
            SnapError::PastContext => "PastContext",
            SnapError::NotAtMark => "NotAtMark",
        })
    }
}

impl std::error::Error for SnapError {}

/// Make `slot`'s caches hold `k`'s state, returning the copy plan.
///
/// Upstream: `cuda_snap.zig:167  pub fn restore`.
/// Labelled adaptation: the device copy is represented by the returned runs.
///
/// # Errors
/// [`SnapError::StateOfAnotherLoopCount`] when the state's key differs, or
/// [`SnapError::PastContext`] when its position exceeds the context.
pub fn restore(m: &ModelView<'_>, slot: usize, k: &Saved) -> Result<Vec<Run>, SnapError> {
    if !same_key(k.key, key_of(m.c)) {
        return Err(SnapError::StateOfAnotherLoopCount);
    }
    if k.at as usize > m.context {
        return Err(SnapError::PastContext);
    }
    Ok(each(m, slot, k.at as usize, k.from as usize))
}

/// Validate `save`'s position (`at != 0 && at <= context`) and return the
/// state's copy plan.
///
/// Upstream: `cuda_snap.zig:145  pub fn save`'s guards and `each`.
///
/// # Errors
/// [`SnapError::NotAtMark`] when `at` is zero or past the context.
pub fn save_plan(
    m: &ModelView<'_>,
    slot: usize,
    at: u32,
    from: u32,
    blob: &[u32],
) -> Result<(Saved, Vec<Run>), SnapError> {
    if at == 0 || at as usize > m.context {
        return Err(SnapError::NotAtMark);
    }
    let saved = Saved {
        at,
        key: key_of(m.c),
        has_buf: blob.is_empty(),
        from,
        blob: blob.to_vec(),
    };
    let runs = each(m, slot, at as usize, from as usize);
    Ok((saved, runs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};
    use crate::cuda_model::{PROMPT_ROWS, ring_size};
    use crate::schedule;

    fn pinned(loops: usize) -> Config {
        let text = config::pinned_text();
        let mut why = Why::default();
        config::parse(&text, &mut why)
            .unwrap()
            .with_loops(loops)
            .unwrap()
    }

    /// Mirrors `cuda_snap.zig:197` test "a state holds every full cache's
    /// positions and each ring's last window - 1, wrapped runs in order".
    #[test]
    fn a_state_holds_every_full_caches_positions_and_each_rings_last_window_minus_one() {
        let c = pinned(2);
        let sched = schedule::build(&c);
        let ring = ring_size(PROMPT_ROWS, c.window);
        let ks = vec![1u64 << 32; 64];
        let vs = vec![1u64 << 32; 64];
        let m = ModelView {
            c: &c,
            sched: &sched,
            context: 8192,
            paged: false,
            paging: None,
            ring,
            k: &ks[..sched.caches],
            v: &vs[..sched.caches],
        };
        let at = 4000usize; // ring of 3072: 2977..3071 then 0..927
        let rb = c.kv_dim() * 2;
        assert_eq!(8 + 20 * 2 + 8, sched.caches);
        assert_eq!((2 * (14 * at + 42 * 1023) * rb) as u64, bytes(&m, at));
        let runs = each(&m, 1, at, 0);
        assert_eq!(2 * (14 + 42 * 2), runs.len());
        let r0 = runs[0];
        assert_eq!(
            r0,
            Run {
                dev: (1u64 << 32) + ((3072 + (at - 1023) % 3072) * rb) as u64,
                off: 0,
                len: (3072 - (at - 1023) % 3072) * rb,
            }
        );
        assert_eq!(
            Run {
                dev: (1u64 << 32) + (3072 * rb) as u64,
                off: r0.len,
                len: (at % 3072) * rb,
            },
            runs[1]
        );
        let total: usize = runs.iter().map(|r| r.len).sum();
        assert_eq!(bytes(&m, at), total as u64);
    }

    /// Mirrors `cuda_snap.zig:230` test "TF_KV_SHARE: a state's rings fill
    /// whole pages, no full row in it, each chunk one full cache's K or V of
    /// a page".
    #[test]
    fn tf_kv_share_state_rings_fill_whole_pages_and_each_chunk_is_one_cache_region() {
        let c = pinned(2);
        let sched = schedule::build(&c);
        let ring = ring_size(PROMPT_ROWS, c.window);
        let ks = vec![1u64 << 40; 64];
        let vs = vec![1u64 << 40; 64];
        let m = ModelView {
            c: &c,
            sched: &sched,
            context: 8192,
            paged: false,
            paging: None,
            ring,
            k: &ks[..sched.caches],
            v: &vs[..sched.caches],
        };
        let page = TOKENS * 2 * c.kv_dim() * 2 * sched.cache_count(Kind::Full);
        assert_eq!(14usize << 20, page);
        let rings = copied(&m, 4096, 4096);
        assert_eq!((2 * 42 * 1023 * c.kv_dim() * 2) as u64, rings);
        assert_eq!(
            (rings as usize).div_ceil(page) as u64,
            blob_pages(&m, 4096) as u64
        );
        assert_eq!(12, blob_pages(&m, 4096));
        assert_eq!(
            bytes(&m, 4096),
            rings + (14 * 4096 * 2 * c.kv_dim() * 2) as u64
        );
        let full0 = full_cache(&m, 0);
        assert_eq!(ks[full0] + 7 * chunk(&m), piece_at(&m, 0, 7));
        assert_eq!(vs[full0] + 7 * chunk(&m), piece_at(&m, 1, 7));
        let last = full_cache(&m, 13);
        assert_eq!(vs[last] + 2 * chunk(&m), piece_at(&m, regions(&m) - 1, 2));
        let runs = each(&m, 0, 4096, 4096);
        let total: usize = runs.iter().map(|r| r.len).sum();
        assert_eq!(rings, total as u64);
    }

    /// Mirrors `cuda_snap.zig:266` test "a state's key carries the loop count
    /// and KV mode: another loop count's state is refused".
    #[test]
    fn a_states_key_carries_the_loop_count_and_kv_mode() {
        let two = key_of(&pinned(2));
        let four = key_of(&pinned(4));
        assert!(same_key(two, two));
        assert!(!same_key(two, four));
        let c = pinned(4);
        let sched = schedule::build(&c);
        let m = ModelView {
            c: &c,
            sched: &sched,
            context: 8192,
            paged: false,
            paging: None,
            ring: ring_size(PROMPT_ROWS, c.window),
            k: &[],
            v: &[],
        };
        let k = Saved {
            at: 10,
            key: two,
            has_buf: false,
            from: 0,
            blob: Vec::new(),
        };
        assert_eq!(Err(SnapError::StateOfAnotherLoopCount), restore(&m, 0, &k));
    }

    /// Mirrors the `save` guard (`cuda_snap.zig:148`): zero or past the
    /// context is `NotAtMark`; a valid position returns its plan and key.
    #[test]
    fn save_plan_refuses_positions_off_a_mark() {
        let c = pinned(2);
        let sched = schedule::build(&c);
        let ks = vec![0u64; 64];
        let vs = vec![0u64; 64];
        let m = ModelView {
            c: &c,
            sched: &sched,
            context: 8192,
            paged: false,
            paging: None,
            ring: ring_size(PROMPT_ROWS, c.window),
            k: &ks[..sched.caches],
            v: &vs[..sched.caches],
        };
        assert_eq!(Err(SnapError::NotAtMark), save_plan(&m, 0, 0, 0, &[]));
        assert_eq!(Err(SnapError::NotAtMark), save_plan(&m, 0, 8193, 0, &[]));
        let (saved, runs) = save_plan(&m, 0, 1024, 0, &[]).unwrap();
        assert_eq!(saved.key, key_of(&c));
        assert!(saved.has_buf);
        assert_eq!(
            bytes(&m, 1024),
            runs.iter().map(|r| r.len as u64).sum::<u64>()
        );
    }
}
