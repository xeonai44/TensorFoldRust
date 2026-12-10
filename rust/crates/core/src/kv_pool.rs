//! The paged KV pool's sizing: a layout's groups and pages, the budget the
//! room pays for, and the plan.
//!
//! Port of `zig/src/core/kv_pool.zig:13-187` (the sizing half). The lease,
//! table and pool follow.

use crate::kv_groups::{self as groups, Group};

/// Slots a plan sets aside for snapshots when the caller names no count
/// (kv_pool.zig:76).
pub const MOST_SNAPS: usize = 64;

/// A stream's reservation: pages promised but not yet taken, and the pages
/// it holds in token order (kv_pool.zig:190 Lease).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lease {
    pub promised: usize,
    pub ids: Vec<u32>,
}

/// The bytes of a stream's caches and pages (kv_pool.zig:13).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    /// Bytes a stream holds whatever its length: recurrent states, window
    /// scratch, its page table.
    pub fixed_bytes: u64,
    /// Bytes one token adds across every paged cache and layer.
    pub token_bytes: u64,
    /// Tokens a page holds.
    pub page_tokens: u32,
    /// Bytes of one kept snapshot's slot, outside the pages.
    pub snap_bytes: u64,
    /// Bytes a running stream takes from the pages beside its keys and values.
    pub run_bytes: u64,
    /// Layers `token_bytes` spans (0: not named, one row a token).
    pub full_layers: u32,
    /// A sliding window's rows outside the pool.
    pub window: Option<Group>,
}

impl Layout {
    /// A layout whose full group is `full`, sized by its bytes a row over its
    /// layers (kv_pool.zig:30).
    pub fn of_rows(full: Group, page_tokens: u32, fixed_bytes: u64, snap_bytes: u64) -> Layout {
        Layout {
            fixed_bytes,
            token_bytes: full.bytes(),
            page_tokens,
            snap_bytes,
            run_bytes: 0,
            full_layers: full.layers,
            window: None,
        }
    }

    /// The pool's one group: every row of every paged layer (kv_pool.zig:35).
    pub fn group(&self) -> Group {
        let n = self.full_layers.max(1);
        Group {
            kind: groups::Kind::Full,
            row: self.token_bytes / u64::from(n),
            layers: n,
        }
    }

    /// The groups the load report shows (kv_pool.zig:41).
    pub fn shape(&self) -> groups::Shape {
        groups::Shape {
            full: self.group(),
            named: self.full_layers > 0,
            page_rows: self.page_tokens,
            window: self.window,
            run: self.run_bytes,
            snap: self.snap_bytes,
        }
    }

    pub fn page_bytes(&self) -> u64 {
        self.token_bytes * u64::from(self.page_tokens)
    }

    /// Pages `tokens` rows take (kv_pool.zig:50).
    ///
    /// # Panics
    /// When the layout has no page tokens.
    pub fn pages(&self, tokens: u64) -> usize {
        tokens.div_ceil(u64::from(self.page_tokens)) as usize
    }

    /// Pages a request reserves at admission: its prompt, its reply and one
    /// last verify window, and its run (kv_pool.zig:55).
    pub fn need(&self, prompt: u64, max_tokens: u64, window: u64) -> usize {
        self.pages(prompt + max_tokens + window) + self.run_pages()
    }

    /// Consecutive pages a running stream's `run_bytes` take
    /// (kv_pool.zig:60).
    pub fn run_pages(&self) -> usize {
        groups::state(self.run_bytes, self.page_bytes()).pages as usize
    }
}

/// A family whose unpaged streams allocate a request's rows at open
/// (kv_pool.zig:66).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PerRequest {
    pub layout: Layout,
    /// Rows past the reply: the widest drafted or verify pass.
    pub lookahead: u32,
    /// Buffers that grow with the stream cap but belong to no request.
    pub scratch: u64,
}

/// The --prompt-cache-gib whose bytes hold `states` slots of `slot` bytes,
/// rounded up to a whole GiB (kv_pool.zig:79).
pub fn holding_gib(states: usize, slot: u64) -> u64 {
    (states as u64 * slot + (1 << 30) - 1) >> 30
}

/// What the room at load pays for, in order: the engine's own sequence, the
/// other streams, the prompt cache (kv_pool.zig:84).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    /// What the device grants past the weights.
    pub room: u64,
    /// The engine's own sequence, counted once.
    pub engine: u64,
    /// Streams asked for, the engine's own among them.
    pub lanes: u32,
    /// --parallel named a number: refuse rather than serve fewer.
    pub fixed: bool,
    /// The prompt cache's budget: its snapshot slots and its copied KV.
    pub cache: u64,
    /// Snapshot slots (none: half the cache's bytes in slots); MOST_SNAPS at most.
    pub snaps: Option<usize>,
    /// Rows one stream holds at most (0: no bound).
    pub window: u64,
    /// The engine's own rows are pages too.
    pub engine_paged: bool,
    /// Parts per million of the cache that kept states hold as pool pages.
    pub kept_ppm: u32,
    /// TF_KV_SHARE with a slot a state: `snaps` slots at most.
    pub slots_only: bool,
    /// --prompt-cache-gib named the cache.
    pub asked: bool,
}

/// The streams served, the cache's slots and copied-KV bytes, and the pages
/// left for the streams (kv_pool.zig:110).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub lanes: u32,
    pub snaps: usize,
    pub copied: u64,
    pub pages: usize,
    /// The cache bytes made pages.
    pub kept: u64,
    /// The cache bytes the windows past the engine's own took before it.
    pub taken: u64,
}

/// Why the pool cannot be planned (kv_pool.zig:127).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoStream,
    TooMany,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoStream => "NoStream",
            Error::TooMany => "TooMany",
        })
    }
}

impl std::error::Error for Error {}

/// The prompt cache's split: slots for its snapshots, the rest for their
/// copied KV rows (kv_pool.zig:120).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub snaps: usize,
    pub copied: u64,
}

pub fn split(cache: u64, snap_bytes: u64, named: Option<usize>) -> Split {
    if snap_bytes == 0 {
        // a family without slots: its states are all copies
        return Split {
            snaps: 0,
            copied: cache,
        };
    }
    let snaps = MOST_SNAPS
        .min(named.unwrap_or((cache / 2 / snap_bytes) as usize))
        .min((cache / snap_bytes) as usize);
    Split {
        snaps,
        copied: if snaps > 0 {
            cache - snaps as u64 * snap_bytes
        } else {
            0
        },
    }
}

/// The pool as `room - engine - (lanes - 1) x fixed - snaps x snap_bytes -
/// copied`, a page a stream beside it at least (kv_pool.zig:127).
///
/// # Errors
/// [`Error::NoStream`] when the room cannot hold the engine, or no lanes;
/// [`Error::TooMany`] when a fixed lane count does not fit.
pub fn plan(l: &Layout, b: &Budget) -> Result<Plan, Error> {
    let own = own_pages(l, b);
    if b.engine + own > b.room || b.lanes == 0 {
        return Err(Error::NoStream);
    }
    let mut left = b.room - b.engine - own;
    let extra: u64 = u64::from(b.lanes) - 1;
    let each = l.fixed_bytes + (1 + l.run_pages() as u64) * l.page_bytes();
    let fit = extra.min(left / each);
    if fit < extra && b.fixed {
        return Err(Error::TooMany);
    }
    left -= fit * l.fixed_bytes;
    // TF_KV_SHARE's slots, where an asked cache goes
    let first: u64 = if b.slots_only && !b.asked {
        split(
            b.cache.min(left.saturating_sub(held(l, b, fit, 0))),
            l.snap_bytes,
            b.snaps,
        )
        .snaps as u64
            * l.snap_bytes
    } else {
        0
    };
    // what the windows past the engine's own and the rest of the cache share
    let rest = left - first;
    let cache = first
        + (b.cache - first).min(rest.saturating_sub(held(l, b, fit, windows(l, b, rest) - 1)));
    // what the windows past the engine's own took
    let taken = first + (b.cache - first).min(rest.saturating_sub(held(l, b, fit, 0))) - cache;
    let kept = if b.slots_only {
        cache - split(cache, l.snap_bytes, b.snaps).snaps as u64 * l.snap_bytes
    } else {
        let ppm = u64::from(b.kept_ppm);
        cache / 1_000_000 * ppm + cache % 1_000_000 * ppm / 1_000_000
    };
    let c = split(cache - kept, l.snap_bytes, b.snaps);
    left -= c.snaps as u64 * l.snap_bytes + c.copied;
    let most: u64 = if b.window > 0 {
        (fit + u64::from(b.engine_paged)) * l.pages(b.window) as u64
            + fit * l.run_pages() as u64
            + kept / l.page_bytes()
    } else {
        u64::MAX
    };
    Ok(Plan {
        lanes: (1 + fit) as u32,
        snaps: c.snaps,
        copied: c.copied,
        pages: ((left + own) / l.page_bytes()).min(most) as usize,
        kept,
        taken,
    })
}

/// Whether `b.cache` fits whole in what `plan` leaves it (kv_pool.zig:148).
pub fn holds(l: &Layout, b: &Budget) -> bool {
    let own = own_pages(l, b);
    if b.engine + own > b.room || b.lanes == 0 {
        return false;
    }
    let left = b.room - b.engine - own;
    let each = l.fixed_bytes + (1 + l.run_pages() as u64) * l.page_bytes();
    let fit = (u64::from(b.lanes) - 1).min(left / each);
    // what the cache and the pages share, as in plan
    let rest = left - fit * l.fixed_bytes;
    rest.saturating_sub(held(l, b, fit, windows(l, b, rest) - 1)) >= b.cache
}

/// The --prompt-cache-gib for `n` slots where `b` plans, when asking it keeps
/// all n (else none), and the most it holds (kv_pool.zig:159).
pub fn holding(l: &Layout, b: &Budget, n: usize) -> (Option<u64>, usize) {
    let gib = holding_gib(n, l.snap_bytes);
    // an asked cache comes before every window but the engine's own
    let mut asked = *b;
    asked.asked = true;
    asked.snaps = Some(n);
    asked.cache = gib << 30;
    // clipped to the rest: all n short of the whole GiB
    let keeps = plan(l, &asked).map(|p| p.snaps).unwrap_or(0);
    if keeps >= n {
        return (Some(gib), n);
    }
    asked.cache = u64::MAX;
    (None, plan(l, &asked).map(|p| p.snaps).unwrap_or(0))
}

/// The pages the cache leaves the other streams: a page and a run each, or
/// `more` windows if those are more (kv_pool.zig:172).
fn held(l: &Layout, b: &Budget, fit: u64, more: u64) -> u64 {
    (fit * (1 + l.run_pages() as u64)).max(more * l.pages(b.window) as u64) * l.page_bytes()
}

/// Windows set aside before the cache, the engine's own among them
/// (kv_pool.zig:177).
fn windows(l: &Layout, b: &Budget, rest: u64) -> u64 {
    if !b.engine_paged || b.window == 0 || b.asked {
        // an asked cache comes before all but the engine's own
        return 1;
    }
    let own = own_pages(l, b);
    let room = u64::from(b.lanes).min(1 + (b.room - own) / (own + l.fixed_bytes));
    match rest.checked_div(own) {
        None => room,
        Some(share) => room.min(1 + share),
    }
}

/// The bytes of the engine's own window as pages, set aside first when its
/// rows are pages (kv_pool.zig:185).
fn own_pages(l: &Layout, b: &Budget) -> u64 {
    if b.engine_paged {
        l.pages(b.window) as u64 * l.page_bytes()
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_groups::Kind;

    fn layout() -> Layout {
        Layout {
            fixed_bytes: 0,
            token_bytes: 512,
            page_tokens: 8,
            snap_bytes: 0,
            run_bytes: 0,
            full_layers: 4,
            window: None,
        }
    }

    /// The layout's group, shape, page bytes and page counts
    /// (kv_pool.zig:30-60).
    #[test]
    fn the_layout_counts_its_groups_and_pages() {
        let l = layout();
        assert_eq!(
            l.group(),
            Group {
                kind: Kind::Full,
                row: 128,
                layers: 4
            }
        );
        assert_eq!(l.page_bytes(), 4096);
        assert_eq!(l.shape().page_rows, 8);
        assert!(!l.run_bytes_any());
        assert_eq!(l.pages(1), 1);
        assert_eq!(l.pages(8), 1);
        assert_eq!(l.pages(9), 2);
        assert_eq!(l.need(8, 8, 0), 2);
        // a state run takes whole pages
        let with_run = Layout {
            run_bytes: 4097,
            ..l
        };
        assert_eq!(with_run.run_pages(), 2);
        assert_eq!(with_run.need(0, 0, 0), 2);
        // rows from a full group
        let g = Group {
            kind: Kind::Full,
            row: 64,
            layers: 2,
        };
        assert_eq!(Layout::of_rows(g, 16, 100, 32).token_bytes, 128);
    }

    impl Layout {
        fn run_bytes_any(&self) -> bool {
            self.run_bytes > 0
        }
    }

    /// The split gives a family without slots all the cache as copies, and
    /// one with slots half its bytes in slots (at most 64).
    #[test]
    fn the_split_gives_slots_then_copies() {
        assert_eq!(
            split(1000, 0, None),
            Split {
                snaps: 0,
                copied: 1000
            }
        );
        // half the cache in slots: 1000 / 2 / 100 = 5
        assert_eq!(
            split(1000, 100, None),
            Split {
                snaps: 5,
                copied: 500
            }
        );
        // a named count wins, bounded by the cache
        assert_eq!(
            split(1000, 100, Some(7)),
            Split {
                snaps: 7,
                copied: 300
            }
        );
        assert_eq!(
            split(1000, 100, Some(100)),
            Split {
                snaps: 10,
                copied: 0
            }
        );
    }

    /// A simple pool plans its lanes and pages, holds a cache it leaves, and
    /// refuses no lanes or too many fixed ones (kv_pool.zig:127-156).
    #[test]
    fn the_plan_sizes_lanes_and_pages() {
        let l = layout();
        let b = Budget {
            room: 3 * 4096,
            lanes: 3,
            fixed: true,
            ..Budget::default()
        };
        let p = plan(&l, &b).unwrap();
        assert_eq!(p.lanes, 3);
        assert_eq!(p.pages, 3);
        assert_eq!(p.snaps, 0);
        assert!(holds(&l, &b));
        // no lanes is no stream
        assert_eq!(
            plan(&l, &Budget { lanes: 0, ..b }).err(),
            Some(Error::NoStream)
        );
        // one page cannot serve two extra lanes when fixed
        assert_eq!(
            plan(&l, &Budget { room: 4096, ..b }).err(),
            Some(Error::TooMany)
        );
        // without fixed, it serves fewer
        let fewer = plan(
            &l,
            &Budget {
                room: 4096,
                fixed: false,
                ..b
            },
        )
        .unwrap();
        assert_eq!(fewer.lanes, 2);
        // the engine's own share comes off first
        assert_eq!(
            plan(
                &l,
                &Budget {
                    room: 4096,
                    engine: 8192,
                    ..b
                }
            )
            .err(),
            Some(Error::NoStream)
        );
    }

    /// Holding a slot count reports the GiB only when asking it keeps all n
    /// (kv_pool.zig:159).
    #[test]
    fn holding_reports_the_gib_only_when_all_slots_keep() {
        let l = Layout {
            snap_bytes: 4096,
            ..layout()
        };
        let b = Budget {
            room: 1 << 30,
            lanes: 2,
            ..Budget::default()
        };
        let (gib, most) = holding(&l, &b, 2);
        assert_eq!(gib, Some(1));
        assert_eq!(most, 2);
    }
}
