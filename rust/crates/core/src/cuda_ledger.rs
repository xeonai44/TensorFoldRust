//! The CUDA host's KV ledger for a family whose streams allocate per request
//! (`Loaded.per_request`).
//!
//! Port of `zig/src/native/cuda_ledger.zig` (188 lines): the cost, plan,
//! `wanted` gate, `info` view and startup text. The lane host hook itself is
//! the core crate's `engine_admission::Ledger`.

use crate::cuda_kv_pool::{self, Kept, KvFamily, KvOpen, LoadedKv, to_gib};
use crate::engine_admission;
use crate::kv_ledger::Standing;
use crate::kv_pool::PerRequest;

/// What one request costs: fixed bytes plus a row's bytes for its prompt, its
/// reply and the lookahead.
///
/// Upstream: `cuda_ledger.zig:9  pub const Cost`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    pub each: PerRequest,
    /// The request bound the server enforces (prompt + reply).
    pub context: u64,
}

impl Cost {
    /// Upstream: `cuda_ledger.zig:13  pub fn of`.
    #[must_use]
    pub fn of(&self, prompt: u32, max_tokens: u32) -> u64 {
        let rows = (u64::from(prompt) + u64::from(max_tokens))
            .min(self.context)
            .saturating_add(u64::from(self.each.lookahead));
        self.each
            .layout
            .fixed_bytes
            .saturating_add(self.each.layout.token_bytes.saturating_mul(rows))
    }
}

/// The ledger's total (its standing streams in it), the cache beside it, a
/// full-window request's cost, any one's.
///
/// Upstream: `cuda_ledger.zig:24  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub total: u64,
    pub kept: Kept,
    pub one_full: u64,
    pub cost: Cost,
    pub standing: Standing,
}

/// What the budget needs from load beyond the family.
///
/// Upstream: `cuda_ledger.zig:27  pub const Inputs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    pub room: u64,
    pub context: i64,
    pub host_budget: u64,
    pub host_cache: bool,
}

/// Why no request fits: a full-window request's cost and the scratch it sits
/// beside.
///
/// Upstream: `cuda_ledger.zig:30  pub const Short`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Short {
    pub one_full: u64,
    pub scratch: u64,
}

/// A loaded per-request family's ledger fields (`Loaded.per_request`,
/// `stream_bytes`, `lone`, `reserve`, `free_streams` and its KV pool view).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadedLedger {
    pub kv: LoadedKv,
    pub per_request: Option<PerRequest>,
    pub stream_bytes: u64,
    pub lone: bool,
    pub reserve: bool,
    pub free_streams: u32,
}

/// A family that declares `warm_quiet` serves off the ledger (its warm pass
/// ends the job, no requeue).
pub trait LedgerFamily: KvFamily {
    const WARM_QUIET: bool = false;
}

/// The family's per-request declaration, or `None`: its streams take whole
/// windows.
///
/// Upstream: `cuda_ledger.zig:36  pub fn declared`.
#[must_use]
pub fn declared(loaded: &LoadedLedger) -> Option<PerRequest> {
    loaded.per_request
}

/// Whether this load serves from the ledger: the family allocates per request
/// and nothing it loaded escapes the cost.
///
/// Upstream: `cuda_ledger.zig:41  pub fn wanted`.
#[must_use]
pub fn wanted<F: LedgerFamily>(loaded: &LoadedLedger, served_stream_bytes: u64) -> bool {
    if declared(loaded).is_none() {
        return false;
    }
    if F::WARM_QUIET {
        return false;
    }
    if loaded.lone || loaded.reserve {
        return false;
    }
    if loaded.kv.layout.is_some() {
        // pages: the family admits through its own pool
        return false;
    }
    served_stream_bytes == loaded.stream_bytes // a drafter wrap adds bytes the declaration cannot see
}

/// The streams paid at load (`free_streams`: the engine's own sequence, in
/// the model's bytes), up to `--parallel`.
fn prepaid(loaded: &LoadedLedger, lanes: u32) -> u32 {
    loaded.free_streams.min(lanes)
}

/// The budget, or the full-window request and scratch that do not fit the
/// room.
///
/// Upstream: `cuda_ledger.zig:55  pub fn plan`.
///
/// # Errors
/// [`Short`] when one full-window request and the scratch do not fit.
///
/// # Panics
/// When `loaded` declares no per-request layout (call `wanted` first).
pub fn plan<F: LedgerFamily>(
    loaded: &LoadedLedger,
    o: &KvOpen,
    inputs: Inputs,
) -> Result<Plan, Short> {
    let each = declared(loaded).expect("a per-request family declares per_request");
    let cost = Cost {
        each,
        context: inputs.context as u64,
    };
    let context = u32::try_from(inputs.context).expect("context fits a u32");
    let one_full = cost.of(context, 0);
    // as the window plan's `held`: the cache beside --parallel full windows
    // but the prepaid, each a standing lease
    let standing = Standing {
        each: one_full,
        streams: prepaid(loaded, o.lanes),
    };
    if each.scratch > inputs.room
        || (standing.streams == 0 && one_full > inputs.room - each.scratch)
    {
        return Err(Short {
            one_full,
            scratch: each.scratch,
        });
    }
    let held = u64::from(o.lanes - standing.streams).saturating_mul(one_full);
    let kept = cuda_kv_pool::kept::<F>(
        &loaded.kv,
        None,
        o,
        inputs.room - each.scratch,
        held,
        inputs.host_budget,
        inputs.host_cache,
    );
    let device: u64 = if kept.host {
        0
    } else {
        kept.snaps as u64 * kept.snap_bytes + kept.copied
    };
    let total = (inputs.room - each.scratch - device)
        .saturating_add(standing.each.saturating_mul(u64::from(standing.streams)));
    Ok(Plan {
        total,
        kept,
        one_full,
        cost,
        standing,
    })
}

/// The lane host's hook over a plan that outlives the host.
///
/// Upstream: `cuda_ledger.zig:75  pub fn info`.
#[must_use]
pub fn info(p: Option<&Plan>) -> Option<LedgerView<'_>> {
    p.map(LedgerView)
}

/// The `engine_admission::Ledger` view of a [`Plan`].
#[derive(Clone, Copy, Debug)]
pub struct LedgerView<'a>(pub &'a Plan);

impl LedgerView<'_> {
    /// One request's cache cost.
    #[must_use]
    pub fn cost(&self, prompt: u32, max_tokens: u32) -> u64 {
        self.0.cost.of(prompt, max_tokens)
    }
}

impl engine_admission::Ledger for LedgerView<'_> {
    fn total(&self) -> u64 {
        self.0.total
    }

    fn cost(&self, prompt: u32, max_tokens: u32) -> u64 {
        self.0.cost.of(prompt, max_tokens)
    }

    fn standing(&self) -> Standing {
        self.0.standing
    }
}

/// The startup line's streams: each takes what its request needs from the
/// budget.
///
/// Upstream: `cuda_ledger.zig:81  pub fn text`.
#[must_use]
pub fn text(p: &Plan, context: i64) -> String {
    let own = p.standing.each.saturating_mul(u64::from(p.standing.streams));
    let beside = if p.standing.streams > 0 {
        " beside the engine's own window"
    } else {
        ""
    };
    format!(
        "each reserving its prompt and reply from a {:.2} GiB KV budget{beside} ({:.2} GiB for one at a {context}-token window)",
        to_gib(p.total.saturating_sub(own)),
        to_gib(p.one_full),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_kv_pool;
    use crate::engine_admission::Ledger as _;
    use crate::kv_pool::{Layout, PerRequest};

    struct Cached;
    impl KvFamily for Cached {
        const SNAP_SAVE: bool = true;
    }
    impl LedgerFamily for Cached {}

    const SAMPLE: PerRequest = PerRequest {
        layout: Layout {
            fixed_bytes: 1000,
            token_bytes: 10,
            page_tokens: 0,
            snap_bytes: 0,
            run_bytes: 0,
            full_layers: 0,
            window: None,
        },
        lookahead: 8,
        scratch: 400,
    };

    fn fixture(per_request: Option<PerRequest>) -> LoadedLedger {
        LoadedLedger {
            per_request,
            stream_bytes: 7,
            ..LoadedLedger::default()
        }
    }

    fn open(prompt_cache_gib: Option<f64>, lanes: u32) -> KvOpen {
        KvOpen {
            lanes,
            prompt_cache_gib,
            ..KvOpen::default()
        }
    }

    /// Upstream: `cuda_ledger.zig` "kv ledger cost: prompt and reply rows
    /// within the context, plus the lookahead".
    #[test]
    fn kv_ledger_cost_prompt_and_reply_rows_within_the_context_plus_lookahead() {
        let c = Cost {
            each: SAMPLE,
            context: 4096,
        };
        assert_eq!(c.of(100, 0), 1000 + (100 + 8) * 10);
        assert_eq!(c.of(100, 900), 1000 + (100 + 900 + 8) * 10);
        assert_eq!(c.of(100, 100_000), 1000 + (4096 + 8) * 10);
        assert_eq!(c.of(4096, 0), c.of(1, 4095));
    }

    /// Upstream: `cuda_ledger.zig` "kv ledger plan: the prompt cache takes only
    /// what --parallel full-window requests leave".
    #[test]
    fn kv_ledger_plan_prompt_cache_takes_only_what_full_window_requests_leave() {
        let o = open(Some(1.0), 4);
        let full: u64 = 1000 + (4096 + 8) * 10;
        let big = plan::<Cached>(
            &fixture(Some(SAMPLE)),
            &o,
            Inputs {
                room: 1 << 30,
                context: 4096,
                host_budget: 0,
                host_cache: false,
            },
        )
        .unwrap();
        assert_eq!(big.one_full, full);
        assert_eq!(big.kept.copied, (1 << 30) - 400 - 4 * full);
        assert_eq!(big.total, 4 * full);
        let l = info(Some(&big)).unwrap();
        assert_eq!(l.cost(4096, 0), full);
        let small = plan::<Cached>(
            &fixture(Some(SAMPLE)),
            &o,
            Inputs {
                room: 400 + 2 * full + 5,
                context: 4096,
                host_budget: 0,
                host_cache: false,
            },
        )
        .unwrap();
        assert_eq!(small.kept.copied, 0);
        assert_eq!(small.total, 2 * full + 5);
    }

    /// Upstream: `cuda_ledger.zig` "kv ledger plan: a host prompt cache leaves
    /// the device budget whole".
    #[test]
    fn kv_ledger_plan_host_prompt_cache_leaves_the_device_budget_whole() {
        let o = open(Some(1.0), 4);
        let p = plan::<Cached>(
            &fixture(Some(SAMPLE)),
            &o,
            Inputs {
                room: 1 << 20,
                context: 4096,
                host_budget: 1 << 30,
                host_cache: true,
            },
        )
        .unwrap();
        assert!(p.kept.host);
        assert_eq!(p.total, (1 << 20) - 400);
    }

    /// Upstream: `cuda_ledger.zig` "kv ledger plan: a room that holds no
    /// full-window request beside the scratch is refused".
    #[test]
    fn kv_ledger_plan_refuses_a_room_that_holds_no_full_window_request_beside_the_scratch() {
        let o = open(Some(0.0), 4);
        let full: u64 = 1000 + (4096 + 8) * 10;
        let short = plan::<Cached>(
            &fixture(Some(SAMPLE)),
            &o,
            Inputs {
                room: 400 + full - 1,
                context: 4096,
                host_budget: 0,
                host_cache: false,
            },
        )
        .unwrap_err();
        assert_eq!(short.one_full, full);
        assert!(plan::<Cached>(
            &fixture(Some(SAMPLE)),
            &o,
            Inputs {
                room: 400 + full,
                context: 4096,
                host_budget: 0,
                host_cache: false,
            },
        )
        .is_ok());
    }

    /// Upstream: `cuda_ledger.zig` "kv ledger: only a per-request family whose
    /// load nothing escapes serves from the ledger".
    #[test]
    fn kv_ledger_only_a_per_request_family_whose_load_nothing_escapes_serves_from_the_ledger() {
        struct NoFamily;
        impl KvFamily for NoFamily {}
        impl LedgerFamily for NoFamily {}
        struct WarmQuiet;
        impl KvFamily for WarmQuiet {}
        impl LedgerFamily for WarmQuiet {
            const WARM_QUIET: bool = true;
        }
        assert!(wanted::<NoFamily>(&fixture(Some(SAMPLE)), 7));
        assert!(!wanted::<NoFamily>(&fixture(Some(SAMPLE)), 8)); // a drafter wrap's extra bytes
        assert!(!wanted::<NoFamily>(&fixture(None), 7)); // undeclared: whole windows
        let mut lone = fixture(Some(SAMPLE));
        lone.lone = true;
        assert!(!wanted::<NoFamily>(&lone, 7));
        let mut reserve = fixture(Some(SAMPLE));
        reserve.reserve = true;
        assert!(!wanted::<NoFamily>(&reserve, 7));
        let mut paged = fixture(Some(SAMPLE));
        paged.kv.layout = Some(SAMPLE.layout);
        assert!(!wanted::<NoFamily>(&paged, 7));
        assert!(!wanted::<WarmQuiet>(&fixture(Some(SAMPLE)), 7));
    }

    /// Upstream: `cuda_ledger.zig` "kv ledger plan: a cost past u64 saturates
    /// and is refused, not wrapped".
    #[test]
    fn kv_ledger_plan_cost_past_u64_saturates_and_is_refused_not_wrapped() {
        let o = open(Some(0.0), 4);
        let huge = PerRequest {
            layout: Layout {
                fixed_bytes: 1,
                token_bytes: u64::MAX / 2,
                page_tokens: 0,
                snap_bytes: 0,
                run_bytes: 0,
                full_layers: 0,
                window: None,
            },
            lookahead: 0,
            scratch: 400,
        };
        let short = plan::<Cached>(
            &fixture(Some(huge)),
            &o,
            Inputs {
                room: u64::MAX,
                context: 4096,
                host_budget: 0,
                host_cache: false,
            },
        )
        .unwrap_err();
        assert_eq!(short.one_full, u64::MAX);
        assert_eq!(short.one_full.saturating_add(short.scratch), u64::MAX);
    }

    /// Upstream: `cuda_ledger.zig` "kv ledger plan: the prepaid stream is a
    /// standing lease, so the ledger counts the window plan's streams".
    #[test]
    fn kv_ledger_plan_prepaid_stream_is_a_standing_lease() {
        let o = open(Some(1.0), 4);
        let full: u64 = 1000 + (4096 + 8) * 10;
        let mut own = fixture(Some(SAMPLE));
        own.free_streams = 1;
        let big = plan::<Cached>(
            &own,
            &o,
            Inputs {
                room: 1 << 30,
                context: 4096,
                host_budget: 0,
                host_cache: false,
            },
        )
        .unwrap();
        assert_eq!(big.kept.copied, (1 << 30) - 400 - 3 * full);
        assert_eq!(
            big.standing,
            Standing {
                each: full,
                streams: 1
            }
        );
        assert_eq!(big.total, 4 * full);
        assert_eq!(info(Some(&big)).unwrap().standing(), big.standing);
        let room = 400 + 2 * full + 5;
        let small = plan::<Cached>(
            &own,
            &o,
            Inputs {
                room,
                context: 4096,
                host_budget: 0,
                host_cache: false,
            },
        )
        .unwrap();
        assert_eq!(small.total, 3 * full + 5);
        assert_eq!(
            crate::cuda_kv_pool::cache_bytes(None, 0, 0),
            0,
            "cuda_kv_pool's cache helper stays usable here"
        );
        // less than one full window of room: the prepaid stream still serves one
        assert!(plan::<Cached>(
            &own,
            &o,
            Inputs {
                room: 400 + full - 1,
                context: 4096,
                host_budget: 0,
                host_cache: false,
            },
        )
        .is_ok());
        let mut many = own;
        many.free_streams = 9; // never more standing streams than --parallel
        assert_eq!(
            plan::<Cached>(
                &many,
                &o,
                Inputs {
                    room,
                    context: 4096,
                    host_budget: 0,
                    host_cache: false,
                },
            )
            .unwrap()
            .standing
            .streams,
            4
        );
    }

    /// Port-added walk: the startup text names the budget beside the engine's
    /// own window and the full-window cost.
    #[test]
    fn text_names_the_budget_beside_the_engines_own_window() {
        let full: u64 = 1000 + (4096 + 8) * 10;
        let p = Plan {
            total: 4 * full,
            kept: Kept::default(),
            one_full: full,
            cost: Cost {
                each: SAMPLE,
                context: 4096,
            },
            standing: Standing {
                each: full,
                streams: 1,
            },
        };
        let line = text(&p, 4096);
        assert!(line.contains("each reserving its prompt and reply from a 0.00 GiB KV budget beside the engine's own window"), "{line}");
        assert!(line.contains("for one at a 4096-token window"), "{line}");
        let none = Plan {
            standing: Standing::default(),
            ..p
        };
        assert!(!text(&none, 4096).contains("beside the engine's own window"));
        assert_eq!(cuda_kv_pool::to_gib(1 << 30), 1.0);
    }
}
