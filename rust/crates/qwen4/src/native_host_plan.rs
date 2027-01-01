//! Host-safe planning of the Qwen4 native host open path: the prompt-cache
//! budget, the lane-count shrink loop against the drawer's byte need, the
//! lane-host surface flags, the policy label, the user-facing failure texts
//! and the MTP head plan.
//!
//! Port of the pure-host planning of `zig/src/families/qwen4/native_host.zig`
//! (`:106`-`:208`): the cache budget (`:106`-`:110`), the stream loop
//! (`:124`-`:146`), the lane-host initialisation arguments (`:183`),
//! `explain` (`:200`-`:208`) and the policy label (`:183`);
//! `mtp_drafter.zig:26 prompt_rows` and `:51`-`:52` head row sizing; and the
//! lane-core config pair (`native_host.zig:176`).
//!
//! Excluded device/runtime work: platform `open`/`room`/`pinnedRoom`/
//! `sharedPool`/`drawer`, `E.open` and its storage, `Engine.open`'s config
//! digest, the prompt-cache store, the lane core, `Mtp.load`'s placement and
//! scratch, and the retained-owner recovery chain. The pure gates already
//! in [`crate::native_host`] (`refusal`, `cache_bytes`, `embedding_residency`,
//! `mtp_drafting_depth`, `mtp_lone_only`, `mtp_absorb_rows`) stay there; this
//! module supplies the `Open`-free planning pieces and the stream loop.
//!
//! Labelled adaptations: upstream's generic platform drawer `D.bytes` is a
//! caller closure returning its own error; `fitHint` side effects are not
//! performed here (the caller sees [`ChooseError::Qwen4PathDoesNotFit`]);
//! `LaneHost` flags are a plain host record; `prompt_rows` is
//! [`crate::mtp_drafter::PROMPT_ROWS`] (`128`).

/// The host's fixed engine window (`native_host.zig:137 .window = 16`).
pub const HOST_WINDOW: usize = 16;

/// The lane core's lookahead for that window (`native_host.zig:176`
/// `e.o.window - 1`).
pub const CORE_LOOKAHEAD: usize = HOST_WINDOW - 1;

/// The lane host's prefill step (`native_host.zig:183 .prefill_step = 16`).
pub const PREFILL_STEP: usize = 16;

/// The prompt-cache store's lookahead (`native_host.zig:154 .lookahead = 0`).
pub const STORE_LOOKAHEAD: usize = 0;

/// The prompt-cache store's chunk (`native_host.zig:154 .chunk = 16`).
pub const STORE_CHUNK: usize = 16;

/// A lane's draw rows at one stream (`native_host.zig:126 streams * 16`).
pub const DRAW_ROWS_PER_STREAM: usize = 16;

/// The draw rows' ceiling (`native_host.zig:126 @min(128, ...)`).
pub const DRAW_ROWS_CAP: usize = 128;

/// The pure-host planner's refusals: the path that does not fit and a
/// checked arithmetic overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    Qwen4PathDoesNotFit,
    Overflow,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PlanError::Qwen4PathDoesNotFit => "Qwen4PathDoesNotFit",
            PlanError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for PlanError {}

/// The stream-loop refusal: a path that does not fit, the drawer's own
/// refusal, or a byte-arithmetic overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChooseError<E> {
    Qwen4PathDoesNotFit,
    Draw(E),
    Overflow,
}

impl<E: std::fmt::Display> std::fmt::Display for ChooseError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChooseError::Qwen4PathDoesNotFit => f.write_str("Qwen4PathDoesNotFit"),
            ChooseError::Draw(e) => write!(f, "{e}"),
            ChooseError::Overflow => f.write_str("Overflow"),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for ChooseError<E> {}

/// The prompt-cache budget from the platform room (`native_host.zig:106`-`110`): `--prompt-cache-gib` converts at `0x1p30` bytes per GiB (already
/// admitted finite/nonnegative by `refusal`), otherwise `min(8 GiB, room/10)`;
/// a budget above the room refuses. Mirrors [`crate::native_host::cache_bytes`]
/// without an `Open`.
pub fn cache(room: u64, asked_gib: Option<f64>) -> Result<u64, PlanError> {
    let budget = match asked_gib {
        Some(g) => (g * (1u64 << 30) as f64) as u64,
        None => (8u64 << 30).min(room / 10),
    };
    if budget > room {
        return Err(PlanError::Qwen4PathDoesNotFit);
    }
    Ok(budget)
}

/// The lane count chosen by the host's stream loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneChoice {
    pub streams: usize,
    pub rows: usize,
    pub draw_bytes: u64,
    /// `room - cache - draw`, the engine's whole-path budget (`native_host.zig:137`).
    pub budget: u64,
}

/// The stream loop of `Host.open` (`native_host.zig:124`-`:146`): from the
/// requested lane count down to one, size the drawer at
/// `min(128, streams * 16)` rows and accept the first lane count whose draw
/// fits beside the prompt cache. A fixed lane count refuses instead of
/// shrinking; running out of lanes refuses the path. The drawer's own error
/// propagates.
pub fn choose_streams<E>(
    vocab: usize,
    room: u64,
    cache: u64,
    lanes: usize,
    lanes_fixed: bool,
    mut draw: impl FnMut(usize, usize, usize) -> Result<usize, E>,
) -> Result<LaneChoice, ChooseError<E>> {
    if cache > room {
        return Err(ChooseError::Qwen4PathDoesNotFit);
    }
    let free = room - cache;
    let mut streams = lanes;
    while streams > 0 {
        let rows = DRAW_ROWS_CAP.min(streams.saturating_mul(DRAW_ROWS_PER_STREAM));
        let bytes = draw(vocab, rows, streams).map_err(ChooseError::Draw)?;
        let draw_bytes = u64::try_from(bytes).map_err(|_| ChooseError::Overflow)?;
        if draw_bytes > free {
            if lanes_fixed {
                return Err(ChooseError::Qwen4PathDoesNotFit);
            }
            streams -= 1;
            continue;
        }
        let budget = free - draw_bytes;
        return Ok(LaneChoice {
            streams,
            rows,
            draw_bytes,
            budget,
        });
    }
    Err(ChooseError::Qwen4PathDoesNotFit)
}

/// The lane-host surface flags `LaneHost.init` receives (`native_host.zig:183`): `name` is always `"qwen4"`, streams and context come from the
/// chosen engine options, `context_fitted` is set when the engine had to fit
/// a smaller context than requested, structures are on, the prefill step is
/// 16, the prompt cache and warm turns are on exactly when the cache budget
/// is nonzero, and plain-only is drafting off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSurface {
    pub lanes: usize,
    pub context_window: usize,
    pub context_fitted: bool,
    pub structures: bool,
    pub prefill_step: usize,
    pub prompt_cache: bool,
    pub warm_turns: bool,
    pub plain_only: bool,
}

/// Build the host surface flags.
#[must_use]
pub fn host_surface(
    capacity: usize,
    requested_capacity: usize,
    streams: usize,
    cache: u64,
    drafts: bool,
) -> HostSurface {
    HostSurface {
        lanes: streams,
        context_window: capacity,
        context_fitted: capacity != requested_capacity,
        structures: true,
        prefill_step: PREFILL_STEP,
        prompt_cache: cache > 0,
        warm_turns: cache > 0,
        plain_only: !drafts,
    }
}

/// The engine policy label (`native_host.zig:183`): TFP6 shared experts
/// first, then an EXLR8 routed-unit identity, then any other routed MoE,
/// then dense.
#[must_use]
pub fn policy_label(shared_tfp6: bool, expert_identity: bool, experts: usize) -> &'static str {
    if shared_tfp6 {
        "Qwen4 MoE, TFP6 routed and shared experts with checkpoint-flagged A8"
    } else if expert_identity {
        "Qwen4 MoE, EXLR8 routed units with bf16 activations"
    } else if experts > 0 {
        "Qwen4 MoE, TFQ5 routed weights with bf16 activations"
    } else {
        "Qwen4 dense, stored weights with bf16 activations"
    }
}

/// The four named engine errors `explain` translates, and every other error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Qwen4Context,
    Qwen4TextOnly,
    Qwen4LogprobsUnsupported,
    Qwen4EngineFailed,
    Other,
}

/// The lane host's user-facing failure text (`native_host.zig:200`-`:208`),
/// or `None` for an unnamed error.
#[must_use]
pub fn explain(failure: Failure) -> Option<&'static str> {
    match failure {
        Failure::Qwen4Context => Some("the prompt and reply exceed --context"),
        Failure::Qwen4TextOnly => Some("Qwen4 serves text only"),
        Failure::Qwen4LogprobsUnsupported => Some("Qwen4 logprobs are not available"),
        Failure::Qwen4EngineFailed => {
            Some("Qwen4 stopped after a device failure; restart the engine")
        }
        Failure::Other => None,
    }
}

/// The MTP head plan of `Host.open` (`native_host.zig:161`-`:175`): the
/// effective depth, lone-only flag, absorb rows and the head's own cache
/// rows (`mtp_drafter.zig:51`-`:52`: at least a window, at most the absorb
/// rows, 128 prompt rows and the context capacity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpPlan {
    pub depth: u32,
    pub absorb_rows: usize,
    pub lone_only: bool,
    pub head_rows: usize,
}

/// Plan the MTP head: drafting must be on, the checkpoint must carry an MTP
/// layer and the depth (default [`crate::native_host::DEFAULT_MTP_DEPTH`]) must
/// be positive. An explicit depth keeps an absorb pass to one window; the
/// default uses the head's prompt pass and is lone-only.
#[must_use]
pub fn mtp_plan(
    drafts: bool,
    mtp_layers: usize,
    mtp_drafts: Option<u32>,
    window: usize,
    capacity: usize,
) -> Option<MtpPlan> {
    if !drafts || mtp_layers == 0 {
        return None;
    }
    let depth = mtp_drafts.unwrap_or(crate::native_host::DEFAULT_MTP_DEPTH);
    if depth == 0 {
        return None;
    }
    let lone_only = mtp_drafts.is_none();
    let absorb_rows = if lone_only {
        crate::mtp_drafter::PROMPT_ROWS
    } else {
        window
    };
    let head_rows = window.max(
        absorb_rows
            .min(crate::mtp_drafter::PROMPT_ROWS)
            .min(capacity),
    );
    Some(MtpPlan {
        depth,
        absorb_rows,
        lone_only,
        head_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tensorfold_engine::open::Open;

    #[test]
    fn cache_budget_matches_native_host_cache_bytes() {
        // port-added: pins native_host.zig:106-110 against the existing
        // native_host::cache_bytes helper.
        let room = 128u64 << 30;
        let mut o = Open::new(Path::new("fixture"), "qwen4");
        assert_eq!(cache(room, None), Ok(8u64 << 30));
        assert_eq!(
            cache(room, None),
            crate::native_host::cache_bytes(&o, room).map_err(|_| PlanError::Qwen4PathDoesNotFit)
        );
        assert_eq!(cache(256 << 20, None), Ok((256 << 20) / 10));
        assert_eq!(cache(64 << 30, Some(4.0)), Ok(4u64 << 30));
        o.prompt_cache_gib = Some(4.0);
        assert_eq!(
            cache(64 << 30, Some(4.0)),
            crate::native_host::cache_bytes(&o, room).map_err(|_| PlanError::Qwen4PathDoesNotFit)
        );
        assert_eq!(cache(0, None), Ok(0));
        assert_eq!(cache(0, Some(0.0)), Ok(0));
        // explicit cache exactly the room fits; one GiB more refuses
        assert_eq!(cache(8u64 << 30, Some(8.0)), Ok(8u64 << 30));
        assert_eq!(
            cache(8u64 << 30, Some(9.0)),
            Err(PlanError::Qwen4PathDoesNotFit)
        );
    }

    #[test]
    fn stream_loop_shrinks_lanes_to_fit_the_drawer_budget() {
        // adapted: native_host.zig:124-146 stream loop and native_host_test.zig
        // :76 explicit placement room; fixture drawer bytes from
        // lanes_adapter_test.zig:15 D.bytes = rows * 8 + streams * 4.
        let fixture_draw = |_vocab: usize, rows: usize, streams: usize| -> Result<usize, ()> {
            if rows == 0 || streams == 0 {
                return Err(());
            }
            Ok(rows * 8 + streams * 4)
        };
        // four lanes: rows 64, draw 64*8 + 4*4 = 528, cache 0, room 600 -> fits
        let choice = choose_streams(1024, 600, 0, 4, false, fixture_draw).expect("fits");
        assert_eq!(
            choice,
            LaneChoice {
                streams: 4,
                rows: 64,
                draw_bytes: 528,
                budget: 72
            }
        );
        // room 527 with cache 0: 4 lanes (528) refuses, 3 lanes: rows 48, draw 396 fits
        let choice = choose_streams(1024, 527, 0, 4, false, fixture_draw).expect("shrinks");
        assert_eq!(choice.streams, 3);
        assert_eq!(choice.rows, 48);
        assert_eq!(choice.draw_bytes, 48 * 8 + 3 * 4);
        assert_eq!(choice.budget, 527 - choice.draw_bytes);
        // fixed lanes refuse instead of shrinking, and fitHint would name the context
        assert_eq!(
            choose_streams(1024, 527, 0, 4, true, fixture_draw),
            Err(ChooseError::Qwen4PathDoesNotFit)
        );
        // the cache is subtracted before the draw: 300 free, 4 lanes 528, 3 lanes 396, 2 lanes 136 fits
        let choice = choose_streams(1024, 800, 500, 4, false, fixture_draw).expect("cache first");
        assert_eq!(choice.streams, 2);
        assert_eq!(choice.rows, 32);
        assert_eq!(choice.draw_bytes, 32 * 8 + 2 * 4);
        assert_eq!(choice.budget, 300 - choice.draw_bytes);
        // exact boundary: draw == room - cache leaves a zero budget and is admitted
        let exact = choose_streams(1024, 528, 0, 4, false, fixture_draw).expect("exact");
        assert_eq!(exact.streams, 4);
        assert_eq!(exact.budget, 0);
        // only one stream at 262 rows... cap: rows = min(128, streams * 16)
        let rows_draw = |_vocab: usize, rows: usize, streams: usize| -> Result<usize, ()> {
            Ok(rows + streams)
        };
        let many = choose_streams(1024, 1000, 0, 100, false, rows_draw).expect("capped");
        assert_eq!(many.streams, 100);
        assert_eq!(many.rows, DRAW_ROWS_CAP);
        assert_eq!(many.draw_bytes, 128 + 100);
        // one lane at 16 rows: 8+4 = 12... rows 16, streams 1 = 17; room 16 refuses all
        assert_eq!(
            choose_streams(1024, 16, 0, 2, false, rows_draw),
            Err(ChooseError::Qwen4PathDoesNotFit)
        );
        assert_eq!(
            choose_streams(1024, 17, 0, 2, false, rows_draw),
            Ok(LaneChoice {
                streams: 1,
                rows: 16,
                draw_bytes: 17,
                budget: 0
            })
        );
        // zero lanes never enters the loop; cache above room refuses
        assert_eq!(
            choose_streams(1024, 1 << 20, 0, 0, false, fixture_draw),
            Err(ChooseError::Qwen4PathDoesNotFit)
        );
        assert_eq!(
            choose_streams(1024, 100, 101, 4, false, fixture_draw),
            Err(ChooseError::Qwen4PathDoesNotFit)
        );
        // the drawer's refusal propagates unchanged
        let bad = |_vocab: usize, _rows: usize, _streams: usize| -> Result<usize, &'static str> {
            Err("Qwen4DrawShape")
        };
        assert_eq!(
            choose_streams(1024, 1 << 20, 0, 4, false, bad),
            Err(ChooseError::Draw("Qwen4DrawShape"))
        );
    }

    #[test]
    fn policy_explain_and_surface_flags_match_the_native_host() {
        // port-added: pins native_host.zig:183 policy, :200-208 explain and
        // :199-204 lane-host flags.
        assert_eq!(
            policy_label(true, true, 8),
            "Qwen4 MoE, TFP6 routed and shared experts with checkpoint-flagged A8"
        );
        assert_eq!(
            policy_label(false, true, 8),
            "Qwen4 MoE, EXLR8 routed units with bf16 activations"
        );
        assert_eq!(
            policy_label(false, false, 8),
            "Qwen4 MoE, TFQ5 routed weights with bf16 activations"
        );
        assert_eq!(
            policy_label(false, false, 0),
            "Qwen4 dense, stored weights with bf16 activations"
        );
        assert_eq!(
            explain(Failure::Qwen4Context),
            Some("the prompt and reply exceed --context")
        );
        assert_eq!(
            explain(Failure::Qwen4TextOnly),
            Some("Qwen4 serves text only")
        );
        assert_eq!(
            explain(Failure::Qwen4LogprobsUnsupported),
            Some("Qwen4 logprobs are not available")
        );
        assert_eq!(
            explain(Failure::Qwen4EngineFailed),
            Some("Qwen4 stopped after a device failure; restart the engine")
        );
        assert_eq!(explain(Failure::Other), None);
        let cached = host_surface(32, 32, 2, 1 << 20, true);
        assert_eq!(
            cached,
            HostSurface {
                lanes: 2,
                context_window: 32,
                context_fitted: false,
                structures: true,
                prefill_step: 16,
                prompt_cache: true,
                warm_turns: true,
                plain_only: false,
            }
        );
        let plain = host_surface(16, 32, 1, 0, false);
        assert!(plain.context_fitted);
        assert!(!plain.prompt_cache);
        assert!(!plain.warm_turns);
        assert!(plain.plain_only);
        assert_eq!(HOST_WINDOW, 16);
        assert_eq!(CORE_LOOKAHEAD, 15);
        assert_eq!(PREFILL_STEP, 16);
        assert_eq!(STORE_LOOKAHEAD, 0);
        assert_eq!(STORE_CHUNK, 16);
    }

    #[test]
    fn mtp_plan_enables_only_for_drafted_packs_with_a_positive_depth() {
        // port-added: pins native_host.zig:161-175 MTP enable/absorb/lone-only
        // plan and mtp_drafter.zig:51-52 head row sizing.
        assert_eq!(mtp_plan(false, 1, None, 16, 32), None);
        assert_eq!(mtp_plan(true, 0, None, 16, 32), None);
        assert_eq!(mtp_plan(true, 1, Some(0), 16, 32), None);
        // default depth: 4, prompt pass 128 (clamped by capacity 32), lone-only
        assert_eq!(
            mtp_plan(true, 1, None, 16, 32),
            Some(MtpPlan {
                depth: 4,
                absorb_rows: 128,
                lone_only: true,
                head_rows: 32
            })
        );
        // capacity above the prompt pass: head rows stay at 128
        assert_eq!(
            mtp_plan(true, 1, None, 16, 4096).map(|p| p.head_rows),
            Some(128)
        );
        // explicit depth keeps an absorb pass a window; head rows are the window
        assert_eq!(
            mtp_plan(true, 1, Some(8), 16, 32),
            Some(MtpPlan {
                depth: 8,
                absorb_rows: 16,
                lone_only: false,
                head_rows: 16
            })
        );
        // explicit depth 1 still plans; depth 15 is the admitted upper bound upstream
        assert_eq!(mtp_plan(true, 1, Some(1), 16, 32).map(|p| p.depth), Some(1));
        assert_eq!(
            mtp_plan(true, 1, Some(15), 16, 32).map(|p| p.depth),
            Some(15)
        );
        // tiny contexts clamp the head rows to capacity but never below a window
        assert_eq!(
            mtp_plan(true, 1, None, 16, 8).map(|p| p.head_rows),
            Some(16)
        );
    }
}
