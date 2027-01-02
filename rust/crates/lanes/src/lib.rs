//! The lane round loop (Python FamilyRounds and SharedRounds) and the state it
//! drives — the port of `zig/src/core/lanes/`.
//!
//! # The core's shape, and why this crate uses raw pointers
//!
//! Upstream's core is a single-threaded, pointer-linked graph: the engine holds
//! `live: []*Stream`, streams hold proposer/depth state the rule mutates through
//! `Who`, and the depth rule asks the engine back whether a copy proposal waits
//! (`Probe`). Rust's borrow checker cannot express those cross-links, and
//! redesigning them away would change the very code whose decisions the exactness
//! gates pin. So this crate keeps upstream's topology with raw pointers, under the
//! same invariants upstream runs by:
//!
//! 1. One thread owns the engine and everything it touches for as long as it steps.
//! 2. A stream stays alive, unmoved (boxed), and distinct from every other live
//!    stream from its `add_stream` until the engine has released it (finished) or
//!    the caller discarded it.
//! 3. Raw pointers into a stream are only dereferenced while that invariant holds;
//!    every unsafe block names the field it touches.
//!
//! The `fake` backend and the engine tests are upstream's own
//! (`engine_test.zig`): drafted rounds must equal one-token rounds, shared rounds
//! must equal solo runs, and logprob rows must follow their tokens — greedy and
//! sampled. The qwen35 backend implements the same `Backend` trait against the
//! real model.

// The Backend trait is the port of upstream's `ptr: *anyopaque` + vtable: its
// stream parameters carry the crate's documented invariants, so the raw-pointer
// deref lint (not_unsafe_ptr_arg_deref) fires on the very design this port
// mirrors. The invariants live in this file's crate documentation.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod accept;
pub mod allocate;
pub mod backend;
pub mod copy_price;
pub mod copy_rule;
pub mod cost_context;
pub mod cost_identity;
pub mod context_copy;
pub mod depth_constants;
pub mod draft_tree;
pub mod drafter_attention;
pub mod metal_cost_heal;
pub mod grammar_parallel;
pub mod grammar_readiness;
pub mod grammar_time;
pub mod grammar_window;
pub mod handover;
pub mod invariance;
pub mod hold_price;
pub mod price_log;
pub mod preempt;
pub mod outgrown;
pub mod root_copy;
pub mod shared_drafts;
pub mod shared_round;
pub mod lone_copy;
pub mod pieces;
pub mod open_first;
pub mod lane_trace;
pub mod lone_costs;
pub mod long_loop;
pub mod memory_restore;
pub mod mtp_policy;
pub mod pocket_usage;
pub mod prefill_widths;
pub mod readout;
pub mod recall;
pub mod recall_store;
pub mod recall_record;
pub mod round_receipt;
pub mod row_cost;
pub mod step_cap;
pub mod stop_boundary_gate;
pub use tensorfold_core::why;
pub mod cache_modes;
pub mod cost_cache;
pub mod cost_rule;
pub mod lane_host;
pub mod lane_host_health;
pub mod lane_stream;
pub mod lane_host_grammar;
pub mod lane_host_admit;
pub mod lane_host_many;
pub mod lane_host_decode_share;
pub mod lane_host_end;
pub mod lane_host_env;
pub mod lane_host_fill;
pub mod lane_host_load;
pub mod lane_host_memory;
pub mod lane_host_myelin;
pub mod lane_prompt_only;
pub mod lane_prompt_complete;
pub mod lane_prompt_metadata;
pub mod lane_host_explore_host;
pub mod lane_thread;
pub mod lane_host_prefix;
pub mod lane_host_score;
pub mod lane_host_srpt;
pub mod lane_activity;
pub mod lane_cache_queue;
pub mod lane_host_backlog;
pub mod lane_host_fetch;
pub mod lane_host_ledger;
pub mod lane_host_pressure;
pub mod lane_rounds;
pub mod lane_host_status;
pub mod lane_host_progress;
pub mod lane_host_warm;
pub mod lane_host_rows;
mod lane_host_kept_state;
pub mod comb;
pub mod config;
pub mod depth;
pub mod embedding;
pub mod engine;
pub mod json_copy;
pub mod events;
pub mod fake;
pub mod fill;
pub mod gpu_full;
pub mod gpu_rule;
pub mod gpu_select;
pub mod grammar;
pub mod penalty_rows;
pub mod plan_lanes;
pub mod recorder;
pub mod late_draft;
pub mod learned_dirs;
pub mod learned_disk;
#[cfg(unix)]
pub mod originals;
#[cfg(unix)]
pub mod originals_files;
#[cfg(all(unix, test))]
mod originals_test;
#[cfg(all(unix, test))]
mod originals_lock_walks;
pub mod handover_stores;
pub mod handover_engine;
pub mod learned_plan;
pub mod page_disk_files;
pub mod page_disk_worker;
pub mod prompt_page_disk;
pub mod prompt_cache;
pub mod prompt_cache_repeat;
pub mod prompt_cache_others;
pub mod prompt_cache_policy;
pub mod prompt_cache_reserve;
pub mod prompt_cache_divergence;
pub mod prompt_cache_lookup_log;
pub mod prompt_cache_status;
pub mod prompt_cache_miss;
pub mod prompt_cache_restore;
pub mod prompt_cache_shed;
pub mod prompt_cache_why;
pub mod prompt_cache_decay;
pub mod prompt_cuts;
pub mod prompt_interior;
pub mod prompt_intermediate;
pub mod prompt_message_starts;
pub mod prompt_imprint;
pub mod imprint_ops_timing;
pub mod rows_startup_timing;
#[cfg(test)]
pub(crate) mod prompt_cache_fake;
#[cfg(test)]
pub(crate) mod preempt_fake;
#[cfg(test)]
mod lone_costs_test;
#[cfg(test)]
mod deep_chain_test;
#[cfg(test)]
mod memory_pressure;
#[cfg(test)]
mod open_trace_test;
#[cfg(test)]
mod prompt_cache_others_test;
#[cfg(test)]
mod prompt_cache_index_test;
#[cfg(test)]
mod prompt_cache_lifetime_test;
#[cfg(test)]
mod prompt_cache_interior_test;
#[cfg(test)]
mod prompt_cache_intermediate_test;
#[cfg(test)]
mod prompt_cache_message_starts_test;
#[cfg(test)]
mod prompt_cache_give_test;
#[cfg(test)]
mod prompt_radix_test;
#[cfg(test)]
mod prompt_radix_upstream_test;
#[cfg(test)]
mod prompt_page_disk_test;
#[cfg(test)]
mod page_disk_faults_test;
#[cfg(test)]
mod lane_host_fetch_test;
#[cfg(test)]
mod lane_host_fill_test;

#[cfg(test)]
mod lane_host_frame_test;
#[cfg(test)]
mod lane_memory_test;
#[cfg(test)]
mod lane_host_scope_test;
#[cfg(test)]
mod lane_host_rows_test;
#[cfg(test)]
mod lane_host_reuse_test;
#[cfg(test)]
mod lane_host_flush_test;
#[cfg(test)]
mod lane_host_status_test;
#[cfg(test)]
mod lane_host_strand_test;
#[cfg(test)]
pub(crate) mod lane_host_test_support;
#[cfg(test)]
mod handover_engine_test;
#[cfg(test)]
mod rows_prefetch_stack_test;
#[cfg(test)]
mod lane_host_many_walks;
pub mod prompt_learn;
pub mod rows_ask;
pub mod rows_cadence;
pub mod rows_dropped;
pub mod rows_expiry;
#[cfg(test)]
pub(crate) mod rows_fake;
#[cfg(test)]
pub(crate) mod rows_async_fixture;
#[cfg(test)]
mod rows_flush_retain_test;
#[cfg(test)]
mod rows_close_test;
#[cfg(test)]
mod rows_over_test;
#[cfg(test)]
mod rows_reclaim_test;
#[cfg(test)]
mod rows_drop_test;
#[cfg(test)]
mod rows_fallback_test;
#[cfg(test)]
mod rows_recall_select_test;
#[cfg(test)]
mod rows_isolation_test;
#[cfg(test)]
mod rows_spill_test;
#[cfg(test)]
mod rows_spill_safety_test;
#[cfg(test)]
mod rows_cadence_test;
#[cfg(test)]
mod page_disk_startup_test;
#[cfg(test)]
mod rows_serial_test;
#[cfg(test)]
mod rows_expiry_test;
#[cfg(test)]
mod rows_charge_test;
#[cfg(test)]
mod rows_image_note_test;
#[cfg(test)]
mod rows_tier_test;
#[cfg(test)]
mod rows_cadence_floor_test;
#[cfg(test)]
mod rows_cadence_audit_test;
#[cfg(test)]
mod rows_pool_select_test;
#[cfg(test)]
mod rows_refusal_test;
#[cfg(test)]
mod rows_prefetch_test;
#[cfg(test)]
mod rows_restore_burst_test;
#[cfg(test)]
mod rows_async_test;
#[cfg(test)]
mod rows_borrowed_test;
#[cfg(test)]
mod rows_stage_test;
#[cfg(test)]
mod rows_slice_test;
#[cfg(test)]
mod rows_cadence_slice_test;
#[cfg(test)]
mod rows_capture_test;
#[cfg(test)]
mod rows_slice_floor_test;
#[cfg(test)]
pub(crate) mod rows_scale_fixture;
#[cfg(test)]
mod rows_startup_fault_test;
#[cfg(test)]
mod rows_startup_scale_test;
#[cfg(test)]
pub(crate) mod rows_test_wait;
#[cfg(test)]
mod rows_store_test;
pub mod rows_io;
pub mod rows_prefetch;
pub mod rows_read;
pub mod rows_select;
pub mod rows_verify;
pub mod rows_slice;
pub mod rows_store;
pub mod rows_write;
pub mod rows_write_sync;
pub mod prompt_radix_evict;
pub mod prompt_radix_make;
pub mod prompt_radix_parts;
pub mod prompt_radix_query;
pub mod proposal_head;
pub mod proposal_score;
pub mod proposer;
pub mod sampling;
pub mod serve_cancel;
pub mod serve_sample;
pub mod sampling_row;
pub mod sampling_row_topk;
pub mod sampling_selection;
#[cfg(test)]
pub(crate) mod sampling_reference;
pub mod serial_host;
pub mod solo_chunk;
pub mod shape;
pub mod shape_prefixes;
pub mod cache_images;
pub mod prompt_radix_tail;
pub mod prompt_radix_tree;
pub mod prompt_radix_why;
pub mod shared_price;
pub mod snap_rules;
pub mod cuda_snaps;
pub mod stagger;
pub mod stream;
pub mod table;
pub mod trail;
pub mod trim;
pub mod window_cut;
pub mod windows;

pub use allocate::Cost;
pub use backend::{
    Alternative, Backend, Clock, DraftRequest, Feed, Features, FixedClock, Mark, Normalized,
    Verified, WallClock, Window,
};
pub use config::{Config, Model};
pub use engine::Engine;
pub use tensorfold_engine::Sampling; // upstream: lanes.zig:33
pub use tensorfold_engine::LogprobRow; // upstream: lanes.zig:35
pub use tensorfold_engine::logprob::ROW_WORDS as row_words; // the row's words, upstream logprob.words
pub use lane_host::LaneHost;
pub use proposer::{Proposer, SuffixLookup};
pub use stream::{Held, Mode, Reason, Spec, Stream};
pub use table::Table;
pub use trim::Trim;

/// The core's errors, one flat set like the Zig error unions it mirrors; family
/// backends carry their own words through `Backend`.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// A prompt pass saw its request cancelled between chunks.
    Cancelled,
    /// Logprob rows must arrive one a committed token.
    LogprobRowsMismatch,
    /// Tree parents must precede their children.
    ParentAfterChild,
    /// A lane tree's rows or candidate ranks exceed the held window.
    BadLanes,
    /// A tree choice's parent was not among the kept nodes.
    ParentNotKept,
    /// A trim policy listed nodes for a chain or a held tree.
    TrimNodesNeedTree,
    /// Held device drafts could not be read for a grammar window.
    HeldDraftsUnreadable,
    BadMaxRows,
    BadNgram,
    MinMatchBelowNgram,
    /// The history and tail together exceed a usize.
    ContextTooLong,
    /// The reply's grammar matcher refused.
    Grammar(crate::grammar::Error),
    /// A score picked a padding column.
    ProposalPaddingPick,
    /// A stream's device bytes overflow a usize.
    StreamSizeOverflow,
    ProposalIdentityMismatch,
    ProposalPlacementUnsupported,
    ProposalPaused,
    ProposalScoreShape,
    ProposalSubsetUnsupported,
    ProposalFullUnsupported,
    ProposalServiceUnsupported,
    /// The backend serves no feature taps.
    NoFeatures,
    /// The head timer refused a sample.
    UnexpectedHead,
    /// A width ended with no positive finite time.
    InvalidWindowCost,
    /// A copy prefix was priced with no acceptance chances.
    EmptyCopyChances,
    /// The hold pass was given more streams than a batch holds.
    BadHoldStreamCount,
    /// A window carried both held drafts and host tokens.
    MixedDrafts,
    /// A tree request where the drafter builds none.
    TreesNotBuilt,
    /// A stream the drafter has not opened.
    NotDrafting,
    /// The backend has no memory for another lane yet (upstream
    /// `error.LaneMemory`); the host requeues the job until a lane frees.
    LaneMemory,
    /// A folded-memory prefix a backend could not restore
    /// (`memory_restore.zig:5  refuseFallback`).
    MemoryRestoreFailed,
    /// A background prompt pass saw real work waiting and kept its prefix
    /// (upstream `error.Yielded`).
    Yielded,
    /// No first token was given or read.
    NoFirstToken,
    /// Owed rows did not end where the round began.
    OwedRowsNotContiguous,
    /// Two rounds' windows disagree.
    WindowMismatch,
    /// The backend gives no first-row logprob.
    LogprobsUnsupported,
    /// A backend refused a position it does not hold.
    PositionMismatch,
    /// The backend serves no prompt pieces (upstream `error.NoPieces`).
    NoPieces,
    /// The backend has no stepped prompt pass (upstream `error.NoPrefillSteps`).
    NoPrefillSteps,
    /// A preempted lane swap failed its content digest (upstream
    /// `error.SwapDigestMismatch`).
    SwapDigestMismatch,
    /// An environment variable held text its rule refuses (upstream
    /// `error.InvalidEnvironment`).
    InvalidEnvironment,
    RowsNotHeld,
    NotAtMark,
    NothingToKeep,
    /// The decision log had no such field to fill (upstream `error.NoSuchField`).
    NoSuchField,
    /// A family backend's refusal, with its own words (the Zig engine logs and
    /// propagates; the port carries the message).
    Backend(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Cancelled => f.write_str("the request was cancelled"),
            Error::LogprobRowsMismatch => f.write_str("logprob rows must arrive one a committed token"),
            Error::ParentAfterChild => f.write_str("a tree's parents must precede its children"),
            Error::BadLanes => f.write_str("BadLanes"),
            Error::ParentNotKept => f.write_str("ParentNotKept"),
            Error::TrimNodesNeedTree => f.write_str("TrimNodesNeedTree"),
            Error::HeldDraftsUnreadable => f.write_str("HeldDraftsUnreadable"),
            Error::BadMaxRows => f.write_str("max rows must be one or more"),
            Error::BadNgram => f.write_str("the n-gram size is out of range"),
            Error::MinMatchBelowNgram => f.write_str("the minimum match is below the n-gram"),
            Error::ContextTooLong => f.write_str("the context is too long"),
            Error::Grammar(e) => write!(f, "grammar: {e}"),
            Error::ProposalPaddingPick => f.write_str("ProposalPaddingPick"),
            Error::StreamSizeOverflow => f.write_str("StreamSizeOverflow"),
            Error::ProposalIdentityMismatch => f.write_str("ProposalIdentityMismatch"),
            Error::ProposalPlacementUnsupported => f.write_str("ProposalPlacementUnsupported"),
            Error::ProposalPaused => f.write_str("ProposalPaused"),
            Error::ProposalScoreShape => f.write_str("ProposalScoreShape"),
            Error::ProposalSubsetUnsupported => f.write_str("ProposalSubsetUnsupported"),
            Error::ProposalFullUnsupported => f.write_str("ProposalFullUnsupported"),
            Error::ProposalServiceUnsupported => f.write_str("ProposalServiceUnsupported"),
            Error::NoFeatures => f.write_str("the backend serves no feature taps"),
            Error::UnexpectedHead => f.write_str("UnexpectedHead"),
            Error::InvalidWindowCost => f.write_str("InvalidWindowCost"),
            Error::EmptyCopyChances => f.write_str("EmptyCopyChances"),
            Error::BadHoldStreamCount => f.write_str("BadHoldStreamCount"),
            Error::MixedDrafts => f.write_str("MixedDrafts"),
            Error::TreesNotBuilt => f.write_str("TreesNotBuilt"),
            Error::NotDrafting => f.write_str("NotDrafting"),
            Error::LaneMemory => f.write_str("LaneMemory"),
            Error::MemoryRestoreFailed => f.write_str("MemoryRestoreFailed"),
            Error::Yielded => f.write_str("Yielded"),
            Error::NoFirstToken => f.write_str("NoFirstToken"),
            Error::OwedRowsNotContiguous => f.write_str("OwedRowsNotContiguous"),
            Error::WindowMismatch => f.write_str("WindowMismatch"),
            Error::LogprobsUnsupported => f.write_str("the backend gives no first-row logprob"),
            Error::PositionMismatch => f.write_str("a backend refused a position it does not hold"),
            Error::NoPieces => f.write_str("NoPieces"),
            Error::NoPrefillSteps => f.write_str("NoPrefillSteps"),
            Error::SwapDigestMismatch => f.write_str("SwapDigestMismatch"),
            Error::InvalidEnvironment => f.write_str("InvalidEnvironment"),
            Error::RowsNotHeld => f.write_str("the backend holds fewer rows than asked"),
            Error::NotAtMark => f.write_str("the prompt pass does not stand at the mark"),
            Error::NothingToKeep => f.write_str("no recorded round to keep rows of"),
            Error::NoSuchField => f.write_str("NoSuchField"),
            Error::Backend(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}

impl From<crate::grammar::Error> for Error {
    fn from(e: crate::grammar::Error) -> Self {
        Error::Grammar(e)
    }
}

impl From<crate::events::NoSuchField> for Error {
    fn from(_: crate::events::NoSuchField) -> Self {
        Error::NoSuchField
    }
}

/// The words a family's error maps to inside the core (upstream funnels `anyerror`
/// through; the port keeps the message).
pub fn backend_error(text: impl Into<String>) -> Error {
    Error::Backend(text.into())
}

pub mod drafted;
pub mod drafter;
pub mod drafter_depth_sweep;
pub mod draft_sources;
pub mod prompt_cache_report;
pub mod rows_startup_corpus;
pub mod cache_why_event;
#[cfg(test)]
mod fill_walks;
#[cfg(test)]
mod prompt_cache_newest_walks;
#[cfg(test)]
mod lane_host_admit_requeue_test;
#[cfg(test)]
mod drafted_host_fixtures;
#[cfg(test)]
mod root_copy_drafted_walks_test;
#[cfg(test)]
mod price_log_shared_walks_test;
#[cfg(test)]
mod prompt_cache_status_walks;
#[cfg(test)]
mod lane_host_kept_borrow_walks;
#[cfg(test)]
mod lane_host_backend_why_test;
#[cfg(test)]
mod lane_host_stale_walks;
#[cfg(test)]
mod recall_store_walks;
#[cfg(test)]
mod comb_target_walks;
#[cfg(test)]
mod depth_rule_walks;
#[cfg(test)]
mod fill_trim_walks;
#[cfg(test)]
mod stream_guard_walks;
#[cfg(test)]
mod cache_salt_disk_walks;
#[cfg(test)]
mod cache_salt_host_walks;
#[cfg(test)]
mod learned_index_orphan_walks;

#[cfg(test)]
mod learned_part_walks;
#[cfg(test)]
mod learned_index_shared_walks;
#[cfg(test)]
mod learned_fault_walks;
#[cfg(test)]
mod prompt_learn_peer_walks;
#[cfg(test)]
mod prompt_radix_groups_walks;
#[cfg(test)]
mod kv_prompts_why_walks;
#[cfg(test)]
mod kv_pool_tail_walks;
