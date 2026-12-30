//! The round loop's constants from the model's attributes and the engine's
//! settings (Python _family_setup).
//!
//! Port of `zig/src/core/lanes/config.zig`.

use crate::allocate::extend_costs;
pub use crate::allocate::Cost;
use crate::depth::Constants;
use crate::hold_price::HoldCost;
use crate::table::Table;
use crate::Error;

/// The class default acceptance by depth (Python DraftDepth.depth_prior).
/// Upstream: `config.zig:11  pub const default_prior`.
pub const DEFAULT_PRIOR: [f64; 15] = [
    0.85, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
];

/// A draft head's KV cache shape (config.zig:10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftKv {
    pub bytes: u64,
    pub dtype: KvDtype,
    pub scope: KvScope,
}

/// A draft KV's element type (config.zig:12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    Bf16,
    F16,
    Fp8,
    Fp8Bf16,
}

/// Which streams share a draft KV (config.zig:13).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvScope {
    #[default]
    Stream,
    StreamLimit,
    Rank,
}

/// What a backend reports about its loaded model: the attributes the Python engine
/// reads at setup. Upstream: `config.zig:14  pub const Model` (the family's
/// `facts()` fills this). The field defaults mirror upstream's own
/// (streams_exact and speculate_early true, one draft a round).
#[derive(Clone, Copy)]
pub struct Model<'a> {
    /// The widest window that reproduces one-token steps bit for bit.
    pub exact_width: u32,
    /// A lone stream's first copy window (0: the exact width).
    pub first_copy_rows: u32,
    /// One-token rounds may run a step ahead (pipelined).
    pub gpu_tokens: bool,
    /// A draft head is loaded.
    pub mtp: bool,
    /// The head can draft from a verify's rows.
    pub speculate: bool,
    /// Draft every row's first draft behind the verify.
    pub speculate_early: bool,
    /// The head's acceptance by depth until a stream has its own.
    pub draft_prior: &'a [f64],
    /// The newest round's weight in a depth's acceptance estimate (0: the
    /// core's) (config.zig:33 depth_rate).
    pub depth_rate: f64,
    /// Plain rounds compete with drafted depths.
    pub plain_guard: bool,
    /// Head drafts a round at most.
    pub drafts: u32,
    /// Forward ms by exact window width (timed at load).
    pub window_costs: &'a [Cost],
    /// One chained head step (timed at load).
    pub mtp_step_ms: f64,
    /// A shared round's head step when it differs from the lone price
    /// (config.zig:49; null keeps `mtp_step_ms`).
    pub shared_step_ms: Option<f64>,
    /// The draft head's KV cache shape (config.zig:21).
    pub draft_kv: Option<DraftKv>,
    /// A positive draft depth runs one fixed block pass (config.zig:22).
    pub fixed_draft_block: bool,
    /// `shared_costs` came from another machine: learn what a row costs
    /// here (config.zig:23 learn_row_costs).
    pub learn_row_costs: bool,
    /// Reserve useful shared head rows before a proposal pass
    /// (config.zig:25).
    pub allocate_shared_drafts: bool,
    /// Retain the cost rule's depth cap before reserving shared rows
    /// (config.zig:26).
    pub limit_shared_drafts: bool,
    /// A shared round's streams may take head drafts (config.zig:27).
    pub shared_heads: bool,
    /// Verified context copies precede head drafts and skip their proposal
    /// pass (config.zig:27 root_copies).
    pub root_copies: bool,
    /// A copy window is priced by its stream's own copies, not copy_rate's
    /// prior (config.zig:29 own_copy_rates).
    pub own_copy_rates: bool,
    /// A hold costs a pass of its own: none is asked for a stream with a copy
    /// ahead (config.zig:53).
    pub copy_first: bool,
    /// The hold pass's ms by blocks and depth (config.zig:54).
    pub hold_costs: &'a [HoldCost],
    /// One absorb pass's ms (config.zig:59).
    pub absorb_ms: f64,
    /// The most head drafts a stream chains in a shared round
    /// (config.zig:46).
    pub shared_mtp_cap: u32,
    /// `window_costs` price a lone stream only; shared forwards use
    /// `shared_costs` (config.zig:45 window_costs_lone).
    pub window_costs_lone: bool,
    /// `allocate_shared_drafts`: a shared round's most head drafts a stream
    /// (0: drafts) (config.zig:46 shared_drafts).
    pub shared_drafts: u32,
    /// A shared round's draft past a stream's first, as the backend's head
    /// runs it (0: priced free) (config.zig:50 draft_step_ms).
    pub draft_step_ms: f64,
    /// A head whose steps cost more than the floor's cut saves
    /// (config.zig:44).
    pub draft_confidence: Option<f64>,
    /// Constants.floor_rates: a head whose steps cost more than the floor's
    /// cut saves (config.zig:35).
    pub floor_rates: bool,
    /// Granted depths: the last grant plus its slack (config.zig:50).
    pub granted_depth: bool,
    /// Drafts past a grant (config.zig:51).
    pub draft_slack: u32,
    /// Matching tokens a copy needs beside a drafter's proposals
    /// (config.zig:55).
    pub copy_match: i64,
    /// Width-one streams may share a forward without a wider per-stream
    /// window (config.zig:52 plain_share).
    pub plain_share: bool,
    /// Shared forwards keep each stream's bits.
    pub streams_exact: bool,
    /// The backend runs several streams' windows in one forward.
    pub hidden_rows: bool,
    /// A shared forward's rows at most (0: 32).
    pub batch_rows: u32,
    /// A shared forward's streams at most (0: 32).
    pub max_streams: u32,
    /// Shared forwards' ms by total rows (timed at load).
    pub shared_costs: &'a [Cost],
    /// The head gives each drafted node's chance of landing.
    pub draft_probabilities: bool,
    /// The head drafts every stream of a shared round in one batch.
    pub draft_streams: bool,
    /// A shared round with this many streams or more drafts none (0: off)
    /// (config.zig:61 plain_streams).
    pub plain_streams: u32,
    /// A prompt in pieces leaves its last token for the next shared round's
    /// window (Backend.join) (config.zig:66 join_tail).
    pub join_tail: bool,
    /// A round's pieces go to the backend in one call (Backend.pieces)
    /// (config.zig:67 piece_runs).
    pub piece_runs: bool,
    /// With `join_tail`: a round's joined prompts' first drafts in one call
    /// (config.zig:68 join_drafts).
    pub join_drafts: bool,
    /// A round's finals go to the backend together first (Backend.finals)
    /// (config.zig:69 replay_runs).
    pub replay_runs: bool,
    /// Global serving switch for copies, independent of shared verification
    /// capacity (config.zig:28 copy_drafts).
    pub copy_drafts: bool,
    /// A lone stream proposes copies (false: only streams in shared rounds
    /// do) (config.zig:74 lone_copies).
    pub lone_copies: bool,
    /// A lone stream's copies compete with its own plain rounds (a family
    /// opts in) (config.zig:40 copy_guard).
    pub copy_guard: bool,
    /// A lone head window shares its agreeing copy path and appends the rest
    /// (config.zig:72 context_copies).
    pub context_copies: bool,
    /// The head drafts trees of lanes (DraftRequest.lanes) and holds them.
    pub head_trees: bool,
    /// A lone stream's window ms by rows, up to its widest tree (timed at load).
    pub lane_costs: &'a [Cost],
    /// Rounds priced from the cost tables alone, no wall clock
    /// (config.zig:117 timed).
    pub timed: bool,
    /// Live lone-window pricing probes at these target row boundaries
    /// (0: off) (config.zig:71 lone_cost_tile).
    pub lone_cost_tile: u32,
}

impl Default for Model<'_> {
    fn default() -> Self {
        Model {
            exact_width: 1,
            first_copy_rows: 0,
            gpu_tokens: false,
            mtp: false,
            speculate: false,
            speculate_early: true,
            draft_prior: &[],
            depth_rate: 0.0,
            plain_guard: false,
            drafts: 1,
            window_costs: &[],
            mtp_step_ms: 0.0,
            shared_step_ms: None,
            draft_kv: None,
            fixed_draft_block: false,
            learn_row_costs: false,
            allocate_shared_drafts: false,
            limit_shared_drafts: false,
            shared_heads: true,
            root_copies: false,
            own_copy_rates: false,
            copy_first: false,
            hold_costs: &[],
            absorb_ms: 0.0,
            shared_mtp_cap: 0,
            window_costs_lone: false,
            shared_drafts: 0,
            draft_step_ms: 0.0,
            draft_confidence: None,
            floor_rates: false,
            granted_depth: false,
            draft_slack: 0,
            copy_match: 0,
            plain_share: false,
            streams_exact: true,
            hidden_rows: false,
            batch_rows: 0,
            max_streams: 0,
            shared_costs: &[],
            draft_probabilities: false,
            draft_streams: false,
            plain_streams: 0,
            join_tail: false,
            piece_runs: false,
            join_drafts: false,
            replay_runs: false,
            copy_drafts: true,
            lone_copies: true,
            copy_guard: false,
            context_copies: false,
            head_trees: false,
            lane_costs: &[],
            timed: true,
            lone_cost_tile: 0,
        }
    }
}

impl Model<'_> {
    /// The zero-facts model (upstream's field defaults): plain one-row rounds.
    pub fn plain() -> Model<'static> {
        Model::default()
    }
}

/// Upstream: `config.zig:37  pub const Config`.
pub struct Config {
    /// Reserve useful shared head rows before a proposal pass
    /// (config.zig:79 allocate_shared_drafts).
    pub allocate_shared_drafts: bool,
    /// Retain the cost rule's depth cap before reserving shared rows
    /// (config.zig:80 limit_shared_drafts).
    pub limit_shared_drafts: bool,
    /// A shared round's streams may take head drafts (config.zig:81).
    pub shared_heads: bool,
    /// Verified context copies precede head drafts (config.zig:82).
    pub root_copies: bool,
    /// A copy window is priced by its stream's own copies (config.zig:85).
    pub own_copy_rates: bool,
    pub family_width: u32,
    pub max_copy: u32,
    pub first_copy: u32,
    pub base_width: u32,
    pub family_mtp: bool,
    pub speculate_early: bool,
    pub pipelined: bool,
    pub plain_guard: bool,
    /// Model.copy_guard: off unless the family sets it (config.zig:92).
    pub copy_guard: bool,
    /// Model.context_copies, within the existing verification width
    /// (config.zig:127).
    pub context_copies: bool,
    pub most_drafts: u32,
    /// A lone stream proposes copies (config.zig:130 lone_copies).
    pub lone_copies: bool,
    pub family_streams: bool,
    pub batch_rows: u32,
    pub batch_streams: u32,
    pub node_probabilities: bool,
    /// Model.granted_depth (config.zig:99).
    pub granted_depth: bool,
    /// Model.plain_streams (config.zig:100).
    pub plain_streams: u32,
    /// Rows a window may grow to with suffix-match branches (0: off; fill.zig).
    pub fill_lanes: u32,
    /// Context tokens a suffix-match branch must match (shorter ones are
    /// coincidental phrases).
    pub fill_match: u32,
    /// The share of grafted rows a stream must keep to go on reading its chain
    /// back every round.
    pub fill_floor: f64,
    pub draft_streams: bool,
    pub head_trees: bool,
    /// A prompt in pieces leaves its last token as the pending row of its
    /// first shared round's window (config.zig:107).
    pub join_tail: bool,
    /// A round's pieces of several streams in one backend call
    /// (config.zig:109).
    pub piece_runs: bool,
    /// With `join_tail`: a round's joined prompts get their first drafts in
    /// one backend call (config.zig:111).
    pub join_drafts: bool,
    /// A round's finished prompts to the backend together before their
    /// finishes (config.zig:113).
    pub replay_runs: bool,
    /// A lone stream's lanes at most, the planner picking each round's (0: the
    /// depth rule's chain).
    pub head_lanes: u32,
    /// And their depth at most.
    pub head_depth: u32,
    /// The planner prices each pick from the stream's own measured rounds (seeded
    /// from the table).
    pub own_prices: bool,
    pub depth_prior: Vec<f64>,
    pub family_costs: Table,
    pub shared_costs: Table,
    /// Window ms by rows to 64 (plan_lanes).
    pub lane_costs: Table,
    pub mtp_step_ms: f64,
    /// Model.draft_step_ms (config.zig:123).
    pub draft_step_ms: f64,
    /// Model.shared_drafts (config.zig:124).
    pub shared_drafts: u32,
    /// Model.shared_mtp_cap (config.zig:125).
    pub shared_mtp_cap: u32,
    /// Model.draft_kv (config.zig:79).
    pub draft_kv: Option<DraftKv>,
    /// Matching tokens a copy needs (rejects coincidental indentation).
    pub enter_match: i64,
    /// A copied token's chance of landing in allocation.
    pub copy_rate: f64,
    /// A head whose steps cost more than the floor's cut saves
    /// (config.zig:41 draft_confidence).
    pub draft_confidence: Option<f64>,
    /// `false`: rounds priced from the cost tables alone (config.zig:117).
    pub timed: bool,
    /// Live lone-window pricing probes at target row boundaries
    /// (config.zig:126 lone_cost_tile).
    pub lone_cost_tile: u32,
    pub k: Constants,
}

impl Config {
    /// Upstream: `config.zig:68  pub fn init(gpa, m, max_rows, max_draft)`.
    pub fn new(m: &Model<'_>, max_rows: u32, max_draft: u32) -> Result<Config, Error> {
        if max_rows < 1 {
            return Err(Error::BadMaxRows);
        }
        let width = 1.max(m.exact_width.max(1).min(max_rows));
        let max_copy = if m.copy_drafts { width - 1 } else { 0 };
        let first_rows: i64 = if m.first_copy_rows != 0 {
            m.first_copy_rows as i64
        } else {
            width as i64
        };
        let first_copy = 1.max((max_copy as i64).min(first_rows - 1)) as u32;
        let prior: &[f64] = if !m.draft_prior.is_empty() {
            m.draft_prior
        } else {
            &DEFAULT_PRIOR
        };
        let streams = (width >= 2 || m.plain_share) && m.streams_exact && m.hidden_rows;
        let batch_rows: u32 = if m.batch_rows != 0 { m.batch_rows } else { 32 };
        let mut family_costs = Table::new();
        for c in m.window_costs {
            if c.width >= 1 && c.width <= width {
                family_costs.put(c.width as i64, c.ms);
            }
        }
        // Shared forwards: window costs then timed shared rows (a later table
        // overrides), extended to batch_rows.
        let mut timed: Vec<Cost> = Vec::new();
        let shared_table: &[Cost] = if m.window_costs_lone { &[] } else { m.window_costs };
        for table in [shared_table, m.shared_costs] {
            for &c in table {
                if c.width < 1 || c.width > batch_rows {
                    continue;
                }
                match timed.iter_mut().find(|t| t.width == c.width) {
                    Some(t) => t.ms = c.ms,
                    None => timed.push(c),
                }
            }
        }
        Ok(Config {
            allocate_shared_drafts: m.allocate_shared_drafts,
            limit_shared_drafts: m.limit_shared_drafts,
            shared_heads: m.shared_heads,
            root_copies: m.root_copies && m.copy_drafts,
            own_copy_rates: m.own_copy_rates,
            family_width: width,
            max_copy,
            first_copy,
            base_width: width.min(first_copy + 1),
            family_mtp: m.mtp && width >= 2 && m.speculate,
            speculate_early: m.speculate_early && !(m.root_copies && m.copy_drafts),
            pipelined: m.gpu_tokens,
            plain_guard: m.plain_guard,
            copy_guard: m.copy_guard,
            context_copies: m.context_copies && m.copy_drafts,
            most_drafts: m.drafts.min(width - 1).min(max_draft),
            lone_copies: m.lone_copies,
            family_streams: streams,
            batch_rows,
            batch_streams: if streams {
                if m.max_streams != 0 { m.max_streams } else { 32 }
            } else {
                1
            },
            node_probabilities: m.draft_probabilities || m.draft_confidence.is_some(),
            granted_depth: m.granted_depth && m.draft_probabilities,
            plain_streams: m.plain_streams,
            fill_lanes: 0,
            fill_match: 8,
            fill_floor: 0.35,
            draft_streams: m.draft_streams,
            head_trees: m.head_trees,
            join_tail: m.join_tail,
            piece_runs: m.piece_runs,
            join_drafts: m.join_drafts,
            replay_runs: m.replay_runs,
            head_lanes: 0,
            head_depth: 16,
            own_prices: true,
            depth_prior: prior.to_vec(),
            family_costs,
            shared_costs: extend_costs(&timed, batch_rows),
            lane_costs: extend_costs(m.lane_costs, 64),
            mtp_step_ms: m.mtp_step_ms,
            draft_step_ms: m.draft_step_ms,
            shared_drafts: m.shared_drafts,
            shared_mtp_cap: m.shared_mtp_cap,
            draft_kv: m.draft_kv,
            enter_match: 1.max(m.copy_match),
            copy_rate: 0.94,
            draft_confidence: m.draft_confidence,
            timed: m.timed,
            lone_cost_tile: m.lone_cost_tile,
            k: Constants {
                shared_step_ms: m.shared_step_ms,
                fixed_draft_block: m.fixed_draft_block,
                depth_rate: if m.depth_rate > 0.0 {
                    m.depth_rate
                } else {
                    Constants::default().depth_rate
                },
                learn_rows: m.learn_row_costs,
                draft_slack: if m.draft_slack > 0 {
                    i64::from(m.draft_slack)
                } else {
                    Constants::default().draft_slack
                },
                grant_slack: if m.draft_slack > 0 {
                    i64::from(m.draft_slack)
                } else {
                    Constants::default().grant_slack
                },
                short_slack: if m.draft_slack > 0 {
                    i64::from(m.draft_slack)
                } else {
                    Constants::default().short_slack
                },
                copy_first: m.copy_first && !m.context_copies,
                floor_rates: m.floor_rates,
                hold_costs: m.hold_costs.to_vec(),
                absorb_ms: m.absorb_ms,
                ..Constants::default()
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors config.zig:130 "setup derives widths like Python".
    #[test]
    fn setup_derives_widths_like_python() {
        let costs: Vec<Cost> = (1..=8)
            .map(|w| Cost { width: w, ms: 5.0 + w as f64 })
            .collect();
        let c = Config::new(
            &Model {
                exact_width: 64,
                first_copy_rows: 16,
                gpu_tokens: true,
                mtp: true,
                speculate: true,
                drafts: 4,
                hidden_rows: true,
                batch_rows: 128,
                max_streams: 64,
                window_costs: &costs,
                ..Model::default()
            },
            64,
            63,
        )
        .unwrap();
        assert_eq!(c.first_copy, 15);
        assert_eq!(c.base_width, 16);
        assert_eq!(c.most_drafts, 4);
        assert!(c.family_mtp && c.family_streams);
    }
}
