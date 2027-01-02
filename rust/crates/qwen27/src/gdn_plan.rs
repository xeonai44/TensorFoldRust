//! Flattened windows retain local parent indices and global projected-row
//! indices in separate buffers.
//!
//! Port of `zig/src/families/qwen27/gdn_plan.zig` (69 lines) and the pool's
//! validate/Budget (upstream gdn_pool.zig, 106 lines).

use crate::gdn_contract::{Keep, Params, Segment, Shape};
use crate::state::Window;
use tensorfold_core::tree_slots::{self, Step};

/// The most rows a frame takes (upstream gpu_frame.zig:10 max_rows).
pub const MAX_ROWS: usize = 2048;

/// Why a plan or pool record refused (upstream gdn_plan/gdn_pool's error
/// set, folded into the contract's).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    BadGdnPlan,
    OverlappingGdnCommit,
    BadPath,
    BadGdnPool,
    BadGdnPoolIndex,
    BadGdnPoolPlan,
    BadSlotPlan,
    BadSlotParents,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            PlanError::BadGdnPlan => "bad GDN plan",
            PlanError::OverlappingGdnCommit => "two streams commit into one state slot",
            PlanError::BadPath => "bad accepted path",
            PlanError::BadGdnPool => "bad GDN pool",
            PlanError::BadGdnPoolIndex => "bad GDN pool index",
            PlanError::BadGdnPoolPlan => "bad GDN pool plan",
            PlanError::BadSlotPlan => "bad slot plan",
            PlanError::BadSlotParents => "bad slot parents",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for PlanError {}

/// One stream's input (upstream gdn_plan.zig:5  Input).
pub struct Input<'a> {
    pub window: &'a Window,
    pub state_slot: u32,
    pub next_slot: u32,
    pub path: &'a [u32],
}

/// The flattened round (upstream gdn_plan.zig:7  Plan).
pub struct Plan {
    pub parents: Vec<i32>,
    pub windows: Vec<u32>,
    pub row_slots: Vec<u32>,
    pub segments: Vec<Segment>,
    pub keeps: Vec<Keep>,
    pub kept_rows: Vec<u32>,
    /// One depth-first register schedule a row, or default steps when the
    /// compact assignment overflowed.
    pub slot_steps: Vec<Step>,
    /// The slot steps as the column scan reads them.
    pub flows: Vec<u32>,
    /// Every window is one tree, so `flows` holds its steps.
    pub flowing: bool,
    /// Every window fit its slot limit and `slot_steps` is a schedule.
    pub compact: bool,
    /// The most register slots any window's schedule holds live.
    pub slot_peak: usize,
}

impl Plan {
    /// The flatten: parents, conv windows (local before the segment's
    /// first, absolute after), row slots, the segments and keeps, the kept
    /// rows' global indices and the tree slot schedule (upstream
    /// gdn_plan.zig:23  init).
    pub fn init(p: &Params, inputs: &[Input<'_>]) -> Result<Plan, PlanError> {
        Plan::init_slots(p, inputs, tree_slots::MAX_SLOTS)
    }

    /// The flatten with an explicit slot limit (upstream gdn_plan.zig:27
    /// initSlots).
    pub fn init_slots(
        p: &Params,
        inputs: &[Input<'_>],
        slot_limit: usize,
    ) -> Result<Plan, PlanError> {
        if inputs.is_empty()
            || p.slots == 0
            || p.slots > 128
            || inputs.len() > p.slots as usize
            || p.rows == 0
            || p.rows as usize > MAX_ROWS
            || p.taps < 2
            || p.taps > 8
        {
            return Err(PlanError::BadGdnPlan);
        }
        let mut rows = 0usize;
        let mut retained = 0usize;
        let mut destinations: u128 = 0;
        for input in inputs {
            if input.window.taps != p.taps
                || input.state_slot >= p.slots
                || input.next_slot >= p.slots
            {
                return Err(PlanError::BadGdnPlan);
            }
            let bit = 1u128 << input.next_slot;
            if destinations & bit != 0 {
                return Err(PlanError::OverlappingGdnCommit);
            }
            destinations |= bit;
            input
                .window
                .keep(input.path)
                .map_err(|_| PlanError::BadPath)?;
            rows = rows
                .checked_add(input.window.parents.len())
                .ok_or(PlanError::BadGdnPlan)?;
            retained = retained
                .checked_add(input.path.len())
                .ok_or(PlanError::BadGdnPlan)?;
        }
        if rows != p.rows as usize {
            return Err(PlanError::BadGdnPlan);
        }
        let mut parents = vec![0i32; rows];
        let mut windows = vec![0u32; rows * p.taps as usize];
        let mut slots = vec![0u32; rows];
        let mut segments = Vec::with_capacity(inputs.len());
        let mut keeps = Vec::with_capacity(inputs.len());
        let mut kept_rows = vec![0u32; retained];
        let mut slot_steps = vec![
            Step {
                row: 0,
                read_slot: -1,
                write_slot: 0
            };
            rows
        ];
        let mut flows = vec![0u32; rows];
        let mut flowing = true;
        let mut compact = true;
        let mut slot_peak = 0usize;
        let mut first = 0u32;
        let mut keep_first = 0u32;
        for input in inputs.iter() {
            let n = input.window.parents.len() as u32;
            let start = first as usize;
            let end = start + n as usize;
            parents[start..end].copy_from_slice(&input.window.parents);
            match tree_slots::build(
                &input.window.parents,
                &mut slot_steps[start..end],
                first,
                slot_limit,
            ) {
                Ok(peak) => slot_peak = slot_peak.max(peak),
                Err(tree_slots::SlotError::SlotOverflow) => compact = false,
                Err(tree_slots::SlotError::BadSlotPlan) => return Err(PlanError::BadSlotPlan),
                Err(tree_slots::SlotError::BadSlotParents) => {
                    return Err(PlanError::BadSlotParents);
                }
            }
            if compact && !tree_slots::flows(&slot_steps[start..end], &mut flows[start..end]) {
                flowing = false;
            }
            slots[start..end].fill(input.state_slot);
            for (at, &index) in input.window.conv.iter().enumerate() {
                windows[start * p.taps as usize + at] =
                    if (index as usize) < p.taps as usize - 1 {
                        index
                    } else {
                        index + first
                    };
            }
            for (at, &row) in input.path.iter().enumerate() {
                kept_rows[keep_first as usize + at] = first + row;
            }
            segments.push(Segment {
                first,
                rows: n,
                state_slot: input.state_slot,
                next_slot: input.next_slot,
            });
            keeps.push(Keep {
                first: keep_first,
                rows: input.path.len() as u32,
                state_slot: input.state_slot,
                next_slot: input.next_slot,
            });
            first += n;
            keep_first += input.path.len() as u32;
        }
        Ok(Plan {
            parents,
            windows,
            row_slots: slots,
            segments,
            keeps,
            kept_rows,
            slot_steps,
            flows,
            flowing: flowing && compact,
            compact,
            slot_peak,
        })
    }
}

/// The pool's plan check (upstream gdn_pool.zig:7  validatePlan).
pub fn validate_plan(
    shape: &Shape,
    slots: usize,
    capacity: usize,
    plan: &Plan,
) -> Result<(), PlanError> {
    let rows = plan.parents.len();
    let taps = shape.c.conv_kernel;
    if rows == 0
        || rows > capacity
        || slots == 0
        || slots > 128
        || plan.windows.len() != rows * taps
        || plan.row_slots.len() != rows
        || plan.segments.is_empty()
        || plan.segments.len() > slots
        || plan.keeps.len() != plan.segments.len()
    {
        return Err(PlanError::BadGdnPoolPlan);
    }
    if plan.compact && plan.slot_steps.len() != rows {
        return Err(PlanError::BadGdnPoolPlan);
    }
    let mut first = 0usize;
    let mut kept = 0usize;
    let mut destinations: u128 = 0;
    for (segment, keep) in plan.segments.iter().zip(plan.keeps.iter()) {
        if segment.first != first as u32
            || segment.rows == 0
            || segment.rows as usize > rows - first
            || segment.state_slot as usize >= slots
            || segment.next_slot as usize >= slots
            || keep.state_slot != segment.state_slot
            || keep.next_slot != segment.next_slot
            || keep.first != kept as u32
            || keep.rows as usize > segment.rows as usize
            || keep.rows as usize > plan.kept_rows.len() - kept
        {
            return Err(PlanError::BadGdnPoolPlan);
        }
        let bit = 1u128 << segment.next_slot;
        if destinations & bit != 0 {
            return Err(PlanError::BadGdnPoolPlan);
        }
        destinations |= bit;
        for local in 0..segment.rows as usize {
            let row = first + local;
            let parent = plan.parents[row];
            if (local == 0 && parent != -1)
                || (local > 0 && (parent < 0 || parent as usize >= local))
                || plan.row_slots[row] != segment.state_slot
            {
                return Err(PlanError::BadGdnPoolPlan);
            }
            for (tap, &source) in plan.windows[row * taps..row * taps + taps]
                .iter()
                .enumerate()
            {
                let behind = taps - 1 - tap;
                let mut ancestor: i32 = local as i32;
                let mut hops = 0usize;
                while hops < behind && ancestor >= 0 {
                    ancestor = plan.parents[first + ancestor as usize];
                    hops += 1;
                }
                let expected: usize = if ancestor >= 0 {
                    taps - 1 + first + ancestor as usize
                } else {
                    taps - 1 - (behind - hops + 1)
                };
                if source as usize != expected {
                    return Err(PlanError::BadGdnPoolPlan);
                }
            }
        }
        let mut parent: i32 = -1;
        for &global in &plan.kept_rows[kept..kept + keep.rows as usize] {
            if (global as usize) < first
                || global as usize >= first + segment.rows as usize
                || plan.parents[global as usize] != parent
            {
                return Err(PlanError::BadGdnPoolPlan);
            }
            parent = (global - first as u32) as i32;
        }
        if plan.compact {
            tree_slots::validate(
                &plan.parents[first..first + segment.rows as usize],
                &plan.slot_steps[first..first + segment.rows as usize],
                segment.first,
                tree_slots::MAX_SLOTS,
            )
            .map_err(|_| PlanError::BadGdnPoolPlan)?;
        }
        first += segment.rows as usize;
        kept += keep.rows as usize;
    }
    if first != rows || kept != plan.kept_rows.len() {
        return Err(PlanError::BadGdnPoolPlan);
    }
    Ok(())
}

/// Only one-row windows advanced by a verify need rollback words, indexed by
/// their original slot.
///
/// Upstream: `gdn_pool.zig:45  pub fn beforeSlots`.
#[must_use]
pub fn before_slots(plan: &Plan, advance: bool) -> usize {
    if !advance {
        return 0;
    }
    let mut slots = 0usize;
    for segment in &plan.segments {
        if segment.rows == 1 {
            slots = slots.max(segment.state_slot as usize + 1);
        }
    }
    slots
}

/// The pool's byte budgets (upstream gdn_pool.zig:36  Budget).
#[derive(Clone, Debug)]
pub struct Budget {
    pub shape: Shape,
    pub layers: usize,
    pub slots: usize,
    pub rows: usize,
    pub state: usize,
    pub history: usize,
    pub projections: usize,
    pub query: usize,
    pub key: usize,
    pub value: usize,
    pub decay: usize,
    pub mixing: usize,
    pub snapshots: usize,
    pub scratch: usize,
}

impl Budget {
    pub fn init(
        shape: Shape,
        layers: usize,
        slots: usize,
        rows: usize,
    ) -> Result<Budget, PlanError> {
        if layers == 0
            || layers > shape.c.layers
            || slots == 0
            || slots > 128
            || rows == 0
            || rows > MAX_ROWS
        {
            return Err(PlanError::BadGdnPool);
        }
        let layer_slots = layers.checked_mul(slots).ok_or(PlanError::BadGdnPool)?;
        let layer_rows = layers.checked_mul(rows).ok_or(PlanError::BadGdnPool)?;
        let count = |elements: usize, copies: usize, width: usize| {
            crate::gdn_contract::count_bytes(elements, copies, width)
                .map_err(|_| PlanError::BadGdnPool)
        };
        let query = count(shape.c.k_heads * shape.c.dk, layer_rows, 2)?;
        let value = count(shape.value, layer_rows, 2)?;
        let decay = count(shape.c.v_heads, layer_rows, 4)?;
        let mixing = count(shape.c.v_heads, layer_rows, 2)?;
        let snapshot = count(shape.state, rows.min(crate::gdn_contract::SNAPSHOT_ROWS), 4)?;
        let outputs = count(shape.value, rows * 2, 2)?;
        Ok(Budget {
            state: count(shape.state, layer_slots, 4)?,
            history: count(shape.conv, layer_slots, 2)?,
            projections: count(shape.qkv, layer_rows, 2)?,
            scratch: snapshot.checked_add(outputs).ok_or(PlanError::BadGdnPool)?,
            shape,
            layers,
            slots,
            rows,
            query,
            key: query,
            value,
            decay,
            mixing,
            snapshots: snapshot,
        })
    }

    /// The pool's allocation slab widths (upstream gdn_pool.zig:98
    /// allocationSizes): live state, two history slabs, per-layer
    /// projections/logs, the capped tree snapshot slab, and the output rows.
    /// Unused conv tails are not allocated; the device pool's rollback bank
    /// is separate.
    pub fn allocation_sizes(&self) -> [usize; 11] {
        [
            self.state,
            self.history,
            self.history,
            self.projections,
            self.query,
            self.key,
            self.value,
            self.decay,
            self.mixing,
            self.snapshots,
            self.rows * self.shape.value * 2,
        ]
    }

    pub fn state_offset(&self, layer: usize, slot: usize) -> Result<usize, PlanError> {
        if layer >= self.layers || slot >= self.slots {
            return Err(PlanError::BadGdnPoolIndex);
        }
        crate::gdn_contract::count_bytes(self.shape.state, layer * self.slots + slot, 4)
            .map_err(|_| PlanError::BadGdnPool)
    }

    pub fn history_offset(&self, layer: usize, slot: usize) -> Result<usize, PlanError> {
        if layer >= self.layers || slot >= self.slots {
            return Err(PlanError::BadGdnPoolIndex);
        }
        crate::gdn_contract::count_bytes(self.shape.conv, layer * self.slots + slot, 2)
            .map_err(|_| PlanError::BadGdnPool)
    }

    pub fn log_bytes(&self) -> usize {
        self.query + self.key + self.value + self.decay + self.mixing
    }

    pub fn total_bytes(&self) -> usize {
        2 * self.state + 2 * self.history + self.projections + self.log_bytes() + self.scratch
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::gdn_contract::WeightKinds;

    fn config() -> Config {
        Config::default_with(5120, 17408, 64, 248320, 24, 4, 256, 16, 48, 128, 128, 4)
    }

    fn native(p: &Params) -> Params {
        let mut p = *p;
        p.weight_flags = WeightKinds {
            conv: crate::gdn_contract::Storage::Bf16,
            a_log: crate::gdn_contract::Storage::F32,
            dt: crate::gdn_contract::Storage::Bf16,
            norm: crate::gdn_contract::Storage::F32,
        }
        .flags();
        p
    }

    fn params(rows: usize, slots: usize) -> Params {
        let shape = Shape::init(config()).unwrap();
        native(
            &shape
                .params(
                    rows,
                    slots,
                    WeightKinds {
                        conv: crate::gdn_contract::Storage::Bf16,
                        a_log: crate::gdn_contract::Storage::F32,
                        dt: crate::gdn_contract::Storage::Bf16,
                        norm: crate::gdn_contract::Storage::F32,
                    },
                )
                .unwrap(),
        )
    }

    /// Unequal windows flatten conv rows without shifting history or local
    /// parents (upstream's plan test).
    #[test]
    fn the_plan_flattens_unequal_windows() {
        let w0 = Window::init(20, &[-1, 0, 0, 1, 2], 4, 128).unwrap();
        let w1 = Window::init(40, &[-1, 0, 1], 4, 128).unwrap();
        let shape = Shape::init(config()).unwrap();
        let plan = Plan::init(
            &params(8, 4),
            &[
                Input {
                    window: &w0,
                    state_slot: 2,
                    next_slot: 0,
                    path: &[0, 2, 4],
                },
                Input {
                    window: &w1,
                    state_slot: 3,
                    next_slot: 1,
                    path: &[0, 1],
                },
            ],
        )
        .unwrap();
        assert_eq!(&[-1i32, 0, 0, 1, 2, -1, 0, 1], &plan.parents[..]);
        assert_eq!(&[0u32, 1, 2, 8], &plan.windows[20..24]);
        assert_eq!(&[2u32, 8, 9, 10], &plan.windows[28..32]);
        assert_eq!(&[0u32, 2, 4, 5, 6], &plan.kept_rows[..]);
        assert_eq!(5, plan.segments[1].first);
        assert_eq!(&[2u32, 2, 2, 2, 2, 3, 3, 3], &plan.row_slots[..]);
        let _ = shape;
    }

    /// Empty keep retains the base and duplicate destination slots refuse
    /// (upstream's plan test).
    #[test]
    fn the_empty_keep_and_duplicate_slots_pin() {
        let w = Window::init(20, &[-1, 0], 4, 128).unwrap();
        let plan = Plan::init(
            &params(2, 2),
            &[Input {
                window: &w,
                state_slot: 1,
                next_slot: 0,
                path: &[],
            }],
        )
        .unwrap();
        assert_eq!(0, plan.kept_rows.len());
        assert_eq!(0, plan.keeps[0].rows);
        let inputs = [
            Input {
                window: &w,
                state_slot: 0,
                next_slot: 1,
                path: &[0],
            },
            Input {
                window: &w,
                state_slot: 1,
                next_slot: 1,
                path: &[0],
            },
        ];
        assert!(matches!(
            Plan::init(&params(4, 2), &inputs),
            Err(PlanError::OverlappingGdnCommit)
        ));
    }

    /// A bad accepted path or input extent cannot become replay indices
    /// (upstream's plan test).
    #[test]
    fn the_bad_paths_refuse() {
        let w = Window::init(20, &[-1, 0, 0], 4, 128).unwrap();
        let bad = [Input {
            window: &w,
            state_slot: 0,
            next_slot: 1,
            path: &[0, 1, 2],
        }];
        assert!(matches!(
            Plan::init(&params(3, 2), &bad),
            Err(PlanError::BadPath)
        ));
        let good = [Input {
            window: &w,
            state_slot: 0,
            next_slot: 1,
            path: &[0, 2],
        }];
        assert!(matches!(
            Plan::init(&params(2, 2), &good),
            Err(PlanError::BadGdnPlan)
        ));
    }

    /// Snapshot scratch scales with the aggregate round instead of layers
    /// or slots (upstream's budget test).
    #[test]
    fn the_budget_pins() {
        let shape = Shape::init(config()).unwrap();
        let one = Budget::init(shape.clone(), 48, 1, 32).unwrap();
        let four = Budget::init(shape.clone(), 48, 4, 32).unwrap();
        assert_eq!(96 * 1024 * 1024, one.snapshots);
        assert_eq!(one.snapshots, four.snapshots);
        assert_eq!(one.log_bytes(), four.log_bytes());
        assert_eq!(30 * 1024 * 1024, one.projections);
        assert_eq!(144 * 1024 * 1024, one.state);
        assert!(one.log_bytes() < 31 * 1024 * 1024);
        assert_eq!(786432 * 4, four.state_offset(0, 1).unwrap());
        assert_eq!(48 * 786432 * 4 * 4, four.state);
        assert!(matches!(
            four.state_offset(48, 0),
            Err(PlanError::BadGdnPoolIndex)
        ));
        assert!(matches!(
            Budget::init(shape.clone(), 48, 4, MAX_ROWS + 1),
            Err(PlanError::BadGdnPool)
        ));
        // a prompt chain's rows past a tree's keep no snapshots: the slab stays at the tree's
        let tree = Budget::init(shape.clone(), 48, 1, 128).unwrap();
        let chain = Budget::init(shape, 48, 1, 512).unwrap();
        assert_eq!(tree.snapshots, chain.snapshots);
        assert_eq!(4 * tree.projections, chain.projections);
    }

    /// Mirrors `gdn_test.zig:199` test "GDN prompt budget releases only the
    /// unused conv tails at 2048 rows": three BF16 taps per conv channel and
    /// row are no longer part of scratch or totalBytes; live state and logs
    /// stay unchanged and allocationSizes has its 11 slabs.
    #[test]
    fn gdn_prompt_budget_releases_only_the_unused_conv_tails_at_2048_rows() {
        let shape = Shape::init(config()).unwrap();
        let b = Budget::init(shape.clone(), 48, 1, 2048).unwrap();
        let released = (shape.c.conv_kernel - 1) * shape.qkv * 2 * b.rows;
        assert_eq!(125_829_120, released);
        assert_eq!(578_813_952 - released, b.scratch);
        assert_eq!(4_941_545_472 - released, b.total_bytes());
        assert_eq!(11, b.allocation_sizes().len());
    }

    /// A plan from a larger slot pool cannot index the committed state bank
    /// (upstream's validatePlan test).
    #[test]
    fn the_pool_plan_validation_pins() {
        let w = Window::init(0, &[-1, 0], 4, 128).unwrap();
        let shape = Shape::init(config()).unwrap();
        let plan = Plan::init(
            &params(2, 8),
            &[Input {
                window: &w,
                state_slot: 4,
                next_slot: 5,
                path: &[0, 1],
            }],
        )
        .unwrap();
        assert!(validate_plan(&shape, 8, 32, &plan).is_ok());
        assert!(matches!(
            validate_plan(&shape, 4, 32, &plan),
            Err(PlanError::BadGdnPoolPlan)
        ));
    }

    /// Cross-stream conv rows and a broken retained path refuse before
    /// encoding (upstream's validatePlan test).
    #[test]
    fn the_cross_stream_rows_refuse() {
        let w = Window::init(0, &[-1, 0, 0], 4, 128).unwrap();
        let shape = Shape::init(config()).unwrap();
        let mut plan = Plan::init(
            &params(6, 2),
            &[
                Input {
                    window: &w,
                    state_slot: 0,
                    next_slot: 0,
                    path: &[0, 2],
                },
                Input {
                    window: &w,
                    state_slot: 1,
                    next_slot: 1,
                    path: &[0, 1],
                },
            ],
        )
        .unwrap();
        assert!(validate_plan(&shape, 2, 32, &plan).is_ok());
        plan.windows[12] = 3;
        assert!(matches!(
            validate_plan(&shape, 2, 32, &plan),
            Err(PlanError::BadGdnPoolPlan)
        ));
        plan.windows[12] = 0;
        plan.kept_rows[0] = 1;
        assert!(matches!(
            validate_plan(&shape, 2, 32, &plan),
            Err(PlanError::BadGdnPoolPlan)
        ));
    }

    /// Mirrors `gdn_pool.zig:45`: a verify's rollback words cover one-row
    /// windows only, indexed by their original slot, and none when not
    /// advancing.
    #[test]
    fn before_slots_advance_one_row_windows_only() {
        let single = Window::init(0, &[-1], 4, 128).unwrap();
        let pair = Window::init(0, &[-1, 0], 4, 128).unwrap();
        let plan = Plan::init(
            &params(4, 8),
            &[
                Input {
                    window: &single,
                    state_slot: 5,
                    next_slot: 1,
                    path: &[0],
                },
                Input {
                    window: &pair,
                    state_slot: 3,
                    next_slot: 2,
                    path: &[0, 1],
                },
                Input {
                    window: &single,
                    state_slot: 2,
                    next_slot: 3,
                    path: &[],
                },
            ],
        )
        .unwrap();
        assert_eq!(6, before_slots(&plan, true));
        assert_eq!(0, before_slots(&plan, false));
        let only_wide = Plan::init(
            &params(2, 4),
            &[Input {
                window: &pair,
                state_slot: 3,
                next_slot: 0,
                path: &[0, 1],
            }],
        )
        .unwrap();
        assert_eq!(0, before_slots(&only_wide, true));
    }

    /// Mirrors upstream `gdn_plan.zig:25`/`gdn_pool.zig:10`: up to 128 slots
    /// are admitted, and destination masks cover high slots without wrapping.
    #[test]
    fn one_hundred_twenty_eight_slots_admit_and_validate() {
        let w = Window::init(0, &[-1, 0], 4, 128).unwrap();
        let shape = Shape::init(config()).unwrap();
        let native_kinds = WeightKinds {
            conv: crate::gdn_contract::Storage::Bf16,
            a_log: crate::gdn_contract::Storage::F32,
            dt: crate::gdn_contract::Storage::Bf16,
            norm: crate::gdn_contract::Storage::F32,
        };
        assert!(shape.params(2, 129, native_kinds).is_err());
        let p = params(2, 128);
        let plan = Plan::init(
            &p,
            &[Input {
                window: &w,
                state_slot: 126,
                next_slot: 127,
                path: &[0, 1],
            }],
        )
        .unwrap();
        assert!(validate_plan(&shape, 128, 32, &plan).is_ok());
        assert!(matches!(
            validate_plan(&shape, 127, 32, &plan),
            Err(PlanError::BadGdnPoolPlan)
        ));
        // duplicate destination at slot 70 still refuses (bit 70 is outside u64)
        let p70 = params(4, 128);
        let inputs = [
            Input {
                window: &w,
                state_slot: 70,
                next_slot: 70,
                path: &[0],
            },
            Input {
                window: &w,
                state_slot: 71,
                next_slot: 70,
                path: &[0],
            },
        ];
        assert!(matches!(
            Plan::init(&p70, &inputs),
            Err(PlanError::OverlappingGdnCommit)
        ));
        let ok70 = [Input {
            window: &w,
            state_slot: 70,
            next_slot: 70,
            path: &[0, 1],
        }];
        let plan70 = Plan::init(&p70, &ok70);
        assert!(plan70.is_err()); // rows mismatch: one window of two rows vs p.rows=4
        let p2 = params(2, 128);
        let plan70 = Plan::init(&p2, &ok70).unwrap();
        assert!(validate_plan(&shape, 128, 32, &plan70).is_ok());
    }
}
