//! Depth-first trees recycle a parent's register slot at its last child and
//! preserve original output rows.
//!
//! Port of `zig/src/core/tree_slots.zig` (206 lines).

/// The register slots a schedule may use.
pub const MAX_SLOTS: usize = 16;

/// One row's read and write slot (upstream tree_slots.zig:5 Step; the
/// extern order kept).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Step {
    pub row: u32,
    pub read_slot: i32,
    pub write_slot: i32,
}

/// The port's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotError {
    BadSlotPlan,
    BadSlotParents,
    SlotOverflow,
}

impl std::fmt::Display for SlotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SlotError::BadSlotPlan => "BadSlotPlan",
            SlotError::BadSlotParents => "BadSlotParents",
            SlotError::SlotOverflow => "SlotOverflow",
        })
    }
}

impl std::error::Error for SlotError {}

/// Plan a depth-first schedule of `parents` into `steps` (row `first` on),
/// returning the peak slots used (upstream tree_slots.zig:7 build).
pub fn build(
    parents: &[i32],
    steps: &mut [Step],
    first: u32,
    limit: usize,
) -> Result<usize, SlotError> {
    if parents.is_empty()
        || parents.len() != steps.len()
        || limit == 0
        || limit > MAX_SLOTS
        || parents.len() as u64 > u32::MAX as u64 - first as u64
    {
        return Err(SlotError::BadSlotPlan);
    }
    let mut sizes = vec![1usize; parents.len()];
    for (row, parent) in parents.iter().enumerate() {
        if *parent < -1 || *parent >= row as i32 {
            return Err(SlotError::BadSlotParents);
        }
    }
    let mut remaining = parents.len();
    while remaining > 0 {
        remaining -= 1;
        let parent = parents[remaining];
        if parent >= 0 {
            sizes[parent as usize] += sizes[remaining];
        }
    }
    let mut planner = Builder {
        parents,
        sizes: &sizes,
        steps,
        first,
        limit,
        used: [false; MAX_SLOTS],
        live: 0,
        peak: 0,
        at: 0,
    };
    for (row, parent) in parents.iter().enumerate() {
        if *parent == -1 {
            planner.visit(row, -1, false)?;
        }
    }
    assert!(
        planner.at == planner.steps.len() && planner.live == 0,
        "the plan covers every row and frees every slot"
    );
    Ok(planner.peak)
}

/// A schedule as flow words: row, then slots to restore and save into plus
/// one, 0 for none; false for a forest (upstream tree_slots.zig:25 flows).
pub fn flows(steps: &[Step], words: &mut [u32]) -> bool {
    for (at, (step, word)) in steps.iter().zip(words.iter_mut()).enumerate() {
        if (at > 0 && step.read_slot < 0) || step.row > 0xffff {
            return false;
        }
        let continues = at == 0 || step.read_slot == steps[at - 1].write_slot;
        let restore: u32 = if continues { 0 } else { (step.read_slot + 1) as u32 };
        let mut save: u32 = 0;
        for (j, later) in steps[at + 1..].iter().enumerate() {
            let j = at + 1 + j;
            if j > at + 1 && later.read_slot == step.write_slot {
                save = (step.write_slot + 1) as u32;
                break;
            }
            if later.write_slot == step.write_slot {
                break;
            }
        }
        *word = step.row | (restore << 16) | (save << 24);
    }
    true
}

/// The depth-first planner.
struct Builder<'a> {
    parents: &'a [i32],
    sizes: &'a [usize],
    steps: &'a mut [Step],
    first: u32,
    limit: usize,
    used: [bool; MAX_SLOTS],
    live: usize,
    peak: usize,
    at: usize,
}

impl Builder<'_> {
    fn take(&mut self) -> Result<i32, SlotError> {
        for slot in 0..self.limit {
            if !self.used[slot] {
                self.used[slot] = true;
                self.live += 1;
                self.peak = self.peak.max(self.live);
                return Ok(slot as i32);
            }
        }
        Err(SlotError::SlotOverflow)
    }

    /// Visit a row: write its step, then every child (the largest child last,
    /// reusing the slot).
    fn visit(&mut self, row: usize, read: i32, reuse: bool) -> Result<(), SlotError> {
        let write = if reuse { read } else { self.take()? };
        self.steps[self.at] = Step {
            row: self.first + row as u32,
            read_slot: read,
            write_slot: write,
        };
        self.at += 1;
        let mut last: Option<usize> = None;
        for (child, parent) in self.parents.iter().enumerate() {
            if *parent == row as i32 {
                if last.is_none() || self.sizes[child] >= self.sizes[last.expect("set")] {
                    last = Some(child);
                }
            }
        }
        if let Some(heavy) = last {
            for (child, parent) in self.parents.iter().enumerate() {
                if *parent == row as i32 && child != heavy {
                    self.visit(child, write, false)?;
                }
            }
            self.visit(heavy, write, true)?;
        } else {
            self.used[write as usize] = false;
            self.live -= 1;
        }
        Ok(())
    }
}

/// Check a schedule against its tree: each row once, its parent the owner
/// of the slot it reads (the root's -1 reads none) (upstream
/// tree_slots.zig:82 validate).
pub fn validate(
    parents: &[i32],
    steps: &[Step],
    first: u32,
    limit: usize,
) -> Result<(), SlotError> {
    if parents.is_empty() || parents.len() != steps.len() || limit == 0 || limit > MAX_SLOTS {
        return Err(SlotError::BadSlotPlan);
    }
    let mut owners: [i32; MAX_SLOTS] = [-2; MAX_SLOTS];
    for (at, step) in steps.iter().enumerate() {
        if step.row < first
            || (step.row - first) as usize >= parents.len()
            || step.read_slot < -1
            || step.read_slot >= limit as i32
            || step.write_slot < 0
            || step.write_slot >= limit as i32
        {
            return Err(SlotError::BadSlotPlan);
        }
        let row = (step.row - first) as usize;
        let parent = parents[row];
        if parent < -1 || parent >= row as i32 {
            return Err(SlotError::BadSlotParents);
        }
        if step.read_slot < 0 {
            if parent != -1 {
                return Err(SlotError::BadSlotPlan);
            }
        } else if owners[step.read_slot as usize] != parent {
            return Err(SlotError::BadSlotPlan);
        }
        if steps[..at].iter().any(|prior| prior.row == step.row) {
            return Err(SlotError::BadSlotPlan);
        }
        owners[step.write_slot as usize] = row as i32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_schedules_retain_each_parents_state_while_moving_the_largest_child_last() {
        // upstream tree_slots.zig:98's test
        let parents = [-1i32, 0, 0, 1, 1, 3, 2, 6, 6];
        let mut steps = [Step::default(); 9];
        assert_eq!(build(&parents, &mut steps, 23, 16), Ok(3));
        validate(&parents, &steps, 23, 16).unwrap();
        let rows: Vec<u32> = steps.iter().map(|s| s.row).collect();
        assert_eq!(rows, [23, 24, 27, 26, 28, 25, 29, 30, 31]);
        steps[2].read_slot = 15;
        assert_eq!(
            validate(&parents, &steps, 23, 16),
            Err(SlotError::BadSlotPlan)
        );
    }

    #[test]
    fn flow_words_compute_every_row_from_the_same_parent_as_the_slot_schedule() {
        // upstream tree_slots.zig:114's test
        let mut random: u64 = 4099;
        for width in [2usize, 5, 16, 33, 64] {
            let mut parents = [0i32; 64];
            let mut steps = [Step::default(); 64];
            let mut words = [0u32; 64];
            let mut expected = [0u64; 64];
            for _ in 0..32 {
                for (row, parent) in parents[..width].iter_mut().enumerate() {
                    random = random
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *parent = if row == 0 { -1 } else { (random % row as u64) as i32 };
                    let value = if *parent < 0 {
                        23u64
                    } else {
                        expected[*parent as usize]
                    };
                    expected[row] = value.wrapping_mul(65537).wrapping_add(row as u64 + 1);
                }
                build(&parents[..width], &mut steps[..width], 7, 16).unwrap();
                assert!(flows(&steps[..width], &mut words[..width]));
                let mut kept = [0u64; MAX_SLOTS];
                let mut state: u64 = 23;
                for word in words[..width].iter() {
                    let restore = (word >> 16) & 0xff;
                    if restore != 0 {
                        state = kept[restore as usize - 1];
                    }
                    let row = (word & 0xffff) - 7;
                    state = state.wrapping_mul(65537).wrapping_add(row as u64 + 1);
                    assert_eq!(expected[row as usize], state);
                    if word >> 24 != 0 {
                        kept[(word >> 24) as usize - 1] = state;
                    }
                }
            }
        }
        let forest = [-1i32, 0, -1];
        let mut steps = [Step::default(); 3];
        let mut words = [0u32; 3];
        build(&forest, &mut steps, 0, 16).unwrap();
        assert!(!flows(&steps, &mut words));
    }

    #[test]
    fn long_chains_need_one_slot_and_stars_need_two_independent_of_depth_or_width() {
        // upstream tree_slots.zig:149's test
        let mut parents = [0i32; 512];
        let mut steps = [Step::default(); 512];
        for (row, parent) in parents.iter_mut().enumerate() {
            *parent = if row == 0 { -1 } else { row as i32 - 1 };
        }
        assert_eq!(build(&parents, &mut steps, 0, 1), Ok(1));
        validate(&parents, &steps, 0, 1).unwrap();
        parents[1..].fill(0);
        assert_eq!(build(&parents, &mut steps, 0, 1), Err(SlotError::SlotOverflow));
        assert_eq!(build(&parents, &mut steps, 0, 2), Ok(2));
        validate(&parents, &steps, 0, 2).unwrap();
    }

    #[test]
    fn balanced_trees_reuse_ancestor_slots_and_an_explicit_slot_budget_refuses_overflow() {
        // upstream tree_slots.zig:161's test
        let mut parents = [0i32; 127];
        let mut steps = [Step::default(); 127];
        for (row, parent) in parents.iter_mut().enumerate() {
            *parent = if row == 0 { -1 } else { ((row - 1) / 2) as i32 };
        }
        assert_eq!(build(&parents, &mut steps, 0, 16), Ok(7));
        validate(&parents, &steps, 0, 16).unwrap();
        assert_eq!(build(&parents, &mut steps, 0, 6), Err(SlotError::SlotOverflow));
    }

    #[test]
    fn forests_reset_to_committed_state_and_bad_parents_never_make_a_schedule() {
        // upstream tree_slots.zig:170's test
        let parents = [-1i32, 0, -1, 2, 2, -1];
        let mut steps = [Step::default(); 6];
        build(&parents, &mut steps, 73, 16).unwrap();
        validate(&parents, &steps, 73, 16).unwrap();
        for bad in [&[-1i32, 1][..], &[-2, 0], &[-1, 2]] {
            assert_eq!(
                build(bad, &mut steps[..bad.len()], 0, 16),
                Err(SlotError::BadSlotParents)
            );
        }
    }

    #[test]
    fn irregular_trees_compute_every_row_from_the_same_parent_as_an_independent_topological_replay() {
        // upstream tree_slots.zig:180's test
        let mut random: u64 = 1729;
        for width in [17usize, 32, 64, 128] {
            let mut parents = [0i32; 128];
            let mut steps = [Step::default(); 128];
            let mut expected = [0u64; 128];
            let mut actual = [0u64; 128];
            for _ in 0..32 {
                for (row, parent) in parents[..width].iter_mut().enumerate() {
                    random = random
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *parent = if row == 0 { -1 } else { (random % row as u64) as i32 };
                    let value = if *parent < 0 {
                        23u64
                    } else {
                        expected[*parent as usize]
                    };
                    expected[row] = value.wrapping_mul(65537).wrapping_add(row as u64 + 1);
                }
                build(&parents[..width], &mut steps[..width], 11, 16).unwrap();
                validate(&parents[..width], &steps[..width], 11, 16).unwrap();
                let mut registers = [0u64; MAX_SLOTS];
                for step in steps[..width].iter() {
                    let row = (step.row - 11) as usize;
                    let value = if step.read_slot < 0 {
                        23u64
                    } else {
                        registers[step.read_slot as usize]
                    };
                    actual[row] = value.wrapping_mul(65537).wrapping_add(row as u64 + 1);
                    registers[step.write_slot as usize] = actual[row];
                }
                assert_eq!(expected[..width], actual[..width]);
            }
        }
    }
}
