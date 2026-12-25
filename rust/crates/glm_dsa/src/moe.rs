//! A window's expert jobs from its picks: each picked expert's halves run only
//! the rows routed to it.
//!
//! Port of `zig/src/families/glm_dsa/moe.zig` (101 lines). The weight views are
//! owned shape records (half widths, bases and channel scales) mirroring the
//! fields `Plan.build` reads; no device offsets are dereferenced.

use tensorfold_core::exlr8_job::Job;

use crate::config::Config;

/// The slots per row: topk routed picks and the shared expert.
pub const SLOTS: usize = 9;
/// The most rows a window's plan takes.
pub const MAX_ROWS: usize = 16;
/// The most experts a window's plan indexes.
pub const MAX_EXPERTS: usize = MAX_ROWS * 8 + 1;

/// One packed expert half: its trellis K, tile offset, output block and channel scale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Half {
    pub k: u32,
    pub chan: u32,
    pub block: u32,
}

/// An expert's halves on this Mac.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expert {
    pub gate: Vec<Half>,
    pub up: Vec<Half>,
    pub down: Vec<Half>,
    pub down_suh: u32,
    pub gate_base: Vec<u32>,
    pub up_base: Vec<u32>,
    pub down_base: u32,
}

/// The router and experts a window's plan reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Moe {
    pub experts: Vec<Expert>,
}

/// The jobs (gate/up first, then down), member lists and per-pick tables one
/// window's experts need.
///
/// Upstream: `moe.zig:11  pub const Plan`.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub jobs: Vec<Job>,
    pub members: Vec<u32>,
    pub gu_jobs: usize,
    pub down_jobs: usize,
    /// Per pick slot (row r, slot k; slot 8 the shared expert): routing weight,
    /// sv_block offset, down suh offset.
    pub wts: [f32; MAX_ROWS * SLOTS],
    pub sv: [u32; MAX_ROWS * SLOTS],
    pub suh: [u32; MAX_ROWS * SLOTS],
}

impl Plan {
    /// Jobs for `rows` rows' picks (`topk` a row, as the route wrote them),
    /// experts ascending, the shared one last.
    ///
    /// Upstream: `moe.zig:27  Plan.build`.
    ///
    /// # Errors
    /// `BadPick` when a routed pick is past the expert count.
    pub fn build(
        c: &Config,
        m: &Moe,
        rows: usize,
        pick: &[i32],
        wts: &[f32],
    ) -> Result<Plan, PlanError> {
        let k = c.topk as usize;
        let mut p = Plan {
            jobs: Vec::new(),
            members: Vec::new(),
            gu_jobs: 0,
            down_jobs: 0,
            wts: [0.0; MAX_ROWS * SLOTS],
            sv: [0; MAX_ROWS * SLOTS],
            suh: [0; MAX_ROWS * SLOTS],
        };
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); c.experts as usize + 1];
        for r in 0..rows {
            for j in 0..k {
                let e_i = pick[r * k + j];
                let e = usize::try_from(e_i).map_err(|_| PlanError::BadPick)?;
                if e >= c.experts as usize {
                    return Err(PlanError::BadPick);
                }
                users[e].push((r * SLOTS + j) as u32);
                p.wts[r * SLOTS + j] = wts[r * k + j];
            }
        }
        for r in 0..rows {
            users[c.experts as usize].push((r * SLOTS + SLOTS - 1) as u32);
            p.wts[r * SLOTS + SLOTS - 1] = 1.0;
        }
        let mut down: Vec<Job> = Vec::new();
        let loc = c.local_halves() as usize;
        for (e, u) in users.iter().enumerate() {
            if u.is_empty() {
                continue;
            }
            let Some(x) = m.experts.get(e) else {
                return Err(PlanError::BadPick);
            };
            let down0 = x.down.first().copied().unwrap_or_default();
            for &slot in u {
                p.sv[slot as usize] = down0.block;
                p.suh[slot as usize] = x.down_suh;
            }
            let gu_at = p.members.len() as u32;
            for &slot in u {
                p.members.push(((slot / SLOTS as u32) << 16) | slot);
            }
            let dn_at = p.members.len() as u32;
            for &slot in u {
                p.members.push((slot << 16) | slot);
            }
            let n = u.len() as u32;
            for hl in 0..loc {
                let col = (hl * 128) as u32;
                let gate = x.gate.get(hl).copied().unwrap_or_default();
                let up = x.up.get(hl).copied().unwrap_or_default();
                let gate_base = x.gate_base.get(hl).copied().unwrap_or(0);
                let up_base = x.up_base.get(hl).copied().unwrap_or(0);
                p.jobs.push(Job {
                    k: gate.k,
                    blocks: 48,
                    base: gate_base,
                    in_scale: gate.block,
                    out_scale: gate.chan,
                    y_col: col,
                    members: gu_at,
                    count: n,
                    ..Job::default()
                });
                p.jobs.push(Job {
                    k: up.k,
                    blocks: 48,
                    base: up_base,
                    in_scale: up.block,
                    out_scale: up.chan,
                    y_col: (loc * 128) as u32 + col,
                    members: gu_at,
                    count: n,
                    ..Job::default()
                });
            }
            for ob in 0..48u32 {
                down.push(Job {
                    k: down0.k,
                    blocks: loc as u32,
                    base: x.down_base + ob * loc as u32,
                    y_col: ob * 128,
                    raw: 1,
                    members: dn_at,
                    count: n,
                    ..Job::default()
                });
            }
        }
        p.gu_jobs = p.jobs.len();
        p.down_jobs = down.len();
        p.jobs.extend(down);
        Ok(p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    BadPick,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadPick")
    }
}

impl std::error::Error for PlanError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `moe.zig:71  test "a window's picks become member lists: every pick in its expert's list once, the shared expert every row"`.
    #[test]
    fn a_windows_picks_become_member_lists_every_pick_in_its_experts_list_once_the_shared_expert_every_row()
    {
        let mut c = Config {
            experts: 4,
            topk: 2,
            ..Config::default()
        };
        crate::config::split(&mut c, 0, 2).unwrap();
        let mut experts = Vec::new();
        for i in 0..5u32 {
            let gate = Half { k: 3, ..Half::default() };
            let down = Half { k: 4, block: i, ..Half::default() };
            experts.push(Expert {
                gate: vec![gate; 16],
                up: vec![gate; 16],
                down: vec![down; 16],
                down_suh: 1000 + i,
                gate_base: vec![0; 2],
                up_base: vec![0; 2],
                down_base: 10 * i,
            });
        }
        let m = Moe { experts };
        let p = Plan::build(&c, &m, 2, &[1, 3, 3, 0], &[0.5, 0.25, 0.75, 0.125]).unwrap();
        // experts 0, 1, 3 and the shared one: 16 gate/up jobs and 48 down jobs each
        assert_eq!(p.gu_jobs, 4 * 16);
        assert_eq!(p.down_jobs, 4 * 48);
        assert_eq!(p.suh[1], 1003);
        assert_eq!(p.wts[SLOTS], 0.75);
        assert_eq!(p.wts[SLOTS + SLOTS - 1], 1.0);
        let shared_job = p.jobs[3 * 16];
        assert_eq!(shared_job.count, 2);
        assert_eq!(p.members[shared_job.members as usize + 1], (1 << 16) | (SLOTS + 8) as u32);
    }

    /// Port-added: a routed pick past the expert count is refused.
    #[test]
    fn port_added_a_pick_past_the_experts_is_refused() {
        let c = Config {
            experts: 2,
            topk: 1,
            ..Config::default()
        };
        let m = Moe {
            experts: vec![Expert {
                gate: vec![Half::default(); 1],
                up: vec![Half::default(); 1],
                down: vec![Half::default(); 1],
                down_suh: 0,
                gate_base: vec![0],
                up_base: vec![0],
                down_base: 0,
            }; 3],
        };
        assert_eq!(
            Plan::build(&c, &m, 1, &[2], &[1.0]).err(),
            Some(PlanError::BadPick)
        );
    }
}
