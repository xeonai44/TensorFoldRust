//! Grouped prompt descriptors, tested without Metal or a GPU.
//!
//! Port of `zig/src/families/uocr/prompt_plan.zig` (148 lines).

/// The switch's name in the environment.
pub const ENV_NAME: &str = "TF_UOCR_GROUPED_PROMPT";

/// Refusal for a malformed switch. Upstream: `prompt_plan.zig:5  error.InvalidEnvironment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}
impl std::error::Error for Error {}

/// Reads `TF_UOCR_GROUPED_PROMPT`: unset, empty and "0" are off; "1" is on;
/// anything else is refused.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a value other than the four above.
pub fn parse_enabled(value: Option<&str>) -> Result<bool, Error> {
    match value {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err(Error::InvalidEnvironment),
    }
}

/// Upstream: `prompt_plan.zig:5  pub fn enabled`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn enabled() -> Result<bool, Error> {
    match std::env::var(ENV_NAME) {
        Ok(v) => parse_enabled(Some(&v)),
        Err(std::env::VarError::NotPresent) => parse_enabled(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(Error::InvalidEnvironment),
    }
}

/// Upstream: `prompt_plan.zig:9` .. `prompt_plan.zig:11`.
pub const EXPERTS: usize = 64;
pub const HIDDEN: usize = 1280;
pub const EXPERT_FFN: usize = 896;

/// The original GEMM's parameters, plus its expert and its place in the concatenated grid.
/// Upstream: `prompt_plan.zig:14  pub const Group`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Group {
    pub p: [i32; 16],
    pub group_y: u32,
    pub row0: u32,
    pub expert: u32,
    pub projection: u32,
}

/// Upstream: `prompt_plan.zig:22  pub const Plan`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub groups: usize,
    pub threadgroups_y: usize,
}

/// Three projection-major descriptor sets; zero-row experts have no descriptor or launch padding.
/// Upstream: `prompt_plan.zig:28  pub fn make`.
#[must_use]
pub fn make(start: &[usize], out: &mut [Group]) -> Plan {
    assert_eq!(start.len(), EXPERTS + 1, "expert start table length");
    assert_eq!(out.len(), 3 * EXPERTS, "descriptor table length");
    let mut result = Plan {
        groups: 0,
        threadgroups_y: 0,
    };
    for projection in 0..3 {
        let mut used = 0usize;
        let mut group_y = 0usize;
        for e in 0..EXPERTS {
            let m = start[e + 1] - start[e];
            if m == 0 {
                continue;
            }
            let n: usize = if projection == 2 { HIDDEN } else { EXPERT_FFN };
            let k: usize = if projection == 2 { EXPERT_FFN } else { HIDDEN };
            let tm = m.div_ceil(64);
            let mut p = [0i32; 16];
            let vals = [
                m,
                n,
                k,
                k,
                k,
                n,
                n.div_ceil(128),
                tm,
                2,
                k / 256,
            ];
            for (v, slot) in vals.into_iter().zip(p.iter_mut()) {
                *slot = v as i32;
            }
            out[projection * EXPERTS + used] = Group {
                p,
                group_y: group_y as u32,
                row0: start[e] as u32,
                expert: e as u32,
                projection: projection as u32,
            };
            used += 1;
            group_y += tm.div_ceil(4);
        }
        if projection == 0 {
            result = Plan {
                groups: used,
                threadgroups_y: group_y,
            };
        } else {
            assert!(result.groups == used && result.threadgroups_y == group_y);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `prompt_plan.zig:62`.
    #[test]
    fn grouped_prompt_plans_preserve_each_experts_tiles_and_projection_geometry() {
        let mut start = [0usize; 65];
        let mut groups = vec![Group::default(); 3 * 64];

        let plan = make(&start, &mut groups);
        assert_eq!(0, plan.groups);
        assert_eq!(0, plan.threadgroups_y);

        for v in &mut start[1..] {
            *v = 1;
        }
        let plan = make(&start, &mut groups);
        assert_eq!(1, plan.groups);
        assert_eq!(1, plan.threadgroups_y);
        assert_eq!(1, groups[0].p[0]);
        assert_eq!(896, groups[0].p[1]);
        assert_eq!(1280, groups[0].p[2]);
        assert_eq!(1, groups[0].p[7]);
        assert_eq!(0, groups[0].group_y);
        assert_eq!(1, groups[64].projection);
        assert_eq!(896, groups[128].p[2]);
        assert_eq!(1280, groups[128].p[1]);

        for v in &mut start[1..] {
            *v = 8;
        }
        start[1] = 3;
        let plan = make(&start, &mut groups);
        assert_eq!(2, plan.groups);
        assert_eq!(2, plan.threadgroups_y);
        assert_eq!(3, groups[1].row0);
        assert_eq!(1, groups[1].group_y);
        assert_eq!(5, groups[1].p[0]);

        for (i, v) in start[1..].iter_mut().enumerate() {
            *v = (i + 1).min(6);
        }
        let plan = make(&start, &mut groups);
        assert_eq!(6, plan.groups);
        assert_eq!(6, plan.threadgroups_y);
        assert_eq!(5, groups[5].row0);
        assert_eq!(5, groups[5].expert);
        assert_eq!(5, groups[5].group_y);

        for (i, v) in start.iter_mut().enumerate() {
            *v = i * 65;
        }
        let plan = make(&start, &mut groups);
        assert_eq!(64, plan.groups);
        assert_eq!(64, plan.threadgroups_y);
        assert_eq!(2, groups[0].p[7]);
        assert_eq!(63, groups[63].group_y);

        for (i, v) in start.iter_mut().enumerate() {
            *v = i * 64;
        }
        let plan = make(&start, &mut groups);
        assert_eq!(64, plan.groups);
        assert_eq!(0, groups[0].p[0].rem_euclid(64));

        for (i, v) in start.iter_mut().enumerate() {
            *v = i;
        }
        let plan = make(&start, &mut groups);
        assert_eq!(64, plan.groups);
        assert_eq!(64, plan.threadgroups_y);
        assert_eq!(63, groups[63].expert);
    }

    /// Mirrors `prompt_plan.zig:119`.
    #[test]
    fn grouped_prompt_switch_defaults_off_and_refuses_malformed_values() {
        let before = std::env::var(ENV_NAME).ok();
        // SAFETY: this test is the only reader/writer of the switch while it
        // runs, and the guard below restores the prior value before exit.
        unsafe {
            std::env::remove_var(ENV_NAME);
        }
        assert!(!enabled().unwrap());
        // SAFETY: as above.
        unsafe {
            std::env::set_var(ENV_NAME, "");
        }
        assert!(!enabled().unwrap());
        // SAFETY: as above.
        unsafe {
            std::env::set_var(ENV_NAME, "0");
        }
        assert!(!enabled().unwrap());
        // SAFETY: as above.
        unsafe {
            std::env::set_var(ENV_NAME, "1");
        }
        assert!(enabled().unwrap());
        // SAFETY: as above.
        unsafe {
            std::env::set_var(ENV_NAME, "2");
        }
        assert_eq!(enabled(), Err(Error::InvalidEnvironment));
        // SAFETY: restore the prior environment value before the test ends.
        unsafe {
            match before {
                Some(v) => std::env::set_var(ENV_NAME, v),
                None => std::env::remove_var(ENV_NAME),
            }
        }
    }

    /// Port-added: the switch's pure parser matches the environment test's
    /// cases directly (upstream `prompt_plan.zig:119-138`).
    #[test]
    fn grouped_prompt_switch_parser_matches_the_environment_rule() {
        assert_eq!(parse_enabled(None), Ok(false));
        assert_eq!(parse_enabled(Some("")), Ok(false));
        assert_eq!(parse_enabled(Some("0")), Ok(false));
        assert_eq!(parse_enabled(Some("1")), Ok(true));
        assert_eq!(parse_enabled(Some("2")), Err(Error::InvalidEnvironment));
    }
}
