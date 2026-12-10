//! Memory-affecting Metal plan flags, with the same defaults as serve.
//!
//! Port of `zig/src/cli/plan_options.zig` (32 lines).

/// The plan's start options (plan_options.zig:3 Start).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    pub context: Option<i64>,
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub parallel_named: bool,
    pub prompt_cache_gib: Option<f64>,
}

impl Default for Start {
    fn default() -> Self {
        Start {
            context: None,
            lanes: 8,
            lanes_fixed: false,
            parallel_named: false,
            prompt_cache_gib: None,
        }
    }
}

impl Start {
    /// Applies one flag; false for an unknown flag or a value it refuses
    /// (plan_options.zig:9 parse). As upstream, `--parallel` is marked named
    /// before its value is read.
    pub fn parse(&mut self, flag: &str, value: &str) -> bool {
        match flag {
            "--context" => {
                let Ok(n) = value.parse::<i64>() else {
                    return false;
                };
                if n < 0 {
                    return false;
                }
                self.context = Some(n);
            }
            "--parallel" => {
                self.parallel_named = true;
                if value.eq_ignore_ascii_case("auto") {
                    self.lanes = 8;
                    self.lanes_fixed = false;
                } else {
                    let Ok(n) = value.parse::<u32>() else {
                        return false;
                    };
                    if n == 0 || n > 128 {
                        return false;
                    }
                    self.lanes = n;
                    self.lanes_fixed = true;
                }
            }
            "--prompt-cache-gib" => {
                let Ok(g) = value.parse::<f64>() else {
                    return false;
                };
                if !g.is_finite() || g < 0.0 || g >= (1u64 << 34) as f64 {
                    return false;
                }
                self.prompt_cache_gib = Some(g);
            }
            _ => return false,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defaults are serve's: eight lanes, nothing named (plan_options.zig:3).
    #[test]
    fn the_defaults_are_eights_lanes() {
        let s = Start::default();
        assert_eq!(s.lanes, 8);
        assert_eq!(s.context, None);
        assert!(!s.lanes_fixed && !s.parallel_named);
        assert_eq!(s.prompt_cache_gib, None);
    }

    /// Each flag sets its field, a bad value refuses, and an unknown flag is
    /// not theirs (plan_options.zig:9).
    #[test]
    fn the_flags_parse_and_refuse() {
        let mut s = Start::default();
        assert!(s.parse("--context", "4096"));
        assert_eq!(s.context, Some(4096));
        assert!(!s.parse("--context", "-1"));
        assert!(!s.parse("--context", "x"));
        assert!(s.parse("--parallel", "AUTO"));
        assert_eq!((s.lanes, s.lanes_fixed), (8, false));
        assert!(s.parse("--parallel", "4"));
        assert_eq!((s.lanes, s.lanes_fixed), (4, true));
        // a refused count still marks the lane count named
        let mut s = Start::default();
        assert!(!s.parse("--parallel", "0"));
        assert!(s.parallel_named);
        assert!(!s.parse("--parallel", "129"));
        assert!(s.parse("--prompt-cache-gib", "2.5"));
        assert_eq!(s.prompt_cache_gib, Some(2.5));
        for bad in ["-1", "inf", "nan", "17179869184"] {
            assert!(!s.parse("--prompt-cache-gib", bad), "{bad}");
        }
        assert!(!s.parse("--unknown", "1"));
    }
}
