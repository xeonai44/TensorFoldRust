//! The lane host's prefill variables (lane_host_fill.zig): a value fromEnv would misread, refused at start.
//!
//! Port of `zig/src/core/lane_host_env.zig` (81 lines). The environment read is
//! a safe closure seam so tests never mutate the process environment.

use crate::lane_host_fill::Share;

/// The first TENSORFOLD_PREFILL_* value fromEnv would misread, as "NAME=value: expected ..."; empty is unset.
pub fn problem() -> Option<String> {
    problem_in(|name| std::env::var(name).ok())
}

/// `problem` over `get` for the environment, each check its reader's parse (SHARE untrimmed, as fromText reads it).
pub fn problem_in(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    if let Some(t) = get("TENSORFOLD_PREFILL_SHARE")
        && !t.is_empty()
    {
        let p = t.parse::<f64>().unwrap_or(f64::NAN);
        if !(Share::MIN_SHARE..=1.0).contains(&p) {
            return refuse(
                "TENSORFOLD_PREFILL_SHARE",
                &t,
                "a number from 0.01 to 1",
            );
        }
    }
    if let Some(t) = get("TENSORFOLD_PREFILL_POLICY") {
        let s = t.trim_matches(|c| c == ' ' || c == '\t');
        if !s.is_empty() && Share::policy_of(s) != crate::lane_host_fill::Policy::Fcfs {
            return refuse(
                "TENSORFOLD_PREFILL_POLICY",
                &t,
                "fcfs, or unset for the default order",
            );
        }
    }
    for name in ["TENSORFOLD_PREFILL_TOKENS", "TENSORFOLD_PREFILL_BUDGET"] {
        if let Some(t) = get(name) {
            let s = t.trim_matches(|c| c == ' ' || c == '\t');
            // budget's own reading: a leading digit, then a whole u32
            let bad = !s.is_empty()
                && (!s.as_bytes()[0].is_ascii_digit()
                    || whole_u32(s).is_none());
            if bad {
                return refuse(name, &t, "a whole number of rows");
            }
        }
    }
    None
}

fn whole_u32(t: &str) -> Option<u32> {
    let bytes = t.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_digit() {
        return None;
    }
    let mut digits = String::with_capacity(t.len());
    for (i, &c) in bytes.iter().enumerate() {
        if c == b'_' {
            let before = i > 0 && bytes[i - 1].is_ascii_digit();
            let after = i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
            if !before || !after {
                return None;
            }
        } else if c.is_ascii_digit() {
            digits.push(char::from(c));
        } else {
            return None;
        }
    }
    digits.parse::<u32>().ok()
}

fn refuse(name: &str, value: &str, want: &str) -> Option<String> {
    Some(format!("{name}={value}: expected {want}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            vars.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    fn check(vars: &[(&str, &str)]) -> Option<String> {
        problem_in(env(vars))
    }

    /// Upstream: `lane_host_env.zig:52  test "prefill variables: the values the readers take pass, as do unset and empty ones"`.
    #[test]
    fn prefill_variables_the_values_the_readers_take_pass_as_do_unset_and_empty_ones() {
        assert_eq!(check(&[]), None);
        for (name, value) in [
            ("TENSORFOLD_PREFILL_SHARE", "0.5"),
            ("TENSORFOLD_PREFILL_SHARE", "0.01"),
            ("TENSORFOLD_PREFILL_SHARE", "1"),
            ("TENSORFOLD_PREFILL_SHARE", ""),
            ("TENSORFOLD_PREFILL_POLICY", "fcfs"),
            ("TENSORFOLD_PREFILL_POLICY", " fcfs\t"),
            ("TENSORFOLD_PREFILL_POLICY", ""),
            ("TENSORFOLD_PREFILL_TOKENS", "2048"),
            ("TENSORFOLD_PREFILL_TOKENS", "99999"),
            ("TENSORFOLD_PREFILL_TOKENS", " 512"),
            ("TENSORFOLD_PREFILL_BUDGET", "0"),
            ("TENSORFOLD_PREFILL_BUDGET", "4294967295"),
        ] {
            assert_eq!(check(&[(name, value)]), None, "{name}={value:?}");
        }
    }

    /// Upstream: `lane_host_env.zig:62  test "prefill variables: a value its reader would turn into a default is refused by name, with the value"`.
    #[test]
    fn prefill_variables_a_value_its_reader_would_turn_into_a_default_is_refused_by_name_with_the_value() {
        for (name, value, want) in [
            ("TENSORFOLD_PREFILL_SHARE", "5", "a number from 0.01 to 1"),
            ("TENSORFOLD_PREFILL_SHARE", "0.005", "a number from 0.01 to 1"),
            ("TENSORFOLD_PREFILL_SHARE", "half", "a number from 0.01 to 1"),
            ("TENSORFOLD_PREFILL_SHARE", "nan", "a number from 0.01 to 1"),
            ("TENSORFOLD_PREFILL_SHARE", " 0.5", "a number from 0.01 to 1"),
            ("TENSORFOLD_PREFILL_POLICY", "FCFS", "fcfs"),
            ("TENSORFOLD_PREFILL_POLICY", "srpt", "fcfs"),
            ("TENSORFOLD_PREFILL_TOKENS", "2k", "a whole number of rows"),
            ("TENSORFOLD_PREFILL_TOKENS", "-64", "a whole number of rows"),
            ("TENSORFOLD_PREFILL_BUDGET", "+5", "a whole number of rows"),
            ("TENSORFOLD_PREFILL_BUDGET", "4294967296", "a whole number of rows"),
        ] {
            let got = check(&[(name, value)]).expect("refused");
            assert!(got.starts_with(name), "{got}");
            assert!(got.contains(value) && got.contains(want), "{got}");
        }
        // the readers agree: each refused value is one they take as their default
        assert_eq!(Share::from_text("5").p, 1.0);
        assert_eq!(Share::from_text(" 0.5").p, 1.0);
        assert_eq!(Share::policy_of("FCFS"), crate::lane_host_fill::Policy::Stock);
        assert_eq!(Share::tokens_of("2k"), Share::DEFAULT_TOKENS);
        assert_eq!(Share::budget("+5"), 0);
    }
}
