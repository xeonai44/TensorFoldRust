//! Validate optional DeepSeek settings before opening resources, including
//! settings read only by later paths.
//!
//! Port of `zig/src/families/deepseek_v41/env_validate.zig` (77 lines), plus
//! its host tests (`env_validate_test.zig`, 218 lines). The environment is
//! injected where upstream takes an `anytype`, so tests need no process
//! environment.

use tensorfold_core::environment::{self, Scope};
use tensorfold_core::environment_read::{self, ReadEnvironment};
use tensorfold_core::platform::experimental;

use crate::draft_lookup::Settings as LookupSettings;

/// The module's refusals (upstream's inferred error set names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    InvalidCharacter,
    ExperimentalDeepSeekRequired,
    BadStallTimeout,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::InvalidCharacter => "InvalidCharacter",
            Error::ExperimentalDeepSeekRequired => "ExperimentalDeepSeekRequired",
            Error::BadStallTimeout => "BadStallTimeout",
        })
    }
}

impl std::error::Error for Error {}

impl From<environment::Error> for Error {
    fn from(_: environment::Error) -> Self {
        Error::InvalidEnvironment
    }
}

impl From<crate::draft_lookup::LookupError> for Error {
    fn from(_: crate::draft_lookup::LookupError) -> Self {
        Error::InvalidEnvironment
    }
}

/// `TF_EXPERIMENTAL` stays at the model/server admission gates; other DSV41
/// tools historically ignored it.
struct WithoutExperimental<'a, E> {
    env: &'a E,
}

impl<E: ReadEnvironment> ReadEnvironment for WithoutExperimental<'_, E> {
    fn get(&self, name: &str) -> Option<String> {
        if name == "TF_EXPERIMENTAL" {
            return None;
        }
        self.env.get(name)
    }
}

/// Every TF_DSV41_* row of the shared table and DeepSeek's cross-setting
/// rules, parsed as each later reader parses it.
///
/// Upstream: `env_validate.zig:24  pub fn check`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for the first malformed setting, including
/// the copy-drafter / lookup pair.
pub fn check<E: ReadEnvironment>(env: &E) -> Result<(), Error> {
    environment_read::check_scope(
        Scope::Dsv41,
        &WithoutExperimental { env },
    )?;
    let raw_copy = env.get("TF_DSV41_COPY_DRAFTER");
    let raw_lookup = env.get("TF_DSV41_LOOKUP");
    LookupSettings::check_copy_drafter(raw_copy.as_deref(), raw_lookup.as_deref())?;
    Ok(())
}

/// The refusal text, or none when every setting passes.
///
/// Upstream: `env_validate.zig:29  pub fn refusal`.
///
/// # Errors
/// Never fails in this port: the refusal is returned as a `String`, matching
/// upstream's allocator-backed optional text.
pub fn refusal<E: ReadEnvironment>(env: &E) -> Option<String> {
    if let Some(why) = environment_read::refusal(
        &WithoutExperimental { env },
        tensorfold_core::environment_flags::Flags {
            dsv41: true,
            ..Default::default()
        },
    ) {
        return Some(why);
    }
    let raw_copy = env.get("TF_DSV41_COPY_DRAFTER");
    let raw_lookup = env.get("TF_DSV41_LOOKUP");
    if LookupSettings::check_copy_drafter(raw_copy.as_deref(), raw_lookup.as_deref()).is_err() {
        return Some(LookupSettings::COPY_DRAFTER_LOOKUP_REFUSAL.to_owned());
    }
    None
}

/// The startup check over the process environment.
///
/// Upstream: `env_validate.zig:35  pub fn startup`.
///
/// # Errors
/// As [`check`].
pub fn startup() -> Result<(), Error> {
    check(&environment_read::Process)
}

/// Model admission retains the experimental gate's exact public refusal.
///
/// Upstream: `env_validate.zig:39  pub fn modelAdmission`.
///
/// # Errors
/// [`Error::ExperimentalDeepSeekRequired`] unless `TF_EXPERIMENTAL=deepseek`
/// or another accepted experimental word is set.
pub fn model_admission() -> Result<(), Error> {
    let raw = environment_read::raw_text("TF_EXPERIMENTAL");
    if environment_read::parse("TF_EXPERIMENTAL", raw.as_deref()).is_err() {
        return Err(Error::ExperimentalDeepSeekRequired);
    }
    if let Some(text) = experimental::refusal("deepseek_v41", raw.as_deref()) {
        if !cfg!(test) {
            eprintln!("{text}");
        }
        return Err(Error::ExperimentalDeepSeekRequired);
    }
    Ok(())
}

/// The model's stall setting retains its seconds-to-nanoseconds conversion
/// and overflow refusal.
///
/// Upstream: `env_validate.zig:50  pub fn stallTimeoutNs`.
///
/// # Errors
/// [`Error::BadStallTimeout`] for a malformed value or an overflowing one.
pub fn stall_timeout_ns() -> Result<u64, Error> {
    let seconds = environment_read::read::<u64>("TF_DSV41_STALL_EXIT_S", 0)
        .map_err(|_| Error::BadStallTimeout)?;
    seconds
        .checked_mul(1_000_000_000)
        .ok_or(Error::BadStallTimeout)
}

/// Engram's present blank cache count was invalid whenever its directory
/// reader opened it; unset keeps 65536.
///
/// Upstream: `env_validate.zig:57  pub fn engramCache`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a present blank or malformed count.
pub fn engram_cache(raw: Option<&str>) -> Result<u32, Error> {
    if let Some(text) = raw {
        if text.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
            return Err(Error::InvalidEnvironment);
        }
    }
    Ok(environment_read::value::<u32>(
        "TF_DSV41_ENGRAM_CACHE",
        raw,
        65536,
    )?)
}

/// Empty and spaces-only profiling rows stay no-ops; other whitespace-only
/// text keeps the legacy parse refusal.
///
/// Upstream: `env_validate.zig:63  pub fn profilingRows`.
///
/// # Errors
/// [`Error::InvalidCharacter`] for tabs/newlines-only text,
/// [`Error::InvalidEnvironment`] for a path refused by the shared table.
pub fn profiling_rows(raw: Option<&str>) -> Result<Option<&str>, Error> {
    if let Some(text) = raw {
        if !text.trim_matches(' ').is_empty() && text.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
            return Err(Error::InvalidCharacter);
        }
    }
    environment_read::path("TF_DSV41_DECODE_TP_PROF_ROWS", raw)
        .map_err(|_| Error::InvalidEnvironment)
}

/// BIAS_VL has always selected the bias when nonempty, including 0;
/// validation does not reinterpret that value.
///
/// Upstream: `env_validate.zig:72  pub fn imageBiasEnv`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed setting.
pub fn image_bias_env() -> Result<bool, Error> {
    let raw = environment_read::raw_text("TF_DSV41_BIAS_VL");
    environment_read::check("TF_DSV41_BIAS_VL", raw.as_deref())?;
    Ok(raw.is_some_and(|text| !text.trim_matches([' ', '\t', '\r', '\n']).is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tensorfold_core::environment::{is_real, rule, rules, Kind, Rule};

    /// Upstream's `Fixture` (env_validate_test.zig:8).
    struct Fixture<'a> {
        name: &'a str,
        raw: Option<&'a str>,
        canonical: Option<&'a str>,
    }

    impl ReadEnvironment for Fixture<'_> {
        fn get(&self, key: &str) -> Option<String> {
            if key == "TENSORFOLD_TOOL_GRAMMAR" {
                return self.canonical.map(str::to_owned);
            }
            if key == self.name {
                return self.raw.map(str::to_owned);
            }
            None
        }
    }

    struct Map(HashMap<String, String>);

    impl ReadEnvironment for Map {
        fn get(&self, name: &str) -> Option<String> {
            self.0.get(name).cloned()
        }
    }

    fn map(pairs: &[(&str, &str)]) -> Map {
        Map(pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect())
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Group {
        Switches,
        Integers,
        Reals,
        Structured,
    }

    fn group(r: &Rule) -> Group {
        if r.kind == Kind::Flag || r.kind == Kind::Toggle {
            return Group::Switches;
        }
        if is_real(r.kind) {
            return Group::Reals;
        }
        if matches!(
            r.kind,
            Kind::Word | Kind::Range | Kind::Pair | Kind::WordSet | Kind::Path
        ) || !r.only.is_empty()
        {
            return Group::Structured;
        }
        Group::Integers
    }

    fn check_value(name: &str, raw: &str, valid: bool) {
        if name == "TF_EXPERIMENTAL" {
            if valid {
                let _ = environment_read::parse(name, Some(raw)).unwrap();
            } else {
                assert_eq!(
                    Err(tensorfold_core::environment::Error),
                    environment_read::parse(name, Some(raw))
                );
            }
            return;
        }
        let fx = Fixture {
            name,
            raw: Some(raw),
            canonical: None,
        };
        let why = refusal(&fx);
        if valid {
            super::check(&fx).unwrap();
            assert!(why.is_none());
            return;
        }
        assert_eq!(Err(Error::InvalidEnvironment), super::check(&fx));
        let why = why.expect("refusal text");
        assert!(why.starts_with(name), "{why}");
        if rule(name).kind != Kind::Path {
            // Zig's fmtString escapes the raw text; Rust's Debug does the same
            // for the control and quote characters these tests use.
            let escaped = format!("{raw:?}");
            assert!(why.contains(&escaped), "{why:?} lacks {escaped:?}");
        } else if !raw.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
            assert!(!why.contains(raw), "{why}");
        }
        assert!(why.ends_with(rule(name).forms), "{why}");
    }

    /// Mirrors `env_validate_test.zig:39  test "DeepSeek strict env: the shared table holds every runtime setting in its family scope"`.
    #[test]
    fn deepseek_strict_env_the_shared_table_holds_every_runtime_setting() {
        let mut counts = [0usize; 4];
        for r in rules() {
            if r.scope == Scope::Dsv41 {
                assert!(
                    r.name.starts_with("TF_DSV41_")
                        || r.name == "TF_EXPERIMENTAL"
                        || r.name == "TF_TP_KERNEL_IMAGE",
                    "{}",
                    r.name
                );
                let g = match group(r) {
                    Group::Switches => 0,
                    Group::Integers => 1,
                    Group::Reals => 2,
                    Group::Structured => 3,
                };
                counts[g] += 1;
            }
        }
        assert_eq!([80, 49, 33, 50], counts);
        assert_eq!(Kind::Path, rule("TF_DSV41_LAYER_HASH").kind);
    }

    /// Mirrors `env_validate_test.zig:48  test "DeepSeek strict env: unset and each rule's permitted blank settings read as the caller's default"`.
    #[test]
    fn deepseek_strict_env_unset_and_permitted_blanks_read_as_defaults() {
        for r in rules() {
            if r.scope != Scope::Dsv41 {
                continue;
            }
            for raw in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
                if let Some(v) = raw {
                    let valid_blank = r.blank_default && (!r.empty_default_only || v.is_empty());
                    check_value(r.name, v, valid_blank);
                    if !valid_blank {
                        continue;
                    }
                }
                match group(r) {
                    Group::Switches => {
                        for d in [false, true] {
                            assert_eq!(
                                d,
                                environment_read::value::<bool>(r.name, raw, d).unwrap()
                            );
                        }
                    }
                    Group::Reals => assert_eq!(
                        2.0,
                        environment_read::value::<f64>(r.name, raw, 2.0).unwrap()
                    ),
                    Group::Structured => {
                        if r.kind == Kind::Range {
                            assert!(environment_read::range(r.name, raw).unwrap().is_none());
                        } else if r.kind == Kind::Pair {
                            assert!(environment_read::pair(r.name, raw).unwrap().is_none());
                        } else if r.kind == Kind::Path {
                            assert!(environment_read::path(r.name, raw).unwrap().is_none());
                        } else {
                            assert_eq!(
                                2,
                                environment_read::value::<u64>(r.name, raw, 2).unwrap()
                            );
                        }
                    }
                    Group::Integers => assert_eq!(
                        2,
                        environment_read::value::<u64>(r.name, raw, 2).unwrap()
                    ),
                }
            }
        }
    }

    /// Mirrors `env_validate_test.zig:68  test "DeepSeek strict env: profiling rows preserve legacy whitespace-only refusals"`.
    #[test]
    fn deepseek_strict_env_profiling_rows_preserve_legacy_refusals() {
        for raw in ["\t", "\r", "\n", " \t "] {
            assert_eq!(
                Err(Error::InvalidCharacter),
                profiling_rows(Some(raw)).map(|_| ())
            );
        }
        for raw in ["", " ", "   "] {
            assert_eq!(Ok(None), profiling_rows(Some(raw)));
        }
        assert_eq!(Ok(Some("1 4 8")), profiling_rows(Some("1 4 8")));
    }

    /// Mirrors `env_validate_test.zig:75  test "DeepSeek strict env: the trace path keeps text and refuses controls by name without echoing it"`.
    #[test]
    fn deepseek_strict_env_trace_path_keeps_text_and_refuses_controls() {
        let name = "TF_DSV41_LAYER_HASH";
        for raw in ["relative/layer-hashes", " nan ", "mistyped value"] {
            check_value(name, raw, true);
            assert_eq!(
                Ok(Some(raw)),
                environment_read::path(name, Some(raw))
            );
        }
        for raw in ["private\npath", "private\0path", "private\u{1b}path", "private\u{7f}path"] {
            check_value(name, raw, false);
            assert_eq!(
                Err(tensorfold_core::environment::Error),
                environment_read::path(name, Some(raw))
            );
        }
    }

    /// Mirrors `env_validate_test.zig:87  test "DeepSeek strict env: every switch refuses garbage and keeps 0, 1 and its existing word forms"`.
    #[test]
    fn deepseek_strict_env_every_switch_refuses_garbage_and_keeps_word_forms() {
        for r in rules() {
            if r.scope != Scope::Dsv41 || group(r) != Group::Switches {
                continue;
            }
            assert!(!environment_read::value::<bool>(r.name, Some("0"), true).unwrap());
            assert!(environment_read::value::<bool>(r.name, Some("1"), false).unwrap());
            for raw in ["bad", "2", "00", "0 trailing", "truee", "-1"] {
                check_value(r.name, raw, false);
            }
            for raw in ["true", "on", "yes", "TRUE", "On", "YES"] {
                let on = r.kind == Kind::Toggle
                    && (r.yes_word || !raw.eq_ignore_ascii_case("yes"));
                check_value(r.name, raw, on);
                if on {
                    assert!(environment_read::value::<bool>(r.name, Some(raw), false).unwrap());
                }
            }
            for raw in ["false", "off", "no", "FALSE", "Off", "NO"] {
                let off = r.kind == Kind::Toggle
                    && (r.no_word || !raw.eq_ignore_ascii_case("no"));
                check_value(r.name, raw, off);
                if off {
                    assert!(!environment_read::value::<bool>(r.name, Some(raw), true).unwrap());
                }
            }
        }
    }

    /// Mirrors `env_validate_test.zig:107  test "DeepSeek strict env: the word forms belong to exactly the switches that read words on main"`.
    #[test]
    fn deepseek_strict_env_word_forms_belong_to_exactly_the_switches() {
        let words = [
            "MHC_DEFER",
            "COEF_LATE",
            "LOOKUP",
            "LOOKUP_PLAN",
            "CODE_ACCEPT",
            "DRAFT_SKIP",
            "SPEC_DRAFT",
            "SPEC_NUCLEUS",
        ];
        let mut toggles = 0usize;
        for r in rules() {
            if r.scope == Scope::Dsv41 && r.kind == Kind::Toggle {
                toggles += 1;
            }
        }
        assert_eq!(words.len(), toggles);
        for suffix in words {
            let name = format!("TF_DSV41_{suffix}");
            assert_eq!(Kind::Toggle, rule(&name).kind);
        }
    }

    /// Mirrors `env_validate_test.zig:122  test "DeepSeek strict env: every numeric refusal is named, not defaulted or clamped"`.
    #[test]
    fn deepseek_strict_env_every_numeric_refusal_is_named() {
        for r in rules() {
            if r.scope != Scope::Dsv41 {
                continue;
            }
            match group(r) {
                Group::Integers => {
                    check_value(r.name, &r.min.max(1).to_string(), true);
                    for raw in [
                        "nan",
                        "inf",
                        "-1",
                        "1.5",
                        "1x",
                        "18446744073709551616",
                        " bad ",
                    ] {
                        check_value(r.name, raw, false);
                    }
                }
                Group::Reals => {
                    check_value(r.name, "1", true);
                    for raw in ["nan", "-nan", "inf", "-inf", "1e999", "text", " bad "] {
                        check_value(r.name, raw, false);
                    }
                }
                _ => {}
            }
        }
        check_value("TF_DSV41_ENGRAM_READERS", "32", true);
        check_value("TF_DSV41_ENGRAM_READERS", "33", false);
        check_value("TF_DSV41_GEN_STREAMS", "0", false);
        check_value("TF_DSV41_FLOOR_HARD_GIB", "0", false);
        check_value("TF_DSV41_PF_WS_FLOOR_GIB", "0", true);
        check_value("TF_DSV41_GRAPH_COST_MIB", "0", true);
        check_value("TF_DSV41_GRAPH_FLOOR_GIB", "3.25", true);
        check_value("TF_DSV41_PREFILL_SHARE", "1.1", false);
        check_value("TF_DSV41_EXPERT_TOPP", "-0.5", true);
    }

    /// Mirrors `env_validate_test.zig:152  test "DeepSeek strict env: layer ranges, row buckets and image modes refuse ignored tails"`.
    #[test]
    fn deepseek_strict_env_layer_ranges_row_buckets_and_image_modes() {
        for raw in ["0-0", "0-24", "1-2"] {
            check_value("TF_DSV41_LAYERS", raw, true);
        }
        for raw in ["0", "0-1-tail", "0--1", "2-1", "a-b"] {
            check_value("TF_DSV41_LAYERS", raw, false);
        }
        for raw in [
            "1", "2", "3", "4", "5", "6", "7", "8", "12", "16", "24", "32", "48", "64",
        ] {
            check_value("TF_DSV41_ROWS_CAP", raw, true);
        }
        for raw in ["0", "9", "11", "17", "25", "49", "65", "bad"] {
            check_value("TF_DSV41_ROWS_CAP", raw, false);
        }
        for raw in ["native", " native ", "0"] {
            check_value("TF_DSV41_IMAGES", raw, true);
        }
        for raw in ["nativee", "1"] {
            check_value("TF_DSV41_IMAGES", raw, false);
        }
    }

    /// Mirrors `env_validate_test.zig:169  test "DeepSeek strict env: the row-cap list is exactly the batch's buckets"`.
    #[test]
    fn deepseek_strict_env_row_cap_list_is_exactly_the_batchs_buckets() {
        let only = rule("TF_DSV41_ROWS_CAP").only;
        for n in 1..65u64 {
            let rows = n as u32;
            let expected = crate::rowtab::bucket_rows(rows, 64) == Some(rows);
            assert_eq!(expected, only.contains(&n), "rows cap {n}");
        }
    }

    /// Mirrors `env_validate_test.zig:177  test "DeepSeek strict env: the canonical tool grammar masks its legacy alias"`.
    #[test]
    fn deepseek_strict_env_canonical_tool_grammar_masks_legacy_alias() {
        let fx = Fixture {
            name: "TF_DSV41_TOOL_GRAMMAR",
            raw: Some("garbage"),
            canonical: Some("0"),
        };
        environment_read::check_scope(Scope::Dsv41, &fx).unwrap();
        assert!(refusal(&fx).is_none());
        let alias_only = Fixture {
            name: fx.name,
            raw: fx.raw,
            canonical: None,
        };
        assert_eq!(
            Err(tensorfold_core::environment::Error),
            environment_read::check_scope(Scope::Dsv41, &alias_only)
        );
    }

    /// Mirrors `env_validate_test.zig:186  test "DeepSeek strict env: copy-drafter lookup-off refusal names TF_DSV41_COPY_DRAFTER and TF_DSV41_LOOKUP"`.
    #[test]
    fn deepseek_strict_env_copy_drafter_lookup_off_refusal_names_both() {
        for off in ["0", "off", "false", "", " "] {
            let pair = map(&[("TF_DSV41_COPY_DRAFTER", "1"), ("TF_DSV41_LOOKUP", off)]);
            assert_eq!(Err(Error::InvalidEnvironment), super::check(&pair));
            let why = refusal(&pair).expect("refusal text");
            assert!(why.contains("TF_DSV41_COPY_DRAFTER"), "{why}");
            assert!(why.contains("TF_DSV41_LOOKUP"), "{why}");
        }
        let pair = map(&[("TF_DSV41_COPY_DRAFTER", "1"), ("TF_DSV41_LOOKUP", "1")]);
        super::check(&pair).unwrap();
        assert!(refusal(&pair).is_none());
    }

    /// Mirrors `env_validate_test.zig:204  test "DeepSeek strict env: the split registry admits lane allocation once and defaults it off"`.
    #[test]
    fn deepseek_strict_env_lane_alloc_admitted_once_and_defaults_off() {
        let name = "TF_DSV41_LANE_ALLOC";
        let mut matches = 0usize;
        for r in rules() {
            if r.name == name {
                matches += 1;
            }
        }
        assert_eq!(1, matches);
        assert!(!environment_read::value::<bool>(name, None, false).unwrap());
        assert!(!environment_read::value::<bool>(name, Some("0"), false).unwrap());
        assert!(environment_read::value::<bool>(name, Some("1"), false).unwrap());
        check_value(name, "2", false);
    }

    /// Mirrors `env_validate_test.zig:217  test "DeepSeek strict env: exact-empty readers reject nonempty whitespace but retain their defaults"`.
    #[test]
    fn deepseek_strict_env_exact_empty_readers_reject_nonempty_whitespace() {
        for name in [
            "TF_DSV41_LOOKUP_MIN",
            "TF_DSV41_MAX_ROWS",
            "TF_DSV41_SESSION_DISK_GIB",
            "TF_DSV41_SESSION_DISK_MIN",
            "TF_DSV41_SESSION_RAM_MIB",
        ] {
            assert_eq!(Ok(None), environment_read::parse(name, None));
            check_value(name, "", true);
            for raw in [" ", "\t", " \t\r\n"] {
                check_value(name, raw, false);
            }
        }
    }

    /// Mirrors `env_validate_test.zig:225  test "DeepSeek strict env: opening an Engram directory rejects a present blank cache count only"`.
    #[test]
    fn deepseek_strict_env_engram_cache_rejects_present_blank_only() {
        assert_eq!(Ok(65536), engram_cache(None));
        assert_eq!(Ok(4096), engram_cache(Some("4096")));
        for raw in ["", " ", "\t", " \t\r\n"] {
            assert_eq!(Err(Error::InvalidEnvironment), engram_cache(Some(raw)));
        }
        assert_eq!(
            Ok(None),
            environment_read::parse("TF_DSV41_ENGRAM_CACHE", Some(""))
        );
    }
}
