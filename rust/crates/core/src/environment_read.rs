//! The environment registry's parse and readers: one setting's text checked
//! against its row, then decoded for its caller.
//!
//! Part of the port of `zig/src/platform/environment.zig` (547 lines).

use crate::environment::{Error, Kind, Rule, Scope, is_real, rule, rules, words};

/// The environment a check reads (upstream's injected `anytype`).
pub trait ReadEnvironment {
    fn get(&self, name: &str) -> Option<String>;
}

/// The process environment.
#[derive(Clone, Copy, Debug, Default)]
pub struct Process;

impl ReadEnvironment for Process {
    fn get(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }
}

/// A registered setting's raw text (environment.zig:424 rawText).
pub fn raw_text(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Zig's `parseInt`, underscores between digits allowed (environment.zig's
/// `std.fmt.parseInt`).
fn parse_int(text: &str, base: u32) -> Option<u64> {
    let cleaned: String = text.chars().filter(|c| *c != '_').collect();
    // base 0 is Zig's auto-detect from the prefix (else decimal)
    let (radix, digits) = if base != 0 {
        (base, cleaned.as_str())
    } else if let Some(rest) = cleaned.strip_prefix("0x").or_else(|| cleaned.strip_prefix("0X")) {
        (16, rest)
    } else if let Some(rest) = cleaned.strip_prefix("0o").or_else(|| cleaned.strip_prefix("0O")) {
        (8, rest)
    } else if let Some(rest) = cleaned.strip_prefix("0b").or_else(|| cleaned.strip_prefix("0B")) {
        (2, rest)
    } else {
        (10, cleaned.as_str())
    };
    u64::from_str_radix(digits, radix).ok()
}

/// Null means unset, or blank when the row preserves a legacy blank default,
/// never malformed (environment.zig:327 parse).
///
/// # Errors
/// [`Error`] for a value the row does not take.
///
/// # Panics
/// When the name is unregistered.
pub fn parse(name: &str, raw: Option<&str>) -> Result<Option<u64>, Error> {
    let r = rule(name);
    let Some(raw_text) = raw else {
        return Ok(None);
    };
    if raw_text.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
        if !r.blank_default || (r.empty_default_only && !raw_text.is_empty()) {
            return Err(Error);
        }
        return Ok(None);
    }
    let text = raw_text.trim_matches(|c| r.trim.contains(c));
    if r.first_digit && !text.as_bytes()[0].is_ascii_digit() {
        return Err(Error);
    }
    if r.kind == Kind::Word {
        for (i, v) in r.words.iter().enumerate() {
            if words::equal(&r, text, v) {
                return Ok(Some(if r.word_values.is_empty() {
                    i as u64
                } else {
                    r.word_values[i]
                }));
            }
        }
        return r.word_fallback.ok_or(Error).map(Some);
    }
    if r.kind == Kind::WordSet {
        return words::word_set(&r, text).map(Some);
    }
    if r.kind == Kind::Pair {
        let mut it = text.split(',').filter(|s| !s.is_empty());
        let id: u32 = it
            .next()
            .unwrap_or("")
            .trim_matches(' ')
            .parse()
            .map_err(|_| Error)?;
        let g: u32 = match it.next() {
            Some(v) => v.trim_matches(' ').parse().map_err(|_| Error)?,
            None => r.pair_default,
        };
        if it.next().is_some() || u64::from(id) > r.max || !(1..=1024).contains(&g) {
            return Err(Error);
        }
        return Ok(Some(u64::from(id) << 32 | u64::from(g)));
    }
    // "auto" travels as 0: the caller reads it back through `parallel`
    if r.kind == Kind::Parallel {
        if text.eq_ignore_ascii_case("auto") {
            return Ok(Some(0));
        }
        let n = parse_int(text, 10).ok_or(Error)?;
        if n < r.min || n > r.max {
            return Err(Error);
        }
        return Ok(Some(n));
    }
    if r.kind == Kind::Toggle {
        return toggle(&r, text).ok_or(Error).map(Some);
    }
    if r.kind == Kind::Names {
        return words::name_count(&r, text).map(Some);
    }
    if r.kind == Kind::Pairs {
        return words::pair_count(&r, text).map(Some);
    }
    // a path travels as 0, its text read by `path`
    if r.kind == Kind::Path {
        if text.chars().any(|c| c < '\u{20}' || c == '\u{7f}') {
            return Err(Error);
        }
        return Ok(Some(0));
    }
    // a real travels as its f64 bits and a range as lo above hi
    if is_real(r.kind) {
        return Ok(Some(real(&r, text)?.to_bits()));
    }
    if r.kind == Kind::Range {
        let mut it = text.split('-');
        let lo: u32 = it.next().unwrap_or("").parse().map_err(|_| Error)?;
        let hi: u32 = it.next().unwrap_or("").parse().map_err(|_| Error)?;
        if it.next().is_some() || hi < lo {
            return Err(Error);
        }
        return Ok(Some(u64::from(lo) << 32 | u64::from(hi)));
    }
    if r.kind == Kind::Flag || r.kind == Kind::BitWidth {
        let (a, b) = if r.kind == Kind::Flag {
            ("0", "1")
        } else {
            ("4", "8")
        };
        if text != a && text != b {
            return Err(Error);
        }
    }
    let n = parse_int(text, u32::from(r.base)).ok_or(Error)?;
    let max: u64 = match r.kind {
        Kind::U32 | Kind::Positive | Kind::Device => u64::from(u32::MAX),
        Kind::Percent => 100,
        Kind::Size | Kind::Mib => usize::MAX as u64,
        Kind::Segments => 4,
        _ => u64::MAX,
    };
    if n > max || (n < r.min && !(r.zero_ok && n == 0)) || n > r.max || n % r.step != 0 {
        return Err(Error);
    }
    if !r.only.is_empty() && !r.only.contains(&n) {
        return Err(Error);
    }
    if n % r.multiple != 0 {
        return Err(Error);
    }
    if matches!(r.kind, Kind::Positive | Kind::Segments | Kind::Mib) && n == 0 {
        return Err(Error);
    }
    if r.kind == Kind::Mib && n > (usize::MAX / (1 << 20)) as u64 {
        return Err(Error);
    }
    if r.kind == Kind::Prompt && (!(128..=2048).contains(&n) || n % 16 != 0) {
        return Err(Error);
    }
    if name == "TF_ROCE_GID_INDEX" && n > i32::MAX as u64 {
        return Err(Error);
    }
    Ok(Some(n))
}

/// A switch: 0 or 1, or the word forms older readers took, in any case; 0 is
/// off (environment.zig:379 toggle).
fn toggle(r: &Rule, text: &str) -> Option<u64> {
    if !r.yes_word && text.eq_ignore_ascii_case("yes") {
        return None;
    }
    if !r.no_word && text.eq_ignore_ascii_case("no") {
        return None;
    }
    for (i, v) in ["0", "false", "off", "no", "1", "true", "on", "yes"]
        .into_iter()
        .enumerate()
    {
        if text.eq_ignore_ascii_case(v) {
            return Some((i / 4) as u64);
        }
    }
    None
}

/// Finite only; `.real` at least 0, `.positive_real` above 0, a set `max`
/// capping either (environment.zig:389 real).
fn real(r: &Rule, text: &str) -> Result<f64, Error> {
    let x: f64 = text.parse().map_err(|_| Error)?;
    let low = match r.kind {
        Kind::Real => x >= 0.0,
        Kind::PositiveReal => x > 0.0,
        _ => true,
    };
    if !x.is_finite() || !low {
        return Err(Error);
    }
    if r.min != 0 && x < r.min as f64 {
        return Err(Error);
    }
    if r.max != u64::MAX && x > r.max as f64 {
        return Err(Error);
    }
    Ok(x)
}

/// A value's expected text, a path's never shown (environment.zig:418
/// describe).
pub fn describe(name: &str, raw: &str) -> String {
    if rule(name).kind == Kind::Path {
        return format!("{name}: expected {}", rule(name).forms);
    }
    format!("{name}={raw:?}: expected {}", rule(name).forms)
}

/// `parse`, the refusal logged (environment.zig:429 checked).
fn checked(name: &str, raw: Option<&str>) -> Result<Option<u64>, Error> {
    parse(name, raw).map_err(|_| {
        if !cfg!(test) {
            match raw {
                Some(raw) => eprintln!("{}", describe(name, raw)),
                None => eprintln!("{name}: expected {}", rule(name).forms),
            }
        }
        Error
    })
}

/// One setting checked (environment.zig:436 check).
///
/// # Errors
/// [`Error`] for a value the row does not take.
pub fn check(name: &str, raw: Option<&str>) -> Result<(), Error> {
    checked(name, raw).map(|_| ())
}

/// A decoded setting value.
pub trait Plain: Sized {
    fn decode(n: u64) -> Self;
}

impl Plain for u64 {
    fn decode(n: u64) -> Self {
        n
    }
}
impl Plain for u32 {
    fn decode(n: u64) -> Self {
        n as u32
    }
}
impl Plain for usize {
    fn decode(n: u64) -> Self {
        n as usize
    }
}
impl Plain for bool {
    fn decode(n: u64) -> Self {
        n != 0
    }
}
impl Plain for f64 {
    fn decode(n: u64) -> Self {
        f64::from_bits(n)
    }
}
impl<T: Plain> Plain for Option<T> {
    fn decode(n: u64) -> Self {
        Some(T::decode(n))
    }
}

/// One setting in its reader's type: a switch as bool, a real as a float,
/// any other kind as its whole number (environment.zig:441 value).
///
/// # Errors
/// [`Error`] for a value the row does not take.
pub fn value<T: Plain>(name: &str, raw: Option<&str>, default: T) -> Result<T, Error> {
    match checked(name, raw)? {
        Some(n) => Ok(T::decode(n)),
        None => Ok(default),
    }
}

/// One setting from the process (environment.zig:459 read).
///
/// # Errors
/// [`Error`] for a value the row does not take.
pub fn read<T: Plain>(name: &str, default: T) -> Result<T, Error> {
    value(name, raw_text(name).as_deref(), default)
}

/// A `.range` setting's lo and hi, or none when unset or blank
/// (environment.zig:464 range).
///
/// # Errors
/// [`Error`] for a value the row does not take.
pub fn range(name: &str, raw: Option<&str>) -> Result<Option<[u32; 2]>, Error> {
    let Some(n) = checked(name, raw)? else {
        return Ok(None);
    };
    Ok(Some([(n >> 32) as u32, n as u32]))
}

/// A `.pair` setting's id and group (environment.zig:469 pair).
///
/// # Errors
/// [`Error`] for a value the row does not take.
///
/// # Panics
/// When the row is not a pair.
pub fn pair(name: &str, raw: Option<&str>) -> Result<Option<[u32; 2]>, Error> {
    assert_eq!(rule(name).kind, Kind::Pair);
    range(name, raw)
}

/// A `.path` setting's text, or none when unset or blank
/// (environment.zig:475 path).
///
/// # Errors
/// [`Error`] for a value the row does not take.
///
/// # Panics
/// When the row is not a path.
pub fn path<'a>(name: &str, raw: Option<&'a str>) -> Result<Option<&'a str>, Error> {
    assert_eq!(rule(name).kind, Kind::Path);
    let Some(raw) = raw else {
        return Ok(None);
    };
    if parse(name, Some(raw))?.is_none() {
        return Ok(None);
    }
    Ok(Some(raw.trim_matches(|c| rule(name).trim.contains(c))))
}

/// A `.names` setting's text from the process, or none
/// (environment.zig:482 list).
///
/// # Errors
/// [`Error`] for a malformed list.
///
/// # Panics
/// When the row is not a names rule.
pub fn list(name: &str) -> Result<Option<String>, Error> {
    assert_eq!(rule(name).kind, Kind::Names);
    let Some(raw) = raw_text(name) else {
        return Ok(None);
    };
    if checked(name, Some(&raw))?.is_none() {
        return Ok(None);
    }
    Ok(Some(raw))
}

/// One scope's rules in table order, the first malformed value refused
/// (environment.zig:490 checkScope).
///
/// # Errors
/// [`Error`] for the first malformed value.
pub fn check_scope<E: ReadEnvironment>(scope: Scope, environment: &E) -> Result<(), Error> {
    for r in rules() {
        if r.matches(scope) && !masked(r, environment) {
            checked(r.name, environment.get(r.name).as_deref())?;
        }
    }
    Ok(())
}

fn masked<E: ReadEnvironment>(r: &Rule, environment: &E) -> bool {
    match r.alias_of {
        Some(canonical) => environment.get(canonical).is_some(),
        None => false,
    }
}

/// The first malformed value among the scopes `flags` checks, described, or
/// none (environment.zig:517 refusal).
pub fn refusal<E: ReadEnvironment>(
    environment: &E,
    flags: crate::environment_flags::Flags,
) -> Option<String> {
    let carve_on = flags.carveout
        || environment
            .get("TF_CUDA_CARVEOUT")
            .unwrap_or_else(|| "0".into())
            == "1";
    let lend = environment
        .get("TF_CUDA_CARVEOUT_SOURCE")
        .unwrap_or_else(|| "drm".into())
        == "daemon";
    for r in rules() {
        if !flags.includes_rule(r) || masked(r, environment) {
            continue;
        }
        if r.name == "TF_CUDA_DEVICE" && flags.device.is_some() {
            continue;
        }
        if r.name == "TF_CUDA_SEGMENTS" && flags.segments.is_some() {
            continue;
        }
        if r.name == "TENSORFOLD_PARALLEL" && flags.parallel_named {
            continue;
        }
        if r.name == "TF_CUDA_CARVEOUT" && flags.carveout {
            continue;
        }
        if !carve_on && r.name.starts_with("TF_CUDA_CARVEOUT_") {
            continue;
        }
        if !lend
            && matches!(
                r.name,
                "TF_CUDA_CARVEOUT_SOCKET" | "TF_CUDA_CARVEOUT_KEY" | "TF_CUDA_CARVEOUT_KEY_FILE"
            )
        {
            continue;
        }
        if r.name == "TF_DRM_CARD" && (!carve_on || lend) {
            continue;
        }
        if r.name == "TF_DRAFT_NODES" && environment.get("TF_NO_TREES").is_some() {
            continue;
        }
        let Some(raw) = environment.get(r.name) else {
            continue;
        };
        if parse(r.name, Some(&raw)).is_err() {
            return Some(describe(r.name, &raw));
        }
    }
    None
}

/// The CUDA device: the flag wins, else the setting, else 0
/// (environment.zig:501 device).
///
/// # Errors
/// [`Error`] for a malformed device.
pub fn device(flag: Option<u32>, raw: Option<&str>) -> Result<u32, Error> {
    if let Some(n) = flag {
        return Ok(n);
    }
    Ok((checked("TF_CUDA_DEVICE", raw)?).unwrap_or(0) as u32)
}

/// TENSORFOLD_PARALLEL's text: the flag wins, else the trimmed setting, else
/// none (environment.zig:507 parallel).
///
/// # Errors
/// [`Error`] for a malformed setting.
pub fn parallel<'a>(flag: Option<&'a str>, raw: Option<&'a str>) -> Result<Option<&'a str>, Error> {
    if let Some(f) = flag {
        return Ok(Some(f));
    }
    checked("TENSORFOLD_PARALLEL", raw)?;
    let Some(raw) = raw else {
        return Ok(None);
    };
    let text = raw.trim_matches(|c| rule("TENSORFOLD_PARALLEL").trim.contains(c));
    Ok(if text.is_empty() { None } else { Some(text) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::retired;

    /// A flag takes only 0 or 1, a word its listed texts, a parallel setting
    /// auto or its bounds, and unset or a preserved blank is none
    /// (environment.zig:327).
    #[test]
    fn the_parse_reads_each_kind() {
        assert_eq!(parse("TF_Q27_QK", None), Ok(None));
        assert_eq!(parse("TF_Q27_QK", Some("1")), Ok(Some(1)));
        assert_eq!(parse("TF_Q27_QK", Some("0")), Ok(Some(0)));
        assert_eq!(parse("TF_Q27_QK", Some("2")), Err(Error));
        assert_eq!(parse("TF_Q27_QK", Some("true")), Err(Error));
        // a blank default is none; TF_TP_HOST_SYNC keeps no blank default
        assert_eq!(parse("TF_Q27_FLAT_GLUE", Some(" ")), Ok(None));
        assert_eq!(parse("TF_TP_HOST_SYNC", Some(" ")), Err(Error));
        // a word is its index
        assert_eq!(parse("TF_CACHE_EVICT", Some("main")), Ok(Some(0)));
        assert_eq!(parse("TF_CACHE_EVICT", Some("decayed_resume")), Ok(Some(1)));
        assert_eq!(parse("TF_CACHE_EVICT", Some("other")), Err(Error));
        // parallel: auto is 0, a number its bounds
        assert_eq!(parse("TENSORFOLD_PARALLEL", Some("auto")), Ok(Some(0)));
        assert_eq!(parse("TENSORFOLD_PARALLEL", Some("3")), Ok(Some(3)));
        assert_eq!(parse("TENSORFOLD_PARALLEL", Some("0")), Err(Error));
        assert_eq!(parse("TENSORFOLD_PARALLEL", Some("4097")), Err(Error));
        // a real travels as its f64 bits
        let bits = parse("TENSORFOLD_MEMORY_RESERVE_GIB", Some("1.5"))
            .unwrap()
            .unwrap();
        assert_eq!(f64::from_bits(bits), 1.5);
        assert_eq!(
            parse("TENSORFOLD_MEMORY_RESERVE_GIB", Some("-1")),
            Err(Error)
        );
        assert_eq!(
            parse("TENSORFOLD_MEMORY_RESERVE_GIB", Some("nan")),
            Err(Error)
        );
        // a path is 0 on the wire and its text read back
        let raw = "/tmp/x";
        assert_eq!(parse("TF_X_PROBE_CACHE_DIR", Some(raw)), Ok(Some(0)));
        assert_eq!(path("TF_X_PROBE_CACHE_DIR", Some(raw)).unwrap(), Some(raw));
    }

    /// A version at or past a rule's retirement names it, an earlier one not
    /// (environment.zig:305).
    #[test]
    fn the_retirement_follows_the_release() {
        let name = rules()
            .find(|r| r.retire.is_some())
            .map(|r| r.name)
            .unwrap();
        assert!(retired(name, "1.4.0").is_some());
        assert!(retired(name, "2.0.0").is_some());
        assert!(retired(name, "1.3.9").is_none());
        assert!(retired(name, "not a version").is_none());
        assert!(retired("TF_NOT_A_RULE", "1.4.0").is_none());
    }

    /// A path's describe hides its text; another row's quotes and escapes it
    /// (environment.zig:418).
    #[test]
    fn the_describe_hides_a_path() {
        let secret = "/home/me/secret";
        let path = describe("TF_X_PROBE_CACHE_DIR", secret);
        assert!(!path.contains(secret));
        assert!(path.contains("expected"));
        let other = describe("TF_Q27_QK", "2");
        assert!(other.contains("2"));
    }

    /// A scope's check reads only its own rows, and an alias is masked by its
    /// canonical name (environment.zig:490).
    #[test]
    fn the_scope_check_reads_its_rows() {
        #[derive(Default)]
        struct Map(std::collections::HashMap<String, String>);
        impl ReadEnvironment for Map {
            fn get(&self, name: &str) -> Option<String> {
                self.0.get(name).cloned()
            }
        }
        let mut good = Map::default();
        for r in rules().filter(|r| r.scope == Scope::Common) {
            if r.kind == Kind::Path {
                good.0.insert(r.name.into(), "/tmp/x".into());
            }
        }
        assert_eq!(check_scope(Scope::Common, &good), Ok(()));
        let mut bad = Map::default();
        bad.0.insert("TF_EXPLAIN".into(), "2".into());
        assert_eq!(check_scope(Scope::Common, &bad), Err(Error));
        // the device flag wins over a malformed setting
        assert_eq!(device(Some(3), Some("x")), Ok(3));
        assert_eq!(parallel(Some("auto"), None), Ok(Some("auto")));
    }

    /// The startup refusal names the first malformed value of a checked
    /// scope only, honors the flags that silence a row, and masks aliases
    /// (environment.zig:517).
    #[test]
    fn the_startup_refusal_reads_the_checked_scopes() {
        use crate::environment_flags::Flags;
        struct Map(std::collections::HashMap<String, String>);
        impl ReadEnvironment for Map {
            fn get(&self, name: &str) -> Option<String> {
                self.0.get(name).cloned()
            }
        }
        let bad = || {
            let mut m = Map(Default::default());
            m.0.insert("TF_Q27_QK".into(), "2".into());
            m
        };
        // the metal scope is not checked unless its switch is on
        assert_eq!(refusal(&bad(), Flags::default()), None);
        let metal = Flags {
            metal: true,
            ..Flags::default()
        };
        let text = refusal(&bad(), metal).unwrap();
        assert!(text.contains("TF_Q27_QK"), "{text}");
        let cuda = Flags {
            cuda: true,
            ..Flags::default()
        };
        // a carveout turns its sub-rows on within the CUDA scope
        let mut m = Map(Default::default());
        m.0.insert("TF_CUDA_CARVEOUT_MIB".into(), "x".into());
        assert_eq!(refusal(&m, cuda), None);
        m.0.insert("TF_CUDA_CARVEOUT".into(), "1".into());
        assert!(refusal(&m, cuda).is_some());
        // the device flag silences the device row
        let mut m = Map(Default::default());
        m.0.insert("TF_CUDA_DEVICE".into(), "x".into());
        assert!(refusal(&m, cuda).is_some());
        assert_eq!(
            refusal(
                &m,
                Flags {
                    device: Some(1),
                    ..cuda
                }
            ),
            None
        );
        // a trees-off switch masks the draft-nodes row
        let mut m = Map(Default::default());
        m.0.insert("TF_DRAFT_NODES".into(), "x".into());
        assert!(refusal(&m, cuda).is_some());
        m.0.insert("TF_NO_TREES".into(), "1".into());
        assert_eq!(refusal(&m, cuda), None);
        // an alias is masked by its canonical name
        let alias = rules().find(|r| r.alias_of.is_some()).unwrap();
        let mut m = Map(Default::default());
        m.0.insert(alias.name.into(), "x".into());
        let scope = Flags {
            dsv41: true,
            ..Flags::default()
        };
        assert!(refusal(&m, scope).is_some());
        m.0.insert(alias.alias_of.unwrap().into(), "1".into());
        assert_eq!(refusal(&m, scope), None);
    }

    struct Fixture {
        name: &'static str,
        raw: Option<&'static str>,
    }

    impl ReadEnvironment for Fixture {
        fn get(&self, name: &str) -> Option<String> {
            (name == self.name)
                .then(|| self.raw.map(str::to_string))
                .flatten()
        }
    }

    struct BadGraph;

    impl ReadEnvironment for BadGraph {
        fn get(&self, name: &str) -> Option<String> {
            (name == "TF_DSV41_GRAPHS_MAX").then(|| "mistyped".to_string())
        }
    }

    /// Upstream: `environment_deepseek_test.zig:14  test "DeepSeek runtime: a
    /// malformed graph count is refused before the loader needs resources"`.
    #[test]
    fn deepseek_runtime_a_malformed_graph_count_is_refused_before_resources() {
        let why = refusal(&BadGraph, crate::environment_flags::Flags { dsv41: true, ..Default::default() })
            .expect("refused");
        assert!(why.starts_with("TF_DSV41_GRAPHS_MAX="), "{why}");
        assert_eq!(check_scope(Scope::Dsv41, &BadGraph), Err(Error));
    }

    /// Upstream: `environment_deepseek_test.zig:27  test "DeepSeek runtime:
    /// every new declaration has a valid value and a named startup refusal"`.
    #[test]
    fn deepseek_runtime_every_declaration_has_a_valid_value_and_named_refusal() {
        let cases: &[(&str, &str)] = &[
        ("TF_DSV41_AOT_TRACE", "relative/path with space"),
        ("TF_DSV41_GRAMMAR_TOKENIZER", "relative/path with space"),
        ("TF_DSV41_ACCEPT_LOG", "relative/path with space"),
        ("TF_DSV41_PHASES_OUT", "relative/path with space"),
        ("TF_DSV41_PREPARED", "relative/path with space"),
        ("TF_DSV41_PROFILE", "relative/path with space"),
        ("TF_DSV41_TRACE_TOKENS", "relative/path with space"),
        ("TF_DSV41_CALIB_DIR", "relative/path with space"),
        ("TF_DSV41_CALIB_FILE", "relative/path with space"),
        ("TF_DSV41_SESSION_DISK", "relative/path with space"),
        ("TF_DSV41_PF_DENSE_TABLE", "relative/path with space"),
        ("TF_TP_KERNEL_IMAGE", "relative/path with space"),
        ("TF_DSV41_BRANCHES", "0"),
        ("TF_DSV41_BRANCHES_ROWS", "1"),
        ("TF_DSV41_BRANCHES_PRIO", "main"),
        ("TF_DSV41_DRAFT_GRAPHS", "0"),
        ("TF_DSV41_DRAFT_GRAPHS_MAX", "1"),
        ("TF_DSV41_GRAPH_FLOOR", "shed"),
        ("TF_DSV41_DRAFT_CHAIN", "1"),
        ("TF_DSV41_DRAFT_OVERLAP", "1"),
        ("TF_DSV41_DRAFT_CAPTURE", "1"),
        ("TF_DSV41_SAMP_BATCH", "1"),
        ("TF_DSV41_DRAFT_BATCH_PROJ", "0"),
        ("TF_DSV41_SLOT_DRAFT_GROUP", "1"),
        ("TF_DSV41_ENGRAM_GATE", "1"),
        ("TF_DSV41_ENGRAM_GATE_ROWS", "1"),
        ("TF_DSV41_ENGRAM_GATE_TIMEOUT_S", "1"),
        ("TF_DSV41_ENGRAM_WAIT_S", "1"),
        ("TF_DSV41_GRAPHS_MAX", "1"),
        ("TF_DSV41_GRAPH_BUCKET", "1"),
        ("TF_DSV41_GRAPH_BUCKET_GROW", "1"),
        ("TF_DSV41_GRAPH_ROWS_MAX", "1"),
        ("TF_DSV41_LIN2", "0"),
        ("TF_DSV41_LIN2_PF", "1"),
        ("TF_DSV41_LIN2_CLUSTER", "1"),
        ("TF_DSV41_LIN2_WK", "4"),
        ("TF_DSV41_L2PF", "0"),
        ("TF_DSV41_L2PF_ROWS", "1"),
        ("TF_DSV41_L2PF_MB", "1"),
        ("TF_DSV41_L2PF_CHUNK_KB", "1"),
        ("TF_DSV41_L2PF_PACE_GBPS", "1"),
        ("TF_DSV41_L2PF_PACE_CTAS", "1"),
        ("TF_DSV41_L2PF_DELAY_US", "1"),
        ("TF_DSV41_L2PF_SITES", "x,o,f"),
        ("TF_DSV41_L2PF_PACE_SITES", "x,f"),
        ("TF_DSV41_L2PF_AT", "before"),
        ("TF_DSV41_PROMPT_PROF", "1"),
        ("TF_DSV41_PHASES", "0"),
        ("TF_DSV41_PREPARED_WRITE", "1"),
        ("TF_DSV41_PREPARED_VERIFY", "1"),
        ("TF_DSV41_ROUND_GRAPH", "split"),
        ("TF_DSV41_ROUND_GRAPH_HEAD", "1"),
        ("TF_DSV41_SAMP_STATS", "split"),
        ("TF_DSV41_PIECES_FLOOR", "1"),
        ("TF_DSV41_SESSION_DISK_MIN", "1"),
        ("TF_DSV41_SESSION_RESIDENT", "1"),
        ("TF_DSV41_SESSION_RAM_MIB", "1"),
        ("TF_DSV41_SESSION_STAGING_MIB", "1"),
        ("TF_DSV41_SESSION_DISK_GIB", "1"),
        ("TF_DSV41_SESSION_RESIDENT_GIB", "1"),
        ("TF_DSV41_ENGRAM_WARM", "1"),
        ("TF_DSV41_STALL_EXIT_S", "1"),
        ("TF_DSV41_GM_GU2", "1"),
        ("TF_DSV41_PF_4K", "1"),
        ("TF_DSV41_PF_4K_MEMORY_OK", "1"),
        ("TF_DSV41_PF_OVERLAP_SITE", "1"),
        ("TF_DSV41_PF_TBO", "1"),
        ("TF_DSV41_INDEX_BOUND", "1"),
        ("TF_DSV41_X3LD_EPI", "1"),
        ("TF_DSV41_PF_DENSE", "off"),
        ("TF_DSV41_GM_V2", "0"),
        ("TF_DSV41_PF_DENSE_CFG", "7,1024"),
        ("TF_DSV41_PF_OVERLAP", "1"),
        ("TF_DSV41_MHC_SITE_ROWS", "256"),
        ("TF_DSV41_PF_TBO_GM_SMS", "8"),
        ("TF_DSV41_STREAM_RB", "0"),
        ("TF_DSV41_MHC_PFDEC", "1"),
        ("TF_DSV41_PREFILL", "full"),
        ("TF_DSV41_PROMPT_TAIL", "verify"),
        ("TF_DSV41_MHC_DEFER_AT", "0"),
        ("TF_DSV41_MHC_DEFER_AT_ROWS", "1"),
        ("TF_DSV41_ATTN_SPLIT", "1"),
        ("TF_DSV41_ATTN_ROPE", "1"),
        ("TF_DSV41_MHC_TAIL", "1"),
        ("TF_DSV41_MOE_BF16", "1"),
        ("TF_DSV41_PRUNE_KIT", "1"),
        ("TF_DSV41_RG_PRUNE", "1"),
        ("TF_DSV41_RMS_FOLD", "1"),
        ("TF_DSV41_CALIB", "cached"),
        ("TF_DSV41_CALIB_SHAPE", "raw"),
        ("TF_DSV41_CALIB_STAT", "median"),
        ("TF_DSV41_CALIB_REPS", "1"),
        ("TF_DSV41_CALIB_WARM", "1"),
        ("TF_DSV41_CALIB_RECHECK", "1"),
        ("TF_DSV41_CALIB_CYCLE", "1"),
        ("TF_DSV41_CALIB_DEEP_REPS", "1"),
        ("TF_DSV41_CODE_ACCEPT", "1"),
        ("TF_DSV41_DRAFT_SKIP", "1"),
        ("TF_DSV41_SPEC_DRAFT", "1"),
        ("TF_DSV41_SPEC_NUCLEUS", "1"),
        ("TF_DSV41_DEPTH", "cost"),
        ("TF_DSV41_DRAFT_DEPTH", "1"),
        ("TF_DSV41_DEPTH_JOINT", "0"),
        ("TF_DSV41_DEPTH_FAIR", "1"),
        ("TF_DSV41_DEPTH_HOST_MS", "1"),
        ("TF_DSV41_DRAFT_PLAIN_STREAMS", "1"),
        ("TF_DSV41_LOOKUP_MIN", "1"),
        ("TF_DSV41_MAX_ROWS", "2"),
        ("TF_DSV41_TREE", "0"),
        ("TF_DSV41_TREE_DUP_MS", "1"),
        ("TF_DSV41_TREE_ROWS", "1"),
        ("TF_DSV41_TREE_PC", "0"),
        ("TF_DSV41_POST_BOOT_GIB", "1"),
        ("TF_DSV41_BOOT_GROWTH_GIB", "1"),
        ("TF_DSV41_SERVE_DIP_GIB", "1"),
        ("TF_DSV41_BOOT_MEASURED", "auto"),
        ("TF_DSV41_KV_SPLIT_COMPACT", "0"),
        ("TF_DSV41_PREFILL_CHUNK", "32"),
        ];
        for &(name, raw) in cases {
            assert_eq!(Scope::Dsv41, rule(name).scope, "{name}");
            assert!(parse(name, Some(raw)).unwrap_or_else(|_| panic!("{name}={raw}")).is_some(), "{name}={raw}");
            let bad = if rule(name).kind == Kind::Path { "bad\npath" } else { "invalid" };
            let fx = Fixture { name, raw: Some(bad) };
            let other = crate::environment_flags::Flags {
                cuda: true,
                metal: true,
                xpu: true,
                slide: true,
                hooks: true,
                glm: true,
                flashnext: true,
                ..Default::default()
            };
            assert_eq!(refusal(&fx, other), None, "{name}");
            if rule(name).word_fallback.is_some() {
                assert_eq!(parse(name, Some(bad)), Ok(Some(0)), "{name}");
                continue;
            }
            assert_eq!(check_scope(Scope::Dsv41, &fx), Err(Error), "{name}");
            let why = refusal(
                &fx,
                crate::environment_flags::Flags { dsv41: true, ..Default::default() },
            )
            .expect("refused");
            assert!(why.starts_with(name), "{name}: {why}");
        }
    }

    /// Upstream: `environment_deepseek_test.zig:164  test "DeepSeek runtime:
    /// legacy aliases, sets, case and pair grammar retain accepted forms"`.
    #[test]
    fn deepseek_runtime_legacy_aliases_sets_case_and_pair_grammar() {
        for &(suffix, raw, want) in &[
            ("BRANCHES", "StReAmS", 1u64),
            ("BRANCHES", "e4", 0),
            ("LIN2", "LaNeS", 2),
            ("LIN2", "LINEAR", 3),
            ("DRAFT_GRAPHS", "device", 2),
            ("DRAFT_BATCH_PROJ", "check", 2),
            ("ROUND_GRAPH", "split, gate", 3),
            ("ROUND_GRAPH", "gate,gate", 2),
            ("L2PF_SITES", "X, o, f", 7),
            ("L2PF_SITES", "x,x,x", 1),
            ("L2PF_AT", ",BEFORE,", 1),
            ("KV_SPLIT_COMPACT", "YES", 1),
            ("KV_SPLIT_COMPACT", "FORCE", 2),
        ] {
            let name = format!("TF_DSV41_{suffix}");
            assert_eq!(value::<u64>(&name, Some(raw), 99), Ok(want), "{name}={raw}");
        }
        assert_eq!(pair("TF_DSV41_PF_DENSE_CFG", Some(",0,")), Ok(Some([0, 8])));
        assert_eq!(pair("TF_DSV41_PF_DENSE_CFG", Some(" 7, 1024 ")), Ok(Some([7, 1024])));
        for raw in ["8", "0,0", "0,1025", "0,1,2", "bad"] {
            assert_eq!(pair("TF_DSV41_PF_DENSE_CFG", Some(raw)), Err(Error), "{raw}");
        }
        for suffix in ["CODE_ACCEPT", "DRAFT_SKIP", "SPEC_DRAFT", "SPEC_NUCLEUS"] {
            let name = format!("TF_DSV41_{suffix}");
            assert_eq!(value::<bool>(&name, Some("TRUE"), false), Ok(true));
            assert_eq!(value::<bool>(&name, Some("Off"), true), Ok(false));
            for raw in ["yes", "no", "bad"] {
                assert_eq!(parse(&name, Some(raw)), Err(Error), "{name}={raw}");
            }
        }
    }

    /// Upstream: `environment_deepseek_test.zig:191  test "DeepSeek runtime:
    /// bounds and tool controls never leak into common startup"`.
    #[test]
    fn deepseek_runtime_bounds_and_tool_controls_do_not_leak_into_common() {
        for &(name, raw) in &[
            ("TF_DSV41_MHC_SITE_ROWS", "257"),
            ("TF_DSV41_PF_TBO_GM_SMS", "7"),
            ("TF_DSV41_GRAPH_BUCKET_GROW", "0.5"),
            ("TF_DSV41_GRAPH_BUCKET_GROW", "17"),
            ("TF_DSV41_MAX_ROWS", "17"),
            ("TF_DSV41_TREE", "1"),
            ("TF_DSV41_DRAFT_DEPTH", "16"),
            ("TF_DSV41_STALL_EXIT_S", "18446744074"),
        ] {
            assert_eq!(parse(name, Some(raw)), Err(Error), "{name}={raw}");
        }
        for name in [
            "COUNT",
            "FN_LAYERS",
            "TF_TP_WORLD",
            "TF_TP_RANK",
            "HOME",
            "TF_DSV41_SESSION_SLOTS_TURNS",
        ] {
            for r in rules() {
                assert_ne!(name, r.name);
            }
        }
        assert_eq!(parse("TF_DSV41_MHC_SITE_ROWS", Some("0")), Ok(Some(0)));
        assert_eq!(parse("TF_DSV41_PF_TBO_GM_SMS", Some("0")), Ok(Some(0)));
        assert_eq!(parse("TF_DSV41_L2PF_ROWS", Some("0")), Ok(Some(0)));
        assert_eq!(
            parse("TF_DSV41_GRAPH_ROWS_MAX", Some("18446744073709551615")),
            Ok(Some(u64::MAX))
        );
    }

    /// Upstream: `environment_inkling2_test.zig:17  test "environment: Inkling 2
    /// Mini Metal EXL3 registers 22 metal-scoped rules with strict refusals"`.
    #[test]
    fn inkling2_metal_exl3_registers_22_metal_scoped_rules_with_strict_refusals() {
        let ink = crate::environment_rules::inkling2_rules();
        assert_eq!(22, ink.len());
        for r in ink {
            assert_eq!(Scope::Metal, r.scope);
            assert_eq!(parse(r.name, None), Ok(None));
            let bad: &[&str] = if r.kind == Kind::Path {
                &["key\nfile", "key\x1b[2Kfile", "\x7f"]
            } else if is_real(r.kind) {
                &["typo", "nan", "-inf", "1\nwrong"]
            } else {
                &["typo", "-1", "18446744073709551616", "1\nwrong"]
            };
            for raw in bad {
                assert_eq!(parse(r.name, Some(raw)), Err(Error), "{}={raw}", r.name);
                assert_eq!(
                    refusal(
                        &Fixture { name: r.name, raw: Some(raw) },
                        crate::environment_flags::Flags::default()
                    ),
                    None
                );
                let why = refusal(
                    &Fixture { name: r.name, raw: Some(raw) },
                    crate::environment_flags::Flags { metal: true, ..Default::default() },
                )
                .expect("refused");
                assert!(why.contains(r.name), "{why}");
                assert!(why.contains(r.forms), "{why}");
                assert!(why.bytes().all(|b| (0x20..=0x7e).contains(&b)), "{why}");
            }
            assert_eq!(
                refusal(
                    &Fixture { name: r.name, raw: None },
                    crate::environment_flags::Flags { metal: true, ..Default::default() }
                ),
                None
            );
        }
    }

    /// Upstream: `environment_inkling2_test.zig:42  test "environment: Inkling 2
    /// Mini flag switches accept 0 or 1 and reject invalid values"`.
    #[test]
    fn inkling2_metal_flag_switches_accept_zero_or_one() {
        for name in [
            "TF_EXL3_DISP",
            "TF_INK_AUTO_DRAFTER",
            "TF_INK_DF2_CHANCES",
            "TF_INK_DF2_CONF_LOG",
            "TF_INK_DF2_GUMBEL_COUPLE",
            "TF_INK_DF2_TREE",
            "TF_INK_DRAFT_CONF",
            "TF_INK_DRAFT_CONF_LOG",
            "TF_INK_FAST_PROFILE",
            "TF_INK_STAGE_MS",
            "TF_INK_STAGE_MS_PREFILL",
            "TF_INK_TAIL_HASH",
        ] {
            for raw in [None, Some(""), Some(" \t")] {
                assert_eq!(value::<bool>(name, raw, false), Ok(false), "{name}={raw:?}");
            }
            assert_eq!(value::<bool>(name, Some("1"), false), Ok(true));
            assert_eq!(value::<bool>(name, Some("0"), false), Ok(false));
            for raw in ["2", "yes", "on", "-1"] {
                assert_eq!(value::<bool>(name, Some(raw), false), Err(Error), "{name}={raw}");
            }
        }
        for raw in [None, Some(""), Some(" \t"), Some("1")] {
            assert_eq!(value::<bool>("TF_INK_FAST_PROFILE", raw, true), Ok(true));
        }
        assert_eq!(value::<bool>("TF_INK_FAST_PROFILE", Some("0"), true), Ok(false));
    }

    /// Upstream: `environment_inkling2_test.zig:68  test "environment: Inkling 2
    /// Mini drafter numeric, word and path controls parse cleanly"`.
    #[test]
    fn inkling2_metal_drafter_controls_parse_cleanly() {
        for raw in [None, Some(""), Some(" \t")] {
            assert_eq!(value::<u32>("TF_INK_DF2_TREE_BUDGET", raw, 8), Ok(8));
        }
        for v in [2u32, 6, 8, 12, 16] {
            let raw = v.to_string();
            assert_eq!(value::<u32>("TF_INK_DF2_TREE_BUDGET", Some(&raw), 8), Ok(v));
        }
        for raw in ["0", "1", "17", "-1", "yes"] {
            assert_eq!(value::<u32>("TF_INK_DF2_TREE_BUDGET", Some(raw), 8), Err(Error));
        }
        assert!((value::<f64>("TF_INK_DF2_TREE_SLOPE", None, 0.85).expect("default") - 0.85).abs() < 1e-9);
        assert!((value::<f64>("TF_INK_DF2_TREE_SLOPE", Some("1.25"), 0.85).expect("set") - 1.25).abs() < 1e-9);
        for raw in ["0", "-0.5", "4.5", "nan"] {
            assert_eq!(value::<f64>("TF_INK_DF2_TREE_SLOPE", Some(raw), 0.85), Err(Error));
        }
        assert!((value::<f64>("TF_INK_DF2_GUMBEL_ALPHA", None, 0.85).expect("default") - 0.85).abs() < 1e-9);
        assert!((value::<f64>("TF_INK_DF2_GUMBEL_ALPHA", Some("0.7"), 0.85).expect("set") - 0.7).abs() < 1e-9);
        for raw in ["0", "-0.5", "2.5", "nan"] {
            assert_eq!(value::<f64>("TF_INK_DF2_GUMBEL_ALPHA", Some(raw), 0.85), Err(Error));
        }
        for name in ["TF_INK_DF2_FLOOR", "TF_INK_DRAFT_FLOOR"] {
            assert!((value::<f64>(name, Some("0.4"), 0.0).expect("floor") - 0.4).abs() < 1e-9);
            for raw in ["-0.1", "1.1", "nan"] {
                assert_eq!(value::<f64>(name, Some(raw), 0.0), Err(Error));
            }
        }
        assert_eq!(value::<u32>("TF_INK_DRAFT_MAX_LANES", Some("12"), 0), Ok(12));
        assert_eq!(value::<u32>("TF_INK_SHARED_DRAFTS", Some("7"), 3), Ok(7));
        assert_eq!(parse("TF_INK_DRAFTER", Some("dspark")), Ok(Some(0)));
        assert_eq!(parse("TF_INK_DRAFTER", Some("dflash2")), Ok(Some(1)));
        assert_eq!(parse("TF_INK_DRAFTER", Some("other")), Err(Error));
        assert_eq!(path("TF_INK_DF2_VOCAB", Some("/tmp/vocab.u32")), Ok(Some("/tmp/vocab.u32")));
        assert_eq!(path("TF_INK_DF2_VOCAB", Some("/tmp/bad\npath")), Err(Error));
    }

}
