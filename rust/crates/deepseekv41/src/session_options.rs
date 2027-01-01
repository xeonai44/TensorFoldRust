//! Session-store options, their store policy mapping and the host reader of
//! `TF_DSV41_SESSION*` settings.
//!
//! Upstream: `zig/src/families/deepseek_v41/sessions_gpu.zig:25` `Options`,
//! `:43` `flag`, `:48` `policy`, `:52` the default options walk and `:61`
//! `optionsFromEnv`; the env reader rows are exercised by
//! `env_startup_test.zig:97` (`lookup and session readers preserve
//! exact-empty defaults`) and `:262` (`context, slots, pool and layers read
//! blank as unset and refuse bad text by name`).
//!
//! Labelled adaptations:
//! - The reader takes an injectable getter (`options_from_get`) so tests
//!   never mutate process globals; `options_from_env` calls it over the
//!   process environment.
//! - `Options.disk` is an owned `Option<String>` (upstream borrows the read
//!   path); the path rule still trims and refuses control characters through
//!   `core::environment_read::path`.
//! - Zig's `@intFromFloat(v * (1 << 30))` and `v << 20` are converted with
//!   explicit range checks returning `Error::InvalidEnvironment` instead of
//!   trapping; valid registry values produce identical results.
//! - [`policy`] fills the shared `session_store::Policy` fields the Zig
//!   literal names (the extra Rust fields keep their `Default` values:
//!   `park_prefixes = false`, `async_io = false`).
//! - The device `Sessions` owner, `Shape`/`Piece` consumers, CUDA upload /
//!   restore / store wiring remain runtime gaps.

use tensorfold_core::environment_read;
use tensorfold_core::session_store::Policy;

/// `sessions_gpu.zig:25  pub const Options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// TF_DSV41_SESSIONS (default 1)
    pub enabled: bool,
    pub disk: Option<String>,
    pub disk_budget: u64,
    pub disk_min_tokens: u64,
    /// TF_DSV41_SESSION_RESIDENT / _RESIDENT_GIB: idle chats and bytes kept in
    /// RAM (None: unlimited; 0: none idle)
    pub resident: Option<u32>,
    pub resident_bytes: Option<u64>,
    /// TF_DSV41_SESSION_RAM_MIB (default 256)
    pub ram_bytes: u64,
    pub staging_mib: u32,
    pub skip_covered: bool,
    pub delta: bool,
    /// TF_DSV41_SESSION_SLOTS=1: the store with several live slots too
    /// (default off)
    pub several: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self::defaults()
    }
}

impl Options {
    /// Upstream's `Options{}` defaults (`sessions_gpu.zig:25`-`:41`).
    #[must_use]
    pub fn defaults() -> Options {
        Options {
            enabled: true,
            disk: None,
            disk_budget: 64 << 30,
            disk_min_tokens: 1024,
            resident: None,
            resident_bytes: None,
            ram_bytes: 256 << 20,
            staging_mib: 128,
            skip_covered: false,
            delta: false,
            several: false,
        }
    }
}

/// Why reading the session options failed (upstream's inferred error set,
/// here only the shared environment refusal).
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

impl From<tensorfold_core::environment::Error> for Error {
    fn from(_: tensorfold_core::environment::Error) -> Self {
        Error::InvalidEnvironment
    }
}

/// Reads one setting; `None` when unset (the environment in `get`, a fixture
/// in tests).
pub type Get<'a> = dyn Fn(&str) -> Option<String> + 'a;

/// `sessions_gpu.zig:48  fn policy`: the store's policy from the family's
/// options: an unset residency stays unlimited, as `sessions.Policy` reads
/// null.
#[must_use]
pub fn policy(o: &Options) -> Policy {
    Policy {
        ram_bytes: o.ram_bytes,
        chats: o.resident,
        resident_bytes: o.resident_bytes,
        skip_covered: o.skip_covered,
        delta: o.delta,
        ..Policy::default()
    }
}

/// `sessions_gpu.zig:43  fn flag`: a switch defaulting off.
fn flag(get: &Get<'_>, name: &str) -> Result<bool, Error> {
    Ok(environment_read::value::<bool>(
        name,
        get(name).as_deref(),
        false,
    )?)
}

/// `sessions_gpu.zig:61  pub fn optionsFromEnv` over an injected environment.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed or out-of-range setting.
pub fn options_from_get(get: &Get<'_>) -> Result<Options, Error> {
    let mut o = Options::defaults();
    o.enabled = environment_read::value::<bool>(
        "TF_DSV41_SESSIONS",
        get("TF_DSV41_SESSIONS").as_deref(),
        o.enabled,
    )?;
    let disk_raw = get("TF_DSV41_SESSION_DISK");
    o.disk =
        environment_read::path("TF_DSV41_SESSION_DISK", disk_raw.as_deref())?.map(str::to_owned);
    if let Some(v) = environment_read::value::<Option<f64>>(
        "TF_DSV41_SESSION_DISK_GIB",
        get("TF_DSV41_SESSION_DISK_GIB").as_deref(),
        None,
    )? {
        o.disk_budget = gib_to_bytes(v)?;
    }
    o.disk_min_tokens = environment_read::value::<u64>(
        "TF_DSV41_SESSION_DISK_MIN",
        get("TF_DSV41_SESSION_DISK_MIN").as_deref(),
        o.disk_min_tokens,
    )?;
    o.resident = environment_read::value::<Option<u32>>(
        "TF_DSV41_SESSION_RESIDENT",
        get("TF_DSV41_SESSION_RESIDENT").as_deref(),
        o.resident,
    )?;
    if let Some(v) = environment_read::value::<Option<f64>>(
        "TF_DSV41_SESSION_RESIDENT_GIB",
        get("TF_DSV41_SESSION_RESIDENT_GIB").as_deref(),
        None,
    )? {
        o.resident_bytes = Some(gib_to_bytes(v)?);
    }
    if let Some(v) = environment_read::value::<Option<u64>>(
        "TF_DSV41_SESSION_RAM_MIB",
        get("TF_DSV41_SESSION_RAM_MIB").as_deref(),
        None,
    )? {
        o.ram_bytes = v.checked_mul(1 << 20).ok_or(Error::InvalidEnvironment)?;
    }
    o.staging_mib = environment_read::value::<u32>(
        "TF_DSV41_SESSION_STAGING_MIB",
        get("TF_DSV41_SESSION_STAGING_MIB").as_deref(),
        o.staging_mib,
    )?;
    o.skip_covered = flag(get, "TF_DSV41_SESSION_SKIP_COVERED")?;
    o.delta = flag(get, "TF_DSV41_SESSION_DELTA")?;
    o.several = flag(get, "TF_DSV41_SESSION_SLOTS")?;
    Ok(o)
}

/// Zig's `@intFromFloat(v * (1 << 30))` with an explicit finite/nonnegative
/// range guard (the registry already limits the value to 17179869183 GiB).
fn gib_to_bytes(v: f64) -> Result<u64, Error> {
    let bytes = v * f64::from(1u32 << 30);
    if !v.is_finite() || v < 0.0 || !bytes.is_finite() || bytes > u64::MAX as f64 {
        return Err(Error::InvalidEnvironment);
    }
    Ok(bytes as u64)
}

/// `sessions_gpu.zig:61  pub fn optionsFromEnv` over the process environment.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed or out-of-range setting.
pub fn options_from_env() -> Result<Options, Error> {
    let get = |name: &str| std::env::var(name).ok();
    options_from_get(&get)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env_table(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| map.get(name).cloned()
    }

    /// Mirrors `sessions_gpu.zig:52  test "the default session options keep
    /// idle chats unlimited; an explicit 0 keeps none"`.
    #[test]
    fn default_session_options_keep_idle_chats_unlimited_and_zero_keeps_none() {
        let unset = policy(&Options::defaults());
        assert_eq!(unset.chats, None);
        assert_eq!(unset.resident_bytes, None);
        let zero = policy(&Options {
            resident: Some(0),
            resident_bytes: Some(0),
            ..Options::defaults()
        });
        assert_eq!(zero.chats, Some(0));
        assert_eq!(zero.resident_bytes, Some(0));
    }

    /// Port-added: the option defaults and policy mapping carry every
    /// `sessions_gpu.zig:25` field, including the explicit bools beating the
    /// shared `Policy::default` values.
    #[test]
    fn option_defaults_and_policy_fields_match_upstream() {
        let o = options_from_get(&env_table(&[])).unwrap();
        assert_eq!(
            o,
            Options {
                enabled: true,
                disk: None,
                disk_budget: 64 << 30,
                disk_min_tokens: 1024,
                resident: None,
                resident_bytes: None,
                ram_bytes: 256 << 20,
                staging_mib: 128,
                skip_covered: false,
                delta: false,
                several: false,
            }
        );
        let p = policy(&o);
        assert_eq!(p.ram_bytes, 256 << 20);
        assert_eq!(p.chats, None);
        assert_eq!(p.resident_bytes, None);
        assert!(!p.skip_covered);
        assert!(!p.delta);
        assert!(!p.park_prefixes);
        assert!(!p.async_io);
    }

    /// Port-added: every `optionsFromEnv` row (`sessions_gpu.zig:61`-`:75`)
    /// over the injectable getter, including the env_startup_test session
    /// reader rows (`env_startup_test.zig:97`, `:262`).
    #[test]
    fn options_from_get_reads_every_session_setting() {
        let g = env_table(&[
            ("TF_DSV41_SESSIONS", "0"),
            ("TF_DSV41_SESSION_DISK", " /var/tmp/tf-sessions "),
            ("TF_DSV41_SESSION_DISK_GIB", "1.5"),
            ("TF_DSV41_SESSION_DISK_MIN", "2048"),
            ("TF_DSV41_SESSION_RESIDENT", "3"),
            ("TF_DSV41_SESSION_RESIDENT_GIB", "2"),
            ("TF_DSV41_SESSION_RAM_MIB", "512"),
            ("TF_DSV41_SESSION_STAGING_MIB", "64"),
            ("TF_DSV41_SESSION_SKIP_COVERED", "1"),
            ("TF_DSV41_SESSION_DELTA", "1"),
            ("TF_DSV41_SESSION_SLOTS", "1"),
        ]);
        let o = options_from_get(&g).unwrap();
        assert!(!o.enabled);
        assert_eq!(o.disk.as_deref(), Some("/var/tmp/tf-sessions"));
        assert_eq!(o.disk_budget, 3 << 29);
        assert_eq!(o.disk_min_tokens, 2048);
        assert_eq!(o.resident, Some(3));
        assert_eq!(o.resident_bytes, Some(2 << 30));
        assert_eq!(o.ram_bytes, 512 << 20);
        assert_eq!(o.staging_mib, 64);
        assert!(o.skip_covered && o.delta && o.several);
        let p = policy(&o);
        assert_eq!(p.ram_bytes, 512 << 20);
        assert_eq!(p.chats, Some(3));
        assert_eq!(p.resident_bytes, Some(2 << 30));
        assert!(p.skip_covered && p.delta);
        // explicit zero is preserved, not read as unset
        let zero = options_from_get(&env_table(&[
            ("TF_DSV41_SESSION_RESIDENT", "0"),
            ("TF_DSV41_SESSION_RESIDENT_GIB", "0"),
        ]))
        .unwrap();
        assert_eq!(zero.resident, Some(0));
        assert_eq!(zero.resident_bytes, Some(0));
        // empty defaults for the three exact-empty rows (`env_startup_test.zig:97`)
        let defaults = Options::defaults();
        let empty = options_from_get(&env_table(&[
            ("TF_DSV41_SESSION_DISK_GIB", ""),
            ("TF_DSV41_SESSION_DISK_MIN", ""),
            ("TF_DSV41_SESSION_RAM_MIB", ""),
        ]))
        .unwrap();
        assert_eq!(empty.disk_budget, defaults.disk_budget);
        assert_eq!(empty.disk_min_tokens, defaults.disk_min_tokens);
        assert_eq!(empty.ram_bytes, defaults.ram_bytes);
    }

    /// Port-added: malformed and whitespace-only values keep the shared
    /// refusals by name (`env_startup_test.zig:109`, `:262`), and the safe
    /// range guards refuse values Zig's float casts would trap on.
    #[test]
    fn options_from_get_refuses_malformed_and_blank_session_rows() {
        for name in [
            "TF_DSV41_SESSION_DISK_GIB",
            "TF_DSV41_SESSION_DISK_MIN",
            "TF_DSV41_SESSION_RAM_MIB",
        ] {
            assert_eq!(
                options_from_get(&env_table(&[(name, " ")])),
                Err(Error::InvalidEnvironment),
                "{name}"
            );
            assert_eq!(
                options_from_get(&env_table(&[(name, "bad")])),
                Err(Error::InvalidEnvironment),
                "{name}"
            );
        }
        for name in [
            "TF_DSV41_SESSION_RESIDENT",
            "TF_DSV41_SESSION_RESIDENT_GIB",
            "TF_DSV41_SESSION_STAGING_MIB",
        ] {
            assert_eq!(
                options_from_get(&env_table(&[(name, " ")])),
                Err(Error::InvalidEnvironment),
                "{name}"
            );
        }
        // flag rows accept the permitted blank (default off, SESSIONS default
        // on) and refuse malformed text
        for (name, default) in [
            ("TF_DSV41_SESSIONS", true),
            ("TF_DSV41_SESSION_SKIP_COVERED", false),
            ("TF_DSV41_SESSION_DELTA", false),
            ("TF_DSV41_SESSION_SLOTS", false),
        ] {
            let blank = options_from_get(&env_table(&[(name, " ")])).unwrap();
            let value = match name {
                "TF_DSV41_SESSIONS" => blank.enabled,
                "TF_DSV41_SESSION_SKIP_COVERED" => blank.skip_covered,
                "TF_DSV41_SESSION_DELTA" => blank.delta,
                _ => blank.several,
            };
            assert_eq!(value, default, "{name}");
            assert_eq!(
                options_from_get(&env_table(&[(name, "bad")])),
                Err(Error::InvalidEnvironment),
                "{name}"
            );
        }
        assert_eq!(
            options_from_get(&env_table(&[("TF_DSV41_SESSION_DISK", "bad\u{1}path")])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            options_from_get(&env_table(&[("TF_DSV41_SESSION_DISK_GIB", "-1")])),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            options_from_get(&env_table(&[(
                "TF_DSV41_SESSION_RAM_MIB",
                "18446744073709551615"
            )])),
            Err(Error::InvalidEnvironment)
        );
        // blank path / disabled switch rows that permit a blank legacy default
        let blank_disk = options_from_get(&env_table(&[("TF_DSV41_SESSION_DISK", "")])).unwrap();
        assert_eq!(blank_disk.disk, None);
    }
}
