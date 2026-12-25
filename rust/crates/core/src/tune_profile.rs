//! Versioned per-device autotuner profile schema, atomic persistence, path
//! sanitization, and env-var precedence.
//!
//! Port of `zig/src/core/tune_profile.zig` (288 lines). Allocator arguments
//! become owned [`String`]s, [`Vec`]s and [`PathBuf`]s; `std.Io` clock and
//! filesystem calls use [`std::time::SystemTime`] and [`std::fs`]. The
//! `atomic_file.replace` publication goes through the ported
//! [`crate::atomic_file`] module, so a reader sees the old profile or the new
//! one.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;

use crate::atomic_file;
use crate::tune_catalog::{self, OverrideValidationError};

/// Upstream: `tune_profile.zig:8  pub const current_schema_version`.
pub const CURRENT_SCHEMA_VERSION: u32 = 1;
const MAX_PROFILE_BYTES: usize = 256 * 1024;
const MAX_SEGMENT_LEN: usize = 128;

/// One tuned knob setting (`tune_profile.zig:13  Override`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Override {
    pub name: String,
    pub value: String,
}

impl Override {
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Override {
        Override {
            name: name.into(),
            value: value.into(),
        }
    }
}

/// One saved device profile (`tune_profile.zig:15  Profile`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Profile {
    pub schema_version: u32,
    pub device_fingerprint: String,
    pub checkpoint_id: String,
    pub binary_version: String,
    pub baseline_logit_sha256: String,
    pub exact_verified: bool,
    pub overrides: Vec<Override>,
    pub median_gain_pct: f64,
    pub measured_at_utc: String,
}

impl Profile {
    /// A profile with the current schema version and no overrides, for callers
    /// that fill the measured fields.
    #[allow(clippy::too_many_arguments)] // upstream's Profile shape
    pub fn new(
        device_fingerprint: impl Into<String>,
        checkpoint_id: impl Into<String>,
        binary_version: impl Into<String>,
        baseline_logit_sha256: impl Into<String>,
        exact_verified: bool,
        overrides: Vec<Override>,
        median_gain_pct: f64,
        measured_at_utc: impl Into<String>,
    ) -> Profile {
        Profile {
            schema_version: CURRENT_SCHEMA_VERSION,
            device_fingerprint: device_fingerprint.into(),
            checkpoint_id: checkpoint_id.into(),
            binary_version: binary_version.into(),
            baseline_logit_sha256: baseline_logit_sha256.into(),
            exact_verified,
            overrides,
            median_gain_pct,
            measured_at_utc: measured_at_utc.into(),
        }
    }
}

/// Why a profile document is refused (`tune_profile.zig:36  ParseError`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    OutOfMemory,
    MalformedJson,
    UnsupportedSchemaVersion,
    InvalidPathSegment,
    InvalidBaselineHash,
    InvalidMetric,
    DuplicateOverride,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ParseError::OutOfMemory => "OutOfMemory",
            ParseError::MalformedJson => "MalformedJson",
            ParseError::UnsupportedSchemaVersion => "UnsupportedSchemaVersion",
            ParseError::InvalidPathSegment => "InvalidPathSegment",
            ParseError::InvalidBaselineHash => "InvalidBaselineHash",
            ParseError::InvalidMetric => "InvalidMetric",
            ParseError::DuplicateOverride => "DuplicateOverride",
        })
    }
}

impl std::error::Error for ParseError {}

/// Why a profile fails exact verification
/// (`tune_profile.zig:43  VerifyError`): parse, catalog validation, or the
/// exactness gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyError {
    OutOfMemory,
    MalformedJson,
    UnsupportedSchemaVersion,
    InvalidPathSegment,
    InvalidBaselineHash,
    InvalidMetric,
    DuplicateOverride,
    UnknownKnob,
    OrderAffectingBlocked,
    InvalidCandidateValue,
    InvalidEnvironmentValue,
    NotExactVerified,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            VerifyError::OutOfMemory => "OutOfMemory",
            VerifyError::MalformedJson => "MalformedJson",
            VerifyError::UnsupportedSchemaVersion => "UnsupportedSchemaVersion",
            VerifyError::InvalidPathSegment => "InvalidPathSegment",
            VerifyError::InvalidBaselineHash => "InvalidBaselineHash",
            VerifyError::InvalidMetric => "InvalidMetric",
            VerifyError::DuplicateOverride => "DuplicateOverride",
            VerifyError::UnknownKnob => "UnknownKnob",
            VerifyError::OrderAffectingBlocked => "OrderAffectingBlocked",
            VerifyError::InvalidCandidateValue => "InvalidCandidateValue",
            VerifyError::InvalidEnvironmentValue => "InvalidEnvironmentValue",
            VerifyError::NotExactVerified => "NotExactVerified",
        })
    }
}

impl std::error::Error for VerifyError {}

impl From<ParseError> for VerifyError {
    fn from(e: ParseError) -> VerifyError {
        match e {
            ParseError::OutOfMemory => VerifyError::OutOfMemory,
            ParseError::MalformedJson => VerifyError::MalformedJson,
            ParseError::UnsupportedSchemaVersion => VerifyError::UnsupportedSchemaVersion,
            ParseError::InvalidPathSegment => VerifyError::InvalidPathSegment,
            ParseError::InvalidBaselineHash => VerifyError::InvalidBaselineHash,
            ParseError::InvalidMetric => VerifyError::InvalidMetric,
            ParseError::DuplicateOverride => VerifyError::DuplicateOverride,
        }
    }
}

impl From<OverrideValidationError> for VerifyError {
    fn from(e: OverrideValidationError) -> VerifyError {
        match e {
            OverrideValidationError::UnknownKnob => VerifyError::UnknownKnob,
            OverrideValidationError::OrderAffectingBlocked => VerifyError::OrderAffectingBlocked,
            OverrideValidationError::InvalidCandidateValue => VerifyError::InvalidCandidateValue,
            OverrideValidationError::InvalidEnvironmentValue => {
                VerifyError::InvalidEnvironmentValue
            }
        }
    }
}

/// Why a profile path is refused (`tune_profile.zig:77  tuneRootDir`,
/// `deviceDir`, `profilePath`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathError {
    InvalidHomePath,
    InvalidPathSegment,
}

impl fmt::Display for PathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PathError::InvalidHomePath => "InvalidHomePath",
            PathError::InvalidPathSegment => "InvalidPathSegment",
        })
    }
}

impl std::error::Error for PathError {}

/// Why saving, loading or removing a profile failed. The parse and path
/// variant names mirror the upstream error tags.
#[derive(Debug)]
pub enum ProfileError {
    Io(std::io::Error),
    StreamTooLong,
    InvalidHomePath,
    InvalidPathSegment,
    MalformedJson,
    UnsupportedSchemaVersion,
    InvalidBaselineHash,
    InvalidMetric,
    DuplicateOverride,
    Write(atomic_file::ShardWrite),
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProfileError::Io(e) => write!(f, "{e}"),
            ProfileError::StreamTooLong => f.write_str("StreamTooLong"),
            ProfileError::InvalidHomePath => f.write_str("InvalidHomePath"),
            ProfileError::InvalidPathSegment => f.write_str("InvalidPathSegment"),
            ProfileError::MalformedJson => f.write_str("MalformedJson"),
            ProfileError::UnsupportedSchemaVersion => f.write_str("UnsupportedSchemaVersion"),
            ProfileError::InvalidBaselineHash => f.write_str("InvalidBaselineHash"),
            ProfileError::InvalidMetric => f.write_str("InvalidMetric"),
            ProfileError::DuplicateOverride => f.write_str("DuplicateOverride"),
            ProfileError::Write(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ProfileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ProfileError::Io(e) => Some(e),
            ProfileError::Write(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ProfileError {
    fn from(e: std::io::Error) -> ProfileError {
        ProfileError::Io(e)
    }
}

impl From<PathError> for ProfileError {
    fn from(e: PathError) -> ProfileError {
        match e {
            PathError::InvalidHomePath => ProfileError::InvalidHomePath,
            PathError::InvalidPathSegment => ProfileError::InvalidPathSegment,
        }
    }
}

impl From<ParseError> for ProfileError {
    fn from(e: ParseError) -> ProfileError {
        match e {
            ParseError::OutOfMemory => ProfileError::Io(std::io::Error::other("OutOfMemory")),
            ParseError::MalformedJson => ProfileError::MalformedJson,
            ParseError::UnsupportedSchemaVersion => ProfileError::UnsupportedSchemaVersion,
            ParseError::InvalidPathSegment => ProfileError::InvalidPathSegment,
            ParseError::InvalidBaselineHash => ProfileError::InvalidBaselineHash,
            ParseError::InvalidMetric => ProfileError::InvalidMetric,
            ParseError::DuplicateOverride => ProfileError::DuplicateOverride,
        }
    }
}

impl From<atomic_file::ShardWrite> for ProfileError {
    fn from(e: atomic_file::ShardWrite) -> ProfileError {
        ProfileError::Write(e)
    }
}

/// Rejects empty, overly long, dot-traversal, separator, null-byte, or
/// non-identifier path segments (`tune_profile.zig:47  isSafeSegment`).
pub fn is_safe_segment(seg: &str) -> bool {
    if seg.is_empty() || seg.len() > MAX_SEGMENT_LEN {
        return false;
    }
    let bytes = seg.as_bytes();
    if bytes[0] == b'.' || seg.contains("..") {
        return false;
    }
    bytes
        .iter()
        .all(|ch| ch.is_ascii_alphanumeric() || *ch == b'.' || *ch == b'_' || *ch == b'-')
}

/// The lowercase hex spelling of a 32-byte digest
/// (`tune_profile.zig:57  formatSha256Hex`).
pub fn format_sha256_hex(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0xf)] as char);
    }
    out
}

/// Whether `text` is 64 hexadecimal characters
/// (`tune_profile.zig:62  isValidSha256Hex`).
pub fn is_valid_sha256_hex(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 64 && bytes.iter().all(u8::is_ascii_hexdigit)
}

/// The current UTC time as `YYYY-MM-DDTHH:MM:SSZ`
/// (`tune_profile.zig:68  formatUtcTimestamp`).
pub fn format_utc_timestamp() -> String {
    let secs = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(_) => 0,
    };
    utc_timestamp_from_secs(secs)
}

fn utc_timestamp_from_secs(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Howard Hinnant's civil-from-days: days since 1970-01-01 to (year, month,
/// day).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

/// `~/.tensorfold/tune` (`tune_profile.zig:77  tuneRootDir`).
///
/// # Errors
/// [`PathError::InvalidHomePath`] for an empty home or one holding a NUL.
pub fn tune_root_dir(home: &str) -> Result<PathBuf, PathError> {
    if home.is_empty() || home.contains('\0') {
        return Err(PathError::InvalidHomePath);
    }
    Ok(PathBuf::from(home).join(".tensorfold").join("tune"))
}

/// `~/.tensorfold/tune/<device_fingerprint>`
/// (`tune_profile.zig:82  deviceDir`).
///
/// # Errors
/// [`PathError::InvalidPathSegment`] for an unsafe fingerprint, or
/// [`PathError::InvalidHomePath`].
pub fn device_dir(home: &str, device_fingerprint: &str) -> Result<PathBuf, PathError> {
    if !is_safe_segment(device_fingerprint) {
        return Err(PathError::InvalidPathSegment);
    }
    let root = tune_root_dir(home)?;
    Ok(root.join(device_fingerprint))
}

/// Builds `~/.tensorfold/tune/<fingerprint>/<checkpoint_id>.json` after strict
/// path sanitization (`tune_profile.zig:91  profilePath`).
///
/// # Errors
/// [`PathError::InvalidPathSegment`] for an unsafe fingerprint or checkpoint
/// id, or [`PathError::InvalidHomePath`].
pub fn profile_path(
    home: &str,
    device_fingerprint: &str,
    checkpoint_id: &str,
) -> Result<PathBuf, PathError> {
    if !is_safe_segment(checkpoint_id) {
        return Err(PathError::InvalidPathSegment);
    }
    let dir = device_dir(home, device_fingerprint)?;
    Ok(dir.join(format!("{checkpoint_id}.json")))
}

/// Validates a profile's structure (`tune_profile.zig:102  validateStructure`).
///
/// # Errors
/// The matching [`ParseError`] variant.
pub fn validate_structure(profile: &Profile) -> Result<(), ParseError> {
    if profile.schema_version != CURRENT_SCHEMA_VERSION {
        return Err(ParseError::UnsupportedSchemaVersion);
    }
    if !is_safe_segment(&profile.device_fingerprint)
        || !is_safe_segment(&profile.checkpoint_id)
    {
        return Err(ParseError::InvalidPathSegment);
    }
    if profile.binary_version.is_empty() || profile.measured_at_utc.is_empty() {
        return Err(ParseError::MalformedJson);
    }
    if !is_valid_sha256_hex(&profile.baseline_logit_sha256) {
        return Err(ParseError::InvalidBaselineHash);
    }
    if !profile.median_gain_pct.is_finite() {
        return Err(ParseError::InvalidMetric);
    }
    for (i, ov) in profile.overrides.iter().enumerate() {
        if ov.name.is_empty() {
            return Err(ParseError::MalformedJson);
        }
        if profile.overrides[..i].iter().any(|prev| prev.name == ov.name) {
            return Err(ParseError::DuplicateOverride);
        }
    }
    Ok(())
}

/// Validates schema, exact-verification requirement, and every override
/// against `tune_catalog` and `environment.zig`
/// (`tune_profile.zig:117  verifyProfile`).
///
/// # Errors
/// The matching [`VerifyError`] variant.
pub fn verify_profile(profile: &Profile, require_exact: bool) -> Result<(), VerifyError> {
    validate_structure(profile)?;
    if require_exact && !profile.exact_verified {
        return Err(VerifyError::NotExactVerified);
    }
    for ov in &profile.overrides {
        tune_catalog::validate_override(&ov.name, &ov.value, !require_exact)?;
    }
    Ok(())
}

/// The profile as indented JSON (`tune_profile.zig:123  formatJson`).
///
/// # Errors
/// The structure's [`ParseError`]; a serialization error is reported as
/// [`ParseError::MalformedJson`].
pub fn format_json(profile: &Profile) -> Result<String, ParseError> {
    validate_structure(profile)?;
    serde_json::to_string_pretty(profile).map_err(|_| ParseError::MalformedJson)
}

fn get_string<'a>(obj: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(Value::as_str)
}

fn get_finite_float(obj: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    let v = obj.get(key)?;
    if !v.is_number() {
        return None;
    }
    let x = v.as_f64()?;
    x.is_finite().then_some(x)
}

fn parse_overrides(items: &[Value]) -> Result<Vec<Override>, ParseError> {
    let mut out: Vec<Override> = Vec::with_capacity(items.len());
    for item in items {
        let obj = item.as_object().ok_or(ParseError::MalformedJson)?;
        let name = get_string(obj, "name").ok_or(ParseError::MalformedJson)?;
        let value = get_string(obj, "value").ok_or(ParseError::MalformedJson)?;
        if name.is_empty() {
            return Err(ParseError::MalformedJson);
        }
        if out.iter().any(|prev| prev.name == name) {
            return Err(ParseError::DuplicateOverride);
        }
        out.push(Override::new(name, value));
    }
    Ok(out)
}

/// Parses and validates a profile document
/// (`tune_profile.zig:129  parseJson`).
///
/// # Errors
/// The matching [`ParseError`] variant, in upstream's check order.
pub fn parse_json(bytes: &[u8]) -> Result<Profile, ParseError> {
    let value: Value = serde_json::from_slice(bytes).map_err(|_| ParseError::MalformedJson)?;
    let obj = value.as_object().ok_or(ParseError::MalformedJson)?;
    let ver_v = obj
        .get("schema_version")
        .ok_or(ParseError::MalformedJson)?;
    if !ver_v.is_number() {
        return Err(ParseError::MalformedJson);
    }
    let ver = ver_v.as_i64().ok_or(ParseError::MalformedJson)?;
    if ver < 0 {
        return Err(ParseError::MalformedJson);
    }
    if ver != i64::from(CURRENT_SCHEMA_VERSION) {
        return Err(ParseError::UnsupportedSchemaVersion);
    }
    let fp_raw = get_string(obj, "device_fingerprint").ok_or(ParseError::MalformedJson)?;
    let ckpt_raw = get_string(obj, "checkpoint_id").ok_or(ParseError::MalformedJson)?;
    if !is_safe_segment(fp_raw) || !is_safe_segment(ckpt_raw) {
        return Err(ParseError::InvalidPathSegment);
    }
    let bin_raw = get_string(obj, "binary_version").ok_or(ParseError::MalformedJson)?;
    let utc_raw = get_string(obj, "measured_at_utc").ok_or(ParseError::MalformedJson)?;
    if bin_raw.is_empty() || utc_raw.is_empty() {
        return Err(ParseError::MalformedJson);
    }
    let sha_raw = get_string(obj, "baseline_logit_sha256").ok_or(ParseError::MalformedJson)?;
    if !is_valid_sha256_hex(sha_raw) {
        return Err(ParseError::InvalidBaselineHash);
    }
    let exact_v = obj
        .get("exact_verified")
        .ok_or(ParseError::MalformedJson)?;
    let exact = exact_v.as_bool().ok_or(ParseError::MalformedJson)?;
    let gain = get_finite_float(obj, "median_gain_pct").ok_or(ParseError::InvalidMetric)?;
    let ov_v = obj.get("overrides").ok_or(ParseError::MalformedJson)?;
    let items = ov_v.as_array().ok_or(ParseError::MalformedJson)?;
    let overrides = parse_overrides(items)?;
    Ok(Profile {
        schema_version: CURRENT_SCHEMA_VERSION,
        device_fingerprint: fp_raw.to_owned(),
        checkpoint_id: ckpt_raw.to_owned(),
        binary_version: bin_raw.to_owned(),
        baseline_logit_sha256: sha_raw.to_owned(),
        exact_verified: exact,
        overrides,
        median_gain_pct: gain,
        measured_at_utc: utc_raw.to_owned(),
    })
}

/// Writes `profile` to `path` atomically, creating parent directories
/// (`tune_profile.zig:200  saveAtPath`).
///
/// # Errors
/// A structure/serialization [`ParseError`], a directory or write failure, or
/// an atomic publication failure.
pub fn save_at_path(path: &Path, profile: &Profile) -> Result<(), ProfileError> {
    let encoded = format_json(profile).map_err(ProfileError::from)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(ProfileError::Io)?;
    }
    atomic_file::replace(path, &[encoded.as_bytes(), b"\n"]).map_err(ProfileError::from)
}

/// Saves `profile` at its computed user path
/// (`tune_profile.zig:207  save`).
///
/// # Errors
/// A path, structure, directory or write refusal.
pub fn save(home: &str, profile: &Profile) -> Result<(), ProfileError> {
    let path = profile_path(home, &profile.device_fingerprint, &profile.checkpoint_id)?;
    save_at_path(&path, profile)
}

/// Reads and parses a profile at `path`
/// (`tune_profile.zig:213  loadFromPath`).
///
/// # Errors
/// A read failure, [`ProfileError::StreamTooLong`] past 256 KiB, or a
/// [`ParseError`].
pub fn load_from_path(path: &Path) -> Result<Profile, ProfileError> {
    let file = File::open(path).map_err(ProfileError::Io)?;
    let mut bytes = Vec::new();
    file.take(MAX_PROFILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(ProfileError::Io)?;
    if bytes.len() > MAX_PROFILE_BYTES {
        return Err(ProfileError::StreamTooLong);
    }
    parse_json(&bytes).map_err(ProfileError::from)
}

/// Loads the profile for a device and checkpoint
/// (`tune_profile.zig:220  load`).
///
/// # Errors
/// A path, read, length or parse refusal.
pub fn load(
    home: &str,
    device_fingerprint: &str,
    checkpoint_id: &str,
) -> Result<Profile, ProfileError> {
    let path = profile_path(home, device_fingerprint, checkpoint_id)?;
    load_from_path(&path)
}

/// Removes one profile, returning whether a file was removed
/// (`tune_profile.zig:226  remove`).
///
/// # Errors
/// A path refusal or an unlink failure other than `NotFound`.
pub fn remove(
    home: &str,
    device_fingerprint: &str,
    checkpoint_id: &str,
) -> Result<bool, ProfileError> {
    let path = profile_path(home, device_fingerprint, checkpoint_id)?;
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(ProfileError::Io(e)),
    }
}

/// Removes a directory tree when present
/// (`tune_profile.zig:234  removeTreeIfPresent`).
///
/// # Errors
/// A scan or removal failure.
pub fn remove_tree_if_present(path: &Path) -> Result<bool, ProfileError> {
    match std::fs::read_dir(path) {
        Ok(entries) => {
            drop(entries);
            std::fs::remove_dir_all(path).map_err(ProfileError::Io)?;
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(ProfileError::Io(e)),
    }
}

/// Precedence rule: an explicit user environment variable always overrides any
/// tuned profile value (`tune_profile.zig:246  effectiveValue`).
pub fn effective_value<'a>(
    profile: &'a Profile,
    knob_name: &str,
    user_env_value: Option<&'a str>,
) -> Option<&'a str> {
    if let Some(explicit) = user_env_value {
        return Some(explicit);
    }
    if !profile.exact_verified {
        return None;
    }
    profile
        .overrides
        .iter()
        .find(|ov| ov.name == knob_name)
        .map(|ov| ov.value.as_str())
}

/// Merges profile overrides with explicit user overrides; user values win and
/// unverified profiles are ignored (`tune_profile.zig:255  resolveOverrides`).
pub fn resolve_overrides(profile: &Profile, user_overrides: &[Override]) -> Vec<Override> {
    let mut out: Vec<Override> = Vec::with_capacity(user_overrides.len() + profile.overrides.len());
    out.extend_from_slice(user_overrides);
    if profile.exact_verified {
        for pov in &profile.overrides {
            if !user_overrides.iter().any(|uov| uov.name == pov.name) {
                out.push(pov.clone());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tensorfold-tune-profile-{}-{tag}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sample_overrides() -> Vec<Override> {
        vec![
            Override::new("TF_CUDA_SCHED", "spin"),
            Override::new("TF_QWEN_PDL", "1"),
        ]
    }

    fn sample_profile(exact: bool) -> Profile {
        Profile::new(
            "sm120-dev0",
            "qwen35-27b",
            "1.4.0",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            exact,
            sample_overrides(),
            9.5,
            "2026-12-06T12:00:00Z",
        )
    }

    /// Upstream: `tune_test.zig:199  test "user environment variables always
    /// take precedence over tuned profile values"`.
    #[test]
    fn user_environment_variables_always_take_precedence_over_tuned_profile_values() {
        let prof = sample_profile(true);
        assert_eq!(
            effective_value(&prof, "TF_CUDA_SCHED", Some("yield")),
            Some("yield")
        );
        assert_eq!(
            effective_value(&prof, "TF_CUDA_SCHED", None),
            Some("spin")
        );
        assert_eq!(effective_value(&prof, "TF_GLM_GRAPHS", None), None);

        let user_ovs = [Override::new("TF_CUDA_SCHED", "blocking")];
        let merged = resolve_overrides(&prof, &user_ovs);
        assert_eq!(merged.len(), 2);
        assert!(
            merged
                .iter()
                .any(|ov| ov.name == "TF_CUDA_SCHED" && ov.value == "blocking")
        );
        assert!(
            merged
                .iter()
                .any(|ov| ov.name == "TF_QWEN_PDL" && ov.value == "1")
        );

        let mut unverified = prof.clone();
        unverified.exact_verified = false;
        assert_eq!(effective_value(&unverified, "TF_CUDA_SCHED", None), None);
        assert_eq!(
            effective_value(&unverified, "TF_CUDA_SCHED", Some("yield")),
            Some("yield")
        );
        let merged_unv = resolve_overrides(&unverified, &user_ovs);
        assert_eq!(merged_unv.len(), 1);
        assert!(
            merged_unv
                .iter()
                .any(|ov| ov.name == "TF_CUDA_SCHED" && ov.value == "blocking")
        );
    }

    /// Upstream: `tune_test.zig:241  test "atomic save/reload, path-traversal
    /// refusal, and malformed JSON refusal"`.
    #[test]
    fn atomic_save_reload_path_traversal_refusal_and_malformed_json_refusal() {
        let tmp = TempDir::new("save");
        let home = tmp.path().to_str().expect("utf8 home");
        let saved = Profile {
            schema_version: CURRENT_SCHEMA_VERSION,
            device_fingerprint: "apple-m4-max_0".to_owned(),
            checkpoint_id: "qwen3.5-27b-q4".to_owned(),
            binary_version: "1.4.0".to_owned(),
            baseline_logit_sha256:
                "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                    .to_owned(),
            exact_verified: true,
            overrides: vec![
                Override::new("TF_CUDA_SCHED", "spin"),
                Override::new("TF_LOAD_PREFETCH", "4"),
            ],
            median_gain_pct: 8.25,
            measured_at_utc: "2026-12-06T12:34:56Z".to_owned(),
        };
        save(home, &saved).expect("saved");
        let loaded = load(home, &saved.device_fingerprint, &saved.checkpoint_id).expect("loaded");
        assert_eq!(saved.schema_version, loaded.schema_version);
        assert_eq!(saved.device_fingerprint, loaded.device_fingerprint);
        assert_eq!(saved.checkpoint_id, loaded.checkpoint_id);
        assert_eq!(saved.baseline_logit_sha256, loaded.baseline_logit_sha256);
        assert_eq!(saved.exact_verified, loaded.exact_verified);
        assert!((saved.median_gain_pct - loaded.median_gain_pct).abs() < 1e-6);
        assert_eq!(loaded.overrides.len(), 2);
        verify_profile(&loaded, true).expect("verified");

        assert!(remove(home, &saved.device_fingerprint, &saved.checkpoint_id).expect("remove"));
        assert!(
            !remove(home, &saved.device_fingerprint, &saved.checkpoint_id).expect("remove again")
        );

        let bad_segments = [
            "",
            ".",
            "..",
            "../etc",
            "a..b",
            "a/b",
            "a\\b",
            ".hidden",
            "bad\0seg",
            "has space",
        ];
        for seg in bad_segments {
            assert!(!is_safe_segment(seg), "{seg:?}");
            assert_eq!(
                profile_path(home, seg, "ckpt"),
                Err(PathError::InvalidPathSegment)
            );
            assert_eq!(
                profile_path(home, "dev0", seg),
                Err(PathError::InvalidPathSegment)
            );
        }

        assert_eq!(parse_json(b"{not json"), Err(ParseError::MalformedJson));
        assert_eq!(parse_json(b"[]"), Err(ParseError::MalformedJson));
        let wrong_ver = r#"{"schema_version":2,"device_fingerprint":"d0","checkpoint_id":"c0","binary_version":"1.4.0","baseline_logit_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","exact_verified":true,"overrides":[],"median_gain_pct":0,"measured_at_utc":"2026-12-06T00:00:00Z"}"#;
        assert_eq!(
            parse_json(wrong_ver.as_bytes()),
            Err(ParseError::UnsupportedSchemaVersion)
        );
        let bad_hash = r#"{"schema_version":1,"device_fingerprint":"d0","checkpoint_id":"c0","binary_version":"1.4.0","baseline_logit_sha256":"short","exact_verified":true,"overrides":[],"median_gain_pct":0,"measured_at_utc":"2026-12-06T00:00:00Z"}"#;
        assert_eq!(
            parse_json(bad_hash.as_bytes()),
            Err(ParseError::InvalidBaselineHash)
        );
        let dup_ov = r#"{"schema_version":1,"device_fingerprint":"d0","checkpoint_id":"c0","binary_version":"1.4.0","baseline_logit_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","exact_verified":true,"overrides":[{"name":"TF_QWEN_PDL","value":"1"},{"name":"TF_QWEN_PDL","value":"0"}],"median_gain_pct":0,"measured_at_utc":"2026-12-06T00:00:00Z"}"#;
        assert_eq!(
            parse_json(dup_ov.as_bytes()),
            Err(ParseError::DuplicateOverride)
        );
    }

    /// Port-added: the JSON field order matches the Zig `Stringify` profile
    /// layout and reloads with the exact identifier and timestamp.
    #[test]
    fn json_round_trip_keeps_field_order_and_schema_version() {
        let profile = sample_profile(true);
        let text = format_json(&profile).expect("formatted");
        let order = [
            "\"schema_version\"",
            "\"device_fingerprint\"",
            "\"checkpoint_id\"",
            "\"binary_version\"",
            "\"baseline_logit_sha256\"",
            "\"exact_verified\"",
            "\"overrides\"",
            "\"median_gain_pct\"",
            "\"measured_at_utc\"",
        ];
        let mut at = 0usize;
        for key in order {
            let found = text[at..].find(key).expect("field present");
            at += found + key.len();
        }
        let parsed = parse_json(text.as_bytes()).expect("parsed");
        assert_eq!(parsed, profile);
        let hex = format_sha256_hex([0xab; 32]);
        assert_eq!(hex.len(), 64);
        assert_eq!(hex, "ab".repeat(32));
        assert!(is_valid_sha256_hex(&hex));
        assert!(is_valid_sha256_hex(&hex.to_uppercase()));
        assert!(!is_valid_sha256_hex("short"));
        assert!(!is_valid_sha256_hex(&"g".repeat(64)));
    }

    /// Port-added: UTC formatting's civil-date conversion for the epoch and a
    /// known leap day; formatUtcTimestamp returns the 20-character shape.
    #[test]
    fn utc_timestamp_formatting_matches_civil_dates() {
        assert_eq!(utc_timestamp_from_secs(0), "1970-01-01T00:00:00Z");
        assert_eq!(
            utc_timestamp_from_secs(1_709_164_800),
            "2024-02-29T00:00:00Z"
        );
        let now = format_utc_timestamp();
        assert_eq!(now.len(), 20);
        assert!(now.ends_with('Z'));
        assert_eq!(&now[4..5], "-");
        assert_eq!(&now[10..11], "T");
    }

    /// Port-added: path helpers, removeTreeIfPresent, and validation
    /// edge cases (`InvalidHomePath`, empty binary/utc, non-finite metric,
    /// unverified profile exactness gate).
    #[test]
    fn path_and_validation_helpers_cover_edge_cases() {
        assert_eq!(tune_root_dir(""), Err(PathError::InvalidHomePath));
        assert_eq!(
            tune_root_dir("a\0b"),
            Err(PathError::InvalidHomePath)
        );
        assert_eq!(
            tune_root_dir("/home/u").expect("root"),
            PathBuf::from("/home/u/.tensorfold/tune")
        );
        assert_eq!(
            device_dir("/home/u", ".."),
            Err(PathError::InvalidPathSegment)
        );
        assert_eq!(
            profile_path("/home/u", "dev", "ckpt").expect("profile path"),
            PathBuf::from("/home/u/.tensorfold/tune/dev/ckpt.json")
        );

        let tmp = TempDir::new("tree");
        let nested = tmp.path().join("a").join("b");
        std::fs::create_dir_all(&nested).expect("nested");
        std::fs::write(nested.join("x"), b"x").expect("file");
        assert!(remove_tree_if_present(&tmp.path().join("a")).expect("removed tree"));
        assert!(!remove_tree_if_present(&tmp.path().join("a")).expect("missing"));

        let mut p = sample_profile(true);
        p.schema_version = 2;
        assert_eq!(
            validate_structure(&p),
            Err(ParseError::UnsupportedSchemaVersion)
        );
        let mut p = sample_profile(true);
        p.binary_version.clear();
        assert_eq!(validate_structure(&p), Err(ParseError::MalformedJson));
        let mut p = sample_profile(true);
        p.median_gain_pct = f64::NAN;
        assert_eq!(validate_structure(&p), Err(ParseError::InvalidMetric));
        let mut p = sample_profile(false);
        p.overrides.clear();
        assert_eq!(
            verify_profile(&p, true),
            Err(VerifyError::NotExactVerified)
        );
        p.exact_verified = true;
        p.overrides.push(Override::new("TF_PROMPT_ROWS", "512"));
        assert_eq!(
            verify_profile(&p, true),
            Err(VerifyError::OrderAffectingBlocked)
        );
        verify_profile(&p, false).expect("order affecting allowed without exact gate");
        let mut p = sample_profile(true);
        p.overrides.push(Override::new("TF_MISSING", "1"));
        assert_eq!(verify_profile(&p, true), Err(VerifyError::UnknownKnob));

        let too_long = vec![b' '; MAX_PROFILE_BYTES + 1];
        let tmp_file = tmp.path().join("long.json");
        std::fs::write(&tmp_file, too_long).expect("long");
        assert!(matches!(
            load_from_path(&tmp_file),
            Err(ProfileError::StreamTooLong)
        ));
    }
}
