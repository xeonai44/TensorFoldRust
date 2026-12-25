//! What a kept state on disk is read under: a checkpoint's files and stamps, the OS build and the chip.
//!
//! Port of `zig/src/native/disk_identity.zig` (200 lines): prompt files,
//! checkpoint stamps and digest-cache lookup, the OS/chip machine hash and
//! the reviewed profile-value hash. Used by the execution witnesses and the
//! CUDA kept-state identity.

use crate::checkpoint_names;
use crate::digest_cache;
use crate::profile::{Class, Entry, Syntax};
use crate::wyhash::Wyhash;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// PWV3's active header, affine coefficients and LUTs, already read by both backends' finite-value checks.
///
/// Upstream: `disk_identity.zig:6  pub const tfq3_table_bytes`.
pub const TFQ3_TABLE_BYTES: usize = 10816;

const PROMPT_FILES: [&str; 5] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "chat_template.jinja",
    "chat_template.json",
];

/// Why disk identity work refused.
#[derive(Debug)]
pub enum Error {
    FileNotFound,
    IndexedShardMissing,
    IdentityTfq3TableTruncated,
    DigestFileChanged,
    UnverifiedPersistence,
    BadIndex,
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::FileNotFound => f.write_str("FileNotFound"),
            Error::IndexedShardMissing => f.write_str("IndexedShardMissing"),
            Error::IdentityTfq3TableTruncated => f.write_str("IdentityTfq3TableTruncated"),
            Error::DigestFileChanged => f.write_str("DigestFileChanged"),
            Error::UnverifiedPersistence => f.write_str("UnverifiedPersistence"),
            Error::BadIndex => f.write_str("BadIndex"),
            Error::Json(e) => write!(f, "{e}"),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::FileNotFound
        } else {
            Error::Io(e)
        }
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Error {
        Error::Json(e)
    }
}
impl From<checkpoint_names::NamesError> for Error {
    fn from(_: checkpoint_names::NamesError) -> Error {
        Error::BadIndex
    }
}

fn field<H: ByteHash>(h: &mut H, bytes: &[u8]) {
    h.put(&(bytes.len() as u64).to_le_bytes());
    h.put(bytes);
}

/// A hash sink a retention identity is folded into: upstream's `anytype`
/// hasher (`std.hash.Wyhash` for kept keys, `Sha256` for witnesses).
pub trait ByteHash {
    /// Append bytes to the hash state.
    fn put(&mut self, bytes: &[u8]);
}

impl ByteHash for Sha256 {
    fn put(&mut self, bytes: &[u8]) {
        Digest::update(self, bytes);
    }
}

impl ByteHash for Wyhash {
    fn put(&mut self, bytes: &[u8]) {
        Wyhash::update(self, bytes);
    }
}

/// The tokenizer's and template's bytes: missing optional files leave no entry.
///
/// Upstream: `disk_identity.zig:12  pub fn promptFiles`.
///
/// # Errors
/// A present file that cannot be read.
pub fn prompt_files<H: ByteHash + ?Sized>(h: &mut H, dir: &Path) -> Result<(), Error> {
    for name in PROMPT_FILES {
        let mut file = match File::open(dir.join(name)) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        let mut bytes = Vec::new();
        file.by_ref().take((1 << 28) + 1).read_to_end(&mut bytes)?;
        if bytes.len() > 1 << 28 {
            return Err(Error::Io(std::io::Error::other("StreamTooLong")));
        }
        h.put(name.as_bytes());
        h.put(&bytes);
    }
    Ok(())
}

/// Config/index bytes and every shard stamp, behind the checkpoint's prompt-file identity.
///
/// Upstream: `disk_identity.zig:28  pub fn checkpoint`.
///
/// # Errors
/// Unreadable files, malformed JSON/index, missing indexed shard, or a digest-cache refusal.
pub fn checkpoint<H: ByteHash>(h: &mut H, dir: &Path) -> Result<(), Error> {
    let root = digest_cache::environment_root().ok().flatten();
    checkpoint_mode(h, dir, root.as_deref(), false)
}

fn checkpoint_mode<H: ByteHash>(
    h: &mut H,
    dir: &Path,
    _root: Option<&Path>,
    verified: bool,
) -> Result<(), Error> {
    prompt_files(h, dir)?;
    let mut indexed = std::collections::HashSet::new();
    for name in ["config.json", "model.safetensors.index.json"] {
        let bytes = match std::fs::read(dir.join(name)) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        h.put(name.as_bytes());
        h.put(&bytes);
        if name == "model.safetensors.index.json" {
            let parsed: serde_json::Value = serde_json::from_slice(&bytes)?;
            let map = checkpoint_names::weight_map(&parsed)?;
            for value in map.values() {
                if let Some(s) = value.as_str() {
                    indexed.insert(s.to_string());
                }
            }
        }
    }
    let mut names: Vec<String> = indexed.iter().cloned().collect();
    let mut tfq3_records = false;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if (name.ends_with(".safetensors") || name.ends_with(".tffpw"))
            && !names.contains(&name)
        {
            names.push(name.clone());
        }
        if name.ends_with(".tffpw") {
            tfq3_records = true;
        }
    }
    if tfq3_records {
        let mut table = File::open(dir.join("pw_v3_tables.bin"))?;
        let mut bytes = vec![0u8; TFQ3_TABLE_BYTES];
        let mut done = 0;
        while done < bytes.len() {
            let n = table.read(&mut bytes[done..])?;
            if n == 0 {
                return Err(Error::IdentityTfq3TableTruncated);
            }
            done += n;
        }
        h.put(b"tfq3-active-tables-v1");
        h.put(&bytes);
    }
    names.sort();
    names.dedup();
    for name in &names {
        let path = dir.join(name);
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(if indexed.contains(name) {
                    Error::IndexedShardMissing
                } else {
                    Error::FileNotFound
                });
            }
            Err(e) => return Err(e.into()),
        };
        let (size, inode, mtime, ctime) = stamp(&meta);
        h.put(name.as_bytes());
        if !verified {
            let stamps = [size as i128, inode as i128, mtime, ctime];
            for v in stamps {
                h.put(&v.to_ne_bytes());
            }
        }
        let known = if verified {
            let root = digest_cache::environment_root().ok().flatten();
            let _ = _root;
            let cache = digest_cache::Cache { root, ..Default::default() };
            let file = File::open(&path)?;
            let looked = cache.checked_file(&file).map_err(map_cache)?;
            Some(looked.ok_or(Error::UnverifiedPersistence)?)
        } else {
            let root = digest_cache::environment_root().ok().flatten();
            let cache = digest_cache::Cache { root, ..Default::default() };
            cache.lookup(&path).map_err(map_cache)?
        };
        if let Some(known) = known {
            let key = known.key;
            if key.size != size
                || key.inode != inode as u128
                || key.mtime != mtime
                || key.ctime != ctime
            {
                return Err(Error::DigestFileChanged);
            }
            field(h, b"verified-shard-sha256-v1");
            field(h, &known.value.sha256);
        }
    }
    Ok(())
}

fn map_cache(e: digest_cache::Error) -> Error {
    match e {
        digest_cache::Error::DigestFileChanged => Error::DigestFileChanged,
        digest_cache::Error::Io(e) => Error::Io(e),
        other => Error::Io(std::io::Error::other(other.to_string())),
    }
}

#[cfg(unix)]
fn stamp(meta: &std::fs::Metadata) -> (u64, u64, i128, i128) {
    use std::os::unix::fs::MetadataExt;
    (
        meta.size(),
        meta.ino(),
        meta.mtime() as i128 * 1_000_000_000 + meta.mtime_nsec() as i128,
        meta.ctime() as i128 * 1_000_000_000 + meta.ctime_nsec() as i128,
    )
}

#[cfg(not(unix))]
fn stamp(meta: &std::fs::Metadata) -> (u64, u64, i128, i128) {
    use std::time::UNIX_EPOCH;
    let m = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as i128);
    (meta.len(), 0, m, m)
}

/// This Mac's OS build: a macOS update can compile a kernel to other bits.
///
/// Upstream: `disk_identity.zig:93  pub fn machine` (the OS build then the chip).
pub fn machine(h: &mut Sha256, chip: &str) {
    h.update(os_build().as_bytes());
    h.update(chip.as_bytes());
}

/// The OS build (`kern.osversion` on macOS); empty where the sysctl is absent.
pub fn os_build() -> String {
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u8; 64];
        let mut len = buf.len();
        // SAFETY: `kern.osversion` writes at most `len` bytes into `buf`.
        let rc = unsafe {
            libc::sysctlbyname(
                c"kern.osversion".as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return String::new();
        }
        let n = buf[..len].iter().position(|&c| c == 0).unwrap_or(len);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
    #[cfg(not(target_os = "macos"))]
    {
        String::new()
    }
}

/// The environment a profile test supplies (`Env.read` in upstream tests).
pub type Environment = fn(&str) -> Option<String>;

/// The process environment's raw text (`processEnvironment` in upstream).
pub fn process_environment(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The family/backend's reviewed profile values; tests can supply a registry row and an isolated environment.
///
/// Upstream: `disk_identity.zig:102  pub const Profile`.
pub struct Profile<'a> {
    pub family: &'a str,
    pub backend: &'a str,
    pub entries: &'a [Entry],
    pub environment: Environment,
}

impl<'a> Profile<'a> {
    pub fn new(family: &'a str, backend: &'a str) -> Profile<'a> {
        Profile {
            family,
            backend,
            entries: &crate::profile::ENTRIES,
            environment: process_environment,
        }
    }
}

fn class_name(c: Class) -> &'static str {
    match c {
        Class::Identical => "identical",
        Class::Arithmetic => "arithmetic",
        Class::Experimental => "experimental",
        Class::Debug => "debug",
    }
}

/// Only applicable non-identical entries partition kept state; defaults and `on_with` resolve before values are hashed.
///
/// Upstream: `disk_identity.zig:115  pub fn profile`.
pub fn profile(h: &mut Sha256, p: &Profile<'_>) {
    let mut began = false;
    for e in p.entries {
        if e.class == Class::Identical || !e.applies(p.family, p.backend) {
            continue;
        }
        if !began {
            field(h, b"profile-values-v1");
            field(h, p.family.as_bytes());
            field(h, p.backend.as_bytes());
            began = true;
        }
        field(h, e.name().as_bytes());
        field(h, class_name(e.class).as_bytes());
        if let Some(members) = e.members {
            for member in members {
                if !member.applies(p.family) {
                    continue;
                }
                field(h, member.name.as_bytes());
                let raw = (p.environment)(member.name);
                value_field(h, member.syntax, raw.as_deref());
            }
            continue;
        }
        let own = (p.environment)(e.name());
        let by = e.on_with.and_then(|w| (p.environment)(w.name()));
        let value = e.served(own.as_deref(), by.as_deref()).map(str::to_string);
        if e.report_values.is_some() {
            field(h, if value.is_some() { b"explicit" } else { b"default" });
            field(h, value.as_deref().unwrap_or("").as_bytes());
            continue;
        }
        value_field(h, e.syntax, value.as_deref());
    }
}

fn value_field(h: &mut Sha256, syntax: Syntax, value: Option<&str>) {
    match syntax {
        Syntax::One => field(h, if value == Some("1") { b"1" } else { b"0" }),
        Syntax::Auto => field(h, value.unwrap_or("auto").as_bytes()),
        Syntax::Count => {
            let Ok(count) = value.unwrap_or("0").parse::<u64>() else {
                field(h, b"invalid-count");
                field(h, value.unwrap_or("").as_bytes());
                return;
            };
            field(h, &count.to_le_bytes());
        }
        Syntax::Present => {
            field(h, if value.is_some() { b"explicit" } else { b"default" });
            field(h, value.unwrap_or("").as_bytes());
        }
        Syntax::NotZero => field(
            h,
            if value.is_some_and(|v| v != "0") {
                b"1"
            } else {
                b"0"
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{Class, Entry, Scope, Switch};

    fn row() -> Entry {
        Entry {
            id: Switch::TfQwenKvPagesAll,
            members: None,
            scopes: None,
            report_values: None,
            redact: false,
            families: &["qwen3_5"],
            backend: "metal",
            class: Class::Arithmetic,
            effect: "test arithmetic",
            evidence: "test fixture",
            syntax: Syntax::One,
            stable: None,
            on_with: None,
        }
    }

    fn env_some(_: &str) -> Option<String> {
        Some("1".into())
    }

    fn env_none(_: &str) -> Option<String> {
        None
    }

    /// Port-added: profile values of a scoped row and the prompt files change the digest.
    #[test]
    fn profile_values_and_prompt_files_change_the_digest() {
        let p = Profile {
            family: "qwen3_5",
            backend: "metal",
            entries: &[row()],
            environment: env_some,
        };
        let mut a = Sha256::new();
        profile(&mut a, &p);
        let mut b = Sha256::new();
        profile(
            &mut b,
            &Profile { environment: env_none, ..p },
        );
        assert_ne!(a.finalize(), b.finalize());

        let dir = std::env::temp_dir().join(format!("tf-disk-id-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut one = Sha256::new();
        prompt_files(&mut one, &dir).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "one").unwrap();
        let mut two = Sha256::new();
        prompt_files(&mut two, &dir).unwrap();
        assert_ne!(one.finalize(), two.finalize());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = Scope { backend: "metal", families: &["qwen3_5"] };
        let _ = Class::Identical;
        machine(&mut Sha256::new(), "Apple M5 Max");
    }
}
