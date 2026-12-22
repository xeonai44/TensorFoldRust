//! Stage a unique, exclusively created sibling file and publish it by rename,
//! so a reader sees the old file or the new one.
//!
//! Port of `zig/src/platform/atomic_file.zig` (133 lines). `causeName`'s
//! thread-local errno is not ported; the OS cause rides [`ShardWrite`] instead.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The process-wide serial that keeps staged names unique.
static SERIAL: AtomicU64 = AtomicU64::new(0);

/// A staged write's refusal with its OS cause.
/// Upstream: `error{ShardWrite}` (the cause in `last_failure`).
#[derive(Debug)]
pub struct ShardWrite {
    /// The OS refusal behind the failed write, when there was one.
    pub cause: Option<io::Error>,
}

impl std::fmt::Display for ShardWrite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.cause {
            Some(e) => write!(f, "ShardWrite ({e})"),
            None => f.write_str("ShardWrite"),
        }
    }
}

impl std::error::Error for ShardWrite {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause.as_ref().map(|e| e as &(dyn std::error::Error + 'static))
    }
}

/// The staged-write result.
pub type Result<T> = std::result::Result<T, ShardWrite>;

fn failed(e: io::Error) -> ShardWrite {
    ShardWrite { cause: Some(e) }
}

/// Stage `parts` in a unique sibling of `path` (mode 0644) and return its name;
/// [`commit`] publishes it.
///
/// Upstream: `atomic_file.zig:18  pub fn stage`.
///
/// # Errors
/// The OS refusal, as [`ShardWrite`].
pub fn stage(path: &Path, parts: &[&[u8]]) -> Result<PathBuf> {
    stage_as(path, parts, 0o644)
}

/// [`stage`] for private data: only the owner can read the file.
///
/// Upstream: `atomic_file.zig:22  pub fn stagePrivate`.
///
/// # Errors
/// The OS refusal, as [`ShardWrite`].
pub fn stage_private(path: &Path, parts: &[&[u8]]) -> Result<PathBuf> {
    stage_as(path, parts, 0o600)
}

fn stage_as(path: &Path, parts: &[&[u8]], mode: u32) -> Result<PathBuf> {
    for _ in 0..32 {
        let name = temporary(path);
        let mut file = match open_exclusive(&name, mode) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(failed(e)),
        };
        let wrote = (|| {
            for part in parts {
                file.write_all(part)?;
            }
            file.sync_all()
        })();
        if let Err(e) = wrote {
            drop(file);
            let _ = std::fs::remove_file(&name);
            return Err(failed(e));
        }
        return Ok(name);
    }
    Err(failed(io::Error::from(io::ErrorKind::AlreadyExists)))
}

/// `<path>.tmp.<pid>.<serial>`, upstream's staged name.
fn temporary(path: &Path) -> PathBuf {
    let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".tmp.{}.{serial}", std::process::id()));
    PathBuf::from(name)
}

fn open_exclusive(path: &Path, mode: u32) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // WRONLY|CREAT|EXCL are write + create_new; CLOEXEC is Rust's default
        // for opened files; O_NOFOLLOW as upstream opens it.
        options.mode(mode).custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(not(unix))]
    let _ = mode;
    options.open(path)
}

/// Publish a staged file at `path` (the temporary is consumed either way).
///
/// Upstream: `atomic_file.zig:56  pub fn commit`.
///
/// # Errors
/// The rename's OS refusal, as [`ShardWrite`].
pub fn commit(temporary: PathBuf, path: &Path) -> Result<()> {
    match std::fs::rename(&temporary, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&temporary);
            Err(failed(e))
        }
    }
}

/// [`stage`] then [`commit`].
///
/// Upstream: `atomic_file.zig:66  pub fn replace`.
///
/// # Errors
/// The stage's or the rename's OS refusal, as [`ShardWrite`].
pub fn replace(path: &Path, parts: &[&[u8]]) -> Result<()> {
    commit(stage(path, parts)?, path)
}

/// [`replace`] for private data: the published file is readable by its owner
/// only.
///
/// Upstream: `atomic_file.zig:71  pub fn replacePrivate`.
///
/// # Errors
/// The stage's or the rename's OS refusal, as [`ShardWrite`].
pub fn replace_private(path: &Path, parts: &[&[u8]]) -> Result<()> {
    commit(stage_private(path, parts)?, path)
}

/// Clear the `<file>.tmp.<pid>.<serial>` a crash left in `dir` (only `only`'s
/// when given); live writers keep theirs.
///
/// Upstream: `atomic_file.zig:76  pub fn discardStale`.
pub fn discard_stale(dir: &Path, only: Option<&str>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|k| k.is_file()) {
            continue;
        }
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let Some((file, pid)) = staged_by(&name) else {
            continue;
        };
        if let Some(only) = only
            && file != only
        {
            continue;
        }
        if writer_gone(pid) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// The file and writer's pid when `name` is exactly `<file>.tmp.<pid>.<serial>`,
/// as [`stage_as`] prints them. Upstream: `atomic_file.zig:100  fn stagedBy`.
fn staged_by(name: &str) -> Option<(&str, i32)> {
    let at = name.rfind(".tmp.")?;
    if at == 0 {
        return None;
    }
    let rest = &name[at + ".tmp.".len()..];
    let dot = rest.find('.')?;
    if !decimal(&rest[..dot]) || !decimal(&rest[dot + 1..]) {
        return None;
    }
    let pid: i32 = rest[..dot].parse().ok()?;
    if pid <= 0 {
        return None;
    }
    Some((&name[..at], pid))
}

/// Digits as `{d}` prints them: at least one, no sign, separator or leading
/// zero. Upstream: `atomic_file.zig:112  fn decimal`.
fn decimal(text: &str) -> bool {
    if text.is_empty() || (text.len() > 1 && text.starts_with('0')) {
        return false;
    }
    text.bytes().all(|b| b.is_ascii_digit())
}

/// Whether the writer's process is gone (only a missing process counts; one we
/// may not signal is live).
fn writer_gone(pid: i32) -> bool {
    #[cfg(unix)]
    {
        // Safety: signal 0 only probes whether the process exists.
        if unsafe { libc::kill(pid, 0) } == 0 {
            return false;
        }
        io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    }
    #[cfg(not(unix))]
    {
        let _ = pid; // no portable pid probe: stale temporaries stay
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-atomic-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A pid no process holds: a child spawned and waited for.
    fn dead_pid() -> i32 {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id() as i32;
        child.wait().unwrap();
        pid
    }

    #[test]
    fn a_staged_file_publishes_its_parts_and_leaves_no_temporary() {
        let dir = scratch("stage");
        let path = dir.join("out.bin");
        let tmp = stage(&path, &[b"hello", b" world"]).unwrap();
        assert!(tmp.exists() && !path.exists());
        commit(tmp.clone(), &path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"hello world");
        assert!(!tmp.exists());
    }

    #[test]
    fn two_stages_take_different_names() {
        let dir = scratch("unique");
        let path = dir.join("out.bin");
        let a = stage(&path, &[b"a"]).unwrap();
        let b = stage(&path, &[b"b"]).unwrap();
        assert_ne!(a, b);
        assert!(a.exists() && b.exists());
        commit(a, &path).unwrap();
        commit(b, &path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"b");
    }

    #[cfg(unix)]
    #[test]
    fn a_private_stage_is_readable_by_its_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("private");
        let path = dir.join("out.bin");
        let tmp = stage_private(&path, &[b"secret"]).unwrap();
        assert_eq!(
            std::fs::metadata(&tmp).unwrap().permissions().mode() & 0o777,
            0o600
        );
        commit(tmp, &path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"secret");
    }

    #[test]
    fn a_failed_commit_removes_the_temporary() {
        let dir = scratch("commit");
        let path = dir.join("out.bin");
        let tmp = stage(&path, &[b"x"]).unwrap();
        let nowhere = dir.join("missing").join("out.bin");
        assert!(commit(tmp.clone(), &nowhere).is_err());
        assert!(!tmp.exists());
    }

    #[test]
    fn replace_overwrites_in_place() {
        let dir = scratch("replace");
        let path = dir.join("out.bin");
        std::fs::write(&path, b"old").unwrap();
        replace(&path, &[b"new"]).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
    }

    #[test]
    fn stale_temporaries_go_by_dead_writer_and_requested_file() {
        let dir = scratch("stale");
        let dead = dead_pid();
        let live = std::process::id() as i32;
        let names = [
            format!("x.tmp.{dead}.0"),
            format!("x.tmp.{live}.0"),
            format!("y.tmp.{dead}.1"),
            "plain.txt".to_string(),
            format!("x.tmp.0{dead}.2"),
            format!("x.tmp.{dead}.no"),
        ];
        for name in &names {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        discard_stale(&dir, Some("x"));
        assert!(!dir.join(&names[0]).exists());
        assert!(dir.join(&names[1]).exists());
        assert!(dir.join(&names[2]).exists());
        assert!(dir.join(&names[3]).exists());
        assert!(dir.join(&names[4]).exists());
        assert!(dir.join(&names[5]).exists());
        discard_stale(&dir, None);
        assert!(!dir.join(&names[2]).exists());
        assert!(dir.join(&names[1]).exists());
    }

    #[test]
    fn only_well_formed_staged_names_parse() {
        assert_eq!(staged_by("x.tmp.12.3"), Some(("x", 12)));
        assert_eq!(staged_by("a.b/x.tmp.12.3"), Some(("a.b/x", 12)));
        assert_eq!(staged_by("x.tmp.0.3"), None);
        assert_eq!(staged_by(".tmp.12.3"), None);
        assert_eq!(staged_by("x.tmp.12"), None);
        assert_eq!(staged_by("x.tmp.01.2"), None);
        assert_eq!(staged_by("x.tmp.12.a"), None);
        assert!(decimal("0") && decimal("10"));
        assert!(!decimal("") && !decimal("00") && !decimal("-1"));
    }
}
