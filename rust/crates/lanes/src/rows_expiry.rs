//! Age expiry and disk accounting helpers for `rows_store::Rows`.
//!
//! Port of `zig/src/core/rows_expiry.zig` (120 lines).

use std::path::Path;

use crate::rows_write::note;

use crate::learned_dirs;
use crate::prompt_cache::Snapshots;
use crate::rows_store::{self, Error, Rows};

/// Whether the engine's idle turn owes a sweep, independent of pending
/// writer work.
///
/// Upstream: `rows_expiry.zig:9  pub fn due`.
pub fn due(r: &Rows) -> bool {
    if r.max_age_s == 0 {
        return false;
    }
    let Some(tick) = clock_seconds(libc::CLOCK_MONOTONIC) else {
        return false;
    };
    tick >= r.next_expiry
}

/// Forget this build's states older than `--spill-max-age`.
///
/// Upstream: `rows_expiry.zig:16  pub fn expire`.
pub fn expire<F: Snapshots>(r: &mut Rows, family: &mut F, force: bool) {
    if r.max_age_s == 0 {
        return;
    }
    let Some(tick) = clock_seconds(libc::CLOCK_MONOTONIC) else {
        warn_clock(r, "imprint: monotonic clock unavailable, skipping age expiry");
        return;
    };
    if !force && tick < r.next_expiry {
        return;
    }
    r.next_expiry = tick.saturating_add(60);
    let Some(now) = wall_seconds() else {
        warn_clock(r, "imprint: wall clock unavailable, skipping age expiry");
        return;
    };
    expire_at(r, family, now);
}

/// Sweeps states against the sampled wall clock.
///
/// Upstream: `rows_expiry.zig:30  pub fn expireAt`.
pub fn expire_at<F: Snapshots>(r: &mut Rows, family: &mut F, now: i64) {
    if now < 0 || (now as u64) < r.max_age_s {
        warn_clock(
            r,
            "imprint: wall clock too close to the epoch, skipping age expiry",
        );
        return;
    }
    let limit = now - r.max_age_s as i64;
    let mut gone: usize = 0;
    let mut i = r.states.len();
    while i > 0 {
        i -= 1;
        let Some(written) = r.states[i].written_s else {
            continue;
        };
        if written > now {
            warn_clock(
                r,
                "imprint: future timestamp, keeping state during age expiry",
            );
            continue;
        }
        if written >= limit {
            continue;
        }
        r.remove(family, i);
        gone += 1;
    }
    if gone > 0 {
        note(format_args!(
            "imprint: {gone} states past --spill-max-age forgotten"
        ));
    }
}

fn warn_clock(r: &mut Rows, message: &str) {
    if r.expiry_clock_warned {
        return;
    }
    note(format_args!("{message}"));
    r.expiry_clock_warned = true;
}

fn clock_seconds(clock: libc::clockid_t) -> Option<i64> {
    #[cfg(unix)]
    {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // Safety: the pointer is to a live timespec; clock_gettime writes only it.
        let rc = unsafe { libc::clock_gettime(clock, &mut t) };
        if rc != 0 || t.tv_sec < 0 {
            return None;
        }
        Some(t.tv_sec)
    }
    #[cfg(not(unix))]
    {
        let _ = clock;
        None
    }
}

/// Wall clock, whole seconds since the epoch.
///
/// Upstream: `rows_expiry.zig:68  pub fn wallSeconds`.
pub fn wall_seconds() -> Option<i64> {
    rows_store::wall_seconds()
}

/// A file's (or with `dir`, a directory's) modification time in wall seconds;
/// None when it cannot be read.
///
/// Upstream: `rows_expiry.zig:73  pub fn modified`.
pub fn modified(p: &str, dir: bool) -> Option<i64> {
    let meta = std::fs::symlink_metadata(p).ok()?;
    if dir {
        if !meta.is_dir() {
            return None;
        }
    } else if !meta.is_file() {
        return None;
    }
    let t = meta.modified().ok()?;
    let d = t.duration_since(std::time::UNIX_EPOCH).ok()?;
    i64::try_from(d.as_secs()).ok()
}

/// Bytes `room(bytes)` would remove to stay under the cap (0: none).
///
/// Upstream: `rows_expiry.zig:90  pub fn overCap`.
pub fn over_cap(r: &Rows, bytes: u64) -> u64 {
    crate::rows_slice::over_cap(r, bytes)
}

/// Whole days since the epoch.
///
/// Upstream: `rows_expiry.zig:96  pub fn dayNow`.
pub fn day_now() -> u64 {
    rows_store::day_now()
}

/// Makes every directory of `dir`, mode 0700, an existing directory fine.
///
/// Upstream: `rows_expiry.zig:100  pub fn makePath`.
pub fn make_path(dir: &str) -> Result<(), Error> {
    let p = Path::new(dir);
    let mut cur = std::path::PathBuf::new();
    for comp in p.components() {
        cur.push(comp.as_os_str());
        if matches!(
            comp,
            std::path::Component::RootDir
                | std::path::Component::Prefix(_)
                | std::path::Component::CurDir
        ) {
            continue;
        }
        let mut b = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            b.mode(0o700);
        }
        match b.create(&cur) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if !cur.is_dir() {
                    return Err(Error::RowsDir);
                }
            }
            Err(_) => return Err(Error::RowsDir),
        }
    }
    if !p.as_os_str().is_empty() && !p.is_dir() {
        return Err(Error::RowsDir);
    }
    Ok(())
}

struct Old {
    id: u64,
    used: u64,
}

/// Frees other identities' directories under `r.root` for `over` bytes, least
/// recently opened first.
///
/// Upstream: `rows_expiry.zig:109  pub fn reclaimOthers`.
pub fn reclaim_others<F: Snapshots>(
    r: &mut Rows,
    _family: &mut F,
    over: u64,
) -> Option<u64> {
    let mut olds: Vec<Old> = Vec::new();
    let mut cursor: Option<u64> = None;
    while let Ok(Some(id)) = learned_dirs::next(&r.root, &r.dir, cursor) {
        let used = learned_dirs::used(&r.root, id).unwrap_or(0);
        olds.push(Old { id, used });
        cursor = Some(id);
    }
    olds.sort_by_key(|o| o.used);
    let mut left = over;
    for o in olds {
        if left == 0 {
            break;
        }
        let other = learned_dirs::other_bytes(&r.root, &r.dir, o.id);
        let b = match other {
            Ok(b) => {
                if r.over.step::<u64, std::io::Error>(Ok(b), o.id).is_none() {
                    continue;
                }
                b
            }
            Err(e) => {
                let _ = r.over.step::<u64, std::io::Error>(Err(e), o.id);
                continue;
            }
        };
        crate::rows_write::fence(r);
        let removed = learned_dirs::remove_other(&r.root, &r.dir, o.id);
        if r.over.step::<(), std::io::Error>(removed, o.id).is_none() {
            continue;
        }
        left = left.saturating_sub(b);
    }
    Some(left)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk covers the path maker and the clock helper.
    #[test]
    fn make_path_creates_the_tree_and_tolerates_existing_dirs() {
        let root = std::env::temp_dir().join(format!("tf-rows-expiry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("a").join("b");
        make_path(dir.to_str().unwrap()).unwrap();
        assert!(dir.is_dir());
        make_path(dir.to_str().unwrap()).unwrap();
        assert!(wall_seconds().is_some());
        assert_eq!(day_now(), wall_seconds().unwrap() as u64 / 86400);
        let _ = std::fs::remove_dir_all(&root);
    }
}
