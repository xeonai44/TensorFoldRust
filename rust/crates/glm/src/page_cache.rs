//! A checkpoint's pages in the file cache, dropped before a load:
//! F_NOCACHE reads keep out of it but evict nothing.
//!
//! Port of `zig/src/families/glm/page_cache.zig` (100 lines), with its one
//! upstream test mirrored. macOS-only, like the syscalls it wraps
//! (`mmap`, `mincore`, `msync` with `MS_INVALIDATE`).

use std::collections::HashSet;
use std::fs::File;
use std::os::unix::io::AsRawFd;

use tensorfold_core::checkpoint_index;
use tensorfold_core::environment::Error as EnvError;

/// Why a page-cache drop refused (`page_cache.zig:13`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageCacheError {
    BadIndex,
    OpenFailed,
    MapFailed,
    InvalidateFailed,
}

impl std::fmt::Display for PageCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PageCacheError::BadIndex => "BadIndex",
            PageCacheError::OpenFailed => "OpenFailed",
            PageCacheError::MapFailed => "MapFailed",
            PageCacheError::InvalidateFailed => "InvalidateFailed",
        })
    }
}

impl std::error::Error for PageCacheError {}

impl From<EnvError> for PageCacheError {
    fn from(_: EnvError) -> Self {
        PageCacheError::OpenFailed
    }
}

/// What a drop found and did, in bytes; `deficit` 0: free memory held the
/// load, no shard was looked at (`page_cache.zig:11  pub const Dropped`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dropped {
    pub deficit: u64,
    pub cached: u64,
    pub dropped: u64,
}

fn sysctl_u64(name: &str) -> u64 {
    let Ok(c) = std::ffi::CString::new(name) else {
        return 0;
    };
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: sysctlbyname writes at most `len` bytes into `v` and `len`
    // is a valid mutable length pointer.
    let ok = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            (&raw mut v).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok != 0 {
        0
    } else {
        v
    }
}

/// The paced reads' free-memory floor: 3% of RAM, at least 8 GB
/// (`paced_read.zig:15  floor`).
fn paced_floor() -> u64 {
    let mem = sysctl_u64("hw.memsize");
    (8u64 << 30).max(mem / 100 * 3)
}

/// `vm.page_free_count` times the page size; unknown is unbounded
/// (`paced_read.zig:23  freeBytes`).
fn free_bytes() -> u64 {
    let mut pages: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: sysctlbyname writes at most `len` bytes into `pages`.
    let ok = unsafe {
        libc::sysctlbyname(
            c"vm.page_free_count".as_ptr(),
            (&raw mut pages).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok != 0 {
        return u64::MAX;
    }
    let size = sysctl_u64("hw.pagesize");
    u64::from(pages) * if size == 0 { 16384 } else { size }
}

/// Only free memory's shortfall for the load plus the paced reads' floor
/// is dropped, shard by shard; the rest stays.
///
/// Upstream: `page_cache.zig:15  pub fn dropForLoad`.
///
/// # Errors
/// As [`drop_cached`].
pub fn drop_for_load(dir: &str, load_bytes: u64) -> Result<Dropped, PageCacheError> {
    let need = load_bytes.saturating_add(paced_floor());
    let free = free_bytes();
    let mut d = Dropped {
        deficit: need.saturating_sub(free),
        ..Dropped::default()
    };
    if d.deficit > 0 {
        drop_cached(dir, d.deficit, &mut d)?;
    }
    Ok(d)
}

/// Cached shards dropped until `want` bytes are; a shard with none is
/// skipped (`msync` would walk every page).
///
/// Upstream: `page_cache.zig:22  pub fn dropCached`.
///
/// # Errors
/// [`PageCacheError::BadIndex`] for an oversized or malformed index,
/// [`PageCacheError::OpenFailed`]/[`PageCacheError::MapFailed`] on the
/// shard, [`PageCacheError::InvalidateFailed`] when `msync` refused.
pub fn drop_cached(dir: &str, want: u64, d: &mut Dropped) -> Result<(), PageCacheError> {
    let index_path = format!("{dir}/model.safetensors.index.json");
    let index = std::fs::read(&index_path).map_err(|_| PageCacheError::OpenFailed)?;
    if index.len() > checkpoint_index::MAX_BYTES {
        return Err(PageCacheError::BadIndex);
    }
    let doc: serde_json::Value =
        serde_json::from_slice(&index).map_err(|_| PageCacheError::BadIndex)?;
    let map = checkpoint_index::weight_map(&doc).map_err(|_| PageCacheError::BadIndex)?;
    let mut files: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for v in map.values() {
        let Some(name) = v.as_str() else {
            return Err(PageCacheError::BadIndex);
        };
        if seen.insert(name.to_owned()) {
            files.push(name.to_owned());
        }
    }
    // SAFETY: sysconf with a valid name returns the page size or -1.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page: usize = if page > 0 { page as usize } else { 16384 };
    for name in files {
        if d.dropped >= want {
            break;
        }
        let path = format!("{dir}/{name}");
        let file = File::open(&path).map_err(|_| PageCacheError::OpenFailed)?;
        let len = file.metadata().map_err(|_| PageCacheError::OpenFailed)?.len();
        if len == 0 {
            continue;
        }
        let len = usize::try_from(len).map_err(|_| PageCacheError::MapFailed)?;
        // SAFETY: `file`'s fd is open read-only for the mapping; the mapping
        // is MAP_SHARED read-only over `len` bytes and is unmapped below.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if map == libc::MAP_FAILED {
            return Err(PageCacheError::MapFailed);
        }
        let mut vec = vec![0u8; len.div_ceil(page)];
        // SAFETY: `map` is the live mapping of `len` bytes just made and
        // `vec` has one byte per page (mincore writes exactly that many).
        let rc = unsafe { libc::mincore(map.cast(), len, vec.as_mut_ptr().cast()) };
        let mut cached: u64 = 0;
        if rc == 0 {
            for v in &vec {
                // `mincore`'s low bit is whether the page is resident; the
                // vec is `u8` here, so mask the low bit.
                cached += u64::from(v & 1) * page as u64;
            }
        }
        d.cached += cached;
        if cached > 0 {
            // SAFETY: `map` is the live mapping of `len` bytes made above;
            // MS_INVALIDATE drops the clean cached pages of the file.
            let rc = unsafe { libc::msync(map, len, libc::MS_INVALIDATE) };
            if rc != 0 {
                // SAFETY: unmapping the mapping made above exactly once.
                unsafe {
                    libc::munmap(map, len);
                }
                return Err(PageCacheError::InvalidateFailed);
            }
            d.dropped += cached;
        }
        // SAFETY: unmapping the mapping made above exactly once.
        unsafe {
            libc::munmap(map, len);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom, Write};

    #[test]
    fn a_checkpoints_cached_pages_are_dropped_only_as_far_as_wanted_and_a_shard_with_none_is_left_alone() {
        // upstream page_cache.zig:60
        let dir = format!("/tmp/tf-drop-cached-{}", std::process::id());
        let _ = std::fs::create_dir(&dir);
        let index_path = format!("{dir}/model.safetensors.index.json");
        let text = r#"{"weight_map": {"a": "s.safetensors", "b": "s.safetensors"}}"#;
        let shard_path = format!("{dir}/s.safetensors");
        std::fs::write(&index_path, text).unwrap();
        {
            let mut shard = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&shard_path)
                .unwrap();
            let data = vec![7u8; 4 << 20];
            shard.write_all(&data).unwrap();
            shard.sync_all().unwrap();
            shard.seek(SeekFrom::Start(0)).unwrap();
            let mut back = vec![0u8; data.len()];
            shard.read_exact(&mut back).unwrap(); // read through the file cache
        }
        let mut none = Dropped {
            deficit: 0,
            ..Dropped::default()
        };
        drop_cached(&dir, 0, &mut none).unwrap(); // nothing wanted: no shard touched, the pages stay cached
        assert_eq!(0, none.dropped);
        let mut all = Dropped {
            deficit: u64::MAX,
            ..Dropped::default()
        };
        drop_cached(&dir, u64::MAX, &mut all).unwrap();
        assert!(all.dropped > 0 && all.dropped == all.cached);
        let mut again = Dropped {
            deficit: u64::MAX,
            ..Dropped::default()
        };
        drop_cached(&dir, u64::MAX, &mut again).unwrap(); // nothing left cached: counted, not invalidated
        assert_eq!(0, again.cached);
        assert_eq!(0, again.dropped);
        let d = drop_for_load(&dir, 0).unwrap(); // this Mac's own free memory and floor: dropped only with a deficit
        assert!(d.deficit > 0 || d.dropped == 0);
        let _ = std::fs::remove_file(&index_path);
        let _ = std::fs::remove_file(&shard_path);
        let _ = std::fs::remove_dir(&dir);
    }
}
