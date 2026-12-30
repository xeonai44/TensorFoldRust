//! Timed costs are measured once per engine build, chip and model
//! shape, then read back by later loads.
//!
//! Port of `zig/src/core/lanes/cost_cache.zig` (118 lines).

use sha2::{Digest, Sha256};
use std::path::PathBuf;

const MAGIC: &[u8; 6] = b"TFWC2\n";

/// A plain-old-data value the cache reads and writes whole (the costs
/// tables; `#[repr(C)]`, fixed-width fields, no padding surprises).
pub trait Pod: Copy {}

/// What the costs depend on: the running executable's bytes (the
/// layout that wrote them) and the caller's parts (upstream
/// cost_cache.zig:8 key — the port reads the executable itself).
pub fn key(parts: &[&str]) -> Result<[u8; 32], std::io::Error> {
    let exe = std::env::current_exe()?;
    let bytes = std::fs::read(exe)?;
    Ok(build_key(&bytes, parts))
}

/// Upstream: `cost_cache.zig:32  pub fn buildKey`.
pub fn build_key(exe: &[u8], parts: &[&str]) -> [u8; 32] {
    let mut h = Sha256::new();
    hash_part(&mut h, exe);
    for p in parts {
        hash_part(&mut h, p.as_bytes());
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize());
    out
}

/// The same parts without the executable: the last table any build
/// measured on this chip and model shape (upstream cost_cache.zig:26
/// referenceKey).
pub fn reference_key(parts: &[&str]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"window costs reference\n");
    for p in parts {
        hash_part(&mut h, p.as_bytes());
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize());
    out
}

/// CUDA's existing reference keys delimit parts with newlines; keep
/// their bytes across shared-cache builds (upstream cost_cache.zig:36
/// cudaReferenceKey).
pub fn cuda_reference_key(parts: &[&str]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"window costs reference\n");
    for p in parts {
        h.update(p.as_bytes());
        h.update(b"\n");
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize());
    out
}

fn hash_part(h: &mut Sha256, part: &[u8]) {
    let len = (part.len() as u64).to_le_bytes();
    h.update(len);
    h.update(part);
}

fn path(k: &[u8; 32], suffix: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(format!(
        ".cache/tensorfold/window-costs/{}{suffix}",
        hex(k)
    )))
}

fn hex(k: &[u8; 32]) -> String {
    k.iter().map(|b| format!("{b:02x}")).collect()
}

/// The value kept for `k` in explicit directory `root`, or None when none
/// is kept or the file is not one of ours (upstream cost_cache.zig:81
/// loadAt with a root).
pub fn load_at<T: Pod>(k: &[u8; 32], root: &std::path::Path) -> Option<T> {
    let p = root.join(format!("{}.bin", hex(k)));
    let bytes = std::fs::read(p).ok()?;
    parse::<T>(&bytes)
}

/// Keep `value` for `k` in explicit directory `root`, whole and renamed
/// into place (upstream cost_cache.zig:145 saveAt with a root).
pub fn save_at<T: Pod>(k: &[u8; 32], value: &T, root: &std::path::Path) {
    save_in(k, value, Some(root));
}

/// The value kept for `k`, or None when none is kept or the file is
/// not one of ours (upstream cost_cache.zig:76 load).
pub fn load<T: Pod>(k: &[u8; 32]) -> Option<T> {
    let p = path(k, ".bin")?;
    let bytes = std::fs::read(p).ok()?;
    parse::<T>(&bytes)
}

fn parse<T: Pod>(bytes: &[u8]) -> Option<T> {
    if bytes.len() != MAGIC.len() + std::mem::size_of::<T>() || &bytes[0..MAGIC.len()] != MAGIC {
        return None;
    }
    // SAFETY: T is a Copy POD of the file's exact size; the bytes are
    // aligned (a fresh read) and read unaligned-safe through a copy.
    let mut value: T = unsafe { std::mem::zeroed() };
    let dst =
        unsafe { std::slice::from_raw_parts_mut(&mut value as *mut T as *mut u8, std::mem::size_of::<T>()) };
    dst.copy_from_slice(&bytes[MAGIC.len()..]);
    Some(value)
}

/// Keep `value` for `k`, written whole and renamed into place; a
/// failure only costs the next load a measurement (upstream
/// cost_cache.zig:140 save).
pub fn save<T: Pod>(k: &[u8; 32], value: &T) {
    save_in(k, value, None);
}

fn save_in<T: Pod>(k: &[u8; 32], value: &T, root: Option<&std::path::Path>) {
    let p = match root {
        Some(dir) => dir.join(format!("{}.bin", hex(k))),
        None => match path(k, ".bin") {
            Some(p) => p,
            None => return,
        },
    };
    if let Some(dir) = p.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let temp = p.with_extension(format!("{}.tmp", std::process::id()));
    let src = unsafe {
        std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>())
    };
    let bytes = [MAGIC.as_slice(), src].concat();
    if std::fs::write(&temp, &bytes).is_err() {
        return;
    }
    if std::fs::rename(&temp, &p).is_err() {
        let _ = std::fs::remove_file(&temp);
    }
}

#[cfg(test)]
mod tests {
    use super::{build_key, cuda_reference_key, parse, reference_key, save, load, MAGIC};

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Debug)]
    struct V {
        n: u32,
        pad: u32,
        ms: [f64; 3],
    }
    impl super::Pod for V {}

    /// A kept value reads back whole and any other length or tag is
    /// refused (upstream cost_cache.zig:89 — mirrored).
    #[test]
    fn the_kept_value_reads_back_whole() {
        let v = V {
            n: 3,
            pad: 0,
            ms: [33.56, 34.1, 37.3],
        };
        let src =
            unsafe { std::slice::from_raw_parts(&v as *const V as *const u8, std::mem::size_of::<V>()) };
        let bytes = [MAGIC.as_slice(), src].concat();
        let got: V = parse(&bytes).unwrap();
        assert_eq!(got.n, 3);
        assert_eq!(got.ms, [33.56, 34.1, 37.3]);
        assert!(parse::<V>(&bytes[0..bytes.len() - 1]).is_none());
        let mut tagged = bytes.clone();
        tagged[0] = b'X';
        assert!(parse::<V>(&tagged).is_none());
    }

    /// Shared build identity separates executable, backend, chip and
    /// model shape (upstream cost_cache.zig:100 — the exact digests
    /// mirrored).
    #[test]
    fn the_build_key_separates_its_parts() {
        let parts = [
            "nemotron-cuda",
            "NVIDIA GB10",
            "sm121 cuda13000 23/2688/131072/128/16384 draft1 own",
        ];
        let k = build_key(b"engine-bytes", &parts);
        assert_eq!(
            crate::cost_cache::hex(&k),
            "7bde80f25c6c8b5bc0ebeb0076bfcd874bf7d7d7382b12599b42c91b25e4b23f"
        );
        assert_ne!(k, build_key(b"other-engine", &parts));
        for i in 0..parts.len() {
            let mut changed = parts.to_vec();
            changed[i] = "another part";
            assert_ne!(k, build_key(b"engine-bytes", &changed));
        }
        assert_ne!(
            build_key(b"e", &["ab", "c"]),
            build_key(b"e", &["a", "bc"])
        );
    }

    /// CUDA reference identity retains the existing newline-delimited
    /// hash (upstream cost_cache.zig:113 — mirrored).
    #[test]
    fn the_cuda_reference_key_keeps_its_hash() {
        let parts = [
            "nemotron-cuda",
            "NVIDIA GB10",
            "sm121 cuda13000 23/2688/131072/128/16384 draft1 own",
        ];
        let k = cuda_reference_key(&parts);
        assert_eq!(
            crate::cost_cache::hex(&k),
            "05bf67c358f200cc54686bcaa5890a607f39f392c8059d84314fdc24608102ff"
        );
        assert_ne!(k, reference_key(&parts));
    }

    /// A save reads back through the same key (the port's file walk).
    #[test]
    fn a_save_reads_back() {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct T {
            v: [f64; 4],
        }
        impl super::Pod for T {}
        let k = [7u8; 32];
        let v = T {
            v: [1.0, 2.0, 3.0, 4.0],
        };
        save(&k, &v);
        let got: T = load(&k).expect("the saved value");
        assert_eq!(got.v, [1.0, 2.0, 3.0, 4.0]);
    }
}
