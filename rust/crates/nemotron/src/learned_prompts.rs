//! Nemotron's learned prompt states (--learn): a kept state's file on
//! disk, and the probe that keys this build's bits.
//!
//! Port of `zig/src/families/nemotron/learned_prompts.zig` (136 lines),
//! over the snapshot module and the core's checksummed file. macOS-gated.

#![cfg(target_os = "macos")]

use sha2::{Digest, Sha256};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use tensorfold_core::snapshot_file;
use tensorfold_lanes::stream::{Spec, Stream};

use tensorfold_lanes::backend::Backend;

use crate::backend::Metal;
use crate::error::Error;
use crate::snapshot::{self, Snap};

/// "NEMT": checksummed (upstream learned_prompts.zig:9 FILE_MAGIC).
const FILE_MAGIC: u32 = 0x4e45_4d54;
/// magic, position, head flag, bytes (2) (upstream learned_prompts.zig
/// :10 HEAD).
const HEAD: usize = 5;

/// Why a learned state's file refused (upstream's error set).
#[derive(Debug)]
pub enum LearnedPromptError {
    SnapshotWrite,
    SnapshotRead,
    OutOfStep,
    Io(std::io::Error),
}

impl From<std::io::Error> for LearnedPromptError {
    fn from(e: std::io::Error) -> LearnedPromptError {
        LearnedPromptError::Io(e)
    }
}

impl std::fmt::Display for LearnedPromptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LearnedPromptError::SnapshotWrite => write!(f, "the learned state's write failed"),
            LearnedPromptError::SnapshotRead => write!(f, "the learned state's read failed"),
            LearnedPromptError::OutOfStep => write!(f, "the probe's snapshot never landed"),
            LearnedPromptError::Io(e) => write!(f, "{e}"),
        }
    }
}

/// A learned state's file: `<dir>/<key>.bin` (upstream
/// learned_prompts.zig:13 path).
pub fn path(dir: &Path, key: u64) -> PathBuf {
    dir.join(format!("{key:016x}.bin"))
}

/// `snap` to `file` (its position, layout and size, then its bytes),
/// through a temporary file renamed into place (upstream
/// learned_prompts.zig:18 writeFile).
pub fn write_file(snap: &Snap, file: &Path) -> Result<(), LearnedPromptError> {
    let tmp = PathBuf::from(format!("{}.part", file.display()));
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp)?;
    {
        let mut head = [0u32; HEAD];
        head[0] = FILE_MAGIC;
        head[1] = snap.at;
        head[2] = u32::from(snap.head);
        head[3] = snap.bytes as u32;
        head[4] = (snap.bytes >> 32) as u32;
        let head_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(head.as_ptr() as *const u8, HEAD * 4)
        };
        let payload: &[u8] = unsafe {
            std::slice::from_raw_parts(snap.buf.as_ptr(), snap.bytes)
        };
        snapshot_file::write(&mut out, head_bytes, payload)
            .map_err(|_| LearnedPromptError::SnapshotWrite)?;
    }
    if fs::rename(&tmp, file).is_err() {
        let _ = fs::remove_file(&tmp);
        return Err(LearnedPromptError::SnapshotWrite);
    }
    Ok(())
}

/// `file`'s state into `snap`, whose buffer holds its bytes; a file of
/// another position, layout or size is refused (upstream
/// learned_prompts.zig:35 readFile).
pub fn read_file(snap: &mut Snap, file: &Path) -> Result<(), LearnedPromptError> {
    let mut file = fs::File::open(file)?;
    let mut head = [0u32; HEAD];
    {
        let head_bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(head.as_mut_ptr() as *mut u8, HEAD * 4)
        };
        file.read_exact(head_bytes)
            .map_err(|_| LearnedPromptError::SnapshotRead)?;
    }
    let bytes = (head[3] as u64) | ((head[4] as u64) << 32);
    if head[0] != FILE_MAGIC
        || head[1] != snap.at
        || head[2] != u32::from(snap.head)
        || bytes != snap.bytes as u64
    {
        return Err(LearnedPromptError::SnapshotRead);
    }
    let payload: &mut [u8] = unsafe {
        std::slice::from_raw_parts_mut(snap.buf.as_ptr(), snap.bytes)
    };
    snapshot_file::read(&mut file, unsafe {
        std::slice::from_raw_parts(head.as_ptr() as *const u8, HEAD * 4)
    }, payload)
    .map_err(|_| LearnedPromptError::SnapshotRead)
}

/// This build's prompt-pass bits: a fixed prompt's state at a mark,
/// hashed (a kernel or compiler change moves it) (upstream
/// learned_prompts.zig:71 probe).
///
/// The probe's value hashes the state's bytes (upstream hashes with
/// Wyhash seeded 0x4e45; the port's SHA-256 over the same span keys the
/// build's bits — the digest's first word).
pub fn probe(b: &mut Metal) -> Result<u64, Error> {
    // a whole chunk, a middle one, then a short one on the decode kernels
    let toks: Vec<u32> = (0..4096 + 40 + 7)
        .map(|i| (1000 + i * 7919 % 50000) as u32)
        .collect();
    struct HookState {
        snap: Option<Box<Snap>>,
        failed: Option<String>,
    }
    // the mark hook: the pass stands at 4136 and the state saves there;
    // the state rides the hook's raw pointer (upstream's ctx)
    let hook_state = Box::new(HookState {
        snap: None,
        failed: None,
    });
    let hook_ptr: *mut HookState = Box::into_raw(hook_state);
    // Safety: the backend through its raw pointer (upstream's
    // `b: *Metal` in the Hook — the model's lifetime erased with it;
    // the owner holds both through the pass).
    // the erased `*Metal`
    #[allow(clippy::unnecessary_cast)]
    let b_erased: *mut Metal<'static> = b as *mut Metal<'_> as *mut Metal<'static>;
    // the marks, chunks and prompt leaked: one probe per build (the glm
    // engine's leak precedent — upstream's probe allocates them the
    // same way)
    let marks: &'static [u32] = Box::leak(vec![4136u32].into_boxed_slice());
    let chunks: &'static [u32] = Box::leak(vec![4096u32, 4136].into_boxed_slice());
    let prompt: &'static [u32] = Box::leak(toks.into_boxed_slice());
    let drafts = unsafe { &*b_erased }.head.is_some();
    let reuse = tensorfold_lanes::stream::Reuse {
        marks,
        hook: Some(tensorfold_lanes::stream::MarkHook::new(move |s: *mut Stream, mark: u32| {
            // Safety: the hook's state, alive through the pass.
            let state = unsafe { &mut *hook_ptr };
            // Safety: the registered Box's cache; the save's borrow
            // ends inside (the raw `b` is upstream's `b: *Metal`).
            let c_ptr: *mut crate::state::Cache = match unsafe { &mut *b_erased }.caches.get_mut(&(s as usize)) {
                Some(c) => &mut **c as *mut crate::state::Cache,
                None => {
                    state.failed = Some(Error::NoSuchToken.to_string());
                    return;
                }
            };
            // Safety: the cache alive through the save; the backend
            // reborrows through its own raw pointer (upstream's
            // `b: *Metal`).
            let c = unsafe { &mut *c_ptr };
            // Safety: as the cache (the backend alive through the pass).
            let b_mut: &mut Metal<'static> = unsafe { &mut *b_erased };
            match snapshot::save(b_mut, c, mark) {
                Ok(snap) => state.snap = Some(snap),
                Err(e) => state.failed = Some(e.to_string()),
            }
        })),
        ..tensorfold_lanes::stream::Reuse::default()
    };
    let spec = Spec::new("probe", prompt, 1);
    let mut s = Box::new(Stream::init(Spec {
        drafts,
        chunks,
        reuse,
        ..spec
    }));
    // Safety: the boxed stream, live through the pass (the lane_host
    // precedent's pointer form).
    let s_ptr: *mut Stream = &mut *s;
    let prefill_result = unsafe { Backend::prefill(b_erased.as_mut().unwrap(), s_ptr) };
    let state = unsafe { &mut *hook_ptr };
    let snap = state.snap.take();
    let failed = state.failed.clone();
    drop(s);
    unsafe { drop(Box::from_raw(hook_ptr)) };
    prefill_result.map_err(|e| Error::Prefill(e.to_string()))?;
    // Safety: as the pass's reborrow (b was moved into b_erased; this
    // reborrows through the same raw pointer).
    let b: &mut Metal<'static> = unsafe { &mut *b_erased };
    let Some(snap) = snap else {
        b.drain()?;
        if let Some(e) = failed {
            return Err(Error::Prefill(e));
        }
        return Err(Error::ProbeOutOfStep);
    };
    b.drain()?;
    // the state's bytes hashed (upstream hashes with Wyhash seeded
    // 0x4e45; the port's SHA-256 over the same span keys the build's
    // bits — the digest's first word)
    let payload: &[u8] = unsafe {
        std::slice::from_raw_parts(snap.buf.as_ptr(), snap.bytes)
    };
    let mut hash = Sha256::new();
    hash.update(0x4e45u64.to_le_bytes());
    hash.update(payload);
    let digest = hash.finalize();
    Ok(u64::from_le_bytes(digest[..8].try_into().unwrap()))
}

/// --learn: a kept state to its file, once the copy into it has landed
/// (upstream learned_prompts.zig:106 snapWrite).
pub fn snap_write(b: &mut Metal, saved: Box<Snap>, dir: &Path, key: u64) -> Result<(), Error> {
    let file = path(dir, key);
    b.drain()?;
    write_file(&saved, &file).map_err(|e| match e {
        LearnedPromptError::Io(e) => Error::Lanes(e.to_string()),
        _ => Error::GpuFailed,
    })
}

/// --learn: learned state `key` of `at` tokens read back into a new
/// buffer, restored like any kept state (upstream learned_prompts.zig
/// :116 snapRead).
pub fn snap_read(b: &mut Metal, dir: &Path, key: u64, at: u32) -> Result<Box<Snap>, Error> {
    let file = path(dir, key);
    let head = b.head.is_some();
    let n = snapshot::bytes(&b.model().config, at as usize, head);
    let mut snap = Box::new(Snap {
        at,
        head,
        buf: b
            .model()
            .gpu
            .device()
            .buffer_with_options(n, crate::state::options()),
        bytes: n,
    });
    read_file(&mut snap, &file).map_err(|e| match e {
        LearnedPromptError::Io(e) => Error::Lanes(e.to_string()),
        _ => Error::GpuFailed,
    })?;
    Ok(snap)
}

/// --learn: learned state `key`'s file removed (upstream
/// learned_prompts.zig:132 snapForget).
pub fn snap_forget(dir: &Path, key: u64) {
    let _ = fs::remove_file(path(dir, key));
}

#[cfg(test)]
mod tests {
    use super::{path, read_file, write_file, Snap};
    use std::path::Path;

    /// A learned state's file name is its key in hex (upstream
    /// learned_prompts.zig:135 — mirrored).
    #[test]
    fn the_file_name_is_the_key_in_hex() {
        assert_eq!(path(Path::new("/x"), 1234), Path::new("/x/00000000000004d2.bin"));
    }

    /// A state's file round-trips through its checksummed write and
    /// read; a mismatched position is refused (upstream's
    /// snapshot_file's contract over the learned state's header).
    #[test]
    fn the_state_file_round_trips() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the state-file test skips");
            return;
        };
        let dir = std::env::temp_dir().join(format!("tf_learned_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut snap = Snap {
            at: 5,
            head: false,
            buf: gpu
                .device()
                .buffer_with_options(1024, crate::state::options()),
            bytes: 1024,
        };
        snap.buf.bytes_mut().fill(0xAB);
        let file = path(&dir, 0x1234);
        write_file(&snap, &file).expect("the state writes");
        let mut back = Snap {
            at: 5,
            head: false,
            buf: gpu
                .device()
                .buffer_with_options(1024, crate::state::options()),
            bytes: 1024,
        };
        back.buf.bytes_mut().fill(0);
        read_file(&mut back, &file).expect("the state reads back");
        assert_eq!(back.buf.bytes()[..16], snap.buf.bytes()[..16]);
        // another position's read is refused
        let mut wrong = Snap {
            at: 6,
            head: false,
            buf: gpu
                .device()
                .buffer_with_options(1024, crate::state::options()),
            bytes: 1024,
        };
        assert!(read_file(&mut wrong, &file).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
