//! Host-side multi-rank TP session planning for Hy4-flash (`world` 2 or 4).
//!
//! Port of `zig/src/families/hy4_flash/fp8/tp.zig` (358 lines). The host
//! surface is ported: `Op` codes, `Identity`, `PeerRoom`, `OpenOptions`,
//! `StubSession` (non-Linux behavior), identity file hashing with the
//! `TENSORFOLD_CHECKPOINT_SHA256` override and the `gatherBytes`/`scatterSum`
//! host decisions. The Linux fabric/NCCL session (`LinuxSession`), per-call
//! GPU collectives and `core.checkpoint_identity.fullIdentity` are device /
//! platform runtime and omitted: callers supply the checkpoint digest to
//! [`identity_with_checkpoint`] (or the env override) instead of hashing 267 GiB.
#![allow(non_upper_case_globals)]

use std::path::Path;

use crate::engram::sha256;

pub const max_world: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Hy4UnsupportedWorld,
    BadRank,
    BadCheckpointDigest,
    CheckpointIdentityUnavailable,
    FileNotFound,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Hy4UnsupportedWorld => "Hy4UnsupportedWorld",
            Error::BadRank => "BadRank",
            Error::BadCheckpointDigest => "BadCheckpointDigest",
            Error::CheckpointIdentityUnavailable => "CheckpointIdentityUnavailable",
            Error::FileNotFound => "FileNotFound",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Upstream: `tp.zig:10  pub const Op`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i64)]
pub enum Op {
    Stop = 0,
    OpenSeq = 1,
    ReleaseSeq = 2,
    Forward = 3,
    VerifyRound = 4,
    KeepRound = 5,
    SnapSave = 6,
    SnapRestore = 7,
    SnapDrop = 8,
    ForwardGreedy = 9,
    VerifyRoundGreedy = 10,
    DraftRound = 11,
    VerifyRoundGreedyPlain = 12,
    ForwardPrompt = 13,
    SnapLoad = 14,
    SnapTrim = 15,
    ForwardSample = 16,
    VerifyRoundSample = 17,
    VerifyRoundSamplePlain = 18,
    SetMedia = 19,
    ClearMedia = 20,
    MapPages = 21,
    ReleasePages = 22,
    SnapSaveShare = 23,
    SnapLoadShare = 24,
}

impl Op {
    #[must_use]
    pub fn code(self) -> i64 {
        self as i64
    }
}

/// Upstream: `tp.zig:37  pub const Identity` (`extern struct` in Zig).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Identity {
    pub config: [u8; 32],
    pub index: [u8; 32],
    pub program: [u8; 32],
    pub checkpoint: [u8; 32],
    pub context: u64,
    pub chunk: u64,
    pub world: u64,
    pub layers: u64,
    pub engram_mode: u64,
    pub kv8: u64,
    pub paged: u64,
}

/// Upstream: `tp.zig:52  fn fileHash`.
fn file_hash(path: &Path) -> Result<[u8; 32], Error> {
    let bytes = std::fs::read(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::FileNotFound
        } else {
            Error::Io
        }
    })?;
    Ok(sha256(&bytes))
}

/// Parses `TENSORFOLD_CHECKPOINT_SHA256`: 64 hex digits after trimming
/// whitespace, as upstream's `identity` does.
///
/// Upstream: `tp.zig:68  identity` digest branch.
///
/// # Errors
/// `BadCheckpointDigest` unless the trimmed text is 64 hex digits.
pub fn parse_checkpoint_digest(given: &str) -> Result<[u8; 32], Error> {
    let digest = given.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'));
    if digest.len() != 64 {
        return Err(Error::BadCheckpointDigest);
    }
    let bytes = digest.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i]).ok_or(Error::BadCheckpointDigest)?;
        let lo = hex_nibble(bytes[2 * i + 1]).ok_or(Error::BadCheckpointDigest)?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Computes rank identity given the checkpoint digest (upstream's
/// `core.checkpoint_identity.fullIdentity` or `TENSORFOLD_CHECKPOINT_SHA256`
/// override). Hashes `dir/config.json`, `dir/model.safetensors.index.json`
/// (zero when absent) and the executable path.
///
/// Upstream: `tp.zig:63  pub fn identity`.
///
/// # Errors
/// `BadCheckpointDigest` for an invalid `checkpoint_sha256` override,
/// `FileNotFound`/`Io` for the config or executable, or `Io` for an unreadable index.
#[allow(clippy::too_many_arguments)] // mirrors upstream `identity`'s 8 parameters plus paths
pub fn identity_with_checkpoint(
    dir: &Path,
    executable: &Path,
    context: usize,
    chunk: usize,
    world: usize,
    layers: usize,
    engram_mode: u64,
    kv8: bool,
    paged: bool,
    checkpoint_sha256: Option<&str>,
) -> Result<Identity, Error> {
    let checkpoint = match checkpoint_sha256 {
        Some(given) => parse_checkpoint_digest(given)?,
        None => return Err(Error::CheckpointIdentityUnavailable),
    };
    let config = file_hash(&dir.join("config.json"))?;
    let index = match file_hash(&dir.join("model.safetensors.index.json")) {
        Ok(h) => h,
        Err(Error::FileNotFound) => [0u8; 32],
        Err(e) => return Err(e),
    };
    let program = file_hash(executable)?;
    Ok(Identity {
        config,
        index,
        program,
        checkpoint,
        context: context as u64,
        chunk: chunk as u64,
        world: world as u64,
        layers: layers as u64,
        engram_mode,
        kv8: u64::from(kv8),
        paged: u64::from(paged),
    })
}

/// Upstream: `tp.zig:101  pub const PeerRoom`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerRoom {
    pub bytes: u64,
    pub rank: usize,
}

/// Upstream: `tp.zig:103  pub const OpenOptions`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenOptions {
    pub world: usize,
    pub rank: usize,
    pub master: Option<String>,
    pub master_port: u16,
    pub device: u32,
}

impl Default for OpenOptions {
    fn default() -> OpenOptions {
        OpenOptions {
            world: 1,
            rank: 0,
            master: None,
            master_port: 29550,
            device: 0,
        }
    }
}

/// Upstream: `tp.zig:111  const StubSession` (used on non-Linux).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StubSession {
    pub rank: usize,
    pub world: usize,
    pub full_mesh: bool,
}

impl Default for StubSession {
    fn default() -> StubSession {
        StubSession {
            rank: 0,
            world: 1,
            full_mesh: false,
        }
    }
}

/// Upstream: `tp.zig:125` room agreement for a host-only rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgreedRoom {
    pub min: u64,
    pub peer: Option<PeerRoom>,
}

impl StubSession {
    /// Upstream: `tp.zig:117  StubSession.open`.
    ///
    /// # Errors
    /// Always `Hy4UnsupportedWorld`.
    pub fn open(opts: &OpenOptions, _identity: &Identity) -> Result<StubSession, Error> {
        let _ = opts;
        Err(Error::Hy4UnsupportedWorld)
    }

    /// Upstream: `tp.zig:127  StubSession.agreeRoom`.
    #[must_use]
    pub fn agree_room(&self, local: u64) -> AgreedRoom {
        AgreedRoom {
            min: local,
            peer: None,
        }
    }

    /// Upstream: `tp.zig:131  StubSession.agreeOk`.
    #[must_use]
    pub fn agree_ok(&self, ok: bool) -> bool {
        ok
    }

    /// Upstream: `tp.zig:135  StubSession.gatherBytes`.
    #[must_use]
    pub fn gather_bytes(&self, _max_count: usize) -> usize {
        0
    }
}

/// Host decision halves of `LinuxSession.gatherBytes` and `scatterSum`
/// without a GPU session.
///
/// Upstream: `tp.zig:244  LinuxSession.gatherBytes`, `tp.zig:262  scatterSum`.
#[must_use]
pub fn gather_bytes(world: usize, full_mesh: bool, max_count: usize) -> usize {
    if world <= 2 {
        return 0;
    }
    if !full_mesh {
        return world * max_count * 4;
    }
    max_count * 4
}

/// Upstream: `tp.zig:262  The scatter condition`.
#[must_use]
pub fn scatter_sum(world: usize, full_mesh: bool, count: usize) -> bool {
    world >= 4 && full_mesh && count % world == 0
}

/// Upstream: `tp.zig:232  RoomAgreement selection: smallest peer room`.
#[must_use]
pub fn agree_peer(rooms: &[u64], rank: usize) -> AgreedRoom {
    let mut min_val = rooms.get(rank).copied().unwrap_or(0);
    let mut peer: Option<PeerRoom> = None;
    for (idx, &r) in rooms.iter().enumerate() {
        if r < min_val {
            min_val = r;
        }
        if idx != rank && peer.is_none_or(|p| r < p.bytes) {
            peer = Some(PeerRoom { bytes: r, rank: idx });
        }
    }
    AgreedRoom {
        min: min_val,
        peer,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: std::path::PathBuf,
    }

    impl TempDir {
        fn new() -> TempDir {
            let n = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "tf-hy4-tp-{}-{nanos}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("tmp dir");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Port-added (upstream's only test just referenced declarations, which
    /// need CUDA): op codes, stub session, identity hashing and host planning.
    #[test]
    fn port_added_op_codes_stub_identity_and_planning() {
        assert_eq!(Op::Stop.code(), 0);
        assert_eq!(Op::Forward.code(), 3);
        assert_eq!(Op::SetMedia.code(), 19);
        assert_eq!(Op::SnapLoadShare.code(), 24);
        assert!(std::mem::size_of::<Identity>() >= 128 + 7 * 8);
        let opts = OpenOptions::default();
        assert_eq!(opts.master_port, 29550);
        assert_eq!(max_world, 4);
        let id = Identity {
            config: [0; 32],
            index: [0; 32],
            program: [0; 32],
            checkpoint: [0; 32],
            context: 0,
            chunk: 0,
            world: 2,
            layers: 42,
            engram_mode: 1,
            kv8: 1,
            paged: 0,
        };
        assert_eq!(StubSession::open(&opts, &id), Err(Error::Hy4UnsupportedWorld));
        let stub = StubSession::default();
        assert_eq!(
            stub.agree_room(1024),
            AgreedRoom {
                min: 1024,
                peer: None
            }
        );
        assert!(stub.agree_ok(true));
        assert!(!stub.agree_ok(false));
        assert_eq!(stub.gather_bytes(10_000), 0);
        assert_eq!(gather_bytes(2, true, 100), 0);
        assert_eq!(gather_bytes(4, true, 100), 400);
        assert_eq!(gather_bytes(4, false, 100), 1600);
        assert!(scatter_sum(4, true, 8));
        assert!(!scatter_sum(4, true, 7));
        assert!(!scatter_sum(4, false, 8));
        assert!(!scatter_sum(2, true, 8));
        assert_eq!(
            agree_peer(&[512, 256, 1024, 128], 0),
            AgreedRoom {
                min: 128,
                peer: Some(PeerRoom {
                    bytes: 128,
                    rank: 3
                })
            }
        );
        assert_eq!(
            agree_peer(&[512, 256], 1),
            AgreedRoom {
                min: 256,
                peer: Some(PeerRoom {
                    bytes: 512,
                    rank: 0
                })
            }
        );

        assert!(parse_checkpoint_digest(&"ab".repeat(32)).is_ok());
        assert_eq!(
            parse_checkpoint_digest(&"zz".repeat(32)),
            Err(Error::BadCheckpointDigest)
        );
        assert_eq!(
            parse_checkpoint_digest("abcd"),
            Err(Error::BadCheckpointDigest)
        );
        assert_eq!(
            parse_checkpoint_digest(&format!("  {}\n", "AB".repeat(32))),
            Ok([0xAB; 32])
        );
        assert_eq!(
            parse_checkpoint_digest(&format!("{}\t", "0f".repeat(32))),
            Ok([0x0f; 32])
        );

        let tmp = TempDir::new();
        assert_eq!(
            identity_with_checkpoint(&tmp.path, &tmp.path, 1, 2, 2, 42, 0, false, false, None),
            Err(Error::CheckpointIdentityUnavailable)
        );
        assert_eq!(
            identity_with_checkpoint(
                &tmp.path,
                &tmp.path,
                1,
                2,
                2,
                42,
                0,
                false,
                false,
                Some("bad")
            ),
            Err(Error::BadCheckpointDigest)
        );
        std::fs::write(tmp.path.join("config.json"), b"{}").expect("config");
        let exe = tmp.path.join("program");
        std::fs::write(&exe, b"prog").expect("exe");
        let digest = "0123456789abcdef".repeat(4);
        let got = identity_with_checkpoint(
            &tmp.path,
            &exe,
            4096,
            256,
            4,
            42,
            2,
            true,
            true,
            Some(&digest),
        )
        .expect("identity");
        assert_eq!(got.config, sha256(b"{}"));
        assert_eq!(got.index, [0; 32]); // absent index hashes as zero
        assert_eq!(got.program, sha256(b"prog"));
        let hex8 = [0x01u8, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
        for chunk in got.checkpoint.chunks_exact(8) {
            assert_eq!(chunk, hex8);
        }
        assert_eq!(got.context, 4096);
        assert_eq!(got.chunk, 256);
        assert_eq!(got.world, 4);
        assert_eq!(got.layers, 42);
        assert_eq!(got.engram_mode, 2);
        assert_eq!(got.kv8, 1);
        assert_eq!(got.paged, 1);
        std::fs::write(tmp.path.join("model.safetensors.index.json"), b"idx").expect("index");
        let with_idx = identity_with_checkpoint(
            &tmp.path,
            &exe,
            0,
            0,
            2,
            42,
            0,
            false,
            false,
            Some(&digest),
        )
        .expect("identity");
        assert_eq!(with_idx.index, sha256(b"idx"));
    }
}
