//! Host-only TFQ3 sidecar discovery, checking, and byte sizing.
//!
//! Port of `zig/src/families/flashnext/tfq3_files.zig:5-118` on
//! `tfq3_check`; malformed sidecars never count by filename alone.

use crate::tfq3_check as check;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const MAX_LAYERS: usize = 48;
pub const FORMAT: &str = "tfq3";

#[derive(Debug)]
pub enum Error {
    Check {
        path: PathBuf,
        source: check::Error,
    },
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Check { path, source } => write!(f, "TFQ3 {}: {source}", path.display()),
            Self::Io { path, source } => write!(f, "TFQ3 {}: {source}", path.display()),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Check { source, .. } => Some(source),
            Self::Io { source, .. } => Some(source),
        }
    }
}

fn io(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.to_path_buf(),
        source,
    }
}
fn check_at(path: &Path, source: check::Error) -> Error {
    Error::Check {
        path: path.to_path_buf(),
        source,
    }
}

pub fn stat_size(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}
pub fn layer_size(dir: &Path, layer: usize) -> Option<u64> {
    stat_size(&dir.join(format!("layer_{layer:02}.tffpw")))
}
pub fn mtp_size(dir: &Path) -> Option<u64> {
    stat_size(&dir.join("mtp_00.tffpw"))
}
pub fn tables_size(dir: &Path) -> Option<u64> {
    stat_size(&dir.join("pw_v3_tables.bin"))
}
pub fn has_layer(dir: &Path, layer: usize) -> bool {
    layer_size(dir, layer).is_some()
}
pub fn has_mtp(dir: &Path) -> bool {
    mtp_size(dir).is_some()
}

/// A tables file alone turns nothing on.
pub fn has_records(dir: &Path, num_layers: usize) -> bool {
    (0..num_layers.min(MAX_LAYERS)).any(|i| has_layer(dir, i)) || has_mtp(dir)
}

fn read_exact_at(
    file: &mut std::fs::File,
    off: u64,
    bytes: &mut [u8],
    path: &Path,
) -> Result<(), Error> {
    file.seek(SeekFrom::Start(off)).map_err(|e| io(path, e))?;
    file.read_exact(bytes).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            check_at(path, check::Error::Tfq3Truncated)
        } else {
            io(path, e)
        }
    })
}

/// Check one shard's header and expert metadata by position, without mapping
/// or reading the weight payload.
pub fn check_shard(path: &Path, layer: Option<u32>) -> Result<Option<check::Layout>, Error> {
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io(path, e)),
    };
    let len = file.metadata().map_err(|e| io(path, e))?.len();
    let len_usize = usize::try_from(len).map_err(|_| check_at(path, check::Error::Tfq3Overflow))?;
    if len_usize < check::HEADER_BYTES {
        return Err(check_at(path, check::Error::Tfq3Truncated));
    }
    let mut head = [0u8; check::HEADER_BYTES];
    read_exact_at(&mut file, 0, &mut head, path)?;
    let mut layout = check::header(&head, len_usize, layer).map_err(|e| check_at(path, e))?;
    let mut meta = vec![0u8; layout.meta.len];
    read_exact_at(&mut file, layout.meta.off as u64, &mut meta, path)?;
    check::experts(&meta, &mut layout).map_err(|e| check_at(path, e))?;
    Ok(Some(layout))
}

/// Check the table's complete declared table bytes, allowing a larger padded file.
pub fn check_tables(dir: &Path) -> Result<Option<u64>, Error> {
    let path = dir.join("pw_v3_tables.bin");
    let file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io(&path, e)),
    };
    let len = file.metadata().map_err(|e| io(&path, e))?.len();
    let mut bytes = Vec::with_capacity(check::TABLE_BYTES);
    file.take(check::TABLE_BYTES as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| io(&path, e))?;
    check::tables(
        &bytes,
        usize::try_from(len).map_err(|_| check_at(&path, check::Error::Tfq3Overflow))?,
    )
    .map_err(|e| check_at(&path, e))?;
    Ok(Some(len))
}

#[derive(Clone, Debug)]
pub struct Presence {
    pub layers: [bool; MAX_LAYERS],
    pub mtp: bool,
    pub any: bool,
    pub total_bytes: u64,
    pub routed_bytes: u64,
}

impl Default for Presence {
    fn default() -> Self {
        Self {
            layers: [false; MAX_LAYERS],
            mtp: false,
            any: false,
            total_bytes: 0,
            routed_bytes: 0,
        }
    }
}

/// Each present shard is validated before it contributes a byte.
pub fn scan(dir: &Path, num_layers: usize) -> Result<Presence, Error> {
    let mut presence = Presence::default();
    for i in 0..num_layers.min(MAX_LAYERS) {
        let path = dir.join(format!("layer_{i:02}.tffpw"));
        if check_shard(&path, Some(i as u32))?.is_none() {
            continue;
        }
        let Some(size) = layer_size(dir, i) else {
            continue;
        };
        presence.layers[i] = true;
        presence.any = true;
        presence.routed_bytes = presence.routed_bytes.saturating_add(size);
        presence.total_bytes = presence.total_bytes.saturating_add(size);
    }
    let mtp = dir.join("mtp_00.tffpw");
    if check_shard(&mtp, None)?.is_some() {
        if let Some(size) = mtp_size(dir) {
            presence.mtp = true;
            presence.any = true;
            presence.routed_bytes = presence.routed_bytes.saturating_add(size);
            presence.total_bytes = presence.total_bytes.saturating_add(size);
        }
    }
    if presence.any {
        let size = check_tables(dir)?
            .ok_or_else(|| check_at(&dir.join("pw_v3_tables.bin"), check::Error::Tfq3Table))?;
        presence.total_bytes = presence.total_bytes.saturating_add(size);
    }
    Ok(presence)
}
