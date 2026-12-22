//! Streaming native-inspection validation over the same records used by the
//! GLM and Flash Next loaders.
//!
//! Port of `zig/src/cli/tfq3_validate.zig` (68 lines).

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use tensorfold_core::tfq3_format::{self as format, LayerHeader, NonMoeHeader};
use tensorfold_flashnext::tfq3_check as flashnext;
use tensorfold_glm::tfq3_check as glm;

/// What a validated shard is.
///
/// Upstream: `tfq3_validate.zig:7  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dense,
    Layer,
}

/// What validation found.
///
/// Upstream: `tfq3_validate.zig:8  pub const Info`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub kind: Kind,
    pub tensors: u32,
    pub layer: u32,
    pub experts: u32,
}

/// Why a shard was refused: a family's validator, the file's I/O, or a layer
/// file's name.
#[derive(Debug)]
pub enum Error {
    Glm(glm::Error),
    Flashnext(flashnext::Error),
    Io(std::io::Error),
    Tfq3Layer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Glm(e) => write!(f, "{e}"),
            Error::Flashnext(e) => write!(f, "{e}"),
            Error::Io(e) => write!(f, "{e}"),
            Error::Tfq3Layer => f.write_str("Tfq3Layer"),
        }
    }
}

impl std::error::Error for Error {}

impl From<glm::Error> for Error {
    fn from(e: glm::Error) -> Self {
        Error::Glm(e)
    }
}

impl From<flashnext::Error> for Error {
    fn from(e: flashnext::Error) -> Self {
        Error::Flashnext(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// The shared PWV3 table validation, including all finite floats and halves.
///
/// Upstream: `tfq3_validate.zig:14  pub fn tables`.
///
/// # Errors
/// The GLM validator's refusal.
pub fn tables(bytes: &[u8]) -> Result<(), glm::Error> {
    glm::tables(bytes)
}

/// `len` bytes at `off`, the whole of them or a truncation.
fn read_at(file: &mut std::fs::File, off: usize, len: usize) -> Result<Vec<u8>, Error> {
    let mut bytes = vec![0u8; len];
    file.seek(SeekFrom::Start(off as u64))?;
    file.read_exact(&mut bytes).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::Glm(glm::Error::Tfq3Truncated)
        } else {
            Error::Io(e)
        }
    })?;
    Ok(bytes)
}

/// `layer_NN.tffpw`'s NN.
fn filename_layer(path: &Path) -> Result<u32, Error> {
    let base = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or(Error::Tfq3Layer)?;
    let digits = base
        .strip_prefix("layer_")
        .and_then(|s| s.strip_suffix(".tffpw"))
        .ok_or(Error::Tfq3Layer)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::Tfq3Layer);
    }
    digits.parse().map_err(|_| Error::Tfq3Layer)
}

/// Validates all metadata, sections, tensor extents and filename identity
/// without mapping or reading the weight body.
///
/// Upstream: `tfq3_validate.zig:35  pub fn shard`.
///
/// # Errors
/// The family validator's refusal, the file's I/O, or a layer file's name.
pub fn shard(path: &Path, file_size: u64) -> Result<Info, Error> {
    let file_len = usize::try_from(file_size).map_err(|_| glm::Error::Tfq3Overflow)?;
    let mut file = std::fs::File::open(path)?;
    let mut magic_bytes = [0u8; 8];
    file.read_exact(&mut magic_bytes).map_err(|_| glm::Error::Tfq3Truncated)?;
    let magic = u32::from_le_bytes(magic_bytes[..4].try_into().expect("4 bytes"));
    if magic == format::MAGIC_NONMOE {
        let mut head = vec![0u8; format::NON_MOE_HEADER_BYTES];
        file.seek(SeekFrom::Start(0))?;
        file.read_exact(&mut head).map_err(|_| glm::Error::Tfq3Truncated)?;
        let mut words: usize = 0;
        let mut halfs: usize = 0;
        let layout = glm::non_moe_header(&head, file_len, &mut words, &mut halfs)?;
        let meta = read_at(&mut file, layout.metas.off, layout.metas.len)?;
        glm::non_moe_records(&meta, layout, words, halfs, true)?;
        let h = NonMoeHeader::read(&head).ok_or(glm::Error::Tfq3Truncated)?;
        return Ok(Info { kind: Kind::Dense, tensors: h.num_tensors, layer: 0, experts: 0 });
    }
    if magic != format::MAGIC_LAYER {
        return Err(glm::Error::UnsupportedQuantization.into());
    }
    let mut head = vec![0u8; format::LAYER_HEADER_BYTES];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut head).map_err(|_| glm::Error::Tfq3Truncated)?;
    let h = LayerHeader::read(&head).ok_or(glm::Error::Tfq3Truncated)?;
    let named_layer = if path.file_name().and_then(|n| n.to_str()) == Some("mtp_00.tffpw") {
        None
    } else {
        Some(filename_layer(path)?)
    };
    if h.hidden_size == glm::EXPERT_HIDDEN && h.moe_inter == glm::EXPERT_INTER {
        let want = glm::LayerWant {
            layer: named_layer.ok_or(Error::Tfq3Layer)? as usize,
            experts: h.num_experts as usize,
            hidden: h.hidden_size as usize,
            inter: h.moe_inter as usize,
        };
        let mut layout = glm::layer_header(&head, file_len, want)?;
        let meta = read_at(&mut file, layout.meta.off, layout.meta.len)?;
        glm::layer_experts(
            &meta,
            &mut layout,
            h.num_experts as usize,
            h.hidden_size as usize,
            h.moe_inter as usize,
        )?;
    } else if h.hidden_size == flashnext::HIDDEN_SIZE
        && h.moe_inter == flashnext::MOE_INTER
        && h.num_experts == flashnext::NUM_EXPERTS
    {
        let mut layout = flashnext::header(&head, file_len, named_layer)?;
        let meta = read_at(&mut file, layout.meta.off, layout.meta.len)?;
        flashnext::experts(&meta, &mut layout)?;
    } else {
        return Err(glm::Error::Tfq3Geometry.into());
    }
    Ok(Info {
        kind: Kind::Layer,
        tensors: h.num_tensors,
        layer: h.layer_idx,
        experts: h.num_experts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-tfq3-validate-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The port adds this walk (upstream has none): the layer file's name and
    /// a short or foreign shard refused.
    #[test]
    fn a_layer_files_name_and_a_bad_shard_refuse() {
        let dir = scratch("names");
        assert_eq!(filename_layer(&dir.join("layer_07.tffpw")).unwrap(), 7);
        assert_eq!(filename_layer(&dir.join("layer_.tffpw")).err().map(|e| e.to_string()), Some("Tfq3Layer".into()));
        assert_eq!(filename_layer(&dir.join("mtp_00.tffpw")).err().map(|e| e.to_string()), Some("Tfq3Layer".into()));
        assert_eq!(filename_layer(&dir.join("layer_1x.tffpw")).err().map(|e| e.to_string()), Some("Tfq3Layer".into()));
        assert_eq!(filename_layer(&dir.join("weights.safetensors")).err().map(|e| e.to_string()), Some("Tfq3Layer".into()));
        // a short file is truncated; a foreign magic is unsupported
        let short = dir.join("layer_00.tffpw");
        std::fs::write(&short, b"TFPW").unwrap();
        assert_eq!(shard(&short, 4).err().map(|e| e.to_string()), Some("Tfq3Truncated".into()));
        let mut foreign = vec![0u8; 64];
        foreign[..4].copy_from_slice(b"NOPE");
        std::fs::write(&short, &foreign).unwrap();
        assert_eq!(shard(&short, 64).err().map(|e| e.to_string()), Some("UnsupportedQuantization".into()));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
