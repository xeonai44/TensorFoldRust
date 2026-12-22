//! PWV3's declared row signs (the host encoding check used by TFQ3 tables).
//! Port of `zig/src/core/tfq3_row_signs.zig:5-17`.

pub const MAGIC: u32 = 0x3153_5254;
pub const LIMIT: u32 = 16_384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Encoding {
    Unmarked = 0,
    Absolute = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTfq3RowSigns,
    AmbiguousTfq3RowSigns,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidTfq3RowSigns => "invalid TFQ3 row-sign declaration",
            Self::AmbiguousTfq3RowSigns => "ambiguous TFQ3 row signs",
        })
    }
}
impl std::error::Error for Error {}

pub fn from_tables(bytes: &[u8]) -> Result<Encoding, Error> {
    if bytes.len() < 40 {
        return Err(Error::InvalidTfq3RowSigns);
    }
    let tag = u32::from_le_bytes(
        bytes[32..36]
            .try_into()
            .map_err(|_| Error::InvalidTfq3RowSigns)?,
    );
    let encoding = u32::from_le_bytes(
        bytes[36..40]
            .try_into()
            .map_err(|_| Error::InvalidTfq3RowSigns)?,
    );
    match (tag, encoding) {
        (0, 0) => Ok(Encoding::Unmarked),
        (MAGIC, 1) => Ok(Encoding::Absolute),
        _ => Err(Error::InvalidTfq3RowSigns),
    }
}

/// The line describing a tensor whose row signs are ambiguous.
///
/// Upstream: `tfq3_row_signs.zig:19  pub fn describe` (a writer there).
#[must_use]
pub fn describe(name: &str, r: usize, c: usize) -> String {
    format!(
        "GLM TFQ3 nonmoe tensor {name} ({r}x{c}) exceeds {LIMIT} rows and has no ABSOLUTE row-sign declaration (PWV3 TRS1); re-encode from original weights with a TFQ converter that writes the TRS1 ABSOLUTE declaration"
    )
}

/// Refuse an oversized GLM nonmoe tensor whose row signs are not declared
/// ABSOLUTE (the height refusal is GLM's alone).
///
/// Upstream: `tfq3_row_signs.zig:23  pub fn checkGlmNonMoe` (it logs
/// [`describe`] outside tests; the port leaves the line to the caller).
///
/// # Errors
/// [`Error::AmbiguousTfq3RowSigns`].
pub fn check_glm_non_moe(
    enc: Encoding,
    name: &str,
    r: usize,
    c: usize,
    bits: u32,
) -> Result<(), Error> {
    if enc == Encoding::Absolute || r <= LIMIT as usize || !crate::tfq3_format::valid_bits(bits) {
        return Ok(());
    }
    let _ = (name, c); // the caller can name the tensor with `describe`
    Err(Error::AmbiguousTfq3RowSigns)
}

/// The directory reads' refusal: a file's I/O, the row-sign declaration, or a
/// malformed nonmoe shard.
#[derive(Debug)]
pub enum DirectoryError {
    Io(std::io::Error),
    Signs(Error),
    /// The nonmoe shard's header or records are malformed.
    InvalidTfq3Shard,
}

impl std::fmt::Display for DirectoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DirectoryError::Io(e) => write!(f, "{e}"),
            DirectoryError::Signs(e) => write!(f, "{e}"),
            DirectoryError::InvalidTfq3Shard => f.write_str("InvalidTfq3Shard"),
        }
    }
}

impl std::error::Error for DirectoryError {}

impl From<std::io::Error> for DirectoryError {
    fn from(e: std::io::Error) -> Self {
        DirectoryError::Io(e)
    }
}

impl From<Error> for DirectoryError {
    fn from(e: Error) -> Self {
        DirectoryError::Signs(e)
    }
}

/// The row-sign encoding a checkpoint directory's PWV3 table declares
/// (Unmarked when the table is absent).
///
/// Upstream: `tfq3_row_signs.zig:34  pub fn readDirectory`.
///
/// # Errors
/// The table's I/O, or its declaration's refusal.
pub fn read_directory(dir: &std::path::Path) -> Result<Encoding, DirectoryError> {
    use std::io::Read;
    let path = dir.join("pw_v3_tables.bin");
    let mut file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Encoding::Unmarked),
        Err(e) => return Err(e.into()),
    };
    let mut bytes = [0u8; 40];
    if file.read_exact(&mut bytes).is_err() {
        return Err(Error::InvalidTfq3RowSigns.into());
    }
    Ok(from_tables(&bytes)?)
}

/// The GLM directory's nonmoe shard against its table's declaration; called by
/// GLM's loaders before table or weight allocation (routed TFPW and other
/// filenames are untouched).
///
/// Upstream: `tfq3_row_signs.zig:45  pub fn glmNonMoeDirectory`.
///
/// # Errors
/// The table's refusal, or [`DirectoryError::InvalidTfq3Shard`] for a shard
/// whose records leave the file.
pub fn glm_non_moe_directory(dir: &std::path::Path) -> Result<(), DirectoryError> {
    use std::io::{Read, Seek, SeekFrom};
    let path = dir.join("nonmoe.tffpw");
    let mut file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let mut head = [0u8; 64];
    if file.read_exact(&mut head).is_err() {
        return Ok(()); // the existing structural validator diagnoses it
    }
    let magic = u32::from_le_bytes(head[0..4].try_into().expect("4 bytes"));
    let version = u32::from_le_bytes(head[4..8].try_into().expect("4 bytes"));
    if magic != crate::tfq3_format::MAGIC_NONMOE || version != crate::tfq3_format::FORMAT_VERSION {
        return Ok(());
    }
    let encoding = read_directory(dir)?;
    if encoding == Encoding::Absolute {
        return Ok(());
    }
    let count = u32::from_le_bytes(head[8..12].try_into().expect("4 bytes"));
    let off = u64::from_le_bytes(head[16..24].try_into().expect("8 bytes"));
    let end = off
        .checked_add(u64::from(count) * 128)
        .ok_or(DirectoryError::InvalidTfq3Shard)?;
    let len = file.metadata()?.len();
    if off < head.len() as u64 || end > len {
        return Err(DirectoryError::InvalidTfq3Shard);
    }
    let mut meta = [0u8; 128];
    for i in 0..count {
        file.seek(SeekFrom::Start(off + u64::from(i) * 128))?;
        if file.read_exact(&mut meta).is_err() {
            return Err(DirectoryError::InvalidTfq3Shard);
        }
        let stop = meta[..80].iter().position(|&b| b == 0).unwrap_or(80);
        let name = String::from_utf8_lossy(&meta[..stop]);
        let r = u32::from_le_bytes(meta[80..84].try_into().expect("4 bytes")) as usize;
        let c = u32::from_le_bytes(meta[84..88].try_into().expect("4 bytes")) as usize;
        let bits = u32::from_le_bytes(meta[88..92].try_into().expect("4 bytes"));
        check_glm_non_moe(encoding, &name, r, c, bits)?;
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_markers_pin() {
        assert_eq!(Encoding::Unmarked, from_tables(&[0u8; 40]).unwrap());
        let mut absolute = [0u8; 40];
        absolute[32..36].copy_from_slice(&MAGIC.to_le_bytes());
        absolute[36..40].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(Encoding::Absolute, from_tables(&absolute).unwrap());
        absolute[36..40].copy_from_slice(&2u32.to_le_bytes());
        assert!(from_tables(&absolute).is_err());
        assert!(from_tables(&[0u8; 39]).is_err());
    }

    /// Mirrors `tfq3_row_signs_test.zig:18`: GLM-only policy and the named
    /// re-encoding remedy.
    #[test]
    fn glm_policy_and_the_named_reencoding_remedy() {
        assert!(check_glm_non_moe(Encoding::Unmarked, "lm_head", 8192, 128, 4).is_ok());
        assert!(check_glm_non_moe(Encoding::Unmarked, "lm_head", 16384, 128, 4).is_ok());
        assert_eq!(
            check_glm_non_moe(Encoding::Unmarked, "lm_head", 16512, 128, 4),
            Err(Error::AmbiguousTfq3RowSigns)
        );
        assert!(check_glm_non_moe(Encoding::Absolute, "lm_head", 16512, 128, 4).is_ok());
        let text = describe("lm_head", 16512, 128);
        for want in [
            "GLM TFQ3 nonmoe",
            "lm_head",
            "16512x128",
            "16384",
            "TFQ converter",
            "TRS1",
            "no ABSOLUTE",
            "re-encode from original weights",
        ] {
            assert!(text.contains(want), "{want} in {text}");
        }
    }

    /// The port adds this walk (upstream has none): the directory reads take a
    /// missing table as unmarked, and a shard's oversized record refuses until
    /// the table declares ABSOLUTE.
    #[test]
    fn a_directorys_shard_follows_its_tables_declaration() {
        let dir = std::env::temp_dir().join(format!("tf-row-signs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(read_directory(&dir).unwrap(), Encoding::Unmarked);
        assert!(glm_non_moe_directory(&dir).is_ok()); // no shard: untouched
        // a nonmoe shard with one oversized record at 64
        let mut shard = vec![0u8; 64 + 128];
        shard[0..4].copy_from_slice(&crate::tfq3_format::MAGIC_NONMOE.to_le_bytes());
        shard[4..8].copy_from_slice(&crate::tfq3_format::FORMAT_VERSION.to_le_bytes());
        shard[8..12].copy_from_slice(&1u32.to_le_bytes());
        shard[16..24].copy_from_slice(&64u64.to_le_bytes());
        shard[64..71].copy_from_slice(b"lm_head");
        shard[64 + 80..64 + 84].copy_from_slice(&16512u32.to_le_bytes());
        shard[64 + 84..64 + 88].copy_from_slice(&128u32.to_le_bytes());
        shard[64 + 88..64 + 92].copy_from_slice(&4u32.to_le_bytes());
        std::fs::write(dir.join("nonmoe.tffpw"), &shard).unwrap();
        assert!(matches!(
            glm_non_moe_directory(&dir),
            Err(DirectoryError::Signs(Error::AmbiguousTfq3RowSigns))
        ));
        let mut table = [0u8; 40];
        table[32..36].copy_from_slice(&MAGIC.to_le_bytes());
        table[36..40].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(dir.join("pw_v3_tables.bin"), table).unwrap();
        assert_eq!(read_directory(&dir).unwrap(), Encoding::Absolute);
        assert!(glm_non_moe_directory(&dir).is_ok());
        // a record past the file refuses
        std::fs::write(dir.join("pw_v3_tables.bin"), [0u8; 40]).unwrap();
        let len = shard.len() as u64;
        shard[16..24].copy_from_slice(&len.to_le_bytes());
        std::fs::write(dir.join("nonmoe.tffpw"), &shard).unwrap();
        assert!(matches!(glm_non_moe_directory(&dir), Err(DirectoryError::InvalidTfq3Shard)));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
