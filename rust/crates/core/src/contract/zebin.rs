//! The .ze_info section of an Intel zebin: the YAML ocloc writes for each
//! kernel of the image.
//!
//! Port of `zig/src/core/contract/zebin.zig` (70 lines).

/// The reader's refusals (upstream's error set without OutOfMemory, which is
/// not a value in Rust).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotAnElf,
    NotZebin,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotAnElf => "NotAnElf",
            Error::NotZebin => "NotZebin",
        })
    }
}

impl std::error::Error for Error {}

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const SHT_ZEINFO: u32 = 0xff00_0011;

fn word<const N: usize>(bytes: &[u8], at: u64) -> Option<[u8; N]> {
    let end = at.checked_add(N as u64)?;
    if end > bytes.len() as u64 {
        return None;
    }
    let at = at as usize;
    Some(bytes[at..at + N].try_into().expect("N bytes"))
}

fn u16_at(bytes: &[u8], at: u64) -> Option<u16> {
    word(bytes, at).map(u16::from_le_bytes)
}

fn u32_at(bytes: &[u8], at: u64) -> Option<u32> {
    word(bytes, at).map(u32::from_le_bytes)
}

fn u64_at(bytes: &[u8], at: u64) -> Option<u64> {
    word(bytes, at).map(u64::from_le_bytes)
}

/// The `.ze_info` bytes of the zebin in `bytes`, found by its section type
/// (the name is not required).
///
/// Upstream: `zebin.zig:10  pub fn zeInfo`.
///
/// # Errors
/// [`Error::NotAnElf`] for a non-ELF or truncated header, and
/// [`Error::NotZebin`] when the section is missing or past the bytes.
pub fn ze_info(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    if bytes.len() < 64 || bytes[0..4] != ELF_MAGIC {
        return Err(Error::NotAnElf);
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err(Error::NotAnElf); // ELF64, little-endian
    }
    let shoff = u64_at(bytes, 0x28).ok_or(Error::NotAnElf)?;
    let shentsize = u16_at(bytes, 0x3a).ok_or(Error::NotAnElf)?;
    let shnum = u16_at(bytes, 0x3c).ok_or(Error::NotAnElf)?;
    if shentsize < 64 {
        return Err(Error::NotAnElf);
    }
    for i in 0..shnum {
        let at = shoff + u64::from(i) * u64::from(shentsize);
        let kind = u32_at(bytes, at + 4).ok_or(Error::NotAnElf)?;
        if kind != SHT_ZEINFO {
            continue;
        }
        let off = u64_at(bytes, at + 24).ok_or(Error::NotAnElf)?;
        let size = u64_at(bytes, at + 32).ok_or(Error::NotAnElf)?;
        if off + size > bytes.len() as u64 {
            return Err(Error::NotZebin);
        }
        return Ok(bytes[off as usize..][..size as usize].to_vec());
    }
    Err(Error::NotZebin)
}

/// An ELF64 with one `.ze_info` section, for the tests: `body` goes after the
/// header and the section header table.
///
/// Upstream: `zebin.zig:37  pub fn build`.
pub fn build(body: &[u8]) -> Vec<u8> {
    let shoff: u64 = 64;
    let body_at = shoff as usize + 64;
    let mut out = vec![0u8; body_at + body.len()];
    out[0..4].copy_from_slice(&ELF_MAGIC);
    out[4] = 2;
    out[5] = 1;
    out[0x28..][..8].copy_from_slice(&shoff.to_le_bytes());
    out[0x3a..][..2].copy_from_slice(&64u16.to_le_bytes());
    out[0x3c..][..2].copy_from_slice(&1u16.to_le_bytes());
    let shoff = shoff as usize;
    out[shoff + 4..][..4].copy_from_slice(&SHT_ZEINFO.to_le_bytes());
    out[shoff + 24..][..8].copy_from_slice(&(body_at as u64).to_le_bytes());
    out[shoff + 32..][..8].copy_from_slice(&(body.len() as u64).to_le_bytes());
    out[body_at..].copy_from_slice(body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors zebin.zig:55: the .ze_info section is found by type, and a
    /// plain ELF is refused.
    #[test]
    fn the_ze_info_section_is_found_by_type() {
        let body = b"---\nversion: '1.73'\nkernels:\n";
        let elf = build(body);
        assert_eq!(ze_info(&elf), Ok(body.to_vec()));
        assert_eq!(
            ze_info(b"not an elf at all, not even close to one"),
            Err(Error::NotAnElf)
        );
        let empty = build(b"");
        assert_eq!(ze_info(&empty), Ok(Vec::new()));
        assert_eq!(ze_info(&empty[..110]), Err(Error::NotZebin));
    }
}
