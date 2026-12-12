//! A torch.save archive's zip container: the central directory and its stored
//! members, CRC-checked.
//!
//! Port of `zig/src/core/torch_zip.zig` (108 lines).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// One stored member's place in the archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    pub local: u64,
    pub size: u64,
    pub crc: u32,
}

/// The archive's refusals (upstream's error set plus the IO).
#[derive(Debug)]
pub enum Error {
    BadArchive,
    ShortRead,
    ChecksumMismatch,
    CompressedMember,
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadArchive => f.write_str("BadArchive"),
            Error::ShortRead => f.write_str("ShortRead"),
            Error::ChecksumMismatch => f.write_str("ChecksumMismatch"),
            Error::CompressedMember => f.write_str("CompressedMember"),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub fn read_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..][..2].try_into().expect("two bytes"))
}

pub fn read_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..][..4].try_into().expect("four bytes"))
}

pub fn read_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..][..8].try_into().expect("eight bytes"))
}

fn read_at(file: &mut File, buf: &mut [u8], at: u64) -> Result<(), Error> {
    file.seek(SeekFrom::Start(at))?;
    match file.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Err(Error::ShortRead),
        Err(e) => Err(Error::Io(e)),
    }
}

/// The IEEE CRC-32 (the zip members' checksum).
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A stored member's bytes into `out` (exactly its size), CRC-checked.
///
/// Upstream: `torch_zip.zig:21  pub fn readMember`.
///
/// # Errors
/// [`Error::BadArchive`] for a wrong size or local header,
/// [`Error::ShortRead`], or [`Error::ChecksumMismatch`].
pub fn read_member(file: &mut File, m: Member, out: &mut [u8]) -> Result<(), Error> {
    if out.len() as u64 != m.size {
        return Err(Error::BadArchive);
    }
    let mut head = [0u8; 30];
    read_at(file, &mut head, m.local)?;
    if read_u32(&head, 0) != 0x0403_4b50 {
        return Err(Error::BadArchive);
    }
    let data = m.local
        + head.len() as u64
        + u64::from(read_u16(&head, 26))
        + u64::from(read_u16(&head, 28));
    read_at(file, out, data)?;
    if crc32(out) != m.crc {
        return Err(Error::ChecksumMismatch);
    }
    Ok(())
}

/// The central directory: every member stored (method 0), zip64 records
/// honoured.
///
/// Upstream: `torch_zip.zig:32  pub fn readDirectory`.
///
/// # Errors
/// [`Error::BadArchive`] for a malformed directory,
/// [`Error::ShortRead`] for a short file, and
/// [`Error::CompressedMember`] for a deflated member.
pub fn read_directory(file: &mut File) -> Result<HashMap<Vec<u8>, Member>, Error> {
    let size = file.metadata()?.len();
    if size < 22 {
        return Err(Error::BadArchive);
    }
    let tail_len = size.min(22 + 0xffff) as usize;
    let mut tail = vec![0u8; tail_len];
    read_at(file, &mut tail, size - tail_len as u64)?;
    let mut at: usize = tail_len - 22;
    while read_u32(&tail, at) != 0x0605_4b50 {
        if at == 0 {
            return Err(Error::BadArchive);
        }
        at -= 1;
    }
    let mut count: u64 = u64::from(read_u16(&tail, at + 10));
    let mut cd_size: u64 = u64::from(read_u32(&tail, at + 12));
    let mut cd_off: u64 = u64::from(read_u32(&tail, at + 16));
    if count == 0xffff || cd_size == 0xffff_ffff || cd_off == 0xffff_ffff {
        if at < 20 || read_u32(&tail, at - 20) != 0x0706_4b50 {
            return Err(Error::BadArchive);
        }
        let mut rec = [0u8; 56];
        read_at(file, &mut rec, read_u64(&tail, at - 20 + 8))?;
        if read_u32(&rec, 0) != 0x0606_4b50 {
            return Err(Error::BadArchive);
        }
        count = read_u64(&rec, 32);
        cd_size = read_u64(&rec, 40);
        cd_off = read_u64(&rec, 48);
    }
    if cd_size > 64 << 20 || cd_off > size || cd_size > size - cd_off {
        return Err(Error::BadArchive);
    }
    let mut cd = vec![0u8; cd_size as usize];
    read_at(file, &mut cd, cd_off)?;
    let mut members: HashMap<Vec<u8>, Member> = HashMap::new();
    let mut p: usize = 0;
    for _ in 0..count {
        if cd.len() - p < 46 || read_u32(&cd, p) != 0x0201_4b50 {
            return Err(Error::BadArchive);
        }
        let method = read_u16(&cd, p + 10);
        let crc = read_u32(&cd, p + 16);
        let mut csize: u64 = u64::from(read_u32(&cd, p + 20));
        let mut usize_: u64 = u64::from(read_u32(&cd, p + 24));
        let nlen: usize = usize::from(read_u16(&cd, p + 28));
        let xlen: usize = usize::from(read_u16(&cd, p + 30));
        let clen: usize = usize::from(read_u16(&cd, p + 32));
        let mut local: u64 = u64::from(read_u32(&cd, p + 42));
        if cd.len() - p - 46 < nlen + xlen + clen {
            return Err(Error::BadArchive);
        }
        let name = &cd[p + 46..][..nlen];
        let mut x = p + 46 + nlen;
        let xend = x + xlen;
        while xend - x >= 4 {
            let id = read_u16(&cd, x);
            let len: usize = usize::from(read_u16(&cd, x + 2));
            if xend - x - 4 < len {
                return Err(Error::BadArchive);
            }
            if id == 0x0001 {
                let mut f = x + 4;
                let fend = f + len;
                if usize_ == 0xffff_ffff {
                    if fend - f < 8 {
                        return Err(Error::BadArchive);
                    }
                    usize_ = read_u64(&cd, f);
                    f += 8;
                }
                if csize == 0xffff_ffff {
                    if fend - f < 8 {
                        return Err(Error::BadArchive);
                    }
                    csize = read_u64(&cd, f);
                    f += 8;
                }
                if local == 0xffff_ffff {
                    if fend - f < 8 {
                        return Err(Error::BadArchive);
                    }
                    local = read_u64(&cd, f);
                }
            }
            x += 4 + len;
        }
        if method != 0 || csize != usize_ {
            return Err(Error::CompressedMember);
        }
        if local > size || usize_ > size - local {
            return Err(Error::BadArchive);
        }
        members.insert(
            name.to_vec(),
            Member {
                local,
                size: usize_,
                crc,
            },
        );
        p += 46 + nlen + xlen + clen;
    }
    Ok(members)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// One stored member archive, `method` and the CRC as given.
    fn archive(name: &str, data: &[u8], method: u16, crc: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        let cd_off = out.len();
        out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        let cd_size = out.len() - cd_off;
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&(cd_size as u32).to_le_bytes());
        out.extend_from_slice(&(cd_off as u32).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn temp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("torch-zip-{name}-{}", std::process::id()));
        let mut f = File::create(&path).expect("temp file");
        f.write_all(bytes).expect("write");
        path
    }

    /// Upstream has no walk for the archive; this one builds a stored member,
    /// reads it back through the directory, and pins the refusals.
    #[test]
    fn the_directory_and_member_round_trip() {
        let data = b"hello";
        let good = archive("data/0", data, 0, crc32(data));
        let path = temp("good", &good);
        let mut file = File::open(&path).expect("open");
        let members = read_directory(&mut file).expect("a directory");
        let m = members.get(b"data/0".as_slice()).expect("the member");
        assert_eq!(m.size, 5);
        let mut out = [0u8; 5];
        read_member(&mut file, *m, &mut out).expect("the member bytes");
        assert_eq!(&out, data);
        // a wrong CRC and a compressed member are refused by name
        let bad = archive("data/0", data, 0, crc32(data) ^ 1);
        let path = temp("bad-crc", &bad);
        let mut file = File::open(&path).expect("open");
        let m = *read_directory(&mut file)
            .expect("a directory")
            .get(b"data/0".as_slice())
            .expect("the member");
        assert!(matches!(
            read_member(&mut file, m, &mut out),
            Err(Error::ChecksumMismatch)
        ));
        let packed = archive("data/0", data, 8, crc32(data));
        let path = temp("packed", &packed);
        let mut file = File::open(&path).expect("open");
        assert!(matches!(
            read_directory(&mut file),
            Err(Error::CompressedMember)
        ));
        let path = temp("short", b"PK");
        let mut file = File::open(&path).expect("open");
        assert!(matches!(read_directory(&mut file), Err(Error::BadArchive)));
        std::fs::remove_file(&path).expect("cleanup");
    }
}
