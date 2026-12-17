//! What nvcc made of each kernel, read from a fatbin's ELF images: registers,
//! static shared bytes, launch bounds.
//!
//! Port of `zig/src/core/contract/cubin.zig` (482 lines). Images own a
//! decompressed payload or borrow the input through `Cow`, so upstream's
//! `freeImages` is drop; the allocator is each container's own.

use std::borrow::Cow;

use crate::contract::fatbin_zstd;
use crate::contract::limits::{Nvcc, Usage};

const FATBIN_MAGIC: u32 = 0xBA55_ED50;
const ELF_KIND: u16 = 2;
const SHT_NOBITS: u32 = 8;
/// .nv.info records: EIATTR_MAX_THREADS (__launch_bounds__) and
/// EIATTR_REGCOUNT, both sized values.
const MAX_THREADS_ATTR: u8 = 0x05;
const REGCOUNT_ATTR: u8 = 0x2f;
const SVAL: u8 = 0x04;
/// sm_120 and sm_121 images count a block's 1 KiB of reserved shared memory in
/// .nv.shared; the driver does not.
const RESERVED_SHARED: usize = 1024;
/// An entry header holds kind, its own size, the payload's, the SM at 28 and
/// the flags at 40: 48 bytes at least.
const ENTRY_FIELDS: usize = 48;

/// Why a fatbin or one of its images was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotAFatbin,
    BadFatbin,
    CompressedFatbin,
    NotElf64,
    BadElf,
    BadNvInfo,
    BadZstdFatbin,
    MixedCompilers,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotAFatbin => "NotAFatbin",
            Error::BadFatbin => "BadFatbin",
            Error::CompressedFatbin => "CompressedFatbin",
            Error::NotElf64 => "NotElf64",
            Error::BadElf => "BadElf",
            Error::BadNvInfo => "BadNvInfo",
            Error::BadZstdFatbin => "BadZstdFatbin",
            Error::MixedCompilers => "MixedCompilers",
        })
    }
}

impl std::error::Error for Error {}

impl From<fatbin_zstd::Error> for Error {
    fn from(_: fatbin_zstd::Error) -> Self {
        Error::BadZstdFatbin
    }
}

/// One kernel in one SM's image.
///
/// Upstream: `cubin.zig:18  pub const Kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel<'a> {
    pub sm: u32,
    pub name: &'a [u8],
    pub usage: Usage,
}

/// One SM's ELF image in a fatbin.
///
/// Upstream: `cubin.zig:21  pub const Image` (`owned` is `Cow`'s `Owned`).
#[derive(Clone, Debug)]
pub struct Image<'a> {
    pub sm: u32,
    pub elf: Cow<'a, [u8]>,
}

/// Every ELF image in a fatbin, with its SM; a plain ELF cubin is one image of
/// an unknown SM (0).
///
/// Upstream: `cubin.zig:30  pub fn images`.
///
/// # Errors
/// [`Error::NotAFatbin`] for a buffer that is neither an ELF nor a fatbin,
/// [`Error::BadFatbin`] for a malformed entry, [`Error::BadZstdFatbin`] for a
/// bad compressed payload, and [`Error::CompressedFatbin`] when an entry is
/// flagged compressed but holds no zstd frame.
pub fn images(bytes: &[u8]) -> Result<Vec<Image<'_>>, Error> {
    let mut out = Vec::new();
    if bytes.len() >= 4 && &bytes[0..4] == b"\x7fELF" {
        out.push(Image {
            sm: 0,
            elf: Cow::Borrowed(bytes),
        });
        return Ok(out);
    }
    let mut at: usize = 0;
    while at < bytes.len() {
        if bytes.len() - at < 16 || read_u32(bytes, at) != FATBIN_MAGIC {
            return Err(Error::NotAFatbin);
        }
        let header = usize::from(read_u16(bytes, at + 6));
        let total = usize::try_from(read_u64(bytes, at + 8)).map_err(|_| Error::BadFatbin)?;
        let end = (at + header).checked_add(total).ok_or(Error::BadFatbin)?;
        if header < 16 || end > bytes.len() {
            return Err(Error::BadFatbin);
        }
        let mut entry = at + header;
        while entry + 32 <= end {
            let entry_header = read_u32(bytes, entry + 4) as usize;
            let payload =
                usize::try_from(read_u64(bytes, entry + 8)).map_err(|_| Error::BadFatbin)?;
            let next = (entry + entry_header)
                .checked_add(payload)
                .ok_or(Error::BadFatbin)?;
            if entry_header < ENTRY_FIELDS || next > end {
                return Err(Error::BadFatbin);
            }
            let flags = read_u64(bytes, entry + 40);
            if read_u16(bytes, entry) == ELF_KIND {
                let payload_bytes = &bytes[entry + entry_header..next];
                let decoded = fatbin_zstd::unpack(payload_bytes)?;
                if decoded.is_none() && flags & 0x2000 != 0 {
                    return Err(Error::CompressedFatbin);
                }
                out.push(Image {
                    sm: read_u32(bytes, entry + 28),
                    elf: match decoded {
                        Some(v) => Cow::Owned(v),
                        None => Cow::Borrowed(payload_bytes),
                    },
                });
            }
            entry = next;
        }
        at = end.next_multiple_of(8);
    }
    Ok(out)
}

/// A little-endian integer at `at` (upstream's unguarded `read`: its callers
/// bound the offsets).
fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..][..2].try_into().expect("two bytes"))
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..][..4].try_into().expect("four bytes"))
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..][..8].try_into().expect("eight bytes"))
}

/// One ELF section header as the reader needs it.
///
/// Upstream: `cubin.zig:76  const Section`.
#[derive(Clone, Copy, Debug)]
struct Section<'a> {
    name: &'a [u8],
    kind: u32,
    info: u32,
    off: usize,
    size: usize,
}

/// `bytes` up to the first `sentinel`, as `std.mem.sliceTo` does.
fn slice_to(bytes: &[u8], sentinel: u8) -> &[u8] {
    match bytes.iter().position(|b| *b == sentinel) {
        Some(p) => &bytes[..p],
        None => bytes,
    }
}

/// A window of `bytes` at `at`, as `std.mem.indexOf` finds it.
fn find(bytes: &[u8], needle: &[u8]) -> Option<usize> {
    bytes.windows(needle.len()).position(|w| w == needle)
}

/// An ELF64's section headers, names resolved through the string table.
///
/// Upstream: `cubin.zig:78  fn sections`.
fn sections(elf: &[u8]) -> Result<Vec<Section<'_>>, Error> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 {
        return Err(Error::NotElf64);
    }
    let shoff = usize::try_from(read_u64(elf, 0x28)).map_err(|_| Error::BadElf)?;
    let shentsize = usize::from(read_u16(elf, 0x3a));
    let shnum = usize::from(read_u16(elf, 0x3c));
    let strndx = usize::from(read_u16(elf, 0x3e));
    let table_end = shoff.checked_add(shnum * shentsize).ok_or(Error::BadElf)?;
    if shentsize < 64 || table_end > elf.len() || strndx >= shnum {
        return Err(Error::BadElf);
    }
    let mut out = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let h = shoff + i * shentsize;
        let off = usize::try_from(read_u64(elf, h + 24)).map_err(|_| Error::BadElf)?;
        let size = usize::try_from(read_u64(elf, h + 32)).map_err(|_| Error::BadElf)?;
        out.push(Section {
            name: &[],
            kind: read_u32(elf, h + 4),
            info: read_u32(elf, h + 44),
            off,
            size,
        });
    }
    let strtab = out[strndx];
    for (i, s) in out.iter_mut().enumerate() {
        let at = strtab
            .off
            .checked_add(read_u32(elf, shoff + i * shentsize) as usize)
            .ok_or(Error::BadElf)?;
        if at >= elf.len() {
            return Err(Error::BadElf);
        }
        s.name = slice_to(&elf[at..], 0);
    }
    Ok(out)
}

/// A section's bytes; [`Error::BadElf`] when its range runs past the image.
///
/// Upstream: `cubin.zig:104  fn contents`.
fn contents<'a>(elf: &'a [u8], s: Section<'_>) -> Result<&'a [u8], Error> {
    let end = s.off.checked_add(s.size).ok_or(Error::BadElf)?;
    if end > elf.len() {
        return Err(Error::BadElf);
    }
    Ok(&elf[s.off..end])
}

/// Each kernel's registers, static shared bytes and __launch_bounds__, as the
/// driver will count them.
///
/// Upstream: `cubin.zig:111  pub fn kernels`.
///
/// # Errors
/// [`Error::BadElf`] for malformed sections, [`Error::BadNvInfo`] for a
/// malformed attribute record.
pub fn kernels(elf: &[u8], sm: u32) -> Result<Vec<Kernel<'_>>, Error> {
    let all = sections(elf)?;
    let mut global: &[u8] = &[];
    for s in &all {
        if s.name == b".nv.info" {
            global = contents(elf, *s)?;
        }
    }
    let mut out = Vec::new();
    for s in &all {
        if !s.name.starts_with(b".text.") {
            continue;
        }
        let name = &s.name[".text.".len()..];
        // the .text section's sh_info is the kernel's symbol, its top byte the
        // registers before sm_120
        let regs = record(global, REGCOUNT_ATTR, s.info & 0x00ff_ffff)?.unwrap_or(s.info >> 24);
        let mut u = Usage {
            regs,
            ..Usage::DEFAULT
        };
        for t in &all {
            if t.name.starts_with(b".nv.shared.") && &t.name[".nv.shared.".len()..] == name {
                let static_ = if sm >= 120 && t.size >= RESERVED_SHARED {
                    t.size - RESERVED_SHARED
                } else {
                    t.size
                };
                u.static_ = u32::try_from(static_).map_err(|_| Error::BadElf)?;
            }
            if t.name.starts_with(b".nv.info.")
                && &t.name[".nv.info.".len()..] == name
                && t.kind != SHT_NOBITS
            {
                u.bound = bound(contents(elf, *t)?)?;
            }
        }
        out.push(Kernel { sm, name, usage: u });
    }
    Ok(out)
}

/// The nvcc release that built an image, from its .note.nv.tkinfo ("release
/// 13.2"); `None` when it names none.
///
/// Upstream: `cubin.zig:138  pub fn release`.
///
/// # Errors
/// The section table's refusals.
pub fn release(elf: &[u8]) -> Result<Option<Nvcc>, Error> {
    let all = sections(elf)?;
    for s in &all {
        if s.name == b".note.nv.tkinfo" && s.kind != SHT_NOBITS {
            let text = contents(elf, *s)?;
            let Some(at) = find(text, b"release ") else {
                continue;
            };
            let mut parts = text[at + b"release ".len()..].split(|b| *b == b'.' || *b == b',');
            let major = parts
                .next()
                .and_then(|p| std::str::from_utf8(p).ok())
                .and_then(|p| p.parse::<u32>().ok());
            let minor = parts
                .next()
                .and_then(|p| std::str::from_utf8(p).ok())
                .and_then(|p| p.parse::<u32>().ok());
            let (Some(major), Some(minor)) = (major, minor) else {
                continue;
            };
            return Ok(Some(Nvcc { major, minor }));
        }
    }
    Ok(None)
}

/// The release that built `bytes`' image for `sm`, else the one every image
/// names ([`Error::MixedCompilers`] when they differ).
///
/// Upstream: `cubin.zig:153  pub fn releaseFor`.
///
/// # Errors
/// The images' and sections' own refusals, and [`Error::MixedCompilers`].
pub fn release_for(bytes: &[u8], sm: u32) -> Result<Option<Nvcc>, Error> {
    let imgs = images(bytes)?;
    for im in &imgs {
        if im.sm == sm {
            return release(&im.elf);
        }
    }
    let mut seen: Option<Nvcc> = None;
    for im in &imgs {
        if let Some(rel) = release(&im.elf)? {
            if let Some(s) = seen {
                if s != rel {
                    return Err(Error::MixedCompilers);
                }
            }
            seen = Some(rel);
        }
    }
    Ok(seen)
}

/// The value a global .nv.info record of `attr` keeps for symbol `sym`
/// (EIATTR_REGCOUNT's symbol, count).
///
/// Upstream: `cubin.zig:166  fn record`.
fn record(info: &[u8], attr: u8, sym: u32) -> Result<Option<u32>, Error> {
    let mut at: usize = 0;
    while at + 4 <= info.len() {
        let size: usize = if info[at] == SVAL {
            usize::from(read_u16(info, at + 2))
        } else {
            0
        };
        if at + 4 + size > info.len() {
            return Err(Error::BadNvInfo);
        }
        if info[at] == SVAL && info[at + 1] == attr && size == 8 && read_u32(info, at + 4) == sym {
            return Ok(Some(read_u32(info, at + 8)));
        }
        at += 4 + size;
    }
    Ok(None)
}

/// A kernel's .nv.info records: EIATTR_MAX_THREADS gives its __launch_bounds__
/// (0: none).
///
/// Upstream: `cubin.zig:178  fn bound`.
fn bound(info: &[u8]) -> Result<u32, Error> {
    let mut at: usize = 0;
    while at + 4 <= info.len() {
        let fmt = info[at];
        let attr = info[at + 1];
        let size: usize = if fmt == SVAL {
            usize::from(read_u16(info, at + 2))
        } else {
            0
        };
        if at + 4 + size > info.len() {
            return Err(Error::BadNvInfo);
        }
        if fmt == SVAL && attr == MAX_THREADS_ATTR && size >= 12 {
            let xy = read_u32(info, at + 4)
                .checked_mul(read_u32(info, at + 8))
                .ok_or(Error::BadNvInfo)?;
            return xy
                .checked_mul(read_u32(info, at + 12))
                .ok_or(Error::BadNvInfo);
        }
        at += 4 + size;
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny ELF64 with one kernel k (symbol 7): its registers in .text.k's
    /// sh_info top byte, or in .nv.info alone.
    ///
    /// Upstream: `cubin.zig:195  fn synthetic`.
    fn synthetic(regs: u32, shared: u64, threads: u32, packed_regs: bool) -> Vec<u8> {
        let names = b"\x00.shstrtab\x00.text.k\x00.nv.shared.k\x00.nv.info.k\x00.nv.info\x00";
        let sym = 7u32;
        let mut info = [0u8; 16 + 24];
        info[0] = SVAL;
        info[1] = MAX_THREADS_ATTR;
        info[2..4].copy_from_slice(&12u16.to_le_bytes());
        for (i, v) in [threads, 1, 1].into_iter().enumerate() {
            info[4 + 4 * i..][..4].copy_from_slice(&v.to_le_bytes());
        }
        // the next symbol's count first, a decoy
        for (i, r) in [(sym + 1, 7u32), (sym, regs)].into_iter().enumerate() {
            let at = 16 + 12 * i;
            info[at] = SVAL;
            info[at + 1] = REGCOUNT_ATTR;
            info[at + 2..][..2].copy_from_slice(&8u16.to_le_bytes());
            info[at + 4..][..4].copy_from_slice(&r.0.to_le_bytes());
            info[at + 8..][..4].copy_from_slice(&r.1.to_le_bytes());
        }
        let data_at = 64;
        let info_at = data_at + names.len();
        let shoff = (info_at + info.len()).next_multiple_of(8);
        let mut out = vec![0u8; shoff + 6 * 64];
        out[0..4].copy_from_slice(b"\x7fELF");
        out[4] = 2;
        out[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
        out[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        out[0x3c..0x3e].copy_from_slice(&6u16.to_le_bytes());
        out[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        out[data_at..][..names.len()].copy_from_slice(names);
        out[info_at..][..info.len()].copy_from_slice(&info);
        let rows: [(u32, u32, u32, u64, u64); 6] = [
            (0, 0, 0, 0, 0),
            (1, 3, 0, data_at as u64, names.len() as u64),
            (
                11,
                1,
                if packed_regs { regs << 24 | sym } else { sym },
                data_at as u64,
                0,
            ),
            (19, SHT_NOBITS, 0, 0, shared),
            (32, 0x7000_0000, 0, info_at as u64, 16),
            (
                43,
                0x7000_0000,
                0,
                (info_at + 16) as u64,
                if packed_regs { 0 } else { 24 },
            ),
        ];
        for (i, r) in rows.into_iter().enumerate() {
            let h = shoff + 64 * i;
            out[h..][..4].copy_from_slice(&r.0.to_le_bytes());
            out[h + 4..][..4].copy_from_slice(&r.1.to_le_bytes());
            out[h + 24..][..8].copy_from_slice(&r.3.to_le_bytes());
            out[h + 32..][..8].copy_from_slice(&r.4.to_le_bytes());
            out[h + 44..][..4].copy_from_slice(&r.2.to_le_bytes());
        }
        out
    }

    /// A tiny ELF64 whose only data section is a .note.nv.tkinfo holding
    /// `text`.
    ///
    /// Upstream: `cubin.zig:263  fn noted`.
    fn noted(text: &[u8]) -> Vec<u8> {
        let names = b"\x00.shstrtab\x00.note.nv.tkinfo\x00";
        let data_at = 64;
        let note_at = data_at + names.len();
        let shoff = (note_at + text.len()).next_multiple_of(8);
        let mut out = vec![0u8; shoff + 3 * 64];
        out[0..4].copy_from_slice(b"\x7fELF");
        out[4] = 2;
        out[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
        out[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        out[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
        out[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        out[data_at..][..names.len()].copy_from_slice(names);
        out[note_at..][..text.len()].copy_from_slice(text);
        let rows: [(u64, u64, u64, u64); 3] = [
            (0, 0, 0, 0),
            (1, 3, data_at as u64, names.len() as u64),
            (11, 7, note_at as u64, text.len() as u64),
        ];
        for (i, r) in rows.into_iter().enumerate() {
            let h = shoff + 64 * i;
            out[h..][..4].copy_from_slice(&(r.0 as u32).to_le_bytes());
            out[h + 4..][..4].copy_from_slice(&(r.1 as u32).to_le_bytes());
            out[h + 24..][..8].copy_from_slice(&r.2.to_le_bytes());
            out[h + 32..][..8].copy_from_slice(&r.3.to_le_bytes());
        }
        out
    }

    /// A fatbin of one uncompressed entry an image, as `images` reads it.
    ///
    /// Upstream: `cubin.zig:328  fn fatbinOf`.
    fn fatbin_of(imgs: &[Image<'_>]) -> Vec<u8> {
        let mut size: usize = 16;
        for im in imgs {
            size += 64 + im.elf.len();
        }
        let mut out = vec![0u8; size];
        out[0..4].copy_from_slice(&FATBIN_MAGIC.to_le_bytes());
        out[6..8].copy_from_slice(&16u16.to_le_bytes());
        out[8..16].copy_from_slice(&((size - 16) as u64).to_le_bytes());
        let mut at: usize = 16;
        for im in imgs {
            out[at..][..2].copy_from_slice(&ELF_KIND.to_le_bytes());
            out[at + 4..][..4].copy_from_slice(&64u32.to_le_bytes());
            out[at + 8..][..8].copy_from_slice(&(im.elf.len() as u64).to_le_bytes());
            out[at + 28..][..4].copy_from_slice(&im.sm.to_le_bytes());
            out[at + 64..][..im.elf.len()].copy_from_slice(&im.elf);
            at += 64 + im.elf.len();
        }
        out
    }

    /// A standard zstd frame with raw and RLE blocks, independent of the
    /// decoder under test.
    ///
    /// Upstream: `cubin.zig:370  fn zstdOf`.
    fn zstd_of(bytes: &[u8]) -> Vec<u8> {
        let mut out: Vec<u8> = vec![0x28, 0xb5, 0x2f, 0xfd, 0xa0];
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        let mut at: usize = 0;
        let mut last: usize = 0;
        while at < bytes.len() {
            let mut end = at + 1;
            while end < bytes.len() && bytes[end] == bytes[at] {
                end += 1;
            }
            let rle = end - at >= 8;
            if !rle {
                end = at + 1;
                while end < bytes.len()
                    && (end + 8 > bytes.len()
                        || !bytes[end..end + 8].iter().all(|b| *b == bytes[end]))
                {
                    end += 1;
                }
            }
            let header: u32 = ((end - at) as u32) << 3 | if rle { 2 } else { 0 };
            let h = header.to_le_bytes();
            last = out.len();
            out.extend_from_slice(&h[..3]);
            out.extend_from_slice(&bytes[at..if rle { at + 1 } else { end }]);
            at = end;
        }
        out[last] |= 1;
        out
    }

    /// Every image's kernel has 143 registers.
    ///
    /// Upstream: `cubin.zig:429  fn unpackCheck`.
    fn unpack_check(bytes: &[u8]) {
        let imgs = images(bytes).unwrap();
        for im in &imgs {
            let ks = kernels(&im.elf, im.sm).unwrap();
            assert_eq!(ks[0].usage.regs, 143);
        }
    }

    /// Upstream: `cubin.zig:243  test "a cubin's registers, static shared
    /// bytes and launch bounds"`.
    #[test]
    fn a_cubins_registers_static_shared_bytes_and_launch_bounds() {
        for packed_regs in [true, false] {
            let elf = synthetic(143, 1060, 256, packed_regs);
            let imgs = images(&elf).unwrap();
            assert_eq!(imgs.len(), 1);
            for (sm, static_) in [(86u32, 1060u32), (121, 36)] {
                let ks = kernels(&imgs[0].elf, sm).unwrap();
                assert_eq!(ks.len(), 1);
                assert_eq!(ks[0].name, b"k");
                assert_eq!(
                    ks[0].usage,
                    Usage {
                        regs: 143,
                        static_,
                        bound: 256,
                        ..Usage::DEFAULT
                    }
                );
            }
        }
        assert_eq!(images(b"not a fatbin").unwrap_err(), Error::NotAFatbin);
    }

    /// Upstream: `cubin.zig:289  test "the nvcc release an image's
    /// .note.nv.tkinfo names, and none without one"`.
    #[test]
    fn the_nvcc_release_an_images_note_names_and_none_without_one() {
        let built = noted(b"\x00ptxas\x00Cuda compilation tools, release 13.2, V13.2.78\x00Build cuda_13.2.r13.2\x00");
        assert_eq!(
            release(&built).unwrap(),
            Some(Nvcc {
                major: 13,
                minor: 2
            })
        );
        let odd = noted(b"Cuda compilation tools, release thirteen");
        assert_eq!(release(&odd).unwrap(), None);
        let bare = synthetic(143, 1060, 256, true);
        assert_eq!(release(&bare).unwrap(), None);
    }

    /// Upstream: `cubin.zig:302  test "a fatbin entry whose header ends before
    /// its flags is refused, not read past"`.
    #[test]
    fn a_fatbin_entry_whose_header_ends_before_its_flags_is_refused() {
        let mut b = [0u8; 48];
        b[0..4].copy_from_slice(&FATBIN_MAGIC.to_le_bytes());
        b[6..8].copy_from_slice(&16u16.to_le_bytes());
        b[8..16].copy_from_slice(&32u64.to_le_bytes());
        b[16..18].copy_from_slice(&ELF_KIND.to_le_bytes());
        b[20..24].copy_from_slice(&32u32.to_le_bytes());
        assert_eq!(images(&b).unwrap_err(), Error::BadFatbin);
    }

    /// Upstream: `cubin.zig:312  test "a section or launch bound past what the
    /// image holds is refused"`.
    #[test]
    fn a_section_or_launch_bound_past_what_the_image_holds_is_refused() {
        let mut elf = synthetic(143, 1060, 256, false);
        let at = find(&elf, &[SVAL, MAX_THREADS_ATTR, 12, 0]).unwrap();
        elf[at + 8..][..4].copy_from_slice(&(1u32 << 16).to_le_bytes());
        elf[at + 4..][..4].copy_from_slice(&(1u32 << 16).to_le_bytes());
        assert_eq!(kernels(&elf, 121).unwrap_err(), Error::BadNvInfo);
        let shoff = read_u64(&elf, 0x28) as usize;
        let elf_len = elf.len() as u64;
        elf[shoff + 64 * 4 + 32..][..8].copy_from_slice(&elf_len.to_le_bytes());
        assert_eq!(kernels(&elf, 121).unwrap_err(), Error::BadElf);
        elf[0x28..0x30].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
        assert_eq!(kernels(&elf, 121).unwrap_err(), Error::BadElf);
    }

    /// Upstream: `cubin.zig:348  test "an image's compiler is its own SM
    /// image's, else the one every image names; images that differ are
    /// refused"`.
    #[test]
    fn an_images_compiler_is_its_own_sm_images_else_the_one_every_image_names() {
        let r132 = noted(b"Cuda compilation tools, release 13.2, V13.2.78");
        let r130 = noted(b"Cuda compilation tools, release 13.0, V13.0.88");
        let bare = synthetic(143, 1060, 256, true);
        let mixed = fatbin_of(&[
            Image {
                sm: 120,
                elf: Cow::Borrowed(&r132),
            },
            Image {
                sm: 89,
                elf: Cow::Borrowed(&r130),
            },
        ]);
        let v132 = Some(Nvcc {
            major: 13,
            minor: 2,
        });
        let v130 = Some(Nvcc {
            major: 13,
            minor: 0,
        });
        assert_eq!(release_for(&mixed, 120).unwrap(), v132);
        assert_eq!(release_for(&mixed, 89).unwrap(), v130);
        assert_eq!(release_for(&mixed, 121).unwrap_err(), Error::MixedCompilers);
        let same = fatbin_of(&[
            Image {
                sm: 120,
                elf: Cow::Borrowed(&r132),
            },
            Image {
                sm: 89,
                elf: Cow::Borrowed(&bare),
            },
            Image {
                sm: 86,
                elf: Cow::Borrowed(&r132),
            },
        ]);
        assert_eq!(release_for(&same, 121).unwrap(), v132);
        let none = fatbin_of(&[Image {
            sm: 89,
            elf: Cow::Borrowed(&bare),
        }]);
        assert_eq!(release_for(&none, 121).unwrap(), None);
    }

    /// Upstream: `cubin.zig:398  test "zstd fatbin images recover the exact
    /// ELF and compiler resource records"`.
    #[test]
    fn zstd_fatbin_images_recover_the_exact_elf_and_compiler_resource_records() {
        let elf = synthetic(143, 1060, 256, false);
        let compressed = zstd_of(&elf);
        assert!(compressed.len() < elf.len());
        let fat = fatbin_of(&[Image {
            sm: 121,
            elf: Cow::Borrowed(&compressed),
        }]);
        let imgs = images(&fat).unwrap();
        let ks = kernels(&imgs[0].elf, imgs[0].sm).unwrap();
        assert_eq!(&*imgs[0].elf, &elf[..]);
        assert_eq!(
            ks[0].usage,
            Usage {
                regs: 143,
                static_: 36,
                bound: 256,
                ..Usage::DEFAULT
            }
        );
    }

    /// Upstream: `cubin.zig:415  test "release selection reads compressed and
    /// plain SM images together"`.
    #[test]
    fn release_selection_reads_compressed_and_plain_sm_images_together() {
        let elf = noted(b"Cuda compilation tools, release 13.2, V13.2.78");
        let compressed = zstd_of(&elf);
        let fat = fatbin_of(&[
            Image {
                sm: 120,
                elf: Cow::Borrowed(&compressed),
            },
            Image {
                sm: 89,
                elf: Cow::Borrowed(&elf),
            },
        ]);
        let want = Some(Nvcc {
            major: 13,
            minor: 2,
        });
        assert_eq!(release_for(&fat, 120).unwrap(), want);
        assert_eq!(release_for(&fat, 89).unwrap(), want);
        assert_eq!(release_for(&fat, 121).unwrap(), want);
    }

    /// Upstream: `cubin.zig:439  test "compressed ownership unwinds every
    /// allocation and a later malformed image"`. Rust's `Vec` aborts on
    /// allocation failure, so the induced-failure walk has no analogue; the
    /// malformed second image is kept.
    #[test]
    fn compressed_ownership_and_a_later_malformed_image() {
        let elf = synthetic(143, 1060, 256, false);
        let compressed = zstd_of(&elf);
        let mut fat = fatbin_of(&[
            Image {
                sm: 120,
                elf: Cow::Borrowed(&compressed),
            },
            Image {
                sm: 121,
                elf: Cow::Borrowed(&compressed),
            },
        ]);
        fat[16 + 64 + compressed.len() + 4..][..4].copy_from_slice(&32u32.to_le_bytes());
        assert_eq!(images(&fat).unwrap_err(), Error::BadFatbin);
    }

    /// Upstream: `cubin.zig:452  test "zstd payload flags, padding, checksum
    /// and truncated frames are handled explicitly"`.
    #[test]
    fn zstd_payload_flags_padding_checksum_and_truncated_frames_are_handled_explicitly() {
        use crate::xxhash64;
        let elf = synthetic(143, 1060, 256, false);
        let compressed = zstd_of(&elf);
        let mut framed = compressed.clone();
        framed[4] |= 4;
        framed.extend_from_slice(&(xxhash64::hash(0, &elf) as u32).to_le_bytes());
        framed.extend_from_slice(&[0u8; 7]);
        let mut fat = fatbin_of(&[Image {
            sm: 121,
            elf: Cow::Borrowed(&framed),
        }]);
        fat[56..64].copy_from_slice(&0x2000u64.to_le_bytes());
        unpack_check(&fat);
        fat[80 + compressed.len()] ^= 1;
        assert_eq!(images(&fat).unwrap_err(), Error::BadZstdFatbin);
        fat[80 + compressed.len()] ^= 1;
        let n = fat.len();
        fat[n - 1] = 1;
        assert_eq!(images(&fat).unwrap_err(), Error::BadZstdFatbin);
        let short = fatbin_of(&[Image {
            sm: 121,
            elf: Cow::Borrowed(&compressed[..compressed.len() - 1]),
        }]);
        assert_eq!(images(&short).unwrap_err(), Error::BadZstdFatbin);
        let mut legacy = fatbin_of(&[Image {
            sm: 121,
            elf: Cow::Borrowed(&elf),
        }]);
        legacy[56..64].copy_from_slice(&0x2000u64.to_le_bytes());
        assert_eq!(images(&legacy).unwrap_err(), Error::CompressedFatbin);
    }
}
