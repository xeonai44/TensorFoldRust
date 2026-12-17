//! What hipcc made of each kernel in an AMDGPU code object: the msgpack
//! metadata note's registers, LDS and bounds.
//!
//! Port of `zig/src/core/contract/hsaco.zig` (314 lines). The allocator and
//! its `OutOfMemory` are gone (the kernel list owns its storage), the generic
//! integer reads are one little-endian and one big-endian trait, and the
//! msgpack reader keeps upstream's value subset.

use crate::contract::limits::HipUsage;

/// One kernel's metadata: its name (the symbol launches resolve) and its
/// usage.
///
/// Upstream: `hsaco.zig:5  pub const Kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel<'a> {
    pub name: &'a [u8],
    pub usage: HipUsage,
}

/// Why a code object or its metadata was refused.
///
/// Upstream: `hsaco.zig:8  pub const Error` (without `OutOfMemory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotACodeObject,
    BadMetadata,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotACodeObject => "NotACodeObject",
            Error::BadMetadata => "BadMetadata",
        })
    }
}

impl std::error::Error for Error {}

/// A little-endian integer the code object reads.
trait LeInt: Sized {
    fn le(b: &[u8]) -> Self;
}

/// A big-endian integer the msgpack reader reads.
trait BeInt: Sized {
    fn be(b: &[u8]) -> Self;
}

macro_rules! ints {
    ($($t:ty),*) => {$(
        impl LeInt for $t {
            fn le(b: &[u8]) -> Self {
                <$t>::from_le_bytes(b.try_into().expect("size"))
            }
        }
        impl BeInt for $t {
            fn be(b: &[u8]) -> Self {
                <$t>::from_be_bytes(b.try_into().expect("size"))
            }
        }
    )*};
}

ints!(u8, u16, u32, u64);

const BUNDLE_MAGIC: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";
const NT_AMDGPU_METADATA: u32 = 32;

/// The device ELF inside `bytes`: a clang offload bundle's amdgcn entry, or
/// `bytes` when it is the ELF itself.
///
/// Upstream: `hsaco.zig:14  pub fn elf`.
///
/// # Errors
/// [`Error::NotACodeObject`] for anything that is neither an ELF nor a bundle
/// holding one.
pub fn elf(bytes: &[u8]) -> Result<&[u8], Error> {
    if bytes.starts_with(b"\x7fELF") {
        return Ok(bytes);
    }
    if !bytes.starts_with(BUNDLE_MAGIC) {
        return Err(Error::NotACodeObject);
    }
    let mut at: usize = BUNDLE_MAGIC.len();
    let n: u64 = int(bytes, at)?;
    at += 8;
    for _ in 0..n {
        let off: u64 = int(bytes, at)?;
        let size: u64 = int(bytes, at + 8)?;
        let len: u64 = int(bytes, at + 16)?;
        at += 24;
        let end = (at as u64)
            .checked_add(len)
            .filter(|end| *end <= bytes.len() as u64)
            .ok_or(Error::NotACodeObject)? as usize;
        let id = &bytes[at..end];
        at = end;
        if !id
            .windows(b"amdgcn-amd-amdhsa".len())
            .any(|w| w == b"amdgcn-amd-amdhsa")
        {
            continue;
        }
        let end = off
            .checked_add(size)
            .filter(|end| *end <= bytes.len() as u64)
            .ok_or(Error::NotACodeObject)? as usize;
        return Ok(&bytes[off as usize..end]);
    }
    Err(Error::NotACodeObject)
}

/// `T` read little-endian at `at`, refusing a short buffer.
///
/// Upstream: `hsaco.zig:35  fn int`.
fn int<T: LeInt>(bytes: &[u8], at: usize) -> Result<T, Error> {
    if at + std::mem::size_of::<T>() > bytes.len() {
        return Err(Error::NotACodeObject);
    }
    Ok(T::le(&bytes[at..][..std::mem::size_of::<T>()]))
}

/// The msgpack descriptor of the code object's AMDGPU metadata note.
///
/// Upstream: `hsaco.zig:41  pub fn metadata`.
///
/// # Errors
/// [`Error::NotACodeObject`] for a malformed ELF or note, and
/// [`Error::BadMetadata`] when no AMDGPU metadata note is present.
pub fn metadata(bytes: &[u8]) -> Result<&[u8], Error> {
    let e = elf(bytes)?;
    let shoff: u64 = int(e, 0x28)?;
    let shnum: u16 = int(e, 0x3c)?;
    for i in 0..shnum {
        let sh = shoff as usize + i as usize * 64;
        if int::<u32>(e, sh + 4)? != 7 {
            continue; // SHT_NOTE
        }
        let off: u64 = int(e, sh + 24)?;
        let size: u64 = int(e, sh + 32)?;
        let mut at = off as usize;
        while (at as u64) + 12 <= off + size {
            let namesz: u32 = int(e, at)?;
            let descsz: u32 = int(e, at + 4)?;
            let kind: u32 = int(e, at + 8)?;
            let name = at + 12;
            let desc = name + (namesz as usize).next_multiple_of(4);
            if desc + descsz as usize > e.len() {
                return Err(Error::NotACodeObject);
            }
            if kind == NT_AMDGPU_METADATA && e[name..][..namesz as usize].starts_with(b"AMDGPU") {
                return Ok(&e[desc..][..descsz as usize]);
            }
            at = desc + (descsz as usize).next_multiple_of(4);
        }
    }
    Err(Error::BadMetadata)
}

/// A msgpack value as far as the metadata needs: containers by length,
/// strings, integers, the rest skipped.
///
/// Upstream: `hsaco.zig:67  const Value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value<'a> {
    Map(usize),
    Array(usize),
    Str(&'a [u8]),
    Uint(u64),
    Other,
}

/// A value already consumed as bytes: nothing left to decode.
///
/// Upstream: `hsaco.zig:117  fn skip` (a method there; free here so the
/// reader's mutable borrow is not held twice).
fn skip<'a>(_: &[u8]) -> Value<'a> {
    Value::Other
}

/// A msgpack reader over the metadata.
///
/// Upstream: `hsaco.zig:69  const Reader`.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    /// `n` bytes, refusing a short read.
    ///
    /// Upstream: `hsaco.zig:73  fn take`.
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if self.at + n > self.b.len() {
            return Err(Error::BadMetadata);
        }
        let s = &self.b[self.at..][..n];
        self.at += n;
        Ok(s)
    }

    /// A big-endian integer.
    ///
    /// Upstream: `hsaco.zig:79  fn be`.
    fn be<T: BeInt>(&mut self) -> Result<T, Error> {
        let n = std::mem::size_of::<T>();
        Ok(T::be(self.take(n)?))
    }

    /// The next value.
    ///
    /// Upstream: `hsaco.zig:83  fn next`.
    fn next(&mut self) -> Result<Value<'a>, Error> {
        let t = self.take(1)?[0];
        Ok(match t {
            0x00..=0x7f => Value::Uint(u64::from(t)),
            0x80..=0x8f => Value::Map(usize::from(t & 0x0f)),
            0x90..=0x9f => Value::Array(usize::from(t & 0x0f)),
            0xa0..=0xbf => Value::Str(self.take(usize::from(t & 0x1f))?),
            0xc0 | 0xc2 | 0xc3 | 0xe0..=0xff => Value::Other,
            0xc4 | 0xd9 => {
                let n = self.be::<u8>()?;
                self.blob(usize::from(n), t)?
            }
            0xc5 | 0xda => {
                let n = self.be::<u16>()?;
                self.blob(usize::from(n), t)?
            }
            0xc6 | 0xdb => {
                let n = self.be::<u32>()?;
                self.blob(n as usize, t)?
            }
            0xca => skip(self.take(4)?),
            0xcb => skip(self.take(8)?),
            0xcc => Value::Uint(u64::from(self.be::<u8>()?)),
            0xcd => Value::Uint(u64::from(self.be::<u16>()?)),
            0xce => Value::Uint(u64::from(self.be::<u32>()?)),
            0xcf => Value::Uint(self.be::<u64>()?),
            0xd0 => skip(self.take(1)?),
            0xd1 => skip(self.take(2)?),
            0xd2 => skip(self.take(4)?),
            0xd3 => skip(self.take(8)?),
            0xdc => Value::Array(usize::from(self.be::<u16>()?)),
            0xdd => Value::Array(self.be::<u32>()? as usize),
            0xde => Value::Map(usize::from(self.be::<u16>()?)),
            0xdf => Value::Map(self.be::<u32>()? as usize),
            _ => return Err(Error::BadMetadata),
        })
    }

    /// A binary blob: a string for the `str` family, otherwise skipped.
    ///
    /// Upstream: `hsaco.zig:112  fn blob`.
    fn blob(&mut self, n: usize, t: u8) -> Result<Value<'a>, Error> {
        let s = self.take(n)?;
        Ok(if t >= 0xd9 {
            Value::Str(s)
        } else {
            Value::Other
        })
    }

    /// Skips one whole value, containers included.
    ///
    /// Upstream: `hsaco.zig:122  fn pass`.
    fn pass(&mut self) -> Result<(), Error> {
        let mut left: usize = 1;
        while left > 0 {
            left -= 1;
            match self.next()? {
                Value::Map(n) => left += 2 * n,
                Value::Array(n) => left += n,
                _ => {}
            }
        }
        Ok(())
    }

    /// The next value as a string.
    ///
    /// Upstream: `hsaco.zig:131  fn str`.
    fn str(&mut self) -> Result<&'a [u8], Error> {
        match self.next()? {
            Value::Str(s) => Ok(s),
            _ => Err(Error::BadMetadata),
        }
    }
}

/// Every kernel in the code object `bytes` and what hipcc made of it; names
/// point into `bytes`.
///
/// Upstream: `hsaco.zig:140  pub fn kernels`.
///
/// # Errors
/// [`Error::NotACodeObject`] and [`Error::BadMetadata`] from the ELF and the
/// msgpack walk.
pub fn kernels(bytes: &[u8]) -> Result<Vec<Kernel<'_>>, Error> {
    let mut r = Reader {
        b: metadata(bytes)?,
        at: 0,
    };
    let mut out = Vec::new();
    let top = match r.next()? {
        Value::Map(n) => n,
        _ => return Err(Error::BadMetadata),
    };
    for _ in 0..top {
        if r.str()? != b"amdhsa.kernels" {
            r.pass()?;
            continue;
        }
        let n = match r.next()? {
            Value::Array(n) => n,
            _ => return Err(Error::BadMetadata),
        };
        for _ in 0..n {
            out.push(kernel(&mut r)?);
        }
    }
    Ok(out)
}

/// One kernel's map: its name and the usage fields this reader knows.
///
/// Upstream: `hsaco.zig:162  fn kernel`.
fn kernel<'a>(r: &mut Reader<'a>) -> Result<Kernel<'a>, Error> {
    let n = match r.next()? {
        Value::Map(n) => n,
        _ => return Err(Error::BadMetadata),
    };
    let mut k = Kernel {
        name: &[],
        usage: HipUsage {
            vgprs: 0,
            served: true,
            sgprs: 0,
            lds: 0,
            private: 0,
            bound: 0,
            wave: 0,
        },
    };
    for _ in 0..n {
        let key = r.str()?;
        if key == b".name" {
            k.name = r.str()?;
            continue;
        }
        let v = r.next()?;
        let slot = match key {
            b".vgpr_count" => Some(&mut k.usage.vgprs),
            b".sgpr_count" => Some(&mut k.usage.sgprs),
            b".group_segment_fixed_size" => Some(&mut k.usage.lds),
            b".private_segment_fixed_size" => Some(&mut k.usage.private),
            b".max_flat_workgroup_size" => Some(&mut k.usage.bound),
            b".wavefront_size" => Some(&mut k.usage.wave),
            _ => None,
        };
        if let Some(slot) = slot {
            *slot = match v {
                Value::Uint(x) => x as u32,
                _ => return Err(Error::BadMetadata),
            };
        }
        match v {
            Value::Map(m) => {
                for _ in 0..2 * m {
                    r.pass()?;
                }
            }
            Value::Array(m) => {
                for _ in 0..m {
                    r.pass()?;
                }
            }
            _ => {}
        }
    }
    Ok(k)
}

/// The kernel named `name` in a code object's list.
///
/// Upstream: `hsaco.zig:199  pub fn find`.
pub fn find<'a>(list: &[Kernel<'a>], name: &[u8]) -> Option<Kernel<'a>> {
    list.iter().find(|k| k.name == name).copied()
}

/// A test's msgpack writer: just the forms the metadata holds.
///
/// Upstream: `hsaco.zig:205  const Pack`.
#[cfg(test)]
#[derive(Default)]
struct Pack {
    out: Vec<u8>,
}

#[cfg(test)]
impl Pack {
    fn map(&mut self, n: u8) {
        self.out.push(0x80 | n);
    }

    fn array(&mut self, n: u8) {
        self.out.push(0x90 | n);
    }

    fn str(&mut self, s: &[u8]) {
        let n: u8 = s.len() as u8;
        if n < 32 {
            self.out.push(0xa0 | n);
        } else {
            self.out.extend_from_slice(&[0xd9, n]);
        }
        self.out.extend_from_slice(s);
    }

    fn uint(&mut self, v: u32) {
        if v < 128 {
            self.out.push(v as u8);
            return;
        }
        self.out.push(0xcd);
        self.out.extend_from_slice(&(v as u16).to_be_bytes());
    }
}

/// A minimal ELF64 holding one note section with `desc` as its AMDGPU
/// metadata.
///
/// Upstream: `hsaco.zig:231  fn testElf`.
#[cfg(test)]
fn test_elf(desc: &[u8]) -> Vec<u8> {
    let note_at = 64;
    let note_len = 12 + 8 + desc.len().next_multiple_of(4);
    let sh_at = note_at + note_len;
    let mut e = vec![0u8; sh_at + 2 * 64];
    e[0..4].copy_from_slice(b"\x7fELF");
    e[0x28..][..8].copy_from_slice(&(sh_at as u64).to_le_bytes());
    e[0x3c..][..2].copy_from_slice(&2u16.to_le_bytes());
    e[note_at..][..4].copy_from_slice(&7u32.to_le_bytes());
    e[note_at + 4..][..4].copy_from_slice(&(desc.len() as u32).to_le_bytes());
    e[note_at + 8..][..4].copy_from_slice(&NT_AMDGPU_METADATA.to_le_bytes());
    e[note_at + 12..][..7].copy_from_slice(b"AMDGPU\x00");
    e[note_at + 20..][..desc.len()].copy_from_slice(desc);
    let sh = sh_at + 64; // section 0 stays null
    e[sh + 4..][..4].copy_from_slice(&7u32.to_le_bytes());
    e[sh + 24..][..8].copy_from_slice(&(note_at as u64).to_le_bytes());
    e[sh + 32..][..8].copy_from_slice(&(note_len as u64).to_le_bytes());
    e
}

/// Upstream: `hsaco.zig:252  test "a code object's metadata gives each
/// kernel's VGPRs, SGPRs, LDS, scratch, bound and wave size"`.
#[test]
fn a_code_objects_metadata_gives_each_kernels_vgprs_sgprs_lds_scratch_bound_and_wave_size() {
    let mut p = Pack::default();
    p.map(2);
    p.str(b"amdhsa.target");
    p.str(b"amdgcn-amd-amdhsa--gfx1100");
    p.str(b"amdhsa.kernels");
    p.array(2);
    let ks: [(&[u8], [u32; 6]); 2] = [
        (b"tf_rms_rows", [40, 18, 0, 0, 256, 32]),
        (b"tf_ctl_big_lds", [8, 10, 40960, 16, 1024, 32]),
    ];
    let keys: [&[u8]; 6] = [
        b".vgpr_count",
        b".sgpr_count",
        b".group_segment_fixed_size",
        b".private_segment_fixed_size",
        b".max_flat_workgroup_size",
        b".wavefront_size",
    ];
    for (name, values) in ks {
        p.map(9);
        p.str(b".args");
        p.array(1);
        p.map(1);
        p.str(b".size");
        p.uint(8);
        p.str(b".name");
        p.str(name);
        for (key, v) in keys.iter().zip(values) {
            p.str(key);
            p.uint(v);
        }
        p.str(b".symbol");
        p.str(b"x.kd");
    }
    let e = test_elf(&p.out);
    let got = kernels(&e).unwrap();
    assert_eq!(got.len(), 2);
    let big = find(&got, b"tf_ctl_big_lds").unwrap();
    let want = HipUsage {
        vgprs: 8,
        served: true,
        sgprs: 10,
        lds: 40960,
        private: 16,
        bound: 1024,
        wave: 32,
    };
    assert_eq!(big.usage, want);
    assert_eq!(find(&got, b"tf_rms_rows").unwrap().usage.bound, 256);
    // the same ELF as the amdgcn entry of a clang offload bundle, after a host entry
    let mut b = Vec::new();
    let ids: [&[u8]; 2] = [
        b"host-x86_64-unknown-linux-gnu-",
        b"hipv4-amdgcn-amd-amdhsa--gfx1100",
    ];
    b.extend_from_slice(BUNDLE_MAGIC);
    b.extend_from_slice(&2u64.to_ne_bytes());
    let mut head = b.len();
    for id in ids {
        head += 24 + id.len();
    }
    for (i, id) in ids.iter().enumerate() {
        b.extend_from_slice(&(head as u64).to_ne_bytes());
        b.extend_from_slice(&(if i == 0 { 0 } else { e.len() } as u64).to_ne_bytes());
        b.extend_from_slice(&(id.len() as u64).to_ne_bytes());
        b.extend_from_slice(id);
    }
    b.extend_from_slice(&e);
    assert_eq!(elf(&b).unwrap(), e);
    let again = kernels(&b).unwrap();
    assert_eq!(got[1].usage, again[1].usage);
    assert_eq!(elf(b"not a code object"), Err(Error::NotACodeObject));
}
