//! State manifests name all prefix/part pages and the exact family state
//! needed at a page edge.
//!
//! Port of `zig/src/core/page_disk_manifest.zig` (24 lines): the extern
//! records and the checked parse.

/// A named reference (upstream page_disk_manifest.zig:3 Ref).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ref {
    pub name: [u8; 32],
    pub bytes: u64,
}

/// The manifest's header (upstream page_disk_manifest.zig:4 Header).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Header {
    pub prefix: u32,
    pub parts: u32,
    pub saved: u64,
    pub shared: u32,
    pub reserved: u32,
}

/// One part's descriptor (upstream page_disk_manifest.zig:5 Part).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Part {
    pub base: u32,
    pub count: u32,
    pub bytes: u64,
}

/// The parsed manifest (upstream page_disk_manifest.zig:6 View).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct View {
    pub header: Header,
    pub descriptors: Vec<Part>,
}

/// The manifest's refusal (upstream's `error.Corrupt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Corrupt;

impl std::fmt::Display for Corrupt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Corrupt")
    }
}

impl std::error::Error for Corrupt {}

fn header_of(bytes: &[u8]) -> Header {
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..][..4].try_into().expect("4 bytes"));
    let u64_at = |i: usize| u64::from_le_bytes(bytes[i..][..8].try_into().expect("8 bytes"));
    Header {
        prefix: u32_at(0),
        parts: u32_at(4),
        saved: u64_at(8),
        shared: u32_at(16),
        reserved: u32_at(20),
    }
}

fn part_of(bytes: &[u8]) -> Part {
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..][..4].try_into().expect("4 bytes"));
    let u64_at = |i: usize| u64::from_le_bytes(bytes[i..][..8].try_into().expect("8 bytes"));
    Part {
        base: u32_at(0),
        count: u32_at(4),
        bytes: u64_at(8),
    }
}

/// Parse the manifest, its prefix/parts/edges checked against the caller's
/// (upstream page_disk_manifest.zig:7 parse).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn parse(
    bytes: &[u8],
    prefix: usize,
    parts: usize,
    legacy: bool,
    pages: usize,
    page_bytes: u64,
) -> Result<View, Corrupt> {
    if bytes.len() < std::mem::size_of::<Header>() {
        return Err(Corrupt);
    }
    let h = header_of(bytes);
    if h.prefix as usize != prefix
        || h.parts as usize != parts
        || h.reserved != 0
        || h.shared > 1
        || (!legacy && h.saved != 0)
    {
        return Err(Corrupt);
    }
    let start = std::mem::size_of::<Header>()
        .checked_add(parts.checked_mul(std::mem::size_of::<Part>()).ok_or(Corrupt)?)
        .ok_or(Corrupt)?;
    if start != bytes.len() {
        return Err(Corrupt);
    }
    let mut ps = Vec::with_capacity(parts);
    let mut n = prefix;
    for i in 0..parts {
        let off = std::mem::size_of::<Header>() + i * std::mem::size_of::<Part>();
        let p = part_of(&bytes[off..]);
        if p.bytes > (p.count as u64).checked_mul(page_bytes).ok_or(Corrupt)? {
            return Err(Corrupt);
        }
        n = n.checked_add(p.count as usize).ok_or(Corrupt)?;
        ps.push(p);
    }
    if n != pages {
        return Err(Corrupt);
    }
    Ok(View { header: h, descriptors: ps })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(h: Header, parts: &[Part]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&h.prefix.to_le_bytes());
        out.extend_from_slice(&h.parts.to_le_bytes());
        out.extend_from_slice(&h.saved.to_le_bytes());
        out.extend_from_slice(&h.shared.to_le_bytes());
        out.extend_from_slice(&h.reserved.to_le_bytes());
        for p in parts {
            out.extend_from_slice(&p.base.to_le_bytes());
            out.extend_from_slice(&p.count.to_le_bytes());
            out.extend_from_slice(&p.bytes.to_le_bytes());
        }
        out
    }

    #[test]
    fn the_manifest_parses_or_refuses_its_corruptions() {
        // upstream carries no test in the file; the walk pins the checks
        let h = Header { prefix: 8, parts: 2, saved: 0, shared: 0, reserved: 0 };
        let parts = [
            Part { base: 0, count: 3, bytes: 3 * 16 },
            Part { base: 3, count: 5, bytes: 5 * 16 },
        ];
        let bytes = manifest(h, &parts);
        let v = parse(&bytes, 8, 2, false, 16, 16).unwrap();
        assert_eq!(v.header, h);
        assert_eq!(v.descriptors, parts);
        // a wrong prefix, a short body, a page mismatch, an over-large part
        assert_eq!(parse(&bytes, 9, 2, false, 16, 16), Err(Corrupt));
        assert_eq!(parse(&bytes[..bytes.len() - 1], 8, 2, false, 16, 16), Err(Corrupt));
        assert_eq!(parse(&bytes, 8, 2, false, 17, 16), Err(Corrupt));
        let mut bad = parts;
        bad[0].bytes = 100;
        assert_eq!(parse(&manifest(h, &bad), 8, 2, false, 16, 16), Err(Corrupt));
        // a legacy header may carry a saved count
        let legacy = Header { saved: 4, ..h };
        assert_eq!(parse(&manifest(legacy, &parts), 8, 2, true, 16, 16).map(|_| ()), Ok(()));
        assert_eq!(parse(&manifest(legacy, &parts), 8, 2, false, 16, 16), Err(Corrupt));
    }
}
