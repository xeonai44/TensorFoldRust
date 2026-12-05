//! The cluster's control messages: a 40-byte little-endian header
//! (magic, kind, sender, addressee, CRC-32) and kind bodies.
//!
//! Port of `zig/src/cluster/wire.zig` (202 lines). The CRC rides the
//! fabric's crc32 (the same polynomial upstream's std.hash.Crc32
//! carries); the little-endian appends are the port's `LeInt` trait over
//! the fixed buffer.

use crate::node;
use tensorfold_fabric::wire::crc32;

/// The header's magic (upstream wire.zig:5 magic).
pub const MAGIC: &[u8; 4] = b"TFCL";
/// The protocol's version (upstream wire.zig:6 version).
pub const VERSION: u16 = 1;
/// The header's bytes (upstream wire.zig:7 header_bytes).
pub const HEADER_BYTES: usize = 40;

/// The message kinds (upstream wire.zig:9 Kind — the non-exhaustive `_`
/// as the port's `Other(u16)`, unknown kinds still round-tripping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Hello,
    Beat,
    Leave,
    Want,
    Inventory,
    Pull,
    Chunk,
    Other(u16),
}

impl Kind {
    fn raw(&self) -> u16 {
        match self {
            Kind::Hello => 1,
            Kind::Beat => 2,
            Kind::Leave => 3,
            Kind::Want => 4,
            Kind::Inventory => 5,
            Kind::Pull => 16,
            Kind::Chunk => 17,
            Kind::Other(v) => *v,
        }
    }

    fn from_raw(v: u16) -> Kind {
        match v {
            1 => Kind::Hello,
            2 => Kind::Beat,
            3 => Kind::Leave,
            4 => Kind::Want,
            5 => Kind::Inventory,
            16 => Kind::Pull,
            17 => Kind::Chunk,
            _ => Kind::Other(v),
        }
    }
}

/// The header (upstream wire.zig:20 Header).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    pub from: node::NodeId,
    /// The addressee; 0 means whoever is at the other end of the link
    /// (never relayed).
    pub to: node::NodeId,
    pub len: u32,
    pub crc: u32,
    pub hops: u8,
}

impl Default for Header {
    /// Upstream's field defaults (to 0, the lengths and CRC zeroed, no
    /// hops).
    fn default() -> Header {
        Header {
            kind: Kind::Hello,
            from: 0,
            to: 0,
            len: 0,
            crc: 0,
            hops: 0,
        }
    }
}

/// The wire's failures (upstream wire.zig:30 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    Short,
    Foreign,
    Corrupt,
    NoRoom,
}

/// The little-endian scalars (the port's `LeInt` over upstream's
/// comptime T).
pub trait LeInt: Copy {
    const SIZE: usize;
    fn write_le(self, out: &mut [u8]);
    fn read_le(b: &[u8]) -> Self;
}

macro_rules! le_int {
    ($($t:ty),*) => {
        $(impl LeInt for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            fn write_le(self, out: &mut [u8]) {
                out[..Self::SIZE].copy_from_slice(&self.to_le_bytes());
            }
            fn read_le(b: &[u8]) -> Self {
                let mut a = [0u8; Self::SIZE];
                a.copy_from_slice(&b[..Self::SIZE]);
                <$t>::from_le_bytes(a)
            }
        })*
    };
}

le_int!(u8, u16, u32, u64, i32, i64);

/// Little-endian appends into a fixed buffer (upstream wire.zig:33 Out).
pub struct Out<'b> {
    buf: &'b mut [u8],
    at: usize,
}

impl<'b> Out<'b> {
    /// The body starts past the header (upstream's `at = header_bytes`).
    pub fn new(buf: &'b mut [u8]) -> Out<'b> {
        Out {
            buf,
            at: HEADER_BYTES,
        }
    }

    pub fn int<T: LeInt>(&mut self, v: T) -> Result<(), WireError> {
        if self.at + T::SIZE > self.buf.len() {
            return Err(WireError::NoRoom);
        }
        v.write_le(&mut self.buf[self.at..]);
        self.at += T::SIZE;
        Ok(())
    }

    pub fn bytes(&mut self, b: &[u8]) -> Result<(), WireError> {
        if self.at + b.len() > self.buf.len() {
            return Err(WireError::NoRoom);
        }
        self.buf[self.at..self.at + b.len()].copy_from_slice(b);
        self.at += b.len();
        Ok(())
    }

    /// The write cursor (the pull's payload offset reads it; upstream's
    /// o.at field).
    pub fn at(&self) -> usize {
        self.at
    }

    /// Skip `n` bytes (the served payload's room, upstream's o.at +=).
    pub fn skip(&mut self, n: usize) {
        self.at += n;
    }

    /// The buffer's tail from the absolute offset `at` (the served
    /// payload's window, upstream indexing o.buf[o.at..]).
    pub fn from(&mut self, at: usize) -> &mut [u8] {
        &mut self.buf[at..]
    }

    /// Write the header over the first 40 bytes and return the whole
    /// message (upstream wire.zig:51 finish).
    pub fn finish(&mut self, mut h: Header) -> &[u8] {
        let body = &self.buf[HEADER_BYTES..self.at];
        h.len = body.len() as u32;
        h.crc = crc32(body);
        // the header built locally, then copied over the first 40 bytes
        let mut head = [0u8; HEADER_BYTES];
        pack_header(&mut head, h);
        self.buf[..HEADER_BYTES].copy_from_slice(&head);
        &self.buf[..self.at]
    }
}

/// Bounds-checked little-endian reads (upstream wire.zig:62 In).
pub struct In<'b> {
    pub buf: &'b [u8],
    at: usize,
}

impl<'b> In<'b> {
    pub fn new(buf: &'b [u8]) -> In<'b> {
        In { buf, at: 0 }
    }

    pub fn int<T: LeInt>(&mut self) -> Result<T, WireError> {
        if self.at + T::SIZE > self.buf.len() {
            return Err(WireError::Short);
        }
        let v = T::read_le(&self.buf[self.at..]);
        self.at += T::SIZE;
        Ok(v)
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'b [u8], WireError> {
        if self.at + n > self.buf.len() {
            return Err(WireError::Short);
        }
        let b = &self.buf[self.at..self.at + n];
        self.at += n;
        Ok(b)
    }
}

fn pack_header(out: &mut [u8; HEADER_BYTES], h: Header) {
    *out = [0; HEADER_BYTES];
    out[..4].copy_from_slice(MAGIC);
    out[4..6].copy_from_slice(&VERSION.to_le_bytes());
    out[6..8].copy_from_slice(&h.kind.raw().to_le_bytes());
    out[8..16].copy_from_slice(&h.from.to_le_bytes());
    out[16..24].copy_from_slice(&h.to.to_le_bytes());
    out[24..28].copy_from_slice(&h.len.to_le_bytes());
    out[28..32].copy_from_slice(&h.crc.to_le_bytes());
    out[32] = h.hops;
}

/// One opened message (upstream's inline struct at wire.zig:93).
pub struct Opened<'b> {
    pub header: Header,
    pub body: &'b [u8],
}

/// Check and parse a whole message; the body follows the header
/// (upstream wire.zig:93 open — the magic and version gate, the length
/// and CRC gates).
pub fn open<'m>(msg: &'m [u8]) -> Result<Opened<'m>, WireError> {
    if msg.len() < HEADER_BYTES {
        return Err(WireError::Short);
    }
    if msg[..4] != *MAGIC
        || u16::from_le_bytes(msg[4..6].try_into().expect("2 bytes")) != VERSION
    {
        return Err(WireError::Foreign);
    }
    let h = Header {
        kind: Kind::from_raw(u16::from_le_bytes(msg[6..8].try_into().expect("2 bytes"))),
        from: u64::from_le_bytes(msg[8..16].try_into().expect("8 bytes")),
        to: u64::from_le_bytes(msg[16..24].try_into().expect("8 bytes")),
        len: u32::from_le_bytes(msg[24..28].try_into().expect("4 bytes")),
        crc: u32::from_le_bytes(msg[28..32].try_into().expect("4 bytes")),
        hops: msg[32],
    };
    if msg.len() - HEADER_BYTES < h.len as usize {
        return Err(WireError::Short);
    }
    let body = &msg[HEADER_BYTES..HEADER_BYTES + h.len as usize];
    if crc32(body) != h.crc {
        return Err(WireError::Corrupt);
    }
    Ok(Opened { header: h, body })
}

/// Re-stamp a relayed message's hop count in place (the CRC covers only
/// the body) (upstream wire.zig:111 setHops).
pub fn set_hops(msg: &mut [u8], hops: u8) {
    msg[32] = hops;
}

fn name(o: &mut Out, n: &node::Name) -> Result<(), WireError> {
    o.int(n.len)?;
    o.bytes(&n.bytes)
}

fn read_name(i: &mut In) -> Result<node::Name, WireError> {
    // upstream reads the name's full 32 bytes always (wire.zig:120-125)
    let len: u8 = i.int()?;
    let bytes: [u8; 32] = i.bytes(32)?.try_into().expect("32 bytes");
    let n = node::Name { bytes, len };
    if n.len > n.bytes.len() as u8 {
        return Err(WireError::Corrupt);
    }
    Ok(n)
}

/// The inventory's body (upstream wire.zig:127 putInventory).
pub fn put_inventory(o: &mut Out, inv: &node::Inventory) -> Result<(), WireError> {
    o.int(inv.id)?;
    name(o, &inv.name)?;
    o.int(inv.backend as u8)?;
    name(o, &inv.chip)?;
    o.int(inv.gpu_cores)?;
    o.int(inv.unified as u8)?;
    for v in [
        inv.memory,
        inv.gpu_limit,
        inv.wired_limit_mb,
        inv.free,
        inv.bandwidth,
        inv.disk_free,
    ] {
        o.int(v)?;
    }
    o.int(inv.port_count)?;
    for p in inv.ports() {
        name(o, &p.device)?;
        o.int(p.kind as u8)?;
        o.int(p.up as u8)?;
        o.int(p.gbps)?;
        o.bytes(&p.gid)?;
        o.bytes(&p.peer_gid)?;
    }
    Ok(())
}

/// The inventory's parse (upstream wire.zig:146 getInventory — the
/// backend and port kinds' gates, the port ceiling).
pub fn get_inventory(i: &mut In) -> Result<node::Inventory, WireError> {
    let id = i.int()?;
    let name = read_name(i)?;
    let backend = match i.int::<u8>()? {
        1 => node::Backend::Metal,
        2 => node::Backend::Cuda,
        _ => return Err(WireError::Corrupt),
    };
    let chip = read_name(i)?;
    let gpu_cores = i.int()?;
    let unified = i.int::<u8>()? != 0;
    let memory = i.int()?;
    let gpu_limit = i.int()?;
    let wired_limit_mb = i.int()?;
    let free = i.int()?;
    let bandwidth = i.int()?;
    let disk_free = i.int()?;
    let mut inv = node::Inventory {
        id,
        name,
        backend,
        chip,
        gpu_cores,
        unified,
        memory,
        gpu_limit,
        wired_limit_mb,
        free,
        bandwidth,
        disk_free,
        ..node::Inventory::default()
    };
    let ports = i.int::<u8>()?;
    if ports > node::MAX_PORTS as u8 {
        return Err(WireError::Corrupt);
    }
    for _ in 0..ports {
        let mut p = node::Port {
            device: read_name(i)?,
            ..node::Port::default()
        };
        p.kind = match i.int::<u8>()? {
            1 => node::LinkKind::Tb5,
            2 => node::LinkKind::Cx5,
            3 => node::LinkKind::Cx7,
            _ => return Err(WireError::Corrupt),
        };
        p.up = i.int::<u8>()? != 0;
        p.gbps = i.int()?;
        p.gid.copy_from_slice(i.bytes(16)?);
        p.peer_gid.copy_from_slice(i.bytes(16)?);
        inv.add_port(p);
    }
    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_check_their_magic_length_and_crc() {
        // upstream wire.zig:172's test
        let mut buf = [0u8; 256];
        let mut o = Out::new(&mut buf);
        o.int(42u64).unwrap();
        let msg = o
            .finish(Header {
                kind: Kind::Leave,
                from: 7,
                to: 9,
                hops: 2,
                ..Header::default()
            })
            .to_vec();
        let got = open(&msg).unwrap();
        assert_eq!(got.header.kind, Kind::Leave);
        assert!(got.header.from == 7 && got.header.to == 9 && got.header.hops == 2 && got.body.len() == 8);
        let mut bad = buf;
        bad[HEADER_BYTES] ^= 1;
        assert!(matches!(open(&bad[..msg.len()]), Err(WireError::Corrupt)));
        assert!(matches!(open(&msg[..msg.len() - 1]), Err(WireError::Short)));
        let mut foreign = buf;
        foreign[0] = b'X';
        assert!(matches!(open(&foreign[..msg.len()]), Err(WireError::Foreign)));
    }

    #[test]
    fn an_inventory_round_trips_through_its_encoding() {
        // upstream wire.zig:189's test
        let mut inv = node::Inventory {
            id: 99,
            name: node::Name::of("n1"),
            chip: node::Name::of("Apple M3 Ultra"),
            gpu_cores: 80,
            memory: 512 * node::GIB,
            gpu_limit: 453 * node::GIB,
            bandwidth: 819_000_000_000,
            disk_free: 3 << 40,
            ..node::Inventory::default()
        };
        inv.add_port(node::Port {
            device: node::Name::of("rdma_en3"),
            up: true,
            gbps: 80,
            gid: [1; 16],
            peer_gid: [2; 16],
            ..node::Port::default()
        });
        let mut buf = [0u8; 1024];
        let mut o = Out::new(&mut buf);
        put_inventory(&mut o, &inv).unwrap();
        let msg = o
            .finish(Header {
                kind: Kind::Inventory,
                from: 99,
                ..Header::default()
            })
            .to_vec();
        let opened = open(&msg).unwrap();
        let mut i = In::new(opened.body);
        let back = get_inventory(&mut i).unwrap();
        // the inventory's fields ride back (the port's PartialEq over
        // the Inventory's fields, the fixed port list included)
        assert_eq!(inv.id, back.id);
        assert_eq!(inv.name, back.name);
        assert_eq!(inv.backend, back.backend);
        assert_eq!(inv.chip, back.chip);
        assert_eq!(inv.gpu_cores, back.gpu_cores);
        assert_eq!(inv.memory, back.memory);
        assert_eq!(inv.gpu_limit, back.gpu_limit);
        assert_eq!(inv.bandwidth, back.bandwidth);
        assert_eq!(inv.disk_free, back.disk_free);
        assert_eq!(inv.ports(), back.ports());
        let mut tiny = [0u8; 50];
        let mut t = Out::new(&mut tiny);
        assert_eq!(put_inventory(&mut t, &inv), Err(WireError::NoRoom));
    }
}

