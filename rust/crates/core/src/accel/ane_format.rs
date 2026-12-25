//! H14 (T6021/M2) anec program-format parser, ported from our own omarchy-ane libane/ane_m2.c (MIT).
//!
//! Port of `zig/src/accel/ane_format.zig` and `ane_tasks.zig` (pure host-side
//! parser; the DRM/Linux ioctl binding of `ane.zig` is hardware-dependent and
//! stays out of this crate).

use sha2::{Digest, Sha256};

use super::ane_tasks;

pub const HEADER_SIZE: u64 = 0x1000;
pub const FRAME_BYTES: u64 = 16;
/// H14 tile counts are 0x4000-byte units.
pub const TILE_UNIT_SHIFT: u32 = 14;
/// ANE_M2_MAX_BINDS (uapi ane_accel.h).
pub const MAX_BINDS: usize = 64;
/// ANE_M2_MAX_CALLS.
pub const MAX_TASKS: usize = 128;
/// Above the channel-id range, not 2/3.
pub const SCRATCH_BUFID: u32 = 0x40;
pub const SECTION_COUNT: usize = 6;

/// Firmware section ids for LOAD_PROGRAM, ascending (the digest order).
pub const SECTION_IDS: [u32; SECTION_COUNT] = [1, 2, 3, 4, 5, 7];

/// Upstream `ane_format.zig:21  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// File shorter than (or a record reaching past) the H14 layout.
    Truncated,
    /// Header version word is not the emitted 1 (the format's magic/version).
    BadMagic,
    /// A structural rule of the proven envelope refused the program.
    BadLayout,
    /// Kept for parity with the Zig error set; Rust allocations abort instead.
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Truncated => "Truncated",
            Error::BadMagic => "BadMagic",
            Error::BadLayout => "BadLayout",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoKind {
    Input,
    Output,
    Scratch,
}

/// One runtime buffer: ANEC channel id == tile index, direction, alloc size (emission: inputs asc, output, scratch).
///
/// Upstream: `ane_format.zig:38  pub const IoBind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoBind {
    pub buffer_id: u32,
    pub kind: IoKind,
    pub size: u64,
}

/// One operation-section ref: the {slot, tag} pair the firmware's BAR patch table binds for the call.
///
/// Upstream: `ane_format.zig:45  pub const Ref`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ref {
    pub slot: u32,
    pub tag: u32,
}

/// One LOAD_PROGRAM section payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub id: u32,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub io: Vec<IoBind>,
    /// Index of the scratch entry inside io, or None when no merge fired.
    pub scratch_io_index: Option<usize>,
    pub calls: u32,
    /// The union ref set of call 0 (single-record emission, calls == 1).
    pub refs: Vec<Ref>,
    /// The six section payloads, index i == section id SECTION_IDS[i].
    pub sections: [Section; SECTION_COUNT],
}

pub fn le16(d: &[u8], off: usize) -> u32 {
    u16::from_le_bytes([d[off], d[off + 1]]) as u32
}

pub fn le32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

fn le64(d: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        d[off],
        d[off + 1],
        d[off + 2],
        d[off + 3],
        d[off + 4],
        d[off + 5],
        d[off + 6],
        d[off + 7],
    ])
}

fn put_le32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_le64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Parse the H14 anec (ane_m2_program_build: extents rule + scratch merge).
///
/// Upstream: `ane_format.zig:80  pub fn parse`.
pub fn parse(anec: &[u8]) -> Result<Model, Error> {
    if (anec.len() as u64) < HEADER_SIZE {
        return Err(Error::Truncated);
    }
    let d = anec;
    let payload = le64(d, 0);
    let first_task = le32(d, 0x08);
    let task_count = le32(d, 0x0c);
    let tsk_size = le64(d, 0x10);
    let krn_size = le64(d, 0x18);
    let input_count = le32(d, 0x20);
    let version = le32(d, 0x24);

    if payload != anec.len() as u64 - HEADER_SIZE {
        return Err(Error::BadLayout);
    }
    if version != 1 {
        return Err(Error::BadMagic);
    }
    // Proven for input_count 1..2; the 3-input case is INFERRED from the Parakeet select island; >3 has no receipt.
    if !(1..=3).contains(&input_count) {
        return Err(Error::BadLayout);
    }
    if krn_size > payload {
        return Err(Error::BadLayout);
    }
    let const_off = payload - krn_size;
    if const_off & 0x3f != 0 {
        return Err(Error::BadLayout); // not 64-byte aligned
    }
    if tsk_size > const_off {
        return Err(Error::BadLayout);
    }

    // io table: output = channel 4, input k = channel 5+k; inputs ascending, then the output.
    let mut io: Vec<IoBind> = Vec::new();
    for k in 0..input_count as usize + 1 {
        let is_input = k < input_count as usize;
        let b: u32 = if is_input { 5 + k as u32 } else { 4 };
        // The call checker rejects io ids equal to the section ids 2/3.
        if b >= 0x20 || b == 2 || b == 3 {
            return Err(Error::BadLayout);
        }
        let tiles = le32(d, 0x28 + b as usize * 4);
        if tiles == 0 || tiles > (1 << 20) {
            return Err(Error::BadLayout);
        }
        io.push(IoBind {
            buffer_id: b,
            kind: if is_input { IoKind::Input } else { IoKind::Output },
            size: (tiles as u64) << TILE_UNIT_SHIFT,
        });
    }

    if tsk_size < FRAME_BYTES {
        return Err(Error::BadLayout);
    }
    let stream = &d[HEADER_SIZE as usize..(HEADER_SIZE + tsk_size) as usize];
    for &b in &stream[0..FRAME_BYTES as usize] {
        if b != 0 {
            return Err(Error::BadLayout); // task frame not zero
        }
    }
    let mut tasks = [ane_tasks::Task::default(); MAX_TASKS];
    let ntasks = ane_tasks::split_h14_tasks(stream, &mut tasks)?;
    if ntasks == 0 {
        return Err(Error::BadLayout);
    }
    if ntasks as u32 != task_count {
        return Err(Error::BadLayout);
    }
    if first_task != tasks[0].words * 4 {
        return Err(Error::BadLayout);
    }

    let derived = ane_tasks::derive_refs(stream, &tasks[..ntasks], &io)?;
    let mut scratch_io_index: Option<usize> = None;
    // The scratch entry fires whenever any ref names SCRATCH_BUFID (cross-task merge or an extents-rule scratch slot).
    let mut any_scratch = derived.scratch_used;
    for r in &derived.refs {
        if r.tag == SCRATCH_BUFID {
            any_scratch = true;
            break;
        }
    }
    if any_scratch {
        scratch_io_index = Some(io.len());
    }

    if let Some(scratch_idx) = scratch_io_index {
        // Merge fired: scratch BO = BAR-ref extents at the merged slot, floored by tiles[3], plus a guard page.
        let mut scratch_slot: u32 = 0;
        let mut found = false;
        for r in &derived.refs {
            if r.tag == SCRATCH_BUFID {
                scratch_slot = r.slot;
                found = true;
                break;
            }
        }
        if !found {
            return Err(Error::BadLayout);
        }
        let mut scratch_bytes = ane_tasks::scratch_size_bytes(
            stream,
            &tasks[..ntasks],
            scratch_slot,
            io[input_count as usize].size,
        );
        let declared: u64 = (le32(d, 0x28 + 3 * 4) as u64) << TILE_UNIT_SHIFT;
        if declared > scratch_bytes {
            scratch_bytes = declared;
        }
        scratch_bytes += 0x4000;
        if scratch_idx >= MAX_BINDS {
            return Err(Error::BadLayout);
        }
        io.push(IoBind {
            buffer_id: SCRATCH_BUFID,
            kind: IoKind::Scratch,
            size: scratch_bytes,
        });
    }

    // Generic section: 0x208-byte header + 0x30-byte entries.
    let gen_size = 0x208 + 0x30 * io.len();
    let mut generic = vec![0u8; gen_size];
    put_le32(&mut generic, 0x00, 1); // magic (fw135 0x481fc)
    put_le32(&mut generic, 0x04, 0x10); // version <= 0x10 (0x48208)
    put_le32(&mut generic, 0x204, io.len() as u32);
    for (k, e) in io.iter().enumerate() {
        let at = 0x208 + 0x30 * k;
        // Scratch resolves as an input-side buffer (validateCall only checks id != 2/3 and id uniqueness).
        let type_field: u32 = match e.kind {
            IoKind::Scratch | IoKind::Input => 0,
            IoKind::Output => 1,
        };
        let dir_field: u32 = if e.kind == IoKind::Output { 2 } else { 1 };
        put_le32(&mut generic, at, 1); // flags: present
        put_le32(&mut generic, at + 0x04, e.buffer_id);
        put_le32(&mut generic, at + 0x08, type_field);
        put_le32(&mut generic, at + 0x10, dir_field);
        put_le64(&mut generic, at + 0x20, e.size);
        put_le32(&mut generic, at + 0x28, 0xffff); // sentinel, mirrored from h14conv
    }

    // Kernel/constant section: the raw constant region.
    let kern = d[(HEADER_SIZE + const_off) as usize..(HEADER_SIZE + const_off + krn_size) as usize].to_vec();

    // Descriptor section: the raw task stream.
    let desc = stream.to_vec();

    // Operation section: u32 tot + N 0x40c-byte records; tdCount 0 short-circuits the ref resolver (fw135 0x48904).
    let mut oper = vec![0u8; 4 + 0x40c];
    put_le32(&mut oper, 0, 1); // calls
    put_le32(&mut oper, 0x0c, derived.refs.len() as u32); // rec+0x08, rec at +4
    for (j, r) in derived.refs.iter().enumerate() {
        put_le32(&mut oper, 0x10 + 8 * j, r.slot);
        put_le32(&mut oper, 0x10 + 8 * j + 4, r.tag);
    }

    // Procedure section: mirrors the h14conv procedure.bin; record +4 = eCSneCmdProgramProcedureContentType_3.
    let mut proc = vec![0u8; 0x38];
    put_le32(&mut proc, 0x00, 1);
    put_le64(&mut proc, 0x08, 0x18);
    put_le64(&mut proc, 0x10, 0x20);
    put_le32(&mut proc, 0x18, 1);
    put_le32(&mut proc, 0x1c, 3);
    put_le32(&mut proc, 0x28, 1);
    put_le32(&mut proc, 0x30, 0xffff_ffff);
    put_le32(&mut proc, 0x34, 4);

    // tdprop: one segment over the whole descriptor; blockNbr from the firmware block walk (fw135 0x48798).
    let blocks = ane_tasks::tdprop_block_count(&desc)?;
    if blocks == 0 {
        return Err(Error::BadLayout);
    }
    let mut tdp = vec![0u8; 40];
    put_le32(&mut tdp, 0x00, 1);
    put_le32(&mut tdp, 0x0c, blocks);
    put_le64(&mut tdp, 0x20, tsk_size);

    Ok(Model {
        io,
        scratch_io_index,
        calls: 1,
        refs: derived.refs,
        sections: [
            Section { id: SECTION_IDS[0], bytes: generic },    // generic
            Section { id: SECTION_IDS[1], bytes: kern },   // kernel
            Section { id: SECTION_IDS[2], bytes: desc },   // descriptor
            Section { id: SECTION_IDS[3], bytes: oper },   // operation
            Section { id: SECTION_IDS[4], bytes: proc },   // procedure
            Section { id: SECTION_IDS[5], bytes: tdp },    // tdprop
        ],
    })
}

/// The PROG_LOAD dedup key: SHA-256 of {u64 id, u64 size, bytes} per section, ascending id order; duplicates refuse.
///
/// Upstream: `ane_format.zig:186  pub fn digest`.
pub fn digest(sections: &[Section]) -> Result<[u8; 32], Error> {
    if sections.is_empty() {
        return Err(Error::BadLayout);
    }
    let mut sorted: Vec<&Section> = sections.iter().collect();
    sorted.sort_by_key(|s| s.id);
    for (i, s) in sorted.iter().enumerate() {
        if s.bytes.is_empty() {
            return Err(Error::BadLayout);
        }
        if i > 0 && sorted[i - 1].id == s.id {
            return Err(Error::BadLayout);
        }
    }
    let mut h = Sha256::new();
    for s in &sorted {
        let mut hdr = [0u8; 16];
        hdr[0..8].copy_from_slice(&(s.id as u64).to_le_bytes());
        hdr[8..16].copy_from_slice(&(s.bytes.len() as u64).to_le_bytes());
        h.update(hdr);
        h.update(&s.bytes);
    }
    let out = h.finalize();
    let mut bytes = [0u8; 32];
    bytes.copy_from_slice(&out);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADD_FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/h14/add.anec");
    const KT_FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/h14/island-a-kt.anec");
    const SELECT_FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/h14/island-b-select-runtime.anec");
    const RMS_FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/h14/rms-c2048-gamma.anec");

    fn expect_digest(want_hex: &str, d: [u8; 32]) {
        let mut want = [0u8; 32];
        for i in 0..32 {
            want[i] = u8::from_str_radix(&want_hex[i * 2..i * 2 + 2], 16).unwrap();
        }
        assert_eq!(&want, &d);
    }

    // Digest pinning: libane ane_m2_program_build + ane_m2_program_digest output on the same bytes (omarchy-ane 91d051c).
    #[test]
    fn digest_matches_libane_on_the_add_fixture() {
        let m = parse(ADD_FIXTURE).unwrap();
        expect_digest(
            "e2f7743fca69b3298cd6a586f330f751a3646e0677625f255fc3b0d430657e12",
            digest(&m.sections).unwrap(),
        );
    }

    #[test]
    fn digest_matches_libane_on_island_fixtures_with_scratch_merge() {
        let kt = parse(KT_FIXTURE).unwrap();
        expect_digest(
            "4f43239cf320e330f6f821d52471b97fd57efddab355c5c7ce5ef948b0bba028",
            digest(&kt.sections).unwrap(),
        );
        let sel = parse(SELECT_FIXTURE).unwrap();
        expect_digest(
            "ddceab76b8b96388a728fcbae53d37705067b568e6032591cee669f8e152efd0",
            digest(&sel.sections).unwrap(),
        );
        let rms = parse(RMS_FIXTURE).unwrap();
        expect_digest(
            "6c7ce245c56826a557a2d8592a1da6669a1ce61da3441d8bce8d6a8ffbd49c95",
            digest(&rms.sections).unwrap(),
        );
    }

    #[test]
    fn round_trip_add_fixture_io_binds_and_section_shapes() {
        let m = parse(ADD_FIXTURE).unwrap();
        // inputs ascending (ch 5, 6), then the output (ch 4).
        assert_eq!(3, m.io.len());
        assert_eq!(5, m.io[0].buffer_id);
        assert_eq!(IoKind::Input, m.io[0].kind);
        assert_eq!(6, m.io[1].buffer_id);
        assert_eq!(IoKind::Input, m.io[1].kind);
        assert_eq!(4, m.io[2].buffer_id);
        assert_eq!(IoKind::Output, m.io[2].kind);
        assert_eq!(0x8000, m.io[0].size); // 2 tiles << 14
        assert!(m.scratch_io_index.is_none());
        assert_eq!(1, m.calls);
        // refs {slot 4 -> tag 5}{5 -> 4}{6 -> 6}, the proven add set.
        assert_eq!(3, m.refs.len());
        assert_eq!(Ref { slot: 4, tag: 5 }, m.refs[0]);
        assert_eq!(Ref { slot: 5, tag: 4 }, m.refs[1]);
        assert_eq!(Ref { slot: 6, tag: 6 }, m.refs[2]);
        // Section ids ascending; shapes match libane (generic, kernel, descriptor, operation, procedure, tdprop).
        for (i, s) in m.sections.iter().enumerate() {
            assert_eq!(SECTION_IDS[i], s.id);
        }
        let want_sizes = [664usize, 16384, 260, 1040, 56, 40];
        for (s, want) in m.sections.iter().zip(want_sizes) {
            assert_eq!(want, s.bytes.len());
        }
        // Generic-section magic + entry count, operation-record ref count.
        assert_eq!(1, le32(&m.sections[0].bytes, 0));
        assert_eq!(3, le32(&m.sections[0].bytes, 0x204));
        assert_eq!(1, le32(&m.sections[3].bytes, 0));
        assert_eq!(3, le32(&m.sections[3].bytes, 0x0c));
    }

    #[test]
    fn round_trip_island_select_runtime_scratch_merge_shape() {
        let m = parse(SELECT_FIXTURE).unwrap();
        assert_eq!(5, m.io.len());
        assert_eq!(4, m.scratch_io_index.unwrap());
        let s = m.io[4];
        assert_eq!(SCRATCH_BUFID, s.buffer_id);
        assert_eq!(IoKind::Scratch, s.kind);
        assert_eq!(6897664, s.size);
        // Ascending inputs 5, 6, 7 then output 4.
        assert_eq!(7, m.io[2].buffer_id);
        assert_eq!(IoKind::Output, m.io[3].kind);
        // The scratch-merged slot 3 ref and the blend-rank refs.
        assert_eq!(6, m.refs.len());
        assert_eq!(3, m.refs[1].slot);
        assert_eq!(SCRATCH_BUFID, m.refs[1].tag);
    }

    #[test]
    fn truncated_anec_refuses() {
        assert_eq!(
            Err(Error::Truncated),
            parse(&ADD_FIXTURE[0..HEADER_SIZE as usize - 1]).map(|_| ())
        );
        assert_eq!(
            Err(Error::Truncated),
            parse(&ADD_FIXTURE[0..3]).map(|_| ())
        );
        // A record header whose payload runs past its task: inflate task 0's word count (stream bytes 16.., words at +2).
        let mut bad = ADD_FIXTURE.to_vec();
        let at = HEADER_SIZE as usize + 16 + 2;
        bad[at..at + 2].copy_from_slice(&0x7ffu16.to_le_bytes());
        assert_eq!(Err(Error::BadLayout), parse(&bad).map(|_| ()));
    }

    #[test]
    fn bad_magic_version_word_refuses() {
        let mut bad = ADD_FIXTURE.to_vec();
        bad[0x24..0x28].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(Err(Error::BadMagic), parse(&bad).map(|_| ()));
        bad[0x24..0x28].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(Err(Error::BadMagic), parse(&bad).map(|_| ()));
    }

    #[test]
    fn digest_frames_sections_in_ascending_id_order_and_refuses_duplicates() {
        let one = vec![1u8, 2, 3];
        let two = vec![9u8, 8];
        let fwd = [
            Section { id: 1, bytes: one.clone() },
            Section { id: 7, bytes: two.clone() },
        ];
        let rev = [
            Section { id: 7, bytes: two.clone() },
            Section { id: 1, bytes: one.clone() },
        ];
        let d1 = digest(&fwd).unwrap();
        let d2 = digest(&rev).unwrap();
        assert_eq!(d1, d2);
        // Framing pin against a hand-rolled hash: u64 id + u64 size + bytes.
        let mut h = Sha256::new();
        let mut hdr = [0u8; 16];
        hdr[0..8].copy_from_slice(&1u64.to_le_bytes());
        hdr[8..16].copy_from_slice(&3u64.to_le_bytes());
        h.update(hdr);
        h.update(&one);
        hdr[0..8].copy_from_slice(&7u64.to_le_bytes());
        hdr[8..16].copy_from_slice(&2u64.to_le_bytes());
        h.update(hdr);
        h.update(&two);
        let want: [u8; 32] = h.finalize().into();
        assert_eq!(want, d1);
        // Empty and duplicate sections refuse.
        assert_eq!(
            Err(Error::BadLayout),
            digest(&[
                Section { id: 1, bytes: one.clone() },
                Section { id: 1, bytes: one.clone() }
            ])
            .map(|_| ())
        );
        assert_eq!(
            Err(Error::BadLayout),
            digest(&[Section { id: 1, bytes: Vec::new() }]).map(|_| ())
        );
    }
}
