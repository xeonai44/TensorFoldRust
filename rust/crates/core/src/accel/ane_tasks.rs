//! H14 task-stream internals from our own omarchy-ane libane/ane_m2.c (MIT): task walk and BAR-ref merge.
//!
//! Port of `zig/src/accel/ane_tasks.zig`.

use super::ane_format::{
    le16, le32, SCRATCH_BUFID, Error, IoBind, IoKind, Ref, MAX_BINDS, MAX_TASKS, FRAME_BYTES,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Task {
    pub off: u64,
    pub words: u32,
}

/// H14 task-stream walk (ane_m2.c split_h14_tasks): word count in u16@+2 bits 10:0, 16-byte frames, zero filler.
///
/// Upstream: `ane_tasks.zig:18  pub fn splitH14Tasks`.
pub fn split_h14_tasks(stream: &[u8], tasks: &mut [Task]) -> Result<usize, Error> {
    let mut n: usize = 0;
    let mut off: u64 = 0;
    let bytes = stream.len() as u64;
    while off < bytes {
        if bytes - off < 4 {
            for &b in &stream[off as usize..] {
                if b != 0 {
                    return Err(Error::BadLayout);
                }
            }
            break;
        }
        let words = le16(stream, (off + 2) as usize) & 0x7ff;
        if words == 0 {
            off += FRAME_BYTES;
            if off > bytes {
                off = bytes;
            }
            continue;
        }
        if words < 8 {
            return Err(Error::BadLayout);
        }
        let task_bytes: u64 = words as u64 * 4;
        if task_bytes > bytes - off {
            return Err(Error::BadLayout);
        }
        let mut end = (off + task_bytes + 15) & !15u64;
        if end > bytes {
            end = bytes;
        }
        let mut i = off + task_bytes;
        while i < end {
            if stream[i as usize] != 0 {
                return Err(Error::BadLayout);
            }
            i += 1;
        }
        if n == MAX_TASKS || n == tasks.len() {
            return Err(Error::BadLayout);
        }
        tasks[n] = Task { off, words };
        n += 1;
        off = end;
    }
    Ok(n)
}

const BAR_SLOTS: usize = 0x40;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SlotStat {
    max_offset: u32,
    chunk: u32,
    off_a: u32,
    off_b: u32,
    off_n: u8,
}

fn note_offset(stat: &mut SlotStat, p0: u32) {
    if stat.off_n == 0 {
        stat.off_a = p0;
        stat.off_n = 1;
    } else {
        let prev = if stat.off_n == 1 { stat.off_a } else { stat.off_b };
        let diff = p0.abs_diff(prev);
        if stat.off_n == 1 || diff < stat.chunk {
            stat.chunk = diff;
        }
        stat.off_b = p0;
        stat.off_n = 2;
    }
    if p0 > stat.max_offset {
        stat.max_offset = p0;
    }
}

const TD_KDMA_LO: u32 = 0x1900;
const TD_KDMA_HI: u32 = 0x1a40;
const TD_DST: u32 = 0x1508;
const TD_SRC_A: u32 = 0x1110;
const TD_SRC_B: u32 = 0x1128;

/// Record count from a dense record header.
fn rec_count(h: u32) -> u32 {
    if h & 0x8000_0000 != 0 {
        1 + ((h >> 15) & 0xffff).count_ones()
    } else {
        ((h >> 15) & 0x3f) + 1
    }
}

/// Smallest bound channel whose alloc >= reach, preferring exact fit; ties go to the lower channel id.
fn pick_smallest_fit(io: &[IoBind], kind: IoKind, reach: u64) -> Option<u32> {
    let mut best: u32 = u32::MAX;
    let mut best_size: u64 = u64::MAX;
    for e in io {
        if e.kind != kind {
            continue;
        }
        if e.size < reach {
            continue;
        }
        if e.size < best_size || (e.size == best_size && e.buffer_id < best) {
            best = e.buffer_id;
            best_size = e.size;
        }
    }
    if best == u32::MAX {
        None
    } else {
        Some(best)
    }
}

/// Extents-fit BAR-ref role rule (ane_m2.c bar_ref_tag_extents).
fn bar_ref_tag_extents(
    addr: u32,
    slot: u32,
    dst_stat: &SlotStat,
    src_stat: &SlotStat,
    max_in_alloc: u32,
    is_matmul: bool,
    io: &[IoBind],
) -> Result<u32, Error> {
    if (TD_KDMA_LO..TD_KDMA_HI).contains(&addr) {
        return Ok(2);
    }
    if addr == TD_DST {
        if dst_stat.chunk == 0 {
            // Single-ref dst slot: smallest output channel with alloc > 0.
            return pick_smallest_fit(io, IoKind::Output, 1).ok_or(Error::BadLayout);
        }
        let reach: u64 = dst_stat.max_offset as u64 + dst_stat.chunk as u64;
        if let Some(t) = pick_smallest_fit(io, IoKind::Output, reach) {
            return Ok(t);
        }
        // Multi-ref dst over-count; retry with reach = max_offset only.
        if let Some(t) = pick_smallest_fit(io, IoKind::Output, dst_stat.max_offset as u64) {
            return Ok(t);
        }
        return Ok(SCRATCH_BUFID); // merge at the cross-task union
    }
    if addr == TD_SRC_A || addr == TD_SRC_B {
        if slot <= 1 {
            return Ok(2); // kernel-base convention
        }
        if is_matmul {
            return Ok(slot); // H14 channel-intrinsic matmul binding
        }
        // Elementwise src slots 2/3: smallest input channel covering offset+chunk; chunk 0 = whole-surface read.
        let mut reach: u64 = src_stat.max_offset as u64 + src_stat.chunk as u64;
        if src_stat.chunk == 0 {
            reach += max_in_alloc as u64;
        }
        if let Some(t) = pick_smallest_fit(io, IoKind::Input, reach) {
            return Ok(t);
        }
        return Ok(SCRATCH_BUFID); // cross-task scratch surface
    }
    Err(Error::BadLayout) // register role not identified
}

/// Legacy slot-based rule (ane_m2.c bar_ref_tag_legacy); kept so the stage 1-4 fixtures stay byte-identical.
fn bar_ref_tag_legacy(addr: u32, slot: u32) -> Result<u32, Error> {
    if (TD_KDMA_LO..TD_KDMA_HI).contains(&addr) {
        return Ok(2);
    }
    if addr == TD_DST {
        return Ok(4);
    }
    if addr == TD_SRC_A || addr == TD_SRC_B {
        if slot <= 1 {
            return Ok(2);
        }
        if slot <= 3 {
            return Err(Error::BadLayout);
        }
        return Ok(if addr == TD_SRC_A { 5 } else { 6 });
    }
    Err(Error::BadLayout)
}

/// Internal ref keeping the patched register address for scratch eligibility (not part of the emitted bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TaskRef {
    slot: u32,
    tag: u32,
    addr: u32,
}

/// Collect a task's BAR refs (deduped within the task), extents rule.
#[allow(clippy::too_many_arguments)]
fn refs_of_task(
    tp: &[u8],
    words: u32,
    out: &mut [TaskRef],
    dst_stats: &[SlotStat; BAR_SLOTS],
    src_stats: &[SlotStat; BAR_SLOTS],
    rank_blend: &[u32; BAR_SLOTS],
    blend_mode: bool,
    is_matmul: bool,
    io: &[IoBind],
    max_in_alloc: u32,
) -> Result<usize, Error> {
    let mut n: usize = 0;
    let mut idx: u32 = if (le32(tp, 28) & 3) == 3 { 9 } else { 8 };
    while idx < words {
        let h = le32(tp, idx as usize * 4);
        let rc = rec_count(h);
        if idx + 1 + rc > words {
            return Err(Error::BadLayout);
        }
        if h & 0x8000_0000 == 0 && h & 0x2000_0000 != 0 {
            if h & 0x1000_0000 != 0 {
                return Err(Error::BadLayout); // undecided bit 28
            }
            let slot = ((h >> 23) & 0x3f) as usize;
            let addr = (h & 0x7fff) * 4;
            let is_src = addr == TD_SRC_A || addr == TD_SRC_B;
            // Blend-pipeline pure input slots take the blend rank; unmapped blend src slots are scratch.
            let tag: u32 = if blend_mode && is_src && slot > 1 {
                if rank_blend[slot] != u32::MAX {
                    rank_blend[slot]
                } else {
                    SCRATCH_BUFID
                }
            } else if is_matmul || blend_mode || (is_src && (slot == 2 || slot == 3)) {
                bar_ref_tag_extents(
                    addr,
                    slot as u32,
                    &dst_stats[slot],
                    &src_stats[slot],
                    max_in_alloc,
                    is_matmul,
                    io,
                )?
            } else {
                bar_ref_tag_legacy(addr, slot as u32)?
            };
            let mut found = false;
            for r in &out[0..n] {
                if r.slot == slot as u32 {
                    found = true; // first tag wins; dedupe
                    break;
                }
            }
            if !found {
                if n == out.len() {
                    return Err(Error::BadLayout);
                }
                out[n] = TaskRef {
                    slot: slot as u32,
                    tag,
                    addr,
                };
                n += 1;
            }
        }
        idx += 1 + rc;
    }
    Ok(n)
}

fn scratch_eligible(addr: u32) -> bool {
    addr == TD_DST
        || (TD_KDMA_LO..TD_KDMA_HI).contains(&addr)
        || addr == TD_SRC_A
        || addr == TD_SRC_B
}

pub struct DerivedRefs {
    pub refs: Vec<Ref>,
    pub scratch_used: bool,
}

/// Union {slot, tag} set across all tasks (ane_m2.c derive_refs, extents rule + scratch merge). Single-record model.
///
/// Upstream: `ane_tasks.zig:240  pub fn deriveRefs`.
pub fn derive_refs(stream: &[u8], tasks: &[Task], io: &[IoBind]) -> Result<DerivedRefs, Error> {
    let mut union_tag: [u32; BAR_SLOTS] = [u32::MAX; BAR_SLOTS];
    let mut union_addr_any: [u32; BAR_SLOTS] = [0; BAR_SLOTS];
    let mut union_slots: [u32; BAR_SLOTS] = [0; BAR_SLOTS];
    let mut union_count: usize = 0;
    let mut dst_stats: [SlotStat; BAR_SLOTS] = [SlotStat::default(); BAR_SLOTS];
    let mut src_stats: [SlotStat; BAR_SLOTS] = [SlotStat::default(); BAR_SLOTS];
    let mut slot_has_dst: [bool; BAR_SLOTS] = [false; BAR_SLOTS];
    let mut rank_src_a: [u32; BAR_SLOTS] = [u32::MAX; BAR_SLOTS];
    let mut rank_src_b: [u32; BAR_SLOTS] = [u32::MAX; BAR_SLOTS];
    let mut rank_blend: [u32; BAR_SLOTS] = [u32::MAX; BAR_SLOTS];
    let mut src_a_slots: [u32; BAR_SLOTS] = [0; BAR_SLOTS];
    let mut src_b_slots: [u32; BAR_SLOTS] = [0; BAR_SLOTS];
    let mut src_a_count: usize = 0;
    let mut src_b_count: usize = 0;
    let mut max_in_alloc: u32 = 0;
    for e in io {
        if e.kind == IoKind::Input && e.size <= u32::MAX as u64 && e.size > max_in_alloc as u64 {
            max_in_alloc = e.size as u32;
        }
    }
    // Pass 1: per-(slot, register-class) offsets and src slot collection.
    for t in tasks {
        let tp = &stream[t.off as usize..];
        let mut idx: u32 = if (le32(tp, 28) & 3) == 3 { 9 } else { 8 };
        while idx < t.words {
            let h = le32(tp, idx as usize * 4);
            let rc = rec_count(h);
            if idx + 1 + rc > t.words {
                return Err(Error::BadLayout);
            }
            if h & 0x8000_0000 == 0 && h & 0x2000_0000 != 0 {
                if h & 0x1000_0000 != 0 {
                    return Err(Error::BadLayout);
                }
                let slot = ((h >> 23) & 0x3f) as usize;
                let addr = (h & 0x7fff) * 4;
                let p0 = le32(tp, (idx + 1) as usize * 4);
                if addr == TD_DST {
                    slot_has_dst[slot] = true;
                    note_offset(&mut dst_stats[slot], p0);
                } else if addr == TD_SRC_A || addr == TD_SRC_B {
                    note_offset(&mut src_stats[slot], p0);
                    if addr == TD_SRC_A && rank_src_a[slot] == u32::MAX {
                        rank_src_a[slot] = 0; // seen; dedupe later refs
                        if slot > 1 && !slot_has_dst[slot] {
                            if src_a_count == BAR_SLOTS {
                                return Err(Error::BadLayout);
                            }
                            src_a_slots[src_a_count] = slot as u32;
                            src_a_count += 1;
                        }
                    }
                    if addr == TD_SRC_B
                        && rank_src_b[slot] == u32::MAX
                        && slot > 1
                        && !slot_has_dst[slot]
                    {
                        if src_b_count == BAR_SLOTS {
                            return Err(Error::BadLayout);
                        }
                        src_b_slots[src_b_count] = slot as u32;
                        src_b_count += 1;
                    }
                }
            }
            idx += 1 + rc;
        }
    }
    src_a_slots[0..src_a_count].sort_unstable();
    src_b_slots[0..src_b_count].sort_unstable();
    for (r, s) in src_a_slots[0..src_a_count].iter().enumerate() {
        rank_src_a[*s as usize] = r as u32;
    }
    for (r, s) in src_b_slots[0..src_b_count].iter().enumerate() {
        rank_src_b[*s as usize] = r as u32;
    }
    // Blend-pipeline detection (srcB slots below srcA slots): srcB descending take ch5+, srcA ascending continue.
    let mut blend_mode = false;
    {
        let mut src_b_lo: u32 = u32::MAX;
        let mut src_a_hi: u32 = 0;
        for &s in &src_b_slots[0..src_b_count] {
            if s > 1 && s < src_b_lo {
                src_b_lo = s;
            }
        }
        for &s in &src_a_slots[0..src_a_count] {
            if s > src_a_hi {
                src_a_hi = s;
            }
        }
        if src_b_lo != u32::MAX && src_a_hi != 0 && src_b_lo < src_a_hi {
            blend_mode = true;
            let mut rank: u32 = 0;
            let mut i = src_b_count;
            while i > 0 {
                i -= 1;
                if src_b_slots[i] > 1 {
                    rank_blend[src_b_slots[i] as usize] = 5 + rank;
                    rank += 1;
                }
            }
            for &s in &src_a_slots[0..src_a_count] {
                rank_blend[s as usize] = 5 + rank;
                rank += 1;
            }
        }
    }
    let is_matmul = src_a_count >= 2;
    // Pass 2: per-task refs unioned across tasks; scratch-eligible conflicts merge to scratch_bufid, else refuse.
    let mut task_refs: [TaskRef; MAX_BINDS] = [TaskRef::default(); MAX_BINDS];
    let mut scratch_used = false;
    for t in tasks {
        let tp = &stream[t.off as usize..];
        let n = refs_of_task(
            tp,
            t.words,
            &mut task_refs,
            &dst_stats,
            &src_stats,
            &rank_blend,
            blend_mode,
            is_matmul,
            io,
            max_in_alloc,
        )?;
        for r in &task_refs[0..n] {
            let s = r.slot as usize;
            if union_tag[s] == u32::MAX {
                union_tag[s] = r.tag;
                union_addr_any[s] = r.addr;
                union_slots[union_count] = s as u32;
                union_count += 1;
                continue;
            }
            if union_tag[s] == r.tag {
                continue;
            }
            if !scratch_eligible(union_addr_any[s]) || !scratch_eligible(r.addr) {
                return Err(Error::BadLayout); // non-mergeable mix
            }
            union_tag[s] = SCRATCH_BUFID;
            scratch_used = true;
        }
    }
    if union_count == 0 {
        return Err(Error::BadLayout); // no BAR-ref record
    }
    // Stable ascending-slot order (the proven add emission order).
    let mut refs: Vec<Ref> = Vec::with_capacity(union_count);
    for &s in &union_slots[0..union_count] {
        refs.push(Ref {
            slot: s,
            tag: union_tag[s as usize],
        });
    }
    refs.sort_by_key(|r| r.slot);
    // Every ref must name the kernel section, the scratch buffer, or a bound channel; tag 3 is never legal.
    for r in &refs {
        let mut known = r.tag == 2 || r.tag == SCRATCH_BUFID;
        if !known {
            for e in io {
                if e.buffer_id == r.tag {
                    known = true;
                    break;
                }
            }
        }
        if !known {
            return Err(Error::BadLayout);
        }
    }
    Ok(DerivedRefs { refs, scratch_used })
}

/// scratch_size_bytes: scratch BO = max payload0 + output_size at the merged slot, 16 KiB aligned.
///
/// Upstream: `ane_tasks.zig:340  pub fn scratchSizeBytes`.
pub fn scratch_size_bytes(stream: &[u8], tasks: &[Task], slot: u32, output_size: u64) -> u64 {
    let mut max_payload: u64 = 0;
    for t in tasks {
        let tp = &stream[t.off as usize..];
        let mut idx: u32 = if (le32(tp, 28) & 3) == 3 { 9 } else { 8 };
        while idx < t.words {
            let h = le32(tp, idx as usize * 4);
            let rc = rec_count(h);
            if idx + 1 + rc > t.words {
                break;
            }
            if h & 0x8000_0000 == 0
                && h & 0x2000_0000 != 0
                && ((h >> 23) & 0x3f) == slot
                && rc >= 1
            {
                let p0 = le32(tp, (idx + 1) as usize * 4);
                if p0 as u64 > max_payload {
                    max_payload = p0 as u64;
                }
            }
            idx += 1 + rc;
        }
    }
    (max_payload + output_size + 0x3fff) & !0x3fffu64
}

/// tdprop block walk (fw135 0x486a0): stride 0x30 if w0&4 else 0x10; block = ((u16@blk+2 & 0x7ff) << 2 + 0xf) & 0x3ff0.
///
/// Upstream: `ane_tasks.zig:361  pub fn tdpropBlockCount`.
pub fn tdprop_block_count(desc: &[u8]) -> Result<u32, Error> {
    if desc.len() < 4 {
        return Err(Error::Truncated);
    }
    let w0 = le32(desc, 0);
    let stride: u64 = if w0 & 4 != 0 { 0x30 } else { 0x10 };
    let mut cur: u64 = stride;
    let mut walked: u32 = 0;
    let mut last: u64 = 0;
    while cur < desc.len() as u64 {
        if desc.len() as u64 - cur < 4 {
            return Err(Error::Truncated);
        }
        let blk = (le16(desc, (cur + 2) as usize) & 0x7ff) as u64;
        last = cur;
        if blk == 0 {
            return Err(Error::BadLayout);
        }
        cur += ((blk << 2) + 0xf) & 0x3ff0;
        walked += 1;
    }
    if w0 & 1 != 0 && desc.len() as u64 > stride {
        if desc.len() as u64 - last < 0x1c {
            return Err(Error::Truncated);
        }
        if le32(desc, (last + 0x18) as usize) != 0 {
            return Err(Error::BadLayout);
        }
    }
    Ok(walked)
}
