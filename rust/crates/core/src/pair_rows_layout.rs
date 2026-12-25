//! The seam window's regions and the bf16 frame ABI, shared by the link and
//! the host-copy Loopback.
//!
//! Port of `zig/src/core/pair_rows_layout.zig` (151 lines). Upstream's `Ref`
//! aliases `exlr8_projection.zig`'s `{ buf, off }`; that module is not ported
//! yet, so the same shape is defined here. `seam` takes the port's swapping
//! owning pass (`tensorfold_metal::owned_pass::Pass`) so it can end the
//! encoder and reopen it across the event hand-off. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::owned_pass::Pass;
use tensorfold_metal::sync::SharedEvent;
use tensorfold_metal::Fence;

/// A buffer and an offset into it (upstream `pair_rows_layout.zig:7  Ref`,
/// aliasing `exlr8_projection.Ref`).
pub use crate::exlr8_projection::Ref;

pub const PAGE: usize = 16384;

/// Upstream: `pair_rows_layout.zig:10  pages`.
pub const fn pages(n: usize) -> usize {
    n.div_ceil(PAGE) * PAGE
}

/// A command's words at most: a 262,144-token prompt and its head.
///
/// Upstream: `pair_rows_layout.zig:14  command_words`.
pub const COMMAND_WORDS: usize = 262144 + 64;

/// Upstream: `pair_rows_layout.zig:15  CMD_BYTES`.
pub const CMD_BYTES: usize = pages(8 + 4 * COMMAND_WORDS);

/// Upstream: `pair_rows_layout.zig:16  JOBS`.
pub const JOBS: usize = 4096;

/// Which parity slot x uses: rank r cannot finish x without the peer's x,
/// so the peer is at most one exchange ahead.
///
/// Upstream: `pair_rows_layout.zig:19  Slot`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    A = 0,
    B = 1,
}

impl Slot {
    const fn index(self) -> usize {
        self as usize
    }
}

/// Upstream: `pair_rows_layout.zig:21  slotOf`.
pub fn slot_of(x: u32) -> Slot {
    if x % 2 == 0 { Slot::A } else { Slot::B }
}

/// The window on both Macs: parts in/out by parity (a page before each out),
/// commands, flags, host words.
///
/// Upstream: `pair_rows_layout.zig:26  Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub slot: usize,
}

impl Layout {
    /// Upstream: `pair_rows_layout.zig:29  recv`.
    pub fn recv(&self, x: u32) -> usize {
        slot_of(x).index() * self.slot
    }

    /// Upstream: `pair_rows_layout.zig:32  send`.
    pub fn send(&self, x: u32) -> usize {
        2 * self.slot + slot_of(x).index() * (PAGE + self.slot) + PAGE
    }

    /// Upstream: `pair_rows_layout.zig:35  cmdIn`.
    pub fn cmd_in(&self) -> usize {
        4 * self.slot + 2 * PAGE
    }

    /// Upstream: `pair_rows_layout.zig:38  cmdOut`.
    pub fn cmd_out(&self) -> usize {
        self.cmd_in() + CMD_BYTES + PAGE
    }

    /// Upstream: `pair_rows_layout.zig:41  flags`.
    pub fn flags(&self) -> usize {
        self.cmd_out() + CMD_BYTES
    }

    /// Upstream: `pair_rows_layout.zig:44  sync`.
    pub fn sync(&self) -> usize {
        self.flags() + PAGE
    }

    /// Upstream: `pair_rows_layout.zig:47  window`.
    pub fn window(&self) -> usize {
        self.sync() + PAGE
    }
}

/// u64 in the flag page: the last exchange whose peer part has landed
/// (written by the peer's relay).
///
/// Upstream: `pair_rows_layout.zig:51  FLAG`.
pub const FLAG: usize = 0;
/// Upstream: `pair_rows_layout.zig:52  HELLO`.
pub const HELLO: usize = 64;
/// u64, at rank 1: the last command rank 0 has written.
///
/// Upstream: `pair_rows_layout.zig:53  CMD_FLAG`.
pub const CMD_FLAG: usize = 128;
/// u64, at rank 0: the last command rank 1 has copied out.
///
/// Upstream: `pair_rows_layout.zig:54  CMD_ACK`.
pub const CMD_ACK: usize = 192;
/// u64: the peer has loaded its model.
///
/// Upstream: `pair_rows_layout.zig:55  READY`.
pub const READY: usize = 256;
/// u64: the peer's watchdog ran; a rank idle in no round still sees a dead
/// peer through this.
///
/// Upstream: `pair_rows_layout.zig:56  BEAT`.
pub const BEAT: usize = 320;

// The sync page's words shared with pair_rows.metal: POSTED last released
// exchange, FAILED give-ups, OBSERVED refusals.
/// Upstream: `pair_rows_layout.zig:59  POSTED`.
pub const POSTED: usize = 0;
/// Upstream: `pair_rows_layout.zig:60  FAILED`.
pub const FAILED: usize = 16;
/// Upstream: `pair_rows_layout.zig:61  OBSERVED`.
pub const OBSERVED: usize = 20;

/// Upstream: `pair_rows_layout.zig:63  seam_failed`.
pub const SEAM_FAILED: u64 = u64::MAX;

/// Upstream: `pair_rows_layout.zig:65  Seam`.
#[derive(Clone)]
pub struct Seam {
    pub x: u32,
    pub r#ref: Ref,
}

/// Elements in one 32-bit window word: the relay and the link move whole
/// words, and a frame element is a bf16.
///
/// Upstream: `pair_rows_layout.zig:68  elems_per_word`.
pub const ELEMS_PER_WORD: usize = 2;

/// `stage`'s outgoing copy: this rank's `cols` of `rows` rows, bf16 -- the
/// frame seam's payload.
///
/// Upstream: `pair_rows_layout.zig:71  stageBytes`.
pub fn stage_bytes(rows: u32, cols: u32) -> usize {
    rows as usize * cols as usize * std::mem::size_of::<u16>()
}

/// `gather`'s `out`: both halves of `rows` rows packed into the frame, so
/// the frame row is `2 * cols` wide.
///
/// Upstream: `pair_rows_layout.zig:76  gatherBytes`.
pub fn gather_bytes(rows: u32, cols: u32) -> usize {
    rows as usize * 2 * cols as usize * std::mem::size_of::<u16>()
}

/// The head seam's exchange: an (fp32 value, u32 id) a row; pair_pick
/// compares logits, not words.
///
/// Upstream: `pair_rows_layout.zig:81  pickBytes`.
pub fn pick_bytes(rows: u32) -> usize {
    rows as usize * std::mem::size_of::<f32>() * 2
}

/// A frame tensor's bytes: the bf16 grid `stage` reads and `gather` writes
/// its halves into.
///
/// Upstream: `pair_rows_layout.zig:86  frameBytes`.
pub fn frame_bytes(rows: u32, width: u32) -> usize {
    rows as usize * width as usize * std::mem::size_of::<u16>()
}

/// One fp32 value as the frame stores it (bf16, nearest even), the host
/// side of the kernels' frame elements.
///
/// Upstream: `pair_rows_layout.zig:91  toFrame`.
pub fn to_frame(v: f32) -> u16 {
    crate::bf16_round::bits(v)
}

/// The seed pattern as a frame element: 1 + m/128, exact in both bf16 and
/// fp32, so expected bytes hold either way.
///
/// Upstream: `pair_rows_layout.zig:99  seedValue`.
pub fn seed_value(r: u32, i: u32, salt: u16) -> f32 {
    let k = r.wrapping_mul(5120).wrapping_add(i.wrapping_mul(37));
    let m: u32 = (salt & 0x1F) as u32 + ((k.wrapping_mul(53)) & 0x1F);
    1.0 + m as f32 / 128.0
}

/// One frame element at `at` of a bf16 payload: `stage`'s and `gather`'s
/// slot is the frame's bits, two bytes each.
///
/// Upstream: `pair_rows_layout.zig:106  writeHalf`.
pub fn write_half(out: &mut [u8], at: usize, v: f32) {
    let at = at * std::mem::size_of::<u16>();
    out[at..at + std::mem::size_of::<u16>()].copy_from_slice(&to_frame(v).to_le_bytes());
}

/// The kernels' argument block: four u32, so its layout and pair_rows.metal's
/// struct stay one struct.
///
/// Upstream: `pair_rows_layout.zig:111  PairRows`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairRows {
    pub width: u32,
    pub stride: u32,
    pub rank: u32,
    pub x: u32,
}

/// Between encoders only (core/segments.zig:59-66): fence, close, posted,
/// wait, reopen, wait -- a real hand-off.
///
/// Upstream: `pair_rows_layout.zig:114  seam` — takes a mutable encoder
/// pointer it reassigns; the port takes the swapping owning pass.
pub fn seam(pass: &mut Pass, fence: &Fence, posted: &SharedEvent, landed: &SharedEvent, x: u32) {
    let value = u64::from(x);
    {
        let enc = pass.encoder().expect("the seam's encoder is open");
        fence.update(&enc);
    }
    pass.end();
    let cb = pass.command().clone();
    cb.signal(posted, value);
    cb.wait_for(landed, value);
    *pass = Pass::open(cb);
    let enc = pass.encoder().expect("the seam's encoder reopens");
    fence.wait(&enc);
}

/// A shared host window: page-aligned memory a Metal no-copy buffer may
/// alias, and the bytes peers' MCDMA writes or signals land in.
///
/// Upstream keeps the window as a bare `[]u8` owned by either the
/// loopback's page allocator or the MCDMA endpoint; the port wraps the
/// same pointer and length behind checked host views and atomic words.
/// The methods that touch bytes are safe wrappers over the shared-buffer
/// protocol (host writes happen only in the seam's phases; atomic words
/// are the cross-thread/cross-GPU handshake).
pub struct Window {
    ptr: *mut u8,
    len: usize,
    owned: bool,
}

// SAFETY: the window is shared between the host and the GPU/peer by
// design; all cross-thread/cross-GPU words go through atomics and the
// seam events order the payload copies (upstream's `win: []u8` contract).
unsafe impl Send for Window {}
unsafe impl Sync for Window {}

impl Window {
    /// A zeroed, page-aligned window of `len` bytes (`len` is a page
    /// multiple for the loopback and the MCDMA window).
    pub fn zeroed(len: usize) -> Result<Window, &'static str> {
        if len == 0 {
            return Err("empty window");
        }
        let layout =
            std::alloc::Layout::from_size_align(len, PAGE).map_err(|_| "bad window layout")?;
        // Safety: a non-zero layout with page alignment; the allocation is
        // paired with the dealloc in Drop.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err("out of memory");
        }
        Ok(Window {
            ptr,
            len,
            owned: true,
        })
    }

    /// A view over memory another owner keeps alive (the MCDMA endpoint's
    /// registered window); the window is not freed on drop.
    ///
    /// # Safety
    ///
    /// `ptr` must stay valid and readable/writable for `len` bytes for
    /// this window's whole lifetime, and be at least 8-byte aligned.
    pub unsafe fn borrowed(ptr: *mut u8, len: usize) -> Window {
        Window {
            ptr,
            len,
            owned: false,
        }
    }

    /// The window's base pointer (for a no-copy Metal buffer).
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// The window's length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the window has no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn bounds(&self, off: usize, bytes: usize) {
        assert!(
            off <= self.len && bytes <= self.len - off,
            "window access {off}+{bytes} past {}",
            self.len
        );
    }

    /// Copy `bytes` out of the window at `off` (host phase).
    pub fn read_bytes(&self, off: usize, out: &mut [u8]) {
        self.bounds(off, out.len());
        // Safety: bounds checked; the window's pages are live for self.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(off), out.as_mut_ptr(), out.len());
        }
    }

    /// Copy `bytes` into the window at `off` (host phase).
    pub fn write_bytes(&self, off: usize, bytes: &[u8]) {
        self.bounds(off, bytes.len());
        // Safety: bounds checked; the window's pages are live for self and
        // host writes happen only while no GPU work reads them.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(off), bytes.len());
        }
    }

    /// Copy `len` bytes from `src` to `dst` within the window, memmove-like
    /// (`@memcpy` on non-overlapping regions upstream; the loopback's send
    /// and recv slots do not overlap).
    pub fn copy_within(&self, dst: usize, src: usize, len: usize) {
        self.bounds(dst, len);
        self.bounds(src, len);
        // Safety: bounds checked; the slots are disjoint by the layout.
        unsafe {
            std::ptr::copy(self.ptr.add(src), self.ptr.add(dst), len);
        }
    }

    /// The aligned u32 word at `off` (shared with the GPU and the peer).
    pub fn word32(&self, off: usize) -> &std::sync::atomic::AtomicU32 {
        assert!(off % 4 == 0, "window u32 at unaligned offset {off}");
        self.bounds(off, 4);
        // Safety: bounds and alignment checked; atomics over the shared
        // mapping are the protocol's word accesses (upstream's @ptrCast +
        // @atomicLoad/@atomicStore).
        unsafe { &*(self.ptr.add(off) as *const std::sync::atomic::AtomicU32) }
    }

    /// The aligned u64 word at `off` (shared with the peer's signals and
    /// the host).
    pub fn word64(&self, off: usize) -> &std::sync::atomic::AtomicU64 {
        assert!(off % 8 == 0, "window u64 at unaligned offset {off}");
        self.bounds(off, 8);
        // Safety: as `word32`.
        unsafe { &*(self.ptr.add(off) as *const std::sync::atomic::AtomicU64) }
    }

    /// A host-phase u32 at `off`, little-endian (the peer writes native
    /// little-endian words through MCDMA).
    pub fn read_u32(&self, off: usize) -> u32 {
        let mut b = [0u8; 4];
        self.read_bytes(off, &mut b);
        u32::from_le_bytes(b)
    }

    /// Replace `out` with `count` host-phase u32s from `off`.
    pub fn read_u32s_into(&self, off: usize, count: usize, out: &mut Vec<u32>) {
        out.clear();
        out.reserve(count);
        for i in 0..count {
            out.push(self.read_u32(off + 4 * i));
        }
    }

    /// Write `words` as host-phase little-endian u32s at `off`.
    pub fn write_u32s(&self, off: usize, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            self.write_bytes(off + 4 * i, &w.to_le_bytes());
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        if self.owned && !self.ptr.is_null() {
            if let Ok(layout) = std::alloc::Layout::from_size_align(self.len, PAGE) {
                // Safety: allocated by `zeroed` with this layout, freed once.
                unsafe {
                    std::alloc::dealloc(self.ptr, layout);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16_round;

    /// `bf16Bits` as it was spelled before it was core's `bits()`: the
    /// oracle for every non-NaN input.
    fn spelled(v: f32) -> u16 {
        let u = v.to_bits();
        ((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16
    }

    fn kept(u: u32) {
        let v = f32::from_bits(u);
        let h = to_frame(v);
        if !v.is_nan() {
            assert_eq!(spelled(v), h, "u={u:#010x}");
            return;
        }
        assert!(bf16_round::value(h).is_nan(), "u={u:#010x} h={h:#06x}");
        assert_eq!(u >> 31, u32::from(h >> 15), "u={u:#010x} h={h:#06x}");
    }

    /// Today's bits on every zero, subnormal, infinity and tie; a NaN stays
    /// NaN (upstream pair_rows_layout.zig's test).
    #[test]
    fn frame_elements_todays_bits_on_every_zero_subnormal_infinity_and_tie_a_nan_stays_nan() {
        // sign, exponent 0 or 255, every mantissa
        for i in 0..(1u32 << 25) {
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..(1u32 << 16) {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        // a splitmix64 stand-in for std.Random.DefaultPrng
        let mut state: u64 = 1863;
        for _ in 0..(1usize << 22) {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            kept((z ^ (z >> 31)) as u32);
        }
        // the old copy's +Inf and -0
        assert_eq!(0x7f80, spelled(f32::from_bits(0x7f800001)));
        assert_eq!(0x8000, spelled(f32::from_bits(0x7fff8001)));
        for u in [
            0x7f800001u32,
            0x7fff8001,
            0xffff8001,
            0x7fc00000,
            0xffffffff,
            0x7fbfffff,
            0xffa00000,
        ] {
            kept(u);
        }
    }
}
