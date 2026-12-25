//! Uploading core exl3_load groups to the device as the exl3 kernels'
//! weights (the engine's load path).
//!
//! Port of `zig/src/cuda/exl3_upload.zig` (336 lines) and its wait tests
//! `exl3_upload_wait_test.zig` (77 lines). The live driver's `DeviceBuffer`
//! and `completion.drain` calls are behind the [`Device`] trait: allocation,
//! upload at an offset, free and drain are an owned handle boundary, and the
//! whole slab/rollback/scale-expansion policy runs against a fake in host
//! tests.

use crate::exl3::{self, Codebook, Weight};

/// A device failure or refusal from the uploader.
///
/// Upstream: `error{UploadLimit, BadScales, BadExperts}` plus the driver's
/// `anyerror` (`NotReady`, `OutOfMemory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadError {
    /// The caller's finite tensor budget is full.
    UploadLimit,
    /// Scale bytes are not a whole number of packed 16-bit words, or the
    /// packed and expanded lengths disagree.
    BadScales,
    /// The expert projection slices are not one non-empty set per path.
    BadExperts,
    /// A copy was accepted but its wait did not complete.
    NotReady,
    /// The buffer list could not grow.
    OutOfMemory,
}

impl std::fmt::Display for UploadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            UploadError::UploadLimit => "UploadLimit",
            UploadError::BadScales => "BadScales",
            UploadError::BadExperts => "BadExperts",
            UploadError::NotReady => "NotReady",
            UploadError::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for UploadError {}

/// The device boundary an uploader owns buffers through.
///
/// Upstream: `driver.Driver` + `memory.DeviceBuffer` + `completion.drain`.
pub trait Device {
    /// The owned device allocation handle.
    type Handle: Copy;

    /// Allocates `len` bytes on the device.
    fn alloc(&mut self, len: usize) -> Result<Self::Handle, UploadError>;
    /// Copies `bytes` to `handle` at byte offset `at`; on failure the copy
    /// may still be in flight until [`Device::drain`].
    fn upload(&mut self, handle: Self::Handle, at: usize, bytes: &[u8]) -> Result<(), UploadError>;
    /// Frees an allocation (which must not have a pending copy after drain).
    fn free(&mut self, handle: Self::Handle);
    /// The device address of the allocation's base.
    fn base_ptr(&self, handle: Self::Handle) -> u64;
    /// Drains the default stream and context after a failed upload's copy.
    ///
    /// Upstream: `completion.zig:  completion.drain(d, .{ .d = d, .handle = null }, ...)`.
    fn drain(&mut self);
}

struct Buffer<H> {
    handle: H,
    ptr: u64,
    len: usize,
}

/// The tensors one upload holds: appended to `buffers` and freed together.
///
/// Upstream: `exl3_upload.zig:10  pub const Uploader`.
pub struct Uploader<D: Device> {
    device: D,
    buffers: Vec<Buffer<D::Handle>>,
    /// Caller supplies a finite tensor budget; zero refuses uploads.
    pub max_buffers: usize,
    /// The tensors' total device bytes (whole slabs once `slab` is set).
    pub bytes: usize,
    /// Nonzero: uploads up to half this size share 256-byte aligned slabs
    /// (a lone cuMemAlloc costs ~1.84x on GB10).
    pub slab: usize,
    /// Index in `buffers` of the open slab.
    pub slab_at: Option<usize>,
    pub slab_used: usize,
    /// Test seam for a failed local list reservation (upstream's failing
    /// allocator): when set to false, growing the buffer list reports
    /// `OutOfMemory` before any device allocation. Absent in release builds.
    #[cfg(test)]
    reserve_ok: Option<bool>,
}

impl<D: Device> Uploader<D> {
    /// A fresh uploader over `device` with no tensors and no slab.
    pub fn new(device: D) -> Self {
        Uploader {
            device,
            buffers: Vec::new(),
            max_buffers: 0,
            bytes: 0,
            slab: 0,
            slab_at: None,
            slab_used: 0,
            #[cfg(test)]
            reserve_ok: None,
        }
    }

    /// The number of device buffers currently held (upstream `bufs.items.len`).
    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    /// Frees every tensor.
    ///
    /// Upstream: `Uploader.deinit` (exl3_upload.zig:19).
    pub fn deinit(&mut self) {
        for b in self.buffers.drain(..) {
            self.device.free(b.handle);
        }
    }

    fn can_grow(&mut self) -> bool {
        let reserved = self.buffers.try_reserve(1).is_ok();
        reserved && {
            #[cfg(test)]
            {
                self.reserve_ok.unwrap_or(true)
            }
            #[cfg(not(test))]
            {
                true
            }
        }
    }

    /// Uploads `bytes`, carving small uploads from an open slab when set.
    ///
    /// Upstream: `Uploader.dev` (exl3_upload.zig:26).
    pub fn dev(&mut self, bytes: &[u8]) -> Result<u64, UploadError> {
        if self.slab != 0 && bytes.len() <= self.slab / 2 {
            return self.carve(bytes);
        }
        if self.buffers.len() >= self.max_buffers {
            return Err(UploadError::UploadLimit);
        }
        let total = self
            .bytes
            .checked_add(bytes.len())
            .ok_or(UploadError::UploadLimit)?;
        if !self.can_grow() {
            return Err(UploadError::OutOfMemory);
        }
        let handle = self.device.alloc(bytes.len())?;
        if let Err(e) = self.device.upload(handle, 0, bytes) {
            self.device.drain();
            self.device.free(handle);
            return Err(e);
        }
        let ptr = self.device.base_ptr(handle);
        self.buffers.push(Buffer {
            handle,
            ptr,
            len: bytes.len(),
        });
        self.bytes = total;
        Ok(ptr)
    }

    fn carve(&mut self, bytes: &[u8]) -> Result<u64, UploadError> {
        let at = self.slab_used.next_multiple_of(256);
        if let Some(i) = self.slab_at {
            if at + bytes.len() <= self.slab {
                let b = &self.buffers[i];
                let (handle, ptr) = (b.handle, b.ptr);
                if let Err(e) = self.device.upload(handle, at, bytes) {
                    self.device.drain(); // drain before rollback can free the slab
                    return Err(e);
                }
                self.slab_used = at + bytes.len();
                return Ok(ptr + at as u64);
            }
        }
        if self.buffers.len() >= self.max_buffers {
            return Err(UploadError::UploadLimit);
        }
        let total = self
            .bytes
            .checked_add(self.slab)
            .ok_or(UploadError::UploadLimit)?;
        if !self.can_grow() {
            return Err(UploadError::OutOfMemory);
        }
        let handle = self.device.alloc(self.slab)?;
        if let Err(e) = self.device.upload(handle, 0, bytes) {
            // a new slab is kept only once its first upload succeeds
            let err = e;
            self.device.drain();
            self.device.free(handle);
            return Err(err);
        }
        let ptr = self.device.base_ptr(handle);
        self.buffers.push(Buffer {
            handle,
            ptr,
            len: self.slab,
        });
        self.bytes = total;
        self.slab_at = Some(self.buffers.len() - 1);
        self.slab_used = bytes.len();
        Ok(ptr)
    }

    /// Frees every tensor past `mark` and forgets a slab opened past it.
    ///
    /// Upstream: `Uploader.rollback` (exl3_upload.zig:75).
    pub fn rollback(&mut self, mark: usize) {
        if let Some(i) = self.slab_at {
            if i >= mark {
                self.slab_at = None;
            }
        }
        while self.buffers.len() > mark {
            let b = self.buffers.pop().expect("len > mark");
            self.bytes -= b.len;
            self.device.free(b.handle);
        }
    }

    /// One dense group: `parts` (exl3_load.Parts) and `g` (exl3_load.Group)
    /// as the Weight; the scales must be fp16.
    ///
    /// Upstream: `Uploader.dense` (exl3_upload.zig:59).
    pub fn dense(&mut self, parts: &Parts<'_>, g: &Group) -> Result<Weight, UploadError> {
        let mark = self.buffers.len();
        let result = (|| {
            let st = exl3::strides(g.k, g.n, g.halves as usize, false);
            let trellis = self.dev(parts.trellis)?;
            let suh = self.scale(parts.suh, parts.suh_packed)?;
            let svh = self.scale(parts.svh, parts.suh_packed)?;
            let bias = match parts.bias {
                Some(b) => self.dev(b)?,
                None => 0,
            };
            Ok(Weight {
                trellis,
                suh,
                svh,
                bias,
                k: g.k as u32,
                n: g.n as u32,
                halves: g.halves as u32,
                codebook: g.codebook,
                stride_k: st.k as u64,
                stride_nb: st.nb as u64,
                sk: 0,
                wk: 0,
            })
        })();
        if result.is_err() {
            self.rollback(mark);
        }
        result
    }

    fn scale(&mut self, bytes: &[u8], sign_words: bool) -> Result<u64, UploadError> {
        if !sign_words {
            return self.dev(bytes);
        }
        if bytes.len() % 2 != 0 {
            return Err(UploadError::BadScales);
        }
        let expanded_len = bytes
            .len()
            .checked_mul(8)
            .and_then(|words| words.checked_mul(2))
            .ok_or(UploadError::BadScales)?;
        let mut expanded = vec![0u8; expanded_len];
        expand_signs(bytes, &mut expanded)?;
        self.dev(&expanded) // the temporary owner is this Vec
    }
}

/// The exl3_load Parts' bytes: trellis, the two fp16 scale tables, an
/// optional bias and whether the scales are packed sign words.
///
/// Upstream: `exl3_load.Parts` as consumed by `Uploader.dense`.
pub struct Parts<'a> {
    pub trellis: &'a [u8],
    pub suh: &'a [u8],
    pub svh: &'a [u8],
    pub bias: Option<&'a [u8]>,
    pub suh_packed: bool,
}

/// The exl3_load Group's dense shape and codebook.
///
/// Upstream: `exl3_load.Group` as consumed by `Uploader.dense`.
pub struct Group {
    pub k: usize,
    pub n: usize,
    pub halves: u16,
    pub codebook: Codebook,
}

/// One expert projection's tensors (fp16 scales) and half-bit width: the
/// exl3_load Parts' bytes, the group's halves.
///
/// Upstream: `exl3_upload.zig:105  pub const Proj`.
#[derive(Clone, Copy)]
pub struct Proj<'a> {
    pub trellis: &'a [u8],
    pub suh: &'a [u8],
    pub svh: &'a [u8],
    pub k2: u32,
    pub signs: bool,
}

/// One layer's routed experts: trellises in place (pointers stacked),
/// scales stacked [E, n] fp16, widths int32 [E].
///
/// Upstream: `exl3_experts.Layer` as filled by `Uploader.layer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub gate: u64,
    pub up: u64,
    pub down: u64,
    pub gate_k2: u64,
    pub up_k2: u64,
    pub down_k2: u64,
    pub suh_g: u64,
    pub suh_u: u64,
    pub svh_g: u64,
    pub svh_u: u64,
    pub suh_d: u64,
    pub svh_d: u64,
    pub experts: usize,
    pub dims: usize,
    pub width: usize,
    pub codebook: Codebook,
    pub gu_stride: usize,
    pub limit: f32,
    pub act_mode: i32,
}

fn bytes_of_u64(values: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_of_i32(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pointers<D: Device>(u: &mut Uploader<D>, projs: &[Proj<'_>]) -> Result<Vec<u64>, UploadError> {
    let mut out = Vec::with_capacity(projs.len());
    // Identical source slices (a fixture's placeholder experts) share one
    // device copy.
    'outer: for (i, p) in projs.iter().enumerate() {
        for (j, q) in projs[..i].iter().enumerate() {
            if std::ptr::eq(q.trellis.as_ptr(), p.trellis.as_ptr())
                && q.trellis.len() == p.trellis.len()
            {
                out.push(out[j]);
                continue 'outer;
            }
        }
        out.push(u.dev(p.trellis)?);
    }
    Ok(out)
}

fn k2s<D: Device>(u: &mut Uploader<D>, projs: &[Proj<'_>]) -> Result<u64, UploadError> {
    let host: Vec<i32> = projs.iter().map(|p| p.k2 as i32).collect();
    u.dev(&bytes_of_i32(&host))
}

/// Every expert's fp16 scale of `name` ("suh" or "svh"), `n` values each,
/// stacked [E, n].
fn stacked<D: Device>(
    u: &mut Uploader<D>,
    projs: &[Proj<'_>],
    n: usize,
    suh: bool,
) -> Result<u64, UploadError> {
    let mut host = vec![0u8; projs.len() * n * 2];
    for (i, p) in projs.iter().enumerate() {
        let s = if suh { p.suh } else { p.svh };
        let dest = &mut host[i * n * 2..(i + 1) * n * 2];
        if p.signs {
            expand_signs(s, dest)?;
        } else {
            if s.len() != dest.len() {
                return Err(UploadError::BadScales);
            }
            dest.copy_from_slice(s);
        }
    }
    u.dev(&host)
}

/// One layer's routed experts over the uploader.
///
/// Upstream: `exl3_upload.zig:109  pub fn layer`.
#[allow(clippy::too_many_arguments)]
pub fn layer<D: Device>(
    u: &mut Uploader<D>,
    dims: usize,
    width: usize,
    cb: Codebook,
    limit: f32,
    act_mode: i32,
    gate: &[Proj<'_>],
    up: &[Proj<'_>],
    down: &[Proj<'_>],
) -> Result<Layer, UploadError> {
    let mark = u.buffers.len();
    let result = (|| {
        let e = gate.len();
        if up.len() != e || down.len() != e || e == 0 {
            return Err(UploadError::BadExperts);
        }
        let gt = pointers(u, gate)?;
        let ut = pointers(u, up)?;
        let dt = pointers(u, down)?;
        let gt_bytes = bytes_of_u64(&gt);
        let ut_bytes = bytes_of_u64(&ut);
        let dt_bytes = bytes_of_u64(&dt);
        Ok(Layer {
            gate: u.dev(&gt_bytes)?,
            up: u.dev(&ut_bytes)?,
            down: u.dev(&dt_bytes)?,
            gate_k2: k2s(u, gate)?,
            up_k2: k2s(u, up)?,
            down_k2: k2s(u, down)?,
            suh_g: stacked(u, gate, dims, true)?,
            suh_u: stacked(u, up, dims, true)?,
            svh_g: stacked(u, gate, width, false)?,
            svh_u: stacked(u, up, width, false)?,
            suh_d: stacked(u, down, width, true)?,
            svh_d: stacked(u, down, dims, false)?,
            experts: e,
            dims,
            width,
            codebook: cb,
            gu_stride: 0,
            limit,
            act_mode,
        })
    })();
    if result.is_err() {
        u.rollback(mark);
    }
    result
}

/// Packed sign bits to fp16 +/-1.0 words: bit i of each 16-bit word is
/// sign word i (0xbc00 for set, 0x3c00 for clear).
///
/// Upstream: `expandSigns` (exl3_upload.zig:244).
pub fn expand_signs(words: &[u8], dest: &mut [u8]) -> Result<(), UploadError> {
    if words.len() % 2 != 0 || words.len() != dest.len() / 16 || dest.len() % 32 != 0 {
        return Err(UploadError::BadScales);
    }
    for i in 0..dest.len() / 2 {
        let word_at = (i / 16) * 2;
        let word = u16::from_le_bytes([words[word_at], words[word_at + 1]]);
        let value: u16 = if word & (1u16 << (i % 16)) != 0 {
            0xbc00
        } else {
            0x3c00
        };
        dest[i * 2..][..2].copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;
    use std::cell::RefCell;

    type R<T> = Result<T, UploadError>;

    /// Upstream `exl3_mock.zig`'s driver: allocation/copy/free/wait accounting.
    struct MockState {
        allocations: usize,
        frees: usize,
        bad_frees: usize,
        pending: bool,
        fail_copy: usize, // the copy (1 for the first) whose waits fail, 0 for none
        fail_waits: usize,
        copy_count: usize,
        copies: Vec<Vec<u8>>,
        copied: Vec<u8>,
        copy_len: usize,
        next: u64,
        drains: usize,
    }

    impl MockState {
        fn new() -> Self {
            MockState {
                allocations: 0,
                frees: 0,
                bad_frees: 0,
                pending: false,
                fail_copy: 0,
                fail_waits: 0,
                copy_count: 0,
                copies: Vec::new(),
                copied: Vec::new(),
                copy_len: 0,
                next: 256,
                drains: 0,
            }
        }

        fn init_driver() -> DriverMock {
            DriverMock(Rc::new(RefCell::new(MockState::new())))
        }
    }

    /// The mock device keeps its state behind an `Rc` so the test can
    /// inspect counters while the uploader owns the handle.
    #[derive(Clone)]
    struct DriverMock(Rc<RefCell<MockState>>);

    impl Device for DriverMock {
        type Handle = u64;

        fn alloc(&mut self, _len: usize) -> R<u64> {
            let mut s = self.0.borrow_mut();
            let p = s.next;
            s.next += 256;
            s.allocations += 1;
            Ok(p)
        }

        fn upload(&mut self, _handle: u64, _at: usize, bytes: &[u8]) -> R<()> {
            let mut s = self.0.borrow_mut();
            s.copy_len = bytes.len();
            s.copied = bytes[..bytes.len().min(512)].to_vec();
            let copied = s.copied.clone();
            s.copies.push(copied);
            s.copy_count += 1;
            s.pending = true;
            if s.pending && s.copy_count == s.fail_copy && s.fail_waits > 0 {
                s.fail_waits -= 1;
                return Err(UploadError::NotReady);
            }
            s.pending = false;
            Ok(())
        }

        fn free(&mut self, _handle: u64) {
            let mut s = self.0.borrow_mut();
            if s.pending {
                s.bad_frees += 1;
            }
            s.frees += 1;
        }

        fn base_ptr(&self, handle: u64) -> u64 {
            handle
        }

        fn drain(&mut self) {
            let mut s = self.0.borrow_mut();
            s.drains += 1;
            s.pending = false;
        }
    }

    fn uploader(device: &DriverMock) -> Uploader<DriverMock> {
        Uploader::new(device.clone())
    }

    fn dense_group(k: usize, n: usize, halves: u16, codebook: Codebook) -> Group {
        Group {
            k,
            n,
            halves,
            codebook,
        }
    }

    /// Upstream: `exl3_upload.zig:182` "the upload budget bounds repeated
    /// appends".
    #[test]
    fn the_upload_budget_bounds_repeated_appends() {
        let mock = MockState::init_driver();
        let mut u = uploader(&mock);
        u.max_buffers = 2;
        let _ = u.dev(&[1]).unwrap();
        let _ = u.dev(&[2]).unwrap();
        assert_eq!(u.dev(&[3]).unwrap_err(), UploadError::UploadLimit);
        assert_eq!(mock.0.borrow().allocations, 2);
        u.deinit();
    }

    /// Upstream: `exl3_upload.zig:194` "a failed list allocation leaves no
    /// device buffer behind". The failing allocator is modelled by the list
    /// reservation test seam.
    #[test]
    fn a_failed_list_allocation_leaves_no_device_buffer_behind() {
        let mock = MockState::init_driver();
        let mut u = uploader(&mock);
        u.max_buffers = 1;
        u.reserve_ok = Some(false);
        assert_eq!(u.dev(&[1]).unwrap_err(), UploadError::OutOfMemory);
        assert_eq!(u.buffer_count(), 0);
        assert_eq!(u.bytes, 0);
        assert_eq!(mock.0.borrow().allocations, 0);
        u.deinit();
    }

    /// Upstream: `exl3_upload.zig:212` "packed scales expand in little endian
    /// bit order and release their temporary owner".
    #[test]
    fn packed_scales_expand_in_little_endian_bit_order_and_release_the_temporary_owner() {
        let mock = MockState::init_driver();
        let mut u = uploader(&mock);
        u.max_buffers = 1;
        let _ = u.scale(&[1, 128], true).unwrap();
        let s = mock.0.borrow();
        assert_eq!(s.copy_len, 32);
        for i in 0..16usize {
            let value = u16::from_le_bytes([s.copied[i * 2], s.copied[i * 2 + 1]]);
            assert_eq!(
                value,
                if i == 0 || i == 15 { 0xbc00 } else { 0x3c00 }
            );
        }
        drop(s);
        u.deinit();
    }

    /// Upstream: `exl3_upload.zig:225` "a partially uploaded dense group rolls
    /// back to its entry mark".
    #[test]
    fn a_partially_uploaded_dense_group_rolls_back_to_its_entry_mark() {
        let mock = MockState::init_driver();
        let mut u = uploader(&mock);
        u.max_buffers = 2;
        let parts = Parts {
            trellis: &[0, 0],
            suh: &[0, 0],
            svh: &[0, 0],
            bias: None,
            suh_packed: true,
        };
        let g = dense_group(128, 128, 8, Codebook::Mul1);
        assert_eq!(u.dense(&parts, &g).unwrap_err(), UploadError::UploadLimit);
        assert_eq!(u.buffer_count(), 0);
        assert_eq!(u.bytes, 0);
        let s = mock.0.borrow();
        assert_eq!(s.allocations, s.frees);
        drop(s);
        u.deinit();
    }

    /// Upstream: `exl3_upload.zig:250` "expert upload retains independent
    /// projection widths and expands packed scales".
    #[test]
    fn expert_upload_retains_independent_projection_widths_and_expands_packed_scales() {
        let mock = MockState::init_driver();
        let mut u = uploader(&mock);
        u.max_buffers = 18;
        let signs: [u8; 16] = [255; 16];
        let trellis: [[u8; 2]; 6] = [[0, 0]; 6]; // distinct slices: identical ones share one upload
        let mut gate: [Proj<'_>; 2] = std::array::from_fn(|_| Proj {
            trellis: &trellis[0],
            suh: &signs,
            svh: &signs,
            k2: 8,
            signs: true,
        });
        gate[1].trellis = &trellis[1];
        gate[1].k2 = 10;
        let mut up = gate;
        up[0] = Proj {
            trellis: &trellis[2],
            suh: &signs,
            svh: &signs,
            k2: 12,
            signs: true,
        };
        up[1] = Proj {
            trellis: &trellis[3],
            suh: &signs,
            svh: &signs,
            k2: 16,
            signs: true,
        };
        let mut down = gate;
        down[0] = Proj {
            trellis: &trellis[4],
            suh: &signs,
            svh: &signs,
            k2: 9,
            signs: true,
        };
        down[1] = Proj {
            trellis: &trellis[5],
            suh: &signs,
            svh: &signs,
            k2: 13,
            signs: true,
        };
        let l = layer(&mut u, 128, 128, Codebook::Mul1, 0.0, 0, &gate, &up, &down).unwrap();
        assert!(l.gate_k2 != l.up_k2 && l.up_k2 != l.down_k2);
        let s = mock.0.borrow();
        // The copy indices are 9 (gate_k2), 10 (up_k2), 11 (down_k2).
        for (j, expected) in [[8u32, 10], [12, 16], [9, 13]].into_iter().enumerate().map(|(i, e)| (9 + i, e)) {
            for (i, v) in expected.into_iter().enumerate() {
                let c = &s.copies[j];
                let got = u32::from_le_bytes([c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]]);
                assert_eq!(got, v);
            }
        }
        assert_eq!(u.buffer_count(), 18);
        assert_eq!(u16::from_le_bytes([s.copied[0], s.copied[1]]), 0xbc00);
        drop(s);
        u.deinit();
    }

    /// Upstream: `exl3_upload.zig:275` "experts naming the same trellis bytes
    /// share one device copy".
    #[test]
    fn experts_naming_the_same_trellis_bytes_share_one_device_copy() {
        let mock = MockState::init_driver();
        let mut u = uploader(&mock);
        u.max_buffers = 32;
        let scales: [u8; 256] = [0; 256];
        let shared: [u8; 2] = [1, 2];
        let other: [u8; 2] = [3, 4];
        let projs = [
            Proj {
                trellis: &shared,
                suh: &scales,
                svh: &scales,
                k2: 8,
                signs: false,
            },
            Proj {
                trellis: &other,
                suh: &scales,
                svh: &scales,
                k2: 8,
                signs: false,
            },
            Proj {
                trellis: &shared,
                suh: &scales,
                svh: &scales,
                k2: 8,
                signs: false,
            },
        ];
        let table = pointers(&mut u, &projs).unwrap();
        assert_eq!(mock.0.borrow().allocations, 2);
        assert_eq!(table[0], table[2]);
        assert_ne!(table[0], table[1]);
        u.deinit();
    }

    /// Upstream: `exl3_upload.zig:295` "small uploads are carved from one
    /// aligned slab; large ones and overflow get their own".
    #[test]
    fn small_uploads_are_carved_from_one_aligned_slab_large_and_overflow_get_their_own() {
        let mock = MockState::init_driver();
        let mut u = uploader(&mock);
        u.max_buffers = 8;
        u.slab = 1024;
        let small: [u8; 100] = [7; 100];
        let a = u.dev(&small).unwrap();
        let b = u.dev(&small).unwrap();
        assert_eq!(mock.0.borrow().allocations, 1);
        assert_eq!(b, a + 256);
        assert_eq!(u.bytes, 1024);
        assert_eq!(mock.0.borrow().copied[0], 7);
        let big: [u8; 600] = [1; 600]; // more than half a slab: its own allocation
        let _ = u.dev(&big).unwrap();
        assert_eq!(mock.0.borrow().allocations, 2);
        let _ = u.dev(&small).unwrap();
        let _ = u.dev(&small).unwrap(); // offsets 0, 256, 512, 768 fill the slab
        assert_eq!(mock.0.borrow().allocations, 2);
        let _ = u.dev(&small).unwrap(); // the fifth no longer fits: a second slab opens
        assert_eq!(mock.0.borrow().allocations, 3);
        assert_eq!(u.bytes, 1024 + 600 + 1024);
        u.deinit();
    }

    /// Upstream: `exl3_upload.zig:318` "rolling back past an open slab forgets
    /// it".
    #[test]
    fn rolling_back_past_an_open_slab_forgets_it() {
        let mock = MockState::init_driver();
        let mut u = uploader(&mock);
        u.max_buffers = 4;
        u.slab = 1024;
        let small: [u8; 100] = [0; 100];
        let _ = u.dev(&small).unwrap();
        u.rollback(0);
        assert_eq!(u.buffer_count(), 0);
        assert_eq!(u.bytes, 0);
        {
            let s = mock.0.borrow();
            assert_eq!(s.allocations, s.frees);
        }
        let _ = u.dev(&small).unwrap(); // must not carve from the freed slab
        assert_eq!(mock.0.borrow().allocations, 2);
        assert_eq!(u.buffer_count(), 1);
        u.deinit();
    }

    // -- exl3_upload_wait_test.zig ---------------------------------------------------------

    /// Nothing freed while a copy was pending, every buffer freed after, the
    /// wait's error returned.
    fn settled(u: &Uploader<DriverMock>, mock: &DriverMock) {
        let s = mock.0.borrow();
        assert_eq!(s.bad_frees, 0);
        assert!(!s.pending);
        assert_eq!(s.allocations, s.frees);
        drop(s);
        assert_eq!(u.buffer_count(), 0);
        assert_eq!(u.bytes, 0);
    }

    fn dense_wait(fail_copy: usize, waits: usize, slab: usize) {
        let mock = MockState::init_driver();
        {
            let mut s = mock.0.borrow_mut();
            s.fail_copy = fail_copy;
            s.fail_waits = waits;
        }
        let mut u = uploader(&mock);
        u.max_buffers = 8;
        u.slab = slab;
        let parts = Parts {
            trellis: &[1, 2],
            suh: &[3, 4],
            svh: &[5, 6],
            bias: None,
            suh_packed: false,
        };
        let g = dense_group(128, 128, 8, Codebook::Mcg);
        assert_eq!(u.dense(&parts, &g).unwrap_err(), UploadError::NotReady);
        settled(&u, &mock);
        u.deinit();
    }

    /// Upstream: `exl3_upload_wait_test.zig:32` "a dense group whose first
    /// copy's wait fails keeps that buffer until its stream completes the
    /// copy".
    #[test]
    fn wait_dense_group_first_copy_wait_fails_until_stream_completes() {
        dense_wait(1, 1, 0);
    }

    /// Upstream: `exl3_upload_wait_test.zig:36` "a dense group whose second
    /// copy's wait fails twice keeps that buffer until the context completes
    /// the copy".
    #[test]
    fn wait_dense_group_second_copy_wait_fails_twice_until_context_completes() {
        dense_wait(2, 2, 0);
    }

    /// Upstream: `exl3_upload_wait_test.zig:40` "a new slab whose first copy's
    /// wait fails is drained, freed and never registered".
    #[test]
    fn wait_a_new_slab_whose_first_copy_wait_fails_is_drained_freed_and_never_registered() {
        dense_wait(1, 1, 1024);
        // the mock's allocations were observed inside dense_wait; re-run to
        // check the single allocation count
        let mock = MockState::init_driver();
        {
            let mut s = mock.0.borrow_mut();
            s.fail_copy = 1;
            s.fail_waits = 1;
        }
        let mut u = uploader(&mock);
        u.max_buffers = 8;
        u.slab = 1024;
        let parts = Parts {
            trellis: &[1, 2],
            suh: &[3, 4],
            svh: &[5, 6],
            bias: None,
            suh_packed: false,
        };
        let g = dense_group(128, 128, 8, Codebook::Mcg);
        let _ = u.dense(&parts, &g).unwrap_err();
        assert_eq!(mock.0.borrow().allocations, 1);
        u.deinit();
    }

    /// Upstream: `exl3_upload_wait_test.zig:45` "a copy carved into an open
    /// slab whose wait fails drains before rollback frees the slab".
    #[test]
    fn wait_a_copy_carved_into_an_open_slab_whose_wait_fails_drains_before_rollback() {
        let mock = MockState::init_driver();
        {
            let mut s = mock.0.borrow_mut();
            s.fail_copy = 2;
            s.fail_waits = 2;
        }
        let mut u = uploader(&mock);
        u.max_buffers = 8;
        u.slab = 1024;
        let parts = Parts {
            trellis: &[1, 2],
            suh: &[3, 4],
            svh: &[5, 6],
            bias: None,
            suh_packed: false,
        };
        let g = dense_group(128, 128, 8, Codebook::Mcg);
        let _ = u.dense(&parts, &g).unwrap_err();
        assert_eq!(mock.0.borrow().allocations, 1);
        settled(&u, &mock);
        u.deinit();
    }

    /// Upstream: `exl3_upload_wait_test.zig:50` "a failed carve leaves the
    /// uploader without the slab it could not fill".
    #[test]
    fn wait_a_failed_carve_leaves_the_uploader_without_the_slab_it_could_not_fill() {
        let mock = MockState::init_driver();
        {
            let mut s = mock.0.borrow_mut();
            s.fail_copy = 1;
            s.fail_waits = 1;
        }
        let mut u = uploader(&mock);
        u.max_buffers = 8;
        u.slab = 1024;
        let small: [u8; 100] = [7; 100];
        assert_eq!(u.dev(&small).unwrap_err(), UploadError::NotReady);
        assert_eq!(u.slab_at, None);
        assert_eq!(u.bytes, 0);
        settled(&u, &mock);
        let _ = u.dev(&small).unwrap(); // the next upload opens a fresh slab
        assert_eq!(mock.0.borrow().allocations, 2);
        assert_eq!(u.bytes, 1024);
        u.deinit();
    }

    /// Upstream: `exl3_upload_wait_test.zig:66` "an expert layer whose fifth
    /// copy's wait fails frees the completed copies and keeps the fifth until
    /// it completes".
    #[test]
    fn wait_an_expert_layer_whose_fifth_copy_wait_fails_frees_completed_copies() {
        let mock = MockState::init_driver();
        {
            let mut s = mock.0.borrow_mut();
            s.fail_copy = 5;
            s.fail_waits = 1;
        }
        let mut u = uploader(&mock);
        u.max_buffers = 18;
        let signs: [u8; 16] = [255; 16];
        let p: [Proj<'_>; 2] = std::array::from_fn(|_| Proj {
            trellis: &[0, 0],
            suh: &signs,
            svh: &signs,
            k2: 8,
            signs: true,
        });
        assert_eq!(
            layer(&mut u, 128, 128, Codebook::Mul1, 0.0, 0, &p, &p, &p).unwrap_err(),
            UploadError::NotReady
        );
        assert_eq!(mock.0.borrow().copy_count, 5);
        settled(&u, &mock);
        u.deinit();
    }
}
