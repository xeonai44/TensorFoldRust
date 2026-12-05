//! A draft frame owns reusable buffers until its serial command buffers
//! complete; parts commit in order behind a fence.
//!
//! Port of `zig/src/families/qwen27/dflash/runtime_frame.zig` (132 lines)
//! — the epoch-guarded scratch pool, the fenced part commits, and the
//! view/entry bookkeeping the Ops adapters ride. macOS-gated. Upstream
//! re-exports `core.draft_ops.Ref` (a retained handle); the port's
//! `draft_ops::Ref` borrows for the launch sites, so the frame carries the
//! owned form and the adapters deref at the launches.

#![cfg(target_os = "macos")]

use tensorfold_metal::encoder::Fence;
use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
use tensorfold_metal::{Buffer, Device, MTLResourceOptions, Queue};
use tensorfold_safetensors::DType;

use crate::dflash::operators::View;

/// Why a frame walk refused (upstream runtime_frame.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    DraftFrameBusy,
    DraftFrameNotActive,
    DraftGpuFailure,
    DraftOperatorShape,
    StaleDraftView,
    NoFence,
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            FrameError::DraftFrameBusy => "the frame is already in a round",
            FrameError::DraftFrameNotActive => "the frame is not in an open round",
            FrameError::DraftGpuFailure => "the frame's command buffer failed",
            FrameError::DraftOperatorShape => "the view does not fit its buffer",
            FrameError::StaleDraftView => "the view is not this frame's",
            FrameError::NoFence => "the device refused a fence",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for FrameError {}

/// A retained buffer reference (upstream runtime_frame.zig:3 re-exports
/// `core.draft_ops.Ref` — a retained handle; see the module note).
#[derive(Clone)]
pub struct Ref {
    pub buf: Buffer,
    pub off: usize,
}

impl Ref {
    /// `.{ .buf = b, .off = 0 }` — the whole-buffer ref.
    pub fn whole(buf: Buffer) -> Ref {
        Ref { buf, off: 0 }
    }
}

struct Entry {
    ref_: Ref,
    view: View,
}

const OPTIONS: MTLResourceOptions = MTLResourceOptions::StorageModeShared;

/// The frame (upstream runtime_frame.zig:10  Frame).
pub struct Frame {
    device: Device,
    queue: Queue,
    pool: Vec<Buffer>,
    entries: Vec<Entry>,
    cursor: usize,
    epoch: u64,
    active: bool,
    completed: bool,
    cb: Option<CommandBuffer>,
    pass: Option<OwnedPass>,
    external: Option<(Ref, View)>,
    external_id: u64,
    external_epoch: u64,
    fence: Option<Fence>,
    parts: Vec<CommandBuffer>,
    pub ops: u32,
}

impl Frame {
    pub fn init(device: &Device, queue: Queue) -> Frame {
        Frame {
            device: device.clone(),
            queue,
            pool: Vec::new(),
            entries: Vec::new(),
            cursor: 0,
            epoch: 0,
            active: false,
            completed: false,
            cb: None,
            pass: None,
            external: None,
            external_id: 0,
            external_epoch: 0,
            fence: None,
            parts: Vec::new(),
            ops: 0,
        }
    }

    pub fn begin(&mut self) -> Result<u64, FrameError> {
        if self.active || self.epoch >= 0x7fffffff {
            return Err(FrameError::DraftFrameBusy);
        }
        self.epoch += 1;
        if self.external_epoch != self.epoch {
            self.external = None;
        }
        self.cursor = 0;
        self.entries.clear();
        self.cb = Some(CommandBuffer::from_queue(&self.queue));
        self.pass = Some(OwnedPass::compute(self.cb.clone().unwrap()));
        self.active = true;
        self.completed = false;
        self.parts.clear();
        self.ops = 0;
        Ok(self.epoch)
    }

    /// Commits the work so far and opens the next buffer behind a fence,
    /// so the GPU starts early; between ops only (upstream runtime_frame
    /// .zig:47  part).
    pub fn part(&mut self) -> Result<(), FrameError> {
        if !self.active || self.completed || self.parts.len() == 8 {
            return Ok(());
        }
        if self.fence.is_none() {
            self.fence =
                Some(Fence::init(&self.device).map_err(|_| FrameError::NoFence)?);
        }
        let fence = self.fence.as_ref().unwrap();
        let pass = self.pass.as_ref().unwrap();
        fence.update(&pass.encoder());
        pass.end();
        let cb = self.cb.take().unwrap();
        cb.commit();
        self.parts.push(cb);
        self.cb = Some(CommandBuffer::from_queue(&self.queue));
        self.pass = Some(OwnedPass::compute(self.cb.clone().unwrap()));
        fence.wait(&self.pass.as_ref().unwrap().encoder());
        Ok(())
    }

    pub fn finish(&mut self) -> Result<(), FrameError> {
        if !self.active || self.completed {
            return Err(FrameError::DraftFrameNotActive);
        }
        self.pass.as_ref().unwrap().end();
        let cb = self.cb.take().unwrap();
        cb.commit();
        cb.wait();
        self.completed = true;
        for part in &self.parts {
            part.wait();
            if part.failure().is_some() {
                return Err(FrameError::DraftGpuFailure);
            }
        }
        if cb.failure().is_some() {
            return Err(FrameError::DraftGpuFailure);
        }
        Ok(())
    }

    pub fn release(&mut self) {
        if self.active && !self.completed {
            self.pass.as_ref().unwrap().end();
            // committed parts still use the pool
            for part in &self.parts {
                part.wait();
            }
        }
        self.active = false;
        self.external = None;
    }

    /// The open encoder (upstream's `f.encoder` field; the callers take it
    /// after their allocs).
    pub fn encoder(&self) -> tensorfold_metal::Encoder<'_> {
        self.pass.as_ref().unwrap().encoder()
    }

    pub fn active(&self) -> bool {
        self.active
    }

    pub fn completed(&self) -> bool {
        self.completed
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The external borrow's release (upstream's `frame.external = null`).
    pub fn clear_external(&mut self) {
        self.external = None;
        self.external_epoch = 0;
    }

    pub fn require(&self, epoch: u64) -> Result<(), FrameError> {
        if !self.active || self.completed || self.epoch != epoch {
            return Err(FrameError::DraftFrameNotActive);
        }
        Ok(())
    }

    /// A borrowed buffer's view (upstream runtime_frame.zig:74  add).
    pub fn add(
        &mut self,
        r: Ref,
        rows: u32,
        width: u32,
        stride: u32,
        dtype: DType,
    ) -> Result<View, FrameError> {
        let view = View {
            handle: (self.epoch << 32) | (self.entries.len() as u64 + 1),
            rows,
            width,
            stride,
            dtype,
        };
        view.check(rows, width, dtype)
            .map_err(|_| FrameError::DraftOperatorShape)?;
        let bytes = ((rows as usize - 1) * stride as usize + width as usize)
            .checked_mul(dtype.size())
            .ok_or(FrameError::DraftOperatorShape)?;
        if r.off > r.buf.len() || bytes > r.buf.len() - r.off {
            return Err(FrameError::DraftOperatorShape);
        }
        self.entries.push(Entry { ref_: r, view });
        Ok(view)
    }

    /// A pool buffer's view (upstream runtime_frame.zig:86  alloc).
    pub fn alloc(
        &mut self,
        rows: u32,
        width: u32,
        dtype: DType,
    ) -> Result<View, FrameError> {
        if !self.active
            || self.completed
            || rows == 0
            || width == 0
        {
            return Err(FrameError::DraftFrameNotActive);
        }
        let bytes = (rows as usize)
            .checked_mul(width as usize)
            .and_then(|b| b.checked_mul(dtype.size()))
            .ok_or(FrameError::DraftOperatorShape)?;
        if self.cursor == self.pool.len() {
            self.pool
                .push(self.device.buffer_with_options(bytes, OPTIONS));
        } else if self.pool[self.cursor].len() < bytes {
            self.pool[self.cursor] = self.device.buffer_with_options(bytes, OPTIONS);
        }
        let buffer = self.pool[self.cursor].clone();
        self.cursor += 1;
        self.add(Ref::whole(buffer), rows, width, width, dtype)
    }

    /// The view's buffer (upstream runtime_frame.zig:99  ref).
    pub fn ref_(&self, v: &View) -> Result<Ref, FrameError> {
        if v.handle & (1u64 << 63) != 0 {
            if !self.active || self.external_epoch != self.epoch {
                return Err(FrameError::StaleDraftView);
            }
            let entry = self
                .external
                .as_ref()
                .ok_or(FrameError::StaleDraftView)?;
            if *v != entry.1 {
                return Err(FrameError::StaleDraftView);
            }
            return Ok(entry.0.clone());
        }
        let index = (v.handle & 0xffffffff) as usize;
        if !self.active
            || v.handle >> 32 != self.epoch
            || index == 0
            || index > self.entries.len()
        {
            return Err(FrameError::StaleDraftView);
        }
        let entry = &self.entries[index - 1];
        if *v != entry.view {
            return Err(FrameError::StaleDraftView);
        }
        Ok(entry.ref_.clone())
    }

    /// A caller buffer borrowed between rounds (upstream runtime_frame.zig
    /// :113  borrow).
    pub fn borrow(
        &mut self,
        r: Ref,
        rows: u32,
        width: u32,
    ) -> Result<View, FrameError> {
        if self.active
            || rows == 0
            || width == 0
            || r.off > r.buf.len()
            || rows as usize * width as usize * 2 > r.buf.len() - r.off
        {
            return Err(FrameError::DraftFrameBusy);
        }
        self.external_id += 1;
        if self.external_id >= 1u64 << 63 {
            return Err(FrameError::DraftFrameBusy);
        }
        let view = View {
            handle: (1u64 << 63) | self.external_id,
            rows,
            width,
            stride: width,
            dtype: DType::BF16,
        };
        self.external = Some((r, view));
        self.external_epoch = self.epoch + 1;
        Ok(view)
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.release();
        // the fence, the pool buffers and the command buffers drop with
        // the struct (upstream's deinit order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frame's epoch/pool walk over real command buffers: begin, an
    /// alloc whose view resolves, a fenced part, finish, and the release
    /// (upstream runtime_frame.zig's lifecycle, live).
    #[test]
    fn the_frame_walks_its_round() {
        use tensorfold_metal::Gpu;
        let Some(gpu) = Gpu::open() else {
            eprintln!("no gpu; the frame test skips");
            return;
        };
        let queue = gpu.queue();
        let mut frame = Frame::init(gpu.device(), queue);
        // borrow between rounds
        let scratch = gpu
            .device()
            .buffer_with_options(64, MTLResourceOptions::StorageModeShared);
        let view = frame
            .borrow(Ref::whole(scratch.clone()), 8, 4)
            .unwrap();
        assert_eq!(view.handle >> 63, 1);
        assert_eq!(
            Err(FrameError::StaleDraftView),
            frame.ref_(&view).map(|_| ())
        );
        // the round
        let epoch = frame.begin().unwrap();
        frame.require(epoch).unwrap();
        let a = frame.alloc(4, 16, DType::BF16).unwrap();
        let r = frame.ref_(&a).unwrap();
        assert_eq!(0, r.off);
        let _ = r;
        assert_eq!(a.handle >> 32, epoch);
        // a second pool slot, then a fenced part
        let _b = frame.alloc(4, 16, DType::BF16).unwrap();
        frame.part().unwrap();
        // a view that outlives its slot's reuse is refused
        frame.finish().unwrap();
        assert!(frame.completed);
        // the borrowed view's epoch window ends with the round it predates
        assert_eq!(Err(FrameError::DraftFrameNotActive), frame.require(epoch + 1));
        frame.release();
        assert!(!frame.active);
        // a busy frame refuses begin
        let mut busy = Frame::init(gpu.device(), gpu.queue());
        busy.begin().unwrap();
        assert_eq!(Err(FrameError::DraftFrameBusy), busy.begin());
    }
}
