//! The same seam with a host copy instead of the link: the numeric reference
//! the real transport is checked against.
//!
//! Port of `zig/src/core/pair_rows_loopback.zig` (249 lines) — the host-copy
//! relay, the seeded frame pattern, the stage/gather/argmax seam wrappers and
//! the failure-word read over the byte-identical `pair_rows.metal`.
//! macOS-gated.

#![cfg(target_os = "macos")]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::JoinHandle;

use tensorfold_metal::owned_pass::Pass;
use tensorfold_metal::sync::SharedEvent;
use tensorfold_metal::{Buffer, CompileOptions, Device, Fence, Gpu, Library, Pipeline};

use crate::pair_rows_layout::{
    ELEMS_PER_WORD, FAILED, JOBS, Layout, PAGE, PairRows, Ref, SEAM_FAILED, Seam, pages,
    pick_bytes, seam, seed_value, stage_bytes, write_half,
};

pub use crate::pair_rows_layout::Window;

/// The byte-identical kernel (upstream `kernel_sources.core_pair_rows`).
pub const SOURCE: &str = include_str!("../../../kernels/metal/core/pair_rows.metal");

/// Why a loopback refused to open (upstream's inferred error set: the
/// window allocation, the runtime compile and the Metal objects).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The page-aligned window could not be allocated.
    Window(&'static str),
    /// The Metal library or one of the four seam pipelines refused to load.
    Compile(String),
    /// A Metal device object refused (fence, event, no-copy buffer).
    Metal(String),
    /// The relay thread could not be spawned.
    Thread,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Window(e) => write!(f, "loopback window: {e}"),
            Error::Compile(e) => write!(f, "compile: {e}"),
            Error::Metal(e) => write!(f, "metal: {e}"),
            Error::Thread => f.write_str("loopback relay thread failed"),
        }
    }
}

impl std::error::Error for Error {}

/// The four seam pipelines (upstream's inline `stage_pipe` etc.).
pub struct Pipes {
    pub stage: Pipeline,
    pub gather: Pipeline,
    pub argmax: Pipeline,
    pub pick: Pipeline,
}

impl Pipes {
    /// Compile `pair_rows.metal` and resolve its four kernels.
    pub fn load(device: &Device) -> Result<Pipes, Error> {
        let lib =
            Library::from_source(device, SOURCE, CompileOptions::mlx()).map_err(Error::Compile)?;
        let stage = lib
            .pipeline(device, "pair_stage", false)
            .map_err(Error::Compile)?;
        let gather = lib
            .pipeline(device, "pair_gather", false)
            .map_err(Error::Compile)?;
        let argmax = lib
            .pipeline(device, "pair_argmax", false)
            .map_err(Error::Compile)?;
        let pick = lib
            .pipeline(device, "pair_pick", false)
            .map_err(Error::Compile)?;
        Ok(Pipes {
            stage,
            gather,
            argmax,
            pick,
        })
    }
}

/// The in-process relay's shared state: window, layout, bytes and events.
struct Relay {
    win: Arc<Window>,
    l: Layout,
    bytes: Arc<Vec<AtomicU32>>,
    posted: SharedEvent,
    landed: SharedEvent,
    stop: Arc<AtomicBool>,
}

fn relay_loop(relay: Relay) {
    let mut x: u64 = 1;
    while !relay.stop.load(Ordering::Acquire) {
        if relay.posted.value() < x {
            // spin: the host's side of the seam is part of what is measured
            std::hint::spin_loop();
            continue;
        }
        let at = x as u32;
        let n = relay.bytes[at as usize % JOBS].load(Ordering::Acquire) as usize;
        relay.win.copy_within(relay.l.recv(at), relay.l.send(at), n);
        relay.landed.set(x);
        x += 1;
    }
}

/// The loopback seam: the numeric reference; bytes arrive via `arrive`/`seed`.
///
/// Upstream: `pair_rows_loopback.zig:24  Loopback`.
pub struct Loopback {
    rank: u32,
    l: Layout,
    /// The window's GPU view, dropped before the memory it aliases.
    wbuf: Buffer,
    stage_pipe: Pipeline,
    gather_pipe: Pipeline,
    argmax_pipe: Pipeline,
    pick_pipe: Pipeline,
    /// Per-exchange part bytes (stage/gather and argmax queue different
    /// sizes): the relay copies exactly this much.
    bytes: Arc<Vec<AtomicU32>>,
    fence: Fence,
    /// This rank's parts: the GPU signals it per exchange, and the relay
    /// reads `bytes_for(x)` after that.
    posted: SharedEvent,
    /// The peer's parts: the relay sets it once the copy has landed, and the
    /// seam waits for it.
    landed: SharedEvent,
    x: u64,
    stop: Arc<AtomicBool>,
    relay: Option<JoinHandle<()>>,
    win: Arc<Window>,
}

impl Loopback {
    /// Upstream: `pair_rows_loopback.zig:45  pub fn init`.
    pub fn init(device: &Device, bytes: usize, rank: u32) -> Result<Loopback, Error> {
        let l = Layout { slot: pages(bytes) };
        // the window is a no-copy Metal buffer: page-aligned, page-multiple
        // allocation, never the gpa's good luck
        let win = Arc::new(Window::zeroed(l.window()).map_err(Error::Window)?);
        assert!(
            win.ptr() as usize % PAGE == 0 && win.len() % PAGE == 0,
            "the loopback window is page aligned"
        );
        let pipes = Pipes::load(device)?;
        let wbuf = device
            .buffer_no_copy(win.ptr(), win.len(), Gpu::shared_untracked())
            .map_err(|e| Error::Metal(e.to_string()))?;
        let fence = Fence::init(device).map_err(|e| Error::Metal(e.to_string()))?;
        let posted = device
            .shared_event()
            .map_err(|e| Error::Metal(e.to_string()))?;
        let landed = device
            .shared_event()
            .map_err(|e| Error::Metal(e.to_string()))?;
        let sizes: Vec<AtomicU32> = (0..JOBS).map(|_| AtomicU32::new(0)).collect();
        Ok(Loopback {
            rank,
            l,
            wbuf,
            stage_pipe: pipes.stage,
            gather_pipe: pipes.gather,
            argmax_pipe: pipes.argmax,
            pick_pipe: pipes.pick,
            bytes: Arc::new(sizes),
            fence,
            posted,
            landed,
            x: 0,
            stop: Arc::new(AtomicBool::new(false)),
            relay: None,
            win,
        })
    }

    /// Upstream's `deinit` stops the relay and drops the Metal handles;
    /// the window's buffer drops before the window memory.
    pub fn stop_relay(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.relay.take() {
            let _ = t.join();
        }
    }

    /// Upstream's explicit close (the port's Drop runs the same relay stop
    /// and resource release).
    pub fn deinit(self) {
        drop(self);
    }

    /// Where this rank's part for exchange `x` goes (what the relay copies
    /// out, once `posted` passes x).
    pub fn send_offset(&self, x: u32) -> usize {
        self.l.send(x)
    }

    /// Where the peer's part for exchange `x` goes (what the relay copies
    /// in, before setting `landed` to x).
    pub fn recv_offset(&self, x: u32) -> usize {
        self.l.recv(x)
    }

    /// Where the producer writes this rank's bf16 columns of the next
    /// exchange; the same shape as `Pair.part`.
    pub fn next_x(&self) -> u32 {
        (self.x.wrapping_add(1)) as u32
    }

    /// The exchange slot for this seam's part.
    pub fn part(&self) -> Seam {
        let x = (self.x.wrapping_add(1)) as u32;
        Seam {
            x,
            r#ref: Ref {
                buf: self.wbuf.clone(),
                off: self.l.send(x),
            },
        }
    }

    /// Fill both slots with the seed and mark all arrived: arithmetic check
    /// only, timing must not use this.
    pub fn seed(&mut self, rows: u32, width: u32) {
        let bytes = stage_bytes(rows, width);
        if bytes > self.l.slot {
            panic!("loopback: the seeded part does not fit the window's slot");
        }
        for x in 0..2u32 {
            let mut recv = vec![0u8; bytes];
            let mut send = vec![0u8; bytes];
            for r in 0..rows {
                for i in 0..width {
                    let at = (r * width + i) as usize;
                    write_half(&mut recv, at, seed_value(r, i, 0x15));
                    write_half(&mut send, at, seed_value(r, i, 0x0A));
                }
            }
            self.win.write_bytes(self.l.recv(x), &recv);
            self.win.write_bytes(self.l.send(x), &send);
        }
        self.satisfy();
    }

    /// Release every wait with the sentinel, as a failed link does:
    /// arithmetic check only, timing runs `start_relay`.
    pub fn satisfy(&self) {
        self.landed.set(SEAM_FAILED);
    }

    /// The in-process relay: wait for posted, copy in, release -- Pair's two
    /// events in order, memcpy for the wire.
    pub fn start_relay(&mut self) -> Result<(), Error> {
        assert!(self.relay.is_none(), "loopback relay already started");
        self.stop.store(false, Ordering::Release);
        let relay = Relay {
            win: Arc::clone(&self.win),
            l: self.l,
            bytes: Arc::clone(&self.bytes),
            posted: self.posted.clone(),
            landed: self.landed.clone(),
            stop: Arc::clone(&self.stop),
        };
        let handle = std::thread::Builder::new()
            .name("pair-loopback-relay".into())
            .spawn(move || relay_loop(relay))
            .map_err(|_| Error::Thread)?;
        self.relay = Some(handle);
        Ok(())
    }

    /// The part's bytes for exchange `x` as the last `gather`/`argmax` queued
    /// it (the relay's copy length).
    pub fn bytes_for(&self, x: u32) -> u32 {
        self.bytes[x as usize % JOBS].load(Ordering::Acquire)
    }

    /// Land a host-written peer part for exchange x (the relay's post-copy
    /// half): copy it in, then release the wait.
    pub fn arrive(&mut self, x: u32, bytes: &[u8]) {
        assert!(bytes.len() <= self.l.slot);
        self.win.write_bytes(self.l.recv(x), bytes);
        self.landed.set(u64::from(x));
    }

    /// The seam `Pair.stage` encodes (before its `gather`): this rank's
    /// `width` columns of the frame row into the slot.
    ///
    /// Upstream: `pair_rows_loopback.zig:180  stage`.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn stage(&self, pass: &mut Pass, x: u32, src: &Ref, rows: u32, width: u32, stride: u32) {
        if rows == 0 || width == 0 || width > stride {
            panic!("loopback: stage() wants rows > 0 and a width inside the source row");
        }
        if stage_bytes(rows, width) > self.l.slot {
            panic!("loopback: this exchange's part does not fit the window's slot");
        }
        let e = pass
            .encoder()
            .expect("loopback: the seam's encoder is open");
        e.set_pipeline(&self.stage_pipe);
        e.set_buffer(&self.wbuf, self.l.sync(), 0);
        e.set_value(
            &PairRows {
                width,
                stride,
                rank: self.rank,
                x,
            },
            1,
        );
        e.set_buffer(&src.buf, src.off, 2);
        e.set_buffer(&self.wbuf, self.l.send(x), 3);
        e.dispatch_groups((u64::from(rows), 1, 1), (256, 1, 1));
    }

    /// The seam `Pair.gather` encodes: the relay, then the frame row as this
    /// rank's half and the peer's, both bf16.
    ///
    /// Upstream: `pair_rows_loopback.zig:192  gather`.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn gather(
        &mut self,
        pass: &mut Pass,
        x: u32,
        mine: &Ref,
        out: &Ref,
        rows: u32,
        width: u32,
        out_stride: u32,
    ) {
        if rows == 0 || width == 0 || width as usize % ELEMS_PER_WORD != 0 {
            panic!("loopback: gather() wants rows > 0 and a width that fills whole window words");
        }
        if out_stride < 2 * width {
            panic!("loopback: gather()'s frame row is narrower than both halves");
        }
        if x != (self.x.wrapping_add(1)) as u32 {
            panic!("loopback: an exchange was encoded out of order (part() not called first)");
        }
        if mine.buf.id() != self.wbuf.id() || mine.off != self.l.send(x) {
            panic!("loopback: gather()'s part is not the region part() returned");
        }
        if stage_bytes(rows, width) > self.l.slot {
            panic!("loopback: this exchange's part does not fit the window's slot");
        }
        self.x += 1;
        self.bytes[x as usize % JOBS].store(stage_bytes(rows, width) as u32, Ordering::Release);
        seam(pass, &self.fence, &self.posted, &self.landed, x);
        let e = pass
            .encoder()
            .expect("loopback: the seam's encoder reopens");
        e.set_pipeline(&self.gather_pipe);
        e.set_buffer(&self.wbuf, self.l.sync(), 0);
        e.set_value(
            &PairRows {
                width,
                stride: out_stride,
                rank: self.rank,
                x,
            },
            1,
        );
        e.set_buffer(&mine.buf, mine.off, 2);
        e.set_buffer(&self.wbuf, self.l.recv(x), 3);
        e.set_buffer(&out.buf, out.off, 4);
        e.dispatch_groups((u64::from(rows), 1, 1), (256, 1, 1));
    }

    /// The loopback's head seam: this rank's argmax over n bf16 logits, the
    /// relay copy, then the pick over both parts.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn argmax_bf16(
        &mut self,
        pass: &mut Pass,
        x: u32,
        logits: &Ref,
        stride: u32,
        lo: u32,
        n: u32,
        rows: u32,
        picks: &Ref,
    ) {
        self.argmax_width(pass, x, logits, stride, lo, n, rows, picks, 1);
    }

    /// The same seam over fp32 logits (GLM-5.3's frame): the loopback covers
    /// both widths the kernel reads.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn argmax(
        &mut self,
        pass: &mut Pass,
        x: u32,
        logits: &Ref,
        stride: u32,
        lo: u32,
        n: u32,
        rows: u32,
        picks: &Ref,
    ) {
        self.argmax_width(pass, x, logits, stride, lo, n, rows, picks, 0);
    }

    #[allow(clippy::too_many_arguments)] // upstream's shape
    fn argmax_width(
        &mut self,
        pass: &mut Pass,
        x: u32,
        logits: &Ref,
        stride: u32,
        lo: u32,
        n: u32,
        rows: u32,
        picks: &Ref,
        dtype: u32,
    ) {
        if rows == 0 || n == 0 {
            panic!("loopback: argmax() wants rows > 0 and n > 0");
        }
        if x != (self.x.wrapping_add(1)) as u32 {
            panic!("loopback: an exchange was encoded out of order (part() not called first)");
        }
        self.x += 1;
        // two u32 a row: (value, id)
        self.bytes[x as usize % JOBS].store(pick_bytes(rows) as u32, Ordering::Release);
        {
            let e = pass
                .encoder()
                .expect("loopback: the seam's encoder is open");
            e.set_pipeline(&self.argmax_pipe);
            e.set_buffer(&logits.buf, logits.off, 0);
            e.set_value(&[stride, lo, n, dtype], 1);
            e.set_buffer(&self.wbuf, self.l.send(x), 2);
            e.dispatch_groups((u64::from(rows), 1, 1), (1024, 1, 1));
        }
        // the encoder boundary orders the argmax before the part is relayed
        seam(pass, &self.fence, &self.posted, &self.landed, x);
        let e = pass
            .encoder()
            .expect("loopback: the seam's encoder reopens");
        e.set_pipeline(&self.pick_pipe);
        e.set_buffer(&self.wbuf, self.l.sync(), 0);
        e.set_value(&[rows, x], 1);
        e.set_buffer(&self.wbuf, self.l.send(x), 2);
        e.set_buffer(&self.wbuf, self.l.recv(x), 3);
        e.set_buffer(&picks.buf, picks.off, 4);
        e.dispatch_groups((1, 1, 1), (32, 1, 1));
    }

    /// Seams the GPU refused (must be 0 for a run to be valid).
    pub fn gave_up(&self) -> u32 {
        self.win
            .word32(self.l.sync() + FAILED * 4)
            .load(Ordering::Acquire)
    }

    /// There is no link to fail here, so this is `gave_up` under the seam's
    /// name, and it reads 0.
    pub fn failed(&self) -> bool {
        self.gave_up() != 0
    }
}

impl Drop for Loopback {
    fn drop(&mut self) {
        self.stop_relay();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pair_rows_layout::to_frame;
    use tensorfold_metal::{CommandBuffer, Gpu};

    /// The loopback seam's stage and gather move the seeded frame bits: a
    /// live GPU walk (skips where no Metal device serves). The seeded peer
    /// slot stands in for the relay's copy, so no second Mac is needed.
    #[test]
    fn the_loopback_stage_and_gather_round_trip_the_seeded_frame() {
        let Some(gpu) = Gpu::open() else {
            eprintln!("no gpu; the loopback seam GPU test skips");
            return;
        };
        let rows = 2u32;
        let width = 128u32;
        let bytes = stage_bytes(rows, width);
        let mut lp = Loopback::init(gpu.device(), bytes, 0)
            .unwrap_or_else(|e| panic!("loopback init failed on the available Metal device: {e}"));
        lp.seed(rows, width);
        let mut src_bytes = vec![0u8; bytes];
        for r in 0..rows {
            for i in 0..width {
                write_half(
                    &mut src_bytes,
                    (r * width + i) as usize,
                    seed_value(r, i, 0x77),
                );
            }
        }
        let src = gpu.device().buffer_with_data(&src_bytes);
        let out_len = stage_bytes(rows, width * 2);
        let out = gpu.device().buffer_with_data(&vec![0u8; out_len]);
        let src_ref = Ref::whole(src);
        let out_ref = Ref::whole(out.clone());
        let part = lp.part();
        let x = part.x;
        let mut pass = Pass::open(CommandBuffer::from_queue(&gpu.queue()));
        lp.stage(&mut pass, x, &src_ref, rows, width, width);
        lp.gather(&mut pass, x, &part.r#ref, &out_ref, rows, width, width * 2);
        pass.end();
        let cb = pass.command().clone();
        cb.commit();
        cb.wait_within(5_000)
            .expect("the loopback command buffer lands");
        assert!(cb.failure().is_none(), "failure: {:?}", cb.failure());
        assert_eq!(lp.bytes_for(x), bytes as u32);
        assert_eq!(lp.gave_up(), 0);
        let got = out.bytes();
        for r in 0..rows {
            for i in 0..width {
                let at = (r * 2 * width + i) as usize * 2;
                let own = u16::from_le_bytes(got[at..at + 2].try_into().expect("2 bytes"));
                assert_eq!(
                    own,
                    to_frame(seed_value(r, i, 0x77)),
                    "own half r={r} i={i}"
                );
                let peer_at = (r * 2 * width + width + i) as usize * 2;
                let peer =
                    u16::from_le_bytes(got[peer_at..peer_at + 2].try_into().expect("2 bytes"));
                assert_eq!(
                    peer,
                    to_frame(seed_value(r, i, 0x15)),
                    "peer half r={r} i={i}"
                );
            }
        }
        lp.satisfy();
    }

    /// The four seam pipelines compile at runtime on this Mac (skips where
    /// no Metal device serves).
    #[test]
    fn the_seam_pipelines_compile_on_the_device() {
        let Some(gpu) = Gpu::open() else {
            eprintln!("no gpu; the loopback pipeline test skips");
            return;
        };
        let p = Pipes::load(gpu.device()).expect("the seam pipelines compile");
        assert!(p.stage.max_threads() >= 256);
        assert!(p.gather.max_threads() >= 256);
        assert!(p.argmax.max_threads() >= 1024);
        assert!(p.pick.max_threads() >= 32);
    }
}
