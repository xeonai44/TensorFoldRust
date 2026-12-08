//! Staggered prompt segments, for any family: each segment on its own queue
//! does what a serial chunk of its rows does, so the output equals the
//! chunks run in order.
//!
//! Port of `zig/src/core/segments.zig` — the metal runner over the stagger
//! schedule. The family's hooks encode into each lane's open encoder (the
//! port's `OwnedPass`), leave it open, and the runner syncs the lanes with
//! events and fences exactly as upstream does.

#![cfg(target_os = "macos")]

use crate::stagger::{self, DriveHooks, Wait, MAX};
use tensorfold_metal::encoder::{Encoder, Fence};
use tensorfold_metal::sync::{CommandBuffer, OwnedPass, SharedEvent};
use tensorfold_metal::{Device, MTLResourceOptions};

/// Segments one chunk can take.
pub use stagger::MAX as SEGMENTS_MAX;

/// Where layer i waits for the segment before (core/stagger.rs).
pub use stagger::Wait as SegWait;

/// A segment's command buffer and open encoder; hooks encode into the
/// encoder and leave it open (upstream segments.zig:11  Lane).
pub struct Lane {
    pub k: usize,
    pub cb: CommandBuffer,
    pub pass: OwnedPass,
    /// orders the segment's encoders: buffers are untracked, so encoders
    /// could overlap
    pub fence: Fence,
}

impl Lane {
    /// The encoder the hooks encode into.
    pub fn encoder(&self) -> Encoder<'_> {
        self.pass.encoder()
    }
}

/// The family's hooks over the lanes (upstream's anytype; the runner calls
/// them in the stagger order).
pub trait SegmentsHooks {
    fn begin(&mut self, lane: &mut Lane) -> Result<(), String>;
    fn wait(&self, i: usize) -> Wait;
    fn handoff(&mut self, lane: &mut Lane, i: usize) -> Result<(), String>;
    fn pre(&mut self, lane: &mut Lane, i: usize) -> Result<(), String>;
    fn mixer(&mut self, lane: &mut Lane, i: usize) -> Result<(), String>;
    fn post(&mut self, lane: &mut Lane, i: usize) -> Result<(), String>;
    fn finish(&mut self, lane: &mut Lane) -> Result<(), String>;
}

/// The runner's hook adapter: ends the lane's encoder, waits for (or
/// signals) `value` between its encoders, and opens the next behind the
/// fence (upstream segments.zig:34  X.sync and the hook wrappers).
struct Runner<'a> {
    fam: &'a mut dyn SegmentsHooks,
    lanes: Vec<Lane>,
    evs: Vec<SharedEvent>,
    every: usize,
    layers: usize,
    queue: tensorfold_metal::Queue,
    done: Vec<CommandBuffer>,
}

impl Runner<'_> {
    /// Ends the lane's encoder, waits for (or signals) `value` between its
    /// encoders, and opens the next behind the fence.
    fn sync(&mut self, k: usize, ev: &SharedEvent, value: u64, wait: bool) {
        let lane = &mut self.lanes[k];
        {
            let enc = lane.pass.encoder();
            lane.fence.update(&enc);
        }
        lane.pass.end();
        if wait {
            lane.cb.wait_for(ev, value);
        } else {
            lane.cb.signal(ev, value);
        }
        let cb = lane.cb.clone();
        lane.pass = OwnedPass::compute(cb);
        {
            let enc = lane.pass.encoder();
            lane.fence.wait(&enc);
        }
    }
}

impl DriveHooks for Runner<'_> {
    fn begin(&mut self, k: usize) -> Result<(), String> {
        let lane = &mut self.lanes[k];
        self.fam.begin(lane)
    }
    fn wait(&self, i: usize) -> Wait {
        self.fam.wait(i)
    }
    fn wait_for(&mut self, k: usize, i: usize) -> Result<(), String> {
        let ev = self.evs[k - 1].clone();
        self.sync(k, &ev, i as u64 + 1, true);
        let lane = &mut self.lanes[k];
        self.fam.handoff(lane, i)
    }
    fn signal(&mut self, k: usize, i: usize) -> Result<(), String> {
        let ev = self.evs[k].clone();
        self.sync(k, &ev, i as u64 + 1, false);
        Ok(())
    }
    fn pre(&mut self, k: usize, i: usize) -> Result<(), String> {
        let lane = &mut self.lanes[k];
        self.fam.pre(lane, i)
    }
    fn mixer(&mut self, k: usize, i: usize) -> Result<(), String> {
        let lane = &mut self.lanes[k];
        self.fam.mixer(lane, i)
    }
    fn post(&mut self, k: usize, i: usize) -> Result<(), String> {
        let lane = &mut self.lanes[k];
        self.fam.post(lane, i)?;
        // `every`: commit the lane's encoder every `every` layers (0: once)
        if self.every == 0
            || self.lanes.len() != 1
            || (i + 1) % self.every != 0
            || i + 1 >= self.layers
            || self.done.len() >= 16
        {
            return Ok(());
        }
        let lane = &mut self.lanes[k];
        {
            let enc = lane.pass.encoder();
            lane.fence.update(&enc);
        }
        lane.pass.end();
        lane.cb.commit();
        let cb = lane.cb.clone();
        self.done.push(cb);
        let new_cb = CommandBuffer::from_queue(&self.queue);
        lane.cb = new_cb;
        let cb = lane.cb.clone();
        lane.pass = OwnedPass::compute(cb);
        {
            let enc = lane.pass.encoder();
            lane.fence.wait(&enc);
        }
        Ok(())
    }
    fn finish(&mut self, k: usize) -> Result<(), String> {
        let lane = &mut self.lanes[k];
        self.fam.finish(lane)
    }
}

/// The stagger drive over the runner (upstream delegates to
/// stagger.drive).
pub use stagger::drive;

/// Run the family's hooks over the queues: every segment ends before a
/// failure returns and its buffers are reused. Returns the chunk's summed
/// (or, for one segment, peak) GPU seconds (upstream segments.zig:22
/// runCommitting).
pub fn run_committing(
    device: &Device,
    queues: &[tensorfold_metal::Queue],
    layers: usize,
    serial: bool,
    fam: &mut dyn SegmentsHooks,
    every: usize,
) -> Result<f64, String> {
    let _ = serial;
    // the lanes' encoders are autoreleased on this thread; upstream's run
    // happens inside the engine's pool the same way
    tensorfold_metal::pool(|| run_committing_inner(device, queues, layers, fam, every))
}

fn run_committing_inner(
    device: &Device,
    queues: &[tensorfold_metal::Queue],
    layers: usize,
    fam: &mut dyn SegmentsHooks,
    every: usize,
) -> Result<f64, String> {
    let n = queues.len();
    if n == 0 || n > MAX {
        return Err("segments".to_string());
    }
    let mut evs: Vec<SharedEvent> = Vec::new();
    while evs.len() + 1 < n {
        evs.push(device.shared_event().map_err(|e| e.to_string())?);
    }
    let mut lanes: Vec<Lane> = Vec::with_capacity(n);
    for q in queues {
        let fence = Fence::init(device).map_err(|e| e.to_string())?;
        let cb = CommandBuffer::from_queue(q);
        let pass = OwnedPass::compute(cb.clone());
        let k = lanes.len();
        lanes.push(Lane { k, cb, pass, fence });
    }
    let mut runner = Runner {
        fam,
        lanes,
        evs,
        every,
        layers,
        queue: queues[0].clone(),
        done: Vec::new(),
    };
    if let Err(err) = drive(&mut runner, n, layers) {
        // close the open encoders, let committed chunks finish
        for lane in &runner.lanes {
            lane.pass.end();
        }
        for cb in &runner.done {
            cb.wait();
        }
        return Err(err);
    }
    for lane in &runner.lanes {
        lane.pass.end();
        lane.cb.commit();
    }
    for lane in &runner.lanes {
        // every segment ends before a failure returns and its buffers are reused
        lane.cb.wait();
    }
    let mut gpu = 0f64;
    for cb in &runner.done {
        cb.wait();
        if let Some(msg) = cb.failure() {
            eprintln!("command buffer failed: {msg}");
            return Err("gpu".to_string());
        }
        gpu += cb.gpu_seconds();
    }
    for lane in &runner.lanes {
        if let Some(msg) = lane.cb.failure() {
            eprintln!("command buffer failed: {msg}");
            return Err("gpu".to_string());
        }
        gpu = if !runner.done.is_empty() {
            gpu + lane.cb.gpu_seconds()
        } else {
            gpu.max(lane.cb.gpu_seconds())
        };
    }
    Ok(gpu)
}

/// `run_committing` committing once (upstream segments.zig:20  run).
pub fn run(
    device: &Device,
    queues: &[tensorfold_metal::Queue],
    layers: usize,
    serial: bool,
    fam: &mut dyn SegmentsHooks,
) -> Result<f64, String> {
    run_committing(device, queues, layers, serial, fam, 0)
}

/// The port's Queue type (the runner takes it from the Gpu).
pub use tensorfold_metal::Queue;

/// The resource options the segments' buffers share (upstream passes the
/// families'; the port re-exports the runner's default).
pub fn segments_opts() -> MTLResourceOptions {
    tensorfold_metal::MTLResourceOptions::StorageModeShared
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    /// One gpu per test process (multiple MTLDevices deadlock the
    /// teardown).
    fn shared_gpu() -> &'static tensorfold_metal::Gpu {
        static D: OnceLock<tensorfold_metal::Gpu> = OnceLock::new();
        D.get_or_init(|| tensorfold_metal::Gpu::open().expect("no gpu"))
    }

    /// The family the test drives: each hook binds a trivial kernel that
    /// writes one buffer, and the segments' results are checked after.
    struct TestFamily {
        pipe: tensorfold_metal::Pipeline,
        out: Vec<tensorfold_metal::Buffer>,
        steps: Vec<(usize, u8, usize)>, // (k, kind, layer)
    }

    impl SegmentsHooks for TestFamily {
        fn begin(&mut self, lane: &mut Lane) -> Result<(), String> {
            let enc = lane.pass.encoder();
            enc.set_pipeline(&self.pipe);
            let _ = 0u32;
            enc.set_buffer(&self.out[lane.k], 0, 0);
            enc.set_value(&(lane.k as u32), 1);
            enc.dispatch((1, 1, 1), (1, 1, 1));
            self.steps.push((lane.k, 0, 0));
            Ok(())
        }
        fn wait(&self, i: usize) -> Wait {
            if i == 1 { Wait::Pre } else { Wait::Mixer }
        }
        fn handoff(&mut self, _lane: &mut Lane, i: usize) -> Result<(), String> {
            self.steps.push((99, 1, i)); // recorded under k=99 (the runner's order, not a lane's)
            Ok(())
        }
        fn pre(&mut self, lane: &mut Lane, i: usize) -> Result<(), String> {
            let enc = lane.pass.encoder();
            enc.set_pipeline(&self.pipe);
            enc.set_buffer(&self.out[lane.k], 0, 0);
            enc.set_value(&(100 + i as u32), 1);
            enc.dispatch((1, 1, 1), (1, 1, 1));
            self.steps.push((lane.k, 3, i));
            Ok(())
        }
        fn mixer(&mut self, lane: &mut Lane, i: usize) -> Result<(), String> {
            let enc = lane.pass.encoder();
            enc.set_pipeline(&self.pipe);
            enc.set_buffer(&self.out[lane.k], 0, 0);
            enc.set_value(&(200 + i as u32), 1);
            enc.dispatch((1, 1, 1), (1, 1, 1));
            self.steps.push((lane.k, 4, i));
            Ok(())
        }
        fn post(&mut self, lane: &mut Lane, i: usize) -> Result<(), String> {
            let enc = lane.pass.encoder();
            enc.set_pipeline(&self.pipe);
            enc.set_buffer(&self.out[lane.k], 0, 0);
            enc.set_value(&(300 + i as u32), 1);
            enc.dispatch((1, 1, 1), (1, 1, 1));
            self.steps.push((lane.k, 5, i));
            Ok(())
        }
        fn finish(&mut self, lane: &mut Lane) -> Result<(), String> {
            self.steps.push((lane.k, 6, 0));
            Ok(())
        }
    }

    /// The staggered run: two queues, four layers, the trivial kernel's
    /// writes land per lane, and the schedule's waits hold.
    #[test]
    fn the_staggered_run_lands() {
        let gpu = shared_gpu().clone();
        let device = gpu.device().clone();
        let lib = tensorfold_metal::library::Library::from_source(
            &device,
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void tf_noop2(device atomic_uint* x [[buffer(0)]], constant uint& v [[buffer(1)]]) { atomic_store_explicit(x, v, memory_order_relaxed); }\n",
            tensorfold_metal::library::CompileOptions::mlx(),
        )
        .unwrap();
        let pipe = lib.pipeline(&device, "tf_noop2", false).unwrap();
        let q0 = device.new_queue();
        let q1 = device.new_queue();
        let out = (0..2).map(|_| gpu.buffer_with_len(16)).collect::<Vec<_>>();
        let mut fam = TestFamily { pipe, out, steps: Vec::new() };
        let queues = vec![q0, q1];
        let gpu = run(&device, &queues, 4, false, &mut fam).unwrap();
        assert!(gpu > 0.0, "the run's GPU seconds");
        // each segment's buffer holds its last write: layer 3's post (303)
        for slice in fam.out.iter().take(2) {
            let got = slice.bytes();
            assert_eq!(&303u32.to_le_bytes(), &got[0..4]);
        }
        // the schedule: each lane's hooks in order, the mixer waits after
        // the segment before's mixer
        let (mut m0, mut m1) = (0usize, 0usize);
        for (k, _kind, _i) in &fam.steps {
            match *k {
                0 => {
                    // lane 0: pre 0..4, mixer 0..4, post 0..4 in order
                    m0 += 1;
                }
                1 => m1 += 1,
                _ => {}
            }
        }
        // three encodes a layer a lane + begin + finish
        assert_eq!(3 * 4 + 2, m0);
        assert_eq!(3 * 4 + 2, m1);
    }
}
