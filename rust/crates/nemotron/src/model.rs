//! A loaded Nemotron-H model: config, checkpoint buffers, kernel-layout
//! weights and compiled pipelines.
//!
//! Port of `zig/src/families/nemotron/model.zig` (112 lines). The
//! device and queue ride the port's `Gpu` beside a fresh `Queue`, the
//! qwen35 model.rs shape; the compile threads overlap the weights load
//! as upstream's do. macOS-gated.

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use tensorfold_core::checkpoint_metal::Checkpoint;
use tensorfold_core::frags;
use tensorfold_metal::{Device, Gpu, Queue};

use crate::config;
use crate::draft_ids;
use crate::error::Error;
use crate::kernels::{self, Kernels};
use crate::learned;
use crate::prefill_kernels as pk;
use crate::simd_attention;
use crate::weights::{self, Weights};

/// Upstream: model.zig:15  Model.
pub struct Model {
    pub gpu: Arc<Gpu>,
    pub queue: Queue,
    pub config: config::Config,
    pub checkpoint: Checkpoint,
    pub weights: Weights,
    pub kernels: Kernels,
    pub prefill: pk::Kernels,
    pub draft_ids: Vec<u32>,
    /// the folder the shards were read from, which kept lessons are
    /// written back into
    pub dir: PathBuf,
    pub load_seconds: f64,
    pub compile_seconds: f64,
}

impl Model {
    /// Load `dir` (an MLX 4-bit Nemotron 3.5 Lightning folder); `mtp`
    /// also reads mtp-4bit.safetensors when present (upstream
    /// model.zig:30 load).
    pub fn load(dir: &Path, mtp: bool) -> Result<Model, Error> {
        let started = Instant::now();
        let gpu = Arc::new(Gpu::open().ok_or(Error::NoMetalDevice)?);
        let queue = gpu.queue();

        let c = config::Config::read(dir)?;
        config::check_shapes(&c)?;
        if c.dt_min != 0.0 || !c.dt_max.is_infinite() {
            return Err(Error::UnsupportedTimeStepLimit);
        }

        // compile the kernels while the weights load
        let device = gpu.device();
        let mut ck = Checkpoint::init();
        let (kern_res, pk_res, weights_res) = std::thread::scope(|s| {
            let a = s.spawn(|| {
                let t0 = Instant::now();
                (kernels::load(device), t0.elapsed().as_secs_f64())
            });
            let b = s.spawn(|| {
                let t0 = Instant::now();
                (pk::load(device), t0.elapsed().as_secs_f64())
            });
            let w = Self::load_weights(device, &mut ck, dir, mtp, &c);
            (a.join().unwrap(), b.join().unwrap(), w)
        });
        let compile_seconds = kern_res.1.max(pk_res.1);
        let kernels = kern_res.0?;
        let prefill = pk_res.0.map_err(|e| Error::KernelCompile(e.to_string()))?;
        let (weights, draft_ids) = weights_res?;
        frags::check(&gpu)?;
        if !device.tensor_units() {
            simd_attention::check(device, &queue)?;
        }
        Ok(Model {
            gpu,
            queue,
            config: c,
            checkpoint: ck,
            weights,
            kernels,
            prefill,
            draft_ids,
            dir: dir.to_path_buf(),
            load_seconds: started.elapsed().as_secs_f64(),
            compile_seconds,
        })
    }

    /// The checkpoint's shards (and the MTP head's file), then the
    /// weights in the kernels' layouts (upstream model.zig:79
    /// loadWeights — a failed weights load drops the residuals, the
    /// port's drop as upstream's free).
    fn load_weights(
        device: &Device,
        ck: &mut Checkpoint,
        dir: &Path,
        mtp: bool,
        c: &config::Config,
    ) -> Result<(Weights, Vec<u32>), Error> {
        let files = tensorfold_core::checkpoint::shard_files(dir)
            .map_err(|e| Error::ShardFiles(e.to_string()))?;
        for file in &files {
            ck.add_file(device, file.to_str().expect("a utf-8 shard path"), "")?;
        }
        if mtp {
            let path = dir.join("mtp-4bit.safetensors");
            if path.exists() {
                ck.add_file(device, path.to_str().expect("a utf-8 shard path"), "mtp.")?;
            }
        }
        let drafting = ck.has("mtp.layers.0.eh_proj.weight");
        let ids = if drafting { draft_ids::load(c.vocab)? } else { Vec::new() };
        let residuals = learned::split(device, ck, c)?;
        let mut weights = match weights::load(
            device,
            ck,
            c,
            if drafting { Some(&ids) } else { None },
        ) {
            Ok(w) => w,
            Err(e) => {
                drop(residuals);
                return Err(e.into());
            }
        };
        learned::attach(&mut weights, &residuals);
        Ok((weights, ids))
    }
}
