//! The layer program preserves Python's pending residual and only exposes
//! post-block native tap rows.
//!
//! Port of `zig/src/families/qwen27/forward.zig` (143 lines) — the Stages
//! layer walk over the frame and the model's kernels. macOS-gated. The
//! Neural Engine's prompt-share branch is Phase 3 (ane_mlp.zig is
//! unported); prompt MLPs run on the GPU alone.

#![cfg(target_os = "macos")]

use tensorfold_metal::Encoder;

use crate::gpu_frame::{Field, Frame};
use crate::gpu_weights::{ref_of, Gdn, Attention};
use crate::model::Model;
use crate::quant_gpu;

pub type HookResult = Result<(), Box<dyn std::error::Error>>;

/// The mixer's hooks (upstream forward.zig:8  Mixer — the decode round's
/// gdn/attention walks and the DFlash2 drafter's tap). Upstream holds fn
/// pointers and a `*anyopaque`; the port holds boxed closures over the
/// runner's raw pointer (owned, so a round's hooks die with its walk).
#[allow(clippy::type_complexity)] // upstream Mixer's own vtable shape
pub struct Mixer {
    pub gdn: Box<dyn FnMut(&Encoder<'_>, usize, &Gdn, &mut Frame, u32) -> HookResult>,
    pub attention: Box<dyn FnMut(&Encoder<'_>, usize, &Attention, &mut Frame, u32) -> HookResult>,
    pub tap: Option<Box<dyn Fn(&Encoder<'_>, usize, &crate::glue_gpu::Ref, u32) -> HookResult>>,
}

/// Which rows the head reads (upstream forward.zig:16  Head).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    All,
    Last,
    None,
}

/// A norm's or the MLP gate's group sums for the frame's padded rows
/// (upstream forward.zig:138  sums).
#[allow(non_snake_case)]
pub fn sums_fn(f: &Frame, field: Field, rows: u32) -> quant_gpu::Sums {
    quant_gpu::Sums {
        ref_: f.get(field),
        stride: quant_gpu::padded(rows),
    }
}

/// The layer program (upstream forward.zig:18  Stages; the model rides the
/// port's raw-pointer bridge — upstream holds `*Model`).
pub struct Stages {
    pub model: *mut Model,
    pub rows: u32,
    pub hooks: Mixer,
    /// the previous block's output waiting for its norm
    pub pending: Option<crate::glue_gpu::Ref>,
    pub hidden: Option<crate::glue_gpu::Ref>,
    pub residual: Option<crate::glue_gpu::Ref>,
    pub head: Head,
}

impl Stages {
    /// The embedding (upstream forward.zig:21  begin).
    pub fn begin(&mut self, e: &Encoder<'_>) -> HookResult {
        let m = unsafe { &mut *self.model };
        if self.rows == 0 || self.rows > m.frame.capacity {
            return Err(Box::new(crate::glue_gpu::Error::BadSlice));
        }
        self.hidden = Some(m.frame.get(Field::Hidden));
        self.residual = Some(m.frame.get(Field::Residual));
        let ids = m.frame.get(Field::Ids);
        let hidden = self.hidden.clone().unwrap();
        let embed = m.weights.embed.clone();
        m.glue
            .embedding(e, &m.config, &embed, &ids, &hidden, self.rows)
            .map_err(Box::new)?;
        e.barrier();
        Ok(())
    }

    /// A layer's first half: the norm (with the pending write), the swap,
    /// and the drafter's tap on the just-mixed rows (upstream
    /// forward.zig:31  pre).
    pub fn pre(&mut self, e: &Encoder<'_>, index: usize) -> HookResult {
        let m = unsafe { &mut *self.model };
        let hidden = self.hidden.clone().unwrap();
        let pending = self.pending.clone();
        let residual = self.residual.clone().unwrap();
        let input = m.frame.get(Field::Input);
        let sums = sums_fn(&m.frame, Field::Sums, self.rows);
        let dims = m.frame.get(Field::Dims);
        let eps = m.frame.get(Field::Eps);
        let h = m.config.hidden as u32;
        m.kernels.norm(
            e,
            &hidden,
            pending.as_ref(),
            &ref_of(&m.weights.layers[index].norm),
            &eps,
            &dims,
            &residual,
            &input,
            &sums.ref_,
            h,
            self.rows,
        )
        .map_err(Box::new)?;
        e.barrier();
        if self.pending.is_some() {
            std::mem::swap(&mut self.hidden, &mut self.residual);
            if let Some(tap) = self.hooks.tap.as_ref() {
                let swapped = self.hidden.clone().unwrap();
                tap(e, index - 1, &swapped, self.rows)?;
            }
        }
        Ok(())
    }

    /// The mixer (upstream forward.zig:46  mixer).
    pub fn mixer(&mut self, e: &Encoder<'_>, index: usize) -> HookResult {
        let m = unsafe { &mut *self.model };
        let mut frame = std::mem::replace(
            &mut m.frame,
            Frame {
                buffers: Vec::new(),
                capacity: 0,
                config: m.config.clone(),
            },
        );
        match &m.weights.layers[index].mixer {
            crate::gpu_weights::Mixer::Linear(g) => {
                let g = Gdn {
                    qkv: g.qkv.clone(),
                    zba: g.zba.clone(),
                    out: g.out.clone(),
                    conv: g.conv.clone(),
                    a_log: g.a_log.clone(),
                    dt: g.dt.clone(),
                    norm: g.norm.clone(),
                };
                (self.hooks.gdn)(e, index, &g, &mut frame, self.rows)?
            }
            crate::gpu_weights::Mixer::Attention(a) => {
                let a = Attention {
                    q: a.q.clone(),
                    kv: a.kv.clone(),
                    out: a.out.clone(),
                    q_norm: a.q_norm.clone(),
                    k_norm: a.k_norm.clone(),
                };
                (self.hooks.attention)(e, index, &a, &mut frame, self.rows)?
            }
        };
        m.frame = frame;
        e.barrier();
        Ok(())
    }

    /// A layer's second half: the mixer's quant, the post norm, and the MLP
    /// (upstream forward.zig:54  post; the ANE share is Phase 3 — the GPU
    /// path alone).
    pub fn post(&mut self, e: &Encoder<'_>, index: usize) -> HookResult {
        let m = unsafe { &mut *self.model };
        let out_linear = match &m.weights.layers[index].mixer {
            crate::gpu_weights::Mixer::Linear(g) => g.out.clone(),
            crate::gpu_weights::Mixer::Attention(a) => a.out.clone(),
        };
        let mixer_out = m.frame.get(Field::MixerOut);
        let dims = m.frame.get(Field::Dims);
        let output = m.frame.get(Field::Output);
        m.kernels.quant(
            e,
            &out_linear,
            &mixer_out,
            None,
            &dims,
            &output,
            self.rows,
        )
        .map_err(Box::new)?;
        e.barrier();
        let hidden = self.hidden.clone().unwrap();
        let input = m.frame.get(Field::Input);
        let sums = sums_fn(&m.frame, Field::Sums, self.rows);
        let eps = m.frame.get(Field::Eps);
        let residual = self.residual.clone().unwrap();
        let h = m.config.hidden as u32;
        m.kernels.norm(
            e,
            &hidden,
            Some(&output),
            &ref_of(&m.weights.layers[index].post_norm),
            &eps,
            &dims,
            &residual,
            &input,
            &sums.ref_,
            h,
            self.rows,
        )
        .map_err(Box::new)?;
        e.barrier();
        std::mem::swap(&mut self.hidden, &mut self.residual);
        let mut up = m.frame.get(Field::Mixed);
        up.offset += m.config.intermediate * 2;
        let width = m.config.intermediate as u32;
        let input = m.frame.get(Field::Input);
        let sums = sums_fn(&m.frame, Field::Sums, self.rows);
        let gu = m.weights.layers[index].gu.clone();
        let mixed = m.frame.get(Field::Mixed);
        m.kernels.quant(e, &gu, &input, Some(&sums), &dims, &mixed, self.rows).map_err(Box::new)?;
        e.barrier();
        let gate = m.frame.get(Field::Gate);
        let up_view = m.frame.get(Field::Up);
        let act_dims = m.frame.get(Field::Dims);
        let activated = m.frame.get(Field::Activated);
        let act_sums = sums_fn(&m.frame, Field::ActSums, self.rows);
        m.kernels.mlp(
            e,
            &gate,
            &up_view,
            &act_dims,
            &activated,
            &act_sums.ref_,
            width,
            self.rows,
        )
        .map_err(Box::new)?;
        e.barrier();
        let activated = m.frame.get(Field::Activated);
        let act_sums = sums_fn(&m.frame, Field::ActSums, self.rows);
        let down = m.weights.layers[index].down.clone();
        let output = m.frame.get(Field::Output);
        m.kernels.quant(e, &down, &activated, Some(&act_sums), &dims, &output, self.rows).map_err(Box::new)?;
        e.barrier();
        self.pending = Some(m.frame.get(Field::Output));
        Ok(())
    }

    /// The final norm and the head (upstream forward.zig:106  finish).
    pub fn finish(&mut self, e: &Encoder<'_>) -> HookResult {
        let m = unsafe { &mut *self.model };
        let hidden = self.hidden.clone().unwrap();
        let pending = self.pending.clone();
        let eps = m.frame.get(Field::Eps);
        let dims = m.frame.get(Field::Dims);
        let residual = self.residual.clone().unwrap();
        let input = m.frame.get(Field::Input);
        let sums = sums_fn(&m.frame, Field::Sums, self.rows);
        m.kernels.norm(
            e,
            &hidden,
            pending.as_ref(),
            &ref_of(&m.weights.norm),
            &eps,
            &dims,
            &residual,
            &input,
            &sums.ref_,
            m.config.hidden as u32,
            self.rows,
        )
        .map_err(Box::new)?;
        e.barrier();
        std::mem::swap(&mut self.hidden, &mut self.residual);
        if let Some(tap) = self.hooks.tap.as_ref() {
            let swapped = self.hidden.clone().unwrap();
            tap(e, m.config.layers - 1, &swapped, self.rows)?;
        }
        if self.head != Head::None {
            let mut input = m.frame.get(Field::Input);
            let mut head_sums = sums_fn(&m.frame, Field::Sums, self.rows);
            if self.head == Head::Last {
                input.offset += (self.rows - 1) as usize * m.config.hidden * 2;
                head_sums.ref_.offset += (self.rows - 1) as usize * 4;
            }
            let head = m.weights.head.clone();
            let logits = m.frame.get(Field::Logits);
            let rows = if self.head == Head::Last { 1 } else { self.rows };
            m.kernels.quant(e, &head, &input, Some(&head_sums), &dims, &logits, rows).map_err(Box::new)?;
        }
        e.barrier();
        Ok(())
    }
}

/// The serial layer program (upstream forward.zig:124  encode; the model
/// rides the port's raw-pointer bridge through the walk).
pub fn encode(
    m: &mut Model,
    e: &Encoder<'_>,
    rows: u32,
    hooks: Mixer,
    head: Head,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut stages = Stages {
        model: m as *mut Model,
        rows,
        hooks,
        pending: None,
        hidden: None,
        residual: None,
        head,
    };
    stages.begin(e)?;
    for index in 0..unsafe { (*stages.model).config.layers } {
        stages.pre(e, index)?;
        stages.mixer(e, index)?;
        stages.post(e, index)?;
    }
    stages.finish(e)?;
    Ok(())
}
