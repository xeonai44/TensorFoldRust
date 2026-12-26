//! `mla.cu`: MLA over a 512-wide latent with 64 roped columns, on GLM's chunks.
//!
//! Port of the host launch surface of `zig/src/cuda/mla.zig` (lines 1-215):
//! the geometry constants, `On`/`RopeRows`, `chunksSmem`, `ropeFreqs`, and the
//! `Mla` launch wrappers over the safe host launch recorder. Kernel loading
//! and device execution stay device-bound.

use crate::cuda_capture::{Args, Function, SharedRecorder};
use crate::cuda_latent::LatentError;

/// The widths the kernels are built for: the latent, the nope and value
/// heads, the roped columns.
pub const LATENT_WIDTH: usize = 512;
pub const HEAD_WIDTH: usize = 128;
pub const ROPE_WIDTH: usize = 64;
/// Full GLM-5.3's q_nope heads, which the absorb also takes (GLM's latent
/// path: a q head of 192 + 64 columns).
pub const GLM_NOPE: usize = 192;
/// The wider v heads the expand also takes.
pub const WIDE_V: usize = 256;
/// Heads a chunk block takes (the r16 form).
pub const HEADS_TILE: usize = 16;
/// Absorb and expand: rows from prompt_rows on go prompt_rb a block (as GLM's
/// latent), fewer rows in one block.
pub const PROMPT_ROWS: usize = 64;
pub const PROMPT_RB: usize = 64;

/// A model's MLA shape against the one the kernels are built for.
///
/// Upstream: `mla.zig:25  pub fn geometry`.
///
/// # Errors
/// `MlaGeometry` for another width.
pub fn geometry(
    kv_lora: usize,
    nope: usize,
    v_dim: usize,
    rope_dim: usize,
) -> Result<(), MlaGeometry> {
    let nope_ok = nope == HEAD_WIDTH || nope == GLM_NOPE;
    let v_ok = v_dim == HEAD_WIDTH || v_dim == WIDE_V;
    if kv_lora != LATENT_WIDTH || !nope_ok || !v_ok || rope_dim != ROPE_WIDTH {
        return Err(MlaGeometry);
    }
    Ok(())
}

/// The geometry refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlaGeometry;

impl std::fmt::Display for MlaGeometry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MlaGeometry")
    }
}

impl std::error::Error for MlaGeometry {}

/// Online-softmax partials a chunk writes.
///
/// Upstream: `mla.zig:35  pub const Partials`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Partials {
    pub po: u64,
    pub pm: u64,
    pub pl: u64,
}

/// Where chunksOn's keys come from: a page table and step, or (sparse) token
/// lists `w` wide and their counts.
///
/// Upstream: `mla.zig:39  pub const On`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct On {
    pub pt: u64,
    pub ps: usize,
    pub tokens: u64,
    pub counts: u64,
    pub w: usize,
    pub sparse: bool,
}

/// The 64 roped columns of `heads` heads a row: in at `x + r x_row + h x_head`,
/// out likewise (bf16 elements).
///
/// Upstream: `mla.zig:42  pub const RopeRows`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RopeRows {
    pub x: u64,
    pub x_row: usize,
    pub x_head: usize,
    pub out: u64,
    pub o_row: usize,
    pub o_head: usize,
}

/// `wide_smem<hb, 64>()`: GLM's chunk tiles with q and key rows 576 wide.
///
/// Upstream: `mla.zig:45  pub fn chunksSmem`.
#[must_use]
pub fn chunks_smem(hb: u32) -> u32 {
    (hb * 576 + 2 * 32 * 576 + hb * 32) * 2 + (hb * 4 + 2 * hb) * 4
}

/// The rope's `inv_freq`: `theta^(-2i / 64)` for `i < 32`, from float64
/// rounded to fp32.
///
/// Upstream: `mla.zig:50  pub fn ropeFreqs`.
#[must_use]
pub fn rope_freqs(theta: f64) -> [f32; ROPE_WIDTH / 2] {
    let mut f = [0f32; ROPE_WIDTH / 2];
    for (i, x) in f.iter_mut().enumerate() {
        *x = (1.0 / theta.powf((2 * i) as f64 / ROPE_WIDTH as f64)) as f32;
    }
    f
}

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// The host `Mla` function handles (field order is the fake's id order:
/// `chunks_fn` = 201 ... in `cuda_latent_test.zig`'s `mla_fields`).
///
/// Upstream: `mla.zig:68  pub const Mla`.
#[derive(Clone, Debug)]
pub struct Mla {
    pub chunks_fn: Function,
    pub chunks_split_fn: Function,
    pub merge_part_fn: Function,
    pub absorb_q_fn: Function,
    pub absorb_q_192_fn: Function,
    pub expand_v_fn: Function,
    pub rope_fn: Function,
    pub gate_fn: Function,
    pub expand_v_256_fn: Function,
    pub merge_sink_fn: Function,
}

impl Mla {
    /// The fake handles: 201 for `chunks_fn` through 210 for `merge_sink_fn`.
    ///
    /// Upstream: `cuda_latent_test.zig:84  Fakes.init`'s `mla_fields` binding.
    #[must_use]
    pub fn fake() -> Mla {
        Mla {
            chunks_fn: Function::new(201),
            chunks_split_fn: Function::new(202),
            merge_part_fn: Function::new(203),
            absorb_q_fn: Function::new(204),
            absorb_q_192_fn: Function::new(205),
            expand_v_fn: Function::new(206),
            rope_fn: Function::new(207),
            gate_fn: Function::new(208),
            expand_v_256_fn: Function::new(209),
            merge_sink_fn: Function::new(210),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn row_blocks(
        rec: &SharedRecorder,
        f: Function,
        input: u64,
        w: u64,
        out: u64,
        rows: usize,
        heads: usize,
        cols: usize,
        extra: &[u64],
    ) {
        let rb = if rows >= PROMPT_ROWS { PROMPT_RB } else { rows };
        let mut a = Args::new();
        a.add64(input)
            .add64(w)
            .add64(out)
            .add_i64(rows as i64)
            .add_i64(heads as i64)
            .add_i64(rb as i64);
        for v in extra {
            a.add64(*v);
        }
        rec.borrow_mut().record(
            f.id,
            [heads as u32, cols as u32, cdiv(rows, rb)],
            128,
            0,
            a.values(),
        );
    }

    /// The absorb: q_nope the first `d` (128, or GLM's 192) of each head's
    /// `q_stride` columns, out `out_stride` apart.
    ///
    /// Upstream: `mla.zig:116  pub fn absorbQ`.
    ///
    /// # Errors
    /// [`LatentError::LatentShape`] for another width.
    #[allow(clippy::too_many_arguments)]
    pub fn absorb_q(
        &self,
        rec: &SharedRecorder,
        q: u64,
        q_stride: usize,
        wk: u64,
        out: u64,
        out_stride: usize,
        rows: usize,
        heads: usize,
        d: usize,
        lw: usize,
    ) -> Result<(), LatentError> {
        let f = match d {
            HEAD_WIDTH => self.absorb_q_fn,
            GLM_NOPE => self.absorb_q_192_fn,
            _ => return Err(LatentError::LatentShape),
        };
        if lw != LATENT_WIDTH || q_stride < d || out_stride < lw {
            return Err(LatentError::LatentShape);
        }
        if rows == 0 {
            return Ok(());
        }
        Self::row_blocks(
            rec,
            f,
            q,
            wk,
            out,
            rows,
            heads,
            lw / 32,
            &[q_stride as u64, out_stride as u64],
        );
        Ok(())
    }

    /// out [rows][heads][dv] bf16 = o_lat [rows][heads][lw] . wv.
    ///
    /// Upstream: `mla.zig:129  pub fn expandV`.
    ///
    /// # Errors
    /// [`LatentError::LatentShape`] for another width.
    #[allow(clippy::too_many_arguments)]
    pub fn expand_v(
        &self,
        rec: &SharedRecorder,
        ol: u64,
        wv: u64,
        out: u64,
        rows: usize,
        heads: usize,
        dv: usize,
        lw: usize,
    ) -> Result<(), LatentError> {
        let f = match dv {
            HEAD_WIDTH => self.expand_v_fn,
            WIDE_V => self.expand_v_256_fn,
            _ => return Err(LatentError::LatentShape),
        };
        if lw != LATENT_WIDTH {
            return Err(LatentError::LatentShape);
        }
        if rows == 0 {
            return Ok(());
        }
        Self::row_blocks(rec, f, ol, wv, out, rows, heads, dv / 16, &[]);
        Ok(())
    }

    /// The GPT-J rope at device i32 pos + r, fp32 inv_freq [32], cos and sin
    /// times `scale`.
    ///
    /// Upstream: `mla.zig:140  pub fn rope`.
    ///
    /// # Errors
    /// None for the host slice.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        rec: &SharedRecorder,
        v: RopeRows,
        rows: usize,
        heads: usize,
        pos: u64,
        inv_freq: u64,
        scale: f32,
    ) -> Result<(), LatentError> {
        if rows == 0 || heads == 0 {
            return Ok(());
        }
        let mut a = Args::new();
        a.add64(v.x)
            .add_i64(v.x_row as i64)
            .add_i64(v.x_head as i64)
            .add64(v.out)
            .add_i64(v.o_row as i64)
            .add_i64(v.o_head as i64)
            .add64(pos)
            .add64(inv_freq)
            .add_f32(scale);
        rec.borrow_mut().record(
            self.rope_fn.id,
            [rows as u32, heads as u32, 1],
            (ROPE_WIDTH / 2) as u32,
            0,
            a.values(),
        );
        Ok(())
    }

    /// The chunk tiles with roped keys.
    ///
    /// Upstream: `mla.zig:149  pub fn chunks`.
    ///
    /// # Errors
    /// None for the host slice.
    #[allow(clippy::too_many_arguments)]
    pub fn chunks(
        &self,
        rec: &SharedRecorder,
        qa: u64,
        cache: u64,
        pos: u64,
        p: Partials,
        rows: usize,
        heads: usize,
        nch: usize,
        scale: f32,
    ) -> Result<(), LatentError> {
        self.chunks_on(rec, qa, cache, pos, On::default(), p, rows, heads, nch, scale)
    }

    /// GLM's chunk tiles: keys on 512-row pages (pt 0: in order) or each
    /// row's `counts` of `tokens`.
    ///
    /// Upstream: `mla.zig:153  pub fn chunksOn`.
    ///
    /// # Errors
    /// None for the host slice.
    #[allow(clippy::too_many_arguments)]
    pub fn chunks_on(
        &self,
        rec: &SharedRecorder,
        qa: u64,
        cache: u64,
        pos: u64,
        on: On,
        p: Partials,
        rows: usize,
        heads: usize,
        nch: usize,
        scale: f32,
    ) -> Result<(), LatentError> {
        if rows == 0 || nch == 0 {
            return Ok(());
        }
        let mut a = Args::new();
        a.add64(qa)
            .add64(cache)
            .add64(pos)
            .add64(on.tokens)
            .add64(on.counts)
            .add64(p.po)
            .add64(p.pm)
            .add64(p.pl)
            .add_i64(rows as i64)
            .add_i64(heads as i64)
            .add_i64(on.w as i64)
            .add_f32(scale)
            .add_i32(i32::from(on.sparse))
            .add64(on.pt)
            .add_i64(on.ps as i64);
        rec.borrow_mut().record(
            self.chunks_fn.id,
            [rows as u32, cdiv(heads, HEADS_TILE), nch as u32],
            256,
            chunks_smem(HEADS_TILE as u32),
            a.values(),
        );
        Ok(())
    }

    /// The chunk tiles over a split cache.
    ///
    /// Upstream: `mla.zig:165  pub fn chunksSplit`.
    ///
    /// # Errors
    /// `SplitRank` for an out-of-range rank.
    #[allow(clippy::too_many_arguments)]
    pub fn chunks_split(
        &self,
        rec: &SharedRecorder,
        qa: u64,
        cache: u64,
        pos: u64,
        p: Partials,
        rows: usize,
        heads: usize,
        nch: usize,
        scale: f32,
        world: usize,
        rank: usize,
    ) -> Result<(), MlaError> {
        if nch == 0 || rows == 0 {
            return Ok(());
        }
        if world == 0 || rank >= world {
            return Err(MlaError::SplitRank);
        }
        let mut a = Args::new();
        a.add64(qa)
            .add64(cache)
            .add64(pos)
            .add64(p.po)
            .add64(p.pm)
            .add64(p.pl)
            .add_i64(rows as i64)
            .add_i64(heads as i64)
            .add_f32(scale)
            .add_i32(world as i32)
            .add_i32(rank as i32);
        rec.borrow_mut().record(
            self.chunks_split_fn.id,
            [rows as u32, cdiv(heads, HEADS_TILE), nch as u32],
            256,
            chunks_smem(HEADS_TILE as u32),
            a.values(),
        );
        Ok(())
    }

    /// `nch` chunks' partials merged into one chunk's (o, m, l in fp32).
    ///
    /// Upstream: `mla.zig:178  pub fn mergePart`.
    ///
    /// # Errors
    /// None for the host slice.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_part(
        &self,
        rec: &SharedRecorder,
        p: Partials,
        out: Partials,
        rows: usize,
        heads: usize,
        nch: usize,
    ) -> Result<(), LatentError> {
        if rows == 0 {
            return Ok(());
        }
        let mut a = Args::new();
        a.add64(p.po)
            .add64(p.pm)
            .add64(p.pl)
            .add64(out.po)
            .add64(out.pm)
            .add64(out.pl)
            .add_i64(rows as i64)
            .add_i64(heads as i64)
            .add_i32(nch as i32);
        rec.borrow_mut().record(
            self.merge_part_fn.id,
            [rows as u32, heads as u32, 1],
            128,
            0,
            a.values(),
        );
        Ok(())
    }

    /// nch chunks' partials merged with fp32 sinks into bf16 output.
    ///
    /// Upstream: `mla.zig:188  pub fn mergeSink`.
    ///
    /// # Errors
    /// None for the host slice.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_sink(
        &self,
        rec: &SharedRecorder,
        p: Partials,
        sinks: u64,
        out: u64,
        rows: usize,
        heads: usize,
        nch: usize,
    ) -> Result<(), LatentError> {
        if rows == 0 || heads == 0 {
            return Ok(());
        }
        let mut a = Args::new();
        a.add64(p.po)
            .add64(p.pm)
            .add64(p.pl)
            .add64(sinks)
            .add64(out)
            .add_i64(rows as i64)
            .add_i64(heads as i64)
            .add_i32(nch as i32);
        rec.borrow_mut().record(
            self.merge_sink_fn.id,
            [rows as u32, heads as u32, 1],
            128,
            0,
            a.values(),
        );
        Ok(())
    }

    /// The head-wise output gate, in place.
    ///
    /// Upstream: `mla.zig:201  pub fn gate`.
    ///
    /// # Errors
    /// `GateShape` for a bad dv or gs.
    #[allow(clippy::too_many_arguments)]
    pub fn gate(
        &self,
        rec: &SharedRecorder,
        o: u64,
        g: u64,
        gs: usize,
        rows: usize,
        heads: usize,
        dv: usize,
    ) -> Result<(), MlaError> {
        if dv == 0 || dv > 1024 || gs < heads {
            return Err(MlaError::GateShape);
        }
        if rows == 0 || heads == 0 {
            return Ok(());
        }
        let mut a = Args::new();
        a.add64(o)
            .add_i64(heads as i64)
            .add64(g)
            .add_i64(gs as i64);
        rec.borrow_mut().record(
            self.gate_fn.id,
            [rows as u32, heads as u32, 1],
            dv as u32,
            0,
            a.values(),
        );
        Ok(())
    }
}

/// The split/rank and gate refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlaError {
    SplitRank,
    GateShape,
}

impl std::fmt::Display for MlaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MlaError::SplitRank => "SplitRank",
            MlaError::GateShape => "GateShape",
        })
    }
}

impl std::error::Error for MlaError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda/mla.zig:214  test "mla: the roped chunk tiles fit the 99 KiB a GB10 block may take, and other widths are refused"`.
    #[test]
    fn mla_the_roped_chunk_tiles_fit_the_99_kib_a_gb10_block_may_take_and_other_widths_are_refused() {
        assert_eq!(93_568, chunks_smem(HEADS_TILE as u32));
        assert!(chunks_smem(HEADS_TILE as u32) <= 99 * 1024);
        for x in [
            [512usize, 128, 128, 64],
            [512, 192, 128, 64],
            [512, 128, 256, 64],
            [512, 192, 256, 64],
        ] {
            geometry(x[0], x[1], x[2], x[3]).unwrap();
        }
        for x in [
            [256usize, 128, 128, 64],
            [512, 160, 128, 64],
            [512, 128, 192, 64],
            [512, 128, 512, 64],
            [512, 128, 128, 32],
        ] {
            assert_eq!(
                Err(MlaGeometry),
                geometry(x[0], x[1], x[2], x[3])
            );
        }
    }

    /// Mirrors `cuda/mla.zig:223  test "mla: ropeFreqs is theta^(-2i / 64) within an fp32 ulp at i = 1 and 31, against float64's exp and log"`.
    #[test]
    fn mla_rope_freqs_is_theta_2i_64_within_an_fp32_ulp() {
        let f = rope_freqs(6e6);
        for i in [1usize, 31] {
            let want = (-((2 * i) as f64) / 64.0 * 6e6f64.ln()).exp();
            assert!((f64::from(f[i]) - want).abs() <= want * 2f64.powi(-23));
        }
    }
}
