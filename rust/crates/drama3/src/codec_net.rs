//! The codec's host weight-layout types and decoder buffer plan for both
//! backends.
//!
//! Port of the host-testable slice of `zig/src/families/drama3/codec_net.zig`
//! (472 lines): the codec weight structs and `Decoder.alloc`/`stages`, the
//! carried-buffer plan a reset walks. The generic `r`-bound decode/encode
//! schedules and the backend uploader (`Weights.load`) stay device-bound
//! gaps.

pub const SAMPLES_PER_FRAME: usize = 2048;
pub const SAMPLE_RATE: usize = 44100;
pub const D: usize = 1024;
const DILATIONS: [usize; 3] = [1, 3, 9];

/// A causal convolution's input buffer: `margin` carried rows, then a
/// chunk's rows, `cols` floats a row (codec_net.zig:9 `Stage`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stage {
    pub buf: u64,
    pub margin: usize,
    pub cols: usize,
}

/// One codec transformer layer's device addresses (codec_net.zig:11
/// `TfLayer`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TfLayer {
    pub attn_norm: u64,
    pub wqkv: u64,
    pub wo: u64,
    pub ffn_norm: u64,
    pub w13: u64,
    pub w2: u64,
    pub g_attn: u64,
    pub g_ffn: u64,
}

/// A codec transformer's layers and final norm (codec_net.zig:23 `Tf`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tf {
    pub layers: Vec<TfLayer>,
    pub norm: u64,
}

/// A ConvNeXt block's addresses (codec_net.zig:24 `ConvNext`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConvNext {
    pub dw: u64,
    pub dw_b: u64,
    pub ln_w: u64,
    pub ln_b: u64,
    pub pw1: u64,
    pub pw1_b: u64,
    pub pw2: u64,
    pub pw2_b: u64,
    pub gamma: u64,
}

/// A residual unit's addresses (codec_net.zig:35 `Ru`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ru {
    pub a1: u64,
    pub c7: u64,
    pub c7_b: u64,
    pub a2: u64,
    pub c1: u64,
    pub c1_b: u64,
}

/// One decoder block's addresses and geometry (codec_net.zig:36
/// `DecBlock`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecBlock {
    pub alpha: u64,
    pub wa: u64,
    pub wb: u64,
    pub b: u64,
    pub ru: [Ru; 3],
    pub cin: usize,
    pub cout: usize,
    pub s: usize,
}

/// One encoder block's addresses and geometry (codec_net.zig:37
/// `EncBlock`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncBlock {
    pub ru: [Ru; 3],
    pub alpha: u64,
    pub wa: u64,
    pub wb: u64,
    pub b: u64,
    pub cin: usize,
    pub dim: usize,
    pub s: usize,
    pub tf: Option<Tf>,
}

/// Diagnostics: a device fp32 tensor `[rows, cols]` by its codec.pth name
/// (codec_net.zig:48 `Probe`).
pub struct Probe {
    pub ctx: u64,
    pub f: fn(ctx: u64, name: &str, ptr: u64, rows: usize, cols: usize) -> Result<(), String>,
}

/// A codec pass's caps (codec_net.zig:53 `Options`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub max_chunk: usize,
    pub ring: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            max_chunk: 32,
            ring: 512,
        }
    }
}

/// Every codec weight as a device address, each uploaded by the backend in
/// the order read (codec_net.zig:58 `Weights`). `load` stays a device-bound
/// gap; the host-side layout fields and `deinit` semantics are kept.
#[derive(Clone, Debug, Default)]
pub struct Weights {
    pub host_layers: Vec<Vec<TfLayer>>,
    pub bytes: usize,
    pub vq_table: u64,
    pub vq_cbn: u64,
    pub vq_in_w: u64,
    pub vq_in_b: u64,
    pub post: Tf,
    pub pre: Tf,
    pub up_wa: [u64; 2],
    pub up_b: [u64; 2],
    pub up_cn: [ConvNext; 2],
    pub down_w: [u64; 2],
    pub down_b: [u64; 2],
    pub down_cn: [ConvNext; 2],
    pub conv0: u64,
    pub conv0_b: u64,
    pub dec: [DecBlock; 4],
    pub final_alpha: u64,
    pub final_: u64,
    pub final_b: u64,
    pub enc_conv0: u64,
    pub enc_conv0_b: u64,
    pub enc: [EncBlock; 4],
    pub enc_final_alpha: u64,
    pub enc_final: u64,
    pub enc_final_b: u64,
}

/// The backend's device allocator (codec_net.zig:214 `a.alloc(bytes)`).
pub trait DeviceAlloc {
    type Error;
    fn alloc(&mut self, bytes: usize) -> Result<u64, Self::Error>;
}

/// A decoding stream's buffers: the post transformer's rings, every causal
/// stage's carried rows, the scratch (codec_net.zig:211 `Decoder`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decoder {
    /// Frames decoded since reset.
    pub pos: usize,
    /// Post transformer ring caches `[ring, 1024]`.
    pub kv: [[u64; 2]; 8],
    pub st_up: [Stage; 2],
    pub st_conv0: Stage,
    pub st_tconv: [Stage; 4],
    pub st_ru: [[Stage; 3]; 4],
    pub st_final: Stage,
    /// Activations, max rows x cols a chunk.
    pub scratch: [u64; 4],
    pub scratch_floats: usize,
    pub carry_tmp: u64,
}

fn stage<A: DeviceAlloc>(
    a: &mut A,
    margin: usize,
    cols: usize,
    rows: usize,
) -> Result<Stage, A::Error> {
    Ok(Stage {
        buf: a.alloc((margin + rows) * cols * 4)?,
        margin,
        cols,
    })
}

impl Decoder {
    /// The buffers for chunks of up to `o.max_chunk` frames, each from the
    /// backend's `a.alloc(bytes)` (codec_net.zig:225 `Decoder.alloc`).
    ///
    /// # Errors
    /// The backend allocator's error.
    pub fn alloc<A: DeviceAlloc>(w: &Weights, o: Options, a: &mut A) -> Result<Decoder, A::Error> {
        let mut s = Decoder::default();
        let fr = o.max_chunk;
        for slot in &mut s.kv {
            *slot = [a.alloc(o.ring * D * 4)?, a.alloc(o.ring * D * 4)?];
        }
        for (i, slot) in s.st_up.iter_mut().enumerate() {
            *slot = stage(a, 6, D, fr * (2usize << i))?;
        }
        s.st_conv0 = stage(a, 6, D, fr * 4)?;
        let mut rows = fr * 4;
        for bi in 0..4 {
            let b = w.dec[bi];
            s.st_tconv[bi] = stage(a, 1, b.cin, rows)?;
            rows *= b.s;
            for r in 0..3 {
                s.st_ru[bi][r] = stage(a, 6 * DILATIONS[r], b.cout, rows)?;
            }
        }
        s.st_final = stage(a, 6, 96, rows)?;
        // the largest activation of a chunk: 2048 rows x 96 a frame (and
        // 4 x 4096 for ConvNeXt, 6144 for qkv)
        s.scratch_floats = fr * 2048 * 96;
        for b in &mut s.scratch {
            *b = a.alloc(s.scratch_floats * 4)?;
        }
        s.carry_tmp = a.alloc(54 * 1536 * 4 + 6 * D * 4)?;
        Ok(s)
    }

    /// Every stage with carried rows, which a reset zeroes (codec_net.zig:263
    /// `stages`).
    pub fn stages(&self) -> [Stage; 20] {
        let mut out = [Stage::default(); 20];
        let head = [self.st_up[0], self.st_up[1], self.st_conv0, self.st_final];
        out[0..4].copy_from_slice(&head);
        out[4..8].copy_from_slice(&self.st_tconv);
        for (i, row) in self.st_ru.iter().enumerate() {
            out[8 + 3 * i..][..3].copy_from_slice(row);
        }
        out
    }
}

/// The row's address inside a stage (codec_net.zig:273 `rowsAt`).
pub fn rows_at(st: Stage, row: usize) -> u64 {
    st.buf + (row * st.cols * 4) as u64
}

/// The kernel/clip binding the decode and encode schedules call (upstream
/// `codec_net.zig:278-447`'s `r: anytype` and `e: anytype`). Upstream passes
/// two separate bindings to `encode`; this host port combines them into one
/// trait so a single recording binding can serve both roles.
pub trait Backend {
    type Error;

    #[allow(clippy::too_many_arguments)]
    fn sgemm(
        &mut self,
        w: u64,
        o: usize,
        cin: usize,
        x: u64,
        ldx: usize,
        y: u64,
        ldy: usize,
        t: usize,
        beta: f32,
    ) -> Result<(), Self::Error>;
    fn bias(
        &mut self,
        y: u64,
        b: u64,
        rows: usize,
        n: usize,
        tanh: bool,
    ) -> Result<(), Self::Error>;
    fn snake(
        &mut self,
        x: u64,
        y: u64,
        rows: usize,
        cols: usize,
        alpha: u64,
    ) -> Result<(), Self::Error>;
    fn copy(&mut self, src: u64, dst: u64, n: usize) -> Result<(), Self::Error>;
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        st: Stage,
        rows: usize,
        taps: u64,
        kk: usize,
        dil: usize,
        o: usize,
        out: u64,
        b: u64,
        tanh: bool,
    ) -> Result<(), Self::Error>;
    fn rmsnorm(&mut self, x: u64, w: u64, y: u64, rows: usize) -> Result<(), Self::Error>;
    fn add_gamma(
        &mut self,
        x: u64,
        y: u64,
        gamma: u64,
        rows: usize,
        n: usize,
    ) -> Result<(), Self::Error>;
    fn rope_kv(
        &mut self,
        qkv: u64,
        cache: [u64; 2],
        pos0: usize,
        ring: usize,
        rows: usize,
    ) -> Result<(), Self::Error>;
    #[allow(clippy::too_many_arguments)]
    fn attn(
        &mut self,
        qkv: u64,
        cache: [u64; 2],
        out: u64,
        pos0: usize,
        window: usize,
        ring: usize,
        rows: usize,
    ) -> Result<(), Self::Error>;
    fn silu_mul(&mut self, x: u64, y: u64, rows: usize) -> Result<(), Self::Error>;
    fn dwconv7(
        &mut self,
        src: u64,
        dw: u64,
        dw_b: u64,
        out: u64,
        rows: usize,
    ) -> Result<(), Self::Error>;
    fn layernorm(&mut self, x: u64, w: u64, b: u64, y: u64, rows: usize)
    -> Result<(), Self::Error>;
    fn gelu(&mut self, x: u64, n: usize) -> Result<(), Self::Error>;
    fn vq_gather(&mut self, frames: u64, table: u64, out: u64, n: usize)
    -> Result<(), Self::Error>;
    fn vq_encode(
        &mut self,
        x: u64,
        w: &Weights,
        codes_out: u64,
        nf: usize,
    ) -> Result<(), Self::Error>;
    // the clip's buffers (upstream `e: anytype`'s stage/kv/codes/probe)
    fn stage(&mut self, buf: u64, margin: usize, cols: usize) -> Result<Stage, Self::Error>;
    fn kv(&mut self, layers: usize, rows: usize) -> Result<Vec<[u64; 2]>, Self::Error>;
    fn codes(&mut self, nf: usize) -> Result<u64, Self::Error>;
    fn probe(&mut self, name: &str, ptr: u64, rows: usize, cols: usize) -> Result<(), Self::Error>;
    /// The caller-provided scratch address (`r.tmp`, set before schedules run).
    fn tmp(&self) -> u64;
}

/// The chunk's input into the stage (snake applied when alpha != 0), after
/// its carried rows (codec_net.zig:278 `stageIn`).
pub fn stage_in<B: Backend + ?Sized>(
    r: &mut B,
    st: Stage,
    src: u64,
    rows: usize,
    alpha: u64,
) -> Result<(), B::Error> {
    r.snake(src, rows_at(st, st.margin), rows, st.cols, alpha)
}

/// The chunk's last `margin` rows become the next chunk's carried rows,
/// through `r.tmp` (codec_net.zig:283 `carry`).
fn carry<B: Backend + ?Sized>(r: &mut B, st: Stage, rows: usize) -> Result<(), B::Error> {
    if st.margin == 0 {
        return Ok(());
    }
    let n = st.margin * st.cols;
    let tmp = r.tmp();
    r.copy(rows_at(st, rows), tmp, n)?;
    r.copy(tmp, st.buf, n)
}

/// A window-limited causal transformer over x [rows, 1024] (in place) at
/// positions pos0.., caches kv (ring rows) (codec_net.zig:291 `transformer`).
#[allow(clippy::too_many_arguments)]
pub fn transformer<B: Backend + ?Sized>(
    r: &mut B,
    t: &Tf,
    x: u64,
    rows: usize,
    pos0: usize,
    window: usize,
    kv: &[[u64; 2]],
    ring: usize,
    sc: [u64; 3],
) -> Result<(), B::Error> {
    for (li, ly) in t.layers.iter().enumerate() {
        r.rmsnorm(x, ly.attn_norm, sc[0], rows)?;
        r.sgemm(ly.wqkv, 3 * D, D, sc[0], D, sc[1], 3 * D, rows, 0.0)?;
        r.rope_kv(sc[1], kv[li], pos0, ring, rows)?;
        r.attn(sc[1], kv[li], sc[0], pos0, window, ring, rows)?;
        r.sgemm(ly.wo, D, D, sc[0], D, sc[2], D, rows, 0.0)?;
        r.add_gamma(x, sc[2], ly.g_attn, rows, D)?;
        r.rmsnorm(x, ly.ffn_norm, sc[0], rows)?;
        r.sgemm(ly.w13, 6 * D, D, sc[0], D, sc[1], 6 * D, rows, 0.0)?;
        r.silu_mul(sc[1], sc[2], rows)?;
        r.sgemm(ly.w2, D, 3 * D, sc[2], 3 * D, sc[0], D, rows, 0.0)?;
        r.add_gamma(x, sc[0], ly.g_ffn, rows, D)?;
    }
    r.rmsnorm(x, t.norm, x, rows)
}

/// ConvNeXt block over x [rows, 1024] in place, its causal depthwise conv
/// from stage st (carried) (codec_net.zig:319 `convnext`).
pub fn convnext<B: Backend + ?Sized>(
    r: &mut B,
    cn: &ConvNext,
    st: Stage,
    x: u64,
    rows: usize,
    sc: [u64; 2],
) -> Result<(), B::Error> {
    stage_in(r, st, x, rows, 0)?;
    r.dwconv7(st.buf, cn.dw, cn.dw_b, sc[0], rows)?;
    r.layernorm(sc[0], cn.ln_w, cn.ln_b, sc[0], rows)?;
    r.sgemm(cn.pw1, 4 * D, D, sc[0], D, sc[1], 4 * D, rows, 0.0)?;
    r.bias(sc[1], cn.pw1_b, rows, 4 * D, false)?;
    r.gelu(sc[1], rows * 4 * D)?;
    r.sgemm(cn.pw2, D, 4 * D, sc[1], 4 * D, sc[0], D, rows, 0.0)?;
    r.bias(sc[0], cn.pw2_b, rows, D, false)?;
    r.add_gamma(x, sc[0], cn.gamma, rows, D)?;
    carry(r, st, rows)
}

/// A residual unit on x [rows, C] in place:
/// x += conv1(snake(conv7_dil(snake(x)))) (codec_net.zig:333 `residualUnit`).
#[allow(clippy::too_many_arguments)]
pub fn residual_unit<B: Backend + ?Sized>(
    r: &mut B,
    u: &Ru,
    st: Stage,
    dil: usize,
    x: u64,
    rows: usize,
    sc: [u64; 2],
) -> Result<(), B::Error> {
    let c = st.cols;
    stage_in(r, st, x, rows, u.a1)?;
    r.conv(st, rows, u.c7, 7, dil, c, sc[0], u.c7_b, false)?;
    carry(r, st, rows)?;
    r.snake(sc[0], sc[1], rows, c, u.a2)?;
    r.sgemm(u.c1, c, c, sc[1], c, sc[0], c, rows, 0.0)?;
    r.bias(sc[0], u.c1_b, rows, c, false)?;
    r.add_gamma(x, sc[0], 0, rows, c)
}

/// Decode `nf` frames (device int32 rows [nf, 11], codes in columns 1..10)
/// into nf * 2048 fp32 samples at `audio` (codec_net.zig:345 `decode`).
pub fn decode<B: Backend + ?Sized>(
    r: &mut B,
    w: &Weights,
    s: &mut Decoder,
    o: Options,
    frames: u64,
    nf: usize,
    audio: u64,
) -> Result<(), B::Error> {
    let mut done: usize = 0;
    while done < nf {
        let n = o.max_chunk.min(nf - done);
        decode_chunk(
            r,
            w,
            s,
            o.ring,
            frames + (done * 11 * 4) as u64,
            n,
            audio + (done * SAMPLES_PER_FRAME * 4) as u64,
        )?;
        done += n;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_chunk<B: Backend + ?Sized>(
    r: &mut B,
    w: &Weights,
    s: &mut Decoder,
    ring: usize,
    frames: u64,
    n: usize,
    audio: u64,
) -> Result<(), B::Error> {
    let sc = s.scratch;
    let x = sc[3];
    // codes -> z [n, 1024]
    r.vq_gather(frames, w.vq_table, x, n)?;
    transformer(
        r,
        &w.post,
        x,
        n,
        s.pos,
        128,
        &s.kv,
        ring,
        [sc[0], sc[1], sc[2]],
    )?;
    // upsample x2 x2 (transposed conv kernel = stride 2, then ConvNeXt)
    let mut rows = n;
    let mut cur = x;
    for i in 0..2 {
        let nxt = if cur == sc[3] { sc[2] } else { sc[3] };
        r.sgemm(w.up_wa[i], 2 * D, D, cur, D, nxt, 2 * D, rows, 0.0)?;
        r.bias(nxt, w.up_b[i], rows, 2 * D, false)?;
        rows *= 2;
        convnext(r, &w.up_cn[i], s.st_up[i], nxt, rows, [sc[0], sc[1]])?;
        cur = nxt;
    }
    // decoder: conv0 1024 -> 1536
    stage_in(r, s.st_conv0, cur, rows, 0)?;
    let y0 = if cur == sc[3] { sc[2] } else { sc[3] };
    r.conv(s.st_conv0, rows, w.conv0, 7, 1, 1536, y0, w.conv0_b, false)?;
    carry(r, s.st_conv0, rows)?;
    cur = y0;
    for bi in 0..4 {
        let b = &w.dec[bi];
        let st = s.st_tconv[bi];
        stage_in(r, st, cur, rows, b.alpha)?;
        let nxt = if cur == sc[3] { sc[2] } else { sc[3] };
        r.sgemm(
            b.wa,
            b.s * b.cout,
            b.cin,
            rows_at(st, 1),
            b.cin,
            nxt,
            b.s * b.cout,
            rows,
            0.0,
        )?;
        r.sgemm(
            b.wb,
            b.s * b.cout,
            b.cin,
            rows_at(st, 0),
            b.cin,
            nxt,
            b.s * b.cout,
            rows,
            1.0,
        )?;
        r.bias(nxt, b.b, rows, b.s * b.cout, false)?;
        carry(r, st, rows)?;
        rows *= b.s;
        cur = nxt;
        for i in 0..3 {
            residual_unit(
                r,
                &b.ru[i],
                s.st_ru[bi][i],
                DILATIONS[i],
                cur,
                rows,
                [sc[0], sc[1]],
            )?;
        }
    }
    stage_in(r, s.st_final, cur, rows, w.final_alpha)?;
    r.conv(s.st_final, rows, w.final_, 7, 1, 1, audio, w.final_b, true)?;
    carry(r, s.st_final, rows)?;
    s.pos += n;
    Ok(())
}

/// nf * 2048 samples at sc[0] through the encoder, downsampler,
/// pre-transformer and RVQ, into the binding's clip buffers
/// (codec_net.zig:397 `encode`).
pub fn encode<B: Backend + ?Sized>(
    r: &mut B,
    w: &Weights,
    sc: [u64; 4],
    stbuf: u64,
    nf: usize,
) -> Result<(), B::Error> {
    let mut rows = nf * SAMPLES_PER_FRAME;
    let mut st = r.stage(stbuf, 6, 1)?;
    stage_in(r, st, sc[0], rows, 0)?;
    r.conv(st, rows, w.enc_conv0, 7, 1, 64, sc[3], w.enc_conv0_b, false)?;
    let mut cur = sc[3];
    r.probe("enc.block0", cur, rows, 64)?;
    for (bi, b) in w.enc.iter().enumerate() {
        for (i, rule) in b.ru.iter().enumerate() {
            st = r.stage(stbuf, 6 * DILATIONS[i], b.cin)?;
            residual_unit(r, rule, st, DILATIONS[i], cur, rows, [sc[0], sc[1]])?;
        }
        st = r.stage(stbuf, b.s, b.cin)?;
        stage_in(r, st, cur, rows, b.alpha)?;
        let out_rows = rows / b.s;
        let nxt = if cur == sc[3] { sc[2] } else { sc[3] };
        // out[t] = Wa x[block t - 1] + Wb x[block t]: rows of s * cin floats
        r.sgemm(
            b.wb,
            b.dim,
            b.s * b.cin,
            rows_at(st, b.s),
            b.s * b.cin,
            nxt,
            b.dim,
            out_rows,
            0.0,
        )?;
        r.sgemm(
            b.wa,
            b.dim,
            b.s * b.cin,
            rows_at(st, 0),
            b.s * b.cin,
            nxt,
            b.dim,
            out_rows,
            1.0,
        )?;
        r.bias(nxt, b.b, out_rows, b.dim, false)?;
        rows = out_rows;
        cur = nxt;
        if let Some(t) = &b.tf {
            let kv = r.kv(t.layers.len(), rows)?;
            let third = if cur == sc[2] { sc[3] } else { sc[2] };
            transformer(r, t, cur, rows, 0, 512, &kv, rows, [sc[0], sc[1], third])?;
        }
        r.probe(&format!("enc.block{}", bi + 1), cur, rows, b.dim)?;
    }
    st = r.stage(stbuf, 2, D)?;
    stage_in(r, st, cur, rows, w.enc_final_alpha)?;
    let z = if cur == sc[3] { sc[2] } else { sc[3] };
    r.conv(st, rows, w.enc_final, 3, 1, D, z, w.enc_final_b, false)?;
    cur = z;
    r.probe("enc.block6", cur, rows, D)?;
    // the quantizer: downsample x2 x2 (kernel = stride 2, then ConvNeXt),
    // pre-transformer, RVQ
    for i in 0..2 {
        let nxt = if cur == sc[3] { sc[2] } else { sc[3] };
        r.sgemm(w.down_w[i], D, 2 * D, cur, 2 * D, nxt, D, rows / 2, 0.0)?;
        r.bias(nxt, w.down_b[i], rows / 2, D, false)?;
        rows /= 2;
        st = r.stage(stbuf, 6, D)?;
        convnext(r, &w.down_cn[i], st, nxt, rows, [sc[0], sc[1]])?;
        cur = nxt;
    }
    let kv = r.kv(8, rows)?;
    let third = if cur == sc[2] { sc[3] } else { sc[2] };
    transformer(
        r,
        &w.pre,
        cur,
        rows,
        0,
        128,
        &kv,
        rows,
        [sc[0], sc[1], third],
    )?;
    debug_assert_eq!(rows, nf);
    let codes = r.codes(nf)?;
    r.vq_encode(cur, w, codes, nf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `codec_net.zig:449`: a decoder's stages are its 20 carried
    /// buffers in reset order.
    #[test]
    fn a_decoders_stages_are_its_20_carried_buffers_in_reset_order() {
        let mut w = Weights::default();
        let strides = [8usize, 8, 4, 2];
        for (bi, b) in w.dec.iter_mut().enumerate() {
            b.cin = 1536usize >> bi;
            b.cout = b.cin / 2;
            b.s = strides[bi];
        }
        struct Bump {
            next: u64,
        }
        impl DeviceAlloc for Bump {
            type Error = ();
            fn alloc(&mut self, bytes: usize) -> Result<u64, ()> {
                let out = self.next;
                self.next += bytes as u64;
                Ok(out)
            }
        }
        let mut bump = Bump { next: 1 << 20 };
        let s = Decoder::alloc(
            &w,
            Options {
                max_chunk: 2,
                ring: 4,
            },
            &mut bump,
        )
        .unwrap();
        let all = s.stages();
        assert_eq!(s.st_final, all[3]);
        assert_eq!(s.st_tconv[3], all[7]);
        assert_eq!(s.st_ru[3][2], all[19]);
        // the last decoder block's residual stages: 2 frames x 4 x 8 x 8 x 4
        // x 2 rows of 96 floats after 54 carried
        assert_eq!(54, s.st_ru[3][2].margin);
        assert_eq!(96, s.st_ru[3][2].cols);
    }

    // ===== codec_net_test.zig recording binding and pinned schedules =====

    const PINNED_DECODE: &str = include_str!("../tests/fixtures/codec_decode_calls.txt");
    const PINNED_ENCODE: &str = include_str!("../tests/fixtures/codec_encode_calls.txt");

    #[derive(Clone)]
    struct Label {
        base: u64,
        size: u64,
        name: String,
    }

    fn align_up(v: u64, to: u64) -> u64 {
        v.div_ceil(to) * to
    }

    /// Upstream `codec_net_test.zig`'s `Rec`: a named address range binding
    /// writing one line per kernel or clip call.
    struct Rec {
        labels: Vec<Label>,
        out: String,
        next: u64,
        tmp: u64,
        kvs: usize,
    }

    impl Rec {
        fn new() -> Rec {
            Rec {
                labels: Vec::new(),
                out: String::new(),
                next: 1 << 20,
                tmp: 0,
                kvs: 0,
            }
        }

        fn named(&mut self, bytes: usize, name: &str) -> Result<u64, ()> {
            let base = self.next;
            let size = bytes.max(16) as u64;
            self.next += align_up(size, 256);
            self.labels.push(Label {
                base,
                size,
                name: name.to_string(),
            });
            Ok(base)
        }

        fn rename(&mut self, base: u64, path: &str) -> Result<(), ()> {
            if let Some(l) = self.labels.iter_mut().find(|l| l.base == base) {
                l.name = path.to_string();
                return Ok(());
            }
            Err(())
        }

        fn addr(&self, a: u64) -> Result<String, ()> {
            if a == 0 {
                return Ok(" 0".to_string());
            }
            for l in &self.labels {
                if a >= l.base && a < l.base + l.size {
                    if a == l.base {
                        return Ok(format!(" {}", l.name));
                    }
                    return Ok(format!(" {}+{}", l.name, a - l.base));
                }
            }
            Err(())
        }

        fn log(&mut self, name: &str, args: &str) {
            self.out.push_str(name);
            self.out.push_str(args);
            self.out.push('\n');
        }

        fn n(v: impl std::fmt::Display) -> String {
            format!(" {v}")
        }

        fn b(v: bool) -> String {
            format!(" {}", if v { "true" } else { "false" })
        }
    }

    impl DeviceAlloc for Rec {
        type Error = ();
        fn alloc(&mut self, bytes: usize) -> Result<u64, ()> {
            self.named(bytes, "?")
        }
    }

    impl Backend for Rec {
        type Error = ();
        fn sgemm(
            &mut self,
            w: u64,
            o: usize,
            cin: usize,
            x: u64,
            ldx: usize,
            y: u64,
            ldy: usize,
            t: usize,
            beta: f32,
        ) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}{}{}{}{}{}",
                self.addr(w)?,
                Self::n(o),
                Self::n(cin),
                self.addr(x)?,
                Self::n(ldx),
                self.addr(y)?,
                Self::n(ldy),
                Self::n(t),
                Self::n(beta)
            );
            self.log("sgemm", &s);
            Ok(())
        }
        fn bias(&mut self, y: u64, b: u64, rows: usize, n: usize, tanh: bool) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}{}",
                self.addr(y)?,
                self.addr(b)?,
                Self::n(rows),
                Self::n(n),
                Self::b(tanh)
            );
            self.log("bias", &s);
            Ok(())
        }
        fn snake(
            &mut self,
            x: u64,
            y: u64,
            rows: usize,
            cols: usize,
            alpha: u64,
        ) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}{}",
                self.addr(x)?,
                self.addr(y)?,
                Self::n(rows),
                Self::n(cols),
                self.addr(alpha)?
            );
            self.log("snake", &s);
            Ok(())
        }
        fn copy(&mut self, src: u64, dst: u64, n: usize) -> Result<(), ()> {
            let s = format!("{}{}{}", self.addr(src)?, self.addr(dst)?, Self::n(n));
            self.log("copy", &s);
            Ok(())
        }
        #[allow(clippy::too_many_arguments)]
        fn conv(
            &mut self,
            st: Stage,
            rows: usize,
            taps: u64,
            kk: usize,
            dil: usize,
            o: usize,
            out: u64,
            b: u64,
            tanh: bool,
        ) -> Result<(), ()> {
            let s = format!(
                "{}/{}/{}{}{}{}{}{}{}{}{}",
                self.addr(st.buf)?,
                st.margin,
                st.cols,
                Self::n(rows),
                self.addr(taps)?,
                Self::n(kk),
                Self::n(dil),
                Self::n(o),
                self.addr(out)?,
                self.addr(b)?,
                Self::b(tanh)
            );
            self.log("conv", &s);
            Ok(())
        }
        fn rmsnorm(&mut self, x: u64, w: u64, y: u64, rows: usize) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}",
                self.addr(x)?,
                self.addr(w)?,
                self.addr(y)?,
                Self::n(rows)
            );
            self.log("rmsnorm", &s);
            Ok(())
        }
        fn add_gamma(
            &mut self,
            x: u64,
            y: u64,
            gamma: u64,
            rows: usize,
            n: usize,
        ) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}{}",
                self.addr(x)?,
                self.addr(y)?,
                self.addr(gamma)?,
                Self::n(rows),
                Self::n(n)
            );
            self.log("addGamma", &s);
            Ok(())
        }
        fn rope_kv(
            &mut self,
            qkv: u64,
            cache: [u64; 2],
            pos0: usize,
            ring: usize,
            rows: usize,
        ) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}{}{}",
                self.addr(qkv)?,
                self.addr(cache[0])?,
                self.addr(cache[1])?,
                Self::n(pos0),
                Self::n(ring),
                Self::n(rows)
            );
            self.log("ropeKv", &s);
            Ok(())
        }
        #[allow(clippy::too_many_arguments)]
        fn attn(
            &mut self,
            qkv: u64,
            cache: [u64; 2],
            out: u64,
            pos0: usize,
            window: usize,
            ring: usize,
            rows: usize,
        ) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}{}{}{}{}",
                self.addr(qkv)?,
                self.addr(cache[0])?,
                self.addr(cache[1])?,
                self.addr(out)?,
                Self::n(pos0),
                Self::n(window),
                Self::n(ring),
                Self::n(rows)
            );
            self.log("attn", &s);
            Ok(())
        }
        fn silu_mul(&mut self, x: u64, y: u64, rows: usize) -> Result<(), ()> {
            let s = format!("{}{}{}", self.addr(x)?, self.addr(y)?, Self::n(rows));
            self.log("siluMul", &s);
            Ok(())
        }
        fn dwconv7(
            &mut self,
            src: u64,
            dw: u64,
            dw_b: u64,
            out: u64,
            rows: usize,
        ) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}{}",
                self.addr(src)?,
                self.addr(dw)?,
                self.addr(dw_b)?,
                self.addr(out)?,
                Self::n(rows)
            );
            self.log("dwconv7", &s);
            Ok(())
        }
        fn layernorm(&mut self, x: u64, w: u64, b: u64, y: u64, rows: usize) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}{}",
                self.addr(x)?,
                self.addr(w)?,
                self.addr(b)?,
                self.addr(y)?,
                Self::n(rows)
            );
            self.log("layernorm", &s);
            Ok(())
        }
        fn gelu(&mut self, x: u64, n: usize) -> Result<(), ()> {
            let s = format!("{}{}", self.addr(x)?, Self::n(n));
            self.log("gelu", &s);
            Ok(())
        }
        fn vq_gather(&mut self, frames: u64, table: u64, out: u64, n: usize) -> Result<(), ()> {
            let s = format!(
                "{}{}{}{}",
                self.addr(frames)?,
                self.addr(table)?,
                self.addr(out)?,
                Self::n(n)
            );
            self.log("vqGather", &s);
            Ok(())
        }
        fn vq_encode(&mut self, x: u64, _w: &Weights, codes_out: u64, nf: usize) -> Result<(), ()> {
            let s = format!(
                "{} w{}{}",
                self.addr(x)?,
                self.addr(codes_out)?,
                Self::n(nf)
            );
            self.log("vqEncode", &s);
            Ok(())
        }
        fn stage(&mut self, buf: u64, margin: usize, cols: usize) -> Result<Stage, ()> {
            let s = format!("{}{}{}", self.addr(buf)?, Self::n(margin), Self::n(cols));
            self.log("stage", &s);
            Ok(Stage { buf, margin, cols })
        }
        fn kv(&mut self, layers: usize, rows: usize) -> Result<Vec<[u64; 2]>, ()> {
            let kvn = self.kvs;
            let mut out = Vec::with_capacity(layers);
            for l in 0..layers {
                let k = self.named(rows * D * 4, &format!("kv{kvn}.{l}.k"))?;
                let v = self.named(rows * D * 4, &format!("kv{kvn}.{l}.v"))?;
                out.push([k, v]);
            }
            self.kvs += 1;
            self.log("kv", &format!("{}{}", Self::n(layers), Self::n(rows)));
            Ok(out)
        }
        fn codes(&mut self, nf: usize) -> Result<u64, ()> {
            let p = self.named(nf * 10 * 4, "codes")?;
            self.log("codes", &Self::n(nf));
            Ok(p)
        }
        fn probe(&mut self, name: &str, ptr: u64, rows: usize, cols: usize) -> Result<(), ()> {
            let s = format!(
                " {}{}{}{}",
                name,
                self.addr(ptr)?,
                Self::n(rows),
                Self::n(cols)
            );
            self.log("probe", &s);
            Ok(())
        }
        fn tmp(&self) -> u64 {
            self.tmp
        }
    }

    fn named_layer(r: &mut Rec, path: &str) -> Result<TfLayer, ()> {
        Ok(TfLayer {
            attn_norm: r.named(16, &format!("{path}.attn_norm"))?,
            wqkv: r.named(16, &format!("{path}.wqkv"))?,
            wo: r.named(16, &format!("{path}.wo"))?,
            ffn_norm: r.named(16, &format!("{path}.ffn_norm"))?,
            w13: r.named(16, &format!("{path}.w13"))?,
            w2: r.named(16, &format!("{path}.w2"))?,
            g_attn: r.named(16, &format!("{path}.g_attn"))?,
            g_ffn: r.named(16, &format!("{path}.g_ffn"))?,
        })
    }

    fn named_tf(r: &mut Rec, prefix: &str, layers: usize) -> Result<Tf, ()> {
        let mut list = Vec::with_capacity(layers);
        for i in 0..layers {
            list.push(named_layer(r, &format!("{prefix}.layers.{i}"))?);
        }
        let norm = r.named(16, &format!("{prefix}.norm"))?;
        Ok(Tf { layers: list, norm })
    }

    fn named_convnext(r: &mut Rec, path: &str) -> Result<ConvNext, ()> {
        Ok(ConvNext {
            dw: r.named(16, &format!("{path}.dw"))?,
            dw_b: r.named(16, &format!("{path}.dw_b"))?,
            ln_w: r.named(16, &format!("{path}.ln_w"))?,
            ln_b: r.named(16, &format!("{path}.ln_b"))?,
            pw1: r.named(16, &format!("{path}.pw1"))?,
            pw1_b: r.named(16, &format!("{path}.pw1_b"))?,
            pw2: r.named(16, &format!("{path}.pw2"))?,
            pw2_b: r.named(16, &format!("{path}.pw2_b"))?,
            gamma: r.named(16, &format!("{path}.gamma"))?,
        })
    }

    fn named_ru(r: &mut Rec, path: &str) -> Result<Ru, ()> {
        Ok(Ru {
            a1: r.named(16, &format!("{path}.a1"))?,
            c7: r.named(16, &format!("{path}.c7"))?,
            c7_b: r.named(16, &format!("{path}.c7_b"))?,
            a2: r.named(16, &format!("{path}.a2"))?,
            c1: r.named(16, &format!("{path}.c1"))?,
            c1_b: r.named(16, &format!("{path}.c1_b"))?,
        })
    }

    /// Weights shaped as Weights::load shapes them, each tensor named
    /// (codec_net_test.zig `weights` + `nameTree`).
    fn weights(r: &mut Rec) -> Result<Weights, ()> {
        let mut w = Weights {
            host_layers: Vec::new(),
            ..Weights::default()
        };
        w.vq_table = r.named(16, "vq_table")?;
        w.vq_cbn = r.named(16, "vq_cbn")?;
        w.vq_in_w = r.named(16, "vq_in_w")?;
        w.vq_in_b = r.named(16, "vq_in_b")?;
        w.post = named_tf(r, "post", 8)?;
        w.pre = named_tf(r, "pre", 8)?;
        for (i, slot) in w.up_wa.iter_mut().enumerate() {
            *slot = r.named(16, &format!("up_wa.{i}"))?;
        }
        for (i, slot) in w.up_b.iter_mut().enumerate() {
            *slot = r.named(16, &format!("up_b.{i}"))?;
        }
        for (i, slot) in w.up_cn.iter_mut().enumerate() {
            *slot = named_convnext(r, &format!("up_cn.{i}"))?;
        }
        for (i, slot) in w.down_w.iter_mut().enumerate() {
            *slot = r.named(16, &format!("down_w.{i}"))?;
        }
        for (i, slot) in w.down_b.iter_mut().enumerate() {
            *slot = r.named(16, &format!("down_b.{i}"))?;
        }
        for (i, slot) in w.down_cn.iter_mut().enumerate() {
            *slot = named_convnext(r, &format!("down_cn.{i}"))?;
        }
        w.conv0 = r.named(16, "conv0")?;
        w.conv0_b = r.named(16, "conv0_b")?;
        let dec_strides = [8usize, 8, 4, 2];
        for bi in 0..4 {
            let mut b = DecBlock::default();
            b.cin = 1536usize >> bi;
            b.cout = b.cin / 2;
            b.s = dec_strides[bi];
            let p = format!("dec.{bi}");
            b.alpha = r.named(16, &format!("{p}.alpha"))?;
            b.wa = r.named(16, &format!("{p}.wa"))?;
            b.wb = r.named(16, &format!("{p}.wb"))?;
            b.b = r.named(16, &format!("{p}.b"))?;
            for (ri, slot) in b.ru.iter_mut().enumerate() {
                *slot = named_ru(r, &format!("{p}.ru.{ri}"))?;
            }
            w.dec[bi] = b;
        }
        w.final_alpha = r.named(16, "final_alpha")?;
        w.final_ = r.named(16, "final")?;
        w.final_b = r.named(16, "final_b")?;
        w.enc_conv0 = r.named(16, "enc_conv0")?;
        w.enc_conv0_b = r.named(16, "enc_conv0_b")?;
        let enc_strides = [2usize, 4, 8, 8];
        for bi in 0..4 {
            let mut b = EncBlock::default();
            b.dim = 128usize << bi;
            b.cin = b.dim / 2;
            b.s = enc_strides[bi];
            let p = format!("enc.{bi}");
            for (ri, slot) in b.ru.iter_mut().enumerate() {
                *slot = named_ru(r, &format!("{p}.ru.{ri}"))?;
            }
            b.alpha = r.named(16, &format!("{p}.alpha"))?;
            b.wa = r.named(16, &format!("{p}.wa"))?;
            b.wb = r.named(16, &format!("{p}.wb"))?;
            b.b = r.named(16, &format!("{p}.b"))?;
            if bi == 3 {
                b.tf = Some(named_tf(r, &format!("{p}.tf"), 4)?);
            }
            w.enc[bi] = b;
        }
        w.enc_final_alpha = r.named(16, "enc_final_alpha")?;
        w.enc_final = r.named(16, "enc_final")?;
        w.enc_final_b = r.named(16, "enc_final_b")?;
        Ok(w)
    }

    /// `nameTree(..., rename = true)` over a Decoder.
    fn rename_decoder(r: &mut Rec, s: &Decoder) -> Result<(), ()> {
        for (i, pair) in s.kv.iter().enumerate() {
            for (j, addr) in pair.iter().enumerate() {
                r.rename(*addr, &format!("kv.{i}.{j}"))?;
            }
        }
        for (i, st) in s.st_up.iter().enumerate() {
            r.rename(st.buf, &format!("st_up.{i}.buf"))?;
        }
        r.rename(s.st_conv0.buf, "st_conv0.buf")?;
        for (i, st) in s.st_tconv.iter().enumerate() {
            r.rename(st.buf, &format!("st_tconv.{i}.buf"))?;
        }
        for (bi, row) in s.st_ru.iter().enumerate() {
            for (ri, st) in row.iter().enumerate() {
                r.rename(st.buf, &format!("st_ru.{bi}.{ri}.buf"))?;
            }
        }
        r.rename(s.st_final.buf, "st_final.buf")?;
        for (i, addr) in s.scratch.iter().enumerate() {
            r.rename(*addr, &format!("scratch.{i}"))?;
        }
        r.rename(s.carry_tmp, "carry_tmp")
    }

    /// Mirrors `codec_net_test.zig  expectCalls`.
    fn expect_calls(pinned: &str, got: &str) {
        if pinned == got {
            return;
        }
        let mut a = pinned.split('\n');
        let mut b = got.split('\n');
        let mut line = 1usize;
        loop {
            let x = a.next().unwrap_or("<end>");
            let y = b.next().unwrap_or("<end>");
            if x != y {
                panic!("call {line}: pinned `{x}`, got `{y}`\n--- new list ---\n{got}--- end ---");
            }
            line += 1;
        }
    }

    /// Mirrors `codec_net_test.zig:211`: decode's call list over two chunks is
    /// pinned.
    #[test]
    fn codec_schedule_decodes_call_list_over_two_chunks_is_pinned() {
        let mut r = Rec::new();
        let w = weights(&mut r).unwrap();
        let o = Options {
            max_chunk: 2,
            ring: 4,
        };
        let mut s = Decoder::alloc(&w, o, &mut r).unwrap();
        rename_decoder(&mut r, &s).unwrap();
        r.tmp = s.carry_tmp;
        let frames = r.named(3 * 11 * 4, "frames").unwrap();
        let audio = r.named(3 * SAMPLES_PER_FRAME * 4, "audio").unwrap();
        decode(&mut r, &w, &mut s, o, frames, 3, audio).unwrap();
        assert_eq!(3, s.pos);
        expect_calls(PINNED_DECODE, &r.out);
    }

    /// Mirrors `codec_net_test.zig:227`: encode's call list is pinned.
    #[test]
    fn codec_schedule_encodes_call_list_is_pinned() {
        let mut r = Rec::new();
        let w = weights(&mut r).unwrap();
        r.tmp = r.named(16, "carry_tmp").unwrap();
        // cuda/codec.zig's clip buffers: the widest activation (2 frames x
        // 2048 rows x 64) and the stages' margins
        let big = (2 * SAMPLES_PER_FRAME * 64 + 64 * 1024) * 4;
        let mut sc = [0u64; 4];
        for (i, p) in sc.iter_mut().enumerate() {
            *p = r.named(big, &format!("sc{i}")).unwrap();
        }
        let stbuf = r.named(big, "stbuf").unwrap();
        encode(&mut r, &w, sc, stbuf, 2).unwrap();
        expect_calls(PINNED_ENCODE, &r.out);
    }
}
