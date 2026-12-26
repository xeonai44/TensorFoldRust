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
    pub fn alloc<A: DeviceAlloc>(
        w: &Weights,
        o: Options,
        a: &mut A,
    ) -> Result<Decoder, A::Error> {
        let mut s = Decoder::default();
        let fr = o.max_chunk;
        for slot in &mut s.kv {
            *slot = [
                a.alloc(o.ring * D * 4)?,
                a.alloc(o.ring * D * 4)?,
            ];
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
        let head = [
            self.st_up[0],
            self.st_up[1],
            self.st_conv0,
            self.st_final,
        ];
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
}
