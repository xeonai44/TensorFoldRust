//! Shared-context attention, per-row RoPE and cache append; byte masks
//! alone decide what each row sees.
//!
//! Port of `zig/src/core/shared_attention.zig` (177 lines) — the
//! shape-specialized kernels over the byte-identical source. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

/// Why an attention view refused (upstream shared_attention.zig's error
/// set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidAttentionShape,
    UnsupportedAttentionPipeline,
    InvalidAttentionView,
    InvalidRopeView,
    InvalidAppendView,
    InvalidAppendSlot,
    DuplicateAppendSlot,
    MisalignedAttentionBuffer,
    AttentionBufferTooSmall,
    AliasedAttentionBuffer,
    AttentionGpu,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::InvalidAttentionShape => "the attention's shape is unsupported",
            Error::UnsupportedAttentionPipeline => "the attention's pipeline shape is unsupported",
            Error::InvalidAttentionView => "the attention's views are unsupported",
            Error::InvalidRopeView => "the rope's views are unsupported",
            Error::InvalidAppendView => "the append's views are unsupported",
            Error::InvalidAppendSlot => "the append's slot is out of the cache",
            Error::DuplicateAppendSlot => "two appends share a slot",
            Error::MisalignedAttentionBuffer => "an attention buffer is misaligned",
            Error::AttentionBufferTooSmall => "an attention buffer is too small",
            Error::AliasedAttentionBuffer => "two attention views share a resource",
            Error::AttentionGpu => "the attention's kernels refused to compile",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The byte-identical kernel (upstream kernel_sources.core_shared_attention).
const SOURCE: &str = include_str!("../../../kernels/metal/core/shared_attention.metal");

/// The output's dtype (upstream shared_attention.zig:5  Output).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    F32,
    Bf16,
}

/// The rope's layout (upstream shared_attention.zig:6  Rope).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rope {
    SplitHalf,
    Interleaved,
}

/// The kernels' shape (upstream shared_attention.zig:7  Shape).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope: Rope,
    pub capacity: usize,
    pub output: Output,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            query_heads: 0,
            kv_heads: 0,
            head_dim: 0,
            rotary_dim: 0,
            rope: Rope::SplitHalf,
            capacity: 0,
            output: Output::F32,
        }
    }
}

impl Shape {
    /// The shape's bounds (upstream shared_attention.zig:11  validate).
    pub fn validate(&self) -> Result<(), Error> {
        if self.query_heads == 0
            || self.kv_heads == 0
            || self.query_heads % self.kv_heads != 0
            || self.query_heads > 128
            || self.head_dim == 0
            || self.head_dim > 256
            || self.head_dim % 32 != 0
            || self.rotary_dim > self.head_dim
            || self.rotary_dim % 2 != 0
            || self.capacity == 0
            || self.capacity > u32::MAX as usize
            || self
                .capacity
                .checked_mul(self.kv_heads)
                .and_then(|v| v.checked_mul(self.head_dim))
                .is_none()
        {
            return Err(Error::InvalidAttentionShape);
        }
        Ok(())
    }
}

/// A retained buffer reference (upstream shared_attention.zig:23  Ref).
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

#[derive(Clone, Copy)]
#[repr(C)]
struct Args {
    rows: u32,
    keys: u32,
    mask_stride: u32,
    heads: u32,
    scale_bits: u32,
}

/// The shape's kernel source (upstream shared_attention.zig:26  source).
pub fn source(s: &Shape) -> Result<String, Error> {
    s.validate()?;
    Ok(format!(
        "#define TF_QH {}\n#define TF_KVH {}\n#define TF_D {}\n#define TF_RD {}\n#define TF_INTERLEAVED {}\n#define TF_OUT {}{}",
        s.query_heads,
        s.kv_heads,
        s.head_dim,
        s.rotary_dim,
        if s.rope == Rope::Interleaved { 1 } else { 0 },
        if s.output == Output::F32 { "float" } else { "bfloat" },
        SOURCE,
    ))
}

/// The four pipelines (upstream shared_attention.zig:35  Attention).
pub struct Attention {
    pub shape: Shape,
    attend: Pipeline,
    decode: Pipeline,
    rope: Pipeline,
    append: Pipeline,
}

impl Attention {
    pub fn init(device: &Device, s: Shape) -> Result<Attention, Error> {
        let text = source(&s)?;
        // upstream compiles with precise math functions (the .math_functions
        // = .precise of mtl.CompileOptions.mlx())
        let lib = Library::from_source(device, &text, CompileOptions::mlx())
            .map_err(|_| Error::AttentionGpu)?;
        let attend = lib
            .pipeline(device, "tf_shared_lane_attention", false)
            .map_err(|_| Error::AttentionGpu)?;
        let decode = lib
            .pipeline(device, "tf_core_decode_attention", false)
            .map_err(|_| Error::AttentionGpu)?;
        let rope = lib
            .pipeline(device, "tf_lane_rope", false)
            .map_err(|_| Error::AttentionGpu)?;
        let append = lib
            .pipeline(device, "tf_lane_append_kv", false)
            .map_err(|_| Error::AttentionGpu)?;
        if attend.simd_width() != 32 || attend.max_threads() < 32 {
            return Err(Error::UnsupportedAttentionPipeline);
        }
        Ok(Attention { shape: s, attend, decode, rope, append })
    }

    /// Q is rotated, cached K was rotated at append; no causal mask is
    /// inferred: mask[row*stride+key] decides (upstream shared_attention
    /// .zig:61  encode).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        e: &Encoder<'_>,
        rows: usize,
        keys: usize,
        stride: usize,
        scale: f32,
        q: &Ref,
        k: &Ref,
        v: &Ref,
        mask: &Ref,
        out: &Ref,
    ) -> Result<(), Error> {
        if rows == 0
            || rows > 16
            || keys == 0
            || keys > self.shape.capacity
            || stride < keys
            || stride > u32::MAX as usize
            || !scale.is_finite()
        {
            return Err(Error::InvalidAttentionView);
        }
        check_ref(q, rows * self.shape.query_heads * self.shape.head_dim * 2, 2)?;
        check_ref(
            out,
            rows * self.shape.query_heads * self.shape.head_dim * self.output_bytes(),
            self.output_bytes(),
        )?;
        check_ref(k, keys * self.shape.kv_heads * self.shape.head_dim * 2, 2)?;
        check_ref(v, keys * self.shape.kv_heads * self.shape.head_dim * 2, 2)?;
        check_ref(mask, rows.checked_mul(stride).ok_or(Error::InvalidAttentionView)?, 1)?;
        disjoint(out, q)?;
        disjoint(out, k)?;
        disjoint(out, v)?;
        disjoint(out, mask)?;
        e.set_pipeline(&self.attend);
        for (i, r) in [q, k, v, mask].into_iter().enumerate() {
            e.set_buffer(&r.buf, r.off, i);
        }
        e.set_value(
            &Args {
                rows: rows as u32,
                keys: keys as u32,
                mask_stride: stride as u32,
                heads: 0,
                scale_bits: scale.to_bits(),
            },
            4,
        );
        e.set_buffer(&out.buf, out.off, 5);
        e.dispatch_groups((self.shape.query_heads as u64, rows as u64, 1), (32, 1, 1));
        Ok(())
    }

    fn output_bytes(&self) -> usize {
        if self.shape.output == Output::F32 {
            4
        } else {
            2
        }
    }

    /// Ordinary one-sequence decode, all keys visible. Its fp32 arithmetic
    /// is exactly the shared row's (upstream shared_attention.zig:86
    /// ordinary).
    #[allow(clippy::too_many_arguments)]
    pub fn ordinary(
        &self,
        e: &Encoder<'_>,
        keys: usize,
        scale: f32,
        q: &Ref,
        k: &Ref,
        v: &Ref,
        out: &Ref,
    ) -> Result<(), Error> {
        if keys == 0 || keys > self.shape.capacity || !scale.is_finite() {
            return Err(Error::InvalidAttentionView);
        }
        check_ref(q, self.shape.query_heads * self.shape.head_dim * 2, 2)?;
        check_ref(
            out,
            self.shape.query_heads * self.shape.head_dim * self.output_bytes(),
            self.output_bytes(),
        )?;
        check_ref(k, keys * self.shape.kv_heads * self.shape.head_dim * 2, 2)?;
        check_ref(v, keys * self.shape.kv_heads * self.shape.head_dim * 2, 2)?;
        disjoint(out, q)?;
        disjoint(out, k)?;
        disjoint(out, v)?;
        e.set_pipeline(&self.decode);
        for (i, r) in [q, k, v].into_iter().enumerate() {
            e.set_buffer(&r.buf, r.off, i);
        }
        e.set_value(
            &Args {
                rows: 1,
                keys: keys as u32,
                mask_stride: 0,
                heads: 0,
                scale_bits: scale.to_bits(),
            },
            3,
        );
        e.set_buffer(&out.buf, out.off, 4);
        e.dispatch_groups((self.shape.query_heads as u64, 1, 1), (32, 1, 1));
        Ok(())
    }

    /// positions u32\[rows\], frequencies f32[rotary_dim/2], storage
    /// bf16\[rows,heads,D\]; prompt chunks too (upstream shared_attention
    /// .zig:107  rotate).
    #[allow(clippy::too_many_arguments)]
    pub fn rotate(
        &self,
        e: &Encoder<'_>,
        rows: usize,
        heads: usize,
        x: &Ref,
        positions: &Ref,
        frequencies: &Ref,
        y: &Ref,
    ) -> Result<(), Error> {
        if rows == 0
            || rows > self.shape.capacity
            || (heads != self.shape.query_heads && heads != self.shape.kv_heads)
        {
            return Err(Error::InvalidRopeView);
        }
        let elements = rows
            .checked_mul(heads * self.shape.head_dim)
            .ok_or(Error::InvalidRopeView)?;
        if elements > u32::MAX as usize {
            return Err(Error::InvalidRopeView);
        }
        check_ref(x, elements * 2, 2)?;
        check_ref(y, elements * 2, 2)?;
        check_ref(positions, rows * 4, 4)?;
        check_ref(frequencies, (self.shape.rotary_dim / 2 * 4).max(4), 4)?;
        disjoint(x, y)?;
        disjoint(y, positions)?;
        disjoint(y, frequencies)?;
        e.set_pipeline(&self.rope);
        for (i, r) in [x, positions, frequencies].into_iter().enumerate() {
            e.set_buffer(&r.buf, r.off, i);
        }
        e.set_value(&Args { rows: elements as u32, keys: 0, mask_stride: 0, heads: heads as u32, scale_bits: 0 }, 3);
        e.set_buffer(&y.buf, y.off, 4);
        e.dispatch((elements as u64, 1, 1), (128, 1, 1));
        Ok(())
    }

    /// Prepared K and unmodified V go directly to unique physical slots;
    /// caller orders subsequent attention (upstream shared_attention.zig
    /// :130  appendKv).
    pub fn append_kv(
        &self,
        e: &Encoder<'_>,
        slots: &[u32],
        k: &Ref,
        v: &Ref,
        cache_k: &Ref,
        cache_v: &Ref,
    ) -> Result<(), Error> {
        if slots.is_empty() || slots.len() > 16 {
            return Err(Error::InvalidAppendView);
        }
        for (i, &slot) in slots.iter().enumerate() {
            if slot as usize >= self.shape.capacity {
                return Err(Error::InvalidAppendSlot);
            }
            if slots[..i].contains(&slot) {
                return Err(Error::DuplicateAppendSlot);
            }
        }
        let width = self.shape.kv_heads * self.shape.head_dim;
        check_ref(k, slots.len() * width * 2, 2)?;
        check_ref(v, slots.len() * width * 2, 2)?;
        check_ref(cache_k, self.shape.capacity * width * 2, 2)?;
        check_ref(cache_v, self.shape.capacity * width * 2, 2)?;
        disjoint(k, cache_k)?;
        disjoint(v, cache_k)?;
        disjoint(k, cache_v)?;
        disjoint(v, cache_v)?;
        disjoint(cache_k, cache_v)?;
        e.set_pipeline(&self.append);
        e.set_buffer(&k.buf, k.off, 0);
        e.set_buffer(&v.buf, v.off, 1);
        e.set_bytes(2, by_u32(slots));
        e.set_value(&Args { rows: slots.len() as u32, keys: 0, mask_stride: 0, heads: 0, scale_bits: 0 }, 3);
        e.set_buffer(&cache_k.buf, cache_k.off, 4);
        e.set_buffer(&cache_v.buf, cache_v.off, 5);
        e.dispatch((slots.len() as u64 * width as u64, 1, 1), (128, 1, 1));
        Ok(())
    }
}

fn by_u32(slice: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

fn check_ref(r: &Ref, need: usize, alignment: usize) -> Result<(), Error> {
    if r.off % alignment != 0 {
        return Err(Error::MisalignedAttentionBuffer);
    }
    let len = r.buf.len();
    if r.off > len || need > len - r.off {
        return Err(Error::AttentionBufferTooSmall);
    }
    Ok(())
}

fn disjoint(a: &Ref, b: &Ref) -> Result<(), Error> {
    // Conservative: use separate Metal resources for read/write operations,
    // even at disjoint byte offsets. The resource identity rides the
    // buffer's allocation address.
    if a.buf.as_ptr() == b.buf.as_ptr() {
        return Err(Error::AliasedAttentionBuffer);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Attention shapes keep grouped-query and rotary dimensions explicit
    /// (upstream shared_attention.zig's test).
    #[test]
    fn attention_shapes_keep_grouped_query_and_rotary_dimensions_explicit() {
        let good = Shape {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            rotary_dim: 32,
            rope: Rope::SplitHalf,
            capacity: 128,
            output: Output::F32,
        };
        let text = source(&good).unwrap();
        assert!(text.contains("#define TF_QH 4\n#define TF_KVH 2\n"));
        let mut bad = good;
        bad.query_heads = 3;
        assert_eq!(Err(Error::InvalidAttentionShape), bad.validate());
        let mut bad = good;
        bad.rotary_dim = 33;
        assert_eq!(Err(Error::InvalidAttentionShape), bad.validate());
        let mut bad = good;
        bad.head_dim = 31;
        assert_eq!(Err(Error::InvalidAttentionShape), bad.validate());
    }
}
