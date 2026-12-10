//! Tensor-parallel cuts of a loaded layer: the spec's local heads, the rows of
//! each projection and the KV heads.
//!
//! Port of `zig/src/families/qwen3_5/weights/slicing.zig` (124 lines).

use tensorfold_core::quant::experts;
use tensorfold_core::quant::slice::{self, Rank, Span};

use crate::host::{self, Layer, Mlp, Projection};
use crate::spec::Spec;

/// The cut's refusals: an uneven split, a bad KV head count, or the MLX cut's.
#[derive(Debug)]
pub enum Error {
    UnevenSplit,
    KvHeads,
    Mlx(tensorfold_core::quant::mlx_dequant::Error),
    Nvfp4(tensorfold_core::quant::nvfp4::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnevenSplit => f.write_str("UnevenSplit"),
            Error::KvHeads => f.write_str("KvHeads"),
            Error::Mlx(e) => e.fmt(f),
            Error::Nvfp4(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<slice::UnevenSplit> for Error {
    fn from(_: slice::UnevenSplit) -> Self {
        Error::UnevenSplit
    }
}

impl From<host::SliceError> for Error {
    fn from(e: host::SliceError) -> Self {
        match e {
            host::SliceError::UnevenSplit => Error::UnevenSplit,
            host::SliceError::Mlx(e) => Error::Mlx(e),
            host::SliceError::Nvfp4(e) => Error::Nvfp4(e),
        }
    }
}

impl From<tensorfold_core::quant::aggregate::SliceError> for Error {
    fn from(e: tensorfold_core::quant::aggregate::SliceError) -> Self {
        match e {
            tensorfold_core::quant::aggregate::SliceError::UnevenSplit => Error::UnevenSplit,
            tensorfold_core::quant::aggregate::SliceError::Unsupported => Error::UnevenSplit,
        }
    }
}

/// The spec as a rank sees it: its heads and value heads (the vocabulary
/// stays whole; the head's rows are split) (slicing.zig:16 localSpec).
///
/// # Errors
/// [`Error::UnevenSplit`] when a count does not split.
pub fn local_spec(s: &Spec, r: Rank) -> Result<Spec, Error> {
    let mut out = s.clone();
    out.heads = slice::even(s.heads, r.world, "heads")?;
    out.key_heads = slice::even(s.key_heads, r.world, "key_heads")?;
    out.value_heads = slice::even(s.value_heads, r.world, "value_heads")?;
    let _ = slice::even(s.vocab, r.world, "vocab")?;
    out.kv_heads = (s.kv_heads / r.world).max(1);
    Ok(out)
}

/// This rank's rows of each segment of a concatenated output (q | k | v),
/// each segment split evenly (slicing.zig:37 segments).
///
/// # Errors
/// [`Error::UnevenSplit`] when a segment does not split.
pub fn segments(widths: &[usize], r: Rank, out: &mut [Span], what: &str) -> Result<usize, Error> {
    let mut base: usize = 0;
    for (i, w) in widths.iter().enumerate() {
        let part = slice::even(*w, r.world, what)?;
        out[i] = Span {
            from: base + r.rank * part,
            to: base + (r.rank + 1) * part,
        };
        base += w;
    }
    Ok(widths.len())
}

/// This rank's k or v rows, whole heads only; with fewer KV heads than ranks
/// each head is kept by its query ranks (slicing.zig:48 kvSpan).
///
/// # Errors
/// [`Error::KvHeads`] when the heads and ranks do not divide.
pub fn kv_span(width: usize, kv_heads: usize, r: Rank, out: &mut [Span]) -> Result<usize, Error> {
    if kv_heads >= r.world {
        if kv_heads % r.world != 0 {
            return Err(Error::KvHeads);
        }
        return segments(&[width], r, out, "kv rows");
    }
    if r.world % kv_heads != 0 {
        return Err(Error::KvHeads);
    }
    let head = r.rank / (r.world / kv_heads);
    let part = width / kv_heads;
    out[0] = Span {
        from: head * part,
        to: (head + 1) * part,
    };
    Ok(1)
}

/// The output head's rows for rank `r`: its share of the vocabulary
/// (slicing.zig:107 vocabRows).
///
/// # Errors
/// [`Error`] of the cut.
pub fn vocab_rows(p: Projection<'_>, vocab: usize, r: Rank) -> Result<Projection<'static>, Error> {
    let mut buf = [Span { from: 0, to: 0 }; 1];
    let n = segments(&[vocab], r, &mut buf, "vocab")?;
    Ok(host::slice_rows(p, &buf[..n])?)
}

/// One layer's MLP cut (slicing.zig:89 mlp).
///
/// # Errors
/// [`Error`] of the cuts.
pub fn mlp(m: &mut Mlp<'_>, r: Rank) -> Result<(), Error> {
    match m {
        Mlp::Dense(d) => {
            let mut buf = [Span { from: 0, to: 0 }; 1];
            let n = segments(&[d.gate.rows()], r, &mut buf, "mlp")?;
            d.gate = host::slice_rows(d.gate.clone(), &buf[..n])?;
            d.up = host::slice_rows(d.up.clone(), &buf[..n])?;
            d.down = host::slice_cols(d.down.clone(), r, "mlp.down_proj groups")?;
            Ok(())
        }
        Mlp::Routed(x) => Ok(experts::slice_rank(x, r)?),
    }
}

/// One layer's tensors for rank `r`, cut (`s` is the whole model's spec)
/// (slicing.zig:61 layer).
///
/// # Errors
/// [`Error`] of the cuts.
pub fn layer(l: &mut Layer<'_>, s: &Spec, r: Rank) -> Result<(), Error> {
    let mut buf = [Span { from: 0, to: 0 }; 3];
    match &mut l.body {
        host::Body::Full(f) => {
            let n = segments(&[s.heads * s.head_dim * 2], r, &mut buf, "q_proj")?;
            f.q = host::slice_rows(f.q.clone(), &buf[..n])?;
            let kv = s.kv_heads * s.head_dim;
            let n = kv_span(kv, s.kv_heads, r, &mut buf)?;
            f.k = host::slice_rows(f.k.clone(), &buf[..n])?;
            f.v = host::slice_rows(f.v.clone(), &buf[..n])?;
            f.o = host::slice_cols(f.o.clone(), r, "o_proj groups")?;
            mlp(&mut f.mlp, r)?;
        }
        host::Body::Linear(x) => {
            let n = segments(
                &[s.key_width(), s.key_width(), s.value_width()],
                r,
                &mut buf,
                "in_proj_qkv",
            )?;
            let qkv = buf;
            x.qkv = host::slice_rows(x.qkv.clone(), &qkv[..n])?;
            x.conv = slice::leak(slice::take_rows(&x.conv, &qkv[..n]));
            let n = segments(&[s.value_width()], r, &mut buf, "in_proj_z")?;
            x.z = host::slice_rows(x.z.clone(), &buf[..n])?;
            let n = segments(&[s.value_heads], r, &mut buf, "value heads")?;
            let heads = buf;
            x.a = host::slice_rows(x.a.clone(), &heads[..n])?;
            x.b = host::slice_rows(x.b.clone(), &heads[..n])?;
            x.a_log = slice::leak(slice::take_rows(&x.a_log, &heads[..n]));
            x.dt_bias = slice::leak(slice::take_rows(&x.dt_bias, &heads[..n]));
            x.out = host::slice_cols(x.out.clone(), r, "out_proj groups")?;
            mlp(&mut x.mlp, r)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (slicing.zig:112): a KV head is kept by its query
    /// ranks.
    #[test]
    fn a_kv_head_is_kept_by_its_query_ranks() {
        let mut buf = [Span { from: 0, to: 0 }; 1];
        let n = kv_span(256, 2, Rank { rank: 3, world: 4 }, &mut buf).unwrap();
        assert_eq!(buf[..n], [Span { from: 128, to: 256 }]);
        assert!(matches!(
            kv_span(256, 3, Rank { rank: 0, world: 4 }, &mut buf),
            Err(Error::KvHeads)
        ));
    }

    /// Upstream's walk (slicing.zig:119): KV heads that do not split into
    /// whole heads a rank are refused.
    #[test]
    fn kv_heads_that_do_not_split_are_refused() {
        let mut buf = [Span { from: 0, to: 0 }; 1];
        let n = kv_span(4 * 128, 4, Rank { rank: 1, world: 2 }, &mut buf).unwrap();
        assert_eq!(buf[..n], [Span { from: 256, to: 512 }]);
        assert!(matches!(
            kv_span(6 * 128, 6, Rank { rank: 0, world: 4 }, &mut buf),
            Err(Error::KvHeads)
        ));
    }

    /// A whole full layer cuts its q/k/v rows, its KV spans and o columns,
    /// and its dense MLP's rows and groups (slicing.zig:61).
    #[test]
    fn a_full_layer_slices_its_projections() {
        use crate::host::{Body, DenseMlp, Full, Mlp};
        use tensorfold_core::quant::dense;
        use tensorfold_safetensors::{DType, Tensor};

        static NORM_SHAPE: [usize; 1] = [8];
        static NORM: [u8; 32] = [0; 32];
        fn tensor() -> Tensor<'static> {
            Tensor {
                dtype: DType::F32,
                shape: &NORM_SHAPE,
                data: &NORM,
            }
        }
        fn projection(rows: usize, cols: usize) -> Projection<'static> {
            Projection::Dense(dense::Host {
                weight: dense::Weight {
                    dtype: DType::F32,
                    shape: vec![rows, cols],
                    data: std::borrow::Cow::Owned(vec![0; rows * cols * 4]),
                },
            })
        }
        let spec = Spec::sample();
        let mut l = Layer {
            body: Body::Full(Full {
                input_norm: tensor(),
                post_norm: tensor(),
                q: projection(spec.heads * spec.head_dim * 2, 128),
                k: projection(spec.kv_heads * spec.head_dim, 128),
                v: projection(spec.kv_heads * spec.head_dim, 128),
                o: projection(512, 128),
                q_norm: tensor(),
                k_norm: tensor(),
                mlp: Mlp::Dense(DenseMlp {
                    gate: projection(256, 128),
                    up: projection(256, 128),
                    down: projection(512, 128),
                }),
            }),
        };
        layer(&mut l, &spec, Rank { rank: 0, world: 2 }).unwrap();
        let Body::Full(f) = &l.body else {
            unreachable!()
        };
        assert_eq!(f.q.rows(), spec.heads * spec.head_dim);
        assert_eq!(f.k.rows(), spec.kv_heads * spec.head_dim / 2);
        assert_eq!(f.v.rows(), spec.kv_heads * spec.head_dim / 2);
        assert_eq!(f.o.bytes(), 512 * 64 * 4);
        let Mlp::Dense(d) = &f.mlp else {
            unreachable!()
        };
        assert_eq!(d.gate.rows(), 128);
        assert_eq!(d.up.rows(), 128);
        assert_eq!(d.down.bytes(), 512 * 64 * 4);
    }

    /// Segments concatenate their splits end to end, and the local spec keeps
    /// the vocabulary whole while halving the heads.
    #[test]
    fn the_segments_are_concatenated_and_the_spec_is_local() {
        let mut buf = [Span { from: 0, to: 0 }; 3];
        let n = segments(&[64, 32, 128], Rank { rank: 1, world: 2 }, &mut buf, "test").unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            buf[..n],
            [
                Span { from: 32, to: 64 },
                Span { from: 80, to: 96 },
                Span { from: 160, to: 224 }
            ]
        );
        // an odd width refuses
        assert!(matches!(
            segments(&[65], Rank { rank: 0, world: 2 }, &mut buf, "test"),
            Err(Error::UnevenSplit)
        ));

        let spec = Spec::sample();
        let local = local_spec(&spec, Rank { rank: 0, world: 2 }).unwrap();
        assert_eq!(local.heads, 8);
        assert_eq!(local.key_heads, 8);
        assert_eq!(local.value_heads, 16);
        assert_eq!(local.kv_heads, 2);
        assert_eq!(local.vocab, 1000);
    }
}
