//! A dense decoder's recipe contract: its geometry, the attention shape and
//! its launch symbols.
//!
//! Port of the host-safe half of `zig/src/cuda_dense/recipe.zig` (227 lines):
//! `Geometry` and its width helpers, `max_group`, `Shape`, the four built
//! `pattn` instances with `pattnShared`/`attentionShape`, and both inline
//! walks. The comptime `check`/`towerProblem` type-reflection contract has no
//! direct Rust counterpart and stays unported.

/// A dense GQA decoder's sizes, read from its checkpoint's config before the weights load.
///
/// Upstream: `recipe.zig:7  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub context: usize,
    pub acc: usize,
    pub wide: usize,
    pub mid: usize,
    pub theta: Option<f64>,
}

impl Geometry {
    /// Upstream: `recipe.zig:22  Geometry.qWidth`.
    #[must_use]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Upstream: `recipe.zig:26  Geometry.kvWidth`.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Upstream: `recipe.zig:30  Geometry.group`.
    #[must_use]
    pub fn group(&self) -> usize {
        self.heads / self.kv_heads
    }
}

/// Query heads a KV head the decode kernels take at most (paged_attn.cuh's GMAX).
///
/// Upstream: `recipe.zig:36  pub const max_group`.
pub const MAX_GROUP: usize = 16;

/// The attention launches of one geometry: prompt pattn and its block, decode chunk and merge.
///
/// Upstream: `recipe.zig:39  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub pattn: &'static str,
    pub chunk: &'static str,
    pub merge: &'static str,
    pub hpc: usize,
    pub rows: usize,
    pub grid_y: usize,
    pub shared: u32,
}

impl Shape {
    /// Upstream: `recipe.zig:48  Shape.blocks`.
    #[must_use]
    pub fn blocks(&self, rows: usize) -> usize {
        rows.div_ceil(self.rows)
    }
}

/// Refusals of [`attention_shape`].
///
/// Upstream: `recipe.zig:73`'s inferred error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedDenseHeadDim,
    UnsupportedDenseGroup,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedDenseHeadDim => "UnsupportedDenseHeadDim",
            Error::UnsupportedDenseGroup => "UnsupportedDenseGroup",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `recipe.zig:53  pattnSymbol` (the four comptime instances).
const fn pattn_symbol(d: usize, hpc: usize) -> &'static str {
    match (d, hpc) {
        (128, 8) => {
            "_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi8ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix"
        }
        (128, 2) => {
            "_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix"
        }
        (64, 4) => {
            "_ZN20tf_prefill_attention12pattn_kernelILi64ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix"
        }
        (64, 2) => {
            "_ZN20tf_prefill_attention12pattn_kernelILi64ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix"
        }
        _ => "",
    }
}

struct Instance {
    d: usize,
    hpc: usize,
    symbol: &'static str,
}

const INSTANCES: [Instance; 4] = [
    Instance {
        d: 128,
        hpc: 8,
        symbol: pattn_symbol(128, 8),
    },
    Instance {
        d: 128,
        hpc: 2,
        symbol: pattn_symbol(128, 2),
    },
    Instance {
        d: 64,
        hpc: 4,
        symbol: pattn_symbol(64, 4),
    },
    Instance {
        d: 64,
        hpc: 2,
        symbol: pattn_symbol(64, 2),
    },
];

/// pattn's shared bytes: eight staging slots of 32 keys, a key row in 16-byte chunks.
///
/// Upstream: `recipe.zig:67  fn pattnShared`.
fn pattn_shared(d: usize) -> u32 {
    let chunks = (2 * d.div_ceil(16)).div_ceil(8) * 8;
    (8 * 32 * chunks * 16) as u32
}

/// The launches for `g`: the largest built pattn instance whose heads a block divide the group; refusals by name.
///
/// Upstream: `recipe.zig:73  pub fn attentionShape`.
///
/// # Errors
/// [`Error::UnsupportedDenseHeadDim`] for a head dim other than 64/128 and
/// [`Error::UnsupportedDenseGroup`] for uneven/zero KV heads, a group past
/// [`MAX_GROUP`], or no built instance dividing it.
pub fn attention_shape(g: &Geometry) -> Result<Shape, Error> {
    if g.head_dim != 64 && g.head_dim != 128 {
        return Err(Error::UnsupportedDenseHeadDim);
    }
    if g.kv_heads == 0 || g.heads % g.kv_heads != 0 || g.group() > MAX_GROUP {
        return Err(Error::UnsupportedDenseGroup);
    }
    let group_n = g.group();
    for in_ in &INSTANCES {
        if in_.d == g.head_dim && group_n % in_.hpc == 0 {
            return Ok(Shape {
                pattn: in_.symbol,
                chunk: if g.head_dim == 128 {
                    "tf_nemo_attn_chunk_segs"
                } else {
                    "tf_paged_attn_chunk_segs_64"
                },
                merge: if g.head_dim == 128 {
                    "tf_nemo_attn_merge_segs"
                } else {
                    "tf_paged_attn_merge_segs_64"
                },
                hpc: in_.hpc,
                rows: 16 * (8 / in_.hpc),
                grid_y: g.kv_heads * (group_n / in_.hpc),
                shared: pattn_shared(g.head_dim),
            });
        }
    }
    Err(Error::UnsupportedDenseGroup)
}

#[cfg(test)]
fn shape_of(heads: usize, kv_heads: usize, head_dim: usize) -> Result<Shape, Error> {
    attention_shape(&Geometry {
        hidden: heads * head_dim,
        layers: 1,
        heads,
        kv_heads,
        head_dim,
        vocab: 1,
        eps: 1e-6,
        context: 1,
        acc: 1,
        wide: 1,
        mid: 1,
        theta: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `recipe.zig:186`.
    #[test]
    fn attention_shapes_dots_and_the_other_built_instances() {
        let dots = shape_of(12, 2, 128).unwrap();
        assert_eq!(2, dots.hpc);
        assert_eq!(64, dots.rows);
        assert_eq!(6, dots.grid_y);
        assert_eq!(65536, dots.shared);
        assert_eq!(
            "_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix",
            dots.pattn
        );
        assert_eq!("tf_nemo_attn_chunk_segs", dots.chunk);
        assert_eq!(2, dots.blocks(65));
        let glm = shape_of(16, 8, 128).unwrap();
        assert_eq!(
            (2, 64, 8, 65536),
            (glm.hpc, glm.rows, glm.grid_y, glm.shared)
        );
        let parse = shape_of(16, 8, 64).unwrap();
        assert_eq!(
            (2, 64, 8, 32768),
            (parse.hpc, parse.rows, parse.grid_y, parse.shared)
        );
        assert_eq!(
            "_ZN20tf_prefill_attention12pattn_kernelILi64ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix",
            parse.pattn
        );
        assert_eq!("tf_paged_attn_merge_segs_64", parse.merge);
        let lfm = shape_of(32, 8, 64).unwrap();
        assert_eq!(
            (4, 32, 8, 32768),
            (lfm.hpc, lfm.rows, lfm.grid_y, lfm.shared)
        );
        assert_eq!(
            "_ZN20tf_prefill_attention12pattn_kernelILi64ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix",
            lfm.pattn
        );
    }

    /// Mirrors `recipe.zig:206`.
    #[test]
    fn attention_shapes_refuse_groups_past_16_odd_groups_uneven_heads_and_other_head_dims() {
        assert_eq!(Err(Error::UnsupportedDenseGroup), shape_of(34, 2, 128));
        assert_eq!(Err(Error::UnsupportedDenseGroup), shape_of(12, 4, 128));
        assert_eq!(Err(Error::UnsupportedDenseGroup), shape_of(12, 5, 64));
        assert_eq!(Err(Error::UnsupportedDenseGroup), shape_of(8, 8, 64));
        assert_eq!(Err(Error::UnsupportedDenseHeadDim), shape_of(16, 8, 80));
        assert_eq!(Err(Error::UnsupportedDenseHeadDim), shape_of(16, 8, 256));
        assert_eq!(2, shape_of(32, 8, 128).unwrap().hpc);
        assert_eq!(8, shape_of(32, 2, 128).unwrap().hpc);
        assert_eq!(8, shape_of(64, 8, 128).unwrap().hpc);
    }
}
