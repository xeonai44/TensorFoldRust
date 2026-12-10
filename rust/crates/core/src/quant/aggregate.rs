//! The format aggregator: a projection's host side across formats.
//!
//! Port of `zig/src/core/quant/quant.zig:46-127` (the read order, the config
//! union, detection, and the host union with its rows, bytes and reads). The
//! module-conformance table is the Rust module tree's own shape.

use super::{bf16, dense, mlx_dequant, mlx_widths, types};
use tensorfold_safetensors::Tensor;

/// The order a tensor is offered to the formats: the first that recognizes
/// it reads it (quant.zig:47 read_order).
pub const READ_ORDER: [types::Format; 2] = [types::Format::Dense, types::Format::Mlx];

/// The tensor registry a format's reader queries.
pub trait Registry {
    fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error>;
    fn has(&self, key: &str) -> bool;
    fn width(&self, key: &str) -> Result<mlx_widths::Width, types::Error>;
}

// Every registry is both formats' source (both traits are this crate's).

impl<R: Registry> dense::Source for R {
    fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
        Registry::get(self, key)
    }
    fn has(&self, key: &str) -> bool {
        Registry::has(self, key)
    }
}

impl<R: Registry> mlx_dequant::Source for R {
    fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
        Registry::get(self, key)
    }
    fn has(&self, key: &str) -> bool {
        Registry::has(self, key)
    }
    fn width(&self, key: &str) -> Result<mlx_widths::Width, types::Error> {
        Registry::width(self, key)
    }
}

/// The checkpoint's declared quantization (quant.zig:66 Config).
#[derive(Clone, Debug)]
pub enum Config {
    Mlx(mlx_widths::Config),
    Dense(dense::Config),
    Bf16(bf16::Config),
}

impl Config {
    /// The tensor's MLX width, the table's own else the global one
    /// (quant.zig:72 width).
    ///
    /// # Errors
    /// [`mlx_widths::WidthError::UnsupportedQuantization`] for a format
    /// without widths.
    pub fn width(&self, key: &str) -> Result<mlx_widths::Width, mlx_widths::WidthError> {
        match self {
            Config::Mlx(q) => q.width(key),
            Config::Dense(_) | Config::Bf16(_) => {
                Err(mlx_widths::WidthError::UnsupportedQuantization)
            }
        }
    }
}

/// Why detection refused.
#[derive(Debug, PartialEq, Eq)]
pub enum DetectError {
    UnsupportedQuantization,
    Width(mlx_widths::WidthError),
}

impl std::fmt::Display for DetectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DetectError::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
            DetectError::Width(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for DetectError {}

/// The format the config declares, or a refusal (quant.zig:81 detect).
///
/// # Errors
/// [`DetectError::UnsupportedQuantization`] when no format recognizes the
/// config, or the MLX table's own refusal.
pub fn detect(src: &types::Sources) -> Result<Config, DetectError> {
    if let Some(c) = dense::detect(src) {
        return Ok(Config::Dense(c));
    }
    match mlx_widths::detect(src) {
        Ok(Some(c)) => Ok(Config::Mlx(c)),
        Ok(None) => Err(DetectError::UnsupportedQuantization),
        Err(e) => Err(DetectError::Width(e)),
    }
}

/// A projection read from the checkpoint, still on the host (quant.zig:89
/// Host).
#[derive(Clone, Debug)]
pub enum Host<'a> {
    /// The MLX read owns its table pair (the port's `Packed`), so the union does.
    Mlx(mlx_dequant::Packed<'a>),
    Dense(dense::Host<'a>),
    Bf16(bf16::Host<'a>),
}

impl Host<'_> {
    /// Output rows N (quant.zig:95 rows).
    pub fn rows(&self) -> usize {
        match self {
            Host::Mlx(h) => mlx_dequant::rows(&h.host()),
            Host::Dense(h) => dense::rows(h),
            Host::Bf16(h) => bf16::rows(h),
        }
    }

    /// The bytes of its tensors (quant.zig:102 bytes).
    pub fn bytes(&self) -> usize {
        match self {
            Host::Mlx(h) => mlx_dequant::bytes(&h.host()),
            Host::Dense(h) => dense::bytes(h),
            Host::Bf16(h) => bf16::bytes(h),
        }
    }
}

/// Why a union cut refused: the slice's own split, or a format whose cut is
/// not ported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceError {
    UnevenSplit,
    Unsupported,
}

impl std::fmt::Display for SliceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SliceError::UnevenSplit => "UnevenSplit",
            SliceError::Unsupported => "Unsupported",
        })
    }
}

impl std::error::Error for SliceError {}

impl From<super::slice::UnevenSplit> for SliceError {
    fn from(_: super::slice::UnevenSplit) -> Self {
        SliceError::UnevenSplit
    }
}

/// A rank's share of a stacked projection, the format's own cut (quant.zig:146
/// sliceStack). The MLX cut is rebuilt as an owning packed view; the dense cut
/// is converted to owned bytes so it can replace its source.
///
/// # Errors
/// [`SliceError::UnevenSplit`] for a shape the cut refuses,
/// [`SliceError::Unsupported`] for a format whose cut is not ported.
pub fn slice_stack(
    h: Host<'_>,
    r: super::slice::Rank,
    part: usize,
) -> Result<Host<'static>, SliceError> {
    match h {
        Host::Mlx(p) => Ok(Host::Mlx(mlx_dequant::Packed::from_host(
            mlx_dequant::slice_stack(&p.host(), r, part)?,
        ))),
        Host::Dense(d) => Ok(Host::Dense(dense::slice_stack(&d, r, part).into_owned())),
        Host::Bf16(d) => Ok(Host::Bf16(bf16::slice_stack(&d, r, part))),
    }
}

/// Why a read refused.
#[derive(Debug)]
pub enum ReadError {
    Dense(dense::DenseError),
    Mlx(mlx_dequant::ReadError),
    NoFormat,
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Dense(e) => e.fmt(f),
            ReadError::Mlx(e) => e.fmt(f),
            ReadError::NoFormat => f.write_str("no weight format reads this tensor"),
        }
    }
}

impl std::error::Error for ReadError {}

/// The projection `key` names: the first format that recognizes the tensors
/// reads it (quant.zig:114 read).
///
/// # Errors
/// The reader's refusal, or [`ReadError::NoFormat`] for none.
pub fn read<'a, R: Registry>(t: &'a R, key: &str) -> Result<Host<'a>, ReadError> {
    if dense::matches(t, key) {
        return Ok(Host::Dense(dense::read(t, key).map_err(ReadError::Dense)?));
    }
    if mlx_dequant::matches(t, key) {
        return Ok(Host::Mlx(
            mlx_dequant::read(t, key).map_err(ReadError::Mlx)?,
        ));
    }
    Err(ReadError::NoFormat)
}

/// [`read`], keeping a dense tensor stored in BF16 or FP16 in that dtype
/// (quant.zig:122 readStored).
///
/// # Errors
/// As [`read`].
pub fn read_stored<'a, R: Registry>(t: &'a R, key: &str) -> Result<Host<'a>, ReadError> {
    if dense::matches(t, key) {
        return Ok(Host::Dense(
            dense::read_stored(t, key).map_err(ReadError::Dense)?,
        ));
    }
    read(t, key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::DType;

    struct Map;

    static FLOATS: [u8; 16] = [0; 16];
    static WORDS: [u8; 64] = [0; 64];
    static TABLE: [u8; 8] = [0; 8];

    impl Registry for Map {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            match key {
                "d.weight" => Ok(Tensor {
                    dtype: DType::F32,
                    shape: &[2, 2],
                    data: &FLOATS,
                }),
                "q.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &[2, 8],
                    data: &WORDS,
                }),
                "q.scales" | "q.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &[2, 2],
                    data: &TABLE,
                }),
                _ => Err(types::Error::UnexpectedTensor),
            }
        }
        fn has(&self, key: &str) -> bool {
            key.starts_with("q.")
        }
        fn width(&self, key: &str) -> Result<mlx_widths::Width, types::Error> {
            if key == "q" {
                Ok(mlx_widths::Width { bits: 4, group: 32 })
            } else {
                Err(types::Error::UnexpectedTensor)
            }
        }
    }

    /// The first format that recognizes a projection reads it, its rows and
    /// bytes dispatched; none refuses (quant.zig:114).
    #[test]
    fn the_first_format_that_recognizes_a_projection_reads_it() {
        let t = Map;
        let dense = read(&t, "d").unwrap();
        assert!(matches!(dense, Host::Dense(_)));
        assert_eq!(dense.rows(), 2);
        assert_eq!(dense.bytes(), 16);
        let mlx = read(&t, "q").unwrap();
        assert!(matches!(mlx, Host::Mlx(_)));
        assert_eq!(mlx.rows(), 2);
        assert_eq!(
            read(&t, "none").err().map(|e| format!("{e}")),
            Some("no weight format reads this tensor".to_owned())
        );
        // the stored read keeps a dense tensor's dtype when it can
        assert!(matches!(read_stored(&t, "d").unwrap(), Host::Dense(_)));
    }

    /// Detection offers the formats in read order; a table's width answers
    /// only through its own format (quant.zig:81).
    #[test]
    fn detection_offers_the_formats_in_order_and_widths_only_answer_for_mlx() {
        let affine = types::Sources {
            root: serde_json::Map::new(),
            quantization: serde_json::from_str(r#"{"bits": 4, "group_size": 32}"#).unwrap(),
        };
        let config = detect(&affine).unwrap();
        assert!(matches!(config, Config::Mlx(_)));
        assert_eq!(
            config.width("anything").unwrap(),
            mlx_widths::Width { bits: 4, group: 32 }
        );
        let none = types::Sources {
            root: serde_json::Map::new(),
            quantization: serde_json::Map::new(),
        };
        assert_eq!(
            detect(&none).err(),
            Some(DetectError::UnsupportedQuantization)
        );
    }

    /// The bf16 stack cut dispatches to its format's own slice (quant.zig:146).
    #[test]
    fn the_bf16_stack_cut_keeps_the_shared_expert_on_rank_zero() {
        static SHAPE: [usize; 3] = [3, 2, 2];
        static BYTES: [u8; 3 * 2 * 2 * 2] = [0; 3 * 2 * 2 * 2];
        let host = Host::Bf16(bf16::Host {
            weight: Tensor {
                dtype: DType::BF16,
                shape: &SHAPE,
                data: &BYTES,
            },
        });
        let cut = slice_stack(host, super::super::slice::Rank { rank: 0, world: 2 }, 1).unwrap();
        match cut {
            Host::Bf16(h) => assert_eq!(h.weight.shape[0], 2),
            other => panic!("unexpected {other:?}"),
        }
    }
}
