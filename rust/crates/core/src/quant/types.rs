//! What the format modules share: format tags, device decoder ids and the
//! uploaded tensor; nothing here is a backend's.
//!
//! Port of `zig/src/core/quant/types.zig` (58 lines).

pub use tensorfold_safetensors::dtype::DType;
pub use tensorfold_safetensors::safetensors::MAX_RANK;
pub use tensorfold_safetensors::Tensor;

/// The weight formats the backend reads (upstream types.zig:10 Format).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Mlx,
    Dense,
    Bf16,
}

/// The decoder a format's kernels instantiate the shared tiles with
/// (upstream types.zig:13 Decoder).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Decoder {
    Mlx = 0,
    Dense = 1,
    Bf16 = 2,
}

/// The type of a group table, numbered as the kernels number it (upstream
/// types.zig:16 Tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Tables {
    F32 = 0,
    Bf16 = 1,
    F16 = 2,
}

/// The config objects a format reads its quantization from (upstream
/// types.zig:19 Sources).
pub struct Sources {
    pub root: serde_json::Map<String, serde_json::Value>,
    pub quantization: serde_json::Map<String, serde_json::Value>,
}

/// `parts` joined: a tensor's key from its base and suffix (upstream
/// types.zig:22 join; the port returns an owned key).
pub fn join(parts: &[&str]) -> String {
    parts.concat()
}

/// The one loader refusal, logged under its key (upstream types.zig:32
/// refuse).
pub fn refuse<T>(key: &str, what: &str) -> Result<T, Error> {
    eprintln!("{key}: {what}");
    Err(Error::UnexpectedTensor)
}

/// The tensor refusals (upstream's `error.UnexpectedTensor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for Error {}

/// One uploaded tensor: its device address and the element type and shape
/// of the bytes there (upstream types.zig:38 Buf).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buf {
    pub ptr: u64,
    pub len: usize,
    pub dtype: DType,
    pub rank: u8,
    pub shape: [usize; MAX_RANK],
}

impl Buf {
    /// Dimension `i`, or 1 past the rank.
    pub fn dim(&self, i: usize) -> usize {
        if i < self.rank as usize {
            self.shape[i]
        } else {
            1
        }
    }
}

/// How a backend puts a host tensor on its device: `put` copies it,
/// returns where it landed, keeps what it must free (upstream types.zig:51
/// Uploader; the fn pointer + ctx become the trait).
pub trait Uploader {
    fn put(&mut self, t: &Tensor<'_>) -> Result<Buf, Box<dyn std::error::Error>>;
}

/// One upload through the uploader.
pub fn tensor<U: Uploader>(u: &mut U, t: &Tensor<'_>) -> Result<Buf, Box<dyn std::error::Error>> {
    u.put(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shared_tags_join_and_dim() {
        // upstream carries no test in the file; the walk pins the surface
        assert_eq!(join(&["model.layers.", "0", ".mlp"]), "model.layers.0.mlp");
        let b = Buf {
            ptr: 8,
            len: 16,
            dtype: DType::BF16,
            rank: 2,
            shape: [4, 5, 1, 1, 1],
        };
        assert_eq!(b.dim(0), 4);
        assert_eq!(b.dim(1), 5);
        assert_eq!(b.dim(2), 1);
        assert_eq!(refuse::<()>("k", "bad"), Err(Error::UnexpectedTensor));
        assert_eq!(Decoder::Mlx as u8, 0);
        assert_eq!(Tables::F16 as u8, 2);
    }
}
