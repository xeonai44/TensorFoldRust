//! Named tensors on the GPU: a buffer slice with dtype and shape, from the
//! checkpoint or made for tests.
//!
//! Port of `zig/src/families/kimi_k3/store.zig` (68 lines) — the tensor
//! record, the dtype table, and the checked views. macOS-gated (the refs
//! hold Metal buffers).

#![cfg(target_os = "macos")]

use tensorfold_metal::Buffer;

/// A retained buffer reference (upstream kernels.zig:6  Ref — the store
/// names it from there; the port's kernels module grows with the launch
/// tranches, so the ref lives here first).
#[derive(Clone)]
pub struct Ref {
    pub buf: Buffer,
    pub off: usize,
}

impl Ref {
    /// `r.at(bytes)` — the offset's advance (upstream kernels.zig:10  at).
    pub fn at(&self, bytes: usize) -> Ref {
        Ref { buf: self.buf.clone(), off: self.off + bytes }
    }
}

/// The store's dtypes (upstream store.zig:6  DType).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F32,
    U8,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::Bf16 => 2,
            DType::F32 => 4,
            DType::U8 => 1,
        }
    }

    /// The header text's parse (upstream store.zig:14  parse).
    pub fn parse(text: &str) -> Result<DType, Error> {
        match text {
            "BF16" => Ok(DType::Bf16),
            "F32" => Ok(DType::F32),
            "U8" => Ok(DType::U8),
            _ => Err(Error::UnsupportedDType),
        }
    }
}

/// Why a tensor refused (upstream store.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedDType,
    TensorShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::UnsupportedDType => "the header names an unsupported dtype",
            Error::TensorShape => "the tensor's dtype or shape is wrong",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// A named tensor (upstream store.zig:17  Tensor).
#[derive(Clone)]
pub struct Tensor {
    pub ref_: Ref,
    pub dtype: DType,
    pub shape: [u32; 3],
    pub rank: u8,
}

impl Tensor {
    pub fn count(&self) -> usize {
        let mut n = 1usize;
        for &d in &self.shape[..self.rank as usize] {
            n *= d as usize;
        }
        n
    }

    pub fn bytes(&self) -> usize {
        self.count() * self.dtype.size()
    }

    /// Rows [lo, hi) of a 2-D tensor: a column-parallel shard, no copy
    /// (upstream store.zig:25  rows).
    pub fn rows(&self, lo: u32, hi: u32) -> Tensor {
        let mut s = self.clone();
        s.shape[0] = hi - lo;
        s.ref_ = self
            .ref_
            .at(lo as usize * self.shape[1] as usize * self.dtype.size());
        s
    }

    /// The dtype and shape gate (upstream store.zig:32  expect).
    pub fn expect(&self, dtype: DType, shape: &[u32]) -> Result<(), Error> {
        if self.dtype != dtype
            || self.rank as usize != shape.len()
            || self.shape[..self.rank as usize] != *shape
        {
            eprintln!(
                "tensor is {:?} {:?}, expected {:?} {:?}",
                self.dtype,
                &self.shape[..self.rank as usize],
                dtype,
                shape
            );
            return Err(Error::TensorShape);
        }
        Ok(())
    }
}

/// Where tensors come from: the zero-copy checkpoint or synthetic test
/// values (upstream store.zig:38  Source — the port's trait).
pub trait Source {
    /// The tensor `name`, checked against the dtype and shape the config
    /// implies.
    fn get(&mut self, name: &str, dtype: DType, shape: &[u32]) -> Result<Tensor, Error>;
}
