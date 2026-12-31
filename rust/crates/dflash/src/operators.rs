//! An adapter owns real buffers and arithmetic; this protocol checks shapes
//! and keeps preparation claims explicit.
//!
//! Port of `zig/src/families/dflash/operators.zig` (99 lines). The `Ops`
//! vtable becomes an object-safe trait ([`Ops`]); the crate keeps no Metal
//! backend, so implementors (host fakes in tests, device adapters elsewhere)
//! supply the buffers and arithmetic while this module owns the records.

use tensorfold_core::dflash_checkpoint::{DType, Linear, Tensor};

use crate::config::Config;

pub type Result<T> = std::result::Result<T, Error>;

/// Why an operator record was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DraftPreparationUnqualified,
    DraftOperatorShape,
    DraftLatticeShape,
    DraftCandidateId,
    DraftLatticeFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DraftPreparationUnqualified => "DraftPreparationUnqualified",
            Error::DraftOperatorShape => "DraftOperatorShape",
            Error::DraftLatticeShape => "DraftLatticeShape",
            Error::DraftCandidateId => "DraftCandidateId",
            Error::DraftLatticeFinite => "DraftLatticeFinite",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `operators.zig:5  pub const Mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    Bf16Reference,
    PreparedQ4Reference,
    #[default]
    PythonQ4G64,
}

/// The adapter's preparation claims (upstream `operators.zig:6  pub const Preparation`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preparation {
    pub mode: Mode,
    pub quantization_verified: bool,
    pub default_proposal_parity: bool,
    pub source_sha256: [u8; 32],
}

impl Default for Preparation {
    fn default() -> Self {
        Preparation {
            mode: Mode::PythonQ4G64,
            quantization_verified: false,
            default_proposal_parity: false,
            source_sha256: [0; 32],
        }
    }
}

impl Preparation {
    /// Refuse an unqualified quantized claim (upstream `operators.zig:11  pub fn check`).
    ///
    /// # Errors
    /// [`Error::DraftPreparationUnqualified`].
    pub fn check(&self) -> Result<()> {
        let zero_sha = self.source_sha256.iter().all(|b| *b == 0);
        if self.mode == Mode::PreparedQ4Reference && (!self.quantization_verified || zero_sha) {
            return Err(Error::DraftPreparationUnqualified);
        }
        if self.mode == Mode::PythonQ4G64
            && (!self.quantization_verified || !self.default_proposal_parity || zero_sha)
        {
            return Err(Error::DraftPreparationUnqualified);
        }
        Ok(())
    }
}

/// One buffer view (upstream `operators.zig:16  pub const View`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub handle: u64,
    pub rows: u32,
    pub width: u32,
    pub stride: u32,
    pub dtype: DType,
}

impl View {
    /// The view must name `rows`, `width`, `dtype` and a stride at least
    /// `width` (upstream `operators.zig:22  pub fn check`).
    ///
    /// # Errors
    /// [`Error::DraftOperatorShape`].
    pub fn check(&self, rows: u32, width: u32, dtype: DType) -> Result<()> {
        if self.handle == 0
            || self.rows != rows
            || self.width != width
            || self.stride < width
            || self.dtype != dtype
        {
            return Err(Error::DraftOperatorShape);
        }
        Ok(())
    }
}

/// The head's logits and optional token id map
/// (upstream `operators.zig:26  pub const Head`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub logits: View,
    pub token_ids: Option<View>,
}

/// A completed head's candidate lattice (upstream `operators.zig:27  pub const Lattice`).
#[derive(Clone, Debug, PartialEq)]
pub struct Lattice {
    pub depth: u32,
    pub topk: u32,
    pub rank: u32,
    pub candidates: Vec<u32>,
    pub unary: Vec<f32>,
    pub projected: Vec<f32>,
}

impl Lattice {
    /// Check the lattice's shape, candidate ids and finiteness
    /// (upstream `operators.zig:35  pub fn check`).
    ///
    /// # Errors
    /// [`Error::DraftLatticeShape`], [`Error::DraftCandidateId`] or
    /// [`Error::DraftLatticeFinite`].
    pub fn check(&self, c: &Config) -> Result<()> {
        let depth = self.depth as usize;
        let topk = self.topk as usize;
        let rank = self.rank as usize;
        if self.depth == 0
            || self.depth > 15
            || self.topk != c.topk
            || self.rank != c.rank
            || self.candidates.len() != depth * topk
            || self.unary.len() != self.candidates.len()
            || self.projected.len() != depth * rank
        {
            return Err(Error::DraftLatticeShape);
        }
        for &id in &self.candidates {
            if id >= c.vocab {
                return Err(Error::DraftCandidateId);
            }
        }
        for &v in &self.unary {
            if !v.is_finite() {
                return Err(Error::DraftLatticeFinite);
            }
        }
        for &v in &self.projected {
            if !v.is_finite() {
                return Err(Error::DraftLatticeFinite);
            }
        }
        for d in 0..depth {
            for i in 0..topk {
                for j in 0..i {
                    if self.candidates[d * topk + i] == self.candidates[d * topk + j] {
                        return Err(Error::DraftCandidateId);
                    }
                }
            }
        }
        Ok(())
    }
}

/// A stream's committed context span (upstream `operators.zig:49  pub const Context`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Context {
    pub cache: u64,
    pub begin: u64,
    pub end: u64,
}

/// An RMSNorm call's weights (upstream `operators.zig:50  pub const Norm`).
pub struct Norm<'a> {
    pub weight: Tensor<'a>,
    pub eps: f32,
    pub heads: u32,
    pub head_dim: u32,
}

/// A rotary call's positions (upstream `operators.zig:51  pub const Rotary`).
pub struct Rotary<'a> {
    pub positions: &'a [u64],
    pub heads: u32,
    pub dim: u32,
    pub theta: f64,
}

/// A convolution call (upstream `operators.zig:52  pub const Conv`).
pub struct Conv<'a> {
    pub dynamic: View,
    pub base: Tensor<'a>,
    pub branch: u32,
    pub group: u32,
    pub block: u32,
    pub residual: Option<View>,
}

/// The block attention mask (upstream `operators.zig:53  pub const BlockMask`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockMask {
    #[default]
    AllSlots,
}

/// An attention call (upstream `operators.zig:55  pub const Attention`).
pub struct Attention<'a> {
    pub context: Context,
    pub config: Config,
    pub layer: u32,
    pub query: View,
    pub keys: View,
    pub values: View,
    pub positions: &'a [u64],
    pub mask: BlockMask,
    pub streams: &'a [Context],
    pub block: u32,
}

/// The adapter's protocol (upstream `operators.zig:53  pub const Ops` and
/// its `VTable`; the port's trait). Readback owns its arrays beyond frame
/// release; top-k token ids include any head-subset remapping.
#[allow(clippy::too_many_arguments)] // upstream's own vtable shape
pub trait Ops {
    fn begin(&mut self) -> Result<u64>;
    fn release(&mut self, frame: u64);
    fn project(&mut self, frame: u64, x: View, weight: Tensor<'_>, mode: Mode) -> Result<View>;
    fn norm(&mut self, frame: u64, x: View, p: Norm<'_>) -> Result<View>;
    fn embed(&mut self, frame: u64, weight: Linear<'_>, ids: &[u32]) -> Result<View>;
    fn conv(&mut self, frame: u64, x: View, p: Conv<'_>) -> Result<View>;
    fn rope(&mut self, frame: u64, x: View, p: Rotary<'_>) -> Result<View>;
    fn attention(&mut self, frame: u64, a: Attention<'_>) -> Result<View>;
    fn swiglu(&mut self, frame: u64, gate: View, up: View) -> Result<View>;
    fn mask_rows(&mut self, frame: u64, x: View, first: u32, count: u32) -> Result<View>;
    /// The draft head is the target's own repacked LM head, so it takes no binding.
    fn head(&mut self, frame: u64, x: View) -> Result<Head>;
    fn lattice(&mut self, frame: u64, head: Head, projected: View, c: &Config) -> Result<Lattice>;
    /// A batched pass's head: one top-k and one wait, then each stream's
    /// block of rows past its anchor.
    fn lattices(
        &mut self,
        frame: u64,
        head: Head,
        projected: View,
        c: &Config,
        block: u32,
        out: &mut [Lattice],
    ) -> Result<()>;
    fn context_begin(&mut self, p: Context) -> Result<u64>;
    fn context_append(
        &mut self,
        frame: u64,
        transaction: u64,
        layer: u32,
        keys: View,
        values: View,
        positions: &[u64],
    ) -> Result<()>;
    fn context_commit(&mut self, transaction: u64, frame: u64, next: Context) -> Result<()>;
    /// `context_commit` without finishing the frame: the frame's later ops
    /// read the appended rows behind their fences.
    fn context_stage(&mut self, transaction: u64, frame: u64, next: Context) -> Result<()>;
    fn context_abort(&mut self, transaction: u64);
    /// A batched pass's stream `stream`.
    fn stream_append(
        &mut self,
        frame: u64,
        stream: u32,
        layer: u32,
        keys: View,
        values: View,
        positions: &[u64],
    ) -> Result<()>;
    /// `x + y`, row for row: a DFlash v1 layer's residuals (DFlash2 adds
    /// them inside its conv). `None` is the optional vtable slot's absence.
    fn add(&mut self, frame: u64, x: View, y: View) -> Option<Result<View>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `operators.zig:89  test "unprepared default cannot claim parity while explicit BF16 reference remains possible"`.
    #[test]
    fn unprepared_default_cannot_claim_parity_while_explicit_bf16_reference_remains_possible() {
        assert_eq!(
            Err(Error::DraftPreparationUnqualified),
            Preparation::default().check()
        );
        Preparation {
            mode: Mode::Bf16Reference,
            ..Preparation::default()
        }
        .check()
        .unwrap();
        Preparation {
            quantization_verified: true,
            default_proposal_parity: true,
            source_sha256: [1; 32],
            ..Preparation::default()
        }
        .check()
        .unwrap();
    }

    /// Mirrors `operators.zig:94  test "operator dtype and physical width cannot be silently cast"`.
    #[test]
    fn operator_dtype_and_physical_width_cannot_be_silently_cast() {
        let v = View {
            handle: 1,
            rows: 8,
            width: 5120,
            stride: 5120,
            dtype: DType::BF16,
        };
        v.check(8, 5120, DType::BF16).unwrap();
        assert_eq!(Err(Error::DraftOperatorShape), v.check(8, 5120, DType::F32));
        assert_eq!(
            Err(Error::DraftOperatorShape),
            v.check(8, 25600, DType::BF16)
        );
    }
}
