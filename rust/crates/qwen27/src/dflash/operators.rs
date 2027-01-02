//! An adapter owns real buffers and arithmetic; this protocol checks shapes
//! and keeps preparation claims explicit.
//!
//! Port of `zig/src/families/qwen27/dflash/operators.zig` (91 lines) — the
//! operator records and the adapter's Ops protocol. `Preparation`/`View`/
//! `Lattice` ride the selector's host contracts (ported with them at T88);
//! this module adds the remaining records and the Ops vtable as a trait.

use crate::checkpoint::Tensor;
use crate::dflash::config::Config;

pub use super::selector::{Error, Lattice, Mode, Preparation, View};

/// A head's views (upstream operators.zig:24  Head).
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub logits: View,
    pub token_ids: Option<View>,
}

/// A context window's span (upstream operators.zig:44  Context).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    pub cache: u64,
    pub begin: u64,
    pub end: u64,
}

/// A norm's weight view (upstream operators.zig:46  Norm).
#[derive(Clone, Debug)]
pub struct Norm<'a> {
    pub weight: Tensor<'a>,
    pub eps: f32,
    pub heads: u32,
    pub head_dim: u32,
}

/// A rotary embed's record (upstream operators.zig:47  Rotary).
#[derive(Clone, Debug)]
pub struct Rotary<'a> {
    pub positions: &'a [u64],
    pub heads: u32,
    pub dim: u32,
    pub theta: f64,
}

/// A dynamic conv's record (upstream operators.zig:48  Conv).
#[derive(Clone, Debug)]
pub struct Conv<'a> {
    pub dynamic: View,
    pub base: Tensor<'a>,
    pub branch: u32,
    pub group: u32,
    pub block: u32,
    pub residual: Option<View>,
}

/// The attention's block mask (upstream operators.zig:49  BlockMask).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockMask {
    AllSlots,
}

/// A sparse attention's record (upstream operators.zig:50  Attention).
/// `streams`: a batched pass's contexts, one `block` of rows each, stream k's
/// caches the backend's batch[k].
#[derive(Clone, Debug)]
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

/// The adapter's protocol (upstream operators.zig:53  Ops and its VTable —
/// the port's trait). Readback owns its arrays beyond frame release;
/// top-k token ids include any head-subset remapping.
#[allow(clippy::type_complexity)] // upstream's own vtable shape
pub trait Ops {
    fn begin(&mut self) -> Result<u64, Error>;
    fn release(&mut self, epoch: u64);
    fn project(&mut self, epoch: u64, x: View, w: Tensor<'_>, mode: Mode) -> Result<View, Error>;
    fn norm(&mut self, epoch: u64, x: View, p: Norm<'_>) -> Result<View, Error>;
    fn embed(&mut self, epoch: u64, w: super::weights::Linear<'_>, ids: &[u32]) -> Result<View, Error>;
    fn conv(&mut self, epoch: u64, x: View, p: Conv<'_>) -> Result<View, Error>;
    fn rope(&mut self, epoch: u64, x: View, p: Rotary<'_>) -> Result<View, Error>;
    fn attention(&mut self, epoch: u64, p: Attention<'_>) -> Result<View, Error>;
    fn swiglu(&mut self, epoch: u64, gate: View, up: View) -> Result<View, Error>;
    fn mask_rows(&mut self, epoch: u64, x: View, start: u32, count: u32) -> Result<View, Error>;
    fn head(&mut self, epoch: u64, w: super::weights::Linear<'_>, x: View) -> Result<Head, Error>;
    fn lattice(
        &mut self,
        epoch: u64,
        head: Head,
        hidden: View,
        c: &Config,
    ) -> Result<Lattice, Error>;
    fn context_begin(&mut self, p: Context) -> Result<u64, Error>;
    fn context_append(
        &mut self,
        epoch: u64,
        handle: u64,
        slot: u32,
        keys: View,
        values: View,
        positions: &[u64],
    ) -> Result<(), Error>;
    /// context_commit without finishing the frame: the frame's later ops
    /// read the appended rows behind their fences.
    fn context_stage(&mut self, epoch: u64, handle: u64, p: Context) -> Result<(), Error>;
    fn context_commit(&mut self, epoch: u64, handle: u64, p: Context) -> Result<(), Error>;
    fn context_abort(&mut self, epoch: u64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::DType;

    /// Unprepared default cannot claim parity while explicit BF16 reference
    /// remains possible (upstream operators.zig's first test).
    #[test]
    fn unprepared_default_cannot_claim_parity() {
        assert_eq!(
            Err(Error::DraftPreparationUnqualified),
            Preparation::default().check()
        );
        Preparation { mode: Mode::Bf16Reference, ..Preparation::default() }
            .check()
            .unwrap();
        Preparation {
            quantization_verified: true,
            default_proposal_parity: true,
            source_sha256: [1u8; 32],
            ..Preparation::default()
        }
        .check()
        .unwrap();
    }

    /// Operator dtype and physical width cannot be silently cast (upstream
    /// operators.zig's second test).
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
        assert_eq!(Err(Error::DraftOperatorShape), v.check(8, 25600, DType::BF16));
    }
}
