//! Metal bindings for Qwen4's per-layer TFP6 expert sidecars. The shared
//! expert uses the last slot.
//!
//! Port of `zig/src/families/qwen4/metal_tfq6_layout.zig` (157 lines) — the
//! host descriptor ABI, the descriptor gate and the shard name. Memory-mapped
//! sidecars, device buffer uploads and the layer lifecycle stay with the
//! Metal device tranche.

use tensorfold_core::tfq6_format::{self, Tfp6TensorMeta};

use crate::config::Config;
use crate::fields::Problem;
use crate::moe_geometry::EXPERTS;
use crate::moe_quant::{self, MoeError};

/// Upstream metal_tfq6_layout.zig:9-12 constants.
pub const PROJECTIONS: usize = 3;
pub const EXPERT_COUNT: usize = EXPERTS + 1;
pub const SHARED_ID: usize = EXPERTS;
pub const DESCRIPTOR_BYTES: usize = std::mem::size_of::<ExpertDesc>();
pub const DESCRIPTORS_BYTES: usize = PROJECTIONS * EXPERT_COUNT * DESCRIPTOR_BYTES;

/// One projection's descriptor (upstream metal_tfq6_layout.zig:13
/// Projection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Gate,
    Up,
    Down,
}

impl Projection {
    pub fn index(self) -> usize {
        match self {
            Projection::Gate => 0,
            Projection::Up => 1,
            Projection::Down => 2,
        }
    }
}

/// Matches Tfq6ExpertDesc in TensorFold's TFQ6 Metal kernels
/// (upstream metal_tfq6_layout.zig:16 ExpertDesc).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertDesc {
    pub word_off: u64,
    pub sc_off: u32,
    pub su_off: u32,
    pub sv_off: u32,
    pub rate_x2: u32,
    pub flags: u32,
    pub rb_rates_off: u32,
    pub rb_woffs_off: u32,
    pub pad0: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ExpertDesc>() == 40);
    assert!(std::mem::offset_of!(ExpertDesc, pad0) == 36);
};

/// The layout's refusals (upstream's set plus the file causes it passes
/// through).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalTfq6LayoutError {
    Qwen4Tfq6ExpectedA8,
    Qwen4Tfq6UnsupportedGeometry,
    Qwen4Tfq6TooLarge,
    InvalidTfq6Shard,
    MissingTfq6ExpertProjection,
    Qwen4PathDoesNotFit,
    Moe(MoeError),
}

impl std::fmt::Display for MetalTfq6LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetalTfq6LayoutError::Qwen4Tfq6ExpectedA8 => f.write_str("Qwen4Tfq6ExpectedA8"),
            MetalTfq6LayoutError::Qwen4Tfq6UnsupportedGeometry => {
                f.write_str("Qwen4Tfq6UnsupportedGeometry")
            }
            MetalTfq6LayoutError::Qwen4Tfq6TooLarge => f.write_str("Qwen4Tfq6TooLarge"),
            MetalTfq6LayoutError::InvalidTfq6Shard => f.write_str("InvalidTfq6Shard"),
            MetalTfq6LayoutError::MissingTfq6ExpertProjection => {
                f.write_str("MissingTfq6ExpertProjection")
            }
            MetalTfq6LayoutError::Qwen4PathDoesNotFit => f.write_str("Qwen4PathDoesNotFit"),
            MetalTfq6LayoutError::Moe(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MetalTfq6LayoutError {}

impl From<MoeError> for MetalTfq6LayoutError {
    fn from(e: MoeError) -> Self {
        MetalTfq6LayoutError::Moe(e)
    }
}

/// upstream metal_tfq6_layout.zig:32 descriptor.
pub fn descriptor(m: &Tfp6TensorMeta) -> Result<ExpertDesc, MetalTfq6LayoutError> {
    if !m.has_a8() {
        return Err(MetalTfq6LayoutError::Qwen4Tfq6ExpectedA8);
    }
    if m.is_mixed() || m.r != m.orig_r() || m.c != m.orig_c() {
        return Err(MetalTfq6LayoutError::Qwen4Tfq6UnsupportedGeometry);
    }
    Ok(ExpertDesc {
        word_off: m.word_off,
        sc_off: m.sc_off,
        su_off: m.su_off,
        sv_off: m.sv_off,
        rate_x2: m.rate_x2,
        flags: m.flags,
        ..ExpertDesc::default()
    })
}

/// The shard's name (upstream metal_tfq6_layout.zig:46 shardName). The port
/// returns an owned name instead of formatting into a caller buffer.
pub fn shard_name(layer: usize) -> String {
    format!("moe_L{layer:02}.tffp6")
}

/// The checkpoint's aggregate sidecar bytes plus descriptor bytes
/// (upstream metal_tfq6_layout.zig:50 bytes).
pub fn bytes(
    dir: &std::path::Path,
    c: &Config,
    problem: &mut Problem,
) -> Result<usize, MetalTfq6LayoutError> {
    moe_quant::geometry(c)?;
    let mut total: usize = 0;
    for layer in 0..c.layers {
        let name = shard_name(layer);
        let path = dir.join(&name);
        let meta = std::fs::metadata(&path).map_err(|err| {
            moe_quant::file_error(
                problem,
                &name,
                if err.kind() == std::io::ErrorKind::NotFound {
                    MoeError::FileNotFound
                } else {
                    MoeError::Other(val(err))
                },
            )
        })?;
        if !meta.is_file()
            || meta.len() < tfq6_format::ALIGN_16K as u64
            || meta.len() % tfq6_format::ALIGN_16K as u64 != 0
        {
            return Err(moe_quant::file_error(
                problem,
                &name,
                MoeError::Other("InvalidTfq6Shard".to_string()),
            )
            .into());
        }
        let size = usize::try_from(meta.len())
            .map_err(|_| MetalTfq6LayoutError::Qwen4Tfq6TooLarge)?;
        total = total
            .checked_add(size)
            .ok_or(MetalTfq6LayoutError::Qwen4Tfq6TooLarge)?;
        total = total
            .checked_add(DESCRIPTORS_BYTES)
            .ok_or(MetalTfq6LayoutError::Qwen4Tfq6TooLarge)?;
    }
    Ok(total)
}

fn val(_err: std::io::Error) -> String {
    // Upstream passes any other stat error through by name; the port keeps
    // a stable placeholder cause rather than borrowing the OS message.
    "StatError".to_string()
}

/// The projection descriptor offset within a layer's descriptor buffer
/// (upstream metal_tfq6_layout.zig:78 offset).
pub fn projection_offset(projection: Projection) -> usize {
    projection.index() * EXPERT_COUNT * DESCRIPTOR_BYTES
}

/// The layer's resident bytes: the mapped sidecar plus descriptors
/// (upstream metal_tfq6_layout.zig:82 residentBytes).
pub fn resident_bytes(sidecar_len: usize) -> Result<usize, MetalTfq6LayoutError> {
    sidecar_len
        .checked_add(DESCRIPTORS_BYTES)
        .ok_or(MetalTfq6LayoutError::Qwen4Tfq6TooLarge)
}

/// The path budget gate (upstream metal_tfq6_layout.zig:101).
pub fn check_budget(sidecar_len: usize, budget: usize) -> Result<(), MetalTfq6LayoutError> {
    if resident_bytes(sidecar_len)? > budget {
        return Err(MetalTfq6LayoutError::Qwen4PathDoesNotFit);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::tfq6_format::{FLAG_A8_HADAMARD, FLAG_HAS_SU, FLAG_HAS_SV, FLAG_PER_ROWBLK_RATE};

    /// upstream metal_tfq6_layout.zig:142's test.
    #[test]
    fn qwen4_metal_tfp6_binding_preserves_the_tensor_activation_flag_and_rejects_fallback() {
        let mut m = Tfp6TensorMeta {
            r: 512,
            c: 2048,
            flags: FLAG_A8_HADAMARD | FLAG_HAS_SU | FLAG_HAS_SV,
            rate_x2: 7,
            word_off: 123,
            ..Tfp6TensorMeta::default()
        };
        let desc = descriptor(&m).expect("descriptor");
        assert_eq!(desc.flags, m.flags);
        assert_eq!(desc.rate_x2, m.rate_x2);
        assert_eq!(desc.word_off, m.word_off);
        m.flags &= !FLAG_A8_HADAMARD;
        assert_eq!(
            descriptor(&m),
            Err(MetalTfq6LayoutError::Qwen4Tfq6ExpectedA8)
        );
        m.flags |= FLAG_A8_HADAMARD | FLAG_PER_ROWBLK_RATE;
        assert_eq!(
            descriptor(&m),
            Err(MetalTfq6LayoutError::Qwen4Tfq6UnsupportedGeometry)
        );
    }

    /// Port-added: the shared slot, descriptor ABI offset and shard name.
    #[test]
    fn the_descriptor_abi_and_shared_slot_match_the_kernel_layout() {
        assert_eq!(std::mem::size_of::<ExpertDesc>(), 40);
        assert_eq!(DESCRIPTOR_BYTES, 40);
        assert_eq!(EXPERT_COUNT, 257);
        assert_eq!(SHARED_ID, 256);
        assert_eq!(DESCRIPTORS_BYTES, 3 * 257 * 40);
        assert_eq!(projection_offset(Projection::Gate), 0);
        assert_eq!(projection_offset(Projection::Up), 257 * 40);
        assert_eq!(projection_offset(Projection::Down), 2 * 257 * 40);
        assert_eq!(shard_name(7), "moe_L07.tffp6");
        assert_eq!(check_budget(0, DESCRIPTORS_BYTES), Ok(()));
        assert_eq!(
            check_budget(0, DESCRIPTORS_BYTES - 1),
            Err(MetalTfq6LayoutError::Qwen4PathDoesNotFit)
        );
    }
}
