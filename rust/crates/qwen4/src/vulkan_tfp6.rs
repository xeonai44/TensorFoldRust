//! The native Vulkan provider of owning sidecar buffers and uniform Qwen4
//! projection ranges.
//!
//! Port of `zig/src/families/qwen4/vulkan_tfp6.zig` (189 lines) — the host
//! descriptor, shard checks, sidecar path and the prepare/project parameter
//! records. Device buffer allocation and uploads stay with the Vulkan device
//! tranche.

use tensorfold_core::tfq6_format::{self, Tfp6Header, Tfp6TensorMeta};
use tensorfold_core::tfq6_moe_layout::{self, Expert};
use tensorfold_vulkan::tfq6_a8::{Prepare, Project};

/// Upstream vulkan_tfp6.zig:10-11 constants.
pub const LAYERS: usize = 40;
pub const GEOMETRY: tfq6_moe_layout::Geometry = tfq6_moe_layout::Geometry {
    experts: 256,
    hidden: 2048,
    intermediate: 512,
    shared_intermediate: Some(512),
};

/// One projection of an expert (upstream vulkan_tfp6.zig:13 Role).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Gate,
    Up,
    Down,
}

impl Role {
    pub fn index(self) -> usize {
        match self {
            Role::Gate => 0,
            Role::Up => 1,
            Role::Down => 2,
        }
    }
}

/// The provider's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VulkanTfp6Error {
    VulkanTfq6RequiresA8,
    VulkanTfq6UnsupportedFormat,
    VulkanTfq6ExpertOutOfRange,
    VulkanTfq6RequiresSingleRank,
    VulkanTfq6NoRoom,
    VulkanTfq6TooLarge,
    InvalidTfq6Shard,
    MissingTfq6ExpertProjection,
}

impl std::fmt::Display for VulkanTfp6Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VulkanTfp6Error::VulkanTfq6RequiresA8 => "VulkanTfq6RequiresA8",
            VulkanTfp6Error::VulkanTfq6UnsupportedFormat => "VulkanTfq6UnsupportedFormat",
            VulkanTfp6Error::VulkanTfq6ExpertOutOfRange => "VulkanTfq6ExpertOutOfRange",
            VulkanTfp6Error::VulkanTfq6RequiresSingleRank => "VulkanTfq6RequiresSingleRank",
            VulkanTfp6Error::VulkanTfq6NoRoom => "VulkanTfq6NoRoom",
            VulkanTfp6Error::VulkanTfq6TooLarge => "VulkanTfq6TooLarge",
            VulkanTfp6Error::InvalidTfq6Shard => "InvalidTfq6Shard",
            VulkanTfp6Error::MissingTfq6ExpertProjection => {
                "MissingTfq6ExpertProjection"
            }
        })
    }
}

impl std::error::Error for VulkanTfp6Error {}

/// Copy of the validated tensor metadata; device buffers are selected by
/// the owning layer (upstream vulkan_tfp6.zig:16 Descriptor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub weight_offset: u64,
    pub scale_offset: u64,
    pub su_offset: Option<u64>,
    pub sv_offset: Option<u64>,
    pub k: u32,
    pub n: u32,
    pub rate_x2: u32,
    pub flags: u32,
}

impl Descriptor {
    /// upstream vulkan_tfp6.zig:26 from.
    pub fn from(
        h: &Tfp6Header,
        m: &Tfp6TensorMeta,
    ) -> Result<Descriptor, VulkanTfp6Error> {
        if !m.has_a8() {
            return Err(VulkanTfp6Error::VulkanTfq6RequiresA8);
        }
        if m.is_mixed()
            || !(7..=12).contains(&m.rate_x2)
            || m.r != m.orig_r()
            || m.c != m.orig_c()
        {
            return Err(VulkanTfp6Error::VulkanTfq6UnsupportedFormat);
        }
        Ok(Descriptor {
            weight_offset: byte_offset(h.off_weights, m.word_off, 4)?,
            scale_offset: byte_offset(h.off_scales, m.sc_off as u64, 2)?,
            su_offset: if m.has_su() {
                Some(byte_offset(h.off_su_sv, m.su_off as u64, 2)?)
            } else {
                None
            },
            sv_offset: if m.has_sv() {
                Some(byte_offset(h.off_su_sv, m.sv_off as u64, 2)?)
            } else {
                None
            },
            k: m.c,
            n: m.r,
            rate_x2: m.rate_x2,
            flags: m.flags,
        })
    }

    /// upstream vulkan_tfp6.zig:42 prepare.
    pub fn prepare(self, rows: u32, stride: u32) -> Prepare {
        Prepare {
            rows,
            cols: self.k,
            original_cols: self.k,
            stride,
            tensor_flags: self.flags,
            ..Prepare::default()
        }
    }

    /// upstream vulkan_tfp6.zig:46 project.
    pub fn project(self, rows: u32, stride: u32) -> Project {
        Project {
            rows,
            cols: self.k,
            out_cols: self.n,
            original_out_cols: self.n,
            out_stride: stride,
            rate_x2: self.rate_x2,
            tensor_flags: self.flags,
            ..Project::default()
        }
    }
}

/// upstream vulkan_tfp6.zig:59 byteOffset; the port names the overflow as a
/// refusal instead of upstream's inferred `error.Overflow`.
fn byte_offset(start: u64, elem: u64, width: u64) -> Result<u64, VulkanTfp6Error> {
    elem.checked_mul(width)
        .and_then(|v| start.checked_add(v))
        .ok_or(VulkanTfp6Error::VulkanTfq6TooLarge)
}

/// One expert's three descriptors (upstream vulkan_tfp6.zig:63 pair).
pub fn pair(
    h: &Tfp6Header,
    e: &Expert,
) -> Result<[Descriptor; 3], VulkanTfp6Error> {
    Ok([
        Descriptor::from(h, &e.gate)?,
        Descriptor::from(h, &e.up)?,
        Descriptor::from(h, &e.down)?,
    ])
}

/// The layer's shard-size gate (upstream vulkan_tfp6.zig:110 shardSize).
pub fn shard_size(size: u64, is_file: bool) -> Result<u64, VulkanTfp6Error> {
    if !is_file || size < tfq6_format::ALIGN_16K as u64 || size % tfq6_format::ALIGN_16K as u64 != 0 {
        return Err(VulkanTfp6Error::InvalidTfq6Shard);
    }
    Ok(size)
}

/// The checkpoint's shard path (upstream vulkan_tfp6.zig:116 shardPath).
pub fn shard_path(dir: &std::path::Path, layer: usize) -> std::path::PathBuf {
    dir.join(format!("moe_L{layer:02}.tffp6"))
}

/// The provider's shared-expert slot (upstream vulkan_tfp6.zig:136
/// shared_expert).
pub const SHARED_EXPERT: usize = GEOMETRY.experts as usize;

/// The aggregate room gate (upstream vulkan_tfp6.zig:141). A single rank is
/// required and the manifest must fit the room left by the dense path.
pub fn check_room(
    total_bytes: u64,
    room: u64,
    ranks: u32,
) -> Result<(), VulkanTfp6Error> {
    if ranks != 1 {
        return Err(VulkanTfp6Error::VulkanTfq6RequiresSingleRank);
    }
    if total_bytes > room {
        return Err(VulkanTfp6Error::VulkanTfq6NoRoom);
    }
    Ok(())
}

/// The host descriptor inventory for a layer (upstream vulkan_tfp6.zig:85-88):
/// one slot per routed expert and the shared expert last.
pub fn descriptors(
    h: &Tfp6Header,
    layer: &tfq6_moe_layout::Layer<'_>,
) -> Result<Vec<[Descriptor; 3]>, VulkanTfp6Error> {
    let mut out = Vec::with_capacity(GEOMETRY.experts as usize + 1);
    for e in &layer.routed {
        out.push(pair(h, e)?);
    }
    let shared = layer
        .shared
        .as_ref()
        .ok_or(VulkanTfp6Error::MissingTfq6ExpertProjection)?;
    out.push(pair(h, shared)?);
    Ok(out)
}

/// One layer's descriptor lookup (upstream vulkan_tfp6.zig:95 descriptor).
pub fn descriptor_at(
    descriptors: &[[Descriptor; 3]],
    expert: usize,
    role: Role,
) -> Result<Descriptor, VulkanTfp6Error> {
    if expert >= descriptors.len() {
        return Err(VulkanTfp6Error::VulkanTfq6ExpertOutOfRange);
    }
    Ok(descriptors[expert][role.index()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::tfq6_format::{
        FLAG_A8_HADAMARD, FLAG_HAS_SU, FLAG_HAS_SV, FLAG_PER_ROWBLK_RATE,
    };

    /// upstream vulkan_tfp6.zig:164's test.
    #[test]
    fn vulkan_tfp6_descriptor_binds_the_exact_packed_and_calibration_offsets_and_refuses_a16_or_mixed_layout()
    {
        let h = Tfp6Header {
            off_weights: 49152,
            off_scales: 16384,
            off_su_sv: 32768,
            ..Tfp6Header::default()
        };
        let mut m = Tfp6TensorMeta {
            r: 512,
            c: 2048,
            word_off: 160,
            sc_off: 11,
            su_off: 3,
            sv_off: 2071,
            flags: FLAG_HAS_SU | FLAG_HAS_SV | FLAG_A8_HADAMARD,
            rate_x2: 9,
            ..Tfp6TensorMeta::default()
        };
        let d = Descriptor::from(&h, &m).expect("descriptor");
        assert_eq!(d.weight_offset, 49792);
        assert_eq!(d.scale_offset, 16406);
        assert_eq!(d.su_offset, Some(32774));
        assert_eq!(d.sv_offset, Some(36910));
        assert_eq!(d.prepare(2, 2048).plan().expect("prepare plan").quant, 1024);
        assert_eq!(
            d.project(2, 512).plan().expect("project plan").words,
            147456
        );
        m.flags &= !FLAG_A8_HADAMARD;
        assert_eq!(
            Descriptor::from(&h, &m),
            Err(VulkanTfp6Error::VulkanTfq6RequiresA8)
        );
        m.flags |= FLAG_A8_HADAMARD | FLAG_PER_ROWBLK_RATE;
        assert_eq!(
            Descriptor::from(&h, &m),
            Err(VulkanTfp6Error::VulkanTfq6UnsupportedFormat)
        );
    }

    /// Port-added: the shard name, size gate and room/rank gate.
    #[test]
    fn the_shard_gate_and_single_rank_room_gate_match_the_provider() {
        assert_eq!(
            shard_path(std::path::Path::new("ckpt"), 3),
            std::path::PathBuf::from("ckpt/moe_L03.tffp6")
        );
        assert_eq!(shard_size(16384, true), Ok(16384));
        assert_eq!(
            shard_size(16384, false),
            Err(VulkanTfp6Error::InvalidTfq6Shard)
        );
        assert_eq!(
            shard_size(16385, true),
            Err(VulkanTfp6Error::InvalidTfq6Shard)
        );
        assert_eq!(
            check_room(10, 10, 1),
            Ok(())
        );
        assert_eq!(
            check_room(10, 10, 2),
            Err(VulkanTfp6Error::VulkanTfq6RequiresSingleRank)
        );
        assert_eq!(
            check_room(11, 10, 1),
            Err(VulkanTfp6Error::VulkanTfq6NoRoom)
        );
    }
}
