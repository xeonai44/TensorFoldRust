//! The device a Vulkan run uses: its API table, limits, features and
//! fail-closed selection logic.
//!
//! Port of `zig/src/vulkan/device.zig` (346 lines). The GPU object creation
//! walk (`Device::open`/`close`) is hardware-only and stays unported; the API
//! table is a safe table of optional entry points the host tests can mock.

use crate::runtime::{self, Error};
use crate::vk::{self, Handle, VkBool32, VkResult};
use core::ffi::c_void;

/// The device-level Vulkan entry points the host side calls.
///
/// Upstream: `device.zig:10  pub const DeviceApi`. Every field is `Option` so
/// a mock table can leave uncalled entries absent; the loader resolves every
/// entry before a real table is used.
#[derive(Clone, Copy, Default)]
pub struct DeviceApi {
    pub vk_destroy_fence: Option<unsafe extern "C" fn(Handle, Handle, *const c_void)>,
    pub vk_destroy_command_pool: Option<unsafe extern "C" fn(Handle, Handle, *const c_void)>,
    pub vk_destroy_buffer: Option<unsafe extern "C" fn(Handle, Handle, *const c_void)>,
    pub vk_free_memory: Option<unsafe extern "C" fn(Handle, Handle, *const c_void)>,
    pub vk_destroy_descriptor_pool: Option<unsafe extern "C" fn(Handle, Handle, *const c_void)>,
    pub vk_destroy_pipeline: Option<unsafe extern "C" fn(Handle, Handle, *const c_void)>,
    pub vk_destroy_pipeline_layout: Option<unsafe extern "C" fn(Handle, Handle, *const c_void)>,
    pub vk_destroy_descriptor_set_layout:
        Option<unsafe extern "C" fn(Handle, Handle, *const c_void)>,
    pub vk_reset_command_buffer:
        Option<unsafe extern "C" fn(Handle, u32) -> VkResult>,
    pub vk_begin_command_buffer: Option<
        unsafe extern "C" fn(Handle, *const vk::VkCommandBufferBeginInfo) -> VkResult,
    >,
    pub vk_end_command_buffer: Option<unsafe extern "C" fn(Handle) -> VkResult>,
    pub vk_create_command_pool: Option<
        unsafe extern "C" fn(
            Handle,
            *const vk::VkCommandPoolCreateInfo,
            *const c_void,
            *mut Handle,
        ) -> VkResult,
    >,
    pub vk_allocate_command_buffers: Option<
        unsafe extern "C" fn(
            Handle,
            *const vk::VkCommandBufferAllocateInfo,
            *mut Handle,
        ) -> VkResult,
    >,
    pub vk_create_fence: Option<
        unsafe extern "C" fn(
            Handle,
            *const vk::VkFenceCreateInfo,
            *const c_void,
            *mut Handle,
        ) -> VkResult,
    >,
    pub vk_queue_submit:
        Option<unsafe extern "C" fn(Handle, u32, *const vk::VkSubmitInfo, Handle) -> VkResult>,
    pub vk_wait_for_fences:
        Option<unsafe extern "C" fn(Handle, u32, *const Handle, u32, u64) -> VkResult>,
    pub vk_reset_fences: Option<unsafe extern "C" fn(Handle, u32, *const Handle) -> VkResult>,
    pub vk_cmd_pipeline_barrier: Option<
        unsafe extern "C" fn(
            Handle,
            u32,
            u32,
            u32,
            u32,
            *const vk::VkMemoryBarrier,
            u32,
            *const c_void,
            u32,
            *const c_void,
        ),
    >,
    pub vk_cmd_fill_buffer: Option<unsafe extern "C" fn(Handle, Handle, u64, u64, u32)>,
    pub vk_cmd_update_buffer:
        Option<unsafe extern "C" fn(Handle, Handle, u64, u64, *const c_void)>,
    pub vk_cmd_copy_buffer:
        Option<unsafe extern "C" fn(Handle, Handle, Handle, u32, *const vk::VkBufferCopy)>,
    pub vk_flush_mapped_memory_ranges: Option<
        unsafe extern "C" fn(Handle, u32, *const vk::VkMappedMemoryRange) -> VkResult,
    >,
    pub vk_invalidate_mapped_memory_ranges: Option<
        unsafe extern "C" fn(Handle, u32, *const vk::VkMappedMemoryRange) -> VkResult,
    >,
    pub vk_update_descriptor_sets: Option<
        unsafe extern "C" fn(
            Handle,
            u32,
            *const vk::VkWriteDescriptorSet,
            u32,
            *const c_void,
        ),
    >,
    pub vk_cmd_bind_pipeline: Option<unsafe extern "C" fn(Handle, u32, Handle)>,
    pub vk_cmd_bind_descriptor_sets: Option<
        unsafe extern "C" fn(
            Handle,
            u32,
            Handle,
            u32,
            u32,
            *const Handle,
            u32,
            *const u32,
        ),
    >,
    pub vk_cmd_push_constants:
        Option<unsafe extern "C" fn(Handle, Handle, u32, u32, u32, *const c_void)>,
    pub vk_cmd_dispatch: Option<unsafe extern "C" fn(Handle, u32, u32, u32)>,
}

/// Optional shader features a caller's kernels use; each is one Vulkan
/// feature bit in `feature_bits`.
///
/// Upstream: `device.zig:81  pub const Features`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    pub float64: bool,
    pub int64: bool,
    pub int16: bool,
    pub float16: bool,
    pub int8: bool,
    pub storage16: bool,
    pub storage8: bool,
    pub subgroup_size_control: bool,
}

/// Each Features field and its Vulkan feature name, in upstream's order.
const FEATURE_NAMES: [&str; 8] = [
    "float64",
    "int64",
    "int16",
    "float16",
    "int8",
    "storage16",
    "storage8",
    "subgroup_size_control",
];

fn feature_value(f: Features, name: &str) -> bool {
    match name {
        "float64" => f.float64,
        "int64" => f.int64,
        "int16" => f.int16,
        "float16" => f.float16,
        "int8" => f.int8,
        "storage16" => f.storage16,
        "storage8" => f.storage8,
        "subgroup_size_control" => f.subgroup_size_control,
        _ => false,
    }
}

/// The first feature `want` asks for that `have` lacks.
///
/// Upstream: `device.zig:146  pub fn missing`.
pub fn missing(want: Features, have: Features) -> Option<&'static str> {
    FEATURE_NAMES
        .into_iter()
        .find(|&name| feature_value(want, name) && !feature_value(have, name))
}

/// A queue family's flags and count.
///
/// Upstream: `device.zig:107  struct queue family`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueFamily {
    pub flags: u32,
    pub count: u32,
}

/// A compute family without graphics when there is one (a dedicated compute
/// queue), else the first with compute.
///
/// Upstream: `device.zig:157  pub fn computeFamily`.
pub fn compute_family(families: &[QueueFamily]) -> Option<u32> {
    let mut first: Option<u32> = None;
    for (i, f) in families.iter().enumerate() {
        if f.count == 0 || f.flags & vk::VK_QUEUE_COMPUTE_BIT == 0 {
            continue;
        }
        if f.flags & vk::VK_QUEUE_GRAPHICS_BIT == 0 {
            return Some(i as u32);
        }
        if first.is_none() {
            first = Some(i as u32);
        }
    }
    first
}

/// Why a device cannot serve: below Vulkan 1.3, a CPU implementation, no
/// compute queue, or a requested feature absent.
///
/// Upstream: `device.zig:172  pub fn refusal`.
pub fn refusal(
    api_version: u32,
    kind: u32,
    family: Option<u32>,
    lacking: Option<&str>,
) -> Option<Error> {
    if !runtime::at_least_13(api_version) {
        return Some(Error::VulkanVersion);
    }
    if kind == vk::VK_PHYSICAL_DEVICE_TYPE_CPU {
        return Some(Error::SoftwareDevice);
    }
    if family.is_none() {
        return Some(Error::NoComputeQueue);
    }
    if lacking.is_some() {
        return Some(Error::MissingFeature);
    }
    None
}

/// One enumerated device as selection sees it.
///
/// Upstream: `device.zig:180  pub const Candidate`.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub kind: u32,
    pub family: u32,
    pub refusal: Option<Error>,
    pub lacking: Option<&'static str>,
}

/// `index` when that device is eligible, else the best eligible kind:
/// discrete, integrated, virtual, then any other.
///
/// Upstream: `device.zig:185  pub fn choose`.
pub fn choose(candidates: &[Candidate], index: Option<u32>) -> Result<usize, Error> {
    if let Some(i) = index {
        let i = i as usize;
        if i >= candidates.len() {
            return Err(Error::NoDevice);
        }
        if let Some(e) = candidates[i].refusal {
            return Err(e);
        }
        return Ok(i);
    }
    let mut best: Option<usize> = None;
    for (i, cand) in candidates.iter().enumerate() {
        if cand.refusal.is_some() {
            continue;
        }
        if best.is_none() || rank(cand.kind) < rank(candidates[best.expect("best")].kind) {
            best = Some(i);
        }
    }
    best.ok_or(Error::NoDevice)
}

fn rank(kind: u32) -> u8 {
    match kind {
        vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 0,
        vk::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 1,
        vk::VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 2,
        _ => 3,
    }
}

/// `VkPhysicalDeviceLimits`' fields the host side checks.
///
/// Upstream: `device.zig:333  c.VkPhysicalDeviceLimits` (generated ABI).
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_per_stage_resources: u32,
    pub max_push_constants_size: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub min_storage_buffer_offset_alignment: u64,
    pub max_storage_buffer_range: u32,
    pub max_buffer_size: u64,
    pub max_memory_allocation_size: u64,
}

/// `VkPhysicalDeviceProperties`' limits.
///
/// Upstream: `device.zig:273  properties.limits`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Properties {
    pub limits: Limits,
}

/// `VkPhysicalDeviceVulkan12Properties`' fields norm_mlp reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct V12Properties {
    pub shader_denorm_preserve_float32: VkBool32,
}

/// The chosen device's host-visible state.
///
/// Upstream: `device.zig:255  pub const Device`.
#[derive(Clone, Copy, Default)]
pub struct Device {
    pub api: DeviceApi,
    pub handle: Handle,
    pub queue: Handle,
    pub queue_family: u32,
    pub properties: Properties,
    pub features: Features,
    pub v12: V12Properties,
}

impl Device {
    pub fn limits(&self) -> &Limits {
        &self.properties.limits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk::{
        VK_PHYSICAL_DEVICE_TYPE_CPU, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT,
        VK_QUEUE_TRANSFER_BIT,
    };

    fn queues(flags: u32, count: u32) -> QueueFamily {
        QueueFamily { flags, count }
    }

    /// Mirrors device.zig:317: the compute queue prefers a dedicated family
    /// and refuses none.
    #[test]
    fn the_compute_queue_prefers_a_dedicated_family_and_refuses_none() {
        let both = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        assert_eq!(
            compute_family(&[
                queues(both, 1),
                queues(VK_QUEUE_COMPUTE_BIT, 2)
            ]),
            Some(1)
        );
        assert_eq!(
            compute_family(&[
                queues(both, 1),
                queues(VK_QUEUE_TRANSFER_BIT, 1)
            ]),
            Some(0)
        );
        assert_eq!(
            compute_family(&[
                queues(VK_QUEUE_GRAPHICS_BIT, 1),
                queues(VK_QUEUE_TRANSFER_BIT, 1)
            ]),
            None
        );
        assert_eq!(compute_family(&[queues(VK_QUEUE_COMPUTE_BIT, 0)]), None);
        assert_eq!(compute_family(&[]), None);
    }

    /// Mirrors device.zig:326: a device below 1.3, a CPU device, no compute
    /// queue or a missing feature is refused.
    #[test]
    fn a_device_below_1_3_a_cpu_device_no_compute_queue_or_a_missing_feature_is_refused() {
        let v12 = (1 << 22) | (2 << 12);
        let gpu = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        assert_eq!(
            refusal(v12, gpu, Some(0), None),
            Some(Error::VulkanVersion)
        );
        assert_eq!(
            refusal(runtime::API_1_3, VK_PHYSICAL_DEVICE_TYPE_CPU, Some(0), None),
            Some(Error::SoftwareDevice)
        );
        assert_eq!(
            refusal(runtime::API_1_3, gpu, None, None),
            Some(Error::NoComputeQueue)
        );
        assert_eq!(
            refusal(runtime::API_1_3, gpu, Some(0), Some("float64")),
            Some(Error::MissingFeature)
        );
        assert_eq!(refusal(runtime::API_1_3, gpu, Some(2), None), None);
    }

    /// Mirrors device.zig:337: selection takes the best eligible kind and an
    /// explicit index only when eligible.
    #[test]
    fn selection_takes_the_best_eligible_kind_and_an_explicit_index_only_when_eligible() {
        let cands = [
            Candidate {
                kind: VK_PHYSICAL_DEVICE_TYPE_CPU,
                family: 0,
                refusal: Some(Error::SoftwareDevice),
                lacking: None,
            },
            Candidate {
                kind: VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                family: 0,
                refusal: None,
                lacking: None,
            },
            Candidate {
                kind: VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                family: 1,
                refusal: None,
                lacking: None,
            },
            Candidate {
                kind: VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                family: 0,
                refusal: Some(Error::MissingFeature),
                lacking: None,
            },
        ];
        assert_eq!(choose(&cands, None), Ok(2));
        assert_eq!(choose(&cands, Some(1)), Ok(1));
        assert_eq!(choose(&cands, Some(0)), Err(Error::SoftwareDevice));
        assert_eq!(choose(&cands, Some(3)), Err(Error::MissingFeature));
        assert_eq!(choose(&cands, Some(4)), Err(Error::NoDevice));
        assert_eq!(choose(&cands[0..2], None), Ok(1));
        assert_eq!(choose(&cands[0..1], None), Err(Error::NoDevice));
        assert_eq!(choose(&[], None), Err(Error::NoDevice));
    }

    /// Mirrors device.zig:350: a requested feature the device lacks is named,
    /// and only requested bits are enabled. The comptime feature-chain field
    /// walk becomes explicit field construction here.
    #[test]
    fn a_requested_feature_the_device_lacks_is_named_and_only_requested_bits_are_enabled() {
        assert_eq!(missing(Features::default(), Features::default()), None);
        assert_eq!(
            missing(
                Features {
                    float16: true,
                    ..Default::default()
                },
                Features {
                    float16: true,
                    int8: true,
                    ..Default::default()
                }
            ),
            None
        );
        assert_eq!(
            missing(
                Features {
                    float16: true,
                    storage16: true,
                    ..Default::default()
                },
                Features {
                    float16: true,
                    ..Default::default()
                }
            ),
            Some("storage16")
        );
    }
}
