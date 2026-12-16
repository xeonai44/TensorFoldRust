//! Vulkan launch declarations and unmeasured served-device rows; HIP's record
//! tables use this same audit shape.
//!
//! Port of `zig/src/core/contract/vulkan_records.zig` (73 lines). The record
//! and device literals write out the fields upstream's struct defaults fill.

use crate::contract::limits::{self, VulkanDeviceLimits, VulkanLaunch};

/// One declared launch and, for a planted control, the gate it trips.
///
/// Upstream: `vulkan_records.zig:5  pub const Record`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub launch: VulkanLaunch,
    pub control_gate: Option<u8>,
}

/// A record at one local size, with no shared memory.
const fn rec(name: &'static str, local: [u32; 3], gate: Option<u8>) -> Record {
    Record {
        launch: VulkanLaunch {
            name,
            local_size: local,
            shared_bytes: 0,
        },
        control_gate: gate,
    }
}

/// Live-device LIMITS (M1 Max, M1, M2 Max; Mesa 26.3 Honeykrisp; same values,
/// a row a chip); run logs in the PR.
///
/// Upstream: `vulkan_records.zig:8  fn measuredRow`.
const fn measured_row(chip: &'static str) -> VulkanDeviceLimits {
    VulkanDeviceLimits {
        chip,
        max_compute_work_group_invocations: Some(1024),
        max_compute_work_group_size: Some([1024, 1024, 64]),
        max_compute_shared_memory_size: Some(32768),
        max_storage_buffer_range: Some(2147483647),
        min_storage_buffer_offset_alignment: Some(16),
        subgroup_size: Some(32),
    }
}

/// The served chips, each measured.
///
/// Upstream: `vulkan_records.zig:20  pub const devices`.
pub const DEVICES: &[VulkanDeviceLimits] = &[
    measured_row("G13C (M1 Max)"),
    measured_row("G13G (M1)"),
    measured_row("G14C (M2 Max)"),
];

/// Every declared launch; the `control:` rows are planted faults, one per
/// gate.
///
/// Upstream: `vulkan_records.zig:26  pub const records`.
pub const RECORDS: &[Record] = &[
    rec("qmm_bf16", [256, 1, 1], None),
    rec("qmm_f32", [256, 1, 1], None),
    rec("qmm_q4_vec4", [256, 1, 1], None),
    rec("qmm_q4_tile", [256, 1, 1], None),
    rec("qmm_q4_tile_rows", [256, 1, 1], None),
    rec("qmm_q4_tile_f32", [256, 1, 1], None),
    rec("control:qmm_fmax_nonfinite", [256, 1, 1], Some(1)),
    rec("control:atomic_sum", [256, 1, 1], Some(2)),
    rec("control:scribble_input", [256, 1, 1], Some(2)),
    rec("control:drop_tail", [256, 1, 1], Some(3)),
    rec("control:fp16_accum", [256, 1, 1], Some(4)),
    rec("control:over_limit", [2048, 1, 1], Some(5)),
];

/// How many declared launches a device row does not fit; every row must be
/// measured before the records count as audited.
///
/// Upstream: `vulkan_records.zig:42  pub fn audit`.
///
/// # Errors
/// [`limits::Error::Unmeasured`] for a row with any limit unmeasured.
pub fn audit(row: VulkanDeviceLimits) -> Result<usize, limits::Error> {
    let mut issues = 0;
    for record in RECORDS {
        if !limits::vulkan_fits(&record.launch, &row)? {
            issues += 1;
        }
    }
    Ok(issues)
}

/// Upstream: `vulkan_records.zig:50  test "an unmeasured chip is refused,
/// never treated as permissive"`.
#[test]
fn an_unmeasured_chip_is_refused_never_treated_as_permissive() {
    assert_eq!(
        audit(VulkanDeviceLimits {
            chip: "not yet measured",
            ..VulkanDeviceLimits::default()
        }),
        Err(limits::Error::Unmeasured)
    );
    let mut partial = measured_row("partial");
    partial.subgroup_size = None;
    assert_eq!(audit(partial), Err(limits::Error::Unmeasured));
}

/// Upstream: `vulkan_records.zig:57  test "every served chip fits every real
/// launch and rejects only the planted over-limit control"`.
#[test]
fn every_served_chip_fits_every_real_launch_and_rejects_only_the_planted_over_limit_control() {
    for device in DEVICES {
        assert_eq!(audit(*device).unwrap(), 1);
    }
    for device in DEVICES {
        for record in RECORDS {
            let fits = limits::vulkan_fits(&record.launch, device).unwrap();
            assert_eq!(record.control_gate != Some(5), fits);
        }
    }
}

/// Upstream: `vulkan_records.zig:65  test "the planted controls stay
/// registered, one per gate, in gate order"`.
#[test]
fn the_planted_controls_stay_registered_one_per_gate_in_gate_order() {
    let expected_gates = [1u8, 2, 2, 3, 4, 5];
    let mut control_index = 0;
    for record in RECORDS {
        if let Some(gate) = record.control_gate {
            assert_eq!(expected_gates[control_index], gate);
            control_index += 1;
        }
    }
    assert_eq!(control_index, expected_gates.len());
}
