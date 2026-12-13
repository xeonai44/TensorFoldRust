//! The 120-byte push-constant block shared by every stage 1 Vulkan shader.
//!
//! Port of `zig/src/vulkan/params.zig` (45 lines). The `extern` struct is
//! `repr(C)` and the comptime layout checks are const assertions.

/// `qmm.comp`'s push constants (std430); shaders read the fields each op
/// sets, the rest keep the defaults below.
///
/// Upstream: `params.zig:5  pub const Params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub count: u32,
    pub operation: u32,
    pub lhs_size: u32,
    pub rhs_size: u32,
    pub reduce_size: u32,
    pub output_size: u32,
    pub lhs_offset: u32,
    pub rhs_offset: u32,
    pub output_offset: u32,
    pub aux_size: u32,
    pub aux_offset: u32,
    pub matrix_m: u32,
    pub matrix_n: u32,
    pub matrix_k: u32,
    pub flags: u32,
    pub alpha: f32,
    pub beta: f32,
    pub dims: u32,
    pub shape: [u32; 4],
    pub in_strides: [u32; 4],
    pub out_strides: [u32; 4],
}

impl Default for Params {
    fn default() -> Params {
        Params {
            count: 0,
            operation: 0,
            lhs_size: 0,
            rhs_size: 0,
            reduce_size: 0,
            output_size: 0,
            lhs_offset: 0,
            rhs_offset: 0,
            output_offset: 0,
            aux_size: 0,
            aux_offset: 0,
            matrix_m: 0,
            matrix_n: 0,
            matrix_k: 0,
            flags: 0,
            alpha: 1.0,
            beta: 0.0,
            dims: 0,
            shape: [0; 4],
            in_strides: [0; 4],
            out_strides: [0; 4],
        }
    }
}

/// Push bytes a full-`Params` pipeline (qmm, dequant, gather_take,
/// copy_general) records.
///
/// Upstream: `params.zig:30  pub const push_bytes`.
pub const PUSH_BYTES: u32 = 120;
/// `cast.comp` reads only these first fields (count through output_offset).
///
/// Upstream: `params.zig:32  pub const cast_push_bytes`.
pub const CAST_PUSH_BYTES: u32 = 36;

// qmm.comp's push constant layout: each scalar at 4 * its index, then the
// arrays, then the whole block.
const _: () = {
    assert!(std::mem::offset_of!(Params, count) == 0);
    assert!(std::mem::offset_of!(Params, operation) == 4);
    assert!(std::mem::offset_of!(Params, lhs_size) == 8);
    assert!(std::mem::offset_of!(Params, rhs_size) == 12);
    assert!(std::mem::offset_of!(Params, reduce_size) == 16);
    assert!(std::mem::offset_of!(Params, output_size) == 20);
    assert!(std::mem::offset_of!(Params, lhs_offset) == 24);
    assert!(std::mem::offset_of!(Params, rhs_offset) == 28);
    assert!(std::mem::offset_of!(Params, output_offset) == 32);
    assert!(std::mem::offset_of!(Params, aux_size) == 36);
    assert!(std::mem::offset_of!(Params, aux_offset) == 40);
    assert!(std::mem::offset_of!(Params, matrix_m) == 44);
    assert!(std::mem::offset_of!(Params, matrix_n) == 48);
    assert!(std::mem::offset_of!(Params, matrix_k) == 52);
    assert!(std::mem::offset_of!(Params, flags) == 56);
    assert!(std::mem::offset_of!(Params, alpha) == 60);
    assert!(std::mem::offset_of!(Params, beta) == 64);
    assert!(std::mem::offset_of!(Params, dims) == 68);
    assert!(std::mem::offset_of!(Params, shape) == 72);
    assert!(std::mem::offset_of!(Params, in_strides) == 88);
    assert!(std::mem::offset_of!(Params, out_strides) == 104);
    assert!(std::mem::size_of::<Params>() == PUSH_BYTES as usize);
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `params.zig:41  test "cast reads only the prefix the cast
    /// pipeline records"`.
    #[test]
    fn cast_reads_only_the_prefix_the_cast_pipeline_records() {
        const { assert!(CAST_PUSH_BYTES <= PUSH_BYTES) };
        assert_eq!(CAST_PUSH_BYTES, 36);
    }
}
