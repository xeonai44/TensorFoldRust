//! The host routing rule of the hybrid transport: when a variable-length
//! gather of large strides goes RoCE in slot-sized ops.
//!
//! Host subset of `zig/src/fabric/tp/hybrid.zig` (`chunkRoute`) and the pure
//! assertions of `zig/src/families/deepseek_v41/kv/split_roce_test.zig:312`.
//! The RoCE/NCCL transport itself stays a socket/SHM-bound gap.

/// Whether a variable-length gather of `n`-byte strides one op cannot take
/// goes RoCE in slot-sized ops (needs the ABI) (`hybrid.zig:65  pub fn chunkRoute`).
#[must_use]
pub fn chunk_route(chunked_bytes: usize, n: usize, single: bool, abi: bool) -> bool {
    abi && !single && n > 0 && n <= chunked_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors the host half of `split_roce_test.zig:312` test "TF_TP_ROCE_CHUNKED_KB: strides past 1 MiB go RoCE as <= 1 MiB writes, byte-identical to the dense gather".
    #[test]
    fn chunk_route_one_op_strides_stay_single_and_off_past_bound_or_no_abi_go_nccl() {
        // one op's strides stay single; off (0), past the bound or without the kernel's ABI marker: NCCL
        assert!(!chunk_route(20 << 20, 2 << 20, true, true));
        assert!(!chunk_route(0, 2 << 20, false, true));
        assert!(!chunk_route(20 << 20, (20 << 20) + 1, false, true));
        assert!(!chunk_route(20 << 20, 2 << 20, false, false));
        assert!(chunk_route(20 << 20, 20 << 20, false, true));
    }
}
