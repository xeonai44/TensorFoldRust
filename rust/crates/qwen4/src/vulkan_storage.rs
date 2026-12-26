//! Qwen4's shared reader, owning weights and recurrent buffers over the
//! native Vulkan command stream.
//!
//! Port of `zig/src/families/qwen4/vulkan_storage.zig` (83 lines) — the
//! host-testable allocation arithmetic. The `Backend` struct's device
//! buffers, command stream and uploads stay with the Vulkan device tranche.

/// The storage refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VulkanStorageError {
    Qwen4StateRange,
    Qwen4ScratchAlignment,
    Qwen4DeviceContext,
}

impl std::fmt::Display for VulkanStorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VulkanStorageError::Qwen4StateRange => "Qwen4StateRange",
            VulkanStorageError::Qwen4ScratchAlignment => "Qwen4ScratchAlignment",
            VulkanStorageError::Qwen4DeviceContext => "Qwen4DeviceContext",
        })
    }
}

impl std::error::Error for VulkanStorageError {}

/// Word padding also allows a BF16 scalar to back a storage descriptor
/// (upstream vulkan_storage.zig:13 allocationBytes).
pub fn allocation_bytes(n: usize) -> Result<u64, VulkanStorageError> {
    let n = n as u64;
    if n == 0 || n > u64::MAX - 3 {
        return Err(VulkanStorageError::Qwen4StateRange);
    }
    Ok((n + 3) & !3)
}

/// Each writable scratch view must begin in its own descriptor-aligned window
/// (upstream vulkan_storage.zig:19 scratchAlignment). The port passes the
/// device limit in rather than reading a live `vk.Device`.
pub fn scratch_alignment(
    min_storage_buffer_offset_alignment: u64,
) -> Result<usize, VulkanStorageError> {
    let alignment = usize::try_from(min_storage_buffer_offset_alignment)
        .map_err(|_| VulkanStorageError::Qwen4ScratchAlignment)?;
    Ok(alignment.max(16))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// upstream vulkan_storage.zig:79's test.
    #[test]
    fn storage_accounts_for_bf16_tails_without_reinterpreting_logical_lengths() {
        assert_eq!(allocation_bytes(2), Ok(4));
        assert_eq!(allocation_bytes(32768), Ok(32768));
        assert_eq!(
            allocation_bytes(0),
            Err(VulkanStorageError::Qwen4StateRange)
        );
    }

    /// Port-added: the scratch alignment keeps the descriptor minimum of 16.
    #[test]
    fn scratch_alignment_keeps_the_descriptor_minimum() {
        assert_eq!(scratch_alignment(0), Ok(16));
        assert_eq!(scratch_alignment(64), Ok(64));
    }
}
