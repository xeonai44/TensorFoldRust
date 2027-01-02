//! Declarative CUDA launch geometry (`// MYELIN_BLOCK:` / `// MYELIN_SMEM:`)
//! parser and fail-closed validator.
//!
//! Port of `zig/src/cuda/myelin/launch_spec.zig` (99 lines). The NVRTC
//! sandbox and CUDA Myelin kernel dispatch that consume this geometry stay
//! with the unported device runtime.

/// Declarative launch geometry parsed from a candidate CUDA source.
///
/// Upstream: `launch_spec.zig:5  pub const LaunchSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchSpec {
    pub has_block: bool,
    pub bx: u32,
    pub by: u32,
    pub bz: u32,
    pub smem_bytes: u32,
}

impl Default for LaunchSpec {
    fn default() -> Self {
        LaunchSpec {
            has_block: false,
            bx: 0,
            by: 1,
            bz: 1,
            smem_bytes: 0,
        }
    }
}

impl LaunchSpec {
    /// Upstream: `launch_spec.zig:12  pub fn resolveBlock`.
    #[must_use]
    pub fn resolve_block(&self, def_x: u32, def_y: u32, def_z: u32) -> crate::abi::Dim3 {
        if !self.has_block || self.bx == 0 {
            return crate::abi::Dim3 {
                x: def_x,
                y: def_y,
                z: def_z,
            };
        }
        crate::abi::Dim3 {
            x: self.bx,
            y: self.by.max(1),
            z: self.bz.max(1),
        }
    }

    /// Upstream: `launch_spec.zig:17  pub fn totalThreads`.
    #[must_use]
    pub fn total_threads(&self) -> u64 {
        if !self.has_block {
            return 0;
        }
        u64::from(self.bx) * u64::from(self.by.max(1)) * u64::from(self.bz.max(1))
    }
}

fn trimmed<'a>(bytes: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut start = 0;
    while start < bytes.len() && set.contains(&bytes[start]) {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && set.contains(&bytes[end - 1]) {
        end -= 1;
    }
    &bytes[start..end]
}

fn parse_u32(bytes: &[u8]) -> Option<u32> {
    let text = std::str::from_utf8(bytes).ok()?;
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// Parses `// MYELIN_BLOCK: X[,Y[,Z]]` (or `// MYELIN_TG:`) and
/// `// MYELIN_SMEM: BYTES` (or `// MYELIN_TGEM:`).
///
/// Upstream: `launch_spec.zig:24  pub fn parseLaunchSpec`.
#[must_use]
pub fn parse_launch_spec(src: &[u8]) -> LaunchSpec {
    let mut out = LaunchSpec::default();
    for raw in src.split(|&b| b == b'\n') {
        let line = trimmed(raw, b" \t\r");
        let blk_tag: Option<&[u8]> = if find(line, b"MYELIN_BLOCK:").is_some() {
            Some(b"MYELIN_BLOCK:")
        } else if find(line, b"MYELIN_TG:").is_some() {
            Some(b"MYELIN_TG:")
        } else {
            None
        };
        if let Some(tag) = blk_tag {
            let pos = find(line, tag).expect("tag present");
            let rest = trimmed(&line[pos + tag.len()..], b" \t");
            let mut dims = [0u32, 1, 1];
            for (i, part) in rest.split(|&b| b == b',').take(3).enumerate() {
                dims[i] = parse_u32(trimmed(part, b" \t;")).unwrap_or(0);
            }
            if !out.has_block && dims[0] > 0 {
                out.has_block = true;
                out.bx = dims[0];
                out.by = dims[1].max(1);
                out.bz = dims[2].max(1);
            }
        }
        let sm_tag: Option<&[u8]> = if find(line, b"MYELIN_SMEM:").is_some() {
            Some(b"MYELIN_SMEM:")
        } else if find(line, b"MYELIN_TGEM:").is_some() {
            Some(b"MYELIN_TGEM:")
        } else {
            None
        };
        if let Some(tag) = sm_tag {
            let pos = find(line, tag).expect("tag present");
            let rest = trimmed(&line[pos + tag.len()..], b" \t;");
            let end = rest
                .iter()
                .position(|&b| b == b' ' || b == b'\t' || b == b';')
                .unwrap_or(rest.len());
            if let Some(v) = parse_u32(&rest[..end]) {
                out.smem_bytes = v;
            }
        }
    }
    out
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Fail-closed validation against kernel max threads per block and device
/// opt-in shared memory cap.
///
/// Upstream: `launch_spec.zig:69  pub fn validateLaunchSpec`.
#[must_use]
pub fn validate_launch_spec(
    spec: LaunchSpec,
    max_threads: u32,
    max_smem_bytes: u32,
) -> Option<&'static str> {
    if spec.has_block {
        let tot = spec.total_threads();
        if tot == 0 {
            return Some("MYELIN_BLOCK must specify positive dimensions");
        }
        if tot > u64::from(max_threads) || tot > 1024 {
            return Some("MYELIN_BLOCK exceeds kernel maxThreadsPerBlock");
        }
    }
    if spec.smem_bytes > max_smem_bytes {
        return Some("MYELIN_SMEM exceeds device maxSharedMemoryPerBlockOptin");
    }
    if spec.smem_bytes % 16 != 0 {
        return Some("MYELIN_SMEM must be a multiple of 16 bytes");
    }
    None
}

/// Static safety check ensuring candidate source defines the expected
/// `extern "C" __global__` entry point.
///
/// Upstream: `launch_spec.zig:81  pub fn validateCudaSource`.
#[must_use]
pub fn validate_cuda_source(src: &[u8], entry: &[u8]) -> Option<&'static str> {
    if src.is_empty() || src.len() > 128 * 1024 {
        return Some("CUDA source empty or exceeds 128 KiB limit");
    }
    if find(src, entry).is_none() {
        return Some("CUDA source missing required entry symbol");
    }
    if find(src, b"__global__").is_none() {
        return Some("CUDA source missing __global__ kernel qualifier");
    }
    if find(src, b"#include").is_some() {
        return Some(
            "CUDA Myelin sandbox disallows #include directives (self-contained source only)",
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `launch_spec.zig:89` "cuda launch spec parser and fail-closed
    /// validator".
    #[test]
    fn cuda_launch_spec_parser_and_fail_closed_validator() {
        let s = parse_launch_spec(
            b"// MYELIN_BLOCK: 256, 1, 1\n// MYELIN_SMEM: 8192\nextern \"C\" __global__ void k() {}",
        );
        assert!(s.has_block);
        assert_eq!(256, s.bx);
        assert_eq!(8192, s.smem_bytes);
        assert_eq!(None, validate_launch_spec(s, 1024, 98304));
        assert!(validate_launch_spec(s, 128, 98304).is_some());
        assert!(validate_launch_spec(s, 1024, 4096).is_some());
        assert_eq!(
            None,
            validate_cuda_source(
                b"extern \"C\" __global__ void cuda_silu_mul() {}",
                b"cuda_silu_mul"
            )
        );
        assert!(
            validate_cuda_source(
                b"#include <stdio.h>\n__global__ void cuda_silu_mul() {}",
                b"cuda_silu_mul"
            )
            .is_some()
        );
    }

    /// Port-added: the alternate tag spellings, defaults, clamping and the
    /// source validator's remaining refusals.
    #[test]
    fn alternate_tags_clamp_and_source_limits_refuse() {
        let s = parse_launch_spec(b"  // MYELIN_TG: 0, 4, 4\n// MYELIN_TGEM: 0x10\n");
        assert!(!s.has_block);
        assert_eq!(0, s.smem_bytes);
        assert_eq!(
            crate::abi::Dim3 { x: 8, y: 2, z: 3 },
            LaunchSpec::default().resolve_block(8, 2, 3)
        );
        let s = parse_launch_spec(b"// MYELIN_TG: 64, 0, 2\n// MYELIN_TGEM: 32 rest\n");
        assert_eq!(s.bx, 64);
        assert_eq!(s.by, 1);
        assert_eq!(s.bz, 2);
        assert_eq!(s.smem_bytes, 32);
        assert_eq!(
            Some("MYELIN_SMEM must be a multiple of 16 bytes"),
            validate_launch_spec(
                LaunchSpec {
                    smem_bytes: 8,
                    ..LaunchSpec::default()
                },
                1024,
                98304
            )
        );
        assert!(validate_cuda_source(b"", b"k").is_some());
        assert!(validate_cuda_source(b"void k() {}", b"k").is_some());
        assert!(validate_cuda_source(b"__global__ void k() {}", b"k").is_none());
    }
}
