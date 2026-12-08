//! The MTP head's router and shared-expert gate widths, as their own
//! tensors' shapes declare them.
//!
//! Port of `zig/src/families/qwen27/mtp_widths.zig` (44 lines).

/// An affine width: bits a code, values a group (upstream mtp_widths.zig:4
/// Width).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Width {
    pub bits: u8,
    pub group: u16,
}

/// The MTP width refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidthError {
    BadNativeTensor,
    BadAffine,
    SharedGateWidth,
    UncheckedRoutedWidth,
}

impl std::fmt::Display for WidthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WidthError::BadNativeTensor => "BadNativeTensor",
            WidthError::BadAffine => "BadAffine",
            WidthError::SharedGateWidth => "SharedGateWidth",
            WidthError::UncheckedRoutedWidth => "UncheckedRoutedWidth",
        })
    }
}

impl std::error::Error for WidthError {}

/// The affine width an MLX triple of `k` columns declares: packed u32 words
/// [n, k * bits / 32], scales [n, k / group] (upstream mtp_widths.zig:7
/// declared).
pub fn declared(k: usize, weight: &[usize], scales: &[usize]) -> Result<Width, WidthError> {
    if weight.len() != 2 || scales.len() != 2 || k == 0 || scales[1] == 0 || weight[0] != scales[0] {
        return Err(WidthError::BadNativeTensor);
    }
    if weight[1]
        .checked_mul(32)
        .ok_or(WidthError::BadNativeTensor)?
        % k
        != 0
        || k % scales[1] != 0
    {
        return Err(WidthError::BadNativeTensor);
    }
    let bits = weight[1] * 32 / k;
    let group = k / scales[1];
    if ![2usize, 3, 4, 5, 6, 8].contains(&bits) {
        return Err(WidthError::BadAffine);
    }
    if ![32usize, 64, 128].contains(&group) {
        return Err(WidthError::BadAffine);
    }
    Ok(Width {
        bits: bits as u8,
        group: group as u16,
    })
}

/// One width for both (the router matrix stacks the gate's row under the
/// experts'), at a width the routed kernels run (upstream mtp_widths.zig:19
/// routed).
pub fn routed(router: Width, gate: Width, bits: &[u8], group: u16) -> Result<Width, WidthError> {
    if router.bits != gate.bits || router.group != gate.group {
        return Err(WidthError::SharedGateWidth);
    }
    if !bits.contains(&router.bits) || router.group != group {
        return Err(WidthError::UncheckedRoutedWidth);
    }
    Ok(router)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_4_bit_or_8_bit_g64_router_is_read_as_its_file_declares_and_a_gate_of_another_width_is_refused() {
        // upstream mtp_widths.zig:29's test
        let k = 2048; // the 35B's hidden width
        let four = declared(k, &[256, k * 4 / 32], &[256, k / 64]).unwrap();
        let eight = declared(k, &[256, k * 8 / 32], &[256, k / 64]).unwrap();
        assert_eq!(four, Width { bits: 4, group: 64 });
        assert_eq!(eight, Width { bits: 8, group: 64 });
        let gate4 = declared(k, &[1, k * 4 / 32], &[1, k / 64]).unwrap();
        let gate8 = declared(k, &[1, k * 8 / 32], &[1, k / 64]).unwrap();
        let kernels = [4u8, 8];
        assert_eq!(routed(four, gate4, &kernels, 64), Ok(four));
        assert_eq!(routed(eight, gate8, &kernels, 64), Ok(eight));
        assert_eq!(routed(four, gate8, &kernels, 64), Err(WidthError::SharedGateWidth));
        assert_eq!(routed(eight, gate4, &kernels, 64), Err(WidthError::SharedGateWidth));
        let six = declared(k, &[256, k * 6 / 32], &[256, k / 64]).unwrap();
        assert_eq!(routed(six, six, &kernels, 64), Err(WidthError::UncheckedRoutedWidth));
        let g32 = declared(k, &[256, k * 4 / 32], &[256, k / 32]).unwrap();
        assert_eq!(routed(g32, g32, &kernels, 64), Err(WidthError::UncheckedRoutedWidth));
        assert_eq!(declared(k, &[256, 7], &[256, k / 64]), Err(WidthError::BadNativeTensor));
        assert_eq!(declared(k, &[256, k * 4 / 32], &[255, k / 64]), Err(WidthError::BadNativeTensor));
        assert_eq!(declared(k, &[256, k * 7 / 32], &[256, k / 64]), Err(WidthError::BadAffine));
    }
}
