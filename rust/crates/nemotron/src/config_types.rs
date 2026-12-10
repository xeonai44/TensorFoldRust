//! Config refusal text and affine matrix widths shared by the Nemotron
//! backends.
//!
//! Port of `zig/src/families/nemotron/config_types.zig` (35 lines).

/// Why a check refused the checkpoint, kept for the caller's log line
/// (nemotron config_types.zig:5 Why). The port shares the core's reason
/// record: the same 320-byte cut.
pub use tensorfold_core::modelopt::Why;

/// One matrix's MLX affine width: `bits` per weight, a scale and a bias for
/// each `group` of them (config_types.zig:23 Width).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Width {
    pub bits: u8,
    pub group: u16,
}

impl Default for Width {
    fn default() -> Self {
        Width { bits: 4, group: 64 }
    }
}

impl Width {
    /// The width the 4-bit kernels read (lane tiles, the expert kernels, the
    /// embedding); others take the row kernels (config_types.zig:28 four).
    pub fn four(self) -> bool {
        self.bits == 4 && self.group == 64
    }

    /// A width the core's affine kernels unpack: 2 to 8 bits but 7, in
    /// groups of 32, 64 or 128 (config_types.zig:33 readable).
    pub fn readable(self) -> bool {
        (2..=8).contains(&self.bits) && self.bits != 7 && matches!(self.group, 32 | 64 | 128)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_four_bit_kernel_width() {
        assert_eq!(Width::default(), Width { bits: 4, group: 64 });
        assert!(Width::default().four());
        assert!(!Width { bits: 4, group: 32 }.four());
    }

    #[test]
    fn readable_admits_two_to_eight_bits_but_seven_in_whole_groups() {
        for (bits, group, want) in [
            (2u8, 32u16, true),
            (8, 128, true),
            (4, 64, true),
            (7, 64, false),
            (1, 64, false),
            (9, 64, false),
            (4, 16, false),
            (4, 256, false),
        ] {
            assert_eq!(Width { bits, group }.readable(), want, "{bits}/{group}");
        }
    }
}
