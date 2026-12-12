//! Element offsets for the Vulkan TFP6 pipeline; descriptor offsets have a
//! separate device alignment.
//!
//! Port of `zig/src/vulkan/tfq6_abi.zig` (119 lines).

/// A plan field that is invalid or too large.
///
/// Upstream: `tfq6_abi.zig:4  const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    TooLarge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Invalid => "invalid",
            Error::TooLarge => "too large",
        })
    }
}

impl std::error::Error for Error {}

/// The prepared-input geometry.
///
/// Upstream: `tfq6_abi.zig:6  pub const Prepare`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prepare {
    pub rows: u32,
    pub cols: u32,
    pub original_cols: u32,
    pub stride: u32,
    pub tensor_flags: u32,
    pub input_offset: u32,
    pub su_offset: u32,
    pub quant_offset: u32,
    pub scale_offset: u32,
}

/// The input's planned offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparePlan {
    pub groups: [u32; 3],
    pub input: u32,
    pub quant: u32,
    pub scale: u32,
}

impl Prepare {
    /// The dispatch groups and the input, quantized and scale offsets.
    ///
    /// Upstream: `tfq6_abi.zig:17  pub fn plan`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for zero or unaligned geometry or bad flags;
    /// [`Error::TooLarge`] when an offset passes `u32`.
    pub fn plan(self) -> Result<PreparePlan, Error> {
        let original = if self.original_cols == 0 {
            self.cols
        } else {
            self.original_cols
        };
        if self.rows == 0
            || self.cols == 0
            || self.cols % 128 != 0
            || original > self.cols
            || self.stride < original
            || !valid_flags(self.tensor_flags)
        {
            return Err(Error::Invalid);
        }
        let cells = count(u64::from(self.rows) * u64::from(self.cols))?;
        Ok(PreparePlan {
            groups: [self.cols / 128, self.rows, 1],
            input: count(u64::from(self.rows - 1) * u64::from(self.stride) + u64::from(original))?,
            quant: cells / 4,
            scale: cells / 128,
        })
    }
}

/// The projection geometry.
///
/// Upstream: `tfq6_abi.zig:32  pub const Project`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Project {
    pub rows: u32,
    pub cols: u32,
    pub out_cols: u32,
    pub original_out_cols: u32,
    pub out_stride: u32,
    pub rate_x2: u32,
    pub tensor_flags: u32,
    pub weight_offset: u32,
    pub weight_scale_offset: u32,
    pub sv_offset: u32,
    pub quant_offset: u32,
    pub quant_scale_offset: u32,
    pub output_offset: u32,
}

/// The projection's planned offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectPlan {
    pub groups: [u32; 3],
    pub words: u32,
    pub weight_scales: u32,
    pub quant: u32,
    pub quant_scales: u32,
    pub output: u32,
}

impl Project {
    /// The dispatch groups and the weight, scale, quantized, quant-scale and
    /// output offsets.
    ///
    /// Upstream: `tfq6_abi.zig:47  pub fn plan`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for zero or unaligned geometry, bad flags or a rate
    /// outside `[7, 12]`; [`Error::TooLarge`] when an offset passes `u32`.
    pub fn plan(self) -> Result<ProjectPlan, Error> {
        let original = if self.original_out_cols == 0 {
            self.out_cols
        } else {
            self.original_out_cols
        };
        if self.rows == 0
            || self.cols == 0
            || self.out_cols == 0
            || self.cols % 128 != 0
            || self.out_cols % 128 != 0
            || original > self.out_cols
            || self.out_stride < original
            || !valid_flags(self.tensor_flags)
            || self.rate_x2 < 7
            || self.rate_x2 > 12
        {
            return Err(Error::Invalid);
        }
        let cells = count(u64::from(self.rows) * u64::from(self.cols))?;
        let blocks = u64::from(self.cols / 128) * u64::from(self.out_cols / 128);
        Ok(ProjectPlan {
            groups: [self.out_cols / 128, self.rows, 1],
            words: count(blocks * 256 * u64::from(self.rate_x2))?,
            weight_scales: count(blocks)?,
            quant: cells / 4,
            quant_scales: cells / 128,
            output: count(
                u64::from(self.rows - 1) * u64::from(self.out_stride) + u64::from(original),
            )?,
        })
    }
}

/// Whether the tensor flags carry the one required bit and no other.
///
/// Upstream: `tfq6_abi.zig:70  pub fn validFlags`.
pub fn valid_flags(flags: u32) -> bool {
    flags & 8 != 0 && flags & !11u32 == 0
}

fn count(n: u64) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| Error::TooLarge)
}

/// A bound device window around an element slice.
///
/// Upstream: `tfq6_abi.zig:78  pub const Window`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub offset: u64,
    pub bytes: u64,
    pub element_offset: u32,
}

/// Binds the aligned byte range surrounding an element slice. Offsets within
/// that range stay in shader units.
///
/// Upstream: `tfq6_abi.zig:81  pub fn window`.
///
/// # Errors
/// [`Error::Invalid`] for a non-2/4 element, a misaligned base, no elements,
/// or a non-power-of-two alignment; [`Error::TooLarge`] for an overflowing
/// range or element offset.
pub fn window(base: u64, elements: u32, elem: u8, alignment: u64) -> Result<Window, Error> {
    if (elem != 2 && elem != 4)
        || base % u64::from(elem) != 0
        || elements == 0
        || alignment == 0
        || !alignment.is_power_of_two()
    {
        return Err(Error::Invalid);
    }
    let first = base & !(alignment - 1);
    let prefix = base - first;
    let total = prefix
        .checked_add(u64::from(elements) * u64::from(elem))
        .ok_or(Error::TooLarge)?;
    if total > u64::MAX - 3 {
        return Err(Error::TooLarge);
    }
    let element_offset = count(prefix / u64::from(elem))?;
    _ = count(u64::from(element_offset) + u64::from(elements) - 1)?;
    Ok(Window {
        offset: first,
        bytes: total.div_ceil(4) * 4,
        element_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors tfq6_abi.zig:93: native Vulkan TFP6 shapes and odd FP16
    /// calibration descriptor offsets.
    #[test]
    fn tfp6_shapes_and_odd_fp16_descriptor_offsets() {
        let p = Prepare {
            rows: 2,
            cols: 2048,
            original_cols: 2039,
            stride: 2048,
            tensor_flags: 11,
            ..Prepare::default()
        };
        let input = p.plan().expect("plan");
        assert_eq!(input.groups, [16, 2, 1]);
        assert_eq!(input.input, 4087);
        assert_eq!(input.quant, 1024);

        let q = Project {
            rows: 2,
            cols: 2048,
            out_cols: 512,
            original_out_cols: 501,
            out_stride: 520,
            rate_x2: 9,
            tensor_flags: 11,
            ..Project::default()
        };
        let out = q.plan().expect("plan");
        assert_eq!(out.groups, [4, 2, 1]);
        assert_eq!(out.words, 147456);
        assert_eq!(out.output, 1021);
        assert_eq!(
            window(0x4006, 2048, 2, 128),
            Ok(Window {
                offset: 0x4000,
                bytes: 4104,
                element_offset: 3
            })
        );

        let mut bad = q;
        bad.tensor_flags = 15;
        assert_eq!(bad.plan(), Err(Error::Invalid));
        bad.tensor_flags = 11;
        bad.rate_x2 = 6;
        assert_eq!(bad.plan(), Err(Error::Invalid));
    }

    /// Upstream's comptime size assertion.
    #[test]
    fn the_wire_layouts_keep_their_sizes() {
        assert_eq!(std::mem::size_of::<Prepare>(), 36);
        assert_eq!(std::mem::size_of::<Project>(), 52);
    }
}
