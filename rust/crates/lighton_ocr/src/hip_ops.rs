//! LightOnOCR HIP primitive host geometry: image grids, checked address ranges,
//! disjoint output/input checks, point shapes and inverse frequencies.
//!
//! Port of the host-portable part of `zig/src/families/lighton_ocr/backend/hip/ops.zig`
//! (269 lines): `threads`/`max_grid`/`max_rows`/`head_dim`, `inverseFrequencies`,
//! `Grid`, `Range`/`checked`/`disjoint`, `pointShape`/`pointAliases` and the host
//! walk at `:258`. The `Kernels` module loader, every HIP launch wrapper and
//! `sameRuntime` device-runtime checks stay hardware-bound gaps.

pub const THREADS: usize = 256;
pub const MAX_GRID: usize = 110;
pub const MAX_ROWS: usize = 16384;
pub const HEAD_DIM: usize = 64;

/// Upstream: `ops.zig:28  error.ImageGrid` / `RowShape` / `Aliasing` / `RotaryShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RotaryShape,
    ImageGrid,
    RowShape,
    Aliasing,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::RotaryShape => "RotaryShape",
            Error::ImageGrid => "ImageGrid",
            Error::RowShape => "RowShape",
            Error::Aliasing => "Aliasing",
        })
    }
}

impl std::error::Error for Error {}

/// The checkpoint's inverse frequencies, height first then width: alternate entries of
/// theta^(-2j / dim).
///
/// Upstream: `ops.zig:10  pub fn inverseFrequencies`.
pub fn inverse_frequencies(out: &mut [f32], theta: f32) -> Result<(), Error> {
    if out.len() != HEAD_DIM / 2 || !theta.is_finite() || theta <= 0.0 {
        return Err(Error::RotaryShape);
    }
    let quarter = HEAD_DIM / 4;
    for j in 0..quarter {
        let eh = (4 * j) as f32 / HEAD_DIM as f32;
        let ew = (4 * j + 2) as f32 / HEAD_DIM as f32;
        out[j] = 1.0 / theta.powf(eh);
        out[quarter + j] = 1.0 / theta.powf(ew);
    }
    Ok(())
}

/// One image's raster patch grid; only complete 2x2 groups become decoder rows.
///
/// Upstream: `ops.zig:21  pub const Grid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub h: usize,
    pub w: usize,
}

impl Grid {
    /// Upstream: `ops.zig:25  pub fn init`.
    pub fn init(h: usize, w: usize) -> Result<Grid, Error> {
        if h == 0 || w == 0 || h > MAX_GRID || w > MAX_GRID {
            return Err(Error::ImageGrid);
        }
        Ok(Grid { h, w })
    }

    /// Upstream: `ops.zig:30  pub fn rows`.
    #[must_use]
    pub fn rows(self) -> usize {
        self.h * self.w
    }

    /// Upstream: `ops.zig:34  pub fn tokens`.
    #[must_use]
    pub fn tokens(self) -> usize {
        (self.h / 2) * (self.w / 2)
    }

    /// Upstream: `ops.zig:38  pub fn tableBytes`.
    #[must_use]
    pub fn table_bytes(self) -> usize {
        self.rows() * (HEAD_DIM / 2) * 2
    }

    /// Upstream: `ops.zig:42  pub fn mergedBytes`.
    pub fn merged_bytes(self, width: usize) -> Result<usize, Error> {
        if width == 0 || width > i32::MAX as usize {
            return Err(Error::RowShape);
        }
        (self.tokens() * 8)
            .checked_mul(width)
            .ok_or(Error::RowShape)
    }
}

/// A device byte range `{ ptr, len }`, checked before any launch.
///
/// Upstream: `ops.zig:49  const Range`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub ptr: u64,
    pub len: usize,
}

/// Upstream: `ops.zig:51  fn checked`.
pub fn checked(r: Range) -> Result<(), Error> {
    if r.ptr == 0 || r.ptr % 2 != 0 {
        return Err(Error::RowShape);
    }
    r.ptr.checked_add(r.len as u64).ok_or(Error::RowShape)?;
    Ok(())
}

/// Upstream: `ops.zig:57  fn disjoint`.
pub fn disjoint(outputs: &[Range], inputs: &[Range]) -> Result<(), Error> {
    for (i, out) in outputs.iter().enumerate() {
        checked(*out)?;
        for input in inputs {
            checked(*input)?;
            if out.ptr < input.ptr + input.len as u64 && input.ptr < out.ptr + out.len as u64 {
                return Err(Error::Aliasing);
            }
        }
        for other in &outputs[..i] {
            if out.ptr < other.ptr + other.len as u64 && other.ptr < out.ptr + out.len as u64 {
                return Err(Error::Aliasing);
            }
        }
    }
    Ok(())
}

/// Upstream: `ops.zig:226  fn pointShape`.
pub fn point_shape(rows: usize, width: usize) -> Result<usize, Error> {
    if width == 0 || width > 4096 || rows > MAX_ROWS {
        return Err(Error::RowShape);
    }
    Ok(rows * width)
}

/// Upstream: `ops.zig:231  fn pointAliases`.
pub fn point_aliases(out: u64, inputs: &[u64], bytes: usize) -> Result<(), Error> {
    checked(Range {
        ptr: out,
        len: bytes,
    })?;
    for &input in inputs {
        checked(Range {
            ptr: input,
            len: bytes,
        })?;
        if input != out && out < input + bytes as u64 && input < out + bytes as u64 {
            return Err(Error::Aliasing);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `ops.zig:258` test "LightOn HIP ops: actual image geometry and disjoint
    /// ranges are checked without a device".
    #[test]
    fn light_on_hip_ops_actual_image_geometry_and_disjoint_ranges_are_checked_without_a_device() {
        let grid = Grid::init(3, 5).unwrap();
        assert_eq!(15, grid.rows());
        assert_eq!(2, grid.tokens());
        assert_eq!(16384, grid.merged_bytes(1024).unwrap());
        assert_eq!(Err(Error::ImageGrid), Grid::init(111, 110));
        assert_eq!(Err(Error::RowShape), point_shape(1, 4097));
        assert_eq!(
            Err(Error::Aliasing),
            disjoint(
                &[Range {
                    ptr: 0x1000,
                    len: 8
                }],
                &[Range {
                    ptr: 0x1002,
                    len: 8
                }]
            )
        );
        assert_eq!(
            Err(Error::RowShape),
            checked(Range {
                ptr: u64::MAX - 1,
                len: 8
            })
        );
        assert_eq!(Ok(()), point_aliases(0x1000, &[0x1000], 16));
    }

    /// Port-added: inverse frequencies alternate 4j and 4j+2 exponents height first,
    /// and the grid/range helpers enforce the remaining host bounds.
    #[test]
    fn inverse_frequencies_and_host_bounds_are_checked() {
        let mut out = [0f32; 32];
        inverse_frequencies(&mut out, 10000.0).unwrap();
        assert!((out[0] - 1.0).abs() < 1e-7);
        assert!((out[1] - 10000f32.powf(-4.0 / 64.0)).abs() < 1e-7);
        assert!((out[16] - 10000f32.powf(-2.0 / 64.0)).abs() < 1e-7);
        assert!((out[17] - 10000f32.powf(-6.0 / 64.0)).abs() < 1e-7);
        assert_eq!(
            Err(Error::RotaryShape),
            inverse_frequencies(&mut [0f32; 31], 10000.0)
        );
        assert_eq!(Err(Error::RotaryShape), inverse_frequencies(&mut out, 0.0));
        assert_eq!(
            Err(Error::RotaryShape),
            inverse_frequencies(&mut out, f32::NAN)
        );
        assert_eq!(Err(Error::ImageGrid), Grid::init(0, 5));
        assert_eq!(Err(Error::ImageGrid), Grid::init(5, 111));
        let g = Grid::init(2, 2).unwrap();
        assert_eq!(256, g.table_bytes());
        assert_eq!(Err(Error::RowShape), g.merged_bytes(0));
        assert_eq!(Err(Error::RowShape), g.merged_bytes(i32::MAX as usize + 1));
        assert_eq!(Err(Error::RowShape), checked(Range { ptr: 0, len: 8 }));
        assert_eq!(Err(Error::RowShape), checked(Range { ptr: 3, len: 8 }));
        assert_eq!(Err(Error::Aliasing), point_aliases(0x1000, &[0x1008], 16));
        assert_eq!(
            Err(Error::Aliasing),
            disjoint(
                &[
                    Range {
                        ptr: 0x1000,
                        len: 16
                    },
                    Range {
                        ptr: 0x1008,
                        len: 8
                    }
                ],
                &[]
            )
        );
        assert_eq!(Ok(0), point_shape(0, 8));
        assert_eq!(Err(Error::RowShape), point_shape(MAX_ROWS + 1, 8));
        assert_eq!(Err(Error::RowShape), point_shape(1, 0));
    }
}
