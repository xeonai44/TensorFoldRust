//! MIOpen BF16 convolutions on one owned HIP stream, with admitted workspace
//! and FP32 accumulation.
//!
//! Port of `zig/src/hip/convolution.zig` (213 lines): the pure host half —
//! tensor shapes, channels-last strides, pointer/alias checks and the GEMM
//! algorithm selection. The MIOpen loading and launches stay with the
//! recorded device walks.

/// Upstream: `convolution.zig:7  pub const Perf`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Perf {
    pub algorithm: i32,
    pub time: f32,
    pub memory: usize,
}

/// Why a convolution cannot run.
///
/// Upstream: `convolution.zig:8  pub const Error`'s own names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    BadConvolutionShape,
    ConvolutionWorkspaceDoesNotFit,
    MiopenFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Invalid => "invalid convolution arguments",
            Error::BadConvolutionShape => "bad convolution shape",
            Error::ConvolutionWorkspaceDoesNotFit => "the convolution workspace does not fit",
            Error::MiopenFailed => "MIOpen failed",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `convolution.zig:26  pub const TensorShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorShape {
    pub rank: i32,
    pub dims: [i32; 5],
    pub strides: [i32; 5],
    pub values: usize,
}

impl TensorShape {
    /// Upstream: `convolution.zig:32  pub fn of`.
    pub fn of(dims: &[usize]) -> Result<TensorShape, Error> {
        if dims.len() != 4 && dims.len() != 5 {
            return Err(Error::BadConvolutionShape);
        }
        let mut s = TensorShape {
            rank: dims.len() as i32,
            dims: [1; 5],
            strides: [1; 5],
            values: 1,
        };
        let mut i = dims.len();
        while i > 0 {
            i -= 1;
            if dims[i] == 0 || dims[i] > i32::MAX as usize {
                return Err(Error::BadConvolutionShape);
            }
            s.dims[i] = dims[i] as i32;
            s.strides[i] = s.values as i32;
            s.values = s
                .values
                .checked_mul(dims[i])
                .ok_or(Error::BadConvolutionShape)?;
            if s.values > i32::MAX as usize {
                return Err(Error::BadConvolutionShape);
            }
        }
        Ok(s)
    }
}

/// Upstream: `convolution.zig:55  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub x: TensorShape,
    pub w: TensorShape,
    pub y: TensorShape,
    pub stride: [i32; 3],
}

impl Shape {
    /// Upstream: `convolution.zig:61  pub fn of`.
    pub fn of(input: &[usize], weight: &[usize], stride: &[usize]) -> Result<Shape, Error> {
        let x = TensorShape::of(input)?;
        let w = TensorShape::of(weight)?;
        if x.rank != w.rank
            || input[1] != weight[1]
            || stride.len() != input.len() - 2
        {
            return Err(Error::BadConvolutionShape);
        }
        let mut dims = [1usize; 5];
        dims[0] = input[0];
        dims[1] = weight[0];
        let mut s = Shape {
            x,
            w,
            y: TensorShape {
                rank: 0,
                dims: [1; 5],
                strides: [1; 5],
                values: 0,
            },
            stride: [1; 3],
        };
        for (i, step) in stride.iter().enumerate() {
            if *step == 0
                || *step > i32::MAX as usize
                || weight[i + 2] > input[i + 2]
            {
                return Err(Error::BadConvolutionShape);
            }
            s.stride[i] = *step as i32;
            dims[i + 2] = (input[i + 2] - weight[i + 2]) / step + 1;
        }
        s.y = TensorShape::of(&dims[..input.len()])?;
        Ok(s)
    }

    /// Logical dimensions remain N,C,H,W; these strides select MIOpen's
    /// physical channels-last layout.
    ///
    /// Upstream: `convolution.zig:82  pub fn channelsLast`.
    pub fn channels_last(self) -> Result<Shape, Error> {
        if self.x.rank != 4 {
            return Err(Error::BadConvolutionShape);
        }
        let mut out = self;
        for t in [&mut out.x, &mut out.w, &mut out.y] {
            let channels = t.dims[1];
            t.strides = [
                t.dims[2] * t.dims[3] * channels,
                1,
                t.dims[3] * channels,
                channels,
                1,
            ];
        }
        Ok(out)
    }

    /// Upstream: `convolution.zig:92  pub fn pointers`.
    pub fn pointers(self, x: u64, w: u64, y: u64) -> Result<(), Error> {
        let inputs = [x, w, y];
        let sizes = [
            self.x.values * 2,
            self.w.values * 2,
            self.y.values * 2,
        ];
        for (p, size) in inputs.into_iter().zip(sizes) {
            if p == 0 || p % 2 != 0 {
                return Err(Error::Invalid);
            }
            if p.checked_add(size as u64).is_none() {
                return Err(Error::Invalid);
            }
        }
        for (p, size) in inputs[..2].iter().zip(sizes[..2].iter()) {
            if *p < y + sizes[2] as u64 && y < *p + *size as u64 {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
}

/// Non-exhaustive search loads the fixed GEMM reduction; its workspace must
/// fit the caller's budget.
///
/// Upstream: `convolution.zig:166  fn gemm`.
pub fn gemm(found: &[Perf], count: i32, workspace: usize) -> Result<Perf, Error> {
    if count <= 0 || count as usize > found.len() {
        return Err(Error::MiopenFailed);
    }
    for item in &found[..count as usize] {
        if item.algorithm != 0 {
            continue;
        }
        if item.memory > workspace {
            return Err(Error::ConvolutionWorkspaceDoesNotFit);
        }
        return Ok(*item);
    }
    Err(Error::MiopenFailed)
}

/// Upstream: `convolution.zig:184  fn check`.
pub fn check(status: i32) -> Result<(), Error> {
    if status != 0 {
        eprintln!("MIOpen status {status}");
        return Err(Error::MiopenFailed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors convolution.zig:206: GEMM is selected even when a cold search
    /// ranks another family first.
    #[test]
    fn hip_convolution_gemm_is_selected_even_when_a_cold_search_ranks_another_family_first() {
        let fastest = Perf {
            algorithm: 5,
            time: 1.0,
            memory: 0,
        };
        let stable = Perf {
            algorithm: 0,
            time: 2.0,
            memory: 32,
        };
        assert_eq!(gemm(&[fastest, stable], 2, 32), Ok(stable));
        assert_eq!(gemm(&[stable, fastest], 2, 32), Ok(stable));
        assert_eq!(gemm(&[fastest], 1, 32), Err(Error::MiopenFailed));
        assert_eq!(gemm(&[stable], 2, 32), Err(Error::MiopenFailed));
        assert_eq!(
            gemm(&[stable], 1, 31),
            Err(Error::ConvolutionWorkspaceDoesNotFit)
        );
    }

    /// Mirrors convolution.zig:220: shapes and output aliases are refused
    /// before library calls.
    #[test]
    fn hip_convolution_shapes_and_output_aliases_are_refused_before_library_calls() {
        let s = Shape::of(
            &[1564, 3, 2, 14, 14],
            &[1024, 3, 2, 14, 14],
            &[2, 14, 14],
        )
        .expect("shape");
        assert_eq!(&s.y.dims, &[1564, 1024, 1, 1, 1]);
        assert_eq!(s.pointers(1024, 1024, 1024), Err(Error::Invalid));
        assert_eq!(
            Shape::of(
                &[1, 3, 2, 14, 14],
                &[1024, 4, 2, 14, 14],
                &[2, 14, 14]
            ),
            Err(Error::BadConvolutionShape)
        );
        assert_eq!(
            Shape::of(
                &[1, 3, 2, 14, 14],
                &[1024, 3, 2, 14, 14],
                &[0, 14, 14]
            ),
            Err(Error::BadConvolutionShape)
        );
        assert_eq!(
            TensorShape::of(&[1, 1024, usize::MAX, 1]),
            Err(Error::BadConvolutionShape)
        );
        let down = Shape::of(&[391, 1024, 2, 2], &[1536, 1024, 2, 2], &[2, 2])
            .expect("shape")
            .channels_last()
            .expect("channels last");
        assert_eq!(&down.x.strides, &[4096, 1, 2048, 1024, 1]);
        assert_eq!(&down.y.strides, &[1536, 1, 1536, 1536, 1]);
        assert_eq!(s.channels_last(), Err(Error::BadConvolutionShape));
    }

    /// Port-added: pointer bounds overflow and `check` map to upstream's error
    /// names.
    #[test]
    fn port_added_pointer_overflow_and_status_check_keep_upstreams_errors() {
        let s = Shape::of(&[1, 2, 4, 4], &[2, 2, 2, 2], &[1, 1]).expect("shape");
        assert_eq!(s.pointers(u64::MAX - 8, 1000, 2000), Err(Error::Invalid));
        assert_eq!(check(0), Ok(()));
        assert_eq!(check(7), Err(Error::MiopenFailed));
    }
}
