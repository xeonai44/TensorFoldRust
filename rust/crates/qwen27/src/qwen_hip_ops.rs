//! Qwen vision's native HIP launchers: BF16 rows and losslessly widened FP32
//! checkpoint weights.
//!
//! Port of the shape refusals of `zig/src/vision/qwen_hip_ops.zig` (127
//! lines) and its device-free witness. The HIP kernel launches themselves
//! are the GPU/FFI gap.

use std::fmt;

/// Upstream: `qwen_hip_ops.zig:3  pub const Error = hip.Error || error{VisionShape}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    VisionShape,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VisionShape")
    }
}

impl std::error::Error for Error {}

/// Upstream: `qwen_hip_ops.zig:5  pub const max_rows`.
pub const MAX_ROWS: usize = 16384;

/// The tensor's element kind, for the `text_rope` contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bf16,
    F32,
}

/// Upstream: `qwen_hip_ops.zig:7  pub const Kernels` (the host-visible
/// shapes; GPU functions are the FFI gap).
#[derive(Clone, Copy, Debug, Default)]
pub struct Kernels;

impl Kernels {
    /// FP32 out = BF16 x [rows, inputs] times FP32 w [outputs, inputs] transposed.
    ///
    /// Upstream: `qwen_hip_ops.zig:35  pub fn linear`.
    pub fn linear(
        &self,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        outputs: usize,
        inputs: usize,
    ) -> Result<(), Error> {
        shape(rows, outputs)?;
        if inputs == 0 || inputs > 8192 || x == 0 || w == 0 || out == 0 {
            return Err(Error::VisionShape);
        }
        Ok(())
    }

    /// Upstream: `qwen_hip_ops.zig:42  pub fn embed`.
    #[allow(clippy::too_many_arguments)]
    pub fn embed(
        &self,
        acc: u64,
        bias: u64,
        pos: u64,
        idx: u64,
        wts: u64,
        out: u64,
        rows: usize,
        width: usize,
    ) -> Result<(), Error> {
        shape(rows, width)?;
        let _ = (acc, bias, pos, idx, wts, out);
        Ok(())
    }

    /// Upstream: `qwen_hip_ops.zig:47  pub fn layernorm`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        &self,
        x: u64,
        w: u64,
        b: u64,
        out: u64,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), Error> {
        shape(rows, width)?;
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::VisionShape);
        }
        let _ = (x, w, b, out);
        Ok(())
    }

    /// Split biased projection rows and apply FP32 vision RoPE; outputs are
    /// [heads, rows, 64].
    ///
    /// Upstream: `qwen_hip_ops.zig:55  pub fn qkv`.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv(
        &self,
        acc: u64,
        bias: u64,
        hw: u64,
        inv: u64,
        q: u64,
        key: u64,
        v: u64,
        rows: usize,
        heads: usize,
    ) -> Result<(), Error> {
        if heads == 0 || heads > 32 {
            return Err(Error::VisionShape);
        }
        shape(rows, heads * 64)?;
        let _ = (acc, bias, hw, inv, q, key, v);
        Ok(())
    }

    /// One image's independent full attention.
    ///
    /// Upstream: `qwen_hip_ops.zig:63  pub fn attention`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: u64,
        key: u64,
        v: u64,
        out: u64,
        rows: usize,
        heads: usize,
        start: usize,
        count: usize,
    ) -> Result<(), Error> {
        if heads == 0 || heads > 32 || count == 0 || start > rows || count > rows - start {
            return Err(Error::VisionShape);
        }
        shape(rows, heads * 64)?;
        let _ = (q, key, v, out);
        Ok(())
    }

    /// Upstream: `qwen_hip_ops.zig:71  pub fn gelu`.
    #[allow(clippy::too_many_arguments)]
    pub fn gelu(
        &self,
        acc: u64,
        bias: u64,
        out: u64,
        rows: usize,
        width: usize,
        tanh_form: bool,
    ) -> Result<(), Error> {
        shape(rows, width)?;
        let _ = (acc, bias, out, tanh_form);
        Ok(())
    }

    /// Upstream: `qwen_hip_ops.zig:77  pub fn residual`.
    pub fn residual(
        &self,
        acc: u64,
        bias: u64,
        x: u64,
        rows: usize,
        width: usize,
    ) -> Result<(), Error> {
        shape(rows, width)?;
        let _ = (acc, bias, x);
        Ok(())
    }

    /// Upstream: `qwen_hip_ops.zig:83  pub fn cast`.
    pub fn cast(
        &self,
        acc: u64,
        bias: u64,
        out: u64,
        rows: usize,
        width: usize,
    ) -> Result<(), Error> {
        shape(rows, width)?;
        let _ = (acc, bias, out);
        Ok(())
    }

    /// Qwen's 64 rotated text channels use interleaved 11/11/10 axes and
    /// Torch's BF16 branch rounding.
    ///
    /// Upstream: `qwen_hip_ops.zig:90  pub fn textRope`.
    #[allow(clippy::too_many_arguments)]
    pub fn text_rope(
        &self,
        x_ptr: u64,
        x_kind: Kind,
        out_ptr: u64,
        out_kind: Kind,
        s_head: usize,
        s_row: usize,
        rows: usize,
        heads: usize,
        dim: usize,
        rotary: usize,
        positions3: u64,
        theta: f32,
    ) -> Result<(), Error> {
        if x_ptr == 0
            || out_ptr == 0
            || heads == 0
            || heads > 32
            || x_kind != Kind::Bf16
            || (out_kind != Kind::Bf16 && out_kind != Kind::F32)
            || dim != 256
            || rotary != 64
            || s_row < dim
            || s_head < dim
            || positions3 == 0
            || !theta.is_finite()
            || theta <= 0.0
        {
            return Err(Error::VisionShape);
        }
        shape(rows, heads * dim)
    }
}

/// Upstream: `qwen_hip_ops.zig:107  fn shape`.
fn shape(rows: usize, width: usize) -> Result<(), Error> {
    if rows == 0 || rows > MAX_ROWS || width == 0 || width > 8192 {
        return Err(Error::VisionShape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `qwen_hip_ops.zig:117  test "Qwen HIP vision shape refusals happen before device use"`.
    #[test]
    fn qwen_hip_vision_shape_refusals_happen_before_device_use() {
        let k = Kernels;
        assert_eq!(Err(Error::VisionShape), k.linear(1, 2, 3, 0, 768, 1536));
        assert_eq!(Err(Error::VisionShape), k.linear(1, 2, 3, 1, 0, 1536));
        assert_eq!(Err(Error::VisionShape), k.linear(0, 2, 3, 1, 768, 1536));
        assert_eq!(
            Err(Error::VisionShape),
            k.qkv(1, 2, 3, 4, 5, 6, 7, 1, 0)
        );
        assert_eq!(
            Err(Error::VisionShape),
            k.qkv(1, 2, 3, 4, 5, 6, 7, 1, usize::MAX)
        );
        assert_eq!(
            Err(Error::VisionShape),
            k.attention(1, 2, 3, 4, 8, 12, 7, 2)
        );
        assert_eq!(
            Err(Error::VisionShape),
            k.text_rope(
                1,
                Kind::Bf16,
                2,
                Kind::Bf16,
                256,
                256,
                1,
                1,
                256,
                64,
                0,
                10000.0
            )
        );
    }
}
