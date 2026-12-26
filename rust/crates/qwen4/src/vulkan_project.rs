//! Adapts a Qwen4 Graph matrix and arena tensors to Vulkan's BF16 projection.
//!
//! Port of `zig/src/families/qwen4/vulkan_project.zig` (37 lines) — the host
//! format/shape gate and avoided stream acquisition. The Vulkan kernel
//! dispatch stays with the Vulkan device tranche.

use crate::arena::Kind;
use tensorfold_vulkan::qwen4_dense::Params;

/// One weight format (upstream `matrix.params.format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    Bf16,
    Fp8,
}

/// The matrix parameters the projection reads (upstream graph matrix
/// params; the device weight buffer is owned by the runtime).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixParams {
    pub n: i32,
    pub k: i32,
    pub format: WeightFormat,
    pub group: i32,
}

/// A graph matrix (upstream `matrix`; the weight handle stays with the
/// device tranche).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixShape {
    pub params: MatrixParams,
}

/// A host tensor's shape (upstream arena tensor's rows/width/kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorShape {
    pub rows: usize,
    pub width: usize,
    pub kind: Kind,
}

/// The projection refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectError {
    Qwen4VulkanWeightFormat,
    Qwen4ProjectionShape,
}

impl std::fmt::Display for ProjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ProjectError::Qwen4VulkanWeightFormat => "Qwen4VulkanWeightFormat",
            ProjectError::Qwen4ProjectionShape => "Qwen4ProjectionShape",
        })
    }
}

impl std::error::Error for ProjectError {}

/// The host-visible half of the Vulkan dense projector (upstream
/// vulkan_project.zig:6 Projector).
pub struct Projector;

impl Projector {
    /// The format and shape gate plus the projection push constants
    /// (upstream vulkan_project.zig:10 run). The gate runs before any device
    /// stream or dispatch.
    pub fn plan(
        &self,
        matrix: &MatrixShape,
        x: &TensorShape,
        y: &TensorShape,
    ) -> Result<Params, ProjectError> {
        let params = &matrix.params;
        if x.kind != Kind::Bf16
            || y.kind != Kind::Bf16
            || params.format != WeightFormat::Bf16
            || params.group != 64
        {
            return Err(ProjectError::Qwen4VulkanWeightFormat);
        }
        if params.n < 1
            || params.k < 1
            || x.rows != y.rows
            || y.width != params.n as usize
            || x.width != params.k as usize
        {
            return Err(ProjectError::Qwen4ProjectionShape);
        }
        let rows = u32::try_from(x.rows).map_err(|_| ProjectError::Qwen4ProjectionShape)?;
        let shape = Params {
            rows,
            n: params.n as u32,
            k: params.k as u32,
            ..Params::default()
        };
        shape
            .plan()
            .map_err(|_| ProjectError::Qwen4ProjectionShape)?;
        Ok(shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// upstream vulkan_project.zig:25's test.
    #[test]
    fn the_vulkan_qwen4_graph_projection_refuses_a_mismatched_tensor_before_acquiring_a_stream() {
        let x = TensorShape {
            rows: 2,
            width: 2048,
            kind: Kind::Bf16,
        };
        let mut y = TensorShape {
            rows: 2,
            width: 512,
            kind: Kind::Bf16,
        };
        let m = MatrixShape {
            params: MatrixParams {
                n: 512,
                k: 2048,
                format: WeightFormat::Bf16,
                group: 64,
            },
        };
        let p = Projector;
        y.kind = Kind::F32;
        assert_eq!(
            p.plan(&m, &x, &y),
            Err(ProjectError::Qwen4VulkanWeightFormat)
        );
        y.kind = Kind::Bf16;
        y.width -= 1;
        assert_eq!(
            p.plan(&m, &x, &y),
            Err(ProjectError::Qwen4ProjectionShape)
        );
        y.width = 512;
        assert_eq!(
            p.plan(&m, &x, &y),
            Ok(Params {
                rows: 2,
                n: 512,
                k: 2048,
                ..Params::default()
            })
        );
    }
}
