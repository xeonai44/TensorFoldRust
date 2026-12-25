//! TFQ v6 MoE expert layout: routed experts and the optional shared expert
//! bound to a validated shard's tensor records.
//!
//! Port of `zig/src/core/tfq6_moe_layout.zig` (132 lines). The allocator is
//! gone: [`Layer`] owns its routed `Vec` and copies the projection metadata,
//! while its shard borrows the validated sidecar bytes.

use crate::tfq6_format::{self, Error as FormatError, Tfp6Shard, Tfp6TensorMeta};

/// Why a MoE layout refused.
///
/// Upstream's inferred error set: the format validator's refusals plus this
/// module's own (`tfq6_moe_layout.zig:39`, `:58`, `:60`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Upstream: `tfq6_format.zig:144  InvalidTfq6Shard`.
    InvalidTfq6Shard,
    /// Upstream: `tfq6_format.zig:144  InvalidTfq6Rate`.
    InvalidTfq6Rate,
    /// Upstream: `tfq6_moe_layout.zig:40,58  error.InvalidTfq6Geometry` (also
    /// `tfq6_format.zig:144`).
    InvalidTfq6Geometry,
    /// Upstream: `tfq6_format.zig:144  Tfq6ChecksumMismatch`.
    Tfq6ChecksumMismatch,
    /// Upstream: `tfq6_format.zig:144  Tfq6Overflow`.
    Tfq6Overflow,
    /// Upstream: `tfq6_moe_layout.zig:39  error.MissingTfq6ExpertProjection`.
    MissingTfq6ExpertProjection,
    /// Upstream: `tfq6_moe_layout.zig:60  error.InvalidTfq6ExpertCount`.
    InvalidTfq6ExpertCount,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidTfq6Shard => "invalid TFQ6 shard",
            Error::InvalidTfq6Rate => "invalid TFQ6 rate",
            Error::InvalidTfq6Geometry => "invalid TFQ6 geometry",
            Error::Tfq6ChecksumMismatch => "TFQ6 checksum mismatch",
            Error::Tfq6Overflow => "TFQ6 size overflow",
            Error::MissingTfq6ExpertProjection => "missing TFQ6 expert projection",
            Error::InvalidTfq6ExpertCount => "invalid TFQ6 expert count",
        })
    }
}

impl std::error::Error for Error {}

impl From<FormatError> for Error {
    fn from(error: FormatError) -> Self {
        match error {
            FormatError::InvalidTfq6Shard => Error::InvalidTfq6Shard,
            FormatError::InvalidTfq6Rate => Error::InvalidTfq6Rate,
            FormatError::InvalidTfq6Geometry => Error::InvalidTfq6Geometry,
            FormatError::Tfq6ChecksumMismatch => Error::Tfq6ChecksumMismatch,
            FormatError::Tfq6Overflow => Error::Tfq6Overflow,
        }
    }
}

/// The expected dimensions of a layer's sidecar.
///
/// Upstream: `tfq6_moe_layout.zig:7  pub const Geometry`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    /// Routed experts in the layer.
    pub experts: u32,
    /// Model hidden width.
    pub hidden: u32,
    /// Routed experts' intermediate width.
    pub intermediate: u32,
    /// Shared expert's intermediate width when present.
    pub shared_intermediate: Option<u32>,
}

/// A projection's checkpoint activation.
///
/// Upstream: `tfq6_moe_layout.zig:14  pub const Activation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// Upstream `.a16`.
    A16,
    /// Upstream `.a8_hadamard`.
    A8Hadamard,
}

/// A projection's activation, from its own metadata flags.
///
/// Upstream: `tfq6_moe_layout.zig:16  pub fn activation`.
pub fn activation(meta: &Tfp6TensorMeta) -> Activation {
    if meta.has_a8() {
        Activation::A8Hadamard
    } else {
        Activation::A16
    }
}

/// One expert's three frozen projections.
///
/// Upstream: `tfq6_moe_layout.zig:20  pub const Expert`. Upstream stores
/// pointers into the shard's metadata; the port owns copies of the records.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Expert {
    pub gate: Tfp6TensorMeta,
    pub up: Tfp6TensorMeta,
    pub down: Tfp6TensorMeta,
}

/// A layer's routed and optional shared experts bound to its validated shard.
///
/// Upstream: `tfq6_moe_layout.zig:26  pub const Layer`. Upstream's `deinit`
/// (lines 31-33) only frees `routed`; the owned `Vec` drops with the layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer<'b> {
    pub shard: Tfp6Shard<'b>,
    pub routed: Vec<Expert>,
    pub shared: Option<Expert>,
}

/// Look up one projection's record by name and check its original shape.
///
/// Upstream: `tfq6_moe_layout.zig:36  fn projection`.
fn projection(
    shard: &Tfp6Shard<'_>,
    prefix: &str,
    suffix: &str,
    rows: u32,
    cols: u32,
) -> Result<Tfp6TensorMeta, Error> {
    // Upstream formats `{s}.{s}` into a 56-byte stack buffer.
    let key = format!("{prefix}.{suffix}");
    let meta = shard.find(&key).ok_or(Error::MissingTfq6ExpertProjection)?;
    if meta.orig_r() != rows || meta.orig_c() != cols {
        return Err(Error::InvalidTfq6Geometry);
    }
    Ok(*meta)
}

/// Bind one expert: gate and up are `[intermediate, hidden]`, down is
/// `[hidden, intermediate]`.
///
/// Upstream: `tfq6_moe_layout.zig:44  fn expert`.
fn expert(
    shard: &Tfp6Shard<'_>,
    prefix: &str,
    hidden: u32,
    intermediate: u32,
) -> Result<Expert, Error> {
    Ok(Expert {
        gate: projection(shard, prefix, "gate", intermediate, hidden)?,
        up: projection(shard, prefix, "up", intermediate, hidden)?,
        down: projection(shard, prefix, "down", hidden, intermediate)?,
    })
}

/// Validate the sidecar bytes and bind a layer's projections to them.
///
/// The returned projection views borrow the validated sidecar bytes.
///
/// Upstream: `tfq6_moe_layout.zig:53  pub fn read`.
///
/// # Errors
/// The shard validator's refusals, or the layout's geometry, count and
/// missing-projection refusals.
pub fn read(bytes: &[u8], geometry: Geometry) -> Result<Layer<'_>, Error> {
    let shard = tfq6_format::validate_tfp6_shard(bytes)?;
    read_validated(shard, geometry)
}

/// Bind the layout to an already validated shard.
///
/// Upstream: `tfq6_moe_layout.zig:57  fn readValidated`.
fn read_validated<'b>(shard: Tfp6Shard<'b>, geometry: Geometry) -> Result<Layer<'b>, Error> {
    if geometry.experts == 0 || geometry.hidden == 0 || geometry.intermediate == 0 {
        return Err(Error::InvalidTfq6Geometry);
    }
    let expert_count =
        u64::from(geometry.experts) + u64::from(geometry.shared_intermediate.is_some());
    if shard.metas.len() as u64 != expert_count * 3 {
        return Err(Error::InvalidTfq6ExpertCount);
    }
    let mut routed = Vec::with_capacity(geometry.experts as usize);
    for i in 0..geometry.experts {
        // Upstream formats `e{d:0>3}` into a 16-byte stack buffer.
        let prefix = format!("e{i:03}");
        routed.push(expert(
            &shard,
            &prefix,
            geometry.hidden,
            geometry.intermediate,
        )?);
    }
    let shared = match geometry.shared_intermediate {
        Some(width) => Some(expert(&shard, "shared", geometry.hidden, width)?),
        None => None,
    };
    Ok(Layer {
        shard,
        routed,
        shared,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tfq6_format::{FLAG_A8_HADAMARD, Tfp6Header};

    /// Upstream: `tfq6_moe_layout.zig:75  const TestProjection`.
    struct TestProjection {
        name: &'static str,
        rows: u32,
        cols: u32,
        rate: u32,
        flags: u32,
    }

    impl TestProjection {
        /// Upstream: `tfq6_moe_layout.zig:82  fn meta`.
        fn meta(&self) -> Tfp6TensorMeta {
            let mut tensor = Tfp6TensorMeta::default();
            tensor.name[..self.name.len()].copy_from_slice(self.name.as_bytes());
            tensor.r = self.rows;
            tensor.c = self.cols;
            tensor.rate_x2 = self.rate;
            tensor.flags = self.flags;
            tensor
        }
    }

    /// Upstream: `tfq6_moe_layout.zig:105  var shard` (the metadata slice
    /// becomes an owned copy each time the test hands the shard over).
    fn shard_of(metas: &[Tfp6TensorMeta]) -> Tfp6Shard<'static> {
        Tfp6Shard {
            bytes: &[],
            header: Tfp6Header {
                flags: FLAG_A8_HADAMARD,
                ..Tfp6Header::default()
            },
            metas: metas.to_vec(),
            scales: Vec::new(),
            su_sv: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Upstream: `tfq6_moe_layout.zig:93  test "binds routed and shared
    /// dimensions while preserving each projection's checkpoint activation"`.
    #[test]
    fn binds_routed_and_shared_dimensions_while_preserving_each_projections_checkpoint_activation()
    {
        let sources = [
            TestProjection {
                name: "e000.gate",
                rows: 512,
                cols: 2048,
                rate: 10,
                flags: FLAG_A8_HADAMARD,
            },
            TestProjection {
                name: "e000.up",
                rows: 512,
                cols: 2048,
                rate: 8,
                flags: 0,
            },
            TestProjection {
                name: "e000.down",
                rows: 2048,
                cols: 512,
                rate: 9,
                flags: FLAG_A8_HADAMARD,
            },
            TestProjection {
                name: "shared.gate",
                rows: 256,
                cols: 2048,
                rate: 12,
                flags: FLAG_A8_HADAMARD,
            },
            TestProjection {
                name: "shared.up",
                rows: 256,
                cols: 2048,
                rate: 12,
                flags: FLAG_A8_HADAMARD,
            },
            TestProjection {
                name: "shared.down",
                rows: 2048,
                cols: 256,
                rate: 12,
                flags: FLAG_A8_HADAMARD,
            },
        ];
        let mut metadata: Vec<Tfp6TensorMeta> = sources.iter().map(TestProjection::meta).collect();
        let geometry = Geometry {
            experts: 1,
            hidden: 2048,
            intermediate: 512,
            shared_intermediate: Some(256),
        };

        let layer = read_validated(shard_of(&metadata), geometry).unwrap();
        assert_eq!(activation(&layer.routed[0].gate), Activation::A8Hadamard);
        assert_eq!(activation(&layer.routed[0].up), Activation::A16);
        assert_eq!(activation(&layer.routed[0].down), Activation::A8Hadamard);
        assert_eq!(
            activation(&layer.shared.unwrap().down),
            Activation::A8Hadamard
        );
        assert_eq!(layer.routed[0].up.rate_x2, 8);
        assert_eq!(layer.shared.unwrap().down.orig_c(), 256);

        metadata[1].orig_c = 2047;
        assert_eq!(
            read_validated(shard_of(&metadata), geometry).unwrap_err(),
            Error::InvalidTfq6Geometry
        );
        metadata[1].orig_c = 0;
        metadata[1].name[0] = b'x';
        assert_eq!(
            read_validated(shard_of(&metadata), geometry).unwrap_err(),
            Error::MissingTfq6ExpertProjection
        );
        assert_eq!(
            read_validated(shard_of(&metadata[..5]), geometry).unwrap_err(),
            Error::InvalidTfq6ExpertCount
        );
    }
}
