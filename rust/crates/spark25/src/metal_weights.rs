//! Host-only shape, pitch and stack-plan helpers for Spark2.5's Metal weights.
//!
//! Port of the host-portable subset of
//! `zig/src/families/spark25/metal_weights.zig` (181 lines): `Linear.n`/`k`/
//! `pitch` (`:25`-`:40`), `require`'s dtype/shape check (`:67`), the `dense`
//! alignment rule (`:88`-`:95`) and the `stacked` format/geometry and affine
//! buffer layout (`:104`-`:150`). Checkpoint buffers, Metal allocations and
//! copies stay device-bound.

use crate::config::{GROUP, SPARK4B};

/// Upstream's Spark tensor refusal (`metal_weights.zig:67`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedSparkTensor,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnexpectedSparkTensor => "UnexpectedSparkTensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The projection format (`metal_weights.zig:18  pub const Linear`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Bf16,
    Affine { bits: u8, group: usize },
}

impl Format {
    #[must_use]
    pub fn is_bf16(self) -> bool {
        matches!(self, Format::Bf16)
    }
}

/// A projection's host metadata: format and `[n, k]` extent, without the
/// Metal buffer (`metal_weights.zig:15` `Dense` / `:18` `Linear`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Linear {
    pub n: usize,
    pub k: usize,
    pub format: Format,
}

impl Linear {
    /// `metal_weights.zig:25  pub fn n(l: Linear) usize`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// `metal_weights.zig:31  pub fn k(l: Linear) usize`.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// The output row pitch in values: n rounded up to a whole 64
    /// (`metal_weights.zig:36  pub fn pitch`).
    #[must_use]
    pub fn pitch(&self) -> usize {
        self.n.next_multiple_of(64)
    }
}

/// The release's `[n, k]` BF16 matrix placement rule
/// (`metal_weights.zig:88`-`:95`): k whole 256s and a 16-byte aligned offset.
///
/// # Errors
/// `UnexpectedSparkTensor` when `k % 256 != 0` or `offset % 16 != 0`.
pub fn check_dense(k: usize, offset: usize) -> Result<(), Error> {
    if k % 256 != 0 || offset % 16 != 0 {
        return Err(Error::UnexpectedSparkTensor);
    }
    Ok(())
}

/// `require`'s dtype-and-shape check (`metal_weights.zig:67`).
///
/// # Errors
/// `UnexpectedSparkTensor` unless the tensor is BF16 with exactly `expected`
/// dims.
pub fn check_bf16_shape(is_bf16: bool, dims: &[usize], expected: &[usize]) -> Result<(), Error> {
    if !is_bf16 || dims != expected {
        return Err(Error::UnexpectedSparkTensor);
    }
    Ok(())
}

/// Affine stack buffer layout (`metal_weights.zig:127`-`:149`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineStackLayout {
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: usize,
    pub words: usize,
    pub groups: usize,
    pub s_at: usize,
    pub b_at: usize,
    pub bytes: usize,
}

/// The output geometry of stacking `parts` (`metal_weights.zig:104`-`:150`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackPlan {
    Bf16 { n: usize, k: usize, bytes: usize },
    Affine(AffineStackLayout),
}

/// Plan the stacked buffer of `parts` into one matrix of `total` rows.
///
/// Mirrors `stacked`: every part must share K and format; `total` must be at
/// least the summed rows (affine padding rows are zero-filled; BF16 does not
/// allocate padding). Labelled adaptations: empty parts, zero group or
/// arithmetic overflow return `UnexpectedSparkTensor` instead of panicking or
/// failing allocation.
///
/// # Errors
/// `UnexpectedSparkTensor` for mixed K/format, `total < n`, empty parts, a
/// zero group or an overflowing extent.
pub fn stack_plan(parts: &[Linear], total: usize) -> Result<StackPlan, Error> {
    let first = parts.first().ok_or(Error::UnexpectedSparkTensor)?;
    let k = first.k();
    let mut n: usize = 0;
    for p in parts {
        if p.k() != k || p.format != first.format {
            return Err(Error::UnexpectedSparkTensor);
        }
        n = n.checked_add(p.n()).ok_or(Error::UnexpectedSparkTensor)?;
    }
    if total < n {
        return Err(Error::UnexpectedSparkTensor);
    }
    match first.format {
        Format::Bf16 => {
            let bytes = n
                .checked_mul(k)
                .and_then(|v| v.checked_mul(2))
                .ok_or(Error::UnexpectedSparkTensor)?;
            Ok(StackPlan::Bf16 { n, k, bytes })
        }
        Format::Affine { bits, group } => {
            if group == 0 || bits == 0 || k % group != 0 || usize::from(bits) * k % 32 != 0 {
                return Err(Error::UnexpectedSparkTensor);
            }
            let words = k
                .checked_mul(usize::from(bits))
                .ok_or(Error::UnexpectedSparkTensor)?
                / 32;
            let groups = k / group;
            let word_bytes = total
                .checked_mul(words)
                .and_then(|v| v.checked_mul(4))
                .ok_or(Error::UnexpectedSparkTensor)?;
            let s_at = word_bytes.next_multiple_of(256);
            let meta_bytes = total
                .checked_mul(groups)
                .and_then(|v| v.checked_mul(2))
                .ok_or(Error::UnexpectedSparkTensor)?;
            let b_at = s_at
                .checked_add(meta_bytes)
                .ok_or(Error::UnexpectedSparkTensor)?
                .next_multiple_of(256);
            let bytes = b_at
                .checked_add(meta_bytes)
                .ok_or(Error::UnexpectedSparkTensor)?;
            Ok(StackPlan::Affine(AffineStackLayout {
                n: total,
                k,
                bits,
                group,
                words,
                groups,
                s_at,
                b_at,
                bytes,
            }))
        }
    }
}

/// The expected dimensions the Metal loader requests for one layer's
/// projections (`metal_weights.zig:152`-`:181`), in `load` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerShapes {
    pub qkvg_parts: [usize; 2],
    pub out: [usize; 2],
    pub gu_parts: [usize; 2],
    pub down: [usize; 2],
}

#[must_use]
pub fn layer_shapes() -> LayerShapes {
    let geo = SPARK4B;
    let h = geo.hidden;
    let qkv_rows = geo.query_width() + 2 * geo.kv_width();
    let gate_rows = geo.query_heads;
    LayerShapes {
        qkvg_parts: [qkv_rows, gate_rows],
        out: [h, geo.query_width()],
        gu_parts: [geo.intermediate, geo.intermediate],
        down: [h, geo.intermediate],
    }
}

/// `name(buf, a, b)` (`metal_weights.zig:62`): prefix plus suffix.
#[must_use]
pub fn tensor_name(prefix: &str, suffix: &str) -> String {
    format!("{prefix}{suffix}")
}

/// The layer prefix from `load` (`metal_weights.zig:162`): `model.layers.{i}.`.
#[must_use]
pub fn layer_prefix(index: usize) -> String {
    format!("model.layers.{index}.")
}

/// The checkpoint format choice from `linear` (`metal_weights.zig:97`):
/// BF16 uses `.weight`; an affine width uses the bare base name.
#[must_use]
pub fn tensor_suffix(bits: u8) -> &'static str {
    if bits == crate::config::BF16 {
        ".weight"
    } else {
        ""
    }
}

/// The MX affine group of Spark2.5 (`config.zig:13`).
pub const AFFINE_GROUP: usize = GROUP;

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `metal_weights.zig` has no inline test; this pins the host
    /// metadata methods, stack checks, affine layout and load-shape plan.
    #[test]
    fn metal_weights_pitch_stack_plan_and_layer_shapes() {
        let bf = Linear {
            n: 65,
            k: 256,
            format: Format::Bf16,
        };
        assert_eq!(bf.n(), 65);
        assert_eq!(bf.k(), 256);
        assert_eq!(bf.pitch(), 128);
        let m5 = Linear {
            n: 60,
            k: 256,
            format: Format::Bf16,
        };
        assert_eq!(m5.pitch(), 64);
        assert_eq!(
            Linear {
                n: 4096,
                k: 4096,
                format: Format::Bf16
            }
            .pitch(),
            4096
        );
        assert!(Format::Bf16.is_bf16());
        assert!(!Format::Affine { bits: 4, group: 64 }.is_bf16());

        assert_eq!(check_dense(256, 0), Ok(()));
        assert_eq!(check_dense(512, 16), Ok(()));
        assert_eq!(check_dense(255, 0), Err(Error::UnexpectedSparkTensor));
        assert_eq!(check_dense(256, 1), Err(Error::UnexpectedSparkTensor));
        assert_eq!(check_bf16_shape(true, &[2, 3], &[2, 3]), Ok(()));
        assert_eq!(
            check_bf16_shape(false, &[2, 3], &[2, 3]),
            Err(Error::UnexpectedSparkTensor)
        );
        assert_eq!(
            check_bf16_shape(true, &[2, 3], &[3, 2]),
            Err(Error::UnexpectedSparkTensor)
        );

        let p0 = Linear {
            n: 64,
            k: 256,
            format: Format::Bf16,
        };
        let p1 = Linear { n: 32, ..p0 };
        assert_eq!(
            stack_plan(&[p0, p1], 128),
            Ok(StackPlan::Bf16 {
                n: 96,
                k: 256,
                bytes: 96 * 256 * 2
            })
        );
        assert_eq!(stack_plan(&[p0, p1], 95), Err(Error::UnexpectedSparkTensor));
        assert_eq!(
            stack_plan(&[p0, Linear { k: 128, ..p1 }], 128),
            Err(Error::UnexpectedSparkTensor)
        );
        assert_eq!(
            stack_plan(
                &[
                    p0,
                    Linear {
                        format: Format::Affine { bits: 4, group: 64 },
                        ..p1
                    }
                ],
                128
            ),
            Err(Error::UnexpectedSparkTensor)
        );
        assert_eq!(stack_plan(&[], 0), Err(Error::UnexpectedSparkTensor));

        let a0 = Linear {
            n: 64,
            k: 256,
            format: Format::Affine { bits: 4, group: 64 },
        };
        let a1 = Linear { n: 64, ..a0 };
        let layout = stack_plan(&[a0, a1], 192).unwrap();
        assert_eq!(
            layout,
            StackPlan::Affine(AffineStackLayout {
                n: 192,
                k: 256,
                bits: 4,
                group: 64,
                words: 32,
                groups: 4,
                s_at: 24576,
                b_at: 26112,
                bytes: 27648,
            })
        );
        assert_eq!(
            stack_plan(
                &[
                    a0,
                    Linear {
                        format: Format::Affine { bits: 8, group: 64 },
                        ..a1
                    }
                ],
                192
            ),
            Err(Error::UnexpectedSparkTensor)
        );
        assert_eq!(
            stack_plan(
                &[
                    a0,
                    Linear {
                        format: Format::Affine { bits: 4, group: 32 },
                        ..a1
                    }
                ],
                192
            ),
            Err(Error::UnexpectedSparkTensor)
        );
        assert_eq!(
            stack_plan(
                &[Linear {
                    format: Format::Affine { bits: 4, group: 0 },
                    ..a0
                }],
                192
            ),
            Err(Error::UnexpectedSparkTensor)
        );
        assert_eq!(
            stack_plan(
                &[Linear {
                    k: 193,
                    format: Format::Affine { bits: 4, group: 64 },
                    ..a0
                }],
                192
            ),
            Err(Error::UnexpectedSparkTensor)
        );
        assert_eq!(
            stack_plan(
                &[Linear {
                    n: usize::MAX,
                    ..a0
                }],
                usize::MAX
            ),
            Err(Error::UnexpectedSparkTensor)
        );

        let geo = SPARK4B;
        assert_eq!(
            layer_shapes().qkvg_parts,
            [geo.query_width() + 2 * geo.kv_width(), geo.query_heads]
        );
        assert_eq!(layer_shapes().out, [geo.hidden, geo.query_width()]);
        assert_eq!(
            layer_shapes().gu_parts,
            [geo.intermediate, geo.intermediate]
        );
        assert_eq!(layer_shapes().down, [geo.hidden, geo.intermediate]);
        assert_eq!(tensor_name("model.", "embedding"), "model.embedding");
        assert_eq!(layer_prefix(3), "model.layers.3.");
        assert_eq!(tensor_suffix(crate::config::BF16), ".weight");
        assert_eq!(tensor_suffix(4), "");
        assert_eq!(AFFINE_GROUP, GROUP);
        assert_eq!(Error::UnexpectedSparkTensor.name(), "UnexpectedSparkTensor");
    }
}
