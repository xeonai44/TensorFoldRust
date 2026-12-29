//! Host launch validation for SenseNova-Loop two-stream mHC Metal kernels.
//!
//! Port of the host-only subset of
//! `zig/src/families/sensenova_loop/mhc_metal.zig` (233 lines): constants
//! (`:6`-`:8`), argument ABI records and comptime size/offset assertions
//! (`:20`-`:49`), `PreNormCall` defaults (`:51`-`:58`), `checkShape` (`:96`)
//! and `checkPreNorm` (`:100`-`:110`), plus the shared vector-grid arithmetic
//! from `enter` (`:112`) and `postMerge` (`:168`). Pipelines, encoders,
//! buffer binding and dispatch stay device-bound.

/// Threads per threadgroup (`mhc_metal.zig:6  pub const tg`).
pub const TG: u32 = 256;
/// Largest supported hidden width (`mhc_metal.zig:7  pub const max_hidden`).
pub const MAX_HIDDEN: u32 = 4096;
/// Routing-coefficient width in values (`mhc_metal.zig:8  pub const coeff_width`).
pub const COEFF_WIDTH: u32 = 6;

/// Upstream's mHC launch refusals (`mhc_metal.zig:15  pub const Error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadMhcShape,
    BadMhcParams,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadMhcShape => "BadMhcShape",
            Error::BadMhcParams => "BadMhcParams",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// `mhc_metal.zig:20  pub const EnterArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EnterArgs {
    pub rows: u32,
    pub hidden: u32,
    pub has_pending: u32,
    pub write_h: u32,
}

/// `mhc_metal.zig:27  pub const PreNormArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreNormArgs {
    pub rows: u32,
    pub hidden: u32,
    pub iters: u32,
    pub shift_norm: u32,
    pub xs_group: u32,
    pub xs_stride: u32,
    pub pre_scale: f32,
    pub eps: f32,
}

/// `mhc_metal.zig:38  pub const PostMergeArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostMergeArgs {
    pub rows: u32,
    pub hidden: u32,
    pub exit: u32,
    pub pad0: u32,
}

// Upstream: mhc_metal.zig:45 comptime ABI assertions.
const _: () = assert!(std::mem::size_of::<EnterArgs>() == 16);
const _: () = assert!(std::mem::offset_of!(EnterArgs, write_h) == 12);
const _: () = assert!(std::mem::size_of::<PreNormArgs>() == 32);
const _: () = assert!(std::mem::offset_of!(PreNormArgs, eps) == 28);
const _: () = assert!(std::mem::size_of::<PostMergeArgs>() == 16);
const _: () = assert!(std::mem::offset_of!(PostMergeArgs, exit) == 8);

/// `mhc_metal.zig:51  pub const PreNormCall`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreNormCall {
    pub iters: u32,
    pub shift_norm: bool,
    pub xs_group: u32,
    pub xs_stride: u32,
    pub pre_scale: f32,
    pub eps: f32,
}

impl Default for PreNormCall {
    fn default() -> Self {
        PreNormCall {
            iters: 20,
            shift_norm: true,
            xs_group: 0,
            xs_stride: 0,
            pre_scale: 1.0,
            eps: 1e-6,
        }
    }
}

/// Upstream `checkShape` (`mhc_metal.zig:96  pub fn checkShape`).
///
/// # Errors
/// `BadMhcShape` when rows or hidden is zero or hidden exceeds 4096.
pub fn check_shape(rows: u32, hidden: u32) -> Result<(), Error> {
    if rows == 0 || hidden == 0 || hidden > MAX_HIDDEN {
        return Err(Error::BadMhcShape);
    }
    Ok(())
}

/// Upstream `checkPreNorm` (`mhc_metal.zig:100  pub fn checkPreNorm`).
///
/// # Errors
/// `BadMhcShape` from [`check_shape`], or `BadMhcParams` for zero
/// iterations, a non-finite/non-positive `pre_scale`, a non-finite/negative
/// `eps`, an unsupported `xs_group`, or a missing/indivisible group or short
/// `xs_stride`.
pub fn check_pre_norm(
    rows: u32,
    hidden: u32,
    call: PreNormCall,
    has_xs: bool,
) -> Result<(), Error> {
    check_shape(rows, hidden)?;
    if call.iters == 0 {
        return Err(Error::BadMhcParams);
    }
    if !call.pre_scale.is_finite() || call.pre_scale <= 0.0 {
        return Err(Error::BadMhcParams);
    }
    if !call.eps.is_finite() || call.eps < 0.0 {
        return Err(Error::BadMhcParams);
    }
    if call.xs_group != 0 && call.xs_group != 64 && call.xs_group != 128 {
        return Err(Error::BadMhcParams);
    }
    if call.xs_group != 0 && (!has_xs || hidden % call.xs_group != 0 || call.xs_stride < rows) {
        return Err(Error::BadMhcParams);
    }
    Ok(())
}

/// `grid_x` of `enter`/`postMerge` (`mhc_metal.zig:113`, `:176`): vectors per
/// threadgroup when hidden divides by 8, else scalar elements per threadgroup.
#[must_use]
pub fn vector_grid_x(hidden: u32) -> u32 {
    let elems = if hidden % 8 == 0 { hidden / 8 } else { hidden };
    elems.div_ceil(TG)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors mhc_metal.zig:222 "mhc_metal: validates shapes, pre_scale,
    /// xs_group and struct layout".
    #[test]
    fn validates_shapes_pre_scale_xs_group_and_struct_layout() {
        assert_eq!(check_shape(1, 4096), Ok(()));
        assert_eq!(
            check_pre_norm(
                4,
                4096,
                PreNormCall {
                    xs_group: 64,
                    xs_stride: 4,
                    ..PreNormCall::default()
                },
                true
            ),
            Ok(())
        );
        assert_eq!(check_shape(0, 4096), Err(Error::BadMhcShape));
        assert_eq!(check_shape(1, 0), Err(Error::BadMhcShape));
        assert_eq!(check_shape(1, 4097), Err(Error::BadMhcShape));
        assert_eq!(
            check_pre_norm(
                4,
                4096,
                PreNormCall {
                    iters: 0,
                    ..PreNormCall::default()
                },
                false
            ),
            Err(Error::BadMhcParams)
        );
        assert_eq!(
            check_pre_norm(
                4,
                4096,
                PreNormCall {
                    pre_scale: 0.0,
                    ..PreNormCall::default()
                },
                false
            ),
            Err(Error::BadMhcParams)
        );
        assert_eq!(
            check_pre_norm(
                4,
                4096,
                PreNormCall {
                    xs_group: 32,
                    xs_stride: 4,
                    ..PreNormCall::default()
                },
                true
            ),
            Err(Error::BadMhcParams)
        );
        assert_eq!(
            check_pre_norm(
                4,
                4096,
                PreNormCall {
                    xs_group: 64,
                    xs_stride: 3,
                    ..PreNormCall::default()
                },
                true
            ),
            Err(Error::BadMhcParams)
        );
        assert_eq!(
            check_pre_norm(
                4,
                4096,
                PreNormCall {
                    xs_group: 64,
                    xs_stride: 4,
                    ..PreNormCall::default()
                },
                false
            ),
            Err(Error::BadMhcParams)
        );
    }

    /// Port-added: defaults, remaining parameter gates (eps, hidden
    /// divisibility, xsum grid) and the exact ABI offsets.
    #[test]
    fn pre_norm_defaults_eps_and_dispatch_grids() {
        let call = PreNormCall::default();
        assert_eq!(call.iters, 20);
        assert!(call.shift_norm);
        assert_eq!(call.xs_group, 0);
        assert_eq!(call.xs_stride, 0);
        assert_eq!(call.pre_scale, 1.0);
        assert_eq!(call.eps, 1e-6);
        assert_eq!(check_pre_norm(1, 1, call, false), Ok(()));
        assert_eq!(
            check_pre_norm(1, 1, PreNormCall { eps: -1.0, ..call }, false),
            Err(Error::BadMhcParams)
        );
        assert_eq!(
            check_pre_norm(
                1,
                1,
                PreNormCall {
                    eps: f32::NAN,
                    ..call
                },
                false
            ),
            Err(Error::BadMhcParams)
        );
        assert_eq!(
            check_pre_norm(
                1,
                1,
                PreNormCall {
                    pre_scale: f32::INFINITY,
                    ..call
                },
                false
            ),
            Err(Error::BadMhcParams)
        );
        assert_eq!(
            check_pre_norm(
                1,
                100,
                PreNormCall {
                    xs_group: 64,
                    xs_stride: 1,
                    ..call
                },
                true
            ),
            Err(Error::BadMhcParams)
        );
        assert_eq!(
            check_pre_norm(1, 4097, call, false),
            Err(Error::BadMhcShape)
        );
        assert_eq!(vector_grid_x(4096), 2);
        assert_eq!(vector_grid_x(256), 1);
        assert_eq!(vector_grid_x(5), 1);
        assert_eq!(vector_grid_x(512), 1);
        assert_eq!(vector_grid_x(2048 * 8 + 1), 65);
        assert_eq!(TG, 256);
        assert_eq!(MAX_HIDDEN, 4096);
        assert_eq!(COEFF_WIDTH, 6);
        assert_eq!(std::mem::size_of::<EnterArgs>(), 16);
        assert_eq!(std::mem::offset_of!(EnterArgs, write_h), 12);
        assert_eq!(std::mem::size_of::<PreNormArgs>(), 32);
        assert_eq!(std::mem::offset_of!(PreNormArgs, eps), 28);
        assert_eq!(std::mem::size_of::<PostMergeArgs>(), 16);
        assert_eq!(std::mem::offset_of!(PostMergeArgs, exit), 8);
        assert_eq!(Error::BadMhcShape.name(), "BadMhcShape");
        assert_eq!(Error::BadMhcParams.name(), "BadMhcParams");
    }
}
