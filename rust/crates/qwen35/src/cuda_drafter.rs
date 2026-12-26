//! `--drafter` over the Qwen CUDA engine: DFlash2 or the target checkpoint's
//! own MTP layer.
//!
//! Port of the pure selection half of
//! `zig/src/families/qwen3_5/cuda_drafter_open.zig` (selection, loop route).
//! Directory/checkpoint loading and MTP memory sizing stay device/FS gaps
//! (ADR-239).

/// The selected drafter format.
///
/// Upstream: `cuda_drafter_open.zig:32  const DrafterKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    Dflash,
    Mtp,
}

/// Why the drafter selection refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterSelectError {
    AmbiguousDrafterFormat,
    MtpDepthWithDFlash2,
    MtpDepthZero,
    NoMtpLayer,
    UnsupportedDrafterFormat,
    SenseNovaDrafter,
    DrafterBitsUnsupported,
}

impl std::fmt::Display for DrafterSelectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DrafterSelectError::AmbiguousDrafterFormat => "AmbiguousDrafterFormat",
            DrafterSelectError::MtpDepthWithDFlash2 => "MtpDepthWithDFlash2",
            DrafterSelectError::MtpDepthZero => "MtpDepthZero",
            DrafterSelectError::NoMtpLayer => "NoMtpLayer",
            DrafterSelectError::UnsupportedDrafterFormat => "UnsupportedDrafterFormat",
            DrafterSelectError::SenseNovaDrafter => "SenseNovaDrafter",
            DrafterSelectError::DrafterBitsUnsupported => "DrafterBitsUnsupported",
        })
    }
}

impl std::error::Error for DrafterSelectError {}

/// Checkpoint type and draft depth select only compatible paths.
///
/// Upstream: `cuda_drafter_open.zig:35  fn selectDrafter`.
///
/// # Errors
/// The incompatible format/depth's [`DrafterSelectError`].
pub fn select_drafter(
    has_dflash: bool,
    has_mtp: bool,
    depth: Option<u32>,
) -> Result<DrafterKind, DrafterSelectError> {
    if has_dflash && has_mtp {
        return Err(DrafterSelectError::AmbiguousDrafterFormat);
    }
    if has_dflash {
        if let Some(value) = depth {
            if value > 0 {
                return Err(DrafterSelectError::MtpDepthWithDFlash2);
            }
        }
        return Ok(DrafterKind::Dflash);
    }
    if has_mtp {
        if let Some(value) = depth {
            if value == 0 {
                return Err(DrafterSelectError::MtpDepthZero);
            }
        }
        return Ok(DrafterKind::Mtp);
    }
    if let Some(value) = depth {
        if value > 0 {
            return Err(DrafterSelectError::NoMtpLayer);
        }
    }
    Err(DrafterSelectError::UnsupportedDrafterFormat)
}

/// Loop admits only its BF16 MTP head, at either accepted drafter-bits
/// setting.
///
/// Upstream: `cuda_drafter_open.zig:62  pub fn loopRoute`.
///
/// # Errors
/// [`DrafterSelectError::SenseNovaDrafter`] for a declared DFlash2/affine
/// drafter, or [`DrafterSelectError::DrafterBitsUnsupported`] for bits other
/// than 0/4.
pub fn loop_route(declared: bool, bits: u8) -> Result<(), DrafterSelectError> {
    if declared {
        return Err(DrafterSelectError::SenseNovaDrafter);
    }
    if bits != 0 && bits != 4 {
        return Err(DrafterSelectError::DrafterBitsUnsupported);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_drafter_open.zig:136  test "MTP drafter selection: dense checkpoint without MTP or DFlash2 is refused before loading"`.
    #[test]
    fn mtp_drafter_selection_dense_checkpoint_without_mtp_or_dflash2_is_refused_before_loading() {
        assert_eq!(
            Err(DrafterSelectError::UnsupportedDrafterFormat),
            select_drafter(false, false, None)
        );
        assert_eq!(
            Err(DrafterSelectError::UnsupportedDrafterFormat),
            select_drafter(false, false, Some(0))
        );
        assert_eq!(
            Err(DrafterSelectError::NoMtpLayer),
            select_drafter(false, false, Some(3))
        );
    }

    /// Mirrors `cuda_drafter_open.zig:142  test "MTP drafter selection: checkpoint type and draft depth select only compatible paths"`.
    #[test]
    fn mtp_drafter_selection_checkpoint_type_and_draft_depth_select_only_compatible_paths() {
        assert_eq!(Ok(DrafterKind::Dflash), select_drafter(true, false, None));
        assert_eq!(Ok(DrafterKind::Dflash), select_drafter(true, false, Some(0)));
        assert_eq!(Ok(DrafterKind::Mtp), select_drafter(false, true, None));
        assert_eq!(
            Err(DrafterSelectError::MtpDepthWithDFlash2),
            select_drafter(true, false, Some(3))
        );
        assert_eq!(
            Err(DrafterSelectError::MtpDepthZero),
            select_drafter(false, true, Some(0))
        );
        assert_eq!(
            Err(DrafterSelectError::AmbiguousDrafterFormat),
            select_drafter(true, true, None)
        );
    }

    /// Port-added: covers `loopRoute`'s two refusal rules.
    #[test]
    fn port_added_mtp_drafter_selection_loop_route_refuses_declared_and_odd_bits() {
        assert_eq!(Ok(()), loop_route(false, 0));
        assert_eq!(Ok(()), loop_route(false, 4));
        assert_eq!(Err(DrafterSelectError::SenseNovaDrafter), loop_route(true, 0));
        assert_eq!(Err(DrafterSelectError::DrafterBitsUnsupported), loop_route(false, 8));
    }
}
