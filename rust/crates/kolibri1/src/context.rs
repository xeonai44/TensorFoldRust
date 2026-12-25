//! Logical context plus bounded verification reserve; arithmetic shared by
//! native pricing and lane admission.
//!
//! Port of `zig/src/families/kolibri1/context.zig` (31 lines).

pub const RESERVE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextError {
    BadContext,
    Overflow,
}

impl std::fmt::Display for ContextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ContextError {}

/// Upstream: `context.zig:5  pub fn capacity`.
///
/// # Errors
/// [`ContextError::BadContext`] for zero, [`ContextError::Overflow`] past usize.
pub fn capacity(window: usize) -> Result<usize, ContextError> {
    if window == 0 {
        return Err(ContextError::BadContext);
    }
    let with_reserve = window
        .checked_add(RESERVE)
        .ok_or(ContextError::Overflow)?;
    let padded = with_reserve
        .checked_add(1023)
        .ok_or(ContextError::Overflow)?;
    Ok(padded / 1024 * 1024)
}

/// Upstream: `context.zig:12  pub fn fits`.
#[must_use]
pub fn fits(physical: usize, prompt: usize, reply: usize) -> bool {
    prompt <= physical
        && reply <= physical - prompt
        && RESERVE <= physical - prompt - reply
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `context.zig:15  test "Kolibri context: logical context boundary fits only with the producer's verification reserve"`.
    #[test]
    fn kolibri_context_logical_context_boundary_fits_only_with_the_producers_verification_reserve() {
        let physical = capacity(262144).unwrap();
        assert_eq!(physical, 263168);
        assert!(fits(physical, 262080, 64));
        assert!(!fits(262144, 262080, 64));
        assert!(fits(physical, physical - RESERVE - 1, 1));
        assert!(!fits(physical, physical - RESERVE, 1));
    }

    /// Upstream: `context.zig:24  test "Kolibri context: native context pricing checks zero, overflow and padded versus unpadded windows"`.
    #[test]
    fn kolibri_context_native_context_pricing_checks_zero_overflow_and_padded_versus_unpadded_windows() {
        assert_eq!(capacity(65000), Ok(65536));
        assert_eq!(capacity(65536), Ok(66560));
        assert_eq!(capacity(0), Err(ContextError::BadContext));
        assert_eq!(capacity(usize::MAX), Err(ContextError::Overflow));
        assert_eq!(capacity(usize::MAX - RESERVE), Err(ContextError::Overflow));
        assert!(!fits(usize::MAX, usize::MAX, 1));
    }
}
