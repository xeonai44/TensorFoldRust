//! The host-visible store/taps arithmetic of `zig/src/families/qwen3_asr/cuda/store.zig`.
//!
//! Upstream `tapsLd(k)` rounds a conv's row width up to 8 bf16 values (16-byte rows
//! for cuBLASLt) and `Store.taps` zero-pads each `[co, k]` row to that width before
//! upload. Both are pure host transformations and are ported here.
//!
//! Device blockers (not ported): `view` (`cuda.DeviceBuffer` borrow), `Source`
//! (`core.Checkpoint` bf16 expect; this crate keeps its `tower::Source` seam instead
//! of a `tensorfold-core` edge), and `Store` (`Driver`, `DeviceBuffer.alloc`,
//! `upload`, `deinit` and its byte counter).

/// The taps' row width a conv's columns use: `k` rounded up to 8 values.
/// Upstream: `cuda/store.zig:59  pub fn tapsLd`.
#[must_use]
pub fn taps_ld(k: usize) -> usize {
    k.next_multiple_of(8)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The bytes slice is shorter than `co * k` bf16 values (safe adaptation of
    /// upstream's unchecked row slices).
    BadTaps,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadTaps => "BadTaps",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// A conv's `[co, k]` taps with each row zero-padded to `taps_ld(k)` values.
/// When `k` is already a multiple of 8 the bytes are returned unchanged.
/// Upstream: `cuda/store.zig:40  Store.taps` (the upload is left to the caller).
///
/// # Errors
/// [`Error::BadTaps`] when `bytes` cannot supply `co * k` bf16 values.
pub fn pad_taps(bytes: &[u8], co: usize, k: usize) -> Result<Vec<u8>, Error> {
    let ld = taps_ld(k);
    if ld == k {
        return Ok(bytes.to_vec());
    }
    let source_row = k.checked_mul(2).ok_or(Error::BadTaps)?;
    let need = co.checked_mul(source_row).ok_or(Error::BadTaps)?;
    if bytes.len() < need {
        return Err(Error::BadTaps);
    }
    let size = co
        .checked_mul(ld)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Error::BadTaps)?;
    let mut padded = vec![0u8; size];
    let row = ld.checked_mul(2).ok_or(Error::BadTaps)?;
    for o in 0..co {
        padded[o * row..o * row + source_row]
            .copy_from_slice(&bytes[o * source_row..o * source_row + source_row]);
    }
    Ok(padded)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `tapsLd` rounds up to eight values (`store.zig:59`).
    #[test]
    fn taps_ld_rounds_up_to_eight_values() {
        assert_eq!(taps_ld(0), 0);
        assert_eq!(taps_ld(1), 8);
        assert_eq!(taps_ld(8), 8);
        assert_eq!(taps_ld(9), 16);
        assert_eq!(taps_ld(9 * 4), 40);
        assert_eq!(taps_ld(9 * 8), 72);
    }

    /// Port-added: `Store.taps` copies each row and zeroes the padding (`store.zig:40`).
    #[test]
    fn pad_taps_zero_pads_each_row_to_taps_ld() {
        // co=2, k=3 -> ld=8: rows of 6 source bytes placed at stride 16
        let bytes: Vec<u8> = (0..12u8).collect();
        let padded = pad_taps(&bytes, 2, 3).unwrap();
        assert_eq!(padded.len(), 2 * 8 * 2);
        assert_eq!(&padded[0..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&padded[6..16], &[0u8; 10]);
        assert_eq!(&padded[16..22], &[6, 7, 8, 9, 10, 11]);
        assert_eq!(&padded[22..32], &[0u8; 10]);
        // already aligned: unchanged
        let aligned: Vec<u8> = (0..32u8).collect();
        assert_eq!(pad_taps(&aligned, 2, 8).unwrap(), aligned);
        // co * k * 2 == bytes, no padding needed
        assert_eq!(pad_taps(&aligned, 1, 16).unwrap(), aligned);
        // short input is a safe refusal (upstream's unchecked row slices)
        assert_eq!(pad_taps(&bytes[..11], 2, 3), Err(Error::BadTaps));
        assert_eq!(pad_taps(&[], 1, 1), Err(Error::BadTaps));
        assert_eq!(pad_taps(&[], 0, 3), Ok(Vec::new()));
    }
}
