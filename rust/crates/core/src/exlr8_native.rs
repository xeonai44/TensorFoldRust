//! Native expert units retain source FP4/FP8 bytes; there is no trellis
//! rotation or side vector.
//!
//! Port of `zig/src/core/exlr8_native.zig` (46 lines).

use crate::exlr8_codec;
use crate::exlr8_metadata::Store;
use crate::xxhash64;

/// Why a native unit is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadExlr8NativeUnit;

impl std::fmt::Display for BadExlr8NativeUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadExlr8NativeUnit")
    }
}

impl std::error::Error for BadExlr8NativeUnit {}

/// A native expert unit: its store, hidden width, down flag, bytes and
/// checksum (exlr8_native.zig:6).
#[derive(Clone, Copy, Debug)]
pub struct Native<'a> {
    pub store: Store,
    pub hidden: usize,
    pub down: bool,
    pub bytes: &'a [u8],
    pub checksum: u64,
}

impl Native<'_> {
    /// Whether the bytes hash to the recorded checksum
    /// (exlr8_native.zig:13).
    pub fn verify(&self) -> bool {
        xxhash64::hash(0, self.bytes) == self.checksum
    }

    /// The output rows: the hidden width for a down projection, else 128.
    pub fn rows(&self) -> usize {
        if self.down { self.hidden } else { 128 }
    }

    /// The input columns: 128 for a down projection, else the hidden width.
    pub fn cols(&self) -> usize {
        if self.down { 128 } else { self.hidden }
    }

    /// The unit decoded to f32 at its rows by columns
    /// (exlr8_native.zig:22): mxfp4 codes at their block scales, or E4M3
    /// values at theirs.
    ///
    /// # Errors
    /// [`BadExlr8NativeUnit`] for a trellis store, a byte count that is not
    /// its unit's, or a wrong output length.
    pub fn decode(&self, out: &mut [f32]) -> Result<(), BadExlr8NativeUnit> {
        if matches!(self.store, Store::Trellis(_))
            || self.bytes.len()
                != self
                    .store
                    .unit_bytes(self.hidden)
                    .map_err(|_| BadExlr8NativeUnit)?
            || out.len()
                != self
                    .rows()
                    .checked_mul(self.cols())
                    .ok_or(BadExlr8NativeUnit)?
        {
            return Err(BadExlr8NativeUnit);
        }
        let rows = self.rows();
        let cols = self.cols();
        const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for r in 0..rows {
            for c in 0..cols {
                let i = r * cols + c;
                out[i] = match self.store {
                    Store::Mxfp4 => {
                        let byte = self.bytes[i / 2];
                        let code = if i & 1 == 0 { byte & 15 } else { byte >> 4 };
                        let value = if code & 8 == 0 {
                            VALUES[(code & 7) as usize]
                        } else {
                            -VALUES[(code & 7) as usize]
                        };
                        let e = self.bytes[rows * cols / 2 + r * (cols / 32) + c / 32];
                        exlr8_codec::scale_quantized(value, e)
                    }
                    Store::Fp8b32 => {
                        let e = self.bytes[rows * cols + (r / 32) * (cols / 32) + c / 32];
                        exlr8_codec::scale_quantized(exlr8_codec::e4m3_value(self.bytes[i]), e)
                    }
                    Store::Trellis(_) => unreachable!("refused above"),
                };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A native unit checks its checksum, sizes by its direction and decodes
    /// its stored bytes, a trellis or short unit refused (exlr8_native.zig:13).
    #[test]
    fn a_native_unit_verifies_sizes_and_decodes() {
        let hidden = 128;
        let bytes = vec![0u8; Store::Mxfp4.unit_bytes(hidden).unwrap()];
        let n = Native {
            store: Store::Mxfp4,
            hidden,
            down: false,
            bytes: &bytes,
            checksum: xxhash64::hash(0, &bytes),
        };
        assert!(n.verify());
        assert!(!Native { checksum: 1, ..n }.verify());
        assert_eq!((n.rows(), n.cols()), (128, 128));
        let down = Native { down: true, ..n };
        assert_eq!((down.rows(), down.cols()), (128, 128));
        let mut out = vec![0f32; 128 * 128];
        n.decode(&mut out).unwrap();
        // a zero code at a zero scale is zero
        assert!(out.iter().all(|v| *v == 0.0));
        // the checks are by name
        assert_eq!(n.decode(&mut out[..1]), Err(BadExlr8NativeUnit));
        let trellis = Native {
            store: Store::Trellis(8),
            ..n
        };
        assert_eq!(trellis.decode(&mut out), Err(BadExlr8NativeUnit));
        let short = Native {
            bytes: &bytes[..8],
            ..n
        };
        assert_eq!(short.decode(&mut out), Err(BadExlr8NativeUnit));
        // an fp8 unit decodes its E4M3 bytes
        let fp8_bytes = vec![0u8; Store::Fp8b32.unit_bytes(hidden).unwrap()];
        let f = Native {
            store: Store::Fp8b32,
            hidden,
            down: false,
            bytes: &fp8_bytes,
            checksum: 0,
        };
        f.decode(&mut out).unwrap();
        assert!(out.iter().all(|v| *v == 0.0));
    }
}
