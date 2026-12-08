//! Slot addressing for the recorded expert arithmetic. No resident source
//! is changed.
//!
//! Port of `zig/src/families/flashnext/fsr_source.zig` (46 lines): the
//! checked edits that rewrite the expert gate/down kernels onto the slot
//! map and stride table.

use crate::geometry_source;

/// Which expert projection (upstream fsr_source.zig:3 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Gate,
    Down,
}

/// The edits' refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsrError {
    FsrKernelPatch,
    HybridGeometrySourceChanged,
}

impl std::fmt::Display for FsrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FsrError::FsrKernelPatch => "FsrKernelPatch",
            FsrError::HybridGeometrySourceChanged => "HybridGeometrySourceChanged",
        })
    }
}

impl std::error::Error for FsrError {}

fn once(source: &str, from: &str, to: &str) -> Result<String, FsrError> {
    geometry_source::once(source, from, to).map_err(|_| FsrError::FsrKernelPatch)
}

/// Preserve a declaration's intended reservation; refuse a conflicting one
/// rather than compiling duplicates (the geometry rules, with this module's
/// error).
pub fn reserve(source: &str, marker: &str, threads: usize) -> Result<String, FsrError> {
    geometry_source::reserve(source, marker, threads)
        .map_err(|_| FsrError::HybridGeometrySourceChanged)
}

/// The gate or down kernel rewritten onto the slot map and strides
/// (upstream fsr_source.zig:22 patch).
pub fn patch(original: &str, kind: Kind) -> Result<String, FsrError> {
    if original.contains("FSR_MAP") {
        return Err(FsrError::FsrKernelPatch);
    }
    let parameter = if kind == Kind::Gate {
        "  device float* WTS [[buffer(16)]],\n"
    } else {
        "  device bfloat16_t* Y [[buffer(9)]],\n"
    };
    let extra = if kind == Kind::Gate {
        "  const device int* FSR_MAP [[buffer(18)]],\n  constant uint* FSR_STRIDES [[buffer(19)]],\n"
    } else {
        "  const device int* FSR_MAP [[buffer(10)]],\n  constant uint* FSR_STRIDES [[buffer(11)]],\n"
    };
    let mut text = once(original, parameter, &format!("{parameter}{extra}"))?;
    if kind == Kind::Gate {
        text = once(
            &text,
            "(GW, UW, GS, GB, US, UB, e * N + row0, X + r * K, lane, ag, au)",
            "(GW + size_t(FSR_MAP[e]) * FSR_STRIDES[0], UW + size_t(FSR_MAP[e]) * FSR_STRIDES[3], GS + size_t(FSR_MAP[e]) * FSR_STRIDES[1], GB + size_t(FSR_MAP[e]) * FSR_STRIDES[2], US + size_t(FSR_MAP[e]) * FSR_STRIDES[4], UB + size_t(FSR_MAP[e]) * FSR_STRIDES[5], size_t(row0), X + r * K, lane, ag, au)",
        )?;
    } else {
        text = once(
            &text,
            "(DW, DS, DB, size_t(PICK[r * TOPK + k]) * D + d0, x, lane, out)",
            "(DW + size_t(FSR_MAP[PICK[r * TOPK + k]]) * FSR_STRIDES[6], DS + size_t(FSR_MAP[PICK[r * TOPK + k]]) * FSR_STRIDES[7], DB + size_t(FSR_MAP[PICK[r * TOPK + k]]) * FSR_STRIDES[8], size_t(d0), x, lane, out)",
        )?;
    }
    match reserve(&text, "[[kernel]]", 64) {
        Ok(text) => Ok(text),
        Err(_) => Err(FsrError::FsrKernelPatch),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(kind: Kind) -> String {
        let parameter = if kind == Kind::Gate {
            "  device float* WTS [[buffer(16)]],\n"
        } else {
            "  device bfloat16_t* Y [[buffer(9)]],\n"
        };
        let call = if kind == Kind::Gate {
            "(GW, UW, GS, GB, US, UB, e * N + row0, X + r * K, lane, ag, au)"
        } else {
            "(DW, DS, DB, size_t(PICK[r * TOPK + k]) * D + d0, x, lane, out)"
        };
        format!("[[kernel]] void k() {{\n{parameter}  call{call};\n}}\n")
    }

    #[test]
    fn the_kernel_gains_the_slot_map_and_its_reservation() {
        // upstream carries no test in the file; the walk pins both kinds
        for kind in [Kind::Gate, Kind::Down] {
            let got = patch(&source(kind), kind).unwrap();
            assert!(got.contains("FSR_MAP"));
            assert!(got.contains("FSR_STRIDES"));
            assert!(got.contains("[[max_total_threads_per_threadgroup(64)]]"));
            assert!(!got.contains("e * N + row0") || kind != Kind::Gate);
        }
        // an already-patched source refuses
        let gate = patch(&source(Kind::Gate), Kind::Gate).unwrap();
        assert_eq!(patch(&gate, Kind::Gate).err(), Some(FsrError::FsrKernelPatch));
        // a moved anchor refuses
        assert_eq!(patch("nothing", Kind::Gate).err(), Some(FsrError::FsrKernelPatch));
        // a conflicting reservation refuses with the geometry error
        let reserved = "[[max_total_threads_per_threadgroup(128)]] [[kernel]] void k() {}\n";
        assert_eq!(
            reserve(reserved, "[[kernel]]", 64).err(),
            Some(FsrError::HybridGeometrySourceChanged)
        );
    }
}
