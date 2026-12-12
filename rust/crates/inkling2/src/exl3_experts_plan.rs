//! The EXL3 M3 experts' host layout and launch geometry.
//!
//! Port of `zig/src/families/inkling2/metal_exl3/experts_plan.zig` (165 lines).
//! The decode/activation math it repeats is the M3 experts plan's, shared here
//! rather than ported twice.

pub use crate::experts_plan::{
    Call, Error, Format, check, e2m1, e4m3, e4m3_bits, format_for_layer, group_reference,
    mx_weight, nv_weight, phi, round_bf16, softcap, swiglu,
};

/// The grouped path's bounds.
pub const MAX_GROUP_EXPERTS: u32 = 256;
pub const MAX_GROUP_PAIRS: u32 = 32768;
pub const GROUP_CAP: u32 = 4096;

/// The W3 metadata words.
pub const W3_GU_ARG_WORD: u32 = 0;
pub const W3_DOWN_ARG_WORD: u32 = 4;
pub const W3_WORK_WORD: u32 = 8;
pub const W3_META_WORDS: u32 = 512;

/// One launch's geometry.
///
/// Upstream: `experts_plan.zig:30  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub outputs: u32,
    pub pairs: u32,
    pub threads: u32,
}

impl Geometry {
    fn new(outputs: u32, pairs: u32) -> Geometry {
        Geometry {
            outputs,
            pairs,
            threads: 256,
        }
    }
}

/// A product's grid: eight outputs a threadgroup (one simdgroup each) by one
/// route pair.
///
/// Upstream: `experts_plan.zig:37  pub fn geometry`.
pub fn geometry(c: Call) -> Geometry {
    Geometry::new(c.n.div_ceil(8), c.rows * c.topk)
}

/// The combine's grid: 256 outputs a threadgroup (one thread each) by one
/// token.
///
/// Upstream: `experts_plan.zig:42  pub fn combineGeometry`.
pub fn combine_geometry(c: Call) -> Geometry {
    Geometry::new(c.n.div_ceil(256), c.rows)
}

/// [`check`] plus the grouped path's expert and pair bounds.
///
/// Upstream: `experts_plan.zig:119  pub fn groupCheck`.
///
/// # Errors
/// The plain checks' errors, or [`Error::BadExpertShape`] past the grouped
/// bounds.
pub fn group_check(c: Call) -> Result<(), Error> {
    check(c)?;
    if c.experts > MAX_GROUP_EXPERTS {
        return Err(Error::BadExpertShape);
    }
    let pairs = c.rows.checked_mul(c.topk).ok_or(Error::BadExpertShape)?;
    if pairs > MAX_GROUP_PAIRS {
        return Err(Error::BadExpertShape);
    }
    Ok(())
}

/// Build the Metal source header for `TF_INK_EXL3_PREFILL_W6` (the 8KB-TG
/// trellis-prefetched unrolled 0-ULP kernel).
///
/// Upstream: `experts_plan.zig:157  pub fn prefillW6Source`.
pub fn prefill_w6_source(halves: u8, const_cb: bool, source: &str) -> String {
    let hdef = if halves != 0 {
        format!("#define TF_INK_UNITS_HALVES {halves}u\n")
    } else {
        String::new()
    };
    format!(
        "#define TF_INK_EXL3_PREFILL_W6 1\n{}{}{}",
        if const_cb {
            "#define TF_INK_UNITS_CONST_CB 1\n"
        } else {
            ""
        },
        hdef,
        source
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call() -> Call {
        Call {
            rows: 2,
            k: 32,
            n: 100,
            experts: 128,
            topk: 8,
            format: Format::Nvfp4,
        }
    }

    /// Upstream has no walks for this file; this one pins both grids.
    #[test]
    fn the_grids_round_their_outputs() {
        let g = geometry(call());
        assert_eq!((g.outputs, g.pairs, g.threads), (13, 16, 256));
        let m = combine_geometry(call());
        assert_eq!((m.outputs, m.pairs, m.threads), (1, 2, 256));
        let wide = Call { n: 2304, ..call() };
        assert_eq!(geometry(wide).outputs, 288);
        assert_eq!(combine_geometry(wide).outputs, 9);
    }

    /// Upstream has no walks for this file; this one pins the grouped bounds.
    #[test]
    fn the_group_check_bounds_experts_and_pairs() {
        group_check(call()).expect("the released shape");
        assert_eq!(
            group_check(Call {
                experts: 257,
                ..call()
            }),
            Err(Error::BadExpertShape)
        );
        assert_eq!(
            group_check(Call {
                rows: 4097,
                ..call()
            }),
            Err(Error::BadExpertShape)
        );
        assert_eq!(
            group_check(Call { k: 24, ..call() }),
            Err(Error::BadExpertBlock)
        );
    }

    /// Upstream has no walks for this file; this one pins the header text.
    #[test]
    fn the_prefill_header_composes_the_defines() {
        assert_eq!(
            prefill_w6_source(0, false, "SRC"),
            "#define TF_INK_EXL3_PREFILL_W6 1\nSRC"
        );
        assert_eq!(
            prefill_w6_source(2, true, "SRC"),
            "#define TF_INK_EXL3_PREFILL_W6 1\n#define TF_INK_UNITS_CONST_CB 1\n#define TF_INK_UNITS_HALVES 2u\nSRC"
        );
        assert_eq!(
            (
                W3_GU_ARG_WORD,
                W3_DOWN_ARG_WORD,
                W3_WORK_WORD,
                W3_META_WORDS
            ),
            (0, 4, 8, 512)
        );
        assert_eq!(GROUP_CAP, 4096);
    }
}
