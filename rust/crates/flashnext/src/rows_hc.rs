//! Hyper-connection projections each row in its own threadgroups: the host
//! width spec, the 4/32 predicate and the specialized source text.
//!
//! Port of `zig/src/families/flashnext/rows_hc.zig`'s host half. The Metal
//! `Pipes` cache and `encode`/`encodeFor` launches stay with the device
//! runner; `Spec`, `q4`, `specOf`, `specOfFor` and `source` are pure host
//! functions.

use crate::rows_w;

/// Streams per hyper-connection.
pub const S: usize = 4;
/// Dims a stream (upstream `D`).
pub const D: usize = 2560;
/// One row's inputs (upstream `W`).
pub const W: usize = S * D;
/// The down projection's input splits (upstream `KS`).
pub const KS: usize = W / 32 / 32;

/// Rows from which a 4/32 pair takes the tiles (HC_MMA_FROM) when the act
/// pair is off (`rows_hc.zig:30`).
pub const TILES_FROM: usize = 8;
/// Rows from which the act pair runs (`rows_hc.zig:32`).
pub const ACT_FROM: usize = 2;
/// Outputs a `qa_hc_down_act` threadgroup (upstream `ACT_OUTS`).
pub const ACT_OUTS: usize = 4;
/// Threads a `qa_hc_up_act` threadgroup (upstream `ACT_UP_THREADS`).
pub const ACT_UP_THREADS: usize = 64;

/// One compiled library: stream width, down rows and up inputs, both widths,
/// and how 4-bit dots make nibbles (`rows_hc.zig:14`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Spec {
    pub d: usize,
    pub nd: usize,
    pub low: usize,
    pub down: [usize; 2],
    pub up: [usize; 2],
    pub nib: u8,
}

/// Why a hyper-connection width spec refused (`rows_hc.zig:58`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RowsHcShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RowsHcShape")
    }
}

impl std::error::Error for Error {}

fn four(w: [usize; 2]) -> bool {
    w[0] == 4 && w[1] == 32
}

/// Both 4-bit group 32: the original 4-bit dots; else both kernels read
/// their widths (`rows_hc.zig:44 q4`).
#[must_use]
pub fn q4(s: Spec) -> bool {
    four(s.down) && four(s.up)
}

/// A hyper-connection's spec at `rows` rows at the default stream dims
/// (`rows_hc.zig:49 specOf`).
///
/// # Errors
/// [`Error::RowsHcShape`] when the widths do not divide into the shape.
pub fn spec_of(
    dw_len: usize,
    uw_len: usize,
    w: Option<[[usize; 2]; 2]>,
    generation: u32,
    rows: usize,
) -> Result<Spec, Error> {
    spec_of_for(D, dw_len, uw_len, w, generation, rows)
}

/// A hyper-connection's spec at `rows` rows: down and up widths (6/32 when
/// `None`), rows read off the weights' byte lengths
/// (`rows_hc.zig:53 specOfFor`).
///
/// Labelled adaptation: upstream reads `dw.b.length()`/`uw.b.length()` off
/// Metal buffers; the host port takes the two lengths in bytes.
///
/// # Errors
/// [`Error::RowsHcShape`] for a zero width, an up row count that is not a
/// multiple of 32, `nd < low`, `nd > low + S`, or overflow.
pub fn spec_of_for(
    d: usize,
    dw_len: usize,
    uw_len: usize,
    w: Option<[[usize; 2]; 2]>,
    generation: u32,
    rows: usize,
) -> Result<Spec, Error> {
    let wide = S.checked_mul(d).ok_or(Error::RowsHcShape)?;
    let ws = w.unwrap_or([[6, 32], [6, 32]]);
    let down_den = wide.checked_mul(ws[0][0]).ok_or(Error::RowsHcShape)?;
    let up_den = wide.checked_mul(ws[1][0]).ok_or(Error::RowsHcShape)?;
    if down_den == 0 || up_den == 0 {
        return Err(Error::RowsHcShape);
    }
    let nd = dw_len.checked_mul(8).ok_or(Error::RowsHcShape)? / down_den;
    let low = uw_len.checked_mul(8).ok_or(Error::RowsHcShape)? / up_den;
    if nd == 0 || low == 0 || low % 32 != 0 || nd < low || nd > low + S {
        return Err(Error::RowsHcShape);
    }
    let mut s = Spec {
        d,
        nd,
        low,
        down: ws[0],
        up: ws[1],
        nib: 0,
    };
    if q4(s) {
        s.nib = rows_w::nib(generation, rows);
    }
    Ok(s)
}

/// The source compiled for `s`: `fn_rows_hc.metal` after its defines
/// (`rows_hc.zig:65 source`).
///
/// Labelled adaptation: Rust returns an owned `String` rather than taking an
/// allocator. The source is `core/stream_rinv.metal` followed by
/// `decode/fn_rows_hc.metal`, both embedded byte-identically.
#[must_use]
pub fn source(s: Spec) -> String {
    let header = format!(
        "#define FZ_S {S}\n#define FZ_D {}\n#define FZ_ND {}\n#define FZ_LOW {}\n\
         #define FZ_KS {}\n#define FZ_DB {}\n#define FZ_DG {}\n#define FZ_UB {}\n#define FZ_UG {}\n\
         #define FZ_Q4 {}\n#define FZ_NIB {}\n",
        s.d,
        s.nd,
        s.low,
        S * s.d / 32 / 32,
        s.down[0],
        s.down[1],
        s.up[0],
        s.up[1],
        u8::from(q4(s)),
        s.nib,
    );
    format!(
        "{header}{}{}",
        crate::sources::STREAM_RINV,
        crate::sources::FN_ROWS_HC
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // rows_hc.zig carries no test file; these pin the host spec and source.

    fn widths(bits: usize, group: usize) -> [usize; 2] {
        [bits, group]
    }

    #[test]
    fn the_default_spec_reads_rows_off_the_two_weight_lengths() {
        // 6/32, d = 2560: 10240/32 = 320 up rows, 324 down rows
        let down_bytes = 324 * S * D * 6 / 8;
        let up_bytes = 320 * S * D * 6 / 8;
        let s = spec_of(down_bytes, up_bytes, None, 20, 1).unwrap();
        assert_eq!(D, s.d);
        assert_eq!(324, s.nd);
        assert_eq!(320, s.low);
        assert_eq!([6, 32], s.down);
        assert_eq!([6, 32], s.up);
        assert_eq!(0, s.nib);
        assert!(!q4(s));
        assert_eq!(
            s,
            Spec {
                d: D,
                nd: 324,
                low: 320,
                down: [6, 32],
                up: [6, 32],
                nib: 0
            }
        );
        assert_eq!([4 * 2560, 10], [W, KS]);
        assert_eq!(
            (8, 2, 4, 64),
            (TILES_FROM, ACT_FROM, ACT_OUTS, ACT_UP_THREADS)
        );
    }

    #[test]
    fn q4_needs_both_widths_at_four_bits_group_32_and_sets_the_nibble_mode() {
        let down_bytes = 324 * S * D * 4 / 8;
        let up_bytes = 320 * S * D * 4 / 8;
        let both = Some([widths(4, 32), widths(4, 32)]);
        for (generation, rows, want) in [(20, 1, 0), (20, 2, 1), (15, 8, 1), (14, 8, 2)] {
            let s = spec_of_for(D, down_bytes, up_bytes, both, generation, rows).unwrap();
            assert!(q4(s));
            assert_eq!(want, s.nib, "generation {generation} rows {rows}");
            assert_eq!(1, u8::from(q4(s)));
        }
        let mixed = [
            Some([widths(4, 32), widths(6, 32)]),
            Some([widths(6, 32), widths(4, 32)]),
            Some([widths(4, 64), widths(4, 64)]),
            Some([widths(8, 32), widths(8, 32)]),
        ];
        for w in mixed {
            let ws = w.unwrap();
            let down_bytes = 324 * S * D * ws[0][0] / 8;
            let up_bytes = 320 * S * D * ws[1][0] / 8;
            let s = spec_of_for(D, down_bytes, up_bytes, w, 20, 8).unwrap();
            assert!(!q4(s), "{w:?}");
            assert_eq!(0, s.nib, "{w:?}");
        }
    }

    #[test]
    fn a_custom_dims_spec_scales_the_down_rows_and_keeps_the_given_widths() {
        let d = 256;
        let w = Some([widths(4, 64), widths(8, 64)]);
        let down_bytes = 100 * S * d * 4 / 8;
        let up_bytes = 96 * S * d * 8 / 8;
        let s = spec_of_for(d, down_bytes, up_bytes, w, 20, 8).unwrap();
        assert_eq!(d, s.d);
        assert_eq!(100, s.nd);
        assert_eq!(96, s.low);
        assert_eq!([4, 64], s.down);
        assert_eq!([8, 64], s.up);
        assert_eq!(0, s.nib);
        // the defines carry the custom dims and widths
        let src = source(s);
        assert!(src.starts_with(
            "#define FZ_S 4\n#define FZ_D 256\n#define FZ_ND 100\n#define FZ_LOW 96\n\
             #define FZ_KS 1\n#define FZ_DB 4\n#define FZ_DG 64\n#define FZ_UB 8\n#define FZ_UG 64\n\
             #define FZ_Q4 0\n#define FZ_NIB 0\n"
        ));
    }

    #[test]
    fn the_shape_refuses_zero_up_width_unaligned_low_and_down_rows_outside_the_pair() {
        let dlen = 324 * S * D * 6 / 8;
        let ulen = 320 * S * D * 6 / 8;
        let one_up_row = S * D * 6 / 8;
        assert_eq!(Err(Error::RowsHcShape), spec_of(0, ulen, None, 20, 1));
        assert_eq!(Err(Error::RowsHcShape), spec_of(dlen, 0, None, 20, 1));
        // low must be a multiple of 32: one row is 32 inputs at 6/32, but a
        // partial row is not
        assert_eq!(
            Err(Error::RowsHcShape),
            spec_of(one_up_row, one_up_row, None, 20, 1)
        );
        let low32 = 32 * S * D * 6 / 8;
        // nd < low: 31 down rows against 32 up rows
        let under = 31 * S * D * 6 / 8;
        assert_eq!(Err(Error::RowsHcShape), spec_of(under, low32, None, 20, 1));
        // nd = low + S + 1 is past the four-stream inject rows
        let too_many = (32 + S + 1) * S * D * 6 / 8;
        assert_eq!(
            Err(Error::RowsHcShape),
            spec_of(too_many, low32, None, 20, 1)
        );
        // ... and nd = low + S is admitted
        let edge = (32 + S) * S * D * 6 / 8;
        assert_eq!(36, spec_of(edge, low32, None, 20, 1).unwrap().nd);
        // an out-of-range width count or zero divisor refuses rather than traps
        let zero_width = Some([widths(0, 32), widths(6, 32)]);
        assert_eq!(
            Err(Error::RowsHcShape),
            spec_of_for(D, dlen, ulen, zero_width, 20, 1)
        );
    }

    #[test]
    fn the_source_is_the_defines_then_the_stream_rinv_and_rows_hc_kernels() {
        let s = spec_of(324 * S * D * 6 / 8, 320 * S * D * 6 / 8, None, 20, 1).unwrap();
        let src = source(s);
        let want_header = "#define FZ_S 4\n#define FZ_D 2560\n#define FZ_ND 324\n#define FZ_LOW 320\n\
#define FZ_KS 10\n#define FZ_DB 6\n#define FZ_DG 32\n#define FZ_UB 6\n#define FZ_UG 32\n\
#define FZ_Q4 0\n#define FZ_NIB 0\n";
        assert!(src.starts_with(want_header));
        assert_eq!(
            format!(
                "{want_header}{}{}",
                crate::sources::STREAM_RINV,
                crate::sources::FN_ROWS_HC
            ),
            src
        );
        for name in [
            "qa_hc_down_split",
            "qa_hc_up2",
            "q4_hc_down_tiles",
            "q4_hc_up_tiles",
            "qa_hc_down_act",
            "qa_hc_up_act",
        ] {
            assert!(src.contains(&format!("void {name}(")), "{name} missing");
        }
        assert!(src.contains("float stream_rinv("));
        // the 4/32 spec flips FZ_Q4 and its nibble define
        let both = Some([widths(4, 32), widths(4, 32)]);
        let q4s = spec_of_for(D, 324 * S * D * 4 / 8, 320 * S * D * 4 / 8, both, 20, 8).unwrap();
        let q4src = source(q4s);
        assert!(q4src.contains("#define FZ_Q4 1\n#define FZ_NIB 1\n"));
        assert!(q4src.ends_with(crate::sources::FN_ROWS_HC));
    }
}
