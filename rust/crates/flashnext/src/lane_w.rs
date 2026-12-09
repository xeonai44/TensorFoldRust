//! Lane products at any MLX width on the recorded lane kernel's text: one
//! launch per bit-width run, mapped columns.
//!
//! Port of `zig/src/families/flashnext/lane_w.zig`'s host half: the spec, the
//! K-slice arithmetic, the rows tile, the kernel function name, the kernel
//! text patching and the column maps. The run tables and the pipeline
//! compilation wait on the replay and Metal runtime.

use crate::{generated_sources, variants};

/// The lane's refusals (the source's own set, this half of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneError {
    BadLaneMembers,
    LanePatch,
    NoSource,
}

impl std::fmt::Display for LaneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LaneError::BadLaneMembers => "BadLaneMembers",
            LaneError::LanePatch => "LanePatch",
            LaneError::NoSource => "NoSource",
        })
    }
}

impl std::error::Error for LaneError {}

/// One compiled variant: shape, width, row tiles, output stride, column map,
/// words tiled (else MLX's, decode.py nt 0) (lane_w.zig:33 Spec).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Spec {
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: u16,
    pub tmr: usize,
    pub ld: usize,
    pub mapped: bool,
    pub tiled: bool,
}

impl Default for Spec {
    fn default() -> Self {
        Spec {
            n: 0,
            k: 0,
            bits: 0,
            group: 0,
            tmr: 0,
            ld: 0,
            mapped: false,
            tiled: true,
        }
    }
}

/// K slices for an n by k product as lane_qmm.split_k: fixed by the shape,
/// never by the row count (lane_w.zig:39 splitK).
pub fn split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(32);
    let mut sk = 1;
    while sk < 8 && tiles * sk < 1024 && (k / 64) / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk
}

/// Rows tile 16 at a time up to 32 (lane_qmm's ROW_BLOCK): a row's sums never
/// depend on its window (lane_w.zig:96 rowBlock).
pub fn row_block(rows: usize) -> usize {
    rows.div_ceil(16).saturating_mul(16).min(32)
}

/// The kernel function a source defines (lane_w.zig:76 functionName);
/// upstream returns a sentinel-terminated copy, the port a slice.
///
/// # Errors
/// [`LaneError::LanePatch`] without the kernel marker or its `(`.
pub fn function_name(text: &str) -> Result<&str, LaneError> {
    const MARK: &str = "[[kernel]] void ";
    let at = text.find(MARK).ok_or(LaneError::LanePatch)? + MARK.len();
    let end = at + text[at..].find('(').ok_or(LaneError::LanePatch)?;
    Ok(&text[at..end])
}

/// The recorded lane kernel's text for this GPU: the `-lanes` twin without
/// tensor units (lane_w.zig:47 template).
///
/// # Errors
/// [`LaneError::NoSource`] when the recorded text is absent.
pub fn template(tensor_units: bool) -> Result<&'static str, LaneError> {
    let name = if tensor_units {
        "lane_qmm_bytes_grouped_68a0697c6f38c26d.metal"
    } else {
        "lane_qmm_bytes_grouped_68a0697c6f38c26d-lanes.metal"
    };
    generated_sources::SOURCES
        .iter()
        .find(|s| s.name == name)
        .map(|s| s.text)
        .ok_or(LaneError::NoSource)
}

/// `text` with `from` replaced by `to`; it must appear exactly once
/// (lane_w.zig:53 swap).
fn swap(text: &str, from: &str, to: &str) -> Result<String, LaneError> {
    if text.matches(from).count() != 1 {
        return Err(LaneError::LanePatch);
    }
    Ok(text.replace(from, to))
}

/// The lane kernel at `s` (any width staged as bytes, sums over GS, stores at
/// stride `ld`): the recorded arithmetic (lane_w.zig:59 source).
///
/// # Errors
/// [`LaneError::LanePatch`] when a recorded constant or fragment is not
/// exactly once in `text_in`.
pub fn source(text_in: &str, s: Spec) -> Result<String, LaneError> {
    let mut text = text_in.to_owned();
    let consts = [
        ("TMR", s.tmr),
        ("N", s.n),
        ("K", s.k),
        ("SK", split_k(s.n, s.k)),
        ("BITS", s.bits as usize),
        ("GS", s.group as usize),
        ("TILED", usize::from(s.tiled)),
    ];
    for (name, value) in consts {
        text = variants::constant(&text, name, value).map_err(|_| LaneError::LanePatch)?;
    }
    text = swap(
        &text,
        "static_assert(BITS == 5 || BITS == 6 || BITS == 8, \"bytes for 5-, 6- and 8-bit weights\");",
        "static_assert(BITS >= 2 && BITS <= 8, \"codes of 2 to 8 bits staged as bytes\");",
    )?;
    text = swap(
        &text,
        "for (int i = 0; i < 32; i++) acc += float(X[m * K + g * 32 + i]);",
        "for (int i = 0; i < FZ_GS; i++) acc += float(X[m * K + g * FZ_GS + i]);",
    )?;
    let lanes = text.contains("Y[m * N + nn + (j & 1) + 8 * (j >> 1)]");
    text = if lanes {
        swap(
            &text,
            "Y[m * N + nn + (j & 1) + 8 * (j >> 1)]",
            "Y[m * FZ_LD + FZ_COL(nn + (j & 1) + 8 * (j >> 1))]",
        )?
    } else {
        swap(&text, "Y[m * N + nn + j]", "Y[m * FZ_LD + FZ_COL(nn + j)]")?
    };
    if s.mapped {
        text = swap(
            &text,
            "  device bfloat16_t* Y [[buffer(5)]],\n",
            "  device bfloat16_t* Y [[buffer(5)]],\n  const device uint32_t* FZ_MAP [[buffer(6)]],\n",
        )?;
    }
    let col = if s.mapped { "(FZ_MAP[c])" } else { "(c)" };
    Ok(format!(
        "#define FZ_GS {}\n#define FZ_LD {}\n#define FZ_COL(c) {}\n{}",
        s.group, s.ld, col, text
    ))
}

/// Run columns to fused columns from a `.members` table of (run, row in run,
/// row in fused output) per member (lane_w.zig:128 columnMaps). Every fused
/// column must be written exactly once.
///
/// # Errors
/// [`LaneError::BadLaneMembers`] for a run past the table, an empty or
/// inverted member range, or a column outside the fused width or written twice.
pub fn column_maps(members: &[u32], run_rows: &[usize]) -> Result<Vec<Vec<u32>>, LaneError> {
    let mut maps: Vec<Vec<u32>> = run_rows.iter().map(|n| vec![u32::MAX; *n]).collect();
    let count = members.len() / 3;
    for i in 0..count {
        let run = members[i * 3] as usize;
        if run >= run_rows.len() {
            return Err(LaneError::BadLaneMembers);
        }
        let start = members[i * 3 + 1] as usize;
        // a member runs to the next start in its run
        let mut end = run_rows[run];
        for j in 0..count {
            if members[j * 3] as usize == run && members[j * 3 + 1] as usize > start {
                end = end.min(members[j * 3 + 1] as usize);
            }
        }
        if start >= end {
            return Err(LaneError::BadLaneMembers);
        }
        for (offset, column) in maps[run][start..end].iter_mut().enumerate() {
            *column = members[i * 3 + 2] + offset as u32;
        }
    }
    let total: usize = run_rows.iter().sum();
    let mut seen = vec![false; total];
    for map in &maps {
        for &c in map {
            let c = c as usize;
            if c >= total || seen[c] {
                return Err(LaneError::BadLaneMembers);
            }
            seen[c] = true;
        }
    }
    Ok(maps)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (lane_w_test.zig:10): every recorded lane
    /// kernel's SK from its shape alone.
    #[test]
    fn split_k_gives_every_recorded_lane_kernels_sk_from_its_shape() {
        let recorded: [[usize; 3]; 7] = [
            [13952, 2560, 4],
            [16480, 2560, 2],
            [2560, 6144, 8],
            [248320, 2560, 1],
            [12800, 2560, 4],
            [2560, 2560, 4],
            [79616, 2560, 1],
        ];
        for [n, k, want] in recorded {
            assert_eq!(split_k(n, k), want, "n {n} k {k}");
        }
    }

    /// Upstream's third walk (lane_w_test.zig:38): a run's columns land at
    /// their members' fused columns, adjacent or not.
    #[test]
    fn a_runs_columns_land_at_their_members_fused_columns() {
        // q 4 rows and idx 2 rows in run 0, v 3 rows in run 1:
        // fused q | k(=run 0 too, 1 row) | v | idx
        let members: [u32; 12] = [0, 0, 0, 0, 4, 4, 1, 0, 5, 0, 5, 8];
        let maps = column_maps(&members, &[7, 3]).unwrap();
        assert_eq!(maps[0], [0, 1, 2, 3, 4, 8, 9]);
        assert_eq!(maps[1], [5, 6, 7]);
        assert_eq!(
            column_maps(&[0, 0, 0, 2, 0, 7], &[7, 3]),
            Err(LaneError::BadLaneMembers)
        );
    }

    /// Upstream's second walk (lane_w_test.zig:15): every recorded lane text
    /// takes any width, a row stride and a column map, and keeps its
    /// arithmetic.
    #[test]
    fn every_recorded_lane_text_takes_any_width_stride_and_column_map() {
        let mut seen = 0;
        for recorded in generated_sources::SOURCES
            .iter()
            .filter(|s| s.name.contains("lane_qmm_bytes_grouped"))
        {
            seen += 1;
            for mapped in [false, true] {
                let out = source(
                    recorded.text,
                    Spec {
                        n: 512,
                        k: 6144,
                        bits: 3,
                        group: 64,
                        tmr: 2,
                        ld: 13952,
                        mapped,
                        tiled: true,
                    },
                )
                .unwrap();
                assert!(out.contains("constexpr int BITS = 3;"));
                assert!(out.contains("constexpr int SK = 8;"));
                assert!(out.contains("constexpr int TMR = 2;"));
                assert!(out.contains("#define FZ_GS 64\n#define FZ_LD 13952\n"));
                assert_eq!(
                    out.matches("FZ_MAP [[buffer(6)]]").count(),
                    usize::from(mapped)
                );
                assert_eq!(out.matches("g * 32 + i").count(), 0);
                // the sums: one fma per scale and bias, unchanged
                assert_eq!(
                    out.matches("fma(").count(),
                    recorded.text.matches("fma(").count()
                );
            }
        }
        assert_eq!(seen, 16);
    }

    /// The rows tile (lane_w.zig:96): whole 16-row tiles, capped at 32.
    #[test]
    fn the_rows_tile_is_whole_sixteens_capped_at_32() {
        for (rows, want) in [(1, 16), (16, 16), (17, 32), (32, 32), (33, 32)] {
            assert_eq!(row_block(rows), want, "rows {rows}");
        }
    }

    /// The kernel function's name, and a text without one refused.
    #[test]
    fn the_kernel_function_name_is_read_from_its_marker() {
        let text = "x\n[[kernel]] void lane_qmm(device float* A [[buffer(0)]]) {\n}";
        assert_eq!(function_name(text).unwrap(), "lane_qmm");
        assert_eq!(function_name("no kernel here"), Err(LaneError::LanePatch));
        assert_eq!(
            function_name("[[kernel]] void broken"),
            Err(LaneError::LanePatch)
        );
    }
}
