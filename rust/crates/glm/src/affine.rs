//! GLM-5.3-Flash's affine matrices at any MLX width: stored shapes, byte spans
//! and the widths each device path reads.
//!
//! Port of `zig/src/families/glm/affine.zig` (240 lines). The device buffer
//! handle is an opaque owned integer id (never dereferenced); the Zig
//! comptime reflection over Tally/allNative inputs is an explicit slice.

pub use tensorfold_core::quant::mlx_widths::Width;

/// The width every GLM kernel is generated for: 4 bits in groups of 64
/// (`glm/quant.zig`'s `uniform`).
pub const UNIFORM: Width = Width { bits: 4, group: 64 };

/// A tensor slice inside a device buffer: the buffer id (opaque, never
/// dereferenced here) and the byte offset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ref {
    pub buf: usize,
    pub off: usize,
}

impl Ref {
    #[must_use]
    pub fn at(self, by: usize) -> Ref {
        Ref {
            buf: self.buf,
            off: self.off + by,
        }
    }
}

/// The most runs a fused matrix splits into: its members.
pub const MAX_RUNS: usize = 6;

/// A run of a split stack: one member (0.6.6 calls each apart), rows
/// [row, row + n) of the fused output, bytes its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub w: Ref,
    pub s: Ref,
    pub b: Ref,
    pub row: u32,
    pub n: u32,
    pub bits: u8,
    pub group: u16,
    pub tfq3_ends: [u32; MAX_RUNS - 1],
}

/// An MLX affine matrix: w [n, k bits / 32] u32, s and b [n, k / group] bf16
/// (stacked: [e, n, ...]); or `fp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine {
    pub w: Ref,
    pub s: Ref,
    pub b: Ref,
    pub n: u32,
    pub k: u32,
    pub bits: u8,
    pub group: u16,
    /// Runs past the first, whose bytes and width are the matrix's own: 0 for
    /// one width.
    pub more: u8,
    pub runs: [Run; MAX_RUNS - 1],
    /// The FP8 checkpoint's E4M3 codes [n, k], s its f32 scales
    /// [n / 128, k / 128], no b.
    pub fp8: bool,
    /// Member ends; zero means standalone TFQ3.
    pub tfq3_ends: [u32; MAX_RUNS - 1],
}

impl Default for Affine {
    fn default() -> Affine {
        Affine {
            w: Ref::default(),
            s: Ref::default(),
            b: Ref::default(),
            n: 0,
            k: 0,
            bits: 0,
            group: 0,
            more: 0,
            runs: [Run::default(); MAX_RUNS - 1],
            fp8: false,
            tfq3_ends: [0; MAX_RUNS - 1],
        }
    }
}

impl Affine {
    #[must_use]
    pub fn width(self) -> Width {
        Width {
            bits: self.bits,
            group: self.group,
        }
    }

    /// Run `i` (the first: the matrix's own bytes and width).
    ///
    /// Upstream: `affine.zig:33  pub fn run`.
    #[must_use]
    pub fn run(&self, i: usize) -> Run {
        if i > 0 {
            return self.runs[i - 1];
        }
        Run {
            w: self.w,
            s: self.s,
            b: self.b,
            row: 0,
            n: if self.more == 0 {
                self.n
            } else {
                self.runs[0].row
            },
            bits: self.bits,
            group: self.group,
            tfq3_ends: self.tfq3_ends,
        }
    }
}

/// Bytes of [n, k]'s packed codes at `w` (affine.zig:42).
///
/// Upstream: `affine.zig:42  pub fn wBytes`.
#[must_use]
pub fn w_bytes(n: usize, k: usize, w: Width) -> usize {
    n * k * usize::from(w.bits) / 8
}

/// Bytes of [n, k]'s bf16 scale (or bias) table at `w`.
///
/// Upstream: `affine.zig:47  pub fn sBytes`.
#[must_use]
pub fn s_bytes(n: usize, k: usize, w: Width) -> usize {
    n * (k / usize::from(w.group)) * 2
}

/// Bytes of [n, k]'s codes and both tables at `w`.
///
/// Upstream: `affine.zig:52  pub fn bytes`.
#[must_use]
pub fn bytes(n: usize, k: usize, w: Width) -> usize {
    w_bytes(n, k, w) + 2 * s_bytes(n, k, w)
}

/// The FP8 checkpoint's square scale blocks: a scale for each 128 rows by 128
/// columns.
pub const FP8_BLOCK: usize = 128;

/// Bytes of an FP8 [n, k]'s f32 scales, [n / 128, k / 128]; null unless n and
/// k are whole blocks.
///
/// Upstream: `affine.zig:59  pub fn fp8Scales`.
#[must_use]
pub fn fp8_scales(n: usize, k: usize) -> Option<usize> {
    if n == 0 || k == 0 || n % FP8_BLOCK != 0 || k % FP8_BLOCK != 0 {
        return None;
    }
    Some((n / FP8_BLOCK) * (k / FP8_BLOCK) * 4)
}

/// Bytes of an FP8 [n, k]: a byte a code, then its scales.
///
/// Upstream: `affine.zig:68  pub fn fp8Bytes`.
#[must_use]
pub fn fp8_bytes(n: usize, k: usize) -> usize {
    n * k + fp8_scales(n, k).unwrap_or(0)
}

/// [n, k]'s stored shapes at `w`: u32 words [n, k bits / 32], bf16 tables
/// [n, k / group]; null when k does not pack.
///
/// Upstream: `affine.zig:73  pub fn shapes`.
#[must_use]
pub fn shapes(n: usize, k: usize, w: Width) -> Option<[[usize; 2]; 2]> {
    if k == 0
        || usize::from(w.group) == 0
        || k % usize::from(w.group) != 0
        || k * usize::from(w.bits) % 32 != 0
    {
        return None;
    }
    Some([
        [n, k * usize::from(w.bits) / 32],
        [n, k / usize::from(w.group)],
    ])
}

/// Columns [lo, lo + k) as (offset, length) in a row's words and in its
/// tables; null unless whole groups and words.
///
/// Upstream: `affine.zig:80  pub fn cut`.
#[must_use]
pub fn cut(lo: usize, k: usize, w: Width) -> Option<[[usize; 2]; 2]> {
    if usize::from(w.group) == 0
        || lo % usize::from(w.group) != 0
        || shapes(1, k, w).is_none()
    {
        return None;
    }
    Some([
        [w_bytes(1, lo, w), w_bytes(1, k, w)],
        [s_bytes(1, lo, w), s_bytes(1, k, w)],
    ])
}

/// Matrices (each run of a split stack) by width, for a plan's summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// By bits (index 0..8), then group 32, 64, 128.
    pub count: [[u32; 3]; 9],
    pub tfq3: [u32; 6],
    pub fp8: u32,
}

impl Tally {
    /// Record one affine matrix's runs (`affine.zig:86  Tally.add` for an
    /// Affine; the Zig reflection over containers is an explicit slice of
    /// matrices here).
    pub fn add_affine(&mut self, v: &Affine) {
        if v.fp8 {
            self.fp8 += 1;
            return;
        }
        for i in 0..usize::from(v.more) + 1 {
            let r = v.run(i);
            if r.n > 0 && r.bits > 0 {
                if r.group == 512 && r.bits < 6 {
                    self.tfq3[usize::from(r.bits)] += 1;
                } else if r.group.is_power_of_two() && r.group >= 32 {
                    let gi = r.group.trailing_zeros().saturating_sub(5) as usize;
                    if gi < 3 && usize::from(r.bits) < 9 {
                        self.count[usize::from(r.bits)][gi] += 1;
                    }
                }
            }
        }
    }

    /// "4-bit/64 x12, 8-bit/64 x3" (affine.zig:105  Tally.summary).
    #[must_use]
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        for (bits, groups) in self.count.iter().enumerate() {
            for (gi, &x) in groups.iter().enumerate() {
                if x > 0 {
                    parts.push(format!("{bits}-bit/{} x{x}", 32u32 << gi));
                }
            }
        }
        for (bits, &x) in self.tfq3.iter().enumerate() {
            if x > 0 {
                parts.push(format!("TFQ3 {bits}b x{x}"));
            }
        }
        if self.fp8 > 0 {
            parts.push(format!("FP8 E4M3/128x128 x{}", self.fp8));
        }
        parts.join(", ")
    }
}

/// The device paths that read affine matrices, by projection class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Embed,
    KdaIn,
    KdaGate,
    KdaOut,
    MlaIn,
    MlaQ,
    KvB,
    MlaOut,
    DenseMlp,
    SharedExpert,
    RoutedExperts,
    Head,
    EhProj,
}

/// The code widths the row kernels unpack, in groups of 32, 64, 128.
pub const ROW_BITS: [u8; 6] = [2, 3, 4, 5, 6, 8];

/// Whether a path's kernels read `w`: kv_b 4/64, the embedding 4/6/8 in groups
/// of 64, the rest the row kernels' widths.
///
/// Upstream: `affine.zig:119  pub fn reads`.
#[must_use]
pub fn reads(path: Path, w: Width) -> bool {
    match path {
        Path::KvB => w == UNIFORM,
        Path::Embed => {
            w.group == 64 && (w.bits == 4 || w.bits == 6 || w.bits == 8)
        }
        _ => {
            (w.group == 512 && (w.bits == 4 || w.bits == 5))
                || (ROW_BITS.contains(&w.bits)
                    && (w.group == 32 || w.group == 64 || w.group == 128))
        }
    }
}

/// Why a width or row count was refused (`affine.zig:130  admit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitError {
    UnsupportedWidth,
    UnsupportedShape,
}

impl std::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AdmitError::UnsupportedWidth => "UnsupportedWidth",
            AdmitError::UnsupportedShape => "UnsupportedShape",
        })
    }
}

impl std::error::Error for AdmitError {}

/// Refuses, by tensor name's path, a width the path's kernels do not read: a
/// load fails before any weight is read.
///
/// Upstream: `affine.zig:130  pub fn admit`.
///
/// # Errors
/// [`AdmitError::UnsupportedWidth`] for a width the path does not read,
/// [`AdmitError::UnsupportedShape`] for rows not in fours.
pub fn admit(_name: &str, path: Path, w: Width, rows: usize) -> Result<(), AdmitError> {
    if !reads(path, w) {
        return Err(AdmitError::UnsupportedWidth);
    }
    if rows % 4 == 0 {
        return Ok(());
    }
    Err(AdmitError::UnsupportedShape)
}

/// Whether every matrix in `v` takes the generated kernels (one width, 4/64):
/// no other width's pipelines needed. Zig's comptime walk over arbitrary
/// containers is a slice of matrices (`None` entries are allowed, matching
/// upstream's optional branch).
///
/// Upstream: `affine.zig:144  pub fn allNative`.
#[must_use]
pub fn all_native(v: &[Option<&Affine>]) -> bool {
    v.iter().all(|x| match x {
        None => true,
        Some(a) => a.n == 0 || (a.more == 0 && a.bits == 4 && a.group == 64),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors affine.zig:171.
    #[test]
    fn stored_shapes_and_bytes_follow_the_width_4_64_keeps_the_4_bit_matrixs() {
        assert_eq!(
            shapes(4096, 4096, UNIFORM),
            Some([[4096, 512], [4096, 64]])
        );
        assert_eq!(w_bytes(4096, 4096, UNIFORM), 4096 * 4096 / 2);
        assert_eq!(s_bytes(4096, 4096, UNIFORM), 4096 * (4096 / 64) * 2);
        let cases: [(Width, [usize; 2]); 5] = [
            (Width { bits: 2, group: 64 }, [16, 4]),
            (Width { bits: 3, group: 32 }, [24, 8]),
            (Width { bits: 5, group: 64 }, [40, 4]),
            (Width { bits: 6, group: 128 }, [48, 2]),
            (Width { bits: 8, group: 64 }, [64, 4]),
        ];
        for (w, want) in cases {
            let s = shapes(7, 256, w).unwrap();
            assert_eq!(want[0], s[0][1]);
            assert_eq!(want[1], s[1][1]);
            assert_eq!(7 * 4 * s[0][1], w_bytes(7, 256, w));
        }
        assert_eq!(shapes(1, 96, Width { bits: 4, group: 64 }), None);
    }

    /// Mirrors affine.zig:188.
    #[test]
    fn a_column_cut_keeps_whole_groups_and_words_at_every_width() {
        assert_eq!(
            cut(4096, 4096, UNIFORM),
            Some([[2048, 2048], [128, 128]])
        );
        assert_eq!(
            cut(1024, 1024, Width { bits: 5, group: 64 }),
            Some([[640, 640], [32, 32]])
        );
        assert_eq!(cut(32, 1024, UNIFORM), None);
        assert_eq!(cut(64, 1024, Width { bits: 6, group: 128 }), None);
    }

    /// Mirrors affine.zig:196.
    #[test]
    fn every_device_path_admits_4_64_the_oq_widths_where_their_kernels_read_them_others_refused_by_name()
    {
        let uniform = UNIFORM;
        for p in [
            Path::Embed,
            Path::KdaIn,
            Path::KdaGate,
            Path::KdaOut,
            Path::MlaIn,
            Path::MlaQ,
            Path::KvB,
            Path::MlaOut,
            Path::DenseMlp,
            Path::SharedExpert,
            Path::RoutedExperts,
            Path::Head,
            Path::EhProj,
        ] {
            assert_eq!(admit("x", p, uniform, 64), Ok(()));
            assert_eq!(
                admit("x", p, Width { bits: 7, group: 64 }, 64),
                Err(AdmitError::UnsupportedWidth)
            );
            assert_eq!(
                admit("x", p, Width { bits: 4, group: 16 }, 64),
                Err(AdmitError::UnsupportedWidth)
            );
            assert_eq!(
                admit("x", p, uniform, 66),
                Err(AdmitError::UnsupportedShape)
            );
        }
        for w in [
            Width { bits: 2, group: 64 },
            Width { bits: 5, group: 64 },
            Width { bits: 6, group: 64 },
            Width { bits: 8, group: 64 },
            Width { bits: 3, group: 32 },
            Width { bits: 5, group: 128 },
        ] {
            for p in [
                Path::KdaIn,
                Path::KdaGate,
                Path::KdaOut,
                Path::MlaIn,
                Path::MlaQ,
                Path::MlaOut,
                Path::DenseMlp,
                Path::SharedExpert,
                Path::RoutedExperts,
                Path::Head,
                Path::EhProj,
            ] {
                assert_eq!(admit("x", p, w, 64), Ok(()));
            }
        }
        assert_eq!(
            admit("x", Path::Embed, Width { bits: 8, group: 64 }, 64),
            Ok(())
        );
        assert_eq!(
            admit("x", Path::Embed, Width { bits: 2, group: 64 }, 64),
            Err(AdmitError::UnsupportedWidth)
        );
        assert_eq!(
            admit("x", Path::KvB, Width { bits: 8, group: 64 }, 64),
            Err(AdmitError::UnsupportedWidth)
        );
    }

    /// Mirrors affine.zig:216.
    #[test]
    fn a_matrix_of_another_width_or_a_split_stack_needs_the_other_widths_pipelines_4_64_and_none_do_not()
    {
        let r = Ref::default();
        let q = Affine {
            w: r,
            s: r,
            b: r,
            n: 64,
            k: 128,
            bits: 4,
            group: 64,
            ..Affine::default()
        };
        let none = Affine {
            w: r,
            s: r,
            b: r,
            n: 0,
            k: 128,
            bits: 0,
            group: 0,
            ..Affine::default()
        };
        assert!(all_native(&[
            Some(&q),
            Some(&none),
            None,
            Some(&q),
            Some(&q)
        ]));
        let mut eight = q;
        eight.bits = 8;
        assert!(!all_native(&[Some(&q), Some(&q), Some(&eight)]));
        let mut split = q;
        split.more = 1;
        assert!(!all_native(&[Some(&split)]));
    }
}
