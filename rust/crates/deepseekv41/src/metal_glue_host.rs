//! Host checks and RoPE tables of the DeepSeek V4.1 Metal glue kernels.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/glue.zig` (kernel
//! names, `checkEmbed`, `checkRope`), `mv.zig` (`Call`, `check`) and
//! `glue_k.zig` (`ropeInPlace`, `ropeCheck`, `RopeSpec`, `ropeFreqs`,
//! `ropeRow`, `ropeTable`), with their four host tests. Metal pipeline
//! creation, encoders and dispatches stay device-bound gaps.

/// The glue kernel names (`glue.zig:8  pub const names`).
pub const NAMES: [&str; 12] = [
    "tf_dsv41_g_rmsnorm",
    "tf_dsv41_g_rope",
    "tf_dsv41_g_fp4pack",
    "tf_dsv41_g_fp4rt",
    "tf_dsv41_g_pool2",
    "tf_dsv41_g_cand",
    "tf_dsv41_g_hcmix",
    "tf_dsv41_g_hcpre",
    "tf_dsv41_g_hcpost",
    "tf_dsv41_g_scatter",
    "tf_dsv41_g_embed",
    "tf_dsv41_g_hcmean",
];

/// Why a glue launch's arguments were refused (`glue.zig` / `mv.zig` /
/// `glue_k.zig`'s error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadEmbedShape,
    BadRopeShape,
    BadRopeStride,
    BadMvShape,
    BadQuantShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadEmbedShape => "BadEmbedShape",
            Error::BadRopeShape => "BadRopeShape",
            Error::BadRopeStride => "BadRopeStride",
            Error::BadMvShape => "BadMvShape",
            Error::BadQuantShape => "BadQuantShape",
        })
    }
}

impl std::error::Error for Error {}

/// Embed's table must have columns and rows (`glue.zig:133  pub fn checkEmbed`).
///
/// # Errors
/// [`Error::BadEmbedShape`] for a zero dimension or vocabulary.
pub fn check_embed(dim: u32, vocab: u32) -> Result<(), Error> {
    if dim == 0 || vocab == 0 {
        return Err(Error::BadEmbedShape);
    }
    Ok(())
}

/// The argument refusals of rope, before the launch computes head - 64: a
/// head under 64 or odd, no heads, no rows (`glue.zig:69  pub fn checkRope`).
///
/// # Errors
/// [`Error::BadRopeShape`].
pub fn check_rope(heads: u32, head: u32, positions: u32) -> Result<(), Error> {
    if heads == 0 || positions == 0 {
        return Err(Error::BadRopeShape);
    }
    if head < 64 || head % 2 != 0 {
        return Err(Error::BadRopeShape);
    }
    Ok(())
}

/// A bf16 matvec call's shape (`mv.zig  Call`'s k/n/rows fields).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MvCall {
    pub k: u32,
    pub n: u32,
    pub rows: u32,
}

/// A bf16 matvec refuses zero rows, k or n (`mv.zig:65  pub fn check`).
///
/// # Errors
/// [`Error::BadMvShape`].
pub fn check_mv(c: MvCall) -> Result<(), Error> {
    if c.rows == 0 || c.k == 0 || c.n == 0 {
        return Err(Error::BadMvShape);
    }
    Ok(())
}

/// Rows of `heads` heads, the rope tail at element `off` of each head;
/// strides in bf16 elements, all even (`glue_k.zig:93  pub const RopeCall`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RopeCall {
    pub rows: u32,
    pub heads: u32,
    pub pairs: u32,
    pub ldx: u32,
    pub hx: u32,
    pub ox: u32,
    pub ldy: u32,
    pub hy: u32,
    pub oy: u32,
}

/// An in-place call on `[rows][heads][head_dim]` rows: the last `2 * pairs`
/// elements of each head (`glue_k.zig:99  pub fn ropeInPlace`).
#[must_use]
pub fn rope_in_place(rows: u32, heads: u32, head_dim: u32, pairs: u32) -> RopeCall {
    let tail = head_dim - 2 * pairs;
    RopeCall {
        rows,
        heads,
        pairs,
        ldx: heads * head_dim,
        hx: head_dim,
        ox: tail,
        ldy: heads * head_dim,
        hy: head_dim,
        oy: tail,
    }
}

/// Strides must be even and the shape non-empty with pairs in 1..=32
/// (`glue_k.zig:104  pub fn ropeCheck`).
///
/// # Errors
/// [`Error::BadRopeStride`] or [`Error::BadRopeShape`].
pub fn rope_check(c: RopeCall) -> Result<(), Error> {
    for v in [c.ldx, c.hx, c.ox, c.ldy, c.hy, c.oy] {
        if v % 2 != 0 {
            return Err(Error::BadRopeStride);
        }
    }
    if c.rows == 0 || c.heads == 0 || c.pairs == 0 || c.pairs > 32 {
        return Err(Error::BadRopeShape);
    }
    Ok(())
}

/// A RoPE spectrum (`glue_k.zig:141  pub const RopeSpec`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeSpec {
    pub theta: f64,
    pub dim: u32,
    pub factor: f32,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub original: u32,
}

impl Default for RopeSpec {
    fn default() -> RopeSpec {
        RopeSpec {
            theta: 0.0,
            dim: 64,
            factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original: 0,
        }
    }
}

impl RopeSpec {
    /// Layers without compression: plain rope_theta, no YaRN
    /// (`glue_k.zig:150  pub const sliding`).
    #[must_use]
    pub fn sliding() -> RopeSpec {
        RopeSpec {
            theta: 10000.0,
            ..RopeSpec::default()
        }
    }

    /// Compressed layers: compress_rope_theta with the release's rope_scaling
    /// (`glue_k.zig:152  pub const compressed`).
    #[must_use]
    pub fn compressed() -> RopeSpec {
        RopeSpec {
            theta: 160000.0,
            factor: 16.0,
            original: 65536,
            ..RopeSpec::default()
        }
    }
}

fn corrected_dim(s: RopeSpec, rotations: f64) -> f64 {
    let dim = f64::from(s.dim);
    dim * (f64::from(s.original) / (rotations * 2.0 * std::f64::consts::PI)).ln()
        / (2.0 * s.theta.ln())
}

/// The spectrum's dim / 2 fp32 frequencies, each step rounded to fp32 as
/// torch's eager ops do (`glue_k.161  pub fn ropeFreqs`).
pub fn rope_freqs(s: RopeSpec, out: &mut [f32]) {
    let dim = s.dim as f32;
    for (i, f) in out.iter_mut().enumerate() {
        let e = (2 * i) as f32 / dim;
        *f = 1.0 / s.theta.powf(f64::from(e)) as f32;
    }
    if s.original == 0 {
        return;
    }
    let low = corrected_dim(s, s.beta_fast).floor().max(0.0);
    let high = corrected_dim(s, s.beta_slow)
        .ceil()
        .min(f64::from(s.dim) - 1.0);
    let span = ((high - low).max(1e-3)) as f32;
    for (i, f) in out.iter_mut().enumerate() {
        let ramp = ((i as f32 - low as f32) / span).clamp(0.0, 1.0);
        let smooth = 1.0 - ramp;
        *f = *f / s.factor * (1.0 - smooth) + *f * smooth;
    }
}

/// Position `pos`'s (cos, sin) pairs: the fp32 angle pos * freq, then its
/// cos and sin rounded once to fp32 (`glue_k.zig:175  pub fn ropeRow`).
pub fn rope_row(freqs: &[f32], pos: u32, out: &mut [[f32; 2]]) {
    for (f, o) in freqs.iter().zip(out.iter_mut()) {
        let angle = f64::from(pos as f32 * *f);
        *o = [angle.cos() as f32, angle.sin() as f32];
    }
}

/// The table `[positions][dim / 2]` of (cos, sin) the rope kernel reads,
/// built for one spectrum (`glue_k.zig:187  pub fn ropeTable`).
#[must_use]
pub fn rope_table(s: RopeSpec, positions: u32) -> Vec<[f32; 2]> {
    let mut freqs = vec![0f32; (s.dim / 2) as usize];
    rope_freqs(s, &mut freqs);
    let mut out = vec![[0f32; 2]; positions as usize * freqs.len()];
    for p in 0..positions as usize {
        rope_row(&freqs, p as u32, &mut out[p * freqs.len()..][..freqs.len()]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `glue.zig:181` test "embed refuses a table with no columns or no rows, and takes every table with both".
    #[test]
    fn metal_glue_check_embed() {
        assert_eq!(Err(Error::BadEmbedShape), check_embed(0, 300));
        assert_eq!(Err(Error::BadEmbedShape), check_embed(5120, 0));
        assert_eq!(Err(Error::BadEmbedShape), check_embed(0, 0));
        assert_eq!(Ok(()), check_embed(1, 1));
        assert_eq!(Ok(()), check_embed(5120, 129280));
    }

    /// Mirrors `glue.zig:189` test "rope refuses a zero heads or positions and a head under 64 or odd, and takes the served heads".
    #[test]
    fn metal_glue_check_rope() {
        assert_eq!(Err(Error::BadRopeShape), check_rope(0, 64, 8192));
        assert_eq!(Err(Error::BadRopeShape), check_rope(16, 64, 0));
        assert_eq!(Err(Error::BadRopeShape), check_rope(16, 63, 8192));
        assert_eq!(Err(Error::BadRopeShape), check_rope(16, 65, 8192));
        assert_eq!(Ok(()), check_rope(16, 64, 8192));
        assert_eq!(Ok(()), check_rope(1, 128, 1));
    }

    /// Mirrors `glue.zig:198` test "mv refuses a zero rows, k or n by name; the wrapper's own zero rows returns before it".
    #[test]
    fn metal_glue_check_mv() {
        assert_eq!(
            Err(Error::BadMvShape),
            check_mv(MvCall { k: 0, n: 8, rows: 1 })
        );
        assert_eq!(
            Err(Error::BadMvShape),
            check_mv(MvCall { k: 8, n: 0, rows: 1 })
        );
        assert_eq!(
            Err(Error::BadMvShape),
            check_mv(MvCall { k: 0, n: 0, rows: 3 })
        );
        assert_eq!(
            Err(Error::BadMvShape),
            check_mv(MvCall { k: 8, n: 8, rows: 0 })
        );
        assert_eq!(Ok(()), check_mv(MvCall { k: 8, n: 8, rows: 1 }));
        assert_eq!(
            Ok(()),
            check_mv(MvCall {
                k: 8192,
                n: 5120,
                rows: 16
            })
        );
    }

    /// Mirrors `glue_k.zig:196` test "the two spectra: sliding is plain theta, compressed divides the slow end by the factor and keeps the fast end".
    #[test]
    fn metal_glue_k_rope_spectra() {
        let mut plain = [0f32; 32];
        let mut yarn = [0f32; 32];
        rope_freqs(RopeSpec::sliding(), &mut plain);
        rope_freqs(RopeSpec::compressed(), &mut yarn);
        assert_eq!(1.0f32, plain[0]);
        assert_eq!(1.0f32, yarn[0]);
        assert!((plain[31] - 1.3335e-4).abs() / 1.3335e-4 < 1e-3);
        let mut base = [0f32; 32];
        rope_freqs(
            RopeSpec {
                theta: 160000.0,
                ..RopeSpec::default()
            },
            &mut base,
        );
        assert!((base[31] / 16.0 - yarn[31]).abs() / yarn[31] < 1e-6);
        assert_eq!(base[0], yarn[0]);
    }

    /// Port-added: in-place rope call geometry and stride/shape guards.
    #[test]
    fn metal_glue_k_rope_in_place_and_checks() {
        let c = rope_in_place(3, 8, 128, 32);
        assert_eq!(64, c.ox);
        assert_eq!(1024, c.ldx);
        assert_eq!(Ok(()), rope_check(c));
        let mut odd = c;
        odd.hx = 127;
        assert_eq!(Err(Error::BadRopeStride), rope_check(odd));
        let mut bad = c;
        bad.pairs = 33;
        assert_eq!(Err(Error::BadRopeShape), rope_check(bad));
        let table = rope_table(RopeSpec::sliding(), 2);
        assert_eq!(64, table.len());
        assert_eq!([1.0, 0.0], table[0]);
    }
}
