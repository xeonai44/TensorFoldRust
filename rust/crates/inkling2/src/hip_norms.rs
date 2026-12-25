//! Inkling 2's embedding norm and attention-residual mixes on HIP
//! (`zig/kernels/hip/inkling2/norms.hip`).
//!
//! Port of `zig/src/families/inkling2/hip_norms.zig` (239 lines).
//!
//! Upstream's kernel-group ordering test (`hip.kernels.Group`) is not ported:
//! the HIP driver/kernel-group enum lives outside this crate slice.

use crate::config;
use crate::hip_device::{self, Arg, Device, Ptr};

/// Most rows a call takes: the CUDA engine's 2,048-row prompt chunk.
pub const MAX_ROWS: u32 = 2048;
/// Most completed blocks a residual call reads, and its sources with the
/// partial.
pub const MAX_BLOCKS: usize = config::MAX_BLOCKS;
pub const MAX_SOURCES: usize = MAX_BLOCKS + 1;
/// Most queries a residual call takes: a global layer's q, k and v.
pub const MAX_QUERIES: usize = 3;
/// A row's elements a W32 round takes, 8 to each of 32 lanes: hidden sizes are
/// whole rounds.
pub const WIDTH_STEP: u32 = 256;
/// Threads a block, which takes one row.
pub const THREADS: u32 = 256;

/// The norms modules' refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedNormsHidden,
    UnsupportedNormsSources,
    UnsupportedNormsQueries,
    Inkling2NormsShape,
    Inkling2NormsAlign,
    Inkling2NormsControl,
    BuiltWithoutKernels,
    HipFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedNormsHidden => "UnsupportedNormsHidden",
            Error::UnsupportedNormsSources => "UnsupportedNormsSources",
            Error::UnsupportedNormsQueries => "UnsupportedNormsQueries",
            Error::Inkling2NormsShape => "Inkling2NormsShape",
            Error::Inkling2NormsAlign => "Inkling2NormsAlign",
            Error::Inkling2NormsControl => "Inkling2NormsControl",
            Error::BuiltWithoutKernels => "BuiltWithoutKernels",
            Error::HipFailed => "HipFailed",
            Error::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for Error {}

impl From<hip_device::Error> for Error {
    fn from(e: hip_device::Error) -> Error {
        match e {
            hip_device::Error::HipFailed => Error::HipFailed,
            hip_device::Error::Invalid => Error::Invalid,
        }
    }
}

/// A checkpoint's norms and residual mixes as the launches serve them, from
/// its text config.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub hidden: u32,
    pub eps: f32,
    /// Most sources a mix reads: the completed blocks of the last layer, then
    /// the partial.
    pub sources: u32,
}

/// A checkpoint's geometry from its text config, refusing by name (`why` set)
/// a width or block count the kernels lack.
///
/// Upstream: `hip_norms.zig:30  pub fn geometry`.
pub fn geometry(t: &config::Text, why: &mut config::Why) -> Result<Geometry, Error> {
    if t.hidden % WIDTH_STEP != 0 {
        why.set(format!(
            "hidden_size {} is not a multiple of {}: HIP-RMS-W32 gives each of 32 lanes whole chunks of 8",
            t.hidden, WIDTH_STEP
        ));
        return Err(Error::UnsupportedNormsHidden);
    }
    if t.block == 0 {
        why.set(format!(
            "block size {} must be at least 1 to bound residual sources",
            t.block
        ));
        return Err(Error::UnsupportedNormsSources);
    }
    let blocks = t.layers.div_ceil(t.block);
    if blocks as usize > MAX_BLOCKS {
        why.set(format!(
            "{blocks} completed blocks exceed the {MAX_BLOCKS} blocks HIP-AR-SHARES holds"
        ));
        return Err(Error::UnsupportedNormsSources);
    }
    Ok(Geometry {
        hidden: t.hidden,
        eps: t.eps,
        sources: blocks + 1,
    })
}

/// binary32(1 / sqrt(hidden)), rounded once from the float64 quotient: Mini's
/// 1/48, the tiny checkpoint's 1/16.
///
/// Upstream: `hip_norms.zig:47  pub fn queryScale`.
pub fn query_scale(hidden: usize) -> f32 {
    (1.0 / (hidden as f64).sqrt()) as f32
}

/// A launch's arithmetic: the named baselines, or a contract control.
///
/// Upstream: `hip_norms.zig:52  pub const Plant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    Served,
    Rsqrt,
    SerialRho,
    SerialDot,
    ButterflyDesc,
    UnfusedSq,
    FusedShares,
    SourcesDesc,
    Expf,
    NormBf16,
    HBf16,
    SkipSource,
    NoNorm,
    EpsFixed,
}

impl Plant {
    pub fn name(self) -> &'static str {
        match self {
            Plant::Served => "served",
            Plant::Rsqrt => "rsqrt",
            Plant::SerialRho => "serial_rho",
            Plant::SerialDot => "serial_dot",
            Plant::ButterflyDesc => "butterfly_desc",
            Plant::UnfusedSq => "unfused_sq",
            Plant::FusedShares => "fused_shares",
            Plant::SourcesDesc => "sources_desc",
            Plant::Expf => "expf",
            Plant::NormBf16 => "norm_bf16",
            Plant::HBf16 => "h_bf16",
            Plant::SkipSource => "skip_source",
            Plant::NoNorm => "no_norm",
            Plant::EpsFixed => "eps_fixed",
        }
    }
}

/// The group's kernels: the embedding norm, the raw f32 residual and the
/// normed residual mix.
///
/// Upstream: `hip_norms.zig:55  pub const Kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Embed,
    Ar,
    Mix,
}

impl Kernel {
    pub const ALL: [Kernel; 3] = [Kernel::Embed, Kernel::Ar, Kernel::Mix];

    pub fn name(self) -> &'static str {
        match self {
            Kernel::Embed => "embed",
            Kernel::Ar => "ar",
            Kernel::Mix => "mix",
        }
    }
}

/// Each kernel's served launch, then the controls it is built with
/// (`norms.hip`'s instantiations).
///
/// Upstream: `hip_norms.zig:58  pub fn plants`.
pub fn plants(kernel: Kernel) -> &'static [Plant] {
    const EMBED: [Plant; 4] = [
        Plant::Served,
        Plant::SerialRho,
        Plant::NormBf16,
        Plant::EpsFixed,
    ];
    const AR: [Plant; 10] = [
        Plant::Served,
        Plant::Rsqrt,
        Plant::SerialRho,
        Plant::SerialDot,
        Plant::ButterflyDesc,
        Plant::UnfusedSq,
        Plant::FusedShares,
        Plant::SourcesDesc,
        Plant::Expf,
        Plant::EpsFixed,
    ];
    const MIX: [Plant; 8] = [
        Plant::Served,
        Plant::SerialRho,
        Plant::ButterflyDesc,
        Plant::HBf16,
        Plant::SkipSource,
        Plant::NormBf16,
        Plant::NoNorm,
        Plant::EpsFixed,
    ];
    match kernel {
        Kernel::Embed => &EMBED,
        Kernel::Ar => &AR,
        Kernel::Mix => &MIX,
    }
}

pub const KERNEL_COUNT: usize = 22;

/// Every launch's symbol, in the order `plants` lists them:
/// `tf_ink2_<kernel>`, then `tf_ink2_<kernel>_ctl_<plant>`.
pub const NAMES: [&str; KERNEL_COUNT] = [
    "tf_ink2_embed",
    "tf_ink2_embed_ctl_serial_rho",
    "tf_ink2_embed_ctl_norm_bf16",
    "tf_ink2_embed_ctl_eps_fixed",
    "tf_ink2_ar",
    "tf_ink2_ar_ctl_rsqrt",
    "tf_ink2_ar_ctl_serial_rho",
    "tf_ink2_ar_ctl_serial_dot",
    "tf_ink2_ar_ctl_butterfly_desc",
    "tf_ink2_ar_ctl_unfused_sq",
    "tf_ink2_ar_ctl_fused_shares",
    "tf_ink2_ar_ctl_sources_desc",
    "tf_ink2_ar_ctl_expf",
    "tf_ink2_ar_ctl_eps_fixed",
    "tf_ink2_mix",
    "tf_ink2_mix_ctl_serial_rho",
    "tf_ink2_mix_ctl_butterfly_desc",
    "tf_ink2_mix_ctl_h_bf16",
    "tf_ink2_mix_ctl_skip_source",
    "tf_ink2_mix_ctl_norm_bf16",
    "tf_ink2_mix_ctl_no_norm",
    "tf_ink2_mix_ctl_eps_fixed",
];

/// The launch of `kernel` with `p`, or `None` where that kernel is not built
/// with that control.
///
/// Upstream: `hip_norms.zig:84  pub fn index`.
pub fn index(kernel: Kernel, p: Plant) -> Option<usize> {
    let mut at = 0usize;
    for kk in Kernel::ALL {
        let ps = plants(kk);
        if kk == kernel {
            if let Some(i) = ps.iter().position(|q| *q == p) {
                return Some(at + i);
            }
        }
        at += ps.len();
    }
    None
}

/// The `inkling2_norms` image's launches, in `names` order.
pub struct Kernels<D: Device> {
    pub mod_: D::Module,
    pub fns: [D::Function; KERNEL_COUNT],
}

impl<D: Device> Kernels<D> {
    /// Upstream: `hip_norms.zig:98  pub fn load`.
    pub fn load(ctx: &D::Context, image: &[u8]) -> Result<Kernels<D>, Error> {
        if image.is_empty() {
            return Err(Error::BuiltWithoutKernels);
        }
        let mod_ = D::load(ctx, image)?;
        let mut fns: [Option<D::Function>; KERNEL_COUNT] = [None; KERNEL_COUNT];
        for (i, name) in NAMES.iter().enumerate() {
            match D::function(&mod_, name) {
                Ok(f) => fns[i] = Some(f),
                Err(e) => {
                    D::unload(&mod_);
                    return Err(e.into());
                }
            }
        }
        Ok(Kernels {
            mod_,
            fns: fns.map(|f| f.expect("all functions loaded")),
        })
    }

    pub fn unload(self) {
        D::unload(&self.mod_);
    }
}

/// An embedding call: each row's token (int32 on the device) through its table
/// row and `embed_norm` into out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Embed {
    /// int32 [rows], each a row of the table: the engine checks the tokens
    /// before any launch.
    pub ids: Ptr,
    /// bf16 [vocab][hidden].
    pub table: Ptr,
    /// bf16 [hidden], `embed_norm.weight`.
    pub weight: Ptr,
    /// bf16 [rows][hidden].
    pub out: Ptr,
    pub rows: u32,
    pub hidden: u32,
    pub eps: f32,
}

/// Each row's embedding under HIP-RMS-W32 and HIP-NORM-W.
///
/// Upstream: `hip_norms.zig:129  pub fn embed`.
pub fn embed<D: Device>(k: &Kernels<D>, s: D::Stream, e: Embed) -> Result<(), Error> {
    embed_as(k, s, Plant::Served, e)
}

/// `embed` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_norms.zig:134  pub fn embedAs`.
pub fn embed_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: Plant,
    e: Embed,
) -> Result<(), Error> {
    let f = index(Kernel::Embed, which).ok_or(Error::Inkling2NormsControl)?;
    check_hidden(e.hidden)?;
    if e.rows == 0 || e.rows > MAX_ROWS || e.ids == 0 || e.table == 0 || e.weight == 0 || e.out == 0
    {
        return Err(Error::Inkling2NormsShape);
    }
    if e.ids % 4 != 0 {
        return Err(Error::Inkling2NormsAlign);
    }
    for p in [e.table, e.weight, e.out] {
        if p % 16 != 0 {
            return Err(Error::Inkling2NormsAlign);
        }
    }
    let args = [
        Arg::Ptr(e.ids),
        Arg::Ptr(e.table),
        Arg::Ptr(e.weight),
        Arg::Ptr(e.out),
        Arg::I32(e.hidden as i32),
        Arg::F32(e.eps),
    ];
    D::launch(&k.fns[f], s, [e.rows, 1, 1], [THREADS, 1, 1], &args).map_err(Error::from)
}

/// A width the kernels take: whole W32 rounds, and an int on the device.
fn check_hidden(hidden: u32) -> Result<(), Error> {
    if hidden == 0 || hidden % WIDTH_STEP != 0 || hidden > i32::MAX as u32 {
        return Err(Error::UnsupportedNormsHidden);
    }
    Ok(())
}

/// A residual call: up to eight completed blocks and the partial, against nq
/// queries, for each row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mix<'a> {
    /// bf16 [rows][hidden] each, the completed blocks in order.
    pub blocks: &'a [u64],
    /// [rows][hidden], bf16 or f32: always the last source.
    pub partial: u64,
    pub partial_bf16: bool,
    /// f32 [nq][hidden]; 0 (`mix` only, one query, no blocks): no residual,
    /// the partial alone normed.
    pub query: u64,
    /// `mix`: each query's bf16 [hidden] RMSNorm weight after its residual.
    pub norms: [u64; MAX_QUERIES],
    /// `ar`: f32 [nq][rows][hidden]; `mix`: bf16 [nq][rows][hidden].
    pub out: u64,
    pub nq: u32,
    pub rows: u32,
    pub hidden: u32,
    pub eps: f32,
}

impl Default for Mix<'static> {
    fn default() -> Mix<'static> {
        Mix {
            blocks: &[],
            partial: 0,
            partial_bf16: false,
            query: 0,
            norms: [0; MAX_QUERIES],
            out: 0,
            nq: 0,
            rows: 0,
            hidden: 0,
            eps: 0.0,
        }
    }
}

/// The device's view of a residual call (`norms.hip`'s Mix), field for field.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Args {
    pub blocks: [u64; MAX_BLOCKS],
    pub partial: u64,
    pub query: u64,
    pub norms: [u64; MAX_QUERIES],
    pub out: u64,
    pub n_blocks: i32,
    pub partial_bf16: i32,
    pub nq: i32,
    pub rows: i32,
    pub hidden: i32,
    pub eps: f32,
    pub scale: f32,
    pub pad: i32,
}

pub const ARGS_BYTES: usize = 144;

fn encode_args(a: &Args) -> Vec<u8> {
    let mut out = Vec::with_capacity(ARGS_BYTES);
    for b in a.blocks {
        hip_device::put_u64(&mut out, b);
    }
    hip_device::put_u64(&mut out, a.partial);
    hip_device::put_u64(&mut out, a.query);
    for n in a.norms {
        hip_device::put_u64(&mut out, n);
    }
    hip_device::put_u64(&mut out, a.out);
    hip_device::put_i32(&mut out, a.n_blocks);
    hip_device::put_i32(&mut out, a.partial_bf16);
    hip_device::put_i32(&mut out, a.nq);
    hip_device::put_i32(&mut out, a.rows);
    hip_device::put_i32(&mut out, a.hidden);
    hip_device::put_f32(&mut out, a.eps);
    hip_device::put_f32(&mut out, a.scale);
    hip_device::put_i32(&mut out, a.pad);
    out
}

/// Decodes a recorded `Args` struct argument.
pub fn args_from_bytes(b: &[u8]) -> Args {
    let mut a = Args::default();
    for (i, x) in a.blocks.iter_mut().enumerate() {
        *x = hip_device::get_u64(b, i * 8);
    }
    a.partial = hip_device::get_u64(b, 64);
    a.query = hip_device::get_u64(b, 72);
    for (i, x) in a.norms.iter_mut().enumerate() {
        *x = hip_device::get_u64(b, 80 + i * 8);
    }
    a.out = hip_device::get_u64(b, 104);
    a.n_blocks = hip_device::get_i32(b, 112);
    a.partial_bf16 = hip_device::get_i32(b, 116);
    a.nq = hip_device::get_i32(b, 120);
    a.rows = hip_device::get_i32(b, 124);
    a.hidden = hip_device::get_i32(b, 128);
    a.eps = hip_device::get_f32(b, 132);
    a.scale = hip_device::get_f32(b, 136);
    a.pad = hip_device::get_i32(b, 140);
    a
}

/// Each row's f32 residual for each query under HIP-RMS-W32, HIP-RETRIEVE-W32
/// and HIP-AR-SHARES, unrounded.
///
/// Upstream: `hip_norms.zig:189  pub fn ar`.
pub fn ar<D: Device>(k: &Kernels<D>, s: D::Stream, m: Mix<'_>) -> Result<(), Error> {
    ar_as(k, s, Plant::Served, m)
}

/// `ar` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_norms.zig:194  pub fn arAs`.
pub fn ar_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: Plant,
    m: Mix<'_>,
) -> Result<(), Error> {
    let f = index(Kernel::Ar, which).ok_or(Error::Inkling2NormsControl)?;
    if m.query == 0 {
        return Err(Error::Inkling2NormsShape);
    }
    go(k, s, f, args(&m, false)?)
}

/// Each row's residual for each query, then its HIP-RMS-W32 and HIP-NORM-W, in
/// bf16; query 0 norms the partial alone.
///
/// Upstream: `hip_norms.zig:201  pub fn mix`.
pub fn mix<D: Device>(k: &Kernels<D>, s: D::Stream, m: Mix<'_>) -> Result<(), Error> {
    mix_as(k, s, Plant::Served, m)
}

/// `mix` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_norms.zig:206  pub fn mixAs`.
pub fn mix_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: Plant,
    m: Mix<'_>,
) -> Result<(), Error> {
    let f = index(Kernel::Mix, which).ok_or(Error::Inkling2NormsControl)?;
    if m.query == 0 && (!m.blocks.is_empty() || m.nq != 1) {
        return Err(Error::Inkling2NormsShape);
    }
    go(k, s, f, args(&m, true)?)
}

/// A residual call's device arguments, refusing what the kernels cannot serve;
/// `normed` reads a norm a query.
fn args(m: &Mix<'_>, normed: bool) -> Result<Args, Error> {
    if m.blocks.len() > MAX_BLOCKS {
        return Err(Error::UnsupportedNormsSources);
    }
    if m.nq == 0 || m.nq as usize > MAX_QUERIES {
        return Err(Error::UnsupportedNormsQueries);
    }
    check_hidden(m.hidden)?;
    if m.rows == 0 || m.rows > MAX_ROWS || m.partial == 0 || m.out == 0 {
        return Err(Error::Inkling2NormsShape);
    }
    let mut a = Args {
        blocks: [0; MAX_BLOCKS],
        partial: m.partial,
        query: m.query,
        norms: [0; MAX_QUERIES],
        out: m.out,
        n_blocks: m.blocks.len() as i32,
        partial_bf16: i32::from(m.partial_bf16),
        nq: m.nq as i32,
        rows: m.rows as i32,
        hidden: m.hidden as i32,
        eps: m.eps,
        scale: query_scale(m.hidden as usize),
        pad: 0,
    };
    for (i, b) in m.blocks.iter().enumerate() {
        if *b == 0 {
            return Err(Error::Inkling2NormsShape);
        }
        a.blocks[i] = *b;
    }
    if normed {
        for (i, n) in m.norms[..m.nq as usize].iter().enumerate() {
            if *n == 0 {
                return Err(Error::Inkling2NormsShape);
            }
            a.norms[i] = *n;
        }
    }
    for p in a
        .blocks
        .into_iter()
        .chain([a.partial, a.query, a.out])
        .chain(a.norms)
    {
        if p % 16 != 0 {
            return Err(Error::Inkling2NormsAlign);
        }
    }
    Ok(a)
}

fn go<D: Device>(k: &Kernels<D>, s: D::Stream, f: usize, a: Args) -> Result<(), Error> {
    let args = [Arg::Bytes(encode_args(&a))];
    D::launch(&k.fns[f], s, [a.rows as u32, 1, 1], [THREADS, 1, 1], &args).map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_device::Arg;
    use crate::hip_device::test_support::{self, Mock};

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");
    type K = Kernels<Mock>;
    const STREAM: u64 = 32;
    const EPS: f32 = 1e-6;

    fn parsed(json: &[u8]) -> config::Text {
        let mut why = config::Why::default();
        config::parse(json, &mut why).expect("fixture parses").text
    }

    fn has(why: &config::Why, part: &str) {
        assert!(
            why.text().contains(part),
            "\"{part}\" is not in \"{}\"",
            why.text()
        );
    }

    fn mocked() -> K {
        test_support::reset();
        let mut fns = [0u64; KERNEL_COUNT];
        for (i, f) in fns.iter_mut().enumerate() {
            *f = 10 + i as u64;
        }
        K { mod_: 0, fns }
    }

    fn embed_call() -> Embed {
        Embed {
            ids: 0x1000,
            table: 0x10000,
            weight: 0x20000,
            out: 0x30000,
            rows: 1,
            hidden: 2304,
            eps: EPS,
        }
    }

    const FOUR_BLOCKS: [u64; 4] = [0x10000, 0x20000, 0x30000, 0x40000];

    /// Mini's global layer's attention residual: four blocks and the bf16
    /// partial against its three queries.
    fn global_call() -> Mix<'static> {
        Mix {
            blocks: &FOUR_BLOCKS,
            partial: 0x50000,
            partial_bf16: true,
            query: 0x60000,
            norms: [0x70000, 0x71000, 0x72000],
            out: 0x80000,
            nq: 3,
            rows: 1,
            hidden: 2304,
            eps: EPS,
        }
    }

    #[test]
    fn inkling2_norms_hip_minis_config_gives_hidden_2304_rms_norm_eps_1e_6_and_residuals_of_up_to_4_blocks_and_the_partial()
     {
        // Upstream hip_norms_test.zig:70
        let text = parsed(MINI);
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Ok(Geometry {
                hidden: 2304,
                eps: EPS,
                sources: 5
            })
        );
    }

    #[test]
    fn inkling2_norms_hip_tiny_inkling2_minis_config_gives_hidden_256_rms_norm_eps_1e_6_and_residuals_of_up_to_3_blocks_and_the_partial()
     {
        // Upstream hip_norms_test.zig:77
        let text = parsed(TINY_MINI);
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Ok(Geometry {
                hidden: 256,
                eps: EPS,
                sources: 4
            })
        );
    }

    #[test]
    fn inkling2_norms_hip_the_geometry_follows_the_configs_rms_norm_eps_its_block_size_and_any_hidden_size_of_whole_256s()
     {
        // Upstream hip_norms_test.zig:84
        let base = std::str::from_utf8(TINY_MINI).unwrap();
        let json = base.replace("\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 0.25");
        let mut why = config::Why::default();
        let mut text = config::parse(json.as_bytes(), &mut why).unwrap().text;
        assert_eq!(geometry(&text, &mut why).unwrap().eps, 0.25);
        text.block = 3; // 18 layers in blocks of 3: six completed blocks
        assert_eq!(
            geometry(&text, &mut why),
            Ok(Geometry {
                hidden: 256,
                eps: 0.25,
                sources: 7
            })
        );
        text.hidden = 512;
        assert_eq!(geometry(&text, &mut why).unwrap().hidden, 512);
    }

    #[test]
    fn inkling2_norms_hip_a_hidden_size_that_is_not_a_multiple_of_256_is_refused_by_name_naming_the_field_its_value_and_the_step()
     {
        // Upstream hip_norms_test.zig:98
        let mut text = parsed(MINI);
        text.hidden = 2336;
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Err(Error::UnsupportedNormsHidden)
        );
        has(&why, "hidden_size 2336 ");
        has(&why, "not a multiple of 256");
        has(&why, "HIP-RMS-W32");
    }

    #[test]
    fn inkling2_norms_hip_a_zero_block_size_or_more_than_eight_completed_blocks_is_refused_by_name()
    {
        // Upstream hip_norms_test.zig:108
        let mut text = parsed(MINI);
        let mut why = config::Why::default();
        text.block = 0;
        assert_eq!(
            geometry(&text, &mut why),
            Err(Error::UnsupportedNormsSources)
        );
        has(&why, "block size 0");
        text.block = 2;
        assert_eq!(
            geometry(&text, &mut why),
            Err(Error::UnsupportedNormsSources)
        );
        has(&why, "12 completed blocks");
    }

    #[test]
    fn inkling2_norms_hip_hip_retrieve_w32s_scale_is_binary32_1_over_sqrt_hidden_1_over_48_for_mini_1_over_16_for_tiny_inkling2_mini()
     {
        // Upstream hip_norms_test.zig:119
        assert_eq!(query_scale(2304), (1.0f64 / 48.0) as f32);
        assert_eq!(query_scale(256), 1.0f32 / 16.0);
        assert_eq!(query_scale(512), (1.0f64 / 512f64.sqrt()) as f32);
    }

    #[test]
    fn inkling2_norms_hip_the_groups_launches_are_each_kernels_served_symbol_then_its_controls_22_in_all()
     {
        // Upstream hip_norms_test.zig:125
        assert_eq!(NAMES.len(), 22);
        assert_eq!(NAMES[0], "tf_ink2_embed");
        assert_eq!(NAMES[1], "tf_ink2_embed_ctl_serial_rho");
        assert_eq!(NAMES[4], "tf_ink2_ar");
        assert_eq!(NAMES[13], "tf_ink2_ar_ctl_eps_fixed");
        assert_eq!(NAMES[14], "tf_ink2_mix");
        assert_eq!(NAMES[20], "tf_ink2_mix_ctl_no_norm");
        assert_eq!(index(Kernel::Mix, Plant::Served), Some(14));
        assert_eq!(index(Kernel::Embed, Plant::SerialDot), None);
        assert_eq!(index(Kernel::Ar, Plant::NoNorm), None);
    }

    #[test]
    fn inkling2_norms_hip_an_embedding_launches_a_block_of_256_a_row_with_its_ids_table_weight_out_hidden_and_eps()
     {
        // Upstream hip_norms_test.zig:142
        let kern = mocked();
        embed(&kern, STREAM, embed_call()).unwrap();
        let mut big = embed_call();
        big.rows = MAX_ROWS;
        big.hidden = 256;
        big.eps = 0.25;
        embed(&kern, STREAM, big).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        assert_eq!(ls[0].grid, [1, 1, 1]);
        assert_eq!(ls[1].grid, [2048, 1, 1]);
        for l in &ls {
            assert_eq!(l.block, [THREADS, 1, 1]);
        }
        assert_eq!(
            ls[0].args,
            vec![
                Arg::Ptr(0x1000),
                Arg::Ptr(0x10000),
                Arg::Ptr(0x20000),
                Arg::Ptr(0x30000),
                Arg::I32(2304),
                Arg::F32(EPS),
            ]
        );
        assert_eq!(ls[1].args[4], Arg::I32(256));
        assert_eq!(ls[1].args[5], Arg::F32(0.25));
        assert_eq!(ls[0].function, 10);
    }

    #[test]
    fn inkling2_norms_hip_an_embedding_of_no_rows_or_past_2048_or_without_its_buffers_is_refused_by_shape_a_width_off_256_by_name()
     {
        // Upstream hip_norms_test.zig:164
        let kern = mocked();
        let mut bad = [embed_call(); 6];
        bad[0].rows = 0;
        bad[1].rows = MAX_ROWS + 1;
        bad[2].ids = 0;
        bad[3].table = 0;
        bad[4].weight = 0;
        bad[5].out = 0;
        for x in bad {
            assert_eq!(embed(&kern, STREAM, x), Err(Error::Inkling2NormsShape));
        }
        for h in [0u32, 2336, 128] {
            let mut x = embed_call();
            x.hidden = h;
            assert_eq!(embed(&kern, STREAM, x), Err(Error::UnsupportedNormsHidden));
        }
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_norms_hip_an_embeddings_ids_off_4_bytes_or_its_table_weight_or_out_off_16_are_refused_by_alignment()
     {
        // Upstream hip_norms_test.zig:184
        let kern = mocked();
        for (field, off) in [("ids", 2u64), ("table", 8), ("weight", 8), ("out", 8)] {
            let mut x = embed_call();
            match field {
                "ids" => x.ids += off,
                "table" => x.table += off,
                "weight" => x.weight += off,
                _ => x.out += off,
            }
            assert_eq!(embed(&kern, STREAM, x), Err(Error::Inkling2NormsAlign));
        }
        assert_eq!(test_support::count(), 0);
        let mut ok = embed_call();
        ok.ids += 4;
        embed(&kern, STREAM, ok).unwrap();
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_norms_hip_a_residual_launches_a_block_of_256_a_row_with_its_sources_queries_norms_eps_and_the_query_scale()
     {
        // Upstream hip_norms_test.zig:207
        let kern = mocked();
        ar(&kern, STREAM, global_call()).unwrap();
        mix(&kern, STREAM, global_call()).unwrap();
        let mut mlp = global_call();
        mlp.blocks = &FOUR_BLOCKS[0..1];
        mlp.partial_bf16 = false;
        mlp.nq = 1;
        mlp.rows = MAX_ROWS;
        mlp.hidden = 256;
        mlp.eps = 0.25;
        mix(&kern, STREAM, mlp).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 3);
        assert_eq!(ls[0].grid, [1, 1, 1]);
        assert_eq!(ls[2].grid, [2048, 1, 1]);
        for l in &ls {
            assert_eq!(l.block, [THREADS, 1, 1]);
        }
        assert_eq!(ls[0].function, 10 + 4);
        assert_eq!(ls[1].function, 10 + 14);
        let g = args_from_bytes(ls[0].args[0].bytes());
        assert_eq!(&g.blocks[..4], &FOUR_BLOCKS);
        for b in &g.blocks[4..] {
            assert_eq!(*b, 0);
        }
        assert_eq!(g.partial, 0x50000);
        assert_eq!(g.query, 0x60000);
        assert_eq!(g.norms, [0, 0, 0]);
        assert_eq!(
            args_from_bytes(ls[1].args[0].bytes()).norms,
            [0x70000, 0x71000, 0x72000]
        );
        assert_eq!(g.out, 0x80000);
        assert_eq!(
            [g.n_blocks, g.partial_bf16, g.nq, g.rows, g.hidden],
            [4, 1, 3, 1, 2304]
        );
        assert_eq!(g.eps, EPS);
        assert_eq!(g.scale, query_scale(2304));
        let m = args_from_bytes(ls[2].args[0].bytes());
        assert_eq!(
            [m.n_blocks, m.partial_bf16, m.nq, m.rows, m.hidden],
            [1, 0, 1, 2048, 256]
        );
        assert_eq!(m.eps, 0.25);
        assert_eq!(m.scale, 1.0 / 16.0);
    }

    #[test]
    fn inkling2_norms_hip_a_mix_with_query_0_norms_the_partial_alone_one_query_no_blocks_its_first_norm()
     {
        // Upstream hip_norms_test.zig:244
        let kern = mocked();
        let mut x = global_call();
        x.blocks = &[];
        x.query = 0;
        x.nq = 1;
        x.norms = [0x70000, 0, 0];
        mix(&kern, STREAM, x).unwrap();
        assert_eq!(test_support::count(), 1);
        let g = args_from_bytes(test_support::launches()[0].args[0].bytes());
        assert_eq!(g.query, 0);
        assert_eq!([g.n_blocks, g.nq, g.rows], [0, 1, 1]);
        let mut with_blocks = x;
        with_blocks.blocks = &FOUR_BLOCKS[0..1];
        assert_eq!(
            mix(&kern, STREAM, with_blocks),
            Err(Error::Inkling2NormsShape)
        );
        let mut three = x;
        three.nq = 3;
        assert_eq!(mix(&kern, STREAM, three), Err(Error::Inkling2NormsShape));
        assert_eq!(ar(&kern, STREAM, x), Err(Error::Inkling2NormsShape));
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_norms_hip_a_residual_of_more_than_8_blocks_is_refused_by_name_and_no_query_or_more_than_3_by_name()
     {
        // Upstream hip_norms_test.zig:268
        let kern = mocked();
        let nine = [0x10000u64; 9];
        let mut x = global_call();
        x.blocks = &nine;
        assert_eq!(ar(&kern, STREAM, x), Err(Error::UnsupportedNormsSources));
        assert_eq!(mix(&kern, STREAM, x), Err(Error::UnsupportedNormsSources));
        for nq in [0u32, 4] {
            let mut y = global_call();
            y.nq = nq;
            assert_eq!(ar(&kern, STREAM, y), Err(Error::UnsupportedNormsQueries));
            assert_eq!(mix(&kern, STREAM, y), Err(Error::UnsupportedNormsQueries));
        }
        assert_eq!(test_support::count(), 0);
        x.blocks = &nine[..8];
        ar(&kern, STREAM, x).unwrap();
        assert_eq!(test_support::count(), 1);
        assert_eq!(
            args_from_bytes(test_support::launches()[0].args[0].bytes()).n_blocks,
            8
        );
    }

    #[test]
    fn inkling2_norms_hip_a_residual_of_no_rows_or_past_2048_or_without_a_source_query_norm_or_out_is_refused_by_shape()
     {
        // Upstream hip_norms_test.zig:290
        let kern = mocked();
        let holed = [0x10000u64, 0, 0x30000];
        let mut bad = [global_call(); 6];
        bad[0].rows = 0;
        bad[1].rows = MAX_ROWS + 1;
        bad[2].partial = 0;
        bad[3].out = 0;
        bad[4].blocks = &holed;
        bad[5].query = 0;
        for x in bad {
            assert_eq!(ar(&kern, STREAM, x), Err(Error::Inkling2NormsShape));
            assert_eq!(mix(&kern, STREAM, x), Err(Error::Inkling2NormsShape));
        }
        let mut no_norm = global_call();
        no_norm.norms[2] = 0;
        assert_eq!(mix(&kern, STREAM, no_norm), Err(Error::Inkling2NormsShape));
        ar(&kern, STREAM, no_norm).unwrap();
        for h in [0u32, 2336] {
            let mut x = global_call();
            x.hidden = h;
            assert_eq!(ar(&kern, STREAM, x), Err(Error::UnsupportedNormsHidden));
            assert_eq!(mix(&kern, STREAM, x), Err(Error::UnsupportedNormsHidden));
        }
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_norms_hip_a_residuals_block_partial_query_norm_or_out_off_16_bytes_is_refused_by_alignment()
     {
        // Upstream hip_norms_test.zig:319
        let kern = mocked();
        let off_block = [0x10000u64, 0x20008];
        let mut x = global_call();
        x.blocks = &off_block;
        assert_eq!(ar(&kern, STREAM, x), Err(Error::Inkling2NormsAlign));
        for field in ["partial", "query", "out"] {
            let mut y = global_call();
            match field {
                "partial" => y.partial += 4,
                "query" => y.query += 4,
                _ => y.out += 4,
            }
            assert_eq!(ar(&kern, STREAM, y), Err(Error::Inkling2NormsAlign));
            assert_eq!(mix(&kern, STREAM, y), Err(Error::Inkling2NormsAlign));
        }
        let mut z = global_call();
        z.norms[1] += 8;
        assert_eq!(mix(&kern, STREAM, z), Err(Error::Inkling2NormsAlign));
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_norms_hip_each_control_launches_its_own_kernel_and_a_control_a_kernel_is_not_built_with_is_refused()
     {
        // Upstream hip_norms_test.zig:339
        let mut kern = mocked();
        for p in plants(Kernel::Embed) {
            embed_as(&kern, STREAM, *p, embed_call()).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 4);
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 10 + i as u64);
        }
        assert_eq!(
            embed_as(&kern, STREAM, Plant::FusedShares, embed_call()),
            Err(Error::Inkling2NormsControl)
        );
        kern = mocked();
        for p in plants(Kernel::Ar) {
            ar_as(&kern, STREAM, *p, global_call()).unwrap();
        }
        for p in plants(Kernel::Mix) {
            mix_as(&kern, STREAM, *p, global_call()).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 18);
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 14 + i as u64);
        }
        assert_eq!(
            ar_as(&kern, STREAM, Plant::NoNorm, global_call()),
            Err(Error::Inkling2NormsControl)
        );
        assert_eq!(
            mix_as(&kern, STREAM, Plant::Expf, global_call()),
            Err(Error::Inkling2NormsControl)
        );
        assert_eq!(test_support::count(), 18);
    }
}
