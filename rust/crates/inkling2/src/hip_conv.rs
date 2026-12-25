//! Inkling 2's short convolutions, their rewind and the router's picks on HIP
//! (`zig/kernels/hip/inkling2/conv.hip`).
//!
//! Port of `zig/src/families/inkling2/hip_conv.zig` (218 lines).
//!
//! Upstream's kernel-group ordering test (`hip.kernels.Group`) is not ported:
//! the HIP driver/kernel-group enum lives outside this crate slice.

use crate::config;
use crate::hip_device::{self, Arg, Device};

/// Most rows a conv or route call takes: the CUDA engine's 2,048-row prompt chunk.
pub const MAX_ROWS: u32 = 2048;
/// Sites a conv launch takes: a layer's k and v convs, or one attention or MLP conv.
pub const MAX_SITES: usize = 2;
/// Rows a conv block walks in order; a later block recomputes the three inputs
/// before its first row.
pub const BLOCK_ROWS: u32 = 32;
/// Threads a conv or rewind block, one channel each.
pub const THREADS: u32 = 256;
/// Most rows a rewind keeps: the engine's verify window (`loop_engine.zig`'s
/// `window_rows`).
pub const MAX_WINDOW: u32 = 16;
/// The router's most experts: 16 a lane of the one wave that takes a row.
pub const MAX_EXPERTS: u32 = 512;
/// The router's most picks a row: the most routes a token HIP3's expert
/// launches take.
pub const MAX_TOPK: u32 = 16;
/// Threads a route block: eight waves, a row each.
pub const ROUTE_THREADS: u32 = 256;
pub const ROUTE_ROWS: u32 = ROUTE_THREADS / 32;

/// The conv modules' refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedRouterExperts,
    UnsupportedRouterTopk,
    Inkling2ConvShape,
    Inkling2ConvAlign,
    BuiltWithoutKernels,
    HipFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedRouterExperts => "UnsupportedRouterExperts",
            Error::UnsupportedRouterTopk => "UnsupportedRouterTopk",
            Error::Inkling2ConvShape => "Inkling2ConvShape",
            Error::Inkling2ConvAlign => "Inkling2ConvAlign",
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

/// A checkpoint's convs and router as the launches serve them, from its text
/// config.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub hidden: u32,
    pub local_kv: u32,
    pub global_kv: u32,
    pub global_heads: u32,
    pub experts: u32,
    pub topk: u32,
    pub scale: f32,
    pub visits: u32,
}

impl Geometry {
    /// A layer's k and v convs' channels: its key heads times head_dim.
    ///
    /// Upstream: `hip_conv.zig:36  pub fn kv`.
    pub fn kv(&self, global: bool) -> u32 {
        if global {
            self.global_kv
        } else {
            self.local_kv
        }
    }
}

/// A checkpoint's conv and router geometry from its parsed text config,
/// refusing by name, `why` set, what it lacks.
///
/// Upstream: `hip_conv.zig:45  pub fn geometry`.
pub fn geometry(t: &config::Text, why: &mut config::Why) -> Result<Geometry, Error> {
    if t.experts > MAX_EXPERTS {
        why.set(format!(
            "n_routed_experts {} is past {}, the most the HIP router takes: 16 a lane of the wave that takes a row",
            t.experts, MAX_EXPERTS
        ));
        return Err(Error::UnsupportedRouterExperts);
    }
    if t.topk > MAX_TOPK {
        why.set(format!(
            "num_experts_per_tok {} is past {}, the most routes a token the HIP expert kernels take",
            t.topk, MAX_TOPK
        ));
        return Err(Error::UnsupportedRouterTopk);
    }
    Ok(Geometry {
        hidden: t.hidden,
        local_kv: t.local.kv * t.local.dim,
        global_kv: t.global.kv * t.global.dim,
        global_heads: t.global.kv,
        experts: t.experts,
        topk: t.topk,
        scale: t.route_scale,
        visits: t.visit_count(),
    })
}

/// A conv launch: HIP-CONV-S4/D4 and HIP-RESID, or a contract control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    Served,
    XFirst,
    Reversed,
    Recip,
    Unfused,
    WsumBf16,
    RawY,
    ZeroBase,
    StateLate,
}

impl Plant {
    pub const ALL: [Plant; 9] = [
        Plant::Served,
        Plant::XFirst,
        Plant::Reversed,
        Plant::Recip,
        Plant::Unfused,
        Plant::WsumBf16,
        Plant::RawY,
        Plant::ZeroBase,
        Plant::StateLate,
    ];
    pub fn index(self) -> usize {
        match self {
            Plant::Served => 0,
            Plant::XFirst => 1,
            Plant::Reversed => 2,
            Plant::Recip => 3,
            Plant::Unfused => 4,
            Plant::WsumBf16 => 5,
            Plant::RawY => 6,
            Plant::ZeroBase => 7,
            Plant::StateLate => 8,
        }
    }
}

/// A rewind launch: the kept rows' last three inputs, or the control that
/// reads one row late.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewindPlant {
    Served,
    Late,
}

impl RewindPlant {
    pub const ALL: [RewindPlant; 2] = [RewindPlant::Served, RewindPlant::Late];
    pub fn index(self) -> usize {
        match self {
            RewindPlant::Served => 0,
            RewindPlant::Late => 1,
        }
    }
}

/// A route launch: HIP-SIGMOID-Z and HIP-ROUTE-ID, or a contract control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutePlant {
    Served,
    HighId,
    NanLast,
    SelDen,
    EpsFirst,
    SelOrder,
    Expf,
}

impl RoutePlant {
    pub const ALL: [RoutePlant; 7] = [
        RoutePlant::Served,
        RoutePlant::HighId,
        RoutePlant::NanLast,
        RoutePlant::SelDen,
        RoutePlant::EpsFirst,
        RoutePlant::SelOrder,
        RoutePlant::Expf,
    ];
    pub fn index(self) -> usize {
        match self {
            RoutePlant::Served => 0,
            RoutePlant::HighId => 1,
            RoutePlant::NanLast => 2,
            RoutePlant::SelDen => 3,
            RoutePlant::EpsFirst => 4,
            RoutePlant::SelOrder => 5,
            RoutePlant::Expf => 6,
        }
    }
}

/// Upstream: `hip_conv.zig:69  const names`.
pub const NAMES: [&str; 18] = [
    "tf_ink2_conv",
    "tf_ink2_conv_ctl_x_first",
    "tf_ink2_conv_ctl_reversed",
    "tf_ink2_conv_ctl_recip",
    "tf_ink2_conv_ctl_unfused",
    "tf_ink2_conv_ctl_wsum_bf16",
    "tf_ink2_conv_ctl_raw_y",
    "tf_ink2_conv_ctl_zero_base",
    "tf_ink2_conv_ctl_state_late",
    "tf_ink2_conv_rewind",
    "tf_ink2_conv_rewind_ctl_late",
    "tf_ink2_route",
    "tf_ink2_route_ctl_high_id",
    "tf_ink2_route_ctl_nan_last",
    "tf_ink2_route_ctl_sel_den",
    "tf_ink2_route_ctl_eps_first",
    "tf_ink2_route_ctl_sel_order",
    "tf_ink2_route_ctl_expf",
];
const REWIND_FIRST: usize = Plant::ALL.len();
const ROUTE_FIRST: usize = REWIND_FIRST + RewindPlant::ALL.len();

/// The `inkling2_conv` image's launches (`hip.kernels.Group.inkling2_conv`):
/// each kernel, then its controls.
pub struct Kernels<D: Device> {
    pub mod_: D::Module,
    pub fns: [D::Function; 18],
}

impl<D: Device> Kernels<D> {
    /// Upstream: `hip_conv.zig:84  pub fn load`.
    pub fn load(ctx: &D::Context, image: &[u8]) -> Result<Kernels<D>, Error> {
        if image.is_empty() {
            return Err(Error::BuiltWithoutKernels);
        }
        let mod_ = D::load(ctx, image)?;
        let mut fns: [Option<D::Function>; 18] = [None; 18];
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

/// What a conv site writes (HIP-RESID's modes): y, out = bf16(y); t, resid =
/// p + bf16(y); p, out = bf16(t + bf16(y)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Y,
    T,
    P,
}

impl Mode {
    pub fn backing(self) -> u32 {
        match self {
            Mode::Y => 0,
            Mode::T => 1,
            Mode::P => 2,
        }
    }

    pub fn from_backing(v: u32) -> Option<Mode> {
        match v {
            0 => Some(Mode::Y),
            1 => Some(Mode::T),
            2 => Some(Mode::P),
            _ => None,
        }
    }
}

/// One conv site of a launch (`conv.hip`'s Site): x bf16 [rows][c] through its
/// taps, its state carried.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Site {
    pub x: u64,
    /// f32 [3][c], the last three inputs, oldest first: read and written in place.
    pub state: u64,
    /// Static bf16 [c][4], oldest tap first; a dynamic conv's static part,
    /// bf16 [4][c], lag 0 first.
    pub w: u64,
    /// A dynamic conv's taps, bf16 [rows][heads][4] (the dense projections'
    /// bf16 taps); 0: a static conv.
    pub dyn_: u64,
    /// Mode t: bf16 p [rows][c]; 0 at a block boundary.
    pub base: u64,
    /// f32 t [rows][c]: mode t writes it, mode p reads it.
    pub resid: u64,
    /// bf16 [rows][c]: modes y and p.
    pub out: u64,
    /// f32 [rows][c]: each row's input as the state keeps it; 0: not recorded.
    pub hist: u64,
    pub c: u32,
    pub heads: u32,
    pub mode: u32,
    pub pad: u32,
}

const SITE_BYTES: usize = 80;

fn put_site(out: &mut Vec<u8>, x: &Site) {
    hip_device::put_u64(out, x.x);
    hip_device::put_u64(out, x.state);
    hip_device::put_u64(out, x.w);
    hip_device::put_u64(out, x.dyn_);
    hip_device::put_u64(out, x.base);
    hip_device::put_u64(out, x.resid);
    hip_device::put_u64(out, x.out);
    hip_device::put_u64(out, x.hist);
    hip_device::put_u32(out, x.c);
    hip_device::put_u32(out, x.heads);
    hip_device::put_u32(out, x.mode);
    hip_device::put_u32(out, x.pad);
}

/// Decodes one `Site` from its 80 little-endian field bytes.
pub fn site_from_bytes(b: &[u8]) -> Site {
    Site {
        x: hip_device::get_u64(b, 0),
        state: hip_device::get_u64(b, 8),
        w: hip_device::get_u64(b, 16),
        dyn_: hip_device::get_u64(b, 24),
        base: hip_device::get_u64(b, 32),
        resid: hip_device::get_u64(b, 40),
        out: hip_device::get_u64(b, 48),
        hist: hip_device::get_u64(b, 56),
        c: hip_device::get_u32(b, 64),
        heads: hip_device::get_u32(b, 68),
        mode: hip_device::get_u32(b, 72),
        pad: hip_device::get_u32(b, 76),
    }
}

/// Decodes the recorded two-site array argument.
pub fn sites_from_bytes(b: &[u8]) -> [Site; 2] {
    [
        site_from_bytes(&b[..SITE_BYTES]),
        site_from_bytes(&b[SITE_BYTES..2 * SITE_BYTES]),
    ]
}

fn encode_sites(all: &[Site; 2]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 * SITE_BYTES);
    for s in all {
        put_site(&mut out, s);
    }
    out
}

/// Each site's rows through HIP-CONV-S4 or HIP-CONV-D4 and HIP-RESID's mode,
/// its state left at its last three inputs.
///
/// Upstream: `hip_conv.zig:126  pub fn conv`.
pub fn conv<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    sites: &[Site],
    rows: u32,
) -> Result<(), Error> {
    conv_as(k, s, Plant::Served, sites, rows)
}

/// `conv` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_conv.zig:131  pub fn convAs`.
pub fn conv_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: Plant,
    sites: &[Site],
    rows: u32,
) -> Result<(), Error> {
    if sites.is_empty() || sites.len() > MAX_SITES || rows == 0 || rows > MAX_ROWS {
        return Err(Error::Inkling2ConvShape);
    }
    let mut all = [Site::default(); MAX_SITES];
    let mut widest: u32 = 0;
    for (i, x) in sites.iter().enumerate() {
        check_site(*x, rows)?;
        widest = widest.max(x.c);
        all[i] = *x;
    }
    let args = [
        Arg::Bytes(encode_sites(&all)),
        Arg::I32(sites.len() as i32),
        Arg::I32(rows as i32),
    ];
    let grid = [
        widest.div_ceil(THREADS),
        sites.len() as u32,
        rows.div_ceil(BLOCK_ROWS),
    ];
    D::launch(&k.fns[which.index()], s, grid, [THREADS, 1, 1], &args).map_err(Error::from)
}

/// Site checks: channels, required buffers, mode outputs, disjoint x/out past
/// 32 rows, whole heads and alignment.
///
/// Upstream: `hip_conv.zig:149  fn checkSite`.
fn check_site(x: Site, rows: u32) -> Result<(), Error> {
    if x.c == 0 || x.c > i32::MAX as u32 || x.x == 0 || x.state == 0 || x.w == 0 {
        return Err(Error::Inkling2ConvShape);
    }
    let row_bytes = u64::from(rows) * u64::from(x.c) * 2;
    // blocks read prior x rows
    if rows > BLOCK_ROWS && x.out != 0 && overlaps(x.x, x.out, row_bytes) {
        return Err(Error::Inkling2ConvShape);
    }
    let mode = Mode::from_backing(x.mode).ok_or(Error::Inkling2ConvShape)?;
    let writes = match mode {
        Mode::Y => x.out != 0,
        Mode::T => x.resid != 0,
        Mode::P => x.resid != 0 && x.out != 0,
    };
    if !writes {
        return Err(Error::Inkling2ConvShape);
    }
    // each head's channels share its taps
    if x.dyn_ != 0 && (x.heads == 0 || x.c % x.heads != 0) {
        return Err(Error::Inkling2ConvShape);
    }
    for p in [x.x, x.w, x.dyn_, x.base, x.out] {
        if p % 2 != 0 {
            return Err(Error::Inkling2ConvAlign);
        }
    }
    for p in [x.state, x.resid, x.hist] {
        if p % 4 != 0 {
            return Err(Error::Inkling2ConvAlign);
        }
    }
    Ok(())
}

fn overlaps(a: u64, b: u64, bytes: u64) -> bool {
    a < b.saturating_add(bytes) && b < a.saturating_add(bytes)
}

/// A conv site's rewind entry (`conv.hip`'s RewindSite): its state, byte
/// offsets of its rows in a hist and in a backup.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewindSite {
    pub state: u64,
    pub hist: i64,
    pub backup: i64,
    pub c: i32,
    pub pad: i32,
}

/// A window keeps `kept` rows: every site's state becomes the last three of
/// (its backup's three, its kept hist rows).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rewind {
    pub sites: u64,
    pub n_sites: u32,
    pub widest: u32,
    pub backup: u64,
    pub hist: u64,
    pub kept: u32,
}

/// Upstream: `hip_conv.zig:179  pub fn rewind`.
pub fn rewind<D: Device>(k: &Kernels<D>, s: D::Stream, r: Rewind) -> Result<(), Error> {
    rewind_as(k, s, RewindPlant::Served, r)
}

/// `rewind` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_conv.zig:184  pub fn rewindAs`.
pub fn rewind_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: RewindPlant,
    r: Rewind,
) -> Result<(), Error> {
    if r.n_sites == 0 || r.widest == 0 || r.widest > i32::MAX as u32 || r.kept > MAX_WINDOW {
        return Err(Error::Inkling2ConvShape);
    }
    if r.sites % 8 != 0 || r.backup % 4 != 0 || r.hist % 4 != 0 {
        return Err(Error::Inkling2ConvAlign);
    }
    let args = [
        Arg::Ptr(r.sites),
        Arg::Ptr(r.backup),
        Arg::Ptr(r.hist),
        Arg::I32(r.kept as i32),
    ];
    let grid = [r.widest.div_ceil(THREADS), r.n_sites, 1];
    D::launch(
        &k.fns[REWIND_FIRST + which.index()],
        s,
        grid,
        [THREADS, 1, 1],
        &args,
    )
    .map_err(Error::from)
}

/// The router over the dense projections' f32 dots [rows][experts]: ids i32 and
/// weights f32 [rows][topk].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub scores: u64,
    pub bias: u64,
    pub ids: u64,
    pub weights: u64,
    pub rows: u32,
    pub experts: u32,
    pub topk: u32,
    pub scale: f32,
}

/// Each row's picks under HIP-SIGMOID-Z and HIP-ROUTE-ID, in ascending id, with
/// their weights.
///
/// Upstream: `hip_conv.zig:198  pub fn route`.
pub fn route<D: Device>(k: &Kernels<D>, s: D::Stream, r: Route) -> Result<(), Error> {
    route_as(k, s, RoutePlant::Served, r)
}

/// `route` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_conv.zig:203  pub fn routeAs`.
pub fn route_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: RoutePlant,
    r: Route,
) -> Result<(), Error> {
    if r.experts == 0 || r.experts > MAX_EXPERTS {
        return Err(Error::UnsupportedRouterExperts);
    }
    if r.topk == 0 || r.topk > MAX_TOPK || r.topk > r.experts {
        return Err(Error::UnsupportedRouterTopk);
    }
    if r.rows == 0 || r.rows > MAX_ROWS {
        return Err(Error::Inkling2ConvShape);
    }
    for p in [r.scores, r.bias, r.ids, r.weights] {
        if p % 4 != 0 {
            return Err(Error::Inkling2ConvAlign);
        }
    }
    let args = [
        Arg::Ptr(r.scores),
        Arg::Ptr(r.bias),
        Arg::Ptr(r.ids),
        Arg::Ptr(r.weights),
        Arg::I32(r.rows as i32),
        Arg::I32(r.experts as i32),
        Arg::I32(r.topk as i32),
        Arg::F32(r.scale),
    ];
    let grid = [r.rows.div_ceil(ROUTE_ROWS), 1, 1];
    D::launch(
        &k.fns[ROUTE_FIRST + which.index()],
        s,
        grid,
        [ROUTE_THREADS, 1, 1],
        &args,
    )
    .map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_device::test_support::{self, Mock};

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");
    type K = Kernels<Mock>;
    const STREAM: u64 = 32;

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

    fn mocked(sizes_unused: usize) -> K {
        let _ = sizes_unused;
        test_support::reset();
        let mut fns = [0u64; 18];
        for (i, f) in fns.iter_mut().enumerate() {
            *f = 10 + i as u64;
        }
        K { mod_: 0, fns }
    }

    fn kv_sites() -> [Site; 2] {
        [
            Site {
                x: 0x1000000,
                state: 0x2000000,
                w: 0x3000000,
                out: 0x4000000,
                c: 1024,
                mode: Mode::Y.backing(),
                ..Site::default()
            },
            Site {
                x: 0x5000000,
                state: 0x6000000,
                w: 0x7000000,
                out: 0x8000000,
                c: 1024,
                mode: Mode::Y.backing(),
                ..Site::default()
            },
        ]
    }

    #[test]
    fn inkling2_conv_hip_minis_config_gives_k_and_v_convs_of_1024_channels_8_key_heads_hidden_2304_and_128_experts_top_8()
     {
        // Upstream hip_conv_test.zig:69
        let text = parsed(MINI);
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Ok(Geometry {
                hidden: 2304,
                local_kv: 1024,
                global_kv: 1024,
                global_heads: 8,
                experts: 128,
                topk: 8,
                scale: 8.0,
                visits: 48
            })
        );
    }

    #[test]
    fn inkling2_conv_hip_tiny_inkling2_minis_config_gives_k_and_v_convs_of_256_channels_2_key_heads_hidden_256_and_16_experts_top_4()
     {
        // Upstream hip_conv_test.zig:76
        let text = parsed(TINY_MINI);
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Ok(Geometry {
                hidden: 256,
                local_kv: 256,
                global_kv: 256,
                global_heads: 2,
                experts: 16,
                topk: 4,
                scale: 8.0,
                visits: 30
            })
        );
    }

    #[test]
    fn inkling2_conv_hip_the_convs_follow_the_sliding_and_the_global_layers_own_key_heads() {
        // Upstream hip_conv_test.zig:83
        let mut text = parsed(TINY_MINI);
        text.local = config::Heads {
            q: 4,
            kv: 1,
            dim: 128,
        };
        text.global = config::Heads {
            q: 4,
            kv: 4,
            dim: 128,
        };
        let mut why = config::Why::default();
        let g = geometry(&text, &mut why).unwrap();
        assert_eq!(g.kv(false), 128);
        assert_eq!(g.kv(true), 512);
        assert_eq!(g.global_heads, 4);
    }

    #[test]
    fn inkling2_conv_hip_more_than_512_experts_are_refused_by_name_naming_the_field_its_value_and_the_bound()
     {
        // Upstream hip_conv_test.zig:94
        let mut text = parsed(MINI);
        text.experts = 513;
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Err(Error::UnsupportedRouterExperts)
        );
        has(&why, "n_routed_experts 513 ");
        has(&why, "past 512");
        text.experts = 512;
        let mut why = config::Why::default();
        assert_eq!(geometry(&text, &mut why).unwrap().experts, 512);
    }

    #[test]
    fn inkling2_conv_hip_more_than_16_picks_a_token_are_refused_by_name_naming_the_field_its_value_and_the_bound()
     {
        // Upstream hip_conv_test.zig:106
        let mut text = parsed(MINI);
        text.topk = 17;
        let mut why = config::Why::default();
        assert_eq!(geometry(&text, &mut why), Err(Error::UnsupportedRouterTopk));
        has(&why, "num_experts_per_tok 17 ");
        has(&why, "past 16");
        text.topk = 16;
        let mut why = config::Why::default();
        assert_eq!(geometry(&text, &mut why).unwrap().topk, 16);
    }

    #[test]
    fn inkling2_conv_hip_config_zig_already_refuses_a_conv_of_other_than_4_taps_and_more_picks_than_experts_by_name()
     {
        // Upstream hip_conv_test.zig:118
        let base = std::str::from_utf8(TINY_MINI).unwrap();
        let cases = [
            (
                "\"sconv_kernel_size\": 4",
                "\"sconv_kernel_size\": 3",
                "sconv_kernel_size must be 4: the checkpoint's published short convolutions",
            ),
            (
                "\"num_experts_per_tok\": 4",
                "\"num_experts_per_tok\": 17",
                "num_experts_per_tok 17 is past n_routed_experts 16",
            ),
        ];
        for (from, to, says) in cases {
            assert_eq!(base.matches(from).count(), 1);
            let json = base.replace(from, to);
            let mut why = config::Why::default();
            assert!(config::parse(json.as_bytes(), &mut why).is_err());
            assert_eq!(why.text(), says);
        }
    }

    #[test]
    fn inkling2_conv_hip_a_conv_launches_a_channel_a_thread_a_site_a_grid_line_and_32_rows_a_block_its_sites_passed_whole()
     {
        // Upstream hip_conv_test.zig:142
        let kern = mocked(0);
        let kv = kv_sites();
        conv(&kern, STREAM, &kv, 1).unwrap();
        conv(&kern, STREAM, &kv, MAX_ROWS).unwrap();
        let attn = [Site {
            x: 0x10000,
            state: 0x20000,
            w: 0x30000,
            base: 0x40000,
            resid: 0x90000,
            c: 2304,
            mode: Mode::T.backing(),
            ..Site::default()
        }];
        conv(&kern, STREAM, &attn, 33).unwrap();
        let mlp = [Site {
            x: 0x10000,
            state: 0x20000,
            w: 0x30000,
            resid: 0x90000,
            out: 0x40000,
            hist: 0xa0000,
            c: 257,
            mode: Mode::P.backing(),
            ..Site::default()
        }];
        conv(&kern, STREAM, &mlp, 16).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 4);
        assert_eq!(ls[0].grid, [4, 2, 1]);
        assert_eq!(ls[1].grid, [4, 2, 64]);
        assert_eq!(ls[2].grid, [9, 1, 2]);
        assert_eq!(ls[3].grid, [2, 1, 1]);
        for l in &ls {
            assert_eq!(l.block, [THREADS, 1, 1]);
        }
        assert_eq!(sites_from_bytes(ls[0].args[0].bytes()), kv);
        assert_eq!(ls[0].args[1].i32(), 2);
        assert_eq!(ls[0].args[2].i32(), 1);
        assert_eq!(ls[1].args[2].i32(), 2048);
        let one = sites_from_bytes(ls[2].args[0].bytes());
        assert_eq!(one[0], attn[0]);
        assert_eq!(one[1], Site::default());
        assert_eq!(ls[2].args[1].i32(), 1);
        assert_eq!(ls[2].args[2].i32(), 33);
        assert_eq!(sites_from_bytes(ls[3].args[0].bytes())[0], mlp[0]);
    }

    #[test]
    fn inkling2_conv_hip_a_global_layers_k_and_v_convs_take_their_taps_heads_a_whole_number_of_channels_each()
     {
        // Upstream hip_conv_test.zig:171
        let kern = mocked(0);
        let mut kv = kv_sites();
        for (i, d) in [0xb0000u64, 0xc0000].into_iter().enumerate() {
            kv[i].dyn_ = d;
            kv[i].heads = 8;
        }
        conv(&kern, STREAM, &kv, 16).unwrap();
        kv[0].heads = 7;
        assert_eq!(conv(&kern, STREAM, &kv, 16), Err(Error::Inkling2ConvShape));
        kv[0].heads = 0;
        assert_eq!(conv(&kern, STREAM, &kv, 16), Err(Error::Inkling2ConvShape));
        let ls = test_support::launches();
        assert_eq!(ls.len(), 1);
        assert_eq!(sites_from_bytes(ls[0].args[0].bytes())[1].heads, 8);
    }

    #[test]
    fn inkling2_conv_hip_each_control_launches_its_own_kernel_the_convs_0_to_8_the_rewinds_9_and_10_the_routers_11_to_17()
     {
        // Upstream hip_conv_test.zig:189
        let kern = mocked(0);
        let kv = kv_sites();
        for p in Plant::ALL {
            conv_as(&kern, STREAM, p, &kv, 3).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 9);
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 10 + i as u64);
        }
        let kern = mocked(0);
        let rw = Rewind {
            sites: 0x10000,
            n_sites: 192,
            widest: 2304,
            backup: 0x20000,
            hist: 0x30000,
            kept: 3,
        };
        for p in RewindPlant::ALL {
            rewind_as(&kern, STREAM, p, rw).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 19 + i as u64);
        }
        let kern = mocked(0);
        let ro = Route {
            scores: 0x10000,
            bias: 0x20000,
            ids: 0x30000,
            weights: 0x40000,
            rows: 1,
            experts: 128,
            topk: 8,
            scale: 8.0,
        };
        for p in RoutePlant::ALL {
            route_as(&kern, STREAM, p, ro).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 7);
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 21 + i as u64);
        }
    }

    #[test]
    fn inkling2_conv_hip_a_conv_with_no_sites_or_more_than_two_no_rows_or_more_than_2048_or_a_site_of_no_channels_is_refused_by_shape()
     {
        // Upstream hip_conv_test.zig:209
        let kern = mocked(0);
        let kv = kv_sites();
        let three = [kv[0], kv[1], kv[0]];
        assert_eq!(
            conv(&kern, STREAM, &kv[..0], 1),
            Err(Error::Inkling2ConvShape)
        );
        assert_eq!(
            conv(&kern, STREAM, &three, 1),
            Err(Error::Inkling2ConvShape)
        );
        assert_eq!(conv(&kern, STREAM, &kv, 0), Err(Error::Inkling2ConvShape));
        assert_eq!(
            conv(&kern, STREAM, &kv, MAX_ROWS + 1),
            Err(Error::Inkling2ConvShape)
        );
        let mut bad = kv;
        bad[1].c = 0;
        assert_eq!(conv(&kern, STREAM, &bad, 1), Err(Error::Inkling2ConvShape));
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_conv_hip_a_site_without_x_state_weights_or_what_its_mode_writes_or_of_a_mode_past_p_is_refused_by_shape()
     {
        // Upstream hip_conv_test.zig:225
        let kern = mocked(0);
        let y = Site {
            x: 0x10000,
            state: 0x20000,
            w: 0x30000,
            out: 0x40000,
            c: 256,
            mode: Mode::Y.backing(),
            ..Site::default()
        };
        let tt = Site {
            x: 0x10000,
            state: 0x20000,
            w: 0x30000,
            resid: 0x50000,
            c: 256,
            mode: Mode::T.backing(),
            ..Site::default()
        };
        let p = Site {
            x: 0x10000,
            state: 0x20000,
            w: 0x30000,
            resid: 0x50000,
            out: 0x40000,
            c: 256,
            mode: Mode::P.backing(),
            ..Site::default()
        };
        let mut bad = [y, y, y, y, tt, p, p, y, y];
        bad[0].x = 0;
        bad[1].state = 0;
        bad[2].w = 0;
        bad[3].out = 0;
        bad[4].resid = 0;
        bad[5].resid = 0;
        bad[6].out = 0;
        bad[7].mode = 3;
        bad[8].c = u32::MAX;
        for x in bad {
            assert_eq!(conv(&kern, STREAM, &[x], 1), Err(Error::Inkling2ConvShape));
        }
        assert_eq!(test_support::count(), 0);
        for x in [y, tt, p] {
            conv(&kern, STREAM, &[x], 1).unwrap();
        }
        assert_eq!(test_support::count(), 3);
        let mut aliased = y;
        aliased.out = aliased.x;
        assert_eq!(
            conv(&kern, STREAM, &[aliased], BLOCK_ROWS + 1),
            Err(Error::Inkling2ConvShape)
        );
        let mut partial = y;
        partial.out = partial.x + 2 * u64::from(y.c);
        assert_eq!(
            conv(&kern, STREAM, &[partial], BLOCK_ROWS + 1),
            Err(Error::Inkling2ConvShape)
        );
        conv(&kern, STREAM, &[aliased], BLOCK_ROWS).unwrap();
        assert_eq!(test_support::count(), 4);
    }

    #[test]
    fn inkling2_conv_hip_a_sites_bf16_base_off_2_bytes_or_an_f32_base_off_4_is_refused() {
        // Upstream hip_conv_test.zig:256
        let kern = mocked(0);
        let all = Site {
            x: 0x10000,
            state: 0x20000,
            w: 0x30000,
            dyn_: 0x60000,
            base: 0x70000,
            resid: 0x50000,
            out: 0x40000,
            hist: 0x80000,
            c: 256,
            heads: 2,
            mode: Mode::P.backing(),
            ..Site::default()
        };
        let fields = ["x", "w", "dyn_", "base", "out", "state", "resid", "hist"];
        let offs = [1u64, 1, 1, 1, 1, 2, 2, 2];
        for (name, off) in fields.into_iter().zip(offs) {
            let mut x = all;
            match name {
                "x" => x.x += off,
                "w" => x.w += off,
                "dyn_" => x.dyn_ += off,
                "base" => x.base += off,
                "out" => x.out += off,
                "state" => x.state += off,
                "resid" => x.resid += off,
                _ => x.hist += off,
            }
            assert_eq!(conv(&kern, STREAM, &[x], 1), Err(Error::Inkling2ConvAlign));
        }
        assert_eq!(test_support::count(), 0);
        let mut ok = all;
        ok.x += 2;
        ok.state += 4;
        conv(&kern, STREAM, &[ok], 1).unwrap();
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_conv_hip_a_rewind_launches_a_channel_a_thread_and_a_site_a_grid_line_over_the_widest_site()
     {
        // Upstream hip_conv_test.zig:276
        let kern = mocked(0);
        rewind(
            &kern,
            STREAM,
            Rewind {
                sites: 0x10000,
                n_sites: 192,
                widest: 2304,
                backup: 0x20000,
                hist: 0x30000,
                kept: 0,
            },
        )
        .unwrap();
        rewind(
            &kern,
            STREAM,
            Rewind {
                sites: 0x10000,
                n_sites: 120,
                widest: 256,
                backup: 0x20000,
                hist: 0x30000,
                kept: MAX_WINDOW,
            },
        )
        .unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        assert_eq!(ls[0].grid, [9, 192, 1]);
        assert_eq!(ls[1].grid, [1, 120, 1]);
        for l in &ls {
            assert_eq!(l.block, [THREADS, 1, 1]);
        }
        for (i, v) in [0x10000u64, 0x20000, 0x30000, 0].into_iter().enumerate() {
            assert_eq!(ls[0].args[i].word(), v);
        }
        assert_eq!(ls[1].args[3].word(), 16);
    }

    #[test]
    fn inkling2_conv_hip_a_rewind_of_no_sites_no_channels_or_past_the_16_row_window_is_refused_by_shape_and_off_its_bases_by_alignment()
     {
        // Upstream hip_conv_test.zig:290
        let kern = mocked(0);
        let rw = Rewind {
            sites: 0x10000,
            n_sites: 192,
            widest: 2304,
            backup: 0x20000,
            hist: 0x30000,
            kept: 3,
        };
        let mut bad = [rw; 3];
        bad[0].n_sites = 0;
        bad[1].widest = 0;
        bad[2].kept = MAX_WINDOW + 1;
        for x in bad {
            assert_eq!(rewind(&kern, STREAM, x), Err(Error::Inkling2ConvShape));
        }
        let mut off = [rw; 3];
        off[0].sites += 4;
        off[1].backup += 2;
        off[2].hist += 2;
        for x in off {
            assert_eq!(rewind(&kern, STREAM, x), Err(Error::Inkling2ConvAlign));
        }
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_conv_hip_a_route_launches_eight_rows_a_block_of_256_a_wave_a_row_with_its_experts_picks_and_scale()
     {
        // Upstream hip_conv_test.zig:308
        let kern = mocked(0);
        let ro = Route {
            scores: 0x10000,
            bias: 0x20000,
            ids: 0x30000,
            weights: 0x40000,
            rows: 1,
            experts: 128,
            topk: 8,
            scale: 8.0,
        };
        route(&kern, STREAM, ro).unwrap();
        let mut big = ro;
        big.rows = MAX_ROWS;
        big.experts = 16;
        big.topk = 4;
        route(&kern, STREAM, big).unwrap();
        big.rows = 9;
        route(&kern, STREAM, big).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 3);
        assert_eq!(ls[0].grid, [1, 1, 1]);
        assert_eq!(ls[1].grid, [256, 1, 1]);
        assert_eq!(ls[2].grid, [2, 1, 1]);
        for l in &ls {
            assert_eq!(l.block, [ROUTE_THREADS, 1, 1]);
        }
        let want = [
            0x10000u64,
            0x20000,
            0x30000,
            0x40000,
            1,
            128,
            8,
            8.0f32.to_bits() as u64,
        ];
        for (i, v) in want.into_iter().enumerate() {
            assert_eq!(ls[0].args[i].word(), v);
        }
        assert_eq!(ls[1].args[4].word(), 2048);
        assert_eq!(ls[1].args[6].word(), 4);
    }

    #[test]
    fn inkling2_conv_hip_a_route_of_no_experts_or_past_512_is_refused_by_name_at_launch() {
        // Upstream hip_conv_test.zig:331
        let kern = mocked(0);
        let ro = Route {
            scores: 0x10000,
            bias: 0x20000,
            ids: 0x30000,
            weights: 0x40000,
            rows: 1,
            experts: 128,
            topk: 8,
            scale: 8.0,
        };
        for e in [0u32, MAX_EXPERTS + 1] {
            let mut x = ro;
            x.experts = e;
            assert_eq!(
                route(&kern, STREAM, x),
                Err(Error::UnsupportedRouterExperts)
            );
        }
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_conv_hip_a_route_of_no_picks_past_16_or_past_its_experts_is_refused_by_name_at_launch()
     {
        // Upstream hip_conv_test.zig:344
        let kern = mocked(0);
        let ro = Route {
            scores: 0x10000,
            bias: 0x20000,
            ids: 0x30000,
            weights: 0x40000,
            rows: 1,
            experts: 16,
            topk: 4,
            scale: 8.0,
        };
        for top in [0u32, 17] {
            let mut x = ro;
            x.topk = top;
            x.experts = 128;
            assert_eq!(route(&kern, STREAM, x), Err(Error::UnsupportedRouterTopk));
        }
        let mut x = ro;
        x.experts = 3;
        assert_eq!(route(&kern, STREAM, x), Err(Error::UnsupportedRouterTopk));
        assert_eq!(test_support::count(), 0);
        x.experts = 4;
        route(&kern, STREAM, x).unwrap();
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_conv_hip_a_route_of_no_rows_or_more_than_2048_is_refused_by_shape_and_a_base_off_4_bytes_by_alignment()
     {
        // Upstream hip_conv_test.zig:364
        let kern = mocked(0);
        let ro = Route {
            scores: 0x10000,
            bias: 0x20000,
            ids: 0x30000,
            weights: 0x40000,
            rows: 1,
            experts: 128,
            topk: 8,
            scale: 8.0,
        };
        for rows in [0u32, MAX_ROWS + 1] {
            let mut x = ro;
            x.rows = rows;
            assert_eq!(route(&kern, STREAM, x), Err(Error::Inkling2ConvShape));
        }
        for name in ["scores", "bias", "ids", "weights"] {
            let mut x = ro;
            match name {
                "scores" => x.scores += 2,
                "bias" => x.bias += 2,
                "ids" => x.ids += 2,
                _ => x.weights += 2,
            }
            assert_eq!(route(&kern, STREAM, x), Err(Error::Inkling2ConvAlign));
        }
        assert_eq!(test_support::count(), 0);
    }
}
