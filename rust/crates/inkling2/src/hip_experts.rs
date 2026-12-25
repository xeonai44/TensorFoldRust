//! Inkling 2's routed experts on HIP (`zig/kernels/hip/inkling2/experts.hip`)
//! under HIP-DOT-Q4: geometry and launches.
//!
//! Port of `zig/src/families/inkling2/hip_experts.zig` (247 lines).

use crate::config;
use crate::hip_device::{self, Arg, Device};
use crate::plan;

/// Outputs a block (`experts.hpp` kThreads), and the combine's threads.
pub const BLOCK_OUTPUTS: u32 = 64;
/// Threads a gate/up or down block (`experts.hip` kWide): a quad of lanes an
/// output, lane j running HIP-DOT-Q4's chain j.
pub const BLOCK_THREADS: u32 = 256;
/// The longest reduction and output width a launch takes: the widest the
/// kernel contract proves, Mini's hidden.
pub const MAX_K: u32 = 2304;
/// The most routes a token a launch takes.
pub const MAX_TOPK: u32 = 16;
/// The most experts a launch takes: the kernels' expert ids and count are
/// 32-bit signed.
pub const MAX_EXPERTS: u32 = i32::MAX as u32;
/// Most routes (or tokens) a launch's second grid dimension holds.
pub const MAX_ROWS: u32 = 65535;
/// The softcaps the activation is built with (`experts.hpp` gateFactor and
/// upFactor).
pub const GATE_CAP: f32 = 4.0;
pub const UP_CAP: f32 = 25.0;
/// Every bf16 bit pattern: the inputs the activation factors' proof covers.
pub const FACTOR_INPUTS: u32 = 65536;
/// Threads a factor block (`tf_ink2_act_factors`).
pub const FACTOR_THREADS: u64 = 256;

/// The expert module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedExpertWidth,
    UnsupportedExpertTopk,
    UnsupportedExpertCount,
    UnsupportedExpertSoftcap,
    UnsupportedExpertFormat,
    Inkling2ExpertsShape,
    Inkling2ExpertsAlign,
    BuiltWithoutKernels,
    HipFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedExpertWidth => "UnsupportedExpertWidth",
            Error::UnsupportedExpertTopk => "UnsupportedExpertTopk",
            Error::UnsupportedExpertCount => "UnsupportedExpertCount",
            Error::UnsupportedExpertSoftcap => "UnsupportedExpertSoftcap",
            Error::UnsupportedExpertFormat => "UnsupportedExpertFormat",
            Error::Inkling2ExpertsShape => "Inkling2ExpertsShape",
            Error::Inkling2ExpertsAlign => "Inkling2ExpertsAlign",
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

/// The checkpoint's stored formats: NVFP4 (E2M1 codes, an E4M3 scale per 16,
/// amax and a denominator) or MXFP8.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    #[default]
    Nvfp4,
    Mxfp8,
}

/// One projection's experts on the device, [experts][rows][k] codes and their
/// scales; amax and den are NVFP4's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weights {
    pub format: Format,
    pub codes: u64,
    pub scales: u64,
    pub amax: u64,
    pub den: u64,
}

/// A call: `rows` tokens (topk routes each), `n` outputs a route, reductions
/// of `k`; ids past `experts` give NaN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub topk: u32,
    pub experts: u32,
}

/// A checkpoint's routed experts as the launches serve them: its hidden and
/// expert widths, experts and routes a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub hidden: u32,
    pub width: u32,
    pub experts: u32,
    pub topk: u32,
}

impl Geometry {
    /// Gate/up for `rows` tokens: w13's interleaved gate and up rows, 2 x
    /// width, against hidden inputs.
    ///
    /// Upstream: `hip_experts.zig:45  pub fn gateUp`.
    pub fn gate_up(&self, rows: u32) -> Call {
        Call {
            rows,
            n: self.width,
            k: self.hidden,
            topk: self.topk,
            experts: self.experts,
        }
    }

    /// Down for `rows` tokens' routes: w2's hidden rows against each route's
    /// width activations.
    ///
    /// Upstream: `hip_experts.zig:50  pub fn down`.
    pub fn down(&self, rows: u32) -> Call {
        Call {
            rows,
            n: self.hidden,
            k: self.width,
            topk: self.topk,
            experts: self.experts,
        }
    }

    /// The combine of `rows` tokens' routes into hidden outputs.
    ///
    /// Upstream: `hip_experts.zig:55  pub fn combine`.
    pub fn combine(&self, rows: u32) -> Call {
        Call {
            rows,
            n: self.hidden,
            k: 0,
            topk: self.topk,
            experts: self.experts,
        }
    }
}

/// The geometries the kernel contract covers: Inkling 2 Mini's and
/// tiny-inkling2-mini's.
pub const MINI: Geometry = Geometry {
    hidden: 2304,
    width: 1152,
    experts: 128,
    topk: 8,
};
pub const TINY_MINI: Geometry = Geometry {
    hidden: 256,
    width: 256,
    experts: 16,
    topk: 4,
};

/// A checkpoint's expert geometry from its parsed text config, refusing by
/// name, with `why` set, what the kernels lack.
///
/// Upstream: `hip_experts.zig:68  pub fn geometry`.
pub fn geometry(t: &config::Text, why: &mut config::Why) -> Result<Geometry, Error> {
    for (field, value) in [
        ("hidden_size", t.hidden),
        ("intermediate_size", t.expert_inter),
    ] {
        if value > MAX_K {
            why.set(format!(
                "{field} {value} is past {MAX_K}, the widest reduction and output the HIP expert kernels take"
            ));
            return Err(Error::UnsupportedExpertWidth);
        }
    }
    if t.topk > MAX_TOPK {
        why.set(format!(
            "num_experts_per_tok {} is past {MAX_TOPK}, the most routes a token the HIP expert kernels take",
            t.topk
        ));
        return Err(Error::UnsupportedExpertTopk);
    }
    if t.experts > MAX_EXPERTS {
        why.set(format!(
            "n_routed_experts {} is past {MAX_EXPERTS}, the HIP expert kernels' 32-bit signed expert ids",
            t.experts
        ));
        return Err(Error::UnsupportedExpertCount);
    }
    for (field, value, want) in [
        ("mlp_gate_softcap", t.gate_cap, GATE_CAP),
        ("mlp_up_softcap", t.up_cap, UP_CAP),
    ] {
        if value != want {
            why.set(format!(
                "{field} {value} is not {want}, the softcap the HIP experts' activation is built with"
            ));
            return Err(Error::UnsupportedExpertSoftcap);
        }
    }
    Ok(Geometry {
        hidden: t.hidden,
        width: t.expert_inter,
        experts: t.experts,
        topk: t.topk,
    })
}

fn precision_name(p: plan::Precision) -> &'static str {
    match p {
        plan::Precision::Nvfp4 => "nvfp4",
        plan::Precision::Mxfp8 => "mxfp8",
        plan::Precision::Exl3 => "exl3",
        plan::Precision::Tfq3 => "tfq3",
        plan::Precision::Tfq5 => "tfq5",
    }
}

/// Layer `i`'s expert format from its tensors' precision, refused by name, with
/// `why` set, unless NVFP4 or MXFP8.
///
/// Upstream: `hip_experts.zig:89  pub fn layerFormat`.
pub fn layer_format(p: plan::Precision, i: u32, why: &mut config::Why) -> Result<Format, Error> {
    match p {
        plan::Precision::Nvfp4 => Ok(Format::Nvfp4),
        plan::Precision::Mxfp8 => Ok(Format::Mxfp8),
        plan::Precision::Exl3 | plan::Precision::Tfq3 | plan::Precision::Tfq5 => {
            why.set(format!(
                "layer {i}'s experts are {}: the HIP expert kernels read NVFP4 and MXFP8 only",
                precision_name(p)
            ));
            Err(Error::UnsupportedExpertFormat)
        }
    }
}

/// A dot order the image holds: HIP-DOT-Q4 (served) or a contract control's
/// planted order (`experts.hip` Plant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Served,
    Serial,
    W32,
    Quarters,
    SeqJoin,
    RightJoin,
    Unfused,
}

impl Order {
    pub const PLANTED: [Order; 6] = [
        Order::Serial,
        Order::W32,
        Order::Quarters,
        Order::SeqJoin,
        Order::RightJoin,
        Order::Unfused,
    ];

    pub fn index(self) -> usize {
        match self {
            Order::Served => 0,
            Order::Serial => 1,
            Order::W32 => 2,
            Order::Quarters => 3,
            Order::SeqJoin => 4,
            Order::RightJoin => 5,
            Order::Unfused => 6,
        }
    }

    pub fn tag_name(self) -> &'static str {
        match self {
            Order::Served => "served",
            Order::Serial => "serial",
            Order::W32 => "w32",
            Order::Quarters => "quarters",
            Order::SeqJoin => "seq_join",
            Order::RightJoin => "right_join",
            Order::Unfused => "unfused",
        }
    }
}

/// The projections in a control set's order.
const PROJECTIONS: [&str; 4] = ["nvfp4_gu", "mxfp8_gu", "nvfp4_down", "mxfp8_down"];

/// The `inkling2_experts` image's launches
/// (`hip.kernels.Group.inkling2_experts`).
pub struct Kernels<D: Device> {
    pub mod_: D::Module,
    pub act_factors: D::Function,
    pub nvfp4_gu: D::Function,
    pub mxfp8_gu: D::Function,
    pub nvfp4_down: D::Function,
    pub mxfp8_down: D::Function,
    pub combine: D::Function,
    /// Each projection's planted-order kernels, for the contract's controls
    /// only.
    pub controls: [[D::Function; 6]; 4],
}

impl<D: Device> Kernels<D> {
    /// Upstream: `hip_experts.zig:120  pub fn load`.
    pub fn load(ctx: &D::Context, image: &[u8]) -> Result<Kernels<D>, Error> {
        if image.is_empty() {
            return Err(Error::BuiltWithoutKernels);
        }
        let mod_ = D::load(ctx, image)?;
        let load = |name: &str| -> Result<D::Function, Error> {
            match D::function(&mod_, name) {
                Ok(f) => Ok(f),
                Err(e) => {
                    D::unload(&mod_);
                    Err(e.into())
                }
            }
        };
        let act_factors = load("tf_ink2_act_factors")?;
        let nvfp4_gu = load("tf_ink2_nvfp4_gu")?;
        let mxfp8_gu = load("tf_ink2_mxfp8_gu")?;
        let nvfp4_down = load("tf_ink2_nvfp4_down")?;
        let mxfp8_down = load("tf_ink2_mxfp8_down")?;
        let combine = load("tf_ink2_combine")?;
        let mut controls: [[Option<D::Function>; 6]; 4] = [[None; 6]; 4];
        for (p, projection) in PROJECTIONS.iter().enumerate() {
            for (o, order) in Order::PLANTED.iter().enumerate() {
                let name = format!("tf_ink2_ctl_{}_{projection}", order.tag_name());
                controls[p][o] = Some(load(&name)?);
            }
        }
        Ok(Kernels {
            mod_,
            act_factors,
            nvfp4_gu,
            mxfp8_gu,
            nvfp4_down,
            mxfp8_down,
            combine,
            controls: controls.map(|set| set.map(|f| f.expect("loaded"))),
        })
    }

    /// A projection's kernel under `which`: the served one, or a control's.
    fn pick(&self, format: Format, gate_up: bool, which: Order) -> D::Function {
        let p = usize::from(!gate_up) * 2 + usize::from(format == Format::Mxfp8);
        if which != Order::Served {
            return self.controls[p][which.index() - 1];
        }
        match p {
            0 => self.nvfp4_gu,
            1 => self.mxfp8_gu,
            2 => self.nvfp4_down,
            _ => self.mxfp8_down,
        }
    }

    pub fn unload(self) {
        D::unload(&self.mod_);
    }
}

fn go<D: Device>(
    f: &D::Function,
    s: D::Stream,
    grid: [u32; 3],
    threads: u32,
    args: &[Arg],
) -> Result<(), Error> {
    D::launch(f, s, grid, [threads, 1, 1], args).map_err(Error::from)
}

/// The activation's fp32 factors at `count` bf16 inputs; `native` uses the
/// device's tanhf and expf (a control only).
///
/// Upstream: `hip_experts.zig:166  pub fn actFactors`.
pub fn act_factors<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    input: u64,
    gate: u64,
    up: u64,
    count: u32,
    native: bool,
) -> Result<(), Error> {
    if count == 0 {
        return Err(Error::Inkling2ExpertsShape);
    }
    let args = [
        Arg::Ptr(input),
        Arg::Ptr(gate),
        Arg::Ptr(up),
        Arg::I32(count as i32),
        Arg::I32(i32::from(native)),
    ];
    go::<D>(
        &k.act_factors,
        s,
        [count.div_ceil(FACTOR_THREADS as u32), 1, 1],
        FACTOR_THREADS as u32,
        &args,
    )
}

/// What a call must hold before any launch: the bounds above, whole scale
/// groups, one grid, codes and `x` aligned.
fn check(w: Option<Weights>, c: Call, routes: u64, x: Option<u64>) -> Result<(), Error> {
    if c.k > MAX_K || c.n > MAX_K {
        return Err(Error::UnsupportedExpertWidth);
    }
    if c.topk > MAX_TOPK {
        return Err(Error::UnsupportedExpertTopk);
    }
    if c.experts > MAX_EXPERTS {
        return Err(Error::UnsupportedExpertCount);
    }
    if c.rows == 0 || c.n == 0 || c.topk == 0 || routes > u64::from(MAX_ROWS) {
        return Err(Error::Inkling2ExpertsShape);
    }
    let Some(m) = w else {
        return Ok(());
    };
    let per: u32 = if m.format == Format::Nvfp4 { 16 } else { 32 };
    if c.k == 0 || c.k % per != 0 {
        return Err(Error::Inkling2ExpertsShape);
    }
    if m.format == Format::Nvfp4 && (m.amax == 0 || m.den == 0) {
        return Err(Error::Inkling2ExpertsShape);
    }
    let code_align = if m.format == Format::Nvfp4 { 8 } else { 16 };
    if m.codes % code_align != 0 {
        return Err(Error::Inkling2ExpertsAlign);
    }
    if x.unwrap_or(0) % 16 != 0 {
        return Err(Error::Inkling2ExpertsAlign);
    }
    Ok(())
}

fn push_weight_args(args: &mut Vec<Arg>, w: Weights, x: u64) {
    for v in [x, w.codes, w.scales] {
        args.push(Arg::Ptr(v));
    }
    if w.format == Format::Nvfp4 {
        for v in [w.amax, w.den] {
            args.push(Arg::Ptr(v));
        }
    }
}

fn blocks(n: u32) -> u32 {
    n.div_ceil(BLOCK_OUTPUTS)
}

/// Gate/up: y [rows * topk][n] = act(g, u), g and u the w13 rows 2j and 2j + 1
/// against x [rows][k], each a HIP-DOT-Q4.
///
/// Upstream: `hip_experts.zig:199  pub fn gateUp`.
#[allow(clippy::too_many_arguments)]
pub fn gate_up<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    w: Weights,
    x: u64,
    ids: u64,
    y: u64,
    c: Call,
) -> Result<(), Error> {
    gate_up_as(k, s, Order::Served, w, x, ids, y, c)
}

/// `gateUp` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_experts.zig:204  pub fn gateUpAs`.
#[allow(clippy::too_many_arguments)]
pub fn gate_up_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: Order,
    w: Weights,
    x: u64,
    ids: u64,
    y: u64,
    c: Call,
) -> Result<(), Error> {
    let routes = u64::from(c.rows) * u64::from(c.topk);
    check(Some(w), c, routes, Some(x))?;
    let mut args = Vec::with_capacity(12);
    push_weight_args(&mut args, w, x);
    args.push(Arg::Ptr(ids));
    args.push(Arg::Ptr(y));
    for v in [c.k as i32, c.n as i32, c.topk as i32, c.experts as i32] {
        args.push(Arg::I32(v));
    }
    go::<D>(
        &k.pick(w.format, true, which),
        s,
        [blocks(c.n), routes as u32, 1],
        BLOCK_THREADS,
        &args,
    )
}

/// Down: x [rows * topk][k] bf16 (each route's activations, k = width), w2
/// [experts][n][k]; y [rows * topk][n].
///
/// Upstream: `hip_experts.zig:216  pub fn down`.
#[allow(clippy::too_many_arguments)]
pub fn down<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    w: Weights,
    x: u64,
    ids: u64,
    y: u64,
    c: Call,
) -> Result<(), Error> {
    down_as(k, s, Order::Served, w, x, ids, y, c)
}

/// `down` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_experts.zig:221  pub fn downAs`.
#[allow(clippy::too_many_arguments)]
pub fn down_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: Order,
    w: Weights,
    x: u64,
    ids: u64,
    y: u64,
    c: Call,
) -> Result<(), Error> {
    let routes = u64::from(c.rows) * u64::from(c.topk);
    check(Some(w), c, routes, Some(x))?;
    let mut args = Vec::with_capacity(11);
    push_weight_args(&mut args, w, x);
    args.push(Arg::Ptr(ids));
    args.push(Arg::Ptr(y));
    for v in [c.k as i32, c.n as i32, c.experts as i32] {
        args.push(Arg::I32(v));
    }
    go::<D>(
        &k.pick(w.format, false, which),
        s,
        [blocks(c.n), routes as u32, 1],
        BLOCK_THREADS,
        &args,
    )
}

/// Combine: y [rows][n] = bf16(sum of fp32 weight * down row), from fp32 zero
/// in ascending expert id.
///
/// Upstream: `hip_experts.zig:233  pub fn combine`.
pub fn combine<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    down_rows: u64,
    ids: u64,
    weights: u64,
    y: u64,
    c: Call,
) -> Result<(), Error> {
    check(None, c, u64::from(c.rows), None)?;
    let args = [
        Arg::Ptr(down_rows),
        Arg::Ptr(ids),
        Arg::Ptr(weights),
        Arg::Ptr(y),
        Arg::I32(c.n as i32),
        Arg::I32(c.topk as i32),
        Arg::I32(c.experts as i32),
    ];
    go::<D>(
        &k.combine,
        s,
        [blocks(c.n), c.rows, 1],
        BLOCK_OUTPUTS,
        &args,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_device::test_support::{self, Mock};

    const MINI_JSON: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI_JSON: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");
    const MINI_HEADER: &str = include_str!("../tests/fixtures/mini_model_header.txt");
    const TINY_MINI_HEADER: &str = include_str!("../tests/fixtures/tiny_mini_model_header.txt");
    type K = Kernels<Mock>;
    const STREAM: u64 = 32;
    const E: Error = Error::Inkling2ExpertsShape;

    fn parsed(json: &[u8]) -> config::Text {
        let mut why = config::Why::default();
        config::parse(json, &mut why).expect("fixture parses").text
    }

    fn mocked() -> K {
        test_support::reset();
        K {
            mod_: 0,
            act_factors: 1,
            nvfp4_gu: 0,
            mxfp8_gu: 0,
            nvfp4_down: 0,
            mxfp8_down: 0,
            combine: 0,
            controls: [[0; 6]; 4],
        }
    }

    fn moe() -> K {
        let mut kern = mocked();
        kern.nvfp4_gu = 2;
        kern.mxfp8_gu = 3;
        kern.nvfp4_down = 4;
        kern.mxfp8_down = 5;
        kern.combine = 6;
        kern
    }

    const NV: Weights = Weights {
        format: Format::Nvfp4,
        codes: 0x1000,
        scales: 0x2000,
        amax: 0x3000,
        den: 0x4000,
    };
    const MX: Weights = Weights {
        format: Format::Mxfp8,
        codes: 0x1000,
        scales: 0x2000,
        amax: 0,
        den: 0,
    };

    fn with(c: Call, field: &str, v: u32) -> Call {
        let mut x = c;
        match field {
            "rows" => x.rows = v,
            "n" => x.n = v,
            "k" => x.k = v,
            "topk" => x.topk = v,
            _ => x.experts = v,
        }
        x
    }

    fn tail_ints(launch: &test_support::Launch, n: usize) -> Vec<i32> {
        launch.args[launch.args.len() - n..]
            .iter()
            .map(|a| a.i32())
            .collect()
    }

    /// The layers' expert precisions from the `w13_weight` rows of a folded
    /// model header fixture (the fixture digest is not checked here).
    fn formats(header: &str, tag: &str, layers: u32) -> Vec<Format> {
        let mut lines = header.lines();
        let mut head = lines.next().unwrap().split(' ');
        assert_eq!(head.next().unwrap(), tag);
        let _count: usize = head.next().unwrap().parse().unwrap();
        let mut precisions = vec![plan::Precision::Exl3; layers as usize];
        let prefix = "model.llm.layers.{L}.mlp.experts.w13_weight";
        for line in lines {
            let mut f = line.split(' ');
            let pat = f.next().unwrap();
            let dtype = f.next().unwrap();
            let _shape = f.next().unwrap();
            let Some(spans) = f.next() else { continue };
            for span in spans.split(',') {
                let (lo, hi) = match span.split_once('-') {
                    Some((lo, hi)) => (lo.parse::<u32>().unwrap(), hi.parse::<u32>().unwrap()),
                    None => {
                        let v = span.parse::<u32>().unwrap();
                        (v, v)
                    }
                };
                for l in lo..=hi {
                    if pat == prefix {
                        precisions[l as usize] = match dtype {
                            "U8" => plan::Precision::Nvfp4,
                            "F8_E4M3" => plan::Precision::Mxfp8,
                            _ => plan::Precision::Exl3,
                        };
                    }
                }
            }
        }
        let mut why = config::Why::default();
        precisions
            .into_iter()
            .enumerate()
            .map(|(i, p)| layer_format(p, i as u32, &mut why).ok().unwrap())
            .collect()
    }

    #[test]
    fn inkling2_experts_hip_the_factor_proof_covers_all_65536_bf16_inputs_in_256_blocks_of_256_and_refuses_none()
     {
        // Upstream hip_experts_test.zig:48
        let kern = mocked();
        act_factors(&kern, STREAM, 0, 0, 0, FACTOR_INPUTS, false).unwrap();
        act_factors(&kern, STREAM, 0, 0, 0, 257, true).unwrap();
        assert_eq!(
            act_factors(&kern, STREAM, 0, 0, 0, 0, false),
            Err(Error::Inkling2ExpertsShape)
        );
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        assert_eq!(ls[0].grid, [256, 1, 1]);
        assert_eq!(ls[1].grid, [2, 1, 1]);
        assert_eq!([ls[0].block[0], ls[1].block[0]], [256, 256]);
        assert_eq!([ls[0].function, ls[1].function], [1, 1]);
    }

    #[test]
    fn inkling2_experts_hip_down_launches_256_threads_a_block_of_64_outputs_and_route_over_each_routes_activations()
     {
        // Upstream hip_experts_test.zig:84
        let kern = moe();
        down(&kern, STREAM, NV, 0, 0, 0, MINI.down(2)).unwrap();
        down(
            &kern,
            STREAM,
            MX,
            0,
            0,
            0,
            Call {
                rows: 1,
                n: 1,
                k: 32,
                topk: MINI.topk,
                experts: MINI.experts,
            },
        )
        .unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        assert_eq!([ls[0].function, ls[1].function], [4, 5]);
        assert_eq!(ls[0].grid, [36, 16, 1]);
        assert_eq!(ls[1].grid, [1, 8, 1]);
        assert_eq!([ls[0].block[0], ls[1].block[0]], [256, 256]);
        assert_eq!(tail_ints(&ls[0], 3), [1152, 2304, 128]);
    }

    #[test]
    fn inkling2_experts_hip_down_refuses_reductions_past_2304_or_off_the_formats_group_misaligned_codes_empty_calls()
     {
        // Upstream hip_experts_test.zig:98
        let kern = moe();
        let m = MINI.down(1);
        assert_eq!(
            down(&kern, STREAM, NV, 0, 0, 0, with(m, "k", MAX_K + 32)),
            Err(Error::UnsupportedExpertWidth)
        );
        assert_eq!(down(&kern, STREAM, NV, 0, 0, 0, with(m, "k", 24)), Err(E));
        assert_eq!(down(&kern, STREAM, MX, 0, 0, 0, with(m, "k", 48)), Err(E));
        assert_eq!(down(&kern, STREAM, MX, 0, 0, 0, with(m, "rows", 0)), Err(E));
        assert_eq!(down(&kern, STREAM, MX, 0, 0, 0, with(m, "n", 0)), Err(E));
        assert_eq!(
            down(&kern, STREAM, MX, 0, 0, 0, with(m, "rows", 8192)),
            Err(E)
        );
        let mut odd = MX;
        odd.codes += 8;
        assert_eq!(
            down(&kern, STREAM, odd, 0, 0, 0, m),
            Err(Error::Inkling2ExpertsAlign)
        );
        let mut odd_nv = NV;
        odd_nv.codes += 4;
        assert_eq!(
            down(&kern, STREAM, odd_nv, 0, 0, 0, m),
            Err(Error::Inkling2ExpertsAlign)
        );
        let mut bare = NV;
        bare.amax = 0;
        assert_eq!(down(&kern, STREAM, bare, 0, 0, 0, m), Err(E));
        assert_eq!(test_support::count(), 0);
        odd_nv.codes += 4;
        down(&kern, STREAM, odd_nv, 0, 0, 0, m).unwrap();
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_experts_hip_gate_up_and_down_refuse_activations_off_16_bytes_which_a_lane_loads_eight_at_a_time()
     {
        // Upstream hip_experts_test.zig:124
        let kern = moe();
        for x in [2u64, 8] {
            for w in [NV, MX] {
                assert_eq!(
                    gate_up(&kern, STREAM, w, x, 0, 0, MINI.gate_up(1)),
                    Err(Error::Inkling2ExpertsAlign)
                );
                assert_eq!(
                    down(&kern, STREAM, w, x, 0, 0, MINI.down(1)),
                    Err(Error::Inkling2ExpertsAlign)
                );
            }
        }
        assert_eq!(test_support::count(), 0);
        gate_up(&kern, STREAM, NV, 0x10, 0, 0, MINI.gate_up(1)).unwrap();
        down(&kern, STREAM, MX, 0x30, 0, 0, MINI.down(1)).unwrap();
        assert_eq!(test_support::count(), 2);
    }

    #[test]
    fn inkling2_experts_hip_a_controls_launch_runs_its_planted_order_kernel_on_the_served_kernels_grid_and_block()
     {
        // Upstream hip_experts_test.zig:138
        let mut kern = moe();
        for (p, set) in kern.controls.iter_mut().enumerate() {
            for (o, f) in set.iter_mut().enumerate() {
                *f = 100 + 10 * p as u64 + o as u64;
            }
        }
        gate_up_as(&kern, STREAM, Order::Serial, NV, 0, 0, 0, MINI.gate_up(1)).unwrap();
        gate_up_as(&kern, STREAM, Order::Unfused, MX, 0, 0, 0, MINI.gate_up(1)).unwrap();
        down_as(&kern, STREAM, Order::W32, NV, 0, 0, 0, TINY_MINI.down(2)).unwrap();
        down_as(
            &kern,
            STREAM,
            Order::RightJoin,
            MX,
            0,
            0,
            0,
            TINY_MINI.down(2),
        )
        .unwrap();
        gate_up_as(&kern, STREAM, Order::Served, NV, 0, 0, 0, MINI.gate_up(1)).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 5);
        let which = ls.iter().map(|l| l.function).collect::<Vec<_>>();
        assert_eq!(which, [100, 115, 121, 134, 2]);
        for i in [0usize, 1, 4] {
            assert_eq!(ls[i].grid, [18, 8, 1]);
        }
        for i in [2usize, 3] {
            assert_eq!(ls[i].grid, [4, 8, 1]);
        }
        for l in &ls {
            assert_eq!(l.block[0], 256);
        }
        assert_eq!(
            down_as(
                &kern,
                STREAM,
                Order::Quarters,
                NV,
                0,
                0,
                0,
                with(MINI.down(1), "k", MAX_K + 32)
            ),
            Err(Error::UnsupportedExpertWidth)
        );
        assert_eq!(test_support::count(), 5);
    }

    #[test]
    fn inkling2_experts_hip_gate_up_launches_256_threads_a_block_of_64_outputs_and_route_as_down_does()
     {
        // Upstream hip_experts_test.zig:159
        let kern = moe();
        gate_up(&kern, STREAM, NV, 0, 0, 0, MINI.gate_up(1)).unwrap();
        gate_up(
            &kern,
            STREAM,
            MX,
            0,
            0,
            0,
            Call {
                rows: 3,
                n: 65,
                k: 64,
                topk: MINI.topk,
                experts: MINI.experts,
            },
        )
        .unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        assert_eq!([ls[0].function, ls[1].function], [2, 3]);
        assert_eq!(ls[0].grid, [18, 8, 1]);
        assert_eq!(ls[1].grid, [2, 24, 1]);
        assert_eq!([ls[0].block[0], ls[1].block[0]], [256, 256]);
        assert_eq!(tail_ints(&ls[0], 4), [2304, 1152, 8, 128]);
    }

    #[test]
    fn inkling2_experts_hip_gate_up_refuses_what_down_refuses_before_any_launch() {
        // Upstream hip_experts_test.zig:173
        let kern = moe();
        let m = MINI.gate_up(1);
        assert_eq!(
            gate_up(&kern, STREAM, NV, 0, 0, 0, with(m, "k", MAX_K + 32)),
            Err(Error::UnsupportedExpertWidth)
        );
        assert_eq!(
            gate_up(&kern, STREAM, NV, 0, 0, 0, with(m, "k", 24)),
            Err(E)
        );
        assert_eq!(gate_up(&kern, STREAM, MX, 0, 0, 0, with(m, "n", 0)), Err(E));
        assert_eq!(
            gate_up(&kern, STREAM, MX, 0, 0, 0, with(m, "rows", 8192)),
            Err(E)
        );
        let mut odd = MX;
        odd.codes += 8;
        assert_eq!(
            gate_up(&kern, STREAM, odd, 0, 0, 0, m),
            Err(Error::Inkling2ExpertsAlign)
        );
        let mut bare = NV;
        bare.den = 0;
        assert_eq!(gate_up(&kern, STREAM, bare, 0, 0, 0, m), Err(E));
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_experts_hip_the_combine_launches_a_block_a_64_outputs_and_token_and_refuses_no_slots_or_more_than_16()
     {
        // Upstream hip_experts_test.zig:191
        let kern = moe();
        let m = MINI.combine(1);
        assert_eq!(
            combine(&kern, STREAM, 0, 0, 0, 0, with(m, "topk", MAX_TOPK + 1)),
            Err(Error::UnsupportedExpertTopk)
        );
        assert_eq!(
            combine(&kern, STREAM, 0, 0, 0, 0, with(m, "topk", 0)),
            Err(E)
        );
        assert_eq!(
            combine(&kern, STREAM, 0, 0, 0, 0, with(m, "rows", 65536)),
            Err(E)
        );
        assert_eq!(test_support::count(), 0);
        combine(&kern, STREAM, 0, 0, 0, 0, MINI.combine(2048)).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 1);
        assert_eq!(ls[0].function, 6);
        assert_eq!(ls[0].grid, [36, 2048, 1]);
        assert_eq!(ls[0].block[0], 64);
        assert_eq!(tail_ints(&ls[0], 3), [2304, 8, 128]);
    }

    #[test]
    fn inkling2_experts_hip_tiny_inkling2_minis_launches_carry_its_widths_4_routes_a_token_and_16_experts()
     {
        // Upstream hip_experts_test.zig:215
        let kern = moe();
        let g = TINY_MINI;
        gate_up(&kern, STREAM, NV, 0, 0, 0, g.gate_up(3)).unwrap();
        gate_up(&kern, STREAM, MX, 0, 0, 0, g.gate_up(3)).unwrap();
        down(&kern, STREAM, NV, 0, 0, 0, g.down(3)).unwrap();
        down(&kern, STREAM, MX, 0, 0, 0, g.down(3)).unwrap();
        combine(&kern, STREAM, 0, 0, 0, 0, g.combine(3)).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 5);
        let which = ls.iter().map(|l| l.function).collect::<Vec<_>>();
        assert_eq!(which, [2, 3, 4, 5, 6]);
        for l in &ls[..4] {
            assert_eq!(l.grid, [4, 12, 1]);
        }
        assert_eq!(ls[4].grid, [4, 3, 1]);
        for l in &ls[..2] {
            assert_eq!(tail_ints(l, 4), [256, 256, 4, 16]);
        }
        for l in &ls[2..4] {
            assert_eq!(tail_ints(l, 3), [256, 256, 16]);
        }
        assert_eq!(tail_ints(&ls[4], 3), [256, 4, 16]);
    }

    #[test]
    fn inkling2_experts_hip_each_launch_refuses_by_name_a_reduction_or_output_past_2304_top_k_past_16_experts_past_i32()
     {
        // Upstream hip_experts_test.zig:234
        let kern = moe();
        let gu = MINI.gate_up(1);
        let dn = MINI.down(1);
        let cb = MINI.combine(1);
        let big = MAX_EXPERTS + 1;
        for w in [NV, MX] {
            assert_eq!(
                gate_up(&kern, STREAM, w, 0, 0, 0, with(gu, "k", MAX_K + 32)),
                Err(Error::UnsupportedExpertWidth)
            );
            assert_eq!(
                gate_up(&kern, STREAM, w, 0, 0, 0, with(gu, "n", MAX_K + 1)),
                Err(Error::UnsupportedExpertWidth)
            );
            assert_eq!(
                gate_up(&kern, STREAM, w, 0, 0, 0, with(gu, "topk", MAX_TOPK + 1)),
                Err(Error::UnsupportedExpertTopk)
            );
            assert_eq!(
                gate_up(&kern, STREAM, w, 0, 0, 0, with(gu, "experts", big)),
                Err(Error::UnsupportedExpertCount)
            );
            assert_eq!(
                down(&kern, STREAM, w, 0, 0, 0, with(dn, "k", MAX_K + 32)),
                Err(Error::UnsupportedExpertWidth)
            );
            assert_eq!(
                down(&kern, STREAM, w, 0, 0, 0, with(dn, "n", MAX_K + 1)),
                Err(Error::UnsupportedExpertWidth)
            );
            assert_eq!(
                down(&kern, STREAM, w, 0, 0, 0, with(dn, "topk", MAX_TOPK + 1)),
                Err(Error::UnsupportedExpertTopk)
            );
            assert_eq!(
                down(&kern, STREAM, w, 0, 0, 0, with(dn, "experts", big)),
                Err(Error::UnsupportedExpertCount)
            );
        }
        assert_eq!(
            combine(&kern, STREAM, 0, 0, 0, 0, with(cb, "n", MAX_K + 1)),
            Err(Error::UnsupportedExpertWidth)
        );
        assert_eq!(
            combine(&kern, STREAM, 0, 0, 0, 0, with(cb, "experts", big)),
            Err(Error::UnsupportedExpertCount)
        );
        assert_eq!(test_support::count(), 0);
        gate_up(
            &kern,
            STREAM,
            NV,
            0,
            0,
            0,
            with(
                with(with(gu, "n", MAX_K), "topk", MAX_TOPK),
                "experts",
                MAX_EXPERTS,
            ),
        )
        .unwrap();
        down(
            &kern,
            STREAM,
            MX,
            0,
            0,
            0,
            with(with(dn, "k", MAX_K), "topk", MAX_TOPK),
        )
        .unwrap();
        combine(
            &kern,
            STREAM,
            0,
            0,
            0,
            0,
            with(with(cb, "n", MAX_K), "topk", MAX_TOPK),
        )
        .unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 3);
        assert_eq!(tail_ints(&ls[0], 4), [2304, 2304, 16, i32::MAX]);
    }

    #[test]
    fn inkling2_experts_hip_minis_config_and_header_give_hidden_2304_width_1152_128_experts_top_8_nvfp4_to_layer_19()
     {
        // Upstream hip_experts_test.zig:281
        let text = parsed(MINI_JSON);
        let mut why = config::Why::default();
        assert_eq!(geometry(&text, &mut why), Ok(MINI));
        assert_eq!(why.text(), "");
        let f = formats(MINI_HEADER, "inkling2-mini-model", 24);
        for (i, x) in f.into_iter().enumerate() {
            assert_eq!(x, if i < 20 { Format::Nvfp4 } else { Format::Mxfp8 });
        }
    }

    #[test]
    fn inkling2_experts_hip_tiny_inkling2_minis_config_and_header_give_256_by_256_16_experts_top_4_nvfp4_to_layer_13()
     {
        // Upstream hip_experts_test.zig:290
        let text = parsed(TINY_MINI_JSON);
        let mut why = config::Why::default();
        let g = geometry(&text, &mut why).unwrap();
        assert_eq!(g, TINY_MINI);
        assert_eq!(why.text(), "");
        assert_eq!(
            g.gate_up(2),
            Call {
                rows: 2,
                n: 256,
                k: 256,
                topk: 4,
                experts: 16
            }
        );
        assert_eq!(
            g.down(2),
            Call {
                rows: 2,
                n: 256,
                k: 256,
                topk: 4,
                experts: 16
            }
        );
        assert_eq!(
            g.combine(2),
            Call {
                rows: 2,
                n: 256,
                k: 0,
                topk: 4,
                experts: 16
            }
        );
        let f = formats(TINY_MINI_HEADER, "inkling2-tiny-mini-model", 18);
        for (i, x) in f.into_iter().enumerate() {
            assert_eq!(x, if i < 14 { Format::Nvfp4 } else { Format::Mxfp8 });
        }
    }

    #[test]
    fn inkling2_experts_hip_hidden_size_or_intermediate_size_past_2304_is_refused_by_name_naming_it_and_the_bound()
     {
        // Upstream hip_experts_test.zig:303
        let mini = parsed(MINI_JSON);
        for (h, inter) in [(2336u32, 1152u32), (4096, 1152), (2304, 2336)] {
            let mut text = mini;
            text.hidden = h;
            text.expert_inter = inter;
            let mut why = config::Why::default();
            assert_eq!(
                geometry(&text, &mut why),
                Err(Error::UnsupportedExpertWidth)
            );
            let which = if h > MAX_K {
                "hidden_size"
            } else {
                "intermediate_size"
            };
            assert_eq!(
                why.text(),
                format!(
                    "{which} {} is past 2304, the widest reduction and output the HIP expert kernels take",
                    h.max(inter)
                )
            );
        }
        let mut text = mini;
        text.expert_inter = MAX_K;
        let mut why = config::Why::default();
        assert_eq!(geometry(&text, &mut why).unwrap().width, MAX_K);
    }

    #[test]
    fn inkling2_experts_hip_num_experts_per_tok_past_16_and_n_routed_experts_past_i32_are_refused_by_name()
     {
        // Upstream hip_experts_test.zig:322
        let mini = parsed(MINI_JSON);
        let mut text = mini;
        text.topk = MAX_TOPK + 1;
        let mut why = config::Why::default();
        assert_eq!(geometry(&text, &mut why), Err(Error::UnsupportedExpertTopk));
        assert_eq!(
            why.text(),
            "num_experts_per_tok 17 is past 16, the most routes a token the HIP expert kernels take"
        );
        text.topk = MAX_TOPK;
        assert_eq!(geometry(&text, &mut why).unwrap().topk, MAX_TOPK);
        text = mini;
        text.experts = MAX_EXPERTS + 1;
        assert_eq!(
            geometry(&text, &mut why),
            Err(Error::UnsupportedExpertCount)
        );
        assert_eq!(
            why.text(),
            "n_routed_experts 2147483648 is past 2147483647, the HIP expert kernels' 32-bit signed expert ids"
        );
    }

    #[test]
    fn inkling2_experts_hip_a_softcap_other_than_the_activations_4_and_25_is_refused_by_name_naming_both()
     {
        // Upstream hip_experts_test.zig:337
        let mini = parsed(MINI_JSON);
        let mut text = mini;
        text.gate_cap = 5.0;
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Err(Error::UnsupportedExpertSoftcap)
        );
        assert_eq!(
            why.text(),
            "mlp_gate_softcap 5 is not 4, the softcap the HIP experts' activation is built with"
        );
        text = mini;
        text.up_cap = 30.0;
        assert_eq!(
            geometry(&text, &mut why),
            Err(Error::UnsupportedExpertSoftcap)
        );
        assert_eq!(
            why.text(),
            "mlp_up_softcap 30 is not 25, the softcap the HIP experts' activation is built with"
        );
    }

    #[test]
    fn inkling2_experts_hip_a_layer_whose_experts_are_exl3_tfq3_or_tfq5_is_refused_by_name() {
        // Upstream hip_experts_test.zig:350
        let mut why = config::Why::default();
        assert_eq!(
            layer_format(plan::Precision::Exl3, 7, &mut why),
            Err(Error::UnsupportedExpertFormat)
        );
        assert_eq!(
            why.text(),
            "layer 7's experts are exl3: the HIP expert kernels read NVFP4 and MXFP8 only"
        );
        assert_eq!(
            layer_format(plan::Precision::Tfq3, 0, &mut why),
            Err(Error::UnsupportedExpertFormat)
        );
        assert_eq!(
            why.text(),
            "layer 0's experts are tfq3: the HIP expert kernels read NVFP4 and MXFP8 only"
        );
        assert_eq!(
            layer_format(plan::Precision::Tfq5, 5, &mut why),
            Err(Error::UnsupportedExpertFormat)
        );
        assert_eq!(
            why.text(),
            "layer 5's experts are tfq5: the HIP expert kernels read NVFP4 and MXFP8 only"
        );
        assert_eq!(
            layer_format(plan::Precision::Nvfp4, 0, &mut why),
            Ok(Format::Nvfp4)
        );
        assert_eq!(
            layer_format(plan::Precision::Mxfp8, 23, &mut why),
            Ok(Format::Mxfp8)
        );
    }
}
