//! Inkling 2's loop kernels on HIP (`zig/kernels/hip/inkling2/loop.hip`):
//! their widths, shapes, checks and launches.
//!
//! Port of `zig/src/families/inkling2/hip_loop.zig` (238 lines).

use crate::config;
use crate::hip_device::{self, Arg, Device};

/// The hidden widths `loop.hip` is built at: Inkling 2 Mini's 2,304 and
/// tiny-inkling2-mini's 256.
pub const WIDTHS: [u32; 2] = [2304, 256];
pub const MAX_HIDDEN: u32 = 2304;
/// Each width's symbol suffix in the image: Mini's kernels carry none.
const SUFFIXES: [&str; 2] = ["", "_w256"];

/// One of `loop.hip`'s compile-time widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    W2304,
    W256,
}

impl Width {
    pub fn hidden(self) -> u32 {
        WIDTHS[self.index()]
    }

    /// The width built at `h`, or `None`.
    pub fn of(h: u32) -> Option<Width> {
        WIDTHS
            .iter()
            .position(|x| *x == h)
            .map(|i| if i == 0 { Width::W2304 } else { Width::W256 })
    }

    pub fn index(self) -> usize {
        match self {
            Width::W2304 => 0,
            Width::W256 => 1,
        }
    }
}

/// Four message roles (q, k, v, mlp) a core layer, the gate's rank 64.
pub const ROLES: u32 = 4;
pub const RANK: u32 = 64;
/// Gates a launch (q, k and v share one), a down block's threads and ranks, an
/// up block's columns and rows.
pub const MAX_GATES: usize = 3;
pub const DOWN_THREADS: u32 = 256;
pub const DOWN_RANKS: u32 = 8;
pub const UP_COLS: u32 = 64;
pub const UP_ROWS: u32 = 4;
/// Threads a message block, which holds one row of one message: wave 0 reduces
/// bank 0, wave 1 bank 1.
pub const MESSAGE_THREADS: u64 = 64;
/// Most rows a call takes: the CUDA engine's 2,048-row prompt chunk.
pub const MAX_ROWS: u32 = 2048;
/// Threads a math probe block (`tf_ink2_loop_math`).
pub const MATH_THREADS: u64 = 256;
/// rho's eps in the contract: float64 1e-6 narrowed to f32, as both
/// checkpoints' `rms_norm_eps` parse.
pub const EPS: f32 = 1e-6f64 as f32;

/// The loop modules' refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2LoopRequired,
    UnsupportedLoopHidden,
    UnsupportedLoopGateRank,
    Inkling2LoopShape,
    Inkling2LoopAlign,
    BuiltWithoutKernels,
    HipFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Inkling2LoopRequired => "Inkling2LoopRequired",
            Error::UnsupportedLoopHidden => "UnsupportedLoopHidden",
            Error::UnsupportedLoopGateRank => "UnsupportedLoopGateRank",
            Error::Inkling2LoopShape => "Inkling2LoopShape",
            Error::Inkling2LoopAlign => "Inkling2LoopAlign",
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

/// binary32(1 / sqrt(hidden)), rounded once from the float64 quotient: Mini's
/// 1/48, the tiny checkpoint's 1/16.
///
/// Upstream: `hip_loop.zig:47  pub fn queryScale`.
pub fn query_scale(hidden: usize) -> f32 {
    (1.0 / (hidden as f64).sqrt()) as f32
}

/// A checkpoint's loop as the launches serve it: the width's kernels, its core
/// layer count and rho's eps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub width: Width,
    pub core_layers: u32,
    pub eps: f32,
}

impl Geometry {
    pub fn hidden(&self) -> u32 {
        self.width.hidden()
    }
}

/// A checkpoint's loop geometry from its parsed text config, refusing by name,
/// with `why` set, what the kernels lack.
///
/// Upstream: `hip_loop.zig:63  pub fn geometry`.
pub fn geometry(t: &config::Text, why: &mut config::Why) -> Result<Geometry, Error> {
    let lp = match t.loop_ {
        Some(lp) => lp,
        None => {
            why.set(
                "the HIP loop kernels need text_config.loop_config, which this checkpoint lacks",
            );
            return Err(Error::Inkling2LoopRequired);
        }
    };
    let w = match Width::of(t.hidden) {
        Some(w) => w,
        None => {
            why.set(format!(
                "hidden_size {} has no HIP loop kernels: loop.hip is built at hidden {} and {} only",
                t.hidden, WIDTHS[0], WIDTHS[1]
            ));
            return Err(Error::UnsupportedLoopHidden);
        }
    };
    if lp.gate_rank != RANK {
        why.set(format!(
            "loop_config gate_rank {} is not the HIP loop kernels' fixed rank {RANK}",
            lp.gate_rank
        ));
        return Err(Error::UnsupportedLoopGateRank);
    }
    Ok(Geometry {
        width: w,
        core_layers: lp.core_end - lp.core_start,
        eps: t.eps,
    })
}

/// The probe's functions: the baselines' f32 tanh, exp and 1 / sqrt as the
/// kernels run them, then the device's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Math {
    Tanh,
    Exp,
    InvSqrt,
    DeviceTanh,
    DeviceExp,
    DeviceRsqrt,
}

impl Math {
    pub fn backing(self) -> i32 {
        match self {
            Math::Tanh => 0,
            Math::Exp => 1,
            Math::InvSqrt => 2,
            Math::DeviceTanh => 3,
            Math::DeviceExp => 4,
            Math::DeviceRsqrt => 5,
        }
    }
}

/// A message launch: the served kernel, or a control (rsqrt, fused share, no
/// +0 start, serial rho, reversed butterfly).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Messages {
    Served,
    Rsqrt,
    Fma,
    SignedZero,
    SerialRho,
    ButterflyDesc,
}

impl Messages {
    pub fn index(self) -> usize {
        match self {
            Messages::Served => 0,
            Messages::Rsqrt => 1,
            Messages::Fma => 2,
            Messages::SignedZero => 3,
            Messages::SerialRho => 4,
            Messages::ButterflyDesc => 5,
        }
    }
}

/// A gate launch pair: the served kernels, or a control in the up half (tanhf,
/// a fused last step) or the down half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gates {
    Served,
    Tanhf,
    Fma,
    SerialRho,
    ButterflyDesc,
    UnfusedSq,
}

impl Gates {
    /// The down kernel (served, serial rho, butterfly reversed, unfused
    /// squares) and the up one (served, tanhf, fma).
    ///
    /// Upstream: `hip_loop.zig:95  pub fn halves`.
    pub fn halves(self) -> [usize; 2] {
        match self {
            Gates::Served => [0, 0],
            Gates::Tanhf => [0, 1],
            Gates::Fma => [0, 2],
            Gates::SerialRho => [1, 0],
            Gates::ButterflyDesc => [2, 0],
            Gates::UnfusedSq => [3, 0],
        }
    }
}

const MESSAGE_NAMES: [&str; 6] = [
    "tf_ink2_loop_messages",
    "tf_ink2_loop_ctl_rsqrt",
    "tf_ink2_loop_ctl_fma",
    "tf_ink2_loop_ctl_signed_zero",
    "tf_ink2_loop_ctl_serial_rho",
    "tf_ink2_loop_ctl_butterfly_desc",
];
const DOWN_NAMES: [&str; 4] = [
    "tf_ink2_loop_gate_down",
    "tf_ink2_loop_ctl_down_serial_rho",
    "tf_ink2_loop_ctl_down_butterfly_desc",
    "tf_ink2_loop_ctl_unfused_sq",
];
const UP_NAMES: [&str; 3] = [
    "tf_ink2_loop_gate_up",
    "tf_ink2_loop_ctl_tanhf",
    "tf_ink2_loop_ctl_gate_fma",
];

/// One width's launches: the messages, the gate down and up halves, each its
/// served kernel and then its controls.
pub struct Set<D: Device> {
    pub messages: [D::Function; 6],
    pub gate_down: [D::Function; 4],
    pub gate_up: [D::Function; 3],
}

/// The `inkling2_loop` image's launches
/// (`hip.kernels.Group.inkling2_loop`): the math probe and every width's set.
pub struct Kernels<D: Device> {
    pub mod_: D::Module,
    pub math: D::Function,
    pub sets: [Set<D>; 2],
}

impl<D: Device> Kernels<D> {
    /// Upstream: `hip_loop.zig:124  pub fn load`.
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
        let math = load("tf_ink2_loop_math")?;
        let mut sets = Vec::with_capacity(2);
        for suffix in SUFFIXES {
            let mut messages: [Option<D::Function>; 6] = [None; 6];
            for (i, name) in MESSAGE_NAMES.iter().enumerate() {
                messages[i] = Some(load(&format!("{name}{suffix}"))?);
            }
            let mut gate_down: [Option<D::Function>; 4] = [None; 4];
            for (i, name) in DOWN_NAMES.iter().enumerate() {
                gate_down[i] = Some(load(&format!("{name}{suffix}"))?);
            }
            let mut gate_up: [Option<D::Function>; 3] = [None; 3];
            for (i, name) in UP_NAMES.iter().enumerate() {
                gate_up[i] = Some(load(&format!("{name}{suffix}"))?);
            }
            sets.push(Set {
                messages: messages.map(|f| f.expect("loaded")),
                gate_down: gate_down.map(|f| f.expect("loaded")),
                gate_up: gate_up.map(|f| f.expect("loaded")),
            });
        }
        let mut it = sets.into_iter();
        Ok(Kernels {
            mod_,
            math,
            sets: [it.next().expect("width 0"), it.next().expect("width 1")],
        })
    }

    pub fn unload(self) {
        D::unload(&self.mod_);
    }

    fn at(&self, w: Width) -> &Set<D> {
        &self.sets[w.index()]
    }
}

fn go<D: Device>(
    f: &D::Function,
    s: D::Stream,
    grid: [u32; 3],
    threads: u64,
    args: &[Arg],
) -> Result<(), Error> {
    D::launch(f, s, grid, [threads as u32, 1, 1], args).map_err(Error::from)
}

/// `count` f32 inputs through one of the probe's functions.
///
/// Upstream: `hip_loop.zig:160  pub fn math`.
pub fn math<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    input: u64,
    out: u64,
    count: u32,
    op: Math,
) -> Result<(), Error> {
    if count == 0 || count > i32::MAX as u32 {
        return Err(Error::Inkling2LoopShape);
    }
    let args = [
        Arg::Ptr(input),
        Arg::Ptr(out),
        Arg::I32(count as i32),
        Arg::I32(op.backing()),
    ];
    let grid = [count.div_ceil(MATH_THREADS as u32), 1, 1];
    go::<D>(&k.math, s, grid, MATH_THREADS, &args)
}

/// One call's messages: `rows` rows, `count` core layers from the first whose
/// query rows qm and kv point at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MessageCall {
    /// the previous pass's last finished block (Mini's B_12, the tiny
    /// checkpoint's B_6), bf16 [rows][hidden]
    pub bank0: u64,
    /// the previous pass's partial block (Mini's P_18, the tiny checkpoint's
    /// P_12), bf16 [rows][hidden]
    pub bank1: u64,
    /// middle_cycle_cross_pass_queries, f32, from row 2 * first:
    /// [2 * count][hidden]
    pub qm: u64,
    /// middle_cycle_cross_pass_kv_queries, likewise
    pub kv: u64,
    /// f32 [count][4][rows][hidden]: each role's rows one contiguous plane
    pub out: u64,
    pub rows: u32,
    pub count: u32,
}

/// The cross-pass messages of `c.count` of `g`'s core layers under HIP-RMS-W32
/// and HIP-RETRIEVE-W32.
///
/// Upstream: `hip_loop.zig:181  pub fn messages`.
pub fn messages<D: Device>(
    k: &Kernels<D>,
    g: Geometry,
    s: D::Stream,
    c: MessageCall,
) -> Result<(), Error> {
    messages_as(k, g, s, Messages::Served, c)
}

/// `messages` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_loop.zig:186  pub fn messagesAs`.
pub fn messages_as<D: Device>(
    k: &Kernels<D>,
    g: Geometry,
    s: D::Stream,
    which: Messages,
    c: MessageCall,
) -> Result<(), Error> {
    if c.rows == 0 || c.rows > MAX_ROWS || c.count == 0 || c.count > g.core_layers {
        return Err(Error::Inkling2LoopShape);
    }
    for p in [c.bank0, c.bank1, c.qm, c.kv, c.out] {
        if p % 16 != 0 {
            return Err(Error::Inkling2LoopAlign);
        }
    }
    let args = [
        Arg::Ptr(c.bank0),
        Arg::Ptr(c.bank1),
        Arg::Ptr(c.qm),
        Arg::Ptr(c.kv),
        Arg::Ptr(c.out),
        Arg::I32(c.rows as i32),
        Arg::F32(query_scale(g.hidden() as usize)),
        Arg::F32(g.eps),
    ];
    let grid = [c.rows, c.count * ROLES, 1];
    go::<D>(
        &k.at(g.width).messages[which.index()],
        s,
        grid,
        MESSAGE_THREADS,
        &args,
    )
}

/// One gate's device tensors (`loop.hip`'s Gate): h may be out, the gate then
/// writes over its own input.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gate {
    /// the raw AR output, f32 [rows][hidden]
    pub h: u64,
    /// its role's message, f32 [rows][hidden]
    pub m: u64,
    /// bf16 [64][2 * hidden], h's half first
    pub down: u64,
    /// bf16 [hidden][64]
    pub forget: u64,
    /// bf16 [hidden][64]
    pub gain: u64,
    /// bf16 [rows][64] scratch between the two launches
    pub zeta: u64,
    /// f32 [rows][hidden]
    pub out: u64,
}

const GATE_BYTES: usize = 56;

fn encode_gates(all: &[Gate; MAX_GATES]) -> Vec<u8> {
    let mut out = Vec::with_capacity(MAX_GATES * GATE_BYTES);
    for x in all {
        for v in [x.h, x.m, x.down, x.forget, x.gain, x.zeta, x.out] {
            hip_device::put_u64(&mut out, v);
        }
    }
    out
}

/// Decodes one `Gate` from its 56 little-endian field bytes.
pub fn gate_from_bytes(b: &[u8]) -> Gate {
    Gate {
        h: hip_device::get_u64(b, 0),
        m: hip_device::get_u64(b, 8),
        down: hip_device::get_u64(b, 16),
        forget: hip_device::get_u64(b, 24),
        gain: hip_device::get_u64(b, 32),
        zeta: hip_device::get_u64(b, 40),
        out: hip_device::get_u64(b, 48),
    }
}

/// Decodes the recorded three-gate array argument.
pub fn gates_from_bytes(b: &[u8]) -> [Gate; MAX_GATES] {
    [0, 1, 2].map(|i| gate_from_bytes(&b[i * GATE_BYTES..][..GATE_BYTES]))
}

/// The message gate of 1 to 3 gates over `rows` rows of `g`'s width: one down
/// launch and one up launch for them all.
///
/// Upstream: `hip_loop.zig:210  pub fn gates`.
pub fn gates<D: Device>(
    k: &Kernels<D>,
    g: Geometry,
    s: D::Stream,
    calls: &[Gate],
    rows: u32,
) -> Result<(), Error> {
    gates_as(k, g, s, Gates::Served, calls, rows)
}

/// `gates` through a contract control's down or up kernel (or the served
/// pair).
///
/// Upstream: `hip_loop.zig:215  pub fn gatesAs`.
pub fn gates_as<D: Device>(
    k: &Kernels<D>,
    g: Geometry,
    s: D::Stream,
    which: Gates,
    calls: &[Gate],
    rows: u32,
) -> Result<(), Error> {
    if calls.is_empty() || calls.len() > MAX_GATES || rows == 0 || rows > MAX_ROWS {
        return Err(Error::Inkling2LoopShape);
    }
    let mut all = [calls[0]; MAX_GATES];
    for (i, x) in calls.iter().enumerate() {
        for v in [x.h, x.m, x.down, x.forget, x.gain, x.zeta, x.out] {
            if v % 16 != 0 {
                return Err(Error::Inkling2LoopAlign);
            }
        }
        all[i] = *x;
    }
    let n = calls.len() as u32;
    let [down, up] = which.halves();
    let set = k.at(g.width);
    let encoded = encode_gates(&all);
    let a = [Arg::Bytes(encoded.clone()), Arg::F32(g.eps)];
    go::<D>(
        &set.gate_down[down],
        s,
        [rows, RANK / DOWN_RANKS, n],
        DOWN_THREADS as u64,
        &a,
    )?;
    let b = [Arg::Bytes(encoded), Arg::I32(rows as i32)];
    let row_groups = rows.div_ceil(UP_ROWS);
    D::launch(
        &set.gate_up[up],
        s,
        [row_groups, g.hidden() / UP_COLS, n],
        [UP_COLS, UP_ROWS, 1],
        &b,
    )
    .map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_device::test_support::{self, Mock};

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    type K = Kernels<Mock>;
    const STREAM: u64 = 32;

    const MINI_GEOM: Geometry = Geometry {
        width: Width::W2304,
        core_layers: 12,
        eps: EPS,
    };
    const TINY_GEOM: Geometry = Geometry {
        width: Width::W256,
        core_layers: 6,
        eps: EPS,
    };

    fn parsed(json: &[u8]) -> config::Text {
        let mut why = config::Why::default();
        config::parse(json, &mut why).expect("fixture parses").text
    }

    fn mocked() -> K {
        test_support::reset();
        let mut sets = Vec::new();
        for w in 0..2u64 {
            let mut messages = [0u64; 6];
            for (i, f) in messages.iter_mut().enumerate() {
                *f = 100 * w + 10 + i as u64;
            }
            let mut gate_down = [0u64; 4];
            for (i, f) in gate_down.iter_mut().enumerate() {
                *f = 100 * w + 20 + i as u64;
            }
            let mut gate_up = [0u64; 3];
            for (i, f) in gate_up.iter_mut().enumerate() {
                *f = 100 * w + 30 + i as u64;
            }
            sets.push(Set {
                messages,
                gate_down,
                gate_up,
            });
        }
        let mut it = sets.into_iter();
        K {
            mod_: 0,
            math: 1,
            sets: [it.next().unwrap(), it.next().unwrap()],
        }
    }

    fn gate(base: u64) -> Gate {
        Gate {
            h: base,
            m: base + 0x100,
            down: base + 0x200,
            forget: base + 0x300,
            gain: base + 0x400,
            zeta: base + 0x500,
            out: base,
        }
    }

    #[test]
    fn inkling2_loop_hip_the_query_scale_and_eps_are_binary32_1_over_48_and_float64_1e_6_narrowed()
    {
        // Upstream hip_loop_test.zig:53
        assert_eq!(
            query_scale(MINI_GEOM.hidden() as usize).to_bits(),
            0x3caaaaab
        );
        assert_eq!(EPS, 1e-6f64 as f32);
    }

    #[test]
    fn inkling2_loop_hip_the_tiny_checkpoints_query_scale_is_binary32_1_over_16_and_its_width_256()
    {
        // Upstream hip_loop_test.zig:58
        assert_eq!(
            query_scale(TINY_GEOM.hidden() as usize).to_bits(),
            0x3d800000
        );
        assert_eq!(TINY_GEOM.hidden(), 256);
        assert_eq!(MAX_HIDDEN, 2304);
    }

    #[test]
    fn inkling2_loop_hip_the_math_probe_launches_256_threads_a_block_and_refuses_an_empty_call() {
        // Upstream hip_loop_test.zig:64
        let kern = mocked();
        math(&kern, STREAM, 0, 0, 1 << 26, Math::Tanh).unwrap();
        math(&kern, STREAM, 0, 0, 257, Math::DeviceRsqrt).unwrap();
        assert_eq!(
            math(&kern, STREAM, 0, 0, 0, Math::Exp),
            Err(Error::Inkling2LoopShape)
        );
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        assert_eq!(ls[0].grid, [1 << 18, 1, 1]);
        assert_eq!(ls[1].grid, [2, 1, 1]);
        assert_eq!([ls[0].block[0], ls[1].block[0]], [256, 256]);
    }

    #[test]
    fn inkling2_loop_hip_messages_launch_a_block_of_64_threads_a_row_and_message_each_control_its_own_kernel()
     {
        // Upstream hip_loop_test.zig:77
        let kern = mocked();
        let c = MessageCall {
            bank0: 0x1000,
            bank1: 0x2000,
            qm: 0x3000,
            kv: 0x4000,
            out: 0x5000,
            rows: 1,
            count: MINI_GEOM.core_layers,
        };
        messages(&kern, MINI_GEOM, STREAM, c).unwrap();
        let mut prompt = c;
        prompt.rows = MAX_ROWS;
        prompt.count = 1;
        messages_as(&kern, MINI_GEOM, STREAM, Messages::SignedZero, prompt).unwrap();
        prompt.rows = 5;
        messages_as(&kern, MINI_GEOM, STREAM, Messages::Rsqrt, prompt).unwrap();
        messages_as(&kern, MINI_GEOM, STREAM, Messages::SerialRho, prompt).unwrap();
        messages_as(&kern, MINI_GEOM, STREAM, Messages::ButterflyDesc, prompt).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 5);
        let which = ls.iter().map(|l| l.function).collect::<Vec<_>>();
        assert_eq!(which, [10, 13, 11, 14, 15]);
        assert_eq!(ls[0].grid, [1, 48, 1]);
        assert_eq!(ls[1].grid, [2048, 4, 1]);
        assert_eq!(ls[2].grid, [5, 4, 1]);
        for l in &ls {
            assert_eq!(l.block[0], 64);
        }
    }

    #[test]
    fn inkling2_loop_hip_messages_refuse_no_rows_more_than_2048_no_or_more_than_12_core_layers_and_misaligned_rows()
     {
        // Upstream hip_loop_test.zig:99
        let kern = mocked();
        let c = MessageCall {
            bank0: 0x1000,
            bank1: 0x2000,
            qm: 0x3000,
            kv: 0x4000,
            out: 0x5000,
            rows: 1,
            count: 1,
        };
        for (rows, count) in [
            (0u32, 1u32),
            (MAX_ROWS + 1, 1),
            (1, 0),
            (1, MINI_GEOM.core_layers + 1),
        ] {
            let mut x = c;
            x.rows = rows;
            x.count = count;
            assert_eq!(
                messages(&kern, MINI_GEOM, STREAM, x),
                Err(Error::Inkling2LoopShape)
            );
        }
        for field in ["bank0", "bank1", "qm", "kv", "out"] {
            let mut x = c;
            match field {
                "bank0" => x.bank0 += 8,
                "bank1" => x.bank1 += 8,
                "qm" => x.qm += 8,
                "kv" => x.kv += 8,
                _ => x.out += 8,
            }
            assert_eq!(
                messages(&kern, MINI_GEOM, STREAM, x),
                Err(Error::Inkling2LoopAlign)
            );
        }
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_loop_hip_gates_launch_down_over_rows_8_rank_groups_gates_then_up_over_4_row_groups_36_gates()
     {
        // Upstream hip_loop_test.zig:122
        let kern = mocked();
        gates(&kern, MINI_GEOM, STREAM, &[gate(0x10000)], 1).unwrap();
        gates_as(
            &kern,
            MINI_GEOM,
            STREAM,
            Gates::Fma,
            &[gate(0x10000), gate(0x20000), gate(0x30000)],
            9,
        )
        .unwrap();
        gates_as(
            &kern,
            MINI_GEOM,
            STREAM,
            Gates::Tanhf,
            &[gate(0x10000), gate(0x20000)],
            MAX_ROWS,
        )
        .unwrap();
        gates_as(
            &kern,
            MINI_GEOM,
            STREAM,
            Gates::UnfusedSq,
            &[gate(0x10000)],
            2,
        )
        .unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 8);
        let which = ls.iter().map(|l| l.function).collect::<Vec<_>>();
        assert_eq!(which, [20, 30, 20, 32, 20, 31, 23, 30]);
        assert_eq!(ls[0].grid, [1, 8, 1]);
        assert_eq!(ls[1].grid, [1, 36, 1]);
        assert_eq!(ls[2].grid, [9, 8, 3]);
        assert_eq!(ls[3].grid, [3, 36, 3]);
        assert_eq!(ls[4].grid, [2048, 8, 2]);
        assert_eq!(ls[5].grid, [512, 36, 2]);
        let blocks = ls.iter().map(|l| l.block[0]).collect::<Vec<_>>();
        assert_eq!(blocks, [256, 64, 256, 64, 256, 64, 256, 64]);
        let rows = ls.iter().map(|l| l.block[1]).collect::<Vec<_>>();
        assert_eq!(rows, [1, 4, 1, 4, 1, 4, 1, 4]);
    }

    #[test]
    fn inkling2_loop_hip_each_gate_control_takes_its_own_down_or_up_kernel_and_the_served_other_half()
     {
        // Upstream hip_loop_test.zig:142
        let kern = mocked();
        for which in [
            Gates::SerialRho,
            Gates::ButterflyDesc,
            Gates::UnfusedSq,
            Gates::Tanhf,
            Gates::Fma,
        ] {
            gates_as(&kern, MINI_GEOM, STREAM, which, &[gate(0x10000)], 1).unwrap();
        }
        let ls = test_support::launches();
        let which = ls.iter().map(|l| l.function).collect::<Vec<_>>();
        assert_eq!(which, [21, 30, 22, 30, 23, 30, 20, 31, 20, 32]);
    }

    #[test]
    fn inkling2_loop_hip_gates_refuse_none_or_more_than_3_no_rows_or_more_than_2048_and_misaligned_tensors()
     {
        // Upstream hip_loop_test.zig:150
        let kern = mocked();
        let g = gate(0x10000);
        assert_eq!(
            gates(&kern, MINI_GEOM, STREAM, &[], 1),
            Err(Error::Inkling2LoopShape)
        );
        assert_eq!(
            gates(&kern, MINI_GEOM, STREAM, &[g, g, g, g], 1),
            Err(Error::Inkling2LoopShape)
        );
        assert_eq!(
            gates(&kern, MINI_GEOM, STREAM, &[g], 0),
            Err(Error::Inkling2LoopShape)
        );
        assert_eq!(
            gates(&kern, MINI_GEOM, STREAM, &[g], MAX_ROWS + 1),
            Err(Error::Inkling2LoopShape)
        );
        for field in ["h", "m", "down", "forget", "gain", "zeta", "out"] {
            let mut x = g;
            match field {
                "h" => x.h += 8,
                "m" => x.m += 8,
                "down" => x.down += 8,
                "forget" => x.forget += 8,
                "gain" => x.gain += 8,
                "zeta" => x.zeta += 8,
                _ => x.out += 8,
            }
            assert_eq!(
                gates(&kern, MINI_GEOM, STREAM, &[g, x], 1),
                Err(Error::Inkling2LoopAlign)
            );
        }
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_loop_hip_width_256_launches_its_own_kernels_and_gate_up_over_its_4_column_blocks() {
        // Upstream hip_loop_test.zig:167
        let kern = mocked();
        let c = MessageCall {
            bank0: 0x1000,
            bank1: 0x2000,
            qm: 0x3000,
            kv: 0x4000,
            out: 0x5000,
            rows: 3,
            count: TINY_GEOM.core_layers,
        };
        messages(&kern, TINY_GEOM, STREAM, c).unwrap();
        messages_as(&kern, TINY_GEOM, STREAM, Messages::ButterflyDesc, c).unwrap();
        gates(
            &kern,
            TINY_GEOM,
            STREAM,
            &[gate(0x10000), gate(0x20000), gate(0x30000)],
            5,
        )
        .unwrap();
        gates_as(
            &kern,
            TINY_GEOM,
            STREAM,
            Gates::UnfusedSq,
            &[gate(0x10000)],
            1,
        )
        .unwrap();
        gates_as(&kern, TINY_GEOM, STREAM, Gates::Tanhf, &[gate(0x10000)], 1).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 8);
        let which = ls.iter().map(|l| l.function).collect::<Vec<_>>();
        assert_eq!(which, [110, 115, 120, 130, 123, 130, 120, 131]);
        assert_eq!(ls[0].grid, [3, 24, 1]);
        assert_eq!(ls[2].grid, [5, 8, 3]);
        assert_eq!(ls[3].grid, [2, 4, 3]);
        assert_eq!(ls[5].grid, [1, 4, 1]);
    }

    #[test]
    fn inkling2_loop_hip_messages_refuse_more_core_layers_than_the_geometry_has_7_at_width_256() {
        // Upstream hip_loop_test.zig:185
        let kern = mocked();
        let c = MessageCall {
            bank0: 0x1000,
            bank1: 0x2000,
            qm: 0x3000,
            kv: 0x4000,
            out: 0x5000,
            rows: 1,
            count: TINY_GEOM.core_layers + 1,
        };
        assert_eq!(
            messages(&kern, TINY_GEOM, STREAM, c),
            Err(Error::Inkling2LoopShape)
        );
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_loop_hip_minis_config_gives_the_2304_kernels_its_12_core_layers_and_its_rms_norm_eps()
     {
        // Upstream hip_loop_test.zig:200
        let text = parsed(MINI);
        let mut why = config::Why::default();
        let g = geometry(&text, &mut why).unwrap();
        assert_eq!(g.width, Width::W2304);
        assert_eq!(g.core_layers, 12);
        assert_eq!(g.eps, EPS);
        assert_eq!(g, MINI_GEOM);
    }

    #[test]
    fn inkling2_loop_hip_a_config_at_hidden_256_with_core_layers_6_to_12_gives_the_256_kernels_6_core_layers_and_its_eps()
     {
        // Upstream hip_loop_test.zig:210
        let mut text = parsed(MINI);
        text.hidden = 256;
        text.loop_.as_mut().unwrap().core_end = 12;
        text.eps = 1e-5;
        let mut why = config::Why::default();
        let g = geometry(&text, &mut why).unwrap();
        assert_eq!(g.width, Width::W256);
        assert_eq!(g.core_layers, 6);
        assert_eq!(g.eps, 1e-5);
    }

    #[test]
    fn inkling2_loop_hip_every_other_hidden_width_is_refused_by_name_naming_it_and_the_2304_and_256_built()
     {
        // Upstream hip_loop_test.zig:222
        let mut text = parsed(MINI);
        for hidden in [512u32, 2048, 4096, 288, 32] {
            text.hidden = hidden;
            let mut why = config::Why::default();
            assert_eq!(geometry(&text, &mut why), Err(Error::UnsupportedLoopHidden));
            assert!(why.text().contains(&format!("hidden_size {hidden} ")));
            assert!(why.text().contains("2304 and 256"));
        }
    }

    #[test]
    fn inkling2_loop_hip_a_gate_rank_other_than_the_kernels_64_is_refused_by_name_naming_both() {
        // Upstream hip_loop_test.zig:234
        let mut text = parsed(MINI);
        text.loop_.as_mut().unwrap().gate_rank = 32;
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Err(Error::UnsupportedLoopGateRank)
        );
        assert!(why.text().contains("gate_rank 32"));
        assert!(why.text().contains("64"));
    }

    #[test]
    fn inkling2_loop_hip_a_checkpoint_without_a_loop_inkling_2_small_is_refused_by_name() {
        // Upstream hip_loop_test.zig:243
        let mut why = config::Why::default();
        let small = parsed(include_bytes!("../tests/fixtures/config.json"));
        assert!(small.loop_.is_none());
        assert_eq!(geometry(&small, &mut why), Err(Error::Inkling2LoopRequired));
        assert!(why.text().contains("loop_config"));
    }
}
