//! Inkling 2's logits on HIP (`zig/kernels/hip/inkling2/logits.hip`): the
//! softcapped unembed, the greedy pick, bf16 rows.
//!
//! Port of `zig/src/families/inkling2/hip_logits.zig` (145 lines).
//!
//! Upstream's kernel-group ordering test (`hip.kernels.Group`) is not ported:
//! the HIP driver/kernel-group enum lives outside this crate slice.

use crate::config;
use crate::hip_dense;
use crate::hip_device::{self, Arg, Device, Ptr};

/// Most rows a call takes: the CUDA engine's 128-row shared round
/// (`loop_engine.zig`'s round_rows).
pub const MAX_ROWS: u32 = 128;
/// The unembed's blocks, as `inkling2_dense` lays HIP-DOT-Q4's quads: 64 logit
/// columns and 16 rows a block of 256.
pub const THREADS: u32 = hip_dense::THREADS;
pub const BLOCK_COLUMNS: u32 = hip_dense::BLOCK_COLUMNS;
pub const GROUP_ROWS: u32 = hip_dense::GROUP_ROWS;
/// The greedy pick's block, one a row, and the bf16 rows' block, one value a
/// thread.
pub const PICK_THREADS: u32 = 1024;
pub const BF16_THREADS: u32 = 256;

/// The logits modules' refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedDenseDepth,
    UnsupportedLogitsCap,
    Inkling2LogitsShape,
    Inkling2LogitsAlign,
    BuiltWithoutKernels,
    HipFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedDenseDepth => "UnsupportedDenseDepth",
            Error::UnsupportedLogitsCap => "UnsupportedLogitsCap",
            Error::Inkling2LogitsShape => "Inkling2LogitsShape",
            Error::Inkling2LogitsAlign => "Inkling2LogitsAlign",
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

/// The Zig `{d}` spelling of an f32 (lowercase `nan`/`inf`).
fn zig_f32(x: f32) -> String {
    if x.is_nan() {
        "nan".to_string()
    } else if x.is_infinite() {
        if x.is_sign_negative() {
            "-inf".to_string()
        } else {
            "inf".to_string()
        }
    } else {
        format!("{x}")
    }
}

/// A checkpoint's logits as the launches serve them: the unembed's depth, real
/// columns and cap, from its config.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub hidden: u32,
    pub vocab: u32,
    pub unpadded: u32,
    pub cap: f32,
}

/// A checkpoint's logits geometry from its parsed text config, refusing by
/// name, `why` set, what the kernels lack.
///
/// Upstream: `hip_logits.zig:21  pub fn geometry`.
pub fn geometry(t: &config::Text, why: &mut config::Why) -> Result<Geometry, Error> {
    // the unembed's depth is hidden_size, which HIP-DOT-Q4 takes in whole rounds
    hip_dense::geometry(t, why).map_err(|_| Error::UnsupportedDenseDepth)?;
    if !cap_served(t.logit_cap) {
        why.set(format!(
            "final_logit_softcapping {} is not a positive finite number: HIP-SOFTCAP-Z divides each logit by it",
            zig_f32(t.logit_cap)
        ));
        return Err(Error::UnsupportedLogitsCap);
    }
    Ok(Geometry {
        hidden: t.hidden,
        vocab: t.vocab,
        unpadded: t.unpadded_vocab,
        cap: t.logit_cap,
    })
}

fn cap_served(cap: f32) -> bool {
    cap.is_finite() && cap > 0.0
}

/// The unembed's launch: the served kernel, or a control (device tanhf, cap
/// before the round, x * (1 / cap), W32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    Served,
    Tanhf,
    CapFirst,
    Recip,
    W32,
}

impl Plant {
    pub const ALL: [Plant; 5] = [
        Plant::Served,
        Plant::Tanhf,
        Plant::CapFirst,
        Plant::Recip,
        Plant::W32,
    ];
    pub fn index(self) -> usize {
        match self {
            Plant::Served => 0,
            Plant::Tanhf => 1,
            Plant::CapFirst => 2,
            Plant::Recip => 3,
            Plant::W32 => 4,
        }
    }
}

/// The greedy pick's launch: HIP-TOP1, or a control (ties to the higher id, NaN
/// never first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickPlant {
    Served,
    HighId,
    NanLast,
}

impl PickPlant {
    pub const ALL: [PickPlant; 3] = [PickPlant::Served, PickPlant::HighId, PickPlant::NanLast];
    pub fn index(self) -> usize {
        match self {
            PickPlant::Served => 0,
            PickPlant::HighId => 1,
            PickPlant::NanLast => 2,
        }
    }
}

/// The bf16 rows' launch: round to nearest even, or the control that truncates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsPlant {
    Served,
    Truncate,
}

impl RowsPlant {
    pub const ALL: [RowsPlant; 2] = [RowsPlant::Served, RowsPlant::Truncate];
    pub fn index(self) -> usize {
        match self {
            RowsPlant::Served => 0,
            RowsPlant::Truncate => 1,
        }
    }
}

/// Upstream: `hip_logits.zig:41  const names`.
pub const NAMES: [&str; 10] = [
    "tf_ink2_logits",
    "tf_ink2_logits_ctl_tanhf",
    "tf_ink2_logits_ctl_cap_first",
    "tf_ink2_logits_ctl_recip",
    "tf_ink2_logits_ctl_w32",
    "tf_ink2_top1",
    "tf_ink2_top1_ctl_high_id",
    "tf_ink2_top1_ctl_nan_last",
    "tf_ink2_tobf",
    "tf_ink2_tobf_ctl_truncate",
];
const PICK_FIRST: usize = Plant::ALL.len();
const ROWS_FIRST: usize = PICK_FIRST + PickPlant::ALL.len();

/// The `inkling2_logits` image's launches: each kernel, then its controls.
pub struct Kernels<D: Device> {
    pub mod_: D::Module,
    pub fns: [D::Function; 10],
}

impl<D: Device> Kernels<D> {
    /// Upstream: `hip_logits.zig:53  pub fn load`.
    pub fn load(ctx: &D::Context, image: &[u8]) -> Result<Kernels<D>, Error> {
        if image.is_empty() {
            return Err(Error::BuiltWithoutKernels);
        }
        let mod_ = D::load(ctx, image)?;
        let mut fns: [Option<D::Function>; 10] = [None; 10];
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

/// One unembed: x bf16 [head0 + rows][k], w bf16 [n][k], out f32 [rows][n];
/// logit (r, c) caps x[head0 + r] . w[c].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Call {
    pub x: Ptr,
    pub head0: u32,
    pub rows: u32,
    pub w: Ptr,
    pub n: u32,
    pub k: u32,
    pub cap: f32,
    pub out: Ptr,
}

impl Call {
    /// The upstream default `head0 = 0`.
    pub fn new(x: Ptr, rows: u32, w: Ptr, n: u32, k: u32, cap: f32, out: Ptr) -> Call {
        Call {
            x,
            head0: 0,
            rows,
            w,
            n,
            k,
            cap,
            out,
        }
    }
}

/// Each row's logits under HIP-DOT-Q4 and HIP-SOFTCAP-Z: ztanh(bf16(dot) /
/// cap) * cap, stored in f32.
///
/// Upstream: `hip_logits.zig:72  pub fn logits`.
pub fn logits<D: Device>(k: &Kernels<D>, s: D::Stream, c: Call) -> Result<(), Error> {
    logits_as(k, s, Plant::Served, c)
}

/// `logits` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_logits.zig:77  pub fn logitsAs`.
pub fn logits_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: Plant,
    c: Call,
) -> Result<(), Error> {
    if c.k == 0 || c.k % hip_dense::DEPTH_STEP != 0 || c.k > i32::MAX as u32 {
        return Err(Error::UnsupportedDenseDepth);
    }
    if !cap_served(c.cap) {
        return Err(Error::UnsupportedLogitsCap);
    }
    if c.rows == 0 || c.rows > MAX_ROWS || c.n == 0 || c.n > i32::MAX as u32 {
        return Err(Error::Inkling2LogitsShape);
    }
    // x and w load 16 bytes at a time
    if c.x % 16 != 0 || c.w % 16 != 0 || c.out % 4 != 0 {
        return Err(Error::Inkling2LogitsAlign);
    }
    let shifted_x = c.x + u64::from(c.head0) * u64::from(c.k) * 2;
    let args = [
        Arg::Ptr(shifted_x),
        Arg::Ptr(c.w),
        Arg::Ptr(c.out),
        Arg::I32(c.n as i32),
        Arg::I32(c.rows as i32),
        Arg::I32(c.k as i32),
        Arg::F32(c.cap),
    ];
    let grid = [c.n.div_ceil(BLOCK_COLUMNS), c.rows.div_ceil(GROUP_ROWS), 1];
    D::launch(&k.fns[which.index()], s, grid, [THREADS, 1, 1], &args).map_err(Error::from)
}

/// A greedy pick a row of x f32 [rows][stride], over its first n columns:
/// id i32 gets base + pick, val f32 its logit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pick {
    pub x: Ptr,
    pub stride: u32,
    pub n: u32,
    pub rows: u32,
    pub base: u32,
    pub val: Ptr,
    pub id: Ptr,
}

impl Pick {
    pub fn new(x: Ptr, stride: u32, n: u32, rows: u32, val: Ptr, id: Ptr) -> Pick {
        Pick {
            x,
            stride,
            n,
            rows,
            base: 0,
            val,
            id,
        }
    }
}

/// Each row's HIP-TOP1 pick: a NaN first, then the larger value, then the
/// lower id.
///
/// Upstream: `hip_logits.zig:98  pub fn top1`.
pub fn top1<D: Device>(k: &Kernels<D>, s: D::Stream, p: Pick) -> Result<(), Error> {
    top1_as(k, s, PickPlant::Served, p)
}

/// `top1` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_logits.zig:103  pub fn top1As`.
pub fn top1_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: PickPlant,
    p: Pick,
) -> Result<(), Error> {
    if p.rows == 0 || p.rows > MAX_ROWS || p.n == 0 || p.n > p.stride || p.stride > i32::MAX as u32
    {
        return Err(Error::Inkling2LogitsShape);
    }
    // the last column's id
    if u64::from(p.base) + u64::from(p.n) - 1 > i32::MAX as u64 {
        return Err(Error::Inkling2LogitsShape);
    }
    if p.x % 4 != 0 || p.val % 4 != 0 || p.id % 4 != 0 {
        return Err(Error::Inkling2LogitsAlign);
    }
    let args = [
        Arg::Ptr(p.x),
        Arg::I32(p.stride as i32),
        Arg::I32(p.n as i32),
        Arg::I32(p.base as i32),
        Arg::Ptr(p.val),
        Arg::Ptr(p.id),
    ];
    D::launch(
        &k.fns[PICK_FIRST + which.index()],
        s,
        [p.rows, 1, 1],
        [PICK_THREADS, 1, 1],
        &args,
    )
    .map_err(Error::from)
}

/// fp32 logits rows as the drawer's bf16 rows: x f32 [rows][stride] to out
/// [rows][out_stride] from col0, width columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16Rows {
    pub x: Ptr,
    pub stride: u32,
    pub n: u32,
    pub rows: u32,
    pub out: Ptr,
    pub out_stride: u32,
    pub col0: u32,
    pub width: u32,
}

impl Bf16Rows {
    pub fn new(
        x: Ptr,
        stride: u32,
        n: u32,
        rows: u32,
        out: Ptr,
        out_stride: u32,
        width: u32,
    ) -> Bf16Rows {
        Bf16Rows {
            x,
            stride,
            n,
            rows,
            out,
            out_stride,
            col0: 0,
            width,
        }
    }
}

/// Each row's first n logits rounded to nearest even (NaN to 0x7fc0), the rest
/// of its width -inf.
///
/// Upstream: `hip_logits.zig:121  pub fn tobf`.
pub fn tobf<D: Device>(k: &Kernels<D>, s: D::Stream, r: Bf16Rows) -> Result<(), Error> {
    tobf_as(k, s, RowsPlant::Served, r)
}

/// `tobf` through a contract control's kernel (or the served one).
///
/// Upstream: `hip_logits.zig:126  pub fn tobfAs`.
pub fn tobf_as<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    which: RowsPlant,
    r: Bf16Rows,
) -> Result<(), Error> {
    let end = u64::from(r.col0) + u64::from(r.width);
    if r.rows == 0
        || r.rows > MAX_ROWS
        || r.width == 0
        || r.n > r.width
        || r.n > r.stride
        || end > u64::from(r.out_stride)
    {
        return Err(Error::Inkling2LogitsShape);
    }
    if r.stride > i32::MAX as u32 || r.out_stride > i32::MAX as u32 {
        return Err(Error::Inkling2LogitsShape);
    }
    if r.x % 4 != 0 || r.out % 2 != 0 {
        return Err(Error::Inkling2LogitsAlign);
    }
    let args = [
        Arg::Ptr(r.x),
        Arg::I32(r.stride as i32),
        Arg::I32(r.n as i32),
        Arg::Ptr(r.out),
        Arg::I32(r.out_stride as i32),
        Arg::I32(r.col0 as i32),
        Arg::I32(r.width as i32),
    ];
    let grid = [r.width.div_ceil(BF16_THREADS), r.rows, 1];
    D::launch(
        &k.fns[ROWS_FIRST + which.index()],
        s,
        grid,
        [BF16_THREADS, 1, 1],
        &args,
    )
    .map_err(Error::from)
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
        let mut fns = [0u64; 10];
        for (i, f) in fns.iter_mut().enumerate() {
            *f = 10 + i as u64;
        }
        K { mod_: 0, fns }
    }

    #[test]
    fn inkling2_logits_hip_minis_config_gives_an_unembed_of_200058_real_columns_over_hidden_2304_capped_at_30()
     {
        // Upstream hip_logits_test.zig:63
        let text = parsed(MINI);
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Ok(Geometry {
                hidden: 2304,
                vocab: 201024,
                unpadded: 200058,
                cap: 30.0
            })
        );
    }

    #[test]
    fn inkling2_logits_hip_tiny_inkling2_minis_config_gives_200058_real_columns_over_hidden_256_capped_at_30()
     {
        // Upstream hip_logits_test.zig:69
        let text = parsed(TINY_MINI);
        let mut why = config::Why::default();
        assert_eq!(
            geometry(&text, &mut why),
            Ok(Geometry {
                hidden: 256,
                vocab: 201024,
                unpadded: 200058,
                cap: 30.0
            })
        );
    }

    #[test]
    fn inkling2_logits_hip_a_cap_that_is_nan_infinite_zero_or_negative_is_refused_by_name_naming_the_field_and_its_value()
     {
        // Upstream hip_logits_test.zig:75
        let mut text = parsed(TINY_MINI);
        let caps = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, -30.0];
        let said = [
            "softcapping nan ",
            "softcapping inf ",
            "softcapping -inf ",
            "softcapping 0 ",
            "softcapping -0 ",
            "softcapping -30 ",
        ];
        for (cap, part) in caps.into_iter().zip(said) {
            text.logit_cap = cap;
            let mut why = config::Why::default();
            assert_eq!(geometry(&text, &mut why), Err(Error::UnsupportedLogitsCap));
            has(&why, "final_logit_softcapping ");
            has(&why, part);
            has(&why, "HIP-SOFTCAP-Z");
        }
        for cap in [1.0f32, 50.0, f32::from_bits(512)] {
            // 2^-140: a positive subnormal
            text.logit_cap = cap;
            let mut why = config::Why::default();
            assert_eq!(geometry(&text, &mut why).unwrap().cap, cap);
        }
    }

    #[test]
    fn inkling2_logits_hip_a_hidden_size_that_is_not_a_multiple_of_128_is_refused_by_the_dense_projections_depth_refusal()
     {
        // Upstream hip_logits_test.zig:94
        let mut text = parsed(MINI);
        for hidden in [2300u32, 100] {
            text.hidden = hidden;
            let mut why = config::Why::default();
            assert_eq!(geometry(&text, &mut why), Err(Error::UnsupportedDenseDepth));
            has(&why, &format!("hidden_size {hidden} "));
            has(&why, "multiple of 128");
        }
    }

    #[test]
    fn inkling2_logits_hip_config_zig_already_refuses_an_unpadded_vocab_size_past_vocab_size_by_name()
     {
        // Upstream hip_logits_test.zig:106
        let base = std::str::from_utf8(TINY_MINI).unwrap();
        let from = "\"unpadded_vocab_size\": 200058";
        assert_eq!(base.matches(from).count(), 1);
        let json = base.replace(from, "\"unpadded_vocab_size\": 201025");
        let mut why = config::Why::default();
        assert!(matches!(
            config::parse(json.as_bytes(), &mut why),
            Err(config::Error::Layout)
        ));
        assert_eq!(
            why.text(),
            "unpadded_vocab_size 201025 is past vocab_size 201024"
        );
    }

    #[test]
    fn inkling2_logits_hip_an_unembed_launches_64_columns_a_block_and_16_rows_a_group_x_moved_past_head0s_rows()
     {
        // Upstream hip_logits_test.zig:117
        let kern = mocked();
        let c = Call::new(0x10000, 1, 0x2000000, 200058, 2304, 30.0, 0x8000000);
        logits(&kern, STREAM, c).unwrap();
        let mut at = c;
        at.head0 = 3;
        at.rows = 16;
        logits(&kern, STREAM, at).unwrap();
        at.rows = 17;
        logits(&kern, STREAM, at).unwrap();
        at.rows = MAX_ROWS;
        at.k = 256;
        logits(&kern, STREAM, at).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 4);
        assert_eq!(ls[0].grid, [3126, 1, 1]);
        assert_eq!(ls[1].grid, [3126, 1, 1]);
        assert_eq!(ls[2].grid, [3126, 2, 1]);
        assert_eq!(ls[3].grid, [3126, 8, 1]);
        for l in &ls {
            assert_eq!(l.block, [THREADS, 1, 1]);
        }
        assert_eq!(
            ls[0].args,
            vec![
                Arg::Ptr(0x10000),
                Arg::Ptr(0x2000000),
                Arg::Ptr(0x8000000),
                Arg::I32(200058),
                Arg::I32(1),
                Arg::I32(2304),
                Arg::F32(30.0),
            ]
        );
        assert_eq!(ls[1].args[0], Arg::Ptr(0x10000 + 3 * 2304 * 2));
        assert_eq!(ls[2].args[4], Arg::I32(17));
        assert_eq!(ls[3].args[0], Arg::Ptr(0x10000 + 3 * 256 * 2));
        assert_eq!(ls[3].args[5], Arg::I32(256));
    }

    #[test]
    fn inkling2_logits_hip_each_control_launches_its_own_kernel_the_unembeds_0_to_4_the_picks_5_to_7_the_rows_8_and_9()
     {
        // Upstream hip_logits_test.zig:146
        let mut kern = mocked();
        let c = Call::new(0x10000, 4, 0x2000000, 300, 256, 30.0, 0x8000000);
        for p in Plant::ALL {
            logits_as(&kern, STREAM, p, c).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 5);
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 10 + i as u64);
        }
        kern = mocked();
        let p = Pick::new(0x10000, 300, 300, 4, 0x20000, 0x30000);
        for w in PickPlant::ALL {
            top1_as(&kern, STREAM, w, p).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 3);
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 15 + i as u64);
        }
        kern = mocked();
        let b = Bf16Rows::new(0x10000, 300, 300, 4, 0x20000, 320, 320);
        for w in RowsPlant::ALL {
            tobf_as(&kern, STREAM, w, b).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        for (i, l) in ls.iter().enumerate() {
            assert_eq!(l.function, 18 + i as u64);
        }
    }

    #[test]
    fn inkling2_logits_hip_an_unembed_with_no_rows_or_more_than_128_or_no_columns_is_refused_by_shape()
     {
        // Upstream hip_logits_test.zig:166
        let kern = mocked();
        let c = Call::new(0x10000, 1, 0x2000000, 200058, 2304, 30.0, 0x8000000);
        for rows in [0u32, MAX_ROWS + 1] {
            let mut x = c;
            x.rows = rows;
            assert_eq!(logits(&kern, STREAM, x), Err(Error::Inkling2LogitsShape));
        }
        let mut x = c;
        x.n = 0;
        assert_eq!(logits(&kern, STREAM, x), Err(Error::Inkling2LogitsShape));
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_logits_hip_an_unembed_depth_of_0_or_not_a_multiple_of_128_is_refused_as_the_dense_projections_refuse_it()
     {
        // Upstream hip_logits_test.zig:182
        let kern = mocked();
        for depth in [0u32, 127, 300, 2304 + 64] {
            let c = Call::new(0x10000, 1, 0x2000000, 200058, depth, 30.0, 0x8000000);
            assert_eq!(logits(&kern, STREAM, c), Err(Error::UnsupportedDenseDepth));
        }
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_logits_hip_an_unembed_cap_that_is_nan_infinite_zero_or_negative_is_refused_at_launch_too()
     {
        // Upstream hip_logits_test.zig:193
        let kern = mocked();
        for cap in [f32::NAN, f32::INFINITY, 0.0, -0.0, -1.0] {
            let c = Call::new(0x10000, 1, 0x2000000, 200058, 2304, cap, 0x8000000);
            assert_eq!(logits(&kern, STREAM, c), Err(Error::UnsupportedLogitsCap));
        }
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_logits_hip_an_unembed_x_or_w_base_off_16_bytes_or_an_out_base_off_4_is_refused() {
        // Upstream hip_logits_test.zig:204
        let kern = mocked();
        let c = Call::new(0x10000, 1, 0x2000000, 200058, 2304, 30.0, 0x8000000);
        for (field, off) in [(0, 8u64), (1, 8), (2, 2)] {
            let mut x = c;
            match field {
                0 => x.x += off,
                1 => x.w += off,
                _ => x.out += off,
            }
            assert_eq!(logits(&kern, STREAM, x), Err(Error::Inkling2LogitsAlign));
        }
        let mut ok = c;
        ok.out += 4;
        logits(&kern, STREAM, ok).unwrap();
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_logits_hip_a_greedy_pick_launches_one_1024_thread_block_a_row_with_its_stride_columns_and_base()
     {
        // Upstream hip_logits_test.zig:224
        let kern = mocked();
        top1(
            &kern,
            STREAM,
            Pick::new(0x10000, 200058, 200058, 1, 0x20000, 0x30000),
        )
        .unwrap();
        let mut big = Pick::new(0x10000, 200122, 200058, MAX_ROWS, 0x20000, 0x30000);
        big.base = 5;
        top1(&kern, STREAM, big).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        assert_eq!(ls[0].grid, [1, 1, 1]);
        assert_eq!(ls[1].grid, [128, 1, 1]);
        for l in &ls {
            assert_eq!(l.block, [PICK_THREADS, 1, 1]);
        }
        assert_eq!(
            ls[0].args,
            vec![
                Arg::Ptr(0x10000),
                Arg::I32(200058),
                Arg::I32(200058),
                Arg::I32(0),
                Arg::Ptr(0x20000),
                Arg::Ptr(0x30000),
            ]
        );
        assert_eq!(
            ls[1].args,
            vec![
                Arg::Ptr(0x10000),
                Arg::I32(200122),
                Arg::I32(200058),
                Arg::I32(5),
                Arg::Ptr(0x20000),
                Arg::Ptr(0x30000),
            ]
        );
    }

    #[test]
    fn inkling2_logits_hip_a_greedy_pick_with_no_rows_or_past_128_no_columns_or_more_than_its_stride_or_ids_past_i32_is_refused()
     {
        // Upstream hip_logits_test.zig:238
        let kern = mocked();
        let p = Pick::new(0x10000, 200058, 200058, 1, 0x20000, 0x30000);
        let mut bad = [p; 5];
        bad[0].rows = 0;
        bad[1].rows = MAX_ROWS + 1;
        bad[2].n = 0;
        bad[3].stride = 200057;
        bad[4].base = i32::MAX as u32 - 200056;
        for x in bad {
            assert_eq!(top1(&kern, STREAM, x), Err(Error::Inkling2LogitsShape));
        }
        for field in [0u8, 1, 2] {
            let mut x = p;
            match field {
                0 => x.x += 2,
                1 => x.val += 2,
                _ => x.id += 2,
            }
            assert_eq!(top1(&kern, STREAM, x), Err(Error::Inkling2LogitsAlign));
        }
        assert_eq!(test_support::count(), 0);
        let mut last = p;
        last.base = i32::MAX as u32 - 200057;
        top1(&kern, STREAM, last).unwrap();
        assert_eq!(test_support::count(), 1);
    }

    #[test]
    fn inkling2_logits_hip_bf16_rows_launch_256_columns_of_their_width_a_block_and_a_row_a_grid_line()
     {
        // Upstream hip_logits_test.zig:266
        let kern = mocked();
        tobf(
            &kern,
            STREAM,
            Bf16Rows::new(0x10000, 200058, 200058, 1, 0x20000, 200058, 200058),
        )
        .unwrap();
        let mut b = Bf16Rows::new(0x10000, 200058, 200058, 16, 0x20000, 201040, 201024);
        b.col0 = 16;
        tobf(&kern, STREAM, b).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls.len(), 2);
        assert_eq!(ls[0].grid, [782, 1, 1]);
        assert_eq!(ls[1].grid, [786, 16, 1]);
        for l in &ls {
            assert_eq!(l.block, [BF16_THREADS, 1, 1]);
        }
        assert_eq!(
            ls[0].args,
            vec![
                Arg::Ptr(0x10000),
                Arg::I32(200058),
                Arg::I32(200058),
                Arg::Ptr(0x20000),
                Arg::I32(200058),
                Arg::I32(0),
                Arg::I32(200058),
            ]
        );
        assert_eq!(
            ls[1].args,
            vec![
                Arg::Ptr(0x10000),
                Arg::I32(200058),
                Arg::I32(200058),
                Arg::Ptr(0x20000),
                Arg::I32(201040),
                Arg::I32(16),
                Arg::I32(201024),
            ]
        );
    }

    #[test]
    fn inkling2_logits_hip_bf16_rows_with_no_rows_or_past_128_no_width_more_columns_than_the_width_or_stride_or_past_the_out_row_are_refused()
     {
        // Upstream hip_logits_test.zig:280
        let kern = mocked();
        let b = Bf16Rows::new(0x10000, 200058, 200058, 1, 0x20000, 201024, 201024);
        let mut bad = [b; 6];
        bad[0].rows = 0;
        bad[1].rows = MAX_ROWS + 1;
        bad[2].width = 0;
        bad[2].n = 0;
        bad[3].n = 201025;
        bad[4].stride = 200057;
        bad[5].col0 = 1;
        for x in bad {
            assert_eq!(tobf(&kern, STREAM, x), Err(Error::Inkling2LogitsShape));
        }
        let mut x = b;
        x.x += 2;
        assert_eq!(tobf(&kern, STREAM, x), Err(Error::Inkling2LogitsAlign));
        x = b;
        x.out += 1;
        assert_eq!(tobf(&kern, STREAM, x), Err(Error::Inkling2LogitsAlign));
        assert_eq!(test_support::count(), 0);
        x = b;
        x.n = 0;
        tobf(&kern, STREAM, x).unwrap();
        assert_eq!(test_support::count(), 1);
    }
}
