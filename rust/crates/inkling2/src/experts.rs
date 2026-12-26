//! Inkling 2's routed experts on core exl3_experts: core's item plan,
//! grouped kernels and softcapped epilogue.
//!
//! Port of `zig/src/families/inkling2/experts.zig` (127 lines). The host
//! geometry, scratch layout, item plan and the pre-launch refusals are
//! ported. The CUDA `Kernels` handles and `run`'s launches stay a documented
//! GPU/runtime gap; [`validate_call`] mirrors the checks `run` makes before
//! any launch.

/// The two SwiGLU softcaps (config.json mlp_gate_softcap, mlp_up_softcap)
/// (upstream `experts.zig:10  pub const Caps`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Caps {
    pub gate: f32,
    pub up: f32,
}

/// The least and most half-bit widths (k2) among a layer's expert tensors, as
/// the loader read them (upstream `experts.zig:13  pub const Bits`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bits {
    pub lo: u32,
    pub hi: u32,
}

/// Calls of at least this many rows take 32-member items on core's wide
/// kernel (64 columns a block) (upstream `experts.zig:16  pub const wide_from`).
pub const WIDE_FROM: usize = 512;

/// Why an expert call was refused on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExperts,
    BadExpertBits,
    TileNotBuilt,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExperts => "BadExperts",
            Error::BadExpertBits => "BadExpertBits",
            Error::TileNotBuilt => "TileNotBuilt",
        })
    }
}

impl std::error::Error for Error {}

/// core exl3.zig's three codebooks (upstream `exl3.zig:21  pub const Codebook`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codebook {
    Inst3,
    Mcg,
    Mul1,
}

/// The host-visible fields of core exl3_experts.Layer
/// (upstream `cuda/exl3_experts.zig:20  pub const Layer`). Device pointers
/// are omitted: the load path and kernel launches are the CUDA gap.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub experts: usize,
    pub dims: usize,
    pub width: usize,
    pub codebook: Codebook,
    pub gu_stride: usize,
}

impl Default for Layer {
    fn default() -> Self {
        Layer {
            experts: 0,
            dims: 0,
            width: 0,
            codebook: Codebook::Inst3,
            gu_stride: 0,
        }
    }
}

/// Core's scratch pointers (`cuda/exl3_experts.zig:69  pub const Scratch`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub xg: u64,
    pub xu: u64,
    pub xd: u64,
    pub z: u64,
    pub y: u64,
    pub ids: u64,
    pub count: u64,
    pub members: u64,
    pub rows: usize,
    pub slots: usize,
}

fn align256(n: usize) -> usize {
    n.div_ceil(256) * 256
}

/// What one projection launches (`cuda/exl3_experts.zig:60  pub fn plan`):
/// the 8-tile 4-warp K splits, shape-fixed; n % 128 required.
///
/// # Errors
/// [`Error::TileNotBuilt`] when no candidate split divides K.
pub fn plan(k: usize, n: usize, gateup: bool) -> Result<u32, Error> {
    let cands = [if gateup { 4usize } else { 1 }, 2, 1];
    for sk in cands {
        if k % (16 * sk * 4) == 0 && n % 128 == 0 {
            return Ok(sk as u32);
        }
    }
    Err(Error::TileNotBuilt)
}

fn layout_bytes(l: &Layer, rows: usize, slots: usize, y_pair: usize) -> Result<usize, Error> {
    let g_sk = plan(l.dims, l.width, true)? as usize;
    let d_sk = plan(l.width, l.dims, false)? as usize;
    let p = rows * slots;
    let maxu = p.min(l.experts);
    Ok(align256(p * l.dims * 2)
        + align256(p * l.dims * 2)
        + align256(p * l.width * 2)
        + align256((2 * g_sk * l.width).max(d_sk * l.dims) * p * 4)
        + align256(p * y_pair)
        + align256(maxu * 4)
        + 256
        + align256(maxu * rows * 4))
}

/// Core's scratch size (`cuda/exl3_experts.zig:83  pub fn scratchBytes`).
///
/// # Errors
/// [`Error::TileNotBuilt`] for shapes without a tile plan.
pub fn core_scratch_bytes(l: &Layer, rows: usize, slots: usize) -> Result<usize, Error> {
    layout_bytes(l, rows, slots, l.dims * 4)
}

/// The decode item plan's scratch: `scratchBytes` without y
/// (`cuda/exl3_experts.zig:88  pub fn fusedBytes`).
///
/// # Errors
/// [`Error::TileNotBuilt`] for shapes without a tile plan.
pub fn fused_bytes(l: &Layer, rows: usize, slots: usize) -> Result<usize, Error> {
    layout_bytes(l, rows, slots, 0)
}

/// Core's scratch layout (`cuda/exl3_experts.zig:96  pub fn scratch`).
///
/// # Errors
/// [`Error::TileNotBuilt`] for shapes without a tile plan.
pub fn core_scratch(base: u64, l: &Layer, rows: usize, slots: usize) -> Result<Scratch, Error> {
    let p = rows * slots;
    let g_sk = plan(l.dims, l.width, true)? as usize;
    let d_sk = plan(l.width, l.dims, false)? as usize;
    let maxu = p.min(l.experts);
    let mut at = base;
    let mut take = |bytes: usize| {
        let r = at;
        at += align256(bytes) as u64;
        r
    };
    let xg = take(p * l.dims * 2);
    let xu = take(p * l.dims * 2);
    let xd = take(p * l.width * 2);
    let z = take((2 * g_sk * l.width).max(d_sk * l.dims) * p * 4);
    let y = take(p * l.dims * 4);
    let ids = take(maxu * 4);
    let count = take(4);
    let members = take(maxu * rows * 4);
    Ok(Scratch {
        xg,
        xu,
        xd,
        z,
        y,
        ids,
        count,
        members,
        rows,
        slots,
    })
}

/// The plan's buffers past core's scratch: members, items, counts, then the
/// wide plan's rank and hist (upstream `experts.zig:39  fn planSizes`).
///
/// `grouped.small` is `cuda/grouped.zig:12  pub const SMALL = 1024`, and
/// `maxItems` is `cuda/grouped.zig:16`.
fn plan_sizes(l: &Layer, rows: usize, slots: usize) -> [usize; 5] {
    let p = rows * slots;
    let hist = if p > 1024 {
        p.div_ceil(1024) * (l.experts + 1)
    } else {
        1
    };
    let max_items = p.min(l.experts + 1) + p / 16;
    [p * 4, max_items * 12, 8, p * 4, hist * 4]
}

/// Core's scratch, then the item plan (upstream `experts.zig:49  pub fn scratchBytes`).
///
/// # Errors
/// [`Error::TileNotBuilt`] for shapes without a tile plan.
pub fn scratch_bytes(l: &Layer, rows: usize, slots: usize) -> Result<usize, Error> {
    let mut n = core_scratch_bytes(l, rows, slots)?;
    for b in plan_sizes(l, rows, slots) {
        n += align256(b);
    }
    Ok(n)
}

/// A `cuda/grouped.zig:18  pub const Plan`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub members: u64,
    pub items: u64,
    pub counts: u64,
    pub rank: u64,
    pub hist: u64,
}

/// Where the plan sits in scratch laid out by `core_scratch` over
/// `scratch_bytes` (upstream `experts.zig:57  fn planAt`).
#[must_use]
pub fn plan_at(l: &Layer, sc: Scratch) -> Plan {
    let mut at = sc.members
        + align256((sc.rows * sc.slots).min(l.experts) * sc.rows * 4) as u64;
    let mut ptr = [0u64; 5];
    for (q, b) in ptr.iter_mut().zip(plan_sizes(l, sc.rows, sc.slots)) {
        *q = at;
        at += align256(b) as u64;
    }
    Plan {
        members: ptr[0],
        items: ptr[1],
        counts: ptr[2],
        rank: ptr[3],
        hist: ptr[4],
    }
}

/// The host result of validating an expert call before any launch
/// (`experts.zig:70  pub fn run`).
#[derive(Clone, Debug, PartialEq)]
pub struct RunSpec {
    pub layer: Layer,
    pub act_mode: i32,
    pub caps: [f32; 2],
    pub plan: Plan,
    pub tile: usize,
    pub reject_invalid: bool,
}

/// `exl3_experts.Experts.runWith`'s host checks: rows, scratch, expert
/// geometry and half-bit widths, with the softcaps as act_mode 3
/// (upstream `experts.zig:70-75`).
///
/// # Errors
/// [`Error::BadExpertBits`] for widths outside core's 2..=16 halves,
/// [`Error::BadExperts`] for calls or layers the kernels do not take.
pub fn validate_call(
    l: &Layer,
    caps: Caps,
    bits: Bits,
    rows: usize,
    sc: Scratch,
) -> Result<RunSpec, Error> {
    if rows < 1 || rows > sc.rows || sc.slots < 1 || sc.slots > 32 {
        return Err(Error::BadExperts);
    }
    if l.experts < 1 || l.experts > 512 || l.codebook != Codebook::Mul1 || l.gu_stride != 0 {
        return Err(Error::BadExperts);
    }
    if bits.lo < 2 || bits.hi > 16 || bits.lo > bits.hi {
        return Err(Error::BadExpertBits);
    }
    let mut c = l.clone();
    let tile = if rows >= WIDE_FROM { 32 } else { 16 };
    Ok(RunSpec {
        layer: std::mem::take(&mut c),
        act_mode: 3,
        caps: [caps.gate, caps.up],
        plan: plan_at(l, sc),
        tile,
        reject_invalid: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer() -> Layer {
        Layer {
            experts: 384,
            dims: 4608,
            width: 1152,
            codebook: Codebook::Mul1,
            gu_stride: 0,
        }
    }

    /// Mirrors `experts.zig:78  test "experts: Inkling's expert shapes have built tiles (gate/up 4608 -> 2304 whole and a rank's 1152, down back)"`.
    #[test]
    fn expert_shapes_have_built_tiles() {
        assert_eq!(Ok(4), plan(4608, 2304, true));
        assert_eq!(Ok(4), plan(4608, 1152, true));
        plan(2304, 4608, false).unwrap();
        plan(1152, 4608, false).unwrap();
        let l = layer();
        assert!(l.width % 128 == 0 && l.dims % 128 == 0);
    }

    /// Mirrors `experts.zig:87  test "experts: the item plan sits past core's scratch and holds a 2,048-row call's items"`.
    #[test]
    fn the_item_plan_sits_past_cores_scratch() {
        let l = layer();
        let bytes = scratch_bytes(&l, 2048, 8).unwrap();
        let sc = core_scratch(0, &l, 2048, 8).unwrap();
        let pl = plan_at(&l, sc);
        assert_eq!(
            core_scratch_bytes(&l, 2048, 8).unwrap() as u64,
            pl.members
        );
        assert!(pl.items - pl.members >= 16384 * 4);
        assert!(pl.counts - pl.items >= (16384 / 16 + 385) * 12);
        assert!(pl.hist + 16 * 385 * 4 <= bytes as u64);
    }

    /// Mirrors `experts.zig:102  test "experts: run refuses expert widths outside core's 1 to 8 bits on the host"`.
    #[test]
    fn run_refuses_expert_widths_outside_cores_bits() {
        let l = layer();
        let sc = core_scratch(0, &l, 4, 8).unwrap();
        let caps = Caps { gate: 0.0, up: 0.0 };
        for b in [
            Bits { lo: 1, hi: 8 },
            Bits { lo: 2, hi: 17 },
            Bits { lo: 6, hi: 4 },
        ] {
            assert_eq!(
                Err(Error::BadExpertBits),
                validate_call(&l, caps, b, 4, sc).map(|_| ())
            );
        }
    }

    /// Mirrors `experts.zig:115  test "experts: run refuses a call or layer its kernels do not take, before any launch"`.
    #[test]
    fn run_refuses_a_call_or_layer_its_kernels_do_not_take() {
        let mut l = layer();
        let sc = core_scratch(0, &l, 4, 8).unwrap();
        let caps = Caps { gate: 0.0, up: 0.0 };
        let four = Bits { lo: 8, hi: 8 };
        assert_eq!(
            Err(Error::BadExperts),
            validate_call(&l, caps, four, 5, sc).map(|_| ())
        );
        l.codebook = Codebook::Mcg;
        assert_eq!(
            Err(Error::BadExperts),
            validate_call(&l, caps, four, 4, sc).map(|_| ())
        );
    }
}
