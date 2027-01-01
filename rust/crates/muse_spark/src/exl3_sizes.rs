//! EXL3 expert scratch sizing and prompt expert-window bytes.
//!
//! Port of the pure-host slices `zig/src/families/muse_spark/exl3.zig`'s
//! `Sizes`/`sizes` (:78/:80) and `prompt.zig`'s `expertBytes` (:24), with the
//! shared expert tile plan from `zig/src/cuda/exl3_experts.zig:60  plan`.
//! Device tables, launches and arenas are not part of this slice: upstream's
//! `Experts` record becomes [`ExpertShape`] (count, dims, width only).

/// Why an expert scratch layout refused (upstream `error.TileNotBuilt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TileNotBuilt,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TileNotBuilt")
    }
}

impl std::error::Error for Error {}

/// The host dimensions of a routed-expert layer
/// (upstream `exl3.zig:55  pub const Experts`, device pointers omitted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    /// Experts in the layer (`E`).
    pub count: usize,
    /// Hidden width (`D`).
    pub dims: usize,
    /// Local expert width (`I`).
    pub width: usize,
}

/// The k-split plan for one expert projection.
///
/// Upstream: `cuda/exl3_experts.zig:60  pub fn plan`: gate/up tries 4, 2, 1;
/// down tries 1, 2, 1, requiring `k % (16 * sk * 4) == 0` and `n % 128 == 0`.
///
/// # Errors
/// [`Error::TileNotBuilt`] when no candidate split divides the shape.
pub fn plan_experts(k: usize, n: usize, gateup: bool) -> Result<u32, Error> {
    let cands: [usize; 3] = [if gateup { 4 } else { 1 }, 2, 1];
    for sk in cands {
        if k % (16 * sk * 4) == 0 && n % 128 == 0 {
            return Ok(sk as u32);
        }
    }
    Err(Error::TileNotBuilt)
}

/// The scratch parts' bytes for `rows` rows of `slots` slots (upstream
/// `exl3.zig:78  pub const Sizes`), without the shared scratch's alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub xg: usize,
    pub xd: usize,
    pub z: usize,
    pub y: usize,
    pub ids: usize,
    pub members: usize,
}

/// The scratch part sizes for `e` at `rows` by `slots`.
///
/// Upstream: `exl3.zig:80  pub fn sizes`.
///
/// # Errors
/// [`Error::TileNotBuilt`] when the gate/up or down plan refuses the shape.
pub fn sizes(e: ExpertShape, rows: usize, slots: usize) -> Result<Sizes, Error> {
    let g_sk = plan_experts(e.dims, e.width, true)? as usize;
    let d_sk = plan_experts(e.width, e.dims, false)? as usize;
    let p = rows * slots;
    let maxu = p.min(e.count);
    Ok(Sizes {
        xg: p * e.dims * 2,
        xd: p * e.width * 2,
        z: (2 * g_sk * e.width).max(d_sk * e.dims) * p * 4,
        y: p * e.dims * 4,
        ids: maxu * 4,
        members: maxu * rows * 4,
    })
}

/// The prompt experts window's two scratch regions: `front` holds xg, xu and
/// xd with y over them, and `big` holds z, or the all-gather's landing when a
/// rank pair lands there.
///
/// Upstream: `prompt.zig:24  pub fn expertBytes`.
///
/// # Errors
/// [`Error::TileNotBuilt`] from [`sizes`].
pub fn expert_bytes(
    e: ExpertShape,
    ewin: usize,
    slots: usize,
    world: usize,
    chunk_d: usize,
) -> Result<[usize; 2], Error> {
    let sz = sizes(e, ewin, slots)?;
    let front = (2 * sz.xg + sz.xd).max(sz.y);
    let land = world * (ewin * slots * e.dims).max(chunk_d) * 4;
    Ok([front, sz.z.max(if world > 1 { land } else { 0 })])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the shared tile plan's gate/up 4/2/1 and down 1/2/1
    /// candidates and its 128-column and 16*sk*4-row requirements.
    #[test]
    fn expert_tile_plan_tries_the_upstream_candidates() {
        assert_eq!(Ok(4), plan_experts(4096, 2048, true));
        assert_eq!(Ok(2), plan_experts(128, 2048, true));
        assert_eq!(Ok(1), plan_experts(192, 2048, true));
        assert_eq!(Ok(1), plan_experts(64, 128, false));
        // n must be a multiple of 128
        assert_eq!(Err(Error::TileNotBuilt), plan_experts(4096, 100, true));
        // k % 64 fails every candidate
        assert_eq!(Err(Error::TileNotBuilt), plan_experts(32, 128, true));
        assert_eq!(Err(Error::TileNotBuilt), plan_experts(32, 128, false));
    }

    /// Port-added: the six scratch parts and the two prompt window regions,
    /// including the rank-pair landing region and zero rows.
    #[test]
    fn sizes_and_expert_bytes_match_the_formulas() {
        let e = ExpertShape {
            count: 256,
            dims: 4096,
            width: 2048,
        };
        let sz = sizes(e, 32, 8).unwrap();
        // p = 256, maxu = 256; g_sk = 4, d_sk = 1
        assert_eq!(
            Sizes {
                xg: 256 * 4096 * 2,
                xd: 256 * 2048 * 2,
                z: (2 * 4 * 2048) * 256 * 4,
                y: 256 * 4096 * 4,
                ids: 256 * 4,
                members: 256 * 32 * 4,
            },
            sz
        );
        assert_eq!(2_097_152, sz.xg);
        assert_eq!(1_048_576, sz.xd);
        assert_eq!(16_777_216, sz.z);
        assert_eq!(4_194_304, sz.y);
        assert_eq!(1_024, sz.ids);
        assert_eq!(32_768, sz.members);

        // one rank: front = max(2*xg + xd, y), big = z
        let one = expert_bytes(e, 32, 8, 1, 1024 * 4096).unwrap();
        assert_eq!([5_242_880, 16_777_216], one);
        // two ranks: the landing is world * max(ewin*slots*dims, chunk_d) * 4
        let two = expert_bytes(e, 32, 8, 2, 1024 * 4096).unwrap();
        assert_eq!([5_242_880, 33_554_432], two);
        // a clocked pool larger than the landing: bigger chunk_d wins
        let big_chunk = expert_bytes(e, 32, 8, 2, 2 * 1024 * 4096).unwrap();
        assert_eq!(67_108_864, big_chunk[1]);
        // zero rows keeps the plan check but sizes every part to zero
        let zero = sizes(e, 0, 8).unwrap();
        assert_eq!(
            Sizes {
                xg: 0,
                xd: 0,
                z: 0,
                y: 0,
                ids: 0,
                members: 0
            },
            zero
        );
        // a shape the tile plan refuses propagates TileNotBuilt
        let bad = ExpertShape {
            count: 1,
            dims: 4096,
            width: 100,
        };
        assert_eq!(Err(Error::TileNotBuilt), sizes(bad, 1, 1));
    }
}
