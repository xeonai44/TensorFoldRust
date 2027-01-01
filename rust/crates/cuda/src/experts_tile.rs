//! K32 shared expert staging: the tile's selection, row/column shape gates,
//! resident grid and the launch ABI it hands to `launch`.
//!
//! Host-safe port of `zig/src/cuda/experts_tile.zig` (62 lines) and its
//! recorded-driver walk `zig/src/cuda/experts_tile_test.zig` (58 lines).
//! The loaded `Module`/`Function` handles, `Tile::load` occupancy queries and
//! the actual `cuLaunchKernel` stay device gaps; the planner here produces the
//! exact kernel choice, `Config` and packed `Args` the fake driver recorded.

use crate::Dim3;
use crate::grouped;
use crate::launch::{Args, Config};

/// Upstream: `Mode` (experts_tile.zig:12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Up,
    Both,
}

/// A call's epilogue, matching `experts.Epi` (experts.zig:44).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epi {
    Up,
    DownF32,
    DownBf16,
}

/// The layer fields the tile reads, matching `experts.Layer` (experts.zig:19).
#[derive(Clone, Copy, Debug)]
pub struct Layer {
    pub up: u64,
    pub down: u64,
    pub up_scale: u64,
    pub down_scale: u64,
    pub width: usize,
    pub dims: usize,
    pub limit: f32,
    pub relu2: bool,
}

/// The input rows the tile reads, matching `experts.Rows` (experts.zig:47).
#[derive(Clone, Copy, Debug, Default)]
pub struct Rows {
    pub x: u64,
    pub stride: usize,
    pub slots: usize,
}

/// Why a tile launch is refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileError {
    EpilogueNotBuilt,
    BadExpertShape,
}

impl std::fmt::Display for TileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TileError::EpilogueNotBuilt => "the epilogue is not built",
            TileError::BadExpertShape => "bad expert shape",
        })
    }
}

impl std::error::Error for TileError {}

/// Upstream: `Tile::symbols` (experts_tile.zig:20).
pub const SYMBOLS: [&str; 2] = ["tf_nvfp4_tile_swiglu", "tf_nvfp4_tile_down_f32"];

/// Upstream: `Tile::shared` (experts_tile.zig:21).
pub const SHARED: [u32; 2] = [4 * (4096 + 4 * 2 * 576), 3 * (4096 + 4 * 576)];

/// Which of the tile's two kernels runs. Upstream: `fns[index]` with `index`
/// 0 for up and 1 for down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileKernel {
    Swiglu,
    DownF32,
}

/// The host launch plan: the kernel choice, its `Config` and packed `Args`.
pub struct TilePlan {
    pub kernel: TileKernel,
    pub config: Config,
    pub args: Args,
}

/// Upstream: `Tile::takes` (experts_tile.zig:36).
pub fn takes(selection: Mode, epi: Epi) -> bool {
    selection != Mode::Off && (epi == Epi::Up || (epi == Epi::DownF32 && selection == Mode::Both))
}

/// The grid `min(items * ceil((n / 32) / 4), resident)`.
fn grid(items: usize, n: usize, resident: usize) -> Option<usize> {
    let blocks = n / 32;
    let tiles = blocks.checked_add(3)? / 4;
    items.checked_mul(tiles)?.min(resident).into()
}

/// Upstream: `Tile::run` (experts_tile.zig:40), returning the exact launch
/// plan instead of calling the cuLaunchKernel through `launch.launch`.
#[allow(clippy::too_many_arguments)] // the kernel parameters, upstream signature
pub fn plan(
    selection: Mode,
    resident: [usize; 2],
    epi: Epi,
    in_: Rows,
    layer: &Layer,
    p: grouped::Plan,
    out: u64,
    items: usize,
    skip: i32,
) -> Result<Option<TilePlan>, TileError> {
    if !takes(selection, epi) || (epi == Epi::Up && layer.relu2) {
        return Err(TileError::EpilogueNotBuilt);
    }
    let gate = epi == Epi::Up;
    let index = usize::from(!gate);
    let n = if gate { layer.width } else { layer.dims };
    let k = if gate { layer.dims } else { layer.width };
    if n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0 || in_.stride < k {
        return Err(TileError::BadExpertShape);
    }
    let grid = grid(items, n, resident[index]).ok_or(TileError::BadExpertShape)?;
    if grid == 0 {
        return Ok(None);
    }
    let mut a = Args::new();
    a.add(in_.x);
    a.add(in_.stride as i32);
    a.add(if gate { in_.slots as i32 } else { 0 });
    a.add(if gate { layer.up } else { layer.down });
    a.add(if gate {
        layer.up_scale
    } else {
        layer.down_scale
    });
    a.add((k / 32) as i32);
    a.add((n / 32) as i32);
    for v in [p.items, p.counts, p.members, out] {
        a.add(v);
    }
    a.add(n as i32);
    a.add(if gate { layer.limit } else { 0.0f32 });
    a.add(skip);
    Ok(Some(TilePlan {
        kernel: if gate {
            TileKernel::Swiglu
        } else {
            TileKernel::DownF32
        },
        config: Config {
            grid: Dim3 {
                x: grid as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 { x: 128, y: 1, z: 1 },
            shared: SHARED[index],
            cluster: None,
            cluster_spread: false,
            pdl: false,
            cooperative: false,
        },
        args: a,
    }))
}

/// Dispatch a plan through a caller-supplied launch closure. The closure
/// returns `NotReady` to mirror the injected driver failure; no driver is
/// opened by this module.
pub fn dispatch<F>(plan: TilePlan, launch: F) -> Result<(), crate::driver::Error>
where
    F: FnOnce(&TilePlan) -> Result<(), crate::driver::Error>,
{
    launch(&plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arg_u64(args: &Args, i: usize) -> u64 {
        args.integer(i).expect("8-byte argument")
    }

    fn arg_i32(args: &Args, i: usize) -> i32 {
        let bytes = args.bytes(i).expect("argument");
        i32::from_le_bytes(bytes.try_into().expect("4-byte integer"))
    }

    fn arg_f32(args: &Args, i: usize) -> f32 {
        let bytes = args.bytes(i).expect("argument");
        f32::from_le_bytes(bytes.try_into().expect("4-byte float"))
    }

    fn layer() -> Layer {
        Layer {
            up: 20,
            down: 30,
            up_scale: 40,
            down_scale: 50,
            width: 320,
            dims: 2560,
            limit: 3.0,
            relu2: false,
        }
    }

    fn plan_fixture() -> grouped::Plan {
        grouped::Plan {
            items: 60,
            counts: 70,
            members: 80,
            rank: 90,
            hist: 100,
        }
    }

    /// Mirrors `experts_tile_test.zig:33` "K32 expert tile: actual launch preserves every pointer, scalar and ragged block".
    #[test]
    fn k32_expert_tile_launch_preserves_pointer_scalar_and_ragged_block() {
        let resident = [17usize, 11];
        let layer = layer();
        let plan_ = plan_fixture();

        // Up: kernel 0, shared 34816, grid 15, every pointer and scalar.
        let up = plan(
            Mode::Both,
            resident,
            Epi::Up,
            Rows {
                x: 10,
                stride: 2560,
                slots: 9,
            },
            &layer,
            plan_,
            110,
            5,
            128,
        )
        .expect("up plan")
        .expect("non-empty grid");
        assert_eq!(up.kernel, TileKernel::Swiglu);
        assert_eq!(up.config.grid, Dim3 { x: 15, y: 1, z: 1 });
        assert_eq!(up.config.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(up.config.shared, 34816);
        assert_eq!(arg_u64(&up.args, 0), 10);
        assert_eq!(arg_i32(&up.args, 1), 2560);
        assert_eq!(arg_i32(&up.args, 2), 9);
        assert_eq!(arg_u64(&up.args, 3), 20);
        assert_eq!(arg_u64(&up.args, 4), 40);
        assert_eq!(arg_i32(&up.args, 5), 80);
        assert_eq!(arg_i32(&up.args, 6), 10);
        assert_eq!(arg_u64(&up.args, 7), 60);
        assert_eq!(arg_u64(&up.args, 8), 70);
        assert_eq!(arg_u64(&up.args, 9), 80);
        assert_eq!(arg_u64(&up.args, 10), 110);
        assert_eq!(arg_i32(&up.args, 11), 320);
        assert_eq!(arg_u64(&up.args, 12), f32::to_bits(3.0) as u64);
        assert_eq!(arg_f32(&up.args, 12), 3.0);
        assert_eq!(arg_i32(&up.args, 13), 128);

        // Down to f32: kernel 1, shared 19200, grid 11, slots forced to 0, limit 0, -1 skip.
        let down = plan(
            Mode::Both,
            resident,
            Epi::DownF32,
            Rows {
                x: 120,
                stride: 320,
                slots: 9,
            },
            &layer,
            plan_,
            130,
            5,
            -1,
        )
        .expect("down plan")
        .expect("non-empty grid");
        assert_eq!(down.kernel, TileKernel::DownF32);
        assert_eq!(down.config.grid, Dim3 { x: 11, y: 1, z: 1 });
        assert_eq!(down.config.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(down.config.shared, 19200);
        assert_eq!(arg_u64(&down.args, 0), 120);
        assert_eq!(arg_i32(&down.args, 1), 320);
        assert_eq!(arg_i32(&down.args, 2), 0);
        assert_eq!(arg_u64(&down.args, 3), 30);
        assert_eq!(arg_u64(&down.args, 4), 50);
        assert_eq!(arg_i32(&down.args, 5), 10);
        assert_eq!(arg_i32(&down.args, 6), 80);
        assert_eq!(arg_u64(&down.args, 7), 60);
        assert_eq!(arg_u64(&down.args, 8), 70);
        assert_eq!(arg_u64(&down.args, 9), 80);
        assert_eq!(arg_u64(&down.args, 10), 130);
        assert_eq!(arg_i32(&down.args, 11), 2560);
        assert_eq!(arg_u64(&down.args, 12), 0);
        assert_eq!(arg_i32(&down.args, 13), -1);

        // Zero items: no launch at all.
        let none = plan(
            Mode::Both,
            resident,
            Epi::Up,
            Rows {
                x: 10,
                stride: 2560,
                slots: 0,
            },
            &layer,
            plan_,
            110,
            0,
            -1,
        )
        .expect("zero-items plan");
        assert!(none.is_none());

        // Injected launch failure propagates from the closure.
        let mut calls = 0usize;
        let failing = plan(
            Mode::Both,
            resident,
            Epi::Up,
            Rows {
                x: 10,
                stride: 2560,
                slots: 0,
            },
            &layer,
            plan_,
            110,
            1,
            -1,
        )
        .expect("plan")
        .expect("grid");
        let result = dispatch(failing, |_| {
            calls += 1;
            Err(crate::driver::Error::NotReady)
        });
        assert!(matches!(result, Err(crate::driver::Error::NotReady)));
        assert_eq!(calls, 1);

        // Shape, epilogue and selection gates refuse before any launch.
        let mut bad = layer;
        bad.width = 33;
        assert_eq!(
            plan(
                Mode::Both,
                resident,
                Epi::Up,
                Rows {
                    x: 10,
                    stride: 2560,
                    slots: 0,
                },
                &bad,
                plan_,
                110,
                1,
                -1,
            )
            .err(),
            Some(TileError::BadExpertShape)
        );
        assert_eq!(
            plan(
                Mode::Both,
                resident,
                Epi::DownBf16,
                Rows {
                    x: 10,
                    stride: 2560,
                    slots: 0,
                },
                &layer,
                plan_,
                110,
                1,
                -1,
            )
            .err(),
            Some(TileError::EpilogueNotBuilt)
        );
        let mut relu2 = layer;
        relu2.relu2 = true;
        assert_eq!(
            plan(
                Mode::Both,
                resident,
                Epi::Up,
                Rows {
                    x: 10,
                    stride: 2560,
                    slots: 0,
                },
                &relu2,
                plan_,
                110,
                1,
                -1,
            )
            .err(),
            Some(TileError::EpilogueNotBuilt)
        );
        assert_eq!(
            plan(
                Mode::Up,
                resident,
                Epi::DownF32,
                Rows {
                    x: 10,
                    stride: 2560,
                    slots: 0,
                },
                &layer,
                plan_,
                110,
                1,
                -1,
            )
            .err(),
            Some(TileError::EpilogueNotBuilt)
        );
        assert_eq!(calls, 1, "refusals add no launch");
    }

    /// Port-added: the selection matrix and the shared/block constants match
    /// the upstream table.
    #[test]
    fn port_added_selection_and_constants() {
        for (selection, up, down) in [
            (Mode::Off, false, false),
            (Mode::Up, true, false),
            (Mode::Both, true, true),
        ] {
            assert_eq!(takes(selection, Epi::Up), up);
            assert_eq!(takes(selection, Epi::DownF32), down);
            assert!(!takes(selection, Epi::DownBf16));
        }
        assert_eq!(SHARED, [34_816, 19_200]);
        assert_eq!(SYMBOLS, ["tf_nvfp4_tile_swiglu", "tf_nvfp4_tile_down_f32"]);
    }
}
