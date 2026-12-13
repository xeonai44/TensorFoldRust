//! A Qwen-VL tower's host tables for one image: each patch's place, its
//! learned-position taps and its rotary angles.
//!
//! Port of `zig/src/core/qwen_vl/grid.zig` (160 lines).

/// Patch `i` of a grid `gw` patches wide, in merge order: its (row, column).
///
/// Upstream: `grid.zig:5  pub fn place`.
pub fn place(i: usize, gw: u32, merge: u32) -> [u32; 2] {
    let blocks_w = gw / merge;
    let in_col: u32 = (i % merge as usize) as u32;
    let in_row: u32 = ((i / merge as usize) % merge as usize) as u32;
    let block_col: u32 = ((i / (merge as usize * merge as usize)) % blocks_w as usize) as u32;
    let block_row: u32 = (i / (merge as usize * merge as usize * blocks_w as usize)) as u32;
    [block_row * merge + in_row, block_col * merge + in_col]
}

/// One axis's two taps.
#[derive(Clone, Copy, Debug)]
struct AxisTaps {
    i: [u32; 2],
    w: [f32; 2],
}

/// The four learned positions a patch reads, and their fp32 weights.
///
/// Upstream: `grid.zig:17  pub const Taps`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Taps {
    pub index: [u32; 4],
    pub weight: [f32; 4],
}

/// Bilinear align_corners taps on one axis, fp32; `torch` takes Torch's CPU
/// linspace and lerp, else the shared towers'.
///
/// Upstream: `grid.zig:20  fn axisTaps`.
fn axis_taps(torch: bool, index: u32, size: u32, side: u32) -> AxisTaps {
    let src = if torch {
        coordinate(index, size, side)
    } else {
        index as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32
    };
    let fl = src.floor();
    let mut out = AxisTaps {
        i: [0; 2],
        w: [0.0; 2],
    };
    for o in 0..2 {
        let raw = fl as i64 + o as i64;
        out.i[o] = raw.clamp(0, i64::from(side) - 1) as u32;
        out.w[o] = if !torch {
            (1.0 - (src - fl - o as f32).abs()).max(0.0)
        } else if o == 0 {
            1.0 - (src - fl)
        } else {
            src - fl
        };
    }
    out
}

/// Element `index` of `size` f32 points over `[0, side - 1]`: head counts up
/// by the step, tail fuses down from the end.
///
/// Upstream: `grid.zig:33  fn coordinate`.
fn coordinate(index: u32, size: u32, side: u32) -> f32 {
    if size <= 1 {
        return 0.0;
    }
    assert!(side >= 1 && index < size);
    let end: f32 = (side - 1) as f32;
    let step: f32 = end / (size - 1) as f32;
    if index < size / 2 {
        return step * index as f32;
    }
    let from_end: f32 = (size - 1 - index) as f32;
    (-step).mul_add(from_end, end)
}

/// The four taps of a patch with both arithmetic choices.
fn taps_of(torch: bool, row: u32, col: u32, gh: u32, gw: u32, side: u32) -> Taps {
    let h = axis_taps(torch, row, gh, side);
    let w = axis_taps(torch, col, gw, side);
    let mut out = Taps {
        index: [0; 4],
        weight: [0.0; 4],
    };
    for a in 0..2 {
        for b in 0..2 {
            out.index[a * 2 + b] = h.i[a] * side + w.i[b];
            out.weight[a * 2 + b] = h.w[a] * w.w[b];
        }
    }
    out
}

/// The taps of a patch at (row, col) of a `gh` x `gw` grid into the
/// `side` x `side` table.
///
/// Upstream: `grid.zig:55  pub fn taps`.
pub fn taps(row: u32, col: u32, gh: u32, gw: u32, side: u32) -> Taps {
    taps_of(false, row, col, gh, gw, side)
}

/// `taps` with Torch's CPU interpolation arithmetic, for towers that match it
/// bit for bit (the HIP Qwen tower).
///
/// Upstream: `grid.zig:60  pub fn torchTaps`.
pub fn torch_taps(row: u32, col: u32, gh: u32, gw: u32, side: u32) -> Taps {
    taps_of(true, row, col, gh, gw, side)
}

/// The towers' axial rotary base: the Qwen3.5 and Qwen3-VL vision configs'
/// default.
///
/// Upstream: `grid.zig:64  pub const axial_theta`.
pub const AXIAL_THETA: f32 = 10000.0;

/// The axial rotary's frequencies as torch makes them in fp32:
/// `1 / theta^(2i / (head_dim / 2))`, `head_dim / 4` of them.
///
/// Upstream: `grid.zig:68  pub fn invFreq`.
pub fn inv_freq(out: &mut [f32], head_dim: u32, theta: f32) {
    let half: f32 = (head_dim / 2) as f32;
    for (i, f) in out.iter_mut().enumerate() {
        *f = 1.0 / theta.powf(2.0 * i as f32 / half);
    }
}

/// Each patch's cos and sin over a head (`[row freqs | column freqs]`,
/// twice), fp32 angles rounded from fp64 functions.
///
/// Upstream: `grid.zig:74  pub fn rotary`.
pub fn rotary(cos: &mut [f32], sin: &mut [f32], gh: u32, gw: u32, merge: u32, inv: &[f32]) {
    let quarter = inv.len();
    let dim = 4 * quarter;
    for i in 0..gh as usize * gw as usize {
        let p = place(i, gw, merge);
        for j in 0..2 * quarter {
            let at: f32 = if j < quarter {
                p[0] as f32
            } else {
                p[1] as f32
            };
            let angle = at * inv[j % quarter];
            let c: f32 = f64::from(angle).cos() as f32;
            let s: f32 = f64::from(angle).sin() as f32;
            cos[i * dim + j] = c;
            cos[i * dim + j + 2 * quarter] = c;
            sin[i * dim + j] = s;
            sin[i * dim + j + 2 * quarter] = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `grid.zig:92  test "patches in merge order: two-by-two
    /// blocks, row by row"`.
    #[test]
    fn patches_in_merge_order_are_two_by_two_blocks_row_by_row() {
        // A 4 x 6 grid: block (0,0) holds (0,0) (0,1) (1,0) (1,1), then block
        // (0,1) from column 2.
        let want = [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
            [0, 2],
            [0, 3],
            [1, 2],
            [1, 3],
        ];
        for (i, w) in want.into_iter().enumerate() {
            assert_eq!(place(i, 6, 2), w);
        }
        // Block (1,0).
        assert_eq!(place(12, 6, 2), [2, 0]);
        assert_eq!(place(23, 6, 2), [3, 5]);
    }

    /// Upstream: `grid.zig:100  test "bilinear taps with align_corners: the
    /// ends land on the table's corners"`.
    #[test]
    fn bilinear_taps_land_on_the_tables_corners() {
        let first = taps(0, 0, 10, 4, 48);
        assert_eq!(first.index[0], 0);
        assert_eq!(first.weight[0], 1.0);
        let last = taps(9, 3, 10, 4, 48);
        assert_eq!(last.index[0], 47 * 48 + 47);
        assert_eq!(last.weight[0], 1.0);
        // 1 * 47 / 2 = 23.5: halfway between rows 23 and 24.
        let mid = taps(1, 0, 3, 2, 48);
        assert_eq!(mid.index, [23 * 48, 23 * 48 + 1, 24 * 48, 24 * 48 + 1]);
        assert_eq!(mid.weight, [0.5, 0.0, 0.5, 0.0]);
    }

    fn bf16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    /// Upstream: `grid.zig:117  test "learned-grid linspace uses the CPU
    /// processor's FP32 step and fused tail"`.
    #[test]
    fn learned_grid_linspace_uses_the_cpu_processors_fp32_step() {
        let fixtures: &[(u32, u32, u32, u16)] = &[
            (144, 61, 0x41a06441, 0x3d49),
            (180, 107, 0x41e0c280, 0x3dc2),
            (218, 37, 0x410038a1, 0x3c63),
            (240, 143, 0x41e0f880, 0x3df8),
            (256, 196, 0x42108080, 0x3e00),
            (5820, 3, 0x3cc68006, 0x3cc7),
        ];
        for &(size, at, bits, fraction) in fixtures {
            assert_eq!(coordinate(at, size, 48).to_bits(), bits);
            let t = torch_taps(at, 0, size, 2, 48);
            assert_eq!(bf16_bits(t.weight[2]), fraction);
            let swapped = torch_taps(0, at, 2, size, 48);
            assert_eq!(t.weight[2], swapped.weight[1]);
        }
        assert_eq!(coordinate(0, 1, 48), 0.0);
    }

    /// Upstream: `grid.zig:136  test "the shared taps keep their own
    /// arithmetic beside the Torch-matching ones"`.
    #[test]
    fn the_shared_taps_keep_their_own_arithmetic() {
        let shared = taps(61, 0, 144, 2, 48);
        let torch = torch_taps(61, 0, 144, 2, 48);
        assert_eq!(shared.index, torch.index);
        assert_eq!(bf16_bits(shared.weight[2]), 0x3d48);
        assert_eq!(bf16_bits(torch.weight[2]), 0x3d49);
    }

    /// Upstream: `grid.zig:144  test "the axial rotary of a 72-wide head: 18
    /// row frequencies, 18 column, repeated"`.
    #[test]
    fn the_axial_rotary_of_a_72_wide_head() {
        let mut inv = [0f32; 18];
        inv_freq(&mut inv, 72, 10000.0);
        assert_eq!(inv[0], 1.0);
        let want = 1.0 / 10000f32.powf(34.0 / 36.0);
        assert!(((inv[17] - want) / want).abs() <= 1e-6);
        let mut cos = [0f32; 4 * 72];
        let mut sin = [0f32; 4 * 72];
        rotary(&mut cos, &mut sin, 2, 2, 2, &inv);
        // Patch 3 sits at (1, 1): its row and column angles are both 1 x the
        // frequency.
        assert_eq!(cos[3 * 72], 1.0f64.cos() as f32);
        assert_eq!(cos[3 * 72], cos[3 * 72 + 18]);
        assert_eq!(cos[3 * 72 + 5], cos[3 * 72 + 41]);
        // Patch 1 sits at (0, 1): rows turn by 0, columns by 1.
        assert_eq!(sin[72], 0.0);
        assert_eq!(sin[72 + 18], 1.0f64.sin() as f32);
    }
}
