//! FlashNext's Living Weights pocket host rules and shape admission.
//!
//! Port of the host half of `zig/src/families/flashnext/cuda_pocket.zig`
//! (`Pockets` validation at `:49`/`:72`, `of` at `:84`, `mask` at `:91`,
//! `scaleOf` at `:43`, `reads` at `:104`, `usedOf` at `:112`) and the
//! host constants/rules of `cuda_fn_back.zig` (`max_pocket` at `:15`,
//! `pocketTiled` at `:17`). Both inline walks (`cuda_pocket.zig:120` and
//! `:130`) are mirrored. The CUDA buffers, copies, stream waits, kernel
//! lookup and the fake-driver ABI walks (`cuda_pocket_test.zig:80`, `:114`,
//! `:151`) stay device gaps.

use crate::cuda_prompt_wt::{DIMS, LAYERS};

/// Neurons a pocket kernel takes at most: also the row stride of the
/// forward's activations (`cuda_fn_back.zig:15  pub const max_pocket`).
pub const MAX_POCKET: usize = 128;
/// Neurons a pocket's activations take a row
/// (`cuda_batch_state.zig:49  pub const pocket_stride`).
pub const POCKET_STRIDE: usize = 128;

/// Whether `pocket_rows` takes its two kernels' tiled forms: where they ran
/// faster on a GB10 (`cuda_fn_back.zig:17  pub fn pocketTiled`).
///
/// Labelled adaptation: the row product saturates instead of wrapping on
/// absurd dimensions.
#[must_use]
pub fn pocket_tiled(rows: usize, n: usize) -> [bool; 2] {
    [rows.saturating_mul(n) >= 4096, rows >= 64 && n >= 32]
}

/// Which rows of a pass the pocket acts on: every one, none (every stream
/// untaught), or some (by row scales) (`cuda_pocket.zig:100  pub const Reads`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reads {
    All,
    None,
    Some,
}

/// The rows the pocket acts on from each row's stream's untaught flag; for
/// [`Reads::Some`], `scales` is 1 on a taught row, else 0
/// (`cuda_pocket.zig:104  pub fn reads`).
///
/// Labelled adaptation: `scales` is zipped with `untaught`, so a short scale
/// slice only writes the rows it holds.
pub fn reads(untaught: &[bool], scales: &mut [f32]) -> Reads {
    if !untaught.iter().any(|&u| u) {
        return Reads::All;
    }
    if !untaught.iter().any(|&u| !u) {
        return Reads::None;
    }
    for (v, &u) in scales.iter_mut().zip(untaught) {
        *v = if u { 0.0 } else { 1.0 };
    }
    Reads::Some
}

/// The neurons in use of a pocket read from the shards: the first ones, up
/// to the last with a nonzero input row (`cuda_pocket.zig:112  pub fn usedOf`).
///
/// Labelled adaptation: rows past a short `up` slice are ignored instead of
/// trapping.
#[must_use]
pub fn used_of(up: &[f32], n: usize) -> usize {
    let mut used = 0;
    for j in 0..n {
        let Some(row) = up.get(j * DIMS..(j + 1) * DIMS) else {
            break;
        };
        if row.iter().any(|&v| v != 0.0) {
            used = j + 1;
        }
    }
    used
}

/// A pocket's refusal names (`cuda_pocket.zig:49`, `:72`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    PocketOfAnotherSize,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::PocketOfAnotherSize => "PocketOfAnotherSize",
        })
    }
}

impl std::error::Error for Error {}

/// One layer's pocket capacity and live neurons; the device gate, up and
/// down buffers of `cuda_pocket.zig:8  Rows` are not held here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pocket {
    pub cap: usize,
    pub used: usize,
}

/// The host-visible shape state of `Pockets` (`cuda_pocket.zig:11`): which
/// layers hold a pocket, its capacity and live neurons, and the last row
/// scales address handed out. Device allocation, copies, synchronization and
/// kernel loading are excluded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostPockets {
    layers: [Option<Pocket>; LAYERS],
    scale: Option<u64>,
}

impl Default for HostPockets {
    fn default() -> Self {
        Self::new()
    }
}

impl HostPockets {
    #[must_use]
    pub fn new() -> Self {
        Self {
            layers: [None; LAYERS],
            scale: None,
        }
    }

    /// `at` when it is the row scales address made last, else 0: a pass
    /// launches no scale address it was not given (`cuda_pocket.zig:43`).
    ///
    /// Labelled adaptation: the device pointer is represented by its address
    /// as a `u64`, preserving the identity check without an `unsafe` cast.
    #[must_use]
    pub fn scale_of(&self, at: u64) -> u64 {
        match self.scale {
            Some(b) if at != 0 && at == b => at,
            _ => 0,
        }
    }

    /// Publishes a fresh row-scales address (`rowScales` host analog).
    pub fn set_scale(&mut self, at: u64) {
        self.scale = Some(at);
    }

    /// Validates and publishes layer `layer`'s pocket shape, returning its
    /// capacity (`cuda_pocket.zig:49  Pockets.set` before staging).
    ///
    /// # Errors
    /// `UnexpectedTensor` for an out-of-range layer, a gate length that is
    /// not a whole number of `dims` rows, zero or more than [`MAX_POCKET`]
    /// rows, mismatched gate/up/down lengths or `used > n`;
    /// `PocketOfAnotherSize` when the layer already holds another capacity.
    pub fn set_shape(
        &mut self,
        layer: usize,
        gate_len: usize,
        up_len: usize,
        down_len: usize,
        used: usize,
    ) -> Result<usize, Error> {
        if layer >= LAYERS || gate_len % DIMS != 0 {
            return Err(Error::UnexpectedTensor);
        }
        let n = gate_len / DIMS;
        if n == 0 || n > MAX_POCKET || up_len != gate_len || down_len != gate_len || used > n {
            return Err(Error::UnexpectedTensor);
        }
        if let Some(pk) = self.layers[layer] {
            if pk.cap != n {
                return Err(Error::PocketOfAnotherSize);
            }
        }
        self.layers[layer] = Some(Pocket { cap: n, used });
        Ok(n)
    }

    /// Validates a read of layer `layer`'s pocket shape, returning its live
    /// neurons (0 when absent) (`cuda_pocket.zig:72  Pockets.read` before
    /// downloading).
    ///
    /// # Errors
    /// `UnexpectedTensor` for an out-of-range layer; `PocketOfAnotherSize`
    /// when any output length differs from `cap * dims`.
    pub fn read_shape(
        &self,
        layer: usize,
        gate_len: usize,
        up_len: usize,
        down_len: usize,
    ) -> Result<usize, Error> {
        if layer >= LAYERS {
            return Err(Error::UnexpectedTensor);
        }
        let Some(pk) = self.layers[layer] else {
            return Ok(0);
        };
        if gate_len != pk.cap * DIMS || up_len != gate_len || down_len != gate_len {
            return Err(Error::PocketOfAnotherSize);
        }
        Ok(pk.used)
    }

    /// Layer `layer`'s pocket as the kernels take it, or `None` with no
    /// neuron in use (`cuda_pocket.zig:84  Pockets.of`).
    #[must_use]
    pub fn of(&self, layer: usize, act: u64) -> Option<PocketRef> {
        let pk = self.layers.get(layer).copied().flatten()?;
        if pk.used == 0 {
            return None;
        }
        Some(PocketRef { n: pk.used, act })
    }

    /// The layers with a neuron in use, a bit each: a pass adds a pocket
    /// there alone (`cuda_pocket.zig:91  Pockets.mask`).
    #[must_use]
    pub fn mask(&self) -> u64 {
        let mut m: u64 = 0;
        for (slot, l) in self.layers.iter().zip(0..) {
            if let Some(pk) = slot {
                if pk.used > 0 {
                    m |= 1u64 << l;
                }
            }
        }
        m
    }
}

/// The kernel-facing pocket view (`cuda_pocket.zig:84  fb.Ops.Pocket`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PocketRef {
    pub n: usize,
    pub act: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_pocket.zig:120` "a pocket's neurons in use end at its
    /// last nonzero input row".
    #[test]
    fn a_pockets_neurons_in_use_end_at_its_last_nonzero_input_row() {
        let mut up = vec![0.0f32; 3 * DIMS];
        assert_eq!(used_of(&up, 3), 0);
        up[DIMS + 7] = 0.5;
        assert_eq!(used_of(&up, 3), 2);
        let p = HostPockets::new();
        assert_eq!(p.mask(), 0);
        assert!(p.of(5, 0).is_none());
    }

    /// Mirrors `cuda_pocket.zig:130` "an untaught stream's rows scale the
    /// pocket by 0; a pass of untaught streams alone reads none of it".
    #[test]
    fn an_untaught_streams_rows_scale_the_pocket_by_zero_and_a_pass_of_untaught_streams_reads_none()
    {
        let mut scales = [7.0f32; 4];
        assert_eq!(reads(&[false, false], &mut scales[0..2]), Reads::All);
        assert_eq!(reads(&[true, true, true], &mut scales[0..3]), Reads::None);
        assert_eq!(scales, [7.0f32; 4]);
        assert_eq!(reads(&[false, true, true, false], &mut scales), Reads::Some);
        assert_eq!(scales, [1.0, 0.0, 0.0, 1.0]);
    }

    /// Port-added: set/read shape admission, capacity mismatch, mask bits,
    /// pocket view, `scale_of` identity and the tiled-kernel predicate.
    #[test]
    fn port_added_pocket_shape_admission_mask_scale_identity_and_tiling() {
        let mut p = HostPockets::new();
        assert_eq!(MAX_POCKET, 128);
        assert_eq!(POCKET_STRIDE, 128);
        let one = DIMS;
        // Out-of-range layer, partial row, zero rows, too many rows, mismatched
        // lengths and live neurons past capacity are all UnexpectedTensor.
        assert_eq!(
            p.set_shape(LAYERS, one, one, one, 1),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            p.set_shape(0, DIMS + 1, DIMS + 1, DIMS + 1, 1),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(p.set_shape(0, 0, 0, 0, 0), Err(Error::UnexpectedTensor));
        let over = (MAX_POCKET + 1) * DIMS;
        assert_eq!(
            p.set_shape(0, over, over, over, 1),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            p.set_shape(0, one, 2 * DIMS, one, 1),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            p.set_shape(0, one, one, one, 2),
            Err(Error::UnexpectedTensor)
        );
        // A fresh layer with used 0 publishes a pocket with no live neuron.
        assert_eq!(p.set_shape(2, one, one, one, 0), Ok(1));
        assert_eq!(p.mask(), 0);
        assert!(p.of(2, 7).is_none());
        assert_eq!(p.read_shape(2, one, one, one), Ok(0));
        // The maximum capacity is admitted; same capacity updates, another refuses.
        let max = MAX_POCKET * DIMS;
        assert_eq!(
            p.set_shape(2, max, max, max, 5),
            Err(Error::PocketOfAnotherSize)
        );
        assert_eq!(p.set_shape(3, max, max, max, 5), Ok(MAX_POCKET));
        assert_eq!(p.mask(), 1 << 3);
        assert_eq!(p.of(3, 0x4000), Some(PocketRef { n: 5, act: 0x4000 }));
        assert_eq!(p.read_shape(3, max, max, max), Ok(5));
        assert_eq!(
            p.read_shape(3, one, max, max),
            Err(Error::PocketOfAnotherSize)
        );
        assert_eq!(
            p.read_shape(3, max, one, max),
            Err(Error::PocketOfAnotherSize)
        );
        assert_eq!(
            p.read_shape(LAYERS, one, one, one),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(p.read_shape(4, one, one, one), Ok(0));
        assert_eq!(p.set_shape(3, max, max, max, 2), Ok(MAX_POCKET));
        assert_eq!(p.read_shape(3, max, max, max), Ok(2));
        // Scale identity: only the most recent nonzero address is served.
        assert_eq!(p.scale_of(0x1000), 0);
        p.set_scale(0x1000);
        assert_eq!(p.scale_of(0x1000), 0x1000);
        assert_eq!(p.scale_of(0), 0);
        p.set_scale(0x2000);
        assert_eq!(p.scale_of(0x1000), 0);
        assert_eq!(p.scale_of(0x2000), 0x2000);
        // Tiled pocket rows: both thresholds must hold independently.
        assert_eq!(pocket_tiled(32, 128), [true, false]);
        assert_eq!(pocket_tiled(64, 64), [true, true]);
        assert_eq!(pocket_tiled(48, 128), [true, false]);
        assert_eq!(pocket_tiled(64, 32), [false, true]);
        assert_eq!(pocket_tiled(63, 32), [false, false]);
        assert_eq!(pocket_tiled(usize::MAX, usize::MAX), [true, true]);
        assert_eq!(Error::UnexpectedTensor.to_string(), "UnexpectedTensor");
        assert_eq!(
            Error::PocketOfAnotherSize.to_string(),
            "PocketOfAnotherSize"
        );
    }

    /// Port-added: a short `up` slice and short scale slice stay in bounds.
    #[test]
    fn port_added_short_slices_stay_in_bounds() {
        let mut up = vec![0.0f32; DIMS + 1];
        up[0] = 1.0;
        assert_eq!(used_of(&up, 4), 1);
        assert_eq!(used_of(&[], 4), 0);
        let mut scales = [7.0f32; 1];
        assert_eq!(reads(&[false, true, false], &mut scales), Reads::Some);
        assert_eq!(scales, [1.0]);
    }
}
