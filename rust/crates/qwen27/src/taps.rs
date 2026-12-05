//! Tap planes store native post-block residuals until accepted rows and
//! their successor ids are known.
//!
//! Port of `zig/src/families/qwen27/taps.zig` (65 lines) — the DFlash2
//! drafter's per-layer residual planes. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device, Encoder, MTLResourceOptions};

use crate::glue_gpu::{Gather, Kernels as Glue, Ref, Slice};

/// The drafter's tap layers (upstream taps.zig:5  layers).
pub const LAYERS: [usize; 5] = [5, 19, 33, 47, 61];

/// Why a tap plane refused (upstream taps.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadTapShape,
    DuplicateTap,
    BadTapIndex,
    IncompleteTaps,
    BadTapGather,
    BadGlue,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadTapShape => "the tap plane's shape is wrong",
            Error::DuplicateTap => "the layer recorded its plane twice",
            Error::BadTapIndex => "the plane index is out of the taps",
            Error::IncompleteTaps => "the round left tap planes unrecorded",
            Error::BadTapGather => "the accepted path is out of the taps",
            Error::BadGlue => "the glue kernels refused the tap walk",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The tap planes (upstream taps.zig:7  Taps).
pub struct Taps {
    buffer: Buffer,
    capacity: u32,
    width: u32,
    seen: u8,
    ids: [usize; 5],
    rows: u32,
}

impl Taps {
    pub fn init(device: &Device, capacity: u32, width: u32) -> Result<Taps, Error> {
        if capacity == 0 || capacity > 128 || width == 0 {
            return Err(Error::BadTapShape);
        }
        let bytes = capacity as usize * width as usize * 2 * LAYERS.len();
        let buffer = device.buffer_with_options(
            bytes,
            MTLResourceOptions::StorageModeShared
                | MTLResourceOptions::HazardTrackingModeUntracked,
        );
        Ok(Taps {
            buffer,
            capacity,
            width,
            seen: 0,
            ids: LAYERS,
            rows: 0,
        })
    }

    pub fn begin(&mut self) {
        self.seen = 0;
        self.rows = 0;
    }

    /// The drafter's tap layers (upstream's direct `t.ids` mutation).
    pub fn set_ids(&mut self, ids: [usize; 5]) {
        self.ids = ids;
    }

    /// The tap layers' read (upstream's direct `t.ids` field).
    pub fn ids_read(&self) -> [usize; 5] {
        self.ids
    }

    /// The gather's source plane buffer (upstream's `t.buffer` field).
    pub fn buffer(&self) -> Buffer {
        self.buffer.clone()
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// A layer's post-block residual into its plane (upstream taps.zig:23
    /// record).
    pub fn record(
        &mut self,
        glue: &Glue,
        e: &Encoder<'_>,
        layer: usize,
        hidden: &Ref,
        rows: u32,
    ) -> Result<(), Error> {
        if rows == 0 || rows > self.capacity {
            return Err(Error::BadTapShape);
        }
        let Some(index) = self.ids.iter().position(|&id| id == layer) else {
            return Ok(());
        };
        if self.seen != 0 && rows != self.rows {
            return Err(Error::BadTapShape);
        }
        let bit = 1u8 << index;
        if self.seen & bit != 0 {
            return Err(Error::DuplicateTap);
        }
        let plane = self.plane(index)?;
        glue.unstack(
            e,
            hidden,
            &plane,
            &Slice {
                rows,
                width: self.width,
                stride: self.width,
                offset: 0,
            },
        )
        .map_err(|_| Error::BadGlue)?;
        e.barrier();
        self.seen |= bit;
        self.rows = rows;
        Ok(())
    }

    pub fn plane(&self, index: usize) -> Result<Ref, Error> {
        if index >= LAYERS.len() {
            return Err(Error::BadTapIndex);
        }
        Ok(Ref {
            buffer: self.buffer.clone(),
            offset: index * self.capacity as usize * self.width as usize * 2,
        })
    }

    pub fn complete(&self) -> Result<(), Error> {
        if self.seen != (1 << LAYERS.len()) - 1 {
            return Err(Error::IncompleteTaps);
        }
        Ok(())
    }

    /// The accepted rows and their successor ids out of the planes
    /// (upstream taps.zig:49  accepted).
    pub fn accepted(
        &self,
        glue: &Glue,
        e: &Encoder<'_>,
        path: &[u32],
        kept: &Ref,
        out: &Ref,
    ) -> Result<(), Error> {
        self.complete()?;
        if path.is_empty() {
            return Ok(());
        }
        if path.len() > self.rows as usize {
            return Err(Error::BadTapGather);
        }
        if path.iter().any(|&row| row >= self.rows) {
            return Err(Error::BadTapGather);
        }
        glue.tap_rows(
            e,
            &Ref { buffer: self.buffer.clone(), offset: 0 },
            kept,
            out,
            &Gather {
                rows: path.len() as u32,
                width: self.width,
                capacity: self.capacity,
                planes: LAYERS.len() as u32,
            },
        )
        .map_err(|_| Error::BadGlue)?;
        e.barrier();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DFlash tap ids name completed target blocks (upstream taps.zig:63's
    /// test).
    #[test]
    fn dflash_tap_ids_name_completed_target_blocks() {
        assert_eq!([5, 19, 33, 47, 61], LAYERS);
    }

    /// The plane stride and the seen-bit walk (the port's own live gate on
    /// the host arithmetic).
    #[test]
    fn the_planes_stride_by_capacity_and_width() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the taps test skips");
            return;
        };
        let mut taps = Taps::init(gpu.device(), 128, 4096).unwrap();
        assert_eq!(0, taps.plane(0).unwrap().offset);
        assert_eq!(
            128usize * 4096 * 2,
            taps.plane(1).unwrap().offset
        );
        assert_eq!(
            4 * 128usize * 4096 * 2,
            taps.plane(4).unwrap().offset
        );
        assert_eq!(Err(Error::BadTapIndex), taps.plane(5).map(|_| ()));
        assert_eq!(Err(Error::IncompleteTaps), taps.complete());
        taps.begin();
        assert_eq!(0, taps.seen);
        assert_eq!(Err(Error::BadTapShape), Taps::init(gpu.device(), 0, 1).map(|_| ()));
        assert_eq!(Err(Error::BadTapShape), Taps::init(gpu.device(), 129, 1).map(|_| ()));
        assert_eq!(Err(Error::BadTapShape), Taps::init(gpu.device(), 16, 0).map(|_| ()));
    }
}
