//! Resident Metal views from the same `exl3_load::Parts` used by the CUDA
//! uploader.
//!
//! Port of `zig/src/core/exl3_metal_load.zig` (38 lines). Upstream's explicit
//! `deinit` becomes each owning `Buffer`'s drop; [`Owned`] keeps the buffer
//! handles beside the matrix exactly like upstream's `buffers` array.

use crate::exl3_load::{Group, Parts};
use crate::exl3_projection::{Error, Matrix, ScaleFormat, View};
use tensorfold_metal::{Buffer, Device};

/// A resident matrix and the four buffers it borrows (the optional bias slot
/// is present only when the group has a bias).
pub struct Owned {
    pub matrix: Matrix,
    pub buffers: [Option<Buffer>; 4],
}

/// Copies one group's tensors into shared Metal buffers and validates the
/// resulting matrix (upstream `exl3_metal_load.zig:24 fromParts`).
pub fn from_parts(device: &Device, parts: &Parts<'_>, g: &Group) -> Result<Owned, Error> {
    let mut buffers: [Option<Buffer>; 4] = [None, None, None, None];
    buffers[0] = Some(copy(device, parts.trellis.data));
    buffers[1] = Some(copy(device, parts.suh.data));
    buffers[2] = Some(copy(device, parts.svh.data));
    if let Some(b) = &parts.bias {
        buffers[3] = Some(copy(device, b.data));
    }
    let view = |i: usize| View {
        buffer: buffers[i].as_ref().expect("slot was filled").clone(),
        offset: 0,
    };
    let scale_format = if parts.suh_packed {
        ScaleFormat::PackedSigns
    } else {
        ScaleFormat::F16
    };
    let matrix = Matrix {
        trellis: view(0),
        suh: view(1),
        svh: view(2),
        bias: buffers[3].as_ref().map(|b| View {
            buffer: b.clone(),
            offset: 0,
        }),
        k: g.k,
        n: g.n,
        width: crate::exl3_format::Width { halves: g.halves },
        codebook: g.codebook,
        suh_format: scale_format,
        svh_format: scale_format,
        tile_k_stride: 0,
        tile_n_stride: 0,
    };
    matrix.validate()?;
    Ok(Owned { matrix, buffers })
}

fn copy(device: &Device, bytes: &[u8]) -> Buffer {
    device.buffer_with_data(bytes)
}
