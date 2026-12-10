//! The decode frame's buffers (upstream `families/qwen27/gpu_frame.zig`, 58
//! lines) — the 33 buffers a round touches, sized from the config. The
//! upstream file sits beside model.zig; the port keeps its name.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device, MTLResourceOptions};

use crate::config::Config;
use crate::glue_gpu::Ref;

/// Why a frame refused (upstream gpu_frame.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadFrameRows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the frame's rows are wrong")
    }
}

impl std::error::Error for Error {}

/// The frame's buffer fields (upstream gpu_frame.zig:7  Field).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
#[allow(dead_code)] // the fields the round walks read in order
pub enum Field {
    Ids = 0,
    Dims = 1,
    Positions = 2,
    Hidden = 3,
    Residual = 4,
    Input = 5,
    Sums = 6,
    Mixed = 7,
    MixerOut = 8,
    Output = 9,
    Z = 10,
    A = 11,
    B = 12,
    Query = 13,
    Key = 14,
    Value = 15,
    NormQuery = 16,
    NormKey = 17,
    QGate = 18,
    Gate = 19,
    Up = 20,
    Activated = 21,
    ActSums = 22,
    Logits = 23,
    Drawn = 24,
    Eps = 25,
    Parents = 26,
    Windows = 27,
    RowSlots = 28,
    Segments = 29,
    Keeps = 30,
    KeptRows = 31,
    RotatedKey = 32,
}

pub const FIELD_COUNT: usize = 33;
/// The most rows a frame takes (upstream gpu_frame.zig:10 max_rows).
pub const MAX_ROWS: usize = 2048;

/// The frame (upstream gpu_frame.zig:9  Frame).
pub struct Frame {
    pub buffers: Vec<Buffer>,
    pub capacity: u32,
    pub config: Config,
}

impl Frame {
    pub fn init(device: &Device, config: &Config, capacity: u32) -> Result<Frame, Error> {
        if capacity == 0 || capacity > 128 {
            return Err(Error::BadFrameRows);
        }
        let mp = 16 * capacity.div_ceil(16) as usize;
        let cap = capacity as usize;
        let hidden = config.hidden;
        let inter = config.intermediate;
        let gdn_v = config.gdn_value_dim();
        let gdn_qkv = config.gdn_qkv_dim();
        let q = config.q_dim();
        let kv = config.kv_dim();
        let widths: [usize; FIELD_COUNT] = [
            cap * 4,
            8 * 4,
            cap * 4,
            cap * hidden * 2,
            cap * hidden * 2,
            cap * hidden * 2,
            mp * hidden.max(inter.max(gdn_v)) / 64 * 4,
            cap * gdn_qkv.max(q.max(2 * inter.max(gdn_v + 2 * config.v_heads))) * 2,
            cap * gdn_v * 2,
            cap * hidden * 2,
            cap * gdn_v * 2,
            cap * config.v_heads * 2,
            cap * config.v_heads * 2,
            cap * config.heads * config.head_dim * 2,
            cap * kv * 2,
            cap * kv * 2,
            cap * config.heads * config.head_dim * 2,
            cap * kv * 2,
            cap * q * 2,
            cap * inter * 2,
            cap * inter * 2,
            cap * inter * 2,
            mp * inter / 64 * 4,
            cap * config.vocab * 2,
            cap * 4,
            4,
            cap * 4,
            cap * config.conv_kernel * 4,
            cap * 4,
            64 * 16,
            64 * 16,
            cap * 4,
            cap * kv * 2,
        ];
        const LIST: [Field; 33] = [
            Field::Ids,
            Field::Dims,
            Field::Positions,
            Field::Hidden,
            Field::Residual,
            Field::Input,
            Field::Sums,
            Field::Mixed,
            Field::MixerOut,
            Field::Output,
            Field::Z,
            Field::A,
            Field::B,
            Field::Query,
            Field::Key,
            Field::Value,
            Field::NormQuery,
            Field::NormKey,
            Field::QGate,
            Field::Gate,
            Field::Up,
            Field::Activated,
            Field::ActSums,
            Field::Logits,
            Field::Drawn,
            Field::Eps,
            Field::Parents,
            Field::Windows,
            Field::RowSlots,
            Field::Segments,
            Field::Keeps,
            Field::KeptRows,
            Field::RotatedKey,
        ];
        let mut buffers = Vec::with_capacity(widths.len());
        for (bytes, field) in widths.iter().zip(LIST) {
            let mut b = device.buffer_with_options((*bytes).max(16), MTLResourceOptions::StorageModeShared);
            if field == Field::Eps {
                b.bytes_mut()[..4].copy_from_slice(&config.eps.to_le_bytes());
            }
            buffers.push(b);
        }
        Ok(Frame { buffers, capacity, config: config.clone() })
    }

    pub fn get(&self, field: Field) -> Ref {
        Ref { buffer: self.buffers[field as usize].clone(), offset: 0 }
    }

    /// The ids, positions and dims for a set of rows (upstream
    /// gpu_frame.zig:50  setRows).
    pub fn set_rows(&self, ids: &[u32], positions: &[i32]) -> Result<(), Error> {
        if ids.is_empty() || ids.len() > self.capacity as usize || positions.len() != ids.len() {
            return Err(Error::BadFrameRows);
        }
        {
            let mut ids_ref = self.get(Field::Ids);
            let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            ids_ref.buffer.bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        {
            let mut pos_ref = self.get(Field::Positions);
            let bytes: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
            pos_ref.buffer.bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        {
            let mut dims_ref = self.get(Field::Dims);
            let mut dims = [0i32; 8];
            dims[0] = ids.len() as i32;
            dims[1] = (16 * ids.len().div_ceil(16)) as i32;
            let bytes: Vec<u8> = dims.iter().flat_map(|v| v.to_le_bytes()).collect();
            dims_ref.buffer.bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        Ok(())
    }
}
