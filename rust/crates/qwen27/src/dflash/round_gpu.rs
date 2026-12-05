//! Target picks and tree acceptance run on the GPU with one bounded result
//! readback.
//!
//! Port of `zig/src/families/qwen27/dflash/round_gpu.zig` (44 lines) — the
//! matcher over the tree-round ops. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_core::tree_round as contract;
use tensorfold_core::tree_round_gpu;
use tensorfold_metal::{Buffer, Device, Encoder, MTLResourceOptions};

/// Why a round's shape or GPU refused (upstream round_gpu.zig's error set
/// over the shared one).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadRoundShape,
    InvalidTargetDraftRound,
    RoundGpu,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadRoundShape => "the round's shape is unsupported",
            Error::InvalidTargetDraftRound => "the round's result is invalid",
            Error::RoundGpu => "the matcher's GPU walk refused",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// The matcher (upstream round_gpu.zig:9  Matcher).
pub struct Matcher {
    pub ops: tree_round_gpu::Ops,
    buffers: [Buffer; 5],
}

impl Matcher {
    pub fn init(device: &Device) -> Result<Matcher, Error> {
        let ops = tree_round_gpu::Ops::init(device).map_err(|_| Error::RoundGpu)?;
        let sizes: [usize; 5] = [
            16 * 4,
            16 * 4,
            16 * std::mem::size_of::<contract::Pick>(),
            16 * 4,
            std::mem::size_of::<contract::RoundResult>(),
        ];
        let mut buffers: Vec<Buffer> = Vec::with_capacity(5);
        for bytes in sizes {
            buffers.push(device.buffer_with_options(bytes, options()));
        }
        Ok(Matcher {
            ops,
            buffers: match <[Buffer; 5]>::try_from(buffers) {
                Ok(a) => a,
                Err(_) => unreachable!("five buffers"),
            },
        })
    }

    /// The picks' argmax and the verified-tree match, encoded (upstream
    /// round_gpu.zig:24  encode).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        e: &Encoder<'_>,
        logits: &tree_round_gpu::Ref<'_>,
        ids: &[u32],
        parents: &[i32],
        vocab: u32,
        budget: u32,
        eos: &[u32],
    ) -> Result<contract::Match, Error> {
        if ids.is_empty() || ids.len() > 16 || parents.len() != ids.len() || eos.len() > 16 {
            return Err(Error::BadRoundShape);
        }
        self.buffers[0].bytes_mut()[..ids.len() * 4].copy_from_slice(by_u32(ids));
        let parents_bytes: Vec<u8> = parents
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect();
        self.buffers[1].bytes_mut()[..parents_bytes.len()].copy_from_slice(&parents_bytes);
        self.buffers[3].bytes_mut()[..eos.len() * 4].copy_from_slice(by_u32(eos));
        let shape = contract::Match {
            rows: ids.len() as u32,
            vocab,
            budget,
            eos_count: eos.len() as u32,
        };
        self.ops
            .argmax(
                e,
                logits,
                &tree_round_gpu::Ref {
                    buf: &self.buffers[2],
                    off: 0,
                },
                contract::Argmax {
                    rows: shape.rows,
                    vocab,
                    stride: vocab,
                },
            )
            .map_err(|_| Error::RoundGpu)?;
        e.barrier();
        let tokens = tree_round_gpu::Ref { buf: &self.buffers[0], off: 0 };
        let parents = tree_round_gpu::Ref { buf: &self.buffers[1], off: 0 };
        let picks = tree_round_gpu::Ref { buf: &self.buffers[2], off: 0 };
        let eos_ref = tree_round_gpu::Ref { buf: &self.buffers[3], off: 0 };
        let result = tree_round_gpu::Ref { buf: &self.buffers[4], off: 0 };
        self.ops
            .round(
                e,
                &tokens,
                &parents,
                &picks,
                if eos.is_empty() { None } else { Some(&eos_ref) },
                &result,
                shape,
            )
            .map_err(|_| Error::RoundGpu)?;
        e.barrier();
        Ok(shape)
    }

    /// The result buffer's view (upstream's `m.buffers[4]` field).
    pub fn buffer(&self, index: usize) -> Buffer {
        self.buffers[index].clone()
    }

    /// The result buffer's borrowed view (the lanes backend's keep).
    pub fn buffer_ref(&self, index: usize) -> &Buffer {
        &self.buffers[index]
    }

    /// The result's raw bytes (the lanes backend's readback).
    pub fn result_bytes(&self) -> &[u8] {
        self.buffers[4].bytes()
    }

    /// The result's write (the lanes backend's host-built keep metadata).
    pub fn write_result(&mut self, result: &contract::RoundResult) {
        let bytes: Vec<u8> = unsafe {
            std::slice::from_raw_parts(
                (result as *const contract::RoundResult) as *const u8,
                std::mem::size_of::<contract::RoundResult>(),
            )
        }
        .to_vec();
        self.buffers[4].bytes_mut().copy_from_slice(&bytes);
    }

    /// The result's readback (upstream round_gpu.zig:44  read).
    pub fn read(&self, shape: contract::Match) -> Result<contract::Decoded, Error> {
        let bytes = self.buffers[4].bytes();
        let result: contract::RoundResult = unsafe {
            std::ptr::read(bytes.as_ptr() as *const contract::RoundResult)
        };
        let decoded = contract::decode(&result, shape).map_err(|_| Error::RoundGpu)?;
        if decoded.status != contract::Status::Ok {
            return Err(Error::InvalidTargetDraftRound);
        }
        Ok(decoded)
    }
}

fn by_u32(slice: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}
