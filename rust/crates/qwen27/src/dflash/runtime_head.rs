//! Whole-tile draft vocabulary spans preserve the borrowed target head's
//! arithmetic and map columns back to token IDs.
//!
//! Port of `zig/src/families/qwen27/dflash/runtime_head.zig` (97 lines) —
//! the target head's draft-vocabulary spans, restacked. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device, MTLResourceOptions};

use crate::gpu_weights::{self, Linear};

/// The draft vocabulary's spans (upstream runtime_head.zig:5  spans).
pub const SPANS: [[u32; 2]; 2] = [[0, 98304], [248032, 248320]];

/// The restacked head's rows (upstream runtime_head.zig:6  width).
pub const WIDTH: u32 = 98592;

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// Why a draft head refused (upstream runtime_head.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadDraftHead,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the draft head's shape is unsupported")
    }
}

impl std::error::Error for Error {}

/// The restacked head (upstream runtime_head.zig:8  Head).
pub struct Head {
    pub linear: Linear,
    pub ids: Option<Buffer>,
    owned: Vec<Buffer>,
}

impl Head {
    /// The source head's spans, restacked (upstream runtime_head.zig:12
    /// init). Any other width rides unchanged.
    pub fn init(device: &Device, source: &Linear) -> Result<Head, Error> {
        let mut head = Head {
            linear: clone_linear(source),
            ids: None,
            owned: Vec::new(),
        };
        if source.n != 248320 {
            return Ok(head);
        }
        if source.tile != 32 || source.k % 64 != 0 {
            return Err(Error::BadDraftHead);
        }
        if let Some(raw) = &source.raw {
            if raw.bits != 4 || raw.group != 64 {
                return Err(Error::BadDraftHead);
            }
        }
        let k = source.k as usize;
        let input_words = match &source.raw {
            Some(raw) => raw.w.clone(),
            None => source.words.clone(),
        };
        let input_offset = match &source.raw {
            Some(raw) => raw.w_off,
            None => 0,
        };
        let groups = k / 64;
        let mut words = head.allocate(device, WIDTH as usize * k / 2);
        {
            let mut destination = 0usize;
            let input = input_words.bytes();
            let out = words.bytes_mut();
            for span in SPANS {
                let rows = (span[1] - span[0]) as usize;
                let first = input_offset + span[0] as usize * k / 2;
                out[destination * k / 2..][..rows * k / 2]
                    .copy_from_slice(&input[first..][..rows * k / 2]);
                destination += rows;
            }
        }
        head.linear.n = WIDTH;
        head.linear.words = words.clone();
        if let Some(raw) = &source.raw {
            let mut scales = head.allocate(device, WIDTH as usize * groups * 2);
            let mut biases = head.allocate(device, WIDTH as usize * groups * 2);
            let mut destination = 0usize;
            {
                let out_scales = scales.bytes_mut();
                let out_biases = biases.bytes_mut();
                let in_scales = raw.scales.bytes();
                let in_biases = raw.biases.bytes();
                for span in SPANS {
                    let bytes = (span[1] - span[0]) as usize * groups * 2;
                    let first = span[0] as usize * groups * 2;
                    out_scales[destination * groups * 2..][..bytes].copy_from_slice(
                        &in_scales[raw.s_off + first..][..bytes],
                    );
                    out_biases[destination * groups * 2..][..bytes].copy_from_slice(
                        &in_biases[raw.b_off + first..][..bytes],
                    );
                    destination += (span[1] - span[0]) as usize;
                }
            }
            head.linear.raw = Some(gpu_weights::row::Weights {
                w: words.clone(),
                w_off: 0,
                scales: scales.clone(),
                s_off: 0,
                biases: biases.clone(),
                b_off: 0,
                n: WIDTH as usize,
                k,
                group: raw.group,
                bits: raw.bits,
                sum: raw.sum,
            });
            head.linear.raw
                .as_mut()
                .unwrap()
                .validate()
                .map_err(|_| Error::BadDraftHead)?;
            head.linear.pairs = scales;
        } else {
            let mut pairs = head.allocate(device, WIDTH as usize * groups * 4);
            let in_pairs = source.pairs.bytes();
            let out_pairs = pairs.bytes_mut();
            for g in 0..groups {
                let mut destination = 0usize;
                for span in SPANS {
                    let bytes = (span[1] - span[0]) as usize * 4;
                    let first = (g * source.n as usize + span[0] as usize) * 4;
                    out_pairs[(g * WIDTH as usize + destination) * 4..][..bytes]
                        .copy_from_slice(&in_pairs[first..][..bytes]);
                    destination += (span[1] - span[0]) as usize;
                }
            }
            head.linear.pairs = pairs;
        }
        let mut ids = head.allocate(device, WIDTH as usize * 4);
        {
            let bytes = ids.bytes_mut();
            let ids_slice: &mut [u32] = unsafe {
                std::slice::from_raw_parts_mut(
                    bytes.as_mut_ptr() as *mut u32,
                    WIDTH as usize,
                )
            };
            let mut destination = 0usize;
            for span in SPANS {
                for id in span[0]..span[1] {
                    ids_slice[destination] = id;
                    destination += 1;
                }
            }
        }
        head.ids = Some(ids);
        Ok(head)
    }

    fn allocate(&mut self, device: &Device, bytes: usize) -> Buffer {
        let buffer = device.buffer_with_options(bytes, options());
        self.owned.push(buffer.clone());
        buffer
    }
}

fn clone_linear(source: &Linear) -> Linear {
    Linear {
        words: source.words.clone(),
        pairs: source.pairs.clone(),
        n: source.n,
        k: source.k,
        tile: source.tile,
        slices: source.slices,
        raw: source.raw.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draft vocabulary includes both stock spans and excludes their gap
    /// (upstream runtime_head.zig's test).
    #[test]
    fn draft_vocabulary_includes_both_stock_spans_and_excludes_their_gap() {
        assert_eq!(
            WIDTH,
            SPANS[0][1] - SPANS[0][0] + SPANS[1][1] - SPANS[1][0]
        );
        for span in SPANS {
            assert!(span[0] < span[1]);
            assert_eq!(0, span[0] % 32);
            assert_eq!(0, span[1] % 32);
        }
    }
}
