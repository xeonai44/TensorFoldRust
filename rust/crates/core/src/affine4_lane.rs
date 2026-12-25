//! Prepared affine q4 words use the existing shared lane packing and
//! encode contract.
//!
//! Port of `zig/src/core/affine4_lane.zig` (31 lines) — the adapter over
//! the shared lane projection. macOS-gated (the lane machinery is).

#![cfg(target_os = "macos")]

use tensorfold_metal::{Device, Encoder, MTLResourceOptions};

use crate::affine4::Prepared;
use crate::lane_projection as lane;

/// Why an adapter refused (upstream affine4_lane.zig rides the lane error
/// set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadAdapterShape,
    BadAdapterPack,
    BadAdapterGpu,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadAdapterShape => "the prepared matrix's shape is unsupported",
            Error::BadAdapterPack => "the prepared matrix refused to pack",
            Error::BadAdapterGpu => "the prepared matrix's projection refused to build",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The packed adapter (upstream affine4_lane.zig:6  Adapter).
pub struct Adapter {
    pub projection: lane::Projection,
    pub words: tensorfold_metal::Buffer,
    pub metadata: tensorfold_metal::Buffer,
}

impl Adapter {
    /// With `order`, the words are rewritten into reg_layout and encode on
    /// the reg kernel — same output words (upstream affine4_lane.zig:9
    /// init).
    pub fn init(
        device: &Device,
        prepared: &Prepared,
        sk: usize,
        order: Option<&lane::RegOrder>,
    ) -> Result<Adapter, Error> {
        let layout = lane::Layout {
            n: prepared.n,
            k: prepared.k,
            format: lane::Format { bits: 4, group: 64 },
            sk,
            pf: 1,
            ranges: &[],
            groups: None,
            output: lane::Output::Bf16,
            precompute_sums: true,
            cooperative: order.is_none(),
            reg: order.is_some(),
            ..Default::default()
        };
        let _ = layout.validate();
        let options =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let mut words =
            device.buffer_with_options(layout.weight_words() * 4, options);
        let mut metadata =
            device.buffer_with_options(layout.metadata_elements() * 2, options);
        {
            let words_slice: &mut [u32] = unsafe {
                std::slice::from_raw_parts_mut(
                    words.bytes_mut().as_mut_ptr() as *mut u32,
                    layout.weight_words(),
                )
            };
            let metadata_slice: &mut [u16] = unsafe {
                std::slice::from_raw_parts_mut(
                    metadata.bytes_mut().as_mut_ptr() as *mut u16,
                    layout.metadata_elements(),
                )
            };
            lane::pack(
                &layout,
                &prepared.words,
                &prepared.scales,
                &prepared.biases,
                words_slice,
                metadata_slice,
            )
            .map_err(|_| Error::BadAdapterPack)?;
        }
        if let Some(order) = order {
            let refs: [lane::Order<'_>; 1] = [lane::Order {
                w: lane::Ref { buf: &words, off: 0 },
                n: prepared.n,
                k: prepared.k,
            }];
            order.run(&refs).map_err(|_| Error::BadAdapterGpu)?;
        }
        let projection = lane::Projection::init(device, &layout)
            .map_err(|_| Error::BadAdapterGpu)?;
        Ok(Adapter { projection, words, metadata })
    }

    /// The encode (upstream affine4_lane.zig:28  encode).
    pub fn encode(
        &self,
        e: &Encoder<'_>,
        x: lane::Ref<'_>,
        y: lane::Ref<'_>,
        rows: u32,
    ) -> Result<(), Error> {
        let w = lane::Ref { buf: &self.words, off: 0 };
        let sb = lane::Ref { buf: &self.metadata, off: 0 };
        self.projection
            .encode(e, x, w, sb, y, rows)
            .map_err(|_| Error::BadAdapterGpu)
    }
}
