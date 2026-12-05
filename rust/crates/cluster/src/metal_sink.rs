//! Loading into Metal: every mapped range becomes a no-copy buffer in
//! one residency set; a tensor is (buffer, offset).
//!
//! Port of `zig/src/cluster/metal_sink.zig` (84 lines). The sink rides
//! the metal crate's `buffer_no_copy`/`residency_set` (the T176-era
//! device surface); the loader's mapped views become shared-untracked
//! no-copy buffers.

use crate::loader::{self, LoaderError, Range};
use tensorfold_metal::device::{Buffer, Device};
use tensorfold_metal::residency::ResidencySet;
use tensorfold_metal::MTLResourceOptions;

/// One loaded range's buffer (upstream metal_sink.zig:8 Placed).
#[derive(Clone)]
pub struct Placed {
    pub range: Range,
    pub view_offset: u64,
    pub buffer: Buffer,
}

/// The Metal sink (upstream metal_sink.zig:10 Sink — the residency set
/// when the OS has them, macOS 15+; buffers work without one).
pub struct Sink {
    device: Device,
    set: Option<ResidencySet>,
    placed: Vec<Placed>,
}

impl Sink {
    /// A residency set at `capacity` when the OS has them (upstream
    /// metal_sink.zig:17 init).
    pub fn new(device: &Device, capacity: usize) -> Sink {
        Sink {
            device: device.clone(),
            set: device.residency_set(capacity).ok(),
            placed: Vec::new(),
        }
    }

    /// The loader's sink over this (upstream metal_sink.zig:27 sink).
    pub fn sink(&mut self) -> &mut (dyn loader::Sink + '_) {
        self
    }

    /// Make every buffer resident before the first round (the wired
    /// bytes are what the plan budgeted) (upstream metal_sink.zig:41
    /// commit).
    pub fn commit(&self) {
        if let Some(set) = &self.set {
            set.commit();
            set.request_residency();
        }
    }

    /// The buffer and byte offset where file `file`'s byte `offset`
    /// lives, when this rank loaded it (upstream metal_sink.zig:48
    /// find).
    pub fn find(&self, file: u32, offset: u64) -> Option<(&Buffer, u64)> {
        for p in &self.placed {
            if p.range.file != file
                || offset < p.range.offset
                || offset >= p.range.offset + p.range.len
            {
                continue;
            }
            return Some((&p.buffer, offset - p.view_offset));
        }
        None
    }

    /// The loaded placements (the engine's tensor binding walks them).
    pub fn placed(&self) -> &[Placed] {
        &self.placed
    }
}

impl loader::Sink for Sink {
    fn run(&mut self, r: Range, view_offset: u64, view: &[u8]) -> Result<(), LoaderError> {
        // the shared + untracked options every resident weight buffer
        // carries (upstream's ResourceOptions.shared | untracked)
        let opts: MTLResourceOptions =
            MTLResourceOptions::StorageModeShared
                | MTLResourceOptions::HazardTrackingModeUntracked;
        let buffer = self
            .device
            .buffer_no_copy(view.as_ptr() as *mut u8, view.len(), opts)
            .map_err(|_| LoaderError::SizeMismatch)?;
        if let Some(set) = &self.set {
            set.add(&buffer);
        }
        self.placed.push(Placed {
            range: r,
            view_offset,
            buffer,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{self, Spec};
    use crate::probe_fixtures;

    #[test]
    fn loaded_ranges_are_no_copy_metal_buffers_whose_bytes_are_the_files_in_one_residency_set() {
        // upstream metal_sink.zig:57's test
        let dir = std::env::temp_dir().join(format!(
            "tf-metal-sink-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = checkpoint::image(&[
            Spec {
                name: "model.layers.0.mlp.experts.0.down_proj.weight",
                dtype: "U8",
                shape: &[64, 1024],
                fill: 3,
            },
            Spec {
                name: "model.layers.0.mlp.experts.1.down_proj.weight",
                dtype: "U8",
                shape: &[64, 1024],
                fill: 4,
            },
        ])
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), &img).unwrap();
        let ts = checkpoint::parse_header(0, &img).unwrap();
        let files = vec![checkpoint::File {
            name: "model.safetensors".to_string(),
            size: img.len() as u64,
            sha256: None,
        }];
        let Some(gpu) = tensorfold_metal::device::Gpu::open() else {
            eprintln!("no Metal device: the metal sink skips");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let mut s = Sink::new(gpu.device(), 16);
        let ranges = [Range {
            file: 0,
            offset: ts[1].start,
            len: ts[1].bytes,
        }];
        // the load's source is None: the file is local
        let rep = loader::load(
            &dir,
            loader::Options {
                files: &files,
                chunk: 64 << 20,
                verify: false,
            },
            &ranges,
            None,
            s.sink(),
            None,
        )
        .unwrap();
        s.commit();
        let (buffer, at) = s.find(0, ts[1].start).expect("the range placed");
        let bytes = buffer.host_bytes(at as usize, ts[1].bytes as usize);
        for b in bytes {
            assert_eq!(*b, 4);
        }
        assert!(s.find(0, ts[0].start).is_none());
        if let Some(set) = &s.set {
            assert_eq!(set.count(), 1);
        }
        drop(rep);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = probe_fixtures::DOMAIN_A0;
    }
}
