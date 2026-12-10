//! One safetensors file mapped read-only; tensors above core's max rank and
//! unnamed dtypes stay out of its index.
//!
//! Port of `zig/src/families/qwen3_5/weights/shard.zig` (96 lines).

use std::collections::HashMap;
use tensorfold_safetensors::{Entry, ParseOptions, Tensor, Unsupported, parse_header_options};

/// The shard's refusals, the header's own.
pub type Error = tensorfold_safetensors::Error;

/// One mapped shard of a checkpoint.
pub struct Shard {
    map: memmap2::Mmap,
    data: usize,
    pub names: HashMap<String, Entry>,
}

impl Shard {
    /// Map `path` read-only and index its header (shard.zig:17 open).
    ///
    /// # Errors
    /// [`Error::BadSafetensors`] for an unopenable, short or malformed file.
    pub fn open(path: &std::path::Path) -> Result<Shard, Error> {
        let file = std::fs::File::open(path).map_err(|_| Error::BadSafetensors)?;
        let len = file.metadata().map_err(|_| Error::BadSafetensors)?.len() as usize;
        if len < 8 {
            return Err(Error::BadSafetensors);
        }
        // SAFETY: the file is opened read-only and nothing writes it here.
        let map = unsafe { memmap2::MmapOptions::new().len(len).map(&file) }
            .map_err(|_| Error::BadSafetensors)?;
        let header_len = tensorfold_safetensors::header_size(
            u64::from_le_bytes(map[..8].try_into().expect("8 bytes")),
            len as u64,
        )
        .map_err(|_| Error::BadSafetensors)?;
        let json =
            std::str::from_utf8(&map[8..][..header_len]).map_err(|_| Error::BadSafetensors)?;
        // the unsupported layouts are left out of the index, not refused
        let names = parse_header_options(
            json,
            len - 8 - header_len,
            ParseOptions {
                prefixes: &[],
                unsupported: Unsupported::Omit,
            },
        )
        .map_err(|_| Error::BadSafetensors)?
        .into_iter()
        .collect();
        Ok(Shard {
            map,
            data: 8 + header_len,
            names,
        })
    }

    /// Drops data bytes `[begin, end)` from this mapping on Linux, the page
    /// cache keeping them (shard.zig:39 release). Off Linux it is a no-op, as
    /// upstream's is; the port's Linux advice is unported while the CUDA
    /// machine is the only Linux target.
    pub fn release(&self, _begin: usize, _end: usize) {}

    /// The tensor named `name`, or none.
    pub fn get(&self, name: &str) -> Option<Tensor<'_>> {
        let e = self.names.get(name)?;
        Some(Tensor {
            dtype: e.dtype,
            shape: &e.shape,
            data: &self.map[self.data + e.start..self.data + e.end],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};

    /// A shard maps its tensors by name and leaves an unsupported rank out
    /// (shard.zig:17).
    #[test]
    fn a_shard_maps_its_tensors_and_leaves_unsupported_ones_out() {
        let dir = std::env::temp_dir().join(format!("fz-shard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.safetensors");
        let payload = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let entries = [
            FixtureEntry {
                name: "a",
                dtype: "U8",
                shape: &[8],
                bytes: &payload,
            },
            FixtureEntry {
                name: "patch",
                dtype: "BF16",
                shape: &[1, 1, 1, 1, 1, 1],
                bytes: &[0, 0],
            },
        ];
        checkpoint_fixture::write(&path, &entries).unwrap();
        let shard = Shard::open(&path).unwrap();
        assert_eq!(shard.get("a").unwrap().data, payload);
        assert!(shard.get("patch").is_none());
        assert!(shard.get("missing").is_none());
        shard.release(0, 8);
        assert_eq!(shard.get("a").unwrap().data, payload);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
