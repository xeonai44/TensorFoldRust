//! The shared safetensors index read into Metal buffers: one shared buffer
//! a shard, each tensor at its data offset.
//!
//! Port of `zig/src/core/checkpoint_metal.zig` (220 lines) — macOS-gated
//! (the Metal host). The parallel pread rides a small thread pool (upstream
//! spawns 8 threads over the destination's chunks).

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::os::fd::AsRawFd;

use tensorfold_metal::{Buffer, Device, MTLResourceOptions};
use tensorfold_safetensors::{DType, SafeTensors};

/// Why a Metal checkpoint read refused (upstream checkpoint_metal.zig's
/// error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    OpenFailed,
    ShortRead,
    MissingTensor(String),
    DuplicateTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::OpenFailed => write!(f, "the shard failed to open"),
            Error::ShortRead => write!(f, "the shard ended early"),
            Error::MissingTensor(name) => write!(f, "checkpoint has no tensor {name}"),
            Error::DuplicateTensor => write!(f, "the shard names a tensor twice"),
        }
    }
}

impl std::error::Error for Error {}

/// A resident tensor: a view into its shard's buffer (upstream
/// checkpoint_metal.zig:7  Tensor).
#[derive(Clone)]
pub struct Tensor {
    pub buffer: Buffer,
    pub offset: usize,
    pub bytes: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl Tensor {
    /// The tensor's bytes as host memory — shared storage (upstream
    /// checkpoint_metal.zig:17  host).
    pub fn host<T>(&self) -> &[T] {
        let base = unsafe { self.buffer.as_ptr().add(self.offset) };
        assert_eq!(base as usize % std::mem::align_of::<T>(), 0, "the tensor's offset is aligned");
        unsafe { std::slice::from_raw_parts(base as *const T, self.bytes / std::mem::size_of::<T>()) }
    }
}

struct Shard {
    /// the shard's buffer, held for the tensors' views (the port's Buffer
    /// frees on drop, upstream's deinit mirrors it)
    #[allow(dead_code)]
    buffer: Buffer,
    bytes: usize,
}

/// The checkpoint (upstream checkpoint_metal.zig:27  Checkpoint).
pub struct Checkpoint {
    shards: Vec<Shard>,
    tensors: HashMap<String, Tensor>,
}

impl Checkpoint {
    pub fn init() -> Checkpoint {
        Checkpoint { shards: Vec::new(), tensors: HashMap::new() }
    }

    /// Read `path`'s tensors, each named `prefix ++ name` (upstream
    /// checkpoint_metal.zig:34  addFile).
    pub fn add_file(&mut self, device: &Device, path: &str, prefix: &str) -> Result<(), Error> {
        self.add_file_selected(device, path, prefix, None)
    }

    /// Load only `selected`'s tensor namespace and its contiguous data
    /// region; names retain the caller's prefix (upstream
    /// checkpoint_metal.zig:38  addFileSelected).
    pub fn add_file_selected(
        &mut self,
        device: &Device,
        path: &str,
        prefix: &str,
        selected: Option<&str>,
    ) -> Result<(), Error> {
        let file = std::fs::File::open(path).map_err(|_| Error::OpenFailed)?;
        let fd = file.as_raw_fd();
        let mut head = [0u8; 8];
        read_all(fd, &mut head, 0)?;
        let header_len = u64::from_le_bytes(head) as usize;
        let mut header = vec![0u8; header_len];
        read_all(fd, &mut header, 8)?;
        let data_len = file.metadata().map_err(|_| Error::OpenFailed)?.len() as usize
            - 8
            - header_len;
        // the parse reads the whole file image (the 8-byte length prefix,
        // the header, the data region)
        let mut whole = head.to_vec();
        whole.extend_from_slice(&header);
        whole.extend(std::iter::repeat_n(0u8, data_len));
        let st = SafeTensors::parse_prefix(&whole, selected.unwrap_or(""))
            .map_err(|_| Error::ShortRead)?;
        // the selected namespace's contiguous region, or the whole data
        let mut begin = if selected.is_none() { 0 } else { usize::MAX };
        let mut limit = 0usize;
        for (_, e) in st.entries() {
            begin = begin.min(e.start);
            limit = limit.max(e.end);
        }
        if selected.is_some() && begin == usize::MAX {
            return Ok(()); // the namespace has no tensors
        }
        let bytes = if selected.is_none() { data_len } else { limit - begin };
        let mut buffer = device.buffer_with_options(bytes.max(16), options());
        read_parallel(fd, buffer.as_mut_ptr_bytes(), 8 + header_len + begin)?;
        self.shards.push(Shard { buffer: buffer.clone(), bytes });
        for (name, e) in st.entries() {
            let t = Tensor {
                buffer: buffer.clone(),
                offset: e.start - begin,
                bytes: e.end - e.start,
                dtype: e.dtype,
                shape: e.shape.to_vec(),
            };
            let key = format!("{prefix}{name}");
            if self.tensors.insert(key.clone(), t).is_some() {
                return Err(Error::DuplicateTensor);
            }
        }
        Ok(())
    }

    /// The named tensors (upstream's `tensors` map, read-only).
    pub fn tensors(&self) -> &std::collections::HashMap<String, Tensor> {
        &self.tensors
    }

    pub fn get(&self, name: &str) -> Result<Tensor, Error> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| Error::MissingTensor(name.to_string()))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Hold a buffer made after loading as a shard: the checkpoint frees it
    /// (upstream checkpoint_metal.zig:82  own).
    pub fn own(&mut self, buffer: Buffer, bytes: usize) {
        self.shards.push(Shard { buffer, bytes });
    }

    /// Name `t`, in place of any tensor already of that name (upstream
    /// checkpoint_metal.zig:89  set).
    pub fn set(&mut self, name: &str, t: Tensor) {
        self.tensors.insert(name.to_string(), t);
    }

    /// Bytes held in shard buffers (upstream checkpoint_metal.zig:97
    /// residentBytes).
    pub fn resident_bytes(&self) -> usize {
        self.shards.iter().map(|s| s.bytes).sum()
    }
}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// pread whole, restarts on short reads (upstream checkpoint_metal.zig:104
/// readAll).
fn read_all(fd: i32, dest: &mut [u8], at: usize) -> Result<(), Error> {
    let mut done = 0usize;
    while done < dest.len() {
        let n = unsafe {
            libc::pread(
                fd,
                dest[done..].as_mut_ptr() as *mut libc::c_void,
                dest.len() - done,
                (at + done) as libc::off_t,
            )
        };
        if n <= 0 {
            return Err(Error::ShortRead);
        }
        done += n as usize;
    }
    Ok(())
}

/// pread `dest.len` bytes from `at` on 8 threads (page cache or disk, the
/// copy is the load's main cost; upstream checkpoint_metal.zig:127
/// readParallel).
fn read_parallel(fd: i32, dest: &mut [u8], at: usize) -> Result<(), Error> {
    const N_THREADS: usize = 8;
    let chunk = dest.len().div_ceil(N_THREADS);
    let total = dest.len();
    let bounds: Vec<(usize, usize)> = (0..N_THREADS)
        .map(|i| {
            let lo = (i * chunk).min(total);
            let hi = (lo + chunk).min(total);
            (lo, hi)
        })
        .filter(|(lo, hi)| lo < hi)
        .collect();
    let starts: Vec<usize> = bounds.iter().map(|(lo, _)| *lo).collect();
    // each chunk's mutable view split off the whole slice, disjointly
    let mut parts: Vec<&mut [u8]> = Vec::with_capacity(bounds.len());
    let mut rest: &mut [u8] = dest;
    let mut consumed = 0usize;
    for (lo, hi) in bounds {
        let skip = lo - consumed;
        let (_, after) = rest.split_at_mut(skip);
        let (part, tail) = after.split_at_mut(hi - lo);
        parts.push(part);
        rest = tail;
        consumed = hi;
    }
    std::thread::scope(|scope| {
        let mut failed = false;
        for (part, start) in parts.iter_mut().zip(starts.iter()) {
            let part_at = at + start;
            let handle = scope.spawn(move || read_all(fd, part, part_at));
            if handle.join().is_err() {
                failed = true;
            }
        }
        if failed {
            Err(Error::ShortRead)
        } else {
            Ok(())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Full and selected checkpoint views retain data, ownership and
    /// relative offsets (upstream's test).
    #[test]
    fn the_checkpoint_views_pin() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the checkpoint test skips");
            return;
        };
        let device = gpu.device().clone();
        let dir = std::env::temp_dir().join(format!("cpmetal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let header = r#"{"padding":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
 "text.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[4,28]},
 "text.scales":{"dtype":"BF16","shape":[1],"data_offsets":[28,30]}}"#;
        let mut data = vec![0u8; 8 + header.len() + 30];
        data[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        data[8..8 + header.len()].copy_from_slice(header.as_bytes());
        for (i, b) in data[8 + header.len()..].iter_mut().enumerate() {
            *b = i as u8;
        }
        std::fs::write(dir.join("fixture.safetensors"), &data).unwrap();
        let path = dir.join("fixture.safetensors");
        let path = path.to_str().unwrap();

        let mut full = Checkpoint::init();
        full.add_file(&device, path, "").unwrap();
        let mut selected = Checkpoint::init();
        selected.add_file_selected(&device, path, "", Some("text.")).unwrap();
        assert_eq!(30, full.resident_bytes());
        assert_eq!(26, selected.resident_bytes());
        let a = full.get("text.weight").unwrap();
        let b = selected.get("text.weight").unwrap();
        assert_eq!(4, a.offset);
        assert_eq!(0, b.offset);
        assert_eq!(a.host::<u32>(), b.host::<u32>());
        assert_eq!(
            full.get("text.scales").unwrap().host::<u16>(),
            selected.get("text.scales").unwrap().host::<u16>()
        );
        assert!(!selected.has("padding"));
        // the selected view re-reads: a duplicate refuses
        assert!(matches!(
            selected.add_file_selected(&device, path, "", Some("text.")),
            Err(Error::DuplicateTensor)
        ));
        // an absent namespace adds nothing
        selected.add_file_selected(&device, path, "", Some("absent.")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
