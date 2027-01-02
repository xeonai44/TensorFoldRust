//! The device, its command queue, and buffers.
//!
//! Port of the pieces of `zig/src/metal/device.zig`, `command.zig` and `types.zig` the
//! Phase 0 runtime needs. All GPU objects are created inside an autorelease pool, the
//! way upstream's `mtl.objc.Pool.push()` does in its `main`s; here the pool wraps each
//! entry point.

use ::objc::{msg_send, sel, sel_impl};
use metal::{CommandQueue, MTLResourceOptions, MTLSize};

use crate::objc::Id;

// Safety: the ObjC runtime's selector and class registries.
unsafe extern "C" {
    fn sel_registerName(name: *const std::os::raw::c_char) -> *mut objc::runtime::Object;
    fn objc_getClass(name: *const std::os::raw::c_char) -> *const objc::runtime::Class;
}

/// The system's default GPU, or None where none serves.
#[derive(Clone)]
pub struct Device(pub(crate) metal::Device);

/// One GPU: a device and its queue together, what an engine opens.
///
/// Upstream keeps a device and a queue on its backend struct the same way
/// (`families/nemotron/backend.zig` holds `mtl.Device` + queue).
/// A command queue the segments' lanes commit on (upstream `mtl.Queue`).
#[derive(Clone)]
pub struct Queue(metal::CommandQueue);

impl Queue {
    pub(crate) fn raw(&self) -> &metal::CommandQueue {
        &self.0
    }

    /// The device this queue belongs to.
    pub fn device(&self) -> Device {
        Device(self.0.device().to_owned())
    }

    /// Make `set` resident for every command buffer of this queue.
    ///
    /// Upstream: `command.zig:71  pub fn addResidencySet`.
    pub fn add_residency_set(&self, set: &crate::residency::ResidencySet) {
        use metal::foreign_types::ForeignType;
        let id = self.0.as_ptr() as crate::objc::Id;
        // Safety: live queue and residency set; the message only adds a set
        // reference.
        unsafe {
            let _: () = msg_send![id, addResidencySet: set.id()];
        }
    }

    /// Upstream: `command.zig:75  pub fn removeResidencySet`.
    pub fn remove_residency_set(&self, set: &crate::residency::ResidencySet) {
        use metal::foreign_types::ForeignType;
        let id = self.0.as_ptr() as crate::objc::Id;
        // Safety: live queue and residency set; the message only removes a
        // set reference.
        unsafe {
            let _: () = msg_send![id, removeResidencySet: set.id()];
        }
    }
}

#[derive(Clone)]
pub struct Gpu {
    device: Device,
    queue: CommandQueue,
}

impl Gpu {
    /// Open the default GPU. The queue is the engine's own, like upstream.
    pub fn open() -> Option<Gpu> {
        objc::rc::autoreleasepool(|| {
            let device = metal::Device::system_default()?;
            let queue = device.new_command_queue();
            Some(Gpu {
                device: Device(device),
                queue,
            })
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The queue's command-buffer source, for `encoder::ComputePass`.
    pub(crate) fn queue_ref(&self) -> &metal::CommandQueueRef {
        &self.queue
    }

    /// The engine's queue as a handle (the segments' lanes commit on it).
    pub fn queue(&self) -> Queue {
        Queue(self.queue.clone())
    }

    /// A new buffer filled with `bytes` (upstream `new_buffer_with_bytes`).
    pub fn buffer_with_data(&self, bytes: &[u8]) -> Buffer {
        objc::rc::autoreleasepool(|| {
            let inner = self.device.0.new_buffer_with_data(
                bytes.as_ptr() as *const std::ffi::c_void,
                bytes.len() as u64,
                MTLResourceOptions::StorageModeShared,
            );
            Buffer {
                inner,
                len: bytes.len(),
            }
        })
    }

    /// A new zeroed buffer of `len` bytes.
    pub fn buffer_with_len(&self, len: usize) -> Buffer {
        self.buffer_with_options(len, MTLResourceOptions::StorageModeShared)
    }

    /// A new zeroed buffer with explicit resource options — the checkpoint's shards
    /// ask for shared+untracked (upstream `state.zig:5` and `checkpoint_metal.zig`).
    pub fn buffer_with_options(&self, len: usize, options: MTLResourceOptions) -> Buffer {
        objc::rc::autoreleasepool(|| {
            let inner = self.device.0.new_buffer(len as u64, options);
            Buffer { inner, len }
        })
    }

    /// Upstream's `shared | untracked` resource options, what every resident weight
    /// and cache buffer uses.
    pub fn shared_untracked() -> MTLResourceOptions {
        MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
    }

    /// Run `pipeline` over `buffers` and wait for it — Phase 0's synchronous dispatch,
    /// the shape of upstream's test helpers (`tests/common.zig  fn buffer` and the
    /// runtime tests' round-trips). Grid and group sizes are thread counts per axis.
    pub fn dispatch(
        &self,
        pipeline: &super::pipeline::Pipeline,
        buffers: &[&Buffer],
        grid: (u64, u64, u64),
        group: (u64, u64, u64),
    ) {
        objc::rc::autoreleasepool(|| {
            let command = self.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&pipeline.0);
            for (i, b) in buffers.iter().enumerate() {
                encoder.set_buffer(i as u64, Some(&b.inner), 0);
            }
            encoder.dispatch_threads(
                MTLSize {
                    width: grid.0,
                    height: grid.1,
                    depth: grid.2,
                },
                MTLSize {
                    width: group.0,
                    height: group.1,
                    depth: group.2,
                },
            );
            encoder.end_encoding();
            command.commit();
            command.wait_until_completed();
        })
    }
}

/// A Metal buffer the host can read and write. Cloning retains, like upstream's
/// `mtl.Buffer` value copies.
#[derive(Clone)]
pub struct Buffer {
    /// The metal buffer (the lane order's jobs read the raw id).
    pub inner: metal::Buffer,
    pub len: usize,
}

impl Buffer {
    /// The device this buffer belongs to.
    pub fn device(&self) -> Device {
        Device(self.inner.device().to_owned())
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// The buffer's GPU address (upstream metal.zig's gpuAddress — the
    /// argument structs that carry pointers read it).
    pub fn gpu_address(&self) -> u64 {
        use metal::foreign_types::ForeignType;
        // Safety: a live MTLBuffer.
        unsafe {
            let addr: u64 = objc::msg_send![
                self.inner.as_ptr() as *mut ::objc::runtime::Object,
                gpuAddress
            ];
            addr
        }
    }

    /// The buffer's raw handle (the blit encoder's copies name it).
    pub fn id(&self) -> *mut ::objc::runtime::Object {
        use metal::foreign_types::ForeignType;
        self.inner.as_ptr() as *mut ::objc::runtime::Object
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The buffer's base pointer (the MTLBuffer contents), for views at offsets.
    ///
    /// Safety: valid as long as the buffer lives; the phase-0 forwards always wait
    /// for completion before the host reads.
    pub fn as_ptr(&self) -> *mut u8 {
        self.inner.contents() as *mut u8
    }

    /// The buffer's bytes, mutable, for parallel loads (the checkpoint's read threads).
    ///
    /// Safety: valid as long as the buffer lives and no GPU work reads it
    /// concurrently; loads happen before any dispatch.
    pub fn as_mut_ptr_bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.inner.contents() as *mut u8, self.len) }
    }

    /// A host view of `bytes` at `at`, the shape of upstream's
    /// `(buffer.contents() + at)[0..bytes]` slice on shared storage.
    ///
    /// Safety: the view must be read before any new GPU work is encoded; the
    /// forwards wait for completion before their host phases, so no in-flight
    /// command buffer writes the bytes.
    pub fn host_bytes(&self, at: usize, bytes: usize) -> &[u8] {
        debug_assert!(at + bytes <= self.len);
        unsafe { std::slice::from_raw_parts(self.as_ptr().add(at), bytes) }
    }

    /// The buffer's bytes, shared with the GPU (unsafe to write while a command buffer
    /// that reads it is in flight; the Phase 0 dispatches all wait).
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.inner.contents() as *const u8, self.len) }
    }

    /// The buffer's bytes, mutable (same rule as `bytes`).
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.inner.contents() as *mut u8, self.len) }
    }
}

impl Device {
    /// A new shared buffer of zeroed `len` bytes (the checkpoint's and the
    /// storage's path; `Gpu`'s helper is the engine's).
    pub fn buffer_with_len(&self, len: usize) -> Buffer {
        self.buffer_with_options(len, MTLResourceOptions::StorageModeShared)
    }

    /// A new shared buffer holding `bytes`, as `new_buffer_with_data` copies them.
    pub fn buffer_with_data(&self, bytes: &[u8]) -> Buffer {
        let inner = self.0.new_buffer_with_data(
            bytes.as_ptr() as *const _,
            bytes.len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        Buffer {
            inner,
            len: bytes.len(),
        }
    }

    /// Whether two handles name the same device object.
    pub fn same(&self, other: &Device) -> bool {
        self.id() == other.id()
    }

    /// A no-copy buffer over mapped bytes (upstream device.zig:91
    /// bufferNoCopy — `newBufferWithBytesNoCopy:length:options:deallocator:`
    /// with no deallocator; the mapping owns the pages).
    pub fn buffer_no_copy(
        &self,
        ptr: *mut u8,
        len: usize,
        options: MTLResourceOptions,
    ) -> Result<Buffer, &'static str> {
        // Safety: the mapping's pages live as long as the MappedFile, which
        // the caller keeps beside the buffer (upstream's shape).
        let inner: metal::Buffer = unsafe {
            let id: *mut ::objc::runtime::Object = objc::msg_send![
                self.id(),
                newBufferWithBytesNoCopy: ptr
                length: len
                options: options
                deallocator: std::ptr::null_mut::<::objc::runtime::Object>()
            ];
            if id.is_null() {
                return Err("no buffer");
            }
            std::mem::transmute::<*mut ::objc::runtime::Object, metal::Buffer>(id)
        };
        Ok(Buffer { inner, len })
    }

    /// A new command queue on this device (upstream `device.queue()` —
    /// the staggered segments' second lane).
    pub fn new_queue(&self) -> Queue {
        Queue(self.0.new_command_queue())
    }

    /// A residency set (macOS 15+), or error.Unsupported (upstream
    /// device.zig:105  residencySet — the descriptor's capacity, the error
    /// text on refusal).
    pub fn residency_set(&self, capacity: usize) -> Result<crate::residency::ResidencySet, String> {
        // Safety: live device and class; the descriptor is built and
        // released here.
        unsafe {
            if !self.responds_to("newResidencySetWithDescriptor:error:") {
                return Err("Unsupported".into());
            }
            let class = objc_getClass(c"MTLResidencySetDescriptor".as_ptr());
            let desc_alloc: Id = msg_send![class, alloc];
            let desc: Id = msg_send![desc_alloc, init];
            let _: () = msg_send![desc, setInitialCapacity: capacity];
            let mut err: Id = std::ptr::null_mut();
            let id: Id = msg_send![
                self.id(),
                newResidencySetWithDescriptor: desc
                error: &mut err
            ];
            let _: () = msg_send![desc, release];
            if id.is_null() {
                return Err("NoResidencySet".into());
            }
            Ok(crate::residency::ResidencySet::from_id(id))
        }
    }

    /// Whether the device answers a selector (upstream's `responds`).
    pub(crate) fn responds_to(&self, sel: &str) -> bool {
        // Safety: a live device.
        unsafe {
            let c = std::ffi::CString::new(sel).unwrap();
            let s: *const std::os::raw::c_char = c.as_ptr() as *const std::os::raw::c_char;
            msg_send![self.id(), respondsToSelector: sel_registerName(s)]
        }
    }

    /// A new zeroed buffer with explicit resource options, at this device
    /// (the checkpoints' shards ask for shared+untracked without a Gpu).
    pub fn buffer_with_options(&self, len: usize, options: MTLResourceOptions) -> Buffer {
        objc::rc::autoreleasepool(|| {
            let inner = self.0.new_buffer(len as u64, options);
            Buffer { inner, len }
        })
    }

    /// The N of the GPU's applegpu_gN architecture (M1 is 13, M5 17), 0 when it
    /// names none.
    ///
    /// Upstream: `device.zig:55  generation` — `respondsToSelector:` guards the
    /// Metal 4 `architecture` selector, then the architecture's name parses.
    pub fn generation(&self) -> u32 {
        unsafe {
            let responds: bool = msg_send![self.id(), respondsToSelector: sel!(architecture)];
            if !responds {
                return 0;
            }
            let arch: Id = msg_send![self.id(), architecture];
            if arch.is_null() {
                return 0;
            }
            let name: Id = msg_send![arch, name];
            generation_of(&crate::objc::nsstring_text(name))
        }
    }

    /// Metal 4 tensor units (applegpu_g17, the M5, and later).
    ///
    /// Upstream: `device.zig:63  tensorUnits`.
    pub fn tensor_units(&self) -> bool {
        self.generation() >= 17
    }

    /// The device's name (device.zig:51).
    pub fn name(&self) -> String {
        self.0.name().to_string()
    }

    /// The recommended working set's byte cap (device.zig:67's maxWorkingSet —
    /// the recommended cap is the fact Apple reports).
    pub fn max_working_set(&self) -> u64 {
        self.0.recommended_max_working_set_size()
    }

    /// The device's longest buffer (upstream device.zig:91 maxBufferLength).
    pub fn max_buffer_length(&self) -> u64 {
        self.0.max_buffer_length()
    }

    /// Bytes of every buffer and texture this device holds now
    /// (upstream `device.zig:96  allocated`).
    pub fn allocated(&self) -> u64 {
        self.0.current_allocated_size()
    }

    /// The kernels the build embedded, as a library on this device.
    pub fn library_from_builtin(&self) -> Result<metal::Library, String> {
        objc::rc::autoreleasepool(|| self.0.new_library_with_data(super::METALLIB))
    }

    /// One function as a runnable pipeline on this device.
    pub fn compute_pipeline_state(
        &self,
        function: &metal::FunctionRef,
    ) -> Result<metal::ComputePipelineState, String> {
        objc::rc::autoreleasepool(|| self.0.new_compute_pipeline_state_with_function(function))
    }
}

/// The N of an "applegpu_gN..." architecture name ("applegpu_g15d": 15), 0 for any
/// other.
///
/// Upstream: `device.zig:120  generationOf`.
pub fn generation_of(arch: &str) -> u32 {
    const PREFIX: &str = "applegpu_g";
    let Some(rest) = arch.strip_prefix(PREFIX) else {
        return 0;
    };
    let end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    rest[..end].parse::<u32>().unwrap_or(0)
}

/// A read-only file mapped whole, page-aligned (upstream device.zig:137
/// MappedFile). macOS-gated; the shards' no-copy buffers ride its bytes.
pub struct MappedFile {
    pub bytes: *mut u8,
    pub size: usize,
    mapped_len: usize,
}

impl MappedFile {
    /// The mapping over `path` (upstream device.zig:141  open).
    pub fn open(path: &std::path::Path) -> Result<MappedFile, std::io::Error> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path)?;
        let size = file.metadata()?.len() as usize;
        if size == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "empty file",
            ));
        }
        let page = 4096usize; // the page size's minimum (upstream's alignment)
        let mapped_len = size.div_ceil(page) * page;
        let fd = file.as_raw_fd();
        // Safety: a read-only mapping over a live fd, one page past the
        // file's end (upstream's shape); the mapping lives until munmap.
        // Safety: a read-only shared mapping, PROT_READ|MAP_SHARED.
        let bytes = unsafe { libc::mmap(std::ptr::null_mut(), mapped_len, 1, 1, fd, 0) };
        Ok(MappedFile {
            bytes,
            size,
            mapped_len,
        })
    }

    /// The mapping's bytes; valid while the file stays mapped and untruncated.
    pub fn as_slice(&self) -> &[u8] {
        // Safety: `open` mapped `mapped_len` bytes at `bytes` and the mapping
        // lives until `deinit`; `size` is within the file's mapped length.
        unsafe { std::slice::from_raw_parts(self.bytes, self.size) }
    }

    /// Touch synchronously; the caller keeps the file mapped and untruncated
    /// until return.
    ///
    /// Upstream: `device.zig:197  pub fn touchResident`.
    pub fn touch_resident(&self, opts: &crate::first_touch::Options) -> crate::first_touch::Report {
        crate::first_touch::touch(self.as_slice(), opts)
    }

    /// The mapping's drop (upstream device.zig:154  deinit).
    pub fn deinit(&mut self) {
        // Safety: the mapping from open.
        unsafe {
            libc::munmap(self.bytes, self.mapped_len);
        }
    }
}

/// The mmap shim (upstream maps through std.posix; the metal crate's
/// no_std-leaning build declares the calls here).
mod libc {
    use std::os::unix::io::RawFd;

    // Safety: the mmap(2)/munmap(2) contracts.
    unsafe extern "C" {
        pub fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: RawFd,
            offset: i64,
        ) -> *mut u8;
        pub fn munmap(addr: *mut u8, len: usize) -> i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors device.zig:167: GPU generations from architecture names.
    #[test]
    fn gpu_generations_from_architecture_names() {
        assert_eq!(15, generation_of("applegpu_g15d"));
        assert_eq!(17, generation_of("applegpu_g17s"));
        assert_eq!(13, generation_of("applegpu_g13g"));
        assert_eq!(0, generation_of("air64_v27"));
        assert_eq!(0, generation_of("applegpu_g"));
    }
}
