//! Runtime kernel compilation: what `mx.fast.metal_kernel` compiles with, the port of
//! `zig/src/metal/library.zig`'s fromSource half.
//!
//! Upstream compiles the generated family kernels from embedded source at open time
//! (`families/qwen3_5/kernels.zig:57  mtl.Library.fromSource(device, s.source,
//! mtl.CompileOptions.mlx())`) — deliberately the same runtime compiler and options
//! MLX uses, so the numerics match what the captured fixtures were produced with.
//! The port keeps that path: sources are embedded (`include_str!` where upstream has
//! `@embedFile`) and compiled at open with the options below.

use crate::device::Device;
use crate::objc::{self, Id};
use crate::pipeline::Pipeline;
use metal::foreign_types::ForeignType;
use ::objc::{class, msg_send, sel, sel_impl};

// The GCD data object the embedded-metallib load rides.
//
// Upstream: `metal/library.zig:11  extern "c" fn dispatch_data_create`.
unsafe extern "C" {
    fn dispatch_data_create(
        buffer: *const std::ffi::c_void,
        size: usize,
        queue: *const std::ffi::c_void,
        destructor: *const std::ffi::c_void,
    ) -> *mut std::ffi::c_void;
    fn dispatch_release(object: *mut std::ffi::c_void);
}

/// MTLCompileOptions for a run-time compile; `mlx()` gives what
/// mx.fast.metal_kernel uses on this macOS.
///
/// Upstream: `metal/library.zig:15  pub const CompileOptions = struct { ... }` —
/// `math_mode = .safe`, `math_functions = .fast` (Metal's defaults), and MLX's language
/// version for the OS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileOptions {
    /// MTLMathMode: safe = 0, relaxed = 1, fast = 2.
    pub math_mode: isize,
    /// MTLMathFloatingPointFunctions: fast = 0, precise = 1.
    pub math_functions: isize,
    /// MTLLanguageVersion raw value: (major << 16) + minor.
    pub language: usize,
}

impl CompileOptions {
    /// Safe math, fast fp32 functions (Metal's default), and MLX's language version
    /// for this OS.
    /// Safe math, precise fp32 functions, and the OS's Metal language — the
    /// plain compiler's options (no MLX's fast functions).
    pub fn plain() -> CompileOptions {
        CompileOptions {
            math_mode: 0,
            math_functions: 1,
            language: mlx_language(macos_major()),
        }
    }

    pub fn mlx() -> CompileOptions {
        CompileOptions {
            math_mode: 0,
            math_functions: 0,
            language: mlx_language(macos_major()),
        }
    }
}

/// The host macOS's major version, the input to the MLX language-version rule.
///
/// Upstream reads NSProcessInfo (`metal/objc.zig` `osVersion().major`); the port runs
/// `sw_vers` — the same source build.zig's pipeline uses — once per compile. A missing
/// answer falls back to macOS 15 (the oldest macOS upstream's table gives metal3.2), so
/// a failed probe shows up as a compile refusal, never as a guess at newer syntax.
fn macos_major() -> u64 {
    if let Ok(out) = std::process::Command::new("sw_vers").arg("-productVersion").output() {
        let text = String::from_utf8_lossy(&out.stdout);
        if let Some(major) = text.trim().split('.').next().and_then(|p| p.parse().ok()) {
            return major;
        }
    }
    15
}

/// MLX's custom-kernel language version on macOS `major`: 4.1 from 27, 4.0 on 26,
/// 3.2 on 15, else 3.1.
///
/// Upstream: `metal/library.zig:27  pub fn mlxLanguage`.
pub fn mlx_language(major: u64) -> usize {
    if major >= 27 {
        language_version(4, 1)
    } else if major >= 26 {
        language_version(4, 0)
    } else if major >= 15 {
        language_version(3, 2)
    } else {
        language_version(3, 1)
    }
}

/// Upstream: `metal/types.zig:49  pub fn languageVersion(major, minor) usize`.
pub fn language_version(major: u64, minor: u64) -> usize {
    ((major as usize) << 16) + minor as usize
}

/// A library compiled at run time from source.
///
/// Upstream: `metal/library.zig:42  pub const Library = struct { id }` — the fromSource
/// half; the fromFile/fromBytes halves belong to the build-time metallib path.
pub struct Library {
    id: Id,
}

// Safety: the Library owns one ObjC reference; the object is only touched through
// this handle on whatever thread opened the engine, like upstream's mtl.Library.
unsafe impl Send for Library {}

// Safety: an MTLLibrary is immutable once compiled and its function lookups
// are thread-safe, so the prebuilt packed metallib is shared across the
// compile workers (upstream hands one library to every packed job,
// families/nemotron/kernels.zig:208).
unsafe impl Sync for Library {}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { msg_send![self.id, release] }
    }
}

impl Library {
    /// Compile `source` on `device` with `options`.
    ///
    /// Upstream: `metal/library.zig:79  pub fn fromSource` — MTLCompileOptions gets
    /// setMathMode:, setMathFloatingPointFunctions: and setLanguageVersion:, then
    /// newLibraryWithSource:options:error:.
    pub fn from_source(device: &Device, source: &str, options: CompileOptions) -> Result<Library, String> {
        crate::built::report(
            source.as_bytes(),
            Some([
                options.math_mode as u64,
                options.math_functions as u64,
                options.language as u64,
            ]),
        );
        Self::compile_source(device, source, options, true).map_err(|message| {
            format!("source ({} bytes): {}", source.len(), message)
        })
    }

    /// The quiet compile whose Metal error text goes into `err_buf`/`err_len`.
    ///
    /// Upstream: `metal/library.zig:87  pub fn fromSourceWithLog` — no error
    /// log, any compiler text copied (truncated to the buffer).
    pub fn from_source_with_log(
        device: &Device,
        source: &str,
        options: CompileOptions,
        err_buf: &mut [u8],
        err_len: &mut usize,
    ) -> Result<Library, String> {
        *err_len = 0;
        Self::compile_source(device, source, options, false).map_err(|message| {
            let bytes = message.as_bytes();
            let n = bytes.len().min(err_buf.len());
            err_buf[..n].copy_from_slice(&bytes[..n]);
            *err_len = n;
            "LibraryLoad".to_string()
        })
    }

    fn compile_source(
        device: &Device,
        source: &str,
        options: CompileOptions,
        log_errors: bool,
    ) -> Result<Library, String> {
        unsafe {
            let source_string = objc::string(source);
            let opts: Id = msg_send![class!(MTLCompileOptions), new];
            if opts.is_null() {
                let _: () = msg_send![source_string, release];
                return Err("cannot allocate MTLCompileOptions".to_string());
            }
            let _: () = msg_send![opts, setMathMode: options.math_mode];
            let _: () = msg_send![
                opts,
                setMathFloatingPointFunctions: options.math_functions
            ];
            let _: () = msg_send![opts, setLanguageVersion: options.language];
            let mut err: Id = std::ptr::null_mut();
            let id: Id = msg_send![
                device.id(),
                newLibraryWithSource: source_string options: opts error: &mut err
            ];
            let _: () = msg_send![opts, release];
            let _: () = msg_send![source_string, release];
            if id.is_null() {
                let message = if !err.is_null() {
                    let desc: Id = msg_send![err, localizedDescription];
                    crate::objc::nsstring_text(desc)
                } else {
                    "unknown compile error".to_string()
                };
                if log_errors {
                    eprintln!("library source ({} bytes): {}", source.len(), message);
                }
                return Err(message);
            }
            Ok(Library { id })
        }
    }

    /// A library loaded from embedded metallib bytes (the offline-compiled
    /// packed kernels' fallback).
    ///
    /// Upstream: `metal/library.zig:54  pub fn fromBytes` — dispatch_data_create
    /// over the bytes, newLibraryWithData:error:, the data released after.
    pub fn from_bytes(device: &Device, bytes: &[u8]) -> Result<Library, String> {
        crate::built::report(bytes, None);
        unsafe {
            let data = dispatch_data_create(
                bytes.as_ptr().cast(),
                bytes.len(),
                std::ptr::null(),
                std::ptr::null(),
            );
            if data.is_null() {
                return Err("library load failed".to_string());
            }
            let mut err: Id = std::ptr::null_mut();
            let id: Id = msg_send![device.id(), newLibraryWithData: data error: &mut err];
            dispatch_release(data);
            if id.is_null() {
                let message = if !err.is_null() {
                    let desc: Id = msg_send![err, localizedDescription];
                    crate::objc::nsstring_text(desc)
                } else {
                    "unknown load error".to_string()
                };
                return Err(format!("embedded metallib ({} bytes): {}", bytes.len(), message));
            }
            Ok(Library { id })
        }
    }

    /// One named function of this library as a runnable pipeline.
    ///
    /// Upstream: `metal/library.zig:150  Pipeline.init` — the descriptor path
    /// (`MTLComputePipelineDescriptor`, `setSupportIndirectCommandBuffers:`,
    /// `newComputePipelineStateWithDescriptor:options:reflection:error:`), which is
    /// the only creation path the engine uses, including for run-time-compiled
    /// kernels. Unknown names are an error, never a guess — the same refusal the
    /// comptime registry enforced. `indirect` lets indirect command buffers use the
    /// pipeline (upstream passes false from the family loads).
    pub fn pipeline(&self, device: &Device, name: &str, indirect: bool) -> Result<Pipeline, String> {
        self.pipeline_impl(device, name, indirect, None)
    }

    /// The quiet pipeline build whose missing-function or compiler error text
    /// goes into `err_buf`/`err_len`.
    ///
    /// Upstream: `metal/library.zig:164  Pipeline.initWithLog`.
    pub fn pipeline_with_log(
        &self,
        device: &Device,
        name: &str,
        indirect: bool,
        err_buf: &mut [u8],
        err_len: &mut usize,
    ) -> Result<Pipeline, String> {
        *err_len = 0;
        self.pipeline_impl(device, name, indirect, Some((err_buf, err_len)))
    }

    fn pipeline_impl(
        &self,
        device: &Device,
        name: &str,
        indirect: bool,
        capture: Option<(&mut [u8], &mut usize)>,
    ) -> Result<Pipeline, String> {
        let quiet = capture.is_some();
        let mut capture = capture;
        unsafe {
            let name_string = objc::string(name);
            let function: Id = msg_send![self.id, newFunctionWithName: name_string];
            let _: () = msg_send![name_string, release];
            if function.is_null() {
                if let Some((buf, len)) = capture.as_mut() {
                    let msg = format!("missing kernel entry point: {name}");
                    let n = msg.len().min(buf.len());
                    buf[..n].copy_from_slice(&msg.as_bytes()[..n]);
                    **len = n;
                }
                if !quiet {
                    eprintln!("no function {name} in the library");
                }
                return Err(if quiet {
                    "NoFunction".to_string()
                } else {
                    format!("no function {} in the library", name)
                });
            }
            let desc: Id = msg_send![class!(MTLComputePipelineDescriptor), new];
            if desc.is_null() {
                let _: () = msg_send![function, release];
                return Err("cannot allocate MTLComputePipelineDescriptor".to_string());
            }
            let _: () = msg_send![desc, setComputeFunction: function];
            let _: () = msg_send![desc, setSupportIndirectCommandBuffers: indirect];
            let mut err: Id = std::ptr::null_mut();
            let pipeline: Id = msg_send![
                device.id(),
                newComputePipelineStateWithDescriptor: desc
                options: 0usize
                reflection: std::ptr::null_mut::<std::ffi::c_void>()
                error: &mut err
            ];
            let _: () = msg_send![desc, release];
            let _: () = msg_send![function, release];
            if pipeline.is_null() {
                let message = if !err.is_null() {
                    let desc: Id = msg_send![err, localizedDescription];
                    objc::nsstring_text(desc)
                } else {
                    "unknown pipeline error".to_string()
                };
                if let Some((buf, len)) = capture.as_mut() {
                    let n = message.len().min(buf.len());
                    buf[..n].copy_from_slice(&message.as_bytes()[..n]);
                    **len = n;
                }
                if !quiet {
                    eprintln!("pipeline {}: {}", name, message);
                }
                return Err(if quiet {
                    "PipelineBuild".to_string()
                } else {
                    format!("pipeline {}: {}", name, message)
                });
            }
            // Adopt the retained object through the crate's own constructor: the
            // owned wrappers are repr(transparent) over the object pointer, and
            // `from_ptr` is the interface foreign-types generates for exactly this.
            let state = metal::ComputePipelineState::from_ptr(pipeline as *mut metal::MTLComputePipelineState);
            crate::built::report_pipeline(name, indirect);
            Ok(Pipeline::from_state(state))
        }
    }
}

impl Pipeline {
    /// Upstream: `metal/library.zig:150  Pipeline.init`.
    pub fn init(device: &Device, library: &Library, name: &str, indirect: bool) -> Result<Pipeline, String> {
        library.pipeline(device, name, indirect)
    }

    /// Upstream: `metal/library.zig:164  Pipeline.initWithLog`.
    pub fn init_with_log(
        device: &Device,
        library: &Library,
        name: &str,
        indirect: bool,
        err_buf: &mut [u8],
        err_len: &mut usize,
    ) -> Result<Pipeline, String> {
        library.pipeline_with_log(device, name, indirect, err_buf, err_len)
    }
}

// The device's raw id, for the message sends above (the typed wrapper keeps its
// field private; this is the crate's own seam, matching upstream's `device.id` field).
impl Device {
    pub(crate) fn id(&self) -> Id {
        // Safety: the owned wrapper is repr(transparent) over the object pointer
        // (foreign-types), so `as_ptr` is the ObjC id itself.
        use metal::foreign_types::ForeignType;
        self.0.as_ptr() as Id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors library.zig:48: MLX's language version follows the OS.
    /// Labelled adaptation: the OS major comes from the port's `macos_major`
    /// probe (`sw_vers`) instead of upstream `objc.osVersion().major`.
    #[test]
    fn mlxs_language_version_follows_the_os() {
        assert_eq!(language_version(4, 0), mlx_language(26));
        assert_eq!(language_version(3, 2), mlx_language(15));
        assert!(macos_major() >= 11);
    }
}
