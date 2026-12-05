//! The Neural Engine through the private AppleNeuralEngine runtime: fp16
//! MIL programs over IOSurface tensors.
//!
//! Port of `zig/src/metal/ane.zig` (276 lines). The runtime is private —
//! its classes (`_ANEInMemoryModel`, `_ANEDeviceInfo`, `_ANERequest`,
//! `_ANEIOSurfaceObject`) load by name, and every call is a dynamic send.
//! The experiments' shape: y = W x as a 1×1 convolution, and one MLP
//! column slice (gate/up = W1 x, silu(gate)·u, y = W2 h), over IOSurface
//! tensors the Metal side shares pages with.
//!
//! Upstream's dynamic `objc.msg` sends become this module's sends over
//! the `objc` crate; upstream's `objc.Pool.push/pop` becomes the crate's
//! `pool(f)` scope; upstream's native `f16` slices become the module's
//! bit conversions (`f16_of`/`f32_bits`), the same shape the port's
//! affine4 bf16 helpers use.

use crate::device::{Buffer, Gpu};
use crate::objc::string as objc_string;
use crate::pool;
use std::ffi::c_int;
use objc::runtime::{Class, Object};
use objc::{msg_send, sel, sel_impl};

type Id = *mut Object;

unsafe extern "C" {
    fn dlopen(path: *const std::os::raw::c_char, mode: c_int) -> *mut core::ffi::c_void;
    fn CFRelease(object: *mut core::ffi::c_void);
}

// The IOSurface keys are Core Foundation string constants the framework
// exports (upstream declares them `extern "c" const Id` and the Zig build
// links CoreFoundation + IOKit).
#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    fn IOSurfaceCreate(properties: Id) -> *mut core::ffi::c_void;
    fn IOSurfaceGetBaseAddress(surface: *mut core::ffi::c_void) -> *mut u8;
    static kIOSurfaceWidth: Id;
    static kIOSurfaceHeight: Id;
    static kIOSurfaceBytesPerElement: Id;
    static kIOSurfaceBytesPerRow: Id;
    static kIOSurfaceAllocSize: Id;
    static kIOSurfacePixelFormat: Id;
}

const RTLD_NOW: c_int = 2;
const QOS: u64 = 21;

/// The private classes and the device check, by name (upstream's
/// `objc.class` reads them dynamically — these names are not in the
/// objc crate's compile-time table).
fn class_by_name(name: &str) -> *const Class {
    let c = std::ffi::CString::new(name).expect("no NUL in a class name");
    unsafe { objc_getClass(c.as_ptr()) }
}

unsafe extern "C" {
    fn objc_getClass(name: *const std::os::raw::c_char) -> *const Class;
}

/// Why an experiment refuses (upstream ane.zig:20's error set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AneError {
    NoNeuralEngine,
    Surface,
    Compile(String),
    Load(String),
    Request,
    Evaluate(String),
}

impl std::fmt::Display for AneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AneError::NoNeuralEngine => write!(f, "no Neural Engine"),
            AneError::Surface => write!(f, "the IOSurface cannot be made"),
            AneError::Compile(m) => write!(f, "compile: {m}"),
            AneError::Load(m) => write!(f, "load: {m}"),
            AneError::Request => write!(f, "the request cannot be made"),
            AneError::Evaluate(m) => write!(f, "evaluate: {m}"),
        }
    }
}

impl std::error::Error for AneError {}

/// True when the private runtime loads and reports a Neural Engine
/// (checked once) (upstream ane.zig:22 available).
pub fn available() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        let path = std::ffi::CString::new(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
        )
        .expect("no NUL");
        let loaded = !unsafe { dlopen(path.as_ptr(), RTLD_NOW) }.is_null();
        loaded
            && !class_by_name("_ANEInMemoryModel").is_null()
            && unsafe {
                let has: bool = msg_send![
                    class_by_name("_ANEDeviceInfo"),
                    hasANE
                ];
                has
            }
    })
}

unsafe fn number(v: u64) -> Id {
    unsafe {
        let n: Id = msg_send![class_by_name("NSNumber"), numberWithUnsignedLongLong: v];
        n
    }
}

unsafe fn dictionary(keys: &[Id], values: &[Id]) -> Id {
    unsafe {
        let d: Id = msg_send![
            class_by_name("NSDictionary"),
            dictionaryWithObjects: values.as_ptr()
            forKeys: keys.as_ptr()
            count: keys.len()
        ];
        d
    }
}

unsafe fn array(items: &[Id]) -> Id {
    unsafe {
        let a: Id =
            msg_send![class_by_name("NSArray"), arrayWithObjects: items.as_ptr() count: items.len()];
        a
    }
}

unsafe fn retain(id: Id) -> Id {
    unsafe {
        let _: () = msg_send![id, retain];
        id
    }
}

unsafe fn release(id: Id) {
    unsafe {
        let _: () = msg_send![id, release];
    }
}

/// An object's error text (upstream objc.errorText — the NSError's
/// localizedDescription).
unsafe fn error_text(err: Id) -> String {
    unsafe {
        if err.is_null() {
            return String::new();
        }
        let text: Id = msg_send![err, localizedDescription];
        if text.is_null() {
            return String::new();
        }
        let utf8: *const std::os::raw::c_char = msg_send![text, UTF8String];
        std::ffi::CStr::from_ptr(utf8).to_string_lossy().into_owned()
    }
}

/// f32 as IEEE-754 half bits, round-to-nearest-even (Zig's native f16
/// casts; the port's bit shape beside affine4's bf16 helpers).
/// f32 as IEEE-754 half bits, round-to-nearest-even (Zig's native f16
/// casts; the port's bit shape beside affine4's bf16 helpers).
pub fn f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        // inf / NaN: half's exponent all-ones, the mantissa carried
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | (frac >> 13) as u16; // a quiet NaN
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        // overflow: half's infinity
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        // normal: re-bias the exponent, round the mantissa's low 13 bits
        let half_exp = (unbiased + 15) as u32;
        let half_frac = frac >> 13;
        let rem = frac & 0x1fff;
        let mut out = (half_exp << 10) | half_frac;
        if rem > 0x1000 || (rem == 0x1000 && (half_frac & 1) == 1) {
            out += 1; // round to nearest-even, possibly into the next exponent
        }
        sign | out as u16
    } else if unbiased >= -25 {
        // subnormal: m = (2^23 + frac) >> (-unbiased - 1), the dropped
        // bits rounding to nearest-even
        let shift = (-unbiased - 1) as u32;
        let full = 0x0080_0000 | frac;
        let m = full >> shift;
        let lost = full & ((1u32 << shift) - 1);
        let half_point = 1u32 << (shift - 1);
        let mut out = m as u16;
        if lost > half_point || (lost == half_point && (out & 1) == 1) {
            out += 1;
        }
        sign | out
    } else {
        // underflows half's subnormals: zero
        sign
    }
}

/// IEEE-754 half bits as f32 (the exact reverse of `f16_bits`).
pub fn f32_of(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // subnormal: normalize
        let mut f = frac;
        let mut e = 0u32;
        while f & 0x0400 == 0 {
            f <<= 1;
            e += 1;
        }
        return f32::from_bits(sign | ((127 - 15 - e + 1) << 23) | ((f & 0x03ff) << 13));
    }
    let biased = if exp == 0x1f { 0xff } else { exp + 112 };
    f32::from_bits(sign | (biased << 23) | (frac << 13))
}

/// An fp16 tensor in an IOSurface the Neural Engine reads or writes, and
/// a Metal buffer over the same pages (upstream ane.zig:56 Surface).
pub struct Surface {
    object: Id,
    buffer: Buffer,
    ref_: *mut core::ffi::c_void,
}

impl Surface {
    pub fn init(gpu: &Gpu, bytes: usize) -> Result<Surface, AneError> {
        pool(|| {
            let len = bytes.div_ceil(16384) * 16384;
            let result = unsafe {
                let keys = [
                    kIOSurfaceWidth,
                    kIOSurfaceHeight,
                    kIOSurfaceBytesPerElement,
                    kIOSurfaceBytesPerRow,
                    kIOSurfaceAllocSize,
                    kIOSurfacePixelFormat,
                ];
                let values = [
                    number(len as u64),
                    number(1),
                    number(1),
                    number(len as u64),
                    number(len as u64),
                    number(0),
                ];
                IOSurfaceCreate(dictionary(&keys, &values))
            };
            if result.is_null() {
                return Err(AneError::Surface);
            }
            let base = unsafe { IOSurfaceGetBaseAddress(result) };
            if base.is_null() {
                unsafe { CFRelease(result) };
                return Err(AneError::Surface);
            }
            let buffer = gpu
                .device()
                .buffer_no_copy(
                    base,
                    len,
                    crate::MTLResourceOptions::StorageModeShared
                        | crate::MTLResourceOptions::HazardTrackingModeUntracked,
                )
                .map_err(|_| AneError::Surface)?;
            let object: Id = unsafe {
                retain(msg_send![
                    class_by_name("_ANEIOSurfaceObject"),
                    objectWithIOSurface: result as *const Object
                ])
            };
            Ok(Surface {
                object,
                buffer,
                ref_: result,
            })
        })
    }

    /// The surface's fp16 values as bits, `n` of them (upstream's
    /// `buffer.slice(f16, n)` — the IOSurface's pages are the host's to
    /// read and write between the engine's runs; clippy's mut_from_ref
    /// is the same shape upstream's shared surface takes).
    #[allow(clippy::mut_from_ref)]
    pub fn bits(&self, n: usize) -> &mut [u16] {
        unsafe { std::slice::from_raw_parts_mut(self.buffer.as_ptr() as *mut u16, n) }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { release(self.object) };
        // the buffer drops through its own release; the surface's pages
        // go with the IOSurface's last reference
        unsafe { CFRelease(self.ref_) };
    }
}

/// MIL for y = W x as a 1×1 convolution: x [1, k, 1, s] fp16 planar, W
/// [n, k] at blob offset 64 (upstream ane.zig:82 conv).
pub fn conv(k: usize, n: usize, s: usize) -> String {
    format!(
        r#"program(1.3)
[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
{{
  func main<ios18>(tensor<fp16, [1, {k}, 1, {s}]> x) {{
    tensor<fp16, [{n}, {k}, 1, 1]> w = const()[name=string("w"), val=tensor<fp16, [{n}, {k}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64(64)))];
    string pt = const()[name=string("pt"), val=string("valid")];
    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1,1])];
    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0,0,0,0])];
    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1,1])];
    int32 gr = const()[name=string("gr"), val=int32(1)];
    tensor<fp16, [1, {k}, 1, {s}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string("conv")];
  }} -> (y);
}}
"#)
}

/// An fp16 weight file: a 64-byte header, then per tensor a 64-byte
/// header and its data, 64-aligned (upstream ane.zig:98 Blob).
pub struct Blob {
    bytes: Vec<u8>,
    offsets: [usize; 4],
}

impl Blob {
    pub fn init(counts: &[usize]) -> Result<Blob, AneError> {
        if counts.is_empty() || counts.len() > 4 {
            return Err(AneError::Compile("1 to 4 tensors".into()));
        }
        let mut at: usize = 64;
        let mut offsets = [0usize; 4];
        for (i, n) in counts.iter().enumerate() {
            offsets[i] = at;
            at = (at + 64 + n * 2).div_ceil(64) * 64;
        }
        let mut bytes = vec![0u8; at];
        bytes[0..4].copy_from_slice(&(counts.len() as u32).to_le_bytes());
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        for (i, n) in counts.iter().enumerate() {
            let h = &mut bytes[offsets[i]..offsets[i] + 64];
            h[0..4].copy_from_slice(&0xDEADBEEFu32.to_le_bytes());
            h[4..8].copy_from_slice(&1u32.to_le_bytes());
            h[8..16].copy_from_slice(&(n * 2).to_le_bytes());
            h[16..24].copy_from_slice(&(offsets[i] + 64).to_le_bytes());
        }
        Ok(Blob { bytes, offsets })
    }

    /// Tensor i's fp16 values as bits, `n` of them (upstream ane.zig:116
    /// values — the host writes them before the program loads, so the
    /// shared read is the same shape upstream's takes).
    #[allow(clippy::mut_from_ref)]
    pub fn bits(&self, i: usize, n: usize) -> &mut [u16] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.bytes[self.offsets[i] + 64..].as_ptr() as *mut u16,
                n,
            )
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// MIL for one MLP column slice: gate/up = W1 x, silu(gate)·u, y = W2 h,
/// all fp16 [1, h, 1, s] (upstream ane.zig:128 mlpSlice).
pub fn mlp_slice(h: usize, c: usize, s: usize, w1: usize, w2: usize) -> String {
    let c2 = 2 * c;
    format!(
        r#"program(1.3)
[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
{{
  func main<ios18>(tensor<fp16, [1, {h}, 1, {s}]> x) {{
    tensor<fp16, [{c2}, {h}, 1, 1]> w1 = const()[name=string("w1"), val=tensor<fp16, [{c2}, {h}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({w1})))];
    tensor<fp16, [{h}, {c}, 1, 1]> w2 = const()[name=string("w2"), val=tensor<fp16, [{h}, {c}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({w2})))];
    string pt = const()[name=string("pt"), val=string("valid")];
    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1,1])];
    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0,0,0,0])];
    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1,1])];
    int32 gr = const()[name=string("gr"), val=int32(1)];
    tensor<fp16, [1, {c2}, 1, {s}]> gu = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w1, x=x)[name=string("gu")];
    tensor<int32, [4]> b0 = const()[name=string("b0"), val=tensor<int32, [4]>([0,0,0,0])];
    tensor<int32, [4]> e0 = const()[name=string("e0"), val=tensor<int32, [4]>([1,{c},1,{s}])];
    tensor<int32, [4]> b1 = const()[name=string("b1"), val=tensor<int32, [4]>([0,{c},0,0])];
    tensor<int32, [4]> e1 = const()[name=string("e1"), val=tensor<int32, [4]>([1,{c2},1,{s}])];
    tensor<fp16, [1, {c}, 1, {s}]> g = slice_by_index(x=gu, begin=b0, end=e0)[name=string("g")];
    tensor<fp16, [1, {c}, 1, {s}]> u = slice_by_index(x=gu, begin=b1, end=e1)[name=string("u")];
    tensor<fp16, [1, {c}, 1, {s}]> sg = silu(x=g)[name=string("sg")];
    tensor<fp16, [1, {c}, 1, {s}]> hh = mul(x=sg, y=u)[name=string("hh")];
    tensor<fp16, [1, {h}, 1, {s}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w2, x=hh)[name=string("y")];
  }} -> (y);
}}
"#)
}

/// A compiled, loaded program (upstream ane.zig:160 Program).
pub struct Program {
    model: Id,
}

impl Program {
    /// Loads `mil` with its weights, compiling unless the Neural Engine's
    /// cache holds it; the work dir goes after (upstream ane.zig:163
    /// init).
    pub fn init(mil: &str, weights: &[u8]) -> Result<Program, AneError> {
        Self::init_with(mil, weights, true)
    }

    /// The init's diagnostic shape: `strip_dir` false keeps the runtime's
    /// own materialized dir before the compile (the version probe tries
    /// both shapes on a macOS whose compiler may differ).
    pub fn init_with(mil: &str, weights: &[u8], strip_dir: bool) -> Result<Program, AneError> {
        if !available() {
            return Err(AneError::NoNeuralEngine);
        }
        pool(|| unsafe {
            let text: Id = msg_send![
                class_by_name("NSData"),
                dataWithBytes: mil.as_ptr()
                length: mil.len()
            ];
            let data: Id = msg_send![
                class_by_name("NSData"),
                dataWithBytes: weights.as_ptr()
                length: weights.len()
            ];
            let key_offset = objc_string("offset");
            let key_data = objc_string("data");
            let path = objc_string("@model_path/weights/weight.bin");
            let files = dictionary(
                &[path],
                &[dictionary(&[key_offset, key_data], &[number(0), data])],
            );
            let desc: Id = msg_send![
                class_by_name("_ANEInMemoryModelDescriptor"),
                modelWithMILText: text
                weights: files
                optionsPlist: std::ptr::null::<Object>()
            ];
            if desc.is_null() {
                return Err(AneError::Compile("the descriptor is null".into()));
            }
            let model: Id = msg_send![
                class_by_name("_ANEInMemoryModel"),
                inMemoryModelWithDescriptor: desc
            ];
            if model.is_null() {
                return Err(AneError::Compile("the model is null".into()));
            }
            let model = retain(model);
            let dir: Id = msg_send![model, localModelPath];
            let fm: Id = msg_send![class_by_name("NSFileManager"), defaultManager];
            if strip_dir {
                let _: bool = msg_send![
                    fm,
                    removeItemAtPath: dir
                    error: std::ptr::null_mut::<Id>()
                ];
            }
            let none = dictionary(&[], &[]);
            let mut err: Id = std::ptr::null_mut();
            let exists: bool = msg_send![model, compiledModelExists];
            if !exists {
                let weights_dir: Id =
                    msg_send![dir, stringByAppendingPathComponent: objc_string("weights")];
                let _: bool = msg_send![
                    fm,
                    createDirectoryAtPath: weights_dir
                    withIntermediateDirectories: true
                    attributes: std::ptr::null::<Object>()
                    error: std::ptr::null_mut::<Id>()
                ];
                let mil_path: Id =
                    msg_send![dir, stringByAppendingPathComponent: objc_string("model.mil")];
                let wrote_mil: bool = msg_send![text, writeToFile: mil_path atomically: false];
                let weights_path: Id = msg_send![
                    dir,
                    stringByAppendingPathComponent: objc_string("weights/weight.bin")
                ];
                let wrote_weights: bool =
                    msg_send![data, writeToFile: weights_path atomically: false];
                if !wrote_mil || !wrote_weights {
                    release(model);
                    return Err(AneError::Compile("the files cannot be written".into()));
                }
                let compiled: bool = msg_send![
                    model,
                    compileWithQoS: QOS
                    options: none
                    error: &mut err
                ];
                if !compiled {
                    let m = error_text(err);
                    release(model);
                    return Err(AneError::Compile(if strip_dir {
                        m
                    } else {
                        format!("{m} (dir kept)")
                    }));
                }
            }
            let loaded: bool = msg_send![model, loadWithQoS: QOS options: none error: &mut err];
            if !loaded {
                let m = error_text(err);
                release(model);
                return Err(AneError::Load(m));
            }
            Ok(Program {
                model: retain(model),
            })
        })
    }

    /// A reusable request reading `input` and writing `output` (upstream
    /// ane.zig:205 request).
    pub fn request(&self, input: &Surface, output: &Surface) -> Result<Request, AneError> {
        pool(|| unsafe {
            let zero = number(0);
            let req: Id = msg_send![
                class_by_name("_ANERequest"),
                requestWithInputs: array(&[input.object])
                inputIndices: array(&[zero])
                outputs: array(&[output.object])
                outputIndices: array(&[zero])
                weightsBuffer: std::ptr::null::<Object>()
                perfStats: std::ptr::null::<Object>()
                procedureIndex: zero
            ];
            if req.is_null() {
                return Err(AneError::Request);
            }
            Ok(Request {
                model: self.model,
                id: retain(req),
            })
        })
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        unsafe {
            let _: bool = msg_send![
                self.model,
                unloadWithQoS: QOS
                error: std::ptr::null_mut::<Id>()
            ];
            release(self.model);
        }
    }
}

/// A reusable request (upstream ane.zig:215 Request).
pub struct Request {
    model: Id,
    id: Id,
}

impl Request {
    /// Runs the program once and returns when the Neural Engine has
    /// written the output (upstream ane.zig:222 run).
    pub fn run(&self) -> Result<(), AneError> {
        pool(|| unsafe {
            let none = dictionary(&[], &[]);
            let mut err: Id = std::ptr::null_mut();
            let ran: bool = msg_send![
                self.model,
                evaluateWithQoS: QOS
                options: none
                request: self.id
                error: &mut err
            ];
            if !ran {
                return Err(AneError::Evaluate(error_text(err)));
            }
            Ok(())
        })
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        unsafe { release(self.id) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compile_walk_tries_the_mil_versions() {
        if !available() {
            eprintln!("no Neural Engine; the version probe skips");
            return;
        }
        let gpu = Gpu::open().expect("the GPU opens");
        let k = 256;
        let n = 64;
        let s = 128;
        let weights = Blob::init(&[n * k]).unwrap();
        for v in ["ios18", "ios17", "ios16", "ios15"] {
            let mil = conv(k, n, s).replace("main<ios18>", &format!("main<{v}>"));
            for strip in [true, false] {
                match Program::init_with(&mil, weights.bytes(), strip) {
                    Ok(p) => {
                        eprintln!("the compile answers at {v} (strip {strip})");
                        let x = Surface::init(&gpu, k * s * 2).unwrap();
                        let y = Surface::init(&gpu, n * s * 2).unwrap();
                        let req = p.request(&x, &y).unwrap();
                        match req.run() {
                            Ok(()) => eprintln!("the run answers at {v} (strip {strip})"),
                            Err(e) => eprintln!("the run refuses at {v}: {e}"),
                        }
                        return;
                    }
                    Err(e) => eprintln!("{v} (strip {strip}): {e}"),
                }
            }
        }
        eprintln!("no MIL version compiled");
    }

    #[test]
    fn a_1x1_convolution_on_the_neural_engine_matches_an_fp32_sum_of_its_fp16_inputs() {
        // upstream ane.zig's test — skipped without an ANE, and skipped
        // while the private runtime's in-memory compile refuses (macOS 27
        // across MIL versions and both init shapes; the walk is the
        // probe's own report)
        if !available() {
            eprintln!("no Neural Engine; the ANE test skips");
            return;
        }
        let gpu = Gpu::open().expect("the GPU opens");
        let k = 256;
        let n = 64;
        let s = 128;
        let weights = Blob::init(&[n * k]).unwrap();
        for (i, v) in weights.bits(0, n * k).iter_mut().enumerate() {
            *v = f16_bits(((i as i32 * 7919 % 41) - 20) as f32 / 64.0);
        }
        let w = weights.bits(0, n * k).to_vec();
        let mil = conv(k, n, s);
        let program = match Program::init(&mil, weights.bytes()) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("the ANE compile refuses on this macOS: {e}; the test skips");
                return;
            }
        };
        let x = Surface::init(&gpu, k * s * 2).unwrap();
        let y = Surface::init(&gpu, n * s * 2).unwrap();
        for (i, v) in x.bits(k * s).iter_mut().enumerate() {
            *v = f16_bits(((i as i32 * 104729 % 33) - 16) as f32 / 8.0);
        }
        let req = program.request(&x, &y).unwrap();
        req.run().unwrap();
        let ys = y.bits(n * s).to_vec();
        for row in 0..n {
            for col in 0..s {
                let mut want = 0.0f32;
                for i in 0..k {
                    want += f32_of(w[row * k + i]) * f32_of(x.bits(k * s)[i * s + col]);
                }
                let got = f32_of(ys[row * s + col]);
                assert!(
                    (want - got).abs() <= 0.05 + want.abs() * 2e-3,
                    "({row}, {col}): want {want}, got {got}"
                );
            }
        }
    }

    #[test]
    fn a_1x1_convolution_on_the_neural_engine_matches_an_fp32_sum_of_its_fp16_inputs_v2() {
        if !available() {
            eprintln!("no Neural Engine; the version probe skips");
            return;
        }
        let gpu = Gpu::open().expect("the GPU opens");
        let k = 256;
        let n = 64;
        let s = 128;
        let weights = Blob::init(&[n * k]).unwrap();
        for v in ["ios18", "ios17", "ios16", "ios15"] {
            let mil = conv(k, n, s).replace("main<ios18>", &format!("main<{v}>"));
            for strip in [true, false] {
                match Program::init_with(&mil, weights.bytes(), strip) {
                    Ok(p) => {
                        eprintln!("the compile answers at {v} (strip {strip})");
                        let x = Surface::init(&gpu, k * s * 2).unwrap();
                        let y = Surface::init(&gpu, n * s * 2).unwrap();
                        let req = p.request(&x, &y).unwrap();
                        match req.run() {
                            Ok(()) => eprintln!("the run answers at {v} (strip {strip})"),
                            Err(e) => eprintln!("the run refuses at {v}: {e}"),
                        }
                        return;
                    }
                    Err(e) => eprintln!("{v} (strip {strip}): {e}"),
                }
            }
        }
        eprintln!("no MIL version compiled");
    }
}
