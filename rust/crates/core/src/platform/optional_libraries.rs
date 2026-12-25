//! Optional runtime dependencies: one diagnostic and discovery description
//! per feature.
//!
//! Port of `zig/src/platform/optional_libraries.zig` (155 lines). Zig's
//! comptime `Sys` become the [`Loader`] trait in [`open_with`]; the
//! production [`PlatformLoader`] opens through `dlopen` on Unix (the
//! same syscall the Zig `std.DynLib` uses), after `--confidential`'s
//! [`crate::platform::load_policy::allows`].

use std::cell::Cell;
use std::path::Path;

/// The platform video loader's shared object name.
///
/// Upstream: `video_library.zig:4  pub const soname`.
const VIDEO_SONAME: &str = "libtfvideo.so";

/// The grammar clone instruction, matching `platform/grammar_library.zig`.
#[cfg(test)]
const GRAMMAR_CLONE: &str =
    "git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar";

const INSTALL_CUBLASLT: &str = if cfg!(windows) {
    "install the NVIDIA CUDA 13 cuBLAS runtime; add its directory to PATH; a driver-only host does not include it"
} else {
    "install the NVIDIA CUDA 13 cuBLAS runtime; on Linux, add its directory to LD_LIBRARY_PATH; a driver-only host does not include it"
};
const INSTALL_CUBLAS: &str = if cfg!(windows) {
    "install the NVIDIA CUDA 13 cuBLAS runtime; add its directory to PATH"
} else {
    "install the NVIDIA CUDA 13 cuBLAS runtime; on Linux, add its directory to LD_LIBRARY_PATH"
};
const INSTALL_ROCBLAS: &str = if cfg!(windows) {
    "install the rocBLAS runtime matching the ROCm installation; add its directory to PATH"
} else {
    "install the rocBLAS runtime matching the ROCm installation; on Linux, add its directory to LD_LIBRARY_PATH"
};
const INSTALL_HIPBLASLT: &str = if cfg!(windows) {
    "install the hipBLASLt runtime matching the ROCm installation; add its directory to PATH"
} else {
    "install the hipBLASLt runtime matching the ROCm installation; on Linux, add its directory to LD_LIBRARY_PATH"
};
const INSTALL_MIOPEN: &str = if cfg!(windows) {
    "install the MIOpen runtime matching the ROCm installation; add its directory to PATH"
} else {
    "install the MIOpen runtime matching the ROCm installation; on Linux, add its directory to LD_LIBRARY_PATH"
};
const INSTALL_NCCL: &str = if cfg!(windows) {
    "install the NVIDIA NCCL 2 runtime compatible with CUDA 13; add its directory to PATH"
} else {
    "install the NVIDIA NCCL 2 runtime compatible with CUDA 13; on Linux, add its directory to LD_LIBRARY_PATH"
};
const INSTALL_RCCL: &str = if cfg!(windows) {
    "install the RCCL runtime matching the ROCm installation; add its directory to PATH"
} else {
    "install the RCCL runtime matching the ROCm installation; on Linux, add its directory to LD_LIBRARY_PATH"
};

/// One optional dependency.
///
/// Upstream: `optional_libraries.zig:11  pub const Id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Id {
    Cublaslt,
    Cublas,
    Rocblas,
    Hipblaslt,
    Miopen,
    Aotriton,
    Nccl,
    Verbs,
    Video,
    Jpeg,
    Webp,
    Pdfium,
    Grammar,
    Rccl,
    McdmaRpc,
    McdmaFabric,
}

/// The error each missing dependency reports.
///
/// Upstream: `optional_libraries.zig:12  pub const Failure`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    CublasLtUnavailable,
    CublasUnavailable,
    RocblasUnavailable,
    HipblasltUnavailable,
    MiopenUnavailable,
    AotritonUnavailable,
    NcclUnavailable,
    VerbsUnavailable,
    VideoLibraryUnavailable,
    JpegLibraryUnavailable,
    WebpLibraryUnavailable,
    PdfiumLibraryUnavailable,
    GrammarLibraryUnavailable,
    RcclUnavailable,
    McdmaRpcUnavailable,
    McdmaFabricUnavailable,
}

impl Failure {
    pub fn as_str(self) -> &'static str {
        match self {
            Failure::CublasLtUnavailable => "CublasLtUnavailable",
            Failure::CublasUnavailable => "CublasUnavailable",
            Failure::RocblasUnavailable => "RocblasUnavailable",
            Failure::HipblasltUnavailable => "HipblasltUnavailable",
            Failure::MiopenUnavailable => "MiopenUnavailable",
            Failure::AotritonUnavailable => "AotritonUnavailable",
            Failure::NcclUnavailable => "NcclUnavailable",
            Failure::VerbsUnavailable => "VerbsUnavailable",
            Failure::VideoLibraryUnavailable => "VideoLibraryUnavailable",
            Failure::JpegLibraryUnavailable => "JpegLibraryUnavailable",
            Failure::WebpLibraryUnavailable => "WebpLibraryUnavailable",
            Failure::PdfiumLibraryUnavailable => "PdfiumLibraryUnavailable",
            Failure::GrammarLibraryUnavailable => "GrammarLibraryUnavailable",
            Failure::RcclUnavailable => "RcclUnavailable",
            Failure::McdmaRpcUnavailable => "McdmaRpcUnavailable",
            Failure::McdmaFabricUnavailable => "McdmaFabricUnavailable",
        }
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for Failure {}

/// One optional dependency's diagnostic and discovery description.
///
/// Upstream: `optional_libraries.zig:13  pub const Spec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub id: Id,
    pub name: &'static str,
    pub names: &'static [&'static str],
    pub feature: &'static str,
    pub install: &'static str,
    pub failure: Failure,
    pub env: Option<&'static str>,
    pub local: bool,
}

impl Spec {
    /// The refusal message: `<names[0]> is required for <feature>; <install>`.
    ///
    /// Upstream: `optional_libraries.zig:28  item`'s `message` field.
    pub fn message(&self) -> String {
        format!(
            "{} is required for {}; {}",
            self.names[0], self.feature, self.install
        )
    }
}

#[allow(clippy::too_many_arguments)] // mirrors upstream's eight-field `item` helper
const fn item(
    id: Id,
    name: &'static str,
    names: &'static [&'static str],
    feature: &'static str,
    install: &'static str,
    failure: Failure,
    env: Option<&'static str>,
    local: bool,
) -> Spec {
    Spec {
        id,
        name,
        names,
        feature,
        install,
        failure,
        env,
        local,
    }
}

const NAMES_CUBLASLT: &[&str] = if cfg!(windows) {
    &["cublasLt64_13.dll"]
} else {
    &["libcublasLt.so.13", "libcublasLt.so"]
};
const NAMES_CUBLAS: &[&str] = if cfg!(windows) {
    &["cublas64_13.dll"]
} else {
    &["libcublas.so.13", "libcublas.so"]
};
const NAMES_ROCBLAS: &[&str] = if cfg!(windows) {
    &["rocblas.dll"]
} else {
    &["librocblas.so.5", "librocblas.so", "/opt/rocm/lib/librocblas.so"]
};
const NAMES_HIPBLASLT: &[&str] = if cfg!(windows) {
    &["hipblaslt.dll"]
} else {
    &["libhipblaslt.so.1", "libhipblaslt.so"]
};
const NAMES_MIOPEN: &[&str] = if cfg!(windows) {
    &["MIOpen.dll"]
} else {
    &["libMIOpen.so.1", "libMIOpen.so", "/opt/rocm/lib/libMIOpen.so.1"]
};
const NAMES_AOTRITON: &[&str] = &["libaotriton_v2.so.0.11.1"];
const NAMES_NCCL: &[&str] = if cfg!(windows) {
    &["nccl.dll"]
} else {
    &["libnccl.so.2"]
};
const NAMES_VERBS: &[&str] = if cfg!(target_os = "macos") {
    &["/usr/lib/librdma.dylib"]
} else {
    &["libibverbs.so.1"]
};
const NAMES_VIDEO: &[&str] = if cfg!(target_os = "macos") {
    &["libtfvideo.dylib"]
} else if cfg!(windows) {
    &["tfvideo.dll"]
} else {
    &[VIDEO_SONAME]
};
const NAMES_JPEG: &[&str] = if cfg!(target_os = "macos") {
    &["libturbojpeg.0.dylib"]
} else if cfg!(windows) {
    &["turbojpeg.dll"]
} else {
    &["libturbojpeg.so.0"]
};
const NAMES_WEBP: &[&str] = if cfg!(target_os = "macos") {
    &["libwebpdecoder.3.dylib"]
} else {
    &["libwebpdecoder.so.3"]
};
const NAMES_PDFIUM: &[&str] = if cfg!(target_os = "macos") {
    &["libpdfium.dylib"]
} else if cfg!(windows) {
    &["pdfium.dll"]
} else {
    &["libpdfium.so"]
};
const NAMES_GRAMMAR: &[&str] = if cfg!(target_os = "macos") {
    &["libtfgrammar.dylib"]
} else if cfg!(windows) {
    &["tfgrammar.dll"]
} else {
    &["libtfgrammar.so"]
};
const NAMES_RCCL: &[&str] = if cfg!(windows) {
    &["rccl.dll"]
} else {
    &["librccl.so.1", "librccl.so", "/opt/rocm/lib/librccl.so.1"]
};
const NAMES_MCDMA_RPC: &[&str] = if cfg!(target_os = "macos") {
    &["libmcdma-rpc.dylib"]
} else {
    &["libmcdma-rpc.so"]
};
const NAMES_MCDMA_FABRIC: &[&str] = if cfg!(target_os = "macos") {
    &["libmcdma-fabric.dylib"]
} else {
    &["libmcdma-fabric.so"]
};

const INSTALL_VERBS: &str = if cfg!(target_os = "macos") {
    "use a macOS installation with its RDMA runtime"
} else {
    "install rdma-core's libibverbs runtime and the provider for the network adapter"
};

/// Every optional runtime dependency, in the table order of `Id`.
///
/// Upstream: `optional_libraries.zig:36  pub const all`.
pub static ALL: &[Spec] = &[
    item(
        Id::Cublaslt,
        "cuBLASLt",
        NAMES_CUBLASLT,
        "CUDA vision towers (--vision) and CUDA cuBLASLt projections",
        INSTALL_CUBLASLT,
        Failure::CublasLtUnavailable,
        None,
        false,
    ),
    item(
        Id::Cublas,
        "cuBLAS",
        NAMES_CUBLAS,
        "Drama CUDA prompt and codec GEMMs",
        INSTALL_CUBLAS,
        Failure::CublasUnavailable,
        None,
        false,
    ),
    item(
        Id::Rocblas,
        "rocBLAS",
        NAMES_ROCBLAS,
        "HIP BF16 dense projections and image towers",
        INSTALL_ROCBLAS,
        Failure::RocblasUnavailable,
        None,
        false,
    ),
    item(
        Id::Hipblaslt,
        "hipBLASLt",
        NAMES_HIPBLASLT,
        "HIP BF16 projections with a fixed decode algorithm",
        INSTALL_HIPBLASLT,
        Failure::HipblasltUnavailable,
        None,
        false,
    ),
    item(
        Id::Miopen,
        "MIOpen",
        NAMES_MIOPEN,
        "HIP BF16 image convolutions",
        INSTALL_MIOPEN,
        Failure::MiopenUnavailable,
        None,
        false,
    ),
    item(
        Id::Aotriton,
        "AOTriton",
        NAMES_AOTRITON,
        "HIP BF16 flash attention",
        "install AOTriton 0.11.1 with its matching aotriton.images directory and set TENSORFOLD_AOTRITON to its library",
        Failure::AotritonUnavailable,
        Some("TENSORFOLD_AOTRITON"),
        false,
    ),
    item(
        Id::Nccl,
        "NCCL",
        NAMES_NCCL,
        "CUDA ranks (including the GLM pair)",
        INSTALL_NCCL,
        Failure::NcclUnavailable,
        None,
        false,
    ),
    item(
        Id::Verbs,
        "RDMA verbs",
        NAMES_VERBS,
        "RoCE/RDMA gathers",
        INSTALL_VERBS,
        Failure::VerbsUnavailable,
        None,
        false,
    ),
    item(
        Id::Video,
        "TensorFold video",
        NAMES_VIDEO,
        "video inputs (--vision)",
        "build the optional zig build video -Dffmpeg=PREFIX runtime against FFmpeg 9.0.2 and place it in lib beside the server; see packaging/RUNTIME.md",
        Failure::VideoLibraryUnavailable,
        None,
        true,
    ),
    item(
        Id::Jpeg,
        "libjpeg-turbo",
        NAMES_JPEG,
        "JPEG inputs (--vision)",
        "install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path",
        Failure::JpegLibraryUnavailable,
        Some("TENSORFOLD_LIBTURBOJPEG"),
        true,
    ),
    item(
        Id::Webp,
        "libwebp",
        NAMES_WEBP,
        "WebP inputs (--vision)",
        "install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path",
        Failure::WebpLibraryUnavailable,
        Some("TENSORFOLD_LIBWEBP"),
        true,
    ),
    item(
        Id::Pdfium,
        "PDFium",
        NAMES_PDFIUM,
        "PDF inputs (--vision --vision-pdf)",
        "install PDFium (chromium/7725) in lib/ beside the server or set TENSORFOLD_LIBPDFIUM to its file",
        Failure::PdfiumLibraryUnavailable,
        Some("TENSORFOLD_LIBPDFIUM"),
        true,
    ),
    item(
        Id::Grammar,
        "TensorFold grammar",
        NAMES_GRAMMAR,
        "structured output and required tool calls (HTTP 400 when missing)",
        "restore the matching release archive's lib/ directory or run zig build grammar -Dxgrammar=DIR; prepare DIR with git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar",
        Failure::GrammarLibraryUnavailable,
        None,
        true,
    ),
    item(
        Id::Rccl,
        "RCCL",
        NAMES_RCCL,
        "HIP tensor-parallel ranks",
        INSTALL_RCCL,
        Failure::RcclUnavailable,
        None,
        false,
    ),
    item(
        Id::McdmaRpc,
        "MCDMA RPC",
        NAMES_MCDMA_RPC,
        "MCDMA mailbox and Metal speed-up communication",
        "build and install MCDMA's RPC helper and set MCDMA_RPC_LIBRARY to its file",
        Failure::McdmaRpcUnavailable,
        Some("MCDMA_RPC_LIBRARY"),
        false,
    ),
    item(
        Id::McdmaFabric,
        "MCDMA fabric",
        NAMES_MCDMA_FABRIC,
        "MCDMA peer fabric",
        "build MCDMA's fabric helper and name its inspected absolute path in the peer settings",
        Failure::McdmaFabricUnavailable,
        None,
        false,
    ),
];

impl Id {
    fn index(self) -> usize {
        match self {
            Id::Cublaslt => 0,
            Id::Cublas => 1,
            Id::Rocblas => 2,
            Id::Hipblaslt => 3,
            Id::Miopen => 4,
            Id::Aotriton => 5,
            Id::Nccl => 6,
            Id::Verbs => 7,
            Id::Video => 8,
            Id::Jpeg => 9,
            Id::Webp => 10,
            Id::Pdfium => 11,
            Id::Grammar => 12,
            Id::Rccl => 13,
            Id::McdmaRpc => 14,
            Id::McdmaFabric => 15,
        }
    }
}

/// The spec row for `id`.
///
/// Upstream: `optional_libraries.zig:55  pub fn spec`.
pub fn spec(id: Id) -> &'static Spec {
    &ALL[id.index()]
}

/// The message explaining `err`, when it is one of the optional-library
/// failures.
///
/// Upstream: `optional_libraries.zig:59  pub fn explain`.
pub fn explain(err: Failure) -> Option<String> {
    ALL.iter()
        .find(|s| s.failure == err)
        .map(Spec::message)
}

/// A missing dependency's failure, logging its warning outside boundary
/// reporting.
///
/// Upstream: `optional_libraries.zig:65  pub fn unavailable`.
pub fn unavailable(id: Id) -> Failure {
    let s = spec(id);
    warn(id);
    s.failure
}

thread_local! {
    static BOUNDARY_REPORTS: Cell<bool> = const { Cell::new(false) };
}

/// The scope where the native caller renders the refusal, so direct warning
/// lines are suppressed; dropping restores the previous state.
///
/// Upstream: `optional_libraries.zig:71  pub const Boundary`.
pub struct Boundary {
    previous: bool,
}

impl Drop for Boundary {
    fn drop(&mut self) {
        BOUNDARY_REPORTS.with(|b| b.set(self.previous));
    }
}

/// Enters boundary reporting (upstream: `optional_libraries.zig:79
/// atBoundary`).
pub fn at_boundary() -> Boundary {
    BOUNDARY_REPORTS.with(|b| {
        let previous = b.get();
        b.set(true);
        Boundary { previous }
    })
}

/// Logs one missing dependency's warning unless a boundary will render it.
///
/// Upstream: `optional_libraries.zig:88  pub fn warn`.
pub fn warn(id: Id) {
    if BOUNDARY_REPORTS.with(Cell::get) {
        return;
    }
    eprintln!("{}", spec(id).message());
}

/// The RPC runtime and discovery share these absolute defaults, after a
/// nonempty MCDMA_RPC_LIBRARY.
///
/// Upstream: `optional_libraries.zig:99  pub fn rpcPaths`.
pub fn rpc_paths() -> &'static [&'static str] {
    if cfg!(target_os = "macos") {
        &["/usr/local/lib/libmcdma-rpc.dylib"]
    } else {
        &["/usr/local/lib/libmcdma-rpc.so", "/usr/lib/libmcdma-rpc.so"]
    }
}

/// One dependency's discovery row.
///
/// Upstream: `optional_libraries.zig:104  pub const Status`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
    pub name: &'static str,
    pub feature: &'static str,
    pub soname: &'static str,
    pub found: bool,
    pub install: &'static str,
    pub usable: Option<bool>,
    pub problem: Option<String>,
}

/// A library loader (upstream's `Sys.DynLib`).
pub trait Loader {
    type Handle;

    /// Opens the library at `path`.
    fn open(&mut self, path: &str) -> Option<Self::Handle>;
}

/// A library loaded through `dlopen`; the handle is intentionally kept open
/// until process exit, matching upstream's "keep every found loader reference
/// until exit" comment (constructors may register exit handlers).
pub struct LoadedLibrary {
    handle: *mut std::ffi::c_void,
}

impl LoadedLibrary {
    pub fn is_open(&self) -> bool {
        !self.handle.is_null()
    }
}

// Safety: the handle is an opaque library reference that stays open for the
// process lifetime; no Rust reference aliases it.
unsafe impl Send for LoadedLibrary {}
unsafe impl Sync for LoadedLibrary {}

/// The production loader: `dlopen` after `--confidential`'s policy allows the
/// path, or `LoadLibraryW` on Windows.
pub struct PlatformLoader;

#[cfg(unix)]
impl Loader for PlatformLoader {
    type Handle = LoadedLibrary;

    fn open(&mut self, path: &str) -> Option<LoadedLibrary> {
        if !crate::platform::load_policy::allows(path) {
            return None;
        }
        let cpath = std::ffi::CString::new(path).ok()?;
        // SAFETY: `cpath` is a NUL-terminated path alive for the call; `dlopen`
        // returns a library handle or null, and the handle stays open for the
        // process lifetime (never closed).
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        (!handle.is_null()).then_some(LoadedLibrary { handle })
    }
}

#[cfg(windows)]
impl Loader for PlatformLoader {
    type Handle = LoadedLibrary;

    fn open(&mut self, path: &str) -> Option<LoadedLibrary> {
        let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe extern "system" {
            fn LoadLibraryW(name: *const u16) -> *mut std::ffi::c_void;
        }
        // SAFETY: `wide` is a live NUL-terminated wide path.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        (!handle.is_null()).then_some(LoadedLibrary { handle })
    }
}

#[cfg(not(any(unix, windows)))]
impl Loader for PlatformLoader {
    type Handle = LoadedLibrary;

    fn open(&mut self, _path: &str) -> Option<LoadedLibrary> {
        None
    }
}

fn open_one<L: Loader>(
    loader: &mut L,
    s: &Spec,
    env: &dyn Fn(&str) -> Option<String>,
    exe: Option<&Path>,
) -> Option<L::Handle> {
    if cfg!(target_os = "linux") && s.id == Id::Video {
        if let Some(dir) = exe {
            for path in [
                dir.join("..").join("lib").join(VIDEO_SONAME),
                dir.join(VIDEO_SONAME),
            ] {
                if let Some(handle) = loader.open(&path.to_string_lossy()) {
                    return Some(handle);
                }
            }
        }
        return loader.open(VIDEO_SONAME);
    }
    if let Some(name) = s.env {
        if let Some(value) = env(name) {
            if value.is_empty() && s.id != Id::McdmaRpc {
                return None;
            }
            if !value.is_empty() {
                return loader.open(&value);
            }
        }
    }
    if s.local {
        if let Some(dir) = exe {
            for name in s.names {
                let candidates = [
                    dir.join("..").join("lib").join(name),
                    dir.join(name),
                ];
                for path in candidates {
                    if let Some(handle) = loader.open(&path.to_string_lossy()) {
                        return Some(handle);
                    }
                }
            }
        }
    }
    if s.id == Id::Pdfium {
        return None;
    }
    if cfg!(target_os = "macos") && matches!(s.id, Id::Jpeg | Id::Webp) {
        let package = if s.id == Id::Jpeg {
            "jpeg-turbo"
        } else {
            "webp"
        };
        for root in ["/opt/homebrew/opt", "/usr/local/opt"] {
            let path = format!("{root}/{package}/lib/{}", s.names[0]);
            if let Some(handle) = loader.open(&path) {
                return Some(handle);
            }
        }
    }
    if s.id == Id::McdmaRpc {
        for path in rpc_paths() {
            if let Some(handle) = loader.open(path) {
                return Some(handle);
            }
        }
        return None;
    }
    for name in s.names {
        if let Some(handle) = loader.open(name) {
            return Some(handle);
        }
    }
    None
}

fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Opens `s` using `loader`, environment lookup `env`, and executable
/// directory `exe`; upstream's `open(Sys, a, exe)`.
pub fn open_with<L: Loader>(
    loader: &mut L,
    s: &Spec,
    env: &dyn Fn(&str) -> Option<String>,
    exe: Option<&Path>,
) -> Option<L::Handle> {
    open_one(loader, s, env, exe)
}

/// Opens `s` with the production loader and process environment.
///
/// Upstream: `optional_libraries.zig:116  pub fn open`.
pub fn open(s: &Spec, exe: Option<&Path>) -> Option<LoadedLibrary> {
    open_one(&mut PlatformLoader, s, &process_env, exe)
}

/// Whether `s` is available through the production loader.
///
/// Upstream: `optional_libraries.zig:146  pub fn found`.
pub fn found(s: &Spec, exe: Option<&Path>) -> bool {
    open(s, exe).is_some()
}

fn executable_dir() -> Option<std::path::PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
}

/// Reports one missing startup dependency using the same candidates and
/// warning as its runtime refusal.
///
/// Upstream: `optional_libraries.zig:94  pub fn warnMissing`.
pub fn warn_missing(id: Id, exe: Option<&Path>) {
    let s = spec(id);
    let exe = exe.map(Path::to_path_buf).or_else(executable_dir);
    if !found(s, exe.as_deref()) {
        warn(id);
    }
}

/// Loader discovery only: symbols, pinned codec versions, device support and
/// feature configuration remain unchecked.
///
/// Upstream: `optional_libraries.zig:111  pub fn probe`.
pub fn probe(exe: Option<&Path>) -> Vec<Status> {
    let exe = exe.map(Path::to_path_buf).or_else(executable_dir);
    ALL.iter()
        .map(|s| Status {
            name: s.name,
            feature: s.feature,
            soname: s.names[0],
            found: found(s, exe.as_deref()),
            install: s.install,
            usable: None,
            problem: None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeLoader {
        tried: Vec<String>,
        accept: Option<usize>,
    }

    impl FakeLoader {
        fn new(accept: Option<usize>) -> FakeLoader {
            FakeLoader {
                tried: Vec::new(),
                accept,
            }
        }
    }

    impl Loader for FakeLoader {
        type Handle = usize;

        fn open(&mut self, path: &str) -> Option<usize> {
            let index = self.tried.len();
            self.tried.push(path.to_string());
            (self.accept == Some(index)).then_some(7)
        }
    }

    #[test]
    fn every_spec_has_a_unique_id_and_exact_message() {
        assert_eq!(ALL.len(), 16);
        for (i, s) in ALL.iter().enumerate() {
            assert_eq!(s.id.index(), i);
            assert!(!s.names.is_empty());
            assert_eq!(spec(s.id).id, s.id);
            let message = s.message();
            assert!(message.starts_with(s.names[0]));
            assert!(message.contains(s.feature));
            assert!(message.ends_with(s.install));
        }
        assert_eq!(
            explain(Failure::CublasLtUnavailable),
            Some(spec(Id::Cublaslt).message())
        );
        assert_eq!(explain(Failure::JpegLibraryUnavailable), Some(spec(Id::Jpeg).message()));
    }

    #[test]
    fn catalog_messages_match_the_existing_picture_codec_constants() {
        #[cfg(target_os = "macos")]
        {
            assert_eq!(spec(Id::Jpeg).message(), crate::picture_codec::JPEG_MISSING);
            assert_eq!(spec(Id::Webp).message(), crate::picture_codec::WEBP_MISSING);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = crate::picture_codec::JPEG_MISSING;
            let _ = crate::picture_codec::WEBP_MISSING;
        }
        assert!(spec(Id::Grammar).install.ends_with(GRAMMAR_CLONE));
        assert_eq!(crate::platform::grammar_library::CLONE, GRAMMAR_CLONE);
    }

    #[test]
    fn boundary_reporting_suppresses_and_restores_warnings() {
        assert!(!BOUNDARY_REPORTS.with(Cell::get));
        {
            let _guard = at_boundary();
            assert!(BOUNDARY_REPORTS.with(Cell::get));
        }
        assert!(!BOUNDARY_REPORTS.with(Cell::get));
    }

    #[test]
    fn local_candidates_try_lib_beside_then_bare_and_honor_env_override() {
        let env = |__name: &str| None;
        let exe = Path::new("/fixture/bin");
        let video = spec(Id::Video);
        let sep = std::path::MAIN_SEPARATOR;
        for at in 0..4 {
            let mut loader = FakeLoader::new(if at < 3 { Some(at) } else { None });
            let got = open_one(&mut loader, video, &env, Some(exe));
            assert_eq!(got.is_some(), at < 3);
            let expected = [
                format!("/fixture/bin{sep}..{sep}lib{sep}{}", video.names[0]),
                format!("/fixture/bin{sep}{}", video.names[0]),
                video.names[0].to_string(),
            ];
            assert_eq!(loader.tried, expected[..loader.tried.len()]);
        }

        // On Linux the video library uses the executable-relative video loader.
        #[cfg(target_os = "linux")]
        {
            let mut loader = FakeLoader::new(Some(1));
            assert!(open_one(&mut loader, video, &env, Some(exe)).is_some());
            assert_eq!(loader.tried.len(), 2);
            assert_eq!(loader.tried[1], format!("/fixture/bin{sep}libtfvideo.so"));
        }

        // An explicit environment override wins and takes only that path.
        let jpeg = spec(Id::Jpeg);
        let env = |name: &str| (name == "TENSORFOLD_LIBTURBOJPEG").then(|| "/opt/jpeg.so".to_string());
        let mut loader = FakeLoader::new(Some(0));
        assert!(open_one(&mut loader, jpeg, &env, Some(exe)).is_some());
        assert_eq!(loader.tried, ["/opt/jpeg.so"]);
    }

    #[test]
    fn empty_override_refuses_except_mcdma_rpc_and_pdfium_stays_local() {
        let exe = Path::new("/fixture/bin");
        let env = |__name: &str| Some(String::new());
        let mut loader = FakeLoader::new(Some(0));
        assert!(open_one(&mut loader, spec(Id::Jpeg), &env, Some(exe)).is_none());
        assert!(loader.tried.is_empty());

        let mut loader = FakeLoader::new(Some(0));
        assert!(open_one(&mut loader, spec(Id::McdmaRpc), &env, Some(exe)).is_some());
        assert_eq!(loader.tried, [rpc_paths()[0]]);
    }

    #[test]
    fn rpc_paths_match_the_platform_defaults() {
        #[cfg(target_os = "macos")]
        assert_eq!(rpc_paths(), ["/usr/local/lib/libmcdma-rpc.dylib"]);
        #[cfg(not(target_os = "macos"))]
        assert_eq!(
            rpc_paths(),
            ["/usr/local/lib/libmcdma-rpc.so", "/usr/lib/libmcdma-rpc.so"]
        );
    }
}
