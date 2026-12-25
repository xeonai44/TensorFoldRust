//! The Vulkan loader and one 1.3 instance; partial function tables never escape.
//!
//! Port of `zig/src/vulkan/runtime.zig` (178 lines). The platform loader is
//! `dlopen`/`dlsym` on Unix (`std.DynLib` upstream); a failed lookup returns
//! `MissingSymbol`.

use crate::vk::{self, Handle, VkResult};
use core::ffi::{c_char, c_int, c_void};
use std::ffi::CString;

/// Every refusal of the Vulkan host side, with upstream's names.
///
/// Upstream: `runtime.zig:7  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DriverUnavailable,
    MissingSymbol,
    VulkanVersion,
    VulkanFailed,
    OutOfMemory,
    /// A fence did not signal in time: the GPU may still use the submission's
    /// resources, so the caller exits at once.
    Timeout,
    /// A submit or fence wait failed with the work's state unknown: the GPU
    /// may still use it; the caller exits.
    InFlight,
    /// A post-wait fence reset failed and left the fence signaled: the stream
    /// is poisoned; the caller exits.
    FencePoisoned,
    /// A command-buffer end failed and left the buffer invalid: the stream is
    /// poisoned; the caller exits.
    CommandBufferInvalid,
    DeviceLost,
    NoDevice,
    SoftwareDevice,
    NoComputeQueue,
    MissingFeature,
    OutOfRange,
    Misaligned,
    TooLarge,
    NotMapped,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DriverUnavailable => "DriverUnavailable",
            Error::MissingSymbol => "MissingSymbol",
            Error::VulkanVersion => "VulkanVersion",
            Error::VulkanFailed => "VulkanFailed",
            Error::OutOfMemory => "OutOfMemory",
            Error::Timeout => "Timeout",
            Error::InFlight => "InFlight",
            Error::FencePoisoned => "FencePoisoned",
            Error::CommandBufferInvalid => "CommandBufferInvalid",
            Error::DeviceLost => "DeviceLost",
            Error::NoDevice => "NoDevice",
            Error::SoftwareDevice => "SoftwareDevice",
            Error::NoComputeQueue => "NoComputeQueue",
            Error::MissingFeature => "MissingFeature",
            Error::OutOfRange => "OutOfRange",
            Error::Misaligned => "Misaligned",
            Error::TooLarge => "TooLarge",
            Error::NotMapped => "NotMapped",
            Error::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for Error {}

/// `VK_MAKE_API_VERSION(0, 1, 3, 0)`.
///
/// Upstream: `runtime.zig:47  pub const api_1_3`.
pub const API_1_3: u32 = (1 << 22) | (3 << 12);

/// Whether a packed Vulkan version is 1.3 or later; the variant bits are ignored.
///
/// Upstream: `runtime.zig:50  pub fn atLeast13`.
pub fn at_least_13(version: u32) -> bool {
    let major = (version >> 22) & 0x7f;
    let minor = (version >> 12) & 0x3ff;
    major > 1 || (major == 1 && minor >= 3)
}

/// What the loader answers for a null instance.
///
/// Upstream: `runtime.zig:19  const GlobalApi`.
#[derive(Clone, Copy)]
pub struct GlobalApi {
    pub vk_enumerate_instance_version:
        unsafe extern "C" fn(*mut u32) -> VkResult,
    pub vk_create_instance: unsafe extern "C" fn(
        *const vk::VkInstanceCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult,
}

/// Every field of `GlobalApi` from `get`, or `MissingSymbol` when any one is absent.
///
/// Upstream: `runtime.zig:60  pub fn resolve` over `GlobalApi`.
pub fn resolve_global(
    get: &mut dyn FnMut(&str) -> Option<*mut c_void>,
) -> Result<GlobalApi, Error> {
    let n = get("vkEnumerateInstanceVersion").ok_or(Error::MissingSymbol)?;
    let c = get("vkCreateInstance").ok_or(Error::MissingSymbol)?;
    // SAFETY: each non-null symbol is the entry point of that exact name,
    // resolved from the Vulkan loader's instance-proc table.
    unsafe {
        Ok(GlobalApi {
            vk_enumerate_instance_version: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut u32) -> VkResult,
            >(n),
            vk_create_instance: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(
                    *const vk::VkInstanceCreateInfo,
                    *const c_void,
                    *mut Handle,
                ) -> VkResult,
            >(c),
        })
    }
}

/// The instance-level table, resolved completely or not at all.
///
/// Upstream: `runtime.zig:26  pub const InstanceApi`.
#[derive(Clone, Copy)]
pub struct InstanceApi {
    pub vk_destroy_instance: unsafe extern "C" fn(Handle, *const c_void),
    pub vk_enumerate_physical_devices:
        unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> VkResult,
    pub vk_get_physical_device_properties2: unsafe extern "C" fn(Handle, *mut c_void),
    pub vk_get_physical_device_features2: unsafe extern "C" fn(Handle, *mut c_void),
    pub vk_get_physical_device_queue_family_properties:
        unsafe extern "C" fn(Handle, *mut u32, *mut c_void),
    pub vk_get_physical_device_memory_properties: unsafe extern "C" fn(Handle, *mut c_void),
    pub vk_create_device: unsafe extern "C" fn(
        Handle,
        *const c_void,
        *const c_void,
        *mut Handle,
    ) -> VkResult,
    pub vk_get_device_proc_addr: unsafe extern "C" fn(Handle, *const u8) -> *mut c_void,
}

/// Resolves every field of the instance table from `get(instance, name)`.
pub fn resolve_instance(
    instance: Handle,
    get: &mut dyn FnMut(Handle, &str) -> Option<*mut c_void>,
) -> Result<InstanceApi, Error> {
    macro_rules! sym {
        ($name:literal, $ty:ty) => {{
            let p = get(instance, $name).ok_or(Error::MissingSymbol)?;
            // SAFETY: the loader resolved the exact symbol for this instance.
            unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
        }};
    }
    Ok(InstanceApi {
        vk_destroy_instance: sym!(
            "vkDestroyInstance",
            unsafe extern "C" fn(Handle, *const c_void)
        ),
        vk_enumerate_physical_devices: sym!(
            "vkEnumeratePhysicalDevices",
            unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> VkResult
        ),
        vk_get_physical_device_properties2: sym!(
            "vkGetPhysicalDeviceProperties2",
            unsafe extern "C" fn(Handle, *mut c_void)
        ),
        vk_get_physical_device_features2: sym!(
            "vkGetPhysicalDeviceFeatures2",
            unsafe extern "C" fn(Handle, *mut c_void)
        ),
        vk_get_physical_device_queue_family_properties: sym!(
            "vkGetPhysicalDeviceQueueFamilyProperties",
            unsafe extern "C" fn(Handle, *mut u32, *mut c_void)
        ),
        vk_get_physical_device_memory_properties: sym!(
            "vkGetPhysicalDeviceMemoryProperties",
            unsafe extern "C" fn(Handle, *mut c_void)
        ),
        vk_create_device: sym!(
            "vkCreateDevice",
            unsafe extern "C" fn(Handle, *const c_void, *const c_void, *mut Handle) -> VkResult
        ),
        vk_get_device_proc_addr: sym!(
            "vkGetDeviceProcAddr",
            unsafe extern "C" fn(Handle, *const u8) -> *mut c_void
        ),
    })
}

#[cfg(unix)]
mod platform {
    use super::*;

    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    const RTLD_NOW: c_int = 2;

    pub struct DynLib(*mut c_void);

    impl DynLib {
        pub fn open(path: &str) -> Result<DynLib, Error> {
            let c = CString::new(path).map_err(|_| Error::DriverUnavailable)?;
            // SAFETY: the loader opens the NUL-terminated path; the handle is
            // owned by the returned value and closed once in `close`.
            let p = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
            if p.is_null() {
                return Err(Error::DriverUnavailable);
            }
            Ok(DynLib(p))
        }

        pub fn lookup(&self, name: &str) -> Option<*mut c_void> {
            let c = CString::new(name).ok()?;
            // SAFETY: `self.0` is an open library handle; the symbol name is
            // NUL-terminated.
            let p = unsafe { dlsym(self.0, c.as_ptr()) };
            (!p.is_null()).then_some(p)
        }

        pub fn close(self) {
            // SAFETY: the handle was opened in `open` and is closed once.
            unsafe {
                dlclose(self.0);
            }
        }
    }
}

#[cfg(not(unix))]
mod platform {
    use super::*;
    pub struct DynLib(*mut c_void);
    impl DynLib {
        pub fn open(_path: &str) -> Result<DynLib, Error> {
            Err(Error::DriverUnavailable)
        }
        pub fn lookup(&self, _name: &str) -> Option<*mut c_void> {
            None
        }
        pub fn close(self) {}
    }
}

/// The opened loader and one Vulkan 1.3 instance.
///
/// Upstream: `runtime.zig:79  pub const Runtime`.
pub struct Runtime {
    lib: platform::DynLib,
    instance: Handle,
    pub api: InstanceApi,
}

impl Runtime {
    /// Opens the platform Vulkan loader by its usual name.
    ///
    /// Upstream: `runtime.zig:85  pub fn open`.
    pub fn open() -> Result<Runtime, Error> {
        Runtime::open_path(if cfg!(target_os = "windows") {
            "vulkan-1.dll"
        } else if cfg!(target_os = "macos") {
            "libvulkan.1.dylib"
        } else {
            "libvulkan.so.1"
        })
    }

    /// The loader at `path` and a Vulkan 1.3 instance with no layers or
    /// extensions.
    ///
    /// Upstream: `runtime.zig:94  pub fn openPath`.
    pub fn open_path(path: &str) -> Result<Runtime, Error> {
        let lib = platform::DynLib::open(path)?;
        let Some(gipa_ptr) = lib.lookup("vkGetInstanceProcAddr") else {
            lib.close();
            return Err(Error::MissingSymbol);
        };
        // SAFETY: the loader exports vkGetInstanceProcAddr with this exact
        // Vulkan signature.
        let gipa = unsafe {
            std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, *const u8) -> *mut c_void,
            >(gipa_ptr)
        };
        let mut get_global = |name: &str| -> Option<*mut c_void> {
            let c = CString::new(name).ok()?;
            // SAFETY: a null instance asks the loader for a global entry point.
            let p = unsafe { gipa(std::ptr::null_mut(), c.as_ptr() as *const u8) };
            (!p.is_null()).then_some(p)
        };
        let global = match resolve_global(&mut get_global) {
            Ok(g) => g,
            Err(e) => {
                lib.close();
                return Err(e);
            }
        };
        let mut version: u32 = 0;
        // SAFETY: the resolved entry point fills the version word.
        let r = unsafe { (global.vk_enumerate_instance_version)(&mut version) };
        if let Err(e) = check(r) {
            lib.close();
            return Err(e);
        }
        if !at_least_13(version) {
            lib.close();
            return Err(Error::VulkanVersion);
        }
        let app = vk::VkApplicationInfo {
            s_type: vk::VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: std::ptr::null(),
            p_application_name: std::ptr::null(),
            application_version: 0,
            p_engine_name: c"TensorFold".as_ptr() as *const u8,
            engine_version: 0,
            api_version: API_1_3,
        };
        let info = vk::VkInstanceCreateInfo {
            s_type: vk::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            p_application_info: &app,
            enabled_layer_count: 0,
            pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: std::ptr::null(),
        };
        let mut instance: Handle = std::ptr::null_mut();
        // SAFETY: the creation info references `app` for the call.
        let r = unsafe { (global.vk_create_instance)(&info, std::ptr::null(), &mut instance) };
        if let Err(e) = check(r) {
            lib.close();
            return Err(e);
        }
        if instance.is_null() {
            lib.close();
            return Err(Error::VulkanFailed);
        }
        let mut get_instance = |instance: Handle, name: &str| -> Option<*mut c_void> {
            let c = CString::new(name).ok()?;
            // SAFETY: the instance was created above and is alive here.
            let p = unsafe { gipa(instance, c.as_ptr() as *const u8) };
            (!p.is_null()).then_some(p)
        };
        match resolve_instance(instance, &mut get_instance) {
            Ok(api) => Ok(Runtime {
                lib,
                instance,
                api,
            }),
            Err(e) => {
                if let Ok(destroy) = resolve_instance_destroy(instance, &mut get_instance) {
                    // SAFETY: the instance is still alive and destroy is its
                    // own vkDestroyInstance entry.
                    unsafe { destroy(instance, std::ptr::null()) };
                }
                lib.close();
                Err(e)
            }
        }
    }

    /// Destroys the instance; every device opened on it is already closed.
    ///
    /// Upstream: `runtime.zig:116  pub fn close`.
    pub fn close(self) {
        // SAFETY: the instance and its resolved table are alive until here.
        unsafe { (self.api.vk_destroy_instance)(self.instance, std::ptr::null()) };
        self.lib.close();
    }
}

fn resolve_instance_destroy(
    instance: Handle,
    get: &mut dyn FnMut(Handle, &str) -> Option<*mut c_void>,
) -> Result<unsafe extern "C" fn(Handle, *const c_void), Error> {
    let p = get(instance, "vkDestroyInstance").ok_or(Error::MissingSymbol)?;
    // SAFETY: the loader resolved the exact destroy entry for this instance.
    unsafe {
        Ok(std::mem::transmute::<
            *mut c_void,
            unsafe extern "C" fn(Handle, *const c_void),
        >(p))
    }
}

/// `VK_SUCCESS`, or the named error a failed call maps to.
///
/// Upstream: `runtime.zig:124  pub fn check`.
pub fn check(result: VkResult) -> Result<(), Error> {
    match result {
        vk::VK_SUCCESS => Ok(()),
        vk::VK_ERROR_OUT_OF_HOST_MEMORY | vk::VK_ERROR_OUT_OF_DEVICE_MEMORY => {
            Err(Error::OutOfMemory)
        }
        vk::VK_ERROR_DEVICE_LOST => Err(Error::DeviceLost),
        vk::VK_TIMEOUT => Err(Error::Timeout),
        _ => Err(Error::VulkanFailed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors runtime.zig:133: absent Vulkan loader fails closed.
    #[test]
    fn absent_vulkan_loader_fails_closed() {
        assert_eq!(
            Runtime::open_path("/nonexistent/tensorfold-test/libvulkan.so.1").err(),
            Some(Error::DriverUnavailable)
        );
    }

    /// Mirrors runtime.zig:137: a real non-Vulkan library cannot satisfy
    /// admission.
    #[test]
    fn a_real_non_vulkan_library_cannot_satisfy_admission() {
        let path = if cfg!(target_os = "macos") {
            "/usr/lib/libSystem.B.dylib"
        } else if cfg!(target_os = "linux") {
            "libc.so.6"
        } else {
            return;
        };
        assert_eq!(Runtime::open_path(path).err(), Some(Error::MissingSymbol));
    }

    /// Mirrors runtime.zig:146: a function table resolves completely or not
    /// at all.
    #[test]
    fn a_function_table_resolves_completely_or_not_at_all() {
        fn entry() {}
        let p = entry as *const () as *mut c_void;
        let api = resolve_global(&mut |_| Some(p)).expect("every symbol");
        assert_eq!(
            api.vk_create_instance as *const () as usize,
            entry as *const () as usize
        );
        assert_eq!(
            resolve_global(&mut |name| {
                if name == "vkCreateInstance" {
                    None
                } else {
                    Some(p)
                }
            })
            .err(),
            Some(Error::MissingSymbol)
        );
    }

    /// Mirrors runtime.zig:161: only Vulkan 1.3 or later is admitted.
    #[test]
    fn only_vulkan_1_3_or_later_is_admitted() {
        assert!(at_least_13(API_1_3));
        assert!(at_least_13(API_1_3 | 239));
        assert!(at_least_13((1 << 22) | (4 << 12)));
        assert!(at_least_13(2 << 22));
        assert!(!at_least_13((1 << 22) | (2 << 12) | 250));
        assert!(!at_least_13((1 << 29) | (1 << 22) | (2 << 12)));
        assert!(!at_least_13(0));
    }

    /// Mirrors runtime.zig:171: failed Vulkan results map to named errors.
    #[test]
    fn failed_vulkan_results_map_to_named_errors() {
        assert_eq!(check(vk::VK_SUCCESS), Ok(()));
        assert_eq!(
            check(vk::VK_ERROR_OUT_OF_DEVICE_MEMORY),
            Err(Error::OutOfMemory)
        );
        assert_eq!(
            check(vk::VK_ERROR_OUT_OF_HOST_MEMORY),
            Err(Error::OutOfMemory)
        );
        assert_eq!(check(vk::VK_ERROR_DEVICE_LOST), Err(Error::DeviceLost));
        assert_eq!(check(vk::VK_TIMEOUT), Err(Error::Timeout));
        assert_eq!(
            check(vk::VK_ERROR_INITIALIZATION_FAILED),
            Err(Error::VulkanFailed)
        );
    }
}
