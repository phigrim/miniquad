//! OHOS Vulkan window-system integration for ash 0.38.
//!
//! ABI definitions follow the HarmonyOS SDK's vulkan/vulkan_ohos.h and
//! VK_STRUCTURE_TYPE_SURFACE_CREATE_INFO_OHOS in vulkan_core.h. ash 0.38
//! predates these bindings. Use instance entry-point lookup so the desktop
//! build does not gain a link dependency on OHOS libraries.

use alloc::{format, string::String};
use ash::vk;
use core::{
    ffi::{c_void, CStr},
    ptr::NonNull,
};

pub(super) const SURFACE_EXTENSION_NAME: &CStr = c"VK_OHOS_surface";
const SURFACE_CREATE_INFO_OHOS: vk::StructureType = vk::StructureType::from_raw(1_000_685_000);

#[repr(C)]
struct SurfaceCreateInfoOhos {
    s_type: vk::StructureType,
    p_next: *const c_void,
    flags: vk::Flags,
    window: *mut c_void,
}

type CreateSurfaceOhos = unsafe extern "system" fn(
    vk::Instance,
    *const SurfaceCreateInfoOhos,
    *const vk::AllocationCallbacks<'static>,
    *mut vk::SurfaceKHR,
) -> vk::Result;

/// The window and enabled instance extension must outlive the returned surface.
#[cfg(target_env = "ohos")]
pub(super) unsafe fn create_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    window: NonNull<c_void>,
) -> Result<vk::SurfaceKHR, crate::InstanceError> {
    // SAFETY: instance was created by this entry; the function name is NUL-terminated.
    let address =
        unsafe { entry.get_instance_proc_addr(instance.handle(), c"vkCreateSurfaceOHOS".as_ptr()) }
            .ok_or_else(|| {
                crate::InstanceError::new(String::from(
                    "VK_OHOS_surface is enabled but vkCreateSurfaceOHOS is unavailable",
                ))
            })?;
    // SAFETY: the loader's entry point has the ABI declared in vulkan_ohos.h.
    let create: CreateSurfaceOhos = unsafe { core::mem::transmute(address) };
    // SAFETY: forwarded caller guarantees and a correctly typed entry point.
    unsafe { create_surface_with(create, instance.handle(), window) }
}

unsafe fn create_surface_with(
    create: CreateSurfaceOhos,
    instance: vk::Instance,
    window: NonNull<c_void>,
) -> Result<vk::SurfaceKHR, crate::InstanceError> {
    let info = SurfaceCreateInfoOhos {
        s_type: SURFACE_CREATE_INFO_OHOS,
        p_next: core::ptr::null(),
        flags: 0,
        window: window.as_ptr(),
    };
    let mut surface = vk::SurfaceKHR::null();
    // SAFETY: info uses the SDK ABI, window belongs to the caller, and surface
    // is a valid output location. No custom allocation callbacks are used.
    let result = unsafe { create(instance, &info, core::ptr::null(), &mut surface) };
    if result != vk::Result::SUCCESS {
        return Err(crate::InstanceError::new(format!(
            "vkCreateSurfaceOHOS failed: {result:?}"
        )));
    }
    if surface == vk::SurfaceKHR::null() {
        return Err(crate::InstanceError::new(String::from(
            "vkCreateSurfaceOHOS returned a null surface",
        )));
    }
    Ok(surface)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use core::mem::{offset_of, size_of};

    unsafe extern "system" fn successful_surface(
        instance: vk::Instance,
        info: *const SurfaceCreateInfoOhos,
        allocator: *const vk::AllocationCallbacks<'static>,
        output: *mut vk::SurfaceKHR,
    ) -> vk::Result {
        let info = unsafe { &*info };
        assert_eq!(instance.as_raw(), 7);
        assert_eq!(info.s_type.as_raw(), 1_000_685_000);
        assert!(info.p_next.is_null());
        assert_eq!(info.flags, 0);
        assert_eq!(info.window as usize, 16);
        assert!(allocator.is_null());
        unsafe { *output = vk::SurfaceKHR::from_raw(42) };
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn failed_surface(
        _: vk::Instance,
        _: *const SurfaceCreateInfoOhos,
        _: *const vk::AllocationCallbacks<'static>,
        _: *mut vk::SurfaceKHR,
    ) -> vk::Result {
        vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR
    }

    unsafe extern "system" fn null_surface(
        _: vk::Instance,
        _: *const SurfaceCreateInfoOhos,
        _: *const vk::AllocationCallbacks<'static>,
        _: *mut vk::SurfaceKHR,
    ) -> vk::Result {
        vk::Result::SUCCESS
    }

    fn window() -> NonNull<c_void> {
        NonNull::new(16usize as *mut c_void).unwrap()
    }

    #[test]
    fn forwards_ohos_window_with_sdk_abi_and_returns_driver_surface() {
        let surface =
            unsafe { create_surface_with(successful_surface, vk::Instance::from_raw(7), window()) }
                .unwrap();
        assert_eq!(surface.as_raw(), 42);
        assert_eq!(SURFACE_EXTENSION_NAME, c"VK_OHOS_surface");
    }

    #[test]
    fn driver_error_and_null_surface_are_recoverable_initialization_failures() {
        assert!(
            unsafe { create_surface_with(failed_surface, vk::Instance::null(), window()) }.is_err()
        );
        assert!(
            unsafe { create_surface_with(null_surface, vk::Instance::null(), window()) }.is_err()
        );
    }

    #[test]
    fn repr_c_matches_the_64_bit_sdk_surface_create_info() {
        if cfg!(target_pointer_width = "64") {
            assert_eq!(size_of::<SurfaceCreateInfoOhos>(), 32);
            assert_eq!(offset_of!(SurfaceCreateInfoOhos, s_type), 0);
            assert_eq!(offset_of!(SurfaceCreateInfoOhos, p_next), 8);
            assert_eq!(offset_of!(SurfaceCreateInfoOhos, flags), 16);
            assert_eq!(offset_of!(SurfaceCreateInfoOhos, window), 24);
        }
    }
}
