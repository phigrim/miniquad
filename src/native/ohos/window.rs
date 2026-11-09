//! Retained XComponent windows shared by the callback and rendering threads.

use ohos_xcomponent_binding::WindowRaw;
#[cfg(feature = "wgpu")]
use std::sync::Arc;
use std::{ffi::c_void, ptr::NonNull, sync::Mutex};

// NativeObjectReference/Unreference are documented as non-thread-safe. Serialize
// our calls; the destruction callback also waits for the rendering thread before
// allowing XComponent to release its own reference.
static WINDOW_REFERENCES: Mutex<()> = Mutex::new(());

#[derive(Debug)]
pub(crate) struct OhosNativeWindow(NonNull<c_void>);

impl OhosNativeWindow {
    /// Called while XComponent's creation callback still owns the window.
    pub(crate) unsafe fn acquire(window: WindowRaw) -> Result<Self, String> {
        let pointer = NonNull::new(window.0).ok_or("XComponent supplied a null native window")?;
        let _guard = WINDOW_REFERENCES.lock().unwrap();
        let result =
            ohos_native_window_sys::OH_NativeWindow_NativeObjectReference(pointer.as_ptr());
        if result != 0 {
            return Err(format!("failed to retain OHNativeWindow: {result}"));
        }
        Ok(Self(pointer))
    }

    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}

// Only a retained immutable handle is shared. Surface creation/presentation and
// teardown are confined to the renderer; reference-count changes are serialized.
unsafe impl Send for OhosNativeWindow {}
unsafe impl Sync for OhosNativeWindow {}

impl Drop for OhosNativeWindow {
    fn drop(&mut self) {
        let _guard = WINDOW_REFERENCES.lock().unwrap();
        unsafe {
            ohos_native_window_sys::OH_NativeWindow_NativeObjectUnreference(self.as_ptr());
        }
    }
}

impl raw_window_handle::HasDisplayHandle for OhosNativeWindow {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        Ok(raw_window_handle::DisplayHandle::ohos())
    }
}

impl raw_window_handle::HasWindowHandle for OhosNativeWindow {
    fn window_handle(
        &self,
    ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
        let raw = raw_window_handle::OhosNdkWindowHandle::new(self.0).into();
        // SAFETY: the acquired reference remains alive for the entire borrow;
        // wgpu owns an Arc to this wrapper for the lifetime of its Surface.
        Ok(unsafe { raw_window_handle::WindowHandle::borrow_raw(raw) })
    }
}

#[cfg(feature = "wgpu")]
#[derive(Default)]
pub(crate) struct OhosSurfaceSource {
    snapshot: Mutex<crate::native::SurfaceLifecycle<Arc<OhosNativeWindow>>>,
}

#[cfg(feature = "wgpu")]
impl OhosSurfaceSource {
    pub(super) fn created(&self, window: Arc<OhosNativeWindow>) {
        self.snapshot.lock().unwrap().created(window);
    }

    pub(super) fn destroyed(&self) {
        self.snapshot.lock().unwrap().destroyed();
    }

    pub(super) fn resized(&self, width: i32, height: i32) {
        self.snapshot.lock().unwrap().resized(width, height);
    }

    pub(super) fn set_active(&self, active: bool) {
        self.snapshot.lock().unwrap().set_active(active);
    }

    pub(crate) fn snapshot(&self) -> crate::native::SurfaceLifecycle<Arc<OhosNativeWindow>> {
        self.snapshot.lock().unwrap().clone()
    }
}
