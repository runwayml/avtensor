//! CUDA driver plumbing for `device` decodes: sharing torch's primary
//! context and restoring the caller's context afterwards. The driver is
//! loaded at decode time with `dlopen`, so the crate carries no CUDA
//! link-time dependency and CPU-only deployments are unaffected.

use anyhow::{anyhow, ensure};
use libloading::os::unix::{Library, RTLD_LAZY, RTLD_LOCAL};

/// Opens the first loadable name of a versioned shared library.
fn open_library(names: &[&str]) -> Result<Library, anyhow::Error> {
    for name in names {
        if let Ok(lib) = unsafe { Library::open(Some(name), RTLD_LAZY | RTLD_LOCAL) } {
            return Ok(lib);
        }
    }
    Err(anyhow!(
        "none of {names:?} could be loaded; `device` decoding requires the \
         CUDA driver at run time"
    ))
}

type CuInit = unsafe extern "C" fn(flags: u32) -> i32;
type CuDeviceGet = unsafe extern "C" fn(device: *mut i32, ordinal: i32) -> i32;
type CuDevicePrimaryCtxRetain =
    unsafe extern "C" fn(ctx: *mut *mut std::ffi::c_void, device: i32) -> i32;
type CuCtxSetCurrent = unsafe extern "C" fn(ctx: *mut std::ffi::c_void) -> i32;
type CuCtxGetCurrent = unsafe extern "C" fn(ctx: *mut *mut std::ffi::c_void) -> i32;

type CuMemcpy2DAsync = unsafe extern "C" fn(*const Memcpy2D, *mut std::ffi::c_void) -> i32;

// CUDA_MEMCPY2D_v2 from cuda.h. Source and destination have the same layout.
#[repr(C)]
#[derive(Default)]
struct CopyEndpoint {
    x_in_bytes: usize,
    y: usize,
    memory_type: u32,
    host: *mut std::ffi::c_void,
    device: u64,
    array: *mut std::ffi::c_void,
    pitch: usize,
}

#[repr(C)]
struct Memcpy2D {
    src: CopyEndpoint,
    dst: CopyEndpoint,
    width_in_bytes: usize,
    height: usize,
}

/// The CUDA driver entry points the decoder needs to share torch's context.
struct Driver {
    _lib: Library,
    device_get: CuDeviceGet,
    retain: CuDevicePrimaryCtxRetain,
    set_current: CuCtxSetCurrent,
    get_current: CuCtxGetCurrent,
    copy_2d: CuMemcpy2DAsync,
    /// Primary context per ordinal, retained once for the process.
    primary: std::sync::Mutex<std::collections::HashMap<i32, usize>>,
}

fn driver() -> Result<&'static Driver, anyhow::Error> {
    static DRIVER: std::sync::OnceLock<Result<Driver, String>> = std::sync::OnceLock::new();
    DRIVER
        .get_or_init(|| {
            let load = || -> Result<Driver, anyhow::Error> {
                let lib = open_library(&["libcuda.so.1", "libcuda.so"])?;
                unsafe {
                    let init = *lib.get::<CuInit>(b"cuInit\0")?;
                    let device_get = *lib.get::<CuDeviceGet>(b"cuDeviceGet\0")?;
                    let retain =
                        *lib.get::<CuDevicePrimaryCtxRetain>(b"cuDevicePrimaryCtxRetain\0")?;
                    let set_current = *lib.get::<CuCtxSetCurrent>(b"cuCtxSetCurrent\0")?;
                    let get_current = *lib.get::<CuCtxGetCurrent>(b"cuCtxGetCurrent\0")?;
                    let copy_2d = *lib.get::<CuMemcpy2DAsync>(b"cuMemcpy2DAsync_v2\0")?;
                    let rc = init(0);
                    if rc != 0 {
                        return Err(anyhow!("cuInit failed: CUresult {rc}"));
                    }
                    Ok(Driver {
                        _lib: lib,
                        device_get,
                        retain,
                        set_current,
                        get_current,
                        copy_2d,
                        primary: Default::default(),
                    })
                }
            };
            load().map_err(|e| format!("{e:#}"))
        })
        .as_ref()
        .map_err(|e| anyhow!("loading the CUDA driver: {e}"))
}

/// Packs pitched device rows into a contiguous device allocation.
///
/// # Safety
/// The caller must keep the source and destination valid for the indicated
/// extents on the current device until the copy on `stream` completes.
pub(super) unsafe fn pack_rows(
    src: u64,
    pitch: usize,
    dst: *mut std::ffi::c_void,
    width: usize,
    rows: usize,
    stream: *mut std::ffi::c_void,
) -> Result<(), anyhow::Error> {
    ensure!(
        src != 0 && rows > 0 && width > 0 && width <= pitch,
        "cuvidMapVideoFrame returned an unusable surface (pitch {pitch} for {width}-byte rows)"
    );
    ensure!(
        pitch
            .checked_mul(rows)
            .and_then(|n| src.checked_add(n as u64))
            .is_some(),
        "NVDEC surface offset overflows"
    );
    let endpoint = |device, pitch| CopyEndpoint {
        memory_type: 2, // CU_MEMORYTYPE_DEVICE
        device,
        pitch,
        ..Default::default()
    };
    let copy = Memcpy2D {
        src: endpoint(src, pitch),
        dst: endpoint(dst as u64, width),
        width_in_bytes: width,
        height: rows,
    };
    // SAFETY: the driver consumes the descriptor during this call. The
    // device allocations outlive the queued copy per the caller's contract.
    let rc = unsafe { (driver()?.copy_2d)(&copy, stream) };
    ensure!(rc == 0, "cuMemcpy2DAsync failed: CUresult {rc}");
    Ok(())
}

/// Makes `device`'s primary context (the one torch and the CUDA runtime use)
/// current on this thread, whatever flags it was created with. The decoder's
/// FFmpeg device context then adopts it (`current_ctx`), instead of asking
/// for the primary context with FFmpeg's own flags, which fails once torch
/// has activated it.
pub fn make_primary_context_current(device: i32) -> Result<(), anyhow::Error> {
    let d = driver()?;
    let ctx = {
        let mut map = d.primary.lock().unwrap_or_else(|e| e.into_inner());
        match map.get(&device) {
            Some(ctx) => *ctx,
            None => {
                let mut dev = 0;
                let mut ctx: *mut std::ffi::c_void = std::ptr::null_mut();
                unsafe {
                    let rc = (d.device_get)(&mut dev, device);
                    if rc != 0 {
                        return Err(anyhow!("cuDeviceGet({device}) failed: CUresult {rc}"));
                    }
                    let rc = (d.retain)(&mut ctx, dev);
                    if rc != 0 {
                        return Err(anyhow!(
                            "cuDevicePrimaryCtxRetain({device}) failed: CUresult {rc}"
                        ));
                    }
                }
                map.insert(device, ctx as usize);
                ctx as usize
            }
        }
    };
    SAVED.with(|saved| {
        if let Some(None) = saved.get() {
            let mut prev: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: cuCtxGetCurrent writes one context handle (or null).
            let rc = unsafe { (d.get_current)(&mut prev) };
            if rc != 0 {
                // Without the caller's context the scope couldn't restore
                // it: don't switch.
                return Err(anyhow!("cuCtxGetCurrent failed: CUresult {rc}"));
            }
            saved.set(Some(Some(prev as usize)));
        }
        Ok(())
    })?;
    let rc = unsafe { (d.set_current)(ctx as *mut std::ffi::c_void) };
    if rc != 0 {
        return Err(anyhow!("cuCtxSetCurrent failed: CUresult {rc}"));
    }
    Ok(())
}

thread_local! {
    /// Inside a [`ContextScope`]: `Some(None)` until the first switch, then
    /// `Some(Some(ctx))` with the context the thread had before it. Outside
    /// a scope: `None`.
    static SAVED: std::cell::Cell<Option<Option<usize>>> = const { std::cell::Cell::new(None) };
}

/// Restores the calling thread's CUDA context when dropped, if a decode
/// switched it (`make_primary_context_current`), so a caller's
/// `torch.cuda.set_device` survives decoding on another GPU. Costs nothing,
/// and never loads the driver, when nothing switches. Scopes don't nest; an
/// inner scope is a no-op.
pub struct ContextScope {
    outer: bool,
}

impl ContextScope {
    pub fn enter() -> Self {
        let outer = SAVED.with(|saved| {
            if saved.get().is_some() {
                return false;
            }
            saved.set(Some(None));
            true
        });
        Self { outer }
    }
}

impl Drop for ContextScope {
    fn drop(&mut self) {
        if !self.outer {
            return;
        }
        if let Some(Some(prev)) = SAVED.with(|saved| saved.replace(None)) {
            if let Ok(d) = driver() {
                // SAFETY: `prev` was current on this thread when the scope
                // switched away from it (or null, which unbinds).
                let rc = unsafe { (d.set_current)(prev as *mut std::ffi::c_void) };
                if rc != 0 {
                    log::warn!("restoring the caller's CUDA context failed: CUresult {rc}");
                }
            }
        }
    }
}
