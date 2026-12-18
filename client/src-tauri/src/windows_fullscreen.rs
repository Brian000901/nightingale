//! Keep the active borderless fullscreen window above Windows' taskbar.
//!
//! Tao marks the window fullscreen for the Shell, but a taskbar customization
//! tool can leave the taskbar's surface in front of the window after the
//! asynchronous resize. Fix only our own HWND, never Explorer's windows.
use std::{cell::RefCell, collections::HashSet, mem::size_of};

use tauri::{PhysicalSize, WebviewWindow};
use windows::Win32::{
    Foundation::{HWND, RECT},
    Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow},
    UI::WindowsAndMessaging::{
        GWL_EXSTYLE, GetClientRect, GetForegroundWindow, GetWindowLongW, GetWindowRect,
        HWND_NOTOPMOST, HWND_TOPMOST, IsIconic, IsWindowVisible, SetWindowPos, SWP_NOACTIVATE,
        SWP_NOMOVE, SWP_NOSIZE, WS_EX_TOPMOST,
    },
};

thread_local! {
    // Remember only the pin applied by this workaround. A window that was
    // already topmost for another reason keeps that original setting.
    static TEMPORARY_TOPMOST: RefCell<HashSet<isize>> = RefCell::new(HashSet::new());
}

pub(super) fn forget(raw: isize) {
    TEMPORARY_TOPMOST.with(|raised| raised.borrow_mut().remove(&raw));
}

/// Pass an integer handle across the main-thread callback, not an HWND pointer.
pub(super) fn handle(window: &WebviewWindow) -> Result<isize, String> {
    window.hwnd().map(|hwnd| hwnd.0 as isize).map_err(|e| e.to_string())
}

/// Run on the window's UI thread. Raise only a visible, foreground fullscreen
/// window, and demote it on blur/exit. Never activate a window or modify the
/// taskbar itself. Use Win32 instead of Tao's set_always_on_top: the latter
/// also refreshes the fullscreen frame and can activate it during Alt+Tab.
#[allow(unsafe_code)]
pub(super) fn reconcile(raw: isize, fullscreen: bool, repair_bounds: bool) -> Result<(), String> {
    let hwnd = HWND(raw as _);
    // SAFETY: raw comes from the live Tauri window. All pointers refer to
    // initialized local structs; no HWND owned by another app is modified.
    unsafe {
        let foreground = GetForegroundWindow() == hwnd;
        let visible = IsWindowVisible(hwnd).as_bool();
        let minimized = IsIconic(hwnd).as_bool();
        let topmost = (GetWindowLongW(hwnd, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0) != 0;
        let temporary = TEMPORARY_TOPMOST.with(|raised| raised.borrow().contains(&raw));
        if !fullscreen || !foreground || !visible || minimized {
            if temporary && topmost {
                SetWindowPos(
                    hwnd, Some(HWND_NOTOPMOST), 0, 0, 0, 0,
                    SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE,
                ).map_err(|e| e.to_string())?;
                tracing::info!("released fullscreen topmost layer");
            }
            forget(raw);
            return Ok(());
        }

        // The full monitor rectangle includes the taskbar and can start at
        // negative coordinates on a second display. Never use rcWork.
        // Focus events may run in the middle of Tao saving window placement.
        // Only the delayed viewport sync is allowed to correct geometry.
        if repair_bounds {
            let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            let mut info = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            let mut current = RECT::default();
            if GetMonitorInfoW(monitor, &mut info).as_bool()
                && GetWindowRect(hwnd, &mut current).is_ok()
            {
                let target = info.rcMonitor;
                if current.left != target.left || current.top != target.top
                    || current.right != target.right || current.bottom != target.bottom
                {
                    tracing::info!(
                        x = current.left, y = current.top,
                        width = current.right - current.left, height = current.bottom - current.top,
                        target_x = target.left, target_y = target.top,
                        target_width = target.right - target.left, target_height = target.bottom - target.top,
                        "repairing native fullscreen bounds and taskbar layer"
                    );
                    SetWindowPos(
                        hwnd, Some(HWND_TOPMOST), target.left, target.top,
                        target.right - target.left, target.bottom - target.top, SWP_NOACTIVATE,
                    ).map_err(|e| e.to_string())?;
                    if !topmost {
                        TEMPORARY_TOPMOST.with(|raised| raised.borrow_mut().insert(raw));
                    }
                    return Ok(());
                }
            }
        }

        // Reassert the z-order after Tao's resize, even if the window already
        // has WS_EX_TOPMOST, since another topmost surface may have appeared.
        SetWindowPos(
            hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0,
            SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE,
        ).map_err(|e| e.to_string())?;
        if !topmost {
            TEMPORARY_TOPMOST.with(|raised| raised.borrow_mut().insert(raw));
            tracing::info!("raised foreground fullscreen above taskbar");
        }
    }
    Ok(())
}

/// Obtain the client area *after* correcting the native monitor bounds, on
/// the same UI thread as WebView2, rather than reusing a stale pre-resize size.
#[allow(unsafe_code)]
pub(super) fn client_size(raw: isize) -> Option<PhysicalSize<u32>> {
    let mut rect = RECT::default();
    let hwnd = HWND(raw as _);
    // SAFETY: this handle belongs to the live window. Skip minimized surfaces.
    unsafe {
        if IsIconic(hwnd).as_bool() {
            return None;
        }
        GetClientRect(hwnd, &mut rect)
    }.ok()?;
    let width = u32::try_from(rect.right - rect.left).ok()?;
    let height = u32::try_from(rect.bottom - rect.top).ok()?;
    (width > 0 && height > 0).then(|| PhysicalSize::new(width, height))
}
