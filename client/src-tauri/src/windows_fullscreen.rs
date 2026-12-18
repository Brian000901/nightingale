//! Keep Windows borderless fullscreen geometry and z-order correct.
//!
//! Tao 0.34.6 incorrectly computes a maximized fullscreen window's client
//! area from rcWork. Preserve the full window rectangle in WM_NCCALCSIZE,
//! without changing its maximized state or Explorer's windows.
use std::{cell::RefCell, collections::HashSet, mem::size_of};

use tauri::{PhysicalSize, WebviewWindow};
use windows::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
    Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow},
    UI::{
        Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass},
        WindowsAndMessaging::{
            GWL_EXSTYLE, GWL_STYLE, GetClientRect, GetForegroundWindow, GetWindowLongW,
            GetWindowRect, HWND_NOTOPMOST, HWND_TOPMOST, IsIconic, IsWindowVisible,
            SetWindowPos, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
            WM_NCCALCSIZE, WM_NCDESTROY, WS_EX_TOPMOST, WS_MAXIMIZE, WS_OVERLAPPEDWINDOW,
        },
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

// The callback and ID identify this subclass, independently of Tao/Wry's
// subclasses. Ref data is just a fullscreen boolean, never a heap pointer.
const CLIENT_AREA_SUBCLASS_ID: usize = 0x4e474653;

fn override_client_area(fullscreen: bool, style: u32) -> bool {
    fullscreen && style & WS_MAXIMIZE.0 != 0 && style & WS_OVERLAPPEDWINDOW.0 == 0
}

fn covers_monitor(client: &RECT, monitor: &RECT) -> bool {
    client.right - client.left == monitor.right - monitor.left
        && client.bottom - client.top == monitor.bottom - monitor.top
}

/// Tao 0.34.6's undecorated WM_NCCALCSIZE branch uses rcWork when WS_MAXIMIZE
/// is present, even in fullscreen. Returning zero without changing the
/// proposed rectangle makes the client cover the whole window instead.
/// Do not clear WS_MAXIMIZE: Tao must retain its original window placement.
#[allow(unsafe_code)]
unsafe extern "system" fn fullscreen_client_area(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
    subclass_id: usize,
    fullscreen: usize,
) -> LRESULT {
    // SAFETY: Windows invokes this on the owning window thread. No pointers
    // are dereferenced, and all messages outside this narrow case are passed
    // through the original subclass chain.
    unsafe {
        if message == WM_NCCALCSIZE
            && override_client_area(fullscreen != 0, GetWindowLongW(hwnd, GWL_STYLE) as u32)
        {
            return LRESULT(0);
        }
        if message == WM_NCDESTROY {
            let _ = RemoveWindowSubclass(hwnd, Some(fullscreen_client_area), subclass_id);
        }
        DefSubclassProc(hwnd, message, wparam, lparam)
    }
}

/// Called on the owning UI thread before Tao changes fullscreen state.
/// Updating the reference data disables the override before windowed
/// placement is restored. It remains disabled until the next entry.
#[allow(unsafe_code)]
pub(super) fn set_client_area_override(raw: isize, fullscreen: bool) -> Result<(), String> {
    let hwnd = HWND(raw as _);
    // SAFETY: the handle is from our live WebviewWindow. Subclass identity is
    // stable, reference data is an integer, and WM_NCDESTROY removes it.
    if unsafe {
        SetWindowSubclass(
            hwnd,
            Some(fullscreen_client_area),
            CLIENT_AREA_SUBCLASS_ID,
            fullscreen as usize,
        )
        .as_bool()
    } {
        Ok(())
    } else {
        Err("could not install or update fullscreen client area subclass".into())
    }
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
                let mut client = RECT::default();
                let client_wrong = GetClientRect(hwnd, &mut client).is_ok()
                    && !covers_monitor(&client, &target);
                let outer_wrong = current.left != target.left || current.top != target.top
                    || current.right != target.right || current.bottom != target.bottom;
                if outer_wrong || client_wrong {
                    // Re-enable the subclass on the confirmed UI thread before
                    // forcing a new WM_NCCALCSIZE, even when the outer bounds
                    // already exactly match the monitor.
                    if client_wrong {
                        set_client_area_override(raw, true)?;
                    }
                    tracing::info!(
                        x = current.left, y = current.top,
                        width = current.right - current.left, height = current.bottom - current.top,
                        target_x = target.left, target_y = target.top,
                        target_width = target.right - target.left, target_height = target.bottom - target.top,
                        client_width = client.right - client.left,
                        client_height = client.bottom - client.top,
                        client_wrong,
                        "repairing native fullscreen bounds and client area"
                    );
                    SetWindowPos(
                        hwnd, Some(HWND_TOPMOST), target.left, target.top,
                        target.right - target.left, target.bottom - target.top,
                        SWP_NOACTIVATE | SWP_FRAMECHANGED,
                    ).map_err(|e| e.to_string())?;
                    if !topmost {
                        TEMPORARY_TOPMOST.with(|raised| raised.borrow_mut().insert(raw));
                    }
                    let mut settled = RECT::default();
                    if GetClientRect(hwnd, &mut settled).is_ok() {
                        let actual_width = settled.right - settled.left;
                        let actual_height = settled.bottom - settled.top;
                        if !covers_monitor(&settled, &target) {
                            tracing::warn!(
                                actual_width, actual_height,
                                expected_width = target.right - target.left,
                                expected_height = target.bottom - target.top,
                                "native fullscreen client area still differs from monitor"
                            );
                        }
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

#[cfg(test)]
mod tests {
    use super::{covers_monitor, override_client_area};
    use windows::Win32::Foundation::RECT;

    #[test]
    fn fullscreen_maximized_style_uses_entire_window() {
        // Native styles from the reproducible Windows 11 report.
        assert!(override_client_area(true, 0x15000000));
        assert!(!override_client_area(false, 0x15000000));
        assert!(!override_client_area(true, 0x15cf0000));
        assert!(!override_client_area(false, 0x15cf0000));
        assert!(!override_client_area(true, 0x14000000));
    }

    #[test]
    fn full_outer_bounds_do_not_hide_a_cropped_client() {
        let monitor = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let work_area = RECT { bottom: 1392, ..monitor };
        assert!(!covers_monitor(&work_area, &monitor));
        assert!(covers_monitor(&monitor, &monitor));

        let secondary = RECT { left: -1920, top: 367, right: 0, bottom: 1447 };
        let client = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };
        assert!(covers_monitor(&client, &secondary));
    }
}
