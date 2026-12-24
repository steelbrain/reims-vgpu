//! macOS's own Quit, in the app's menu and by Cmd+Q. winit gives it the action that ends the
//! program with no word to the window, so work under way would be undone, and what is filled in
//! lost, with no question. Here it closes the window, which asks first. The Dock's Quit and a
//! logout still end the program, which then finishes or undoes its work (reims_ctl::desktop).

use objc2::runtime::AnyObject;
use objc2::{MainThreadMarker, class, msg_send, sel};

/// Has the menu's Quit close the window, which is open by now.
pub fn closes_the_window() {
    if MainThreadMarker::new().is_none() {
        return;
    }
    let none: *mut AnyObject = std::ptr::null_mut();
    // SAFETY: on the main thread, each message goes to an object of the class that has it, or to
    // nil, which answers nil or 0; the window outlives the menu's use, and AppKit holds a menu
    // item's target weakly.
    unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        let bar: *mut AnyObject = msg_send![app, mainMenu];
        let items: isize = if bar.is_null() {
            0
        } else {
            msg_send![bar, numberOfItems]
        };
        if items == 0 {
            return;
        }
        let first: *mut AnyObject = msg_send![bar, itemAtIndex: 0_isize];
        let menu: *mut AnyObject = msg_send![first, submenu];
        if menu.is_null() {
            return;
        }
        let at: isize = msg_send![menu, indexOfItemWithTarget: none, andAction: sel!(terminate:)];
        let windows: *mut AnyObject = msg_send![app, windows];
        let window: *mut AnyObject = msg_send![windows, firstObject];
        if at < 0 || window.is_null() {
            return;
        }
        let quit: *mut AnyObject = msg_send![menu, itemAtIndex: at];
        let _: () = msg_send![quit, setTarget: window];
        let _: () = msg_send![quit, setAction: sel!(performClose:)];
    }
}
