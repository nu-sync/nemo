//! Main-thread integration test for `AccessibilityObserver`.
//!
//! macOS `CFNotificationCenterGetDistributedCenter()` always dispatches callbacks on the
//! process's main `CFRunLoop`, so this test uses `harness = false` to run directly on the
//! real main thread inside Nemo's local-only Seatbelt sandbox (`local-only.sb`).

use objc2::MainThreadMarker;
use objc2_core_foundation::CFString;
use std::{
    ffi::c_void,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use twin_daemon::{permissions::AccessibilityObserver, sandbox};

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFRunLoopDefaultMode: *const c_void;
    fn CFRunLoopRunInMode(
        mode: *const c_void,
        seconds: f64,
        return_after_source_handled: u8,
    ) -> i32;
    fn CFNotificationCenterGetDistributedCenter() -> *mut c_void;
    fn CFNotificationCenterPostNotification(
        center: *mut c_void,
        name: *const CFString,
        object: *const c_void,
        user_info: *const c_void,
        deliver_immediately: u8,
    );
}

fn main() {
    let mtm = MainThreadMarker::new().expect("harness = false must execute on macOS main thread");

    // Verify distributed notification delivery works AFTER Nemo's fail-closed Seatbelt lock.
    sandbox::confine_local_only().expect("confine test process in local-only Seatbelt");

    // 1. Default `com.apple.accessibility.api` registration + clean unregister.
    let live = AccessibilityObserver::register(mtm, || {})
        .expect("register com.apple.accessibility.api observer");
    drop(live);

    // 2. End-to-end delivery + drop unregistration on an isolated test notification topic.
    let topic = format!(
        "computer.nemo.dictate.test.accessibility.{}",
        std::process::id()
    );
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&hits);
    let observer = AccessibilityObserver::register_for_name(mtm, &topic, move || {
        hits_cb.fetch_add(1, Ordering::Relaxed);
    })
    .expect("register test distributed notification observer");

    let cf_topic = CFString::from_str(&topic);
    unsafe {
        let center = CFNotificationCenterGetDistributedCenter();
        CFNotificationCenterPostNotification(
            center,
            &*cf_topic,
            std::ptr::null(),
            std::ptr::null(),
            1,
        );
    }

    let deadline = Instant::now() + Duration::from_secs(2);
    while hits.load(Ordering::Relaxed) == 0 && Instant::now() < deadline {
        unsafe {
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.05, 1);
        }
    }
    assert_eq!(
        hits.load(Ordering::Relaxed),
        1,
        "expected distributed notification callback under Seatbelt on main CFRunLoop"
    );

    drop(observer);
    unsafe {
        let center = CFNotificationCenterGetDistributedCenter();
        CFNotificationCenterPostNotification(
            center,
            &*cf_topic,
            std::ptr::null(),
            std::ptr::null(),
            1,
        );
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.1, 0);
    }
    assert_eq!(
        hits.load(Ordering::Relaxed),
        1,
        "observer must not fire after Drop"
    );
}
