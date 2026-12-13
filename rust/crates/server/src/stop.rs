//! Graceful stop: SIGINT/SIGTERM or /tmp/arc_stop ($ARC_STOP_FILE) make
//! `requested()` true; callers drain and exit.
//!
//! Port of `zig/src/xpu/stop.zig` (33 lines). The XPU backend has no Rust
//! crate yet; the behaviour is the server's, so ADR-044 folds it here.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

static FLAG: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    FLAG.store(true, Ordering::Release);
}

/// Installs the SIGINT and SIGTERM handlers (once).
///
/// Upstream: `stop.zig:16  pub fn install`.
pub fn install() {
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    // SAFETY: the handler only stores into an atomic, which is
    // async-signal-safe; `signal` just records it for these two signals.
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
}

/// True once a stop was asked for by signal or stop file.
///
/// Upstream: `stop.zig:24  pub fn requested`.
pub fn requested() -> bool {
    if FLAG.load(Ordering::Acquire) {
        return true;
    }
    if stop_file_requested(&stop_file()) {
        FLAG.store(true, Ordering::Release);
        return true;
    }
    false
}

/// The stop file: `$ARC_STOP_FILE`, else `/tmp/arc_stop`.
pub fn stop_file() -> PathBuf {
    std::env::var_os("ARC_STOP_FILE").map_or_else(|| "/tmp/arc_stop".into(), PathBuf::from)
}

/// Whether the stop file exists (upstream's `access(path, 0)`).
fn stop_file_requested(path: &Path) -> bool {
    path.exists()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the stop file's presence (the
    /// signal flag is process-global and not tested).
    #[test]
    fn the_stop_file_asks_for_a_stop() {
        let dir = std::env::temp_dir().join(format!("tensorfold-stop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp dir");
        let path = dir.join("arc_stop");
        let _ = std::fs::remove_file(&path);
        assert!(!stop_file_requested(&path));
        std::fs::write(&path, b"").expect("the stop file");
        assert!(stop_file_requested(&path));
        std::fs::remove_file(&path).expect("the stop file");
        std::fs::remove_dir(&dir).expect("the temp dir");
    }
}
