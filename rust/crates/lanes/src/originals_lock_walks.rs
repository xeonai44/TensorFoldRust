//! One `--slide` teacher a model folder: the hold a second writer and a
//! server are refused while another live process holds it, and which the
//! kernel drops when that process dies.
//!
//! Port of `zig/src/core/originals_lock_test.zig` (63 lines, 1 walk).
//! Test-only and Unix-only like the upstream Windows skip. Labelled
//! adaptation: upstream forks with `std.c.fork` and signals readiness over
//! a pipe; safe Rust re-executes this test binary with `--exact` and a
//! child-only environment, signalling readiness with a ready file and
//! terminating the child with `Child::kill`/`wait` (or letting it exit
//! without releasing its hold). No unsafe fork or raw fd is used.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::originals::{self, Error};

const CHILD_TEST: &str = "originals_lock_walks::holds_writer_child";

fn scratch(tag: &str) -> TempRoot {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "tf-originals-lock-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("the scratch folder");
    TempRoot {
        path: path.to_string_lossy().into_owned(),
    }
}

struct TempRoot {
    path: String,
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// The child test: with the parent's environment it takes the `--slide`
/// writer hold, says so in the ready file, then exits without releasing or
/// waits to be killed. Run normally (no environment) it does nothing.
#[test]
fn holds_writer_child() {
    let Ok(dir) = std::env::var("TF_ORIGINALS_LOCK_DIR") else {
        return;
    };
    let ready = std::env::var("TF_ORIGINALS_LOCK_READY").expect("the ready file path");
    let exit_now = std::env::var("TF_ORIGINALS_LOCK_EXIT").as_deref() == Ok("1");
    let mut why = String::new();
    let held = match originals::serving(&dir, true, &mut why) {
        Ok(Some(h)) => h,
        Ok(None) => std::process::exit(3),
        Err(_) => std::process::exit(2),
    };
    std::fs::write(&ready, b"h").expect("the ready file writes");
    if exit_now {
        std::process::exit(0); // ends without releasing: the kernel drops the lock
    }
    let _keep = held;
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

struct Writer {
    child: Option<Child>,
    ready: PathBuf,
}

impl Writer {
    fn spawn(dir: &str, ready: &Path, exit_now: bool) -> Writer {
        let _ = std::fs::remove_file(ready);
        let exe = std::env::current_exe().expect("the test binary");
        let child = Command::new(exe)
            .arg("--exact")
            .arg(CHILD_TEST)
            .arg("--nocapture")
            .env("TF_ORIGINALS_LOCK_DIR", dir)
            .env("TF_ORIGINALS_LOCK_READY", ready)
            .env("TF_ORIGINALS_LOCK_EXIT", if exit_now { "1" } else { "0" })
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("the writer child starts");
        let mut writer = Writer {
            child: Some(child),
            ready: ready.to_path_buf(),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if writer.ready.exists() {
                return writer;
            }
            if let Some(child) = writer.child.as_mut() {
                if let Some(status) = child.try_wait().expect("the child is checked") {
                    panic!("the writer child exited before holding: {status}");
                }
            }
            if Instant::now() >= deadline {
                panic!("the writer child did not signal ready");
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn terminate(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn wait_exit(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.terminate();
        let _ = std::fs::remove_file(&self.ready);
    }
}

fn has(text: &str, part: &str) -> bool {
    text.contains(part)
}

/// Mirrors `originals_lock_test.zig:37` "a --slide server's folder: a
/// second writer and a server are refused while it lives, and its lock dies
/// with it".
#[test]
fn a_slide_servers_folder_a_second_writer_and_a_server_are_refused_while_it_lives_and_its_lock_dies_with_it()
 {
    let root = scratch("lock");
    let dir = root.path.clone();
    let ready = Path::new(&dir).with_extension("ready");
    let mut why = String::new();
    for exit_now in [false, true] {
        let mut writer = Writer::spawn(&dir, &ready, exit_now);
        if !exit_now {
            // a live writer in another process: a second --slide server and
            // a plain server both refused, naming it
            assert!(matches!(
                originals::serving(&dir, true, &mut why),
                Err(Error::Busy)
            ));
            assert!(has(&why, &dir) && has(&why, "teach a copy"));
            assert!(matches!(
                originals::serving(&dir, false, &mut why),
                Err(Error::Busy)
            ));
            assert!(has(&why, &dir) && has(&why, "--slide server"));
            writer.terminate(); // killed without releasing
        } else {
            writer.wait_exit();
        }
        // its lock is stale and free: the next writer takes it, and holds
        // it against another
        let next = originals::serving(&dir, true, &mut why)
            .expect("the lock is free")
            .expect("the next writer holds");
        assert!(matches!(
            originals::serving(&dir, true, &mut why),
            Err(Error::Busy)
        ));
        next.release();
    }
    let _ = std::fs::remove_file(&ready);
}
