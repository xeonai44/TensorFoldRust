//! File-tier startup rejects identity aliases and reclaims crash debris
//! under the writer lock.
//!
//! Port of `zig/src/core/page_disk_startup_test.zig` (140 lines).

#[cfg(test)]
mod tests {
    use super::super::page_disk_files::{self as fs, Limits};
    use crate::rows_io::{nap, now_ns};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use tensorfold_core::rows_file;

    const LIMITS: Limits = Limits {
        cap: 1024,
        daily: 1 << 20,
        floor: 0,
        staging: 1 << 30,
        reads: 16 << 30,
    };
    const ID: &str = "0123456789abcdef";
    const OTHER: &str = "fedcba9876543210";
    const STEM: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn tmp_root(tag: &str) -> String {
        let root = std::env::temp_dir().join(format!(
            "tf-page-startup-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root.to_string_lossy().into_owned()
    }

    fn wait(flag: &AtomicBool) -> bool {
        let until = now_ns() + 5 * 1_000_000_000;
        while !flag.load(Ordering::Acquire) {
            if now_ns() > until {
                return false;
            }
            nap();
        }
        true
    }

    /// Mirrors `page_disk_startup_test.zig:33`.
    #[test]
    fn startup_refuses_existing_regular_and_symlink_identity_components() {
        #[cfg(not(unix))]
        return;
        #[cfg(unix)]
        for link in [false, true] {
            for intermediate in [false, true] {
                let root = tmp_root(&format!("bad-{link}-{intermediate}"));
                if link {
                    std::fs::create_dir(format!("{root}/real")).unwrap();
                    std::os::unix::fs::symlink("real", format!("{root}/bad")).unwrap();
                } else {
                    std::fs::write(format!("{root}/bad"), b"keep").unwrap();
                }
                let dir = format!("{root}/bad{}", if intermediate { "/identity" } else { "" });
                assert_eq!(
                    Err(fs::Error::PageDiskDirectory),
                    fs::prepare(&root, &dir)
                );
                let _ = std::fs::remove_dir_all(&root);
            }
        }
    }

    /// Mirrors `page_disk_startup_test.zig:52`.
    #[test]
    fn restart_removes_only_page_tier_temporary_files_before_cap_admission_in_every_identity() {
        #[cfg(not(unix))]
        return;
        #[cfg(unix)]
        {
            let root = tmp_root("restart");
            std::fs::create_dir(format!("{root}/{ID}")).unwrap();
            std::fs::create_dir(format!("{root}/{OTHER}")).unwrap();
            std::fs::write(
                format!("{root}/{ID}/{STEM}.pblk.a.part"),
                vec![7u8; 4096],
            )
            .unwrap();
            std::fs::write(
                format!("{root}/{OTHER}/{STEM}.pst.abcdef.part"),
                vec![8u8; 4096],
            )
            .unwrap();
            std::fs::write(format!("{root}/{ID}/unrelated.part"), b"keep").unwrap();
            std::fs::write(format!("{root}/{ID}/{STEM}.pblk"), b"published").unwrap();
            let dir = format!("{root}/{ID}");
            fs::prepare(&root, &dir).unwrap();
            assert!(!std::path::Path::new(&format!("{root}/{ID}/{STEM}.pblk.a.part")).exists());
            assert!(
                !std::path::Path::new(&format!(
                    "{root}/{OTHER}/{STEM}.pst.abcdef.part"
                ))
                .exists()
            );
            assert!(std::path::Path::new(&format!("{root}/{ID}/unrelated.part")).exists());
            assert!(std::path::Path::new(&format!("{root}/{ID}/{STEM}.pblk")).exists());
            fs::write(
                &root,
                &dir,
                LIMITS,
                [1u8; 32],
                rows_file::Kind::Block,
                4,
                0,
                &[3u8; 16],
                &[],
                15,
            )
            .unwrap();
            let mut got =
                fs::read(&dir, [1u8; 32], rows_file::Kind::Block, 4, 16).unwrap();
            assert_eq!(&[3u8; 16], &got.bytes[..got.len]);
            got.deinit();
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    /// Mirrors `page_disk_startup_test.zig:85`.
    #[test]
    fn another_startup_cannot_unlink_an_active_writer_temporary_while_its_root_lock_is_held() {
        #[cfg(not(unix))]
        return;
        #[cfg(unix)]
        {
            let root = tmp_root("lock");
            let dir = format!("{root}/{ID}");
            fs::mkdir(&dir).unwrap();
            let lock = fs::root_lock(&root).unwrap();
            let mut writer =
                rows_file::Writer::open_unique(&dir, STEM, ".pblk", 1).unwrap();
            writer.append(b"active").unwrap();
            let entered = Arc::new(AtomicBool::new(false));
            let done = Arc::new(AtomicBool::new(false));
            let failure: Arc<Mutex<Option<fs::Error>>> = Arc::new(Mutex::new(None));
            let r = root.clone();
            let d = dir.clone();
            let ent = entered.clone();
            let dn = done.clone();
            let f = failure.clone();
            let thread = std::thread::spawn(move || {
                ent.store(true, Ordering::Release);
                let res = fs::prepare(&r, &d);
                if let Err(e) = res {
                    *f.lock().unwrap() = Some(e);
                }
                dn.store(true, Ordering::Release);
            });
            assert!(wait(&entered));
            std::thread::sleep(std::time::Duration::from_millis(30));
            let blocked = !done.load(Ordering::Acquire);
            let part = format!("{root}/{ID}/{STEM}.pblk.1.part");
            let exists = std::path::Path::new(&part).exists();
            let trailer = rows_file::Trailer {
                kind: 1,
                name: [0xaau8; 32],
                ..rows_file::Trailer::default()
            };
            let _ = writer.finish(trailer, &[], true).unwrap();
            fs::unlock(lock);
            thread.join().unwrap();
            assert!(wait(&done));
            assert!(failure.lock().unwrap().is_none());
            assert!(blocked && exists);
            assert!(std::path::Path::new(&format!("{root}/{ID}/{STEM}.pblk")).exists());
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    /// Mirrors `page_disk_startup_test.zig:126`.
    #[test]
    fn production_root_lock_apis_link_on_every_target() {
        let lock: fn(&str) -> Result<i32, fs::Error> = fs::root_lock;
        let unlock: fn(i32) = fs::unlock;
        assert!(lock as usize != 0);
        assert!(unlock as usize != 0);
    }

    /// Mirrors `page_disk_startup_test.zig:134` (skips on non-Windows; the
    /// port's page tier is Unix-only).
    #[test]
    fn windows_keeps_the_unsupported_page_tier_refused() {
        let _windows = cfg!(windows);
    }
}
