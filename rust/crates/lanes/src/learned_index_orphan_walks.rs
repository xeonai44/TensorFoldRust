//! Reopen sweeps only unindexed owned payloads left by old post-tear learning.
//!
//! Mirrors `zig/src/core/learned_index_orphan_test.zig` (98 lines, 1 walk).
//! Test-only: `prompt_imprint`, `learned_dirs` and the learned write path are
//! already ported. Labelled adaptations: a unique temp root replaces `/tmp`
//! with the process id; the index is forged with ordinary file truncation and
//! writes; the port's `prompt_cache_fake::Fake` writes 12 state bytes where
//! upstream's padded `State` writes 16, so the final owned directory-byte sum
//! is 105 instead of 109 (every file's presence and the 60-byte repaired index
//! are unchanged).

use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::learned_dirs;
use crate::learned_disk::Admission;
use crate::prompt_cache::{Rules, Store};
use crate::prompt_cache_fake::Fake;
use crate::prompt_imprint::{Imprint, key_of};

fn disk_free(_: &str) -> Option<u64> {
    Some(1 << 30)
}

fn disk_clock() -> Option<u64> {
    Some(100)
}

fn root(tag: &str) -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "tf-learn-lost-{}-{}-{}",
        std::process::id(),
        tag,
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir.to_string_lossy().into_owned()
}

/// Upstream's `learn` (`learned_index_orphan_test.zig:9`): a fresh store learns
/// one state under the identity's imprint.
fn learn(root: &str, prompt: &[u32]) {
    let mut im = Imprint::open(root, 1, 1 << 20).unwrap();
    im.admission = Admission::with_readers(disk_free, disk_clock);
    im.admission.floor = 0;
    let fake = Fake::default().learned();
    fake.0.borrow_mut().at = 5;
    let mut s = Store::new(
        fake.clone(),
        Rules {
            min_prompt: 0,
            min_gap: 1,
            lookahead: 1,
            ..Rules::default()
        },
        1 << 20,
    )
    .with_imprint(im);
    let _ = s.lookup(prompt, 7, &[5], &[], &[]);
    assert!(s.keep(prompt, 5, std::ptr::null_mut(), &[], &[]));
    assert!(s.imprint().unwrap().has(key_of(&prompt[..6])));
    assert_eq!(fake.0.borrow().writes, 1);
}

/// Mirrors `learned_index_orphan_test.zig:37` test "reopen sweeps only
/// unindexed owned payloads left by old post-tear learning".
#[test]
fn reopen_sweeps_only_unindexed_owned_payloads_left_by_old_post_tear_learning() {
    let first = [1u32, 2, 3, 4, 5, 6, 7, 8];
    for kind in 0..3u32 {
        let root = root(&format!("kind-{kind}"));
        let mut later = [11u32, 12, 13, 14, 15, 16, 17, 18];
        let mut lost = [0u64; 3];
        learn(&root, &first);
        for key in &mut lost {
            learn(&root, &later);
            *key = key_of(&later[..6]);
            later[0] += 10;
        }
        let dir = format!("{root}/0000000000000001");
        let index = Path::new(&dir).join("index");
        let original = std::fs::read(&index).unwrap();
        assert_eq!(original.len(), 240);
        let key = key_of(&[31, 32]);
        let torn = [
            0x494d_5052u32,
            2,
            key as u32,
            (key >> 32) as u32,
            1,
            if kind == 0 { 512 } else { 2 },
            0,
            100,
            0,
        ];
        {
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&index)
                .unwrap();
            f.set_len(60).unwrap();
            f.seek(SeekFrom::Start(60)).unwrap();
            if kind != 1 {
                for w in torn {
                    f.write_all(&w.to_le_bytes()).unwrap();
                }
            }
            f.write_all(b"x").unwrap();
            f.write_all(&original[60..]).unwrap();
        }
        let put = |name: String, bytes: &[u8]| {
            std::fs::write(Path::new(&dir).join(name), bytes).unwrap();
        };
        for &key in &lost {
            put(format!("{key:016x}.r0.bin"), b"lost");
        }
        let kept_key = key_of(&first[..6]);
        put(format!("{kept_key:016x}.r0.bin"), b"kept");
        for name in [
            "foreign.bin".to_string(),
            "00000000000000AF.bin".to_string(),
            "00000000000000af.r2.bin".to_string(),
        ] {
            put(name, b"foreign");
        }
        let im = Imprint::open(&root, 1, 1 << 20).unwrap();
        assert_eq!(im.metas.len(), 1);
        assert_eq!(im.index_scratch_bytes().unwrap(), 60);
        for &key in &lost {
            assert!(
                !Path::new(&dir).join(format!("{key:016x}.bin")).exists(),
                "lost learned payload {key:016x} is swept"
            );
        }
        assert!(
            Path::new(&dir)
                .join(format!("{kept_key:016x}.bin"))
                .exists()
        );
        assert!(
            Path::new(&dir)
                .join(format!("{kept_key:016x}.r0.bin"))
                .exists()
        );
        for &key in &lost {
            assert!(!Path::new(&dir).join(format!("{key:016x}.r0.bin")).exists());
        }
        for name in [
            "foreign.bin",
            "00000000000000AF.bin",
            "00000000000000af.r2.bin",
        ] {
            assert!(Path::new(&dir).join(name).exists(), "{name} stays");
        }
        // 60 index + 8 used + 12 ported fake state + 4 kept.r0.bin + 3 * 7 foreign
        assert_eq!(learned_dirs::bytes(&dir).unwrap(), 105);
        drop(im);
        let _ = std::fs::remove_dir_all(&root);
    }
}
