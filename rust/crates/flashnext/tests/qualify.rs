//! The FlashNext real-checkpoint gate's host half: the pinned 6-bit
//! checkpoint's admission, and the pack build's byte parity against the
//! upstream Zig binary's build of the same checkpoint.
//!
//! The full engine qualify (load → generate on the GPU, then the golden
//! replies) needs the model resident — a ≥128 GiB Mac; this host half runs
//! anywhere the checkpoint's disk fits. `FLASHNEXT_MODEL_DIR` names the
//! checkpoint (upstream docs' pinned
//! TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP); without it the test skips.

#![cfg(target_os = "macos")]

use std::process::Command;

fn model_dir() -> Option<std::path::PathBuf> {
    std::env::var("FLASHNEXT_MODEL_DIR").ok().map(std::path::PathBuf::from)
}

fn config_is_real(dir: &std::path::Path) -> bool {
    dir.join("config.json").is_file()
        && dir.join("model.safetensors.index.json").is_file()
}

/// The admission accepts the pinned checkpoint's config, index and shards
/// (upstream load_admission.zig's check, live over the real bytes).
#[test]
fn the_real_checkpoint_passes_admission() {
    let Some(dir) = model_dir() else {
        eprintln!(
            "skipping: set FLASHNEXT_MODEL_DIR to the pinned 6-bit checkpoint (docs/recipes/speed-up-mode.md)"
        );
        return;
    };
    if !config_is_real(&dir) {
        eprintln!("skipping: {} is not a FlashNext checkpoint", dir.display());
        return;
    }
    tensorfold_flashnext::load_admission::check(dir.to_str().unwrap())
        .expect("the pinned checkpoint admits");
}

/// The pack build's byte parity: the port's build over the real shards and
/// the Zig binary's build of the same checkpoint produce the same three
/// packs (upstream's pack.build; the engine's own gate at its load).
#[test]
fn the_pack_build_matches_the_zig_binary() {
    let Some(dir) = model_dir() else {
        eprintln!(
            "skipping: set FLASHNEXT_MODEL_DIR to the pinned 6-bit checkpoint (docs/recipes/speed-up-mode.md)"
        );
        return;
    };
    if !config_is_real(&dir) {
        eprintln!("skipping: {} is not a FlashNext checkpoint", dir.display());
        return;
    }
    let zig_bin = std::path::PathBuf::from(
        "/Volumes/llm/tensorfold/zig-out/native/bin/tensorfold-native",
    );
    if !zig_bin.is_file() {
        eprintln!("skipping: needs the Zig engine (zig build native)");
        return;
    }
    // the build holds every blob resident until its write (upstream
    // pack_io.zig's own shape), so a checkpoint past the machine's RAM
    // cannot build here — the big-Mac gate
    let total: u64 = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum();
    let ram = physical_ram();
    if total > ram / 4 * 3 {
        eprintln!(
            "skipping: the pack build holds {:.1} GiB resident; this machine has {:.1} GiB (the big-Mac gate)",
            total as f64 / (1 << 30) as f64,
            ram as f64 / (1 << 30) as f64
        );
        return;
    }
    let out = std::env::temp_dir().join(format!("flash-parity-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(out.join("rust")).unwrap();
    std::fs::create_dir_all(out.join("zig")).unwrap();

    // the port's build
    let report = tensorfold_flashnext::pack::build(
        &dir,
        &out.join("rust"),
        None,
    )
    .expect("the port's pack build over the real checkpoint");
    assert!(report.decode_tensors > 0, "the walk names the decode tensors");

    // The Zig binary's build: load drives ensurePacks into the model dir's
    // own zig-pack folder before Model::load's resident allocation (which a
    // 16 GiB Mac refuses — the packs still land; the run's exit code is
    // then a load refusal, not a build refusal).
    let zig_cache = dir.join("zig-pack");
    let already = zig_cache.join("pack.safetensors").is_file();
    if !already {
        let output = Command::new(&zig_bin)
            .arg("run")
            .arg(dir.to_str().unwrap())
            .arg("--tokens")
            .arg("1")
            .arg("--max-tokens")
            .arg("1")
            .output()
            .expect("the zig binary runs");
        let built = zig_cache.join("pack.safetensors");
        if !built.is_file() {
            eprintln!(
                "skipping: the zig binary did not build a pack (its stderr: {})",
                String::from_utf8_lossy(&output.stderr).chars().take(400).collect::<String>()
            );
            return;
        }
    }

    // the three packs byte for byte
    for name in ["pack.safetensors", "pack_mlx.safetensors", "pack_mtp_mlx.safetensors"] {
        let a = out.join("rust").join(name);
        let b = zig_cache.join(name);
        assert!(a.is_file(), "the port built {name}");
        assert!(b.is_file(), "the zig build made {name}");
        let ha = sha256(&a);
        let hb = sha256(&b);
        assert_eq!(ha, hb, "{name} diverges from the zig build");
    }
    let _ = std::fs::remove_dir_all(&out);
}

fn physical_ram() -> u64 {
    // Safety: sysctlbyname("hw.memsize").
    unsafe {
        let mut value: u64 = 0;
        let mut size = 8usize;
        let name = b"hw.memsize\0";
        let rc = sysctlbyname(
            name.as_ptr() as *const core::ffi::c_char,
            &mut value as *mut u64 as *mut core::ffi::c_void,
            &mut size,
            core::ptr::null_mut(),
            0,
        );
        if rc == 0 { value } else { 0 }
    }
}

// sysctl's kern.osreturn ABI: the name is a struct (id levels); the
// simple form uses sysctlbyname — declare that instead.
unsafe extern "C" {
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *mut core::ffi::c_void,
        newlen: usize,
    ) -> i32;
}

fn sha256(path: &std::path::Path) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    let file = std::fs::File::open(path).unwrap();
    let mut reader = std::io::BufReader::with_capacity(1 << 20, file);
    std::io::copy(&mut reader, &mut hash).unwrap();
    hash.finalize().into()
}
