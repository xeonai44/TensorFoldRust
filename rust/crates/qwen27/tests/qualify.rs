//! The qwen27 family's qualify gate's host half: the pinned 27B checkpoint
//! and its DFlash2 drafter's admission over the real bytes.
//!
//! The full engine qualify (load → generate → golden vs the Zig binary)
//! runs where the weights fit; this host half runs anywhere the
//! checkpoints' disk fits. `QWEN27_MODEL_DIR` and `QWEN27_DRAFTER_DIR`
//! name them (upstream README's pinned
//! TensorFold/Qwen3.8-27B-MLX-4bit + z-lab/Qwen3.8-27B-DFlash2); without
//! them the tests skip.

#![cfg(target_os = "macos")]

fn model_dir() -> Option<std::path::PathBuf> {
    std::env::var("QWEN27_MODEL_DIR").ok().map(std::path::PathBuf::from)
}

fn drafter_dir() -> Option<std::path::PathBuf> {
    std::env::var("QWEN27_DRAFTER_DIR").ok().map(std::path::PathBuf::from)
}

/// The pinned 27B checkpoint passes the family's admission (upstream
/// model.zig:79  supported, live over the real config).
#[test]
fn the_real_27b_passes_supported() {
    let Some(dir) = model_dir() else {
        eprintln!(
            "skipping: set QWEN27_MODEL_DIR to TensorFold/Qwen3.8-27B-MLX-4bit"
        );
        return;
    };
    let text = std::fs::read(dir.join("config.json"))
        .expect("the pinned checkpoint's config.json");
    let c = tensorfold_qwen27::config::parse(&text, None)
        .expect("the pinned config parses");
    tensorfold_qwen27::model::supported(&c, &text)
        .expect("the pinned checkpoint admits");
}

/// The DFlash2 drafter's config binds this target (upstream
/// dflash/runtime_model.zig:27 load's hidden/vocab/target_layers checks,
/// live over the real drafter's config).
#[test]
fn the_real_drafter_binds_the_target() {
    let Some(dir) = model_dir() else {
        eprintln!("skipping: set QWEN27_MODEL_DIR");
        return;
    };
    let Some(draft) = drafter_dir() else {
        eprintln!(
            "skipping: set QWEN27_DRAFTER_DIR to z-lab/Qwen3.8-27B-DFlash2"
        );
        return;
    };
    let text = std::fs::read(dir.join("config.json")).unwrap();
    let target = tensorfold_qwen27::config::parse(&text, None).unwrap();
    let draft_text = std::fs::read(draft.join("config.json"))
        .expect("the drafter's config.json");
    let c = tensorfold_qwen27::dflash::config::parse(&draft_text)
        .expect("the drafter's config parses");
    if target.hidden != c.hidden as usize
        || target.vocab != c.vocab as usize
        || target.layers as u32 != c.target_layers
    {
        panic!("the drafter does not bind the pinned target");
    }
}
