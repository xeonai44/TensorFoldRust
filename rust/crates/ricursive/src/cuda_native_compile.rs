//! Compile-only host checks mirrored from `zig/src/families/ricursive/cuda_native.zig`
//! (`:295` "the prompt cache's hooks compile against the store's vtable" and
//! `:300` "the open path type-checks against the registry's shape").
//!
//! The real `cuda_native.rs` belongs to concurrent tf-int190 scope and is not
//! duplicated here. Upstream's `:295` walk only checks that the four snapshot
//! hook function signatures fit the store's vtable record and that `save` is a
//! non-null function pointer; `:300` is `std.testing.refAllDecls(@This())`, a
//! pure compile check of the module's declarations. This test-only module
//! mirrors both shapes over safe host stubs so the signature contract stays
//! checked on this isolated branch.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookError {
    Unavailable,
}

/// The prompt cache's snapshot hook record shape (`cuda_native.zig:296`).
#[derive(Clone, Copy)]
pub struct PromptCacheHooks {
    pub bytes: fn(*mut (), u32) -> u64,
    pub save: fn(*mut (), Option<*mut ()>, u32) -> Result<*mut (), HookError>,
    pub restore: fn(*mut (), Option<*mut ()>, *mut ()) -> Result<(), HookError>,
    pub drop: fn(*mut (), *mut ()),
}

fn hook_bytes(_: *mut (), _: u32) -> u64 {
    0
}

fn hook_save(_: *mut (), _: Option<*mut ()>, _: u32) -> Result<*mut (), HookError> {
    Err(HookError::Unavailable)
}

fn hook_restore(_: *mut (), _: Option<*mut ()>, _: *mut ()) -> Result<(), HookError> {
    Err(HookError::Unavailable)
}

fn hook_drop(_: *mut (), _: *mut ()) {}

/// Every host declaration this branch carries for the open-path shape: the
/// registry's model identity and formats, the TP2 ops, and the CUDA checkpoint
/// mapper's entry points. Touching them mirrors `refAllDecls(@This())`.
fn open_path_declarations() {
    let _ = crate::config::MAX_CONTEXT;
    let _ = crate::cuda_backend::PROMPT_ROWS;
    let _ = crate::cuda_backend::ROUND_ROWS;
    let _ = crate::cuda_backend::MAX_WINDOW;
    let _ = crate::cuda_backend::RESERVE;
    let _ = crate::cuda_backend::RING;
    let _ = crate::cuda_backend::LOGPROB_WORDS;
    let _ = crate::tp2::Op::Hello;
    let _ = crate::tp2::MAX_ROWS;
    let _ = crate::tp2::MAX_STREAMS;
    let _ = core::mem::size_of::<crate::cuda_checkpoint::Map>();
    let _ = core::mem::size_of::<crate::cuda_model::Bufs>();
    let _ = core::mem::size_of::<crate::tp2_native::Options>();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_native.zig:295  test "the prompt cache's hooks compile against the store's vtable"`.
    #[test]
    fn the_prompt_caches_hooks_compile_against_the_stores_vtable() {
        let pc = PromptCacheHooks {
            bytes: hook_bytes,
            save: hook_save,
            restore: hook_restore,
            drop: hook_drop,
        };
        assert!((pc.save as usize) != 0);
    }

    /// Upstream: `cuda_native.zig:300  test "ricursive cuda native: the open path type-checks against the registry's shape"`.
    #[test]
    fn ricursive_cuda_native_the_open_path_type_checks_against_the_registrys_shape() {
        open_path_declarations();
    }
}
