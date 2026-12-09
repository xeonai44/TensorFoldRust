//! The platform shims' host-independent pieces (upstream `zig/src/platform/`).

pub mod grammar_library {
    //! The optional grammar runtime's source pin and source-build
    //! instruction.
    //!
    //! Port of `zig/src/platform/grammar_library.zig` (3 lines).

    pub const PINNED: &str = "v0.2.8";
    pub const CLONE: &str = concat!(
        "git clone --branch ",
        "v0.2.8",
        " --recurse-submodules https://github.com/mlc-ai/xgrammar"
    );
}

pub mod working_set {
    //! Windows: a released checkpoint step's pages leave the working set;
    //! the standby list keeps them for a refault.
    //!
    //! Port of `zig/src/platform/working_set.zig` (14 lines).

    /// Trim the process's working set once, best effort: Windows has no
    /// per-range advice, so a step's pages go together (upstream
    /// working_set.zig:8 release). Everywhere else it does nothing.
    pub fn release() {
        #[cfg(windows)]
        {
            // both bounds (SIZE_T)-1: the system takes out as many pages as
            // it can, and takes none that are in use
            #[link(name = "kernel32")]
            extern "system" {
                fn GetCurrentProcess() -> *mut core::ffi::c_void;
                fn SetProcessWorkingSetSize(
                    process: *mut core::ffi::c_void,
                    min: usize,
                    max: usize,
                ) -> i32;
            }
            unsafe {
                SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
            }
        }
    }
}

pub mod experimental {
    //! Whole-model release gates remain separate from host compilation and
    //! kernel availability.
    //!
    //! Port of `zig/src/platform/experimental.zig` (10 lines).

    pub const DEEPSEEK_MESSAGE: &str = "DeepSeek-V4.1 CUDA is experimental in 1.1.1 while whole-model gate #827 is pending; set TF_EXPERIMENTAL=deepseek to opt in";

    /// The refusal a gated family's serve carries, or None when it is not
    /// gated or was opted in (upstream experimental.zig:4 refusal).
    pub fn refusal(model_type: &str, value: Option<&str>) -> Option<&'static str> {
        let deepseek = model_type == "deepseek_v4" || model_type == "deepseek_v41";
        if !deepseek {
            return None;
        }
        if value == Some("deepseek") {
            return None;
        }
        Some(DEEPSEEK_MESSAGE)
    }
}

#[cfg(test)]
mod tests {
    use super::experimental;

    #[test]
    fn the_gated_family_refuses_unless_opted_in() {
        // upstream carries no test in the file; the walk pins the gate
        assert_eq!(experimental::refusal("qwen3_5", None), None);
        assert_eq!(experimental::refusal("deepseek_v4", None), Some(experimental::DEEPSEEK_MESSAGE));
        assert_eq!(experimental::refusal("deepseek_v41", Some("other")), Some(experimental::DEEPSEEK_MESSAGE));
        assert_eq!(experimental::refusal("deepseek_v41", Some("deepseek")), None);
    }
}
