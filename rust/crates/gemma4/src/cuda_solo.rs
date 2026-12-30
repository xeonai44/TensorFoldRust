//! `TF_GEMMA4_CHUNK_SOLO`: whole grid chunks a solo prompt pass takes, on
//! `lanes.solo_chunk`'s rule.
//!
//! Port of `zig/src/families/gemma4/cuda_solo.zig` (45 lines), all three
//! inline walks (`:18`, `:26`, `:34`) mirrored. The grid is the forward's
//! prompt chunk (`cuda_forward.zig:16  prompt_rows` = 512).

use tensorfold_lanes::solo_chunk::{self, Limits};

/// Rows a prompt chunk takes (`cuda_forward.zig:16  prompt_rows`).
pub const PROMPT_ROWS: usize = 512;

/// The grid chunk (a pass beside a decode), and the widest solo pass: the
/// rings and the prompt scratch grow with it.
///
/// Upstream: `cuda_solo.zig:6  pub const limits`.
pub const LIMITS: Limits = Limits {
    busy: PROMPT_ROWS,
    most: 4096,
    grid: PROMPT_ROWS,
};

/// The environment row's name (`cuda_solo.zig:8`).
pub const NAME: &str = "TF_GEMMA4_CHUNK_SOLO";

/// `TF_GEMMA4_CHUNK_SOLO` read through `lanes.solo_chunk`.
///
/// Upstream: `cuda_solo.zig:11  pub fn rows`.
///
/// # Errors
/// [`solo_chunk::BadChunkSolo`] for a refused value.
pub fn rows() -> Result<usize, solo_chunk::BadChunkSolo> {
    solo_chunk::rows(NAME, LIMITS)
}

/// The refusal's wording (`cuda_native.zig:288  error.BadChunkSolo`).
pub const WHY: &str = "TF_GEMMA4_CHUNK_SOLO: a solo prompt pass's rows, a multiple of 512 up to 4096";

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_solo.zig:18  test "TF_GEMMA4_CHUNK_SOLO takes whole
    /// grid chunks up to 4096"`.
    #[test]
    fn tf_gemma4_chunk_solo_takes_whole_grid_chunks_up_to_4096() {
        assert_eq!(Ok(512), solo_chunk::parse(None, LIMITS));
        assert_eq!(Ok(2048), solo_chunk::parse(Some("2048"), LIMITS));
        assert_eq!(
            Err(solo_chunk::BadChunkSolo),
            solo_chunk::parse(Some("1000"), LIMITS)
        );
        assert_eq!(
            Err(solo_chunk::BadChunkSolo),
            solo_chunk::parse(Some("8192"), LIMITS)
        );
    }

    /// Mirrors `cuda_solo.zig:26  test "TF_GEMMA4_CHUNK_SOLO reads through
    /// environment.zig: unset and empty off, a grid value kept, the rest
    /// refused"`. Labelled adaptation: the environment is mutated through
    /// `std::env` inside a test-only `unsafe` block under a mutex (Rust 2024
    /// marks process environment mutation unsafe), restoring the prior value.
    #[test]
    fn tf_gemma4_chunk_solo_reads_through_environment() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prior = std::env::var_os(NAME);
        // SAFETY: the test serializes process-environment mutation with
        // ENV_LOCK and restores the exact prior value before returning.
        unsafe { std::env::remove_var(NAME) };
        struct Restore(Option<std::ffi::OsString>);
        impl Drop for Restore {
            fn drop(&mut self) {
                // SAFETY: the guard is still held during drop (declared after
                // `_guard`), and the exact pre-test value is restored.
                match &self.0 {
                    Some(v) => unsafe { std::env::set_var(NAME, v) },
                    None => unsafe { std::env::remove_var(NAME) },
                }
            }
        }
        let _restore = Restore(prior);
        assert_eq!(Ok(512), rows());
        for (raw, want) in [
            ("", Some(512)),
            (" \t", Some(512)),
            ("2048", Some(2048)),
            ("1000", None),
            ("8192", None),
            ("2k", None),
        ] {
            // SAFETY: as above.
            unsafe { std::env::set_var(NAME, raw) };
            match want {
                Some(n) => assert_eq!(Ok(n), rows(), "{raw:?}"),
                None => assert_eq!(Err(solo_chunk::BadChunkSolo), rows(), "{raw:?}"),
            }
        }
        assert_eq!(
            Some(WHY),
            crate::cuda_native::explain("BadChunkSolo"),
            "the wording is cuda_native.zig:288's"
        );
    }

    /// Mirrors `cuda_solo.zig:34  test "TF_GEMMA4_CHUNK_SOLO keeps the old
    /// reader's verdict on every nonblank text; blank text is unset"`.
    #[test]
    fn tf_gemma4_chunk_solo_keeps_the_old_readers_verdict_on_every_nonblank_text() {
        for v in [
            "512",
            "1024",
            "2048",
            "4096",
            "+2048",
            "002048",
            "2_048",
            "1000",
            "256",
            "0",
            "4608",
            "8192",
            "-1",
            "-0",
            "2k",
            " 2048",
            "2048 ",
            "0x800",
            "+",
            "18446744073709551616",
            "1\nwrong",
        ] {
            if let Ok(n) = solo_chunk::parse(Some(v), LIMITS) {
                assert_eq!(Ok(n), solo_chunk::read(NAME, Some(v), LIMITS), "{v:?}");
            } else {
                assert_eq!(
                    Err(solo_chunk::BadChunkSolo),
                    solo_chunk::read(NAME, Some(v), LIMITS),
                    "{v:?}"
                );
            }
        }
        for v in ["", " ", "\t \n"] {
            assert_eq!(
                Err(solo_chunk::BadChunkSolo),
                solo_chunk::parse(Some(v), LIMITS),
                "{v:?}"
            );
            assert_eq!(Ok(512), solo_chunk::read(NAME, Some(v), LIMITS), "{v:?}");
        }
        assert_eq!(Ok(512), solo_chunk::read(NAME, None, LIMITS));
    }
}
