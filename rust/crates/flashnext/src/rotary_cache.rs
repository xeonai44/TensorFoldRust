//! A bounded GPU-produced position cache behind the existing rotary
//! constant-buffer argument.
//!
//! Port of the host half of `zig/src/families/flashnext/rotary_cache.zig`
//! (94 lines): the table geometry, fit arithmetic, shader-text patching,
//! producer text and the `prepare`/`append` command sequence over an encoder
//! seam. Metal library compilation, buffer reservation and pipeline creation
//! stay device-bound gaps.

use std::borrow::Cow;

use crate::rotary_config;

/// The upstream source file text (`@embedFile("rotary_cache.zig")`).
///
/// Upstream: `rotary_cache.zig:4  pub const host_source`.
pub const HOST_SOURCE: &str = include_str!("rotary_cache.rs");

/// The rotary table's stored words (`rotary_config.words`).
///
/// Upstream: `rotary_cache.zig:5  pub const prefix`.
pub const PREFIX: usize = rotary_config::WORDS;
/// Upstream: `rotary_cache.zig:6  pub const slots`.
pub const SLOTS: usize = 64;
/// Upstream: `rotary_cache.zig:7  pub const max_positions`.
pub const MAX_POSITIONS: usize = 32;
/// Upstream: `rotary_cache.zig:8  pub const keys`.
pub const KEYS: usize = PREFIX + 1;
/// Upstream: `rotary_cache.zig:9  pub const data` — 4-word aligned so float4
/// slots stay aligned.
pub const DATA: usize = (KEYS + SLOTS).div_ceil(4) * 4;
/// Upstream: `rotary_cache.zig:10  pub const words`.
pub const WORDS: usize = DATA + SLOTS * 32 * 4;
/// Upstream: `rotary_cache.zig:11  pub const bytes`.
pub const BYTES: usize = WORDS * 4;
/// Upstream: `rotary_cache.zig:12  pub const growth`.
pub const GROWTH: usize = BYTES - PREFIX * 4;

/// Whether a concurrent steady table and this cache's growth fit under the cap.
///
/// Upstream: `rotary_cache.zig:13  pub fn fits`.
#[must_use]
pub fn fits(enabled: bool, steady: u64, cap: u64) -> bool {
    let growth = GROWTH as u64;
    enabled && steady <= cap && growth <= cap - steady
}

/// The shader prelude's `#define` lines.
///
/// Upstream: `rotary_cache.zig:16  pub const header`.
#[must_use]
pub fn header() -> String {
    format!(
        "#define TF_ROPE_ENABLE {PREFIX}\n#define TF_ROPE_KEYS {KEYS}\n#define TF_ROPE_DATA {DATA}\n#define TF_ROPE_SLOTS {SLOTS}\n"
    )
}

/// The embedded scalar kernel (upstream `ks.flashnext_rotary_scalar`).
///
/// Upstream: `kernels/metal/sources.zig:144  pub const flashnext_rotary_scalar`.
pub const ROTARY_SCALAR: &str =
    include_str!("../../../kernels/metal/prefill/fn_rotary_scalar.metal");
/// Upstream: `kernels/metal/sources.zig:156  pub const flashnext_rotary_lookup`.
pub const ROTARY_LOOKUP: &str =
    include_str!("../../../kernels/metal/prefill/fn_rotary_lookup.metal");
/// Upstream: `kernels/metal/sources.zig:157  pub const flashnext_rotary_prepare`.
pub const ROTARY_PREPARE: &str =
    include_str!("../../../kernels/metal/prefill/fn_rotary_prepare.metal");

/// Why the rotary source patch refused (`error.RotarySourceMismatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotarySourceError {
    /// Upstream: `error.RotarySourceMismatch`.
    RotarySourceMismatch,
}

impl std::fmt::Display for RotarySourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RotarySourceMismatch")
    }
}

impl std::error::Error for RotarySourceError {}

/// Patches the rotary scalar lookup into `text` when enabled; disabled or
/// scalar-free text borrows `text` unchanged (no allocation).
///
/// Upstream: `rotary_cache.zig:24  pub fn source`.
///
/// # Errors
/// [`RotarySourceError::RotarySourceMismatch`] when enabled text does not
/// carry the scalar kernel exactly once or the scalar has no body opener.
pub fn source<'a>(
    text: &'a str,
    enabled: bool,
) -> Result<Cow<'a, str>, RotarySourceError> {
    if !enabled || !text.contains("tf_rotary_scalar") {
        return Ok(Cow::Borrowed(text));
    }
    if text.matches(ROTARY_SCALAR).count() != 1 {
        return Err(RotarySourceError::RotarySourceMismatch);
    }
    let body = ROTARY_SCALAR
        .find(") {")
        .ok_or(RotarySourceError::RotarySourceMismatch)?
        + 3;
    let mut patched = String::with_capacity(ROTARY_SCALAR.len() + ROTARY_LOOKUP.len());
    patched.push_str(&ROTARY_SCALAR[..body]);
    patched.push_str(ROTARY_LOOKUP);
    patched.push_str(&ROTARY_SCALAR[body..]);
    let changed = text.replacen(ROTARY_SCALAR, &patched, 1);
    let mut out = header();
    out.push_str(&changed);
    Ok(Cow::Owned(out))
}

/// The standalone producer source for `tf_rotary_prepare`.
///
/// Upstream: `rotary_cache.zig:36  pub fn producer`.
#[must_use]
pub fn producer() -> String {
    let mut out = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    out.push_str(&header());
    out.push_str(ROTARY_SCALAR);
    out.push_str(ROTARY_PREPARE);
    out
}

/// The refusals of `prepare`/`append` (`error.WindowOutOfStep`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotaryCacheError {
    /// Upstream: `error.WindowOutOfStep`.
    WindowOutOfStep,
    /// Upstream: `error.OutOfMemory`.
    OutOfMemory,
}

impl std::fmt::Display for RotaryCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RotaryCacheError::WindowOutOfStep => "WindowOutOfStep",
            RotaryCacheError::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for RotaryCacheError {}

/// The resident cache table's owner seam (`r.rotary_enabled`, `r.rotary_buffer`,
/// `r.buffer(bytes)`).
///
/// Upstream: `rotary_cache.zig:52  pub fn reserve`.
pub trait ReserveOwner {
    fn rotary_enabled(&self) -> bool;
    fn allocate(&mut self, bytes: usize) -> Result<usize, RotaryCacheError>;
    fn set_enabled(&mut self, enabled: bool);
    fn set_buffer(&mut self, buffer: Option<usize>);
}

/// Reserves the cache table, or disables the cache on allocation failure.
///
/// Upstream: `rotary_cache.zig:52  pub fn reserve`.
pub fn reserve<O: ReserveOwner>(r: &mut O) {
    if !r.rotary_enabled() {
        return;
    }
    match r.allocate(BYTES) {
        Ok(buffer) => r.set_buffer(Some(buffer)),
        Err(_) => {
            r.set_enabled(false);
            r.set_buffer(None);
        }
    }
}

/// The encoder calls `encode` issues (`enc.barrier`, `setPipeline`,
/// `setBuffer`, `setBytes`, `dispatchGroups`).
///
/// Upstream: `rotary_cache.zig:68  pub fn encode`.
pub trait Encoder {
    fn barrier(&mut self);
    fn set_pipeline(&mut self, pipe: u8);
    fn set_buffer(&mut self, buffer: usize, offset: usize, at: usize);
    fn set_bytes(&mut self, data: &[u8], at: usize);
    fn dispatch_groups(&mut self, grid: [usize; 3], threads: [usize; 3]);
}

/// One cache command: barriers around the pipeline's buffer binding, the
/// count/reset range at buffer 3 and 128 threads.
///
/// Upstream: `rotary_cache.zig:68  pub fn encode`.
pub fn encode<E: Encoder>(
    enc: &mut E,
    pipe: u8,
    table: (usize, usize),
    positions: (usize, usize),
    count: usize,
    reset: bool,
) {
    debug_assert!(count > 0 && count <= MAX_POSITIONS);
    enc.barrier();
    enc.set_pipeline(pipe);
    enc.set_buffer(table.0, table.1, 0);
    enc.set_buffer(table.0, table.1, 1);
    enc.set_buffer(positions.0, positions.1, 2);
    let mut range = [0u8; 8];
    range[..4].copy_from_slice(&(count as u32).to_le_bytes());
    range[4..].copy_from_slice(&u32::from(reset).to_le_bytes());
    enc.set_bytes(&range, 3);
    enc.dispatch_groups([1, 1, 1], [128, 1, 1]);
    enc.barrier();
}

/// Prepares `count` positions (resetting the table) when the cache is active.
///
/// Upstream: `rotary_cache.zig:82  pub fn prepare`.
///
/// # Errors
/// [`RotaryCacheError::WindowOutOfStep`] for a zero or over-16 row window.
pub fn prepare<E: Encoder>(
    pipe: Option<u8>,
    enc: &mut E,
    table: (usize, usize),
    positions: (usize, usize),
    count: usize,
) -> Result<(), RotaryCacheError> {
    let Some(pipe) = pipe else {
        return Ok(());
    };
    if count == 0 || count > 16 {
        return Err(RotaryCacheError::WindowOutOfStep);
    }
    encode(enc, pipe, table, positions, count, true);
    Ok(())
}

/// Appends `count` positions (reusing the target table) when the cache is active.
///
/// Upstream: `rotary_cache.zig:89  pub fn append`.
///
/// # Errors
/// [`RotaryCacheError::WindowOutOfStep`] for a zero or over-16 row window.
pub fn append<E: Encoder>(
    pipe: Option<u8>,
    enc: &mut E,
    table: (usize, usize),
    positions: (usize, usize),
    count: usize,
) -> Result<(), RotaryCacheError> {
    let Some(pipe) = pipe else {
        return Ok(());
    };
    if count == 0 || count > 16 {
        return Err(RotaryCacheError::WindowOutOfStep);
    }
    encode(enc, pipe, table, positions, count, false);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_sources;
    use crate::sources;

    /// Replaces the scalar `#include` line with the scalar kernel text
    /// (upstream `withRotaryScalar`).
    fn inline_scalar(text: &str) -> String {
        let include = "#include \"fn_rotary_scalar.metal\"\n";
        let at = text.find(include).expect("the include line");
        format!("{}{}{}", &text[..at], ROTARY_SCALAR, &text[at + include.len()..])
    }

    /// Upstream: `rotary_cache_test.zig:8  test "rotary cache: all six consumers retain the precise fallback and constant address space"`.
    #[test]
    fn all_six_consumers_retain_the_precise_fallback_and_constant_address_space() {
        let prep = generated_sources::source("q4_attn_prep_63a42a6cd8e0434a.metal").unwrap();
        let pool = generated_sources::source("q4_idx_pool_6d826f5ebecec197.metal").unwrap();
        // the port's embedded fn_select predates the scalar include line; the
        // consumer's post-inlining shape is the scalar followed by the kernel
        let select = format!("{ROTARY_SCALAR}{}", sources::SELECT);
        let mrope = inline_scalar(include_str!("../../../kernels/metal/prefill/fn_mrope.metal"));
        let positioned =
            inline_scalar(include_str!("../../../kernels/metal/prefill/fn_pool_pos.metal"));
        let consumers: [&str; 6] = [prep, prep, pool, select.as_str(), &mrope, &positioned];
        for original in consumers {
            let changed = source(original, true).unwrap();
            assert!(changed.contains("TF_ROPE_ENABLE"));
            let body = ROTARY_SCALAR.find(") {").unwrap() + 3;
            assert!(changed.contains(&ROTARY_SCALAR[body..]));
            assert!(changed.contains("const constant float* LOG2BASE"));
        }
        // the standalone producer carries the prelude and both kernels
        let producer = producer();
        assert!(producer.starts_with("#include <metal_stdlib>\nusing namespace metal;\n"));
        assert!(producer.contains("tf_rotary_prepare"));
        assert_eq!(header(), "#define TF_ROPE_ENABLE 35\n#define TF_ROPE_KEYS 36\n#define TF_ROPE_DATA 100\n#define TF_ROPE_SLOTS 64\n");
    }

    /// Upstream: `rotary_cache_test.zig:22  test "rotary cache: disabled paths allocate nothing and incompatible sources refuse"`.
    #[test]
    fn disabled_paths_borrow_and_incompatible_sources_refuse() {
        let prep = generated_sources::source("q4_attn_prep_63a42a6cd8e0434a.metal").unwrap();
        let disabled = source(prep, false).unwrap();
        assert!(matches!(disabled, Cow::Borrowed(_)));
        assert_eq!(
            source("tf_rotary_scalar incompatible", true),
            Err(RotarySourceError::RotarySourceMismatch)
        );
        // a source naming the scalar only through a different text cannot be patched
        assert_eq!(
            source("fn tf_rotary_scalar() {}\n", true),
            Err(RotarySourceError::RotarySourceMismatch)
        );
    }

    struct Log {
        order: [u8; 4],
        used: usize,
        buffers: [[usize; 2]; 3],
        rows: u32,
        reset: bool,
    }

    impl Log {
        fn new() -> Log {
            Log {
                order: [0; 4],
                used: 0,
                buffers: [[0; 2]; 3],
                rows: 0,
                reset: false,
            }
        }
    }

    struct Enc<'a> {
        log: &'a mut Log,
    }

    impl Encoder for Enc<'_> {
        fn barrier(&mut self) {
            self.log.order[self.log.used] = b'b';
            self.log.used += 1;
        }
        fn set_pipeline(&mut self, _: u8) {
            self.log.order[self.log.used] = b'p';
            self.log.used += 1;
        }
        fn set_buffer(&mut self, b: usize, off: usize, at: usize) {
            self.log.buffers[at] = [b, off];
        }
        fn set_bytes(&mut self, data: &[u8], at: usize) {
            assert_eq!(at, 3);
            self.log.rows = u32::from_le_bytes(data[0..4].try_into().unwrap());
            self.log.reset = u32::from_le_bytes(data[4..8].try_into().unwrap()) != 0;
        }
        fn dispatch_groups(&mut self, grid: [usize; 3], threads: [usize; 3]) {
            assert_eq!(grid, [1, 1, 1]);
            assert_eq!(threads, [128, 1, 1]);
            self.log.order[self.log.used] = b'd';
            self.log.used += 1;
        }
    }

    /// Upstream: `rotary_cache_test.zig:61  test "rotary cache: target-window dispatch fences old reads and new writes with exact offsets"`.
    #[test]
    fn target_window_dispatch_fences_old_reads_and_new_writes_with_exact_offsets() {
        for rows in [1usize, 4, 8, 16] {
            let mut log = Log::new();
            let mut enc = Enc { log: &mut log };
            prepare(Some(1), &mut enc, (7, 256), (9, 64), rows).unwrap();
            assert_eq!(log.used, 4);
            assert_eq!(&log.order, b"bpdb");
            assert_eq!(log.rows, rows as u32);
            assert!(log.reset);
            assert_eq!(log.buffers, [[7, 256], [7, 256], [9, 64]]);
        }
    }

    /// Upstream: `rotary_cache_test.zig:75  test "rotary cache: MTP appends reuse the target table and optional admission never adds a refusal"`.
    #[test]
    fn mtp_appends_reuse_the_target_table_and_optional_admission_never_adds_a_refusal() {
        let mut log = Log::new();
        let mut enc = Enc { log: &mut log };
        append(Some(1), &mut enc, (7, 256), (7, 256), 4).unwrap();
        assert_eq!(log.used, 4);
        assert!(!log.reset);
        assert_eq!(&log.order, b"bpdb");
        assert!(!fits(false, 0, BYTES as u64));
        assert!(!fits(true, 100, 100));
        assert!(!fits(true, 100, 100 + GROWTH as u64 - 1));
        assert!(fits(true, 100, 100 + GROWTH as u64));
        assert!(!fits(true, u64::MAX, u64::MAX));
    }

    struct Owner {
        enabled: bool,
        buffer: Option<usize>,
        calls: usize,
        fail: bool,
    }

    impl ReserveOwner for Owner {
        fn rotary_enabled(&self) -> bool {
            self.enabled
        }
        fn allocate(&mut self, n: usize) -> Result<usize, RotaryCacheError> {
            self.calls += 1;
            if self.fail {
                return Err(RotaryCacheError::OutOfMemory);
            }
            Ok(n)
        }
        fn set_enabled(&mut self, enabled: bool) {
            self.enabled = enabled;
        }
        fn set_buffer(&mut self, buffer: Option<usize>) {
            self.buffer = buffer;
        }
    }

    /// Upstream: `rotary_cache_test.zig:88  test "rotary cache: optional table allocation failure selects the original path before shader selection"`.
    #[test]
    fn optional_table_allocation_failure_selects_the_original_path() {
        let mut disabled = Owner { enabled: false, buffer: None, calls: 0, fail: false };
        reserve(&mut disabled);
        assert_eq!(disabled.calls, 0);
        let mut failed = Owner { enabled: true, buffer: None, calls: 0, fail: true };
        reserve(&mut failed);
        assert!(!failed.enabled && failed.buffer.is_none());
        let mut owned = Owner { enabled: true, buffer: None, calls: 0, fail: false };
        reserve(&mut owned);
        assert!(owned.enabled);
        assert_eq!(owned.buffer, Some(BYTES));
    }

    /// Upstream: `rotary_cache_test.zig:113  test "rotary cache: disabled windows are unchanged and invalid active windows issue no commands"`.
    #[test]
    fn disabled_windows_are_unchanged_and_invalid_active_windows_issue_no_commands() {
        let mut log = Log::new();
        let mut enc = Enc { log: &mut log };
        prepare(None, &mut enc, (0, 0), (0, 0), 16).unwrap();
        assert_eq!(enc.log.used, 0);
        for rows in [0usize, 17] {
            assert_eq!(
                prepare(Some(1), &mut enc, (0, 0), (0, 0), rows),
                Err(RotaryCacheError::WindowOutOfStep)
            );
            assert_eq!(
                append(Some(1), &mut enc, (0, 0), (0, 0), rows),
                Err(RotaryCacheError::WindowOutOfStep)
            );
        }
        assert_eq!(enc.log.used, 0);
        assert_eq!(DATA % 4, 0);
        assert_eq!(BYTES, 33168);
    }
}
