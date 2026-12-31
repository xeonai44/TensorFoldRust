//! Opt-in, deduplicated kernel/path explanations; dispatch decisions stay in
//! their existing selectors.
//!
//! Port of `zig/src/core/explain.zig` (164 lines, its inline walk ported in
//! the test module below). The environment is read through the strict
//! registry (`crate::environment_read`), the process-wide seen set and cached
//! switch live behind one mutex instead of Zig's unsynchronised globals, and
//! the captured writer is any safe `std::io::Write` (a `Vec<u8>` in the walk)
//! rather than Zig's fixed `Io.Writer`.

use std::collections::HashSet;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

use crate::environment::Error;
use crate::environment_read;

/// Upstream: `explain.zig:6  pub const name`.
pub const NAME: &str = "TF_EXPLAIN";

/// A decision's operation group. Upstream: `explain.zig:8  pub const Group` —
/// the variant names are the exact tags the format prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Group {
    QwenCudaAttention,
    QwenCudaProjection,
    QwenCudaExperts,
    QwenCudaRecurrence,
    QwenCudaLaunch,
    QwenMetalAttention,
    QwenMetalProjection,
    QwenMetalRecurrence,
    QwenMetalHead,
    QwenMetalLanes,
    InklingMetalAttention,
    InklingMetalProjection,
    InklingMetalExperts,
    InklingMetalGates,
    InklingMetalRoles,
}

impl Group {
    /// The upstream enum tag (`{t}` in the explanation line).
    pub fn as_str(self) -> &'static str {
        match self {
            Group::QwenCudaAttention => "qwen_cuda_attention",
            Group::QwenCudaProjection => "qwen_cuda_projection",
            Group::QwenCudaExperts => "qwen_cuda_experts",
            Group::QwenCudaRecurrence => "qwen_cuda_recurrence",
            Group::QwenCudaLaunch => "qwen_cuda_launch",
            Group::QwenMetalAttention => "qwen_metal_attention",
            Group::QwenMetalProjection => "qwen_metal_projection",
            Group::QwenMetalRecurrence => "qwen_metal_recurrence",
            Group::QwenMetalHead => "qwen_metal_head",
            Group::QwenMetalLanes => "qwen_metal_lanes",
            Group::InklingMetalAttention => "inkling_metal_attention",
            Group::InklingMetalProjection => "inkling_metal_projection",
            Group::InklingMetalExperts => "inkling_metal_experts",
            Group::InklingMetalGates => "inkling_metal_gates",
            Group::InklingMetalRoles => "inkling_metal_roles",
        }
    }
}

impl std::fmt::Display for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A decision's shape class, not a device pointer or a request identity.
///
/// Upstream: `explain.zig:27  pub const Shape`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Shape {
    pub rows: u32,
    pub context: u32,
    pub segments: u32,
    pub format: u16,
    pub flags: u32,
    pub n: u32,
    pub k: u32,
}

/// One deduplicated explanation key. Upstream: `explain.zig:37  pub const Key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub group: Group,
    pub shape: Shape,
}

/// Row buckets cover every existing selector threshold without making each
/// token a new shape class.
///
/// Upstream: `explain.zig:40  pub fn rowClass`.
pub fn row_class(rows: usize) -> u32 {
    if rows <= 1 {
        1
    } else if rows <= 4 {
        4
    } else if rows <= 8 {
        8
    } else if rows <= 16 {
        16
    } else if rows <= 32 {
        32
    } else if rows <= 64 {
        64
    } else if rows <= 128 {
        128
    } else if rows <= 256 {
        256
    } else if rows <= 1024 {
        1024
    } else {
        1025
    }
}

/// Context buckets preserve the FP8 MT2 thresholds and long-prompt classes.
///
/// Upstream: `explain.zig:54  pub fn contextClass`.
pub fn context_class(tokens: usize) -> u32 {
    if tokens < 8192 {
        0
    } else if tokens <= 131071 {
        8192
    } else if tokens <= 1048576 {
        131072
    } else {
        1048577
    }
}

/// Strictly parse a raw setting value (unset/blank is off, only 0 or 1 is
/// accepted). Upstream: `explain.zig:61  pub fn parse`.
///
/// # Errors
/// [`Error`] for any text the `TF_EXPLAIN` flag row does not take.
pub fn parse(raw: Option<&[u8]>) -> Result<bool, Error> {
    let text = match raw {
        Some(raw) => Some(std::str::from_utf8(raw).map_err(|_| Error)?),
        None => None,
    };
    environment_read::value(NAME, text, false)
}

/// The process-wide state behind Zig's `test_enabled`, `S.value`, and `seen`.
#[derive(Default)]
struct State {
    test_enabled: Option<bool>,
    enabled_cache: Option<bool>,
    seen: HashSet<Key>,
    allocation_failed: bool,
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(State::default()))
}

/// Upstream: `explain.zig:67  pub fn setEnabledForTest` (test-only).
#[cfg(test)]
pub fn set_enabled_for_test(value: bool) {
    state().lock().unwrap_or_else(|e| e.into_inner()).test_enabled = Some(value);
}

/// The switch: the test override when set, else the process value read once
/// (a malformed value is off, as upstream's `catch false`).
///
/// Upstream: `explain.zig:72  pub fn enabled`.
pub fn enabled() -> bool {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if cfg!(test) {
        if let Some(value) = st.test_enabled {
            return value;
        }
    }
    if let Some(value) = st.enabled_cache {
        return value;
    }
    let value = environment_read::read(NAME, false).unwrap_or(false);
    st.enabled_cache = Some(value);
    value
}

/// Whether `key` is new: the first decision of its group and shape class.
/// Upstream: `explain.zig:87  fn first` (the seen map's allocation failure is
/// kept as a warning-once path through `HashSet::try_reserve`).
fn first(key: Key) -> bool {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if st.seen.contains(&key) {
        return false;
    }
    if st.seen.try_reserve(1).is_err() {
        if !st.allocation_failed && !cfg!(test) {
            eprintln!("TF_EXPLAIN: key allocation failed; later logs may be incomplete");
        }
        st.allocation_failed = true;
        return false;
    }
    st.seen.insert(key);
    true
}

/// One explanation line, written to `writer` when given and to the process
/// log otherwise. Off returns before the seen set or formatting work.
///
/// Upstream: `explain.zig:99  pub fn emit`. The fixed 2048-byte buffer is
/// checked as a byte length; the text itself is ASCII except for the two
/// caller-provided words, which upstream takes as bytes and this port takes
/// as UTF-8 `str`.
pub fn emit(
    on: bool,
    key: Key,
    chosen: &str,
    alternatives: &str,
    writer: Option<&mut dyn Write>,
) -> bool {
    if !on || !first(key) {
        return false;
    }
    let s = &key.shape;
    let text = format!(
        "TF_EXPLAIN {}: shape rows={} context={} segments={} format={} flags=0x{:x} n={} k={}; chosen={chosen}; {alternatives}\n",
        key.group, s.rows, s.context, s.segments, s.format, s.flags, s.n, s.k
    );
    if text.len() > 2048 {
        if !cfg!(test) {
            eprintln!(
                "TF_EXPLAIN {}: explanation exceeds the fixed line buffer",
                key.group
            );
        }
        return false;
    }
    match writer {
        Some(w) => w.write_all(text.as_bytes()).is_ok(),
        None => {
            if !cfg!(test) {
                eprintln!("{}", text.trim_end_matches('\n'));
            }
            true
        }
    }
}

/// Report through the process switch. Upstream: `explain.zig:118  pub fn report`.
pub fn report(key: Key, chosen: &str, alternatives: &str) {
    let _ = emit(enabled(), key, chosen, alternatives, None);
}

/// Clear the test override and the seen set. Upstream:
/// `explain.zig:122  pub fn resetForTest` (test-only).
///
/// Port note: exposed outside `cfg(test)` so downstream crate unit tests
/// (e.g. `tensorfold-inkling2`'s Metal explain walks) can reset the
/// process-wide seen set; a dependency is never compiled with `cfg(test)`.
#[doc(hidden)]
pub fn reset_for_test() {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    st.test_enabled = None;
    st.seen.clear();
    st.allocation_failed = false;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `explain.zig:131  test "TF_EXPLAIN: strict off default,
    /// complete captured decision, and one line per group and shape"`.
    #[test]
    fn strict_off_default_complete_captured_decision_and_one_line_per_group_and_shape() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some(b"")), Ok(false));
        assert_eq!(parse(Some(b"1")), Ok(true));
        assert_eq!(parse(Some(b"on")), Err(Error));
        reset_for_test();
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                reset_for_test();
            }
        }
        let _reset = Reset;
        let key = Key {
            group: Group::InklingMetalExperts,
            shape: Shape {
                rows: 8,
                format: 2,
                flags: 1,
                ..Shape::default()
            },
        };
        let mut off: Vec<u8> = Vec::new();
        {
            let off_writer: Option<&mut dyn Write> = Some(&mut off);
            assert!(!emit(false, key, "grouped", "mma: rows below 8", off_writer));
        }
        assert!(off.is_empty());
        let mut buf: Vec<u8> = Vec::new();
        {
            let writer: Option<&mut dyn Write> = Some(&mut buf);
            assert!(emit(
                true,
                key,
                "tf_ink2_expert_grouped",
                "no faster registered TFQ3/TFQ5 path for this stored format; mma: format differs",
                writer,
            ));
        }
        {
            let writer: Option<&mut dyn Write> = Some(&mut buf);
            assert!(!emit(
                true,
                key,
                "duplicate must not appear",
                "duplicate",
                writer,
            ));
        }
        let mut other = key;
        other.shape.rows = 16;
        {
            let writer: Option<&mut dyn Write> = Some(&mut buf);
            assert!(emit(
                true,
                other,
                "tf_ink2_expert_mma",
                "grouped: rows at least 8 and MMA loaded",
                writer,
            ));
        }
        let text = String::from_utf8(buf).expect("the captured lines are UTF-8");
        assert_eq!(text.matches("TF_EXPLAIN").count(), 2);
        assert!(text.contains("chosen=tf_ink2_expert_grouped"));
        assert!(text.contains("mma: format differs"));
        assert!(text.contains("chosen=tf_ink2_expert_mma"));
        assert_eq!(row_class(17), 32);
        assert_eq!(context_class(8192), 8192);
        assert_eq!(context_class(131072), 131072);
    }
}
