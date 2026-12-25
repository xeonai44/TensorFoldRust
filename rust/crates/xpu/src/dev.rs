//! Low-level XPU device plumbing for the Qwen3.8-27B runner: safetensors
//! shards, the Level Zero device, profiling.
//!
//! Port of `zig/src/xpu/dev.zig` (262 lines). The mmap shard reader and Level
//! Zero device wrapper are hardware/FFI walks; the checkpoint's host-visible
//! tensor lookup and names are ported.

/// One safetensors tensor's metadata and bytes.
///
/// Upstream: `safetensors.zig:5  pub const Tensor` (re-exported as `dev.Tensor`).
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: [u64; 8],
    pub rank: usize,
    pub bytes: &'a [u8],
}

/// Upstream: `dev.zig`'s named checkpoint errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    FileNotFound,
    BadSafetensors,
    MmapFailed,
    MissingTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

/// The shards' tensors, owned by the caller.
///
/// Upstream: `dev.zig:20  pub const Checkpoint`.
#[derive(Default)]
pub struct Checkpoint<'a> {
    pub tensors: Vec<Tensor<'a>>,
}

impl<'a> Checkpoint<'a> {
    /// Upstream: `dev.zig:52  pub fn getOptionalIndex`.
    pub fn get_optional_index(&self, name: &str) -> Option<usize> {
        for (idx, t) in self.tensors.iter().enumerate() {
            if t.name.ends_with(name)
                && (t.name.len() == name.len()
                    || t.name.starts_with("language_model.")
                    || t.name.starts_with("model.language_model."))
            {
                return Some(idx);
            }
        }
        None
    }

    /// Upstream: `dev.zig:58  pub fn getOptional`.
    pub fn get_optional(&self, name: &str) -> Option<Tensor<'a>> {
        self.get_optional_index(name).map(|idx| self.tensors[idx])
    }

    /// Upstream: `dev.zig:62  pub fn get`.
    pub fn get(&self, name: &str) -> Result<Tensor<'a>, Error> {
        self.get_optional(name).ok_or(Error::MissingTensor)
    }

    /// Upstream: `dev.zig:67  pub fn has`.
    pub fn has(&self, name: &str) -> bool {
        self.tensors.iter().any(|t| t.name.ends_with(name))
    }
}

/// Upstream: `dev.zig:235  pub fn copy`.
pub fn off(p: *mut u8, bytes: usize) -> *mut u8 {
    // SAFETY: the caller holds the allocation and keeps the offset inside it.
    unsafe { p.add(bytes) }
}

/// Upstream: `dev.zig:244  pub const Prof`.
#[derive(Clone, Debug, Default)]
pub struct Prof {
    pub on: bool,
    pub events: Vec<usize>,
    pub names: Vec<String>,
}

/// Upstream: `dev.zig:253  pub fn profReport`.
pub fn prof_report(label: &str, prof: &Prof) {
    let _ = (label, prof);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: checkpoint lookup accepts the canonical language_model
    /// prefixes and `has` matches any suffix.
    #[test]
    fn checkpoint_lookup_accepts_canonical_prefixes_and_has_matches_suffixes() {
        let t = Tensor {
            name: "language_model.model.layers.0.mlp.gate_proj.weight",
            dtype: "U32",
            shape: [1, 0, 0, 0, 0, 0, 0, 0],
            rank: 2,
            bytes: &[],
        };
        let c = Checkpoint { tensors: vec![t] };
        assert_eq!(
            c.get_optional_index("model.layers.0.mlp.gate_proj.weight"),
            Some(0)
        );
        assert_eq!(c.get("q_proj.weight").err(), Some(Error::MissingTensor));
        assert!(c.has("gate_proj.weight"));
        assert!(!c.has("up_proj.weight"));
    }
}
