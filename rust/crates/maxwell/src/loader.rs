//! Load explicitly named component tensors; official names and layer
//! composition remain checkpoint-specific.
//!
//! Port of `zig/src/families/maxwell/loader.zig` (75 lines).

use tensorfold_core::{Checkpoint, DType, Tensor};

use crate::config::Components;
use crate::Error;

/// The sixteen component roles of the Maxwell RFC (upstream
/// `loader.zig:7` `Role`), in declaration order (the enum's backing int).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Role {
    Query = 0,
    Key = 1,
    Value = 2,
    AttentionOutput = 3,
    Router = 4,
    RouterBias = 5,
    ExpertGate = 6,
    ExpertUp = 7,
    ExpertDown = 8,
    AttentionMhcFn = 9,
    AttentionMhcBase = 10,
    AttentionMhcScale = 11,
    MoeMhcFn = 12,
    MoeMhcBase = 13,
    MoeMhcScale = 14,
}

/// Upstream `loader.zig:25  pub const role_count`.
pub const ROLE_COUNT: usize = 15;

/// All roles in declaration order (`std.enums.values(Role)`).
pub const ALL_ROLES: [Role; ROLE_COUNT] = [
    Role::Query,
    Role::Key,
    Role::Value,
    Role::AttentionOutput,
    Role::Router,
    Role::RouterBias,
    Role::ExpertGate,
    Role::ExpertUp,
    Role::ExpertDown,
    Role::AttentionMhcFn,
    Role::AttentionMhcBase,
    Role::AttentionMhcScale,
    Role::MoeMhcFn,
    Role::MoeMhcBase,
    Role::MoeMhcScale,
];

impl Role {
    /// Upstream's `@tagName(role)`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Role::Query => "query",
            Role::Key => "key",
            Role::Value => "value",
            Role::AttentionOutput => "attention_output",
            Role::Router => "router",
            Role::RouterBias => "router_bias",
            Role::ExpertGate => "expert_gate",
            Role::ExpertUp => "expert_up",
            Role::ExpertDown => "expert_down",
            Role::AttentionMhcFn => "attention_mhc_fn",
            Role::AttentionMhcBase => "attention_mhc_base",
            Role::AttentionMhcScale => "attention_mhc_scale",
            Role::MoeMhcFn => "moe_mhc_fn",
            Role::MoeMhcBase => "moe_mhc_base",
            Role::MoeMhcScale => "moe_mhc_scale",
        }
    }
}

/// One caller-supplied role-to-tensor-name binding (upstream `loader.zig:26`
/// `Binding`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding<'a> {
    pub role: Role,
    pub name: &'a str,
}

/// A role's rank-and-dims record (upstream `loader.zig:27` `Shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    dims: [usize; 3],
    rank: usize,
}

impl Shape {
    /// Upstream `loader.zig:31  pub fn slice(self: *const Shape) []const usize`.
    #[must_use]
    pub fn slice(&self) -> &[usize] {
        &self.dims[..self.rank]
    }
}

/// Upstream `loader.zig:36  pub fn shape(c: Components, role: Role) !Shape`.
pub fn shape(c: &Components, role: Role) -> Result<Shape, Error> {
    c.validate()?;
    let wide = c.streams * c.hidden;
    let mixes = c.streams * (c.streams + 2);
    let (dims, rank) = match role {
        Role::Query | Role::Key | Role::Value | Role::AttentionOutput => {
            ([c.hidden, c.hidden, 0], 2)
        }
        Role::Router => ([c.experts, c.hidden, 0], 2),
        Role::RouterBias => ([c.experts, 0, 0], 1),
        Role::ExpertGate | Role::ExpertUp => ([c.experts, c.expert_width, c.hidden], 3),
        Role::ExpertDown => ([c.experts, c.hidden, c.expert_width], 3),
        Role::AttentionMhcFn | Role::MoeMhcFn => ([mixes, wide, 0], 2),
        Role::AttentionMhcBase | Role::MoeMhcBase => ([mixes, 0, 0], 1),
        Role::AttentionMhcScale | Role::MoeMhcScale => ([3, 0, 0], 1),
    };
    Ok(Shape { dims, rank })
}

/// Upstream `loader.zig:52  pub fn dtype(role: Role) core.checkpoint_host.DType`.
#[must_use]
pub fn dtype(role: Role) -> DType {
    match role {
        Role::Query
        | Role::Key
        | Role::Value
        | Role::AttentionOutput
        | Role::ExpertGate
        | Role::ExpertUp
        | Role::ExpertDown => DType::BF16,
        _ => DType::F32,
    }
}

/// Upstream `loader.zig:59  pub fn read`.
///
/// Labelled adaptation: Rust returns the role-indexed tensors as a `Vec`
/// instead of filling a caller-supplied `[]Tensor`; the tensors borrow the
/// checkpoint, so they cannot be default-initialized in a fixed array.
/// Validation and error order are upstream's: component validity, complete
/// role set, duplicate role or empty name, duplicate name, then each
/// `expect` in binding order written to its role's slot.
pub fn read<'a>(
    ck: &'a Checkpoint,
    c: &Components,
    bindings: &[Binding<'_>],
) -> Result<Vec<Tensor<'a>>, Error> {
    c.validate()?;
    if bindings.len() != ROLE_COUNT {
        return Err(Error::IncompleteMaxwellBindings);
    }
    let mut seen = [false; ROLE_COUNT];
    for (i, binding) in bindings.iter().enumerate() {
        let role = binding.role as usize;
        if seen[role] || binding.name.is_empty() {
            return Err(Error::DuplicateMaxwellBinding);
        }
        for previous in &bindings[..i] {
            if previous.name == binding.name {
                return Err(Error::DuplicateMaxwellBinding);
            }
        }
        seen[role] = true;
    }
    let mut out: Vec<Option<Tensor<'a>>> = vec![None; ROLE_COUNT];
    for binding in bindings {
        let dims = shape(c, binding.role)?;
        let tensor = ck.expect(binding.name, dtype(binding.role), dims.slice())?;
        out[binding.role as usize] = Some(tensor);
    }
    Ok(out
        .into_iter()
        .map(|slot| slot.expect("every role is bound"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Components;
    use std::path::PathBuf;
    use tensorfold_core::checkpoint_fixture::{self, Entry};
    use tensorfold_core::sparse_index::Policy;

    fn sample() -> Components {
        Components {
            hidden: 2,
            heads: 1,
            head_dim: 2,
            experts: 4,
            topk: 2,
            expert_width: 3,
            streams: 2,
            block_tokens: 2,
            selection: Policy {
                topk: 4,
                block: 2,
                ..Policy::default()
            },
        }
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "tf-maxwell-{tag}-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn maxwell_bindings_load_checkpoint_bytes_without_inferring_or_requantizing_tensor_names() {
        // upstream families/maxwell/host_test.zig:34
        let c = sample();
        let tmp = TempDir::new("bindings");
        let mut data = [[0u8; 256]; ROLE_COUNT];
        let mut shapes: Vec<Vec<usize>> = Vec::with_capacity(ROLE_COUNT);
        let mut bindings: Vec<Binding<'_>> = Vec::with_capacity(ROLE_COUNT);
        for (i, role) in ALL_ROLES.iter().copied().enumerate() {
            let dims = shape(&c, role).unwrap();
            data[i][0] = i as u8;
            shapes.push(dims.slice().to_vec());
            bindings.push(Binding {
                role,
                name: role.name(),
            });
        }
        let entries: Vec<Entry<'_>> = (0..ROLE_COUNT)
            .map(|i| {
                let bf16 = dtype(ALL_ROLES[i]) == DType::BF16;
                let elements: usize = shapes[i].iter().product();
                Entry {
                    name: ALL_ROLES[i].name(),
                    dtype: if bf16 { "BF16" } else { "F32" },
                    shape: &shapes[i],
                    bytes: &data[i][..elements * if bf16 { 2 } else { 4 }],
                }
            })
            .collect();
        let dir = tmp.0.as_path();
        checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).unwrap();
        let ck = Checkpoint::open(dir).unwrap();
        let loaded = read(&ck, &c, &bindings).unwrap();
        for (i, tensor) in loaded.iter().enumerate() {
            assert_eq!(data[i][0], tensor.data[0]);
        }
        assert_eq!(
            read(&ck, &c, &bindings[1..]).unwrap_err(),
            Error::IncompleteMaxwellBindings
        );
        let mut duplicate = bindings.clone();
        duplicate[1].name = duplicate[0].name;
        assert_eq!(
            read(&ck, &c, &duplicate).unwrap_err(),
            Error::DuplicateMaxwellBinding
        );
    }
}
