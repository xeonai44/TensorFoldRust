//! Ling CPU exports: the checked GGUF reader, its exact Q4_K, Q6_K and Q5_0
//! projections and the exact forward.
//!
//! Port of `zig/src/families/ling/cpu.zig` (29 lines).

pub use crate::cpu_forward;
pub use crate::cpu_gguf;
pub use crate::cpu_gguf_rows;
#[allow(unused_imports)]
pub use crate::cpu_rows;
pub use crate::cpu_state::State;
#[allow(unused_imports)]
pub use crate::cpu_step_hash as step_hash;

/// A `cpu_gguf::File` adapted to the forward's `Source` trait: the GGUF
/// methods need `&mut self` while `Source` is shared, so a `RefCell` holds it.
pub struct GgufSource(pub std::cell::RefCell<cpu_gguf::File>);

impl cpu_forward::Source for GgufSource {
    fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, cpu_forward::Error> {
        self.0
            .borrow_mut()
            .values(name, shape)
            .map(<[f32]>::to_vec)
            .map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        name: &str,
        x: &[f32],
        y: &mut [f32],
        rows: usize,
        width: usize,
        outputs: usize,
        rounded: bool,
        threads: usize,
    ) -> Result<(), cpu_forward::Error> {
        self.0
            .borrow_mut()
            .project(name, x, y, rows, width, outputs, rounded, threads)
            .map_err(Into::into)
    }

    fn embed(&self, ids: &[u32], out: &mut [f32]) -> Result<(), cpu_forward::Error> {
        self.0.borrow().embed(ids, out).map_err(Into::into)
    }
}

/// The exact forward over the published GGUF.
///
/// Upstream: `cpu.zig:10  pub const Gguf = forward.Forward(gguf.File)`.
pub type Gguf = cpu_forward::Forward<GgufSource>;

#[cfg(test)]
mod tests {
    /// Port-added: upstream `cpu.zig:11` has a `test { _ = rows; ... }` aggregator
    /// block; this test confirms the exported aliases resolve.
    #[test]
    fn the_cpu_exports_resolve() {
        let _ = std::any::type_name::<super::Gguf>();
        let _ = std::any::type_name::<super::State>();
    }
}
