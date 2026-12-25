//! Borrowed model views and shape arguments return before the ordinary driver can take its next request.
//!
//! Port of `zig/src/native/flashnext_constraint_state.zig` (65 lines). The
//! Zig comptime field reads become the [`ScopeEngine`] bridge, which the
//! Flash Next engine implements over its `m`/`r.gdn_pipe`/`r.shapes` fields.

/// The shape keys a constrained reply borrows (upstream `keys`).
///
/// Upstream: `flashnext_constraint_state.zig:4  const keys`.
pub const KEYS: [&str; 2] = ["Kc_shape", "IDS_shape"];

/// The engine fields the scope saves and restores (upstream `Scope`).
pub trait ScopeEngine {
    type Model: Clone;
    type Pipe: Clone;
    type Buffer: Clone;

    fn model(&self) -> &Self::Model;
    fn set_model(&mut self, model: Self::Model);
    fn gdn_pipe(&self) -> Option<&Self::Pipe>;
    fn set_gdn_pipe(&mut self, pipe: Option<Self::Pipe>);
    fn shape(&self, key: &str) -> Option<&Self::Buffer>;
    fn set_shape(&mut self, key: &str, value: Option<Self::Buffer>);
    fn host_mode(&mut self);
}

/// A captured engine view; `restore` returns every borrowed field.
///
/// Upstream: `flashnext_constraint_state.zig:8  pub fn Scope`.
pub struct Scope<E: ScopeEngine> {
    model: E::Model,
    gdn: Option<E::Pipe>,
    shapes: [Option<E::Buffer>; KEYS.len()],
}

impl<E: ScopeEngine> Scope<E> {
    /// Captures the model, gdn pipe and the two shape arguments.
    ///
    /// Upstream: `flashnext_constraint_state.zig:14  pub fn capture`.
    #[must_use]
    pub fn capture(e: &E) -> Scope<E> {
        let shapes = KEYS.map(|key| e.shape(key).cloned());
        Scope {
            model: e.model().clone(),
            gdn: e.gdn_pipe().cloned(),
            shapes,
        }
    }

    /// Restores the captured fields and returns the engine to host mode.
    ///
    /// Upstream: `flashnext_constraint_state.zig:24  pub fn restore`.
    pub fn restore(self, e: &mut E) {
        for (key, shape) in KEYS.into_iter().zip(self.shapes) {
            e.set_shape(key, shape);
        }
        e.set_model(self.model);
        e.set_gdn_pipe(self.gdn);
        e.host_mode();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Model {
        pos: usize,
        input: u32,
        weights: [u32; 2],
        rows: [u32; 3],
    }

    #[derive(Default)]
    struct Run {
        shapes: std::collections::HashMap<String, u32>,
        gdn_pipe: Option<u32>,
    }

    struct Engine {
        m: *mut Model,
        r: *mut Run,
        host_calls: usize,
    }

    impl ScopeEngine for Engine {
        type Model = Model;
        type Pipe = u32;
        type Buffer = u32;

        fn model(&self) -> &Model {
            // SAFETY: the test keeps the pointee alive for the engine's lifetime.
            unsafe { &*self.m }
        }

        fn set_model(&mut self, model: Model) {
            // SAFETY: the test keeps the pointee alive and owns it.
            unsafe { *self.m = model };
        }

        fn gdn_pipe(&self) -> Option<&u32> {
            // SAFETY: the test keeps the pointee alive for the engine's lifetime.
            unsafe { (*self.r).gdn_pipe.as_ref() }
        }

        fn set_gdn_pipe(&mut self, pipe: Option<u32>) {
            // SAFETY: the test keeps the pointee alive and owns it.
            unsafe { (*self.r).gdn_pipe = pipe };
        }

        fn shape(&self, key: &str) -> Option<&u32> {
            // SAFETY: the test keeps the pointee alive for the engine's lifetime.
            unsafe { (*self.r).shapes.get(key) }
        }

        fn set_shape(&mut self, key: &str, value: Option<u32>) {
            // SAFETY: the test keeps the pointee alive and owns it.
            let shapes = unsafe { &mut (*self.r).shapes };
            match value {
                Some(v) => {
                    shapes.insert(key.to_string(), v);
                }
                None => {
                    shapes.remove(key);
                }
            }
        }

        fn host_mode(&mut self) {
            self.host_calls += 1;
        }
    }

    impl Engine {
        fn fail(&mut self) -> Result<(), &'static str> {
            let scope = Scope::<Engine>::capture(self);
            *unsafe { &mut *self.m } = Model { pos: 99, input: 100, weights: [101, 102], rows: [103, 104, 105] };
            unsafe { (*self.r).gdn_pipe = Some(7) };
            unsafe {
                (*self.r).shapes.insert("Kc_shape".into(), 200);
                (*self.r).shapes.insert("IDS_shape".into(), 201);
            }
            scope.restore(self);
            Err("GpuFailed")
        }
    }

    /// Upstream: `flashnext_constraint_state.zig` "Flash Next constraint: all borrowed views and shape arguments return on an error".
    #[test]
    fn all_borrowed_views_and_shape_arguments_return_on_an_error() {
        let original = Model { pos: 12, input: 21, weights: [31, 32], rows: [41, 42, 43] };
        let mut model = original.clone();
        let mut run = Run::default();
        run.shapes.insert("Kc_shape".into(), 1);
        let mut engine = Engine { m: &mut model, r: &mut run, host_calls: 0 };
        assert_eq!(engine.fail(), Err("GpuFailed"));
        assert_eq!(model, original);
        assert_eq!(run.shapes.get("Kc_shape"), Some(&1));
        assert!(!run.shapes.contains_key("IDS_shape") && run.gdn_pipe.is_none());
        run.shapes.insert("IDS_shape".into(), 2);
        run.gdn_pipe = Some(3);
        assert_eq!(engine.fail(), Err("GpuFailed"));
        assert_eq!(run.shapes.get("IDS_shape"), Some(&2));
        assert_eq!(run.gdn_pipe, Some(3));
        assert_eq!(model, original);
        assert_eq!(engine.host_calls, 2);
    }
}
