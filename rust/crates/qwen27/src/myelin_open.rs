//! Shared lightweight --myelin Open-Kernel dispatch hook supporting
//! declarative Metal 4 launch overrides.
//!
//! Port of `zig/src/families/qwen27/myelin_open.zig` (32 lines): the dispatch
//! record and its geometry; the hook's function pointer is the `Hook` trait.

use tensorfold_metal::Pipeline;

/// A resolved pipeline and its optional declarative launch geometry
/// (myelin_open.zig:5 Dispatch).
#[derive(Clone)]
pub struct Dispatch {
    pub pipe: Pipeline,
    pub tg_x: u32,
    pub tg_y: u32,
    pub tg_z: u32,
    pub tgem_bytes: u32,
}

impl Dispatch {
    /// The recorded pipeline with no override (myelin_open.zig's defaults).
    pub fn recorded(pipe: Pipeline) -> Dispatch {
        Dispatch {
            pipe,
            tg_x: 0,
            tg_y: 1,
            tg_z: 1,
            tgem_bytes: 0,
        }
    }

    /// The launch geometry: the declared override, or the default
    /// (myelin_open.zig:10 tg).
    pub fn tg(&self, def_x: u32, def_y: u32, def_z: u32) -> (u64, u64, u64) {
        if self.tg_x == 0 {
            return (u64::from(def_x), u64::from(def_y), u64::from(def_z));
        }
        (
            u64::from(self.tg_x),
            u64::from(self.tg_y.max(1)),
            u64::from(self.tg_z.max(1)),
        )
    }
}

/// The open-kernel override: a dispatch for one kernel at the rows its check
/// ran (myelin_open.zig:23 Hook).
pub trait Hook {
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &mut self,
        kind: u8,
        k: u32,
        n: u32,
        xs: bool,
        src: &str,
        base: Pipeline,
        rows: u32,
    ) -> Dispatch;
}

/// The base pipeline, or the hook's dispatch when it takes it
/// (myelin_open.zig:28 resolve).
#[allow(clippy::too_many_arguments)]
pub fn resolve(
    hook: Option<&mut dyn Hook>,
    kind: u8,
    k: u32,
    n: u32,
    xs: bool,
    src: &str,
    base: Pipeline,
    rows: u32,
) -> Dispatch {
    match hook {
        Some(h) => h.dispatch(kind, k, n, xs, src, base, rows),
        None => Dispatch::recorded(base),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_metal::{Gpu, Library};

    fn pipe(gpu: &Gpu) -> Pipeline {
        let lib = Library::from_source(
            gpu.device(),
            "[[kernel]] void nothing() {}",
            tensorfold_metal::library::CompileOptions::mlx(),
        )
        .unwrap();
        lib.pipeline(gpu.device(), "nothing", false).unwrap()
    }

    struct Override;
    impl Hook for Override {
        fn dispatch(
            &mut self,
            _kind: u8,
            _k: u32,
            _n: u32,
            _xs: bool,
            _src: &str,
            base: Pipeline,
            _rows: u32,
        ) -> Dispatch {
            Dispatch {
                pipe: base,
                tg_x: 8,
                tg_y: 0,
                tg_z: 2,
                tgem_bytes: 16,
            }
        }
    }

    /// A recorded dispatch takes the default geometry, an override its own
    /// (clamped to one a dimension), and the hook decides when present
    /// (myelin_open.zig:10-30).
    #[test]
    fn the_geometry_is_the_override_or_the_default() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let base = pipe(&gpu);
        let recorded = Dispatch::recorded(base.clone());
        assert_eq!(recorded.tg(4, 2, 6), (4, 2, 6));
        let over = Dispatch {
            pipe: base.clone(),
            tg_x: 8,
            tg_y: 0,
            tg_z: 2,
            tgem_bytes: 16,
        };
        assert_eq!(over.tg(4, 2, 6), (8, 1, 2));
        // no hook: the base with defaults; a hook: its dispatch
        let none = resolve(None, 0, 1, 1, false, "src", base.clone(), 1);
        assert_eq!(none.tg(3, 3, 3), (3, 3, 3));
        let mut hook = Override;
        let took = resolve(Some(&mut hook), 0, 1, 1, false, "src", base, 1);
        assert_eq!(took.tg(3, 3, 3), (8, 1, 2));
        assert_eq!(took.tgem_bytes, 16);
    }
}
