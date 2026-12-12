//! Backend-neutral HTTP/SSE control surface and idle-evolution hook for the
//! TensorFold Myelin runtime.
//!
//! Port of `zig/src/core/myelin_api.zig` (124 lines). The Zig vtable over an
//! opaque context is a Rust trait; the allocator-returned JSON is an owned
//! `String`.

/// The runtime mode.
///
/// Upstream: `myelin_api.zig:5  pub const MyelinMode`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MyelinMode {
    #[default]
    Myelin = 0,
    Baseline = 1,
}

/// One install request.
///
/// Upstream: `myelin_api.zig:7  pub const MyelinInstallSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MyelinInstallSpec<'a> {
    pub shape_id: u32,
    pub open_id: u32,
    pub source: &'a str,
    pub label: &'a str,
    pub row_mult: u8,
    pub tile_mult: u8,
    pub sg_m: u8,
    pub compact_m1: bool,
    pub inline_sums: bool,
    pub force_if_exact: bool,
}

impl Default for MyelinInstallSpec<'_> {
    fn default() -> Self {
        MyelinInstallSpec {
            shape_id: 0,
            open_id: 0,
            source: "",
            label: "CUSTOM",
            row_mult: 1,
            tile_mult: 1,
            sg_m: 1,
            compact_m1: false,
            inline_sums: false,
            force_if_exact: false,
        }
    }
}

/// The HTTP and SSE interface engines running with `--myelin` expose.
///
/// Upstream: `myelin_api.zig:21  pub const MyelinApi` (its vtable at
/// `myelin_api.zig:25`). The readers take `&self` and the state changes
/// `&mut self`; the `last_seq` out-pointer is the returned pair.
pub trait MyelinApi {
    fn status_json(&self) -> String;
    fn source_json(&self, shape_id: u32) -> Option<String>;
    fn source_open_json(&self, open_id: u32) -> Option<String>;
    /// The SSE text and the last sequence it reached.
    fn events_sse(&self, after_seq: u64) -> (String, u64);
    fn install_json(&self, spec: MyelinInstallSpec<'_>) -> String;
    fn uninstall_json(&self, shape_id: u32, open_id: u32) -> String;
    fn check_json(&self, shape_id: u32, open_id: u32) -> String;
    fn receipts_json(&self) -> String;
    fn graph_json(&self) -> String;
    fn inspect_graph_json(&self, dir: &str) -> String;
    fn fuse_json(&self, pass_name: &str, width: u32) -> String;
    fn export_pckg_json(&self, shape_id: u32, open_id: u32) -> Option<String>;
    fn request_profile(&mut self);
    fn set_mode(&mut self, mode: MyelinMode);
    fn set_continuous(&mut self, enabled: bool);
    fn rollback(&mut self, shape_id: u32);
    fn trigger_step(&mut self);
    fn reset(&mut self, clear_cache: bool);
}

/// Engine-thread hook allowing the lane host to run non-disruptive GPU
/// verification and hot-swaps while idle.
///
/// Upstream: `myelin_api.zig:119  pub const MyelinHook`. The Zig opaque
/// contexts are the trait's receiver and the `should_yield` closure.
pub trait MyelinHook {
    /// The control surface this hook drives.
    fn api(&mut self) -> &mut dyn MyelinApi;
    /// Whether the engine has work.
    fn has_work(&self) -> bool;
    /// One idle step; true when it ran.
    fn step(&mut self, should_yield: &dyn Fn() -> bool) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the schema; this one pins the spec's defaults,
    /// the mode values and the trait's object safety.
    #[test]
    fn the_schema_defaults_and_the_modes() {
        let spec = MyelinInstallSpec::default();
        assert_eq!(spec.source, "");
        assert_eq!(spec.label, "CUSTOM");
        assert_eq!((spec.row_mult, spec.tile_mult, spec.sg_m), (1, 1, 1));
        assert!(!spec.compact_m1 && !spec.inline_sums && !spec.force_if_exact);
        assert_eq!(MyelinMode::default(), MyelinMode::Myelin);
        assert_eq!(MyelinMode::Myelin as u8, 0);
        assert_eq!(MyelinMode::Baseline as u8, 1);
        // both traits are usable as trait objects
        fn takes_api(_: &dyn MyelinApi) {}
        fn takes_hook(_: &dyn MyelinHook) {}
        let _ = takes_api;
        let _ = takes_hook;
    }
}
