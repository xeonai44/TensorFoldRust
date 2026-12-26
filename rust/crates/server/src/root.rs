//! The server's public surface: what the binary and the test servers build a
//! server from.
//!
//! Port of `zig/src/server/root.zig` (479 lines) as a re-export module over the
//! port's existing modules. Upstream's `model_text` and `server` modules have
//! no single Rust module: `model_text`'s text model is [`crate::state::Text`]
//! (`crate::Text`), and the server handle is [`crate::AppState`], re-exported
//! here as [`Server`] beside [`Config`] (upstream `server.Server` and
//! `server.Config`).

pub use crate::auth;
pub use crate::cli;
pub use crate::errors;
pub use crate::hf_text;
pub use crate::hub;
pub use crate::idle_unload;
pub use crate::json;
pub use crate::listen_fd;
#[cfg(unix)]
pub use crate::listener;
pub use crate::live;
pub use crate::log;
pub use crate::serve_setup as serve;
pub use crate::tool_specs;
pub use crate::AppState as Server;
pub use crate::Config;

// Upstream's twelve `test { _ = @import(...); }` companion import blocks in
// `root.zig:20-479` register the server's test files with the Zig test runner.
// Rust's `cargo test -p tensorfold-server` discovers every module's `#[cfg(test)]`
// tests through `lib.rs`'s `pub mod` list, so those companion import blocks are
// not duplicated here.

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the re-export surface names the modules and aliases that
    /// upstream `root.zig:2-18` exposes.
    #[test]
    fn root_reexports_the_servers_public_surface() {
        let _: fn(i32) -> &'static str = serve::signal_name;
        assert_eq!(serve::shown_sampling(None), "greedy");
        assert_eq!(serve::shown_instruct(None), "");
        assert!(hub::is_repo_id("Org/Model"));
        assert_eq!(log::refused("id", "why"), "refused id: why");
        assert_eq!(json::str_or(None), "");
        assert!(auth::loopback("127.0.0.1"));
        let _: Option<Config> = None;
        let _: Option<Server> = None;
        let _: Option<errors::Refused> = None;
        assert!(tool_specs::active(None, None).is_ok());
        let _: Option<idle_unload::State> = None;
        let _: Option<hf_text::LoadError> = None;
        #[cfg(unix)]
        let _: Option<listener::Listener> = None;
    }
}
