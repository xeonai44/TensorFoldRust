//! Select the applicable startup phase from validated pack metadata before
//! creating the engine or its resources.
//!
//! Port of `zig/src/families/flashnext/pack_route.zig` (36 lines).

use crate::pack_cache;
use crate::pack_io;

/// Upstream: `pack_route.zig:7  pub const Route`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    pub identity: String,
    pub dir: Option<String>,
    pub root: Option<String>,
    pub needs_build: bool,
}

/// Upstream: `pack_route.zig:19  pub fn plan`.
///
/// # Errors
/// As [`plan_for`].
pub fn plan(
    model: &str,
    supplied: Option<&str>,
    home: &str,
) -> Result<Route, pack_cache::Error> {
    plan_for(model, supplied, home, true)
}

/// Upstream: `pack_route.zig:23  pub fn planFor`.
///
/// # Errors
/// [`pack_cache::Error`] or the pack source checks.
pub fn plan_for(
    model: &str,
    supplied: Option<&str>,
    home: &str,
    has_mtp: bool,
) -> Result<Route, pack_cache::Error> {
    let identity = pack_io::source_identity_v5(model).map_err(pack_cache::Error::Pack)?;
    if let Some(dir) = supplied {
        let path = format!("{dir}/pack.safetensors");
        pack_io::check_identity_path(&path, &identity, model)
            .map_err(pack_cache::Error::Pack)?;
        return Ok(Route {
            identity,
            dir: Some(dir.to_string()),
            root: None,
            needs_build: false,
        });
    }
    let root = pack_cache::default_root(home)?;
    let found = pack_cache::lookup_for(model, &root, &identity, has_mtp)?;
    Ok(Route {
        identity,
        needs_build: found.is_none(),
        dir: found,
        root: Some(root),
    })
}
