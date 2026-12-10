//! What the open /health names besides the model: the release, the GPU
//! backend and the GPU's own name.
//!
//! Port of `zig/src/server/identity.zig` (16 lines): upstream's comptime
//! engine introspection is the caller's, so the port takes the resolved names.

/// Read once at startup; an empty field is left out of /health, and a test
/// server given none names none (identity.zig:5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Identity<'a> {
    pub version: &'a str,
    pub backend: &'a str,
    pub device: &'a str,
}

/// A binary's identity: its release always, its engine module's first
/// backend, and the GPU `device` picks, if any (identity.zig:8).
pub fn of<'a>(version: &'a str, backends: &[&'a str], device: Option<&'a str>) -> Identity<'a> {
    Identity {
        version,
        backend: backends.first().copied().unwrap_or(""),
        device: device.unwrap_or(""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The release is always named, the backend is the first, and a device only
    /// when one was picked (identity.zig:8).
    #[test]
    fn the_identity_names_the_release_the_first_backend_and_the_device() {
        let bare = of("1.2.3", &[], None);
        assert_eq!(
            bare,
            Identity {
                version: "1.2.3",
                backend: "",
                device: ""
            }
        );
        let full = of("1.2.3", &["metal", "cuda"], Some("Apple M5"));
        assert_eq!(full.backend, "metal");
        assert_eq!(full.device, "Apple M5");
    }
}
