//! Direct buffer fields share one inventory for initial enrollment and
//! paired lifetime callbacks.
//!
//! Port of `zig/src/metal/resident_fields.zig` (37 lines). Comptime field
//! reflection becomes a trait each owner implements; there is no walk yet
//! because a `Buffer` needs a live Metal device and no owner is ported.

use crate::device::Buffer;
use crate::residency::Follow;

/// A struct whose direct buffer fields enroll in a residency set.
///
/// Upstream: `resident_fields.zig:4  pub fn Fields(comptime Metal: type)`.
pub trait Fields {
    /// Appends every direct buffer field (a `Buffer`, an array of them, or an
    /// optional one).
    fn append(&self, list: &mut Vec<Buffer>);

    /// Joins or leaves every direct buffer field.
    fn apply(&self, hook: &mut dyn Follow, joining: bool);
}

/// Joins or leaves one buffer.
///
/// Upstream: `resident_fields.zig:32  pub fn one`.
pub fn one(buffer: &Buffer, hook: &mut dyn Follow, joining: bool) {
    if joining {
        hook.join(buffer);
    } else {
        hook.leave(buffer);
    }
}
