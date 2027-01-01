//! Host role-address table and 16-byte alignment validation from
//! `zig/src/families/deepseek_v41/run.zig`.
//!
//! Upstream `Runner` (`run.zig:55`) owns a `StringHashMapUnmanaged(u64)` of
//! role -> device address. The host-portable pieces are `external`
//! (`run.zig:126`), `externals` (`run.zig:140`), `forget` (`run.zig:166`) and
//! `addressOf` (`run.zig:186`). `bind` (`run.zig:175`, device buffer
//! allocation), `tensorAddr` (`run.zig:192`, weight table/device addresses),
//! the executor and all CUDA/Triton launches stay with the device runtime.
//!
//! Labelled adaptations:
//! - `std.StringHashMapUnmanaged` becomes `std::collections::HashMap<String,
//!   u64>`; allocation failure is infallible here, so `external`/`externals`
//!   only report [`Error::MisalignedRole`].
//! - Upstream logs the misaligned base with `std.log.scoped(.dsv41).err`; the
//!   host port returns the error without a log sink.
//! - `External` borrows its role text (`&'a str`) while the map stores an
//!   owned copy, matching upstream's duplicate-into-map behaviour.

use std::collections::HashMap;

/// The alignment Triton specializes pointers on (`run.zig:128`): every
/// external base must be a multiple of 16 bytes.
pub const ROLE_ALIGN: u64 = 16;

/// `Runner`'s refusals for external bindings (`run.zig:130`, `:148`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MisalignedRole,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::MisalignedRole => "MisalignedRole",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// One external binding (`run.zig:140  pub const External`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct External<'a> {
    pub role: &'a str,
    pub addr: u64,
}

/// The host half of `Runner`: role -> device address
/// (`run.zig:62  addrs`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoleMap {
    addrs: HashMap<String, u64>,
}

impl RoleMap {
    #[must_use]
    pub fn new() -> RoleMap {
        RoleMap::default()
    }

    /// Binds one persistent role whose memory another owner holds
    /// (`run.zig:126  pub fn external`).
    ///
    /// Existing roles take the new address in place; a misaligned base is
    /// refused by name before the map is touched.
    ///
    /// # Errors
    /// [`Error::MisalignedRole`] when `addr % 16 != 0`.
    pub fn external(&mut self, role: &str, addr: u64) -> Result<(), Error> {
        if addr % ROLE_ALIGN != 0 {
            return Err(Error::MisalignedRole);
        }
        self.addrs.insert(role.to_owned(), addr);
        Ok(())
    }

    /// Binds several external roles at once (`run.zig:140  pub fn
    /// externals`).
    ///
    /// The whole batch is validated before any address is published: a
    /// misaligned binding anywhere leaves every existing and new role
    /// untouched. Roles already present are updated; the last duplicate in
    /// the batch wins.
    ///
    /// # Errors
    /// [`Error::MisalignedRole`] when any binding is not 16-byte aligned.
    pub fn externals(&mut self, bindings: &[External<'_>]) -> Result<(), Error> {
        if bindings.iter().any(|b| b.addr % ROLE_ALIGN != 0) {
            return Err(Error::MisalignedRole);
        }
        for b in bindings {
            self.addrs.insert(b.role.to_owned(), b.addr);
        }
        Ok(())
    }

    /// Drops an external role's address; a later use fails as `Unbound`
    /// (`run.zig:166  pub fn forget`).
    pub fn forget(&mut self, role: &str) {
        self.addrs.remove(role);
    }

    /// A role's device address (`run.zig:186  pub fn addressOf`).
    #[must_use]
    pub fn address_of(&self, role: &str) -> Option<u64> {
        self.addrs.get(role).copied()
    }

    /// Number of bound roles (host inspection helper).
    #[must_use]
    pub fn len(&self) -> usize {
        self.addrs.len()
    }

    /// Whether no role is bound.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.addrs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added host walk for `run.zig:126 external`: the 16-byte base
    /// rule, in-place rebinding, and no mutation on refusal.
    #[test]
    fn external_requires_sixteen_byte_alignment_and_rebinds_in_place() {
        let mut r = RoleMap::new();
        assert!(r.is_empty());
        assert_eq!(r.address_of("s.L0.swa.s"), None);
        assert_eq!(r.external("s.L0.swa.s", 0), Ok(()));
        assert_eq!(r.address_of("s.L0.swa.s"), Some(0));
        assert_eq!(r.external("s.L0.swa.s", 0x1000), Ok(()));
        assert_eq!(r.address_of("s.L0.swa.s"), Some(0x1000));
        assert_eq!(r.len(), 1);
        for bad in [1u64, 8, 15, 0x1001, 17] {
            assert_eq!(r.external("s.L0.swa.s", bad), Err(Error::MisalignedRole));
            assert_eq!(r.address_of("s.L0.swa.s"), Some(0x1000));
            assert_eq!(r.external("w.new", bad), Err(Error::MisalignedRole));
            assert_eq!(r.address_of("w.new"), None);
        }
        assert_eq!(r.external("w.new", 16), Ok(()));
        assert_eq!(r.address_of("w.new"), Some(16));
        assert_eq!(r.len(), 2);
    }

    /// Port-added host walk for `run.zig:140 externals`: the whole batch is
    /// checked before publication, existing roles update and new roles add.
    #[test]
    fn externals_validates_the_whole_batch_before_publishing() {
        let mut r = RoleMap::new();
        r.external("s.keep", 0x100).unwrap();
        let ok = [
            External {
                role: "s.keep",
                addr: 0x200,
            },
            External {
                role: "s.add",
                addr: 0x300,
            },
            External {
                role: "w.add",
                addr: 16,
            },
        ];
        assert_eq!(r.externals(&ok), Ok(()));
        assert_eq!(r.address_of("s.keep"), Some(0x200));
        assert_eq!(r.address_of("s.add"), Some(0x300));
        assert_eq!(r.address_of("w.add"), Some(16));
        assert_eq!(r.len(), 3);

        // A later misaligned entry refuses the batch atomically.
        let bad = [
            External {
                role: "s.keep",
                addr: 0x900,
            },
            External {
                role: "s.never",
                addr: 0x500,
            },
            External {
                role: "w.bad",
                addr: 0x308,
            },
        ];
        assert_eq!(r.externals(&bad), Err(Error::MisalignedRole));
        assert_eq!(r.address_of("s.keep"), Some(0x200));
        assert_eq!(r.address_of("s.never"), None);
        assert_eq!(r.address_of("w.bad"), None);
        assert_eq!(r.len(), 3);

        // Empty batch and duplicate roles: last binding wins.
        assert_eq!(r.externals(&[]), Ok(()));
        let dup = [
            External {
                role: "s.dup",
                addr: 0x40,
            },
            External {
                role: "s.dup",
                addr: 0x80,
            },
        ];
        assert_eq!(r.externals(&dup), Ok(()));
        assert_eq!(r.address_of("s.dup"), Some(0x80));
    }

    /// Port-added host walk for `run.zig:166 forget` and `:186 addressOf`.
    #[test]
    fn forget_removes_only_the_named_role_and_is_idempotent() {
        let mut r = RoleMap::new();
        r.externals(&[
            External {
                role: "s.a",
                addr: 0x10,
            },
            External {
                role: "s.b",
                addr: 0x20,
            },
        ])
        .unwrap();
        r.forget("s.a");
        assert_eq!(r.address_of("s.a"), None);
        assert_eq!(r.address_of("s.b"), Some(0x20));
        r.forget("s.a");
        r.forget("missing");
        assert_eq!(r.len(), 1);
        assert_eq!(r.address_of("s.b"), Some(0x20));
    }
}
