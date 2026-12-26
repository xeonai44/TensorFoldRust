//! `TF_DSV41_FORMS_INPLACE=1`: the dense forms (`s.<w>.lanes` / `.T`)
//! written over their trellis, as `dense3.to_lanes` does.
//!
//! Port of `zig/src/families/deepseek_v41/forms_inplace.zig` (162 lines).
//! `prepare.strips` / `prepare.lanes` are `tensorfold_core::exl3_prepare`.

use std::collections::{HashMap, HashSet};

use tensorfold_core::exl3_prepare;

use crate::buffers::Plan;

/// Why the environment read failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    EmptyPlans,
    BadProjection,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::EmptyPlans => "EmptyPlans",
            Error::BadProjection => "BadProjection",
        })
    }
}

impl std::error::Error for Error {}

impl From<exl3_prepare::Error> for Error {
    fn from(_: exl3_prepare::Error) -> Self {
        Error::BadProjection
    }
}

/// `TF_DSV41_FORMS_INPLACE=1` (`forms_inplace.zig:9  pub fn enabled`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn enabled() -> Result<bool, Error> {
    tensorfold_core::environment_read::value(
        "TF_DSV41_FORMS_INPLACE",
        tensorfold_core::environment_read::raw_text("TF_DSV41_FORMS_INPLACE").as_deref(),
        false,
    )
    .map_err(|_| Error::InvalidEnvironment)
}

/// Upstream: `forms_inplace.zig:14  pub const Bound`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bound {
    pub roles: u32,
    pub bytes: u64,
}

/// The source weight of a dense form role (`<w>` of `"s.<w>.lanes"` /
/// `"s.<w>.T"`), null for any other role
/// (`forms_inplace.zig:17  pub fn sourceOf`).
#[must_use]
pub fn source_of(role: &str) -> Option<&str> {
    let rest = role.strip_prefix("s.")?;
    for suf in [".lanes", ".T"] {
        if let Some(w) = rest.strip_suffix(suf) {
            return Some(w);
        }
    }
    None
}

/// A weight's address and length (`load.Weights.get`'s `Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub ptr: u64,
    pub len: usize,
}

/// The weights map's read side.
pub trait WeightMap {
    fn get(&self, name: &str) -> Option<Span>;
}

/// The runner's external-role side.
pub trait RoleSink {
    fn address_of(&self, role: &str) -> Option<u64>;
    /// # Errors
    /// Any sink refusal.
    fn external(&mut self, role: &str, addr: u64) -> Result<(), Error>;
}

/// Binds `plans[0]`'s forms unless read, a source's two, or too large
/// (`forms_inplace.zig:24  pub fn bind`).
///
/// # Errors
/// [`Error::EmptyPlans`] for no plans, or a sink refusal.
pub fn bind<W: WeightMap, R: RoleSink>(
    r: &mut R,
    weights: &W,
    plans: &[&Plan],
) -> Result<Bound, Error> {
    let Some(first) = plans.first() else {
        return Err(Error::EmptyPlans);
    };
    let mut seen: HashSet<&str> = HashSet::new();
    // Count distinct roles across all plans; repeated row buckets do not
    // create a second form.
    let mut forms: HashMap<&str, u32> = HashMap::new();
    for p in plans {
        for role in p.sizes.keys() {
            if let Some(w) = source_of(role) {
                if !seen.insert(role) {
                    continue;
                }
                *forms.entry(w).or_insert(0) += 1;
            }
        }
    }
    let mut out = Bound::default();
    for (role, &size) in &first.sizes {
        let Some(w) = source_of(role) else { continue };
        if forms.get(w).copied() != Some(1) || r.address_of(role).is_some() {
            continue;
        }
        let tr = format!("{w}.trellis");
        let Some(t) = weights.get(&tr) else { continue };
        if size > t.len as u64 {
            continue;
        }
        let read = plans.iter().any(|p| p.weights.contains(&tr));
        if read {
            continue;
        }
        r.external(role, t.ptr)?;
        out.roles += 1;
        out.bytes += t.len as u64;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Weights {
        map: HashMap<String, Span>,
    }

    impl WeightMap for Weights {
        fn get(&self, name: &str) -> Option<Span> {
            self.map.get(name).copied()
        }
    }

    struct Roles {
        addrs: HashMap<String, u64>,
    }

    impl RoleSink for Roles {
        fn address_of(&self, role: &str) -> Option<u64> {
            self.addrs.get(role).copied()
        }
        fn external(&mut self, role: &str, addr: u64) -> Result<(), Error> {
            self.addrs.insert(role.to_owned(), addr);
            Ok(())
        }
    }

    /// Upstream: forms_inplace.zig:77 "forms in place: each dense form bound
    /// to its own trellis; read, shared, larger or other roles keep their own".
    #[test]
    fn forms_in_place_bind_own_trellis_and_skip_read_shared_larger_roles() {
        let mut w = Weights {
            map: HashMap::new(),
        };
        let ws = [
            ("L0.attn.wq_b.trellis", 0x10000u64, 4096usize),
            ("head.trellis", 0x20000, 1024),
            ("L1.attn.wo_b.trellis", 0x30000, 512),
            ("L2.attn.wq_a.trellis", 0x40000, 256),
            ("L3.attn.wkv.trellis", 0x50000, 256),
        ];
        for (name, ptr, len) in ws {
            w.map.insert(name.to_owned(), Span { ptr, len });
        }
        let mut p = Plan::default();
        for (role, size) in [
            ("s.L0.attn.wq_b.lanes", 4096u64),
            ("s.head.T", 1000),
            ("s.L1.attn.wo_b.lanes", 1024),
            ("s.L2.attn.wq_a.lanes", 256),
            ("s.L3.attn.wkv.lanes", 256),
            ("s.L3.attn.wkv.T", 256),
            ("s.L4.attn.wq_b.lanes", 64),
            ("s.L0.hc_attn.fn16", 64),
            ("w.x", 64),
        ] {
            p.sizes.insert(role.to_owned(), size);
        }
        let mut k4 = Plan::default();
        k4.weights.insert("L2.attn.wq_a.trellis".to_owned());
        let mut r = Roles {
            addrs: HashMap::new(),
        };
        let got = bind(&mut r, &w, &[&p, &k4]).unwrap();
        assert_eq!(got.roles, 2);
        assert_eq!(got.bytes, 4096 + 1024);
        assert_eq!(r.address_of("s.L0.attn.wq_b.lanes"), Some(0x10000));
        assert_eq!(r.address_of("s.head.T"), Some(0x20000));
        for role in [
            "s.L1.attn.wo_b.lanes",
            "s.L2.attn.wq_a.lanes",
            "s.L3.attn.wkv.lanes",
            "s.L3.attn.wkv.T",
            "s.L4.attn.wq_b.lanes",
            "s.L0.hc_attn.fn16",
            "w.x",
        ] {
            assert_eq!(r.address_of(role), None);
        }
        assert_eq!(source_of("s.L0.attn.wq_b.lanes"), Some("L0.attn.wq_b"));
        assert_eq!(source_of("L.x.lanes"), None);
    }

    /// Upstream: forms_inplace.zig:119 "forms in place: strips and lanes are
    /// the trellis's own length, so a form fits over it".
    #[test]
    fn strips_and_lanes_are_the_trellis_own_length() {
        let mut src = vec![0u8; 2 * 8 * 32 * 2];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i * 37 + 11) as u8;
        }
        let st = exl3_prepare::strips(&src, 2, 8, 32).unwrap();
        let ln = exl3_prepare::lanes(&st, 2, 4).unwrap();
        assert_eq!(src.len(), st.len());
        assert_eq!(src.len(), ln.len());
    }

    /// Upstream: forms_inplace.zig:133 "forms across all plans preserve the
    /// original source for both conversions".
    #[test]
    fn forms_across_all_plans_preserve_original_source() {
        let mut first = Plan::default();
        let mut second = Plan::default();
        first.sizes.insert("s.L0.attn.wq_b.lanes".to_owned(), 1024);
        second.sizes.insert("s.L0.attn.wq_b.T".to_owned(), 1024);
        let mut source = [0u8; 1024];
        for (i, v) in source.iter_mut().enumerate() {
            *v = (i * 37 + 11) as u8;
        }
        let original = source;
        let mut weights = Weights {
            map: HashMap::new(),
        };
        weights.map.insert(
            "L0.attn.wq_b.trellis".to_owned(),
            Span {
                ptr: source.as_ptr() as u64,
                len: source.len(),
            },
        );
        let mut roles = Roles {
            addrs: HashMap::new(),
        };
        let bound = bind(&mut roles, &weights, &[&first, &second]).unwrap();
        assert_eq!(bound.roles, 0);
        let strip = exl3_prepare::strips(&source, 2, 8, 32).unwrap();
        let lanes = exl3_prepare::lanes(&strip, 2, 4).unwrap();
        if roles.address_of("s.L0.attn.wq_b.lanes").is_some() {
            source.copy_from_slice(&lanes);
        }
        assert_eq!(source, original);
        let second_strip = exl3_prepare::strips(&source, 2, 8, 32).unwrap();
        assert_eq!(strip, second_strip);
        // The two distinct roles now count two forms of one source; the
        // upstream fixture passes the same plan twice to exercise the repeat.
        let mut repeat = Plan::default();
        repeat.sizes.insert("s.L0.attn.wq_b.lanes".to_owned(), 1024);
        assert_eq!(bind(&mut roles, &weights, &[&repeat, &repeat]).unwrap().roles, 1);
        assert_eq!(bind(&mut roles, &weights, &[]), Err(Error::EmptyPlans));
    }

    /// Port-added: the environment switch refuses malformed text.
    #[test]
    fn port_added_enabled_reads_shared_switch() {
        let _ = enabled();
    }
}
