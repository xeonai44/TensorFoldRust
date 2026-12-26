//! `TF_DSV41_EX_STACKS=1`: routed and shared expert `suh` / `svh` uploaded
//! back to back, so the forms' stacks are views.
//!
//! Port of `zig/src/families/deepseek_v41/ex_stacks.zig` (184 lines) except
//! the allocation-failure walk (`paired list repeated growth releases earlier
//! storage on OOM and retries`), which has no safe-Rust equivalent; the
//! growth path is covered by the 160-name pair list in a port-added test.

use std::collections::HashMap;

use crate::buffers::Plan;

/// Why binding or environment reading failed (upstream's error sets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

/// `TF_DSV41_EX_STACKS=1` (`ex_stacks.zig:7  pub fn enabled`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed value.
pub fn enabled() -> Result<bool, Error> {
    tensorfold_core::environment_read::value(
        "TF_DSV41_EX_STACKS",
        tensorfold_core::environment_read::raw_text("TF_DSV41_EX_STACKS").as_deref(),
        false,
    )
    .map_err(|_| Error::InvalidEnvironment)
}

/// The shared expert's tensor for a routed `suh` / `svh`
/// (`"L3.moe.w1.suh"` -> `"L3.moe.shared.0.w1.suh"`), else null
/// (`ex_stacks.zig:13  pub fn sharedOf`).
#[must_use]
pub fn shared_of(name: &str) -> Option<String> {
    let at = name.find(".moe.w")?;
    let rest = &name[at + ".moe.".len()..];
    let b = rest.as_bytes();
    if b.len() != "w1.suh".len() || !(b'1'..=b'3').contains(&b[1]) {
        return None;
    }
    if !rest.ends_with(".suh") && !rest.ends_with(".svh") {
        return None;
    }
    Some(format!("{}.moe.shared.0.{rest}", &name[..at]))
}

/// The routed weight starting a stack role (`"s.L3.ex.suh_g"` ->
/// `"L3.moe.w1.suh"`; g w1, u w3, d w2), else null
/// (`ex_stacks.zig:23  pub fn stackWeight`).
#[must_use]
pub fn stack_weight(role: &str) -> Option<String> {
    if !role.starts_with("s.L") {
        return None;
    }
    let ex = role.find(".ex.")?;
    let what = &role[ex + 4..];
    let b = what.as_bytes();
    if b.len() != 5 || b[3] != b'_' {
        return None;
    }
    let kind = &what[0..3];
    if kind != "suh" && kind != "svh" {
        return None;
    }
    let w = match b[4] {
        b'g' => "w1",
        b'u' => "w3",
        b'd' => "w2",
        _ => return None,
    };
    Some(format!("{}.moe.{w}.{kind}", &role[2..ex]))
}

/// Index pairs (routed, shared) of `names` to upload together: both present
/// and the routed one's length 16-aligned (`ex_stacks.zig:39  pub fn pairs`).
///
/// # Errors
/// [`Error::OutOfMemory`] never in practice (kept for signature parity).
pub fn pairs(
    names: &[&str],
    lens: &[usize],
) -> Result<Vec<[usize; 2]>, Error> {
    let mut at: HashMap<&str, usize> = HashMap::new();
    for (i, &n) in names.iter().enumerate() {
        at.insert(n, i);
    }
    let mut out = Vec::new();
    for (i, &n) in names.iter().enumerate() {
        let Some(s) = shared_of(n) else { continue };
        let Some(&j) = at.get(s.as_str()) else {
            continue;
        };
        if lens[i] % 16 != 0 {
            continue;
        }
        out.push([i, j]);
    }
    Ok(out)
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

/// Upstream: `ex_stacks.zig:53  pub const Bound`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bound {
    pub roles: u32,
    pub bytes: u64,
}

/// Binds `plan`'s stacks to their routed weight where the shared half
/// follows (`ex_stacks.zig:56  pub fn bind`).
///
/// # Errors
/// A sink refusal from [`RoleSink::external`].
pub fn bind<W: WeightMap, R: RoleSink>(
    r: &mut R,
    weights: &W,
    plan: &Plan,
) -> Result<Bound, Error> {
    let mut out = Bound::default();
    for (role, &size) in &plan.sizes {
        let Some(wn) = stack_weight(role) else {
            continue;
        };
        if r.address_of(role).is_some() {
            continue;
        }
        let Some(t) = weights.get(&wn) else { continue };
        let Some(sn) = shared_of(&wn) else { continue };
        let Some(s) = weights.get(&sn) else { continue };
        if s.ptr != t.ptr + t.len as u64 || size > (t.len + s.len) as u64 {
            continue;
        }
        r.external(role, t.ptr)?;
        out.roles += 1;
        out.bytes += (t.len + s.len) as u64;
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

    /// Upstream: ex_stacks.zig:97 "expert stacks: names, pairs, and a stack
    /// bound only where its shared half follows the routed one".
    #[test]
    fn expert_stacks_names_pairs_and_binding() {
        assert_eq!(
            shared_of("L3.moe.w1.suh").as_deref(),
            Some("L3.moe.shared.0.w1.suh")
        );
        assert_eq!(
            shared_of("L40.moe.w2.svh").as_deref(),
            Some("L40.moe.shared.0.w2.svh")
        );
        assert_eq!(shared_of("L3.moe.w1.trellis"), None);
        assert_eq!(shared_of("L3.moe.shared.0.w1.suh"), None);
        assert_eq!(
            stack_weight("s.L3.ex.suh_g").as_deref(),
            Some("L3.moe.w1.suh")
        );
        assert_eq!(
            stack_weight("s.L3.ex.svh_u").as_deref(),
            Some("L3.moe.w3.svh")
        );
        assert_eq!(
            stack_weight("s.L3.ex.suh_d").as_deref(),
            Some("L3.moe.w2.suh")
        );
        assert_eq!(stack_weight("s.L3.ex.tp_g"), None);
        assert_eq!(stack_weight("s.L3.ex.k2_d"), None);
        let names = [
            "L3.moe.shared.0.w1.suh",
            "L3.attn.wq_b.trellis",
            "L3.moe.w1.suh",
            "L3.moe.w2.svh",
            "L3.moe.shared.0.w2.svh",
        ];
        let p = pairs(&names, &[64, 8, 4096, 4090, 64]).unwrap();
        assert_eq!(p, vec![[2, 0]]);
        let mut w = Weights {
            map: HashMap::new(),
        };
        w.map.insert(
            "L3.moe.w1.suh".to_owned(),
            Span {
                ptr: 0x1000,
                len: 4096,
            },
        );
        w.map.insert(
            "L3.moe.shared.0.w1.suh".to_owned(),
            Span {
                ptr: 0x2000,
                len: 64,
            },
        );
        w.map.insert(
            "L3.moe.w3.suh".to_owned(),
            Span {
                ptr: 0x9000,
                len: 4096,
            },
        );
        w.map.insert(
            "L3.moe.shared.0.w3.suh".to_owned(),
            Span {
                ptr: 0x20000,
                len: 64,
            },
        );
        w.map.insert(
            "L3.moe.w2.suh".to_owned(),
            Span {
                ptr: 0x30000,
                len: 4096,
            },
        );
        w.map.insert(
            "L3.moe.shared.0.w2.suh".to_owned(),
            Span {
                ptr: 0x31000,
                len: 64,
            },
        );
        let mut plan = Plan::default();
        plan.sizes.insert("s.L3.ex.suh_g".to_owned(), 4096 + 64);
        plan.sizes.insert("s.L3.ex.suh_u".to_owned(), 4096 + 64);
        plan.sizes.insert("s.L3.ex.suh_d".to_owned(), 4096 + 128);
        plan.sizes.insert("s.L3.ex.tp_g".to_owned(), 64);
        let mut r = Roles {
            addrs: HashMap::new(),
        };
        let got = bind(&mut r, &w, &plan).unwrap();
        assert_eq!(got.roles, 1);
        assert_eq!(r.address_of("s.L3.ex.suh_g"), Some(0x1000));
        assert_eq!(r.address_of("s.L3.ex.suh_u"), None);
        assert_eq!(r.address_of("s.L3.ex.suh_d"), None);
        assert_eq!(r.address_of("s.L3.ex.tp_g"), None);
    }

    /// Port-added: covers the repeated-growth path of `pairs` on 160 names
    /// (the safe-Rust stand-in for upstream's allocation-failure retry walk).
    #[test]
    fn port_added_paired_list_growth_over_160_names() {
        let mut names = Vec::new();
        for i in 0..80 {
            names.push(format!("L{i}.moe.w1.suh"));
            names.push(format!("L{i}.moe.shared.0.w1.suh"));
        }
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let lens = vec![16usize; 160];
        let out = pairs(&refs, &lens).unwrap();
        assert_eq!(out.len(), 80);
        for (i, pair) in out.iter().enumerate() {
            assert_eq!(*pair, [2 * i, 2 * i + 1]);
        }
    }

    /// Port-added: existing role addresses are left untouched.
    #[test]
    fn port_added_bind_skips_bound_roles() {
        let mut w = Weights {
            map: HashMap::new(),
        };
        w.map.insert(
            "L3.moe.w1.suh".to_owned(),
            Span {
                ptr: 0x1000,
                len: 4096,
            },
        );
        w.map.insert(
            "L3.moe.shared.0.w1.suh".to_owned(),
            Span {
                ptr: 0x2000,
                len: 64,
            },
        );
        let mut plan = Plan::default();
        plan.sizes.insert("s.L3.ex.suh_g".to_owned(), 64);
        let mut r = Roles {
            addrs: HashMap::from([("s.L3.ex.suh_g".to_owned(), 0xbeefu64)]),
        };
        let got = bind(&mut r, &w, &plan).unwrap();
        assert_eq!(got.roles, 0);
        assert_eq!(r.address_of("s.L3.ex.suh_g"), Some(0xbeef));
    }
}
