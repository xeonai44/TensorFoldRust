//! Choose one LRU victim set only when it can satisfy both disk floors
//! and the learned-store cap.
//!
//! Port of `zig/src/core/learned_plan.zig` (45 lines).

/// One evictable entry's account (upstream learned_plan.zig:3 Candidate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub key: u64,
    pub local: u64,
    pub peer: u64,
    pub cap: u64,
    pub used: u64,
}

/// What the selection must free (upstream learned_plan.zig:4 Need).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Need {
    pub local: u64,
    pub peer: u64,
    pub cap: u64,
}

fn fits(have: Need, need: Need) -> bool {
    have.local >= need.local && have.peer >= need.peer && have.cap >= need.cap
}

/// The LRU-ordered victims that satisfy every floor, or None when the whole
/// set cannot (upstream learned_plan.zig:9 choose).
pub fn choose(candidates: &[Candidate], need: Need) -> Option<Vec<u64>> {
    let mut total = Need::default();
    for c in candidates {
        total.local = total.local.saturating_add(c.local);
        total.peer = total.peer.saturating_add(c.peer);
        total.cap = total.cap.saturating_add(c.cap);
    }
    if !fits(total, need) {
        return None;
    }
    let mut ordered = candidates.to_vec();
    ordered.sort_by(|x, y| x.used.cmp(&y.used).then(x.key.cmp(&y.key)));
    let mut victims = Vec::new();
    let mut have = Need::default();
    for c in ordered {
        if fits(have, need) {
            break;
        }
        victims.push(c.key);
        have.local = have.local.saturating_add(c.local);
        have.peer = have.peer.saturating_add(c.peer);
        have.cap = have.cap.saturating_add(c.cap);
    }
    Some(victims)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_ranks_use_one_victim_set_and_an_impossible_shortfall_deletes_nothing() {
        // upstream learned_plan.zig:37's test
        let items = [
            Candidate { key: 1, local: 10, peer: 5, cap: 10, used: 1 },
            Candidate { key: 2, local: 10, peer: 25, cap: 10, used: 2 },
            Candidate { key: 3, local: 50, peer: 0, cap: 50, used: 3 },
        ];
        let selected = choose(&items, Need { local: 20, peer: 30, cap: 0 }).expect("a plan");
        assert_eq!(selected, [1, 2]);
        assert!(choose(&items, Need { local: 1, peer: 31, cap: 0 }).is_none());
        let empty = choose(&items, Need::default()).expect("a plan");
        assert_eq!(empty.len(), 0);
    }
}
