//! Optional bounded resume credit for the RAM snapshot store; default
//! eviction remains main's order.
//!
//! Port of `zig/src/core/prompt_cache_decay.zig` (56 lines). The store's
//! entries are values keyed by id, so the entry-taking hooks take that id.

use crate::prompt_cache::{Entry, Snapshots, Store};
use crate::prompt_cache_policy;

/// Upstream: `prompt_cache_decay.zig:5  pub const Policy`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    #[default]
    Main,
    DecayedResume,
}

/// A resume's carried credit to the next kept state on the same prefix.
///
/// Upstream: `prompt_cache_decay.zig:6  pub const Credit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Credit {
    pub key: u64,
    pub n: usize,
    pub at: u32,
    /// Bounded to 0..=2 like upstream's `u2`.
    pub resumes: u8,
}

/// Upstream: `prompt_cache_decay.zig:8  pub fn fromText`.
#[must_use]
pub fn from_text(raw: Option<&str>) -> Policy {
    if raw.unwrap_or("") == "decayed_resume" {
        Policy::DecayedResume
    } else {
        Policy::Main
    }
}

/// The switch as the profile registry resolves it (`TF_CACHE_EVICT`).
///
/// Upstream: `prompt_cache_decay.zig:12  pub fn fromEnv`.
#[must_use]
pub fn from_env() -> Policy {
    use tensorfold_core::profile::{self, Switch};
    from_text(profile::get(Switch::TfCacheEvict).as_deref())
}

/// Upstream: `prompt_cache_decay.zig:16  pub fn resumed`.
pub fn resumed<F: Snapshots>(s: &mut Store<F>, id: u64) {
    if s.eviction != Policy::DecayedResume {
        return;
    }
    let Some(i) = s.entries.iter().position(|e| e.id == id) else {
        return;
    };
    let (shared, key, n, at, resumes) = {
        let e = &mut s.entries[i];
        e.resume_credit = e.resume_credit.saturating_add(1).min(2);
        (
            e.shared,
            Store::<F>::shared_key(&e.tokens),
            e.tokens.len(),
            e.at,
            e.resume_credit,
        )
    };
    s.resume_carry = if shared {
        Credit::default()
    } else {
        Credit { key, n, at, resumes }
    };
}

/// Upstream: `prompt_cache_decay.zig:22  pub fn kept`.
pub fn kept<F: Snapshots>(s: &mut Store<F>, id: u64, prompt: &[u32]) {
    if s.eviction != Policy::DecayedResume {
        return;
    }
    let carry = s.resume_carry;
    let Some(i) = s.entries.iter().position(|e| e.id == id) else {
        return;
    };
    let e = &mut s.entries[i];
    if e.shared {
        return;
    }
    if carry.resumes > 0
        && e.at >= carry.at
        && prompt.len() >= carry.n
        && Store::<F>::shared_key(&prompt[..carry.n]) == carry.key
    {
        e.resume_credit = e.resume_credit.max(carry.resumes);
    }
}

/// Upstream: `prompt_cache_decay.zig:30  fn rewind`.
fn is_rewind<F: Snapshots>(s: &Store<F>, e: &Entry, prompt: &[u32]) -> bool {
    !e.expired
        && e.at == s.active_rewind_at
        && e.tokens.len() <= prompt.len()
        && e.tokens[..] == prompt[..e.tokens.len()]
}

/// Upstream: `prompt_cache_decay.zig:34  fn age`.
fn age<F: Snapshots>(s: &Store<F>, e: &Entry) -> u64 {
    s.clock
        .saturating_sub(e.used)
        .saturating_sub(8 * u64::from(e.resume_credit))
}

/// The decayed-resume order over the entries, starting from main's `native`
/// victim. Upstream: `prompt_cache_decay.zig:38  pub fn victim`.
pub fn victim<F: Snapshots>(
    s: &Store<F>,
    skip: Option<u64>,
    prompt: &[u32],
    born: u32,
    own_only: bool,
    native: usize,
) -> usize {
    if prompt_cache_policy::redundant(s, &s.entries[native], prompt, born) {
        return native;
    }
    let mut best = native;
    for (i, e) in s.entries.iter().enumerate() {
        if e.borrowers > 0 || Some(e.id) == skip {
            continue;
        }
        if let Some(guard) = s.reservation_guard.as_ref()
            && guard.protects(s, e)
        {
            continue;
        }
        if own_only && !prompt_cache_policy::own(e, skip, prompt) {
            continue;
        }
        let old = &s.entries[best];
        let er = is_rewind(s, e, prompt);
        let br = is_rewind(s, old, prompt);
        if er != br {
            if !er {
                best = i;
            }
        } else if age(s, e) > age(s, old)
            || (age(s, e) == age(s, old) && e.used < old.used)
        {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    //! The port adds these walks: upstream has no dedicated decay test file;
    //! the hooks, bounded credit and victim order mirror
    //! `prompt_cache_decay.zig` line for line.

    use super::*;
    use crate::prompt_cache::{Plan, Rules};
    use crate::prompt_cache_fake::Fake;

    fn store(rules: Rules, budget: u64, policy: Policy) -> (Fake, Store<Fake>) {
        let fake = Fake::default();
        let mut s = Store::new(fake.clone(), rules, budget);
        s.eviction = policy;
        (fake, s)
    }

    fn keep_born(
        f: &Fake,
        s: &mut Store<Fake>,
        prompt: &[u32],
        born: u32,
        at: u32,
    ) -> u64 {
        let mut f = f.clone();
        let plan = Plan { from: 0, marks: Vec::new(), ..Plan::default() };
        f.pass(s, &prompt[..at as usize], &plan);
        assert!(s.keep_born(prompt, born, at, std::ptr::null_mut(), &[], &[]));
        s.entries()
            .iter()
            .find(|e| e.at == at)
            .map(|e| e.id)
            .expect("the kept entry")
    }

    /// The port adds this walk: `fromText` accepts only exact `decayed_resume`.
    #[test]
    fn from_text_accepts_only_the_exact_mode_word() {
        assert_eq!(from_text(None), Policy::Main);
        assert_eq!(from_text(Some("")), Policy::Main);
        assert_eq!(from_text(Some("main")), Policy::Main);
        assert_eq!(from_text(Some("decayed_resume")), Policy::DecayedResume);
        assert_eq!(from_text(Some("DECAYED_RESUME")), Policy::Main);
        assert_eq!(from_text(Some("decayed")), Policy::Main);
    }

    /// The port adds this walk: a resume credits at most 2, carried to the
    /// next keep on the same prefix; a shared state carries nothing.
    #[test]
    fn resume_credit_is_bounded_and_carried_to_the_next_keep() {
        let prompt: Vec<u32> = (1..=16).collect();
        let (f, mut s) = store(
            Rules { lookahead: 1, min_prompt: 0, min_gap: 0, ..Rules::default() },
            1 << 20,
            Policy::DecayedResume,
        );
        let id = keep_born(&f, &mut s, &prompt, 10, 10);
        for _ in 0..3 {
            s.resumed(id, &prompt, true);
        }
        assert_eq!(s.entry(id).resume_credit, 2);
        let carry = s.resume_carry;
        assert_eq!(carry.n, 11);
        assert_eq!(carry.at, 10);
        assert_eq!(carry.resumes, 2);
        assert_eq!(carry.key, Store::<Fake>::shared_key(&prompt[..11]));
        // The next state on the same prefix inherits the carried credit.
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 14;
            inner.sum = 1;
        }
        assert!(s.keep_born(&prompt, 16, 14, std::ptr::null_mut(), &[], &[]));
        let longer = s.entries().iter().find(|e| e.at == 14).expect("the longer state");
        assert_eq!(longer.resume_credit, 2);
        // Shared entries neither carry nor receive credit.
        s.resume_carry = Credit::default();
        let shared_id = s.entries()[0].id;
        s.entries[0].shared = true;
        s.resumed(shared_id, &prompt, true);
        assert_eq!(s.entry(shared_id).resume_credit, 2);
        assert_eq!(s.resume_carry, Credit::default());
        s.resume_carry = carry;
        let before = s.entry(shared_id).resume_credit;
        kept(&mut s, shared_id, &prompt);
        assert_eq!(s.entry(shared_id).resume_credit, before);
    }

    /// The port adds this walk: decayed_resume keeps a credited state longer
    /// by 8 clock ticks per credit, then falls back to main's order on ties;
    /// `Policy::Main` never uses the decayed selector.
    #[test]
    fn victim_order_prefers_older_and_less_credited_states_and_main_stays_native() {
        let prompt: Vec<u32> = (1..=30).collect();
        let (f, mut s) = store(
            Rules { lookahead: 1, min_prompt: 0, min_gap: 0, ..Rules::default() },
            1 << 20,
            Policy::DecayedResume,
        );
        // Three unrelated prefixes, kept oldest first (used 1, 2, 3).
        let a: Vec<u32> = (100..112).collect();
        let b: Vec<u32> = (200..212).collect();
        let c: Vec<u32> = (300..312).collect();
        for words in [&a, &b, &c] {
            f.0.borrow_mut().at = 7;
            assert!(s.keep_born(words, 12, 7, std::ptr::null_mut(), &[], &[]));
        }
        // Native main victim is the oldest (a).
        let native = crate::prompt_cache_policy::victim_main(&s, None, &prompt, 30).unwrap();
        assert_eq!(s.entries()[native].tokens[0], 100);
        // Credit a: age drops by 8 per credit; b becomes the oldest by age.
        s.entries[native].resume_credit = 2;
        s.clock = 20;
        let picked = victim(&s, None, &prompt, 30, false, native);
        assert_eq!(s.entries()[picked].tokens[0], 200);
        // Without its credit, a is oldest again (age 19 vs 18).
        s.entries[native].resume_credit = 0;
        let picked = victim(&s, None, &prompt, 30, false, native);
        assert_eq!(s.entries()[picked].tokens[0], 100);
        // Main mode ignores the decayed selector entirely.
        s.eviction = Policy::Main;
        assert_eq!(crate::prompt_cache_policy::victim_but(&s, None, &prompt, 30), Some(native));
    }
}
