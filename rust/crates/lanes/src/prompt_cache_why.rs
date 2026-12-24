//! Why a prompt resumed no further (#3686): one reason a request, decided
//! after the store chose, reading only.
//!
//! Port of `zig/src/core/prompt_cache_why.zig` (140 lines).

use crate::cache_images::Identity;
use crate::cache_modes::{self, Span};
use crate::prompt_cache::{Entry, Snapshots, Store};
use tensorfold_core::wyhash::Wyhash;

pub use crate::why::{Reason, Why, SLACK};
pub use crate::why::REASONS;

/// The states removed or refused lately, oldest overwritten: a later miss
/// names them instead of `cold`.
///
/// Upstream: `prompt_cache_why.zig:15  pub const Gone`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gone {
    pub recs: [Rec; Gone::SIZE],
    pub next: u8,
}

/// One remembered removal: the key digest, its word count, its position, the
/// two filter tokens and why.
///
/// Upstream: `prompt_cache_why.zig:19  pub const Rec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rec {
    pub key: u64,
    pub n: u32,
    pub at: u32,
    pub last: u32,
    pub mid: u32,
    pub reason: Reason,
}

impl Default for Rec {
    fn default() -> Rec {
        Rec { key: 0, n: 0, at: 0, last: 0, mid: 0, reason: Reason::Cold }
    }
}

impl Default for Gone {
    fn default() -> Gone {
        Gone { recs: [Rec::default(); Gone::SIZE], next: 0 }
    }
}

impl Gone {
    /// The ring's slots.
    pub const SIZE: usize = 64;

    /// `tokens` (a state's, through its lookahead) at `at` went for `reason`;
    /// the same state again only renames it.
    ///
    /// Upstream: `prompt_cache_why.zig:22  pub fn note`.
    pub fn note(&mut self, tokens: &[u32], at: u32, key: u64, reason: Reason) {
        if tokens.is_empty() {
            return;
        }
        for r in &mut self.recs {
            if r.n == tokens.len() as u32 && r.at == at && r.key == key {
                r.reason = reason;
                return;
            }
        }
        self.recs[self.next as usize] = Rec {
            key,
            n: tokens.len() as u32,
            at,
            last: tokens[tokens.len() - 1],
            mid: tokens[tokens.len() / 2],
            reason,
        };
        self.next = ((usize::from(self.next) + 1) % Self::SIZE) as u8;
    }

    /// The deepest record past `from` on `prompt`'s token path; two tokens
    /// filter before any hash.
    ///
    /// Upstream: `prompt_cache_why.zig:33  pub fn match` (named for Rust's
    /// `match`).
    pub fn match_prompt<F: Snapshots>(
        &self,
        s: &Store<F>,
        prompt: &[u32],
        from: u32,
        spans: &[Span],
    ) -> Option<Rec> {
        let mut best: Option<Rec> = None;
        for r in self.recs {
            if r.n == 0
                || r.at <= from
                || r.n as usize > prompt.len()
                || best.is_some_and(|b| r.at <= b.at)
            {
                continue;
            }
            let n = r.n as usize;
            if prompt[n - 1] != r.last
                || prompt[n / 2] != r.mid
                || query_key(s, &prompt[..n], r.at, spans) != r.key
            {
                continue;
            }
            best = Some(r);
        }
        best
    }
}

/// A kept state's key includes every field the exact reuse match reads.
///
/// Upstream: `prompt_cache_why.zig:45  pub fn entryKey`.
pub fn entry_key(e: &Entry) -> u64 {
    namespace_key(&e.tokens, e.at, e.image_frame, e.salt, &e.decode_spans, &e.images)
}

/// The scoped query key uses spans through the state and images through its
/// lookahead tokens.
///
/// Upstream: `prompt_cache_why.zig:50  pub fn queryKey`.
pub fn query_key<F: Snapshots>(
    s: &Store<F>,
    tokens: &[u32],
    at: u32,
    spans: &[Span],
) -> u64 {
    namespace_key(
        tokens,
        at,
        s.image_frame,
        s.salt,
        spans,
        s.image_query.as_deref().unwrap_or(&[]),
    )
}

fn namespace_key(
    tokens: &[u32],
    at: u32,
    frame: u32,
    salt: Option<u64>,
    spans: &[Span],
    pictures: &[Identity],
) -> u64 {
    let mut h = Wyhash::init(u64::from(frame));
    h.update(&[u8::from(salt.is_some())]);
    if let Some(value) = salt {
        h.update(&value.to_ne_bytes());
    }
    for t in tokens {
        h.update(&t.to_ne_bytes());
    }
    let mut count: u32 = 0;
    for span in spans {
        count += u32::from(span[0] < at);
    }
    h.update(&count.to_ne_bytes());
    for span in spans {
        if span[0] < at {
            let clipped: Span = [span[0], span[1].min(at)];
            h.update(&clipped[0].to_ne_bytes());
            h.update(&clipped[1].to_ne_bytes());
        }
    }
    count = 0;
    for i in pictures {
        count += u32::from((i.at as usize) < tokens.len());
    }
    h.update(&count.to_ne_bytes());
    for i in pictures {
        if (i.at as usize) < tokens.len() {
            h.update(&i.at.to_ne_bytes());
            h.update(&i.tokens.to_ne_bytes());
            h.update(&i.gh.to_ne_bytes());
            h.update(&i.gw.to_ne_bytes());
            h.update(&i.hash.to_ne_bytes());
        }
    }
    h.final_()
}

/// A keep that kept nothing at `at`: a later prompt on this path says
/// `not_kept`.
///
/// Upstream: `prompt_cache_why.zig:80  pub fn refused`.
pub fn refused<F: Snapshots>(s: &mut Store<F>, prompt: &[u32], at: u32, spans: &[Span]) {
    let n = at as usize + s.rules().lookahead as usize;
    if at > 0 && n <= prompt.len() {
        let key = query_key(s, &prompt[..n], at, spans);
        s.gone.note(&prompt[..n], at, key, Reason::NotKept);
    }
}

/// Why `prompt` resumes at `e` and no further. Runs after the store chose `e`;
/// reads entries and allocates nothing.
///
/// Upstream: `prompt_cache_why.zig:86  pub fn diagnose`.
pub fn diagnose<F: Snapshots>(
    s: &Store<F>,
    prompt: &[u32],
    starts: &[u32],
    spans: &[Span],
    e: Option<&Entry>,
) -> Why {
    let from: u32 = e.map_or(0, |x| x.at);
    let mut w = Why { reason: Reason::None, shared: from, resumed: from };
    // A deeper state whose tokens match, refused by a reuse check: longest
    // first.
    for id in &s.by_position {
        let k = s.entry(*id);
        if k.at <= from {
            break;
        }
        let m = k.tokens.len().min(prompt.len());
        if k.expired
            || k.salt != s.salt
            || m == 0
            || k.tokens[m - 1] != prompt[m - 1]
            || k.tokens[..m] != prompt[..m]
        {
            continue;
        }
        w.reason = if (k.at as usize) >= prompt.len() || k.tokens.len() > prompt.len() {
            Reason::EndsInside
        } else if !s.usable(k.at, starts) {
            Reason::OffGrid
        } else if !cache_modes::equal(&k.decode_spans, spans, k.at) {
            Reason::RowsChanged
        } else if k.image_frame != s.image_frame {
            Reason::FrameChanged
        } else if !cache_images_equal(
            &k.images,
            s.image_query.as_deref().unwrap_or(&[]),
            k.tokens.len() as u32,
        ) {
            Reason::ImageChanged
        } else {
            continue;
        };
        w.shared = k.at.min(prompt.len() as u32);
        return w;
    }
    let gone = s.gone.match_prompt(s, prompt, from, spans);
    if let Some(r) = gone {
        w.shared = r.at;
    }
    // The kept prompt sharing the most, as the fork rule scans.
    let mut best: Option<&Entry> = None;
    for k in &s.entries {
        let n = w.shared;
        // Cannot share more.
        if k.expired
            || k.salt != s.salt
            || k.last.len() <= n as usize
            || n as usize >= prompt.len()
            || k.last[n as usize] != prompt[n as usize]
        {
            continue;
        }
        let d = k
            .last
            .iter()
            .zip(prompt)
            .position(|(a, b)| a != b)
            .unwrap_or(k.last.len().min(prompt.len())) as u32;
        if d > n {
            w.shared = d;
            best = Some(k);
        }
    }
    if best.is_none() {
        if let Some(r) = gone {
            w.reason = r.reason;
            return w;
        }
    }
    let n = w.shared;
    if n - from < SLACK {
        w.reason = if from > 0 {
            Reason::None
        } else if prompt.len() < s.rules().min_prompt as usize
            || prompt.len() <= s.rules().lookahead as usize
        {
            Reason::TooShort
        } else {
            Reason::Cold
        };
        return w;
    }
    let k = best.expect("best sharing kept prompt");
    if n as usize >= k.last.len() || n as usize >= prompt.len() {
        w.reason = Reason::BetweenMarks;
        return w;
    }
    w.reason = if image_at(s, n) {
        Reason::ImageChanged
    } else if in_reply(s, prompt, n) {
        Reason::ReplyChanged
    } else {
        Reason::PromptChanged
    };
    w
}

/// Whether `kept` is exactly the query identities before `at`.
fn cache_images_equal(kept: &[Identity], images: &[Identity], at: u32) -> bool {
    crate::cache_images::equal_ids(kept, images, at)
}

/// Whether a kept state parts from `prompt` at `n` inside the reply it was
/// born with.
///
/// Upstream: `prompt_cache_why.zig:131  fn inReply`.
fn in_reply<F: Snapshots>(s: &Store<F>, prompt: &[u32], n: u32) -> bool {
    for k in &s.entries {
        if !k.expired
            && k.salt == s.salt
            && k.born <= n
            && n < k.tokens.len() as u32
            && k.tokens[n as usize] != prompt[n as usize]
            && k.tokens[..n as usize] == prompt[..n as usize]
        {
            return true;
        }
    }
    false
}

/// Whether one of the request's images covers token `n`.
///
/// Upstream: `prompt_cache_why.zig:137  fn imageAt`.
fn image_at<F: Snapshots>(s: &Store<F>, n: u32) -> bool {
    for i in s.image_query.as_deref().unwrap_or(&[]) {
        if i.at <= n && n < i.at + i.tokens {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    //! #3686: each reason a lookup gives, on the fake running-sum family;
    //! every pass still equals a fresh one.
    //!
    //! Port of `zig/src/core/prompt_cache_why_test.zig` (323 lines, 16 walks).

    use super::*;
    use crate::prompt_cache::{Plan, Rules, Snapshots, Store};
    use crate::prompt_cache_fake::{fresh, Fake};
    use crate::stream::Image;

    fn words() -> Vec<u32> {
        (1..=100u32).collect()
    }

    fn others() -> Vec<u32> {
        (1..=100u32).map(|i| 1000 + i).collect()
    }

    /// `words` with token `at` changed.
    fn edited(at: usize) -> Vec<u32> {
        let mut w = words();
        w[at] = 999;
        w
    }

    struct Box {
        f: Fake,
        s: Store<Fake>,
    }

    impl Default for Box {
        fn default() -> Box {
            let f = Fake::default();
            Box { s: Store::new(f.clone(), Rules::default(), 1 << 20), f }
        }
    }

    impl Box {
        fn init(&mut self, rules: Rules, budget: u64) {
            self.f = Fake::default();
            self.s = Store::new(self.f.clone(), rules, budget);
        }

        /// A pass standing at `at` of `prompt` keeps its state there
        /// (`spans`: its decoded rows).
        fn keep(&mut self, prompt: &[u32], at: u32, spans: &[Span]) -> bool {
            let _ = self.f.pass(&mut self.s, &prompt[..at as usize], &Plan::default());
            self.s.keep(prompt, at, std::ptr::null_mut(), &[], spans)
        }

        /// `prompt` begun on `starts` and passed: the pass equals a fresh one,
        /// and the plan says why.
        fn begin(&mut self, prompt: &[u32], starts: &[u32]) -> Why {
            let plan = self.s.begin(prompt, 0, &[], starts, std::ptr::null_mut(), &[]);
            assert_eq!(fresh(prompt), self.f.pass(&mut self.s, prompt, &plan));
            assert_eq!(plan.from, plan.why.resumed);
            plan.why
        }
    }

    fn expect_why(reason: Reason, shared: u32, resumed: u32, got: Why) {
        assert_eq!(reason, got.reason);
        assert_eq!(shared, got.shared);
        assert_eq!(resumed, got.resumed);
    }

    fn open() -> Rules {
        Rules { min_prompt: 0, min_gap: 0, ..Rules::default() }
    }

    /// Upstream: `prompt_cache_why_test.zig:66  cold, too_short and bypass`.
    #[test]
    fn prompt_cache_why_cold_too_short_and_bypass() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        expect_why(Reason::Cold, 0, 0, box_.begin(&words, &[]));
        let mut short = Box::default();
        short.init(Rules::default(), 1 << 20); // the default shortest kept prompt, 4096 tokens
        expect_why(Reason::TooShort, 0, 0, short.begin(&words[..50], &[]));
        assert_eq!(Reason::Bypass, Plan::default().why.reason); // no lookup ran
        assert_eq!(Reason::Bypass, crate::prompt_cache::Lookup::default().why.reason);
    }

    /// Upstream: `prompt_cache_why_test.zig:79  none when resumed within SLACK
    /// of everything shared, between_marks past it`.
    #[test]
    fn prompt_cache_why_none_within_slack_between_marks_past_it() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        assert!(box_.keep(&words, 60, &[]));
        // 20 more tokens shared: the generation prompt
        expect_why(Reason::None, 80, 60, box_.begin(&words[..80], &[]));
        let mut far = Box::default();
        far.init(open(), 1 << 20);
        assert!(far.keep(&words, 20, &[]));
        let w = far.begin(&words, &[]);
        expect_why(Reason::BetweenMarks, 100, 20, w);
        assert_eq!(80, w.lost());
    }

    /// Upstream: `prompt_cache_why_test.zig:94  prompt_changed at the edit,
    /// reply_changed inside a reply the engine wrote`.
    #[test]
    fn prompt_cache_why_prompt_changed_and_reply_changed() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        assert!(box_.keep(&words, 20, &[]));
        expect_why(Reason::PromptChanged, 60, 20, box_.begin(&edited(60), &[]));
        let mut reply = Box::default();
        reply.init(open(), 1 << 20);
        assert!(reply.keep(&words, 20, &[]));
        let _ = reply.f.pass(&mut reply.s, &words[..90], &Plan::default());
        // a 50-token prompt and its reply
        assert!(reply.s.keep_born(&words, 50, 90, std::ptr::null_mut(), &[], &[]));
        expect_why(Reason::ReplyChanged, 70, 20, reply.begin(&edited(70), &[]));
    }

    /// Upstream: `prompt_cache_why_test.zig:109  ends_inside, off_grid and
    /// rows_changed name a matching state a reuse check refused`.
    #[test]
    fn prompt_cache_why_ends_inside_off_grid_and_rows_changed() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        assert!(box_.keep(&words, 90, &[]));
        expect_why(Reason::EndsInside, 60, 0, box_.begin(&words[..60], &[]));
        let mut grid = Box::default();
        grid.init(Rules { min_prompt: 0, min_gap: 0, planned: true, ..Rules::default() }, 1 << 20);
        assert!(grid.keep(&words, 48, &[]));
        expect_why(Reason::OffGrid, 48, 0, grid.begin(&words, &[32, 64]));
        let mut rows = Box::default();
        rows.init(open(), 1 << 20);
        // kept with rows 10..20 decoded
        assert!(rows.keep(&words, 60, &[[10, 20]]));
        expect_why(Reason::RowsChanged, 60, 0, rows.begin(&words, &[]));
    }

    /// Upstream: `prompt_cache_why_test.zig:127  frame_changed and
    /// image_changed, by identity and by a re-sized image's tokens`.
    #[test]
    fn prompt_cache_why_frame_changed_and_image_changed() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        let _ = box_.f.pass(&mut box_.s, &words[..60], &Plan::default());
        assert!(box_.s.keep_born_frame(
            &words,
            100,
            60,
            std::ptr::null_mut(),
            &[],
            &[],
            &[],
            42
        ));
        let frame = box_.s.lookup_user_frame(
            &words, 100, 0, 0, 0, &[], &[], &[], &[], 43,
        );
        expect_why(Reason::FrameChanged, 60, 0, frame.why);
        let picture = Image {
            pixels: &[],
            gh: 2,
            gw: 2,
            at: 10,
            tokens: 4,
            content_size: None,
            hash: 7,
        };
        let other = Image { hash: 8, ..picture };
        let mut images = Box::default();
        images.init(open(), 1 << 20);
        let _ = images.f.pass(&mut images.s, &words[..60], &Plan::default());
        assert!(images.s.keep_born_images(
            &words,
            100,
            60,
            std::ptr::null_mut(),
            &[],
            &[],
            &[picture]
        ));
        let swapped = images.s.lookup_user_images(
            &words, 100, 0, 0, 0, &[], &[], &[], &[other],
        );
        expect_why(Reason::ImageChanged, 60, 0, swapped.why);
        let mut resized = Box::default();
        resized.init(open(), 1 << 20);
        let _ = resized.f.pass(&mut resized.s, &words[..20], &Plan::default());
        assert!(resized.s.keep_born_images(
            &words,
            100,
            20,
            std::ptr::null_mut(),
            &[],
            &[],
            &[]
        ));
        let bigger = Image {
            pixels: &[],
            gh: 2,
            gw: 3,
            at: 58,
            tokens: 6,
            content_size: None,
            hash: 9,
        };
        let changed = edited(60);
        let l = resized.s.lookup_user_images(
            &changed, 100, 0, 0, 0, &[], &[], &[], &[bigger],
        );
        // the prompt parts inside the image's rows
        expect_why(Reason::ImageChanged, 60, 20, l.why);
        if let Some(id) = l.entry {
            resized.s.release(id);
        }
    }

    /// Upstream: `prompt_cache_why_test.zig:157  evicted, shed, expired and
    /// cleared states are named, not cold`.
    #[test]
    fn prompt_cache_why_evicted_shed_expired_and_cleared() {
        let mut box_ = Box::default();
        box_.init(open(), 300); // room for one 160-byte state
        let words = words();
        let others = others();
        assert!(box_.keep(&words, 60, &[]));
        assert!(box_.keep(&others, 60, &[])); // evicts it for room
        expect_why(Reason::Evicted, 60, 0, box_.begin(&words, &[]));

        let mut shed = Box::default();
        shed.init(open(), 1 << 20);
        assert!(shed.keep(&words, 60, &[]));
        assert!(crate::prompt_cache_shed::shed(&mut shed.s, 0));
        expect_why(Reason::Shed, 60, 0, shed.begin(&words, &[]));

        let mut gone = Box::default();
        gone.init(open(), 1 << 20);
        assert!(gone.keep(&words, 60, &[]));
        // the backend dropped it
        let target = <Fake as Snapshots>::saved_ptr(&gone.s.entries[0].saved) as usize;
        gone.s.expired_ptr(target);
        expect_why(Reason::Expired, 60, 0, gone.begin(&words, &[]));

        let mut cleared = Box::default();
        cleared.init(open(), 1 << 20);
        assert!(cleared.keep(&words, 60, &[]));
        cleared.s.clear();
        expect_why(Reason::Cleared, 60, 0, cleared.begin(&words, &[]));
    }

    /// Upstream: `prompt_cache_why_test.zig:184  not_kept under memory
    /// pressure and past the budget`.
    #[test]
    fn prompt_cache_why_not_kept_under_pressure_and_budget() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        box_.s.hold = true;
        assert!(!box_.keep(&words, 60, &[]));
        box_.s.hold = false;
        expect_why(Reason::NotKept, 60, 0, box_.begin(&words, &[]));

        let mut small = Box::default();
        small.init(open(), 100); // 160 bytes pass the budget
        assert!(!small.keep(&words, 60, &[]));
        expect_why(Reason::NotKept, 60, 0, small.begin(&words, &[]));
    }

    /// Upstream: `prompt_cache_why_test.zig:199  restore_failed, from the
    /// store's retry and from fewer tokens resumed than planned`.
    #[test]
    fn prompt_cache_why_restore_failed() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        assert!(box_.keep(&words, 60, &[]));
        box_.f.0.borrow_mut().refuse_at = Some(60);
        expect_why(Reason::RestoreFailed, 60, 0, box_.begin(&words, &[]));
        let planned = Why { reason: Reason::None, shared: 62, resumed: 60 };
        // a lane backend that restored nothing
        expect_why(Reason::RestoreFailed, 62, 0, planned.ended(0));
        expect_why(Reason::None, 62, 60, planned.ended(60));
    }

    /// Upstream: `prompt_cache_why_test.zig:211  the ring keeps the newest 64
    /// states in under 3 KiB, and the same state again is renamed`.
    #[test]
    fn prompt_cache_why_ring_keeps_64_and_renames_the_same_state() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        // The Rust port has no custom allocator arguments: the record's size
        // bounds its inline footprint (64 records, no allocation).
        assert!(std::mem::size_of::<Gone>() <= 3 * 1024);
        for i in 0..Gone::SIZE + 1 {
            let tokens = [i as u32 + 1, 7];
            let key = query_key(&box_.s, &tokens, 1, &[]);
            box_.s.gone.note(&tokens, 1, key, Reason::Evicted);
        }
        // the oldest was overwritten
        assert!(box_.s.gone.match_prompt(&box_.s, &[1, 7, 9], 0, &[]).is_none());
        let hit = box_.s.gone.match_prompt(&box_.s, &[65, 7, 9], 0, &[]).unwrap();
        assert_eq!(Reason::Evicted, hit.reason);
        let next = box_.s.gone.next;
        let key = query_key(&box_.s, &[65, 7], 1, &[]);
        box_.s.gone.note(&[65, 7], 1, key, Reason::Shed);
        assert_eq!(next, box_.s.gone.next);
        let hit = box_.s.gone.match_prompt(&box_.s, &[65, 7, 9], 0, &[]).unwrap();
        assert_eq!(Reason::Shed, hit.reason);
        // only states past the resume point
        assert!(box_.s.gone.match_prompt(&box_.s, &[65, 7, 9], 1, &[]).is_none());
    }

    /// Upstream: `prompt_cache_why_test.zig:229  diagnose reads the store and
    /// changes nothing a lookup or eviction reads`.
    #[test]
    fn prompt_cache_why_diagnose_reads_only() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        let others = others();
        assert!(box_.keep(&words, 20, &[]));
        assert!(box_.keep(&words, 90, &[]));
        assert!(box_.keep(&others, 40, &[]));
        let before = (
            box_.s.counts,
            box_.s.held,
            box_.s.clock,
            box_.s.entries.len(),
            box_.s.gone.clone(),
        );
        let used: Vec<u64> = box_.s.entries.iter().map(|e| e.used).collect();
        let changed = edited(30);
        for p in [&words[..60], &changed[..], &words[..], &others[..]] {
            let hit = box_.s.find(p, &[], &[]);
            let _ = diagnose(&box_.s, p, &[], &[], hit.map(|id| box_.s.entry(id)));
        }
        assert_eq!(
            before,
            (
                box_.s.counts,
                box_.s.held,
                box_.s.clock,
                box_.s.entries.len(),
                box_.s.gone.clone(),
            )
        );
        for (e, u) in box_.s.entries.iter().zip(used) {
            assert_eq!(u, e.used);
        }
    }

    /// Upstream: `prompt_cache_why_test.zig:245  an empty prompt remains valid
    /// beside existing states`.
    #[test]
    fn prompt_cache_why_empty_prompt_beside_existing_states() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        assert!(box_.keep(&words, 90, &[]));
        expect_why(Reason::TooShort, 0, 0, diagnose(&box_.s, &[], &[], &[], None));
    }

    /// Upstream: `prompt_cache_why_test.zig:253  live and removed records
    /// respect the active cache namespace`.
    #[test]
    fn prompt_cache_why_namespace_isolates_live_and_removed() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        box_.s.salt = Some(7);
        assert!(box_.keep(&words, 90, &[]));
        box_.s.salt = Some(8);
        expect_why(Reason::Cold, 0, 0, diagnose(&box_.s, &words, &[], &[], None));
        box_.s.image_frame = 1;
        expect_why(Reason::Cold, 0, 0, diagnose(&box_.s, &words, &[], &[], None));
        box_.s.image_frame = 0;
        box_.s.salt = Some(7);
        box_.s.remove(0);
        box_.s.salt = Some(8);
        expect_why(Reason::Cold, 0, 0, diagnose(&box_.s, &words, &[], &[], None));
        box_.s.salt = Some(7);
        expect_why(Reason::Evicted, 90, 0, diagnose(&box_.s, &words, &[], &[], None));
    }

    /// Upstream: `prompt_cache_why_test.zig:272  removed records isolate
    /// canonical decoded spans through the state`.
    #[test]
    fn prompt_cache_why_removed_spans_are_isolated() {
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        assert!(box_.keep(&words, 60, &[[20, 80]]));
        box_.s.remove(0);
        assert_eq!(
            Reason::Evicted,
            diagnose(&box_.s, &words, &[], &[[20, 90]], None).reason
        );
        assert_eq!(Reason::Cold, diagnose(&box_.s, &words, &[], &[[21, 90]], None).reason);
        assert_eq!(Reason::Cold, diagnose(&box_.s, &words, &[], &[[20, 59]], None).reason);
        assert_eq!(Reason::Cold, diagnose(&box_.s, &words, &[], &[], None).reason);
    }

    /// Upstream: `prompt_cache_why_test.zig:284  removed records isolate every
    /// image identity field`.
    #[test]
    fn prompt_cache_why_removed_images_isolate_every_field() {
        let picture = Image {
            pixels: &[],
            gh: 2,
            gw: 2,
            at: 20,
            tokens: 4,
            content_size: None,
            hash: 77,
        };
        let mut box_ = Box::default();
        box_.init(open(), 1 << 20);
        let words = words();
        let _ = box_.f.pass(&mut box_.s, &words[..60], &Plan::default());
        assert!(box_.s.keep_born_images(
            &words,
            100,
            60,
            std::ptr::null_mut(),
            &[],
            &[],
            &[picture]
        ));
        box_.s.remove(0);
        let same = Identity { at: 20, tokens: 4, gh: 2, gw: 2, hash: 77 };
        box_.s.image_query = Some(vec![same]);
        assert_eq!(Reason::Evicted, diagnose(&box_.s, &words, &[], &[], None).reason);
        // inline for (.{ "at", "tokens", "gh", "gw", "hash" }) in upstream
        for changed in [
            Identity { at: 21, ..same },
            Identity { tokens: 5, ..same },
            Identity { gh: 3, ..same },
            Identity { gw: 3, ..same },
            Identity { hash: 78, ..same },
        ] {
            box_.s.image_query = Some(vec![changed]);
            assert_eq!(Reason::Cold, diagnose(&box_.s, &words, &[], &[], None).reason);
        }
        box_.s.image_query = None;
    }

    /// Upstream: `prompt_cache_why_test.zig:304  refused records use the same
    /// clipped span and image namespace`.
    #[test]
    fn prompt_cache_why_refused_spans_are_clipped() {
        let mut box_ = Box::default();
        box_.init(open(), 0);
        let words = words();
        assert!(!box_.keep(&words, 60, &[[20, 80]]));
        assert_eq!(
            Reason::NotKept,
            diagnose(&box_.s, &words, &[], &[[20, 90]], None).reason
        );
        assert_eq!(Reason::Cold, diagnose(&box_.s, &words, &[], &[[21, 90]], None).reason);
    }

    /// Upstream: `prompt_cache_why_test.zig:313  a deeper live prefix wins
    /// over a shallower removed state`.
    #[test]
    fn prompt_cache_why_deeper_live_prefix_wins_over_removed() {
        let mut box_ = Box::default();
        box_.init(Rules { min_prompt: 0, min_gap: 0, lookahead: 1, ..Rules::default() }, 1 << 20);
        let words = words();
        assert!(box_.keep(&words, 60, &[]));
        assert!(box_.keep(&words, 90, &[]));
        // remember 60; keep 90, whose lookahead rejects the edited prompt
        box_.s.remove(0);
        let changed = edited(90);
        assert!(box_.s.find(&changed, &[], &[]).is_none());
        expect_why(
            Reason::PromptChanged,
            90,
            0,
            diagnose(&box_.s, &changed, &[], &[], None),
        );
    }
}
