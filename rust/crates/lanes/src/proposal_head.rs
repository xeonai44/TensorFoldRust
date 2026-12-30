//! Optional immutable proposal routing; committed context alone controls
//! coverage, never target logits.
//!
//! Port of `zig/src/core/lanes/proposal_head.zig` (135 lines), the data half:
//! the map and the plan. The service and its draft routing land with the
//! stream's proposal surface.

use core::ffi::c_void;

use crate::Error;
use crate::backend::{Backend, DraftRequest, Feed};
use crate::proposal_score::{Normalized, Scorer, Selection, View};

/// The routing mode (proposal_head.zig:4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Legacy,
    Calibrated,
    Full,
}

/// What a plan may cover (proposal_head.zig:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Subset,
    Full,
    Paused,
}

/// Context rows the routing reads (proposal_head.zig:6).
pub const RECENT: usize = 16;

/// What the map (and the scorer) reads from a model-owned artifact
/// (upstream's `anytype`).
pub trait Artifact {
    /// The artifact's id table, logical order.
    fn ids(&self) -> &[u32];
    /// The artifact's generation fingerprint.
    fn fingerprint(&self) -> [u8; 32];
    /// The column a global id maps to, if any.
    fn column(&self, id: u32) -> Option<usize>;
    /// The global id of a column, if any.
    fn global(&self, at: usize) -> Option<u32>;
    /// Whether the artifact is the legacy (uncalibrated) form
    /// (proposal_head.zig:49).
    fn is_legacy(&self) -> bool;
    /// Whether `actual` is this artifact's model (proposal_head.zig:56).
    fn matches(&self, actual: &Self) -> bool
    where
        Self: Sized;
    /// Its vocabulary size (proposal_score.zig:54).
    fn vocab(&self) -> u32;
    /// Its hidden width (proposal_score.zig:54).
    fn hidden(&self) -> u32;
    /// Its quantization group (proposal_score.zig:54).
    fn group(&self) -> u32;
    /// Its weight format (proposal_score.zig:54).
    fn format(&self) -> &str;
    /// Its scale recipe (proposal_score.zig:54).
    fn scale_recipe(&self) -> &str;
}

/// A model artifact's id map, borrowed from it
/// (proposal_head.zig:9 Map).
#[derive(Clone, Copy, Debug)]
pub struct Map<'a> {
    pub ptr: *const c_void,
    pub ids: &'a [u32],
    pub fingerprint: [u8; 32],
    pub column_fn: fn(*const c_void, u32) -> Option<usize>,
    pub global_fn: fn(*const c_void, usize) -> Option<u32>,
}

impl PartialEq for Map<'_> {
    /// The same artifact, table and generation.
    fn eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr && self.ids == other.ids && self.fingerprint == other.fingerprint
    }
}

impl Eq for Map<'_> {}

impl<'a> Map<'a> {
    /// The column of a global id (proposal_head.zig:15).
    #[must_use]
    pub fn column(&self, id: u32) -> Option<usize> {
        (self.column_fn)(self.ptr, id)
    }

    /// The global id of a column (proposal_head.zig:18).
    #[must_use]
    pub fn global(&self, at: usize) -> Option<u32> {
        (self.global_fn)(self.ptr, at)
    }

    /// The map of a live artifact, which must outlive it
    /// (proposal_head.zig:21).
    #[must_use]
    pub fn from<A: Artifact>(a: &'a A) -> Map<'a> {
        fn column<A: Artifact>(ptr: *const c_void, id: u32) -> Option<usize> {
            // SAFETY: the pointer is Map::from's live artifact, which the map
            // does not outlive.
            unsafe { (&*ptr.cast::<A>()).column(id) }
        }
        fn global<A: Artifact>(ptr: *const c_void, at: usize) -> Option<u32> {
            // SAFETY: as column.
            unsafe { (&*ptr.cast::<A>()).global(at) }
        }
        Map {
            ptr: a as *const A as *const c_void,
            ids: a.ids(),
            fingerprint: a.fingerprint(),
            column_fn: column::<A>,
            global_fn: global::<A>,
        }
    }
}

/// A routed plan (proposal_head.zig:36).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan<'a> {
    pub kind: Kind,
    pub vocab: u32,
    pub map: Option<Map<'a>>,
}

/// What a backend's proposal kernels can do (proposal_head.zig:37).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub subset: bool,
    pub full: bool,
    pub ranks: u32,
}

impl Default for Capabilities {
    fn default() -> Self {
        Capabilities {
            subset: false,
            full: false,
            ranks: 1,
        }
    }
}


/// Construct before publication, keep at a stable address, and drain queues
/// before destroying its artifact (proposal_head.zig:40 Service).
#[derive(Clone, Copy)]
pub struct Service<'a> {
    pub mode: Mode,
    pub scorer: Option<&'a Scorer<'a>>,
    pub compact: Plan<'a>,
    pub complete: Plan<'a>,
    pub paused: Plan<'a>,
}

impl<'a> Service<'a> {
    /// The legacy routing: every request the compact plan
    /// (proposal_head.zig:48).
    ///
    /// # Errors
    /// [`Error::ProposalIdentityMismatch`] for a calibrated artifact.
    pub fn legacy<A: Artifact>(artifact: &'a A) -> Result<Service<'a>, Error> {
        if !artifact.is_legacy() {
            return Err(Error::ProposalIdentityMismatch);
        }
        Ok(Service {
            mode: Mode::Legacy,
            scorer: None,
            compact: Plan {
                kind: Kind::Subset,
                vocab: artifact.vocab(),
                map: Some(Map::from(artifact)),
            },
            complete: Plan {
                kind: Kind::Paused,
                vocab: 0,
                map: None,
            },
            paused: Plan {
                kind: Kind::Paused,
                vocab: 0,
                map: None,
            },
        })
    }

    /// A calibrated routing over `artifact`, checked against the actual model
    /// and the backend's capabilities (proposal_head.zig:52).
    ///
    /// # Errors
    /// [`Error::ProposalIdentityMismatch`],
    /// [`Error::ProposalSubsetUnsupported`] or
    /// [`Error::ProposalPlacementUnsupported`].
    pub fn calibrated<A: Artifact>(
        artifact: &'a A,
        actual: &A,
        caps: Capabilities,
    ) -> Result<Service<'a>, Error> {
        if artifact.is_legacy() || !artifact.matches(actual) {
            return Err(Error::ProposalIdentityMismatch);
        }
        if !caps.subset {
            return Err(Error::ProposalSubsetUnsupported);
        }
        if caps.ranks != 1 {
            return Err(Error::ProposalPlacementUnsupported);
        }
        let vocab = actual.vocab();
        Ok(Service {
            mode: Mode::Calibrated,
            scorer: None,
            compact: Plan {
                kind: Kind::Subset,
                vocab,
                map: Some(Map::from(artifact)),
            },
            complete: Plan {
                kind: if caps.full { Kind::Full } else { Kind::Paused },
                vocab,
                map: None,
            },
            paused: Plan {
                kind: Kind::Paused,
                vocab,
                map: None,
            },
        })
    }

    /// The full routing: every request the complete plan
    /// (proposal_head.zig:58).
    ///
    /// # Errors
    /// [`Error::ProposalFullUnsupported`] with no vocabulary or availability.
    pub fn full(vocab: u32, available: bool) -> Result<Service<'a>, Error> {
        if !available || vocab == 0 {
            return Err(Error::ProposalFullUnsupported);
        }
        Ok(Service {
            mode: Mode::Full,
            scorer: None,
            compact: Plan {
                kind: Kind::Paused,
                vocab: 0,
                map: None,
            },
            complete: Plan {
                kind: Kind::Full,
                vocab,
                map: None,
            },
            paused: Plan {
                kind: Kind::Paused,
                vocab,
                map: None,
            },
        })
    }

    /// The service bound to a scorer, its generation and width checked
    /// (proposal_head.zig:62).
    ///
    /// # Errors
    /// [`Error::ProposalServiceUnsupported`],
    /// [`Error::ProposalIdentityMismatch`] or [`Error::ProposalScoreShape`].
    pub fn with_scorer(mut self, scorer: &'a Scorer<'a>) -> Result<Service<'a>, Error> {
        if self.mode == Mode::Legacy || scorer.descriptor.vocab != self.complete.vocab {
            return Err(Error::ProposalServiceUnsupported);
        }
        if let Some(m) = self.compact.map {
            let generation = scorer.generation.ok_or(Error::ProposalIdentityMismatch)?;
            if generation != m.fingerprint {
                return Err(Error::ProposalIdentityMismatch);
            }
        }
        let logical: usize = self
            .compact
            .map
            .map_or(self.complete.vocab as usize, |m| m.ids.len());
        match scorer.selection {
            Selection::TopK(k) | Selection::CoupledTopK(k) => {
                if k as usize > logical {
                    return Err(Error::ProposalScoreShape);
                }
            }
            Selection::Argmax | Selection::Keyed => {}
        }
        self.scorer = Some(scorer);
        Ok(self)
    }

    /// The scorer's view of one of this service's own plans
    /// (proposal_head.zig:77).
    ///
    /// # Errors
    /// [`Error::ProposalIdentityMismatch`] for another plan,
    /// [`Error::ProposalServiceUnsupported`] without a scorer, or the
    /// scorer's.
    pub fn score<'p>(
        &'p self,
        plan: &'p Plan<'a>,
        input: Normalized<'_, '_>,
    ) -> Result<View<'p>, Error> {
        if !std::ptr::eq(plan, &self.compact)
            && !std::ptr::eq(plan, &self.complete)
            && !std::ptr::eq(plan, &self.paused)
        {
            return Err(Error::ProposalIdentityMismatch);
        }
        let scorer = self.scorer.ok_or(Error::ProposalServiceUnsupported)?;
        scorer.score(plan, input)
    }

    /// The plan a request routes to: legacy always compact; a finished,
    /// paused or cancelled stream pauses; full is complete; else compact only
    /// when the grammar, forces, eos, first feed, recent context and follow
    /// tail all map (proposal_head.zig:86).
    pub fn choose(&self, r: &mut DraftRequest<'_, '_>) -> &Plan<'a> {
        if self.mode == Mode::Legacy {
            return &self.compact;
        }
        // SAFETY: the request's stream is live under the crate's invariants.
        let stream = unsafe { &mut *r.stream };
        if stream.finished || stream.paused || stream.is_cancelled() {
            return &self.paused;
        }
        if self.mode == Mode::Full {
            return &self.complete;
        }
        let m = self.compact.map.expect("a calibrated service has a map");
        if stream.grammar.is_some() {
            return &self.complete;
        }
        for id in &stream.force {
            if m.column(*id).is_none() {
                return &self.complete;
            }
        }
        for id in stream.eos {
            if m.column(*id).is_none() {
                return &self.complete;
            }
        }
        if let Some(feed) = r.first {
            match feed {
                Feed::Handle(_) => return &self.complete,
                Feed::Value(id) => {
                    if m.column(id).is_none() {
                        return &self.complete;
                    }
                }
            }
        }
        let context = &stream.context;
        if context.len() < RECENT {
            return &self.complete;
        }
        for id in &context[context.len() - RECENT..] {
            if m.column(*id).is_none() {
                return &self.complete;
            }
        }
        if let Some(last) = r.follow.last() {
            if m.column(*last).is_none() {
                return &self.complete;
            }
        }
        &self.compact
    }
}

/// Route each request to a plan and run the backend's proposal head
/// (proposal_head.zig:107 draft).
///
/// # Errors
/// The backend's proposal refusal; every stream's depth is cleared first.
pub fn draft<'a, 's, B: Backend + ?Sized>(
    service: &Service<'a>,
    b: &mut B,
    requests: &mut [DraftRequest<'a, 's>],
) -> Result<(), Error> {
    for r in requests.iter_mut() {
        // SAFETY: the request's stream is live under the crate's invariants.
        unsafe {
            (*r.stream).proposal_depth = Some(0);
        }
        b.clear_proposals(r.stream);
    }
    let mut routed: Vec<DraftRequest<'a, 's>> = requests.to_vec();
    for r in &mut routed {
        let plan: *const Plan<'a> = service.choose(r);
        r.plan = Some(plan);
        // SAFETY: the plan is the service's, read only.
        if unsafe { (*plan).kind } == Kind::Paused {
            r.depth = 0;
            r.lanes = None;
            r.ranks = false;
        }
    }
    match b.proposal_draft(&routed) {
        Ok(()) => {
            for r in &routed {
                // SAFETY: the request's stream is live under the crate's invariants.
                unsafe {
                    if (*r.stream).is_cancelled() {
                        b.clear_proposals(r.stream);
                        (*r.stream).proposal_depth = None;
                    } else {
                        (*r.stream).proposal_depth = Some(r.depth);
                    }
                }
            }
            Ok(())
        }
        Err(e) => {
            for r in requests.iter() {
                // SAFETY: the request's stream is live under the crate's invariants.
                unsafe {
                    (*r.stream).proposal_depth = None;
                }
                b.clear_proposals(r.stream);
            }
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An artifact whose ids are a small permutation.
    struct Shuffled {
        ids: [u32; 4],
        legacy: bool,
    }

    impl Artifact for Shuffled {
        fn ids(&self) -> &[u32] {
            &self.ids
        }
        fn fingerprint(&self) -> [u8; 32] {
            [7; 32]
        }
        fn column(&self, id: u32) -> Option<usize> {
            self.ids.iter().position(|x| *x == id)
        }
        fn global(&self, at: usize) -> Option<u32> {
            self.ids.get(at).copied()
        }
        fn is_legacy(&self) -> bool {
            self.legacy
        }
        fn matches(&self, actual: &Self) -> bool {
            self.ids == actual.ids
        }
        fn vocab(&self) -> u32 {
            self.ids.len() as u32
        }
        fn hidden(&self) -> u32 {
            8
        }
        fn group(&self) -> u32 {
            0
        }
        fn format(&self) -> &str {
            "bf16"
        }
        fn scale_recipe(&self) -> &str {
            "none"
        }
    }

    /// The map reaches the artifact's table both ways and carries its
    /// fingerprint (proposal_head.zig:9-25).
    #[test]
    fn the_map_reaches_the_artifacts_table_both_ways() {
        let a = Shuffled {
            ids: [3, 1, 0, 2],
            legacy: true,
        };
        let m = Map::from(&a);
        assert_eq!(m.ids, [3, 1, 0, 2]);
        assert_eq!(m.fingerprint, [7; 32]);
        assert_eq!(m.column(0), Some(2));
        assert_eq!(m.column(9), None);
        assert_eq!(m.global(0), Some(3));
        assert_eq!(m.global(9), None);
        let plan = Plan {
            kind: Kind::Subset,
            vocab: 4,
            map: Some(m),
        };
        assert_eq!(plan.map.unwrap().global(1), Some(1));
        assert_eq!(Capabilities::default().ranks, 1);
    }

    /// The service routes by mode and committed context, and needs its
    /// scorer to score (proposal_head.zig:86).
    #[test]
    fn the_service_routes_by_mode_and_context_and_needs_its_scorer() {
        use crate::backend::{Dtype, Features, Space};
        use crate::proposal_score::Role;
        use crate::stream::{Spec, Stream};
        let legacy = Shuffled {
            ids: [0, 1, 2, 3],
            legacy: true,
        };
        let s = Service::legacy(&legacy).unwrap();
        assert_eq!(s.mode, Mode::Legacy);
        let mut stream = Stream::init(Spec::new("s", &[0, 1, 2, 3], 8));
        let mut r = DraftRequest::new(&mut stream, &[], 0, 1, 0);
        assert!(std::ptr::eq(s.choose(&mut r), &s.compact));
        let empty = Normalized {
            rows: Features {
                space: Space::Host,
                dtype: Dtype::Bf16,
                buffer: 0,
                offset: 0,
                rows: 0,
                row_bytes: 0,
                device: 0,
                ready: None,
                normalized: None,
            },
            streams: &[],
            positions: &[],
            queue: 0,
            role: Role::Decode,
        };
        assert!(matches!(
            s.score(&s.compact, empty),
            Err(Error::ProposalServiceUnsupported)
        ));
        let calibrated = Shuffled {
            ids: [0, 1, 2, 3],
            legacy: false,
        };
        let s = Service::calibrated(
            &calibrated,
            &calibrated,
            Capabilities {
                subset: true,
                full: true,
                ranks: 1,
            },
        )
        .unwrap();
        let mut stream = Stream::init(Spec::new("s", &[0, 1, 2, 3], 8));
        let mut r = DraftRequest::new(&mut stream, &[], 0, 1, 0);
        assert!(std::ptr::eq(s.choose(&mut r), &s.complete));
        stream.context.extend(std::iter::repeat_n(0u32, 20));
        let mut r = DraftRequest::new(&mut stream, &[], 0, 1, 0);
        assert!(std::ptr::eq(s.choose(&mut r), &s.compact));
        stream.finished = true;
        let mut r = DraftRequest::new(&mut stream, &[], 0, 1, 0);
        assert!(std::ptr::eq(s.choose(&mut r), &s.paused));
    }
}
