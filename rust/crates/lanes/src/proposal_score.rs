//! One normalized-row scoring contract; backend producers supply tensors,
//! queues and existing selection recipes.
//!
//! Port of `zig/src/core/lanes/proposal_score.zig` (73 lines).

use core::ffi::c_void;

use crate::backend::{Dtype, Features, Space};
use crate::proposal_head::{Artifact, Map, Plan};
use crate::{Error, stream::Stream};

/// The selection a score makes (proposal_score.zig:6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Selection {
    #[default]
    Argmax,
    Keyed,
    TopK(u32),
    CoupledTopK(u32),
}

/// What a scorer's model is (proposal_score.zig:7 Descriptor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor<'a> {
    pub vocab: u32,
    pub hidden: u32,
    pub format: &'a str,
    pub group: u32,
    pub scale_recipe: &'a str,
    pub space: Space,
    pub device: i32,
    pub queue: u64,
    pub output: Dtype,
    pub tied: bool,
    pub rank: u32,
    pub ranks: u32,
}

impl Default for Descriptor<'_> {
    fn default() -> Self {
        Descriptor {
            vocab: 0,
            hidden: 0,
            format: "",
            group: 0,
            scale_recipe: "",
            space: Space::Host,
            device: 0,
            queue: 0,
            output: Dtype::Bf16,
            tied: false,
            rank: 0,
            ranks: 1,
        }
    }
}

/// Whether a batch is a decode or a prompt pass
/// (proposal_score.zig:27).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Decode,
    Prompt,
}

/// The whole batch a producer scores in order
/// (proposal_score.zig:22 Normalized).
pub struct Normalized<'a, 's> {
    pub rows: Features,
    pub streams: &'a [*mut Stream<'s>],
    pub positions: &'a [u64],
    pub queue: u64,
    pub role: Role,
}

/// A producer's result buffer (proposal_score.zig:29 Buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    pub dtype: Dtype,
    pub address: u64,
    pub rows: u32,
    pub stride: u32,
    /// The fence to wait on (None: written).
    pub ready: Option<u64>,
}

impl Default for Buffer {
    fn default() -> Self {
        Buffer {
            dtype: Dtype::Bf16,
            address: 0,
            rows: 0,
            stride: 0,
            ready: None,
        }
    }
}

/// A score's view of the result (proposal_score.zig:30 View).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View<'a> {
    pub buffer: Buffer,
    pub dtype: Dtype,
    pub vocab: u32,
    pub logical: u32,
    pub stride: u32,
    pub ids: Option<&'a [u32]>,
    pub map: Option<Map<'a>>,
    pub selection: Selection,
}

impl View<'_> {
    /// The vocabulary id of `column`, refusing a padding pick
    /// (proposal_score.zig:39).
    ///
    /// # Errors
    /// [`Error::ProposalPaddingPick`] past the logical width or where the map
    /// has no id.
    pub fn global(&self, column: usize) -> Result<u32, Error> {
        if column >= self.logical as usize {
            return Err(Error::ProposalPaddingPick);
        }
        match self.map {
            Some(m) => m.global(column).ok_or(Error::ProposalPaddingPick),
            None => Ok(column as u32),
        }
    }
}

/// A producer: the plan, the batch, and its result buffer
/// (proposal_score.zig:49).
pub type Run = fn(*mut c_void, &Plan<'_>, Normalized<'_, '_>) -> Result<Buffer, Error>;

/// One model's scorer: its descriptor, the selection and the producer it
/// runs (proposal_score.zig:44 Scorer).
pub struct Scorer<'a> {
    pub descriptor: Descriptor<'a>,
    pub generation: Option<[u8; 32]>,
    pub selection: Selection,
    pub ptr: *mut c_void,
    pub run: Run,
}

impl<'a> Scorer<'a> {
    /// A scorer over a calibrated artifact, checked against the actual model
    /// (proposal_score.zig:51 calibrated).
    ///
    /// # Errors
    /// [`Error::ProposalPlacementUnsupported`],
    /// [`Error::ProposalIdentityMismatch`] or [`Error::ProposalScoreShape`].
    pub fn calibrated<A: Artifact>(
        a: &'a A,
        actual: &A,
        descriptor: Descriptor<'a>,
        selection: Selection,
        ptr: *mut c_void,
        run: Run,
    ) -> Result<Scorer<'a>, Error> {
        if descriptor.rank != 0 || descriptor.ranks != 1 {
            return Err(Error::ProposalPlacementUnsupported);
        }
        if a.is_legacy() || !a.matches(actual) {
            return Err(Error::ProposalIdentityMismatch);
        }
        if descriptor.vocab != actual.vocab()
            || descriptor.hidden != actual.hidden()
            || descriptor.group != actual.group()
            || descriptor.format != actual.format()
            || descriptor.scale_recipe != actual.scale_recipe()
        {
            return Err(Error::ProposalIdentityMismatch);
        }
        match selection {
            Selection::TopK(k) | Selection::CoupledTopK(k) => {
                if k == 0 || k > actual.vocab() {
                    return Err(Error::ProposalScoreShape);
                }
            }
            Selection::Argmax | Selection::Keyed => {}
        }
        Ok(Scorer {
            descriptor,
            generation: Some(a.fingerprint()),
            selection,
            ptr,
            run,
        })
    }

    /// The checked view of a batch's score (proposal_score.zig:62 score).
    ///
    /// # Errors
    /// [`Error::ProposalPaused`], [`Error::ProposalScoreShape`] or the
    /// producer's refusal.
    pub fn score<'p>(
        &self,
        plan: &'p Plan<'p>,
        input: Normalized<'_, '_>,
    ) -> Result<View<'p>, Error> {
        if plan.kind == crate::proposal_head::Kind::Paused {
            return Err(Error::ProposalPaused);
        }
        let d = self.descriptor;
        let rows = input.rows.rows;
        let row_bytes = d.hidden.checked_mul(2).ok_or(Error::ProposalScoreShape)?;
        if d.vocab != plan.vocab
            || d.hidden == 0
            || rows == 0
            || input.rows.dtype != Dtype::Bf16
            || input.rows.row_bytes != row_bytes
            || input.rows.space != d.space
            || input.rows.device != d.device
            || input.queue != d.queue
            || input.streams.len() != rows as usize
            || input.positions.len() != rows as usize
            || input.rows.buffer == 0
        {
            return Err(Error::ProposalScoreShape);
        }
        let logical: u32 = plan
            .map
            .map_or(plan.vocab, |m| m.ids.len() as u32);
        let result = (self.run)(self.ptr, plan, input)?;
        if result.dtype != d.output
            || result.address == 0
            || result.rows != rows
            || result.stride < logical
        {
            return Err(Error::ProposalScoreShape);
        }
        Ok(View {
            buffer: result,
            dtype: result.dtype,
            vocab: d.vocab,
            logical,
            stride: result.stride,
            ids: plan.map.map(|m| m.ids),
            map: plan.map,
            selection: self.selection,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proposal_head::{Artifact, Kind, Map};

    struct Table([u32; 3]);

    impl Artifact for Table {
        fn ids(&self) -> &[u32] {
            &self.0
        }
        fn fingerprint(&self) -> [u8; 32] {
            [5; 32]
        }
        fn column(&self, id: u32) -> Option<usize> {
            self.0.iter().position(|x| *x == id)
        }
        fn global(&self, at: usize) -> Option<u32> {
            self.0.get(at).copied()
        }
        fn is_legacy(&self) -> bool {
            false
        }
        fn matches(&self, actual: &Self) -> bool {
            self.0 == actual.0
        }
        fn vocab(&self) -> u32 {
            4
        }
        fn hidden(&self) -> u32 {
            8
        }
        fn group(&self) -> u32 {
            32
        }
        fn format(&self) -> &str {
            "bf16"
        }
        fn scale_recipe(&self) -> &str {
            "none"
        }
    }

    fn producer(_: *mut c_void, _: &Plan<'_>, _: Normalized<'_, '_>) -> Result<Buffer, Error> {
        Ok(Buffer {
            address: 0x1000,
            rows: 1,
            stride: 4,
            ..Buffer::default()
        })
    }

    fn descriptor() -> Descriptor<'static> {
        Descriptor {
            vocab: 4,
            hidden: 8,
            format: "bf16",
            group: 32,
            scale_recipe: "none",
            ..Descriptor::default()
        }
    }

    /// The view maps its columns through the artifact and refuses a padding
    /// pick (proposal_score.zig:30-43).
    #[test]
    fn a_view_maps_its_columns_and_refuses_a_padding_pick() {
        let t = Table([10, 20, 30]);
        let m = Map::from(&t);
        let v = View {
            buffer: Buffer::default(),
            dtype: Dtype::Bf16,
            vocab: 4,
            logical: 3,
            stride: 4,
            ids: Some(&t.0),
            map: Some(m),
            selection: Selection::Argmax,
        };
        assert_eq!(v.global(0), Ok(10));
        assert_eq!(v.global(2), Ok(30));
        assert_eq!(v.global(3), Err(Error::ProposalPaddingPick));
        let plain = View { map: None, ..v };
        assert_eq!(plain.global(2), Ok(2));
        assert_eq!(plain.global(3), Err(Error::ProposalPaddingPick));
        assert_eq!(Descriptor::default().ranks, 1);
        assert_eq!(Descriptor::default().output, Dtype::Bf16);
    }

    /// A calibrated scorer is bound to the artifact's generation and scores a
    /// checked batch; a paused plan and a wrong model refuse
    /// (proposal_score.zig:51-72).
    #[test]
    fn a_calibrated_scorer_scores_a_checked_batch_and_refuses_a_paused_plan() {
        let t = Table([0, 1, 2]);
        let s = Scorer::calibrated(
            &t,
            &t,
            descriptor(),
            Selection::TopK(2),
            core::ptr::null_mut(),
            producer,
        )
        .unwrap();
        assert_eq!(s.generation, Some([5; 32]));
        let plan = Plan {
            kind: Kind::Subset,
            vocab: 4,
            map: Some(Map::from(&t)),
        };
        let mut stream = Stream::init(crate::Spec::new("s", &[1], 4));
        let streams = [&mut stream as *mut Stream];
        let positions = [0u64];
        let rows = Features {
            space: Space::Host,
            dtype: Dtype::Bf16,
            buffer: 0x10,
            offset: 0,
            rows: 1,
            row_bytes: 16,
            device: 0,
            ready: None,
            normalized: None,
        };
        let input = Normalized {
            rows,
            streams: &streams,
            positions: &positions,
            queue: 0,
            role: Role::Decode,
        };
        let v = s.score(&plan, input).unwrap();
        assert_eq!(v.logical, 3);
        assert_eq!(v.stride, 4);
        assert_eq!(v.vocab, 4);
        let paused = Plan {
            kind: Kind::Paused,
            vocab: 4,
            map: None,
        };
        let input = Normalized {
            rows,
            streams: &streams,
            positions: &positions,
            queue: 0,
            role: Role::Decode,
        };
        assert!(matches!(
            s.score(&paused, input),
            Err(Error::ProposalPaused)
        ));
        let other = Table([0, 1, 9]);
        assert!(matches!(
            Scorer::calibrated(
                &t,
                &other,
                descriptor(),
                Selection::Argmax,
                core::ptr::null_mut(),
                producer
            ),
            Err(Error::ProposalIdentityMismatch)
        ));
        let mut d = descriptor();
        d.rank = 1;
        assert!(matches!(
            Scorer::calibrated(
                &t,
                &t,
                d,
                Selection::Argmax,
                core::ptr::null_mut(),
                producer
            ),
            Err(Error::ProposalPlacementUnsupported)
        ));
    }
}
