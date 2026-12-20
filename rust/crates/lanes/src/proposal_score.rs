//! One normalized-row scoring contract; backend producers supply tensors,
//! queues and existing selection recipes.
//!
//! Port of `zig/src/core/lanes/proposal_score.zig` (73 lines), the data half:
//! the selection, descriptor, batch, buffer and view. The scorer lands with
//! the service.

use crate::backend::{Dtype, Features, Space};
use crate::proposal_head::Map;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proposal_head::{Artifact, Map};

    struct Table([u32; 3]);

    impl Artifact for Table {
        fn ids(&self) -> &[u32] {
            &self.0
        }
        fn fingerprint(&self) -> [u8; 32] {
            [0; 32]
        }
        fn column(&self, id: u32) -> Option<usize> {
            self.0.iter().position(|x| *x == id)
        }
        fn global(&self, at: usize) -> Option<u32> {
            self.0.get(at).copied()
        }
    }

    /// A view maps its columns through the artifact and refuses a padding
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
}
