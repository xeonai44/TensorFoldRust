//! One mesh of ranks (pipeline x tensor, experts in blocks of the tensor
//! group), every group derived from it.
//!
//! Port of `zig/src/fabric/mesh/mesh.zig` (118 lines). The sibling modules it
//! re-exports are the port's own (`mesh_contract`); `shard` and `launch` are
//! not ported yet.

pub use crate::mesh_contract as contract;
pub use crate::mesh_launch as launch;

/// An axis of the mesh.
///
/// Upstream: `mesh.zig:8  pub const Axis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Tensor,
    Pipeline,
    Expert,
}

/// Degrees of the mesh: ranks = pipeline x tensor; expert divides tensor; data
/// is reserved and stays 1.
///
/// Upstream: `mesh.zig:11  pub const Degrees`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Degrees {
    pub tensor: u32,
    pub pipeline: u32,
    pub expert: u32,
    pub data: u32,
}

impl Default for Degrees {
    fn default() -> Self {
        Degrees { tensor: 1, pipeline: 1, expert: 1, data: 1 }
    }
}

/// One rank's group on an axis: `rank` of `world` members, member k at global
/// rank first + k * stride.
///
/// Upstream: `mesh.zig:19  pub const Group`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub axis: Axis,
    pub rank: u32,
    pub world: u32,
    pub first: u32,
    pub stride: u32,
}

impl Group {
    /// The global rank of member `k`.
    pub fn member(&self, k: u32) -> u32 {
        self.first + k * self.stride
    }
}

/// Why a mesh was not made.
///
/// Upstream: `mesh.zig:32  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDegrees,
    BadRank,
}

/// Rank `rank` of a mesh: pipeline-major, tensor fastest, as `cluster/plan.zig`
/// numbers its stages.
///
/// Upstream: `mesh.zig:34  pub const Mesh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mesh {
    pub degrees: Degrees,
    pub rank: u32,
}

impl Mesh {
    /// Rank `rank` of the mesh `d` (pipeline-major, tensor fastest, as
    /// cluster/plan.zig numbers its stages).
    ///
    /// Upstream: `mesh.zig:39  pub fn init`.
    ///
    /// # Errors
    /// [`Error::BadDegrees`] for a zero degree, an expert count not dividing
    /// tensor, reserved data above 1 or a rank count past u32;
    /// [`Error::BadRank`] past the mesh.
    pub fn init(d: Degrees, rank: u32) -> Result<Mesh, Error> {
        if d.tensor == 0 || d.pipeline == 0 || d.expert == 0 || d.data != 1 {
            return Err(Error::BadDegrees);
        }
        if !d.tensor.is_multiple_of(d.expert) {
            return Err(Error::BadDegrees);
        }
        if d.pipeline.checked_mul(d.tensor).is_none() {
            return Err(Error::BadDegrees);
        }
        let m = Mesh { degrees: d, rank };
        if rank >= m.ranks() {
            return Err(Error::BadRank);
        }
        Ok(m)
    }

    /// Upstream: `mesh.zig:48  pub fn ranks`.
    pub fn ranks(&self) -> u32 {
        self.degrees.pipeline * self.degrees.tensor
    }

    /// This rank's group on `axis`: its stage's ranks, its slot in every stage,
    /// or its slot in every expert block.
    ///
    /// Upstream: `mesh.zig:53  pub fn group`.
    pub fn group(&self, axis: Axis) -> Group {
        let t = self.degrees.tensor;
        let stage = self.rank / t;
        let local = self.rank % t;
        match axis {
            Axis::Tensor => Group {
                axis: Axis::Tensor,
                rank: local,
                world: t,
                first: stage * t,
                stride: 1,
            },
            Axis::Pipeline => Group {
                axis: Axis::Pipeline,
                rank: stage,
                world: self.degrees.pipeline,
                first: local,
                stride: t,
            },
            Axis::Expert => {
                let per = t / self.degrees.expert;
                Group {
                    axis: Axis::Expert,
                    rank: local / per,
                    world: self.degrees.expert,
                    first: stage * t + local % per,
                    stride: per,
                }
            }
        }
    }
}

/// A tensor group alone (a family with no pipeline or expert axis): rank
/// `rank` of `world`.
///
/// Upstream: `mesh.zig:69  pub fn tensorGroup`.
pub fn tensor_group(rank: u32, world: u32) -> Group {
    Group { axis: Axis::Tensor, rank, world, first: 0, stride: 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `mesh.zig:73`: groups follow cluster/plan.zig's stage numbering
    /// for every rank up to 16.
    #[test]
    fn groups_follow_the_stage_numbering_for_every_rank_up_to_16() {
        let mut tensor: u32 = 1;
        while tensor <= 16 {
            let mut pipeline: u32 = 1;
            while pipeline * tensor <= 16 {
                let n = pipeline * tensor;
                for r in 0..n {
                    let m = Mesh::init(
                        Degrees { tensor, pipeline, ..Degrees::default() },
                        r,
                    )
                    .unwrap();
                    // plan.zig: stage i holds ranks [i * tensor, i * tensor + tensor)
                    let stage = r / tensor;
                    let tg = m.group(Axis::Tensor);
                    assert_eq!(tg.first, stage * tensor);
                    assert_eq!(tg.world, tensor);
                    assert_eq!(tg.member(tg.rank), r);
                    let pg = m.group(Axis::Pipeline);
                    assert_eq!(pg.rank, stage);
                    assert_eq!(pg.world, pipeline);
                    assert_eq!(pg.member(pg.rank), r);
                    for k in 0..pipeline {
                        assert_eq!(pg.member(k) % tensor, r % tensor);
                    }
                }
                pipeline += 1;
            }
            tensor += 1;
        }
    }

    /// Mirrors `mesh.zig:97`: expert groups take one slot of each block, as
    /// `Plan.bytesOn` places experts.
    #[test]
    fn expert_groups_take_one_slot_of_each_block() {
        // tensor 8, expert 4: blocks of 2 ranks; rank 5 is local 5, block 2, slot 1
        let m = Mesh::init(
            Degrees { tensor: 8, pipeline: 2, expert: 4, ..Degrees::default() },
            8 + 5,
        )
        .unwrap();
        let g = m.group(Axis::Expert);
        assert_eq!(g.rank, 2);
        assert_eq!(g.world, 4);
        assert_eq!(
            [g.member(0), g.member(1), g.member(2), g.member(3)],
            [9, 11, 13, 15]
        );
    }

    /// Mirrors `mesh.zig:106`: bad degrees and ranks refuse.
    #[test]
    fn bad_degrees_and_ranks_refuse() {
        assert_eq!(
            Mesh::init(Degrees { tensor: 0, ..Degrees::default() }, 0).err(),
            Some(Error::BadDegrees)
        );
        assert_eq!(
            Mesh::init(Degrees { tensor: 4, expert: 3, ..Degrees::default() }, 0).err(),
            Some(Error::BadDegrees)
        );
        assert_eq!(
            Mesh::init(Degrees { tensor: 2, data: 2, ..Degrees::default() }, 0).err(),
            Some(Error::BadDegrees)
        );
        assert_eq!(
            Mesh::init(Degrees { tensor: 65536, pipeline: 65536, ..Degrees::default() }, 0).err(),
            Some(Error::BadDegrees)
        );
        assert_eq!(
            Mesh::init(Degrees { tensor: 2, pipeline: 2, ..Degrees::default() }, 4).err(),
            Some(Error::BadRank)
        );
    }
}
