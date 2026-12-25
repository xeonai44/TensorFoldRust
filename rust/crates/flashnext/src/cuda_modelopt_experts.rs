//! Routed experts: the rank splits the host side of
//! `zig/src/families/flashnext/cuda_modelopt_experts.zig`. The CUDA packing
//! and allocation path waits for the flashnext CUDA tranche; [`Cut`] and
//! [`Experts`] are the pure splits `cuda_projection_load` and callers use.

/// Why a split was refused (upstream `error.UnevenExpertSplit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnevenExpertSplit;

impl std::fmt::Display for UnevenExpertSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnevenExpertSplit")
    }
}

impl std::error::Error for UnevenExpertSplit {}

/// A rank's output-row or input-column range (upstream
/// `cuda_modelopt_experts.zig:11  pub const Cut`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cut {
    pub from: usize,
    pub to: usize,
}

impl Cut {
    /// A rank's cut of `total_width`, each part a whole 32-column block.
    pub fn init(total_width: usize, world: usize, rank: usize) -> Result<Cut, UnevenExpertSplit> {
        if world == 0 || rank >= world || total_width == 0 || total_width % world != 0 {
            return Err(UnevenExpertSplit);
        }
        let part = total_width / world;
        if part % 32 != 0 {
            return Err(UnevenExpertSplit);
        }
        Ok(Cut {
            from: rank * part,
            to: (rank + 1) * part,
        })
    }

    pub fn width(self) -> usize {
        self.to - self.from
    }
}

/// A rank's routed experts at --tp: `count / world` whole ones from `first`,
/// so every pair keeps one GPU's sums (upstream
/// `cuda_modelopt_experts.zig:29  pub const Experts`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Experts {
    pub first: usize,
    pub count: usize,
}

impl Experts {
    pub fn init(total: usize, world: usize, rank: usize) -> Result<Experts, UnevenExpertSplit> {
        if world == 0 || rank >= world || total == 0 || total % world != 0 {
            return Err(UnevenExpertSplit);
        }
        let count = total / world;
        Ok(Experts {
            first: rank * count,
            count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Port-added: upstream has no standalone test for the split helpers.

    #[test]
    fn cut_and_experts_split_evenly_or_refuse() {
        assert_eq!(Cut::init(256, 2, 0), Ok(Cut { from: 0, to: 128 }));
        assert_eq!(Cut::init(256, 2, 1), Ok(Cut { from: 128, to: 256 }));
        assert_eq!(Cut::init(256, 2, 0).unwrap().width(), 128);
        assert_eq!(Cut::init(256, 8, 1), Ok(Cut { from: 32, to: 64 }));
        assert_eq!(Cut::init(256, 0, 0), Err(UnevenExpertSplit));
        assert_eq!(Cut::init(256, 2, 2), Err(UnevenExpertSplit));
        assert_eq!(Cut::init(0, 2, 0), Err(UnevenExpertSplit));
        assert_eq!(Cut::init(255, 2, 0), Err(UnevenExpertSplit));
        assert_eq!(Cut::init(64, 4, 1), Err(UnevenExpertSplit)); // 16-column parts

        assert_eq!(Experts::init(8, 2, 1), Ok(Experts { first: 4, count: 4 }));
        assert_eq!(Experts::init(8, 2, 0), Ok(Experts { first: 0, count: 4 }));
        assert_eq!(Experts::init(8, 3, 0), Err(UnevenExpertSplit));
        assert_eq!(Experts::init(8, 0, 0), Err(UnevenExpertSplit));
        assert_eq!(Experts::init(8, 2, 2), Err(UnevenExpertSplit));
        assert_eq!(Experts::init(0, 1, 0), Err(UnevenExpertSplit));
    }
}
