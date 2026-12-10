//! A control vector's directions: the layer each one steers and the strength
//! it takes.
//!
//! Port of `zig/src/families/qwen27/steer.zig` (77 lines): the host half (the
//! shapes and the layer lookup). The device buffers and the steered norm's
//! pipeline are the Metal half.

/// One layer's direction: its layer id and the vector to add
/// (steer.zig:6).
#[derive(Clone, Copy, Debug)]
pub struct Layer<'a> {
    pub id: u32,
    pub dir: &'a [f32],
}

/// What the plan is built from (steer.zig:9).
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub alpha: f32,
    pub hidden: u32,
    pub layers_total: u32,
    pub layers: &'a [Layer<'a>],
}

/// Why a plan is refused (steer.zig's own set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSteerShape,
    BadSteerLayer,
    BadSteerWidth,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSteerShape => "BadSteerShape",
            Error::BadSteerLayer => "BadSteerLayer",
            Error::BadSteerWidth => "BadSteerWidth",
        })
    }
}

impl std::error::Error for Error {}

/// The vector in force: the directions and the lookup that finds a layer's
/// (steer.zig:17; the device buffers are the Metal half, so the directions
/// stay host slices here).
#[derive(Clone, Debug, Default)]
pub struct Plan<'a> {
    pub alpha: f32,
    pub hidden: u32,
    pub ids: Vec<u32>,
    pub dirs: Vec<&'a [f32]>,
    /// The direction index that steers each layer.
    pub cover: Vec<Option<usize>>,
}

impl<'a> Plan<'a> {
    /// The direction that steers `layer`; none when the vector does not
    /// cover it (steer.zig:28).
    pub fn dir(&self, layer: u32) -> Option<&'a [f32]> {
        let index = (*self.cover.get(layer as usize)?)?;
        Some(self.dirs[index])
    }

    /// The layers the vector covers, as the source lists them
    /// (steer.zig:35).
    pub fn covered(&self) -> &[u32] {
        &self.ids
    }
}

/// The plan for a vector: the validation, then the lookup that maps a layer
/// to its direction (steer.zig:50 init).
///
/// # Errors
/// [`Error::BadSteerShape`] for an empty hidden, layer total or layer list,
/// [`Error::BadSteerLayer`] for layer 0 or one past the total, and
/// [`Error::BadSteerWidth`] for a direction of another width.
pub fn init<'a>(src: &Source<'a>) -> Result<Plan<'a>, Error> {
    if src.hidden == 0 || src.layers_total == 0 || src.layers.is_empty() {
        return Err(Error::BadSteerShape);
    }
    for l in src.layers {
        // the blocks are zero to `layers_total - 1`, and the format carries no
        // direction for layer 0
        if l.id == 0 || l.id >= src.layers_total {
            return Err(Error::BadSteerLayer);
        }
        if l.dir.len() != src.hidden as usize {
            return Err(Error::BadSteerWidth);
        }
    }
    let mut ids = Vec::with_capacity(src.layers.len());
    let mut dirs = Vec::with_capacity(src.layers.len());
    let mut cover = vec![None; src.layers_total as usize];
    for (i, l) in src.layers.iter().enumerate() {
        dirs.push(l.dir);
        ids.push(l.id);
        cover[l.id as usize] = Some(i);
    }
    Ok(Plan {
        alpha: src.alpha,
        hidden: src.hidden,
        ids,
        dirs,
        cover,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: [f32; 2] = [1.0, 2.0];
    const B: [f32; 2] = [3.0, 4.0];

    fn source<'a>(layers: &'a [Layer<'a>]) -> Source<'a> {
        Source {
            alpha: 0.5,
            hidden: 2,
            layers_total: 4,
            layers,
        }
    }

    /// The lookup finds a covered layer, none elsewhere, and the plan keeps
    /// the strength (steer.zig:28).
    #[test]
    fn the_plan_finds_its_layers() {
        let layers = [Layer { id: 1, dir: &A }, Layer { id: 3, dir: &B }];
        let plan = init(&source(&layers)).unwrap();
        assert_eq!(plan.alpha, 0.5);
        assert_eq!(plan.covered(), [1, 3]);
        assert_eq!(plan.dir(1), Some(A.as_slice()));
        assert_eq!(plan.dir(3), Some(B.as_slice()));
        assert_eq!(plan.dir(0), None);
        assert_eq!(plan.dir(2), None);
        // past the cover's length
        assert_eq!(plan.dir(9), None);
    }

    /// The shapes and layers are checked by name (steer.zig:51-55).
    #[test]
    fn the_shape_and_layers_are_checked() {
        let ok = [Layer { id: 1, dir: &A }];
        for bad in [
            Source {
                hidden: 0,
                ..source(&ok)
            },
            Source {
                layers_total: 0,
                ..source(&ok)
            },
            Source {
                layers: &[],
                ..source(&ok)
            },
        ] {
            assert_eq!(init(&bad).err(), Some(Error::BadSteerShape));
        }
        for bad in [Layer { id: 0, dir: &A }, Layer { id: 4, dir: &A }] {
            assert_eq!(init(&source(&[bad])).err(), Some(Error::BadSteerLayer));
        }
        assert_eq!(
            init(&source(&[Layer { id: 1, dir: &[1.0] }])).err(),
            Some(Error::BadSteerWidth)
        );
    }
}
