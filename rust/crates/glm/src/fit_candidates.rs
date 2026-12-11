//! Bounded host candidate dimensions; no engine, memory probe or allocation
//! is made here.
//!
//! Port of `zig/src/families/glm/fit_candidates.zig` (94 lines).

/// The window tier width.
pub const QUANTUM: u32 = 256;
/// The census's cell bound.
pub const MAX_CELLS: u32 = 65536;

/// One census request.
///
/// Upstream: `fit_candidates.zig:6  pub const Input`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input {
    pub upper: u32,
    pub exact: bool,
    pub streams: u32,
    pub fixed: bool,
}

/// One census cell.
///
/// Upstream: `fit_candidates.zig:7  pub const Cell`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub configured_window: u32,
    pub streams: u32,
}

/// The census's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadFitRequest,
    FitCensusTooLarge,
    NoContextCapacity,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadFitRequest => "BadFitRequest",
            Error::FitCensusTooLarge => "FitCensusTooLarge",
            Error::NoContextCapacity => "NoContextCapacity",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// Enumerate the exact upper endpoint, then lower 256-token tiers, with stream
/// counts descending.
///
/// Upstream: `fit_candidates.zig:10  pub const Census`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Census {
    input: Input,
    window: u32,
    streams: u32,
}

impl Census {
    /// Bound the walk before it starts.
    ///
    /// Upstream: `fit_candidates.zig:15  pub fn init`.
    ///
    /// # Errors
    /// [`Error::BadFitRequest`] for a zero endpoint or stream count, and
    /// [`Error::FitCensusTooLarge`] past [`MAX_CELLS`].
    pub fn init(input: Input) -> Result<Census, Error> {
        if input.upper == 0 || input.streams == 0 {
            return Err(Error::BadFitRequest);
        }
        let windows: u64 = if input.exact {
            1
        } else {
            (u64::from(input.upper) + u64::from(QUANTUM) - 1) / u64::from(QUANTUM)
        };
        let counts: u64 = if input.fixed {
            1
        } else {
            u64::from(input.streams)
        };
        if windows * counts > u64::from(MAX_CELLS) {
            return Err(Error::FitCensusTooLarge);
        }
        Ok(Census {
            input,
            window: input.upper,
            streams: input.streams,
        })
    }
}

impl Iterator for Census {
    type Item = Cell;

    /// The next cell, or None once the endpoint is exhausted.
    ///
    /// Upstream: `fit_candidates.zig:23  pub fn next`.
    fn next(&mut self) -> Option<Cell> {
        if self.window == 0 {
            return None;
        }
        let out = Cell {
            configured_window: self.window,
            streams: self.streams,
        };
        if !self.input.fixed && self.streams > 1 {
            self.streams -= 1;
        } else {
            self.streams = self.input.streams;
            self.window = if self.input.exact {
                0
            } else if self.window % QUANTUM != 0 {
                self.window / QUANTUM * QUANTUM
            } else {
                self.window - QUANTUM
            };
        }
        Some(out)
    }
}

/// The existing constructor's reserve and pool constants, never another
/// guessed geometry.
///
/// Upstream: `fit_candidates.zig:40  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub reserve: u32,
    pub max_rows: u32,
    pub pooled: bool,
    pub block: u32,
    pub kpool: u32,
}

/// The advertised, configured and capacity dimensions.
///
/// Upstream: `fit_candidates.zig:41  pub const Dimensions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dimensions {
    pub configured: u32,
    pub capacity: u32,
    pub advertised: u32,
}

/// The dimensions a shape advertises.
///
/// Upstream: `fit_candidates.zig:43  pub fn dimensions`.
///
/// # Errors
/// [`Error::BadFitRequest`] for a zero configured width or row bound (or a
/// pooled shape without a block or pool), [`Error::Overflow`] past u32, and
/// [`Error::NoContextCapacity`] when nothing is advertised.
pub fn dimensions(configured: u32, shape: Shape) -> Result<Dimensions, Error> {
    if configured == 0 || shape.max_rows == 0 {
        return Err(Error::BadFitRequest);
    }
    let capacity = configured
        .checked_add(shape.reserve)
        .ok_or(Error::Overflow)?;
    let tail = shape.max_rows.checked_add(1).ok_or(Error::Overflow)?;
    let usable = if shape.pooled {
        if shape.block == 0 || shape.kpool == 0 {
            return Err(Error::BadFitRequest);
        }
        (capacity / shape.block * shape.block).saturating_sub(shape.kpool)
    } else {
        capacity
    };
    let advertised = configured.min(usable.saturating_sub(tail));
    if advertised == 0 {
        return Err(Error::NoContextCapacity);
    }
    Ok(Dimensions {
        configured,
        capacity,
        advertised,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors fit_candidates.zig:56: the census preserves an unaligned
    /// endpoint then visits every lower tier once.
    #[test]
    fn the_census_preserves_an_unaligned_endpoint_then_every_tier() {
        let mut c = Census::init(Input {
            upper: 513,
            streams: 2,
            exact: false,
            fixed: false,
        })
        .expect("bounded");
        let expected = [
            Cell {
                configured_window: 513,
                streams: 2,
            },
            Cell {
                configured_window: 513,
                streams: 1,
            },
            Cell {
                configured_window: 512,
                streams: 2,
            },
            Cell {
                configured_window: 512,
                streams: 1,
            },
            Cell {
                configured_window: 256,
                streams: 2,
            },
            Cell {
                configured_window: 256,
                streams: 1,
            },
        ];
        for want in expected {
            assert_eq!(c.next(), Some(want));
        }
        assert_eq!(c.next(), None);
        assert_eq!(c.next(), None);
    }

    /// Mirrors fit_candidates.zig:68: an explicit window and fixed streams keep
    /// their exact counts.
    #[test]
    fn the_census_keeps_exact_window_and_fixed_streams() {
        let mut c = Census::init(Input {
            upper: 4097,
            streams: 8,
            exact: true,
            fixed: true,
        })
        .expect("bounded");
        assert_eq!(
            c.next(),
            Some(Cell {
                configured_window: 4097,
                streams: 8
            })
        );
        assert_eq!(c.next(), None);
        c = Census::init(Input {
            upper: 1,
            streams: 1,
            exact: false,
            fixed: true,
        })
        .expect("bounded");
        assert_eq!(c.next().expect("one").configured_window, 1);
        assert_eq!(c.next(), None);
    }

    /// Mirrors fit_candidates.zig:77: the census is bounded before iteration and
    /// u32 extremes never wrap.
    #[test]
    fn the_census_is_bounded_before_iteration() {
        Census::init(Input {
            upper: 131072,
            streams: 128,
            exact: false,
            fixed: false,
        })
        .expect("exactly the bound");
        for input in [
            Input {
                upper: 131073,
                streams: 128,
                exact: false,
                fixed: false,
            },
            Input {
                upper: u32::MAX,
                streams: u32::MAX,
                exact: false,
                fixed: false,
            },
        ] {
            assert_eq!(Census::init(input), Err(Error::FitCensusTooLarge));
        }
        assert_eq!(
            Census::init(Input {
                upper: 0,
                streams: 1,
                exact: false,
                fixed: false
            }),
            Err(Error::BadFitRequest)
        );
    }

    /// Mirrors fit_candidates.zig:84: the dimensions reproduce the existing
    /// pooled and private cache advertisements.
    #[test]
    fn the_dimensions_reproduce_pooled_and_private_advertisements() {
        let mut shape = Shape {
            reserve: 64,
            max_rows: 16,
            pooled: true,
            block: 256,
            kpool: 4,
        };
        assert_eq!(
            dimensions(131072, shape),
            Ok(Dimensions {
                configured: 131072,
                capacity: 131136,
                advertised: 131051
            })
        );
        shape.pooled = false;
        assert_eq!(
            dimensions(131072, shape).expect("private").advertised,
            131072
        );
        shape.pooled = true;
        assert_eq!(dimensions(1, shape), Err(Error::NoContextCapacity));
        assert_eq!(dimensions(u32::MAX, shape), Err(Error::Overflow));
        shape.block = 0;
        assert_eq!(dimensions(4096, shape), Err(Error::BadFitRequest));
    }
}
