//! Descriptive draft provenance; lane availability comes from the same config
//! the round loop reads.
//!
//! Port of `zig/src/core/draft_sources.zig` (46 lines, its walk ported in the
//! test module below). The Zig struct's borrowed name slices become `&'a str`
//! here; ownership stays with the caller's provenance strings.

use crate::config::Config;

/// A named external drafter. Upstream: `draft_sources.zig:10  Sources.Named`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Named<'a> {
    pub kind: &'a str,
    pub name: &'a str,
}

/// Upstream: `draft_sources.zig:5  pub const Sources`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sources<'a> {
    pub copies: bool,
    pub mtp: bool,
    pub drafter: Option<Named<'a>>,
}

impl<'a> Sources<'a> {
    /// Resolve the sources the lane config actually serves: copies need
    /// verification width and either a lone stream's copies or a shared round;
    /// the head needs `family_mtp` and a positive draft width.
    ///
    /// Upstream: `draft_sources.zig:12  pub fn ofLanes`.
    pub fn of_lanes(self, cfg: &Config, streams: u32) -> Sources<'a> {
        let head = cfg.family_mtp && cfg.most_drafts > 0;
        Sources {
            copies: cfg.max_copy > 0 && (cfg.lone_copies || streams > 1),
            mtp: head && self.drafter.is_none(),
            drafter: if head { self.drafter } else { None },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Model;

    struct Case {
        model: Model<'static>,
        rows: u32,
        drafts: u32,
        streams: u32,
        copies: bool,
        mtp: bool,
    }

    impl Default for Case {
        fn default() -> Case {
            Case {
                model: Model::default(),
                rows: 16,
                drafts: 15,
                streams: 1,
                copies: false,
                mtp: false,
            }
        }
    }

    /// Upstream: `draft_sources.zig:22  test "draft sources: lane availability
    /// follows verification width and head controls"`.
    #[test]
    fn lane_availability_follows_verification_width_and_head_controls() {
        let cases = [
            Case::default(),
            Case {
                model: Model { exact_width: 16, ..Model::default() },
                copies: true,
                ..Case::default()
            },
            Case {
                model: Model {
                    exact_width: 16,
                    mtp: true,
                    speculate: true,
                    ..Model::default()
                },
                copies: true,
                mtp: true,
                ..Case::default()
            },
            Case {
                model: Model {
                    exact_width: 16,
                    mtp: true,
                    speculate: true,
                    ..Model::default()
                },
                rows: 1,
                copies: false,
                mtp: false,
                ..Case::default()
            },
            Case {
                model: Model {
                    exact_width: 16,
                    mtp: true,
                    speculate: true,
                    ..Model::default()
                },
                drafts: 0,
                copies: true,
                mtp: false,
                ..Case::default()
            },
            Case {
                model: Model { exact_width: 16, mtp: true, ..Model::default() },
                copies: true,
                mtp: false,
                ..Case::default()
            },
            Case {
                model: Model { exact_width: 16, copy_drafts: false, ..Model::default() },
                copies: false,
                mtp: false,
                ..Case::default()
            },
            Case {
                model: Model { exact_width: 16, lone_copies: false, ..Model::default() },
                copies: false,
                mtp: false,
                ..Case::default()
            },
            Case {
                model: Model { exact_width: 16, lone_copies: false, ..Model::default() },
                streams: 2,
                copies: true,
                mtp: false,
                ..Case::default()
            },
        ];
        for c in cases {
            let cfg = Config::new(&c.model, c.rows, c.drafts).unwrap();
            let got = Sources::default().of_lanes(&cfg, c.streams);
            assert_eq!(c.copies, got.copies);
            assert_eq!(c.mtp, got.mtp);
            assert!(got.drafter.is_none());
            let named = Sources {
                drafter: Some(Named { kind: "DFlash2", name: "example/drafter" }),
                ..Sources::default()
            }
            .of_lanes(&cfg, c.streams);
            assert!(!named.mtp);
            assert_eq!(c.mtp, named.drafter.is_some());
        }
    }
}
