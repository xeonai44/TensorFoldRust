//! Prompt frame capacity follows the chip and an optional validated row count;
//! each prompt chunk chooses its width from the streams that can decode beside
//! it and a background pass's depth, and the native row floor refuses before
//! loading.
//!
//! Port of `zig/src/families/qwen27/prompt_rows.zig` (28 lines),
//! `zig/src/native/qwen27_prompt_rows.zig` (16 lines) and
//! `zig/src/native/qwen27_prompt_floor.zig` (39 lines). The width policy takes
//! owner flags instead of upstream's `anytype` backend (`choose`/`chunk` at
//! `qwen27_prompt_rows.zig:2`/`:11`); tests map the lane backend's owners and
//! fills onto those flags.

use crate::attention_plan as planning;
use crate::gpu_frame as frame;

/// One owner slot's state read by [`choose`] (`qwen27_prompt_rows.zig:3-5`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnerState {
    pub current: bool,
    pub finished: bool,
    pub paused: bool,
    pub filling: bool,
}

/// A background chunk's width at offset `at`: narrower with depth, each about
/// as long (256 at least).
///
/// Upstream: `qwen27_prompt_rows.zig:15  pub fn deep`.
#[must_use]
pub fn deep(width: usize, at: usize) -> usize {
    let scaled = width.min(width.saturating_mul(16384) / at.max(16384));
    (scaled / 128 * 128).max(256)
}

/// Each prompt chunk chooses its width from the streams that can decode beside
/// it, and a background pass's depth.
///
/// Upstream: `qwen27_prompt_rows.zig:2  pub fn choose`.
#[must_use]
pub fn choose(
    owners: &[Option<OwnerState>],
    current_yields: bool,
    chunk: usize,
    tensor_units: bool,
    at: usize,
) -> usize {
    let width = owners
        .iter()
        .flatten()
        .find(|o| !o.current && !o.finished && !o.paused && !o.filling)
        .map_or(chunk, |_| chunk.min(if tensor_units { 512 } else { 128 }));
    if current_yields {
        width.min(deep(chunk, at))
    } else {
        width
    }
}

/// Decoded spans keep the runner's decode bound even when a solo prompt can
/// take its whole frame.
///
/// Upstream: `qwen27_prompt_rows.zig:11  pub fn chunk`.
#[must_use]
pub fn chunk_rows(
    owners: &[Option<OwnerState>],
    current_yields: bool,
    chunk: usize,
    tensor_units: bool,
    decode_rows: u32,
    at: usize,
    decoded: bool,
) -> usize {
    let rows = choose(owners, current_yields, chunk, tensor_units, at);
    if decoded {
        rows.min(decode_rows as usize)
    } else {
        rows
    }
}

/// The native prompt floor (`qwen27_prompt_floor.zig:3 minimum`).
pub const MINIMUM_ROWS: u32 = 128;

/// Where the row count came from (`qwen27_prompt_floor.zig:4 Source`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSource {
    Environment,
    Frame,
}

/// Why `admit`/`environment` refused (`qwen27_prompt_floor.zig`'s error set +
/// text).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FloorError {
    PromptRowsTooSmall(String),
    InvalidEnvironment(String),
}

impl std::fmt::Display for FloorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FloorError::PromptRowsTooSmall(_) => f.write_str("PromptRowsTooSmall"),
            FloorError::InvalidEnvironment(_) => f.write_str("InvalidEnvironment"),
        }
    }
}

impl std::error::Error for FloorError {}

/// The check's refusal (upstream `error.PromptRowsTooSmall`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptRowsTooSmall;

/// `qwen27_prompt_floor.zig:6 check`.
///
/// # Errors
/// [`PromptRowsTooSmall`] below [`MINIMUM_ROWS`].
pub fn floor_check(rows: usize) -> Result<(), PromptRowsTooSmall> {
    if rows < MINIMUM_ROWS as usize {
        Err(PromptRowsTooSmall)
    } else {
        Ok(())
    }
}

/// `qwen27_prompt_floor.zig:10 describe`: the origin and remedy wording.
#[must_use]
pub fn floor_describe(rows: usize, source: RowSource) -> String {
    let (origin, action) = match source {
        RowSource::Environment => (
            "TF_PROMPT_ROWS",
            "Set TF_PROMPT_ROWS to at least 128 (a multiple of 16), or unset it to use the device default.",
        ),
        RowSource::Frame => (
            "model.frame.capacity",
            "Create the model frame with at least 128 rows before attaching native lanes.",
        ),
    };
    format!(
        "native Qwen prompt serving needs at least {MINIMUM_ROWS} prompt rows; {origin} supplied {rows}. {action}"
    )
}

/// `qwen27_prompt_floor.zig:26 admit`.
///
/// # Errors
/// [`FloorError::PromptRowsTooSmall`] with the full `describe` message.
pub fn floor_admit(rows: usize, source: RowSource) -> Result<(), FloorError> {
    if floor_check(rows).is_err() {
        return Err(FloorError::PromptRowsTooSmall(floor_describe(rows, source)));
    }
    Ok(())
}

/// `qwen27_prompt_floor.zig:34 environment`: a whole count below the floor
/// gets the floor's message; any other bad text the environment table's
/// message and `InvalidEnvironment`.
///
/// # Errors
/// [`FloorError`] for a below-floor or malformed `TF_PROMPT_ROWS`.
pub fn floor_environment(value: Option<&str>) -> Result<(), FloorError> {
    let Some(text) = value else {
        return Ok(());
    };
    if tensorfold_core::environment_read::parse("TF_PROMPT_ROWS", Some(text)).is_err() {
        let rows = text.parse::<u32>().unwrap_or(MINIMUM_ROWS);
        if rows < MINIMUM_ROWS {
            return floor_admit(rows as usize, RowSource::Environment);
        }
        return Err(FloorError::InvalidEnvironment(
            tensorfold_core::environment_read::describe("TF_PROMPT_ROWS", text),
        ));
    }
    Ok(())
}

/// With experts, 1,024 on every chip: a chunk reads every expert once, and
/// Ornith's numbers were measured there.
pub fn requested(generation: u32, routed: bool, value: Option<&str>) -> u32 {
    requested_model(generation, routed, false, value)
}

/// SenseNova-Loop opens 2,048-row prompt chunks from M3 (gen 15); Qwen3.5
/// keeps 2,048 on gen 17 and 512 elsewhere.
pub fn requested_model(generation: u32, routed: bool, looped: bool, value: Option<&str>) -> u32 {
    let wide = if looped {
        generation >= 15
    } else {
        generation == 17
    };
    let default: u32 = if routed {
        1024
    } else if wide {
        2048
    } else {
        512
    };
    override_rows(value).unwrap_or(default)
}

/// The frame's request: an override or a routed chunk is taken as is, else
/// the memory-aware default is raised to the plan's rows.
pub fn frame_requested(
    generation: u32,
    routed: bool,
    value: Option<&str>,
    geometry: planning::Geometry,
) -> u32 {
    let wanted = requested(generation, routed, value);
    if override_rows(value).is_some() || routed {
        return wanted;
    }
    (planning::MAX_ROWS as u32).max(geometry.prompt_rows(wanted))
}

/// Only validated values override the memory-aware default: 16 to the
/// frame's rows in steps of 16.
pub fn override_rows(value: Option<&str>) -> Option<u32> {
    let text = value?;
    let n: u32 = text.parse().ok()?;
    if (16..=frame::MAX_ROWS as u32).contains(&n) && n % 16 == 0 {
        Some(n)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chip family decides the default rows: 2,048 on gen 17 (or a looped
    /// M3), 512 elsewhere, 1,024 routed; only a validated value overrides.
    #[test]
    fn the_default_rows_follow_the_chip_and_a_validated_override() {
        assert_eq!(requested(17, false, None), 2048);
        assert_eq!(requested(16, false, None), 512);
        assert_eq!(requested_model(15, false, true, None), 2048);
        assert_eq!(requested(17, true, None), 1024);
        assert_eq!(requested(16, false, Some("1024")), 1024);
        for bad in ["15", "17", "2050", "abc", "1023"] {
            assert_eq!(requested(16, false, Some(bad)), 512, "{bad}");
        }
    }

    /// The frame request keeps an override or a routed chunk and raises the
    /// default to the plan's rows.
    #[test]
    fn the_frame_request_keeps_an_override_and_raises_the_default() {
        let geometry = planning::Geometry::default();
        assert_eq!(frame_requested(16, true, None, geometry), 1024);
        assert_eq!(frame_requested(16, false, Some("64"), geometry), 64);
        assert_eq!(
            frame_requested(16, false, None, geometry),
            (planning::MAX_ROWS as u32).max(geometry.prompt_rows(512))
        );
        // the override's bounds
        assert_eq!(override_rows(Some("16")), Some(16));
        assert_eq!(override_rows(Some("2048")), Some(2048));
        assert_eq!(override_rows(Some("8")), None);
        assert_eq!(override_rows(Some("24")), None);
        assert_eq!(override_rows(Some("2064")), None);
        assert_eq!(override_rows(None), None);
    }

    /// Mirrors `qwen27_rows_test.zig:8`: the qualified shared-prefix frame
    /// keeps each chip's prompt width.
    #[test]
    fn the_qualified_shared_prefix_frame_keeps_each_chips_prompt_width() {
        for (generation, expected) in [
            (13u32, 512u32),
            (14, 512),
            (15, 512),
            (16, 512),
            (17, 2048),
            (18, 512),
        ] {
            let geometry = planning::Geometry {
                shared_prefix: true,
                ..planning::Geometry::default()
            };
            let chosen = frame_requested(generation, false, None, geometry);
            assert_eq!(expected, chosen);
            assert_eq!(
                geometry.prompt_rows(chosen),
                geometry.prompt_rows(requested(generation, false, None))
            );
        }
    }

    /// Mirrors `qwen27_rows_test.zig:20`: deferred loading keeps the real
    /// geometry and the M5 initial frame.
    #[test]
    fn deferred_loading_keeps_the_real_geometry_and_the_m5_initial_frame() {
        assert_eq!(
            128,
            frame_requested(
                0,
                false,
                None,
                planning::Geometry {
                    shared_prefix: false,
                    ..planning::Geometry::default()
                }
            )
        );
        assert_eq!(
            512,
            frame_requested(0, false, None, planning::Geometry::default())
        );
        assert_eq!(
            2048,
            frame_requested(17, false, None, planning::Geometry::default())
        );
        assert_eq!(
            512,
            frame_requested(15, false, None, planning::Geometry::default())
        );
    }

    /// Mirrors `qwen27_rows_test.zig:28`: frame overrides and routed defaults
    /// stay exact on every chip.
    #[test]
    fn frame_overrides_and_routed_defaults_stay_exact_on_every_chip() {
        for generation in [0u32, 13, 14, 15, 16, 17, 18] {
            let geometry = planning::Geometry {
                shared_prefix: generation >= 17,
                ..planning::Geometry::default()
            };
            assert_eq!(1024, frame_requested(generation, true, None, geometry));
            for routed in [false, true] {
                for (value, wanted) in [
                    ("16", 16u32),
                    ("128", 128),
                    ("512", 512),
                    ("1024", 1024),
                    ("2048", 2048),
                ] {
                    assert_eq!(
                        wanted,
                        frame_requested(generation, routed, Some(value), geometry)
                    );
                }
            }
        }
    }

    #[test]
    fn only_the_measured_generation_widens_its_default() {
        for generation in [0u32, 13, 14, 15, 16, 18] {
            assert_eq!(512, requested(generation, false, None));
        }
        assert_eq!(2048, requested(17, false, None));
    }

    #[test]
    fn with_experts_the_default_is_1024_on_every_chip_and_overrides_stay_exact() {
        for generation in [0u32, 13, 16, 17, 18] {
            assert_eq!(1024, requested(generation, true, None));
            assert_eq!(1024, requested(generation, true, Some("15")));
            assert_eq!(512, requested(generation, true, Some("512")));
        }
    }

    #[test]
    fn valid_overrides_stay_exact_and_invalid_ones_use_the_chip_default() {
        for generation in [0u32, 13, 17, 18] {
            let valid = ["16", "128", "512", "1024", "2048"];
            let wanted = [16u32, 128, 512, 1024, 2048];
            for (text, want) in valid.into_iter().zip(wanted) {
                assert_eq!(want, requested(generation, false, Some(text)));
            }
            for text in [
                "",
                "0",
                "15",
                "17",
                "2049",
                "4096",
                "-16",
                "4294967296",
                " 512",
                "no",
            ] {
                assert_eq!(
                    if generation == 17 { 2048 } else { 512 },
                    requested(generation, false, Some(text))
                );
            }
        }
    }

    #[test]
    fn looped_sense_nova_loop_widens_its_default_from_generation_15() {
        for generation in [0u32, 13, 14] {
            assert_eq!(512, requested_model(generation, false, true, None));
        }
        for generation in [15u32, 16, 17, 18] {
            assert_eq!(2048, requested_model(generation, false, true, None));
        }
        for generation in [0u32, 15, 17] {
            assert_eq!(1024, requested_model(generation, true, true, None));
        }
    }

    #[derive(Clone, Copy)]
    struct Owner {
        finished: bool,
        paused: bool,
        filling: bool,
    }

    struct Widths {
        owners: Vec<Option<Owner>>,
        current: usize,
        chunk: usize,
        slots: usize,
        units: bool,
        decode_rows: u32,
    }

    impl Widths {
        fn states(&self) -> Vec<Option<OwnerState>> {
            self.owners[..self.slots]
                .iter()
                .enumerate()
                .map(|(i, o)| {
                    o.map(|owner| OwnerState {
                        current: i == self.current,
                        finished: owner.finished,
                        paused: owner.paused,
                        filling: owner.filling,
                    })
                })
                .collect()
        }

        fn choose(&self, at: usize) -> usize {
            super::choose(&self.states(), false, self.chunk, self.units, at)
        }

        fn chunk(&self, at: usize, decoded: bool) -> usize {
            chunk_rows(
                &self.states(),
                false,
                self.chunk,
                self.units,
                self.decode_rows,
                at,
                decoded,
            )
        }
    }

    fn owner() -> Option<Owner> {
        Some(Owner {
            finished: false,
            paused: false,
            filling: false,
        })
    }

    /// Mirrors `qwen27_rows_test.zig:86`: a decoder arriving between chunks
    /// caps the next one and leaving widens it.
    #[test]
    fn a_decoder_arriving_between_chunks_caps_the_next_one_and_leaving_widens_it() {
        let mut b = Widths {
            owners: vec![owner(), None, None],
            current: 0,
            chunk: 2048,
            slots: 3,
            units: true,
            decode_rows: 2048,
        };
        assert_eq!(2048, b.choose(0));
        b.owners[1] = owner();
        b.owners[1].as_mut().unwrap().filling = true;
        assert_eq!(2048, b.choose(0));
        b.owners[1].as_mut().unwrap().filling = false;
        assert_eq!(512, b.choose(0));
        b.owners[1].as_mut().unwrap().paused = true;
        assert_eq!(2048, b.choose(0));
        b.owners[1].as_mut().unwrap().paused = false;
        assert_eq!(512, b.choose(0));
        b.owners[1].as_mut().unwrap().finished = true;
        assert_eq!(2048, b.choose(0));
        b.owners[1].as_mut().unwrap().finished = false;
        for capacity in [16usize, 128, 256, 512, 1024, 2048] {
            b.chunk = capacity;
            assert_eq!(capacity.min(512), b.choose(0));
        }
        b.chunk = 2048;
        b.owners[1] = None;
        b.owners[2] = owner();
        b.slots = 2;
        assert_eq!(2048, b.choose(0));
        b.slots = 3;
        assert_eq!(512, b.choose(0));
        b.owners[2] = None;
        assert_eq!(2048, b.choose(0));
    }

    /// Mirrors `qwen27_rows_test.zig:124`: a background pass narrows its
    /// chunks with depth and a foreground one does not.
    #[test]
    fn a_background_pass_narrows_its_chunks_with_depth_and_a_foreground_one_does_not() {
        let mut b = Widths {
            owners: vec![owner(), None, None],
            current: 0,
            chunk: 2048,
            slots: 3,
            units: true,
            decode_rows: 2048,
        };
        let background =
            |b: &Widths, at: usize| super::choose(&b.states(), true, b.chunk, b.units, at);
        assert_eq!(2048, b.choose(120000));
        for at in [0usize, 16384] {
            assert_eq!(2048, background(&b, at));
        }
        assert_eq!(1664, background(&b, 20000)); // 1677, a whole 128 rows
        assert_eq!(1024, background(&b, 32768));
        assert_eq!(256, background(&b, 131072));
        assert_eq!(256, background(&b, 262144)); // never below 256
        b.chunk = 128;
        assert_eq!(128, background(&b, 131072));
        b.chunk = 2048;
        b.owners[1] = owner();
        assert_eq!(512, background(&b, 20000));
        assert_eq!(256, background(&b, 131072));
        // `deep` itself: width ceiling and rounding to 128 (never below 256).
        assert_eq!(2048, deep(2048, 0));
        assert_eq!(2048, deep(2048, 16384));
        assert_eq!(1664, deep(2048, 20000));
        assert_eq!(1024, deep(2048, 32768));
        assert_eq!(256, deep(2048, 262144));
        assert_eq!(256, deep(128, 131072));
    }

    /// Mirrors `qwen27_rows_test.zig:155`: a below-floor setting refuses
    /// before the loader with its value, origin and remedy.
    #[test]
    fn a_below_floor_setting_refuses_before_the_loader_with_its_value_origin_and_remedy() {
        for value in ["0", "1", "16", "17", "32", "64", "112", "127"] {
            let err = floor_environment(Some(value)).expect_err("below floor");
            let FloorError::PromptRowsTooSmall(why) = err else {
                panic!("expected PromptRowsTooSmall");
            };
            assert!(why.contains("at least 128 prompt rows"));
            assert!(why.contains(&format!("TF_PROMPT_ROWS supplied {value}.")));
            assert!(why.contains("unset it to use the device default"));
        }
    }

    /// Mirrors `qwen27_rows_test.zig:174`: exactly the serving floor reaches
    /// the loader and keeps the requested capacity.
    #[test]
    fn exactly_the_serving_floor_reaches_the_loader_and_keeps_the_requested_capacity() {
        floor_environment(Some("128")).unwrap();
        floor_environment(None).unwrap();
        assert_eq!(128, requested(13, false, Some("128")));
        assert_eq!(16, requested(13, false, Some("16")));
    }

    /// Mirrors `qwen27_rows_test.zig:183`: a caller-created narrow frame names
    /// frame capacity rather than an unrelated environment.
    #[test]
    fn a_caller_created_narrow_frame_names_frame_capacity_rather_than_an_environment() {
        let err = floor_admit(64, RowSource::Frame).expect_err("narrow frame");
        assert_eq!(err.to_string(), "PromptRowsTooSmall");
        let FloorError::PromptRowsTooSmall(why) = err else {
            panic!("expected PromptRowsTooSmall");
        };
        assert_eq!(
            why,
            "native Qwen prompt serving needs at least 128 prompt rows; model.frame.capacity supplied 64. Create the model frame with at least 128 rows before attaching native lanes."
        );
        assert!(floor_check(128).is_ok());
    }

    /// Mirrors `qwen27_rows_test.zig:194`: malformed and over-cap native
    /// settings refuse before loading.
    #[test]
    fn malformed_and_over_cap_native_settings_refuse_before_loading() {
        for value in ["no", " 512", "129", "2049", "4096", "4294967296"] {
            let err = floor_environment(Some(value)).expect_err("malformed");
            let FloorError::InvalidEnvironment(why) = err else {
                panic!("expected InvalidEnvironment");
            };
            assert!(why.contains("TF_PROMPT_ROWS="));
            assert!(why.contains("128 to 2048"));
        }
    }

    /// Mirrors `qwen27_rows_test.zig:207`: empty or whitespace-only settings
    /// are unset and reach the loader.
    #[test]
    fn empty_or_whitespace_only_settings_are_unset_and_reach_the_loader() {
        for value in ["", " ", "\t\n"] {
            floor_environment(Some(value)).unwrap();
        }
    }

    /// Mirrors `qwen27_rows_test.zig:214`: pre-M5 decoded spans and a live
    /// decoder keep the 128-row bound.
    #[test]
    fn pre_m5_decoded_spans_and_a_live_decoder_keep_the_128_row_bound() {
        let mut b = Widths {
            owners: vec![owner(), None, None],
            current: 0,
            chunk: 2048,
            slots: 3,
            units: true,
            decode_rows: 2048,
        };
        for units in [false, true] {
            b.units = units;
            b.decode_rows = if units { 2048 } else { 128 };
            b.owners[1] = None;
            assert_eq!(2048, b.choose(0));
            assert_eq!(b.decode_rows as usize, b.chunk(0, true));
            b.owners[1] = owner();
            assert_eq!(if units { 512 } else { 128 }, b.choose(0));
            assert_eq!(if units { 512 } else { 128 }, b.chunk(0, true));
            b.owners[1].as_mut().unwrap().paused = true;
            assert_eq!(2048, b.choose(0));
            b.owners[1].as_mut().unwrap().paused = false;
        }
    }

    /// Mirrors `qwen27_speed_test.zig:44`: prompt parts fit the actual fused
    /// or unfused attention plan for every chain chunk.
    #[test]
    fn prompt_parts_fit_the_actual_fused_or_unfused_attention_plan() {
        let parents: Vec<i32> = (0..2048i32).map(|i| i - 1).collect();
        for tensor in [true, false] {
            for fuse in [true, false] {
                for wide in [false, true] {
                    let geometry = planning::Geometry {
                        shared_prefix: tensor,
                        fuse_chain: fuse,
                        wide_prompt: wide,
                        ..planning::Geometry::default()
                    };
                    for requested in [16u32, 128, 129, 512, 2048] {
                        let part = geometry.prompt_rows(requested);
                        let want = requested.min(if fuse && (tensor || wide) {
                            crate::gpu_frame::MAX_ROWS as u32
                        } else {
                            planning::MAX_ROWS as u32
                        });
                        assert_eq!(want, part);
                        for length in [128u32, 129, 512, 2051] {
                            let mut at = 0u32;
                            while at < length {
                                let n = part.min(length - at) as usize;
                                let plan = planning::Plan::init(
                                    &[planning::Window {
                                        parents: &parents[..n],
                                        start: at,
                                        capacity: 4096,
                                    }],
                                    geometry,
                                )
                                .unwrap();
                                assert_eq!(plan.rows, n as u32);
                                at += n as u32;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Mirrors `qwen27_speed_test.zig:121`: only solo prompt chains may
    /// exceed the unfused tree row bound; a tree at 129 rows, a non-solo
    /// chain at 129 rows, and a two-stream 129-row round refuse.
    #[test]
    fn only_solo_prompt_chains_may_exceed_the_unfused_tree_row_bound() {
        let mut parents: Vec<i32> = (0..2048i32).map(|i| i - 1).collect();
        let g = planning::Geometry {
            shared_prefix: false,
            solo_prompt: true,
            ..planning::Geometry::default()
        };
        for n in [512u32, 2048] {
            assert_eq!(n, g.prompt_rows(n));
            let plan = planning::Plan::init(
                &[planning::Window {
                    parents: &parents[..n as usize],
                    start: 8192,
                    capacity: 32768,
                }],
                g,
            )
            .unwrap();
            assert_eq!(n, plan.rows);
            assert!(!plan.fused);
            assert_eq!(8192 + n as i32 - 1, plan.positions[n as usize - 1]);
        }
        parents[128] = 0;
        assert_eq!(
            planning::Plan::init(
                &[planning::Window {
                    parents: &parents[..129],
                    start: 0,
                    capacity: 4096,
                }],
                g,
            )
            .err(),
            Some(planning::Error::AttentionCapacity)
        );
        parents[128] = 127;
        assert_eq!(
            planning::Plan::init(
                &[planning::Window {
                    parents: &parents[..129],
                    start: 0,
                    capacity: 4096,
                }],
                planning::Geometry {
                    shared_prefix: false,
                    ..planning::Geometry::default()
                },
            )
            .err(),
            Some(planning::Error::AttentionCapacity)
        );
        assert_eq!(
            planning::Plan::init(
                &[
                    planning::Window {
                        parents: &parents[..64],
                        start: 0,
                        capacity: 4096,
                    },
                    planning::Window {
                        parents: &parents[..65],
                        start: 0,
                        capacity: 4096,
                    },
                ],
                g,
            )
            .err(),
            Some(planning::Error::AttentionRows)
        );
    }
}
