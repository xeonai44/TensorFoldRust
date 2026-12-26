//! FastH3's sampling schedule: the checkpoint's rungs or N spread from its
//! first, the sigma shifts and the step plan.
//!
//! Port of `zig/src/families/h3/schedule.zig` (235 lines).

use serde_json::Value;

use crate::geometry;

/// Keyframe rows are held at this timestep for every step
/// (schedule.zig:6).
pub const KEYFRAME_NOISE: f32 = 0.999;
/// One modulation line per (timestep, modality): 0 video, 1 text, 2 audio
/// (schedule.zig:8).
pub const MODALITIES: usize = 3;
/// Held reference audio rows are clean and pinned at this timestep
/// (schedule.zig:110).
pub const AUDIO_CONDITION: f32 = 1.0;

/// The schedule's refusals: its own, the contract's, and the geometry's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3BadSchedule,
    H3HeldAudioExceedsTotal,
    BadContract,
    NoShift,
    H3BadDimension,
    H3RowCountOverflow,
    H3BufferSizeOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3BadSchedule => "H3BadSchedule",
            Error::H3HeldAudioExceedsTotal => "H3HeldAudioExceedsTotal",
            Error::BadContract => "BadContract",
            Error::NoShift => "NoShift",
            Error::H3BadDimension => "H3BadDimension",
            Error::H3RowCountOverflow => "H3RowCountOverflow",
            Error::H3BufferSizeOverflow => "H3BufferSizeOverflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<geometry::Error> for Error {
    fn from(e: geometry::Error) -> Self {
        match e {
            geometry::Error::H3BadDimension => Error::H3BadDimension,
            geometry::Error::H3RowCountOverflow => Error::H3RowCountOverflow,
            geometry::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            _ => Error::H3BadSchedule,
        }
    }
}

/// How a FastH3 checkpoint was trained to be sampled: its unshifted rungs and
/// the two sigma shifts (schedule.zig:11).
#[derive(Clone, Debug, PartialEq)]
pub struct Contract {
    pub nodes: Vec<f64>,
    pub video_shift: f64,
    pub audio_shift: f64,
}

/// A JSON number as f64 (schedule.zig:13).
fn number(v: &Value) -> Result<f64, Error> {
    v.as_f64().ok_or(Error::BadContract)
}

/// `fastvideo_inference.json`; a preview checkpoint leaves a shift to its
/// scheduler folder, given as that JSON (schedule.zig:22).
///
/// # Errors
/// A malformed contract, no shift, or a bad rung list.
pub fn contract(
    json: &str,
    video_folder: Option<&str>,
    audio_folder: Option<&str>,
) -> Result<Contract, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::BadContract)?;
    if !doc.is_object() {
        return Err(Error::BadContract);
    }
    let field = doc.get("dmd_denoising_steps").ok_or(Error::BadContract)?;
    let steps = field.as_array().ok_or(Error::BadContract)?;
    if steps.is_empty() {
        return Err(Error::H3BadSchedule);
    }
    let _ = geometry::product(&[steps.len(), std::mem::size_of::<f64>()])?;
    let nodes: Vec<f64> = steps
        .iter()
        .map(|s| Ok(number(s)? / 1000.0))
        .collect::<Result<_, Error>>()?;
    valid_nodes(&nodes)?;
    Ok(Contract {
        nodes,
        video_shift: shift(&doc, "video_scheduler_shift", video_folder)?,
        audio_shift: shift(&doc, "audio_scheduler_shift", audio_folder)?,
    })
}

/// The shift a document names, else the scheduler folder's (schedule.zig:36).
fn shift(doc: &Value, key: &str, folder: Option<&str>) -> Result<f64, Error> {
    if let Some(v) = doc.get(key) {
        return number(v);
    }
    let text = folder.ok_or(Error::NoShift)?;
    let config: Value = serde_json::from_str(text).map_err(|_| Error::BadContract)?;
    if !config.is_object() {
        return Err(Error::BadContract);
    }
    number(config.get("shift").ok_or(Error::NoShift)?)
}

/// `n` rungs spread evenly from the first of `nodes` towards 0, as the
/// exporter's `--steps` does (schedule.zig:45).
///
/// # Errors
/// A bad rung list, a zero count, or an overflow.
pub fn spread(nodes: &[f64], n: usize) -> Result<Vec<f64>, Error> {
    valid_nodes(nodes)?;
    geometry::dimension(n)?;
    let _ = geometry::product(&[n, std::mem::size_of::<f64>()])?;
    if n == nodes.len() {
        return Ok(nodes.to_vec());
    }
    Ok((0..n)
        .map(|i| nodes[0] * (1.0 - i as f64 / n as f64))
        .collect())
}

/// Sigmas (n + 1, the last 0) and the timesteps the model sees (n), in f32
/// (schedule.zig:56).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Schedule {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl Schedule {
    /// A distilled model's rungs: shifted in f64 and cast once, as FastVideo
    /// does (schedule.zig:61).
    ///
    /// # Errors
    /// A bad rung list, a bad shift, or an overflow.
    pub fn from_nodes(nodes: &[f64], s: f64) -> Result<Schedule, Error> {
        valid_nodes(nodes)?;
        valid_shift(s)?;
        let points = geometry::sum(&[nodes.len(), 1])?;
        let _ = geometry::product(&[points, 4])?;
        let sigmas: Vec<f32> = (0..points)
            .map(|i| {
                let raw = if i < nodes.len() { nodes[i] } else { 0.0 };
                (s * raw / (1.0 + (s - 1.0) * raw)) as f32
            })
            .collect();
        let timesteps: Vec<f32> = sigmas[..nodes.len()].iter().map(|sg| 1.0 - sg).collect();
        Ok(Schedule { sigmas, timesteps })
    }

    /// The released model's grid: torch's f32 `linspace(1, 0, points)`,
    /// shifted in f32, repeats dropped (schedule.zig:77).
    ///
    /// # Errors
    /// Fewer than two points, a bad shift, or an overflow.
    pub fn from_points(points: usize, s: f32) -> Result<Schedule, Error> {
        if points < 2 {
            return Err(Error::H3BadSchedule);
        }
        geometry::dimension(points)?;
        valid_shift(f64::from(s))?;
        let _ = geometry::product(&[points, 4])?;
        let step: f32 = -1.0 / (points - 1) as f32;
        let half = points / 2;
        let mut values: Vec<f32> = Vec::new();
        for i in 0..points {
            let fi = i as f64;
            let base: f32 = if i < half {
                (1.0 + f64::from(step) * fi) as f32
            } else {
                (-f64::from(step) * (points - 1 - i) as f64) as f32
            };
            let shifted = (s * base) / (1.0 + (s - 1.0) * base);
            if values.last() != Some(&shifted) {
                values.push(shifted);
            }
        }
        let timesteps: Vec<f32> = values[..values.len() - 1]
            .iter()
            .map(|sg| 1.0 - sg)
            .collect();
        Ok(Schedule {
            sigmas: values,
            timesteps,
        })
    }

    /// Step `i`'s Euler pair: the sigma the model saw and the grid's ratio
    /// (schedule.zig:98).
    #[must_use]
    pub fn euler(&self, i: usize) -> [f32; 2] {
        [1.0 - self.timesteps[i], self.sigmas[i + 1] / self.sigmas[i]]
    }
}

/// Rows in the engine's order (text, keyframe, audio with held audio first,
/// video); `hold` keeps all but audio still (schedule.zig:104).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub text: usize,
    pub condition: usize,
    pub audio: usize,
    pub held_audio: usize,
    pub video: usize,
    pub hold: bool,
}

/// The distinct timesteps of a run, sorted, and for every step each row's
/// index into them (schedule.zig:107).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub table: Vec<f32>,
    pub index: Vec<i32>,
}

/// One row's timestep (schedule.zig:112).
fn row_time(r: Rows, row: usize, video_t: f32, audio_t: f32) -> f32 {
    let audio_at = r.text + r.condition;
    let audio_rows = row >= audio_at && row < audio_at + r.audio;
    if r.hold && !audio_rows {
        return KEYFRAME_NOISE;
    }
    if row < r.text {
        return video_t;
    }
    if row < audio_at {
        return video_t.max(KEYFRAME_NOISE);
    }
    if row < audio_at + r.held_audio {
        return AUDIO_CONDITION;
    }
    if row < audio_at + r.audio {
        return audio_t;
    }
    video_t
}

/// The step plan (schedule.zig:123).
///
/// # Errors
/// Held audio past the total, no rows, mismatched or non-finite step values,
/// or an overflow.
pub fn plan(r: Rows, video: &[f32], audio: &[f32]) -> Result<Plan, Error> {
    if r.held_audio > r.audio {
        return Err(Error::H3HeldAudioExceedsTotal);
    }
    let rows = geometry::sum(&[r.text, r.condition, r.audio, r.video])?;
    geometry::dimension(rows)?;
    if video.is_empty() || video.len() != audio.len() {
        return Err(Error::H3BadSchedule);
    }
    let lines = geometry::product(&[video.len(), 4, MODALITIES])?;
    geometry::dimension(lines)?;
    let _ = geometry::product(&[video.len(), rows, 4])?;
    for (vt, at) in video.iter().zip(audio) {
        if !vt.is_finite() || !at.is_finite() || *vt < 0.0 || *vt > 1.0 || *at < 0.0 || *at > 1.0 {
            return Err(Error::H3BadSchedule);
        }
    }
    let mut seen: Vec<f32> = Vec::new();
    for (vt, at) in video.iter().zip(audio) {
        for (k, t) in [
            *vt,
            if r.hold {
                KEYFRAME_NOISE
            } else {
                vt.max(KEYFRAME_NOISE)
            },
            *at,
            AUDIO_CONDITION,
        ]
        .into_iter()
        .enumerate()
        {
            // only the kinds of row this run has
            if (k == 1 && r.condition == 0 && !r.hold)
                || (k == 3 && r.held_audio == 0)
                || (k == 0 && r.hold)
            {
                continue;
            }
            if !seen.contains(&t) {
                seen.push(t);
            }
        }
    }
    seen.sort_by(f32::total_cmp);
    let mut index = vec![0i32; video.len() * rows];
    for (step, (vt, at)) in video.iter().zip(audio).enumerate() {
        for row in 0..rows {
            let t = row_time(r, row, *vt, *at);
            index[step * rows + row] =
                seen.iter()
                    .position(|x| *x == t)
                    .expect("every row time is in the table") as i32;
        }
    }
    Ok(Plan { table: seen, index })
}

/// A rung list: one to 2^31-1 finite values in (0, 1] (schedule.zig:213).
fn valid_nodes(nodes: &[f64]) -> Result<(), Error> {
    if nodes.is_empty() {
        return Err(Error::H3BadSchedule);
    }
    geometry::dimension(nodes.len())?;
    for n in nodes {
        if !n.is_finite() || *n <= 0.0 || *n > 1.0 {
            return Err(Error::H3BadSchedule);
        }
    }
    Ok(())
}

/// A positive finite shift (schedule.zig:219).
fn valid_shift(s: f64) -> Result<(), Error> {
    if !s.is_finite() || s <= 0.0 {
        return Err(Error::H3BadSchedule);
    }
    Ok(())
}

/// An externally supplied schedule's lengths and values (schedule.zig:223).
///
/// # Errors
/// [`Error::H3BadSchedule`] for a bad length or a non-finite/out-of-range
/// value.
pub fn validate(s: &Schedule) -> Result<(), Error> {
    if s.timesteps.is_empty() || s.sigmas.is_empty() || s.sigmas.len() - 1 != s.timesteps.len() {
        return Err(Error::H3BadSchedule);
    }
    for (i, t) in s.timesteps.iter().enumerate() {
        if !t.is_finite()
            || *t < 0.0
            || *t >= 1.0
            || !s.sigmas[i].is_finite()
            || s.sigmas[i] <= 0.0
            || !s.sigmas[i + 1].is_finite()
            || s.sigmas[i + 1] < 0.0
        {
            return Err(Error::H3BadSchedule);
        }
    }
    Ok(())
}

/// The grid points a step count needs (schedule.zig:232).
///
/// # Errors
/// A zero count or an overflow.
pub fn points_for_steps(n: usize) -> Result<usize, Error> {
    geometry::dimension(n)?;
    Ok(geometry::sum(&[n, 1])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `schedule.zig:147  test "FastH3 8-Step V2's contract gives
    /// the exporter's Euler pairs, and 4 spread rungs fall evenly"`.
    #[test]
    #[expect(
        clippy::excessive_precision,
        reason = "upstream's recorded f32 values, kept verbatim"
    )]
    fn fast_h3_8_step_v2s_contract_gives_the_exporters_euler_pairs_and_4_spread_rungs_fall_evenly()
    {
        let json = "{\"dmd_denoising_steps\": [999, 874, 749, 624, 500, 375, 250, 125], \"video_scheduler_shift\": 10.0, \"audio_scheduler_shift\": 3.0}";
        let c = contract(json, None, None).unwrap();
        let v = Schedule::from_nodes(&c.nodes, c.video_shift).unwrap();
        assert_eq!(v.timesteps.len(), 8);
        assert_eq!(v.sigmas[8], 0.0);
        // sigma 0.999 shifted by 10: 9.99 / 9.991
        assert_eq!(v.sigmas[0], (9.99f64 / 9.991f64) as f32);
        assert_eq!(1.0 - v.sigmas[0], v.timesteps[0]);
        // the exporter's (seen, ratio) pairs for this checkpoint, video then
        // audio, as its case file holds them
        let want_video: [[f32; 2]; 8] = [
            [0.9998999238014221, 0.9858870506286621],
            [0.9857884049415588, 0.9815242886543274],
            [0.9675752520561218, 0.974774956703186],
            [0.9431681036949158, 0.9638694524765015],
            [0.9090909361839294, 0.9428571462631226],
            [0.8571428656578064, 0.8974359035491943],
            [0.7692307829856873, 0.7647058963775635],
            [0.5882353186607361, 0.0],
        ];
        let want_audio: [[f32; 2]; 8] = [
            [0.9996664524078369, 0.9544668197631836],
            [0.9541484713554382, 0.9427459836006165],
            [0.8995196223258972, 0.9257609844207764],
            [0.8327401876449585, 0.9006410241127014],
            [0.75, 0.8571428656578064],
            [0.6428571343421936, 0.7777777910232544],
            [0.5, 0.6000000238418579],
            [0.30000001192092896, 0.0],
        ];
        let au = Schedule::from_nodes(&c.nodes, c.audio_shift).unwrap();
        for (i, (wv, wa)) in want_video.iter().zip(&want_audio).enumerate() {
            assert_eq!(v.euler(i), *wv);
            assert_eq!(au.euler(i), *wa);
        }
        let four = spread(&c.nodes, 4).unwrap();
        assert_eq!(four, [0.999, 0.999 * 0.75, 0.999 * 0.5, 0.999 * 0.25]);
    }

    /// Upstream: `schedule.zig:171  test "the released model's grid equals
    /// the Python schedule for 9 and 31 points"`.
    #[test]
    #[expect(
        clippy::excessive_precision,
        reason = "upstream's recorded f32 values, kept verbatim"
    )]
    fn the_released_models_grid_equals_the_python_schedule_for_9_and_31_points() {
        let nine = Schedule::from_points(9, 3.0).unwrap();
        assert_eq!(
            nine.sigmas[0..5],
            [
                1.0,
                0.9545454382896423,
                0.8999999761581421,
                0.8333333134651184,
                0.75
            ]
        );
        assert_eq!(nine.sigmas[6..], [0.5, 0.30000001192092896, 0.0]);
        assert_eq!(
            nine.timesteps[0..3],
            [0.0, 0.045454561710357666, 0.10000002384185791]
        );
        let many = Schedule::from_points(31, 12.0).unwrap();
        assert_eq!(many.sigmas.len(), 31);
        assert_eq!(
            many.sigmas[0..5],
            [
                1.0,
                0.9971346259117126,
                0.9940828680992126,
                0.9908256530761719,
                0.9873417019844055
            ]
        );
        assert_eq!(
            many.sigmas[28..],
            [0.46153849363327026, 0.292682945728302, 0.0]
        );
    }

    /// Upstream: `schedule.zig:184  test "a held picture: every row but the
    /// generated audio at the keyframe level"`.
    #[test]
    fn a_held_picture_every_row_but_the_generated_audio_at_the_keyframe_level() {
        let r = Rows {
            text: 1,
            audio: 2,
            video: 1,
            hold: true,
            ..Rows::default()
        };
        let p = plan(r, &[0.5, 0.75], &[0.25, 0.5]).unwrap();
        assert_eq!(p.table, [0.25, 0.5, 0.999]);
        assert_eq!(p.index, [2, 0, 0, 2, 2, 1, 1, 2]);
    }

    /// Upstream: `schedule.zig:193  test "a preview contract takes its shifts
    /// from the scheduler folders"`.
    #[test]
    fn a_preview_contract_takes_its_shifts_from_the_scheduler_folders() {
        let c = contract(
            "{\"dmd_denoising_steps\": [999, 500]}",
            Some("{\"shift\": 12.0}"),
            Some("{\"shift\": 3}"),
        )
        .unwrap();
        assert_eq!(c.video_shift, 12.0);
        assert_eq!(c.audio_shift, 3.0);
        assert_eq!(
            contract("{\"dmd_denoising_steps\": [999]}", None, None).err(),
            Some(Error::NoShift)
        );
    }

    /// Upstream: `schedule.zig:202  test "the plan: keyframe rows held at
    /// 0.999, held audio at 1, one sorted table of distinct timesteps"`.
    #[test]
    fn the_plan_keyframe_rows_held_at_0999_held_audio_at_1_one_sorted_table() {
        let r = Rows {
            text: 1,
            condition: 1,
            audio: 2,
            held_audio: 1,
            video: 1,
            hold: false,
        };
        let p = plan(r, &[0.5, 0.75], &[0.25, 0.5]).unwrap();
        assert_eq!(p.table, [0.25, 0.5, 0.75, 0.999, 1.0]);
        // step 0: text 0.5, keyframe 0.999, held audio 1, audio 0.25, video 0.5
        assert_eq!(p.index[0..5], [1, 3, 4, 0, 1]);
        assert_eq!(p.index[5..10], [2, 3, 4, 1, 2]);
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use crate::modulation_shape as m;
    use tensorfold_safetensors::{DType, Entry};

    fn entry(shape: &[usize]) -> Entry {
        Entry {
            dtype: DType::BF16,
            shape: shape.to_vec(),
            start: 0,
            end: 0,
        }
    }

    /// Mirrors `schedule_geometry_test.zig:12  test "H3 schedule geometry rejects empty nodes counts and invalid points"`.
    #[test]
    fn h3_schedule_geometry_rejects_empty_nodes_counts_and_invalid_points() {
        assert_eq!(Err(Error::H3BadSchedule), spread(&[], 1));
        assert_eq!(Err(Error::H3BadDimension), spread(&[0.5], 0));
        for n in [0usize, 1] {
            assert_eq!(Err(Error::H3BadSchedule), Schedule::from_points(n, 3.0));
        }
        assert_eq!(
            Err(Error::H3RowCountOverflow),
            points_for_steps(i32::MAX as usize)
        );
        assert_eq!(Ok(2), points_for_steps(1));
        Schedule::from_points(2, 3.0).unwrap();
        assert_eq!(Err(Error::H3BadSchedule), Schedule::from_nodes(&[], 3.0));
        for n in [-1.0, 0.0, 1.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                Err(Error::H3BadSchedule),
                Schedule::from_nodes(&[n], 3.0)
            );
        }
        for shift in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(
                Err(Error::H3BadSchedule),
                Schedule::from_nodes(&[1.0], shift)
            );
        }
        assert_eq!(Err(Error::BadContract), contract("[]", None, None));
        assert_eq!(
            Err(Error::BadContract),
            contract(r#"{"dmd_denoising_steps":4}"#, None, None)
        );
    }

    /// Mirrors `schedule_geometry_test.zig:29  test "H3 schedule plan refuses mismatched schedules held rows sums and invalid timesteps"`.
    #[test]
    fn h3_schedule_plan_refuses_mismatched_schedules_held_rows_sums_and_invalid_timesteps() {
        let r = Rows {
            text: 1,
            audio: 1,
            video: 1,
            ..Rows::default()
        };
        assert_eq!(Err(Error::H3BadSchedule), plan(r, &[], &[]));
        assert_eq!(Err(Error::H3BadSchedule), plan(r, &[0.5], &[]));
        let held = Rows {
            held_audio: 2,
            ..r
        };
        assert_eq!(
            Err(Error::H3HeldAudioExceedsTotal),
            plan(held, &[0.5], &[0.5])
        );
        let huge = Rows {
            text: usize::MAX,
            ..r
        };
        assert_eq!(
            Err(Error::H3RowCountOverflow),
            plan(huge, &[0.5], &[0.5])
        );
        for v in [-1.0f32, 1.1, f32::NAN, f32::INFINITY] {
            assert_eq!(Err(Error::H3BadSchedule), plan(r, &[v], &[0.5]));
        }
        plan(r, &[0.0, 1.0], &[1.0, 0.0]).unwrap();
    }

    /// Mirrors `schedule_geometry_test.zig:45  test "H3 external schedule slices checked before Euler indexing"`.
    #[test]
    fn h3_external_schedule_slices_checked_before_euler_indexing() {
        let mut v = Schedule::from_points(2, 3.0).unwrap();
        validate(&v).unwrap();
        v.sigmas.truncate(1);
        assert_eq!(Err(Error::H3BadSchedule), validate(&v));
        let mut v = Schedule::from_points(2, 3.0).unwrap();
        v.sigmas[0] = 0.0;
        assert_eq!(Err(Error::H3BadSchedule), validate(&v));
        v.sigmas[0] = 1.0;
        v.timesteps[0] = f32::NAN;
        assert_eq!(Err(Error::H3BadSchedule), validate(&v));
    }

    /// Mirrors `schedule_geometry_test.zig:58  test "H3 embedding shape refuses zero odd rank and mismatched widths"`.
    #[test]
    fn h3_embedding_shape_refuses_zero_odd_rank_and_mismatched_widths() {
        m::embedding(&entry(&[4, 2]), &entry(&[4]), &entry(&[8, 4]), &entry(&[8]), 1).unwrap();
        assert_eq!(
            Err(m::Error::H3BadEmbeddingShape),
            m::embedding(&entry(&[4]), &entry(&[4]), &entry(&[8, 4]), &entry(&[8]), 1)
        );
        assert_eq!(
            Err(m::Error::H3BadDimension),
            m::embedding(&entry(&[4, 0]), &entry(&[4]), &entry(&[8, 4]), &entry(&[8]), 1)
        );
        assert_eq!(
            Err(m::Error::H3BadEmbeddingShape),
            m::embedding(&entry(&[4, 3]), &entry(&[4]), &entry(&[8, 4]), &entry(&[8]), 1)
        );
        assert_eq!(
            Err(m::Error::H3BadEmbeddingShape),
            m::embedding(&entry(&[4, 2]), &entry(&[4]), &entry(&[8, 3]), &entry(&[8]), 1)
        );
        assert_eq!(Ok(8), m::linear(4, 8, 4, 2, 2));
        assert_eq!(
            Err(m::Error::H3BadEmbeddingShape),
            m::linear(3, 8, 4, 2, 2)
        );
        assert_eq!(
            Err(m::Error::H3BadEmbeddingShape),
            m::linear(4, 7, 4, 2, 2)
        );
    }

    /// Mirrors `schedule_geometry_test.zig:74  test "H3 reschedule tables and projection products checked before buffers"`.
    #[test]
    fn h3_reschedule_tables_and_projection_products_checked_before_buffers() {
        assert_eq!(Ok(6), m::tables(2, 256));
        assert_eq!(Ok(4608), m::projection(2, 256, 3, 6, 256));
        assert_eq!(
            Err(m::Error::H3BadDimension),
            m::tables(i32::MAX as usize, 256)
        );
        assert_eq!(
            Err(m::Error::H3BadDimension),
            m::tables(i32::MAX as usize, usize::MAX)
        );
        assert_eq!(
            Err(m::Error::H3BadDimension),
            m::projection(1, 1, 3, 6, i32::MAX as usize)
        );
        assert_eq!(
            Err(m::Error::H3BadDimension),
            m::projection(0, 256, 3, 6, 256)
        );
    }

    /// Mirrors `schedule_geometry_test.zig:89  test "H3 held frame at timestep one has a keyframe table entry"`.
    #[test]
    fn h3_held_frame_at_timestep_one_has_a_keyframe_table_entry() {
        let p = plan(
            Rows {
                text: 1,
                audio: 1,
                video: 1,
                hold: true,
                ..Rows::default()
            },
            &[1.0],
            &[0.0],
        )
        .unwrap();
        assert_eq!(&[0.0, KEYFRAME_NOISE], p.table.as_slice());
        assert_eq!(&[1, 0, 1], p.index.as_slice());
    }
}
