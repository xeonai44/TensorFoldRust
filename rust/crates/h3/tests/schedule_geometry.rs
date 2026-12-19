//! Schedule and modulation geometry controls share the production host
//! helpers.
//!
//! Port of `zig/src/families/h3/schedule_geometry_test.zig` (93 lines).

use tensorfold_h3::modulation_shape as m;
use tensorfold_h3::schedule::{self as s, Rows, Schedule};
use tensorfold_safetensors::{DType, Entry};

fn entry(shape: &[usize]) -> Entry {
    Entry {
        dtype: DType::BF16,
        shape: shape.to_vec(),
        start: 0,
        end: 0,
    }
}

/// Upstream: `schedule_geometry_test.zig:17  test "H3 schedule geometry
/// rejects empty nodes counts and invalid points"`.
#[test]
fn schedule_geometry_rejects_empty_nodes_counts_and_invalid_points() {
    assert_eq!(s::spread(&[], 1).err(), Some(s::Error::H3BadSchedule));
    assert_eq!(s::spread(&[0.5], 0).err(), Some(s::Error::H3BadDimension));
    for n in [0usize, 1] {
        assert_eq!(
            Schedule::from_points(n, 3.0).err(),
            Some(s::Error::H3BadSchedule)
        );
    }
    assert_eq!(
        s::points_for_steps(i32::MAX as usize).err(),
        Some(s::Error::H3RowCountOverflow)
    );
    assert_eq!(s::points_for_steps(1).unwrap(), 2);
    Schedule::from_points(2, 3.0).unwrap();
    assert_eq!(
        Schedule::from_nodes(&[], 3.0).err(),
        Some(s::Error::H3BadSchedule)
    );
    for n in [-1.0f64, 0.0, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            Schedule::from_nodes(&[n], 3.0).err(),
            Some(s::Error::H3BadSchedule)
        );
    }
    for shift in [0.0f64, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(
            Schedule::from_nodes(&[1.0], shift).err(),
            Some(s::Error::H3BadSchedule)
        );
    }
    assert_eq!(
        s::contract("[]", None, None).err(),
        Some(s::Error::BadContract)
    );
    assert_eq!(
        s::contract("{\"dmd_denoising_steps\":4}", None, None).err(),
        Some(s::Error::BadContract)
    );
}

/// Upstream: `schedule_geometry_test.zig:32  test "H3 schedule plan refuses
/// mismatched schedules held rows sums and invalid timesteps"`.
#[test]
fn schedule_plan_refuses_mismatched_schedules_held_rows_sums_and_invalid_timesteps() {
    let r = Rows {
        text: 1,
        audio: 1,
        video: 1,
        ..Rows::default()
    };
    assert_eq!(s::plan(r, &[], &[]).err(), Some(s::Error::H3BadSchedule));
    assert_eq!(s::plan(r, &[0.5], &[]).err(), Some(s::Error::H3BadSchedule));
    let held = Rows { held_audio: 2, ..r };
    assert_eq!(
        s::plan(held, &[0.5], &[0.5]).err(),
        Some(s::Error::H3HeldAudioExceedsTotal)
    );
    let huge = Rows {
        text: usize::MAX,
        ..r
    };
    assert_eq!(
        s::plan(huge, &[0.5], &[0.5]).err(),
        Some(s::Error::H3RowCountOverflow)
    );
    for v in [-1.0f32, 1.1, f32::NAN, f32::INFINITY] {
        assert_eq!(
            s::plan(r, &[v], &[0.5]).err(),
            Some(s::Error::H3BadSchedule)
        );
    }
    s::plan(r, &[0.0, 1.0], &[1.0, 0.0]).unwrap();
}

/// Upstream: `schedule_geometry_test.zig:51  test "H3 external schedule
/// slices checked before Euler indexing"`.
#[test]
fn external_schedule_slices_checked_before_euler_indexing() {
    let mut v = Schedule::from_points(2, 3.0).unwrap();
    s::validate(&v).unwrap();
    v.sigmas = v.sigmas[..1].to_vec();
    assert_eq!(s::validate(&v).err(), Some(s::Error::H3BadSchedule));
    let mut v = Schedule::from_points(2, 3.0).unwrap();
    v.sigmas[0] = 0.0;
    assert_eq!(s::validate(&v).err(), Some(s::Error::H3BadSchedule));
    v.sigmas[0] = 1.0;
    v.timesteps[0] = f32::NAN;
    assert_eq!(s::validate(&v).err(), Some(s::Error::H3BadSchedule));
}

/// Upstream: `schedule_geometry_test.zig:63  test "H3 embedding shape
/// refuses zero odd rank and mismatched widths"`.
#[test]
fn embedding_shape_refuses_zero_odd_rank_and_mismatched_widths() {
    m::embedding(
        &entry(&[4, 2]),
        &entry(&[4]),
        &entry(&[8, 4]),
        &entry(&[8]),
        1,
    )
    .unwrap();
    assert_eq!(
        m::embedding(&entry(&[4]), &entry(&[4]), &entry(&[8, 4]), &entry(&[8]), 1).err(),
        Some(m::Error::H3BadEmbeddingShape)
    );
    assert_eq!(
        m::embedding(
            &entry(&[4, 0]),
            &entry(&[4]),
            &entry(&[8, 4]),
            &entry(&[8]),
            1
        )
        .err(),
        Some(m::Error::H3BadDimension)
    );
    assert_eq!(
        m::embedding(
            &entry(&[4, 3]),
            &entry(&[4]),
            &entry(&[8, 4]),
            &entry(&[8]),
            1
        )
        .err(),
        Some(m::Error::H3BadEmbeddingShape)
    );
    assert_eq!(
        m::embedding(
            &entry(&[4, 2]),
            &entry(&[4]),
            &entry(&[8, 3]),
            &entry(&[8]),
            1
        )
        .err(),
        Some(m::Error::H3BadEmbeddingShape)
    );
    assert_eq!(m::linear(4, 8, 4, 2, 2).unwrap(), 8);
    assert_eq!(
        m::linear(3, 8, 4, 2, 2).err(),
        Some(m::Error::H3BadEmbeddingShape)
    );
    assert_eq!(
        m::linear(4, 7, 4, 2, 2).err(),
        Some(m::Error::H3BadEmbeddingShape)
    );
}

/// Upstream: `schedule_geometry_test.zig:76  test "H3 reschedule tables and
/// projection products checked before buffers"`.
#[test]
fn reschedule_tables_and_projection_products_checked_before_buffers() {
    assert_eq!(m::tables(2, 256).unwrap(), 6);
    assert_eq!(m::projection(2, 256, 3, 6, 256).unwrap(), 4608);
    assert_eq!(
        m::tables(i32::MAX as usize, 256).err(),
        Some(m::Error::H3BadDimension)
    );
    assert_eq!(
        m::tables(1, usize::MAX).err(),
        Some(m::Error::H3BufferSizeOverflow)
    );
    assert_eq!(
        m::projection(1, 1, 3, 6, i32::MAX as usize).err(),
        Some(m::Error::H3BadDimension)
    );
    assert_eq!(
        m::projection(0, 256, 3, 6, 256).err(),
        Some(m::Error::H3BadDimension)
    );
}

/// Upstream: `schedule_geometry_test.zig:87  test "H3 held frame at
/// timestep one has a keyframe table entry"`.
#[test]
fn held_frame_at_timestep_one_has_a_keyframe_table_entry() {
    let p = s::plan(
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
    assert_eq!(p.table, [0.0, 0.999]);
    assert_eq!(p.index, [1, 0, 1]);
}
