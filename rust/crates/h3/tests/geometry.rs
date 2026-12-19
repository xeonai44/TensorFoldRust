//! Serialized H3 case fixtures run through the reader used by `Model.load`,
//! without a Metal device.
//!
//! Port of `zig/src/families/h3/geometry_test.zig` (505 lines); the file's
//! imports of sibling test files are their own tranches and are omitted.

use tensorfold_h3::geometry::{self as g, Case};
use tensorfold_safetensors::{DType, Entry, Header, parse_header};

/// One case being built: its header entries, data region and checkpoint
/// pair (geometry_test.zig:7 Fixture).
struct Fixture {
    names: Header,
    data: Vec<u8>,
    q: Entry,
    fc2: Entry,
    layers: usize,
    base: bool,
}

fn weight(shape: &[usize]) -> Entry {
    Entry {
        dtype: DType::BF16,
        shape: shape.to_vec(),
        start: 0,
        end: 0,
    }
}

impl Fixture {
    fn new() -> Fixture {
        Fixture {
            names: Header::new(),
            data: Vec::new(),
            q: weight(&[256, 256]),
            fc2: weight(&[256, 256]),
            layers: 1,
            base: false,
        }
    }

    /// One zero-filled tensor (geometry_test.zig:18).
    fn add(&mut self, name: &str, dtype: DType, shape: &[usize]) {
        let mut e = weight(shape);
        e.dtype = dtype;
        e.start = self.data.len();
        let mut n = dtype.size();
        for v in shape {
            n *= v;
        }
        self.data.extend(std::iter::repeat_n(0u8, n));
        e.end = self.data.len();
        self.names.insert(name.to_owned(), e);
    }

    /// The `i`th i32 of a tensor (geometry_test.zig:29).
    fn set(&mut self, name: &str, i: usize, v: i32) {
        let e = self.names.get(name).unwrap();
        let at = e.start + i * 4;
        self.data[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// The serialized header parsed and the case read (geometry_test.zig:33).
    fn read(&self) -> Result<g::Geometry, g::Error> {
        let mut json = String::from("{");
        for (i, (name, e)) in self.names.iter().enumerate() {
            let dims: Vec<String> = e.shape.iter().map(usize::to_string).collect();
            let dtype = match e.dtype {
                DType::I32 => "I32",
                DType::BF16 => "BF16",
                DType::F32 => "F32",
                _ => "U8",
            };
            json.push_str(&format!(
                "{}{name:?}:{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                if i == 0 { "" } else { "," },
                dims.join(","),
                e.start,
                e.end
            ));
        }
        json.push('}');
        let names = parse_header(&json, self.data.len()).unwrap();
        g::read(
            &Case {
                names,
                data: &self.data,
            },
            &self.q,
            &self.fc2,
            self.layers,
            self.base,
        )
    }
}

/// A whole eight-count case with every consumed tensor (geometry_test.zig:55).
fn fixture() -> Fixture {
    let mut f = Fixture::new();
    f.add("geometry", DType::I32, &[8]);
    for (i, n) in [1i32, 1, 1, 1, 2, 1, 1, 1].into_iter().enumerate() {
        f.set("geometry", i, n);
    }
    f.add("text", DType::BF16, &[1, 256]);
    f.add("final", DType::BF16, &[2, 512]);
    f.add("final_norm.weight", DType::BF16, &[256]);
    for kind in ["video", "audio"] {
        let n = if kind == "video" { 1 } else { 2 };
        f.add(&format!("{kind}_in.weight"), DType::F32, &[256, 4]);
        f.add(&format!("{kind}_in.bias"), DType::F32, &[256]);
        f.add(&format!("{kind}_out.weight"), DType::F32, &[4, 256]);
        f.add(&format!("{kind}_out.bias"), DType::F32, &[4]);
        f.add(kind, DType::F32, &[n, 4]);
        f.add(&format!("{kind}_velocity"), DType::F32, &[n, 4]);
        f.add(&format!("{kind}_step"), DType::F32, &[2, 2]);
    }
    f.add("condition", DType::F32, &[1, 4]);
    f.add("cos", DType::F32, &[5, 2]);
    f.add("sin", DType::F32, &[5, 2]);
    f.add("adaln", DType::I32, &[2, 5]);
    f.add("times", DType::I32, &[2, 5]);
    f.add("tables.0", DType::BF16, &[6, 6, 256]);
    f.add("tile_slot", DType::I32, &[5]);
    for (i, n) in [0i32, 1, 2, 3, 64].into_iter().enumerate() {
        f.set("tile_slot", i, n);
    }
    f.add("tile_sizes", DType::I32, &[2]);
    f.set("tile_sizes", 0, 4);
    f.set("tile_sizes", 1, 1);
    f
}

/// Upstream: `geometry_test.zig:87  test "H3 counts length and optional
/// first-frame fields"`.
#[test]
fn counts_length_and_optional_first_frame_fields() {
    for len in 0..10 {
        let v = [1i32, 1, 1, 0, 1, 1, 0, 0, 0];
        if (6..=8).contains(&len) {
            assert_eq!(g::counts(&v[..len]).unwrap().rows, 2);
        } else {
            assert_eq!(g::counts(&v[..len]).err(), Some(g::Error::H3BadCounts));
        }
    }
}

/// Upstream: `geometry_test.zig:97  test "H3 negative counts every position
/// including held frames and audio"`.
#[test]
fn negative_counts_every_position_including_held_frames_and_audio() {
    for i in 0..8 {
        for bad in [-1i32, i32::MIN] {
            let mut v = [1i32, 1, 1, 1, 2, 1, 1, 1];
            v[i] = bad;
            assert_eq!(g::counts(&v).err(), Some(g::Error::H3NegativeCount));
        }
    }
}

/// Upstream: `geometry_test.zig:108  test "H3 held audio zero equal and one
/// beyond total"`.
#[test]
fn held_audio_zero_equal_and_one_beyond_total() {
    let mut f = fixture();
    for held in [0i32, 2] {
        f.set("geometry", 7, held);
        f.read().unwrap();
    }
    f.set("geometry", 7, 3);
    assert_eq!(f.read().err(), Some(g::Error::H3HeldAudioExceedsTotal));
}

/// Upstream: `geometry_test.zig:124  test "H3 empty media refusal"`.
#[test]
fn empty_media_refusal() {
    for i in [4usize, 5] {
        let mut v = [1i32, 1, 1, 0, 1, 1];
        v[i] = 0;
        assert_eq!(g::counts(&v).err(), Some(g::Error::H3EmptyMedia));
    }
}

/// Upstream: `geometry_test.zig:132  test "H3 tile limits and capacities"`.
#[test]
fn tile_limits_and_capacities() {
    assert_eq!(
        g::counts(&[0, 1, 1, 0, 1, 1]).err(),
        Some(g::Error::H3BadTiles)
    );
    assert_eq!(
        g::counts(&[1, 0, 0, 0, 1, 1]).err(),
        Some(g::Error::H3BadTiles)
    );
    assert_eq!(
        g::counts(&[1, 32768, 1, 0, 1, 32768]).err(),
        Some(g::Error::H3BadTiles)
    );
    g::counts(&[1, 32767, 32767, 0, 64, 32767 * 64]).unwrap();
    assert_eq!(
        g::counts(&[2, 1, 1, 0, 1, 1]).err(),
        Some(g::Error::H3TileCapacity)
    );
    assert_eq!(
        g::counts(&[1, 2, 1, 0, 1, 1]).err(),
        Some(g::Error::H3TileCapacity)
    );
    assert_eq!(
        g::counts(&[1, 1, 1, 0, 65, 1]).err(),
        Some(g::Error::H3TileCapacity)
    );
    assert_eq!(
        g::counts(&[1, 1, 1, 0, 1, 65]).err(),
        Some(g::Error::H3TileCapacity)
    );
    g::counts(&[1, 1, 1, 0, 64, 64]).unwrap();
}

/// Upstream: `geometry_test.zig:144  test "H3 keep zero all and beyond video
/// tiles"`.
#[test]
fn keep_zero_all_and_beyond_video_tiles() {
    g::counts(&[1, 1, 0, 0, 1, 1]).unwrap();
    g::counts(&[1, 1, 1, 0, 1, 1]).unwrap();
    assert_eq!(
        g::counts(&[1, 1, 2, 0, 1, 1]).err(),
        Some(g::Error::H3BadKeep)
    );
}

/// Upstream: `geometry_test.zig:150  test "H3 row and tile count sums refuse
/// before narrowing"`.
#[test]
fn row_and_tile_count_sums_refuse_before_narrowing() {
    assert_eq!(
        g::counts(&[2147483647, 1, 1, 0, 1, 1]).err(),
        Some(g::Error::H3RowCountOverflow)
    );
    assert_eq!(
        g::counts(&[1, 1, 1, 2147483647, 1, 1]).err(),
        Some(g::Error::H3RowCountOverflow)
    );
    assert_eq!(
        g::sum(&[usize::MAX, 1]).err(),
        Some(g::Error::H3RowCountOverflow)
    );
    assert_eq!(
        g::sum(&[g::SCALAR_MAX as usize - 1, 1]).unwrap(),
        g::SCALAR_MAX as usize
    );
}

/// Upstream: `geometry_test.zig:157  test "H3 serialized geometry rank type
/// and length"`.
#[test]
fn serialized_geometry_rank_type_and_length() {
    for shape in [&[][..], &[1, 8], &[5], &[9]] {
        let mut f = fixture();
        f.add("geometry", DType::I32, shape);
        assert_eq!(f.read().err(), Some(g::Error::H3BadCounts));
    }
    let mut f = fixture();
    f.add("geometry", DType::F32, &[8]);
    assert_eq!(f.read().err(), Some(g::Error::H3BadCounts));
}

/// Upstream: `geometry_test.zig:170  test "H3 checkpoint rank alignment fused
/// layout and layer count"`.
#[test]
fn checkpoint_rank_alignment_fused_layout_and_layer_count() {
    for shape in [&[256][..], &[255, 256], &[256, 255], &[0, 256]] {
        let mut f = fixture();
        f.q = weight(shape);
        assert_eq!(f.read().err(), Some(g::Error::H3BadCheckpointShape));
    }
    let mut f = fixture();
    f.fc2 = weight(&[255, 256]);
    assert_eq!(f.read().err(), Some(g::Error::H3BadCheckpointShape));
    f.fc2 = weight(&[256, 255]);
    assert_eq!(f.read().err(), Some(g::Error::H3BadCheckpointShape));
    f.fc2 = weight(&[256, 256]);
    f.layers = 0;
    assert_eq!(f.read().err(), Some(g::Error::H3BadCheckpointShape));
    f.layers = 1;
    f.base = true;
    assert_eq!(f.read().err(), Some(g::Error::H3BadCheckpointShape));
    f.q = weight(&[768, 256]);
    f.read().unwrap();
}

/// Upstream: `geometry_test.zig:193  test "H3 shader dimensions scalar
/// endpoints"`.
#[test]
fn shader_dimensions_scalar_endpoints() {
    assert_eq!(g::dimension(0), Err(g::Error::H3BadDimension));
    assert_eq!(
        g::dimension(g::SCALAR_MAX as usize + 1),
        Err(g::Error::H3BadDimension)
    );
    g::dimension(1).unwrap();
    g::dimension(g::SCALAR_MAX as usize).unwrap();
}

/// Upstream: `geometry_test.zig:200  test "H3 every dimension-bearing tensor
/// has required rank"`.
#[test]
fn every_dimension_bearing_tensor_has_required_rank() {
    for name in [
        "video_in.weight",
        "audio_in.weight",
        "tables.0",
        "cos",
        "final",
        "adaln",
    ] {
        let mut f = fixture();
        f.add(name, DType::F32, &[1]);
        assert_eq!(f.read().err(), Some(g::Error::H3BadTensorShape), "{name}");
    }
}

/// Upstream: `geometry_test.zig:210  test "H3 zero dimensions in widths
/// tables times and steps"`.
#[test]
fn zero_dimensions_in_widths_tables_times_and_steps() {
    let names = [
        "video_in.weight",
        "audio_in.weight",
        "tables.0",
        "final",
        "adaln",
    ];
    for (i, name) in names.into_iter().enumerate() {
        let mut f = fixture();
        let (dtype, shape): (DType, &[usize]) = if i < 2 {
            (DType::F32, &[256, 0])
        } else if i == 2 {
            (DType::BF16, &[6, 0, 256])
        } else if i == 4 {
            (DType::I32, &[0, 512])
        } else {
            (DType::BF16, &[0, 512])
        };
        f.add(name, dtype, shape);
        assert_eq!(f.read().err(), Some(g::Error::H3BadDimension), "{name}");
    }
}

/// Upstream: `geometry_test.zig:222  test "H3 rotary even nonzero and within
/// head"`.
#[test]
fn rotary_even_nonzero_and_within_head() {
    for rot in [0usize, 1, 127, 130] {
        let mut f = fixture();
        f.add("cos", DType::F32, &[5, rot]);
        assert_eq!(f.read().err(), Some(g::Error::H3BadRotary), "rot {rot}");
    }
    for rot in [2usize, 128] {
        let mut f = fixture();
        f.add("cos", DType::F32, &[5, rot]);
        f.add("sin", DType::F32, &[5, rot]);
        f.read().unwrap();
    }
}

/// Upstream: `geometry_test.zig:238  test "H3 all consumed case tensors
/// require exact shape"`.
#[test]
fn all_consumed_case_tensors_require_exact_shape() {
    let original = fixture();
    let names: Vec<String> = original.names.keys().cloned().collect();
    for name in names {
        if name == "geometry" {
            continue;
        }
        let mut f = fixture();
        let (dtype, mut shape) = {
            let old = f.names.get(&name).unwrap();
            (old.dtype, old.shape.clone())
        };
        shape.push(1);
        f.add(&name, dtype, &shape);
        assert_eq!(f.read().err(), Some(g::Error::H3BadTensorShape), "{name}");
    }
}

/// Upstream: `geometry_test.zig:253  test "H3 table indices negative upper
/// bound and last valid"`.
#[test]
fn table_indices_negative_upper_bound_and_last_valid() {
    for name in ["adaln", "times"] {
        let limit: i32 = if name == "adaln" { 6 } else { 2 };
        let err = if limit == 6 {
            g::Error::H3BadModulationIndex
        } else {
            g::Error::H3BadTimeIndex
        };
        let mut f = fixture();
        f.set(name, 9, limit - 1);
        f.read().unwrap();
        for v in [-1, limit] {
            f.set(name, 9, v);
            assert_eq!(f.read().err(), Some(err), "{name} {v}");
        }
    }
}

/// Upstream: `geometry_test.zig:269  test "H3 tile sizes zero above64 and
/// mismatched sum"`.
#[test]
fn tile_sizes_zero_above64_and_mismatched_sum() {
    let mut f = fixture();
    for n in [-1i32, 0, 65] {
        f.set("tile_sizes", 0, n);
        assert_eq!(f.read().err(), Some(g::Error::H3BadTileSize));
    }
    f.set("tile_sizes", 0, 3);
    assert_eq!(f.read().err(), Some(g::Error::H3TileSizeMismatch));
}

/// Upstream: `geometry_test.zig:281  test "H3 tile slots negative capacity
/// padding and duplicate"`.
#[test]
fn tile_slots_negative_capacity_padding_and_duplicate() {
    let mut f = fixture();
    for n in [-1i32, 128, 4] {
        f.set("tile_slot", 0, n);
        assert_eq!(f.read().err(), Some(g::Error::H3BadTileSlot), "{n}");
    }
    f.set("tile_slot", 0, 1);
    assert_eq!(f.read().err(), Some(g::Error::H3DuplicateTileSlot));
}

/// Upstream: `geometry_test.zig:293  test "H3 tile partition separates held
/// frames audio and generated video"`.
#[test]
fn tile_partition_separates_held_frames_audio_and_generated_video() {
    let mut f = fixture();
    f.set("tile_slot", 0, 64);
    f.set("tile_slot", 4, 0);
    assert_eq!(f.read().err(), Some(g::Error::H3BadTilePartition));
}

/// Upstream: `geometry_test.zig:302  test "H3 buffer arithmetic refuses
/// usize and signed shader offset overflow"`.
#[test]
fn buffer_arithmetic_refuses_usize_and_signed_shader_offset_overflow() {
    let max = isize::MAX as usize;
    assert_eq!(g::product(&[max, 1]).unwrap(), max);
    assert_eq!(
        g::product(&[max, 2]).err(),
        Some(g::Error::H3BufferSizeOverflow)
    );
    assert_eq!(
        g::product(&[usize::MAX, 2]).err(),
        Some(g::Error::H3BufferSizeOverflow)
    );
    let f = fixture();
    let mut geometry = f.read().unwrap();
    geometry.lines = g::SCALAR_MAX as usize;
    geometry.hidden = g::SCALAR_MAX as usize;
    assert_eq!(
        geometry.buffers(false).err(),
        Some(g::Error::H3BufferSizeOverflow)
    );
}

/// Upstream: `geometry_test.zig:316  test "H3 reader checks tensor ranges
/// even for direct callers"`.
#[test]
fn reader_checks_tensor_ranges_even_for_direct_callers() {
    let mut f = fixture();
    let mut e = f.names.get("geometry").unwrap().clone();
    e.end = f.data.len() + 1;
    f.names.insert("geometry".to_owned(), e);
    let c = Case {
        names: f.names,
        data: &f.data,
    };
    assert_eq!(c.bytes("geometry").err(), Some(g::Error::H3BadTensorRange));
}

/// Upstream: `geometry_test.zig:327  test "H3 forward checks step and all
/// four latent slices"`.
#[test]
fn forward_checks_step_and_all_four_latent_slices() {
    g::forward(5, 4, 8, 10, 10, 1, 4, 8, 4, 8).unwrap();
    assert_eq!(
        g::forward(5, 4, 8, 10, 10, 2, 4, 8, 4, 8).err(),
        Some(g::Error::H3BadStep)
    );
    assert_eq!(
        g::forward(5, 4, 8, 10, 9, 0, 4, 8, 4, 8).err(),
        Some(g::Error::H3BadStep)
    );
    for i in 0..4 {
        let mut lens = [4usize, 8, 4, 8];
        lens[i] += 1;
        assert_eq!(
            g::forward(5, 4, 8, 10, 10, 0, lens[0], lens[1], lens[2], lens[3]).err(),
            Some(g::Error::H3BadLatentLength)
        );
    }
    g::step_range(0, 1).unwrap();
    assert_eq!(g::step_range(1, 1).err(), Some(g::Error::H3BadStep));
}

/// Upstream: `geometry_test.zig:345  test "H3 serialized legacy six and seven
/// count cases remain admitted"`.
#[test]
fn serialized_legacy_six_and_seven_count_cases_remain_admitted() {
    for len in [6usize, 7] {
        let mut f = fixture();
        let v = [1i32, 1, 1, 1, 2, 1, 1];
        f.add("geometry", DType::I32, &[len]);
        for (i, n) in v[..len].iter().enumerate() {
            f.set("geometry", i, *n);
        }
        if len == 6 {
            f.add("cos", DType::F32, &[4, 2]);
            f.add("sin", DType::F32, &[4, 2]);
            f.add("adaln", DType::I32, &[2, 4]);
            f.add("times", DType::I32, &[2, 4]);
            f.add("tile_slot", DType::I32, &[4]);
            for (i, n) in [0i32, 1, 2, 64].into_iter().enumerate() {
                f.set("tile_slot", i, n);
            }
            f.set("tile_sizes", 0, 3);
        }
        let got = f.read().unwrap();
        assert_eq!(got.layout.held_audio, 0);
        assert_eq!(got.layout.condition, if len == 6 { 0 } else { 1 });
    }
}

/// Upstream: `geometry_test.zig:368  test "H3 serialized full64 tiles no text
/// or held frame and last valid slots"`.
#[test]
fn serialized_full64_tiles_no_text_or_held_frame_and_last_valid_slots() {
    let mut f = fixture();
    for (i, n) in [1i32, 1, 0, 0, 64, 64, 0, 64].into_iter().enumerate() {
        f.set("geometry", i, n);
    }
    f.add("text", DType::BF16, &[0, 256]);
    for kind in ["video", "audio"] {
        f.add(kind, DType::F32, &[64, 4]);
        f.add(&format!("{kind}_velocity"), DType::F32, &[64, 4]);
    }
    f.add("cos", DType::F32, &[128, 2]);
    f.add("sin", DType::F32, &[128, 2]);
    f.add("adaln", DType::I32, &[2, 128]);
    f.add("times", DType::I32, &[2, 128]);
    f.add("tile_slot", DType::I32, &[128]);
    for i in 0..128 {
        f.set("tile_slot", i, i as i32);
    }
    f.set("tile_sizes", 0, 64);
    f.set("tile_sizes", 1, 64);
    f.read().unwrap();
}

/// MiniMax-H3-Image's case: text and picture rows only, no audio tensor, two
/// rows in two tiles (geometry_test.zig:399).
fn picture() -> Fixture {
    let mut f = Fixture {
        base: true,
        q: weight(&[768, 256]),
        ..Fixture::new()
    };
    f.add("geometry", DType::I32, &[6]);
    for (i, n) in [1i32, 1, 1, 1, 0, 1].into_iter().enumerate() {
        f.set("geometry", i, n);
    }
    f.add("text", DType::BF16, &[1, 256]);
    f.add("final", DType::BF16, &[2, 512]);
    f.add("final_norm.weight", DType::BF16, &[256]);
    f.add("video_in.weight", DType::F32, &[256, 96]);
    f.add("video_in.bias", DType::F32, &[256]);
    f.add("video_out.weight", DType::F32, &[96, 256]);
    f.add("video_out.bias", DType::F32, &[96]);
    f.add("video", DType::F32, &[1, 96]);
    f.add("video_velocity", DType::F32, &[1, 96]);
    f.add("video_step", DType::F32, &[2, 2]);
    f.add("cos", DType::F32, &[2, 2]);
    f.add("sin", DType::F32, &[2, 2]);
    f.add("adaln", DType::I32, &[2, 2]);
    f.add("times", DType::I32, &[2, 2]);
    f.add("tables.0", DType::BF16, &[6, 6, 256]);
    f.add("tile_slot", DType::I32, &[2]);
    f.set("tile_slot", 1, 64);
    f.add("tile_sizes", DType::I32, &[2]);
    f.set("tile_sizes", 0, 1);
    f.set("tile_sizes", 1, 1);
    f
}

/// Upstream: `geometry_test.zig:426  test "H3 picture case without audio rows
/// or tensors is admitted"`.
#[test]
fn picture_case_without_audio_rows_or_tensors_is_admitted() {
    let mut f = picture();
    let got = f.read().unwrap();
    assert_eq!(got.layout.audio, 0);
    assert_eq!(got.audio_in, 0);
    assert_eq!(got.video_in, 96);
    assert_eq!(got.layout.rows, 2);
    // a first frame's (an edit's reference) rows are admitted as before
    f.add("geometry", DType::I32, &[7]);
    for (i, n) in [1i32, 1, 1, 1, 0, 1, 1].into_iter().enumerate() {
        f.set("geometry", i, n);
    }
    f.add("condition", DType::F32, &[1, 96]);
    for name in ["cos", "sin"] {
        f.add(name, DType::F32, &[3, 2]);
    }
    for name in ["adaln", "times"] {
        f.add(name, DType::I32, &[2, 3]);
    }
    f.add("tile_slot", DType::I32, &[3]);
    for (i, n) in [0i32, 1, 64].into_iter().enumerate() {
        f.set("tile_slot", i, n);
    }
    f.set("tile_sizes", 0, 2);
    assert_eq!(f.read().unwrap().layout.condition, 1);
}

/// Upstream: `geometry_test.zig:447  test "H3 picture case refuses audio rows
/// and every audio tensor"`.
#[test]
fn picture_case_refuses_audio_rows_and_every_audio_tensor() {
    let mut f = picture();
    f.set("geometry", 4, 1);
    assert_eq!(f.read().err(), Some(g::Error::H3PictureHasAudio));
    for name in &g::AUDIO_TENSORS[1..] {
        let mut h = picture();
        h.add(name, DType::F32, &[1, 4]);
        assert_eq!(h.read().err(), Some(g::Error::H3PictureHasAudio), "{name}");
    }
    // with audio's input projection it is a clip's case, which needs audio
    // rows and all of audio's tensors as before
    let mut h = picture();
    h.add("audio_in.weight", DType::F32, &[256, 4]);
    assert_eq!(h.read().err(), Some(g::Error::H3EmptyMedia));
    h.set("geometry", 4, 1);
    assert_eq!(h.read().err(), Some(g::Error::MissingTensor));
}

/// Upstream: `geometry_test.zig:466  test "H3 picture counts: no audio, held
/// or generated, and a picture still needs its rows"`.
#[test]
fn picture_counts_no_audio_held_or_generated_and_a_picture_still_needs_its_rows() {
    g::counts_for(&[1, 1, 1, 1, 0, 1], false).unwrap();
    assert_eq!(
        g::counts_for(&[1, 1, 1, 1, 1, 1], false).err(),
        Some(g::Error::H3PictureHasAudio)
    );
    assert_eq!(
        g::counts_for(&[1, 1, 1, 1, 0, 1, 0, 1], false).err(),
        Some(g::Error::H3HeldAudioExceedsTotal)
    );
    assert_eq!(
        g::counts_for(&[1, 1, 1, 1, 0, 0], false).err(),
        Some(g::Error::H3EmptyMedia)
    );
    // a clip's counts are unchanged: audio rows required
    assert_eq!(
        g::counts_for(&[1, 1, 1, 1, 0, 1], true).err(),
        Some(g::Error::H3EmptyMedia)
    );
    assert_eq!(
        g::counts(&[1, 1, 1, 1, 0, 1]).err(),
        Some(g::Error::H3EmptyMedia)
    );
}

/// Upstream: `geometry_test.zig:476  test "H3 picture step heads: one per
/// step, read at its step, never in a clip"`.
#[test]
fn picture_step_heads_one_per_step_read_at_its_step_never_in_a_clip() {
    let mut f = picture();
    assert!(!f.read().unwrap().step_heads);
    f.add("video_out.weight", DType::F32, &[2, 96, 256]);
    assert_eq!(f.read().err(), Some(g::Error::H3BadTensorShape));
    f.add("video_out.bias", DType::F32, &[2, 96]);
    assert!(f.read().unwrap().step_heads);
    // a head count other than the case's steps
    f.add("video_out.weight", DType::F32, &[3, 96, 256]);
    f.add("video_out.bias", DType::F32, &[3, 96]);
    assert_eq!(f.read().err(), Some(g::Error::H3StepHeadCount));
    // a clip's case keeps its single head
    let mut clip = fixture();
    clip.add("video_out.weight", DType::F32, &[2, 4, 256]);
    clip.add("video_out.bias", DType::F32, &[2, 4]);
    assert_eq!(clip.read().err(), Some(g::Error::H3BadTensorShape));
    let plain = fixture();
    assert!(!plain.read().unwrap().step_heads);
}

/// Upstream: `geometry_test.zig:498  test "H3 step head offsets: step i reads
/// head i, one head reads 0, a rescheduled run is refused"`.
#[test]
fn step_head_offsets_step_i_reads_head_i_one_head_reads_zero_a_rescheduled_run_is_refused() {
    assert_eq!(g::head_offsets(0, 5, 8, 96, 5376).unwrap(), [0, 0]);
    assert_eq!(g::head_offsets(6, 0, 6, 96, 5376).unwrap(), [0, 0]);
    assert_eq!(
        g::head_offsets(6, 5, 6, 96, 5376).unwrap(),
        [5 * 96 * 5376 * 4, 5 * 96 * 4]
    );
    assert_eq!(
        g::head_offsets(6, 6, 6, 96, 5376).err(),
        Some(g::Error::H3BadStep)
    );
    assert_eq!(
        g::head_offsets(6, 0, 8, 96, 5376).err(),
        Some(g::Error::H3StepHeadCount)
    );
    assert_eq!(
        g::head_offsets(6, 0, 4, 96, 5376).err(),
        Some(g::Error::H3StepHeadCount)
    );
}
