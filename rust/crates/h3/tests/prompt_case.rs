//! The prompt stage's case writer against the layout tf-h3-image-prompt wrote
//! before it moved to the host.
//!
//! Port of `zig/src/families/h3/prompt_case_test.zig` (68 lines).

use tensorfold_core::checkpoint_fixture::{self, Entry};
use tensorfold_h3::picture::{self, Size};
use tensorfold_h3::picture_prompt::{self as rules, Error, Marks, Presentation, Tokenizer};
use tensorfold_h3::prompt_case::{self as case, Request};
use tensorfold_moss_image::noise;

/// One id per byte, below the vision marks (prompt_case_test.zig:11).
struct Bytes;

impl Tokenizer for Bytes {
    fn encode(&mut self, text: &str) -> Result<Vec<u32>, Error> {
        Ok(text.bytes().map(u32::from).collect())
    }
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The case the Metal tool built before the writer moved: the same tensors in
/// the same order, the fixture's own image (prompt_case_test.zig:23).
fn was(
    hidden: usize,
    p: &Presentation,
    text: &[u16],
    request: case::Request,
    extra: &[Entry<'_>],
) -> Vec<u8> {
    let canvas =
        picture::canvas(request.size.width, request.size.height, request.min_area).unwrap();
    let mut draw = noise::randn;
    let start =
        picture::start_rows(picture::grid_of(canvas).unwrap(), request.seed, &mut draw).unwrap();
    let dims: [i32; 4] = [
        canvas.width as i32,
        canvas.height as i32,
        request.size.width as i32,
        request.size.height as i32,
    ];
    let ids: Vec<i32> = p.ids.iter().map(|id| *id as i32).collect();
    let t = p.ids.len();
    let mut entries: Vec<Entry<'_>> = Vec::new();
    let pair = [2usize];
    let canvas_bytes = i32_bytes(&dims[..2]);
    let requested_bytes = i32_bytes(&dims[2..]);
    let noise_shape = [start.len() / picture::ROW_WIDTH, picture::ROW_WIDTH];
    let start_bytes = f32_bytes(&start);
    entries.push(Entry {
        name: "canvas",
        dtype: "I32",
        shape: &pair,
        bytes: &canvas_bytes,
    });
    entries.push(Entry {
        name: "requested",
        dtype: "I32",
        shape: &pair,
        bytes: &requested_bytes,
    });
    entries.push(Entry {
        name: "noise",
        dtype: "F32",
        shape: &noise_shape,
        bytes: &start_bytes,
    });
    entries.extend_from_slice(extra);
    let ids_bytes = i32_bytes(&ids);
    let tags_bytes = i32_bytes(&p.tags);
    let row_shape = [t];
    let text_shape = [t, hidden];
    let text_bytes: Vec<u8> = text.iter().flat_map(|v| v.to_le_bytes()).collect();
    entries.push(Entry {
        name: "text_tags",
        dtype: "I32",
        shape: &row_shape,
        bytes: &tags_bytes,
    });
    entries.push(Entry {
        name: "ids",
        dtype: "I32",
        shape: &row_shape,
        bytes: &ids_bytes,
    });
    entries.push(Entry {
        name: "text",
        dtype: "BF16",
        shape: &text_shape,
        bytes: &text_bytes,
    });
    let plain = checkpoint_fixture::image(&entries);
    let header = u64::from_le_bytes(plain[0..8].try_into().unwrap()) as usize;
    let pad = (16 - (8 + header) % 16) % 16;
    let mut out = vec![0u8; plain.len() + pad];
    out[..8].copy_from_slice(&((header + pad) as u64).to_le_bytes());
    out[8..8 + header].copy_from_slice(&plain[8..8 + header]);
    out[8 + header..8 + header + pad].fill(b' ');
    out[8 + header + pad..].copy_from_slice(&plain[8 + header..]);
    out
}

/// Upstream: `prompt_case_test.zig:56  test "the case file is byte for byte
/// the Metal tool's: canvas, noise, anchors, tags, ids, text"`.
#[test]
fn the_case_file_is_byte_for_byte_the_metal_tools() {
    let marks = Marks {
        start: 90,
        image: 91,
        end: 92,
    };
    let p = rules::present(&mut Bytes, marks, &[], "a tiny prompt").unwrap();
    let hidden = 8;
    let text: Vec<u16> = (0..p.ids.len() * hidden)
        .map(|i| 0x3800 + (i % 5) as u16)
        .collect();
    let request = Request {
        size: Size {
            width: 64,
            height: 64,
        },
        seed: 42,
        min_area: 64 * 64,
    };
    let grids = [4i32, 4];
    let grids_shape = [1usize, 2];
    let grids_bytes = i32_bytes(&grids);
    let extra = [Entry {
        name: "anchors",
        dtype: "I32",
        shape: &grids_shape,
        bytes: &grids_bytes,
    }];
    let mut draw = noise::randn;
    assert_eq!(
        was(hidden, &p, &text, request, &extra),
        case::write(hidden, &p, &text, Some(request), &mut draw, &extra).unwrap()
    );
}

/// Upstream: `prompt_case_test.zig:66  test "a WIDTHxHEIGHT size parses;
/// anything else is refused"`.
#[test]
fn a_widthxheight_size_parses_anything_else_is_refused() {
    assert_eq!(
        case::size("2048x1536").unwrap(),
        Size {
            width: 2048,
            height: 1536
        }
    );
    assert_eq!(case::size("2048").err(), Some(case::Error::BadSize));
    assert_eq!(case::size("axb").err(), Some(case::Error::InvalidCharacter));
}
