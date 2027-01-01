//! Mirrored walks for `prompt_case.zig` (`prompt_case_test.zig`, 2 tests).
//!
//! Upstream: `zig/src/families/h3/prompt_case_test.zig:10` and `:64`.

use tensorfold_core::checkpoint_fixture::{self, Entry};
use tensorfold_moss_image::noise;

use crate::picture::{self, Size};
use crate::picture_prompt::{self, Marks};
use crate::prompt_case::{self, Request};

/// One id per byte, below the vision marks (prompt_case_test.zig:12).
struct Bytes;

impl picture_prompt::Tokenizer for Bytes {
    fn encode(&mut self, text: &str) -> Result<Vec<u32>, picture_prompt::Error> {
        Ok(text.bytes().map(u32::from).collect())
    }
}

/// The case the Metal tool built before the writer moved: the same tensors
/// in the same order, the fixture's own image (prompt_case_test.zig:21).
fn was(
    hidden: usize,
    p: &picture_prompt::Presentation,
    text: &[u16],
    request: Request,
    extra: &[Entry<'_>],
) -> Vec<u8> {
    let canvas =
        picture::canvas(request.size.width, request.size.height, request.min_area).unwrap();
    let grid = picture::grid_of(canvas).unwrap();
    let start = picture::start_rows(grid, request.seed, &mut noise::randn).unwrap();
    let dims: [i32; 4] = [
        canvas.width as i32,
        canvas.height as i32,
        request.size.width as i32,
        request.size.height as i32,
    ];
    let dims_bytes: Vec<u8> = dims.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ids: Vec<i32> = p.ids.iter().map(|id| *id as i32).collect();
    let ids_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tags_bytes: Vec<u8> = p.tags.iter().flat_map(|v| v.to_le_bytes()).collect();
    let start_bytes: Vec<u8> = start.iter().flat_map(|v| v.to_le_bytes()).collect();
    let text_bytes: Vec<u8> = text.iter().flat_map(|v| v.to_le_bytes()).collect();
    let t = p.ids.len();
    let noise_shape = [start.len() / picture::ROW_WIDTH, picture::ROW_WIDTH];
    let row_shape = [t];
    let text_shape = [t, hidden];
    let pair = [2usize];
    let mut entries: Vec<Entry<'_>> = Vec::new();
    entries.push(Entry {
        name: "canvas",
        dtype: "I32",
        shape: &pair,
        bytes: &dims_bytes[0..8],
    });
    entries.push(Entry {
        name: "requested",
        dtype: "I32",
        shape: &pair,
        bytes: &dims_bytes[8..16],
    });
    entries.push(Entry {
        name: "noise",
        dtype: "F32",
        shape: &noise_shape,
        bytes: &start_bytes,
    });
    entries.extend_from_slice(extra);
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
    let header = u64::from_le_bytes(plain[0..8].try_into().expect("8 bytes")) as usize;
    let pad = (16 - (8 + header) % 16) % 16;
    let mut out = Vec::with_capacity(plain.len() + pad);
    out.extend_from_slice(&((header + pad) as u64).to_le_bytes());
    out.extend_from_slice(&plain[8..][..header]);
    out.extend(std::iter::repeat_n(b' ', pad));
    out.extend_from_slice(&plain[8 + header..]);
    out
}

/// Mirrors `prompt_case_test.zig:49` "the case file is byte for byte the
/// Metal tool's: canvas, noise, anchors, tags, ids, text".
#[test]
fn the_case_file_is_byte_for_byte_the_metal_tools() {
    let marks = Marks {
        start: 90,
        image: 91,
        end: 92,
    };
    let p = picture_prompt::present(&mut Bytes, marks, &[], "a tiny prompt").unwrap();
    let hidden = 8;
    let text: Vec<u16> = (0..p.ids.len() * hidden)
        .map(|i| 0x3800_u16 + (i % 5) as u16)
        .collect();
    let request = Request {
        size: Size {
            width: 64,
            height: 64,
        },
        seed: 42,
        min_area: 64 * 64,
    };
    let grids = [4_i32, 4_i32];
    let grid_bytes: Vec<u8> = grids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let extra = [Entry {
        name: "anchors",
        dtype: "I32",
        shape: &[1, 2],
        bytes: &grid_bytes,
    }];
    let want = was(hidden, &p, &text, request, &extra);
    let got =
        prompt_case::write(hidden, &p, &text, Some(request), &mut noise::randn, &extra).unwrap();
    assert_eq!(want, got);
}

/// Mirrors `prompt_case_test.zig:64` "a WIDTHxHEIGHT size parses; anything
/// else is refused".
#[test]
fn a_widthxheight_size_parses_anything_else_is_refused() {
    assert_eq!(
        Size {
            width: 2048,
            height: 1536
        },
        prompt_case::size("2048x1536").unwrap()
    );
    assert_eq!(Err(prompt_case::Error::BadSize), prompt_case::size("2048"));
    assert_eq!(
        Err(prompt_case::Error::InvalidCharacter),
        prompt_case::size("axb")
    );
}
