//! The content digest over a coded folder: a group's empty stored tensor
//! starts where the next tensor does.
//!
//! Host mirror of the skipped walk `zig/src/core/checkpoint_coded_test.zig:227`
//! ("the content digest reads a coded folder: a group's empty tensor starts
//! where the next tensor does"), which the in-module tests noted was waiting
//! on `checkpoint_identity`'s `Content`. `Content::start_with_cache` and
//! `finish` are now ported, so the folder fixture from that test is rebuilt
//! here and walked through the production digest.

use crate::checkpoint_fixture::{self, Entry as FixtureEntry};
use crate::checkpoint_identity::Content;
use crate::dfloat11_fixtures::{GROUPS, Group};
use std::fs;
use std::path::PathBuf;

const LAYER: &Group = &GROUPS[1];
const HEAD: &Group = &GROUPS[2];
const PLAIN: [u8; 4] = [0x80, 0x3f, 0x00, 0x40];

struct OwnedEntry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl OwnedEntry {
    fn as_entry(&self) -> FixtureEntry<'_> {
        FixtureEntry {
            name: &self.name,
            dtype: self.dtype,
            shape: &self.shape,
            bytes: &self.bytes,
        }
    }
}

/// The six stored tensors of group `g` under `prefix`.
///
/// Upstream: `checkpoint_coded_test.zig:34  fn groupEntries`.
fn group_entries(prefix: &str, g: &Group) -> Vec<OwnedEntry> {
    let split: Vec<u8> = g
        .split_positions
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let stored: [(&str, &str, Vec<u8>, Vec<usize>); 6] = [
        ("luts", "U8", g.luts.to_vec(), vec![g.luts.len() / 256, 256]),
        (
            "encoded_exponent",
            "U8",
            g.encoded_exponent.to_vec(),
            vec![g.encoded_exponent.len()],
        ),
        (
            "sign_mantissa",
            "U8",
            g.sign_mantissa.to_vec(),
            vec![g.sign_mantissa.len()],
        ),
        (
            "output_positions",
            "U8",
            g.output_positions.to_vec(),
            vec![g.output_positions.len()],
        ),
        ("gaps", "U8", g.gaps.to_vec(), vec![g.gaps.len()]),
        (
            "split_positions",
            "I64",
            split,
            vec![g.split_positions.len()],
        ),
    ];
    stored
        .into_iter()
        .map(|(suffix, dtype, bytes, shape)| OwnedEntry {
            name: format!("{prefix}.{suffix}"),
            dtype,
            shape,
            bytes,
        })
        .collect()
}

/// The layer's group, the head's group and a plain norm, written as one
/// `model.safetensors`.
///
/// Upstream: `checkpoint_coded_test.zig:61  const Folder` (`init`/`write`).
struct Folder {
    dir: PathBuf,
    entries: Vec<OwnedEntry>,
}

impl Folder {
    fn init(label: &str) -> Folder {
        let dir =
            std::env::temp_dir().join(format!("tf-coded-digest-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        let mut entries = group_entries("model.layers.0", LAYER);
        entries.extend(group_entries("lm_head", HEAD));
        entries.push(OwnedEntry {
            name: "model.norm.weight".to_string(),
            dtype: "BF16",
            shape: vec![2],
            bytes: PLAIN.to_vec(),
        });
        Folder { dir, entries }
    }

    fn write(&self) -> PathBuf {
        let kept: Vec<FixtureEntry<'_>> = self.entries.iter().map(OwnedEntry::as_entry).collect();
        checkpoint_fixture::write(&self.dir.join("model.safetensors"), &kept)
            .expect("fixture write");
        self.dir.clone()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Upstream: `zig/src/core/checkpoint_coded_test.zig:227  test "the content
/// digest reads a coded folder: a group's empty tensor starts where the next
/// tensor does"`.
#[test]
fn the_content_digest_reads_a_coded_folder_a_groups_empty_tensor_starts_where_the_next_tensor_does()
{
    let f = Folder::init("digest");
    // the head's group has no split positions: its last tensor is empty, at
    // the offset the norm's bytes begin
    assert_eq!(0, HEAD.split_positions.len());
    let dir = f.write();
    let first = Content::start_with_cache(&dir, false, None)
        .expect("digest start")
        .finish()
        .expect("digest finish");
    let second = Content::start_with_cache(&dir, false, None)
        .expect("digest start")
        .finish()
        .expect("digest finish");
    assert_eq!(first, second);
}
