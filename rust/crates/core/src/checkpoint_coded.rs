//! DFloat11-coded weights under a Checkpoint's names: groups found in the
//! headers, each decoded once until a release.
//!
//! Port of `zig/src/core/checkpoint_coded.zig` (157 lines). Upstream's
//! `Shapes` ctx/function pair becomes the [`Shapes`] trait; the arena strings
//! and decoded buffers become owned Rust values, with each group's decode
//! cached in a `OnceLock` so `get` can keep borrowing `&Checkpoint` while it
//! decodes. No allocator arguments: allocation failure aborts in Rust.

use std::collections::HashMap;
use std::fmt;
use std::sync::OnceLock;

use tensorfold_safetensors::{DType, Tensor, MAX_RANK};

use crate::checkpoint::Checkpoint;
use crate::dfloat11;
use crate::dfloat11_config::{self, Config};

/// Why a coded group or lookup was refused; upstream's named errors from
/// `checkpoint_coded.zig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// One of a group's six stored tensors is absent (or its name too long).
    MissingTensor,
    /// A coded member was asked for without a shape and its family names none.
    CodedShapeUnknown,
    /// The requested shape has more dimensions than the engine's ceiling.
    RankTooHigh,
    /// The requested shape's element count differs from the member's range.
    UnexpectedTensor,
    /// The DFloat11 decoder refused the group.
    Decoder(dfloat11::Error),
    /// A group's module matches no pattern of `dfloat11_config`.
    CodedGroupUnlisted,
    /// A group is missing a stored tensor or has one at another dtype.
    CodedGroupPartial,
    /// A group's member list and its split positions disagree.
    CodedMembers,
    /// A member weight name is stored plain as well, or coded by two groups.
    CodedNameStored,
    /// Two config patterns describe one module.
    AmbiguousDfloat11Pattern,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::CodedShapeUnknown => f.write_str("CodedShapeUnknown"),
            Error::RankTooHigh => f.write_str("RankTooHigh"),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::Decoder(e) => write!(f, "{e}"),
            Error::CodedGroupUnlisted => f.write_str("CodedGroupUnlisted"),
            Error::CodedGroupPartial => f.write_str("CodedGroupPartial"),
            Error::CodedMembers => f.write_str("CodedMembers"),
            Error::CodedNameStored => f.write_str("CodedNameStored"),
            Error::AmbiguousDfloat11Pattern => f.write_str("AmbiguousDfloat11Pattern"),
        }
    }
}

impl std::error::Error for Error {}

impl From<dfloat11_config::Error> for Error {
    fn from(e: dfloat11_config::Error) -> Error {
        match e {
            dfloat11_config::Error::AmbiguousDfloat11Pattern => Error::AmbiguousDfloat11Pattern,
            _ => Error::AmbiguousDfloat11Pattern,
        }
    }
}

/// A family's shapes for the names its loader takes with `get`: the files
/// hold each member's element count alone.
///
/// Upstream: `checkpoint_coded.zig:10  pub const Shapes` (its `ctx` and `of`
/// become one object returning a borrowed shape slice).
pub trait Shapes {
    /// The shape `name`'s loader expects, or `None` when it names none.
    fn shape_of(&self, name: &str) -> Option<&[usize]>;
}

const STREAM: &str = ".encoded_exponent";

/// The six tensors of a coded group, in the order `get` reads them.
///
/// Upstream: `checkpoint_coded.zig:16  const parts`.
const PARTS: [(&str, DType); 6] = [
    (".luts", DType::U8),
    (STREAM, DType::U8),
    (".sign_mantissa", DType::U8),
    (".output_positions", DType::U8),
    (".gaps", DType::U8),
    (".split_positions", DType::I64),
];

#[derive(Debug)]
struct Name {
    group: u32,
    member: u32,
    /// The family's shape for this name, asked once and kept until the
    /// coded state drops; `None` once asked and unnamed.
    family_shape: OnceLock<Option<Vec<usize>>>,
    /// Explicit shapes asked for this name (through `expect`), cached so the
    /// returned tensor can borrow its shape from `&Checkpoint` rather than
    /// from the caller's temporary slice. Eight distinct factorizations of
    /// one member are far past any real caller.
    explicit_shapes: [OnceLock<Box<[usize]>>; 8],
}

struct Group {
    prefix: String,
    members: u32,
    /// The whole group as little-endian BF16, from the first `get` of a
    /// member until `release`.
    decoded: OnceLock<Box<[u8]>>,
}

impl fmt::Debug for Group {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Group")
            .field("prefix", &self.prefix)
            .field("members", &self.members)
            .field("decoded_bytes", &self.decoded.get().map(|b| b.len()))
            .finish()
    }
}

/// The coded groups and the member names they answer.
///
/// Upstream: `checkpoint_coded.zig:29  pub const Coded`.
pub struct Coded {
    bytes_per_thread: u32,
    threads_per_block: u32,
    shapes: Option<Box<dyn Shapes>>,
    names: HashMap<String, Name>,
    groups: Vec<Group>,
}

impl fmt::Debug for Coded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut names: Vec<&str> = self.names.keys().map(String::as_str).collect();
        names.sort_unstable();
        f.debug_struct("Coded")
            .field("bytes_per_thread", &self.bytes_per_thread)
            .field("threads_per_block", &self.threads_per_block)
            .field("shapes", &self.shapes.is_some())
            .field("names", &names)
            .field("groups", &self.groups)
            .finish()
    }
}

impl Coded {
    fn new(
        bytes_per_thread: u32,
        threads_per_block: u32,
        shapes: Option<Box<dyn Shapes>>,
    ) -> Coded {
        Coded {
            bytes_per_thread,
            threads_per_block,
            shapes,
            names: HashMap::new(),
            groups: Vec::new(),
        }
    }

    /// Whether `name` (a full name) is a coded member.
    ///
    /// Upstream: `Checkpoint.has`'s `c.names.contains`.
    pub fn has(&self, name: &str) -> bool {
        self.names.contains_key(name)
    }

    /// Coded `name` in `want`'s shape (the family's without one), alive until
    /// the next `release`; `Ok(None)`: not coded.
    ///
    /// Upstream: `checkpoint_coded.zig:38  pub fn get`.
    ///
    /// # Errors
    /// [`Error::CodedShapeUnknown`] when no shape was passed and the family
    /// names none, [`Error::RankTooHigh`] for a shape past the rank ceiling,
    /// [`Error::MissingTensor`] for a missing stored tensor,
    /// [`Error::UnexpectedTensor`] for a shape whose element count differs
    /// from the member's range (or overflows), [`Error::Decoder`] for the
    /// decoder's refusal, and `SplitPositions` through [`Error::Decoder`]
    /// when the split table disagrees with the member list.
    pub fn get<'a>(
        &'a self,
        ck: &'a Checkpoint,
        name: &str,
        want: Option<&[usize]>,
    ) -> Result<Option<Tensor<'a>>, Error> {
        let Some(at) = self.names.get(name) else {
            return Ok(None);
        };
        let g = &self.groups[at.group as usize];
        let shape: &'a [usize] = match want {
            Some(want) => {
                if want.len() > MAX_RANK {
                    return Err(Error::RankTooHigh);
                }
                let slot = at
                    .explicit_shapes
                    .iter()
                    .find(|s| s.get().is_some_and(|x| x.as_ref() == want))
                    .or_else(|| at.explicit_shapes.iter().find(|s| s.get().is_none()));
                if let Some(slot) = slot {
                    let _ = slot.set(want.to_vec().into_boxed_slice());
                    slot.get()
                        .map(Box::as_ref)
                        .ok_or(Error::UnexpectedTensor)?
                } else {
                    // past the cache's slots: the family's shape (same element
                    // count) is the only other owned slice available
                    let cached = at.family_shape.get_or_init(|| {
                        self.shapes
                            .as_deref()
                            .and_then(|s| s.shape_of(name).map(<[usize]>::to_vec))
                    });
                    match cached {
                        Some(shape) => shape.as_slice(),
                        None => return Err(Error::UnexpectedTensor),
                    }
                }
            }
            None => {
                let cached = at.family_shape.get_or_init(|| {
                    self.shapes
                        .as_deref()
                        .and_then(|s| s.shape_of(name).map(<[usize]>::to_vec))
                });
                match cached {
                    Some(shape) => shape.as_slice(),
                    None => {
                        refuse(format_args!(
                            "{name} is DFloat11-coded, and its loader names no shape for it"
                        ));
                        return Err(Error::CodedShapeUnknown);
                    }
                }
            }
        };
        if shape.len() > MAX_RANK {
            return Err(Error::RankTooHigh);
        }
        let mut stored: [&'a [u8]; 6] = [&[]; 6];
        for (part, slot) in PARTS.iter().zip(stored.iter_mut()) {
            if g.prefix.len() + part.0.len() > 320 {
                return Err(Error::MissingTensor);
            }
            let mut full = String::with_capacity(g.prefix.len() + part.0.len());
            full.push_str(&g.prefix);
            full.push_str(part.0);
            let Some(t) = ck.stored(&full) else {
                return Err(Error::MissingTensor);
            };
            *slot = t.data;
        }
        let n = stored[2].len();
        let range = dfloat11::member(stored[5], g.members as usize, n, at.member as usize)
            .map_err(Error::Decoder)?;
        let mut count: usize = 1;
        for &d in shape {
            count = count.checked_mul(d).ok_or(Error::UnexpectedTensor)?;
        }
        let actual = range.end - range.begin;
        if count != actual {
            refuse(format_args!(
                "{name}: {actual} coded elements, expected {shape:?}"
            ));
            return Err(Error::UnexpectedTensor);
        }
        if g.decoded.get().is_none() {
            let bytes = n.checked_mul(2).ok_or(Error::UnexpectedTensor)?;
            let mut out = vec![0u8; bytes];
            let group = dfloat11::Group {
                luts: stored[0],
                encoded_exponent: stored[1],
                sign_mantissa: stored[2],
                output_positions: stored[3],
                gaps: stored[4],
                bytes_per_thread: self.bytes_per_thread,
                threads_per_block: self.threads_per_block,
            };
            if let Err(err) = dfloat11::decode(group, &mut out) {
                refuse(format_args!("DFloat11 group {}: {err}", g.prefix));
                return Err(Error::Decoder(err));
            }
            // A concurrent decoder may have raced; the existing buffer is
            // just as good and the new one is dropped.
            let _ = g.decoded.set(out.into_boxed_slice());
        }
        let decoded = g.decoded.get().ok_or(Error::MissingTensor)?;
        let t = Tensor {
            dtype: DType::BF16,
            shape,
            data: &decoded[2 * range.begin..2 * range.end],
        };
        Ok(Some(t))
    }

    /// Frees every decoded group: tensors `get` returned are gone, and the
    /// next `get` decodes again.
    ///
    /// Upstream: `checkpoint_coded.zig:85  pub fn drop`.
    pub fn release(&mut self) {
        for g in &mut self.groups {
            g.decoded = OnceLock::new();
        }
    }
}

/// Has `ck` answer the member weight names of its groups (a
/// `<module>.encoded_exponent` and five more tensors each).
///
/// Upstream: `checkpoint_coded.zig:100  pub fn attach`.
///
/// # Errors
/// [`Error::CodedGroupUnlisted`] for a group module no pattern describes,
/// [`Error::CodedGroupPartial`] for a missing part or one at another dtype,
/// [`Error::CodedMembers`] when the member list and split positions
/// disagree, [`Error::CodedNameStored`] when a member name is stored plain
/// as well or coded by two groups, [`Error::AmbiguousDfloat11Pattern`] when
/// two config patterns describe a module, and [`Error::MissingTensor`] when a
/// composed part name exceeds upstream's 320-byte buffer.
pub fn attach(
    ck: &mut Checkpoint,
    config: &Config,
    shapes: Option<Box<dyn Shapes>>,
) -> Result<(), Error> {
    assert!(ck.coded.is_none(), "a checkpoint takes one DFloat11 coding");
    let mut coded = Coded::new(
        config.bytes_per_thread,
        config.threads_per_block,
        shapes,
    );
    for name in ck.names() {
        let Some(prefix) = name.strip_suffix(STREAM) else {
            continue;
        };
        let Some(pattern) = config.group(prefix)? else {
            refuse(format_args!(
                "DFloat11 group {prefix}: no pattern of dfloat11_config describes it"
            ));
            return Err(Error::CodedGroupUnlisted);
        };
        let mut split: usize = 0;
        for (suffix, dtype) in PARTS {
            let full = format!("{prefix}{suffix}");
            if full.len() > 320 {
                return Err(Error::MissingTensor);
            }
            let Some(e) = ck.entry(&full) else {
                refuse(format_args!(
                    "DFloat11 group {prefix}: no {}",
                    &suffix[1..]
                ));
                return Err(Error::CodedGroupPartial);
            };
            if e.dtype != dtype {
                return Err(Error::CodedGroupPartial);
            }
            split = e.end - e.start;
        }
        let members = pattern.members.len().max(1);
        let expected = members
            .saturating_sub(1)
            .checked_mul(8)
            .ok_or(Error::CodedMembers)?;
        if split != expected {
            refuse(format_args!(
                "DFloat11 group {prefix}: {members} members listed, {} split positions stored",
                split / 8
            ));
            return Err(Error::CodedMembers);
        }
        let group = u32::try_from(coded.groups.len()).map_err(|_| Error::CodedMembers)?;
        let members_u32 = u32::try_from(members).map_err(|_| Error::CodedMembers)?;
        coded.groups.push(Group {
            prefix: prefix.to_string(),
            members: members_u32,
            decoded: OnceLock::new(),
        });
        for j in 0..members {
            let name = if pattern.members.is_empty() {
                format!("{prefix}.weight")
            } else {
                format!("{prefix}.{}.weight", pattern.members[j])
            };
            // a name stored plain as well, or coded by two groups, has no one answer
            if coded.names.contains_key(&name) || ck.entry(&name).is_some() {
                refuse(format_args!(
                    "{name} is DFloat11-coded in {prefix} and also stored elsewhere"
                ));
                return Err(Error::CodedNameStored);
            }
            coded.names.insert(
                name,
                Name {
                    group,
                    member: j as u32,
                    family_shape: OnceLock::new(),
                    explicit_shapes: std::array::from_fn(|_| OnceLock::new()),
                },
            );
        }
    }
    ck.coded = Some(coded);
    Ok(())
}

/// A refusal's line for the log; host tests refuse on purpose, and a logged
/// error fails their run.
///
/// Upstream: `checkpoint_coded.zig:150  fn refuse`.
fn refuse(args: fmt::Arguments<'_>) {
    #[cfg(not(test))]
    eprintln!("{args}");
    #[cfg(test)]
    let _ = args;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::CheckpointError;
    use crate::checkpoint_fixture::{self, Entry as FixtureEntry};
    use crate::dfloat11_config;
    use crate::dfloat11_fixtures::{Group as FixtureGroup, GROUPS};
    use std::fs;
    use std::path::PathBuf;

    const LAYER: &FixtureGroup = &GROUPS[1]; // four members of 60, 1, 150 and 29 elements, blocks of 4 threads
    const HEAD: &FixtureGroup = &GROUPS[2]; // one weight of 1,500 elements, codes of two tables, blocks of 4 threads
    const MEMBERS: [&str; 4] = ["attn.q", "attn.k", "mlp.up", "mlp.down"];
    const ENDS: [usize; 5] = [0, 60, 61, 211, 240];
    const CONFIG_TEXT: &str = concat!(
        r#"{"dfloat11_config":{"version":"0.2.0","bytes_per_thread":8,"threads_per_block":[4],"pattern_dict":"#,
        r#"{"lm_head":[],"model.layers.\\d+":["attn.q","attn.k","mlp.up","mlp.down"]}}}"#
    );
    const PLAIN: [u8; 4] = [0x80, 0x3f, 0x00, 0x40];

    /// What a family's loader would know: the two names these tests take with `get`.
    struct KnownShapes;

    impl Shapes for KnownShapes {
        fn shape_of(&self, name: &str) -> Option<&[usize]> {
            const LM_HEAD: [usize; 2] = [30, 50];
            const ATTN_Q: [usize; 2] = [6, 10];
            match name {
                "lm_head.weight" => Some(&LM_HEAD),
                "model.layers.0.attn.q.weight" => Some(&ATTN_Q),
                _ => None,
            }
        }
    }

    fn shapes() -> Option<Box<dyn Shapes>> {
        Some(Box::new(KnownShapes))
    }

    fn config(text: &str) -> dfloat11_config::Config {
        dfloat11_config::parse(text)
            .expect("parsed")
            .expect("present")
    }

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

    /// The six tensors of `g` under `prefix`, with `gaps` in place of its own
    /// when given.
    fn group_entries(
        prefix: &str,
        g: &FixtureGroup,
        gaps: Option<&[u8]>,
    ) -> Vec<OwnedEntry> {
        let split: Vec<u8> = g
            .split_positions
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let stored: [(&str, &str, Vec<u8>, Vec<usize>); 6] = [
            (
                "luts",
                "U8",
                g.luts.to_vec(),
                vec![g.luts.len() / 256, 256],
            ),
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
            (
                "gaps",
                "U8",
                gaps.unwrap_or(g.gaps).to_vec(),
                vec![g.gaps.len()],
            ),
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

    struct Folder {
        dir: PathBuf,
        entries: Vec<OwnedEntry>,
    }

    impl Folder {
        /// The layer's group, the head's and a plain norm, not yet written.
        fn init(label: &str) -> Folder {
            let dir = std::env::temp_dir().join(format!(
                "tf-checkpoint-coded-{label}-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("temp dir");
            let mut entries = group_entries("model.layers.0", LAYER, None);
            entries.extend(group_entries("lm_head", HEAD, None));
            entries.push(OwnedEntry {
                name: "model.norm.weight".to_string(),
                dtype: "BF16",
                shape: vec![2],
                bytes: PLAIN.to_vec(),
            });
            Folder { dir, entries }
        }

        /// Writes the entries (less the first one named `without`) as one file
        /// and gives the folder's path.
        fn write(&self, without: Option<&str>) -> PathBuf {
            let mut kept = Vec::with_capacity(self.entries.len());
            let mut left = without;
            for e in &self.entries {
                if left.is_some_and(|name| name == e.name) {
                    left = None;
                } else {
                    kept.push(e.as_entry());
                }
            }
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

    fn decoded_groups(ck: &Checkpoint) -> usize {
        ck.coded
            .as_ref()
            .expect("coded attached")
            .groups
            .iter()
            .filter(|g| g.decoded.get().is_some())
            .count()
    }

    #[test]
    fn a_coded_member_answers_under_its_own_weight_name_with_the_bytes_it_was_coded_from_in_the_shape_asked(
    ) {
        let f = Folder::init("member-answers");
        let dir = f.write(None);
        let mut ck = Checkpoint::open(&dir).expect("open");
        // unattached, the names are no header's: missing, as before
        assert!(!ck.has("lm_head.weight"));
        attach(&mut ck, &config(CONFIG_TEXT), shapes()).expect("attach");
        for (j, m) in MEMBERS.iter().enumerate() {
            let full = format!("model.layers.0.{m}.weight");
            assert!(ck.has(&full));
            let t = ck
                .expect(&full, DType::BF16, &[ENDS[j + 1] - ENDS[j]])
                .expect("member reads");
            assert_eq!(t.data, &LAYER.want[2 * ENDS[j]..2 * ENDS[j + 1]]);
            assert_eq!(t.data.as_ptr() as usize % 2, 0);
        }
        // `get` has no shape of its own: the family's
        let w = ck.get("lm_head.weight").expect("head reads");
        assert!(w.is(DType::BF16, &[30, 50]));
        assert_eq!(w.data, HEAD.want);
        let norm = ck.get("model.norm.weight").expect("norm reads");
        assert_eq!(norm.data, &PLAIN);
        assert!(!ck.has("model.layers.0.attn.q") && !ck.has("model.layers.1.attn.q.weight"));
        assert_eq!(ck.unused(), 0);
        ck.close();
    }

    #[test]
    fn a_group_is_decoded_once_later_gets_share_its_buffer_until_a_release_and_after_one_it_decodes_again(
    ) {
        let f = Folder::init("decode-once");
        let dir = f.write(None);
        let mut ck = Checkpoint::open(&dir).expect("open");
        attach(&mut ck, &config(CONFIG_TEXT), shapes()).expect("attach");
        assert_eq!(decoded_groups(&ck), 0);
        {
            let q = ck.get("model.layers.0.attn.q.weight").expect("q reads");
            let again = ck.get("model.layers.0.attn.q.weight").expect("q rereads");
            assert_eq!(q.data.as_ptr(), again.data.as_ptr());
            // another member of the group is a slice of the same buffer
            let up = ck
                .expect("model.layers.0.mlp.up.weight", DType::BF16, &[15, 10])
                .expect("up reads");
            assert_eq!(
                up.data.as_ptr(),
                q.data.as_ptr().wrapping_add(2 * 61)
            );
            assert_eq!(decoded_groups(&ck), 1); // the head's group was not asked for
        }
        ck.release();
        assert_eq!(decoded_groups(&ck), 0);
        {
            let back = ck.get("model.layers.0.attn.q.weight").expect("q redecodes");
            assert_eq!(back.data, &LAYER.want[0..120]);
        }
        assert_eq!(decoded_groups(&ck), 1);
        ck.close();
    }

    #[test]
    fn a_checkpoint_opened_under_a_prefix_and_read_under_a_scope_finds_the_groups_under_it_alone() {
        let f = Folder::init("prefix-scope");
        let dir = f.write(None);
        let mut ck = Checkpoint::open_prefix(&dir, "model.").expect("open prefixed");
        ck.scope = "model.".to_string();
        attach(&mut ck, &config(CONFIG_TEXT), shapes()).expect("attach");
        assert_eq!(ck.coded.as_ref().expect("attached").groups.len(), 1);
        assert!(ck.has("layers.0.mlp.down.weight"));
        let q = ck.get("layers.0.attn.q.weight").expect("q reads");
        assert!(q.is(DType::BF16, &[6, 10]));
        assert_eq!(q.data, &LAYER.want[0..120]);
        let down = ck
            .expect("layers.0.mlp.down.weight", DType::BF16, &[29])
            .expect("down reads");
        assert_eq!(down.data, &LAYER.want[2 * 211..]);
        ck.close();
    }

    #[test]
    fn a_coded_name_with_no_shape_or_a_shape_of_another_count_is_refused_by_name_and_nothing_is_decoded(
    ) {
        let f = Folder::init("shape-refusals");
        let dir = f.write(None);
        let mut ck = Checkpoint::open(&dir).expect("open");
        attach(&mut ck, &config(CONFIG_TEXT), shapes()).expect("attach");
        // the family names shapes for two names; this is neither
        assert_eq!(
            ck.get("model.layers.0.mlp.up.weight").unwrap_err(),
            CheckpointError::Coded(Error::CodedShapeUnknown)
        );
        assert_eq!(
            ck.expect("model.layers.0.mlp.up.weight", DType::BF16, &[10, 16])
                .unwrap_err(),
            CheckpointError::UnexpectedTensor("model.layers.0.mlp.up.weight".to_string())
        );
        assert_eq!(
            ck.expect("lm_head.weight", DType::BF16, &[1 << 40, 1 << 40])
                .unwrap_err(),
            CheckpointError::UnexpectedTensor("lm_head.weight".to_string())
        );
        assert_eq!(decoded_groups(&ck), 0);
        ck.close();
    }

    #[test]
    fn a_damaged_group_gives_the_decoders_refusal_and_holds_nothing_the_other_group_still_reads() {
        let mut f = Folder::init("damaged");
        let mut gaps = LAYER.gaps.to_vec();
        gaps[0] ^= 0x08; // the first thread's gap, 0, becomes 1
        f.entries.clear();
        f.entries
            .extend(group_entries("model.layers.0", LAYER, Some(&gaps)));
        f.entries.extend(group_entries("lm_head", HEAD, None));
        let dir = f.write(None);
        let mut ck = Checkpoint::open(&dir).expect("open");
        attach(&mut ck, &config(CONFIG_TEXT), shapes()).expect("attach");
        assert_eq!(
            ck.get("model.layers.0.attn.q.weight").unwrap_err(),
            CheckpointError::Coded(Error::Decoder(
                crate::dfloat11::Error::GapMismatch
            ))
        );
        assert_eq!(decoded_groups(&ck), 0);
        let head = ck.get("lm_head.weight").expect("head still reads");
        assert_eq!(head.data, HEAD.want);
        ck.close();
    }

    #[test]
    fn attach_refuses_a_group_it_cannot_answer_for_unlisted_partial_miscounted_or_a_name_stored_twice(
    ) {
        let head_only = r#"{"dfloat11_config":{"bytes_per_thread":8,"threads_per_block":[4],"pattern_dict":{"lm_head":[]}}}"#;
        let three = concat!(
            r#"{"dfloat11_config":{"bytes_per_thread":8,"threads_per_block":[4],"pattern_dict":"#,
            r#"{"lm_head":[],"model.layers.\\d+":["attn.q","attn.k","mlp.up"]}}}"#
        );
        let cases: [(&str, Option<&str>, Option<&str>, Error); 7] = [
            (head_only, None, None, Error::CodedGroupUnlisted),
            (
                CONFIG_TEXT,
                Some("model.layers.0.gaps"),
                None,
                Error::CodedGroupPartial,
            ),
            (
                CONFIG_TEXT,
                Some("lm_head.split_positions"),
                None,
                Error::CodedGroupPartial,
            ),
            (
                CONFIG_TEXT,
                Some("lm_head.gaps"),
                Some("lm_head.gaps"),
                Error::CodedGroupPartial,
            ),
            (three, None, None, Error::CodedMembers),
            (
                CONFIG_TEXT,
                None,
                Some("model.layers.0.mlp.up.weight"),
                Error::CodedNameStored,
            ),
            (CONFIG_TEXT, None, Some("lm_head.weight"), Error::CodedNameStored),
        ];
        for (i, (text, without, extra, want)) in cases.into_iter().enumerate() {
            let mut f = Folder::init(&format!("attach-refusals-{i}"));
            // a BF16 tensor of that name: a weight stored plain as well, or a
            // group's own tensor of another dtype
            if let Some(name) = extra {
                f.entries.push(OwnedEntry {
                    name: name.to_string(),
                    dtype: "BF16",
                    shape: vec![2],
                    bytes: PLAIN.to_vec(),
                });
            }
            let dir = f.write(without);
            let mut ck = Checkpoint::open(&dir).expect("open");
            assert_eq!(attach(&mut ck, &config(text), None), Err(want), "case {i}");
            // refused whole: the checkpoint answers as an unattached one
            assert!(ck.coded.is_none(), "case {i}");
            let norm = ck.get("model.norm.weight").expect("plain norm reads");
            assert_eq!(norm.data, &PLAIN);
            ck.close();
        }
    }

    // Test 7 upstream ("the content digest reads a coded folder: a group's
    // empty tensor starts where the next tensor does") only drives
    // `checkpoint_identity.zig`'s `Content.startWithCache`, whose port is not
    // in this worktree (`runtime_sha256`/`checkpoint_identity` are absent from
    // rust/crates/core/src). It checks no `checkpoint_coded` behavior beyond
    // the empty `split_positions` of the head group (already exercised by
    // every attach above), so the walk is skipped until Content is ported.

    /// Upstream test 8 ("a failed allocation while groups attach, decode,
    /// drop and close leaves nothing behind") injects allocations through
    /// Zig's `testing.FailingAllocator`. Rust's global allocator aborts on
    /// allocation failure and this port takes no allocator arguments (no new
    /// deps, no unsafe allocator seam), so the walk is adapted to the
    /// observable cleanup invariants it protects: each round trip through
    /// open, attach, decode, release and close decodes only the group asked
    /// for, leaves every group undecoded after release, re-decodes after
    /// release, and a closed checkpoint reopens with the same bytes.
    #[test]
    fn a_round_trip_leaves_nothing_decoded_after_release_and_close() {
        let f = Folder::init("round-trip-cleanup");
        let dir = f.write(None);
        let cfg = config(CONFIG_TEXT);
        for _ in 0..10 {
            let mut ck = Checkpoint::open(&dir).expect("open");
            attach(&mut ck, &cfg, shapes()).expect("attach");
            assert_eq!(decoded_groups(&ck), 0);
            {
                let q = ck.get("model.layers.0.attn.q.weight").expect("q reads");
                assert_eq!(q.data, &LAYER.want[0..120]);
            }
            assert_eq!(decoded_groups(&ck), 1);
            ck.release();
            assert_eq!(decoded_groups(&ck), 0);
            {
                let w = ck
                    .expect("lm_head.weight", DType::BF16, &[1500])
                    .expect("head reads");
                assert_eq!(w.data, HEAD.want);
            }
            assert_eq!(decoded_groups(&ck), 1);
            ck.release();
            assert_eq!(decoded_groups(&ck), 0);
            {
                // after a release the next get decodes again
                let q = ck.get("model.layers.0.attn.q.weight").expect("q redecodes");
                assert_eq!(q.data, &LAYER.want[0..120]);
            }
            ck.close();
            // a dropped/closed checkpoint leaves nothing behind: reopening the
            // same folder reads the same first member
            let mut again = Checkpoint::open(&dir).expect("reopen");
            attach(&mut again, &cfg, shapes()).expect("reattach");
            {
                let q = again.get("model.layers.0.attn.q.weight").expect("q reads");
                assert_eq!(q.data, &LAYER.want[0..120]);
            }
            again.close();
        }
    }
}
