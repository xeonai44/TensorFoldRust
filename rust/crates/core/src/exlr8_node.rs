//! A node's share of an EXLR8 release: halves [16 r / n, 16 (r + 1) / n) of
//! every expert, and the record a pull leaves.
//!
//! Port of `zig/src/core/exlr8_node.zig` (157 lines). The arena and the
//! allocator are gone: the record owns its strings and the directory is a
//! `Path`.

use std::path::Path;

pub use crate::exlr8_slices;

/// Halves a release is split into.
pub const HALVES: usize = 16;

/// The file a node pull writes beside the release's own files once every half
/// and whole file has checked out.
pub const RECORD_NAME: &str = "exlr8-node.json";

/// Why a node or its record was refused.
#[derive(Debug)]
pub enum Error {
    BadExlr8Node,
    NotAnExlr8Node,
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExlr8Node => "BadExlr8Node",
            Error::NotAnExlr8Node => "NotAnExlr8Node",
            Error::Io(e) => return write!(f, "{e}"),
            Error::Json(e) => return write!(f, "{e}"),
        })
    }
}

impl std::error::Error for Error {}

/// The tag-only refusals compare equal; the payload-carrying ones (I/O and
/// JSON, whose payloads are not comparable) never do.
impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        matches!(
            (self, other),
            (Error::BadExlr8Node, Error::BadExlr8Node)
                | (Error::NotAnExlr8Node, Error::NotAnExlr8Node)
        )
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// Rank `rank` of `ranks` nodes; every node holds the same intermediate
/// channels of every expert, shared included.
///
/// Upstream: `exlr8_node.zig:12  pub const Node`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Node {
    pub rank: u8,
    pub ranks: u8,
}

impl Node {
    /// `"R/N"`, with N dividing 16 so each node holds whole halves.
    ///
    /// Upstream: `exlr8_node.zig:17  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::BadExlr8Node`] for a missing slash, a non-number, or a split
    /// [`Node::init`] refuses.
    pub fn parse(text: &[u8]) -> Result<Node, Error> {
        let slash = text
            .iter()
            .position(|b| *b == b'/')
            .ok_or(Error::BadExlr8Node)?;
        let r = std::str::from_utf8(&text[..slash])
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .ok_or(Error::BadExlr8Node)?;
        let n = std::str::from_utf8(&text[slash + 1..])
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .ok_or(Error::BadExlr8Node)?;
        Node::init(r, n)
    }

    /// A checked rank/split pair.
    ///
    /// Upstream: `exlr8_node.zig:24  pub fn init`.
    ///
    /// # Errors
    /// [`Error::BadExlr8Node`] for a zero or oversized split, one that does
    /// not divide 16, or a rank past it.
    pub fn init(rank: u8, ranks: u8) -> Result<Node, Error> {
        if ranks == 0 || ranks as usize > HALVES || HALVES % ranks as usize != 0 || rank >= ranks {
            return Err(Error::BadExlr8Node);
        }
        Ok(Node { rank, ranks })
    }

    /// The node's first half.
    ///
    /// Upstream: `exlr8_node.zig:29  pub fn first`.
    pub fn first(&self) -> usize {
        HALVES / self.ranks as usize * self.rank as usize
    }

    /// One past the node's last half.
    ///
    /// Upstream: `exlr8_node.zig:33  pub fn end`.
    pub fn end(&self) -> usize {
        self.first() + HALVES / self.ranks as usize
    }

    /// Whether the node holds half `h`.
    ///
    /// Upstream: `exlr8_node.zig:37  pub fn owns`.
    pub fn owns(&self, h: usize) -> bool {
        h >= self.first() && h < self.end()
    }
}

/// What a node pull fetched and checked, as exlr8-node.json records it.
///
/// Upstream: `exlr8_node.zig:43  pub const Record` (its fields borrow an
/// arena there; the port owns its strings).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub repo: String,
    pub revision: String,
    pub set_id: String,
    pub profile: String,
    pub node: Node,
    /// Trellis bytes of the node's halves, every one equal to its xxhash64.
    pub expert_bytes: u64,
    /// Files fetched whole, every one equal to its published sha256.
    pub whole_files: u32,
}

/// The written record's fields, in upstream's order.
fn quote(s: &str) -> String {
    serde_json::to_string(s).expect("a string serializes")
}

impl Record {
    /// Write the record into `dir` as exlr8-node.json.
    ///
    /// Upstream: `exlr8_node.zig:54  pub fn write`. The field order is
    /// upstream's; the halves array is written on one line.
    ///
    /// # Errors
    /// The file's own I/O error.
    pub fn write(&self, dir: &Path) -> Result<(), Error> {
        let text = format!(
            "{{\n  \"format\": \"exlr8-node-v1\",\n  \"repo\": {},\n  \"revision\": {},\n  \"set_id\": {},\n  \"profile\": {},\n  \"rank\": {},\n  \"ranks\": {},\n  \"halves\": [{}, {}],\n  \"expert_bytes\": {},\n  \"whole_files\": {},\n  \"checks\": \"every half's xxhash64 against the index; every whole file's sha256 against hashes/\"\n}}\n",
            quote(&self.repo),
            quote(&self.revision),
            quote(&self.set_id),
            quote(&self.profile),
            self.node.rank,
            self.node.ranks,
            self.node.first(),
            self.node.end(),
            self.expert_bytes,
            self.whole_files,
        );
        std::fs::write(dir.join(RECORD_NAME), text)?;
        Ok(())
    }

    /// The record in `dir`.
    ///
    /// Upstream: `exlr8_node.zig:77  pub fn read`.
    ///
    /// # Errors
    /// [`Error::NotAnExlr8Node`] when the file is absent, over 1 MiB or not
    /// this record; the file's I/O error otherwise.
    pub fn read(dir: &Path) -> Result<Record, Error> {
        use std::io::Read;
        let path = dir.join(RECORD_NAME);
        let file = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::NotAnExlr8Node);
            }
            Err(e) => return Err(Error::Io(e)),
        };
        let mut text = String::new();
        file.take(1 << 20).read_to_string(&mut text)?;
        Record::parse(&text)
    }

    /// Parse the record's JSON.
    ///
    /// Upstream: `exlr8_node.zig:86  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::NotAnExlr8Node`] for invalid JSON, a wrong format, a missing
    /// or mistyped field, or an out-of-range rank, split or whole-file count.
    pub fn parse(text: &str) -> Result<Record, Error> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|_| Error::NotAnExlr8Node)?;
        let o = v.as_object().ok_or(Error::NotAnExlr8Node)?;
        if str_of(o, "format").unwrap_or("") != "exlr8-node-v1" {
            return Err(Error::NotAnExlr8Node);
        }
        let rank = u8::try_from(int(o, "rank").ok_or(Error::NotAnExlr8Node)?)
            .map_err(|_| Error::NotAnExlr8Node)?;
        let ranks = u8::try_from(int(o, "ranks").ok_or(Error::NotAnExlr8Node)?)
            .map_err(|_| Error::NotAnExlr8Node)?;
        Ok(Record {
            repo: str_of(o, "repo").ok_or(Error::NotAnExlr8Node)?.to_string(),
            revision: str_of(o, "revision")
                .ok_or(Error::NotAnExlr8Node)?
                .to_string(),
            set_id: str_of(o, "set_id")
                .ok_or(Error::NotAnExlr8Node)?
                .to_string(),
            profile: str_of(o, "profile")
                .ok_or(Error::NotAnExlr8Node)?
                .to_string(),
            node: Node::init(rank, ranks)?,
            expert_bytes: int(o, "expert_bytes").ok_or(Error::NotAnExlr8Node)?,
            whole_files: u32::try_from(int(o, "whole_files").ok_or(Error::NotAnExlr8Node)?)
                .map_err(|_| Error::NotAnExlr8Node)?,
        })
    }
}

/// The string at `key`, if any.
fn str_of<'a>(o: &'a serde_json::Map<String, serde_json::Value>, key: &str) -> Option<&'a str> {
    o.get(key)?.as_str()
}

/// The non-negative integer at `key`, if any.
fn int(o: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<u64> {
    o.get(key)?.as_u64()
}

/// The release's weight set ID: sha256 over `"<path> <size> <sha256>\n"` of
/// every weight file, sorted by path.
///
/// Upstream: `exlr8_node.zig:116  pub fn setId`.
pub fn set_id(lines: &[&[u8]]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for l in lines {
        h.update(l);
        h.update(b"\n");
    }
    h.finalize().into()
}

/// Upstream: `exlr8_node.zig:127  test "a node holds whole halves; only
/// splits of 16 parse"`.
#[test]
fn a_node_holds_whole_halves_only_splits_of_16_parse() {
    let n = Node::parse(b"1/2").unwrap();
    assert_eq!(n.first(), 8);
    assert_eq!(n.end(), 16);
    assert!(n.owns(8) && n.owns(15) && !n.owns(7));
    let all = Node::parse(b"0/1").unwrap();
    assert!(all.owns(0) && all.owns(15));
    let three = Node::parse(b"3/4").unwrap();
    assert_eq!(three.end() - three.first(), 4);
    for t in [b"2/2".as_slice(), b"0/3", b"0/0", b"1", b"a/2", b"0/32"] {
        assert_eq!(Node::parse(t).unwrap_err(), Error::BadExlr8Node);
    }
}

/// Upstream: `exlr8_node.zig:138  test "a node record reads back what a pull
/// wrote"`.
#[test]
fn a_node_record_reads_back_what_a_pull_wrote() {
    let want = Record {
        repo: "o/m".into(),
        revision: "abc".into(),
        set_id: "x".into(),
        profile: "home".into(),
        node: Node::init(1, 2).unwrap(),
        expert_bytes: 147 << 30,
        whole_files: 170,
    };
    let text = format!(
        "{{\"format\":\"exlr8-node-v1\",\"repo\":\"{}\",\"revision\":\"{}\",\"set_id\":\"{}\",\"profile\":\"{}\",\"rank\":1,\"ranks\":2,\"expert_bytes\":{},\"whole_files\":{}}}",
        want.repo, want.revision, want.set_id, want.profile, want.expert_bytes, want.whole_files
    );
    let got = Record::parse(&text).unwrap();
    assert_eq!(got.profile, "home");
    assert_eq!(got.node, want.node);
    assert_eq!(got.expert_bytes, want.expert_bytes);
    assert_eq!(
        Record::parse("{\"format\":\"other\"}").unwrap_err(),
        Error::NotAnExlr8Node
    );
}

/// Upstream: `exlr8_node.zig:152  test "the set ID hashes newline-ended lines
/// in the order given"`.
#[test]
fn the_set_id_hashes_newline_ended_lines_in_the_order_given() {
    use sha2::{Digest, Sha256};
    let d = set_id(&[b"a 1 x", b"b 2 y"]);
    let want: [u8; 32] = Sha256::digest(b"a 1 x\nb 2 y\n").into();
    assert_eq!(d, want);
}
