//! EXL3 checkpoint groups: every `{prefix}.trellis` and its parts, admitted
//! from the safetensors headers.
//!
//! Port of `zig/src/core/exl3_load.zig` (425 lines). Allocator arguments are
//! gone: the scan owns its prefixes and the checkpoint mapping, and the
//! checkpoint's arena becomes local `String`s. The codebook enum is
//! re-exported from [`crate::exl3_format`], where the same three books live.

use crate::checkpoint::{Checkpoint, CheckpointError, OpenError};
use std::path::Path;
use tensorfold_safetensors::safetensors::Entry;
use tensorfold_safetensors::{DType, Tensor};

/// The three codebooks (upstream `exl3_load.zig:6  pub const Codebook`).
///
/// Shared with [`crate::exl3_format::Codebook`] rather than declared twice.
pub use crate::exl3_format::Codebook;

/// format.py's MARKERS: a scalar int32 tensor per codebook, whose value must
/// be the magic.
///
/// Upstream: `exl3_load.zig:9  pub const Marker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marker {
    pub name: &'static str,
    pub codebook: Codebook,
    pub value: u32,
}

/// The two codebook markers (upstream `exl3_load.zig:10  pub const markers`).
pub const MARKERS: [Marker; 2] = [
    Marker {
        name: "mcg",
        codebook: Codebook::Mcg,
        value: 0xCBAC_1FED,
    },
    Marker {
        name: "mul1",
        codebook: Codebook::Mul1,
        value: 0x83DC_D12D,
    },
];

/// One admitted group: a trellis int16 `[K/16, N/16, 16 * bits]`, its scales,
/// and the optional bias.
///
/// Upstream: `exl3_load.zig:16  pub const Group`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub prefix: String,
    /// 2 * bits; odd halves are the mul1 half steps
    pub halves: u16,
    pub codebook: Codebook,
    pub k: usize,
    pub n: usize,
    /// fp16 scales; false: the packed sign words su and sv
    pub suh: bool,
    pub bias: bool,
}

/// Counts of the admitted groups, by halves and for the routed experts' down
/// projections.
///
/// Upstream: `exl3_load.zig:27  pub const Summary`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub groups: usize,
    pub inst3: usize,
    pub mcg: usize,
    pub mul1: usize,
    pub suh_svh: usize,
    pub su_sv: usize,
    pub bias: usize,
    /// by halves, 2 to 16
    pub bits: [usize; 17],
    /// `*.experts.*.down_proj` by halves
    pub experts_down: [usize; 17],
}

impl Summary {
    /// Upstream: `exl3_load.zig:38  fn bump`.
    fn bump(&mut self, g: &Group) {
        self.groups += 1;
        match g.codebook {
            Codebook::Inst3 => self.inst3 += 1,
            Codebook::Mcg => self.mcg += 1,
            Codebook::Mul1 => self.mul1 += 1,
        }
        if g.suh {
            self.suh_svh += 1;
        } else {
            self.su_sv += 1;
        }
        if g.bias {
            self.bias += 1;
        }
        let halves = g.halves as usize;
        self.bits[halves] += 1;
        if g.prefix.ends_with(".down_proj") && g.prefix.contains(".experts.") {
            self.experts_down[halves] += 1;
        }
    }
}

/// One group's tensors: the trellis words, its scales, and the optional bias.
///
/// Upstream: `exl3_load.zig:53  pub const Parts`.
#[derive(Clone, Debug)]
pub struct Parts<'a> {
    pub trellis: Tensor<'a>,
    pub suh: Tensor<'a>,
    pub svh: Tensor<'a>,
    pub bias: Option<Tensor<'a>>,
    /// su/sv sign words instead of fp16 scales
    pub suh_packed: bool,
}

/// Why a group, a part or a kept range was refused.
///
/// The named variants are upstream's error names in `exl3_load.zig`;
/// `Open` and `Checkpoint` carry the checkpoint layer's errors through.
#[derive(Debug)]
pub enum Error {
    /// Upstream: `error.Refuse` (`admit`, `scale`).
    Refuse,
    /// Upstream: `error.BadTrellis` (`Scan.parts`).
    BadTrellis,
    /// Upstream: `error.BadScales` (`Scan.parts`).
    BadScales,
    /// Upstream: `error.BadBias` (`Scan.parts`).
    BadBias,
    /// Upstream: `error.Exl3ShapeOverflow` (`keptRanges`).
    Exl3ShapeOverflow,
    /// The checkpoint folder refused to open.
    Open(OpenError),
    /// A checkpoint lookup refused.
    Checkpoint(CheckpointError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Refuse => f.write_str("Refuse"),
            Error::BadTrellis => f.write_str("BadTrellis"),
            Error::BadScales => f.write_str("BadScales"),
            Error::BadBias => f.write_str("BadBias"),
            Error::Exl3ShapeOverflow => f.write_str("Exl3ShapeOverflow"),
            Error::Open(e) => write!(f, "{e}"),
            Error::Checkpoint(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<OpenError> for Error {
    fn from(e: OpenError) -> Error {
        Error::Open(e)
    }
}

impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Error {
        Error::Checkpoint(e)
    }
}

/// The admitted groups and their refused trellis count.
///
/// Upstream: `exl3_load.zig:61  pub const Scan`.
#[derive(Debug)]
pub struct Scan {
    pub ck: Checkpoint,
    pub groups: Vec<Group>,
    pub summary: Summary,
    /// trellis tensors refused: another format's tensors, a broken or
    /// half-written group
    pub bad: usize,
}

impl Scan {
    /// The group a tensor prefix names, if any.
    ///
    /// Upstream: `exl3_load.zig:75  pub fn find`.
    pub fn find(&self, prefix: &str) -> Option<usize> {
        self.groups.iter().position(|g| g.prefix == prefix)
    }

    /// One group's tensors, their layouts checked on the way out.
    ///
    /// Upstream: `exl3_load.zig:81  pub fn parts`.
    pub fn parts(&self, gi: usize) -> Result<Parts<'_>, Error> {
        let g = &self.groups[gi];
        let trellis_name = format!("{}.trellis", g.prefix);
        let trellis = self.ck.get(&trellis_name)?;
        if !trellis.is(
            DType::I16,
            &[g.k / 16, g.n / 16, g.halves as usize * 8],
        ) {
            return Err(Error::BadTrellis);
        }
        let su_name = if g.suh { "suh" } else { "su" };
        let sv_name = if g.suh { "svh" } else { "sv" };
        let suh = self.ck.get(&format!("{}.{}", g.prefix, su_name))?;
        let svh = self.ck.get(&format!("{}.{}", g.prefix, sv_name))?;
        let in_shape = if g.suh { g.k } else { g.k / 16 };
        let out_shape = if g.suh { g.n } else { g.n / 16 };
        let dtype = if g.suh { DType::F16 } else { DType::I16 };
        if !suh.is(dtype, &[in_shape]) || !svh.is(dtype, &[out_shape]) {
            return Err(Error::BadScales);
        }
        let mut bias = None;
        if g.bias {
            let b = self.ck.get(&format!("{}.bias", g.prefix))?;
            if !b.is(DType::F16, &[g.n]) {
                return Err(Error::BadBias);
            }
            bias = Some(b);
        }
        Ok(Parts {
            trellis,
            suh,
            svh,
            bias,
            suh_packed: !g.suh,
        })
    }
}

/// Every trellis tensor of `dir`'s shards, admitted or counted as refused.
///
/// Upstream: `exl3_load.zig:103  pub fn scan`.
pub fn scan(dir: &Path) -> Result<Scan, Error> {
    let ck = Checkpoint::open(dir)?;
    let mut groups = Vec::new();
    let mut summary = Summary::default();
    let mut bad: usize = 0;
    for (name, e) in ck.entries() {
        let Some(prefix) = name.strip_suffix(".trellis") else {
            continue;
        };
        match admit(&ck, prefix, e) {
            Ok(g) => {
                summary.bump(&g);
                groups.push(g);
            }
            Err(_) => bad += 1,
        }
    }
    Ok(Scan {
        ck,
        groups,
        summary,
        bad,
    })
}

/// The number of elements a tensor's header shape names.
fn numel(t: &Tensor<'_>) -> usize {
    t.shape.iter().copied().product()
}

/// parse_group's admission: the trellis layout, the codebook marker's value,
/// and the group's parts.
///
/// Upstream: `exl3_load.zig:134  fn admit`.
fn admit(ck: &Checkpoint, prefix: &str, e: &Entry) -> Result<Group, Error> {
    if e.dtype != DType::I16 || e.shape.len() != 3 {
        return Err(Error::Refuse);
    }
    let halves = e.shape[2] / 8; // the trellis's last dim is 16 * bits
    if e.shape[2] % 8 != 0 || !(2..=16).contains(&halves) {
        return Err(Error::Refuse);
    }
    // checked: a wrapped K or N is refused, not admitted at the wrapped size
    if e.shape[0] > usize::MAX / 16 || e.shape[1] > usize::MAX / 16 {
        return Err(Error::Refuse);
    }
    let k = e.shape[0] * 16;
    let n = e.shape[1] * 16;
    if k % 128 != 0 || n % 128 != 0 {
        return Err(Error::Refuse);
    }
    let mut codebook = Codebook::Inst3;
    let mut marker: Option<Marker> = None;
    for m in MARKERS {
        if ck.has(&format!("{prefix}.{}", m.name)) {
            if marker.is_some() {
                return Err(Error::Refuse); // both codebooks' markers: not a loadable group
            }
            marker = Some(m);
            codebook = m.codebook;
        }
    }
    if halves % 2 == 1 && codebook != Codebook::Mul1 {
        return Err(Error::Refuse); // odd halves are the mul1 half steps
    }
    if let Some(m) = marker {
        let t = ck
            .get(&format!("{prefix}.{}", m.name))
            .map_err(|_| Error::Refuse)?;
        if t.data.len() != 4
            || u32::from_le_bytes(t.data[0..4].try_into().expect("four bytes")) != m.value
        {
            return Err(Error::Refuse);
        }
    }
    let su = scale(ck, prefix, "suh", k, "su", k / 16)?;
    let sv = scale(ck, prefix, "svh", n, "sv", n / 16)?;
    if su.is_none() || sv.is_none() || su != sv {
        return Err(Error::Refuse); // one fp16, one packed: a half-written group
    }
    let bias = scale(ck, prefix, "bias", n, "", 0)?;
    Ok(Group {
        prefix: prefix.to_string(),
        halves: halves as u16,
        codebook,
        k,
        n,
        suh: su == Some(Scales::F16),
        bias: bias.is_some(),
    })
}

/// fp16 per row, or the packed sign words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scales {
    F16,
    Words,
}

/// One part's admission: the fp16 name, or the packed-words fallback; a
/// missing input scale (or fallback) is refused.
///
/// Upstream: `exl3_load.zig:164  fn scale`.
fn scale(
    ck: &Checkpoint,
    prefix: &str,
    name: &str,
    len: usize,
    packed_name: &str,
    packed_len: usize,
) -> Result<Option<Scales>, Error> {
    let full = format!("{prefix}.{name}");
    if !ck.has(&full) {
        if packed_name.is_empty() {
            return Ok(None); // an optional part
        }
        let packed_full = format!("{prefix}.{packed_name}");
        if !ck.has(&packed_full) {
            return Err(Error::Refuse);
        }
        let p = ck.get(&packed_full).map_err(|_| Error::Refuse)?;
        if p.dtype != DType::I16 || numel(&p) != packed_len {
            return Err(Error::Refuse);
        }
        return Ok(Some(Scales::Words));
    }
    let t = ck.get(&full).map_err(|_| Error::Refuse)?;
    if t.dtype != DType::F16 || numel(&t) != len {
        return Err(Error::Refuse);
    }
    Ok(Some(Scales::F16))
}

/// The bytes an EXL3 loader takes of one tensor, by name, given the rank's
/// cut of `[lo, hi)` elements.
///
/// Upstream: `exl3_load.zig:375  pub fn keptRanges`.
///
/// # Errors
/// [`Error::Exl3ShapeOverflow`] when a trellis range's byte arithmetic
/// overflows u64.
pub fn kept_ranges(
    lo: usize,
    hi: usize,
    name: &str,
    entry: &Entry,
    at: u64,
    out: &mut Vec<[u64; 2]>,
) -> Result<(), Error> {
    if hi <= lo || lo % 16 != 0 || hi % 16 != 0 {
        return Ok(());
    }
    let first: u64 = (lo / 16) as u64;
    let nt: u64 = (hi / 16) as u64 - first; // the rank's tiles across the axis the cut takes
    if name.ends_with(".trellis") {
        if entry.dtype != DType::I16 || entry.shape.len() != 3 {
            return Ok(());
        }
        // checked: an empty tensor's header passes with any width ([0, 0, 2^63] at offsets [0, 0] is 0 bytes)
        let dim2 = u64::try_from(entry.shape[2]).map_err(|_| Error::Exl3ShapeOverflow)?;
        let tile = dim2
            .checked_mul(2)
            .ok_or(Error::Exl3ShapeOverflow)?; // a 16 x 16 tile's bytes
        // gate and up keep 8 KiB of every 16 KiB row: 7.4x slower per byte on NVMe (#5455), so they stay whole
        if !name.ends_with(".down_proj.trellis") {
            return Ok(());
        }
        let dim0 = u64::try_from(entry.shape[0]).map_err(|_| Error::Exl3ShapeOverflow)?;
        if (hi / 16) as u64 > dim0 {
            return Ok(()); // past its rows: leave the tensor whole
        }
        let other = u64::try_from(entry.shape[1]).map_err(|_| Error::Exl3ShapeOverflow)?; // the tiles across the axis the cut leaves whole
        let row = other
            .checked_mul(tile)
            .ok_or(Error::Exl3ShapeOverflow)?; // one tile row's bytes
        let skip = first.checked_mul(row).ok_or(Error::Exl3ShapeOverflow)?;
        let keep = nt.checked_mul(row).ok_or(Error::Exl3ShapeOverflow)?;
        let start = at.checked_add(skip).ok_or(Error::Exl3ShapeOverflow)?;
        let end = start.checked_add(keep).ok_or(Error::Exl3ShapeOverflow)?;
        out.push([start, end]);
        return Ok(());
    }
    if entry.dtype != DType::F16 || entry.shape.len() != 1 {
        return Ok(());
    }
    // suh: the input's scales (gate and up need every input, down the rank's half); svh: the output's, the other way
    let down_suh = name.ends_with(".down_proj.suh");
    let gu_svh = name.ends_with(".gate_proj.svh") || name.ends_with(".up_proj.svh");
    if (!down_suh && !gu_svh) || (hi as u64) > entry.shape[0] as u64 {
        return Ok(());
    }
    let lo = u64::try_from(lo).map_err(|_| Error::Exl3ShapeOverflow)?;
    let hi = u64::try_from(hi).map_err(|_| Error::Exl3ShapeOverflow)?;
    let start = at
        .checked_add(lo.checked_mul(2).ok_or(Error::Exl3ShapeOverflow)?)
        .ok_or(Error::Exl3ShapeOverflow)?;
    let end = at
        .checked_add(hi.checked_mul(2).ok_or(Error::Exl3ShapeOverflow)?)
        .ok_or(Error::Exl3ShapeOverflow)?;
    out.push([start, end]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    /// A per-process, per-test directory under the system temp dir.
    fn fixture_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-exl3-load-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("fixture dir");
        dir
    }

    /// One safetensors image: the eight-byte length, the header text, the data.
    fn safetensors(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + header.len() + data.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    /// Writes a `model.safetensors` fixture and returns its directory.
    fn write_model(name: &str, bytes: &[u8]) -> PathBuf {
        let dir = fixture_dir(name);
        fs::write(dir.join("model.safetensors"), bytes).expect("write fixture");
        dir
    }

    /// Upstream: `exl3_load.zig:179  test "a hand-built safetensors file admits
    /// its one group and refuses the scaleless one"`.
    #[test]
    fn a_hand_built_safetensors_file_admits_its_one_group_and_refuses_the_scaleless_one() {
        // one full group (trellis [8, 8, 32] i16, fp16 scales, the mul1 marker) and one without scales
        let trellis = [0u8; 4096];
        let scales = [0u8; 256];
        let marker = [0x2Du8, 0xD1, 0xDC, 0x83]; // 0x83DCD12D little-endian
        let entries = [
            (DType::I16, vec![8usize, 8, 32], 0usize, 4096usize, "I16"),
            (DType::F16, vec![128], 4096, 4352, "F16"),
            (DType::F16, vec![128], 4352, 4608, "F16"),
            (DType::I32, vec![1], 4608, 4612, "I32"),
            (DType::I16, vec![8, 8, 32], 4612, 4612 + 4096, "I16"),
        ];
        let names = ["a.trellis", "a.suh", "a.svh", "a.mul1", "b.trellis"];
        let mut header = String::from("{");
        for (i, name) in names.iter().enumerate() {
            if i != 0 {
                header.push(',');
            }
            let (_, shape, begin, end, dt) = &entries[i];
            header.push_str(&format!("\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":["));
            for (j, d) in shape.iter().enumerate() {
                if j != 0 {
                    header.push(',');
                }
                header.push_str(&format!("{d}"));
            }
            header.push_str(&format!("],\"data_offsets\":[{begin},{end}]}}"));
        }
        header.push('}');
        let mut data = Vec::new();
        data.extend_from_slice(&trellis);
        data.extend_from_slice(&scales);
        data.extend_from_slice(&scales);
        data.extend_from_slice(&marker);
        data.extend_from_slice(&trellis);
        let dir = write_model("hand-built", &safetensors(&header, &data));

        let s = scan(&dir).expect("scan");
        assert_eq!(s.bad, 1);
        assert_eq!(s.summary.mul1, 1);
        assert_eq!(s.summary.suh_svh, 1);
        assert_eq!(s.summary.bits[4], 1); // a 32-word trellis is 4 halves
        let gi = s.find("a").expect("group a");
        let p = s.parts(gi).expect("parts");
        assert_eq!(p.trellis.dim(0) * 16, 128);
        assert!(!p.suh_packed);
        assert_eq!(numel(&p.svh), 128);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `exl3_load.zig:238  test "packed sign planes the scan admits
    /// load as the parts"`.
    #[test]
    fn packed_sign_planes_the_scan_admits_load_as_the_parts() {
        // one full group (trellis [8, 8, 32] i16, packed signs, the mul1 marker) and one without scales
        let trellis = [0u8; 4096];
        let scales = [0u8; 16];
        let marker = [0x2Du8, 0xD1, 0xDC, 0x83]; // 0x83DCD12D little-endian
        let entries = [
            (vec![8usize, 8, 32], 0usize, 4096usize, "I16"),
            (vec![8], 4096, 4112, "I16"),
            (vec![8], 4112, 4128, "I16"),
            (vec![1], 4128, 4132, "I32"),
            (vec![8, 8, 32], 4132, 4132 + 4096, "I16"),
        ];
        let names = ["a.trellis", "a.su", "a.sv", "a.mul1", "b.trellis"];
        let dts = ["I16", "I16", "I16", "I32", "I16"];
        let mut header = String::from("{");
        for (i, name) in names.iter().enumerate() {
            if i != 0 {
                header.push(',');
            }
            let (shape, begin, end, _) = &entries[i];
            header.push_str(&format!("\"{name}\":{{\"dtype\":\"{}\",\"shape\":[", dts[i]));
            for (j, d) in shape.iter().enumerate() {
                if j != 0 {
                    header.push(',');
                }
                header.push_str(&format!("{d}"));
            }
            header.push_str(&format!("],\"data_offsets\":[{begin},{end}]}}"));
        }
        header.push('}');
        let mut data = Vec::new();
        data.extend_from_slice(&trellis);
        data.extend_from_slice(&scales);
        data.extend_from_slice(&scales);
        data.extend_from_slice(&marker);
        data.extend_from_slice(&trellis);
        let dir = write_model("packed-signs", &safetensors(&header, &data));

        let s = scan(&dir).expect("scan");
        assert_eq!(s.bad, 1);
        assert_eq!(s.summary.mul1, 1);
        assert_eq!(s.summary.su_sv, 1);
        assert_eq!(s.summary.bits[4], 1); // a 32-word trellis is 4 halves
        let gi = s.find("a").expect("group a");
        let p = s.parts(gi).expect("parts");
        assert_eq!(p.trellis.dim(0) * 16, 128);
        assert!(p.suh_packed);
        assert_eq!(numel(&p.svh), 8);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `exl3_load.zig:297  test "a group holding both codebooks'
    /// markers is refused"`.
    #[test]
    fn a_group_holding_both_codebooks_markers_is_refused() {
        // an otherwise full group plus both markers: admit refuses before reading any tensor bytes
        let header = "{\"a.trellis\":{\"dtype\":\"I16\",\"shape\":[8,8,32],\"data_offsets\":[0,4096]},\"a.suh\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[4096,4352]},\"a.svh\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[4352,4608]},\"a.mcg\":{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[4608,4612]},\"a.mul1\":{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[4612,4616]}}";
        let dir = write_model("both-markers", &safetensors(header, &[0u8; 4616]));
        let s = scan(&dir).expect("scan");
        assert_eq!(s.groups.len(), 0);
        assert_eq!(s.bad, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `exl3_load.zig:324  test "a scan that fails an allocation frees
    /// every group prefix it held"`. The failing-allocator walk has no Rust
    /// counterpart (a failed allocation aborts, as in `exl3_prepare.rs`); the
    /// admission half still scans the two packed groups.
    #[test]
    fn a_scan_admits_both_packed_groups() {
        let header = "{\"a.trellis\":{\"dtype\":\"I16\",\"shape\":[8,8,32],\"data_offsets\":[0,4096]},\"a.su\":{\"dtype\":\"I16\",\"shape\":[8],\"data_offsets\":[4096,4112]},\"a.sv\":{\"dtype\":\"I16\",\"shape\":[8],\"data_offsets\":[4112,4128]},\"b.trellis\":{\"dtype\":\"I16\",\"shape\":[8,8,32],\"data_offsets\":[4128,8224]},\"b.su\":{\"dtype\":\"I16\",\"shape\":[8],\"data_offsets\":[8224,8240]},\"b.sv\":{\"dtype\":\"I16\",\"shape\":[8],\"data_offsets\":[8240,8256]}}";
        let dir = write_model("two-packed", &safetensors(header, &[0u8; 8256]));
        let admitted = scan(&dir).expect("scan");
        assert_eq!(admitted.groups.len(), 2);
        assert_eq!(admitted.bad, 0);
        assert!(admitted.find("a").is_some());
        assert!(admitted.find("b").is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    /// A trellis of no bytes, `[2^60 + 8, 0, 32]`, whose K (`16 x 2^60 + 128`)
    /// is 128 once it wraps; fp16 scales for that K.
    ///
    /// Upstream: `exl3_load.zig:348  fn scanWrapped`.
    fn scan_wrapped() {
        let header = "{\"x.trellis\":{\"dtype\":\"I16\",\"shape\":[1152921504606846984,0,32],\"data_offsets\":[0,0]},\"x.suh\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[0,256]},\"x.svh\":{\"dtype\":\"F16\",\"shape\":[0],\"data_offsets\":[256,256]}}";
        let dir = write_model("wrapped", &safetensors(header, &[0u8; 256]));
        let s = scan(&dir).expect("scan");
        assert_eq!(s.groups.len(), 0);
        assert_eq!(s.bad, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `exl3_load.zig:370  test "a trellis whose K wraps past 2^64 is
    /// refused, not admitted at the wrapped size"`. Upstream runs `scanWrapped`
    /// in a child isolate to catch a panic; the checked admission refuses the
    /// wrapped K directly, so it runs in-process.
    #[test]
    fn a_trellis_whose_k_wraps_past_2_64_is_refused_not_admitted_at_the_wrapped_size() {
        scan_wrapped();
    }

    /// Upstream: `exl3_load.zig:401  test "EXL3 kept ranges: gate and up stay
    /// whole, down keeps its block of tile rows, and each scale its half"`.
    #[test]
    fn kept_ranges_gate_and_up_stay_whole_down_keeps_its_block_and_each_scale_its_half() {
        let mut out: Vec<[u64; 2]> = Vec::new();
        let trellis = Entry {
            dtype: DType::I16,
            shape: vec![16, 16, 64],
            start: 0,
            end: 0,
        };
        // gate and up stay whole: their rank cut is 8 KiB of every 16 KiB row, which reads slower per byte than the row
        kept_ranges(
            64,
            128,
            "layers.3.mlp.experts.7.gate_proj.trellis",
            &trellis,
            4096,
            &mut out,
        )
        .unwrap();
        assert_eq!(out.len(), 0);
        // down: its tile rows 4 to 8 (shape [inter/16, dims/16, 16h]), one contiguous run
        out.clear();
        kept_ranges(
            64,
            128,
            "layers.3.mlp.experts.7.down_proj.trellis",
            &trellis,
            0,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, vec![[4 * 2048, 8 * 2048]]);
        // the scales: down's suh and gate's svh follow the cut; gate's suh, down's svh and every other name stay whole
        let f16_scale = Entry {
            dtype: DType::F16,
            shape: vec![256],
            start: 0,
            end: 0,
        };
        for name in [
            "layers.3.mlp.experts.7.down_proj.suh",
            "layers.3.mlp.experts.7.gate_proj.svh",
        ] {
            out.clear();
            kept_ranges(64, 128, name, &f16_scale, 100, &mut out).unwrap();
            assert_eq!(out, vec![[228, 356]]);
        }
        for name in [
            "layers.3.mlp.experts.7.gate_proj.suh",
            "layers.3.mlp.experts.7.down_proj.svh",
            "layers.3.mlp.experts.7.gate_proj.mcg",
            "layers.3.moe.shared.gu",
        ] {
            out.clear();
            kept_ranges(64, 128, name, &f16_scale, 100, &mut out).unwrap();
            assert_eq!(out.len(), 0);
        }
    }
}
