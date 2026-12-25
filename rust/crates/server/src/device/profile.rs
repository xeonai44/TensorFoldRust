//! ~/.tensorfold/device.json: the last scan, versioned, read back until the
//! hardware or this binary changes.
//!
//! Port of `zig/src/server/device/profile.zig` (145 lines). The profile's
//! JSON keeps upstream's exact-integer reading (numbers and strings, including
//! integral decimal/exponent spellings) and ignores unknown fields.

use super::machine::{Gpu, Machine, Os, Source, Vendor};
use super::support::{Support, Unavailable};
use std::collections::BTreeMap;
use std::path::Path;

pub const SCHEMA: u32 = 1;
pub const LIMIT: usize = 1 << 20;

/// quick: the OS's own listing, a card's compute capability from its name;
/// full: the GPU's driver was asked too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scan {
    #[default]
    Quick,
    Full,
}

impl Scan {
    pub fn tag(self) -> &'static str {
        match self {
            Scan::Quick => "quick",
            Scan::Full => "full",
        }
    }
}

/// Upstream: `profile.zig:15  pub const Doc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Doc {
    pub schema: u32,
    pub scanned_at: String,
    pub binary_version: String,
    /// machine::fingerprint of the quick listing, which both scans make.
    pub fingerprint: String,
    pub scan: Scan,
    pub machine: Machine,
    /// What the binary that scanned derived, kept as a record; readers
    /// derive their own.
    pub support: Support,
}

/// ~/.tensorfold/device.json (HOME, or USERPROFILE on Windows); None when
/// neither is set.
pub fn path_with(lookup: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    let home = lookup("HOME").or_else(|| lookup("USERPROFILE"))?;
    if home.is_empty() {
        return None;
    }
    let joined = Path::new(&home).join(".tensorfold").join("device.json");
    Some(joined.to_string_lossy().into_owned())
}

/// ~/.tensorfold/device.json from this process's environment.
pub fn path() -> Option<String> {
    path_with(&|name| std::env::var(name).ok())
}

/// The profile at `file`; None when it is missing, unreadable, malformed or
/// of another schema.
pub fn load(file: &Path) -> Option<Doc> {
    let meta = std::fs::metadata(file).ok()?;
    if meta.len() > LIMIT as u64 {
        return None;
    }
    let bytes = std::fs::read(file).ok()?;
    parse(&bytes)
}

/// Upstream: `profile.zig:38  pub fn parse`.
pub fn parse(bytes: &[u8]) -> Option<Doc> {
    let root = Parser::new(bytes).parse_value().ok()?;
    let doc = decode_doc(&root).ok()?;
    if doc.schema == SCHEMA { Some(doc) } else { None }
}

/// Upstream: `profile.zig:113  pub fn write`.
pub fn write(doc: &Doc) -> String {
    let value = doc_value(doc);
    let mut out = serde_json::to_string_pretty(&value).expect("profile JSON");
    out.push('\n');
    out
}

fn doc_value(doc: &Doc) -> serde_json::Value {
    use serde_json::{json, Map, Value};
    let mut m = Map::new();
    m.insert("schema".into(), json!(doc.schema));
    m.insert("scanned_at".into(), json!(doc.scanned_at));
    m.insert("binary_version".into(), json!(doc.binary_version));
    m.insert("fingerprint".into(), json!(doc.fingerprint));
    m.insert("scan".into(), json!(doc.scan.tag()));
    m.insert("machine".into(), machine_value(&doc.machine));
    m.insert("support".into(), support_value(&doc.support));
    Value::Object(m)
}

/// A machine record as the profile and `tensorfold device --json` write it.
pub(crate) fn machine_value(machine: &Machine) -> serde_json::Value {
    use serde_json::{json, Map, Value};
    let mut machine_map = Map::new();
    machine_map.insert("os".into(), json!(machine.os.tag()));
    machine_map.insert("os_version".into(), json!(machine.os_version));
    machine_map.insert("arch".into(), json!(machine.arch));
    machine_map.insert("cpu".into(), json!(machine.cpu));
    machine_map.insert("cores".into(), json!(machine.cores));
    machine_map.insert("performance_cores".into(), json!(machine.performance_cores));
    machine_map.insert("efficiency_cores".into(), json!(machine.efficiency_cores));
    machine_map.insert("ram".into(), json!(machine.ram));
    machine_map.insert("gpu_wired_limit".into(), json!(machine.gpu_wired_limit));
    machine_map.insert("wsl".into(), json!(machine.wsl));
    machine_map.insert(
        "gpus".into(),
        Value::Array(
            machine
                .gpus
                .iter()
                .map(|g| {
                    let mut gm = Map::new();
                    gm.insert("vendor".into(), json!(g.vendor.tag()));
                    gm.insert("name".into(), json!(g.name));
                    gm.insert("memory".into(), json!(g.memory));
                    gm.insert("unified".into(), json!(g.unified));
                    gm.insert("sm".into(), json!(g.sm));
                    gm.insert("gfx".into(), json!(g.gfx));
                    gm.insert("pci".into(), json!(g.pci));
                    gm.insert("source".into(), json!(source_tag(g.source)));
                    Value::Object(gm)
                })
                .collect(),
        ),
    );
    Value::Object(machine_map)
}

/// A support record as the profile and `tensorfold device --json` write it.
pub(crate) fn support_value(s: &Support) -> serde_json::Value {
    use serde_json::{json, Map, Value};
    let mut support = Map::new();
    support.insert("backend".into(), s.backend.map_or(Value::Null, |b| json!(b)));
    support.insert("gpu".into(), s.gpu.map_or(Value::Null, |g| json!(g)));
    support.insert("reason".into(), json!(s.reason));
    support.insert("certain".into(), json!(s.certain));
    support.insert(
        "formats".into(),
        Value::Array(s.formats.iter().map(|f| json!(f)).collect()),
    );
    support.insert(
        "unavailable".into(),
        Value::Array(
            s.unavailable
                .iter()
                .map(|u| json!({"family": u.family, "reason": u.reason}))
                .collect(),
        ),
    );
    support.insert(
        "notes".into(),
        Value::Array(s.notes.iter().map(|n| json!(n)).collect()),
    );
    support.insert("budget".into(), json!(s.budget));
    support.insert("budget_known".into(), json!(s.budget_known));
    support.insert("budget_rule".into(), json!(s.budget_rule));
    Value::Object(support)
}

fn source_tag(source: Source) -> &'static str {
    match source {
        Source::Os => "os",
        Source::Table => "table",
        Source::Driver => "driver",
    }
}

/// Writes `doc` to `file` through a unique temporary file renamed into place,
/// its folder made first.
pub fn save(file: &Path, doc: &Doc) -> std::io::Result<()> {
    if let Some(dir) = file.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let text = write(doc);
    tensorfold_core::atomic_file::replace(file, &[text.as_bytes()])
        .map_err(|e| std::io::Error::other(e.to_string()))
}

/// Why a scan is due, or None when the saved profile still describes this
/// machine and binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Due {
    Missing,
    Asked,
    Binary,
    Hardware,
    Quick,
}

/// `want_full`: the caller can ask the driver (`tensorfold device`) and a
/// quick profile is not enough for it.
pub fn due(
    old: Option<&Doc>,
    fingerprint: &str,
    version: &str,
    asked: bool,
    want_full: bool,
) -> Option<Due> {
    let Some(d) = old else {
        return Some(Due::Missing);
    };
    if asked {
        return Some(Due::Asked);
    }
    if d.binary_version != version {
        return Some(Due::Binary);
    }
    if d.fingerprint != fingerprint {
        return Some(Due::Hardware);
    }
    if want_full && d.scan == Scan::Quick {
        return Some(Due::Quick);
    }
    None
}

/// UTC time as ISO 8601 to the second ("2026-11-13T01:22:01Z").
pub fn stamp(seconds: i64) -> String {
    let secs = seconds.max(0);
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Howard Hinnant's civil_from_days (days since 1970-01-01).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0,399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0,365]
    let mp = (5 * doy + 2) / 153; // [0,11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1,31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1,12]
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

// ---------- exact JSON reading (upstream parse_numbers=false) ----------

#[derive(Clone, Debug)]
enum J {
    Null,
    Bool(bool),
    Str(String),
    Num(String),
    Arr(Vec<J>),
    Obj(BTreeMap<String, J>),
}

impl J {
    fn obj(&self) -> Result<&BTreeMap<String, J>, ()> {
        if let J::Obj(o) = self { Ok(o) } else { Err(()) }
    }
    fn arr(&self) -> Result<&[J], ()> {
        if let J::Arr(a) = self { Ok(a) } else { Err(()) }
    }
    fn str(&self) -> Result<&str, ()> {
        if let J::Str(s) = self { Ok(s) } else { Err(()) }
    }
    fn boolean(&self) -> Result<bool, ()> {
        if let J::Bool(b) = self { Ok(*b) } else { Err(()) }
    }
    fn raw(&self) -> Result<&str, ()> {
        match self {
            J::Num(n) | J::Str(n) => Ok(n),
            _ => Err(()),
        }
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a [u8]) -> Parser<'a> {
        Parser { s, i: 0 }
    }
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn parse_value(&mut self) -> Result<J, ()> {
        self.ws();
        let c = *self.s.get(self.i).ok_or(())?;
        match c {
            b'{' => {
                self.i += 1;
                let mut map = BTreeMap::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(J::Obj(map));
                }
                loop {
                    self.ws();
                    let key = self.parse_string()?;
                    self.ws();
                    if self.s.get(self.i) != Some(&b':') {
                        return Err(());
                    }
                    self.i += 1;
                    let value = self.parse_value()?;
                    map.insert(key, value);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(J::Obj(map));
                        }
                        _ => return Err(()),
                    }
                }
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(J::Arr(items));
                }
                loop {
                    items.push(self.parse_value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(J::Arr(items));
                        }
                        _ => return Err(()),
                    }
                }
            }
            b'"' => Ok(J::Str(self.parse_string()?)),
            b't' => {
                self.literal(b"true")?;
                Ok(J::Bool(true))
            }
            b'f' => {
                self.literal(b"false")?;
                Ok(J::Bool(false))
            }
            b'n' => {
                self.literal(b"null")?;
                Ok(J::Null)
            }
            b'-' | b'0'..=b'9' => {
                let start = self.i;
                if self.s[self.i] == b'-' {
                    self.i += 1;
                }
                while self.i < self.s.len()
                    && matches!(self.s[self.i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                {
                    self.i += 1;
                }
                let raw = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| ())?;
                Ok(J::Num(raw.to_string()))
            }
            _ => Err(()),
        }
    }
    fn literal(&mut self, lit: &[u8]) -> Result<(), ()> {
        if self.s.get(self.i..self.i + lit.len()) == Some(lit) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(())
        }
    }
    fn parse_string(&mut self) -> Result<String, ()> {
        if self.s.get(self.i) != Some(&b'"') {
            return Err(());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let b = self.s[self.i];
            self.i += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or(())?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&u) {
                                if self.s.get(self.i) != Some(&b'\\')
                                    || self.s.get(self.i + 1) != Some(&b'u')
                                {
                                    return Err(());
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(());
                                }
                                let cp = 0x10000
                                    + ((u - 0xD800) << 10)
                                    + (lo - 0xDC00);
                                out.push(char::from_u32(cp).ok_or(())?);
                            } else {
                                out.push(char::from_u32(u).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                }
                _ => {
                    let start = self.i - 1;
                    let len = utf8_len(b);
                    if len == 0 || start + len > self.s.len() {
                        return Err(());
                    }
                    let piece = std::str::from_utf8(&self.s[start..start + len]).map_err(|_| ())?;
                    out.push_str(piece);
                    self.i = start + len;
                }
            }
        }
        Err(())
    }
    fn hex4(&mut self) -> Result<u32, ()> {
        let raw = self.s.get(self.i..self.i + 4).ok_or(())?;
        let text = std::str::from_utf8(raw).map_err(|_| ())?;
        let value = u32::from_str_radix(text, 16).map_err(|_| ())?;
        self.i += 4;
        Ok(value)
    }
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if (0xC2..=0xDF).contains(&b) {
        2
    } else if (0xE0..=0xEF).contains(&b) {
        3
    } else if (0xF0..=0xF4).contains(&b) {
        4
    } else {
        0
    }
}

/// Upstream: `profile.zig:55  fn decimalInteger`.
fn decimal_integer(raw: &str) -> Result<u64, ()> {
    if !raw.contains(['.', 'e', 'E']) {
        return raw.parse::<u64>().map_err(|_| ());
    }
    let negative = raw.starts_with('-');
    let unsigned = if negative || raw.starts_with('+') {
        raw.get(1..).ok_or(())?
    } else {
        raw
    };
    let split = unsigned.find(['e', 'E']).unwrap_or(unsigned.len());
    let mantissa = &unsigned[..split];
    let exponent: i64 = if split == unsigned.len() {
        0
    } else {
        unsigned[split + 1..].parse::<i64>().map_err(|_| ())?
    };
    let point = mantissa.find('.').unwrap_or(mantissa.len());
    let decimal_places = (mantissa.len() as i64 - point as i64 - 1).max(0);
    let significant = mantissa.trim_end_matches('0');
    let zeros = (mantissa.len() - significant.len()) as i64;
    let mut seen_digit = zeros != 0;
    let mut value: u64 = 0;
    for (index, ch) in significant.bytes().enumerate() {
        if index == point {
            continue;
        }
        if !ch.is_ascii_digit() {
            return Err(());
        }
        seen_digit = true;
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(u64::from(ch - b'0')))
            .ok_or(())?;
    }
    if !seen_digit {
        return Err(());
    }
    if value == 0 {
        return Ok(0);
    }
    if negative {
        return Err(());
    }
    let places = exponent
        .checked_add(zeros - decimal_places)
        .ok_or(())?;
    if places < 0 {
        return Err(());
    }
    if places > 19 {
        return Err(());
    }
    let mut scale: u64 = 1;
    for _ in 0..places {
        scale = scale.checked_mul(10).ok_or(())?;
    }
    value.checked_mul(scale).ok_or(())
}

fn int<T: TryFrom<u64>>(j: &J) -> Result<T, ()> {
    let value = decimal_integer(j.raw()?)?;
    T::try_from(value).map_err(|_| ())
}

fn string(j: &J) -> Result<String, ()> {
    Ok(j.str()?.to_string())
}

fn optional_string(obj: &BTreeMap<String, J>, key: &str) -> Result<String, ()> {
    match obj.get(key) {
        None => Ok(String::new()),
        Some(J::Null) => Ok(String::new()),
        Some(v) => string(v),
    }
}

fn required<'a>(obj: &'a BTreeMap<String, J>, key: &str) -> Result<&'a J, ()> {
    obj.get(key).ok_or(())
}

fn optional<T: TryFrom<u64>>(obj: &BTreeMap<String, J>, key: &str, default: T) -> Result<T, ()> {
    match obj.get(key) {
        None | Some(J::Null) => Ok(default),
        Some(v) => int(v),
    }
}

fn decode_doc(root: &J) -> Result<Doc, ()> {
    let o = root.obj()?;
    let schema = int::<u32>(required(o, "schema")?)?;
    let scanned_at = string(required(o, "scanned_at")?)?;
    let binary_version = string(required(o, "binary_version")?)?;
    let fingerprint = string(required(o, "fingerprint")?)?;
    let scan = match required(o, "scan")?.str()? {
        "quick" => Scan::Quick,
        "full" => Scan::Full,
        _ => return Err(()),
    };
    let machine = decode_machine(required(o, "machine")?)?;
    let support = decode_support(required(o, "support")?)?;
    Ok(Doc {
        schema,
        scanned_at,
        binary_version,
        fingerprint,
        scan,
        machine,
        support,
    })
}

fn decode_machine(v: &J) -> Result<Machine, ()> {
    let o = v.obj()?;
    let os = match required(o, "os")?.str()? {
        "macos" => Os::Macos,
        "linux" => Os::Linux,
        "windows" => Os::Windows,
        "other" => Os::Other,
        _ => return Err(()),
    };
    let arch = string(required(o, "arch")?)?;
    let gpus = match o.get("gpus") {
        None | Some(J::Null) => Vec::new(),
        Some(v) => v
            .arr()?
            .iter()
            .map(decode_gpu)
            .collect::<Result<Vec<_>, ()>>()?,
    };
    Ok(Machine {
        os,
        os_version: optional_string(o, "os_version")?,
        arch,
        cpu: optional_string(o, "cpu")?,
        cores: optional(o, "cores", 0)?,
        performance_cores: optional(o, "performance_cores", 0)?,
        efficiency_cores: optional(o, "efficiency_cores", 0)?,
        ram: optional(o, "ram", 0)?,
        gpu_wired_limit: optional(o, "gpu_wired_limit", 0)?,
        wsl: match o.get("wsl") {
            None | Some(J::Null) => false,
            Some(v) => v.boolean()?,
        },
        gpus,
    })
}

fn decode_gpu(v: &J) -> Result<Gpu, ()> {
    let o = v.obj()?;
    let vendor = match required(o, "vendor")?.str()? {
        "nvidia" => Vendor::Nvidia,
        "amd" => Vendor::Amd,
        "intel" => Vendor::Intel,
        "apple" => Vendor::Apple,
        "other" => Vendor::Other,
        _ => return Err(()),
    };
    let name = string(required(o, "name")?)?;
    let source = match o.get("source") {
        None | Some(J::Null) => Source::Os,
        Some(v) => match v.str()? {
            "os" => Source::Os,
            "table" => Source::Table,
            "driver" => Source::Driver,
            _ => return Err(()),
        },
    };
    Ok(Gpu {
        vendor,
        name,
        memory: optional(o, "memory", 0)?,
        unified: match o.get("unified") {
            None | Some(J::Null) => false,
            Some(v) => v.boolean()?,
        },
        sm: optional(o, "sm", 0)?,
        gfx: optional_string(o, "gfx")?,
        pci: optional_string(o, "pci")?,
        source,
    })
}

fn static_string(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn decode_support(v: &J) -> Result<Support, ()> {
    let o = v.obj()?;
    let backend = match o.get("backend") {
        None | Some(J::Null) => None,
        Some(v) => Some(match v.str()? {
            "metal" => "metal",
            "cuda" => "cuda",
            "hip" => "hip",
            "xpu" => "xpu",
            "vulkan" => "vulkan",
            other => static_string(other),
        }),
    };
    let gpu = match o.get("gpu") {
        None | Some(J::Null) => None,
        Some(v) => Some(int::<usize>(v)?),
    };
    let certain = match o.get("certain") {
        None | Some(J::Null) => true,
        Some(v) => v.boolean()?,
    };
    let formats = match o.get("formats") {
        None | Some(J::Null) => Vec::new(),
        Some(v) => v
            .arr()?
            .iter()
            .map(|f| Ok(static_string(f.str()?)))
            .collect::<Result<Vec<_>, ()>>()?,
    };
    let unavailable = match o.get("unavailable") {
        None | Some(J::Null) => Vec::new(),
        Some(v) => v
            .arr()?
            .iter()
            .map(|u| {
                let uo = u.obj()?;
                Ok(Unavailable {
                    family: static_string(required(uo, "family")?.str()?),
                    reason: string(required(uo, "reason")?)?,
                })
            })
            .collect::<Result<Vec<_>, ()>>()?,
    };
    let notes = match o.get("notes") {
        None | Some(J::Null) => Vec::new(),
        Some(v) => v
            .arr()?
            .iter()
            .map(string)
            .collect::<Result<Vec<_>, ()>>()?,
    };
    Ok(Support {
        backend,
        gpu,
        reason: optional_string(o, "reason")?,
        certain,
        formats,
        unavailable,
        notes,
        budget: optional(o, "budget", 0)?,
        budget_known: match o.get("budget_known") {
            None | Some(J::Null) => false,
            Some(v) => v.boolean()?,
        },
        budget_rule: optional_string(o, "budget_rule")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUDA_FAMILIES: [super::super::support::Family; 1] =
        [super::super::support::Family { model_type: "nemotron_h", formats: &["mlx-q4g64"] }];

    /// Mirrors `device/profile_test.zig:113` (exact integer values and nested
    /// defaults survive decoding).
    #[test]
    fn device_profile_exact_integer_values_and_nested_defaults_survive_decoding() {
        let text = r#"{"schema":1,"scanned_at":"2026-11-13T01:00:00Z","binary_version":"1.2.9",
 "fingerprint":"fixture","scan":"full",
 "machine":{"os":"linux","arch":"x86_64","ram":18446744073709551615,
            "gpus":[{"vendor":"nvidia","name":"Fixture GPU","sm":"12e1"}]},
 "support":{"budget":18446744073709551615.0,"backend":"cuda","gpu":0,"new_field":[1,2]}}"#;
        let doc = parse(text.as_bytes()).expect("profile");
        assert_eq!(doc.machine.ram, u64::MAX);
        assert_eq!(doc.support.budget, u64::MAX);
        assert_eq!(doc.support.gpu, Some(0));
        assert_eq!(doc.machine.gpus[0].sm, 120);
        assert_eq!(doc.machine.gpus[0].memory, 0);
        assert_eq!(doc.machine.gpus[0].source, Source::Os);
        assert_eq!(doc.machine.gpus[0].name, "Fixture GPU");
        assert!(doc.support.certain);
        for invalid in ["-1", "1.5", "18446744073709551616", "1e20"] {
            let bad = text.replace("18446744073709551615.0", invalid);
            assert!(parse(bad.as_bytes()).is_none(), "{invalid}");
        }
    }

    /// Mirrors `device/profile_test.zig:142`'s path and stamp half, plus the
    /// file holds no forbidden host/user/path text and refuses another schema.
    #[test]
    fn device_profile_paths_and_stamp_follow_the_environment_and_refuse_other_schemas() {
        let env = std::cell::RefCell::new(std::collections::HashMap::<String, String>::new());
        let lookup = |name: &str| env.borrow().get(name).cloned();
        assert!(path_with(&lookup).is_none());
        env.borrow_mut().insert("USERPROFILE".into(), "D:\\tf".into());
        assert!(path_with(&lookup).unwrap().starts_with("D:\\tf"));
        env.borrow_mut().insert("HOME".into(), "/srv/tf".into());
        let home = path_with(&lookup).unwrap();
        assert!(home.starts_with("/srv/tf") && home.ends_with("device.json"));
        assert!(home.contains(".tensorfold"));
        assert_eq!(stamp(1_794_532_921), "2026-11-13T01:22:01Z");

        // a fresh doc from a fixture machine carries no private text and
        // round-trips through write/parse
        let mac = crate::device::parse::macos("aarch64", "machdep.cpu.brand_string: Apple M3 Ultra\nkern.osproductversion: 27.2.1\nhw.memsize: 274877906944\nhw.ncpu: 32\nhw.perflevel0.logicalcpu: 24\nhw.perflevel1.logicalcpu: 8\niogpu.wired_limit_mb: 0\n");
        let offer = super::super::support::Offer {
            version: "1.2.8",
            backends: &["metal"],
            families: &CUDA_FAMILIES,
            kernel_sms: None,
            cuda_reserve: None,
            metal_share: 70,
            margin: 2 << 30,
        };
        let support = super::super::support::derive(&mac, &offer);
        let doc = Doc {
            schema: SCHEMA,
            scanned_at: "2026-11-13T01:00:00Z".into(),
            binary_version: "1.2.8".into(),
            fingerprint: String::from_utf8(super::super::machine::fingerprint(&mac).to_vec()).unwrap(),
            scan: Scan::Full,
            machine: mac,
            support,
        };
        let text = write(&doc);
        for bad in ["/proc", "/sys", "/Users", "/home", "GPU-", "UUID", "000f:01:00.0"] {
            assert!(!text.contains(bad), "{bad} in profile");
        }
        assert!(text.contains("\"schema\": 1"));
        assert!(parse(text.as_bytes()).is_some());
        assert!(parse(text.replace("\"schema\": 1", "\"schema\": 2").as_bytes()).is_none());
        assert!(parse(b"{not json").is_none());
    }

    /// Port-added: the due rules distinguish missing, asked, binary, hardware
    /// and quick; the timestamp is valid for epoch and leap-day inputs.
    #[test]
    fn device_profile_due_rules_and_stamp_edges() {
        let doc = Doc {
            schema: SCHEMA,
            scanned_at: "x".into(),
            binary_version: "1.2.8".into(),
            fingerprint: "fp".into(),
            scan: Scan::Quick,
            machine: Machine::default(),
            support: Support::default(),
        };
        assert_eq!(due(None, "fp", "1.2.8", false, false), Some(Due::Missing));
        assert_eq!(due(Some(&doc), "fp", "1.2.8", true, false), Some(Due::Asked));
        assert_eq!(due(Some(&doc), "fp", "1.2.9", false, false), Some(Due::Binary));
        assert_eq!(due(Some(&doc), "fp2", "1.2.8", false, false), Some(Due::Hardware));
        assert_eq!(due(Some(&doc), "fp", "1.2.8", false, true), Some(Due::Quick));
        assert_eq!(due(Some(&doc), "fp", "1.2.8", false, false), None);
        let mut full = doc.clone();
        full.scan = Scan::Full;
        assert_eq!(due(Some(&full), "fp", "1.2.8", false, true), None);
        assert_eq!(stamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(stamp(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(stamp(-5), "1970-01-01T00:00:00Z");
    }
}
