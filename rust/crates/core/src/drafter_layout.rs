//! A drafter release's tensors: the names and shapes its config.json implies,
//! and a release folder read whole.
//!
//! Port of `zig/src/core/drafter_layout.zig` (148 lines).
//!
//! Adaptations from upstream:
//! - The allocator is gone: `Want.name` is an owned `String` built per shape,
//!   and `Names::of` returns an owned `String`.
//! - `Release::open` takes a `&Path` instead of an `Io.Dir`; reads are bounded
//!   and use `std::fs`/`Read`, with no mapping or unsafe. The header parser is
//!   `tensorfold_safetensors::parse_header`, whose rank ceiling and refusal
//!   names match upstream's `safetensors.zig`.
//! - The file-open/read failures are carried by [`release::Error::Io`] beside
//!   the format's refusal names.

use crate::drafter_release::{self as release, Config, Error, Why};
use std::io::Read;
use std::path::Path;
use tensorfold_safetensors::{Header, parse_header};

/// Upstream: `drafter_layout.zig:10  pub const max_rank = 2`.
pub const MAX_RANK: usize = 2;

/// One tensor the release must hold, with its shape (rows, columns as a linear
/// layer's weight stores them) (`drafter_layout.zig:13  Want`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Want {
    pub name: String,
    pub rank: u8,
    pub shape: [usize; MAX_RANK],
}

/// Every tensor `c` implies, in a fixed order
/// (`drafter_layout.zig:16  expected`).
pub fn expected(c: &Config) -> Vec<Want> {
    let mut out: Vec<Want> = Vec::new();
    let s = &c.drafter;
    let t = &c.target;
    let d: usize = s.hidden as usize;
    let att: usize = s.heads as usize * s.head_dim as usize;
    let v: usize = c.draft_vocab.size as usize;
    // the whole embedding: context rows read any token
    out.push(two("target.embed", t.vocab as usize, t.hidden as usize));
    if !t.tied {
        // row r: the target head's row for draft_vocab[r]
        out.push(two("target.head", v, t.hidden as usize));
    }
    if t.head_bias {
        out.push(one("target.head_bias", v));
    }
    // the taps, concatenated
    out.push(two("fuse.weight", d, c.taps.ids.len() * t.hidden as usize));
    // cat(embed(token after the row), fused row)
    out.push(two("fc.weight", d, t.hidden as usize + d));
    let block = c.architecture == release::Architecture::BlockDrafter;
    // eagle3: a row's keys come from its own q/k/v, no mask row
    if block {
        // block rows 1.. start from it
        out.push(one("mask", d));
    }
    let projections: &[&str] = if block {
        &["q", "k", "v", "ck", "cv"]
    } else {
        &["q", "k", "v"]
    };
    let norms: &[&str] = if block {
        &["n1", "n2", "nc"]
    } else {
        &["n1", "n2"]
    };
    for i in 0..s.layers as usize {
        for p in projections {
            out.push(two(&layer(i, p, "weight"), att, d));
        }
        out.push(two(&layer(i, "o", "weight"), d, att));
        out.push(two(&layer(i, "gate", "weight"), s.ffn as usize, d));
        out.push(two(&layer(i, "up", "weight"), s.ffn as usize, d));
        out.push(two(&layer(i, "down", "weight"), d, s.ffn as usize));
        for n in norms {
            out.push(one(&layer(i, n, "w"), d));
        }
    }
    out.push(one("out_norm.w", d));
    if s.pred_rank > 0 {
        out.push(two("pred_h.weight", s.pred_rank as usize, d));
        out.push(two(
            "pred_e.weight",
            s.pred_rank as usize,
            t.hidden as usize,
        ));
        out.push(two("pred_out.weight", d, s.pred_rank as usize));
    }
    if s.spine_rank > 0 {
        for i in 0..s.layers.saturating_sub(1) as usize {
            out.push(one(&format!("spine_n.{i}.w"), d));
            out.push(two(
                &format!("spine_a.{i}.weight"),
                s.spine_rank as usize,
                d,
            ));
            out.push(two(
                &format!("spine_u.{i}.weight"),
                d,
                s.spine_rank as usize,
            ));
        }
    }
    out
}

/// How a file names the format's tensors: the format's own names, or a layout
/// published before it (`drafter_layout.zig:59  Names`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Names {
    /// prefix of layer i's tensors ("blocks" in an eagle3 release published
    /// before v1)
    pub layers: &'static str,
    /// the target's embed and head come from the loaded target, not from the
    /// file
    pub own_target: bool,
    /// tensors the file may hold that no drafter reads (named, never guessed)
    pub unused: &'static [&'static str],
}

impl Default for Names {
    fn default() -> Names {
        Names {
            layers: "layers",
            own_target: false,
            unused: &[],
        }
    }
}

impl Names {
    /// The file's name for the format's `name` (`drafter_layout.zig:66  of`).
    pub fn of(&self, name: &str) -> String {
        if !name.starts_with("layers.") || self.layers == "layers" {
            return name.to_owned();
        }
        format!("{}{}", self.layers, &name["layers".len()..])
    }
}

/// The weights' header holds exactly the tensors `c` implies, each float
/// (bf16, f16 or f32) at its shape (`drafter_layout.zig:73  checkWeights`).
pub fn check_weights(c: &Config, header: &Header, why: &mut Why) -> Result<(), Error> {
    check_weights_named(c, header, Names::default(), why)
}

/// `check_weights` under `names`: the target's tensors left out when it
/// supplies them, `unused` ones admitted by name
/// (`drafter_layout.zig:78  checkWeightsNamed`).
pub fn check_weights_named(
    c: &Config,
    header: &Header,
    names: Names,
    why: &mut Why,
) -> Result<(), Error> {
    let mut held: std::collections::HashSet<String> = std::collections::HashSet::new();
    for w in expected(c) {
        if names.own_target && w.name.starts_with("target.") {
            continue;
        }
        let name = names.of(&w.name);
        held.insert(name.clone());
        let Some(e) = header.get(&name) else {
            return refuse(why, format!("{} has no {name}", c.weights));
        };
        if e.dtype != tensorfold_safetensors::DType::BF16
            && e.dtype != tensorfold_safetensors::DType::F16
            && e.dtype != tensorfold_safetensors::DType::F32
        {
            return refuse(
                why,
                format!(
                    "{name} is {}; the format stores bf16, f16 or f32",
                    dtype_tag(e.dtype)
                ),
            );
        }
        let rank = w.rank as usize;
        if e.shape.len() != rank || e.shape[..] != w.shape[..rank] {
            return refuse(
                why,
                format!(
                    "{name} is {}; config.json implies {}",
                    fmt_usize_slice(&e.shape),
                    fmt_usize_slice(&w.shape[..rank])
                ),
            );
        }
    }
    for name in header.keys() {
        if held.contains(name) {
            continue;
        }
        if names.unused.iter().any(|u| *u == name) {
            continue;
        }
        return refuse(
            why,
            format!("{} holds {name}, which the format does not name", c.weights),
        );
    }
    Ok(())
}

/// A release folder read and checked whole: config.json, the draft vocabulary
/// and the weights' header (`drafter_layout.zig:102  Release`).
#[derive(Clone, Debug, PartialEq)]
pub struct Release {
    pub manifest: release::Manifest,
    pub vocab: Vec<u32>,
}

impl Release {
    /// `drafter_layout.zig:106  open` with owned paths and bounded safe reads.
    pub fn open(dir: &Path, why: &mut Why) -> Result<Release, Error> {
        let text = release::read_limited(dir, "config.json", 1 << 20)?;
        let text = String::from_utf8(text).map_err(|_| {
            why.set("config.json does not parse as a drafter release (SyntaxError)");
            Error::BadDrafterRelease
        })?;
        let m = release::Manifest::parse(&text, why)?;
        let c = &m.config;
        let vt = release::read_limited(dir, &c.draft_vocab.file, 64 << 20)?;
        let vt = String::from_utf8(vt).map_err(|_| {
            why.set(format!(
                "{} is not a JSON array of token ids (SyntaxError)",
                c.draft_vocab.file
            ));
            Error::BadDrafterRelease
        })?;
        let vocab = release::parse_vocab(c, &vt, why)?;
        let header = read_header(dir, &c.weights, why)?;
        check_weights(c, &header, why)?;
        Ok(Release { manifest: m, vocab })
    }
}

/// A safetensors file's header, read without mapping its data
/// (`drafter_layout.zig:129  readHeader`).
pub fn read_header(dir: &Path, name: &str, why: &mut Why) -> Result<Header, Error> {
    let mut f = std::fs::File::open(dir.join(name))?;
    let len = f.metadata()?.len();
    let mut head = [0u8; 8];
    if len < 8 || !read_exact_or_refuse(&mut f, &mut head, why, name)? {
        return refuse(why, format!("{name} is too short for safetensors"));
    }
    let n = u64::from_le_bytes(head);
    if n > len - 8 || n > 64 << 20 {
        return refuse(why, format!("{name} has a header of {n} bytes in {len}"));
    }
    let n_usize = n as usize;
    let mut json = vec![0u8; n_usize];
    if !read_exact_or_refuse(&mut f, &mut json, why, name)? {
        return refuse(why, format!("{name} ended inside its header"));
    }
    let header_text = match std::str::from_utf8(&json) {
        Ok(text) => text,
        Err(_) => {
            return refuse(why, format!("{name}'s header is refused (BadSafetensors)"));
        }
    };
    let data_len = usize::try_from(len - 8 - n).map_err(|_| {
        why.set(format!("{name} has a header of {n} bytes in {len}"));
        Error::BadDrafterRelease
    })?;
    parse_header(header_text, data_len).map_err(|e| {
        why.set(format!("{name}'s header is refused ({e:?})"));
        Error::BadDrafterRelease
    })
}

/// Read exactly `buf.len()` bytes; EOF returns `Ok(false)` (a refusal the
/// caller words), other I/O errors propagate.
fn read_exact_or_refuse(
    file: &mut std::fs::File,
    buf: &mut [u8],
    why: &mut Why,
    name: &str,
) -> Result<bool, Error> {
    match file.read_exact(buf) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            why.set(format!("{name} ended inside its header"));
            Ok(false)
        }
        Err(e) => Err(Error::Io(e)),
    }
}

fn layer(i: usize, part: &str, kind: &str) -> String {
    format!("layers.{i}.{part}.{kind}")
}

fn one(name: &str, n: usize) -> Want {
    Want {
        name: name.to_owned(),
        rank: 1,
        shape: [n, 0],
    }
}

fn two(name: &str, rows: usize, cols: usize) -> Want {
    Want {
        name: name.to_owned(),
        rank: 2,
        shape: [rows, cols],
    }
}

fn refuse<T>(why: &mut Why, text: String) -> Result<T, Error> {
    why.set(text);
    Err(Error::BadDrafterRelease)
}

/// Upstream `safetensors.DType` `@tagName`.
fn dtype_tag(d: tensorfold_safetensors::DType) -> &'static str {
    use tensorfold_safetensors::DType::*;
    match d {
        Bool => "bool",
        U8 => "u8",
        I8 => "i8",
        U16 => "u16",
        I16 => "i16",
        F16 => "f16",
        BF16 => "bf16",
        U32 => "u32",
        I32 => "i32",
        F32 => "f32",
        U64 => "u64",
        I64 => "i64",
        F64 => "f64",
        F8E4M3 => "f8_e4m3",
        F8E5M2 => "f8_e5m2",
        F8E8M0 => "f8_e8m0",
    }
}

/// Upstream `{any}` formatting of a shape slice: `{ 8, 16 }`.
fn fmt_usize_slice(shape: &[usize]) -> String {
    let mut out = String::from("{ ");
    for (i, dim) in shape.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&dim.to_string());
    }
    out.push_str(" }");
    out
}
