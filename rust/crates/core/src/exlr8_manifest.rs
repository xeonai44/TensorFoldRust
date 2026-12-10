//! An EXLR8 manifest: the width each routed expert-half (gate/up per 128
//! channels, down per expert) loads at.
//!
//! Port of `zig/src/core/exlr8_manifest.zig` (132 lines).

use serde_json::Value;

pub use crate::exlr8_profile_file::File;
pub use crate::exlr8_profiles::Document;
pub use crate::exlr8_qheal::Overlay;

pub const EXPERTS: usize = 256;
pub const HALVES: usize = 16;
pub const LAYERS: usize = 79;

/// The projection a width is asked for (upstream's anonymous enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthProj {
    Gate,
    Up,
    Down,
}

/// One MoE layer's widths, as the manifest's `layers[L]` gives them
/// (exlr8_manifest.zig:14).
#[derive(Clone)]
pub struct LayerWidths {
    pub gate: [[u8; HALVES]; EXPERTS],
    pub up: [[u8; HALVES]; EXPERTS],
    pub down: [u8; EXPERTS],
    pub shared_gate: [u8; HALVES],
    pub shared_up: [u8; HALVES],
    pub shared_down: u8,
}

/// Why a manifest is refused (its own set over the read's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExlr8Manifest,
    Json,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExlr8Manifest => "BadExlr8Manifest",
            Error::Json => "Json",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

/// The parsed manifest (exlr8_manifest.zig:23 Manifest; the arena is Rust's
/// own).
pub struct Manifest {
    pub name: String,
    pub version: String,
    pub set_id: String,
    pub layers: [Option<Box<LayerWidths>>; LAYERS],
}

impl Manifest {
    /// The manifest file read and parsed (exlr8_manifest.zig:30 load).
    ///
    /// # Errors
    /// The read's or the manifest's refusal.
    pub fn load(path: &std::path::Path) -> Result<Manifest, Error> {
        let text = std::fs::read_to_string(path).map_err(|_| Error::Io)?;
        Manifest::parse(&text)
    }

    /// The manifest text parsed (exlr8_manifest.zig:36 parse).
    ///
    /// # Errors
    /// A malformed document, a repeated or out-of-range layer, or a width the
    /// format cannot store.
    pub fn parse(text: &str) -> Result<Manifest, Error> {
        let root: Value = serde_json::from_str(text).map_err(|_| Error::Json)?;
        let o = root.as_object().ok_or(Error::BadExlr8Manifest)?;
        if str_of(o.get("format")).unwrap_or("") != "exlr8-v2-manifest" {
            return Err(Error::BadExlr8Manifest);
        }
        let name = str_of(o.get("name")).ok_or(Error::BadExlr8Manifest)?;
        let version = str_of(o.get("version")).unwrap_or("");
        let set_id = str_of(o.get("set_id")).unwrap_or("");
        let ls = o.get("layers").ok_or(Error::BadExlr8Manifest)?;
        let ls = ls.as_object().ok_or(Error::BadExlr8Manifest)?;
        let mut m = Manifest {
            name: name.to_owned(),
            version: version.to_owned(),
            set_id: set_id.to_owned(),
            layers: std::array::from_fn(|_| None),
        };
        for (key, value) in ls {
            let n: usize = key.parse().map_err(|_| Error::BadExlr8Manifest)?;
            if n >= LAYERS || m.layers[n].is_some() {
                return Err(Error::BadExlr8Manifest);
            }
            let l = value.as_object().ok_or(Error::BadExlr8Manifest)?;
            let mut w = Box::new(LayerWidths {
                gate: [[0; HALVES]; EXPERTS],
                up: [[0; HALVES]; EXPERTS],
                down: [0; EXPERTS],
                shared_gate: [0; HALVES],
                shared_up: [0; HALVES],
                shared_down: 0,
            });
            grid(l.get("gate"), &mut w.gate)?;
            grid(l.get("up"), &mut w.up)?;
            row(l.get("down"), &mut w.down)?;
            let s = l.get("shared").ok_or(Error::BadExlr8Manifest)?;
            let s = s.as_object().ok_or(Error::BadExlr8Manifest)?;
            row(s.get("gate"), &mut w.shared_gate)?;
            row(s.get("up"), &mut w.shared_up)?;
            w.shared_down = width_of(s.get("down").ok_or(Error::BadExlr8Manifest)?)?;
            m.layers[n] = Some(w);
        }
        Ok(m)
    }

    /// The expert-half's width (expert 256 is the shared expert; a down width
    /// ignores `h`), or none for a layer without experts
    /// (exlr8_manifest.zig:73).
    pub fn width(&self, layer: usize, expert: usize, proj: WidthProj, h: usize) -> Option<u8> {
        let w = self.layers.get(layer)?.as_ref()?;
        if expert == EXPERTS {
            return Some(match proj {
                WidthProj::Gate => w.shared_gate[h],
                WidthProj::Up => w.shared_up[h],
                WidthProj::Down => w.shared_down,
            });
        }
        Some(match proj {
            WidthProj::Gate => w.gate[expert][h],
            WidthProj::Up => w.up[expert][h],
            WidthProj::Down => w.down[expert],
        })
    }
}

fn str_of(v: Option<&Value>) -> Option<&str> {
    v?.as_str()
}

fn width_of(v: &Value) -> Result<u8, Error> {
    let k = v.as_i64().ok_or(Error::BadExlr8Manifest)?;
    if !(2..=4).contains(&k) {
        return Err(Error::BadExlr8Manifest);
    }
    Ok(k as u8)
}

fn row(v: Option<&Value>, out: &mut [u8]) -> Result<(), Error> {
    let x = v.ok_or(Error::BadExlr8Manifest)?;
    let items = x.as_array().ok_or(Error::BadExlr8Manifest)?;
    if items.len() != out.len() {
        return Err(Error::BadExlr8Manifest);
    }
    for (item, o) in items.iter().zip(out.iter_mut()) {
        *o = width_of(item)?;
    }
    Ok(())
}

fn grid(v: Option<&Value>, out: &mut [[u8; HALVES]; EXPERTS]) -> Result<(), Error> {
    let x = v.ok_or(Error::BadExlr8Manifest)?;
    let items = x.as_array().ok_or(Error::BadExlr8Manifest)?;
    if items.len() != EXPERTS {
        return Err(Error::BadExlr8Manifest);
    }
    for (item, o) in items.iter().zip(out.iter_mut()) {
        row(Some(item), o)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: a manifest's widths read back per expert-half, and a
    /// width the format cannot store is refused
    /// (exlr8_manifest.zig:111).
    #[test]
    fn the_widths_read_per_expert_half() {
        let mut text = String::from(
            "{\"format\":\"exlr8-v2-manifest\",\"name\":\"t\",\"set_id\":\"x\",\"layers\":{\"40\":{\"gate\":[",
        );
        for e in 0..EXPERTS {
            text.push_str(&format!(
                "{}[{},3,3,3,3,3,3,3,3,3,3,3,3,3,3,4]",
                if e == 0 { "" } else { "," },
                2 + e % 3
            ));
        }
        text.push_str("],\"up\":[");
        for e in 0..EXPERTS {
            text.push_str(if e == 0 {
                "[3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]"
            } else {
                ",[3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]"
            });
        }
        text.push_str("],\"down\":[");
        for e in 0..EXPERTS {
            text.push_str(&format!("{}{}", if e == 0 { "" } else { "," }, 4 - e % 3));
        }
        text.push_str("],\"shared\":{\"gate\":[4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4],\"up\":[4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4],\"down\":3}}}}");
        let m = Manifest::parse(&text).unwrap();
        assert_eq!(m.width(40, 1, WidthProj::Gate, 0), Some(3));
        assert_eq!(m.width(40, 1, WidthProj::Gate, 15), Some(4));
        assert_eq!(m.width(40, 1, WidthProj::Down, 0), Some(3));
        assert_eq!(m.width(40, EXPERTS, WidthProj::Down, 0), Some(3));
        // a layer without experts is none
        assert_eq!(m.width(3, 0, WidthProj::Gate, 0), None);
        // a width past the format refuses
        let bad = text.replace("\"down\":3}", "\"down\":5}");
        assert_eq!(Manifest::parse(&bad).err(), Some(Error::BadExlr8Manifest));
    }
}
