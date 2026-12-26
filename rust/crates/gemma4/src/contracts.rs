//! Gemma 4's family contract: the registered lane variants and embeddings,
//! their layout roll call and the source adaptation hook.
//!
//! Port of the host content of `zig/src/families/gemma4/contracts.zig`
//! (72 lines). The kernel source text, Metal compilation and device roll call
//! stay device-bound gaps.

pub use crate::fused_lane;
use crate::config::{self, Geometry};
use serde_json::Value;

/// A registered fused variant (contracts.zig:6 `Variant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub name: &'static str,
    pub geo: Geometry,
    pub kind: u8,
    pub n: usize,
    pub k: usize,
    pub tap: bool,
    pub bits: u8,
    /// weights.Linear.q8_reg: the opt-in 8-bit reg lane, off in every
    /// registered entry.
    pub q8_reg: bool,
}

impl Variant {
    #[must_use]
    pub fn new(name: &'static str, geo: Geometry, kind: u8, n: usize, k: usize) -> Variant {
        Variant {
            name,
            geo,
            kind,
            n,
            k,
            tap: false,
            bits: 4,
            q8_reg: false,
        }
    }

    /// The variant's lane layout (contracts.zig:15 `layout`).
    #[must_use]
    pub fn layout(&self) -> fused_lane::Layout<'static> {
        let x = crate::weights::Linear {
            n: self.n,
            k: self.k,
            bits: self.bits,
            group: 64,
            q8_reg: self.q8_reg,
            ..crate::weights::Linear::default()
        };
        crate::weights::fused_layout(&self.geo, &x, self.kind)
    }

    /// The threadgroup memory the launch shape takes: the rounded dense
    /// variant's fixed 64 x 72 x 2, or the fused layout's bytes (plus two)
    /// rounded up to 256 (contracts.zig:18 `threadgroupBytes`).
    #[must_use]
    pub fn threadgroup_bytes(&self) -> usize {
        if self.kind == 0 {
            return 64 * 72 * 2;
        }
        (self.layout().threadgroup_bytes() + 2).div_ceil(256) * 256
    }
}

fn variants(geo: Geometry) -> [Variant; 6] {
    let sliding = geo.query_heads * config::SLIDING_DIM + 2 * geo.sliding_kv_heads * config::SLIDING_DIM;
    let global = geo.query_heads * config::GLOBAL_DIM + geo.global_kv_heads * config::GLOBAL_DIM;
    [
        Variant::new(
            "rounded dense",
            geo,
            0,
            geo.hidden,
            geo.hidden,
        ),
        Variant::new("fused1 sliding", geo, 1, sliding, geo.hidden),
        Variant::new("fused1 global", geo, 1, global, geo.hidden),
        Variant {
            tap: true,
            ..Variant::new("fused1 tap", geo, 1, sliding, geo.hidden)
        },
        Variant::new("fused2 geglu", geo, 2, 2 * geo.intermediate, geo.hidden),
        Variant::new("fused3 down", geo, 3, geo.hidden, geo.intermediate),
    ]
}

/// The twelve registered variants: six for each of the 31B and 12B
/// geometries (contracts.zig:35 `entries`).
#[must_use]
pub fn entries() -> Vec<Variant> {
    let mut out = variants(config::DENSE31B).to_vec();
    out.extend(variants(config::UNIFIED12B));
    out
}

/// Why the roll call refused (contracts.zig:37).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    IncompleteGemmaContract,
    UnknownGeometry,
    DuplicateGemmaContract,
    UnknownKind,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::IncompleteGemmaContract => "IncompleteGemmaContract",
            Error::UnknownGeometry => "UnknownGeometry",
            Error::DuplicateGemmaContract => "DuplicateGemmaContract",
            Error::UnknownKind => "UnknownKind",
        })
    }
}

impl std::error::Error for Error {}

/// Every geometry/kind pair present once, and every fused layout valid
/// (contracts.zig:36 `requireComplete`).
///
/// # Errors
/// The first missing, unknown or duplicate entry, or a fused layout refusal.
pub fn require_complete(list: &[Variant]) -> Result<(), Error> {
    if list.len() != 12 {
        return Err(Error::IncompleteGemmaContract);
    }
    let mut seen = [[false; 6]; 2];
    for v in list {
        let gi = if v.geo.hidden == config::DENSE31B.hidden {
            0
        } else if v.geo.hidden == config::UNIFIED12B.hidden {
            1
        } else {
            return Err(Error::UnknownGeometry);
        };
        let ki = if v.kind == 0 {
            0
        } else if v.kind == 1 {
            if v.tap {
                3
            } else if v.n
                == v.geo.query_heads * config::SLIDING_DIM
                    + 2 * v.geo.sliding_kv_heads * config::SLIDING_DIM
            {
                1
            } else {
                2
            }
        } else if v.kind == 2 {
            4
        } else if v.kind == 3 {
            5
        } else {
            return Err(Error::UnknownKind);
        };
        if seen[gi][ki] {
            return Err(Error::DuplicateGemmaContract);
        }
        seen[gi][ki] = true;
        if v.kind != 0 {
            v.layout()
                .validate()
                .map_err(|_| Error::IncompleteGemmaContract)?;
        }
    }
    if seen.iter().flatten().any(|&has| !has) {
        return Err(Error::IncompleteGemmaContract);
    }
    Ok(())
}

/// The variant list with names matching upstream's comptime names
/// (`"gemma4 31B rounded dense"`, ...).
#[must_use]
pub fn named_entries() -> Vec<Variant> {
    entries()
        .into_iter()
        .map(|v| Variant {
            name: Box::leak(
                format!("gemma4 {} {}", v.geo.name, v.name).into_boxed_str(),
            ),
            ..v
        })
        .collect()
}

/// The dense widths beyond the base twelve: each geometry at bits 2, 3, 5, 6
/// and 8 (contracts.zig:52 `denseWidths`).
#[must_use]
pub fn dense_widths() -> [Variant; 10] {
    let geos = [config::DENSE31B, config::UNIFIED12B];
    let bits = [2u8, 3, 5, 6, 8];
    let mut out = [Variant::new("", config::DENSE31B, 0, 0, 0); 10];
    let mut i = 0;
    for geo in geos {
        for b in bits {
            out[i] = Variant {
                bits: b,
                ..Variant::new("rounded dense", geo, 0, geo.hidden, geo.hidden)
            };
            i += 1;
        }
    }
    out
}

/// The source adapter hook (contracts.zig:49 `adapt`).
#[must_use]
pub fn adapt(source: &str, defines: &str) -> String {
    format!("{defines}{source}")
}

/// Why embedding parsing refused (port-added helper for the host table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedError {
    BadEmbeddings,
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadEmbeddings")
    }
}

impl std::error::Error for EmbedError {}

/// An embedding variant (contracts.zig:63 `Embed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Embed {
    pub geo: Geometry,
    pub bits: u8,
    pub assistant: bool,
}

impl Embed {
    #[must_use]
    pub fn name(&self) -> String {
        format!(
            "gemma4 {} {}embedding q{}",
            self.geo.name,
            if self.assistant { "assistant " } else { "" },
            self.bits
        )
    }

    #[must_use]
    pub fn symbol(&self) -> &'static str {
        if self.assistant {
            "gemma_assist_input"
        } else {
            "gemma_embed"
        }
    }
}

/// The 24 registered embeddings: two geometries x six widths x assistant
/// true/false (contracts.zig:75 `embeddings`).
#[must_use]
pub fn embed_entries() -> Vec<Embed> {
    let mut out = Vec::new();
    for geo in [config::DENSE31B, config::UNIFIED12B] {
        for bits in crate::widths::BIT_WIDTHS {
            for assistant in [false, true] {
                out.push(Embed {
                    geo,
                    bits,
                    assistant,
                });
            }
        }
    }
    out
}

/// Parses a widths width from the JSON form for host tests; kept internal so
/// the contract table's embed count stays checkable.
pub fn width_from_json(v: &Value) -> Result<crate::widths::Width, EmbedError> {
    let bits = v
        .get("bits")
        .and_then(Value::as_u64)
        .and_then(|b| u8::try_from(b).ok())
        .ok_or(EmbedError::BadEmbeddings)?;
    let group = v
        .get("group_size")
        .and_then(Value::as_u64)
        .and_then(|g| u16::try_from(g).ok())
        .ok_or(EmbedError::BadEmbeddings)?;
    Ok(crate::widths::Width { bits, group })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the registered variants and embeddings are complete, the
    /// roll call accepts them and refuses incomplete or duplicate lists, and
    /// the fused layouts validate.
    #[test]
    fn port_added_the_contract_tables_are_complete_and_the_roll_call_refuses_bad_lists() {
        let list = named_entries();
        assert_eq!(list.len(), 12);
        require_complete(&list).unwrap();
        assert!(list[0].name.starts_with("gemma4 31B rounded dense"));
        assert_eq!(list[0].threadgroup_bytes(), 64 * 72 * 2);
        assert_eq!(list[6].geo, config::UNIFIED12B);
        assert_eq!(
            require_complete(&list[..11]),
            Err(Error::IncompleteGemmaContract)
        );
        let mut dup = list.clone();
        dup[1] = dup[0];
        assert_eq!(require_complete(&dup), Err(Error::DuplicateGemmaContract));
        let mut dup = list.clone();
        dup[11] = dup[0];
        assert_eq!(require_complete(&dup), Err(Error::DuplicateGemmaContract));
        let mut unknown = list.clone();
        unknown[0].geo.hidden = 1;
        assert_eq!(require_complete(&unknown), Err(Error::UnknownGeometry));
        let extra = dense_widths();
        assert_eq!(extra.len(), 10);
        assert_eq!(extra[0].bits, 2);
        assert_eq!(extra[4].bits, 8);
        assert_eq!(extra[5].geo, config::UNIFIED12B);
        let embeds = embed_entries();
        assert_eq!(embeds.len(), 24);
        assert_eq!(embeds[0].symbol(), "gemma_embed");
        assert_eq!(embeds[1].symbol(), "gemma_assist_input");
        assert!(embeds[0].name().contains("embedding q2"));
        assert_eq!(
            width_from_json(&serde_json::json!({"bits": 4, "group_size": 64})).unwrap(),
            crate::widths::FAST
        );
        assert_eq!(
            width_from_json(&serde_json::json!({"bits": "x"})),
            Err(EmbedError::BadEmbeddings)
        );
        let _ = adapt("src", "#define X 1\n");
        
    }
}
