//! The opt-in execution witness (--execution-witness): one coherent snapshot of what serves, or why it is unknown.
//!
//! Port of `zig/src/server/witness.zig`'s snapshot and composed state
//! (lines 1-100 and render). The CLI/State hashing thread, HTTP route and
//! witness_parts stamping are reported gaps; the composed digest encoding
//! matches upstream field for field.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tensorfold_core::engine_witness::{Known, Reason};

/// The read route; with the flag off it answers 404, as any unknown path does.
///
/// Upstream: `path` (witness.zig:16).
pub const PATH: &str = "/v1/execution/witness";

/// The component digests a known snapshot names, in the order `content` hashes them.
///
/// Upstream: `components` (witness.zig:19).
pub const COMPONENTS: [&str; 5] = ["engine", "binary", "text", "preparation", "environment"];

/// A length-prefixed field, so no two field lists hash alike.
///
/// Upstream: `parts.field` (witness_parts.zig:178).
pub fn field(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// The tag name of a witness reason, as Zig's `@tagName` prints it.
///
/// Upstream: `@tagName` over `engine_witness.Reason` (witness.zig:162).
pub fn reason_name(reason: Reason) -> &'static str {
    match reason {
        Reason::Pending => "pending",
        Reason::UnsupportedPath => "unsupported_path",
        Reason::FeatureExcluded => "feature_excluded",
        Reason::Parked => "parked",
        Reason::Reloading => "reloading",
        Reason::FilesChanged => "files_changed",
        Reason::HashFailed => "hash_failed",
    }
}

/// A known snapshot: `content` over the engine's path and the components, `witness` over content, instance and epoch.
///
/// Upstream: `Composed` (witness.zig:56).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Composed {
    pub path: &'static str,
    pub content: [u8; 32],
    pub witness: [u8; 32],
    pub parts: [[u8; 32]; 5],
}

/// The witness now: its instance, epoch, confidentiality and result.
///
/// Upstream: `Snapshot` (witness.zig:58).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub instance: [u8; 16],
    pub epoch: u64,
    /// --confidential, which `preparation` also binds
    pub confidential: bool,
    pub result: Result,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum Result {
    Unknown {
        reason: Reason,
        feature: Option<&'static str>,
    },
    Known(Composed),
}

impl Snapshot {
    pub fn unknown(mut self, reason: Reason, feature: Option<&'static str>) -> Snapshot {
        self.result = Result::Unknown { reason, feature };
        self
    }
}

/// Content is restart-stable; the witness also binds this process's instance and the engine's epoch.
///
/// Upstream: `compose` (witness.zig:72).
pub fn compose(
    instance: [u8; 16],
    epoch: u64,
    engine: Known,
    server: [[u8; 32]; 4],
) -> Composed {
    let mut parts = [[0u8; 32]; 5];
    parts[0] = engine.digest;
    parts[1..].copy_from_slice(&server);
    let mut h = Sha256::new();
    field(&mut h, b"tensorfold execution content v1");
    field(&mut h, engine.path.as_bytes());
    for (name, digest) in COMPONENTS.iter().zip(parts.iter()) {
        field(&mut h, name.as_bytes());
        field(&mut h, digest);
    }
    let content: [u8; 32] = h.finalize().into();
    let mut w = Sha256::new();
    field(&mut w, b"tensorfold execution witness v1");
    field(&mut w, &content);
    field(&mut w, &instance);
    field(&mut w, &epoch.to_le_bytes());
    let witness: [u8; 32] = w.finalize().into();
    Composed {
        path: engine.path,
        content,
        witness,
        parts,
    }
}

/// Lowercase hex of 32 bytes.
pub fn hex32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

pub fn hex16(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// The snapshot's JSON: known with its digests or unknown with its reason, and `confidential` when that flag is on.
///
/// Upstream: `render` (witness.zig:254).
pub fn render(snap: &Snapshot) -> Value {
    let instance = hex16(&snap.instance);
    let mut o = Map::new();
    o.insert("schema".into(), json!(1));
    match &snap.result {
        Result::Unknown { reason, feature } => {
            o.insert("state".into(), json!("unknown"));
            o.insert("reason".into(), json!(reason_name(*reason)));
            if let Some(f) = feature {
                o.insert("feature".into(), json!(f));
            }
            if snap.confidential {
                o.insert("confidential".into(), json!(true));
            }
            o.insert("instance".into(), json!(instance));
            o.insert("epoch".into(), json!(snap.epoch));
        }
        Result::Known(k) => {
            o.insert("state".into(), json!("known"));
            if snap.confidential {
                o.insert("confidential".into(), json!(true));
            }
            o.insert("witness".into(), json!(hex32(&k.witness)));
            o.insert("content".into(), json!(hex32(&k.content)));
            o.insert("instance".into(), json!(instance));
            o.insert("epoch".into(), json!(snap.epoch));
            o.insert("path".into(), json!(k.path));
            let mut named = Map::new();
            for (name, digest) in COMPONENTS.iter().zip(k.parts.iter()) {
                named.insert((*name).into(), json!(hex32(digest)));
            }
            o.insert("components".into(), Value::Object(named));
        }
    }
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: compose is deterministic and binds the engine path,
    /// component digests, instance and epoch; render carries the exact fields.
    #[test]
    fn compose_binds_every_component_and_render_emits_known_or_unknown() {
        let engine = Known {
            path: "qwen3_5-27b/metal/tp1/mlx-q4g64/text+dflash2",
            digest: [5u8; 32],
        };
        let server = [[1u8; 32], [2u8; 32], [3u8; 32], [4u8; 32]];
        let c = compose([9u8; 16], 1, engine, server);
        assert_eq!(c.parts[0], [5u8; 32]);
        assert_eq!(c.parts[4], [4u8; 32]);
        assert_eq!(c, compose([9u8; 16], 1, engine, server));
        assert_ne!(c.witness, compose([9u8; 16], 2, engine, server).witness);
        assert_ne!(c.witness, compose([8u8; 16], 1, engine, server).witness);
        let snap = Snapshot {
            instance: [9u8; 16],
            epoch: 1,
            confidential: false,
            result: Result::Known(c.clone()),
        };
        let v = render(&snap);
        assert_eq!(v["schema"], 1);
        assert_eq!(v["state"], "known");
        assert_eq!(v["path"], engine.path);
        assert_eq!(v["witness"], hex32(&c.witness));
        assert_eq!(v["content"], hex32(&c.content));
        assert_eq!(v["components"]["engine"], hex32(&[5u8; 32]));
        assert!(v.get("confidential").is_none());

        let unknown = Snapshot {
            instance: [9u8; 16],
            epoch: 2,
            confidential: true,
            result: Result::Unknown {
                reason: Reason::FeatureExcluded,
                feature: Some("--slide"),
            },
        }
        .unknown(Reason::UnsupportedPath, None);
        let v = render(&unknown);
        assert_eq!(v["state"], "unknown");
        assert_eq!(v["reason"], "unsupported_path");
        assert!(v.get("feature").is_none());
        assert_eq!(v["confidential"], true);
        assert_eq!(v["epoch"], 2);
    }
}
