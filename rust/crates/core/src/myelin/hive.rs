//! Proof-Carrying Kernel Genome (PCKG v1) exporter for the Global Myelin Hive.
//!
//! Host subset of `zig/src/core/myelin/hive.zig` (285 lines): chip partition
//! key normalization, SHA-256 bundle digest, matmul/open genome signature and
//! id derivation, and receipt hash lookup. Runtime graph inspection, fusion
//! proof execution and full bundle JSON assembly driven by `rt.Myelin`
//! state/device handles stay runtime/device gaps.

use super::receipts::{self, Ledger};
use super::genome::{Phase, ShapeKey};

/// Normalizes a hardware chip name into a canonical Hive partition key (e.g.,
/// "apple-m5-max") (`hive.zig:97  pub fn normalizeChip`).
pub fn normalize_chip<'a>(buf: &'a mut [u8], raw: &str) -> &'a str {
    let bytes = raw.as_bytes();
    let mut len: usize = 0;
    let mut prev_dash = true;
    for &c in bytes {
        if len >= buf.len() {
            break;
        }
        if c.is_ascii_alphanumeric() {
            buf[len] = c.to_ascii_lowercase();
            len += 1;
            prev_dash = false;
        } else if !prev_dash {
            buf[len] = b'-';
            len += 1;
            prev_dash = true;
        }
    }
    while len > 0 && buf[len - 1] == b'-' {
        len -= 1;
    }
    if len > 0 {
        std::str::from_utf8(&buf[..len]).unwrap_or("unknown-chip")
    } else {
        "unknown-chip"
    }
}

fn hex(digest: &[u8; 32]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (i, &b) in digest.iter().enumerate() {
        out[2 * i] = HEX[(b >> 4) as usize];
        out[2 * i + 1] = HEX[(b & 15) as usize];
    }
    out
}

/// `hive.zig:256  pub fn computeBundleSha`.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream computeBundleSha")]
#[must_use]
pub fn compute_bundle_sha(
    chip_norm: &str,
    arch_s: &str,
    kind: &str,
    role: &str,
    dna: &str,
    code_sha: &[u8; 64],
    receipt_hash: &[u8; 64],
    gain_pct: f64,
    bit_exact: bool,
) -> [u8; 64] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"myelin.pckg.v1|");
    h.update(chip_norm.as_bytes());
    h.update(b"|");
    h.update(arch_s.as_bytes());
    h.update(b"|");
    h.update(kind.as_bytes());
    h.update(b"|");
    h.update(role.as_bytes());
    h.update(b"|");
    h.update(dna.as_bytes());
    h.update(b"|");
    h.update(code_sha);
    h.update(b"|");
    h.update(receipt_hash);
    let tail = format!("|{gain_pct:.2}|{bit_exact}");
    h.update(tail.as_bytes());
    let digest: [u8; 32] = h.finalize().into();
    hex(&digest)
}

/// `hive.zig:248  fn findReceiptHash`.
#[must_use]
pub fn find_receipt_hash(l: &Ledger, tx_id: u64) -> Option<[u8; 64]> {
    if tx_id == 0 {
        return None;
    }
    for rec in &l.items[..l.count.min(l.items.len())] {
        if rec.tx_id == tx_id {
            return Some(rec.hash);
        }
    }
    None
}

/// Phase tag used by matmul genome signatures (`@tagName`, `hive.zig:153`).
#[must_use]
pub fn phase_tag(phase: Phase) -> &'static str {
    match phase {
        Phase::Decode => "decode",
        Phase::Prefill => "prefill",
    }
}

/// Builds the matmul genome signature that is SHA-256 hashed into the genome
/// id (`hive.zig:153  const sig`).
#[allow(clippy::too_many_arguments, reason = "mirrors upstream signature fields")]
#[must_use]
pub fn matmul_signature(
    chip_norm: &str,
    arch_s: &str,
    role: &str,
    key: ShapeKey,
    effective_sk: u8,
    code_sha: &str,
) -> String {
    format!(
        "{chip_norm}|{arch_s}|matmul|{role}|{}|{}x{}|q{}g{}|sk{}|{code_sha}",
        phase_tag(key.phase),
        key.n,
        key.k,
        key.bits,
        key.group,
        effective_sk
    )
}

/// Builds the open-kernel genome signature used for open bundle ids
/// (`hive.zig:213  const sig`).
#[must_use]
pub fn open_signature(
    chip_norm: &str,
    arch_s: &str,
    role: &str,
    k: u32,
    n: u32,
    code_sha: &str,
) -> String {
    format!("{chip_norm}|{arch_s}|open|{role}|{k}x{n}|{code_sha}")
}

/// The 24-hex-character genome id prefix derived from a signature
/// (`hive.zig:157  const gid_full`).
#[must_use]
pub fn genome_id_from_signature(sig: &str) -> String {
    let full = receipts::sha256_hex(sig.as_bytes());
    String::from_utf8_lossy(&full[..24]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::myelin::receipts::{Action, EntryInput, TargetKind};

    /// Mirrors `hive.zig:279` test "normalizeChip produces canonical Myelin
    /// Hive partition keys".
    #[test]
    fn normalize_chip_produces_canonical_myelin_hive_partition_keys() {
        let mut buf = [0u8; 64];
        assert_eq!("apple-m5-max", normalize_chip(&mut buf, "Apple M5 Max"));
        assert_eq!("nvidia-rtx-5090", normalize_chip(&mut buf, "NVIDIA RTX 5090"));
    }

    /// Port-added: normalization edges, bundle digest vector, signatures/ids
    /// and receipt lookup.
    #[test]
    fn hive_bundle_sha_signatures_and_receipt_lookup() {
        let mut buf = [0u8; 64];
        assert_eq!("unknown-chip", normalize_chip(&mut buf, ""));
        assert_eq!("unknown-chip", normalize_chip(&mut buf, "---"));
        assert_eq!("a-b", normalize_chip(&mut buf, "  A__B--"));
        let mut small = [0u8; 4];
        assert_eq!("abcd", normalize_chip(&mut small, "abcd-efgh"));
        assert_eq!("abc", normalize_chip(&mut small, "abc-1"));

        let code = [b'a'; 64];
        let receipt = [b'b'; 64];
        let sha = compute_bundle_sha(
            "apple-m5-max",
            "llama",
            "matmul",
            "mlp_gate_up",
            "fused-dna",
            &code,
            &receipt,
            12.5,
            true,
        );
        assert_eq!(
            "7f81c06770bd39b343aa1498d4de15b110a9639358005265a4190718ac9378e6",
            String::from_utf8_lossy(&sha)
        );

        let key = ShapeKey {
            n: 5120,
            k: 5120,
            bits: 4,
            group: 64,
            sk: 4,
            phase: Phase::Decode,
            ..ShapeKey::default()
        };
        let sig = matmul_signature("apple-m5-max", "llama", "mlp_gate_up", key, 2, "deadbeef");
        assert_eq!(
            "apple-m5-max|llama|matmul|mlp_gate_up|decode|5120x5120|q4g64|sk2|deadbeef",
            sig
        );
        let id = genome_id_from_signature(&sig);
        assert_eq!(24, id.len());
        assert_eq!(id, receipts::sha256_hex(sig.as_bytes())[..24].iter().map(|b| *b as char).collect::<String>());
        let pref = ShapeKey {
            phase: Phase::Prefill,
            ..key
        };
        assert!(matmul_signature("c", "a", "r", pref, 1, "x").contains("|prefill|"));
        assert_eq!(
            "c|a|open|r|64x128|abc",
            open_signature("c", "a", "r", 64, 128, "abc")
        );

        let mut ledger = Ledger::default();
        assert_eq!(None, find_receipt_hash(&ledger, 1));
        let tx = ledger.append(EntryInput {
            action: Action::Install,
            target_kind: TargetKind::Matmul,
            target_id: 1,
            target_name: "mlp_gate_up",
            ..EntryInput::default()
        });
        assert_eq!(Some(ledger.head_hash), find_receipt_hash(&ledger, tx));
        assert_eq!(None, find_receipt_hash(&ledger, 0));
        assert_eq!(None, find_receipt_hash(&ledger, tx + 1));
    }
}
