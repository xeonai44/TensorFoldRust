//! Proof-Carrying Kernel Genome (PCKG v1) exporter for the Global Myelin Hive.
//!
//! Host subset of `zig/src/core/myelin/hive.zig` (285 lines): chip partition
//! key normalization, SHA-256 bundle digest, matmul/open genome signature and
//! id derivation, and receipt hash lookup. Runtime graph inspection, fusion
//! proof execution and full bundle JSON assembly driven by `rt.Myelin`
//! state/device handles stay runtime/device gaps.

use super::bench;
use super::block_graph::{build_from_checkpoint, render_graph_json, GraphError};
use super::codegen;
use super::genome::{Phase, ShapeKey};
use super::policy::write_json_string;
use super::open_kernels::ModelProfile;
use super::receipts::{self, Ledger};
use super::state::{now_ms, State};
use super::tx::TxBridge;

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

fn graph_error_name(e: &GraphError) -> &'static str {
    match e {
        GraphError::EmptyModelDir => "EmptyModelDir",
        GraphError::InvalidConfig => "InvalidConfig",
        GraphError::Io(io) => match io.kind() {
            std::io::ErrorKind::NotFound => "FileNotFound",
            std::io::ErrorKind::PermissionDenied => "AccessDenied",
            _ => "FileReadFailed",
        },
        GraphError::Json(_) => "SyntaxError",
    }
}

/// Renders the auto-constructed Day-0 Declarative Block Graph + live GPU
/// profile + fusion plans (`hive.zig:14  pub fn graphJson` over the host State).
#[must_use]
pub fn graph_json(state: &State) -> String {
    render_graph_json(&state.block_graph, &state.model_profile)
}

/// Auto-constructs a Day-0 Declarative Block Graph for a local Hugging Face
/// checkpoint directory on disk (`hive.zig:21  pub fn inspectGraphDirJson`;
/// non-empty `dir` outputs upstream's fixed refusal, empty `dir` rebuilds from
/// the served block graph's source directory; Json parse failures report
/// `SyntaxError` in place of upstream's granular std.json error names).
#[must_use]
pub fn inspect_graph_dir_json(state: &State, dir: &str) -> String {
    if !dir.is_empty() {
        return "{\"valid\":false,\"error\":\"graph/inspect reads the served model only\"}".to_owned();
    }
    let source_dir = String::from_utf8_lossy(state.block_graph.source_dir()).into_owned();
    match build_from_checkpoint(&source_dir) {
        Ok(graph) => {
            let empty_prof = ModelProfile::default();
            render_graph_json(&graph, &empty_prof)
        }
        Err(err) => format!(
            "{{\"valid\":false,\"error\":\"{}\"}}",
            graph_error_name(&err)
        ),
    }
}

/// Exports a locally proven evolved matmul or open kernel as a
/// cryptographically bound PCKG v1 JSON bundle
/// (`hive.zig:105  pub fn exportPckgJson`; host State/TxBridge views stand in
/// for `rt.Myelin`).
#[must_use]
pub fn export_pckg_json(
    state: &State,
    tx: &TxBridge,
    shape_id: u32,
    open_id: u32,
) -> Option<String> {
    let mut chip_norm_buf = [0u8; 64];
    let chip = state.policy.chip().to_vec();
    let chip_gbs = state.policy.chip_gbs;
    let chip_tflops = state.policy.chip_tflops;
    let arch_str: Vec<u8> = if state.block_graph.valid {
        state.block_graph.model_type().to_vec()
    } else {
        b"unknown".to_vec()
    };
    let head_hash = state.ledger.head_hash;
    let mut chip_copy = [0u8; 64];
    let mut chip_len = 0u8;
    let chip_raw = String::from_utf8_lossy(&chip);
    super::policy::copy_trunc(&mut chip_copy, &mut chip_len, chip_raw.as_bytes());
    let mut arch_copy = [0u8; 64];
    let mut arch_len = 0u8;
    super::policy::copy_trunc(&mut arch_copy, &mut arch_len, &arch_str);
    let chip_s = String::from_utf8_lossy(&chip_copy[..usize::from(chip_len)]).into_owned();
    let arch_s = String::from_utf8_lossy(&arch_copy[..usize::from(arch_len)]).into_owned();
    let chip_norm = normalize_chip(&mut chip_norm_buf, &chip_s).to_owned();
    if open_id > 0 {
        return export_open_pckg(
            tx,
            open_id,
            &chip_s,
            &chip_norm,
            chip_gbs,
            chip_tflops,
            &arch_s,
            &head_hash,
        );
    }
    export_matmul_pckg(
        state,
        shape_id,
        &chip_s,
        &chip_norm,
        chip_gbs,
        chip_tflops,
        &arch_s,
        &head_hash,
    )
}

/// `hive.zig:125  fn exportMatmulPckg`.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream exportMatmulPckg")]
#[must_use]
pub fn export_matmul_pckg(
    state: &State,
    shape_id: u32,
    chip_s: &str,
    chip_norm: &str,
    chip_gbs: f64,
    chip_tflops: f64,
    arch_s: &str,
    head_hash: &[u8; 64],
) -> Option<String> {
    let s = state.shapes[..state.shape_count]
        .iter()
        .find(|s| s.id == shape_id)?;
    let src = match s.active_source.as_deref() {
        Some(src) => src.to_owned(),
        None => {
            let mut ranges = [(0usize, 0usize); 2];
            let layout = bench::layout_for(s.key, s.active_genome, &mut ranges);
            codegen::emit_reg_kernel(&layout, s.active_genome).ok()?
        }
    };
    let code_sha_bytes = receipts::sha256_hex(src.as_bytes());
    let code_sha = String::from_utf8_lossy(&code_sha_bytes).into_owned();
    let dna: Vec<u8> = if s.custom && s.custom_label_len > 0 {
        s.custom_label().to_vec()
    } else {
        s.active_genome.format_dna().into_bytes()
    };
    let role = String::from_utf8_lossy(s.role()).into_owned();
    let sig = matmul_signature(chip_norm, arch_s, &role, s.key, s.key.sk, &code_sha);
    let gid_full = receipts::sha256_hex(sig.as_bytes());
    let gid = String::from_utf8_lossy(&gid_full[..24]).into_owned();
    let receipt_hash = find_receipt_hash(&state.ledger, s.tx_id).unwrap_or(*head_hash);
    let bundle_sha = compute_bundle_sha(
        chip_norm,
        arch_s,
        "matmul",
        &role,
        &String::from_utf8_lossy(&dna),
        &code_sha_bytes,
        &receipt_hash,
        s.gain_pct,
        s.bit_exact,
    );
    let mut o = format!(
        "{{\"schema\":\"myelin.pckg.v1\",\"genome_id\":\"{}\",\"published_at\":{},\"hardware\":{{\"chip\":",
        gid,
        now_ms()
    );
    write_json_string(&mut o, chip_s.as_bytes());
    o.push_str(&format!(
        ",\"chip_norm\":\"{}\",\"backend\":\"metal4\",\"bandwidth_gbs\":{:.1},\"tflops\":{:.1}}},\"target\":{{\"kind\":\"matmul\",\"shape_id\":{},\"arch\":",
        chip_norm, chip_gbs, chip_tflops, s.id
    ));
    write_json_string(&mut o, arch_s.as_bytes());
    o.push_str(",\"role\":");
    write_json_string(&mut o, s.role());
    o.push_str(&format!(
        ",\"phase\":\"{}\",\"n\":{},\"k\":{},\"bits\":{},\"group\":{},\"sk\":{},\"external_sums\":{},\"entry\":\"tf_lane_reg\"}},\"payload\":{{\"dna\":",
        phase_tag(s.key.phase),
        s.key.n,
        s.key.k,
        s.key.bits,
        s.key.group,
        s.active_genome.effective_sk(&s.key),
        s.key.external_sums
    ));
    write_json_string(&mut o, &dna);
    o.push_str(&format!(
        ",\"row_mult\":{},\"tile_mult\":{},\"sg_m\":{},\"compact_m1\":{},\"inline_sums\":{},\"code_sha256\":\"{}\",\"source\":",
        s.active_genome.row_blocks(),
        s.active_genome.tn,
        s.active_genome.sg_m,
        s.active_genome.compact_m1,
        s.active_genome.inline_sums,
        code_sha
    ));
    write_json_string(&mut o, src.as_bytes());
    o.push_str(&format!(
        "}},\"proof\":{{\"bit_exact\":{},\"baseline_us\":{:.2},\"active_us\":{:.2},\"gain_pct\":{:.2},\"base_tgem\":{},\"active_tgem\":{},\"base_occ\":{},\"active_occ\":{},\"witness_calls\":{},\"receipt_tx_id\":{},\"receipt_hash\":\"{}\",\"bundle_sha256\":\"{}\"}}}}",
        s.bit_exact,
        s.baseline_us,
        s.active_us,
        s.gain_pct,
        s.base_tgem_bytes,
        s.active_tgem_bytes,
        s.base_max_threads,
        s.active_max_threads,
        s.witness_calls,
        s.tx_id,
        String::from_utf8_lossy(&receipt_hash),
        String::from_utf8_lossy(&bundle_sha)
    ));
    Some(o)
}

/// `hive.zig:188  fn exportOpenPckg`.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream exportOpenPckg")]
#[must_use]
pub fn export_open_pckg(
    tx: &TxBridge,
    open_id: u32,
    chip_s: &str,
    chip_norm: &str,
    chip_gbs: f64,
    chip_tflops: f64,
    arch_s: &str,
    head_hash: &[u8; 64],
) -> Option<String> {
    if open_id == 0 || open_id as usize > tx.open_count || open_id as usize > tx.open_targets.len() {
        return None;
    }
    let ot = &tx.open_targets[(open_id - 1) as usize];
    let src = ot
        .active_source
        .as_deref()
        .or(ot.baseline_source.as_deref())?;
    let code_sha_bytes = receipts::sha256_hex(src.as_bytes());
    let code_sha = String::from_utf8_lossy(&code_sha_bytes).into_owned();
    let sig = open_signature(
        chip_norm,
        arch_s,
        ot.key.kind.name(),
        ot.key.k,
        ot.key.n,
        &code_sha,
    );
    let gid_full = receipts::sha256_hex(sig.as_bytes());
    let gid = String::from_utf8_lossy(&gid_full[..24]).into_owned();
    let label = String::from_utf8_lossy(ot.label()).into_owned();
    let bundle_sha = compute_bundle_sha(
        chip_norm,
        arch_s,
        "open",
        ot.key.kind.name(),
        &label,
        &code_sha_bytes,
        head_hash,
        ot.gain_pct,
        ot.bit_exact,
    );
    let mut o = format!(
        "{{\"schema\":\"myelin.pckg.v1\",\"genome_id\":\"{}\",\"published_at\":{},\"hardware\":{{\"chip\":",
        gid,
        now_ms()
    );
    write_json_string(&mut o, chip_s.as_bytes());
    o.push_str(&format!(
        ",\"chip_norm\":\"{}\",\"backend\":\"metal4\",\"bandwidth_gbs\":{:.1},\"tflops\":{:.1}}},\"target\":{{\"kind\":\"open\",\"open_id\":{},\"arch\":",
        chip_norm, chip_gbs, chip_tflops, ot.id
    ));
    write_json_string(&mut o, arch_s.as_bytes());
    o.push_str(&format!(
        ",\"role\":\"{}\",\"k\":{},\"n\":{},\"xs\":{},\"entry\":\"{}\"}},\"payload\":{{\"dna\":",
        ot.key.kind.name(),
        ot.key.k,
        ot.key.n,
        ot.key.xs,
        ot.key.kind.entry_name()
    ));
    write_json_string(&mut o, ot.label());
    o.push_str(&format!(
        ",\"code_sha256\":\"{}\",\"source\":",
        code_sha
    ));
    write_json_string(&mut o, src.as_bytes());
    o.push_str(&format!(
        "}},\"proof\":{{\"bit_exact\":{},\"baseline_us\":{:.2},\"active_us\":{:.2},\"gain_pct\":{:.2},\"base_tgem\":{},\"active_tgem\":{},\"base_occ\":{},\"active_occ\":{},\"witness_calls\":{},\"receipt_tx_id\":{},\"receipt_hash\":\"{}\",\"bundle_sha256\":\"{}\"}}}}",
        ot.bit_exact,
        ot.baseline_us,
        ot.active_us,
        ot.gain_pct,
        ot.base_tgem,
        ot.active_tgem,
        ot.base_occ,
        ot.active_occ,
        ot.witness_calls.load(std::sync::atomic::Ordering::Relaxed),
        ot.tx_id,
        String::from_utf8_lossy(head_hash),
        String::from_utf8_lossy(&bundle_sha)
    ));
    Some(o)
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

    /// Port-added: host PCKG bundle export for matmul and open kernels
    /// (recomputed genome id, receipt hash, bundle digest and full JSON fields).
    #[test]
    fn hive_pckg_export_matmul_and_open_bundles() {
        use crate::myelin::genome::Phase;
        use crate::myelin::open_kernels::OpenKind;
        use crate::myelin::receipts::{Action, EntryInput, TargetKind};
        use crate::myelin::state::{Mode, State};
        use crate::myelin::tx::{TxBridge, observe_and_dispatch_open};
        use serde_json::Value;

        let mut st = State::new("Apple M5 Max", "m", false, None);
        st.block_graph.valid = true;
        st.block_graph.model_type_buf[..3].copy_from_slice(b"llm");
        st.block_graph.model_type_len = 3;
        let key = ShapeKey {
            n: 100_000,
            k: 4096,
            bits: 4,
            group: 64,
            sk: 2,
            phase: Phase::Decode,
            ..ShapeKey::default()
        };
        st.find_or_add_locked(key, 4, false).unwrap();
        let mut g = st.shapes[0].baseline_genome;
        g.tn = 2;
        g.max_tg = true;
        st.shapes[0].active_genome = g;
        st.shapes[0].baseline_us = 12.5;
        st.shapes[0].active_us = 10.0;
        st.shapes[0].gain_pct = 20.0;
        st.shapes[0].base_tgem_bytes = 4096;
        st.shapes[0].active_tgem_bytes = 2048;
        st.shapes[0].base_max_threads = 128;
        st.shapes[0].active_max_threads = 64;
        st.shapes[0].witness_calls = 7;
        st.shapes[0].bit_exact = true;
        st.shapes[0].active_source = Some("kernel void tf_lane_reg() {}".to_owned());
        let tx = st.ledger.append(EntryInput {
            ts_ms: 1,
            action: Action::Promote,
            target_kind: TargetKind::Matmul,
            target_id: 1,
            target_name: "lm_head",
            origin: "stage1",
            dna: "DNA",
            code_sha256: receipts::sha256_hex(b"kernel void tf_lane_reg() {}"),
            ..EntryInput::default()
        });
        st.shapes[0].tx_id = tx;
        let receipt_hash = st.ledger.head_hash;

        let mut txb = TxBridge::new();
        assert_eq!(None, export_pckg_json(&st, &txb, 1, 2));
        let js = export_pckg_json(&st, &txb, 1, 0).unwrap();
        let v: Value = serde_json::from_str(&js).unwrap();
        assert_eq!("myelin.pckg.v1", v["schema"]);
        assert_eq!(24, v["genome_id"].as_str().unwrap().len());
        assert_eq!("Apple M5 Max", v["hardware"]["chip"]);
        assert_eq!("apple-m5-max", v["hardware"]["chip_norm"]);
        assert_eq!("metal4", v["hardware"]["backend"]);
        assert_eq!(614.0, v["hardware"]["bandwidth_gbs"]);
        assert_eq!(48.0, v["hardware"]["tflops"]);
        assert_eq!("matmul", v["target"]["kind"]);
        assert_eq!(1, v["target"]["shape_id"]);
        assert_eq!("llm", v["target"]["arch"]);
        assert_eq!("lm_head", v["target"]["role"]);
        assert_eq!("decode", v["target"]["phase"]);
        assert_eq!(100_000, v["target"]["n"]);
        assert_eq!(4096, v["target"]["k"]);
        assert_eq!(4, v["target"]["bits"]);
        assert_eq!(64, v["target"]["group"]);
        assert_eq!(2, v["target"]["sk"]);
        assert_eq!(true, v["target"]["external_sums"]);
        assert_eq!("tf_lane_reg", v["target"]["entry"]);
        assert_eq!(
            st.shapes[0].active_genome.format_dna(),
            v["payload"]["dna"].as_str().unwrap()
        );
        assert_eq!(2, v["payload"]["tile_mult"]);
        assert!(!v["payload"]["compact_m1"].as_bool().unwrap());
        assert_eq!("kernel void tf_lane_reg() {}", v["payload"]["source"]);
        assert_eq!(true, v["proof"]["bit_exact"]);
        assert_eq!(12.5, v["proof"]["baseline_us"]);
        assert_eq!(10.0, v["proof"]["active_us"]);
        assert_eq!(20.0, v["proof"]["gain_pct"]);
        assert_eq!(4096, v["proof"]["base_tgem"]);
        assert_eq!(2048, v["proof"]["active_tgem"]);
        assert_eq!(128, v["proof"]["base_occ"]);
        assert_eq!(64, v["proof"]["active_occ"]);
        assert_eq!(7, v["proof"]["witness_calls"]);
        assert_eq!(tx, v["proof"]["receipt_tx_id"]);
        assert_eq!(
            String::from_utf8_lossy(&receipt_hash),
            v["proof"]["receipt_hash"].as_str().unwrap()
        );
        let code_sha = receipts::sha256_hex(b"kernel void tf_lane_reg() {}");
        let bundle = compute_bundle_sha(
            "apple-m5-max",
            "llm",
            "matmul",
            "lm_head",
            &st.shapes[0].active_genome.format_dna(),
            &code_sha,
            &receipt_hash,
            20.0,
            true,
        );
        assert_eq!(
            String::from_utf8_lossy(&bundle),
            v["proof"]["bundle_sha256"].as_str().unwrap()
        );
        // generated source when no active source; unknown shape returns None
        st.shapes[0].active_source = None;
        let js2 = export_pckg_json(&st, &txb, 1, 0).unwrap();
        let v2: Value = serde_json::from_str(&js2).unwrap();
        assert!(v2["payload"]["source"].as_str().unwrap().contains("#define TF_TN 2"));
        assert_eq!(None, export_pckg_json(&st, &txb, 99, 0));
        // custom label preferred for dna
        st.shapes[0].custom = true;
        st.shapes[0].custom_label_buf[..3].copy_from_slice(b"CUS");
        st.shapes[0].custom_label_len = 3;
        let js3 = export_pckg_json(&st, &txb, 1, 0).unwrap();
        let v3: Value = serde_json::from_str(&js3).unwrap();
        assert_eq!("CUS", v3["payload"]["dna"]);

        // open kernel: baseline then evolved custom source/label
        let _ = observe_and_dispatch_open(
            &mut txb,
            Mode::Myelin,
            OpenKind::AttnRope,
            64,
            128,
            false,
            "// baseline open src",
            128,
            4096,
            1,
        );
        txb.open_targets[0].baseline_us = 20.0;
        txb.open_targets[0].active_us = 16.0;
        txb.open_targets[0].gain_pct = 20.0;
        txb.open_targets[0].tx_id = 4;
        txb.open_targets[0].bit_exact = true;
        let ojs = export_pckg_json(&st, &txb, 0, 1).unwrap();
        let ov: Value = serde_json::from_str(&ojs).unwrap();
        assert_eq!("myelin.pckg.v1", ov["schema"]);
        assert_eq!("open", ov["target"]["kind"]);
        assert_eq!(1, ov["target"]["open_id"]);
        assert_eq!("attn_rope", ov["target"]["role"]);
        assert_eq!(64, ov["target"]["k"]);
        assert_eq!(128, ov["target"]["n"]);
        assert_eq!(false, ov["target"]["xs"]);
        assert_eq!("q27_rope", ov["target"]["entry"]);
        assert_eq!("BASELINE", ov["payload"]["dna"]);
        assert_eq!("// baseline open src", ov["payload"]["source"]);
        assert_eq!(4, ov["proof"]["receipt_tx_id"]);
        assert_eq!(
            String::from_utf8_lossy(&receipt_hash),
            ov["proof"]["receipt_hash"].as_str().unwrap()
        );
        let obundle = compute_bundle_sha(
            "apple-m5-max",
            "llm",
            "open",
            "attn_rope",
            "BASELINE",
            &receipts::sha256_hex(b"// baseline open src"),
            &receipt_hash,
            20.0,
            true,
        );
        assert_eq!(
            String::from_utf8_lossy(&obundle),
            ov["proof"]["bundle_sha256"].as_str().unwrap()
        );
        txb.open_targets[0].active_source = Some("// evolved open src".to_owned());
        txb.open_targets[0].label_buf[..2].copy_from_slice(b"EV");
        txb.open_targets[0].label_len = 2;
        txb.open_targets[0].witness_calls.store(9, std::sync::atomic::Ordering::Relaxed);
        let ojs2 = export_pckg_json(&st, &txb, 0, 1).unwrap();
        let ov2: Value = serde_json::from_str(&ojs2).unwrap();
        assert_eq!("EV", ov2["payload"]["dna"]);
        assert_eq!("// evolved open src", ov2["payload"]["source"]);
        assert_eq!(9, ov2["proof"]["witness_calls"]);
        assert_eq!(None, export_pckg_json(&st, &txb, 0, 2));
        // unknown baseline module defaults to unknown arch
        let plain = State::new("chip", "m", false, None);
        let pjs = export_pckg_json(&plain, &txb, 1, 0);
        assert_eq!(None, pjs);
    }

    /// Port-added: graphJson and inspectGraphDirJson host endpoints over the
    /// state block graph, source directory and error mappings.
    #[test]
    fn hive_graph_and_inspect_endpoints() {
        use crate::myelin::block_graph::parse_config_to_graph;
        use crate::myelin::state::State;
        use serde_json::Value;

        let mut st = State::new("chip", "m", false, None);
        let js = graph_json(&st);
        let v: Value = serde_json::from_str(&js).unwrap();
        assert_eq!(false, v["valid"]);
        assert_eq!(false, v["model_profile"]["sampled"]);
        assert_eq!(0, v["templates"].as_array().unwrap().len());

        let cfg = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":4096,"intermediate_size":14336,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8}"#;
        let mut g = parse_config_to_graph(cfg, false, false, false, false).unwrap();
        g.has_safetensors_index = true;
        g.safetensors_keys = 7;
        st.block_graph = g;
        let js2 = graph_json(&st);
        let v2: Value = serde_json::from_str(&js2).unwrap();
        assert_eq!(true, v2["valid"]);
        assert_eq!("LlamaForCausalLM", v2["arch"]);
        assert_eq!("llama", v2["model_type"]);
        assert_eq!(32, v2["layers"]);
        assert_eq!(1, v2["templates"].as_array().unwrap().len());
        assert_eq!(true, v2["safetensors_indexed"]);
        assert_eq!(7, v2["safetensors_keys"]);

        let refused = inspect_graph_dir_json(&st, "/some/model");
        let rv: Value = serde_json::from_str(&refused).unwrap();
        assert_eq!(false, rv["valid"]);
        assert_eq!("graph/inspect reads the served model only", rv["error"]);

        // source_dir empty -> EmptyModelDir
        let empty = inspect_graph_dir_json(&st, "");
        let ev: Value = serde_json::from_str(&empty).unwrap();
        assert_eq!(false, ev["valid"]);
        assert_eq!("EmptyModelDir", ev["error"]);

        let root = std::env::temp_dir().join(format!("tf-hive-graph-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("config.json"), cfg).unwrap();
        let dir_text = root.to_string_lossy().into_owned();
        let cp = build_from_checkpoint(&dir_text).unwrap();
        st.block_graph = cp;
        let inspected = inspect_graph_dir_json(&st, "");
        let iv: Value = serde_json::from_str(&inspected).unwrap();
        assert_eq!(true, iv["valid"]);
        assert_eq!("LlamaForCausalLM", iv["arch"]);
        assert_eq!("llama", iv["model_type"]);
        assert_eq!(32, iv["layers"]);
        assert_eq!(1, iv["templates"].as_array().unwrap().len());
        assert_eq!(false, iv["model_profile"]["sampled"]);

        // invalid JSON config maps to SyntaxError
        let bad_root = std::env::temp_dir().join(format!("tf-hive-graph-bad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&bad_root);
        std::fs::create_dir_all(&bad_root).unwrap();
        std::fs::write(bad_root.join("config.json"), "{").unwrap();
        let bad_text = bad_root.to_string_lossy().into_owned();
        let bad = build_from_checkpoint(&bad_text).unwrap_err();
        assert_eq!("SyntaxError", graph_error_name(&bad));
        // missing config maps to FileNotFound
        let missing_root = std::env::temp_dir().join(format!("tf-hive-graph-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&missing_root);
        std::fs::create_dir_all(&missing_root).unwrap();
        let missing_text = missing_root.to_string_lossy().into_owned();
        let missing = build_from_checkpoint(&missing_text).unwrap_err();
        assert_eq!("FileNotFound", graph_error_name(&missing));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&bad_root);
        let _ = std::fs::remove_dir_all(&missing_root);
    }
}
