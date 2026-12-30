//! Diagnostic snapshots own independent buffers until completion;
//! readback never changes the inference arithmetic.
//!
//! Port of `zig/src/families/qwen4/node_capture.zig` (116 lines): the tap
//! sink copies each queued tensor into its own buffer, and the report reads
//! them back against an oracle of stored node values. The device is the
//! [`CaptureBackend`] trait (upstream's comptime `B` and its `read` fn).

use crate::node_trace::{self, Kind};
use serde_json::Value;
use tensorfold_core::bf16_round::bits as bf16;

/// The CUDA oracle the device walks compare against (upstream
/// node_capture.zig:7).
pub const CUDA_REFERENCE: &str = include_str!("../tests/fixtures/native-cuda-nodes.json");
/// The Metal oracle (upstream node_capture.zig:8).
pub const REFERENCE: &str = include_str!("../tests/fixtures/native-metal-nodes.json");

/// One expected node's stored values (upstream node_capture.zig:5 Node,
/// owned so an oracle can be parsed from the fixture text).
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub position: usize,
    pub kind: Kind,
    pub values: Vec<f64>,
}

/// The oracle's nodes (upstream node_capture.zig:6 Oracle).
#[derive(Clone, Debug, Default)]
pub struct Oracle {
    pub nodes: Vec<Node>,
}

impl Oracle {
    /// Parse the fixture document's `nodes` array.
    pub fn parse(text: &str) -> Result<Oracle, serde_json::Error> {
        let doc: Value = serde_json::from_str(text)?;
        let nodes = doc
            .get("nodes")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .map(|n| Node {
                        name: n["name"].as_str().unwrap_or_default().to_string(),
                        position: n["position"].as_u64().unwrap_or(0) as usize,
                        kind: match n["kind"].as_str() {
                            Some("bf16") => Kind::Bf16,
                            Some("f32") => Kind::F32,
                            _ => Kind::I32,
                        },
                        values: n["values"]
                            .as_array()
                            .map(|v| v.iter().filter_map(Value::as_f64).collect())
                            .unwrap_or_default(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(Oracle { nodes })
    }
}

/// The report's summary (upstream node_capture.zig:10 Summary).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub different: usize,
    pub checked: usize,
    pub first: [Option<usize>; 32],
    pub values: [usize; 32],
}

/// What a report prints (upstream node_capture.zig:17 Say).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Say {
    Nothing,
    First,
    Nodes,
}

/// The capture's refusals (upstream's error set plus the device's).
#[derive(Debug)]
pub enum CaptureError {
    Qwen4TraceShape,
    Qwen4TraceDuplicate,
    Qwen4TraceMissing,
    Backend(node_trace::Fail),
}

impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CaptureError::Qwen4TraceShape => f.write_str("Qwen4TraceShape"),
            CaptureError::Qwen4TraceDuplicate => f.write_str("Qwen4TraceDuplicate"),
            CaptureError::Qwen4TraceMissing => f.write_str("Qwen4TraceMissing"),
            CaptureError::Backend(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CaptureError {}

/// The device a capture runs over (upstream's `B` and the `read` it is
/// given): buffer allocation, copies, a drain, a release and a readback.
pub trait CaptureBackend {
    type Buffer: Copy;
    fn allocate(&mut self, n: usize) -> Result<Self::Buffer, node_trace::Fail>;
    fn copy(
        &mut self,
        dst: Self::Buffer,
        dst_at: usize,
        src: Self::Buffer,
        src_at: usize,
        n: usize,
    ) -> Result<(), node_trace::Fail>;
    fn drain(&mut self) -> Result<(), node_trace::Fail>;
    fn release(&mut self, buffer: Self::Buffer);
    fn read(&mut self, from: Self::Buffer, out: &mut [u8]) -> Result<(), node_trace::Fail>;
}

/// One captured tap: the name, the owned buffer and the row window.
struct Entry<Buf> {
    name: String,
    buffer: Buf,
    rows: usize,
    width: usize,
    kind: Kind,
    first: usize,
}

/// The capture: the entries the sink fills, then the report.
pub struct Capture<'a, B: CaptureBackend> {
    pub backend: &'a mut B,
    entries: Vec<Entry<B::Buffer>>,
}

impl<'a, B: CaptureBackend> Capture<'a, B> {
    pub fn new(backend: &'a mut B) -> Capture<'a, B> {
        Capture {
            backend,
            entries: Vec::new(),
        }
    }

    /// The tap sink over this capture.
    pub fn sink(&mut self) -> node_trace::Sink<'_, B::Buffer, Capture<'a, B>> {
        node_trace::Sink::new(self)
    }

    /// Drain, release every entry and its name (upstream node_capture.zig:42
    /// close).
    pub fn close(&mut self) -> Result<(), node_trace::Fail> {
        self.backend.drain()?;
        for entry in self.entries.drain(..) {
            self.backend.release(entry.buffer);
        }
        Ok(())
    }

    /// Read every captured entry back and compare it with the oracle, row
    /// by row (upstream node_capture.zig:50 report). `say` picks the
    /// printed detail.
    pub fn report(&mut self, oracle: &Oracle, say: Say) -> Result<Summary, CaptureError> {
        let verbose = say == Say::Nodes;
        self.backend.drain().map_err(CaptureError::Backend)?;
        let mut seen = vec![false; oracle.nodes.len()];
        let mut summary = Summary::default();
        let mut used_rows: usize = 0;
        for (index, entry) in self.entries.iter().enumerate() {
            let per = if entry.kind == Kind::Bf16 { 2 } else { 4 };
            let mut bytes = vec![0u8; entry.rows * entry.width * per];
            self.backend
                .read(entry.buffer, &mut bytes)
                .map_err(CaptureError::Backend)?;
            for r in 0..entry.rows {
                let pos = entry.first + r;
                used_rows = used_rows.max(pos + 1);
                let mut expected: Option<&Node> = None;
                for (i, node) in oracle.nodes.iter().enumerate() {
                    if node.position == pos && node.name == entry.name {
                        if seen[i] {
                            return Err(CaptureError::Qwen4TraceDuplicate);
                        }
                        seen[i] = true;
                        expected = Some(node);
                        break;
                    }
                }
                if let Some(node) = expected {
                    if node.kind != entry.kind || node.values.len() != entry.width {
                        return Err(CaptureError::Qwen4TraceShape);
                    }
                }
                let mut different: usize = 0;
                if verbose {
                    eprint!("QWEN4_NODE row={pos} name={} kind={:?} got=[", entry.name, entry.kind);
                }
                for col in 0..entry.width {
                    let at = (r * entry.width + col) * per;
                    if entry.kind == Kind::Bf16 {
                        let actual =
                            u16::from_le_bytes(bytes[at..][..2].try_into().expect("2 bytes"));
                        if let Some(node) = expected {
                            if actual != bf16(node.values[col] as f32) {
                                different += 1;
                            }
                        }
                        if verbose {
                            eprint!("{}{:04x}", if col == 0 { "" } else { "," }, actual);
                        }
                    } else {
                        let actual =
                            u32::from_le_bytes(bytes[at..][..4].try_into().expect("4 bytes"));
                        if verbose {
                            eprint!("{}{:08x}", if col == 0 { "" } else { "," }, actual);
                        }
                    }
                }
                if verbose {
                    eprint!("] want=[");
                    if let Some(node) = expected {
                        for (col, value) in node.values.iter().enumerate() {
                            if entry.kind == Kind::Bf16 {
                                eprint!("{}{:04x}", if col == 0 { "" } else { "," }, bf16(*value as f32));
                            } else {
                                eprint!("{}{}", if col == 0 { "" } else { "," }, value);
                            }
                        }
                    }
                    eprintln!("] bf16_different={different}");
                }
                if expected.is_some() {
                    summary.checked += 1;
                }
                summary.different += different;
                if different != 0 && summary.first[pos].is_none() {
                    summary.first[pos] = Some(index);
                    summary.values[pos] = different;
                    if say != Say::Nothing {
                        eprintln!(
                            "QWEN4_FIRST_DIFFERENCE row={pos} name={} values={different}",
                            entry.name
                        );
                    }
                }
            }
        }
        for (present, node) in seen.iter().zip(&oracle.nodes) {
            if !present {
                if verbose {
                    eprintln!("FAIL QWEN4_MISSING_NODE row={} name={}", node.position, node.name);
                }
                return Err(CaptureError::Qwen4TraceMissing);
            }
        }
        if verbose {
            for (r, first) in summary.first[..used_rows].iter().enumerate() {
                if first.is_none() {
                    eprintln!("PASS QWEN4_NODES row={r}: no differing BF16 storage node");
                }
            }
        }
        Ok(summary)
    }
}

impl<B: CaptureBackend> node_trace::Emit<B::Buffer> for Capture<'_, B> {
    /// Copy one tapped tensor into its own buffer (upstream
    /// node_capture.zig:28 emit): the shape gate, the byte span by kind,
    /// then the device copy.
    #[allow(clippy::too_many_arguments)] // upstream's emit signature
    fn emit(
        &mut self,
        name: &str,
        buffer: B::Buffer,
        offset: usize,
        rows: usize,
        width: usize,
        kind: Kind,
        first: usize,
    ) -> Result<(), node_trace::Fail> {
        if rows == 0 || width == 0 || first + rows > 32 {
            return Err(Box::new(CaptureError::Qwen4TraceShape));
        }
        let bytes = rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(if kind == Kind::Bf16 { 2 } else { 4 }))
            .ok_or_else(|| Box::new(CaptureError::Qwen4TraceShape) as node_trace::Fail)?;
        let own = self.backend.allocate(bytes)?;
        self.entries.push(Entry {
            name: name.to_string(),
            buffer: own,
            rows,
            width,
            kind,
            first,
        });
        // The entry owns the destination even if encoding fails after a
        // command has taken a reference.
        self.backend.copy(own, 0, buffer, offset, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::{Kind as ArenaKind, Tensor};

    /// The host device: the buffers are byte Vecs.
    #[derive(Default)]
    struct Host {
        buffers: Vec<Vec<u8>>,
        drained: usize,
    }

    impl CaptureBackend for Host {
        type Buffer = usize;
        fn allocate(&mut self, n: usize) -> Result<usize, node_trace::Fail> {
            self.buffers.push(vec![0u8; n]);
            Ok(self.buffers.len() - 1)
        }
        fn copy(
            &mut self,
            dst: usize,
            dst_at: usize,
            src: usize,
            src_at: usize,
            n: usize,
        ) -> Result<(), node_trace::Fail> {
            let src = self.buffers[src][src_at..src_at + n].to_vec();
            self.buffers[dst][dst_at..dst_at + n].copy_from_slice(&src);
            Ok(())
        }
        fn drain(&mut self) -> Result<(), node_trace::Fail> {
            self.drained += 1;
            Ok(())
        }
        fn release(&mut self, _buffer: usize) {}
        fn read(&mut self, from: usize, out: &mut [u8]) -> Result<(), node_trace::Fail> {
            out.copy_from_slice(&self.buffers[from][..out.len()]);
            Ok(())
        }
    }

    #[test]
    fn a_capture_copies_a_tap_and_its_report_counts_the_differences() {
        // upstream carries no test in the file; the walk pins the sink,
        // the report's summary and the oracle gates
        let mut host = Host::default();
        // the source tensor: two bf16 values
        let src = host.allocate(4).unwrap();
        for (i, w) in [1.0f32, 2.0].into_iter().enumerate() {
            host.buffers[src][i * 2..][..2].copy_from_slice(&bf16(w).to_le_bytes());
        }
        let x: Tensor<usize> = Tensor {
            buffer: src,
            offset: 0,
            rows: 1,
            width: 2,
            kind: ArenaKind::Bf16,
            allocation_bytes: 4,
        };
        let mut cap = Capture::new(&mut host);
        {
            let mut sink = cap.sink();
            sink.tensor("embed", &x).unwrap();
        }
        let oracle =
            Oracle::parse(r#"{"nodes":[{"name":"embed","position":0,"kind":"bf16","values":[1.0,2.0]}]}"#)
                .unwrap();
        let summary = cap.report(&oracle, Say::First).unwrap();
        assert_eq!(summary.checked, 1);
        assert_eq!(summary.different, 0);
        assert_eq!(summary.first[0], None);
        // a differing value counts and lands in the row's first difference
        let oracle =
            Oracle::parse(r#"{"nodes":[{"name":"embed","position":0,"kind":"bf16","values":[1.0,3.0]}]}"#)
                .unwrap();
        let summary = cap.report(&oracle, Say::Nothing).unwrap();
        assert_eq!(summary.different, 1);
        assert_eq!(summary.first[0], Some(0));
        assert_eq!(summary.values[0], 1);
        // a missing node refuses
        let oracle =
            Oracle::parse(r#"{"nodes":[{"name":"absent","position":9,"kind":"bf16","values":[1.0]}]}"#)
                .unwrap();
        assert!(matches!(
            cap.report(&oracle, Say::Nothing),
            Err(CaptureError::Qwen4TraceMissing)
        ));
        cap.close().unwrap();
    }

    #[test]
    fn the_reference_fixtures_parse_into_oracles() {
        let oracle = Oracle::parse(REFERENCE).unwrap();
        assert!(!oracle.nodes.is_empty());
        assert!(oracle.nodes.iter().all(|n| !n.name.is_empty()));
        let cuda = Oracle::parse(CUDA_REFERENCE).unwrap();
        assert!(!cuda.nodes.is_empty());
    }

    #[test]
    fn copies_precede_reuse_and_one_wrong_bit_identifies_the_first_differing_node_per_row() {
        // upstream node_capture_test.zig:8's test
        use crate::node_trace::Emit;
        let mut host = Host::default();
        let src = host.allocate(8).unwrap();
        let words = [0x3f80u16, 0x4000, 0x4040, 0x4080];
        for (i, w) in words.iter().enumerate() {
            host.buffers[src][i * 2..][..2].copy_from_slice(&w.to_le_bytes());
        }
        let mut cap = Capture::new(&mut host);
        {
            let sink = cap.sink();
            sink.emit
                .emit("first", src, 0, 2, 2, node_trace::Kind::Bf16, 0)
                .unwrap();
        }
        // a planted late mutation after the first copy
        cap.backend.buffers[src][2 * 2..][..2].copy_from_slice(&(0x4041u16).to_le_bytes());
        {
            let sink = cap.sink();
            sink.emit
                .emit("second", src, 0, 2, 2, node_trace::Kind::Bf16, 0)
                .unwrap();
        }
        let node = |name: &str, position: usize, values: Vec<f64>| Node {
            name: name.to_string(),
            position,
            kind: Kind::Bf16,
            values,
        };
        let oracle = Oracle {
            nodes: vec![
                node("first", 0, vec![1.0, 2.0]),
                node("first", 1, vec![3.0, 4.0]),
                node("second", 0, vec![1.0, 2.0]),
                node("second", 1, vec![3.0, 4.0]),
            ],
        };
        let summary = cap.report(&oracle, Say::Nothing).unwrap();
        assert_eq!(summary.different, 1);
        assert_eq!(summary.checked, 4);
        assert_eq!(summary.first[0], None);
        assert_eq!(summary.first[1], Some(1));
        assert_eq!(summary.values[1], 1);
        {
            let sink = cap.sink();
            let err = sink
                .emit
                .emit("bad", src, 0, 33, 1, node_trace::Kind::Bf16, 0)
                .unwrap_err();
            assert_eq!(err.to_string(), "Qwen4TraceShape");
        }
        let mut missing = oracle.clone();
        missing.nodes.push(node("missing", 0, vec![1.0]));
        assert!(matches!(
            cap.report(&missing, Say::Nothing),
            Err(CaptureError::Qwen4TraceMissing)
        ));
        cap.close().unwrap();
    }
}
