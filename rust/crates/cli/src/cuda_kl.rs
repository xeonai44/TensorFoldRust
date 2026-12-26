//! `kl`: one precision's greedy logits rows on disk, then another's
//! teacher-forced rows against them (KL, top-1, NLL).
//!
//! Port of `zig/src/cli/cuda_kl.zig` (134 lines). The engine connection is
//! expressed as the safe [`Source`] seam; the Nemotron CUDA engine adapter
//! and its `run` entry point remain with the live CUDA host.

use std::io::Write;
use std::path::Path;

/// A file: u32 rows and u32 vocab, then a record a row: the token fed next
/// (u32) and the row's bf16 logits. Upstream: `cuda_kl.zig:6  header_bytes`.
pub const HEADER_BYTES: usize = 8;

/// Upstream: `cuda_kl.zig:8  fn recordBytes`.
#[must_use]
pub fn record_bytes(vocab: usize) -> usize {
    4 + vocab * 2
}

/// One bf16 logit (little-endian u16 in a row) widened to f64.
/// Upstream: `cuda_kl.zig:12  fn logit`.
#[must_use]
pub fn logit(row: &[u8], i: usize) -> f64 {
    let bits = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]) as u32;
    f32::from_bits(bits << 16) as f64
}

fn logit_f64(row: &[u8], i: usize) -> f64 {
    logit(row, i)
}

/// The first index of the row's largest logit. Upstream: `cuda_kl.zig:16
/// fn argmax`.
#[must_use]
pub fn argmax(row: &[u8], vocab: usize) -> usize {
    let mut best = 0usize;
    for t in 1..vocab {
        if logit_f64(row, t) > logit_f64(row, best) {
            best = t;
        }
    }
    best
}

/// Log softmax of a bf16 row in f64 into `out`. Upstream: `cuda_kl.zig:23
/// fn logSoftmax`.
///
/// # Panics
/// Never in practice: `out` must be at least `row.len() / 2` long.
pub fn log_softmax(row: &[u8], out: &mut [f64]) {
    let mut top = f64::NEG_INFINITY;
    for (t, o) in out.iter_mut().enumerate() {
        *o = logit_f64(row, t);
        top = top.max(*o);
    }
    let mut sum = 0.0f64;
    for o in out.iter() {
        sum += (*o - top).exp();
    }
    let z = top + sum.ln();
    for o in out.iter_mut() {
        *o -= z;
    }
}

/// An engine's logits rows in order: `row(i)` gives row i's bf16 logits,
/// `step(i, t)` feeds token t after it. Upstream: `cuda_kl.zig:37
/// pub const Source` (the raw callbacks become a safe trait).
pub trait Source {
    /// Vocabulary width of each row.
    fn vocab(&self) -> usize;
    /// Fill `out` with row `i`'s bf16 logits.
    ///
    /// # Errors
    /// The engine's read failure.
    fn row(&mut self, i: usize, out: &mut [u8]) -> Result<(), String>;
    /// Feed token `t` after row `i`.
    ///
    /// # Errors
    /// The engine's step failure.
    fn step(&mut self, i: usize, t: u32) -> Result<(), String>;
}

/// The usage refusal before any GPU work: a prompt and exactly one of
/// `--dump` and `--against`. Upstream: `cuda_kl.zig:45  pub fn refused`.
pub fn refused(
    prompt: &[u32],
    dump: Option<&Path>,
    against: Option<&Path>,
    err: &mut dyn Write,
) -> bool {
    if ((dump.is_none()) != (against.is_none())) && !prompt.is_empty() {
        return false;
    }
    let _ = writeln!(
        err,
        "kl: give --tokens and one of --dump FILE or --against FILE"
    );
    true
}

/// `src`'s rows after a `prompt_len`-token prompt: `dump` writes `n`, fed
/// `feed` then greedy; `against` feeds the file.
///
/// Upstream: `cuda_kl.zig:76  pub fn compare`.
///
/// # Errors
/// An engine failure, or the `VocabMismatch` / `ShortFile` refusals.
pub fn compare<S: Source + ?Sized>(
    src: &mut S,
    prompt_len: usize,
    feed: &[u32],
    n: usize,
    dump: Option<&Path>,
    against: Option<&Path>,
    out: &mut dyn Write,
) -> Result<u8, String> {
    let v = src.vocab();
    let rec = record_bytes(v);
    let mut row = vec![0u8; v * 2];
    if let Some(path) = dump {
        let mut buf = vec![0u8; HEADER_BYTES + n * rec];
        buf[..4].copy_from_slice(&(n as u32).to_le_bytes());
        buf[4..8].copy_from_slice(&(v as u32).to_le_bytes());
        for i in 0..n {
            src.row(i, &mut row)?;
            let t: u32 = if i < feed.len() {
                feed[i]
            } else {
                argmax(&row, v) as u32
            };
            let at = HEADER_BYTES + i * rec;
            buf[at..at + 4].copy_from_slice(&t.to_le_bytes());
            buf[at + 4..at + 4 + v * 2].copy_from_slice(&row);
            if i + 1 < n {
                src.step(i, t)?;
            }
        }
        std::fs::write(path, &buf).map_err(|e| e.to_string())?;
        let _ = writeln!(
            out,
            "RESULT kl dump: {n} rows ({} fed) after a {prompt_len}-token prompt to {}",
            n.min(feed.len()),
            path.display()
        );
        return Ok(0);
    }
    let path = against.ok_or_else(|| "no reference".to_string())?;
    let reference = std::fs::read(path).map_err(|e| e.to_string())?;
    if reference.len() < HEADER_BYTES
        || u32::from_le_bytes(reference[4..8].try_into().expect("4 bytes")) as usize != v
    {
        return Err("VocabMismatch".into());
    }
    let rows = (u32::from_le_bytes(reference[..4].try_into().expect("4 bytes")) as usize).min(n);
    if reference.len() < HEADER_BYTES + rows * rec {
        return Err("ShortFile".into());
    }
    let mut lp = vec![0.0f64; v];
    let mut lq = vec![0.0f64; v];
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut kl_at = 0usize;
    let mut top1 = 0usize;
    let mut nll = [0.0f64; 2];
    let mut first_diff: Option<usize> = None;
    for i in 0..rows {
        let at = HEADER_BYTES + i * rec;
        let t = u32::from_le_bytes(reference[at..at + 4].try_into().expect("4 bytes"));
        let want = &reference[at + 4..at + 4 + v * 2];
        src.row(i, &mut row)?;
        log_softmax(want, &mut lp);
        log_softmax(&row, &mut lq);
        let mut kl = 0.0f64;
        for (p, q) in lp.iter().zip(lq.iter()) {
            kl += p.exp() * (p - q);
        }
        kl_sum += kl;
        if kl > kl_max {
            kl_max = kl;
            kl_at = i;
        }
        let same = argmax(&row, v) == argmax(want, v);
        top1 += usize::from(same);
        if !same && first_diff.is_none() {
            first_diff = Some(i);
        }
        let ti = t as usize;
        if ti < v {
            nll[0] -= lp[ti];
            nll[1] -= lq[ti];
        }
        if i + 1 < rows {
            src.step(i, t)?;
        }
    }
    let r = rows as f64;
    let diff = match first_diff {
        Some(i) => i.to_string(),
        None => "null".into(),
    };
    let _ = writeln!(
        out,
        "RESULT kl: {rows} rows, mean KL {:.3e} nats, max {:.3e} at row {kl_at}; top-1 {top1} of {rows}; first differs at {diff}; mean NLL of the fed tokens {:.4} (reference) {:.4} (this run)",
        kl_sum / r,
        kl_max,
        nll[0] / r,
        nll[1] / r
    );
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        vocab: usize,
        rows: Vec<Vec<u8>>,
        stepped: Vec<(usize, u32)>,
    }

    impl Fake {
        fn with_logits(vocab: usize, logits: &[&[f32]]) -> Fake {
            let rows = logits
                .iter()
                .map(|row| {
                    let mut bytes = Vec::with_capacity(vocab * 2);
                    for v in row.iter() {
                        let bits = v.to_bits() >> 16;
                        bytes.extend_from_slice(&(bits as u16).to_le_bytes());
                    }
                    bytes
                })
                .collect();
            Fake {
                vocab,
                rows,
                stepped: Vec::new(),
            }
        }
    }

    impl Source for Fake {
        fn vocab(&self) -> usize {
            self.vocab
        }
        fn row(&mut self, i: usize, out: &mut [u8]) -> Result<(), String> {
            let r = &self.rows[i % self.rows.len()];
            out.copy_from_slice(r);
            Ok(())
        }
        fn step(&mut self, i: usize, t: u32) -> Result<(), String> {
            self.stepped.push((i, t));
            Ok(())
        }
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-cuda-kl-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Port-added: the usage refusal asks for a prompt and exactly one of
    /// `--dump`/`--against`.
    #[test]
    fn refused_requires_a_prompt_and_exactly_one_target() {
        let mut err = Vec::new();
        let dump = Path::new("d");
        let against = Path::new("a");
        assert!(refused(&[1, 2], None, None, &mut err));
        assert!(refused(&[], Some(dump), None, &mut err));
        assert!(refused(&[1, 2], Some(dump), Some(against), &mut err));
        err.clear();
        assert!(!refused(&[1, 2], Some(dump), None, &mut err));
        assert!(err.is_empty());
        assert!(!refused(&[1, 2], None, Some(against), &mut err));
    }

    /// Port-added: argmax, log-softmax and bf16 logit widening follow the
    /// upstream arithmetic; dump/against round-trip to zero KL.
    #[test]
    fn dump_and_against_round_trip_zero_kl_and_top_one() {
        let dir = scratch("roundtrip");
        let path = dir.join("rows.kl");
        let logits: &[&[f32]] = &[&[1.0, 3.0, 2.0], &[4.0, 1.0, 0.5]];
        let mut src = Fake::with_logits(3, logits);
        let mut out = Vec::new();
        let feed = [2u32];
        assert_eq!(
            compare(&mut src, 5, &feed, 2, Some(&path), None, &mut out).unwrap(),
            0
        );
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..4], &2u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &3u32.to_le_bytes());
        // row 0 fed token 2; row 1 greedy argmax 0 (never stepped because last)
        assert_eq!(&bytes[8..12], &2u32.to_le_bytes());
        assert_eq!(&bytes[8 + 10..8 + 10 + 4], &0u32.to_le_bytes());
        assert_eq!(src.stepped, vec![(0, 2)]);
        assert!(String::from_utf8_lossy(&out).contains("RESULT kl dump: 2 rows (1 fed) after a 5-token prompt"));

        let mut src = Fake::with_logits(3, logits);
        let mut out = Vec::new();
        assert_eq!(
            compare(&mut src, 5, &feed, 2, None, Some(&path), &mut out).unwrap(),
            0
        );
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("top-1 2 of 2"), "{text}");
        assert!(text.contains("first differs at null"), "{text}");
        assert!(text.contains("mean KL 0.000e0 nats"), "{text}");
        assert!(
            text.contains("0.7423 (reference) 0.7423 (this run)"),
            "{text}"
        );
        // log_softmax identity
        let mut row = vec![0u8; 3 * 2];
        for (i, v) in [1.0f32, 3.0, 2.0].iter().enumerate() {
            row[i * 2..][..2].copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        assert_eq!(argmax(&row, 3), 1);
        let mut lp = [0.0f64; 3];
        log_softmax(&row, &mut lp);
        let sum: f64 = lp.iter().map(|p| p.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!((logit(&row, 0) - 1.0).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: a reference of another vocabulary or a short file is
    /// refused by name.
    #[test]
    fn against_refuses_vocab_mismatch_and_short_file() {
        let dir = scratch("refuse");
        let path = dir.join("bad.kl");
        let mut src = Fake::with_logits(3, &[&[1.0, 2.0, 3.0]]);
        let mut out = Vec::new();
        std::fs::write(&path, [0u8; 8]).unwrap();
        assert_eq!(
            compare(&mut src, 1, &[], 1, None, Some(&path), &mut out),
            Err("VocabMismatch".into())
        );
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&3u32.to_le_bytes());
        std::fs::write(&path, &hdr).unwrap();
        assert_eq!(
            compare(&mut src, 1, &[], 1, None, Some(&path), &mut out),
            Err("ShortFile".into())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
